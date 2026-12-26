//! Native CUDA Cooperative Persistent Tensor-Core host wrapper for Lain-V W=4 Superscalar RV32I CPU.

use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use lainv_soc::rv32i::MemOp;
use lainv_soc::superscalar::{WINDOW_WIDTH, WindowBackend, WindowRequest, WindowResponse};

use crate::ffi::{CUdeviceptr, CUfunction, CUmodule, CudaContext, check_cu};
use crate::pack::{GpuWeightPack, QuantMode};

const CPU_W4_KERNEL_SRC: &str = include_str!("../kernels/cpu_w4.cu");

const CPU_S: usize = 172;
const CPU_S_PAD: usize = 192;
const CPU_INST_S: usize = 128;
const CPU_D: usize = 256;
const CPU_FF: usize = 688;

#[repr(C)]
#[derive(Clone, Copy)]
struct CpuWeightsArg {
    ca_k_table: CUdeviceptr,
    ca_v_table: CUdeviceptr,

    w_bit_state: CUdeviceptr,
    w_pos_lane: CUdeviceptr,
    w_ctrl_init: CUdeviceptr,
    w_pc_bit: CUdeviceptr,
    w_pc_pos: CUdeviceptr,
    w_glob_init: CUdeviceptr,

    reinj_bit_state: CUdeviceptr,
    reinj_pos_lane: CUdeviceptr,
    reinj_ctrl: CUdeviceptr,
    reinj_pc_bit: CUdeviceptr,
    reinj_pc_pos: CUdeviceptr,
    reinj_glob: CUdeviceptr,

    loop_step_emb: CUdeviceptr,
    rope2d_cos: CUdeviceptr,
    rope2d_sin: CUdeviceptr,

    norm_ca_w: CUdeviceptr,
    norm_ca_b: CUdeviceptr,
    ca_q_w: CUdeviceptr,
    ca_q_s: CUdeviceptr,
    ca_q_b: CUdeviceptr,
    ca_q_scale: CUdeviceptr,
    ca_o_w: CUdeviceptr,
    ca_o_s: CUdeviceptr,
    ca_o_b: CUdeviceptr,

    norm_sa_w: [CUdeviceptr; 2],
    norm_sa_b: [CUdeviceptr; 2],
    sa_qkv_w: [CUdeviceptr; 2],
    sa_qkv_s: [CUdeviceptr; 2],
    sa_qkv_b: [CUdeviceptr; 2],
    sa_q_scale: [CUdeviceptr; 2],
    sa_k_norm_w: [CUdeviceptr; 2],
    sa_o_w: [CUdeviceptr; 2],
    sa_o_s: [CUdeviceptr; 2],
    sa_o_b: [CUdeviceptr; 2],

    norm_ffn_w: [CUdeviceptr; 2],
    norm_ffn_b: [CUdeviceptr; 2],
    w12_w: [CUdeviceptr; 2],
    w12_s: [CUdeviceptr; 2],
    w12_b: [CUdeviceptr; 2],
    w3_w: [CUdeviceptr; 2],
    w3_s: [CUdeviceptr; 2],
    w3_b: [CUdeviceptr; 2],

    final_norm_w: CUdeviceptr,
    final_norm_b: CUdeviceptr,
    bit_head_w: CUdeviceptr,
    bit_head_b: CUdeviceptr,
    commit_head_w: CUdeviceptr,
    commit_head_b: CUdeviceptr,
    rd_we_head_w: CUdeviceptr,
    rd_we_head_b: CUdeviceptr,
    mem_op_head_w: CUdeviceptr,
    mem_op_head_b: CUdeviceptr,
    next_pc_head_w: CUdeviceptr,
    next_pc_head_b: CUdeviceptr,
    halt_head_w: CUdeviceptr,
    halt_head_b: CUdeviceptr,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CpuScratchArg {
    ca_k_f16: CUdeviceptr,
    ca_v_f16: CUdeviceptr,
    w_f32: CUdeviceptr,
    reinj_f16: CUdeviceptr,
    h_f16: CUdeviceptr,
    q_f32: CUdeviceptr,
    k_f16: CUdeviceptr,
    v_f16: CUdeviceptr,
    k_raw_f32: CUdeviceptr,
    act_f16: CUdeviceptr,
    out_bit_flags: CUdeviceptr,
    out_pc_bits: CUdeviceptr,
    out_ctrl: CUdeviceptr,
    bar_count: CUdeviceptr,
    bar_gen: CUdeviceptr,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CpuWindowInputArg {
    pc_base: u32,
    insts: [u32; 4],
    rs1_vals: [u32; 4],
    rs2_vals: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CpuWindowOutRaw {
    alu_out: [u32; 4],
    mem_wdata: [u32; 4],
    commit: [u32; 4],
    rd_we: [u32; 4],
    mem_op: [u32; 4],
    next_pc: u32,
    halt: u32,
}

pub struct LainVW4CudaEngine {
    ctx: Arc<CudaContext>,
    _pack: GpuWeightPack,
    module: CUmodule,
    fn_exec: CUfunction,
    grid_blocks: i32,
    weights: CpuWeightsArg,
    scratch: CpuScratchArg,
    scratch_dev: CUdeviceptr,
    out_host_ptr: *mut u8,
    out_dev_ptr: CUdeviceptr,
    pub quant_mode: QuantMode,
    pub total_windows: u64,
}

impl LainVW4CudaEngine {
    pub fn load(ctx: Arc<CudaContext>, pack_path: impl AsRef<Path>) -> Result<Self, String> {
        ctx.make_current()?;
        if !ctx.cooperative_launch {
            return Err(format!(
                "Device {} does not support cooperative kernel launches",
                ctx.device_name
            ));
        }

        let pack = GpuWeightPack::load_file(ctx.clone(), pack_path, b"LAINVW4\0")?;
        let q_define = match pack.quant_mode {
            QuantMode::Fp16 => "-DQUANT_W8A16=0",
            QuantMode::W8A16 => "-DQUANT_W8A16=1",
        };
        let opts = vec![ctx.arch_flag(), q_define.to_string(), "--std=c++17".to_string()];
        let ptx = ctx.nvrtc.compile_ptx_cached("cpu_w4", CPU_W4_KERNEL_SRC, &opts)?;
        let (module, fn_exec) = ctx.load_module_and_func(&ptx, "cpu_w4_persistent_exec")?;

        let mut max_bpsm: i32 = 0;
        unsafe {
            check_cu(
                (ctx.drv.cuOccupancyMaxActiveBlocksPerMultiprocessor)(
                    &mut max_bpsm,
                    fn_exec,
                    128,
                    0,
                ),
                "cuOccupancyMaxActiveBlocksPerMultiprocessor(cpu_w4)",
            )?;
        }
        let max_coop = max_bpsm * ctx.sm_count;
        if max_coop < 1 {
            unsafe {
                let _ = (ctx.drv.cuModuleUnload)(module);
            }
            return Err("CPU W=4 cooperative kernel occupancy is 0".to_string());
        }
        // Default to max cooperative blocks (170 = 5 blocks/SM on RTX 2060 SUPER -> every stage fits in 1 wave!)
        let requested = std::env::var("LAINV_CUDA_BLOCKS")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(max_coop);
        let grid_blocks = max_coop.min(requested.max(1));

        let weights = CpuWeightsArg {
            ca_k_table: pack.ptr("ca_k_table")?,
            ca_v_table: pack.ptr("ca_v_table")?,

            w_bit_state: pack.ptr("w_bit_state")?,
            w_pos_lane: pack.ptr("w_pos_lane")?,
            w_ctrl_init: pack.ptr("w_ctrl_init")?,
            w_pc_bit: pack.ptr("w_pc_bit")?,
            w_pc_pos: pack.ptr("w_pc_pos")?,
            w_glob_init: pack.ptr("w_glob_init")?,

            reinj_bit_state: pack.ptr("reinj_bit_state")?,
            reinj_pos_lane: pack.ptr("reinj_pos_lane")?,
            reinj_ctrl: pack.ptr("reinj_ctrl")?,
            reinj_pc_bit: pack.ptr("reinj_pc_bit")?,
            reinj_pc_pos: pack.ptr("reinj_pc_pos")?,
            reinj_glob: pack.ptr("reinj_glob")?,

            loop_step_emb: pack.ptr("loop_step_emb")?,
            rope2d_cos: pack.ptr("rope2d_cos")?,
            rope2d_sin: pack.ptr("rope2d_sin")?,

            norm_ca_w: pack.ptr("sub0.norm_ca_w")?,
            norm_ca_b: pack.ptr("sub0.norm_ca_b")?,
            ca_q_w: pack.ptr("sub0.ca_q_w")?,
            ca_q_s: pack.opt_ptr("sub0.ca_q_s"),
            ca_q_b: pack.ptr("sub0.ca_q_b")?,
            ca_q_scale: pack.ptr("sub0.ca_q_scale")?,
            ca_o_w: pack.ptr("sub0.ca_o_w")?,
            ca_o_s: pack.opt_ptr("sub0.ca_o_s"),
            ca_o_b: pack.ptr("sub0.ca_o_b")?,

            norm_sa_w: [pack.ptr("sub0.norm_sa_w")?, pack.ptr("sub1.norm_sa_w")?],
            norm_sa_b: [pack.ptr("sub0.norm_sa_b")?, pack.ptr("sub1.norm_sa_b")?],
            sa_qkv_w: [pack.ptr("sub0.sa_qkv_w")?, pack.ptr("sub1.sa_qkv_w")?],
            sa_qkv_s: [pack.opt_ptr("sub0.sa_qkv_s"), pack.opt_ptr("sub1.sa_qkv_s")],
            sa_qkv_b: [pack.ptr("sub0.sa_qkv_b")?, pack.ptr("sub1.sa_qkv_b")?],
            sa_q_scale: [pack.ptr("sub0.sa_q_scale")?, pack.ptr("sub1.sa_q_scale")?],
            sa_k_norm_w: [pack.ptr("sub0.sa_k_norm_w")?, pack.ptr("sub1.sa_k_norm_w")?],
            sa_o_w: [pack.ptr("sub0.sa_o_w")?, pack.ptr("sub1.sa_o_w")?],
            sa_o_s: [pack.opt_ptr("sub0.sa_o_s"), pack.opt_ptr("sub1.sa_o_s")],
            sa_o_b: [pack.ptr("sub0.sa_o_b")?, pack.ptr("sub1.sa_o_b")?],

            norm_ffn_w: [pack.ptr("sub0.norm_ffn_w")?, pack.ptr("sub1.norm_ffn_w")?],
            norm_ffn_b: [pack.ptr("sub0.norm_ffn_b")?, pack.ptr("sub1.norm_ffn_b")?],
            w12_w: [pack.ptr("sub0.w12_w")?, pack.ptr("sub1.w12_w")?],
            w12_s: [pack.opt_ptr("sub0.w12_s"), pack.opt_ptr("sub1.w12_s")],
            w12_b: [pack.ptr("sub0.w12_b")?, pack.ptr("sub1.w12_b")?],
            w3_w: [pack.ptr("sub0.w3_w")?, pack.ptr("sub1.w3_w")?],
            w3_s: [pack.opt_ptr("sub0.w3_s"), pack.opt_ptr("sub1.w3_s")],
            w3_b: [pack.ptr("sub0.w3_b")?, pack.ptr("sub1.w3_b")?],

            final_norm_w: pack.ptr("final_norm_w")?,
            final_norm_b: pack.ptr("final_norm_b")?,
            bit_head_w: pack.ptr("bit_head_w")?,
            bit_head_b: pack.ptr("bit_head_b")?,
            commit_head_w: pack.ptr("commit_head_w")?,
            commit_head_b: pack.ptr("commit_head_b")?,
            rd_we_head_w: pack.ptr("rd_we_head_w")?,
            rd_we_head_b: pack.ptr("rd_we_head_b")?,
            mem_op_head_w: pack.ptr("mem_op_head_w")?,
            mem_op_head_b: pack.ptr("mem_op_head_b")?,
            next_pc_head_w: pack.ptr("next_pc_head_w")?,
            next_pc_head_b: pack.ptr("next_pc_head_b")?,
            halt_head_w: pack.ptr("halt_head_w")?,
            halt_head_b: pack.ptr("halt_head_b")?,
        };

        let align64 = |n: usize| (n + 63) & !63;
        let mut off = 0usize;
        let mut alloc = |sz: usize| {
            let cur = off;
            off += align64(sz);
            cur
        };

        let ca_k_off = alloc(CPU_INST_S * CPU_D * 2);
        let ca_v_off = alloc(CPU_INST_S * CPU_D * 2);
        let w_off = alloc(CPU_S_PAD * CPU_D * 4);
        let reinj_off = alloc(CPU_S * CPU_D * 2);
        let h_off = alloc(CPU_S_PAD * CPU_D * 2);
        let q_off = alloc(CPU_S * CPU_D * 4);
        let k_off = alloc(CPU_S * CPU_D * 2);
        let v_off = alloc(CPU_S * CPU_D * 2);
        let k_raw_off = alloc(CPU_S * CPU_D * 4);
        let act_off = alloc(CPU_S_PAD * CPU_FF * 2);
        let out_bf_off = alloc(128 * 4);
        let out_pc_off = alloc(32 * 4);
        let out_ctrl_off = alloc(16 * 4);
        let bar_count_off = alloc(64);
        let bar_gen_off = alloc(64);

        let scratch_dev = ctx.alloc_dev_zeroed(off)?;
        let scratch = CpuScratchArg {
            ca_k_f16: scratch_dev + ca_k_off as u64,
            ca_v_f16: scratch_dev + ca_v_off as u64,
            w_f32: scratch_dev + w_off as u64,
            reinj_f16: scratch_dev + reinj_off as u64,
            h_f16: scratch_dev + h_off as u64,
            q_f32: scratch_dev + q_off as u64,
            k_f16: scratch_dev + k_off as u64,
            v_f16: scratch_dev + v_off as u64,
            k_raw_f32: scratch_dev + k_raw_off as u64,
            act_f16: scratch_dev + act_off as u64,
            out_bit_flags: scratch_dev + out_bf_off as u64,
            out_pc_bits: scratch_dev + out_pc_off as u64,
            out_ctrl: scratch_dev + out_ctrl_off as u64,
            bar_count: scratch_dev + bar_count_off as u64,
            bar_gen: scratch_dev + bar_gen_off as u64,
        };
        let (out_host_ptr, out_dev_ptr) = ctx.alloc_mapped_host(std::mem::size_of::<CpuWindowOutRaw>())?;
        let quant_mode = pack.quant_mode;

        Ok(Self {
            ctx,
            _pack: pack,
            module,
            fn_exec,
            grid_blocks,
            weights,
            scratch,
            scratch_dev,
            out_host_ptr,
            out_dev_ptr,
            quant_mode,
            total_windows: 0,
        })
    }

    pub fn grid_blocks(&self) -> i32 {
        self.grid_blocks
    }
}

impl WindowBackend for LainVW4CudaEngine {
    fn execute(&mut self, req: &WindowRequest) -> Result<WindowResponse, String> {
        let mut w = self.weights;
        let mut s = self.scratch;
        let mut tb = self.grid_blocks;
        let mut inp = CpuWindowInputArg {
            pc_base: req.pc_base,
            insts: req.insts,
            rs1_vals: req.rs1_vals,
            rs2_vals: req.rs2_vals,
        };
        let mut out_ptr = self.out_dev_ptr;

        let mut params: [*mut c_void; 5] = [
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
            &mut inp as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
        ];

        unsafe {
            check_cu(
                (self.ctx.drv.cuLaunchCooperativeKernel)(
                    self.fn_exec,
                    self.grid_blocks as u32,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.ctx.stream,
                    params.as_mut_ptr(),
                ),
                "cuLaunchCooperativeKernel(cpu_w4_persistent_exec)",
            )?;
        }
        self.ctx.sync_stream()?;

        let raw: CpuWindowOutRaw = unsafe {
            std::ptr::read_volatile(self.out_host_ptr as *const CpuWindowOutRaw)
        };
        self.total_windows += 1;

        let mut resp = WindowResponse::default();
        for w_lane in 0..WINDOW_WIDTH {
            resp.alu_out[w_lane] = raw.alu_out[w_lane];
            resp.mem_wdata[w_lane] = raw.mem_wdata[w_lane];
            resp.commit[w_lane] = raw.commit[w_lane] != 0;
            resp.rd_we[w_lane] = raw.rd_we[w_lane] != 0;
            resp.mem_op[w_lane] = MemOp::from_u8(raw.mem_op[w_lane] as u8).unwrap_or(MemOp::None);
        }
        resp.next_pc = raw.next_pc;
        resp.halt = raw.halt != 0;
        Ok(resp)
    }
}

impl Drop for LainVW4CudaEngine {
    fn drop(&mut self) {
        self.ctx.free_mapped_host(self.out_host_ptr);
        self.ctx.free_dev(self.scratch_dev);
        unsafe {
            if !self.module.is_null() {
                let _ = (self.ctx.drv.cuModuleUnload)(self.module);
            }
        }
    }
}
