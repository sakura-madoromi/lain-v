//! Optimized Cooperative Persistent Kernel & GPU-Resident Multi-Window VM Engine
//! for Lain-V W=4 Superscalar RV32I CPU.
//!
//! Preserves original `LainVW4CudaEngine` (`cpu_w4.cu`) untouched so both engines can be
//! A/B benchmarked side-by-side with exact Shadow verification against `step_rv32i_window`.

use std::ffi::{CString, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use lainv_soc::mdu::{MduBackend, decode_rv32m, eval_rv32m_exact, is_rv32m_inst};
use lainv_soc::rv32i::{MemOp, rd_field};
use lainv_soc::soc::Soc;
use lainv_soc::superscalar::{
    WINDOW_WIDTH, WindowBackend, WindowMismatch, WindowRequest, WindowResponse, WindowRunOutcome,
    diff_window_response, disassemble_window, step_rv32i_window,
};
use serde::{Deserialize, Serialize};

use crate::ffi::{
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    CU_STREAM_CAPTURE_MODE_GLOBAL, CUdeviceptr, CUfunction, CUgraph, CUgraphExec, CUmodule,
    CudaContext, check_cu,
};
use crate::pack::{GpuWeightPack, QuantMode};

const CPU_W4_GPUVM_SRC: &str = include_str!("../kernels/cpu_w4_gpuvm.cu");

const CPU_S: usize = 172;
const CPU_S_PAD: usize = 192;
const CPU_INST_S: usize = 128;
const CPU_D: usize = 256;
const CPU_FF: usize = 688;

/// Switchable compile-time kernel optimization flags for exact A/B testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GpuKernelConfig {
    pub fast_i8_unpack: bool,
    pub w3_bk32: bool,
    pub gemm_dblbuf: bool,
    pub q_f16: bool,
    pub fused_ln: bool,
    pub fused_ln_ca: bool,
    pub fast_barrier: bool,
    /// 0 = BM32xBN32 (48 tiles), 1 = BM16xBN32 (88 tiles), 2 = BM32xBN16 (96 tiles),
    /// 3 = Split-K=2 (96 tiles), 4 = Split-K=3 (144 tiles)
    pub split_small: u8,
    /// 0 = default, 4 = `__launch_bounds__(128, 4)`, 5 = `__launch_bounds__(128, 5)`
    pub launch_bounds: u8,
    pub fast_silu: bool,
    pub sa_qkv_bal136: bool,
    pub attn_ldm: bool,
    pub grid_blocks_override: Option<i32>,
}

impl Default for GpuKernelConfig {
    fn default() -> Self {
        Self::baseline()
    }
}

impl GpuKernelConfig {
    pub fn baseline() -> Self {
        Self {
            fast_i8_unpack: false,
            w3_bk32: false,
            gemm_dblbuf: false,
            q_f16: false,
            fused_ln: false,
            fused_ln_ca: false,
            fast_barrier: false,
            split_small: 0,
            launch_bounds: 0,
            fast_silu: false,
            sa_qkv_bal136: false,
            attn_ldm: false,
            grid_blocks_override: None,
        }
    }

    /// Empirically tuned configuration from RTX 2060 SUPER ablation (`cuda_ab_ablate.json`).
    /// Drops `fused_ln`/`fused_ln_ca` (recomputing LN was ~400 us/win slower) and `lb5` (spill),
    /// keeps `w3_bk32 + dblbuf + q_f16 + fast_barrier + sk2 + lb4 + fast_silu + qkv136 + attn_ldm`
    /// (+ `fast_i8_unpack` for W8A16): 1.628 ms/win FP16 (1.23x), 1.570 ms/win W8A16 (1.18x), 0 mismatches.
    pub fn recommended(quant: QuantMode) -> Self {
        match quant {
            QuantMode::Fp16 => Self {
                fast_i8_unpack: false,
                w3_bk32: true,
                gemm_dblbuf: true,
                q_f16: true,
                fused_ln: false,
                fused_ln_ca: false,
                fast_barrier: true,
                split_small: 3, // sk2
                launch_bounds: 4,
                fast_silu: true,
                sa_qkv_bal136: true,
                attn_ldm: true,
                grid_blocks_override: None,
            },
            QuantMode::W8A16 => Self {
                fast_i8_unpack: true,
                w3_bk32: true,
                gemm_dblbuf: true,
                q_f16: true,
                fused_ln: false,
                fused_ln_ca: false,
                fast_barrier: true,
                split_small: 3, // sk2
                launch_bounds: 4,
                fast_silu: true,
                sa_qkv_bal136: true,
                attn_ldm: true,
                grid_blocks_override: None,
            },
        }
    }

    pub fn label(&self) -> String {
        let mut parts = Vec::new();
        if self.fast_i8_unpack {
            parts.push("i8");
        }
        if self.w3_bk32 {
            parts.push("w3bk32");
        }
        if self.gemm_dblbuf {
            parts.push("dblbuf");
        }
        if self.q_f16 {
            parts.push("qf16");
        }
        if self.fused_ln {
            parts.push("fln");
        }
        if self.fused_ln_ca {
            parts.push("flnca");
        }
        if self.fast_barrier {
            parts.push("fbar");
        }
        if self.split_small != 0 {
            parts.push(match self.split_small {
                1 => "bm16bn32",
                2 => "bm32bn16",
                3 => "sk2",
                4 => "sk3",
                _ => "sk?",
            });
        }
        if self.launch_bounds != 0 {
            parts.push(match self.launch_bounds {
                4 => "lb4",
                5 => "lb5",
                _ => "lb?",
            });
        }
        if self.fast_silu {
            parts.push("fsilu");
        }
        if self.sa_qkv_bal136 {
            parts.push("qkv136");
        }
        if self.attn_ldm {
            parts.push("ldm");
        }
        if parts.is_empty() {
            "baseline".to_string()
        } else {
            parts.join("+")
        }
    }

    fn nvrtc_options(&self, ctx: &CudaContext, quant: QuantMode) -> Vec<String> {
        let q = match quant {
            QuantMode::Fp16 => 0,
            QuantMode::W8A16 => 1,
        };
        vec![
            ctx.arch_flag(),
            "--std=c++17".to_string(),
            format!("-DQUANT_W8A16={q}"),
            format!("-DOPT_FAST_I8_UNPACK={}", u8::from(self.fast_i8_unpack)),
            format!("-DOPT_W3_BK32={}", u8::from(self.w3_bk32)),
            format!("-DOPT_GEMM_DBLBUF={}", u8::from(self.gemm_dblbuf)),
            format!("-DOPT_Q_F16={}", u8::from(self.q_f16)),
            format!("-DOPT_FUSED_LN={}", u8::from(self.fused_ln)),
            format!("-DOPT_FUSED_LN_CA={}", u8::from(self.fused_ln_ca)),
            format!("-DOPT_FAST_BARRIER={}", u8::from(self.fast_barrier)),
            format!("-DOPT_SPLIT_SMALL={}", self.split_small),
            format!("-DOPT_LAUNCH_BOUNDS={}", self.launch_bounds),
            format!("-DOPT_FAST_SILU={}", u8::from(self.fast_silu)),
            format!("-DOPT_SA_QKV_BAL136={}", u8::from(self.sa_qkv_bal136)),
            format!("-DOPT_ATTN_LDM={}", u8::from(self.attn_ldm)),
        ]
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct KernelStats {
    pub num_regs: i32,
    pub local_spill_bytes: i32,
    pub static_smem_bytes: i32,
    pub max_blocks_per_sm: i32,
    pub grid_blocks: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum GpuStopReason {
    Budget = 0,
    Halt = 1,
    Mdu = 2,
    MmioOrOob = 3,
    Misaligned = 4,
    Invalid = 5,
    BadCommit = 6,
}

impl GpuStopReason {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Budget,
            1 => Self::Halt,
            2 => Self::Mdu,
            3 => Self::MmioOrOob,
            4 => Self::Misaligned,
            5 => Self::Invalid,
            _ => Self::BadCommit,
        }
    }
}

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
struct CpuScratchV2Arg {
    ca_k_f16: CUdeviceptr,
    ca_v_f16: CUdeviceptr,
    w_f32: CUdeviceptr,
    reinj_f16: CUdeviceptr,
    h_f16: CUdeviceptr,
    q_buf: CUdeviceptr,
    k_f16: CUdeviceptr,
    v_f16: CUdeviceptr,
    act_f16: CUdeviceptr,
    out_bit_flags: CUdeviceptr,
    out_pc_bits: CUdeviceptr,
    out_ctrl: CUdeviceptr,
    min_margin_u: CUdeviceptr,
    bar_count: CUdeviceptr,
    bar_gen: CUdeviceptr,
    vm_stop_flag: CUdeviceptr,
    vm_inp_buf: CUdeviceptr,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CpuWindowInputArg {
    pc_base: u32,
    insts: [u32; 4],
    rs1_vals: [u32; 4],
    rs2_vals: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CpuWindowOutRaw {
    alu_out: [u32; 4],
    mem_wdata: [u32; 4],
    commit: [u32; 4],
    rd_we: [u32; 4],
    mem_op: [u32; 4],
    next_pc: u32,
    halt: u32,
    min_margin_bits: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuVmStateRaw {
    pub regs: [u32; 32],
    pub pc: u32,
    pub halted: u32,
    pub stop_reason: u32,
    pub windows_in_burst: u32,
    pub total_windows: u64,
    pub retired_insts: u64,
    pub min_margin_bits: u32,
    pub bad_addr: u32,
    pub bad_inst: u32,
    pub mdu_fence_lane: u32,
    pub _pad: [u32; 20],
}

impl Default for GpuVmStateRaw {
    fn default() -> Self {
        Self {
            regs: [0; 32],
            pc: 0,
            halted: 0,
            stop_reason: 0,
            windows_in_burst: 0,
            total_windows: 0,
            retired_insts: 0,
            min_margin_bits: 0x7F7F_FFFF,
            bad_addr: 0,
            bad_inst: 0,
            mdu_fence_lane: 4,
            _pad: [0; 20],
        }
    }
}

/// Compact 112-byte per-window trace record written into GPU memory during a burst
/// for full host-side Shadow verification against `step_rv32i_window`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct WindowTrace {
    pub pc_base: u32,
    pub insts: [u32; 4],
    pub rs1_vals: [u32; 4],
    pub rs2_vals: [u32; 4],
    pub alu_out: [u32; 4],
    pub mem_wdata: [u32; 4],
    pub next_pc: u32,
    pub packed_ctrl: u32,
    pub mem_rdata: u32,
    pub win_margin_bits: u32,
    pub retired_in_win: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl WindowTrace {
    pub fn to_request(&self) -> WindowRequest {
        WindowRequest {
            pc_base: self.pc_base,
            insts: self.insts,
            rs1_vals: self.rs1_vals,
            rs2_vals: self.rs2_vals,
        }
    }

    pub fn to_response(&self) -> WindowResponse {
        let mut resp = WindowResponse::default();
        for w in 0..WINDOW_WIDTH {
            resp.alu_out[w] = self.alu_out[w];
            resp.mem_wdata[w] = self.mem_wdata[w];
            resp.commit[w] = ((self.packed_ctrl >> w) & 1) != 0;
            resp.rd_we[w] = ((self.packed_ctrl >> (4 + w)) & 1) != 0;
            let mop = ((self.packed_ctrl >> (8 + w * 4)) & 0xF) as u8;
            resp.mem_op[w] = MemOp::from_u8(mop).unwrap_or(MemOp::None);
        }
        resp.next_pc = self.next_pc;
        resp.halt = ((self.packed_ctrl >> 24) & 1) != 0;
        resp
    }

    pub fn win_min_margin(&self) -> Option<f32> {
        if self.win_margin_bits == 0x7F7F_FFFF {
            None
        } else {
            Some(f32::from_bits(self.win_margin_bits))
        }
    }
}

pub struct BurstOutcome {
    pub windows_executed: usize,
    pub retired_insts: u64,
    pub stop_reason: GpuStopReason,
    pub halted: bool,
    pub pc: u32,
    pub bad_addr: u32,
    pub bad_inst: u32,
    pub min_margin: Option<f32>,
    pub shadow_mismatches: usize,
    pub first_mismatch: Option<WindowMismatch>,
    pub traces: Vec<WindowTrace>,
}

struct CachedGraph {
    max_windows: i32,
    record_trace: i32,
    track_margin: i32,
    exec: CUgraphExec,
}

impl Drop for CachedGraph {
    fn drop(&mut self) {}
}

pub struct GpuResidentVmEngine {
    ctx: Arc<CudaContext>,
    _pack: GpuWeightPack,
    module: CUmodule,
    fn_single: CUfunction,
    fn_single_buf: CUfunction,
    fn_burst: CUfunction,
    config: GpuKernelConfig,
    single_stats: KernelStats,
    burst_stats: KernelStats,
    weights: CpuWeightsArg,
    scratch: CpuScratchV2Arg,
    scratch_dev: CUdeviceptr,
    ram_dev: CUdeviceptr,
    ram_size: usize,
    vm_state_dev: CUdeviceptr,
    trace_dev: CUdeviceptr,
    trace_cap: usize,
    trace_host_buf: Vec<u8>,
    inp_host_ptr: *mut u8,
    inp_dev_ptr: CUdeviceptr,
    out_host_ptr: *mut u8,
    out_dev_ptr: CUdeviceptr,
    single_graph: Option<CUgraphExec>,
    burst_graph: Option<CachedGraph>,
    pub quant_mode: QuantMode,
    pub total_windows: u64,
    pub last_min_margin: Option<f32>,
}

fn load_func(ctx: &CudaContext, module: CUmodule, name: &str) -> Result<CUfunction, String> {
    let cname = CString::new(name).map_err(|e| format!("invalid func name {name}: {e}"))?;
    unsafe {
        let mut func: CUfunction = ptr::null_mut();
        check_cu(
            (ctx.drv.cuModuleGetFunction)(&mut func, module, cname.as_ptr()),
            &format!("cuModuleGetFunction({name})"),
        )?;
        Ok(func)
    }
}

fn configure_and_query_func(
    ctx: &CudaContext,
    func: CUfunction,
    grid_override: Option<i32>,
    label: &str,
) -> Result<KernelStats, String> {
    // Allow Turing sm_75 to favor shared memory (up to 64 KB/SM) when double-buffering needs ~60 KB for 4 blocks/SM
    unsafe {
        let _ = (ctx.drv.cuFuncSetAttribute)(
            func,
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            100,
        );
    }
    let num_regs = ctx.func_attr(func, CU_FUNC_ATTRIBUTE_NUM_REGS)?;
    let local_spill_bytes = ctx.func_attr(func, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
    let static_smem_bytes = ctx.func_attr(func, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
    let mut max_bpsm: i32 = 0;
    unsafe {
        check_cu(
            (ctx.drv.cuOccupancyMaxActiveBlocksPerMultiprocessor)(&mut max_bpsm, func, 128, 0),
            &format!("cuOccupancyMaxActiveBlocksPerMultiprocessor({label})"),
        )?;
    }
    let max_coop = max_bpsm * ctx.sm_count;
    if max_coop < 1 {
        return Err(format!("Cooperative kernel occupancy is 0 for {label}"));
    }
    let env_blocks = std::env::var("LAINV_CUDA_BLOCKS")
        .ok()
        .and_then(|s| s.parse::<i32>().ok());
    let requested = grid_override.or(env_blocks).unwrap_or(max_coop);
    let grid_blocks = max_coop.min(requested.max(1));
    Ok(KernelStats {
        num_regs,
        local_spill_bytes,
        static_smem_bytes,
        max_blocks_per_sm: max_bpsm,
        grid_blocks,
    })
}

fn build_weights_arg(pack: &GpuWeightPack) -> Result<CpuWeightsArg, String> {
    Ok(CpuWeightsArg {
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
    })
}

fn read_bytes_struct<T: Copy>(bytes: &[u8]) -> T {
    debug_assert!(bytes.len() >= std::mem::size_of::<T>());
    unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const T) }
}

fn as_bytes<T>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(val as *const T as *const u8, std::mem::size_of::<T>()) }
}

fn decode_raw_response(raw: &CpuWindowOutRaw) -> WindowResponse {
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
    resp
}

impl GpuResidentVmEngine {
    pub fn load(
        ctx: Arc<CudaContext>,
        pack_path: impl AsRef<Path>,
        config: GpuKernelConfig,
        ram_size: usize,
        max_burst_windows: usize,
    ) -> Result<Self, String> {
        ctx.make_current()?;
        if !ctx.cooperative_launch {
            return Err(format!(
                "Device {} does not support cooperative kernel launches",
                ctx.device_name
            ));
        }

        let pack = GpuWeightPack::load_file(ctx.clone(), pack_path, b"LAINVW4\0")?;
        let opts = config.nvrtc_options(&ctx, pack.quant_mode);
        let ptx = ctx.nvrtc.compile_ptx_cached("cpu_w4_gpuvm", CPU_W4_GPUVM_SRC, &opts)?;
        let (module, fn_single) = ctx.load_module_and_func(&ptx, "cpu_w4_v2_single_exec")?;
        let fn_single_buf = match load_func(&ctx, module, "cpu_w4_v2_single_buf_exec") {
            Ok(f) => f,
            Err(e) => {
                unsafe {
                    let _ = (ctx.drv.cuModuleUnload)(module);
                }
                return Err(e);
            }
        };
        let fn_burst = match load_func(&ctx, module, "cpu_w4_gpuvm_burst_exec") {
            Ok(f) => f,
            Err(e) => {
                unsafe {
                    let _ = (ctx.drv.cuModuleUnload)(module);
                }
                return Err(e);
            }
        };

        let single_stats =
            match configure_and_query_func(&ctx, fn_single, config.grid_blocks_override, "single") {
                Ok(s) => s,
                Err(e) => {
                    unsafe {
                        let _ = (ctx.drv.cuModuleUnload)(module);
                    }
                    return Err(e);
                }
            };
        let burst_stats =
            match configure_and_query_func(&ctx, fn_burst, config.grid_blocks_override, "burst") {
                Ok(s) => s,
                Err(e) => {
                    unsafe {
                        let _ = (ctx.drv.cuModuleUnload)(module);
                    }
                    return Err(e);
                }
            };
        // Also apply carveout to fn_single_buf
        unsafe {
            let _ = (ctx.drv.cuFuncSetAttribute)(
                fn_single_buf,
                CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                100,
            );
        }

        let weights = build_weights_arg(&pack)?;

        // 128-byte alignment eliminates cache-line false sharing on bar_count / bar_gen / vm_stop_flag
        let align128 = |n: usize| (n + 127) & !127;
        let mut off = 0usize;
        let mut alloc = |sz: usize| {
            let cur = off;
            off += align128(sz);
            cur
        };

        let ca_k_off = alloc(CPU_INST_S * CPU_D * 2);
        let ca_v_off = alloc(CPU_INST_S * CPU_D * 2);
        let w_off = alloc(CPU_S_PAD * CPU_D * 4);
        let reinj_off = alloc(CPU_S * CPU_D * 2);
        let h_off = alloc(CPU_S_PAD * CPU_D * 2);
        let q_bytes = if config.q_f16 {
            CPU_S * CPU_D * 2
        } else {
            CPU_S * CPU_D * 4
        };
        let q_off = alloc(q_bytes);
        let k_off = alloc(CPU_S * CPU_D * 2);
        let v_off = alloc(CPU_S * CPU_D * 2);
        let act_off = alloc(CPU_S_PAD * CPU_FF * 2);
        let out_bf_off = alloc(128 * 4);
        let out_pc_off = alloc(32 * 4);
        let out_ctrl_off = alloc(16 * 4);
        let min_margin_off = alloc(16);
        let bar_count_off = alloc(128);
        let bar_gen_off = alloc(128);
        let vm_stop_off = alloc(128);
        let vm_inp_off = alloc(128);

        let scratch_dev = ctx.alloc_dev_zeroed(off)?;
        let scratch = CpuScratchV2Arg {
            ca_k_f16: scratch_dev + ca_k_off as u64,
            ca_v_f16: scratch_dev + ca_v_off as u64,
            w_f32: scratch_dev + w_off as u64,
            reinj_f16: scratch_dev + reinj_off as u64,
            h_f16: scratch_dev + h_off as u64,
            q_buf: scratch_dev + q_off as u64,
            k_f16: scratch_dev + k_off as u64,
            v_f16: scratch_dev + v_off as u64,
            act_f16: scratch_dev + act_off as u64,
            out_bit_flags: scratch_dev + out_bf_off as u64,
            out_pc_bits: scratch_dev + out_pc_off as u64,
            out_ctrl: scratch_dev + out_ctrl_off as u64,
            min_margin_u: scratch_dev + min_margin_off as u64,
            bar_count: scratch_dev + bar_count_off as u64,
            bar_gen: scratch_dev + bar_gen_off as u64,
            vm_stop_flag: scratch_dev + vm_stop_off as u64,
            vm_inp_buf: scratch_dev + vm_inp_off as u64,
        };

        let ram_alloc = ram_size.max(64);
        let ram_dev = ctx.alloc_dev_zeroed(ram_alloc)?;
        let vm_state_dev = ctx.alloc_dev_zeroed(std::mem::size_of::<GpuVmStateRaw>())?;
        let trace_cap = max_burst_windows.max(1);
        let trace_bytes = trace_cap * std::mem::size_of::<WindowTrace>();
        let trace_dev = ctx.alloc_dev_zeroed(trace_bytes)?;
        let (inp_host_ptr, inp_dev_ptr) =
            ctx.alloc_mapped_host(std::mem::size_of::<CpuWindowInputArg>())?;
        let (out_host_ptr, out_dev_ptr) =
            ctx.alloc_mapped_host(std::mem::size_of::<CpuWindowOutRaw>())?;
        let quant_mode = pack.quant_mode;

        Ok(Self {
            ctx,
            _pack: pack,
            module,
            fn_single,
            fn_single_buf,
            fn_burst,
            config,
            single_stats,
            burst_stats,
            weights,
            scratch,
            scratch_dev,
            ram_dev,
            ram_size,
            vm_state_dev,
            trace_dev,
            trace_cap,
            trace_host_buf: vec![0u8; trace_bytes],
            inp_host_ptr,
            inp_dev_ptr,
            out_host_ptr,
            out_dev_ptr,
            single_graph: None,
            burst_graph: None,
            quant_mode,
            total_windows: 0,
            last_min_margin: None,
        })
    }

    pub fn load_recommended(
        ctx: Arc<CudaContext>,
        pack_path: impl AsRef<Path>,
        ram_size: usize,
        max_burst_windows: usize,
    ) -> Result<Self, String> {
        let tmp_pack = GpuWeightPack::load_file(ctx.clone(), &pack_path, b"LAINVW4\0")?;
        let cfg = GpuKernelConfig::recommended(tmp_pack.quant_mode);
        drop(tmp_pack);
        Self::load(ctx, pack_path, cfg, ram_size, max_burst_windows)
    }

    pub fn config(&self) -> GpuKernelConfig {
        self.config
    }

    pub fn single_stats(&self) -> KernelStats {
        self.single_stats
    }

    pub fn burst_stats(&self) -> KernelStats {
        self.burst_stats
    }

    pub fn grid_blocks(&self) -> i32 {
        self.single_stats.grid_blocks
    }

    pub fn last_min_margin(&self) -> Option<f32> {
        self.last_min_margin
    }

    pub fn sync_from_soc(&mut self, soc: &Soc) -> Result<(), String> {
        if soc.ram.len() > self.ram_size {
            return Err(format!(
                "SoC RAM ({} B) exceeds GPU-resident buffer ({} B)",
                soc.ram.len(),
                self.ram_size
            ));
        }
        let mut st = GpuVmStateRaw::default();
        st.regs = soc.regs;
        st.regs[0] = 0;
        st.pc = soc.pc;
        st.halted = u32::from(soc.halted);
        st.total_windows = self.total_windows;
        st.retired_insts = soc.cycles as u64;
        self.ctx.memcpy_htod(self.vm_state_dev, as_bytes(&st))?;
        self.ctx.memcpy_htod(self.ram_dev, &soc.ram)?;
        Ok(())
    }

    pub fn sync_regs_from_soc(&mut self, soc: &Soc) -> Result<(), String> {
        let mut st = GpuVmStateRaw::default();
        st.regs = soc.regs;
        st.regs[0] = 0;
        st.pc = soc.pc;
        st.halted = u32::from(soc.halted);
        st.total_windows = self.total_windows;
        st.retired_insts = soc.cycles as u64;
        self.ctx.memcpy_htod(self.vm_state_dev, as_bytes(&st))
    }

    pub fn read_vm_state(&self) -> Result<GpuVmStateRaw, String> {
        let mut buf = [0u8; std::mem::size_of::<GpuVmStateRaw>()];
        self.ctx.memcpy_dtoh(&mut buf, self.vm_state_dev)?;
        Ok(read_bytes_struct::<GpuVmStateRaw>(&buf))
    }

    pub fn sync_to_soc(&mut self, soc: &mut Soc) -> Result<GpuVmStateRaw, String> {
        let st = self.read_vm_state()?;
        let copy_len = soc.ram.len().min(self.ram_size);
        self.ctx.memcpy_dtoh(&mut soc.ram[..copy_len], self.ram_dev)?;
        soc.regs = st.regs;
        soc.regs[0] = 0;
        soc.pc = st.pc;
        soc.halted = st.halted != 0;
        Ok(st)
    }

    /// Execute up to `max_windows` consecutive RV32I windows inside a single persistent CUDA kernel launch.
    pub fn run_burst(
        &mut self,
        max_windows: usize,
        record_trace: bool,
        shadow_verify: bool,
        track_margin: bool,
    ) -> Result<BurstOutcome, String> {
        self.run_burst_inner(max_windows, record_trace, shadow_verify, track_margin, false)
    }

    /// Same as `run_burst`, but captures & replays the cooperative kernel launch via a CUDA Graph.
    pub fn run_burst_cuda_graph(
        &mut self,
        max_windows: usize,
        record_trace: bool,
        shadow_verify: bool,
        track_margin: bool,
    ) -> Result<BurstOutcome, String> {
        self.run_burst_inner(max_windows, record_trace, shadow_verify, track_margin, true)
    }

    fn run_burst_inner(
        &mut self,
        max_windows: usize,
        record_trace: bool,
        shadow_verify: bool,
        track_margin: bool,
        use_graph: bool,
    ) -> Result<BurstOutcome, String> {
        let want_trace = record_trace || shadow_verify;
        let capped_k = max_windows.min(self.trace_cap).max(1) as i32;
        let rec_i: i32 = i32::from(want_trace);
        let mrg_i: i32 = i32::from(track_margin);

        if use_graph {
            let need_capture = match &self.burst_graph {
                Some(g) => {
                    g.max_windows != capped_k
                        || g.record_trace != rec_i
                        || g.track_margin != mrg_i
                }
                None => true,
            };
            if need_capture {
                if let Some(old) = self.burst_graph.take() {
                    unsafe {
                        let _ = (self.ctx.drv.cuGraphExecDestroy)(old.exec);
                    }
                }
                let exec = self.capture_burst_graph(capped_k, rec_i, mrg_i)?;
                self.burst_graph = Some(CachedGraph {
                    max_windows: capped_k,
                    record_trace: rec_i,
                    track_margin: mrg_i,
                    exec,
                });
            }
            let exec = self.burst_graph.as_ref().unwrap().exec;
            unsafe {
                check_cu(
                    (self.ctx.drv.cuGraphLaunch)(exec, self.ctx.stream),
                    "cuGraphLaunch(cpu_w4_gpuvm_burst_exec)",
                )?;
            }
        } else {
            let mut w = self.weights;
            let mut s = self.scratch;
            let mut tb = self.burst_stats.grid_blocks;
            let mut st_ptr = self.vm_state_dev;
            let mut ram_ptr = self.ram_dev;
            let mut ram_sz = self.ram_size as u32;
            let mut mw = capped_k;
            let mut rec = rec_i;
            let mut mrg = mrg_i;
            let mut tr_ptr = self.trace_dev;
            let mut params: [*mut c_void; 10] = [
                &mut w as *mut _ as *mut c_void,
                &mut s as *mut _ as *mut c_void,
                &mut tb as *mut _ as *mut c_void,
                &mut st_ptr as *mut _ as *mut c_void,
                &mut ram_ptr as *mut _ as *mut c_void,
                &mut ram_sz as *mut _ as *mut c_void,
                &mut mw as *mut _ as *mut c_void,
                &mut rec as *mut _ as *mut c_void,
                &mut mrg as *mut _ as *mut c_void,
                &mut tr_ptr as *mut _ as *mut c_void,
            ];
            unsafe {
                check_cu(
                    (self.ctx.drv.cuLaunchCooperativeKernel)(
                        self.fn_burst,
                        self.burst_stats.grid_blocks as u32,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        self.ctx.stream,
                        params.as_mut_ptr(),
                    ),
                    "cuLaunchCooperativeKernel(cpu_w4_gpuvm_burst_exec)",
                )?;
            }
        }
        self.ctx.sync_stream()?;

        let st = self.read_vm_state()?;
        let win_count = st.windows_in_burst as usize;
        self.total_windows += win_count as u64;
        let min_margin = if track_margin && st.min_margin_bits != 0x7F7F_FFFF {
            let m = f32::from_bits(st.min_margin_bits);
            self.last_min_margin = Some(match self.last_min_margin {
                Some(prev) => prev.min(m),
                None => m,
            });
            Some(m)
        } else {
            None
        };

        let mut traces = Vec::new();
        let mut shadow_mismatches = 0usize;
        let mut first_mismatch = None;

        if want_trace && win_count > 0 {
            let rec_sz = std::mem::size_of::<WindowTrace>();
            let nbytes = win_count * rec_sz;
            self.ctx
                .memcpy_dtoh(&mut self.trace_host_buf[..nbytes], self.trace_dev)?;
            if record_trace {
                traces.reserve(win_count);
            }
            for i in 0..win_count {
                let tr = read_bytes_struct::<WindowTrace>(
                    &self.trace_host_buf[i * rec_sz..(i + 1) * rec_sz],
                );
                if shadow_verify {
                    let req = tr.to_request();
                    let pred = tr.to_response();
                    match step_rv32i_window(&req) {
                        Ok(ref_out) => {
                            let diffs = diff_window_response(&pred, &ref_out);
                            if !diffs.is_empty() {
                                shadow_mismatches += 1;
                                if first_mismatch.is_none() {
                                    first_mismatch = Some(WindowMismatch {
                                        window_idx: i,
                                        pc_base: req.pc_base,
                                        insts: req.insts,
                                        disasms: disassemble_window(&req),
                                        rs1_vals: req.rs1_vals,
                                        rs2_vals: req.rs2_vals,
                                        diffs,
                                    });
                                }
                            }
                        }
                        Err(e) => {
                            shadow_mismatches += 1;
                            if first_mismatch.is_none() {
                                first_mismatch = Some(WindowMismatch {
                                    window_idx: i,
                                    pc_base: req.pc_base,
                                    insts: req.insts,
                                    disasms: disassemble_window(&req),
                                    rs1_vals: req.rs1_vals,
                                    rs2_vals: req.rs2_vals,
                                    diffs: vec![format!("illegal shadow inst: {e}")],
                                });
                            }
                        }
                    }
                }
                if record_trace {
                    traces.push(tr);
                }
            }
        }

        Ok(BurstOutcome {
            windows_executed: win_count,
            retired_insts: st.retired_insts,
            stop_reason: GpuStopReason::from_u32(st.stop_reason),
            halted: st.halted != 0,
            pc: st.pc,
            bad_addr: st.bad_addr,
            bad_inst: st.bad_inst,
            min_margin,
            shadow_mismatches,
            first_mismatch,
            traces,
        })
    }

    fn capture_burst_graph(
        &self,
        max_windows: i32,
        rec_i: i32,
        mrg_i: i32,
    ) -> Result<CUgraphExec, String> {
        let mut w = self.weights;
        let mut s = self.scratch;
        let mut tb = self.burst_stats.grid_blocks;
        let mut st_ptr = self.vm_state_dev;
        let mut ram_ptr = self.ram_dev;
        let mut ram_sz = self.ram_size as u32;
        let mut mw = max_windows;
        let mut rec = rec_i;
        let mut mrg = mrg_i;
        let mut tr_ptr = self.trace_dev;
        let mut params: [*mut c_void; 10] = [
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
            &mut st_ptr as *mut _ as *mut c_void,
            &mut ram_ptr as *mut _ as *mut c_void,
            &mut ram_sz as *mut _ as *mut c_void,
            &mut mw as *mut _ as *mut c_void,
            &mut rec as *mut _ as *mut c_void,
            &mut mrg as *mut _ as *mut c_void,
            &mut tr_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.ctx.drv.cuStreamBeginCapture_v2)(
                    self.ctx.stream,
                    CU_STREAM_CAPTURE_MODE_GLOBAL,
                ),
                "cuStreamBeginCapture_v2(burst)",
            )?;
            let lr = (self.ctx.drv.cuLaunchCooperativeKernel)(
                self.fn_burst,
                self.burst_stats.grid_blocks as u32,
                1,
                1,
                128,
                1,
                1,
                0,
                self.ctx.stream,
                params.as_mut_ptr(),
            );
            let mut graph: CUgraph = ptr::null_mut();
            let er = (self.ctx.drv.cuStreamEndCapture)(self.ctx.stream, &mut graph);
            check_cu(lr, "cuLaunchCooperativeKernel(capture burst)")?;
            check_cu(er, "cuStreamEndCapture(burst)")?;
            let mut exec: CUgraphExec = ptr::null_mut();
            let ir = (self.ctx.drv.cuGraphInstantiateWithFlags)(&mut exec, graph, 0);
            let _ = (self.ctx.drv.cuGraphDestroy)(graph);
            check_cu(ir, "cuGraphInstantiateWithFlags(burst)")?;
            Ok(exec)
        }
    }

    fn ensure_single_graph(&mut self) -> Result<CUgraphExec, String> {
        if let Some(exec) = self.single_graph {
            return Ok(exec);
        }
        let mut w = self.weights;
        let mut s = self.scratch;
        let mut tb = self.single_stats.grid_blocks;
        let mut inp_ptr = self.inp_dev_ptr;
        let mut out_ptr = self.out_dev_ptr;
        let mut params: [*mut c_void; 5] = [
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
            &mut inp_ptr as *mut _ as *mut c_void,
            &mut out_ptr as *mut _ as *mut c_void,
        ];
        unsafe {
            check_cu(
                (self.ctx.drv.cuStreamBeginCapture_v2)(
                    self.ctx.stream,
                    CU_STREAM_CAPTURE_MODE_GLOBAL,
                ),
                "cuStreamBeginCapture_v2(single)",
            )?;
            let lr = (self.ctx.drv.cuLaunchCooperativeKernel)(
                self.fn_single_buf,
                self.single_stats.grid_blocks as u32,
                1,
                1,
                128,
                1,
                1,
                0,
                self.ctx.stream,
                params.as_mut_ptr(),
            );
            let mut graph: CUgraph = ptr::null_mut();
            let er = (self.ctx.drv.cuStreamEndCapture)(self.ctx.stream, &mut graph);
            check_cu(lr, "cuLaunchCooperativeKernel(capture single)")?;
            check_cu(er, "cuStreamEndCapture(single)")?;
            let mut exec: CUgraphExec = ptr::null_mut();
            let ir = (self.ctx.drv.cuGraphInstantiateWithFlags)(&mut exec, graph, 0);
            let _ = (self.ctx.drv.cuGraphDestroy)(graph);
            check_cu(ir, "cuGraphInstantiateWithFlags(single)")?;
            self.single_graph = Some(exec);
            Ok(exec)
        }
    }

    /// Execute one window via cached CUDA Graph replay (mapped host input/output, zero re-capture).
    pub fn execute_cuda_graph(&mut self, req: &WindowRequest) -> Result<WindowResponse, String> {
        let exec = self.ensure_single_graph()?;
        let inp = CpuWindowInputArg {
            pc_base: req.pc_base,
            insts: req.insts,
            rs1_vals: req.rs1_vals,
            rs2_vals: req.rs2_vals,
        };
        unsafe {
            std::ptr::write_volatile(self.inp_host_ptr as *mut CpuWindowInputArg, inp);
            check_cu(
                (self.ctx.drv.cuGraphLaunch)(exec, self.ctx.stream),
                "cuGraphLaunch(cpu_w4_v2_single_buf_exec)",
            )?;
        }
        self.ctx.sync_stream()?;
        let raw =
            unsafe { std::ptr::read_volatile(self.out_host_ptr as *const CpuWindowOutRaw) };
        self.total_windows += 1;
        Ok(decode_raw_response(&raw))
    }

    /// Full end-to-end SoC execution loop powered by GPU-resident multi-window bursts.
    ///
    /// - Runs up to `burst_k` consecutive RV32I windows per CUDA launch.
    /// - Only exits back to the Rust host on HALT, MDU, MMIO (UART/NIC/Timer/etc.), misaligned/OOB, or budget.
    /// - When `shadow_check` is true, copies back the burst's compact `WindowTrace` buffer once per burst
    ///   and verifies EVERY window against `step_rv32i_window`.
    pub fn run_soc<M: MduBackend>(
        &mut self,
        soc: &mut Soc,
        mdu: &mut M,
        max_windows: usize,
        burst_k: usize,
        shadow_check: bool,
        stop_on_mismatch: bool,
        track_margin: bool,
        use_cuda_graph: bool,
    ) -> Result<(WindowRunOutcome, u64), String> {
        let mut windows = 0usize;
        let mut cpu_windows = 0usize;
        let mut mdu_ops = 0usize;
        let mut mismatches = 0usize;
        let mut first_mismatch: Option<WindowMismatch> = None;
        let mut runtime_error: Option<String> = None;
        let mut gpu_launches = 0u64;
        self.last_min_margin = None;

        self.sync_from_soc(soc)?;

        while !soc.halted && (max_windows == 0 || windows < max_windows) {
            let rem = if max_windows == 0 {
                burst_k
            } else {
                burst_k.min(max_windows - windows)
            };
            let bo = self.run_burst_inner(rem, false, shadow_check, track_margin, use_cuda_graph)?;
            gpu_launches += 1;

            windows += bo.windows_executed;
            cpu_windows += bo.windows_executed;
            soc.windows_executed += bo.windows_executed as u64;
            soc.cycles = bo.retired_insts as usize;

            if bo.shadow_mismatches > 0 {
                mismatches += bo.shadow_mismatches;
                if first_mismatch.is_none() {
                    first_mismatch = bo.first_mismatch.map(|mut m| {
                        m.window_idx += windows.saturating_sub(bo.windows_executed);
                        m
                    });
                }
                if stop_on_mismatch {
                    let _ = self.sync_to_soc(soc)?;
                    break;
                }
            }

            match bo.stop_reason {
                GpuStopReason::Budget => {
                    continue;
                }
                GpuStopReason::Halt => {
                    let _ = self.sync_to_soc(soc)?;
                    break;
                }
                GpuStopReason::Mdu
                | GpuStopReason::MmioOrOob
                | GpuStopReason::Misaligned
                | GpuStopReason::Invalid
                | GpuStopReason::BadCommit => {
                    // Download exact GPU architectural state so host handles the 1 trap/MMIO/MDU window cleanly.
                    // Note: we sync RAM too only when handling a host window that may read/write RAM.
                    let _ = self.sync_to_soc(soc)?;
                    if max_windows != 0 && windows >= max_windows {
                        break;
                    }
                    let req = match soc.fetch_window() {
                        Ok(r) => r,
                        Err(e) => {
                            runtime_error = Some(format!("fetch_window at {windows}: {e}"));
                            mismatches += 1;
                            break;
                        }
                    };
                    if let Some(mdu_op) = decode_rv32m(req.insts[0]) {
                        let pred_val = match mdu.execute_mdu(mdu_op as u8, req.rs1_vals[0], req.rs2_vals[0]) {
                            Ok(v) => v,
                            Err(e) => {
                                runtime_error = Some(format!("MDU failed at {windows}: {e}"));
                                mismatches += 1;
                                break;
                            }
                        };
                        let rd = rd_field(req.insts[0]);
                        let mut pred = WindowResponse::default();
                        pred.alu_out[0] = pred_val;
                        pred.alu_out_valid[0] = true;
                        pred.commit[0] = true;
                        pred.rd_we[0] = rd != 0;
                        pred.op_kinds[0] = 40 + (mdu_op as u8);
                        pred.next_pc = req.pc_base.wrapping_add(4);
                        let mut diffs = Vec::new();
                        if shadow_check {
                            let ref_val = eval_rv32m_exact(mdu_op, req.rs1_vals[0], req.rs2_vals[0]);
                            if pred_val != ref_val {
                                diffs.push(format!(
                                    "lane[0].mdu_{}: pred=0x{:08x} ref=0x{:08x}",
                                    mdu_op.name(),
                                    pred_val,
                                    ref_val
                                ));
                                mismatches += 1;
                                if first_mismatch.is_none() {
                                    first_mismatch = Some(WindowMismatch {
                                        window_idx: windows,
                                        pc_base: req.pc_base,
                                        insts: req.insts,
                                        disasms: disassemble_window(&req),
                                        rs1_vals: req.rs1_vals,
                                        rs2_vals: req.rs2_vals,
                                        diffs: diffs.clone(),
                                    });
                                }
                                if stop_on_mismatch {
                                    break;
                                }
                            }
                        }
                        if let Err(e) = soc.commit_window(windows, &req, &pred, diffs, false) {
                            runtime_error = Some(format!("commit MDU window {windows}: {e}"));
                            mismatches += 1;
                            break;
                        }
                        mdu_ops += 1;
                        soc.mdu_ops_executed += 1;
                        windows += 1;
                        soc.windows_executed += 1;
                        self.sync_from_soc(soc)?;
                        continue;
                    }

                    // Otherwise execute the single MMIO/edge window through our GPU neural core!
                    let mdu_fence_lane = (1..WINDOW_WIDTH).find(|&w| is_rv32m_inst(req.insts[w]));
                    let exec_req = if let Some(m) = mdu_fence_lane {
                        let mut masked = req;
                        for w in m..WINDOW_WIDTH {
                            masked.insts[w] = 0x0000_0013;
                            masked.rs1_vals[w] = 0;
                            masked.rs2_vals[w] = 0;
                        }
                        masked
                    } else {
                        req
                    };
                    let mut pred = self.execute(&exec_req)?;
                    gpu_launches += 1;
                    let mut diffs = Vec::new();
                    if shadow_check {
                        match step_rv32i_window(&exec_req) {
                            Ok(ref_out) => {
                                diffs = diff_window_response(&pred, &ref_out);
                                if !diffs.is_empty() {
                                    mismatches += 1;
                                    if first_mismatch.is_none() {
                                        first_mismatch = Some(WindowMismatch {
                                            window_idx: windows,
                                            pc_base: exec_req.pc_base,
                                            insts: exec_req.insts,
                                            disasms: disassemble_window(&exec_req),
                                            rs1_vals: exec_req.rs1_vals,
                                            rs2_vals: exec_req.rs2_vals,
                                            diffs: diffs.clone(),
                                        });
                                    }
                                    if stop_on_mismatch {
                                        break;
                                    }
                                }
                            }
                            Err(e) => {
                                runtime_error = Some(format!(
                                    "illegal instruction at window {windows} (pc=0x{:08x}): {e}",
                                    exec_req.pc_base
                                ));
                                mismatches += 1;
                                break;
                            }
                        }
                    }
                    if let Some(m) = mdu_fence_lane {
                        if pred.commit[m] {
                            for w in m..WINDOW_WIDTH {
                                pred.commit[w] = false;
                                pred.rd_we[w] = false;
                                pred.mem_op[w] = MemOp::None;
                            }
                            pred.halt = false;
                            pred.next_pc = req.pc_base.wrapping_add((m as u32) * 4);
                        }
                    }
                    if let Err(e) = soc.commit_window(windows, &exec_req, &pred, diffs, false) {
                        runtime_error = Some(format!("commit MMIO/edge window {windows}: {e}"));
                        mismatches += 1;
                        break;
                    }
                    cpu_windows += 1;
                    windows += 1;
                    soc.windows_executed += 1;
                    // Push updated RAM+regs+pc back before resuming GPU burst
                    self.sync_from_soc(soc)?;
                }
            }
        }

        let _ = self.sync_to_soc(soc)?;

        let ipc = if windows > 0 {
            (soc.cycles as f64) / (windows as f64)
        } else {
            0.0
        };
        Ok((
            WindowRunOutcome {
                windows,
                cpu_windows,
                mdu_ops,
                retired_insts: soc.cycles,
                ipc,
                halted: soc.halted,
                final_pc: soc.pc,
                regs: soc.regs,
                uart_output: soc.uart_text(),
                shadow_mismatches: mismatches,
                first_mismatch,
                runtime_error,
            },
            gpu_launches,
        ))
    }
}

impl WindowBackend for GpuResidentVmEngine {
    fn execute(&mut self, req: &WindowRequest) -> Result<WindowResponse, String> {
        let mut w = self.weights;
        let mut s = self.scratch;
        let mut tb = self.single_stats.grid_blocks;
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
                    self.fn_single,
                    self.single_stats.grid_blocks as u32,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.ctx.stream,
                    params.as_mut_ptr(),
                ),
                "cuLaunchCooperativeKernel(cpu_w4_v2_single_exec)",
            )?;
        }
        self.ctx.sync_stream()?;

        let raw =
            unsafe { std::ptr::read_volatile(self.out_host_ptr as *const CpuWindowOutRaw) };
        self.total_windows += 1;
        Ok(decode_raw_response(&raw))
    }
}

impl Drop for GpuResidentVmEngine {
    fn drop(&mut self) {
        unsafe {
            if let Some(exec) = self.single_graph.take() {
                let _ = (self.ctx.drv.cuGraphExecDestroy)(exec);
            }
            if let Some(g) = self.burst_graph.take() {
                let _ = (self.ctx.drv.cuGraphExecDestroy)(g.exec);
            }
        }
        self.ctx.free_mapped_host(self.out_host_ptr);
        self.ctx.free_mapped_host(self.inp_host_ptr);
        self.ctx.free_dev(self.trace_dev);
        self.ctx.free_dev(self.vm_state_dev);
        self.ctx.free_dev(self.ram_dev);
        self.ctx.free_dev(self.scratch_dev);
        unsafe {
            if !self.module.is_null() {
                let _ = (self.ctx.drv.cuModuleUnload)(self.module);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_window_trace_size_and_decoding() {
        assert_eq!(std::mem::size_of::<WindowTrace>(), 112);
        assert_eq!(std::mem::size_of::<GpuVmStateRaw>(), 256);

        let mut tr = WindowTrace::default();
        tr.pc_base = 0x100;
        tr.insts = [0x0000_0013, 0x0000_0013, 0x0000_0013, 0x0010_0073];
        tr.alu_out = [1, 2, 3, 4];
        tr.mem_wdata = [10, 20, 30, 40];
        tr.next_pc = 0x110;
        // commit=[T,T,T,F]=0b0111, rd_we=[T,F,T,F]=0b0101, mem_op=[None, Lw(3), Sw(8), None], halt=1
        tr.packed_ctrl = 0b0111 | (0b0101 << 4) | (3 << 12) | (8 << 16) | (1 << 24);
        tr.win_margin_bits = 0.75f32.to_bits();

        let resp = tr.to_response();
        assert_eq!(resp.commit, [true, true, true, false]);
        assert_eq!(resp.rd_we, [true, false, true, false]);
        assert_eq!(
            resp.mem_op,
            [MemOp::None, MemOp::Lw, MemOp::Sw, MemOp::None]
        );
        assert_eq!(resp.alu_out, [1, 2, 3, 4]);
        assert_eq!(resp.mem_wdata, [10, 20, 30, 40]);
        assert_eq!(resp.next_pc, 0x110);
        assert!(resp.halt);
        assert_eq!(tr.win_min_margin(), Some(0.75));
    }

    #[test]
    fn test_config_nvrtc_options() {
        let cfg = GpuKernelConfig::baseline();
        assert_eq!(cfg.label(), "baseline");
        let rec = GpuKernelConfig::recommended(QuantMode::W8A16);
        assert!(rec.fast_i8_unpack);
        assert!(rec.w3_bk32);
        assert!(rec.gemm_dblbuf);
    }

    #[test]
    fn test_stop_reason_mapping() {
        assert_eq!(GpuStopReason::from_u32(0), GpuStopReason::Budget);
        assert_eq!(GpuStopReason::from_u32(1), GpuStopReason::Halt);
        assert_eq!(GpuStopReason::from_u32(2), GpuStopReason::Mdu);
        assert_eq!(GpuStopReason::from_u32(3), GpuStopReason::MmioOrOob);
        assert_eq!(GpuStopReason::from_u32(4), GpuStopReason::Misaligned);
        assert_eq!(GpuStopReason::from_u32(5), GpuStopReason::Invalid);
        assert_eq!(GpuStopReason::from_u32(99), GpuStopReason::BadCommit);
    }
}
