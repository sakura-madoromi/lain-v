//! Native CUDA Cooperative Persistent Megakernel host wrapper for Lain-V Radix-4 Neural MDU.

use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use lainv_soc::MduBackend;

use crate::ffi::{CUdeviceptr, CUfunction, CUmodule, CudaContext, check_cu};
use crate::pack::{GpuWeightPack, QuantMode};

const MDU_KERNEL_SRC: &str = include_str!("../kernels/mdu_radix4.cu");
const MDU_S: usize = 34;
const MDU_S_PAD: usize = 48;
const MDU_D: usize = 128;
const MDU_FF: usize = 352;

#[repr(C)]
#[derive(Clone, Copy)]
struct MduWeightsArg {
    bit_triplet_emb: CUdeviceptr,
    bit_pos_baked: CUdeviceptr,
    ctrl_slot_emb: CUdeviceptr,
    phase_emb: CUdeviceptr,
    funct3_emb: CUdeviceptr,
    flags_emb: CUdeviceptr,
    loop_emb: CUdeviceptr,
    rope_cos: CUdeviceptr,
    rope_sin: CUdeviceptr,

    norm1_w: [CUdeviceptr; 2],
    qkv_w: [CUdeviceptr; 2],
    qkv_s: [CUdeviceptr; 2],
    qkv_b: [CUdeviceptr; 2],
    q_scale: [CUdeviceptr; 2],
    k_norm_w: [CUdeviceptr; 2],
    o_w: [CUdeviceptr; 2],
    o_s: [CUdeviceptr; 2],
    o_b: [CUdeviceptr; 2],
    norm2_w: [CUdeviceptr; 2],
    w12_w: [CUdeviceptr; 2],
    w12_s: [CUdeviceptr; 2],
    w12_b: [CUdeviceptr; 2],
    w3_w: [CUdeviceptr; 2],
    w3_s: [CUdeviceptr; 2],
    w3_b: [CUdeviceptr; 2],

    final_norm_w: CUdeviceptr,
    head_hi_w: CUdeviceptr,
    head_hi_b: CUdeviceptr,
    head_lo_w: CUdeviceptr,
    head_lo_b: CUdeviceptr,
    head_b_w: CUdeviceptr,
    head_b_b: CUdeviceptr,
    head_fl_w: CUdeviceptr,
    head_fl_b: CUdeviceptr,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MduScratchArg {
    x_f32: CUdeviceptr,
    h_f16: CUdeviceptr,
    q_f32: CUdeviceptr,
    k_f32: CUdeviceptr,
    v_f32: CUdeviceptr,
    act_f16: CUdeviceptr,
    out_bits: CUdeviceptr,
    bar_count: CUdeviceptr,
    bar_gen: CUdeviceptr,
}

pub struct LainVMduCudaEngine {
    ctx: Arc<CudaContext>,
    _pack: GpuWeightPack,
    module: CUmodule,
    fn_exec: CUfunction,
    fn_debug: CUfunction,
    grid_blocks: i32,
    weights: MduWeightsArg,
    scratch: MduScratchArg,
    scratch_dev: CUdeviceptr,
    out_host_ptr: *mut u8,
    out_dev_ptr: CUdeviceptr,
    pub quant_mode: QuantMode,
    pub enable_skip_zero: bool,
    pub total_ops: u64,
    pub total_cycles: u64,
}

impl LainVMduCudaEngine {
    pub fn load(
        ctx: Arc<CudaContext>,
        pack_path: impl AsRef<Path>,
        enable_skip_zero: bool,
    ) -> Result<Self, String> {
        ctx.make_current()?;
        if !ctx.cooperative_launch {
            return Err(format!(
                "Device {} does not support cooperative kernel launches",
                ctx.device_name
            ));
        }

        let pack = GpuWeightPack::load_file(ctx.clone(), pack_path, b"LAINVMDU")?;
        let q_define = match pack.quant_mode {
            QuantMode::Fp16 => "-DQUANT_W8A16=0",
            QuantMode::W8A16 => "-DQUANT_W8A16=1",
        };
        let opts = vec![ctx.arch_flag(), q_define.to_string(), "--std=c++17".to_string()];
        let ptx = ctx.nvrtc.compile_ptx_cached("mdu_radix4", MDU_KERNEL_SRC, &opts)?;
        let (module, fn_exec) = ctx.load_module_and_func(&ptx, "mdu_persistent_exec")?;
        let fn_debug = unsafe {
            let cname = std::ffi::CString::new("mdu_single_step_debug").unwrap();
            let mut f: CUfunction = std::ptr::null_mut();
            check_cu(
                (ctx.drv.cuModuleGetFunction)(&mut f, module, cname.as_ptr()),
                "cuModuleGetFunction(mdu_single_step_debug)",
            )?;
            f
        };

        let mut max_bpsm: i32 = 0;
        unsafe {
            check_cu(
                (ctx.drv.cuOccupancyMaxActiveBlocksPerMultiprocessor)(
                    &mut max_bpsm,
                    fn_exec,
                    128,
                    0,
                ),
                "cuOccupancyMaxActiveBlocksPerMultiprocessor(mdu)",
            )?;
        }
        let max_coop = max_bpsm * ctx.sm_count;
        if max_coop < 1 {
            unsafe {
                let _ = (ctx.drv.cuModuleUnload)(module);
            }
            return Err("MDU cooperative kernel occupancy is 0".to_string());
        }
        // 36 QKV tiles & 33 W12 tiles -> 36 blocks fits every single stage in 1 wave with minimal barrier contention!
        let grid_blocks = max_coop.min(36);

        let weights = MduWeightsArg {
            bit_triplet_emb: pack.ptr("bit_triplet_emb")?,
            bit_pos_baked: pack.ptr("bit_pos_baked")?,
            ctrl_slot_emb: pack.ptr("ctrl_slot_emb")?,
            phase_emb: pack.ptr("phase_emb")?,
            funct3_emb: pack.ptr("funct3_emb")?,
            flags_emb: pack.ptr("flags_emb")?,
            loop_emb: pack.ptr("loop_emb")?,
            rope_cos: pack.ptr("rope_cos")?,
            rope_sin: pack.ptr("rope_sin")?,

            norm1_w: [pack.ptr("body0.norm1_w")?, pack.ptr("body1.norm1_w")?],
            qkv_w: [pack.ptr("body0.qkv_w")?, pack.ptr("body1.qkv_w")?],
            qkv_s: [pack.opt_ptr("body0.qkv_s"), pack.opt_ptr("body1.qkv_s")],
            qkv_b: [pack.ptr("body0.qkv_b")?, pack.ptr("body1.qkv_b")?],
            q_scale: [pack.ptr("body0.q_scale")?, pack.ptr("body1.q_scale")?],
            k_norm_w: [pack.ptr("body0.k_norm_w")?, pack.ptr("body1.k_norm_w")?],
            o_w: [pack.ptr("body0.o_w")?, pack.ptr("body1.o_w")?],
            o_s: [pack.opt_ptr("body0.o_s"), pack.opt_ptr("body1.o_s")],
            o_b: [pack.ptr("body0.o_b")?, pack.ptr("body1.o_b")?],
            norm2_w: [pack.ptr("body0.norm2_w")?, pack.ptr("body1.norm2_w")?],
            w12_w: [pack.ptr("body0.w12_w")?, pack.ptr("body1.w12_w")?],
            w12_s: [pack.opt_ptr("body0.w12_s"), pack.opt_ptr("body1.w12_s")],
            w12_b: [pack.ptr("body0.w12_b")?, pack.ptr("body1.w12_b")?],
            w3_w: [pack.ptr("body0.w3_w")?, pack.ptr("body1.w3_w")?],
            w3_s: [pack.opt_ptr("body0.w3_s"), pack.opt_ptr("body1.w3_s")],
            w3_b: [pack.ptr("body0.w3_b")?, pack.ptr("body1.w3_b")?],

            final_norm_w: pack.ptr("final_norm_w")?,
            head_hi_w: pack.ptr("head_hi_w")?,
            head_hi_b: pack.ptr("head_hi_b")?,
            head_lo_w: pack.ptr("head_lo_w")?,
            head_lo_b: pack.ptr("head_lo_b")?,
            head_b_w: pack.ptr("head_b_w")?,
            head_b_b: pack.ptr("head_b_b")?,
            head_fl_w: pack.ptr("head_fl_w")?,
            head_fl_b: pack.ptr("head_fl_b")?,
        };

        // Single zeroed scratch allocation (all 64-byte aligned, ~80 KB total -> 100% L2-resident!)
        let align64 = |n: usize| (n + 63) & !63;
        let x_bytes = align64(MDU_S_PAD * MDU_D * 4);
        let h_bytes = align64(MDU_S_PAD * MDU_D * 2);
        let qkv_bytes = align64(MDU_S_PAD * MDU_D * 2);
        let act_bytes = align64(MDU_S_PAD * MDU_FF * 2);
        let bits_bytes = align64(MDU_S * 4);

        let mut off = 0usize;
        let x_off = off; off += x_bytes;
        let h_off = off; off += h_bytes;
        let q_off = off; off += qkv_bytes;
        let k_off = off; off += qkv_bytes;
        let v_off = off; off += qkv_bytes;
        let act_off = off; off += act_bytes;
        let bits_off = off; off += bits_bytes;
        let bar_count_off = off; off += 64;
        let bar_gen_off = off; off += 64;

        let scratch_dev = ctx.alloc_dev_zeroed(off)?;
        let scratch = MduScratchArg {
            x_f32: scratch_dev + x_off as u64,
            h_f16: scratch_dev + h_off as u64,
            q_f32: scratch_dev + q_off as u64,
            k_f32: scratch_dev + k_off as u64,
            v_f32: scratch_dev + v_off as u64,
            act_f16: scratch_dev + act_off as u64,
            out_bits: scratch_dev + bits_off as u64,
            bar_count: scratch_dev + bar_count_off as u64,
            bar_gen: scratch_dev + bar_gen_off as u64,
        };
        let (out_host_ptr, out_dev_ptr) = ctx.alloc_mapped_host(64)?;
        let quant_mode = pack.quant_mode;

        Ok(Self {
            ctx,
            _pack: pack,
            module,
            fn_exec,
            fn_debug,
            grid_blocks,
            weights,
            scratch,
            scratch_dev,
            out_host_ptr,
            out_dev_ptr,
            quant_mode,
            enable_skip_zero,
            total_ops: 0,
            total_cycles: 0,
        })
    }

    pub fn execute_raw(&mut self, funct3: u8, rs1: u32, rs2: u32) -> Result<(u32, u32), String> {
        let mut w = self.weights;
        let mut s = self.scratch;
        let mut tb = self.grid_blocks;
        let mut f3 = (funct3 & 7) as u32;
        let mut a = rs1;
        let mut b = rs2;
        let mut skip = if self.enable_skip_zero { 1u32 } else { 0u32 };
        let mut out_ptr = self.out_dev_ptr;

        let mut params: [*mut c_void; 8] = [
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
            &mut f3 as *mut _ as *mut c_void,
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut skip as *mut _ as *mut c_void,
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
                "cuLaunchCooperativeKernel(mdu_persistent_exec)",
            )?;
        }
        self.ctx.sync_stream()?;

        let (res, cycles) = unsafe {
            let p = self.out_host_ptr as *const u32;
            (std::ptr::read_volatile(p), std::ptr::read_volatile(p.add(1)))
        };
        self.total_ops += 1;
        self.total_cycles += cycles as u64;
        Ok((res, cycles))
    }

    /// Run a single MDU cycle and return the 98 FP32 logits `[hi(32), lo(32), b(32), fl(2)]`
    /// for numerical alignment verification against PyTorch.
    pub fn debug_single_step(
        &mut self,
        phase: u8,
        funct3: u8,
        acc_hi: u32,
        acc_lo: u32,
        op_b: u32,
        flags: u8,
    ) -> Result<[f32; 98], String> {
        let dev_out = self.ctx.alloc_dev_zeroed(98 * 4)?;
        let mut w = self.weights;
        let mut s = self.scratch;
        let mut tb = self.grid_blocks;
        let mut ph = phase as u32;
        let mut f3 = (funct3 & 7) as u32;
        let mut hi = acc_hi;
        let mut lo = acc_lo;
        let mut ob = op_b;
        let mut fl = flags as u32;
        let mut out_p = dev_out;

        let mut params: [*mut c_void; 10] = [
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
            &mut f3 as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut lo as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut fl as *mut _ as *mut c_void,
            &mut out_p as *mut _ as *mut c_void,
        ];

        let launch_res = unsafe {
            check_cu(
                (self.ctx.drv.cuLaunchCooperativeKernel)(
                    self.fn_debug,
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
                "cuLaunchCooperativeKernel(mdu_single_step_debug)",
            )
        };
        if let Err(e) = launch_res {
            self.ctx.free_dev(dev_out);
            return Err(e);
        }
        let sync_res = self.ctx.sync_stream();
        let mut buf = [0u8; 98 * 4];
        let copy_res = if sync_res.is_ok() {
            self.ctx.memcpy_dtoh(&mut buf, dev_out)
        } else {
            Ok(())
        };
        self.ctx.free_dev(dev_out);
        sync_res?;
        copy_res?;

        let mut logits = [0.0f32; 98];
        for i in 0..98 {
            logits[i] = f32::from_le_bytes(buf[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        Ok(logits)
    }
}

impl MduBackend for LainVMduCudaEngine {
    fn execute_mdu(&mut self, funct3: u8, rs1: u32, rs2: u32) -> Result<u32, String> {
        let (res, _) = self.execute_raw(funct3, rs1, rs2)?;
        Ok(res)
    }
}

impl Drop for LainVMduCudaEngine {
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
