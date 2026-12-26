//! Micro-profiler for baseline `cpu_w4.cu` (does not modify `cpu_w4.cu`).
//! Injects `clock64()` timing around every stage in an in-memory copy of the kernel source,
//! reports PTX/cubin register counts, occupancy, pure GPU event time, host round-trip overhead,
//! isolated `grid_sync()` cost, and per-stage microsecond breakdown.

use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use lainv_cuda::ffi::{
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_NUM_REGS,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, CUdeviceptr, CUevent, CudaContext, check_cu,
};
use lainv_cuda::{GpuWeightPack, QuantMode};
use lainv_soc::Soc;

const CPU_W4_SRC: &str = include_str!("../kernels/cpu_w4.cu");

const CPU_S: usize = 172;
const CPU_S_PAD: usize = 192;
const CPU_INST_S: usize = 128;
const CPU_D: usize = 256;
const CPU_FF: usize = 688;

// Stage IDs:
// 0: stage0_init (tables + embeddings)
// 1: stage0_sync
// 2: ln_ca (reinj + loop_emb + norm_ca)
// 3: ln_ca_sync
// 4: ca_q
// 5: ca_q_sync
// 6: ca_attn
// 7: ca_attn_sync
// 8: ca_o
// 9: ca_o_sync
// 10: ln_sa
// 11: ln_sa_sync
// 12: sa_qkv
// 13: sa_qkv_sync
// 14: sa_attn
// 15: sa_attn_sync
// 16: sa_o
// 17: sa_o_sync
// 18: ln_ffn
// 19: ln_ffn_sync
// 20: w12
// 21: w12_sync
// 22: w3
// 23: w3_sync
// 24: stage2_heads
// 25: stage2_sync
// 26: stage2_ballot
// 27: total_kernel
const NUM_STAGES: usize = 28;
const STAGE_NAMES: [&str; NUM_STAGES] = [
    "stage0_init",
    "stage0_sync",
    "ln_ca",
    "ln_ca_sync",
    "ca_q",
    "ca_q_sync",
    "ca_attn",
    "ca_attn_sync",
    "ca_o",
    "ca_o_sync",
    "ln_sa",
    "ln_sa_sync",
    "sa_qkv",
    "sa_qkv_sync",
    "sa_attn",
    "sa_attn_sync",
    "sa_o",
    "sa_o_sync",
    "ln_ffn",
    "ln_ffn_sync",
    "w12",
    "w12_sync",
    "w3",
    "w3_sync",
    "stage2_heads",
    "stage2_sync",
    "stage2_ballot",
    "total_kernel",
];

fn instrument_cpu_w4() -> String {
    let mut s = CPU_W4_SRC.to_string();

    let replace_once = |src: &mut String, needle: &str, repl: &str| {
        let count = src.matches(needle).count();
        assert_eq!(count, 1, "Expected 1 match for `{needle}`, got {count}");
        *src = src.replacen(needle, repl, 1);
    };

    replace_once(
        &mut s,
        "CpuWindowOut* out_host_mapped\n) {",
        "CpuWindowOut* out_host_mapped,\n    unsigned long long* prof_out\n) {",
    );
    replace_once(
        &mut s,
        "    // Stage 0: Zero-GEMM Table Lookup Init",
        "    unsigned long long _t0 = 0, _t1 = 0, _t_start = 0;\n\
         if (bid == 0 && tid == 0) { _t_start = clock64(); _t0 = _t_start; }\n\
         // Stage 0: Zero-GEMM Table Lookup Init",
    );
    replace_once(
        &mut s,
        "    grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\n    // =========================================================================\n    // Stage 1:",
        "    if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[0] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[1] += _t1 - _t0; _t0 = _t1; }\n\n    // =========================================================================\n    // Stage 1:",
    );
    replace_once(
        &mut s,
        "            warp_layernorm_256_to_f16(xr, W.norm_ca_w, W.norm_ca_b, S.h_f16 + s * CPU_D, lane);\n        }\n        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "            warp_layernorm_256_to_f16(xr, W.norm_ca_w, W.norm_ca_b, S.h_f16 + s * CPU_D, lane);\n        }\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[2] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[3] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "                S.q_f32[r1 * CPU_D + c2] = e2 + bc2; S.q_f32[r1 * CPU_D + c3] = e3 + bc3;\n            }\n        }\n        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "                S.q_f32[r1 * CPU_D + c2] = e2 + bc2; S.q_f32[r1 * CPU_D + c3] = e3 + bc3;\n            }\n        }\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[4] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[5] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "        block_tc_flash_attn<CPU_INST_S, true>(\n            smem, S.q_f32, W.ca_q_scale, S.ca_k_f16, S.ca_v_f16, S.h_f16, bid, total_blocks, tid, warp, lane, gid, tid_m\n        );\n        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "        block_tc_flash_attn<CPU_INST_S, true>(\n            smem, S.q_f32, W.ca_q_scale, S.ca_k_f16, S.ca_v_f16, S.h_f16, bid, total_blocks, tid, warp, lane, gid, tid_m\n        );\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[6] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[7] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "        block_gemm_256x256_add_res(\n            sA, sB0, S.h_f16, W.ca_o_w, W.ca_o_s, W.ca_o_b, S.w_f32, bid, total_blocks, tid, warp, gid, tid_m\n        );\n        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "        block_gemm_256x256_add_res(\n            sA, sB0, S.h_f16, W.ca_o_w, W.ca_o_s, W.ca_o_b, S.w_f32, bid, total_blocks, tid, warp, gid, tid_m\n        );\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[8] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[9] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "                    S.w_f32 + s * CPU_D, W.norm_sa_w[l], W.norm_sa_b[l], S.h_f16 + s * CPU_D, lane\n                );\n            }\n            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "                    S.w_f32 + s * CPU_D, W.norm_sa_w[l], W.norm_sa_b[l], S.h_f16 + s * CPU_D, lane\n                );\n            }\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[10] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[11] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "                        v_u32[r1 * (CPU_D >> 1) + lh2] = pack_f2_to_h2(e2, e3);\n                    }\n                }\n            }\n            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "                        v_u32[r1 * (CPU_D >> 1) + lh2] = pack_f2_to_h2(e2, e3);\n                    }\n                }\n            }\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[12] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[13] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "            block_tc_flash_attn<CPU_S, false>(\n                smem, S.q_f32, nullptr, S.k_f16, S.v_f16, S.h_f16, bid, total_blocks, tid, warp, lane, gid, tid_m\n            );\n            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "            block_tc_flash_attn<CPU_S, false>(\n                smem, S.q_f32, nullptr, S.k_f16, S.v_f16, S.h_f16, bid, total_blocks, tid, warp, lane, gid, tid_m\n            );\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[14] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[15] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "            block_gemm_256x256_add_res(\n                sA, sB0, S.h_f16, W.sa_o_w[l], W.sa_o_s[l], W.sa_o_b[l], S.w_f32, bid, total_blocks, tid, warp, gid, tid_m\n            );\n            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "            block_gemm_256x256_add_res(\n                sA, sB0, S.h_f16, W.sa_o_w[l], W.sa_o_s[l], W.sa_o_b[l], S.w_f32, bid, total_blocks, tid, warp, gid, tid_m\n            );\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[16] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[17] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "                    S.w_f32 + s * CPU_D, W.norm_ffn_w[l], W.norm_ffn_b[l], S.h_f16 + s * CPU_D, lane\n                );\n            }\n            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "                    S.w_f32 + s * CPU_D, W.norm_ffn_w[l], W.norm_ffn_b[l], S.h_f16 + s * CPU_D, lane\n                );\n            }\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[18] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[19] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "                    if (r1 < CPU_S) dst_act[r1 * (CPU_FF >> 1) + ch2] = pack_f2_to_h2(\n                        (g6 / (1.0f + __expf(-g6))) * u6,\n                        (g7 / (1.0f + __expf(-g7))) * u7\n                    );\n                }\n            }\n            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "                    if (r1 < CPU_S) dst_act[r1 * (CPU_FF >> 1) + ch2] = pack_f2_to_h2(\n                        (g6 / (1.0f + __expf(-g6))) * u6,\n                        (g7 / (1.0f + __expf(-g7))) * u7\n                    );\n                }\n            }\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[20] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[21] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "            block_gemm_688x256_add_res(\n                sA, sB0, S.act_f16, W.w3_w[l], W.w3_s[l], W.w3_b[l], S.w_f32, bid, total_blocks, tid, warp, gid, tid_m\n            );\n            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "            block_gemm_688x256_add_res(\n                sA, sB0, S.act_f16, W.w3_w[l], W.w3_s[l], W.w3_b[l], S.w_f32, bid, total_blocks, tid, warp, gid, tid_m\n            );\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[22] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[23] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "                S.out_ctrl[12] = (l_halt > 0.0f) ? 1u : 0u;\n            }\n        }\n    }\n    grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);",
        "                S.out_ctrl[12] = (l_halt > 0.0f) ? 1u : 0u;\n            }\n        }\n    }\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[24] += _t1 - _t0; _t0 = _t1; }\n\
         grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[25] += _t1 - _t0; _t0 = _t1; }",
    );
    replace_once(
        &mut s,
        "        if (lane == 0) {\n            out_host_mapped->next_pc = npc;\n            out_host_mapped->halt = S.out_ctrl[12];\n        }\n    }\n}",
        "        if (lane == 0) {\n            out_host_mapped->next_pc = npc;\n            out_host_mapped->halt = S.out_ctrl[12];\n        }\n    }\n\
         if (bid == 0 && tid == 0) { _t1 = clock64(); prof_out[26] += _t1 - _t0; prof_out[27] += _t1 - _t_start; }\n}",
    );

    // Also add pure grid_sync microbenchmark kernel
    s.push_str(
        "\nextern \"C\" __global__ void bench_grid_sync_only(int* bar_count, unsigned long long* bar_gen, int total_blocks, int iters, unsigned long long* out_clk) {\n\
         unsigned long long local_gen;\n\
         asm volatile(\"ld.acquire.gpu.u64 %0, [%1];\" : \"=l\"(local_gen) : \"l\"(bar_gen));\n\
         grid_sync(bar_count, bar_gen, &local_gen, total_blocks);\n\
         unsigned long long t0 = (blockIdx.x == 0 && threadIdx.x == 0) ? clock64() : 0;\n\
         for (int i = 0; i < iters; ++i) {\n\
             grid_sync(bar_count, bar_gen, &local_gen, total_blocks);\n\
         }\n\
         if (blockIdx.x == 0 && threadIdx.x == 0) { *out_clk = clock64() - t0; }\n\
         }\n",
    );

    s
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

fn profile_pack(ctx: &Arc<CudaContext>, pack_path: &str, elf_path: &str, n_iters: usize) {
    let pack = GpuWeightPack::load_file(ctx.clone(), pack_path, b"LAINVW4\0").unwrap();
    let q_define = match pack.quant_mode {
        QuantMode::Fp16 => "-DQUANT_W8A16=0",
        QuantMode::W8A16 => "-DQUANT_W8A16=1",
    };
    let inst_src = instrument_cpu_w4();
    let opts = vec![ctx.arch_flag(), q_define.to_string(), "--std=c++17".to_string()];
    let ptx = ctx.nvrtc.compile_ptx("cpu_w4_prof", &inst_src, &opts).unwrap();
    let (module, fn_exec) = ctx.load_module_and_func(&ptx, "cpu_w4_persistent_exec").unwrap();
    let (_, fn_sync_only) = ctx.load_module_and_func(&ptx, "bench_grid_sync_only").unwrap();

    // Also inspect uninstrumented cpu_w4.cu attrs
    let ptx_raw = ctx.nvrtc.compile_ptx_cached("cpu_w4", CPU_W4_SRC, &opts).unwrap();
    let (mod_raw, fn_raw) = ctx.load_module_and_func(&ptx_raw, "cpu_w4_persistent_exec").unwrap();
    let num_regs = ctx.func_attr(fn_raw, CU_FUNC_ATTRIBUTE_NUM_REGS).unwrap();
    let local_bytes = ctx.func_attr(fn_raw, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES).unwrap();
    let smem_bytes = ctx.func_attr(fn_raw, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES).unwrap();
    let mut max_bpsm = 0i32;
    unsafe {
        check_cu(
            (ctx.drv.cuOccupancyMaxActiveBlocksPerMultiprocessor)(&mut max_bpsm, fn_raw, 128, 0),
            "occ",
        )
        .unwrap();
    }
    let grid = max_bpsm * ctx.sm_count;
    println!("\n=== PROFILE {:?} ({pack_path}) ===", pack.quant_mode);
    println!(
        "raw cpu_w4 attrs: regs={num_regs} local_spill={local_bytes}B static_smem={smem_bytes}B max_bpsm={max_bpsm} grid={grid} (sm_count={} l2={}KB clock={}MHz)",
        ctx.sm_count,
        ctx.l2_cache_bytes / 1024,
        ctx.clock_rate_khz / 1000
    );

    let mut weights = CpuWeightsArg {
        ca_k_table: pack.ptr("ca_k_table").unwrap(),
        ca_v_table: pack.ptr("ca_v_table").unwrap(),
        w_bit_state: pack.ptr("w_bit_state").unwrap(),
        w_pos_lane: pack.ptr("w_pos_lane").unwrap(),
        w_ctrl_init: pack.ptr("w_ctrl_init").unwrap(),
        w_pc_bit: pack.ptr("w_pc_bit").unwrap(),
        w_pc_pos: pack.ptr("w_pc_pos").unwrap(),
        w_glob_init: pack.ptr("w_glob_init").unwrap(),
        reinj_bit_state: pack.ptr("reinj_bit_state").unwrap(),
        reinj_pos_lane: pack.ptr("reinj_pos_lane").unwrap(),
        reinj_ctrl: pack.ptr("reinj_ctrl").unwrap(),
        reinj_pc_bit: pack.ptr("reinj_pc_bit").unwrap(),
        reinj_pc_pos: pack.ptr("reinj_pc_pos").unwrap(),
        reinj_glob: pack.ptr("reinj_glob").unwrap(),
        loop_step_emb: pack.ptr("loop_step_emb").unwrap(),
        rope2d_cos: pack.ptr("rope2d_cos").unwrap(),
        rope2d_sin: pack.ptr("rope2d_sin").unwrap(),
        norm_ca_w: pack.ptr("sub0.norm_ca_w").unwrap(),
        norm_ca_b: pack.ptr("sub0.norm_ca_b").unwrap(),
        ca_q_w: pack.ptr("sub0.ca_q_w").unwrap(),
        ca_q_s: pack.opt_ptr("sub0.ca_q_s"),
        ca_q_b: pack.ptr("sub0.ca_q_b").unwrap(),
        ca_q_scale: pack.ptr("sub0.ca_q_scale").unwrap(),
        ca_o_w: pack.ptr("sub0.ca_o_w").unwrap(),
        ca_o_s: pack.opt_ptr("sub0.ca_o_s"),
        ca_o_b: pack.ptr("sub0.ca_o_b").unwrap(),
        norm_sa_w: [pack.ptr("sub0.norm_sa_w").unwrap(), pack.ptr("sub1.norm_sa_w").unwrap()],
        norm_sa_b: [pack.ptr("sub0.norm_sa_b").unwrap(), pack.ptr("sub1.norm_sa_b").unwrap()],
        sa_qkv_w: [pack.ptr("sub0.sa_qkv_w").unwrap(), pack.ptr("sub1.sa_qkv_w").unwrap()],
        sa_qkv_s: [pack.opt_ptr("sub0.sa_qkv_s"), pack.opt_ptr("sub1.sa_qkv_s")],
        sa_qkv_b: [pack.ptr("sub0.sa_qkv_b").unwrap(), pack.ptr("sub1.sa_qkv_b").unwrap()],
        sa_q_scale: [pack.ptr("sub0.sa_q_scale").unwrap(), pack.ptr("sub1.sa_q_scale").unwrap()],
        sa_k_norm_w: [pack.ptr("sub0.sa_k_norm_w").unwrap(), pack.ptr("sub1.sa_k_norm_w").unwrap()],
        sa_o_w: [pack.ptr("sub0.sa_o_w").unwrap(), pack.ptr("sub1.sa_o_w").unwrap()],
        sa_o_s: [pack.opt_ptr("sub0.sa_o_s"), pack.opt_ptr("sub1.sa_o_s")],
        sa_o_b: [pack.ptr("sub0.sa_o_b").unwrap(), pack.ptr("sub1.sa_o_b").unwrap()],
        norm_ffn_w: [pack.ptr("sub0.norm_ffn_w").unwrap(), pack.ptr("sub1.norm_ffn_w").unwrap()],
        norm_ffn_b: [pack.ptr("sub0.norm_ffn_b").unwrap(), pack.ptr("sub1.norm_ffn_b").unwrap()],
        w12_w: [pack.ptr("sub0.w12_w").unwrap(), pack.ptr("sub1.w12_w").unwrap()],
        w12_s: [pack.opt_ptr("sub0.w12_s"), pack.opt_ptr("sub1.w12_s")],
        w12_b: [pack.ptr("sub0.w12_b").unwrap(), pack.ptr("sub1.w12_b").unwrap()],
        w3_w: [pack.ptr("sub0.w3_w").unwrap(), pack.ptr("sub1.w3_w").unwrap()],
        w3_s: [pack.opt_ptr("sub0.w3_s"), pack.opt_ptr("sub1.w3_s")],
        w3_b: [pack.ptr("sub0.w3_b").unwrap(), pack.ptr("sub1.w3_b").unwrap()],
        final_norm_w: pack.ptr("final_norm_w").unwrap(),
        final_norm_b: pack.ptr("final_norm_b").unwrap(),
        bit_head_w: pack.ptr("bit_head_w").unwrap(),
        bit_head_b: pack.ptr("bit_head_b").unwrap(),
        commit_head_w: pack.ptr("commit_head_w").unwrap(),
        commit_head_b: pack.ptr("commit_head_b").unwrap(),
        rd_we_head_w: pack.ptr("rd_we_head_w").unwrap(),
        rd_we_head_b: pack.ptr("rd_we_head_b").unwrap(),
        mem_op_head_w: pack.ptr("mem_op_head_w").unwrap(),
        mem_op_head_b: pack.ptr("mem_op_head_b").unwrap(),
        next_pc_head_w: pack.ptr("next_pc_head_w").unwrap(),
        next_pc_head_b: pack.ptr("next_pc_head_b").unwrap(),
        halt_head_w: pack.ptr("halt_head_w").unwrap(),
        halt_head_b: pack.ptr("halt_head_b").unwrap(),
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
    let scratch_dev = ctx.alloc_dev_zeroed(off).unwrap();
    let mut scratch = CpuScratchArg {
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

    let (out_host, mut out_dev) = ctx.alloc_mapped_host(128).unwrap();
    let mut prof_dev = ctx.alloc_dev_zeroed(NUM_STAGES * 8).unwrap();

    let elf_bytes = std::fs::read(elf_path).unwrap();
    let mut soc = Soc::new();
    soc.load_elf(&elf_bytes).unwrap();
    let req = soc.fetch_window().unwrap();
    let mut inp = CpuWindowInputArg {
        pc_base: req.pc_base,
        insts: req.insts,
        rs1_vals: req.rs1_vals,
        rs2_vals: req.rs2_vals,
    };
    let mut tb = grid;

    // 1. Measure pure GPU time vs wall time on UNINSTRUMENTED kernel
    let mut ev0: CUevent = std::ptr::null_mut();
    let mut ev1: CUevent = std::ptr::null_mut();
    unsafe {
        check_cu((ctx.drv.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
        check_cu((ctx.drv.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
    }
    let mut params_raw: [*mut c_void; 5] = [
        &mut weights as *mut _ as *mut c_void,
        &mut scratch as *mut _ as *mut c_void,
        &mut tb as *mut _ as *mut c_void,
        &mut inp as *mut _ as *mut c_void,
        &mut out_dev as *mut _ as *mut c_void,
    ];
    for _ in 0..10 {
        unsafe {
            check_cu(
                (ctx.drv.cuLaunchCooperativeKernel)(fn_raw, grid as u32, 1, 1, 128, 1, 1, 0, ctx.stream, params_raw.as_mut_ptr()),
                "warmup",
            ).unwrap();
        }
        ctx.sync_stream().unwrap();
    }
    let t_wall = Instant::now();
    unsafe { check_cu((ctx.drv.cuEventRecord)(ev0, ctx.stream), "rec0").unwrap(); }
    for _ in 0..n_iters {
        unsafe {
            check_cu(
                (ctx.drv.cuLaunchCooperativeKernel)(fn_raw, grid as u32, 1, 1, 128, 1, 1, 0, ctx.stream, params_raw.as_mut_ptr()),
                "raw",
            ).unwrap();
            check_cu((ctx.drv.cuStreamSynchronize)(ctx.stream), "sync").unwrap();
        }
    }
    unsafe {
        check_cu((ctx.drv.cuEventRecord)(ev1, ctx.stream), "rec1").unwrap();
        check_cu((ctx.drv.cuEventSynchronize)(ev1), "sync1").unwrap();
    }
    let wall_ms = t_wall.elapsed().as_secs_f64() * 1e3 / n_iters as f64;
    let mut ev_sync_ms = 0f32;
    unsafe { check_cu((ctx.drv.cuEventElapsedTime)(&mut ev_sync_ms, ev0, ev1), "el").unwrap(); }

    // Async back-to-back (no per-window sync) to isolate host launch/sync overhead
    let t_async = Instant::now();
    unsafe { check_cu((ctx.drv.cuEventRecord)(ev0, ctx.stream), "rec0").unwrap(); }
    for _ in 0..n_iters {
        unsafe {
            check_cu(
                (ctx.drv.cuLaunchCooperativeKernel)(fn_raw, grid as u32, 1, 1, 128, 1, 1, 0, ctx.stream, params_raw.as_mut_ptr()),
                "raw_async",
            ).unwrap();
        }
    }
    unsafe {
        check_cu((ctx.drv.cuEventRecord)(ev1, ctx.stream), "rec1").unwrap();
        check_cu((ctx.drv.cuEventSynchronize)(ev1), "sync1").unwrap();
    }
    let async_wall_ms = t_async.elapsed().as_secs_f64() * 1e3 / n_iters as f64;
    let mut ev_async_ms = 0f32;
    unsafe { check_cu((ctx.drv.cuEventElapsedTime)(&mut ev_async_ms, ev0, ev1), "el").unwrap(); }
    let gpu_only_ms = ev_async_ms as f64 / n_iters as f64;
    println!(
        "sync wall={wall_ms:.4} ms/win | async wall={async_wall_ms:.4} ms/win | pure_gpu_b2b={gpu_only_ms:.4} ms/win | host_sync_overhead={:.4} ms/win",
        wall_ms - gpu_only_ms
    );

    // 2. Measure isolated grid_sync cost
    let mut bc = scratch.bar_count;
    let mut bg = scratch.bar_gen;
    let mut iters_sync = 1940i32;
    let mut out_clk = prof_dev;
    let mut sync_params: [*mut c_void; 5] = [
        &mut bc as *mut _ as *mut c_void,
        &mut bg as *mut _ as *mut c_void,
        &mut tb as *mut _ as *mut c_void,
        &mut iters_sync as *mut _ as *mut c_void,
        &mut out_clk as *mut _ as *mut c_void,
    ];
    unsafe {
        check_cu((ctx.drv.cuEventRecord)(ev0, ctx.stream), "s0").unwrap();
        check_cu(
            (ctx.drv.cuLaunchCooperativeKernel)(fn_sync_only, grid as u32, 1, 1, 128, 1, 1, 0, ctx.stream, sync_params.as_mut_ptr()),
            "sync_only",
        ).unwrap();
        check_cu((ctx.drv.cuEventRecord)(ev1, ctx.stream), "s1").unwrap();
        check_cu((ctx.drv.cuEventSynchronize)(ev1), "ss").unwrap();
    }
    let mut sync_ms = 0f32;
    let mut clk_buf = [0u8; 8];
    unsafe { check_cu((ctx.drv.cuEventElapsedTime)(&mut sync_ms, ev0, ev1), "el_s").unwrap(); }
    ctx.memcpy_dtoh(&mut clk_buf, prof_dev).unwrap();
    let sync_clks = u64::from_le_bytes(clk_buf);
    let sync_us_each = sync_ms as f64 * 1e3 / 1940.0;
    let est_clk_ghz = (sync_clks as f64) / (sync_ms as f64 * 1e6);
    println!(
        "isolated grid_sync(grid={grid}): {sync_us_each:.3} us/barrier ({:.1} clk/barrier) -> 194 barriers = {:.3} ms/win | est_sm_clk={est_clk_ghz:.3} GHz",
        sync_clks as f64 / 1940.0,
        sync_us_each * 194.0 / 1e3
    );

    // 3. Profile instrumented kernel over n_iters
    unsafe { check_cu((ctx.drv.cuMemsetD8_v2)(prof_dev, 0, NUM_STAGES * 8), "zero_prof").unwrap(); }
    let mut params_prof: [*mut c_void; 6] = [
        &mut weights as *mut _ as *mut c_void,
        &mut scratch as *mut _ as *mut c_void,
        &mut tb as *mut _ as *mut c_void,
        &mut inp as *mut _ as *mut c_void,
        &mut out_dev as *mut _ as *mut c_void,
        &mut prof_dev as *mut _ as *mut c_void,
    ];
    for _ in 0..n_iters {
        unsafe {
            check_cu(
                (ctx.drv.cuLaunchCooperativeKernel)(fn_exec, grid as u32, 1, 1, 128, 1, 1, 0, ctx.stream, params_prof.as_mut_ptr()),
                "prof",
            ).unwrap();
        }
    }
    ctx.sync_stream().unwrap();
    let mut buf = vec![0u8; NUM_STAGES * 8];
    ctx.memcpy_dtoh(&mut buf, prof_dev).unwrap();
    let mut clks = [0u64; NUM_STAGES];
    for i in 0..NUM_STAGES {
        clks[i] = u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    let total_clk = clks[NUM_STAGES - 1] as f64 / n_iters as f64;
    // Calibrate clk->us using gpu_only_ms
    let clk_per_us = total_clk / (gpu_only_ms * 1e3);
    println!("Stage breakdown (blockIdx.x==0, threadIdx.x==0, calibrated {clk_per_us:.1} clk/us):");
    let mut sum_sync = 0f64;
    let mut sum_compute = 0f64;
    for i in 0..NUM_STAGES - 1 {
        let avg_clk = clks[i] as f64 / n_iters as f64;
        let us = avg_clk / clk_per_us;
        let pct = 100.0 * avg_clk / total_clk;
        if STAGE_NAMES[i].ends_with("_sync") {
            sum_sync += us;
        } else {
            sum_compute += us;
        }
        println!("  {:16} : {:8.2} us ({:5.1}%)  [{:10.0} clk]", STAGE_NAMES[i], us, pct, avg_clk);
    }
    println!(
        "  TOTAL compute={sum_compute:.2} us ({:.1}%) | sync(incl. imbalance)={sum_sync:.2} us ({:.1}%) | sum={:.2} us",
        100.0 * sum_compute / (sum_compute + sum_sync),
        100.0 * sum_sync / (sum_compute + sum_sync),
        sum_compute + sum_sync
    );

    unsafe {
        let _ = (ctx.drv.cuEventDestroy_v2)(ev0);
        let _ = (ctx.drv.cuEventDestroy_v2)(ev1);
        let _ = (ctx.drv.cuModuleUnload)(module);
        let _ = (ctx.drv.cuModuleUnload)(mod_raw);
    }
    ctx.free_dev(prof_dev);
    ctx.free_mapped_host(out_host);
    ctx.free_dev(scratch_dev);
}

fn main() {
    let ctx = Arc::new(CudaContext::new(0).expect("CudaContext::new"));
    println!("GPU: {} | cc={}.{} | SMs={} | L2={}KB", ctx.device_name, ctx.cc_major, ctx.cc_minor, ctx.sm_count, ctx.l2_cache_bytes / 1024);
    profile_pack(&ctx, "runs/exported_fast/lainv_w4_fp16.bin", "examples/build/quicksort.elf", 100);
    profile_pack(&ctx, "runs/exported_fast/lainv_w4_w8a16.bin", "examples/build/quicksort.elf", 100);
}
