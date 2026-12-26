//! Comprehensive A/B Benchmark & Ablation Suite for Track 3 Part 2 (`crates/lainv-cuda/`).
//!
//! Modes:
//!   --ablate              Fast single-flag & combined kernel ablation on quicksort.elf (FP16 + W8A16)
//!   --grid-sweep          Multi-SM scaling sweep G in {1, 4, 8, 16, 34, 68, 102, 136, 170} on quicksort.elf
//!   --full [--cap-long N] Full A/B suite across all 5 ELFs writing JSON to research/infer_opt/data/cuda_ab_results.json
//!   --out <path.json>     Output JSON path (default: research/infer_opt/data/cuda_ab_results.json)

use std::env;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use lainv_cuda::{
    CudaContext, GpuKernelConfig, GpuResidentVmEngine, LainVW4CudaEngine, QuantMode,
};
use lainv_soc::Soc;
use lainv_soc::mdu::ReferenceMduBackend;
use lainv_soc::superscalar::{WindowBackend, WindowRunOutcome};
use serde::Serialize;

const PACK_FP16: &str = "runs/exported_fast/lainv_w4_fp16.bin";
const PACK_W8A16: &str = "runs/exported_fast/lainv_w4_w8a16.bin";

const ELFS: [(&str, &str); 5] = [
    ("isa_torture", "examples/build/isa_torture.elf"),
    ("quicksort", "examples/build/quicksort.elf"),
    ("p7075_julian", "examples/oi/build/rv32i/p7075_julian.elf"),
    ("p18118_bomb", "examples/oi/build/rv32i/p18118_bomb.elf"),
    ("p1219_nqueens", "examples/oi/build/rv32i/p1219_nqueens.elf"),
];

#[derive(Debug, Clone, Serialize)]
struct BenchRow {
    suite: String,
    quant: String,
    backend: String,
    config_label: String,
    elf: String,
    burst_k: usize,
    shadow_check: bool,
    cuda_graph: bool,
    grid_blocks: i32,
    num_regs: i32,
    local_spill_bytes: i32,
    static_smem_bytes: i32,
    max_blocks_per_sm: i32,
    windows: usize,
    retired_insts: usize,
    ipc: f64,
    gpu_launches: u64,
    wall_s: f64,
    ms_per_win: f64,
    win_per_s: f64,
    inst_per_s: f64,
    speedup_vs_orig: Option<f64>,
    halted: bool,
    a0: u32,
    shadow_mismatches: usize,
    min_margin: Option<f32>,
    uart_ok: bool,
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct SuiteReport {
    gpu_name: String,
    cc: String,
    sm_count: i32,
    l2_cache_kb: i32,
    clock_mhz: i32,
    rows: Vec<BenchRow>,
}

fn load_soc(elf_path: &str) -> Soc {
    let bytes = fs::read(elf_path).unwrap_or_else(|e| panic!("read {elf_path}: {e}"));
    let mut soc = Soc::new();
    soc.load_elf(&bytes)
        .unwrap_or_else(|e| panic!("load_elf {elf_path}: {e}"));
    soc
}

fn ref_outcome(elf_path: &str, max_windows: usize) -> WindowRunOutcome {
    let mut soc = load_soc(elf_path);
    let (out, _) = soc.run_reference_window(max_windows, false);
    out
}

fn run_orig(
    ctx: &Arc<CudaContext>,
    pack_path: &str,
    elf_name: &str,
    elf_path: &str,
    max_windows: usize,
    shadow: bool,
) -> BenchRow {
    let ref_o = ref_outcome(elf_path, max_windows);
    let mut eng = LainVW4CudaEngine::load(ctx.clone(), pack_path).expect("load orig");
    let soc = load_soc(elf_path);
    let quant = format!("{:?}", eng.quant_mode);

    // Warmup 1 window (separate SoC so timed run is clean)
    if let Ok(req) = soc.fetch_window() {
        let _ = eng.execute(&req);
    }
    let mut soc = load_soc(elf_path);
    let t0 = Instant::now();
    let (out, _) = soc.run_window_loop(&mut eng, max_windows, shadow, true, false);
    let dt = t0.elapsed().as_secs_f64();

    let uart_ok = out.uart_output == ref_o.uart_output
        && out.halted == ref_o.halted
        && out.regs[10] == ref_o.regs[10]
        && out.retired_insts == ref_o.retired_insts;

    BenchRow {
        suite: "orig".into(),
        quant,
        backend: "orig_cpu_w4".into(),
        config_label: "cpu_w4.cu".into(),
        elf: elf_name.into(),
        burst_k: 1,
        shadow_check: shadow,
        cuda_graph: false,
        grid_blocks: eng.grid_blocks(),
        num_regs: -1,
        local_spill_bytes: -1,
        static_smem_bytes: -1,
        max_blocks_per_sm: -1,
        windows: out.windows,
        retired_insts: out.retired_insts,
        ipc: out.ipc,
        gpu_launches: out.cpu_windows as u64,
        wall_s: dt,
        ms_per_win: (dt * 1e3) / out.windows.max(1) as f64,
        win_per_s: out.windows as f64 / dt.max(1e-9),
        inst_per_s: out.retired_insts as f64 / dt.max(1e-9),
        speedup_vs_orig: Some(1.0),
        halted: out.halted,
        a0: out.regs[10],
        shadow_mismatches: out.shadow_mismatches,
        min_margin: None,
        uart_ok,
        error: out.runtime_error,
    }
}

struct GraphWrap<'a>(&'a mut GpuResidentVmEngine);
impl<'a> WindowBackend for GraphWrap<'a> {
    fn execute(
        &mut self,
        req: &lainv_soc::superscalar::WindowRequest,
    ) -> Result<lainv_soc::superscalar::WindowResponse, String> {
        self.0.execute_cuda_graph(req)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_v2(
    ctx: &Arc<CudaContext>,
    pack_path: &str,
    cfg: GpuKernelConfig,
    elf_name: &str,
    elf_path: &str,
    max_windows: usize,
    mode: &str, // "single", "single_graph", "burst", "burst_graph"
    burst_k: usize,
    shadow: bool,
    track_margin: bool,
    orig_ms_per_win: Option<f64>,
) -> BenchRow {
    let ref_o = ref_outcome(elf_path, max_windows);
    let ram_size = 64 * 1024;
    let mut eng = match GpuResidentVmEngine::load(ctx.clone(), pack_path, cfg, ram_size, burst_k.max(1)) {
        Ok(e) => e,
        Err(e) => {
            return BenchRow {
                suite: mode.into(),
                quant: if pack_path.contains("w8a16") { "W8A16" } else { "Fp16" }.into(),
                backend: "gpuvm_v2".into(),
                config_label: cfg.label(),
                elf: elf_name.into(),
                burst_k,
                shadow_check: shadow,
                cuda_graph: mode.contains("graph"),
                grid_blocks: 0,
                num_regs: 0,
                local_spill_bytes: 0,
                static_smem_bytes: 0,
                max_blocks_per_sm: 0,
                windows: 0,
                retired_insts: 0,
                ipc: 0.0,
                gpu_launches: 0,
                wall_s: 0.0,
                ms_per_win: 0.0,
                win_per_s: 0.0,
                inst_per_s: 0.0,
                speedup_vs_orig: None,
                halted: false,
                a0: 0,
                shadow_mismatches: 0,
                min_margin: None,
                uart_ok: false,
                error: Some(e),
            };
        }
    };
    let stats = if mode.starts_with("burst") {
        eng.burst_stats()
    } else {
        eng.single_stats()
    };
    let quant = format!("{:?}", eng.quant_mode);

    // Warmup 1 window
    {
        let warm_soc = load_soc(elf_path);
        if let Ok(req) = warm_soc.fetch_window() {
            let _ = match mode {
                "single_graph" => eng.execute_cuda_graph(&req).map(|_| ()),
                _ => eng.execute(&req).map(|_| ()),
            };
        }
    }

    let mut soc = load_soc(elf_path);
    let mut mdu = ReferenceMduBackend;
    let t0 = Instant::now();
    let (out, launches, err) = match mode {
        "single" => {
            let (o, _) = soc.run_window_loop(&mut eng, max_windows, shadow, true, false);
            let l = o.cpu_windows as u64;
            let e = o.runtime_error.clone();
            (o, l, e)
        }
        "single_graph" => {
            // Pre-capture graph on warmup window if not captured yet
            let mut gw = GraphWrap(&mut eng);
            let (o, _) = soc.run_window_loop(&mut gw, max_windows, shadow, true, false);
            let l = o.cpu_windows as u64;
            let e = o.runtime_error.clone();
            (o, l, e)
        }
        "burst" | "burst_graph" => {
            let use_graph = mode == "burst_graph";
            match eng.run_soc(&mut soc, &mut mdu, max_windows, burst_k, shadow, true, track_margin, use_graph) {
                Ok((o, l)) => {
                    let e = o.runtime_error.clone();
                    (o, l, e)
                }
                Err(e) => {
                    let mut o = WindowRunOutcome {
                        windows: 0,
                        cpu_windows: 0,
                        mdu_ops: 0,
                        retired_insts: 0,
                        ipc: 0.0,
                        halted: false,
                        final_pc: 0,
                        regs: [0; 32],
                        uart_output: String::new(),
                        shadow_mismatches: 0,
                        first_mismatch: None,
                        runtime_error: Some(e.clone()),
                    };
                    o.runtime_error = Some(e.clone());
                    (o, 0, Some(e))
                }
            }
        }
        _ => panic!("unknown mode {mode}"),
    };
    let dt = t0.elapsed().as_secs_f64();
    let ms_per_win = (dt * 1e3) / out.windows.max(1) as f64;
    let uart_ok = err.is_none()
        && out.uart_output == ref_o.uart_output
        && out.halted == ref_o.halted
        && out.regs[10] == ref_o.regs[10]
        && out.retired_insts == ref_o.retired_insts;

    BenchRow {
        suite: mode.into(),
        quant,
        backend: "gpuvm_v2".into(),
        config_label: cfg.label(),
        elf: elf_name.into(),
        burst_k,
        shadow_check: shadow,
        cuda_graph: mode.contains("graph"),
        grid_blocks: stats.grid_blocks,
        num_regs: stats.num_regs,
        local_spill_bytes: stats.local_spill_bytes,
        static_smem_bytes: stats.static_smem_bytes,
        max_blocks_per_sm: stats.max_blocks_per_sm,
        windows: out.windows,
        retired_insts: out.retired_insts,
        ipc: out.ipc,
        gpu_launches: launches,
        wall_s: dt,
        ms_per_win,
        win_per_s: out.windows as f64 / dt.max(1e-9),
        inst_per_s: out.retired_insts as f64 / dt.max(1e-9),
        speedup_vs_orig: orig_ms_per_win.map(|b| b / ms_per_win.max(1e-9)),
        halted: out.halted,
        a0: out.regs[10],
        shadow_mismatches: out.shadow_mismatches,
        min_margin: eng.last_min_margin(),
        uart_ok,
        error: err,
    }
}

fn print_row(r: &BenchRow) {
    let sp = r
        .speedup_vs_orig
        .map(|s| format!("{s:5.2}x"))
        .unwrap_or_else(|| "   -  ".into());
    if let Some(ref e) = r.error {
        println!(
            "{:12} {:5} {:13} {:30} K={:<3} sh={} G={:<3} ERR: {e}",
            r.suite, r.quant, r.elf, r.config_label, r.burst_k, u8::from(r.shadow_check), r.grid_blocks
        );
        return;
    }
    println!(
        "{:12} {:5} {:13} {:30} K={:<3} sh={} G={:<3} reg={:<3} spl={:<3} sm={:<5} {:6.3}ms/w {:6.0}w/s {:6.0}i/s {} mis={} ok={} lnch={}",
        r.suite,
        r.quant,
        r.elf,
        r.config_label,
        r.burst_k,
        u8::from(r.shadow_check),
        r.grid_blocks,
        r.num_regs,
        r.local_spill_bytes,
        r.static_smem_bytes,
        r.ms_per_win,
        r.win_per_s,
        r.inst_per_s,
        sp,
        r.shadow_mismatches,
        u8::from(r.uart_ok),
        r.gpu_launches,
    );
}

fn build_ablation_configs(quant: QuantMode) -> Vec<GpuKernelConfig> {
    let base = GpuKernelConfig::baseline();
    let mut v = vec![base];

    // Individual single-feature ablations
    let mut c = base; c.fast_i8_unpack = true; if quant == QuantMode::W8A16 { v.push(c); }
    let mut c = base; c.w3_bk32 = true; v.push(c);
    let mut c = base; c.gemm_dblbuf = true; v.push(c);
    let mut c = base; c.q_f16 = true; v.push(c);
    let mut c = base; c.fused_ln = true; v.push(c);
    let mut c = base; c.fused_ln = true; c.fused_ln_ca = true; v.push(c);
    let mut c = base; c.fast_barrier = true; v.push(c);
    let mut c = base; c.fast_silu = true; v.push(c);
    let mut c = base; c.sa_qkv_bal136 = true; v.push(c);
    let mut c = base; c.attn_ldm = true; v.push(c);
    for sk in [1u8, 2, 3, 4] {
        let mut c = base;
        c.split_small = sk;
        v.push(c);
    }
    for lb in [4u8, 5] {
        let mut c = base;
        c.launch_bounds = lb;
        v.push(c);
    }

    // Targeted combined candidates (fast runtime, high signal)
    let is_w8 = quant == QuantMode::W8A16;
    let combos: &[(bool, u8, u8, bool, bool, bool)] = &[
        // (dblbuf, split_small, launch_bounds, sa_qkv_bal136, fused_ln, attn_ldm)
        (false, 0, 0, true,  true,  true),
        (true,  0, 0, true,  true,  true),
        (false, 1, 0, true,  true,  true),
        (false, 2, 0, true,  true,  true),
        (false, 3, 0, true,  true,  true),
        (true,  3, 0, true,  true,  true),
        (false, 4, 0, true,  true,  true),
        (true,  4, 0, true,  true,  true),
        (false, 3, 4, true,  true,  true),
        (true,  3, 4, true,  true,  true),
        (false, 4, 4, true,  true,  true),
        (false, 4, 5, true,  true,  true),
        (false, 4, 5, false, true,  true),
        (false, 3, 5, false, true,  true),
        (false, 3, 4, true,  false, true),
        (true,  3, 4, true,  false, true),
        (false, 4, 4, true,  false, true),
        (true,  4, 4, true,  false, true),
        (false, 4, 4, true,  true,  false),
        (false, 1, 4, true,  true,  true),
        (false, 2, 4, true,  true,  true),
        (false, 0, 4, true,  true,  true),
        (true,  0, 4, true,  true,  true),
    ];
    for &(dbl, sk, lb, bal, fln, ldm) in combos {
        v.push(GpuKernelConfig {
            fast_i8_unpack: is_w8,
            w3_bk32: true,
            gemm_dblbuf: dbl,
            q_f16: true,
            fused_ln: fln,
            fused_ln_ca: fln,
            fast_barrier: true,
            split_small: sk,
            launch_bounds: lb,
            fast_silu: true,
            sa_qkv_bal136: bal,
            attn_ldm: ldm,
            grid_blocks_override: None,
        });
    }
    v
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let do_ablate = args.iter().any(|a| a == "--ablate");
    let do_grid = args.iter().any(|a| a == "--grid-sweep");
    let do_full = args.iter().any(|a| a == "--full") || (!do_ablate && !do_grid);
    let cap_long: usize = args
        .windows(2)
        .find(|w| w[0] == "--cap-long")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(0);
    let out_path = args
        .windows(2)
        .find(|w| w[0] == "--out")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "research/infer_opt/data/cuda_ab_results.json".to_string());

    let ctx = Arc::new(CudaContext::new(0).expect("CudaContext::new"));
    println!(
        "GPU: {} | cc={}.{} | SMs={} | L2={}KB | clock={}MHz",
        ctx.device_name,
        ctx.cc_major,
        ctx.cc_minor,
        ctx.sm_count,
        ctx.l2_cache_bytes / 1024,
        ctx.clock_rate_khz / 1000
    );

    let mut rows = Vec::new();

    if do_ablate {
        println!("\n================ KERNEL ABLATION (quicksort.elf, 866 windows) ================");
        for (pack, qm) in [(PACK_FP16, QuantMode::Fp16), (PACK_W8A16, QuantMode::W8A16)] {
            let orig = run_orig(&ctx, pack, "quicksort", ELFS[1].1, 0, true);
            print_row(&orig);
            let orig_ms = orig.ms_per_win;
            rows.push(orig);

            let mut best: Option<BenchRow> = None;
            for cfg in build_ablation_configs(qm) {
                let r = run_v2(
                    &ctx,
                    pack,
                    cfg,
                    "quicksort",
                    ELFS[1].1,
                    0,
                    "burst",
                    64,
                    true,
                    false,
                    Some(orig_ms),
                );
                print_row(&r);
                if r.error.is_none() && r.shadow_mismatches == 0 && r.uart_ok {
                    if best.as_ref().is_none_or(|b| r.ms_per_win < b.ms_per_win) {
                        best = Some(r.clone());
                    }
                }
                rows.push(r);
            }
            if let Some(b) = best {
                println!(
                    "--> BEST {:?}: {} ({:.3} ms/win, {:.0} win/s, {:.0} inst/s, {:.2}x vs orig, G={} reg={} spl={})",
                    qm, b.config_label, b.ms_per_win, b.win_per_s, b.inst_per_s,
                    b.speedup_vs_orig.unwrap_or(0.0), b.grid_blocks, b.num_regs, b.local_spill_bytes
                );
            }
        }
    }

    if do_grid {
        println!("\n================ MULTI-SM GRID SWEEP (quicksort.elf, burst K=64) ================");
        for (pack, qm) in [(PACK_FP16, QuantMode::Fp16), (PACK_W8A16, QuantMode::W8A16)] {
            let orig = run_orig(&ctx, pack, "quicksort", ELFS[1].1, 0, true);
            let orig_ms = orig.ms_per_win;
            print_row(&orig);
            rows.push(orig);
            for g in [1, 4, 8, 16, 34, 68, 102, 136, 170] {
                let mut cfg = GpuKernelConfig::recommended(qm);
                cfg.grid_blocks_override = Some(g);
                let mut r = run_v2(
                    &ctx,
                    pack,
                    cfg,
                    "quicksort",
                    ELFS[1].1,
                    0,
                    "burst",
                    64,
                    true,
                    false,
                    Some(orig_ms),
                );
                r.suite = "grid_sweep".into();
                print_row(&r);
                rows.push(r);
            }
        }
    }

    if do_full {
        println!("\n================ FULL 5-ELF A/B SUITE ================");
        for (elf_name, elf_path) in ELFS {
            let mw = if (elf_name == "p1219_nqueens" || elf_name == "p18118_bomb") && cap_long > 0 {
                cap_long
            } else {
                0
            };
            let ref_o = ref_outcome(elf_path, mw);
            let is_large = ref_o.windows > 10_000;
            println!(
                "\n--- ELF: {elf_name} (windows={} insts={} ipc={:.2} halted={} a0={}) ---",
                ref_o.windows, ref_o.retired_insts, ref_o.ipc, ref_o.halted, ref_o.regs[10]
            );
            for (pack, qm) in [(PACK_FP16, QuantMode::Fp16), (PACK_W8A16, QuantMode::W8A16)] {
                let rec = GpuKernelConfig::recommended(qm);

                // For large ELFs (30k-50k windows), measure orig on a 1024-win slice for apples-to-apples speedup,
                // then run the ENTIRE ELF to completion on GPU-Resident VM K=256 (Shadow ON) for 0-mismatch proof!
                let orig_ms = if is_large {
                    let orig_sample = run_orig(&ctx, pack, elf_name, elf_path, 1024, true);
                    let ms = orig_sample.ms_per_win;
                    let mut s_row = orig_sample;
                    s_row.suite = "orig_sample".into();
                    print_row(&s_row);
                    rows.push(s_row);
                    ms
                } else {
                    let orig = run_orig(&ctx, pack, elf_name, elf_path, mw, true);
                    let ms = orig.ms_per_win;
                    print_row(&orig);
                    rows.push(orig);
                    ms
                };

                if !is_large {
                    // Optimized single-window (WindowBackend)
                    let r_single = run_v2(&ctx, pack, rec, elf_name, elf_path, mw, "single", 1, true, false, Some(orig_ms));
                    print_row(&r_single);
                    rows.push(r_single);

                    // Optimized single-window CUDA Graph
                    if ref_o.windows <= 6000 {
                        let r_sg = run_v2(&ctx, pack, rec, elf_name, elf_path, mw, "single_graph", 1, true, false, Some(orig_ms));
                        print_row(&r_sg);
                        rows.push(r_sg);
                    }

                    // GPU-Resident Multi-Window Bursts: K sweep + Shadow ON vs OFF
                    for &k in &[1usize, 8, 64, 256] {
                        let r_on = run_v2(&ctx, pack, rec, elf_name, elf_path, mw, "burst", k, true, true, Some(orig_ms));
                        print_row(&r_on);
                        rows.push(r_on);
                        if k == 64 || k == 256 {
                            let r_off = run_v2(&ctx, pack, rec, elf_name, elf_path, mw, "burst", k, false, false, Some(orig_ms));
                            print_row(&r_off);
                            rows.push(r_off);
                        }
                    }

                    // Burst CUDA Graph (K=64, Shadow ON)
                    let r_bg = run_v2(&ctx, pack, rec, elf_name, elf_path, mw, "burst_graph", 64, true, true, Some(orig_ms));
                    print_row(&r_bg);
                    rows.push(r_bg);
                } else {
                    // Full ELF completion verification + benchmark (100% Shadow ON)
                    let r_on = run_v2(&ctx, pack, rec, elf_name, elf_path, mw, "burst", 256, true, true, Some(orig_ms));
                    print_row(&r_on);
                    rows.push(r_on);
                    // Also compare Shadow OFF on a 4096-window slice to quantify shadow cost without doubling 80s runs
                    let mut r_off = run_v2(&ctx, pack, rec, elf_name, elf_path, 4096, "burst", 256, false, false, Some(orig_ms));
                    r_off.suite = "burst_sample".into();
                    print_row(&r_off);
                    rows.push(r_off);
                }
            }
        }
    }

    let report = SuiteReport {
        gpu_name: ctx.device_name.clone(),
        cc: format!("{}.{}", ctx.cc_major, ctx.cc_minor),
        sm_count: ctx.sm_count,
        l2_cache_kb: ctx.l2_cache_bytes / 1024,
        clock_mhz: ctx.clock_rate_khz / 1000,
        rows,
    };
    if let Some(parent) = Path::new(&out_path).parent() {
        fs::create_dir_all(parent).expect("create_dir_all");
    }
    let json = serde_json::to_string_pretty(&report).expect("serialize json");
    fs::write(&out_path, json).expect("write json");
    println!("\nWrote {} rows to {out_path}", report.rows.len());
}
