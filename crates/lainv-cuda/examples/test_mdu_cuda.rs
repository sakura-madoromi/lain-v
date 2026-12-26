use std::env;
use std::sync::Arc;
use std::time::Instant;

use lainv_cuda::{CudaContext, LainVMduCudaEngine};
use lainv_soc::mdu::{MduOp, eval_rv32m_exact};

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u32(&mut self) -> u32 {
        (self.next() >> 16) as u32
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: test_mdu_cuda <lainv_mdu.bin> [count=10000]");
        std::process::exit(2);
    }
    let pack_path = &args[1];
    let count: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10_000);

    let ctx = Arc::new(CudaContext::new(0).expect("CudaContext::new failed"));
    println!(
        "[CUDA] device='{}' sm_count={} cc={}.{} coop={}",
        ctx.device_name, ctx.sm_count, ctx.cc_major, ctx.cc_minor, ctx.cooperative_launch
    );

    let t_load = Instant::now();
    let mut eng = LainVMduCudaEngine::load(ctx.clone(), pack_path, true)
        .expect("LainVMduCudaEngine::load failed");
    println!(
        "[MDU CUDA] loaded {} ({:?}) in {:.2} ms",
        pack_path,
        eng.quant_mode,
        t_load.elapsed().as_secs_f64() * 1e3
    );

    // 1. Warmup + corner-case smoke check
    let corners: [(u8, u32, u32); 12] = [
        (0, 7, 6),
        (1, 0x7fff_fffe, 0x8000_0002),
        (2, 0x8000_0000, 0xffff_ffff),
        (3, 0xffff_ffff, 0xffff_ffff),
        (4, 0x8000_0000, 0xffff_ffff),
        (4, 123456, 0),
        (4, (-100i32) as u32, 7),
        (5, 100, 7),
        (6, 0x8000_0000, 0xffff_ffff),
        (6, (-100i32) as u32, 7),
        (7, 0xffff_ffff, 1000000007),
        (4, 0, 13),
    ];
    for &(f3, a, b) in &corners {
        let op = MduOp::from_funct3(f3).unwrap();
        let ref_v = eval_rv32m_exact(op, a, b);
        let (pred_v, cyc) = eng.execute_raw(f3, a, b).expect("execute_raw failed");
        if pred_v != ref_v {
            eprintln!(
                "CORNER MISMATCH: {} (0x{:08x}, 0x{:08x}) pred=0x{:08x} ref=0x{:08x} cyc={}",
                op.name(),
                a,
                b,
                pred_v,
                ref_v,
                cyc
            );
            std::process::exit(1);
        }
    }
    println!("[MDU CUDA] 12/12 corner cases EXACT!");

    // 2. Randomized adversarial closed-loop test (skip_zero=true AND skip_zero=false benchmark)
    let edges: [u32; 9] = [
        0,
        1,
        2,
        4,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        0xffff_fffe,
        0xffff_ffff,
    ];
    let mut rng = XorShift64(2026_1225_0001);
    eng.total_ops = 0;
    eng.total_cycles = 0;
    let mut errs = 0usize;
    let t0 = Instant::now();
    for i in 0..count {
        let f3 = (rng.next_u32() & 7) as u8;
        let (a, b) = if i % 5 == 0 {
            (rng.next_u32() % 1000, rng.next_u32() % 1000)
        } else if i % 10 == 1 {
            (
                edges[(rng.next_u32() as usize) % edges.len()],
                edges[(rng.next_u32() as usize) % edges.len()],
            )
        } else {
            (rng.next_u32(), rng.next_u32())
        };
        let op = MduOp::from_funct3(f3).unwrap();
        let ref_v = eval_rv32m_exact(op, a, b);
        let (pred_v, _cyc) = eng.execute_raw(f3, a, b).expect("execute_raw failed");
        if pred_v != ref_v {
            if errs < 5 {
                eprintln!(
                    "MISMATCH #{i}: {} (0x{:08x}, 0x{:08x}) pred=0x{:08x} ref=0x{:08x}",
                    op.name(),
                    a,
                    b,
                    pred_v,
                    ref_v
                );
            }
            errs += 1;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let avg_cyc = eng.total_cycles as f64 / eng.total_ops.max(1) as f64;
    println!(
        "[MDU CUDA skip_zero=ON ] {count} ops: errs={errs}/{count}, avg_cycles={avg_cyc:.2}/18, total={dt:.3}s, latency={:.3} ms/op ({:.0} ops/s)",
        (dt * 1e3) / count as f64,
        count as f64 / dt
    );

    // 3. Benchmark skip_zero=OFF (full 18 cycles) on 2,000 ops
    eng.enable_skip_zero = false;
    eng.total_ops = 0;
    eng.total_cycles = 0;
    let n_full = count.min(2000);
    let mut errs_full = 0usize;
    let t1 = Instant::now();
    for _ in 0..n_full {
        let f3 = (rng.next_u32() & 7) as u8;
        let a = rng.next_u32();
        let b = rng.next_u32();
        let ref_v = eval_rv32m_exact(MduOp::from_funct3(f3).unwrap(), a, b);
        let (pred_v, _) = eng.execute_raw(f3, a, b).expect("execute_raw failed");
        if pred_v != ref_v {
            errs_full += 1;
        }
    }
    let dt1 = t1.elapsed().as_secs_f64();
    println!(
        "[MDU CUDA skip_zero=OFF] {n_full} ops: errs={errs_full}/{n_full}, latency={:.3} ms/op ({:.0} ops/s)",
        (dt1 * 1e3) / n_full as f64,
        n_full as f64 / dt1
    );

    if errs > 0 || errs_full > 0 {
        std::process::exit(1);
    }
}
