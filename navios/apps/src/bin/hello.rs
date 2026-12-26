#![no_std]
#![no_main]

#[path = "../mem_safe.rs"]
mod mem_safe;

use navi_sdk::abi::{
    BACKEND_CUDA_FP16, BACKEND_CUDA_GPUVM_FP16, BACKEND_CUDA_GPUVM_W8A16, BACKEND_CUDA_W8A16,
    BACKEND_PYTORCH, BACKEND_REF,
};
use navi_sdk::{println, process, sys, time};

fn backend_name(id: u32) -> &'static str {
    match id {
        BACKEND_REF => "ref",
        BACKEND_CUDA_FP16 => "cuda-fp16",
        BACKEND_CUDA_W8A16 => "cuda-w8a16",
        BACKEND_CUDA_GPUVM_FP16 => "cuda-gpuvm-fp16",
        BACKEND_CUDA_GPUVM_W8A16 => "cuda-gpuvm-w8a16",
        BACKEND_PYTORCH => "pytorch",
        _ => "unknown",
    }
}

#[navi_sdk::main(future_bytes = 2048, stack = 4096)]
async fn main() -> i32 {
    println!("Hello, Wired!");
    println!(
        "pid={} ppid={} bg={} cwd={}",
        process::id(),
        process::ppid(),
        u8::from(process::is_background()),
        process::cwd()
    );
    let args = process::args();
    if args.is_empty() {
        println!("args=<none>");
    } else {
        println!("args={}", args);
    }

    match sys::info() {
        Ok(si) => {
            println!(
                "backend={} ({}) ram={}/{} B procs={}",
                backend_name(si.backend_id),
                si.backend_id,
                si.ram_used_bytes,
                si.ram_total_bytes,
                si.active_procs
            );
            println!("uptime={}ms cycles={}", si.uptime_ms, si.cycles);
        }
        Err(e) => {
            println!("sys::info failed: {}", e);
        }
    }

    let t0 = time::now_ms();
    time::sleep_ms(50).await;
    let elapsed = time::now_ms().saturating_sub(t0);
    println!("slept={}ms", elapsed);
    0
}
