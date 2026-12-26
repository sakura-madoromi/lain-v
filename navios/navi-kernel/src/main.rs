//! NAVI OS bare-metal RV32IM kernel entry point and panic handler.

#![no_std]
#![no_main]

#[macro_use]
mod fmt;
mod block;
mod boot;
mod executor;
mod loader;
#[path = "../../apps/src/mem_safe.rs"]
mod mem_safe;
mod mmio;
mod net;
mod proc;
mod shell;

use core::panic::PanicInfo;

#[no_mangle]
pub extern "C" fn kmain() -> ! {
    let ram_kib = mmio::sys_ram_bytes() / 1024;
    let bid = mmio::sys_backend_id();
    kprintln!(
        "NAVI OS 0.1.0 (riscv32im, {} KiB RAM, backend={})",
        ram_kib,
        mmio::backend_name(bid)
    );
    kprintln!(
        "kernel image end: 0x{:08x} (app slots: 8 x {} KiB @ 0x{:08x})",
        boot::kernel_image_end(),
        mmio::SLOT_SIZE / 1024,
        mmio::APP_REGION_BASE
    );

    match block::init_mount() {
        Ok((sectors, ro)) => {
            let mode = if ro { "ro" } else { "rw" };
            kprintln!("fs: mounted NAVIFS01 ({} sectors, {})", sectors, mode);
        }
        Err(e) => {
            kprintln!(
                "fs: warning: mount failed ({}), continuing without disk",
                block::fs_err_str(e)
            );
        }
    }

    let link_up = net::init();
    let mac = net::mac_addr();
    kprintln!(
        "net: {} mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} ip={}.{}.{}.{}",
        if link_up { "up" } else { "down" },
        mac[0],
        mac[1],
        mac[2],
        mac[3],
        mac[4],
        mac[5],
        net::GUEST_IP[0],
        net::GUEST_IP[1],
        net::GUEST_IP[2],
        net::GUEST_IP[3],
    );

    shell::init();
    executor::run_forever();
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    kprintln!("[kernel panic] {}", info);
    mmio::sys_shutdown(1);
}
