//! Lain-V SoC MMIO registers and low-level volatile hardware helpers.

#![allow(dead_code)]

use core::ptr::{read_volatile, write_volatile};

// --- Memory Layout (2 MiB RAM) ---
pub const RAM_BASE: usize = 0x0000_0000;
pub const RAM_TOTAL_BYTES: usize = 2 * 1024 * 1024;
pub const KERNEL_RAM_BYTES: usize = 512 * 1024; // 0x0000_0000..0x0007_FFFF (incl. 64 KiB stack)
pub const APP_REGION_BASE: usize = 0x0008_0000;
pub const SLOT_COUNT: usize = 8;
pub const SLOT_SIZE: usize = 0x0003_0000; // 192 KiB per slot
pub const APP_STACK_SIZE: usize = 16 * 1024; // 16 KiB per slot (top of slot)
pub const APP_MEM_LIMIT: usize = SLOT_SIZE - APP_STACK_SIZE; // 176 KiB loadable image + .bss

// --- UART (0x1000_0000..0x1000_000C) ---
pub const UART_TX_ADDR: u32 = 0x1000_0000;
pub const UART_RX_DATA_ADDR: u32 = 0x1000_0004;
pub const UART_STATUS_ADDR: u32 = 0x1000_0008;
pub const UART_RX_LEN_ADDR: u32 = 0x1000_000C;

pub const UART_RX_EMPTY: u32 = 0xFFFF_FFFF;
pub const UART_STATUS_RX_READY: u32 = 1 << 0;
pub const UART_STATUS_TX_READY: u32 = 1 << 1;
pub const UART_STATUS_RX_EOF: u32 = 1 << 2;

// --- Virtual Frame NIC (0x1000_0100..0x1000_0120 + buffers) ---
pub const NIC_STATUS_ADDR: u32 = 0x1000_0100;
pub const NIC_RX_LEN_ADDR: u32 = 0x1000_0104;
pub const NIC_TX_LEN_ADDR: u32 = 0x1000_0108;
pub const NIC_CMD_ADDR: u32 = 0x1000_010C;
pub const NIC_MAC_LO_ADDR: u32 = 0x1000_0110;
pub const NIC_MAC_HI_ADDR: u32 = 0x1000_0114;
pub const NIC_WAIT_RX_ADDR: u32 = 0x1000_0118;
pub const NIC_RX_PKTS_ADDR: u32 = 0x1000_011C;
pub const NIC_TX_PKTS_ADDR: u32 = 0x1000_0120;

pub const NIC_RX_BUF_BASE: u32 = 0x1000_1000;
pub const NIC_TX_BUF_BASE: u32 = 0x1000_2000;
pub const NIC_BUF_SIZE: usize = 1536;

pub const NIC_STATUS_RX_READY: u32 = 1 << 0;
pub const NIC_STATUS_TX_READY: u32 = 1 << 1;
pub const NIC_STATUS_LINK_UP: u32 = 1 << 2;

pub const NIC_CMD_TX_SEND: u32 = 1;
pub const NIC_CMD_RX_POP: u32 = 2;

// --- System Telemetry & Shutdown (0x1000_0200..0x1000_0234) ---
pub const SYS_UPTIME_MS_ADDR: u32 = 0x1000_0200;
pub const SYS_CYCLES_LO_ADDR: u32 = 0x1000_0204;
pub const SYS_WINDOWS_LO_ADDR: u32 = 0x1000_0208;
pub const SYS_MDU_OPS_LO_ADDR: u32 = 0x1000_020C;
pub const SYS_RAM_BYTES_ADDR: u32 = 0x1000_0210;
pub const SYS_BACKEND_ID_ADDR: u32 = 0x1000_0214;
pub const SYS_SHADOW_MISMATCHES_ADDR: u32 = 0x1000_0218;
pub const SYS_MIN_MARGIN_Q16_ADDR: u32 = 0x1000_021C;
pub const SYS_CYCLES_HI_ADDR: u32 = 0x1000_0220;
pub const SYS_WINDOWS_HI_ADDR: u32 = 0x1000_0224;
pub const SYS_WALL_MS_ADDR: u32 = 0x1000_0228;
pub const SYS_IDLE_PAUSES_ADDR: u32 = 0x1000_022C;
pub const SYS_IDLE_MS_ADDR: u32 = 0x1000_0230;
pub const SYS_SHUTDOWN_ADDR: u32 = 0x1000_0234;

// --- Virtual Timer (0x1000_0300..0x1000_0310) ---
pub const TIMER_NOW_MS_LO_ADDR: u32 = 0x1000_0300;
pub const TIMER_NOW_MS_HI_ADDR: u32 = 0x1000_0304;
pub const TIMER_CMP_MS_LO_ADDR: u32 = 0x1000_0308;
pub const TIMER_CMP_MS_HI_ADDR: u32 = 0x1000_030C;
pub const TIMER_CTRL_ADDR: u32 = 0x1000_0310;

pub const TIMER_CTRL_ARMED: u32 = 1 << 0;
pub const TIMER_CTRL_FIRED: u32 = 1 << 1;

// --- Event Controller (0x1000_0400..0x1000_0414) ---
pub const EVT_PENDING_ADDR: u32 = 0x1000_0400;
pub const EVT_ACK_ADDR: u32 = 0x1000_0404;
pub const EVT_SW_WAKE_ADDR: u32 = 0x1000_0408;
pub const EVT_WAIT_MASK_ADDR: u32 = 0x1000_040C;
pub const EVT_WAIT_TIMEOUT_MS_ADDR: u32 = 0x1000_0410;
pub const EVT_WAIT_ADDR: u32 = 0x1000_0414;

pub const EVT_HW_UART_RX: u32 = 1 << 0;
pub const EVT_HW_NET_RX: u32 = 1 << 1;
pub const EVT_HW_TIMER: u32 = 1 << 2;
pub const EVT_HW_DISK: u32 = 1 << 3;
pub const EVT_HW_WAKE: u32 = 1 << 4;
pub const EVT_HW_ALL: u32 = 0x1F;

// --- Virtual Block Device (0x1000_0500..0x1000_0510 + 0x1000_3000..0x1000_31FF) ---
pub const BLK_STATUS_ADDR: u32 = 0x1000_0500;
pub const BLK_NUM_SECTORS_ADDR: u32 = 0x1000_0504;
pub const BLK_SECTOR_IDX_ADDR: u32 = 0x1000_0508;
pub const BLK_CMD_ADDR: u32 = 0x1000_050C;
pub const BLK_ERR_CODE_ADDR: u32 = 0x1000_0510;

pub const BLK_DATA_BUF_BASE: u32 = 0x1000_3000;
pub const BLK_SECTOR_SIZE: usize = 512;

pub const BLK_STATUS_PRESENT: u32 = 1 << 0;
pub const BLK_STATUS_READY: u32 = 1 << 1;
pub const BLK_STATUS_ERROR: u32 = 1 << 2;
pub const BLK_STATUS_READONLY: u32 = 1 << 3;

pub const BLK_CMD_READ_SECTOR: u32 = 1;
pub const BLK_CMD_WRITE_SECTOR: u32 = 2;
pub const BLK_CMD_FLUSH: u32 = 3;

pub const BLK_ERR_OK: u32 = 0;
pub const BLK_ERR_NO_DISK: u32 = 1;
pub const BLK_ERR_OUT_OF_RANGE: u32 = 2;
pub const BLK_ERR_IO_ERROR: u32 = 3;
pub const BLK_ERR_READONLY: u32 = 4;

// --- Volatile Register Helpers ---

#[inline]
pub fn read_u32(addr: u32) -> u32 {
    unsafe { read_volatile(addr as *const u32) }
}

#[inline]
pub fn write_u32(addr: u32, val: u32) {
    unsafe { write_volatile(addr as *mut u32, val) }
}

#[inline]
pub fn read_u8(addr: u32) -> u8 {
    unsafe { read_volatile(addr as *const u8) }
}

#[inline]
pub fn write_u8(addr: u32, val: u8) {
    unsafe { write_volatile(addr as *mut u8, val) }
}

#[inline]
pub fn read_u16(addr: u32) -> u16 {
    unsafe { read_volatile(addr as *const u16) }
}

#[inline]
pub fn write_u16(addr: u32, val: u16) {
    unsafe { write_volatile(addr as *mut u16, val) }
}

// --- UART Helpers ---

#[inline]
pub fn uart_putc(b: u8) {
    write_u8(UART_TX_ADDR, b);
}

pub fn uart_write_bytes(bytes: &[u8]) {
    for &b in bytes {
        uart_putc(b);
    }
}

pub fn uart_write_str(s: &str) {
    uart_write_bytes(s.as_bytes());
}

#[inline]
pub fn uart_status() -> u32 {
    read_u32(UART_STATUS_ADDR)
}

#[inline]
pub fn uart_rx_ready() -> bool {
    (uart_status() & UART_STATUS_RX_READY) != 0
}

#[inline]
pub fn uart_rx_eof() -> bool {
    let st = uart_status();
    (st & UART_STATUS_RX_EOF) != 0 && (st & UART_STATUS_RX_READY) == 0
}

#[inline]
pub fn uart_try_getc() -> Option<u8> {
    if (uart_status() & UART_STATUS_RX_READY) == 0 {
        return None;
    }
    let val = read_u32(UART_RX_DATA_ADDR);
    if val == UART_RX_EMPTY {
        None
    } else {
        Some((val & 0xFF) as u8)
    }
}

// --- Timer Helpers ---

#[inline]
pub fn timer_now_ms() -> u64 {
    loop {
        let hi1 = read_u32(TIMER_NOW_MS_HI_ADDR);
        let lo = read_u32(TIMER_NOW_MS_LO_ADDR);
        let hi2 = read_u32(TIMER_NOW_MS_HI_ADDR);
        if hi1 == hi2 {
            return ((hi1 as u64) << 32) | (lo as u64);
        }
    }
}

#[inline]
pub fn timer_arm(deadline_ms: u64) {
    write_u32(TIMER_CMP_MS_LO_ADDR, deadline_ms as u32);
    write_u32(TIMER_CMP_MS_HI_ADDR, (deadline_ms >> 32) as u32);
    write_u32(TIMER_CTRL_ADDR, TIMER_CTRL_FIRED | TIMER_CTRL_ARMED);
}

#[inline]
pub fn timer_disarm() {
    write_u32(TIMER_CTRL_ADDR, TIMER_CTRL_FIRED);
}

// --- Event Controller Helpers ---

#[inline]
pub fn evt_pending() -> u32 {
    read_u32(EVT_PENDING_ADDR)
}

#[inline]
pub fn evt_ack(mask: u32) {
    if mask != 0 {
        write_u32(EVT_ACK_ADDR, mask);
    }
}

#[inline]
pub fn evt_wait(mask: u32, timeout_ms: u32) -> u32 {
    write_u32(EVT_WAIT_MASK_ADDR, mask & EVT_HW_ALL);
    write_u32(EVT_WAIT_TIMEOUT_MS_ADDR, timeout_ms);
    read_u32(EVT_WAIT_ADDR)
}

// --- System Telemetry Helpers ---

#[inline]
pub fn sys_cycles() -> u64 {
    loop {
        let hi1 = read_u32(SYS_CYCLES_HI_ADDR);
        let lo = read_u32(SYS_CYCLES_LO_ADDR);
        let hi2 = read_u32(SYS_CYCLES_HI_ADDR);
        if hi1 == hi2 {
            return ((hi1 as u64) << 32) | (lo as u64);
        }
    }
}

#[inline]
pub fn sys_windows() -> u64 {
    loop {
        let hi1 = read_u32(SYS_WINDOWS_HI_ADDR);
        let lo = read_u32(SYS_WINDOWS_LO_ADDR);
        let hi2 = read_u32(SYS_WINDOWS_HI_ADDR);
        if hi1 == hi2 {
            return ((hi1 as u64) << 32) | (lo as u64);
        }
    }
}

#[inline]
pub fn sys_mdu_ops() -> u64 {
    read_u32(SYS_MDU_OPS_LO_ADDR) as u64
}

#[inline]
pub fn sys_uptime_ms() -> u64 {
    timer_now_ms()
}

#[inline]
pub fn sys_ram_bytes() -> u32 {
    let v = read_u32(SYS_RAM_BYTES_ADDR);
    if v == 0 {
        RAM_TOTAL_BYTES as u32
    } else {
        v
    }
}

#[inline]
pub fn sys_backend_id() -> u32 {
    read_u32(SYS_BACKEND_ID_ADDR)
}

#[inline]
pub fn sys_shadow_mismatches() -> u32 {
    read_u32(SYS_SHADOW_MISMATCHES_ADDR)
}

#[inline]
pub fn sys_min_margin_q16() -> i32 {
    read_u32(SYS_MIN_MARGIN_Q16_ADDR) as i32
}

#[inline]
pub fn sys_wall_ms() -> u32 {
    read_u32(SYS_WALL_MS_ADDR)
}

#[inline]
pub fn sys_idle_pauses() -> u32 {
    read_u32(SYS_IDLE_PAUSES_ADDR)
}

#[inline]
pub fn sys_idle_ms() -> u32 {
    read_u32(SYS_IDLE_MS_ADDR)
}

pub fn backend_name(id: u32) -> &'static str {
    match id {
        navi_abi::BACKEND_REF => "Ref",
        navi_abi::BACKEND_CUDA_FP16 => "CUDA-FP16",
        navi_abi::BACKEND_CUDA_W8A16 => "CUDA-W8A16",
        navi_abi::BACKEND_CUDA_GPUVM_FP16 => "CUDA-GPUVM-FP16",
        navi_abi::BACKEND_CUDA_GPUVM_W8A16 => "CUDA-GPUVM-W8A16",
        navi_abi::BACKEND_PYTORCH => "PyTorch",
        _ => "Unknown",
    }
}

/// Request host SoC shutdown with exit code (`SYS_SHUTDOWN_ADDR` stores `code + 1`).
pub fn sys_shutdown(exit_code: i32) -> ! {
    let val = if exit_code <= 0 {
        1u32
    } else {
        (exit_code as u32).saturating_add(1)
    };
    write_u32(SYS_SHUTDOWN_ADDR, val);
    loop {
        #[cfg(target_arch = "riscv32")]
        unsafe {
            core::arch::asm!("ebreak");
        }
    }
}

// --- Neural-CPU-safe u64 helpers (avoid 3-hop carry and dual-RAW compare windows) ---

#[inline(never)]
pub fn u64_lt(a: u64, b: u64) -> bool {
    let ah = (a >> 32) as u32;
    let bh = (b >> 32) as u32;
    if ah < bh {
        return true;
    }
    if ah > bh {
        return false;
    }
    let al = a as u32;
    let bl = b as u32;
    al < bl
}

#[inline(never)]
pub fn u64_min(a: u64, b: u64) -> u64 {
    if u64_lt(a, b) {
        a
    } else {
        b
    }
}

#[inline(never)]
fn u32_carry(sum: u32, orig: u32) -> u32 {
    if sum < orig {
        1
    } else {
        0
    }
}

#[inline(never)]
pub fn u64_sat_add(a: u64, b: u64) -> u64 {
    let al = a as u32;
    let ah = (a >> 32) as u32;
    let bl = b as u32;
    let bh = (b >> 32) as u32;

    let lo = al.wrapping_add(bl);
    let c0 = u32_carry(lo, al);
    let hi0 = ah.wrapping_add(bh);
    let c1 = u32_carry(hi0, ah);
    if core::hint::black_box(c1) != 0 {
        return u64::MAX;
    }
    let hi = hi0.wrapping_add(c0);
    let c2 = u32_carry(hi, hi0);
    if core::hint::black_box(c2) != 0 {
        return u64::MAX;
    }
    ((hi as u64) << 32) | (lo as u64)
}
