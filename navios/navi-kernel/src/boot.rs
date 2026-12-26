//! RV32IM bare-metal entry point and app stack-switch trampoline.

#[cfg(target_arch = "riscv32")]
core::arch::global_asm!(
    r#"
    .section .text.entry, "ax"
    .globl _start
    .align 2
_start:
    lui  sp, 0x80
    la   t0, __bss_start
    la   t1, __bss_end
1:
    bgeu t0, t1, 2f
    sw   zero, 0(t0)
    addi t0, t0, 4
    j    1b
2:
    call kmain
3:
    ebreak
    j    3b

    .section .text.navios_app_call, "ax"
    .globl navios_app_call
    .align 2
navios_app_call:
    addi sp, sp, -16
    sw   ra, 12(sp)
    sw   s0, 8(sp)
    mv   s0, sp
    mv   t0, a0
    mv   a0, a1
    mv   a1, a2
    mv   a2, a3
    mv   a3, a4
    mv   sp, a5
    jalr ra, t0, 0
    mv   sp, s0
    lw   s0, 8(sp)
    lw   ra, 12(sp)
    addi sp, sp, 16
    ret
"#
);

extern "C" {
    /// Invoke a loaded PIE app `_start(cmd, arg0, arg1, out)` on its dedicated slot stack.
    #[cfg(target_arch = "riscv32")]
    pub fn navios_app_call(
        entry: usize,
        cmd: u32,
        arg0: usize,
        arg1: usize,
        out: *mut navi_abi::PollOutcome,
        app_sp: usize,
    ) -> i32;

    static __kernel_end: u8;
}

/// Return the end address of the static kernel image (code + rodata + data + bss).
#[inline]
pub fn kernel_image_end() -> usize {
    unsafe { (&__kernel_end as *const u8) as usize }
}
