/*
 * NAVI OS Kernel Linker Script (RV32IM, static ET_EXEC loaded at 0x0000_0000)
 *
 * Memory Map (2 MiB RAM: 0x0000_0000..0x001F_FFFF):
 *   0x0000_0000..0x0006_FFFF  Kernel code, rodata, data, bss (448 KiB max)
 *   0x0007_0000..0x0007_FFFF  Kernel stack (64 KiB, grows down from 0x0008_0000)
 *   0x0008_0000..0x001F_FFFF  8 fixed app slots x 192 KiB (0x30000 each)
 */

ENTRY(_start)

MEMORY
{
    RAM (rwx) : ORIGIN = 0x00000000, LENGTH = 448K
}

__stack_top = 0x00080000;
__kernel_end_limit = 0x00070000;

SECTIONS
{
    . = 0x00000000;

    .text : ALIGN(4) {
        KEEP(*(.text.entry))
        *(.text .text.*)
    } > RAM

    .rodata : ALIGN(4) {
        *(.rodata .rodata.*)
        *(.srodata .srodata.*)
    } > RAM

    .data : ALIGN(4) {
        __data_start = .;
        *(.data .data.*)
        *(.sdata .sdata.*)
        . = ALIGN(4);
        __data_end = .;
    } > RAM

    .bss (NOLOAD) : ALIGN(16) {
        __bss_start = .;
        *(.sbss .sbss.*)
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    } > RAM

    __kernel_end = .;

    ASSERT(__kernel_end <= __kernel_end_limit, "navi-kernel exceeds 448 KiB (collides with 64 KiB kernel stack)")

    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment)
        *(.riscv.attributes)
    }
}
