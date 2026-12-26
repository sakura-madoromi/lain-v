/*
 * NAVI OS Relocatable PIE Application Linker Script (RV32IM, flat address space)
 *
 * Linked with:
 *   rustc --target riscv32im-unknown-none-elf \
 *         -C relocation-model=pic \
 *         -C link-arg=-pie \
 *         -C link-arg=-Bsymbolic \
 *         -C link-arg=--no-dynamic-linker \
 *         -C link-arg=-T<path/to/app.ld>
 *
 * Layout properties for navi-kernel's PIE ELF32 loader:
 * - Single contiguous PT_LOAD segment starting at virtual offset 0x00000000
 *   (no 4 KiB MMU page gaps wasted in 2 MiB flat RAM).
 * - ELF e_entry points to `_start` at offset 0 of `.text.entry`.
 * - PT_DYNAMIC exposes `.dynamic` (DT_RELA / DT_RELASZ / DT_RELAENT) for
 *   applying R_RISCV_RELATIVE relocations at arbitrary load base `base`:
 *     *(u32 *)(base + r_offset) = base + r_addend
 * - `.bss` sits at the tail of PT_LOAD (`p_memsz - p_filesz` zero-filled by loader).
 */

ENTRY(_start)

PHDRS
{
    load    PT_LOAD    FLAGS(7); /* R | W | X (flat RAM, no MMU) */
    dynamic PT_DYNAMIC FLAGS(6); /* R | W */
}

SECTIONS
{
    . = 0x00000000;

    .text : ALIGN(4) {
        KEEP(*(.text.entry))
        *(.text .text.*)
    } :load

    .rodata : ALIGN(4) {
        KEEP(*(.rodata.navi_header))
        *(.rodata .rodata.*)
        *(.srodata .srodata.*)
    } :load

    .rela.dyn : ALIGN(4) {
        *(.rela.init)
        *(.rela.text .rela.text.*)
        *(.rela.rodata .rela.rodata.*)
        *(.rela.data.rel.ro .rela.data.rel.ro.*)
        *(.rela.data .rela.data.*)
        *(.rela.got)
        *(.rela.sdata .rela.sdata.*)
        *(.rela.bss .rela.bss.*)
        *(.rela.plt)
    } :load

    .dynamic : ALIGN(4) {
        *(.dynamic)
    } :load :dynamic

    .data.rel.ro : ALIGN(4) {
        *(.data.rel.ro.local*)
        *(.data.rel.ro .data.rel.ro.*)
    } :load

    .got : ALIGN(4) {
        *(.got.plt)
        *(.got)
    } :load

    .data : ALIGN(4) {
        *(.data .data.*)
        *(.sdata .sdata.*)
    } :load

    .bss (NOLOAD) : ALIGN(16) {
        __bss_start = .;
        *(.sbss .sbss.*)
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    } :load

    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment)
        *(.riscv.attributes)
    }
}
