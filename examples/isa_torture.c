#include "uart.h"

/* Uninitialized .bss array to verify ELF loader zero-fill */
static uint32_t bss_guard[4];
static uint8_t scratch_buf[16] __attribute__((aligned(4)));

static uint32_t __attribute__((noinline)) indirect_add(uint32_t x, uint32_t y) {
    return x + y;
}

static uint32_t __attribute__((noinline)) indirect_xor(uint32_t x, uint32_t y) {
    return x ^ y;
}

static void fail(int code) {
    uart_puts("isa_torture: FAIL ");
    uart_putint(code);
    uart_putc('\n');
    register int a0 asm("a0") = code;
    asm volatile("ecall" : : "r"(a0));
    __builtin_unreachable();
}

int main(void) {
    /* 1. Verify .bss zero-initialization */
    for (int i = 0; i < 4; i++) {
        if (bss_guard[i] != 0) fail(1);
    }

    /* 2. AUIPC + LUI */
    uint32_t pc_here = 0;
    uint32_t pc_next = 0;
    asm volatile(
        "auipc %0, 0\n"
        "auipc %1, 1\n"
        : "=r"(pc_here), "=r"(pc_next)
    );
    if ((pc_next - pc_here) != 0x1004u) fail(2);

    uint32_t lui_val = 0;
    asm volatile("lui %0, 0x12345" : "=r"(lui_val));
    if (lui_val != 0x12345000u) fail(3);

    /* 3. All shifts: sll, slli, srl, srli, sra, srai (with negative sign-fill & >31 noise) */
    uint32_t neg = 0x80000040u;
    uint32_t sh_reg = 0xFFFFFFE4u; /* low 5 bits = 4 */
    uint32_t r_sll, r_slli, r_srl, r_srli, r_sra, r_srai;
    asm volatile("sll  %0, %1, %2" : "=r"(r_sll)  : "r"(0x12345678u), "r"(sh_reg));
    asm volatile("slli %0, %1, 5"  : "=r"(r_slli) : "r"(0x00000003u));
    asm volatile("srl  %0, %1, %2" : "=r"(r_srl)  : "r"(neg), "r"(sh_reg));
    asm volatile("srli %0, %1, 4"  : "=r"(r_srli) : "r"(neg));
    asm volatile("sra  %0, %1, %2" : "=r"(r_sra)  : "r"(neg), "r"(sh_reg));
    asm volatile("srai %0, %1, 4"  : "=r"(r_srai) : "r"(neg));
    if (r_sll  != 0x23456780u) fail(4);
    if (r_slli != 0x00000060u) fail(5);
    if (r_srl  != 0x08000004u) fail(6);
    if (r_srli != 0x08000004u) fail(7);
    if (r_sra  != 0xF8000004u) fail(8);
    if (r_srai != 0xF8000004u) fail(9);

    /* 4. Bitwise ops: xor, xori, or, ori, and, andi + carry-chain add/sub */
    uint32_t a = 0x7FFFFFFFu;
    uint32_t b = 0x80000000u;
    uint32_t r_xor, r_xori, r_or, r_ori, r_and, r_andi, r_add, r_sub;
    asm volatile("xor  %0, %1, %2" : "=r"(r_xor)  : "r"(a), "r"(b));
    asm volatile("xori %0, %1, -1" : "=r"(r_xori) : "r"(0x0F0F0F0Fu));
    asm volatile("or   %0, %1, %2" : "=r"(r_or)   : "r"(0x00FF00FFu), "r"(0x0F0F0F0Fu));
    asm volatile("ori  %0, %1, 0x55" : "=r"(r_ori) : "r"(0xAA00u));
    asm volatile("and  %0, %1, %2" : "=r"(r_and)  : "r"(0xF0F0F0F0u), "r"(0x3C3C3C3Cu));
    asm volatile("andi %0, %1, 0x0FF" : "=r"(r_andi) : "r"(0x12345678u));
    asm volatile("add  %0, %1, %2" : "=r"(r_add)  : "r"(a), "r"(1u));
    asm volatile("sub  %0, %1, %2" : "=r"(r_sub)  : "r"(0u), "r"(1u));
    if (r_xor  != 0xFFFFFFFFu) fail(10);
    if (r_xori != 0xF0F0F0F0u) fail(11);
    if (r_or   != 0x0FFF0FFFu) fail(12);
    if (r_ori  != 0xAA55u)     fail(13);
    if (r_and  != 0x30303030u) fail(14);
    if (r_andi != 0x78u)       fail(15);
    if (r_add  != 0x80000000u) fail(16);
    if (r_sub  != 0xFFFFFFFFu) fail(17);

    /* 5. Set-less-than family: slt, sltu, slti, sltiu (signed vs unsigned sign-flip) */
    uint32_t r_slt, r_sltu, r_slti, r_sltiu;
    asm volatile("slt   %0, %1, %2" : "=r"(r_slt)   : "r"(b), "r"(a)); /* -2^31 < +2^31-1 => 1 */
    asm volatile("sltu  %0, %1, %2" : "=r"(r_sltu)  : "r"(b), "r"(a)); /* 2^31 < 2^31-1 => 0 */
    asm volatile("slti  %0, %1, -1" : "=r"(r_slti)  : "r"(0xFFFFFFFEu)); /* -2 < -1 => 1 */
    asm volatile("sltiu %0, %1, -1" : "=r"(r_sltiu) : "r"(0xFFFFFFFEu)); /* 0xFFFFFFFE < 0xFFFFFFFF => 1 */
    if (r_slt   != 1u) fail(18);
    if (r_sltu  != 0u) fail(19);
    if (r_slti  != 1u) fail(20);
    if (r_sltiu != 1u) fail(21);

    /* 6. Byte & Halfword memory ops: sb, sh, sw, lb, lbu, lh, lhu, lw */
    uint8_t *base = scratch_buf;
    asm volatile("sb %1, 0(%0)" : : "r"(base), "r"(0x85u) : "memory");
    asm volatile("sh %1, 2(%0)" : : "r"(base), "r"(0xF123u) : "memory");
    asm volatile("sw %1, 4(%0)" : : "r"(base), "r"(0xDEADBEEFu) : "memory");
    uint32_t r_lb, r_lbu, r_lh, r_lhu, r_lw;
    asm volatile("lb  %0, 0(%1)" : "=r"(r_lb)  : "r"(base) : "memory");
    asm volatile("lbu %0, 0(%1)" : "=r"(r_lbu) : "r"(base) : "memory");
    asm volatile("lh  %0, 2(%1)" : "=r"(r_lh)  : "r"(base) : "memory");
    asm volatile("lhu %0, 2(%1)" : "=r"(r_lhu) : "r"(base) : "memory");
    asm volatile("lw  %0, 4(%1)" : "=r"(r_lw)  : "r"(base) : "memory");
    if (r_lb  != 0xFFFFFF85u) fail(22);
    if (r_lbu != 0x00000085u) fail(23);
    if (r_lh  != 0xFFFFF123u) fail(24);
    if (r_lhu != 0x0000F123u) fail(25);
    if (r_lw  != 0xDEADBEEFu) fail(26);

    /* 7. All 6 branch opcodes (taken and not-taken) */
    int br_score = 0;
    uint32_t m1 = 0xFFFFFFFFu;
    uint32_t p1 = 1u;
    asm volatile("beq %1, %2, 1f; addi %0, %0, -100; 1: addi %0, %0, 1" : "+r"(br_score) : "r"(p1), "r"(p1));
    asm volatile("bne %1, %2, 1f; addi %0, %0, -100; 1: addi %0, %0, 1" : "+r"(br_score) : "r"(m1), "r"(p1));
    asm volatile("blt %1, %2, 1f; addi %0, %0, -100; 1: addi %0, %0, 1" : "+r"(br_score) : "r"(m1), "r"(p1));
    asm volatile("bge %1, %2, 1f; addi %0, %0, -100; 1: addi %0, %0, 1" : "+r"(br_score) : "r"(p1), "r"(m1));
    asm volatile("bltu %1, %2, 1f; addi %0, %0, -100; 1: addi %0, %0, 1" : "+r"(br_score) : "r"(p1), "r"(m1));
    asm volatile("bgeu %1, %2, 1f; addi %0, %0, -100; 1: addi %0, %0, 1" : "+r"(br_score) : "r"(m1), "r"(p1));
    /* Not-taken cases */
    asm volatile("bltu %1, %2, 1f; addi %0, %0, 1; 1:" : "+r"(br_score) : "r"(m1), "r"(p1));
    asm volatile("blt  %1, %2, 1f; addi %0, %0, 1; 1:" : "+r"(br_score) : "r"(p1), "r"(m1));
    if (br_score != 8) fail(27);

    /* 8. Indirect JALR function pointer table + FENCE */
    typedef uint32_t (*binop_fn)(uint32_t, uint32_t);
    volatile binop_fn table[2] = {indirect_add, indirect_xor};
    uint32_t j0 = table[0](19u, 23u);
    uint32_t j1 = table[1](j0, 0xFFu);
    asm volatile("fence iorw, iorw" : : : "memory");
    if (j0 != 42u || j1 != (42u ^ 0xFFu)) fail(28);

    uart_puts("isa_torture: PASS\n");

    /* 9. Halt via ECALL with a0 = 0 (complements EBREAK in start.S) */
    register int a0 asm("a0") = 0;
    asm volatile("ecall" : : "r"(a0));
    return 0;
}
