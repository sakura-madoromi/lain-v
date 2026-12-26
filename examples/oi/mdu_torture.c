/* Exhaustive bare-metal RV32M instruction torture test covering all 8 M-extension ops:
 * MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU (including div-by-zero, INT_MIN/-1, signed/unsigned corners).
 */
#include "../uart.h"

static inline uint32_t insn_mul(uint32_t a, uint32_t b) {
    uint32_t r;
    __asm__ volatile("mul %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static inline uint32_t insn_mulh(uint32_t a, uint32_t b) {
    uint32_t r;
    __asm__ volatile("mulh %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static inline uint32_t insn_mulhsu(uint32_t a, uint32_t b) {
    uint32_t r;
    __asm__ volatile("mulhsu %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static inline uint32_t insn_mulhu(uint32_t a, uint32_t b) {
    uint32_t r;
    __asm__ volatile("mulhu %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static inline uint32_t insn_div(uint32_t a, uint32_t b) {
    uint32_t r;
    __asm__ volatile("div %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static inline uint32_t insn_divu(uint32_t a, uint32_t b) {
    uint32_t r;
    __asm__ volatile("divu %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static inline uint32_t insn_rem(uint32_t a, uint32_t b) {
    uint32_t r;
    __asm__ volatile("rem %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static inline uint32_t insn_remu(uint32_t a, uint32_t b) {
    uint32_t r;
    __asm__ volatile("remu %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

static void fail(int code) {
    uart_puts("mdu_torture: FAIL ");
    uart_putint(code);
    uart_putc('\n');
    __asm__ volatile("mv a0, %0; ebreak" :: "r"(code));
    for (;;) {}
}

int main(void) {
    /* 1. MUL / MULH / MULHSU / MULHU */
    if (insn_mul(0x12345678u, 0x9ABCDEF0u) != 0x242D2080u) fail(1);
    if (insn_mul(0xFFFFFFFFu, 0xFFFFFFFFu) != 1u) fail(2);
    if (insn_mulh(0x80000000u, 0x80000000u) != 0x40000000u) fail(3);
    if (insn_mulh(0x80000000u, 2u) != 0xFFFFFFFFu) fail(4);
    if (insn_mulh(0xFFFFFFFFu, 0xFFFFFFFFu) != 0u) fail(5);
    if (insn_mulh(0xFFFFFFFFu, 1u) != 0xFFFFFFFFu) fail(6);
    if (insn_mulhsu(0x80000000u, 0xFFFFFFFFu) != 0x80000000u) fail(7);
    if (insn_mulhsu(0xFFFFFFFFu, 0xFFFFFFFFu) != 0xFFFFFFFFu) fail(8);
    if (insn_mulhu(0xFFFFFFFFu, 0xFFFFFFFFu) != 0xFFFFFFFEu) fail(9);
    if (insn_mulhu(0x80000000u, 0x80000000u) != 0x40000000u) fail(10);

    /* 2. DIV / DIVU / REM / REMU including RISC-V div-by-zero & INT_MIN/-1 traps */
    if (insn_div(0x80000000u, 0xFFFFFFFFu) != 0x80000000u) fail(11);
    if (insn_rem(0x80000000u, 0xFFFFFFFFu) != 0u) fail(12);
    if (insn_div(12345u, 0u) != 0xFFFFFFFFu) fail(13);
    if (insn_divu(12345u, 0u) != 0xFFFFFFFFu) fail(14);
    if (insn_rem(12345u, 0u) != 12345u) fail(15);
    if (insn_remu(12345u, 0u) != 12345u) fail(16);
    if (insn_div((uint32_t)-7, 3u) != (uint32_t)-2) fail(17);
    if (insn_rem((uint32_t)-7, 3u) != (uint32_t)-1) fail(18);
    if (insn_rem(7u, (uint32_t)-3) != 1u) fail(19);
    if (insn_rem((uint32_t)-7, (uint32_t)-3) != (uint32_t)-1) fail(20);
    if (insn_divu(0xFFFFFFFFu, 0x80000000u) != 1u) fail(21);
    if (insn_remu(0xFFFFFFFFu, 0x80000000u) != 0x7FFFFFFFu) fail(22);

    /* 3. Chained mixed RV32I + RV32M accumulator hash */
    uint32_t acc = 0x13579BDFu;
    for (uint32_t i = 1; i <= 32; ++i) {
        uint32_t a = acc ^ (i * 2654435761u);
        uint32_t b = (i * 0x01010101u) | 1u;
        acc ^= insn_mul(a, b);
        acc += insn_mulh(a, b) ^ insn_mulhsu(a, b) ^ insn_mulhu(a, b);
        acc ^= insn_div(a, b) + insn_divu(a, b);
        acc += insn_rem(a, b) ^ insn_remu(a, b);
    }

    uart_puts("mdu_torture: PASS hash=");
    uart_putu32(acc);
    uart_putc('\n');
    return 0;
}
