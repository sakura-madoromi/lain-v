/* Freestanding pure-RV32I compiler runtime helpers (libgcc/compiler-rt subset).
 * Allows arbitrary C/OI programs using *, /, %, memcpy, memset to run on pure RV32I
 * without hardware M-extension instructions.
 */

#include <stddef.h>
#include <stdint.h>

uint32_t __mulsi3(uint32_t a, uint32_t b) {
    uint32_t res = 0;
    while (b != 0) {
        if (b & 1u) {
            res += a;
        }
        a <<= 1;
        b >>= 1;
    }
    return res;
}

static void udivmod_u32(uint32_t n, uint32_t d, uint32_t *q_out, uint32_t *r_out) {
    if (d == 0) {
        if (q_out) *q_out = 0xFFFFFFFFu;
        if (r_out) *r_out = n;
        return;
    }
    uint32_t q = 0;
    uint32_t r = 0;
    for (int i = 31; i >= 0; i--) {
        r = (r << 1) | ((n >> i) & 1u);
        if (r >= d) {
            r -= d;
            q |= (1u << i);
        }
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = r;
}

uint32_t __udivsi3(uint32_t a, uint32_t b) {
    uint32_t q;
    udivmod_u32(a, b, &q, (uint32_t *)0);
    return q;
}

uint32_t __umodsi3(uint32_t a, uint32_t b) {
    uint32_t r;
    udivmod_u32(a, b, (uint32_t *)0, &r);
    return r;
}

static uint32_t abs_u32(int32_t x) {
    if (x < 0) {
        return (uint32_t)(-(x + 1)) + 1u;
    }
    return (uint32_t)x;
}

int32_t __divsi3(int32_t a, int32_t b) {
    if (b == 0) return -1;
    if (a == (-2147483647 - 1) && b == -1) return a;
    uint32_t q;
    udivmod_u32(abs_u32(a), abs_u32(b), &q, (uint32_t *)0);
    int neg = (a < 0) ^ (b < 0);
    return neg ? (int32_t)(0u - q) : (int32_t)q;
}

int32_t __modsi3(int32_t a, int32_t b) {
    if (b == 0) return a;
    if (a == (-2147483647 - 1) && b == -1) return 0;
    uint32_t r;
    udivmod_u32(abs_u32(a), abs_u32(b), (uint32_t *)0, &r);
    return (a < 0) ? (int32_t)(0u - r) : (int32_t)r;
}

void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) {
        d[i] = s[i];
    }
    return dst;
}

void *memset(void *dst, int c, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    uint8_t v = (uint8_t)c;
    for (size_t i = 0; i < n; i++) {
        d[i] = v;
    }
    return dst;
}
