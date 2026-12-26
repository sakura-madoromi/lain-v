/* P1601 高精度 A+B + P3374 树状数组 (Fenwick Tree / BIT)
 * ("十年 OI 一场空，不开 long long 见祖宗")
 *
 * Part A: 60-digit ASCII BigInt addition with full carry-ripple stress.
 * Part B: Fenwick tree `lowbit(x) = x & -x` point updates + range sums.
 */

#include "../uart.h"
#include <stdint.h>

static int str_len(const char *s) {
    int n = 0;
    while (s[n]) n++;
    return n;
}

static void bigint_add(const char *a, const char *b, char *out) {
    int i = str_len(a) - 1;
    int j = str_len(b) - 1;
    char rev[128];
    int k = 0;
    int carry = 0;
    while (i >= 0 || j >= 0 || carry > 0) {
        int da = (i >= 0) ? (a[i--] - '0') : 0;
        int db = (j >= 0) ? (b[j--] - '0') : 0;
        int s = da + db + carry;
        if (s >= 10) {
            s -= 10;
            carry = 1;
        } else {
            carry = 0;
        }
        rev[k++] = (char)('0' + s);
    }
    for (int p = 0; p < k; p++) {
        out[p] = rev[k - 1 - p];
    }
    out[k] = '\0';
}

#define BIT_MAXN 64

typedef struct {
    int n;
    int32_t tree[BIT_MAXN + 1];
} Fenwick;

static void bit_init(Fenwick *f, int n) {
    f->n = n;
    for (int i = 0; i <= n; i++) f->tree[i] = 0;
}

static void bit_add(Fenwick *f, int idx, int32_t delta) {
    for (int x = idx; x <= f->n; x += (x & -x)) {
        f->tree[x] += delta;
    }
}

static int32_t bit_prefix(const Fenwick *f, int idx) {
    int32_t s = 0;
    for (int x = idx; x > 0; x -= (x & -x)) {
        s += f->tree[x];
    }
    return s;
}

static int32_t bit_range(const Fenwick *f, int l, int r) {
    return bit_prefix(f, r) - bit_prefix(f, l - 1);
}

#ifndef LAINV_NO_MAIN
static Fenwick g_bit;

int main(void) {
    char sum1[128];
    char sum2[128];
    /* 1. 40-digit carry chain + non-trivial 40-digit sum */
    bigint_add("9999999999999999999999999999999999999999", "1", sum1);
    bigint_add("3141592653589793238462643383279502884197", "2718281828459045235360287471352662497757", sum2);

    /* 2. P3374 Fenwick tree on N=32 with positive/negative updates and range queries */
    bit_init(&g_bit, 32);
    for (int i = 1; i <= 32; i++) {
        bit_add(&g_bit, i, (i * 7 - 50));
    }
    static const int OPS_T[12] = {1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2};
    static const int OPS_A[12] = {5, 1, 16, 4, 32, 1, 1, 16, 17, 15, 24, 1};
    static const int OPS_B[12] = {100, 16, -45, 20, 77, 32, -20, 32, 33, 25, -80, 32};

    uart_puts("P1601_bigint: ");
    uart_puts(sum1);
    uart_putc(' ');
    uart_puts(sum2);
    uart_puts("\nP3374_bit:");

    int32_t checksum = 0;
    for (int i = 0; i < 12; i++) {
        if (OPS_T[i] == 1) {
            bit_add(&g_bit, OPS_A[i], OPS_B[i]);
        } else {
            int32_t ans = bit_range(&g_bit, OPS_A[i], OPS_B[i]);
            uart_putc(' ');
            uart_putint(ans);
            checksum = checksum * 31 + ans;
        }
    }
    uart_putc('\n');
    return checksum & 0x7FFFFFFF;
}
#endif
