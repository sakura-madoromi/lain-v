/* P1219 [USACO1.5] 八皇后 Checker Challenge (N = 8)
 *
 * Bitmask-pruned DFS backtracking exercising deep RV32I recursion stack,
 * shift/mask operations, and lexicographical ordering.
 * Prints first 3 solutions + exact total count (92).
 */

#include "../uart.h"
#include <stdint.h>

typedef struct {
    int n;
    int full_mask;
    int col_pos[16];
    int first3[3][16];
    int total;
} NQueensCtx;

static void nq_dfs(NQueensCtx *ctx, int row, int cols, int diag1, int diag2) {
    if (row == ctx->n) {
        if (ctx->total < 3) {
            for (int i = 0; i < ctx->n; i++) {
                ctx->first3[ctx->total][i] = ctx->col_pos[i];
            }
        }
        ctx->total++;
        return;
    }
    int avail = ctx->full_mask & ~(cols | diag1 | diag2);
    while (avail != 0) {
        int bit = avail & -avail;
        avail ^= bit;
        int c = 0;
        int tmp = bit;
        while ((tmp & 1) == 0) {
            tmp >>= 1;
            c++;
        }
        ctx->col_pos[row] = c + 1; /* 1-indexed per Luogu P1219 */
        nq_dfs(ctx, row + 1, cols | bit, (diag1 | bit) << 1, (diag2 | bit) >> 1);
    }
}

static int solve_nqueens(NQueensCtx *ctx, int n) {
    ctx->n = n;
    ctx->full_mask = (1 << n) - 1;
    ctx->total = 0;
    nq_dfs(ctx, 0, 0, 0, 0);
    return ctx->total;
}

#ifndef LAINV_NO_MAIN
static NQueensCtx g_nq;

int main(void) {
    int total = solve_nqueens(&g_nq, 8);
    uart_puts("P1219_nqueens:");
    for (int s = 0; s < 3 && s < total; s++) {
        uart_puts(" [");
        for (int i = 0; i < 8; i++) {
            if (i > 0) uart_putc(',');
            uart_putint(g_nq.first3[s][i]);
        }
        uart_putc(']');
    }
    uart_puts(" total=");
    uart_putint(total);
    uart_putc('\n');
    return total;
}
#endif
