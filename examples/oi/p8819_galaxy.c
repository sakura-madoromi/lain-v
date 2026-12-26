/* P8819 [CSP-S 2022 T3] 星战 / galaxy ("不可以，总司令")
 *
 * Dual-32-bit randomized Sum-Hash exact solution (NOT naive "always NO"!).
 * Supports all 4 graph operations:
 *   1 u v : destroy directed edge u -> v
 *   2 v   : destroy all currently active edges entering v
 *   3 u v : repair directed edge u -> v
 *   4 v   : repair all original edges entering v
 * Outputs YES iff every vertex has out-degree == 1 (all-cycle reachability theorem).
 */

#include "../uart.h"
#include <stdint.h>

#define GALAXY_MAXN 32

typedef struct {
    int n;
    uint32_t w1[GALAXY_MAXN];
    uint32_t w2[GALAXY_MAXN];
    uint32_t orig_in1[GALAXY_MAXN];
    uint32_t orig_in2[GALAXY_MAXN];
    uint32_t cur_in1[GALAXY_MAXN];
    uint32_t cur_in2[GALAXY_MAXN];
    uint32_t target1;
    uint32_t target2;
    uint32_t cur_sum1;
    uint32_t cur_sum2;
} GalaxyState;

static uint32_t galaxy_mix(uint32_t x) {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

static void galaxy_init(GalaxyState *g, int n) {
    g->n = n;
    g->target1 = 0;
    g->target2 = 0;
    g->cur_sum1 = 0;
    g->cur_sum2 = 0;
    for (int i = 0; i < n; i++) {
        g->w1[i] = galaxy_mix((uint32_t)(i + 1) * 0x45D9F3Bu);
        g->w2[i] = galaxy_mix((uint32_t)(i + 101) * 0x119DE1F3u);
        g->target1 += g->w1[i];
        g->target2 += g->w2[i];
        g->orig_in1[i] = 0;
        g->orig_in2[i] = 0;
        g->cur_in1[i] = 0;
        g->cur_in2[i] = 0;
    }
}

static void galaxy_add_init_edge(GalaxyState *g, int u, int v) {
    g->orig_in1[v] += g->w1[u];
    g->orig_in2[v] += g->w2[u];
    g->cur_in1[v] += g->w1[u];
    g->cur_in2[v] += g->w2[u];
    g->cur_sum1 += g->w1[u];
    g->cur_sum2 += g->w2[u];
}

static int galaxy_apply_op(GalaxyState *g, int type, int u, int v) {
    if (type == 1) {
        /* destroy u -> v */
        g->cur_in1[v] -= g->w1[u];
        g->cur_in2[v] -= g->w2[u];
        g->cur_sum1 -= g->w1[u];
        g->cur_sum2 -= g->w2[u];
    } else if (type == 2) {
        /* destroy all active edges into v */
        g->cur_sum1 -= g->cur_in1[v];
        g->cur_sum2 -= g->cur_in2[v];
        g->cur_in1[v] = 0;
        g->cur_in2[v] = 0;
    } else if (type == 3) {
        /* repair u -> v */
        g->cur_in1[v] += g->w1[u];
        g->cur_in2[v] += g->w2[u];
        g->cur_sum1 += g->w1[u];
        g->cur_sum2 += g->w2[u];
    } else if (type == 4) {
        /* repair all original edges into v */
        g->cur_sum1 += (g->orig_in1[v] - g->cur_in1[v]);
        g->cur_sum2 += (g->orig_in2[v] - g->cur_in2[v]);
        g->cur_in1[v] = g->orig_in1[v];
        g->cur_in2[v] = g->orig_in2[v];
    }
    return (g->cur_sum1 == g->target1) && (g->cur_sum2 == g->target2);
}

#ifndef LAINV_NO_MAIN
static GalaxyState g_gal;

int main(void) {
    /* 8-node graph with base cycle (0->1->2->3->4->5->6->7->0) plus 4 extra chords.
     * Exercises all 4 op types with transitions NO -> YES -> NO -> YES -> NO -> YES. */
    static const int EU[12] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6};
    static const int EV[12] = {1, 2, 3, 4, 5, 6, 7, 0, 3, 5, 7, 1};
    static const int QT[12] = {1, 1, 1, 1, 2, 3, 1, 4, 1, 2, 4, 1};
    static const int QU[12] = {0, 2, 4, 6, 0, 0, 0, 0, 6, 0, 0, 4};
    static const int QV[12] = {3, 5, 7, 1, 1, 3, 3, 1, 1, 7, 7, 7};

    galaxy_init(&g_gal, 8);
    for (int i = 0; i < 12; i++) {
        galaxy_add_init_edge(&g_gal, EU[i], EV[i]);
    }

    uart_puts("P8819_galaxy:");
    int mask = 0;
    for (int i = 0; i < 12; i++) {
        int yes = galaxy_apply_op(&g_gal, QT[i], QU[i], QV[i]);
        uart_puts(yes ? " YES" : " NO");
        if (yes) mask |= (1 << i);
    }
    uart_putc('\n');
    return mask;
}
#endif
