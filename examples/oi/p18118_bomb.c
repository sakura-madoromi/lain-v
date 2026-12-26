/* P18118 [NOIP 2026 T4] 拆弹 / bomb (Dual-target: x86-64 host + bare-metal RV32I)
 *
 * Exact tree-dismantling solver:
 * - Robot starts at any node (dismantles it), uses <= w moves to adjacent undismantled nodes
 *   and <= r teleports to previously visited nodes -> dismantled set S is a connected subtree
 *   with |S| <= w + 1 and (|S| <= 1 || leaves(S) <= r + 2).
 * - Remaining forest T \ S is detonated leaf-by-leaf (choosing an optimal root per component),
 *   where each node u gets power min(b[u], a[u] + top2_children_power).
 * - Precomputes exact rerooting component cost for all 2(n-1) directed edges, then answers
 *   queries via binary search + Helly minimal-subtree peeling.
 */

#include "../uart.h"
#include <stdint.h>

#define BOMB_MAXN 32
#define BOMB_INF 0x3FFFFFFF

typedef struct {
    int n;
    int head[BOMB_MAXN];
    int to[2 * BOMB_MAXN];
    int nxt[2 * BOMB_MAXN];
    int ecnt;
    int32_t a[BOMB_MAXN];
    int32_t b[BOMB_MAXN];
    /* Precomputed min-over-roots max-detonation power of component T_v cut by edge (u -> v) */
    int32_t dir_cost[2 * BOMB_MAXN];
    int32_t full_cost;
} BombTree;

static int32_t bomb_min32(int32_t x, int32_t y) { return x < y ? x : y; }
static int32_t bomb_max32(int32_t x, int32_t y) { return x > y ? x : y; }

static void bomb_init(BombTree *t, int n, const int32_t *a, const int32_t *b) {
    t->n = n;
    t->ecnt = 0;
    for (int i = 0; i < n; i++) {
        t->head[i] = -1;
        t->a[i] = a[i];
        t->b[i] = b[i];
    }
}

static void bomb_add_edge(BombTree *t, int u, int v) {
    t->to[t->ecnt] = v;
    t->nxt[t->ecnt] = t->head[u];
    t->head[u] = t->ecnt++;
    t->to[t->ecnt] = u;
    t->nxt[t->ecnt] = t->head[v];
    t->head[v] = t->ecnt++;
}

/* Compute exact component cost (min over all roots rt in component of max detonation power)
 * for the connected component containing `start` when `forbid` is blocked (-1 for full tree). */
static int32_t bomb_comp_cost(const BombTree *t, int start, int forbid) {
    int order[BOMB_MAXN];
    int parent[BOMB_MAXN];
    int32_t down_p[BOMB_MAXN];
    int32_t down_m[BOMB_MAXN];
    int32_t up_p[BOMB_MAXN];
    int32_t up_m[BOMB_MAXN];

    /* BFS order for iterative 2-pass rerooting DP (bounded stack, zero recursion risk) */
    int qh = 0, qt = 0;
    order[qt++] = start;
    parent[start] = forbid;
    while (qh < qt) {
        int u = order[qh++];
        for (int e = t->head[u]; e != -1; e = t->nxt[e]) {
            int v = t->to[e];
            if (v == parent[u]) continue;
            parent[v] = u;
            order[qt++] = v;
        }
    }

    /* Pass 1: bottom-up */
    for (int idx = qt - 1; idx >= 0; idx--) {
        int u = order[idx];
        int32_t m1 = 0, m2 = 0;
        int32_t sub_max = 0;
        for (int e = t->head[u]; e != -1; e = t->nxt[e]) {
            int v = t->to[e];
            if (v == parent[u]) continue;
            int32_t pv = down_p[v];
            if (pv >= m1) {
                m2 = m1;
                m1 = pv;
            } else if (pv > m2) {
                m2 = pv;
            }
            if (down_m[v] > sub_max) sub_max = down_m[v];
        }
        int32_t pu = bomb_min32(t->b[u], t->a[u] + m1 + m2);
        down_p[u] = pu;
        down_m[u] = bomb_max32(sub_max, pu);
    }

    /* Pass 2: top-down rerooting */
    up_p[start] = 0;
    up_m[start] = 0;
    int32_t best = BOMB_INF;

    for (int idx = 0; idx < qt; idx++) {
        int u = order[idx];
        /* Collect top-3 neighbor powers (including parent side if u != start) and top-2 subtree maxes */
        int32_t p1 = 0, p2 = 0, p3 = 0;
        int32_t sm1 = 0, sm2 = 0;
        if (u != start) {
            p1 = up_p[u];
            sm1 = up_m[u];
        }
        for (int e = t->head[u]; e != -1; e = t->nxt[e]) {
            int v = t->to[e];
            if (v == parent[u]) continue;
            int32_t pv = down_p[v];
            if (pv >= p1) {
                p3 = p2; p2 = p1; p1 = pv;
            } else if (pv >= p2) {
                p3 = p2; p2 = pv;
            } else if (pv > p3) {
                p3 = pv;
            }
            int32_t mv = down_m[v];
            if (mv >= sm1) {
                sm2 = sm1; sm1 = mv;
            } else if (mv > sm2) {
                sm2 = mv;
            }
        }
        int32_t root_p = bomb_min32(t->b[u], t->a[u] + p1 + p2);
        int32_t root_ans = bomb_max32(sm1, root_p);
        if (root_ans < best) best = root_ans;

        for (int e = t->head[u]; e != -1; e = t->nxt[e]) {
            int v = t->to[e];
            if (v == parent[u]) continue;
            int32_t pv = down_p[v];
            int32_t o1, o2;
            if (pv == p1) {
                o1 = p2; o2 = p3;
            } else if (pv == p2) {
                o1 = p1; o2 = p3;
            } else {
                o1 = p1; o2 = p2;
            }
            int32_t om = (down_m[v] == sm1) ? sm2 : sm1;
            int32_t pu_no_v = bomb_min32(t->b[u], t->a[u] + o1 + o2);
            up_p[v] = pu_no_v;
            up_m[v] = bomb_max32(om, pu_no_v);
        }
    }
    return best;
}

static void bomb_precompute(BombTree *t) {
    t->full_cost = bomb_comp_cost(t, 0, -1);
    for (int e = 0; e < t->ecnt; e++) {
        int u = t->to[e ^ 1];
        int v = t->to[e];
        t->dir_cost[e] = bomb_comp_cost(t, v, u);
    }
}

/* Check if max detonation power <= limit is achievable with <= w moves and <= r teleports. */
static int bomb_can_achieve(const BombTree *t, int32_t limit, int w, int r) {
    int n = t->n;
    if (n == 1) return 1;

    /* Check if any single-node dismantling S={u} achieves <= limit */
    for (int u = 0; u < n; u++) {
        int ok = 1;
        for (int e = t->head[u]; e != -1; e = t->nxt[e]) {
            if (t->dir_cost[e] > limit) {
                ok = 0;
                break;
            }
        }
        if (ok) return 1;
    }

    /* Iteratively peel leaves x of active subtree S whenever cutting (p -> x) stays <= limit */
    uint8_t in_s[BOMB_MAXN];
    int deg[BOMB_MAXN];
    int q[BOMB_MAXN];
    int qh = 0, qt = 0;
    int alive = n;

    for (int i = 0; i < n; i++) {
        in_s[i] = 1;
        int d = 0;
        for (int e = t->head[i]; e != -1; e = t->nxt[e]) d++;
        deg[i] = d;
        if (d == 1) q[qt++] = i;
    }

    while (qh < qt && alive > 1) {
        int x = q[qh++];
        if (!in_s[x] || deg[x] != 1) continue;
        /* Find unique edge (p -> x) where p is still in S */
        int edge_p_to_x = -1;
        int p = -1;
        for (int e = t->head[x]; e != -1; e = t->nxt[e]) {
            int nb = t->to[e];
            if (in_s[nb]) {
                p = nb;
                edge_p_to_x = e ^ 1; /* reverse edge p -> x */
                break;
            }
        }
        if (p == -1) continue;
        if (t->dir_cost[edge_p_to_x] <= limit) {
            in_s[x] = 0;
            alive--;
            deg[x] = 0;
            deg[p]--;
            if (deg[p] == 1) {
                q[qt++] = p;
            }
        }
    }

    /* Count leaves of the unique minimal valid connected subtree S* */
    int leaves = 0;
    for (int i = 0; i < n; i++) {
        if (in_s[i] && deg[i] <= 1) leaves++;
    }
    if (alive <= 1) return 1;
    return (alive - 1 <= w) && (leaves <= r + 2);
}

static int32_t bomb_query(const BombTree *t, int w, int r) {
    int32_t lo = 0;
    int32_t hi = t->full_cost;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (bomb_can_achieve(t, mid, w, r)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

#ifndef LAINV_NO_MAIN
/* High-strength 14-node branching tree testing:
 * - b[i] power capping vs uncapped accumulation
 * - top-2 neighbor propagation (degree-3/4 hubs) vs top-1 only
 * - r=0 (simple path) vs r=1,2 (teleports unlocking 3/4-leaf subtrees)
 * - full dismantling (ans=0) when w=n-1 and r covers all leaves
 */
static BombTree g_tree;

int main(void) {
    static const int32_t A[14] = {15, 22, 18, 30, 12, 25, 19, 14, 28, 16, 21, 17, 24, 20};
    static const int32_t B[14] = {45, 70, 50, 65, 38, 80, 55, 42, 60, 48, 75, 40, 68, 52};
    static const int U[13] = {0, 0, 0, 1, 1, 2, 2, 3, 3, 5, 6, 8, 10};
    static const int V[13] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    static const int QW[8] = {0, 2, 4, 4, 6, 6, 9, 13};
    static const int QR[8] = {0, 0, 0, 1, 0, 2, 2, 5};

    bomb_init(&g_tree, 14, A, B);
    for (int i = 0; i < 13; i++) {
        bomb_add_edge(&g_tree, U[i], V[i]);
    }
    bomb_precompute(&g_tree);

    uart_puts("P18118_bomb:");
    int32_t checksum = 0;
    for (int i = 0; i < 8; i++) {
        int32_t ans = bomb_query(&g_tree, QW[i], QR[i]);
        uart_putc(' ');
        uart_putint(ans);
        checksum = checksum * 31 + ans;
    }
    uart_putc('\n');
    return checksum & 0x7FFFFFFF;
}
#endif
