/* Native x86-64 differential stress-test & WA-discrimination suite for Lain-V OI benchmarks.
 *
 * Includes the exact same C std implementations compiled for RV32I and verifies:
 * 1. std == independent brute-force oracle across hundreds/millions of cases
 * 2. deliberate WA implementations FAIL on the exact embedded ELF test cases
 * 3. softmath.c (__mulsi3, __udivsi3, __umodsi3, __divsi3, __modsi3) == native x86-64 ops
 */

#define LAINV_HOST
#define LAINV_NO_MAIN

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "p18118_bomb.c"
#include "p8819_galaxy.c"
#include "p4779_dijkstra.c"
#include "p7075_julian.c"
#include "p1601_p3374_combo.c"
#include "p1219_nqueens.c"

/* Deterministic PRNG */
static uint64_t g_rng = 0x20261223CAFEBABEULL;
static uint32_t next_u32(void) {
    g_rng += 0x9E3779B97F4A7C15ULL;
    uint64_t z = g_rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t)((z ^ (z >> 31)) >> 32);
}

/* ============================================================================
 * 1. P18118 bomb: exhaustive 2^n subset + robot walk/teleport + root brute force
 * ============================================================================ */
static int32_t brute_eval_rooted(
    const BombTree *t, uint32_t comp_mask, int u, int p, int32_t *out_max, int use_cap, int use_top2
) {
    int32_t m1 = 0, m2 = 0;
    for (int e = t->head[u]; e != -1; e = t->nxt[e]) {
        int v = t->to[e];
        if (v == p || !((comp_mask >> v) & 1u)) continue;
        int32_t pv = brute_eval_rooted(t, comp_mask, v, u, out_max, use_cap, use_top2);
        if (pv >= m1) {
            m2 = m1; m1 = pv;
        } else if (pv > m2) {
            m2 = pv;
        }
    }
    int32_t raw = t->a[u] + (use_top2 ? (m1 + m2) : m1);
    int32_t pu = use_cap ? bomb_min32(t->b[u], raw) : raw;
    if (pu > *out_max) *out_max = pu;
    return pu;
}

static int32_t brute_comp_cost(const BombTree *t, uint32_t comp_mask, int use_cap, int use_top2) {
    int32_t best = BOMB_INF;
    for (int rt = 0; rt < t->n; rt++) {
        if (!((comp_mask >> rt) & 1u)) continue;
        int32_t mx = 0;
        brute_eval_rooted(t, comp_mask, rt, -1, &mx, use_cap, use_top2);
        if (mx < best) best = mx;
    }
    return best;
}

/* Explicit check of subset S reachability:
 * - S must be a connected induced subtree of T, |S| >= 1, |S| - 1 <= w
 * - Explicit robot simulation check: starting at any u0 in S, walking to adjacent unvisited
 *   nodes in S (each edge once) and teleporting back to any previously visited node in S
 *   requires min_teleports = (|S| <= 1) ? 0 : (leaves(S) - 2). */
static int brute_subset_valid(const BombTree *t, uint32_t smask, int w, int r) {
    int cnt = 0;
    int first = -1;
    for (int i = 0; i < t->n; i++) {
        if ((smask >> i) & 1u) {
            if (first == -1) first = i;
            cnt++;
        }
    }
    if (cnt == 0 || cnt - 1 > w) return 0;
    if (cnt == 1) return 1;

    /* BFS connectivity check */
    uint32_t vis = 0;
    int q[BOMB_MAXN], qh = 0, qt = 0;
    q[qt++] = first;
    vis |= (1u << first);
    while (qh < qt) {
        int u = q[qh++];
        for (int e = t->head[u]; e != -1; e = t->nxt[e]) {
            int v = t->to[e];
            if (((smask >> v) & 1u) && !((vis >> v) & 1u)) {
                vis |= (1u << v);
                q[qt++] = v;
            }
        }
    }
    if (vis != smask) return 0;

    int leaves = 0;
    for (int i = 0; i < t->n; i++) {
        if (!((smask >> i) & 1u)) continue;
        int deg = 0;
        for (int e = t->head[i]; e != -1; e = t->nxt[e]) {
            if ((smask >> t->to[e]) & 1u) deg++;
        }
        if (deg <= 1) leaves++;
    }
    return leaves <= r + 2;
}

static int32_t brute_bomb_query(const BombTree *t, int w, int r, int use_cap, int use_top2) {
    int n = t->n;
    uint32_t full = (1u << n) - 1u;
    int32_t ans = BOMB_INF;
    for (uint32_t smask = 1u; smask <= full; smask++) {
        if (!brute_subset_valid(t, smask, w, r)) continue;
        uint32_t rem = full ^ smask;
        int32_t worst_comp = 0;
        while (rem != 0) {
            int s = __builtin_ctz(rem);
            uint32_t cmask = 0;
            int q[BOMB_MAXN], qh = 0, qt = 0;
            q[qt++] = s;
            cmask |= (1u << s);
            while (qh < qt) {
                int u = q[qh++];
                for (int e = t->head[u]; e != -1; e = t->nxt[e]) {
                    int v = t->to[e];
                    if (((rem >> v) & 1u) && !((cmask >> v) & 1u)) {
                        cmask |= (1u << v);
                        q[qt++] = v;
                    }
                }
            }
            rem ^= cmask;
            int32_t cc = brute_comp_cost(t, cmask, use_cap, use_top2);
            if (cc > worst_comp) worst_comp = cc;
        }
        if (worst_comp < ans) ans = worst_comp;
    }
    return ans;
}

static void test_p18118_bomb(void) {
    /* Part A: 200 random trees (n=4..9) std vs exhaustive brute force */
    int checks = 0;
    for (int tc = 0; tc < 200; tc++) {
        int n = 4 + (int)(next_u32() % 6);
        int32_t a[BOMB_MAXN], b[BOMB_MAXN];
        for (int i = 0; i < n; i++) {
            a[i] = 1 + (int32_t)(next_u32() % 30);
            b[i] = a[i] + (int32_t)(next_u32() % 45);
        }
        BombTree t;
        bomb_init(&t, n, a, b);
        for (int i = 1; i < n; i++) {
            int p = (int)(next_u32() % (uint32_t)i);
            bomb_add_edge(&t, p, i);
        }
        bomb_precompute(&t);
        for (int w = 0; w < n; w++) {
            for (int r = 0; r <= 3; r++) {
                int32_t got = bomb_query(&t, w, r);
                int32_t exp = brute_bomb_query(&t, w, r, 1, 1);
                if (got != exp) {
                    fprintf(stderr, "FAIL P18118 tc=%d n=%d w=%d r=%d: std=%d brute=%d\n",
                            tc, n, w, r, got, exp);
                    exit(1);
                }
                checks++;
            }
        }
    }

    /* Part B: Verify our embedded 14-node ELF test case kills 3 classic WAs */
    static const int32_t A[14] = {15, 22, 18, 30, 12, 25, 19, 14, 28, 16, 21, 17, 24, 20};
    static const int32_t B[14] = {45, 70, 50, 65, 38, 80, 55, 42, 60, 48, 75, 40, 68, 52};
    static const int U[13] = {0, 0, 0, 1, 1, 2, 2, 3, 3, 5, 6, 8, 10};
    static const int V[13] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    static const int QW[8] = {0, 2, 4, 4, 6, 6, 9, 13};
    static const int QR[8] = {0, 0, 0, 1, 0, 2, 2, 5};
    BombTree emb, emb_nocap;
    bomb_init(&emb, 14, A, B);
    int32_t huge_b[14];
    for (int i = 0; i < 14; i++) huge_b[i] = BOMB_INF;
    bomb_init(&emb_nocap, 14, A, huge_b);
    for (int i = 0; i < 13; i++) {
        bomb_add_edge(&emb, U[i], V[i]);
        bomb_add_edge(&emb_nocap, U[i], V[i]);
    }
    bomb_precompute(&emb);
    bomb_precompute(&emb_nocap);

    int diff_nocap = 0, diff_notp = 0, diff_top1 = 0;
    for (int i = 0; i < 8; i++) {
        int32_t ans_std = bomb_query(&emb, QW[i], QR[i]);
        int32_t ans_brute = brute_bomb_query(&emb, QW[i], QR[i], 1, 1);
        assert(ans_std == ans_brute);
        if (bomb_query(&emb_nocap, QW[i], QR[i]) != ans_std) diff_nocap++;
        if (bomb_query(&emb, QW[i], 0) != ans_std) diff_notp++;
        if (brute_bomb_query(&emb, QW[i], QR[i], 1, 0) != ans_std) diff_top1++;
    }
    assert(diff_nocap > 0);
    assert(diff_notp > 0);
    assert(diff_top1 > 0);
    printf("[PASS] P18118 bomb: %d std==brute checks (200 trees + 14-node ELF), WAs killed (nocap=%d notp=%d top1=%d)\n",
           checks, diff_nocap, diff_notp, diff_top1);
}

/* ============================================================================
 * 2. P8819 galaxy: Dual Sum-Hash vs exact adjacency matrix + WA ("always NO")
 * ============================================================================ */
static void test_p8819_galaxy(void) {
    int checks = 0;
    for (int tc = 0; tc < 200; tc++) {
        int n = 4 + (int)(next_u32() % 10);
        uint8_t orig[GALAXY_MAXN][GALAXY_MAXN] = {{0}};
        uint8_t cur[GALAXY_MAXN][GALAXY_MAXN] = {{0}};
        GalaxyState g;
        galaxy_init(&g, n);
        /* Build base cycle + random chords so YES states occur frequently */
        for (int i = 0; i < n; i++) {
            int nxt = (i + 1) % n;
            orig[i][nxt] = cur[i][nxt] = 1;
            galaxy_add_init_edge(&g, i, nxt);
        }
        int extra = (int)(next_u32() % (uint32_t)(n + 2));
        for (int k = 0; k < extra; k++) {
            int u = (int)(next_u32() % (uint32_t)n);
            int v = (int)(next_u32() % (uint32_t)n);
            if (u != v && !orig[u][v]) {
                orig[u][v] = cur[u][v] = 1;
                galaxy_add_init_edge(&g, u, v);
            }
        }
        for (int step = 0; step < 40; step++) {
            int typ = 1 + (int)(next_u32() % 4);
            int u = (int)(next_u32() % (uint32_t)n);
            int v = (int)(next_u32() % (uint32_t)n);
            if (typ == 1) {
                /* Pick an active edge if one exists */
                int found = 0;
                for (int a = 0; a < n && !found; a++)
                    for (int b = 0; b < n && !found; b++) {
                        int aa = (a + u) % n, bb = (b + v) % n;
                        if (cur[aa][bb]) { u = aa; v = bb; found = 1; }
                    }
                if (!found) continue;
                cur[u][v] = 0;
            } else if (typ == 2) {
                for (int a = 0; a < n; a++) cur[a][v] = 0;
            } else if (typ == 3) {
                int found = 0;
                for (int a = 0; a < n && !found; a++)
                    for (int b = 0; b < n && !found; b++) {
                        int aa = (a + u) % n, bb = (b + v) % n;
                        if (orig[aa][bb] && !cur[aa][bb]) { u = aa; v = bb; found = 1; }
                    }
                if (!found) continue;
                cur[u][v] = 1;
            } else {
                for (int a = 0; a < n; a++) cur[a][v] = orig[a][v];
            }
            int got = galaxy_apply_op(&g, typ, u, v);
            int exp = 1;
            for (int a = 0; a < n; a++) {
                int outdeg = 0;
                for (int b = 0; b < n; b++) outdeg += cur[a][b];
                if (outdeg != 1) { exp = 0; break; }
            }
            assert(got == exp);
            checks++;
        }
    }

    /* Verify embedded ELF test case contains both YES and NO (kills "不可以，总司令" always-NO WA) */
    static const int EU[12] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6};
    static const int EV[12] = {1, 2, 3, 4, 5, 6, 7, 0, 3, 5, 7, 1};
    static const int QT[12] = {1, 1, 1, 1, 2, 3, 1, 4, 1, 2, 4, 1};
    static const int QU[12] = {0, 2, 4, 6, 0, 0, 0, 0, 6, 0, 0, 4};
    static const int QV[12] = {3, 5, 7, 1, 1, 3, 3, 1, 1, 7, 7, 7};
    GalaxyState emb;
    galaxy_init(&emb, 8);
    for (int i = 0; i < 12; i++) galaxy_add_init_edge(&emb, EU[i], EV[i]);
    int yes_cnt = 0, no_cnt = 0;
    for (int i = 0; i < 12; i++) {
        if (galaxy_apply_op(&emb, QT[i], QU[i], QV[i])) yes_cnt++;
        else no_cnt++;
    }
    assert(yes_cnt >= 3 && no_cnt >= 3);
    printf("[PASS] P8819 galaxy: %d std==brute checks, embedded case has %d YES / %d NO (kills always-NO WA)\n",
           checks, yes_cnt, no_cnt);
}

/* ============================================================================
 * 3. P4779 dijkstra: binary-heap vs Bellman-Ford oracle
 * ============================================================================ */
static void test_p4779_dijkstra(void) {
    int checks = 0;
    for (int tc = 0; tc < 200; tc++) {
        int n = 4 + (int)(next_u32() % 16);
        int m = n + (int)(next_u32() % 40);
        DijGraph g;
        dij_init(&g, n);
        int eu[DIJ_MAXM], ev[DIJ_MAXM];
        int32_t ew[DIJ_MAXM];
        for (int i = 0; i < m; i++) {
            eu[i] = (int)(next_u32() % (uint32_t)n);
            ev[i] = (int)(next_u32() % (uint32_t)n);
            ew[i] = 1 + (int32_t)(next_u32() % 50);
            dij_add_edge(&g, eu[i], ev[i], ew[i]);
        }
        int32_t got[DIJ_MAXN], ref[DIJ_MAXN];
        dij_solve(&g, 0, got);
        for (int i = 0; i < n; i++) ref[i] = DIJ_INF;
        ref[0] = 0;
        for (int it = 0; it < n - 1; it++) {
            for (int i = 0; i < m; i++) {
                if (ref[eu[i]] < DIJ_INF && ref[eu[i]] + ew[i] < ref[ev[i]]) {
                    ref[ev[i]] = ref[eu[i]] + ew[i];
                }
            }
        }
        for (int i = 0; i < n; i++) {
            assert(got[i] == ref[i]);
            checks++;
        }
    }
    printf("[PASS] P4779 dijkstra: %d node-distance checks across 200 random graphs\n", checks);
}

/* ============================================================================
 * 4. P7075 julian: EXHAUSTIVE 2,650,001 consecutive days (4713 BC .. 2542 AD)
 * ============================================================================ */
static void test_p7075_julian(void) {
    static const int MD[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    int32_t y = -4712; /* astro year: -4712 == 4713 BC, 0 == 1 BC, 1 == 1 AD */
    int m = 1, d = 1;
    uint32_t total = 2650001u;
    for (uint32_t r = 0; r < total; r++) {
        JulianDate got = solve_julian(r);
        int32_t exp_y = (y <= 0) ? (1 - y) : y;
        int exp_bc = (y <= 0) ? 1 : 0;
        if (got.year != exp_y || got.month != m || got.day != d || got.is_bc != exp_bc) {
            fprintf(stderr, "FAIL P7075 r=%u: got %d/%d/%d (bc=%d) exp %d/%d/%d (bc=%d)\n",
                    r, got.day, got.month, got.year, got.is_bc, d, m, exp_y, exp_bc);
            exit(1);
        }
        /* Step brute-force calendar by 1 day */
        if (y == 1582 && m == 10 && d == 4) {
            d = 15;
        } else {
            int leap;
            if (y < 1582 || (y == 1582 && (m < 10 || (m == 10 && d <= 4)))) {
                leap = (y % 4 == 0);
            } else {
                leap = ((y % 4 == 0) && (y % 100 != 0)) || (y % 400 == 0);
            }
            int lim = MD[m - 1] + ((m == 2 && leap) ? 1 : 0);
            d++;
            if (d > lim) {
                d = 1;
                m++;
                if (m > 12) {
                    m = 1;
                    y++;
                }
            }
        }
    }
    /* Verify 2026-12-23 exact Julian day */
    JulianDate today = solve_julian(2461398u);
    assert(today.year == 2026 && today.month == 12 && today.day == 23 && today.is_bc == 0);
    printf("[PASS] P7075 julian: %u CONSECUTIVE DAYS (4713 BC .. 2542 AD) exact match (today=23/12/2026)\n",
           total);
}

/* ============================================================================
 * 5. P1601 bigint + P3374 BIT + P1219 nqueens
 * ============================================================================ */
static void test_bigint_bit_nqueens(void) {
    /* BigInt: 500 random 64-bit additions */
    for (int i = 0; i < 500; i++) {
        uint64_t a = ((uint64_t)next_u32() << 28) ^ next_u32();
        uint64_t b = ((uint64_t)next_u32() << 28) ^ next_u32();
        char sa[64], sb[64], out[128], exp[64];
        snprintf(sa, sizeof(sa), "%llu", (unsigned long long)a);
        snprintf(sb, sizeof(sb), "%llu", (unsigned long long)b);
        snprintf(exp, sizeof(exp), "%llu", (unsigned long long)(a + b));
        bigint_add(sa, sb, out);
        assert(strcmp(out, exp) == 0);
    }

    /* Fenwick tree: 500 random update/query ops vs O(n) naive array */
    Fenwick f;
    bit_init(&f, 48);
    int32_t arr[49] = {0};
    for (int i = 0; i < 500; i++) {
        if (next_u32() & 1u) {
            int idx = 1 + (int)(next_u32() % 48);
            int32_t delta = (int32_t)(next_u32() % 201) - 100;
            bit_add(&f, idx, delta);
            arr[idx] += delta;
        } else {
            int l = 1 + (int)(next_u32() % 48);
            int r = 1 + (int)(next_u32() % 48);
            if (l > r) { int t = l; l = r; r = t; }
            int32_t exp = 0;
            for (int k = l; k <= r; k++) exp += arr[k];
            assert(bit_range(&f, l, r) == exp);
        }
    }

    /* N-Queens exact counts for N=1..9 + conflict check on N=8 first 3 solutions */
    static const int EXP_NQ[9] = {1, 0, 0, 2, 10, 4, 40, 92, 352};
    NQueensCtx nq;
    for (int n = 1; n <= 9; n++) {
        assert(solve_nqueens(&nq, n) == EXP_NQ[n - 1]);
        if (n == 8) {
            for (int s = 0; s < 3; s++) {
                for (int r1 = 0; r1 < 8; r1++) {
                    for (int r2 = r1 + 1; r2 < 8; r2++) {
                        int c1 = nq.first3[s][r1];
                        int c2 = nq.first3[s][r2];
                        assert(c1 != c2);
                        assert(abs(c1 - c2) != abs(r1 - r2));
                    }
                }
            }
        }
    }
    printf("[PASS] P1601 bigint (500 cases) + P3374 BIT (500 ops) + P1219 nqueens (N=1..9 exact)\n");
}

/* ============================================================================
 * 6. Verify softmath.c against native x86-64 hardware *, /, %
 * ============================================================================ */
extern uint32_t soft_mulsi3(uint32_t a, uint32_t b);
extern uint32_t soft_udivsi3(uint32_t a, uint32_t b);
extern uint32_t soft_umodsi3(uint32_t a, uint32_t b);
extern int32_t soft_divsi3(int32_t a, int32_t b);
extern int32_t soft_modsi3(int32_t a, int32_t b);

static void test_softmath(void) {
    static const uint32_t CORNERS[10] = {
        0u, 1u, 2u, 7u, 1461u, 146097u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFEu, 0xFFFFFFFFu
    };
    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            uint32_t a = CORNERS[i], b = CORNERS[j];
            assert(soft_mulsi3(a, b) == (uint32_t)(a * b));
            if (b != 0) {
                assert(soft_udivsi3(a, b) == a / b);
                assert(soft_umodsi3(a, b) == a % b);
                int32_t sa = (int32_t)a, sb = (int32_t)b;
                if (!(sa == (-2147483647 - 1) && sb == -1)) {
                    assert(soft_divsi3(sa, sb) == sa / sb);
                    assert(soft_modsi3(sa, sb) == sa % sb);
                }
            }
        }
    }
    for (int k = 0; k < 10000; k++) {
        uint32_t a = next_u32();
        uint32_t b = next_u32();
        assert(soft_mulsi3(a, b) == (uint32_t)(a * b));
        if (b != 0) {
            assert(soft_udivsi3(a, b) == a / b);
            assert(soft_umodsi3(a, b) == a % b);
            int32_t sa = (int32_t)a, sb = (int32_t)b;
            if (!(sa == (-2147483647 - 1) && sb == -1)) {
                assert(soft_divsi3(sa, sb) == sa / sb);
                assert(soft_modsi3(sa, sb) == sa % sb);
            }
        }
    }
    printf("[PASS] softmath.c: 10,100 corner + random 32-bit mul/udiv/umod/div/mod == x86-64 hardware\n");
}

int main(void) {
    test_softmath();
    test_p18118_bomb();
    test_p8819_galaxy();
    test_p4779_dijkstra();
    test_p7075_julian();
    test_bigint_bit_nqueens();
    printf("ALL X86-64 OI DIFFERENTIAL STRESS TESTS PASSED!\n");
    return 0;
}
