/* P4779 单源最短路 Dijkstra ("关于 SPFA，它死了")
 *
 * Forward-star adjacency list + binary min-heap with stale-entry filtering.
 */

#include "../uart.h"
#include <stdint.h>

#define DIJ_MAXN 32
#define DIJ_MAXM 96
#define DIJ_INF 0x3FFFFFFF

typedef struct {
    int n;
    int head[DIJ_MAXN];
    int to[DIJ_MAXM];
    int nxt[DIJ_MAXM];
    int32_t w[DIJ_MAXM];
    int ecnt;
} DijGraph;

typedef struct {
    int32_t dist;
    int node;
} HeapItem;

static void dij_init(DijGraph *g, int n) {
    g->n = n;
    g->ecnt = 0;
    for (int i = 0; i < n; i++) g->head[i] = -1;
}

static void dij_add_edge(DijGraph *g, int u, int v, int32_t weight) {
    g->to[g->ecnt] = v;
    g->w[g->ecnt] = weight;
    g->nxt[g->ecnt] = g->head[u];
    g->head[u] = g->ecnt++;
}

static void dij_solve(const DijGraph *g, int src, int32_t *dist) {
    HeapItem heap[DIJ_MAXM + DIJ_MAXN];
    int hsz = 0;

    for (int i = 0; i < g->n; i++) dist[i] = DIJ_INF;
    dist[src] = 0;
    heap[hsz++] = (HeapItem){0, src};

    while (hsz > 0) {
        HeapItem top = heap[0];
        heap[0] = heap[--hsz];
        /* sift down */
        int i = 0;
        while (1) {
            int l = (i << 1) + 1;
            int r = l + 1;
            int sm = i;
            if (l < hsz && heap[l].dist < heap[sm].dist) sm = l;
            if (r < hsz && heap[r].dist < heap[sm].dist) sm = r;
            if (sm == i) break;
            HeapItem tmp = heap[i];
            heap[i] = heap[sm];
            heap[sm] = tmp;
            i = sm;
        }

        if (top.dist != dist[top.node]) continue;
        int u = top.node;
        for (int e = g->head[u]; e != -1; e = g->nxt[e]) {
            int v = g->to[e];
            int32_t nd = top.dist + g->w[e];
            if (nd < dist[v]) {
                dist[v] = nd;
                int p = hsz++;
                heap[p] = (HeapItem){nd, v};
                /* sift up */
                while (p > 0) {
                    int par = (p - 1) >> 1;
                    if (heap[par].dist <= heap[p].dist) break;
                    HeapItem tmp = heap[par];
                    heap[par] = heap[p];
                    heap[p] = tmp;
                    p = par;
                }
            }
        }
    }
}

#ifndef LAINV_NO_MAIN
static DijGraph g_dij;

int main(void) {
    /* 12-node directed weighted graph with parallel edges, multiple re-relaxations,
     * a decoy short-looking edge, and node 11 intentionally unreachable (-1). */
    static const int EU[24] = {
        0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 1, 4, 6
    };
    static const int EV[24] = {
        1, 2, 3, 2, 4, 3, 5, 5, 6, 5, 7, 6, 8, 8, 9, 8, 10, 9, 10, 10, 7, 4, 6, 10
    };
    static const int32_t EW[24] = {
        12, 4, 25, 1, 18, 9, 15, 2, 14, 3, 11, 5, 19, 3, 8, 6, 17, 2, 10, 4, 1, 9, 4, 13
    };

    dij_init(&g_dij, 12);
    for (int i = 0; i < 24; i++) {
        dij_add_edge(&g_dij, EU[i], EV[i], EW[i]);
    }

    int32_t dist[DIJ_MAXN];
    dij_solve(&g_dij, 0, dist);

    uart_puts("P4779_dijkstra:");
    int32_t sum = 0;
    for (int i = 0; i < 12; i++) {
        int32_t out = (dist[i] >= DIJ_INF) ? -1 : dist[i];
        uart_putc(' ');
        uart_putint(out);
        if (out > 0) sum += out;
    }
    uart_putc('\n');
    return sum;
}
#endif
