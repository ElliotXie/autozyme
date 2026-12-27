/*
 * _palantir_fast.c — Zero-Python.h C99 + OpenMP native accelerator for Palantir.
 *
 * Implements mathematically lossless native kernels for:
 *   1. palantir_symmetrize_csr        — Exact directed CSR -> undirected CSR (min edge weight)
 *   2. palantir_dijkstra_single       — Single-source inline-key 4-ary indexed-heap Dijkstra
 *   3. palantir_dijkstra_multi        — BFS-reordered OpenMP multi-source inline-key 4-ary Dijkstra
 *   4. palantir_compute_sdv           — Deterministic two-pass Silverman bandwidth
 *   5. palantir_softmax_and_refine    — Cache-blocked Gaussian softmax + iterative pseudotime refinement
 *   6. palantir_max_min_1d            — Exact O(N * K) max-min waypoint sampling
 *   7. palantir_project_and_entropy   — Cache-blocked W.T @ B projection + Shannon entropy
 *   8. palantir_topk_sym_tile         — Symmetric Gram-tile threshold-pruned exact top-k update
 *   9. palantir_exact_knn_finalize    — Exact float64 Euclidean recomputation & sort of top-k candidates
 *  10. palantir_csr_matvec            — Deterministic 0-ULP OpenMP CSR SpMV for exact eigs
 *
 * All OpenMP reductions over cells/rows use deterministic reduction order so
 * 1T == 4T == 8T outputs are bit-identical.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#elif defined(PALANTIR_REQUIRE_OPENMP)
#error "Compiler ignored OpenMP flag"
#endif

/* Enforce strict IEEE-754 rounding (no FMA contraction) for 0-ULP CSR SpMV parity with SciPy. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#if defined(_WIN32)
#define PALANTIR_EXPORT __declspec(dllexport)
#else
#define PALANTIR_EXPORT __attribute__((visibility("default")))
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PALANTIR_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define PALANTIR_UNLIKELY(x) (x)
#endif

typedef struct {
    int32_t col;
    double val;
} EdgePair;

typedef struct {
    double d;
    int32_t node;
} HeapEntry;

typedef struct {
    uint64_t key;
    int32_t node;
} RadixEntry;

typedef struct {
    RadixEntry *data;
    int32_t sz;
    int32_t cap;
} RadixBucket;

typedef struct {
    RadixBucket b[64];
    uint64_t mask;
    uint64_t last;
} RadixHeap;

static inline uint64_t dbl_to_u64(double x) {
    if (x == 0.0) return 0ULL;
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline int radix_bucket_idx(uint64_t key, uint64_t last) {
    uint64_t diff = key ^ last;
    if (diff == 0ULL) return 0;
#if defined(__GNUC__) || defined(__clang__)
    return 64 - __builtin_clzll(diff);
#else
    int bit = 0;
    while (diff) {
        diff >>= 1;
        bit++;
    }
    return bit;
#endif
}

static inline int radix_ctz64(uint64_t mask) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(mask);
#else
    int bit = 0;
    while ((mask & 1ULL) == 0ULL) {
        mask >>= 1;
        bit++;
    }
    return bit;
#endif
}

static inline int radix_push(RadixHeap *rh, uint64_t key, int32_t node) {
    int bi = radix_bucket_idx(key, rh->last);
    if (bi >= 64) bi = 63;
    RadixBucket *bk = &rh->b[bi];
    if (PALANTIR_UNLIKELY(bk->sz >= bk->cap)) {
        int32_t new_cap = bk->cap ? (bk->cap * 2) : 64;
        RadixEntry *nd = (RadixEntry *)realloc(bk->data, (size_t)new_cap * sizeof(RadixEntry));
        if (!nd) return -2;
        bk->data = nd;
        bk->cap = new_cap;
    }
    bk->data[bk->sz].key = key;
    bk->data[bk->sz].node = node;
    bk->sz++;
    rh->mask |= (1ULL << bi);
    return 0;
}

static void radix_heap_free(RadixHeap *rh) {
    for (int i = 0; i < 64; ++i) {
        free(rh->b[i].data);
        rh->b[i].data = NULL;
        rh->b[i].sz = 0;
        rh->b[i].cap = 0;
    }
    rh->mask = 0ULL;
    rh->last = 0ULL;
}

/*
 * Lazy-delete 64-bucket IEEE-754 monotone radix-heap Dijkstra.
 * Eliminates the pos[] array completely (1 random array read per edge instead of 2,
 * zero random pos[] writes, O(1) push, free stale filtering during bucket pull).
 * Exact 0-ULP match to canonical Dijkstra for all non-negative finite edge weights.
 */
static int dijkstra_radix_core(
    int32_t n_nodes,
    const int32_t *indptr,
    const int32_t *indices,
    const double *weights,
    int32_t source,
    double *dist,
    RadixHeap *rh
) {
    const double inf = INFINITY;
    for (int32_t i = 0; i < n_nodes; ++i) {
        dist[i] = inf;
    }
    for (int i = 0; i < 64; ++i) {
        rh->b[i].sz = 0;
    }
    rh->mask = 0ULL;
    rh->last = 0ULL;

    dist[source] = 0.0;
    if (radix_push(rh, 0ULL, source) != 0) return -2;

    for (;;) {
        if (rh->b[0].sz == 0) {
            rh->mask &= ~1ULL;
            while (rh->b[0].sz == 0) {
                if (rh->mask == 0ULL) return 0;
                int bi = radix_ctz64(rh->mask);
                RadixBucket *bk = &rh->b[bi];
                RadixEntry *arr = bk->data;
                int32_t sz = bk->sz;
                uint64_t min_k = UINT64_MAX;
                int32_t live = 0;
                for (int32_t i = 0; i < sz; ++i) {
                    int32_t nd_id = arr[i].node;
                    uint64_t k = arr[i].key;
                    if (k <= dbl_to_u64(dist[nd_id])) {
                        arr[live++] = arr[i];
                        if (k < min_k) min_k = k;
                    }
                }
                bk->sz = 0;
                rh->mask &= ~(1ULL << bi);
                if (live == 0) continue;
                rh->last = min_k;
                for (int32_t i = 0; i < live; ++i) {
                    if (radix_push(rh, arr[i].key, arr[i].node) != 0) return -2;
                }
            }
        }

        RadixEntry top = rh->b[0].data[--rh->b[0].sz];
        int32_t u = top.node;
        double du = dist[u];
        if (top.key > dbl_to_u64(du)) continue;

        int32_t start = indptr[u];
        int32_t end = indptr[u + 1];
        for (int32_t e = start; e < end; ++e) {
#if defined(__GNUC__) || defined(__clang__)
            if (e + 8 < end) {
                __builtin_prefetch(&dist[indices[e + 8]], 0, 1);
            }
#endif
            int32_t v = indices[e];
            double nd = du + weights[e];
            if (nd < dist[v]) {
                dist[v] = nd;
                if (radix_push(rh, dbl_to_u64(nd), v) != 0) return -2;
            }
        }
    }
}

static int cmp_edge_pair(const void *a, const void *b) {
    int32_t ca = ((const EdgePair *)a)->col;
    int32_t cb = ((const EdgePair *)b)->col;
    return (ca > cb) - (ca < cb);
}

/*
 * Step 1: Exact directed CSR -> canonical undirected CSR matching
 * scipy.sparse.csgraph.dijkstra(adj, directed=False):
 *   - Drop self-loops (u == v)
 *   - For each undirected pair {u, v}, weight = min(all directed entries u->v, v->u)
 *   - Rows sorted by ascending column index with unique neighbors.
 */
PALANTIR_EXPORT int palantir_symmetrize_csr(
    int32_t n_nodes,
    const int32_t *in_indptr,
    const int32_t *in_indices,
    const double *in_data,
    int32_t *out_indptr,
    int32_t *out_indices,
    double *out_weights,
    int32_t *out_nnz
) {
    if (n_nodes <= 0 || !in_indptr || !in_indices || !in_data ||
        !out_indptr || !out_indices || !out_weights || !out_nnz) {
        return -1;
    }

    int32_t *counts = (int32_t *)calloc((size_t)n_nodes, sizeof(int32_t));
    if (!counts) return -2;

    for (int32_t u = 0; u < n_nodes; ++u) {
        int32_t start = in_indptr[u];
        int32_t end = in_indptr[u + 1];
        for (int32_t idx = start; idx < end; ++idx) {
            int32_t v = in_indices[idx];
            if (v >= 0 && v < n_nodes && v != u) {
                counts[u]++;
                counts[v]++;
            }
        }
    }

    int32_t *raw_indptr = (int32_t *)malloc((size_t)(n_nodes + 1) * sizeof(int32_t));
    if (!raw_indptr) {
        free(counts);
        return -2;
    }
    raw_indptr[0] = 0;
    for (int32_t u = 0; u < n_nodes; ++u) {
        raw_indptr[u + 1] = raw_indptr[u] + counts[u];
    }
    int32_t total_raw = raw_indptr[n_nodes];

    EdgePair *raw_edges = (EdgePair *)malloc((size_t)(total_raw > 0 ? total_raw : 1) * sizeof(EdgePair));
    if (!raw_edges) {
        free(raw_indptr);
        free(counts);
        return -2;
    }

    memcpy(counts, raw_indptr, (size_t)n_nodes * sizeof(int32_t));
    for (int32_t u = 0; u < n_nodes; ++u) {
        int32_t start = in_indptr[u];
        int32_t end = in_indptr[u + 1];
        for (int32_t idx = start; idx < end; ++idx) {
            int32_t v = in_indices[idx];
            double w = in_data[idx];
            if (v >= 0 && v < n_nodes && v != u) {
                int32_t pu = counts[u]++;
                raw_edges[pu].col = v;
                raw_edges[pu].val = w;
                int32_t pv = counts[v]++;
                raw_edges[pv].col = u;
                raw_edges[pv].val = w;
            }
        }
    }

    int32_t write_pos = 0;
    out_indptr[0] = 0;
    for (int32_t u = 0; u < n_nodes; ++u) {
        int32_t rstart = raw_indptr[u];
        int32_t rend = raw_indptr[u + 1];
        int32_t rlen = rend - rstart;
        if (rlen > 1) {
            if (rlen <= 64) {
                for (int32_t i = rstart + 1; i < rend; ++i) {
                    EdgePair key = raw_edges[i];
                    int32_t j = i - 1;
                    while (j >= rstart && raw_edges[j].col > key.col) {
                        raw_edges[j + 1] = raw_edges[j];
                        j--;
                    }
                    raw_edges[j + 1] = key;
                }
            } else {
                qsort(raw_edges + rstart, (size_t)rlen, sizeof(EdgePair), cmp_edge_pair);
            }
        }
        for (int32_t i = rstart; i < rend; ) {
            int32_t col = raw_edges[i].col;
            double min_w = raw_edges[i].val;
            int32_t j = i + 1;
            while (j < rend && raw_edges[j].col == col) {
                if (raw_edges[j].val < min_w) {
                    min_w = raw_edges[j].val;
                }
                j++;
            }
            out_indices[write_pos] = col;
            out_weights[write_pos] = min_w;
            write_pos++;
            i = j;
        }
        out_indptr[u + 1] = write_pos;
    }

    *out_nnz = write_pos;
    free(raw_edges);
    free(raw_indptr);
    free(counts);
    return 0;
}

/*
 * Inline-key indexed 4-ary min-heap Dijkstra.
 * Each HeapEntry is 16 bytes (double d, int32_t node), so all 4 children sit in
 * a single 64-byte cache line with zero random dist[heap[c]] lookups during sift!
 * pos[v] == -1 => unvisited/not in heap; pos[v] == -2 => settled; pos[v] >= 0 => heap index.
 */
static inline void heap4_sift_up(
    int32_t idx,
    double d,
    int32_t node,
    HeapEntry *heap,
    int32_t *pos
) {
    while (idx > 0) {
        int32_t parent = (idx - 1) >> 2;
        if (d < heap[parent].d) {
            HeapEntry pe = heap[parent];
            heap[idx] = pe;
            pos[pe.node] = idx;
            idx = parent;
        } else {
            break;
        }
    }
    heap[idx].d = d;
    heap[idx].node = node;
    pos[node] = idx;
}

static inline HeapEntry heap4_pop(
    int32_t *heap_size_ptr,
    HeapEntry *heap,
    int32_t *pos
) {
    HeapEntry top = heap[0];
    pos[top.node] = -2;
    int32_t sz = --(*heap_size_ptr);
    if (sz == 0) return top;

    HeapEntry last = heap[sz];
    double d_last = last.d;
    int32_t idx = 0;

    for (;;) {
        int32_t c0 = (idx << 2) + 1;
        if (c0 >= sz) break;
        int32_t best_c = c0;
        double best_d = heap[c0].d;

        if (c0 + 3 < sz) {
            double d1 = heap[c0 + 1].d;
            double d2 = heap[c0 + 2].d;
            double d3 = heap[c0 + 3].d;
            if (d1 < best_d) { best_d = d1; best_c = c0 + 1; }
            if (d2 < best_d) { best_d = d2; best_c = c0 + 2; }
            if (d3 < best_d) { best_d = d3; best_c = c0 + 3; }
        } else {
            for (int32_t c = c0 + 1; c < sz; ++c) {
                double dc = heap[c].d;
                if (dc < best_d) {
                    best_d = dc;
                    best_c = c;
                }
            }
        }
        if (best_d < d_last) {
            HeapEntry be = heap[best_c];
            heap[idx] = be;
            pos[be.node] = idx;
            idx = best_c;
        } else {
            break;
        }
    }
    heap[idx] = last;
    pos[last.node] = idx;
    return top;
}

static void dijkstra_4ary_core(
    int32_t n_nodes,
    const int32_t *indptr,
    const int32_t *indices,
    const double *weights,
    int32_t source,
    double *dist,
    HeapEntry *heap,
    int32_t *pos
) {
    const double inf = INFINITY;
    for (int32_t i = 0; i < n_nodes; ++i) {
        dist[i] = inf;
        pos[i] = -1;
    }

    dist[source] = 0.0;
    heap[0].d = 0.0;
    heap[0].node = source;
    pos[source] = 0;
    int32_t heap_size = 1;

    while (heap_size > 0) {
        HeapEntry top = heap4_pop(&heap_size, heap, pos);
        int32_t u = top.node;
        double du = top.d;
        int32_t start = indptr[u];
        int32_t end = indptr[u + 1];
        for (int32_t e = start; e < end; ++e) {
            int32_t v = indices[e];
            int32_t pv = pos[v];
            if (pv == -2) continue;
            double nd = du + weights[e];
            if (nd < dist[v]) {
                dist[v] = nd;
                if (pv == -1) {
                    int32_t idx = heap_size++;
                    heap4_sift_up(idx, nd, v, heap, pos);
                } else {
                    heap4_sift_up(pv, nd, v, heap, pos);
                }
            }
        }
    }
}

PALANTIR_EXPORT int palantir_dijkstra_single(
    int32_t n_nodes,
    const int32_t *indptr,
    const int32_t *indices,
    const double *weights,
    int32_t source,
    double *out_dist
) {
    if (n_nodes <= 0 || source < 0 || source >= n_nodes ||
        !indptr || !indices || !weights || !out_dist) {
        return -1;
    }
    int use_radix = 1;
    int32_t total_edges = indptr[n_nodes];
    for (int32_t e = 0; e < total_edges; ++e) {
        if (!(weights[e] >= 0.0) || !isfinite(weights[e])) {
            use_radix = 0;
            break;
        }
    }
    if (use_radix) {
        RadixHeap rh;
        memset(&rh, 0, sizeof(rh));
        int rc = dijkstra_radix_core(n_nodes, indptr, indices, weights, source, out_dist, &rh);
        radix_heap_free(&rh);
        return rc;
    }
    HeapEntry *heap = (HeapEntry *)malloc((size_t)n_nodes * sizeof(HeapEntry));
    int32_t *pos = (int32_t *)malloc((size_t)n_nodes * sizeof(int32_t));
    if (!heap || !pos) {
        free(heap);
        free(pos);
        return -2;
    }
    dijkstra_4ary_core(n_nodes, indptr, indices, weights, source, out_dist, heap, pos);
    free(heap);
    free(pos);
    return 0;
}

/*
 * Build BFS cache-locality vertex ordering (old_to_new, new_to_old) and reordered CSR
 * once before running ~1,200 multi-source Dijkstra passes. Adjacent graph neighbors
 * receive nearby vertex IDs, dramatically improving L1/L2 cache locality of pos[v]
 * and dist[v] with zero mathematical approximation.
 */
static int build_bfs_reordered_csr(
    int32_t n_nodes,
    const int32_t *indptr,
    const int32_t *indices,
    const double *weights,
    int32_t **out_old_to_new,
    int32_t **out_r_indptr,
    int32_t **out_r_indices,
    double **out_r_weights
) {
    int32_t nnz = indptr[n_nodes];
    int32_t *old_to_new = (int32_t *)malloc((size_t)n_nodes * sizeof(int32_t));
    int32_t *new_to_old = (int32_t *)malloc((size_t)n_nodes * sizeof(int32_t));
    int32_t *r_indptr = (int32_t *)malloc((size_t)(n_nodes + 1) * sizeof(int32_t));
    int32_t *r_indices = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    double *r_weights = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    if (!old_to_new || !new_to_old || !r_indptr || !r_indices || !r_weights) {
        free(old_to_new);
        free(new_to_old);
        free(r_indptr);
        free(r_indices);
        free(r_weights);
        return -2;
    }

    for (int32_t i = 0; i < n_nodes; ++i) old_to_new[i] = -1;

    /* 2-sweep pseudo-peripheral BFS ordering per connected component:
     * Sweep 1 finds a peripheral vertex (last visited from seed);
     * Sweep 2 builds a tight 1D wavefront ordering along the manifold. */
    int32_t *tmp_q = (int32_t *)malloc((size_t)n_nodes * sizeof(int32_t));
    int8_t *seen1 = (int8_t *)calloc((size_t)n_nodes, sizeof(int8_t));
    if (!tmp_q || !seen1) {
        free(tmp_q);
        free(seen1);
        free(old_to_new);
        free(new_to_old);
        free(r_indptr);
        free(r_indices);
        free(r_weights);
        return -2;
    }

    int32_t q_tail = 0;
    for (int32_t seed = 0; seed < n_nodes; ++seed) {
        if (old_to_new[seed] != -1) continue;
        /* Sweep 1: find peripheral vertex in this component */
        int32_t s1_head = 0, s1_tail = 0;
        seen1[seed] = 1;
        tmp_q[s1_tail++] = seed;
        while (s1_head < s1_tail) {
            int32_t u = tmp_q[s1_head++];
            int32_t start = indptr[u];
            int32_t end = indptr[u + 1];
            for (int32_t e = start; e < end; ++e) {
                int32_t v = indices[e];
                if (!seen1[v]) {
                    seen1[v] = 1;
                    tmp_q[s1_tail++] = v;
                }
            }
        }
        int32_t periph = tmp_q[s1_tail - 1];

        /* Sweep 2: BFS from peripheral vertex */
        int32_t q_head = q_tail;
        old_to_new[periph] = q_tail;
        new_to_old[q_tail++] = periph;
        while (q_head < q_tail) {
            int32_t u = new_to_old[q_head++];
            int32_t start = indptr[u];
            int32_t end = indptr[u + 1];
            for (int32_t e = start; e < end; ++e) {
                int32_t v = indices[e];
                if (old_to_new[v] == -1) {
                    old_to_new[v] = q_tail;
                    new_to_old[q_tail++] = v;
                }
            }
        }
    }
    free(tmp_q);
    free(seen1);

    int32_t wpos = 0;
    r_indptr[0] = 0;
    EdgePair *tmp_row = NULL;
    int32_t tmp_cap = 0;
    for (int32_t nu = 0; nu < n_nodes; ++nu) {
        int32_t u = new_to_old[nu];
        int32_t start = indptr[u];
        int32_t end = indptr[u + 1];
        int32_t deg = end - start;
        if (deg > tmp_cap) {
            int32_t new_cap = deg + 64;
            EdgePair *nb = (EdgePair *)realloc(tmp_row, (size_t)new_cap * sizeof(EdgePair));
            if (!nb) {
                free(tmp_row);
                free(old_to_new);
                free(new_to_old);
                free(r_indptr);
                free(r_indices);
                free(r_weights);
                return -2;
            }
            tmp_row = nb;
            tmp_cap = new_cap;
        }
        for (int32_t i = 0; i < deg; ++i) {
            tmp_row[i].col = old_to_new[indices[start + i]];
            tmp_row[i].val = weights[start + i];
        }
        if (deg > 1) {
            if (deg <= 64) {
                for (int32_t i = 1; i < deg; ++i) {
                    EdgePair key = tmp_row[i];
                    int32_t j = i - 1;
                    while (j >= 0 && tmp_row[j].col > key.col) {
                        tmp_row[j + 1] = tmp_row[j];
                        j--;
                    }
                    tmp_row[j + 1] = key;
                }
            } else {
                qsort(tmp_row, (size_t)deg, sizeof(EdgePair), cmp_edge_pair);
            }
        }
        for (int32_t i = 0; i < deg; ++i) {
            r_indices[wpos] = tmp_row[i].col;
            r_weights[wpos] = tmp_row[i].val;
            wpos++;
        }
        r_indptr[nu + 1] = wpos;
    }

    free(tmp_row);
    free(new_to_old);
    *out_old_to_new = old_to_new;
    *out_r_indptr = r_indptr;
    *out_r_indices = r_indices;
    *out_r_weights = r_weights;
    return 0;
}

PALANTIR_EXPORT int palantir_dijkstra_multi(
    int32_t n_nodes,
    const int32_t *indptr,
    const int32_t *indices,
    const double *weights,
    int32_t n_sources,
    const int32_t *sources,
    double *out_D,
    int32_t n_threads
) {
    if (n_nodes <= 0 || n_sources <= 0 || !indptr || !indices || !weights || !sources || !out_D) {
        return -1;
    }
    if (n_threads < 1) n_threads = 1;

    int use_bfs = (n_nodes >= 2048 && n_sources >= 32);
    int32_t *old_to_new = NULL;
    int32_t *r_indptr = NULL;
    int32_t *r_indices = NULL;
    double *r_weights = NULL;

    if (use_bfs) {
        if (build_bfs_reordered_csr(
                n_nodes, indptr, indices, weights,
                &old_to_new, &r_indptr, &r_indices, &r_weights
            ) != 0) {
            use_bfs = 0;
        }
    }

    const int32_t *g_indptr = use_bfs ? r_indptr : indptr;
    const int32_t *g_indices = use_bfs ? r_indices : indices;
    const double *g_weights = use_bfs ? r_weights : weights;

    /* Check all edge weights are non-negative finite for IEEE-754 monotone radix heap */
    int use_radix = 1;
    int32_t total_edges = g_indptr[n_nodes];
    for (int32_t e = 0; e < total_edges; ++e) {
        if (!(g_weights[e] >= 0.0) || !isfinite(g_weights[e])) {
            use_radix = 0;
            break;
        }
    }

    int alloc_err = 0;
    #pragma omp parallel num_threads(n_threads)
    {
        RadixHeap rh;
        memset(&rh, 0, sizeof(rh));
        HeapEntry *heap = use_radix ? NULL : (HeapEntry *)malloc((size_t)n_nodes * sizeof(HeapEntry));
        int32_t *pos = use_radix ? NULL : (int32_t *)malloc((size_t)n_nodes * sizeof(int32_t));
        double *tmp_dist = use_bfs ? (double *)malloc((size_t)n_nodes * sizeof(double)) : NULL;
        if ((!use_radix && (!heap || !pos)) || (use_bfs && !tmp_dist)) {
            #pragma omp atomic write
            alloc_err = 1;
        }
        #pragma omp barrier

        if (!alloc_err) {
            #pragma omp for schedule(dynamic, 4)
            for (int32_t s = 0; s < n_sources; ++s) {
                int32_t src = sources[s];
                double *row_out = out_D + (size_t)s * (size_t)n_nodes;
                if (src >= 0 && src < n_nodes) {
                    if (use_bfs) {
                        if (use_radix) {
                            if (dijkstra_radix_core(
                                    n_nodes, g_indptr, g_indices, g_weights,
                                    old_to_new[src], tmp_dist, &rh
                                ) != 0) {
                                #pragma omp atomic write
                                alloc_err = 1;
                            }
                        } else {
                            dijkstra_4ary_core(
                                n_nodes, g_indptr, g_indices, g_weights,
                                old_to_new[src], tmp_dist, heap, pos
                            );
                        }
                        for (int32_t j = 0; j < n_nodes; ++j) {
                            row_out[j] = tmp_dist[old_to_new[j]];
                        }
                    } else {
                        if (use_radix) {
                            if (dijkstra_radix_core(
                                    n_nodes, g_indptr, g_indices, g_weights,
                                    src, row_out, &rh
                                ) != 0) {
                                #pragma omp atomic write
                                alloc_err = 1;
                            }
                        } else {
                            dijkstra_4ary_core(
                                n_nodes, g_indptr, g_indices, g_weights,
                                src, row_out, heap, pos
                            );
                        }
                    }
                }
            }
        }
        radix_heap_free(&rh);
        free(tmp_dist);
        free(heap);
        free(pos);
    }

    free(old_to_new);
    free(r_indptr);
    free(r_indices);
    free(r_weights);
    return alloc_err ? -2 : 0;
}

/*
 * Deterministic two-pass Silverman bandwidth:
 *   sdv = std(D.ravel()) * 1.06 * (W * N)^(-0.2)
 */
PALANTIR_EXPORT int palantir_compute_sdv(
    int32_t n_wp,
    int32_t n_cells,
    const double *D_vals,
    double *out_sdv,
    int32_t n_threads
) {
    if (n_wp <= 0 || n_cells <= 0 || !D_vals || !out_sdv) return -1;
    if (n_threads < 1) n_threads = 1;

    double *row_sums = (double *)malloc((size_t)n_wp * sizeof(double));
    if (!row_sums) return -2;

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int32_t i = 0; i < n_wp; ++i) {
        const double *row = D_vals + (size_t)i * (size_t)n_cells;
        double s = 0.0;
        for (int32_t j = 0; j < n_cells; ++j) {
            s += row[j];
        }
        row_sums[i] = s;
    }

    double total_sum = 0.0;
    for (int32_t i = 0; i < n_wp; ++i) {
        total_sum += row_sums[i];
    }
    double total_n = (double)n_wp * (double)n_cells;
    double mean = total_sum / total_n;

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int32_t i = 0; i < n_wp; ++i) {
        const double *row = D_vals + (size_t)i * (size_t)n_cells;
        double sq = 0.0;
        for (int32_t j = 0; j < n_cells; ++j) {
            double diff = row[j] - mean;
            sq += diff * diff;
        }
        row_sums[i] = sq;
    }

    double total_sq = 0.0;
    for (int32_t i = 0; i < n_wp; ++i) {
        total_sq += row_sums[i];
    }
    free(row_sums);

    double std_val = sqrt(total_sq / total_n);
    *out_sdv = std_val * 1.06 * pow(total_n, -0.2);
    return 0;
}

/*
 * Cache-blocked Gaussian softmax + iterative perspective pseudotime refinement.
 */
PALANTIR_EXPORT int palantir_softmax_and_refine(
    int32_t n_wp,
    int32_t n_cells,
    const double *D_vals,
    double sdv,
    int32_t n_start,
    const int32_t *start_rows,
    const int32_t *wp_cell_indices,
    int32_t max_iterations,
    double *W_vals,
    double *out_pseudotime,
    double *out_corrs,
    int32_t *out_n_iters,
    int32_t n_threads
) {
    if (n_wp <= 0 || n_cells <= 0 || !D_vals || !start_rows || n_start <= 0 ||
        !wp_cell_indices || !W_vals || !out_pseudotime || sdv <= 0.0) {
        return -1;
    }
    if (n_threads < 1) n_threads = 1;

    const int32_t TILE = 1024;
    const int32_t n_tiles = (n_cells + TILE - 1) / TILE;
    const double inv_sdv = 1.0 / sdv;

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int32_t t = 0; t < n_tiles; ++t) {
        int32_t j0 = t * TILE;
        int32_t b = n_cells - j0;
        if (b > TILE) b = TILE;

        double col_max[1024];
        double col_sum[1024];
        for (int32_t k = 0; k < b; ++k) {
            col_max[k] = -INFINITY;
            col_sum[k] = 0.0;
        }

        for (int32_t i = 0; i < n_wp; ++i) {
            const double *drow = D_vals + (size_t)i * (size_t)n_cells + j0;
            for (int32_t k = 0; k < b; ++k) {
                double z = drow[k] * inv_sdv;
                double v = -0.5 * z * z;
                if (v > col_max[k]) col_max[k] = v;
            }
        }

        for (int32_t i = 0; i < n_wp; ++i) {
            const double *drow = D_vals + (size_t)i * (size_t)n_cells + j0;
            double *wrow = W_vals + (size_t)i * (size_t)n_cells + j0;
            for (int32_t k = 0; k < b; ++k) {
                double z = drow[k] * inv_sdv;
                double v = -0.5 * z * z - col_max[k];
                double e = (v > -745.0) ? exp(v) : 0.0;
                wrow[k] = e;
                col_sum[k] += e;
            }
        }

        double inv_sum[1024];
        for (int32_t k = 0; k < b; ++k) {
            inv_sum[k] = 1.0 / col_sum[k];
        }
        for (int32_t i = 0; i < n_wp; ++i) {
            double *wrow = W_vals + (size_t)i * (size_t)n_cells + j0;
            for (int32_t k = 0; k < b; ++k) {
                wrow[k] *= inv_sum[k];
            }
        }
    }

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int32_t j = 0; j < n_cells; ++j) {
        double best = D_vals[(size_t)start_rows[0] * (size_t)n_cells + j];
        for (int32_t s = 1; s < n_start; ++s) {
            double v = D_vals[(size_t)start_rows[s] * (size_t)n_cells + j];
            if (v < best) best = v;
        }
        out_pseudotime[j] = best;
    }

    uint8_t *is_start = (uint8_t *)calloc((size_t)n_wp, sizeof(uint8_t));
    double *t_wp = (double *)malloc((size_t)n_wp * sizeof(double));
    double *new_traj = (double *)malloc((size_t)n_cells * sizeof(double));
    double *tile_stats = (double *)malloc((size_t)n_tiles * 5 * sizeof(double));
    if (!is_start || !t_wp || !new_traj || !tile_stats) {
        free(is_start);
        free(t_wp);
        free(new_traj);
        free(tile_stats);
        return -2;
    }
    for (int32_t s = 0; s < n_start; ++s) {
        int32_t r = start_rows[s];
        if (r >= 0 && r < n_wp) is_start[r] = 1;
    }

    int32_t n_iters_done = 0;
    for (int32_t iter = 1; iter < max_iterations; ++iter) {
        for (int32_t i = 0; i < n_wp; ++i) {
            t_wp[i] = is_start[i] ? 0.0 : out_pseudotime[wp_cell_indices[i]];
        }

        #pragma omp parallel for schedule(static) num_threads(n_threads)
        for (int32_t t = 0; t < n_tiles; ++t) {
            int32_t j0 = t * TILE;
            int32_t b = n_cells - j0;
            if (b > TILE) b = TILE;

            double acc[1024];
            double pt_tile[1024];
            for (int32_t k = 0; k < b; ++k) {
                acc[k] = 0.0;
                pt_tile[k] = out_pseudotime[j0 + k];
            }

            for (int32_t i = 0; i < n_wp; ++i) {
                const double *drow = D_vals + (size_t)i * (size_t)n_cells + j0;
                const double *wrow = W_vals + (size_t)i * (size_t)n_cells + j0;
                if (is_start[i]) {
                    for (int32_t k = 0; k < b; ++k) {
                        acc[k] += drow[k] * wrow[k];
                    }
                } else {
                    double tw = t_wp[i];
                    for (int32_t k = 0; k < b; ++k) {
                        double s = (pt_tile[k] < tw) ? -1.0 : 1.0;
                        acc[k] += (drow[k] * s + tw) * wrow[k];
                    }
                }
            }

            double sum_x = 0.0, sum_y = 0.0;
            for (int32_t k = 0; k < b; ++k) {
                new_traj[j0 + k] = acc[k];
                sum_x += pt_tile[k];
                sum_y += acc[k];
            }
            tile_stats[t * 5 + 0] = sum_x;
            tile_stats[t * 5 + 1] = sum_y;
        }

        double sx = 0.0, sy = 0.0;
        for (int32_t t = 0; t < n_tiles; ++t) {
            sx += tile_stats[t * 5 + 0];
            sy += tile_stats[t * 5 + 1];
        }
        double mx = sx / (double)n_cells;
        double my = sy / (double)n_cells;

        #pragma omp parallel for schedule(static) num_threads(n_threads)
        for (int32_t t = 0; t < n_tiles; ++t) {
            int32_t j0 = t * TILE;
            int32_t b = n_cells - j0;
            if (b > TILE) b = TILE;
            double sxx = 0.0, syy = 0.0, sxy = 0.0;
            for (int32_t k = 0; k < b; ++k) {
                double dx = out_pseudotime[j0 + k] - mx;
                double dy = new_traj[j0 + k] - my;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            tile_stats[t * 5 + 2] = sxx;
            tile_stats[t * 5 + 3] = syy;
            tile_stats[t * 5 + 4] = sxy;
        }

        double sxx = 0.0, syy = 0.0, sxy = 0.0;
        for (int32_t t = 0; t < n_tiles; ++t) {
            sxx += tile_stats[t * 5 + 2];
            syy += tile_stats[t * 5 + 3];
            sxy += tile_stats[t * 5 + 4];
        }
        double denom = sqrt(sxx * syy);
        double corr = (denom > 0.0) ? (sxy / denom) : 1.0;

        memcpy(out_pseudotime, new_traj, (size_t)n_cells * sizeof(double));
        if (out_corrs) out_corrs[n_iters_done] = corr;
        n_iters_done++;
        if (corr > 0.9999) break;
    }

    if (out_n_iters) *out_n_iters = n_iters_done;

    double pt_min = out_pseudotime[0];
    double pt_max = out_pseudotime[0];
    for (int32_t j = 1; j < n_cells; ++j) {
        double v = out_pseudotime[j];
        if (v < pt_min) pt_min = v;
        if (v > pt_max) pt_max = v;
    }
    double span = pt_max - pt_min;
    if (span > 0.0) {
        double inv_span = 1.0 / span;
        #pragma omp parallel for schedule(static) num_threads(n_threads)
        for (int32_t j = 0; j < n_cells; ++j) {
            out_pseudotime[j] = (out_pseudotime[j] - pt_min) * inv_span;
        }
    } else {
        for (int32_t j = 0; j < n_cells; ++j) {
            out_pseudotime[j] = 0.0;
        }
    }

    free(tile_stats);
    free(new_traj);
    free(t_wp);
    free(is_start);
    return 0;
}

/*
 * Exact O(N * K) max-min sampling for one 1D column vector.
 */
PALANTIR_EXPORT int palantir_max_min_1d(
    int32_t n_cells,
    const double *vec,
    int32_t init_wp,
    int32_t no_iterations,
    int32_t *out_wps
) {
    if (n_cells <= 0 || no_iterations <= 0 || !vec || !out_wps ||
        init_wp < 0 || init_wp >= n_cells) {
        return -1;
    }
    double *min_dists = (double *)malloc((size_t)n_cells * sizeof(double));
    if (!min_dists) return -2;

    out_wps[0] = init_wp;
    double v0 = vec[init_wp];
    for (int32_t j = 0; j < n_cells; ++j) {
        min_dists[j] = fabs(vec[j] - v0);
    }

    for (int32_t k = 1; k < no_iterations; ++k) {
        int32_t best_j = 0;
        double best_d = min_dists[0];
        for (int32_t j = 1; j < n_cells; ++j) {
            if (min_dists[j] > best_d) {
                best_d = min_dists[j];
                best_j = j;
            }
        }
        out_wps[k] = best_j;
        double vk = vec[best_j];
        for (int32_t j = 0; j < n_cells; ++j) {
            double d = fabs(vec[j] - vk);
            if (d < min_dists[j]) min_dists[j] = d;
        }
    }

    free(min_dists);
    return 0;
}

/*
 * Cache-blocked projection branch_probs = W.T @ bp_wp + exact Shannon entropy.
 */
PALANTIR_EXPORT int palantir_project_and_entropy(
    int32_t n_wp,
    int32_t n_cells,
    int32_t n_term,
    const double *W_vals,
    const double *bp_wp,
    double *out_bp,
    double *out_ent,
    int32_t n_threads
) {
    if (n_wp <= 0 || n_cells <= 0 || n_term < 0 || !W_vals || !out_ent) return -1;
    if (n_term == 0) {
        for (int32_t j = 0; j < n_cells; ++j) out_ent[j] = 0.0;
        return 0;
    }
    if (!bp_wp || !out_bp) return -1;
    if (n_threads < 1) n_threads = 1;

    const int32_t TILE = 512;
    const int32_t n_tiles = (n_cells + TILE - 1) / TILE;

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int32_t t = 0; t < n_tiles; ++t) {
        int32_t j0 = t * TILE;
        int32_t b = n_cells - j0;
        if (b > TILE) b = TILE;

        memset(out_bp + (size_t)j0 * (size_t)n_term, 0, (size_t)b * (size_t)n_term * sizeof(double));

        for (int32_t i = 0; i < n_wp; ++i) {
            const double *wrow = W_vals + (size_t)i * (size_t)n_cells + j0;
            const double *bprow = bp_wp + (size_t)i * (size_t)n_term;
            for (int32_t k = 0; k < b; ++k) {
                double w = wrow[k];
                if (w == 0.0) continue;
                double *dst = out_bp + (size_t)(j0 + k) * (size_t)n_term;
                for (int32_t c = 0; c < n_term; ++c) {
                    dst[c] += w * bprow[c];
                }
            }
        }

        for (int32_t k = 0; k < b; ++k) {
            const double *row = out_bp + (size_t)(j0 + k) * (size_t)n_term;
            double s = 0.0;
            for (int32_t c = 0; c < n_term; ++c) {
                s += row[c];
            }
            if (!(s > 0.0)) {
                out_ent[j0 + k] = NAN;
            } else {
                double h = 0.0;
                for (int32_t c = 0; c < n_term; ++c) {
                    /* Like scipy.stats.entropy, divide directly. A positive
                     * subnormal sum can have an infinite reciprocal. */
                    double p = row[c] / s;
                    if (p > 0.0) {
                        h -= p * log(p);
                    }
                }
                out_ent[j0 + k] = h;
            }
        }
    }
    return 0;
}

/*
 * Helper: insert candidate (d2, cand_idx) into unsorted k-element row buffer
 * and refresh row's worst_d2 / worst_pos. Called < 0.05% of iterations.
 */
static inline void topk_insert_row(
    float *row_d2,
    int32_t *row_idx,
    int32_t k,
    float d2,
    int32_t cand_idx,
    float *worst_d2_ptr,
    int32_t *worst_pos_ptr
) {
    int32_t wp = *worst_pos_ptr;
    row_d2[wp] = d2;
    row_idx[wp] = cand_idx;

    float max_d = row_d2[0];
    int32_t max_p = 0;
    for (int32_t p = 1; p < k; ++p) {
        if (row_d2[p] > max_d) {
            max_d = row_d2[p];
            max_p = p;
        }
    }
    *worst_d2_ptr = max_d;
    *worst_pos_ptr = max_p;
}

/*
 * Symmetric Gram-tile threshold-pruned exact self-kNN candidate update.
 *
 * Given G = X32[i0:i0+m] @ X32[j0:j0+n].T (float, row-major m x n, stride ldg):
 *   d2(gi, gj) = norm2[gi] + norm2[gj] - 2 * G[r, c]
 *   d2 < w  <=>  2*G[r, c] - norm2[gj] > norm2[gi] - w
 *
 * When is_diag == 0 (strict upper triangle i0 + m <= j0), the SAME Gram tile G
 * updates BOTH rows i0..i0+m-1 AND rows j0..j0+n-1, cutting total GEMM FLOPs in HALF.
 * Each row is owned by a single thread in each pass -> deterministic 1T == 4T == 8T.
 */
PALANTIR_EXPORT int palantir_topk_sym_tile(
    int32_t m,
    int32_t n,
    int32_t ldg,
    int32_t i0,
    int32_t j0,
    int32_t is_diag,
    const float *G,
    const float *norm2,
    int32_t k_cand,
    float *best_d2,
    int32_t *best_idx,
    float *worst_d2,
    int32_t *worst_pos,
    int32_t n_threads
) {
    if (m <= 0 || n <= 0 || ldg < n || k_cand <= 0 || !G || !norm2 ||
        !best_d2 || !best_idx || !worst_d2 || !worst_pos) {
        return -1;
    }
    if (n_threads < 1) n_threads = 1;

    const float *nj = norm2 + j0;

    /* Pass 1: update rows gi = i0 .. i0 + m - 1 across columns gj = j0 .. j0 + n - 1
     * Uses 16-wide branchless SIMD block-max pre-filter so GCC auto-vectorizes to AVX-512/AVX2. */
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int32_t r = 0; r < m; ++r) {
        int32_t gi = i0 + r;
        float ni = norm2[gi];
        float w = worst_d2[gi];
        int32_t wp = worst_pos[gi];
        float thr = ni - w;
        float *rd2 = best_d2 + (size_t)gi * (size_t)k_cand;
        int32_t *ridx = best_idx + (size_t)gi * (size_t)k_cand;
        const float *grow = G + (size_t)r * (size_t)ldg;

        int32_t c = 0;
        for (; c + 16 <= n; c += 16) {
            float max_s = -1e38f;
            for (int32_t u = 0; u < 16; ++u) {
                float s = 2.0f * grow[c + u] - nj[c + u];
                if (s > max_s) max_s = s;
            }
            if (PALANTIR_UNLIKELY(max_s > thr)) {
                for (int32_t u = 0; u < 16; ++u) {
                    float s = 2.0f * grow[c + u] - nj[c + u];
                    if (s > thr) {
                        int32_t gj = j0 + c + u;
                        float d2 = ni - s;
                        if (d2 < 0.0f) d2 = 0.0f;
                        topk_insert_row(rd2, ridx, k_cand, d2, gj, &w, &wp);
                        thr = ni - w;
                    }
                }
            }
        }
        for (; c < n; ++c) {
            float score = 2.0f * grow[c] - nj[c];
            if (PALANTIR_UNLIKELY(score > thr)) {
                int32_t gj = j0 + c;
                float d2 = ni - score;
                if (d2 < 0.0f) d2 = 0.0f;
                topk_insert_row(rd2, ridx, k_cand, d2, gj, &w, &wp);
                thr = ni - w;
            }
        }
        worst_d2[gi] = w;
        worst_pos[gi] = wp;
    }

    if (is_diag) return 0;

    /* Pass 2: mirror update rows gj = j0 .. j0 + n - 1 across r = 0 .. m - 1
     * Uses 64-wide branchless SIMD any-hit pre-filter per row strip.
     */
    const float *ni_blk = norm2 + i0;
    const int32_t CB = 64;
    const int32_t n_cblocks = (n + CB - 1) / CB;

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int32_t cb = 0; cb < n_cblocks; ++cb) {
        int32_t c0 = cb * CB;
        int32_t c1 = c0 + CB;
        if (c1 > n) c1 = n;
        int32_t clen = c1 - c0;

        float local_nj[64];
        float local_w[64];
        float local_thr[64];
        int32_t local_wp[64];

        for (int32_t k = 0; k < clen; ++k) {
            int32_t gj = j0 + c0 + k;
            local_nj[k] = norm2[gj];
            local_w[k] = worst_d2[gj];
            local_wp[k] = worst_pos[gj];
            local_thr[k] = local_nj[k] - local_w[k];
        }

        for (int32_t r = 0; r < m; ++r) {
            float nir = ni_blk[r];
            const float *grow = G + (size_t)r * (size_t)ldg + c0;
            int32_t any_hit = 0;
            for (int32_t k = 0; k < clen; ++k) {
                any_hit |= (2.0f * grow[k] - nir > local_thr[k]);
            }
            if (PALANTIR_UNLIKELY(any_hit)) {
                int32_t gi = i0 + r;
                for (int32_t k = 0; k < clen; ++k) {
                    float score = 2.0f * grow[k] - nir;
                    if (score > local_thr[k]) {
                        int32_t gj = j0 + c0 + k;
                        float d2 = local_nj[k] - score;
                        if (d2 < 0.0f) d2 = 0.0f;
                        topk_insert_row(
                            best_d2 + (size_t)gj * (size_t)k_cand,
                            best_idx + (size_t)gj * (size_t)k_cand,
                            k_cand,
                            d2,
                            gi,
                            &local_w[k],
                            &local_wp[k]
                        );
                        local_thr[k] = local_nj[k] - local_w[k];
                    }
                }
            }
        }

        for (int32_t k = 0; k < clen; ++k) {
            int32_t gj = j0 + c0 + k;
            worst_d2[gj] = local_w[k];
            worst_pos[gj] = local_wp[k];
        }
    }
    return 0;
}

/*
 * Asymmetric SIMD-vectorized Gram-tile top-k update for exact 2-shell cluster-ball kNN.
 * Given G = X[q_indices] @ X[j0:j0+n].T (m x n, stride ldg), updates each query row
 * gi = q_indices[r] against target columns gj = j0 .. j0 + n - 1.
 */
PALANTIR_EXPORT int palantir_topk_asym_tile(
    int32_t m,
    int32_t n,
    int32_t ldg,
    const int32_t *q_indices,
    int32_t j0,
    const float *G,
    const float *norm2,
    int32_t k_cand,
    float *best_d2,
    int32_t *best_idx,
    float *worst_d2,
    int32_t *worst_pos,
    int32_t n_threads
) {
    if (m <= 0 || n <= 0 || ldg < n || k_cand <= 0 || !q_indices || !G || !norm2 ||
        !best_d2 || !best_idx || !worst_d2 || !worst_pos) {
        return -1;
    }
    if (n_threads < 1) n_threads = 1;

    const float *nj = norm2 + j0;

    #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && m >= 64)
    for (int32_t r = 0; r < m; ++r) {
        int32_t gi = q_indices[r];
        float ni = norm2[gi];
        float w = worst_d2[gi];
        int32_t wp = worst_pos[gi];
        float thr = ni - w;
        float *rd2 = best_d2 + (size_t)gi * (size_t)k_cand;
        int32_t *ridx = best_idx + (size_t)gi * (size_t)k_cand;
        const float *grow = G + (size_t)r * (size_t)ldg;

        int32_t c = 0;
        for (; c + 16 <= n; c += 16) {
            float max_s = -1e38f;
            for (int32_t u = 0; u < 16; ++u) {
                float s = 2.0f * grow[c + u] - nj[c + u];
                if (s > max_s) max_s = s;
            }
            if (PALANTIR_UNLIKELY(max_s > thr)) {
                for (int32_t u = 0; u < 16; ++u) {
                    float s = 2.0f * grow[c + u] - nj[c + u];
                    if (s > thr) {
                        int32_t gj = j0 + c + u;
                        float d2 = ni - s;
                        if (d2 < 0.0f) d2 = 0.0f;
                        topk_insert_row(rd2, ridx, k_cand, d2, gj, &w, &wp);
                        thr = ni - w;
                    }
                }
            }
        }
        for (; c < n; ++c) {
            float score = 2.0f * grow[c] - nj[c];
            if (PALANTIR_UNLIKELY(score > thr)) {
                int32_t gj = j0 + c;
                float d2 = ni - score;
                if (d2 < 0.0f) d2 = 0.0f;
                topk_insert_row(rd2, ridx, k_cand, d2, gj, &w, &wp);
                thr = ni - w;
            }
        }
        worst_d2[gi] = w;
        worst_pos[gi] = wp;
    }
    return 0;
}

/*
 * Finalize exact self-kNN: for each cell i, recompute exact float64 Euclidean
 * distance sqrt(sum_d (X[i,d] - X[j,d])^2) for its k_cand candidates,
 * sort ascending by (dist, idx), output exact top knn_out distances and indices,
 * and flag out_tied[i] = 1 if:
 *   1. fewer than knn_out valid candidates exist,
 *   2. there is a near-zero duplicate cell (db[1] <= 1e-12 * d_last),
 *   3. there is a near-tie at the knn_out boundary, OR
 *   4. the float32 Gram + centering error bound cannot certify that every
 *      excluded point (which had d2_f32 >= worst_d2[i]) lies strictly beyond
 *      d_last^2 (prevents silent wrong neighbors under extreme centroid offsets).
 */
PALANTIR_EXPORT int palantir_exact_knn_finalize(
    int32_t n_cells,
    int32_t n_dims,
    const float *X,
    int32_t k_cand,
    const int32_t *cand_idx,
    int32_t knn_out,
    const float *norm2,
    const float *worst_d2,
    double *out_dist,
    int32_t *out_idx,
    uint8_t *out_tied,
    int32_t n_threads
) {
    if (n_cells <= 0 || n_dims <= 0 || k_cand <= 0 || knn_out <= 0 ||
        knn_out > k_cand || !X || !cand_idx || !norm2 || !worst_d2 ||
        !out_dist || !out_idx) {
        return -1;
    }
    if (n_threads < 1) n_threads = 1;

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int32_t i = 0; i < n_cells; ++i) {
        const float *xi = X + (size_t)i * (size_t)n_dims;
        const int32_t *cands = cand_idx + (size_t)i * (size_t)k_cand;
        double d_buf[128];
        int32_t idx_buf[128];
        int32_t cnt = 0;

        /* Fallback heap alloc only if k_cand > 128 */
        double *db = (k_cand <= 128) ? d_buf : (double *)malloc((size_t)k_cand * sizeof(double));
        int32_t *ib = (k_cand <= 128) ? idx_buf : (int32_t *)malloc((size_t)k_cand * sizeof(int32_t));

        for (int32_t p = 0; p < k_cand; ++p) {
            int32_t j = cands[p];
            if (j < 0 || j >= n_cells) continue;
            double s = 0.0;
            if (j != i) {
                const float *xj = X + (size_t)j * (size_t)n_dims;
                for (int32_t d = 0; d < n_dims; ++d) {
                    double diff = (double)xi[d] - (double)xj[d];
                    s += diff * diff;
                }
            }
            /* sklearn's float32 brute force rounds squared distances before sqrt. */
            db[cnt] = sqrt((double)(float)s);
            ib[cnt] = j;
            cnt++;
        }

        /* Insertion sort ascending by (dist, idx) */
        for (int32_t a = 1; a < cnt; ++a) {
            double kd = db[a];
            int32_t ki = ib[a];
            int32_t b = a - 1;
            while (b >= 0 && (db[b] > kd || (db[b] == kd && ib[b] > ki))) {
                db[b + 1] = db[b];
                ib[b + 1] = ib[b];
                b--;
            }
            db[b + 1] = kd;
            ib[b + 1] = ki;
        }

        double *od = out_dist + (size_t)i * (size_t)knn_out;
        int32_t *oi = out_idx + (size_t)i * (size_t)knn_out;
        int32_t take = (cnt < knn_out) ? cnt : knn_out;
        for (int32_t a = 0; a < take; ++a) {
            od[a] = db[a];
            oi[a] = ib[a];
        }
        for (int32_t a = take; a < knn_out; ++a) {
            od[a] = 0.0;
            oi[a] = i;
        }

        if (out_tied) {
            uint8_t tied = 0;
            if (take < knn_out) {
                tied = 1;
            } else {
                double d_last = db[knn_out - 1];
                double d_last2 = d_last * d_last;
                /* Rigorous Higham bound for float32 centering + Gram expansion:
                 * |d2_f32(i, j) - d2_true(i, j)| <= 4 * u32 * (2*D + 10) * (3*norm2[i] + 2*d_last^2) + 1e-35
                 * Every excluded candidate j had d2_f32(i, j) >= worst_d2[i].
                 * If worst_d2[i] <= d_last^2 + err_d2, flag row for exact fallback. */
                const double u32 = 5.960464477539063e-8; /* 2^-24 */
                double err_d2 = 4.0 * u32 * (double)(2 * n_dims + 10) *
                                (3.0 * (double)norm2[i] + 2.0 * d_last2) + 1e-35;
                double w_d2 = (double)worst_d2[i];
                if (knn_out > 1 && db[1] <= 1e-12 * (d_last + 1e-30)) {
                    tied = 1;
                } else if (cnt > knn_out &&
                           db[knn_out] - d_last <= 1e-12 * (d_last + 1e-30)) {
                    tied = 1;
                } else if (!(w_d2 > d_last2 + err_d2)) {
                    tied = 1;
                }
            }
            out_tied[i] = tied;
        }

        if (k_cand > 128) {
            free(db);
            free(ib);
        }
    }
    return 0;
}

/*
 * Deterministic OpenMP CSR SpMV: y = A @ x
 * Row-parallel with sequential per-row summation -> 1T == 4T == 8T bit-identical.
 */
PALANTIR_EXPORT int palantir_csr_matvec(
    int32_t n_rows,
    const int32_t *indptr,
    const int32_t *indices,
    const double *data,
    const double *x,
    double *y,
    int32_t n_threads
) {
    if (n_rows <= 0 || !indptr || !indices || !data || !x || !y) return -1;
    if (n_threads < 1) n_threads = 1;

    #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && n_rows >= 4096)
    for (int32_t i = 0; i < n_rows; ++i) {
        int32_t start = indptr[i];
        int32_t end = indptr[i + 1];
        double acc = 0.0;
        for (int32_t k = start; k < end; ++k) {
#if defined(__GNUC__) || defined(__clang__)
            if (k + 8 < end) {
                __builtin_prefetch(&x[indices[k + 8]], 0, 1);
            }
#endif
            acc += data[k] * x[indices[k]];
        }
        y[i] = acc;
    }
    return 0;
}
