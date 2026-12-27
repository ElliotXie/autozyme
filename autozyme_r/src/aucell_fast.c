/* aucell_fast.c
 *
 * C99 + OpenMP sparse/dense AUCell acceleration kernels.
 * aucell_sample_c samples random ties by default. Analytical alternatives
 * and the standalone scorer follow:
 *   1. aucell_sparse_run_c : fused sparse dgCMatrix ranking + exact analytical
 *                            tie-expectation AUC scoring (zero densification).
 *                            Uses L1-resident active-gene bitset, 64-bit bitmask
 *                            sparse bucket counting for integer UMI counts, and
 *                            single-pass float collector + O(n) partial top-K
 *                            selection for continuous log-normalized expression.
 *   2. aucell_dense_run_c  : fused dense matrix ranking + exact analytical
 *                            tie-expectation AUC scoring.
 *   3. aucell_calc_auc_c   : exact 0-error AUCell_calcAUC on precomputed rankings
 *                            via the telescoping identity sum_{r < T} (T - r).
 *
 * Mathematical identity:
 *   For any gene set S with sorted ranks r_(1) < ... < r_(m) < T:
 *     sum(diff(c(r_(1..m), T)) * (1:m)) == sum_{g in S, r_g < T} (T - r_g).
 *   For a tie group occupying ranks [a, b] (size m = b - a + 1) under uniform
 *   random tie-breaking:
 *     - If b < T:      E[max(0, T - r)] = T - 0.5 * (a + b)
 *     - If a < T <= b: E[max(0, T - r)] = L * (L + 1) / (2 * m), where L = T - a
 *     - If a >= T:     E[max(0, T - r)] = 0.
 *
 * Deterministic bit-for-bit across 1T, 4T, and 8T.
 */

#include <R.h>
#include <Rinternals.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _OPENMP
#include <omp.h>
#ifndef _WIN32
#include <unistd.h>
#include <pthread.h>
static volatile int g_aucell_forked = 0;
static pid_t g_aucell_init_pid = 0;
static void aucell_atfork_child(void) {
    g_aucell_forked = 1;
}
__attribute__((constructor))
static void aucell_register_atfork(void) {
    g_aucell_init_pid = getpid();
    pthread_atfork(NULL, NULL, aucell_atfork_child);
}
static int aucell_safe_threads(int req) {
    if (req <= 1) return 1;
    if (g_aucell_forked) return 1;
    if (g_aucell_init_pid != 0 && getpid() != g_aucell_init_pid) {
        g_aucell_forked = 1;
        return 1;
    }
    return req;
}
#else
static int aucell_safe_threads(int req) {
    return (req > 1) ? req : 1;
}
#endif
#else
static int aucell_safe_threads(int req) {
    (void)req;
    return 1;
}
#endif

#define BUCKET_MAX 4096
#define BMASK_WORDS ((BUCKET_MAX >> 6) + 1)

typedef struct {
    double val;
    int gene;
} ValGene;

typedef struct {
    int iv;
    int gene;
} IntGene;

static inline int highest_bit_u64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return 63 - __builtin_clzll(x);
#else
    int b = 63;
    while (b > 0 && ((x >> b) & 1ULL) == 0ULL) --b;
    return b;
#endif
}

static inline int lowest_bit_u64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int b = 0;
    while (b < 63 && ((x >> b) & 1ULL) == 0ULL) ++b;
    return b;
#endif
}

static inline int is_gene_active(const uint64_t *active_bits, int g) {
    return (int)((active_bits[g >> 6] >> (g & 63)) & 1ULL);
}

/* Fast descending introsort for ValGene (descending by val) */
static inline void vg_insertion_sort_desc(ValGene *arr, int n) {
    for (int i = 1; i < n; ++i) {
        ValGene key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j].val < key.val) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

static inline void vg_sift_down_min(ValGene *arr, int start, int n) {
    int root = start;
    while (2 * root + 1 < n) {
        int child = 2 * root + 1;
        int sw = root;
        if (arr[sw].val > arr[child].val) sw = child;
        if (child + 1 < n && arr[sw].val > arr[child + 1].val) sw = child + 1;
        if (sw == root) return;
        ValGene tmp = arr[root]; arr[root] = arr[sw]; arr[sw] = tmp;
        root = sw;
    }
}

static void vg_heapsort_desc(ValGene *arr, int n) {
    for (int i = n / 2 - 1; i >= 0; --i) {
        vg_sift_down_min(arr, i, n);
    }
    for (int end = n - 1; end > 0; --end) {
        ValGene tmp = arr[0]; arr[0] = arr[end]; arr[end] = tmp;
        vg_sift_down_min(arr, 0, end);
    }
}

static void vg_introsort_desc(ValGene *arr, int n, int depth_limit) {
    while (n > 24) {
        if (depth_limit == 0) {
            vg_heapsort_desc(arr, n);
            return;
        }
        --depth_limit;
        int mid = n >> 1;
        int last = n - 1;
        if (arr[mid].val > arr[0].val) { ValGene t = arr[0]; arr[0] = arr[mid]; arr[mid] = t; }
        if (arr[last].val > arr[0].val) { ValGene t = arr[0]; arr[0] = arr[last]; arr[last] = t; }
        if (arr[last].val > arr[mid].val) { ValGene t = arr[mid]; arr[mid] = arr[last]; arr[last] = t; }
        double pivot = arr[mid].val;

        int lt = 0, i = 0, gt = n - 1;
        while (i <= gt) {
            if (arr[i].val > pivot) {
                ValGene t = arr[lt]; arr[lt] = arr[i]; arr[i] = t;
                ++lt; ++i;
            } else if (arr[i].val < pivot) {
                ValGene t = arr[i]; arr[i] = arr[gt]; arr[gt] = t;
                --gt;
            } else {
                ++i;
            }
        }
        int left_n = lt;
        int right_n = n - (gt + 1);
        if (left_n < right_n) {
            if (left_n > 1) vg_introsort_desc(arr, left_n, depth_limit);
            arr += (gt + 1);
            n = right_n;
        } else {
            if (right_n > 1) vg_introsort_desc(arr + gt + 1, right_n, depth_limit);
            n = left_n;
        }
    }
    if (n > 1) vg_insertion_sort_desc(arr, n);
}

static void vg_sort_desc(ValGene *arr, int n) {
    if (n <= 1) return;
    int depth = 0;
    for (int m = n; m > 0; m >>= 1) ++depth;
    vg_introsort_desc(arr, n, 2 * depth);
}

static void vg_partial_top_k_desc(
    ValGene *arr, int n, int K,
    int *out_gt_end, int *out_eq_end, double *out_cut_val
) {
    int lo = 0, hi = n - 1;
    int target = K - 1;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid].val > arr[lo].val) { ValGene t = arr[lo]; arr[lo] = arr[mid]; arr[mid] = t; }
        if (arr[hi].val > arr[lo].val)  { ValGene t = arr[lo]; arr[lo] = arr[hi];  arr[hi] = t; }
        if (arr[hi].val > arr[mid].val) { ValGene t = arr[mid]; arr[mid] = arr[hi]; arr[hi] = t; }
        double pivot = arr[mid].val;

        int lt = lo, i = lo, gt = hi;
        while (i <= gt) {
            if (arr[i].val > pivot) {
                ValGene t = arr[lt]; arr[lt] = arr[i]; arr[i] = t;
                ++lt; ++i;
            } else if (arr[i].val < pivot) {
                ValGene t = arr[i]; arr[i] = arr[gt]; arr[gt] = t;
                --gt;
            } else {
                ++i;
            }
        }
        if (target < lt) {
            hi = lt - 1;
        } else if (target > gt) {
            lo = gt + 1;
        } else {
            break;
        }
    }
    double v_cut = arr[target].val;
    int lt = 0, i = 0, gt = n - 1;
    while (i <= gt) {
        if (arr[i].val > v_cut) {
            ValGene t = arr[lt]; arr[lt] = arr[i]; arr[i] = t;
            ++lt; ++i;
        } else if (arr[i].val < v_cut) {
            ValGene t = arr[i]; arr[i] = arr[gt]; arr[gt] = t;
            --gt;
        } else {
            ++i;
        }
    }
    if (lt > 1) vg_sort_desc(arr, lt);
    *out_gt_end = lt;
    *out_eq_end = gt + 1;
    *out_cut_val = v_cut;
}

static inline void scatter_gene_weight(
    int g, double delta,
    const int *gs_ptr, const int *gs_idx, double *acc
) {
    int p0 = gs_ptr[g];
    int p1 = gs_ptr[g + 1];
    for (int k = p0; k < p1; ++k) {
        acc[gs_idx[k]] += delta;
    }
}

static int process_sorted_vg(
    const ValGene *arr, int n, int rank_start, int T, double w_0,
    const uint64_t *active_bits, const int *gs_ptr, const int *gs_idx, double *acc
) {
    int rank_cur = rank_start;
    int i = 0;
    while (i < n) {
        double v = arr[i].val;
        int j = i + 1;
        while (j < n && arr[j].val == v) ++j;
        int m = j - i;
        int r_end = rank_cur + m - 1;
        double w = 0.0;
        if (rank_cur < T) {
            if (r_end < T) {
                w = (double)T - 0.5 * (double)(rank_cur + r_end);
            } else {
                double L = (double)(T - rank_cur);
                w = (L * (L + 1.0)) / (2.0 * (double)m);
            }
        }
        double delta = w - w_0;
        if (delta != 0.0) {
            for (int k = i; k < j; ++k) {
                int g = arr[k].gene;
                if (is_gene_active(active_bits, g)) {
                    scatter_gene_weight(g, delta, gs_ptr, gs_idx, acc);
                }
            }
        }
        rank_cur += m;
        i = j;
        if (rank_cur >= T && w_0 == 0.0) break;
    }
    return rank_cur;
}

static inline void clear_occupied_buckets(int *bucket_cnt, uint64_t *bmask, int min_w, int max_w) {
    for (int w = min_w; w <= max_w; ++w) {
        uint64_t m = bmask[w];
        while (m) {
            int bit = lowest_bit_u64(m);
            bucket_cnt[(w << 6) | bit] = 0;
            m &= (m - 1ULL);
        }
        bmask[w] = 0ULL;
    }
}

/* Per-cell worker for sparse dgCMatrix fused kernel (returns 1 if NA seen, 0 otherwise) */
static int aucell_sparse_run_cell(
    int j,
    const int *col_p, const int *row_i, const double *val_x,
    int G, int S, int T, int K_lim,
    const uint64_t *active_bits, const int *gs_ptr, const int *gs_idx,
    const int *set_sizes, const double *inv_max_auc,
    double *out,
    double *acc, int *bucket_cnt, double *bucket_w, uint64_t *bmask,
    IntGene *active_int, ValGene *pos_flt, ValGene *neg_buf,
    int *thread_float_hint
) {
    const int c0 = col_p[j];
    const int c1 = col_p[j + 1];
    double *out_col = out + (size_t)j * (size_t)S;

    int n_pos = 0;
    int n_neg = 0;
    int col_na = 0;
    int used_float_path = 0;

    if (!(*thread_float_hint)) {
        int n_pos_flt = 0;
        int n_active_int = 0;
        int max_w = -1;
        int min_w = BMASK_WORDS;
        int saw_frac = 0;

        for (int idx = c0; idx < c1; ++idx) {
            double v = val_x[idx];
            if (isnan(v)) { col_na = 1; break; }
            if (v > 0.0) {
                ++n_pos;
                if (v <= (double)BUCKET_MAX) {
                    int iv = (int)v;
                    if ((double)iv == v && iv >= 1) {
                        int w = iv >> 6;
                        bucket_cnt[iv] += 1;
                        bmask[w] |= (1ULL << (iv & 63));
                        if (w > max_w) max_w = w;
                        if (w < min_w) min_w = w;
                        int g = row_i[idx];
                        if (is_gene_active(active_bits, g)) {
                            active_int[n_active_int].iv = iv;
                            active_int[n_active_int].gene = g;
                            ++n_active_int;
                        }
                        continue;
                    }
                    saw_frac = 1;
                    break;
                } else {
                    pos_flt[n_pos_flt].val = v;
                    pos_flt[n_pos_flt].gene = row_i[idx];
                    ++n_pos_flt;
                }
            } else if (v < 0.0) {
                neg_buf[n_neg].val = v;
                neg_buf[n_neg].gene = row_i[idx];
                ++n_neg;
            }
        }

        if (col_na) {
            if (max_w >= min_w) clear_occupied_buckets(bucket_cnt, bmask, min_w, max_w);
            return 1;
        }

        if (saw_frac) {
            if (max_w >= min_w) clear_occupied_buckets(bucket_cnt, bmask, min_w, max_w);
            *thread_float_hint = 1;
            used_float_path = 1;
        } else {
            const int n_zero = G - n_pos - n_neg;
            double w_0 = 0.0;
            if (n_pos < K_lim && n_zero > 0) {
                int r_z0 = n_pos + 1;
                int r_z1 = n_pos + n_zero;
                if (r_z1 < T) {
                    w_0 = (double)T - 0.5 * (double)(r_z0 + r_z1);
                } else {
                    double L = (double)(T - r_z0);
                    w_0 = (L * (L + 1.0)) / (2.0 * (double)n_zero);
                }
            }

            if (w_0 != 0.0) {
                for (int s = 0; s < S; ++s) acc[s] = w_0 * (double)set_sizes[s];
            } else {
                memset(acc, 0, (size_t)S * sizeof(double));
            }

            int rank_cur = 1;
            if (n_pos_flt > 0) {
                if (n_pos_flt > K_lim + 64 && w_0 == 0.0) {
                    int gt_end = 0, eq_end = 0;
                    double v_cut = 0.0;
                    vg_partial_top_k_desc(pos_flt, n_pos_flt, K_lim, &gt_end, &eq_end, &v_cut);
                    rank_cur = process_sorted_vg(pos_flt, eq_end, 1, T, 0.0, active_bits, gs_ptr, gs_idx, acc);
                } else {
                    vg_sort_desc(pos_flt, n_pos_flt);
                    rank_cur = process_sorted_vg(pos_flt, n_pos_flt, 1, T, w_0, active_bits, gs_ptr, gs_idx, acc);
                }
            }

            int stop_b = BUCKET_MAX + 1;
            if (max_w >= min_w) {
                int done_early = 0;
                for (int w = max_w; w >= min_w; --w) {
                    uint64_t m = bmask[w];
                    if (!m) continue;
                    if (!done_early) {
                        uint64_t m_walk = m;
                        while (m_walk) {
                            int bit = highest_bit_u64(m_walk);
                            int b = (w << 6) | bit;
                            int cnt = bucket_cnt[b];
                            int r_end = rank_cur + cnt - 1;
                            if (rank_cur < T) {
                                if (r_end < T) {
                                    bucket_w[b] = (double)T - 0.5 * (double)(rank_cur + r_end);
                                } else {
                                    double L = (double)(T - rank_cur);
                                    bucket_w[b] = (L * (L + 1.0)) / (2.0 * (double)cnt);
                                }
                                stop_b = b;
                            } else {
                                bucket_w[b] = 0.0;
                            }
                            rank_cur += cnt;
                            m_walk ^= (1ULL << bit);
                            if (rank_cur >= T && w_0 == 0.0) {
                                done_early = 1;
                                break;
                            }
                        }
                    }
                    while (m) {
                        int bit = lowest_bit_u64(m);
                        bucket_cnt[(w << 6) | bit] = 0;
                        m &= (m - 1ULL);
                    }
                    bmask[w] = 0ULL;
                }

                if (w_0 == 0.0) {
                    for (int k = 0; k < n_active_int; ++k) {
                        int iv = active_int[k].iv;
                        if (iv >= stop_b) {
                            double wv = bucket_w[iv];
                            if (wv != 0.0) {
                                scatter_gene_weight(active_int[k].gene, wv, gs_ptr, gs_idx, acc);
                            }
                        }
                    }
                } else {
                    for (int k = 0; k < n_active_int; ++k) {
                        double delta = bucket_w[active_int[k].iv] - w_0;
                        if (delta != 0.0) {
                            scatter_gene_weight(active_int[k].gene, delta, gs_ptr, gs_idx, acc);
                        }
                    }
                }
            }

            if (n_neg > 0) {
                int rank_neg_start = n_pos + n_zero + 1;
                if (rank_neg_start < T) {
                    vg_sort_desc(neg_buf, n_neg);
                    process_sorted_vg(neg_buf, n_neg, rank_neg_start, T, w_0, active_bits, gs_ptr, gs_idx, acc);
                } else if (w_0 != 0.0) {
                    for (int k = 0; k < n_neg; ++k) {
                        int g = neg_buf[k].gene;
                        if (is_gene_active(active_bits, g)) {
                            scatter_gene_weight(g, -w_0, gs_ptr, gs_idx, acc);
                        }
                    }
                }
            }

            for (int s = 0; s < S; ++s) out_col[s] = acc[s] * inv_max_auc[s];
        }
    } else {
        used_float_path = 1;
    }

    if (used_float_path) {
        n_pos = 0;
        n_neg = 0;
        for (int idx = c0; idx < c1; ++idx) {
            double v = val_x[idx];
            if (isnan(v)) { col_na = 1; break; }
            if (v > 0.0) {
                pos_flt[n_pos].val = v;
                pos_flt[n_pos].gene = row_i[idx];
                ++n_pos;
            } else if (v < 0.0) {
                neg_buf[n_neg].val = v;
                neg_buf[n_neg].gene = row_i[idx];
                ++n_neg;
            }
        }
        if (col_na) return 1;

        const int n_zero = G - n_pos - n_neg;
        double w_0 = 0.0;
        if (n_pos < K_lim && n_zero > 0) {
            int r_z0 = n_pos + 1;
            int r_z1 = n_pos + n_zero;
            if (r_z1 < T) {
                w_0 = (double)T - 0.5 * (double)(r_z0 + r_z1);
            } else {
                double L = (double)(T - r_z0);
                w_0 = (L * (L + 1.0)) / (2.0 * (double)n_zero);
            }
        }

        if (w_0 != 0.0) {
            for (int s = 0; s < S; ++s) acc[s] = w_0 * (double)set_sizes[s];
        } else {
            memset(acc, 0, (size_t)S * sizeof(double));
        }

        if (n_pos > K_lim + 64 && w_0 == 0.0) {
            int gt_end = 0, eq_end = 0;
            double v_cut = 0.0;
            vg_partial_top_k_desc(pos_flt, n_pos, K_lim, &gt_end, &eq_end, &v_cut);
            process_sorted_vg(pos_flt, eq_end, 1, T, 0.0, active_bits, gs_ptr, gs_idx, acc);
        } else if (n_pos > 0) {
            vg_sort_desc(pos_flt, n_pos);
            process_sorted_vg(pos_flt, n_pos, 1, T, w_0, active_bits, gs_ptr, gs_idx, acc);
        }

        if (n_neg > 0) {
            int rank_neg_start = n_pos + n_zero + 1;
            if (rank_neg_start < T) {
                vg_sort_desc(neg_buf, n_neg);
                process_sorted_vg(neg_buf, n_neg, rank_neg_start, T, w_0, active_bits, gs_ptr, gs_idx, acc);
            } else if (w_0 != 0.0) {
                for (int k = 0; k < n_neg; ++k) {
                    int g = neg_buf[k].gene;
                    if (is_gene_active(active_bits, g)) {
                        scatter_gene_weight(g, -w_0, gs_ptr, gs_idx, acc);
                    }
                }
            }
        }

        for (int s = 0; s < S; ++s) out_col[s] = acc[s] * inv_max_auc[s];
    }
    return 0;
}

static void aucell_dense_run_cell(
    int j, int is_int, const int *mat_i, const double *mat_d,
    int G, int S, int T, int K_lim,
    const uint64_t *active_bits, const int *gs_ptr, const int *gs_idx,
    const double *inv_max_auc, double *out,
    double *acc, ValGene *col_buf, int *col_na_out
) {
    const size_t offset = (size_t)j * (size_t)G;
    double *out_col = out + (size_t)j * (size_t)S;
    int col_na = 0;

    if (is_int) {
        const int *col = mat_i + offset;
        for (int g = 0; g < G; ++g) {
            int iv = col[g];
            if (iv == NA_INTEGER) { col_na = 1; break; }
            col_buf[g].val = (double)iv;
            col_buf[g].gene = g;
        }
    } else {
        const double *col = mat_d + offset;
        for (int g = 0; g < G; ++g) {
            double v = col[g];
            if (isnan(v)) { col_na = 1; break; }
            col_buf[g].val = v;
            col_buf[g].gene = g;
        }
    }

    if (col_na) {
        *col_na_out = 1;
        return;
    }

    memset(acc, 0, (size_t)S * sizeof(double));
    if (G > K_lim + 64) {
        int gt_end = 0, eq_end = 0;
        double v_cut = 0.0;
        vg_partial_top_k_desc(col_buf, G, K_lim, &gt_end, &eq_end, &v_cut);
        process_sorted_vg(col_buf, eq_end, 1, T, 0.0, active_bits, gs_ptr, gs_idx, acc);
    } else {
        vg_sort_desc(col_buf, G);
        process_sorted_vg(col_buf, G, 1, T, 0.0, active_bits, gs_ptr, gs_idx, acc);
    }

    for (int s = 0; s < S; ++s) {
        out_col[s] = acc[s] * inv_max_auc[s];
    }
    *col_na_out = 0;
}

static void aucell_calc_auc_cell(
    int j, int is_int, const int *rk_i, const double *rk_d,
    int G, int S, int n_active, const int *active_genes,
    const int *gs_ptr, const int *gs_idx, const double *inv_max_auc,
    int T_int, double T_dbl, double *out, double *acc
) {
    memset(acc, 0, (size_t)S * sizeof(double));
    const size_t offset = (size_t)j * (size_t)G;
    double *out_col = out + (size_t)j * (size_t)S;

    if (is_int) {
        const int *col = rk_i + offset;
        for (int a = 0; a < n_active; ++a) {
            int g = active_genes[a];
            int r = col[g];
            if (r != NA_INTEGER && r < T_int) {
                double w = (double)(T_int - r);
                scatter_gene_weight(g, w, gs_ptr, gs_idx, acc);
            }
        }
    } else {
        const double *col = rk_d + offset;
        for (int a = 0; a < n_active; ++a) {
            int g = active_genes[a];
            double r = col[g];
            if (!isnan(r) && r < T_dbl) {
                double w = T_dbl - r;
                scatter_gene_weight(g, w, gs_ptr, gs_idx, acc);
            }
        }
    }

    for (int s = 0; s < S; ++s) {
        out_col[s] = acc[s] * inv_max_auc[s];
    }
}

/* ============================================================================
 * 1. Sparse dgCMatrix fused AUCell_run kernel
 * ============================================================================ */
SEXP aucell_sparse_run_c(
    SEXP p_sexp,
    SEXP i_sexp,
    SEXP x_sexp,
    SEXP n_genes_sexp,
    SEXP gs_ptr_sexp,
    SEXP gs_idx_sexp,
    SEXP set_sizes_sexp,
    SEXP inv_max_auc_sexp,
    SEXP T_sexp,
    SEXP n_threads_sexp
) {
    const int *col_p = INTEGER(p_sexp);
    const int *row_i = INTEGER(i_sexp);
    const double *val_x = REAL(x_sexp);
    const int G = asInteger(n_genes_sexp);
    const int N = (int)(XLENGTH(p_sexp) - 1);
    const int *gs_ptr = INTEGER(gs_ptr_sexp);
    const int *gs_idx = INTEGER(gs_idx_sexp);
    const int *set_sizes = INTEGER(set_sizes_sexp);
    const double *inv_max_auc = REAL(inv_max_auc_sexp);
    const int S = (int)XLENGTH(set_sizes_sexp);
    const int T = asInteger(T_sexp);
    const int K_lim = T - 1;
    int n_threads = asInteger(n_threads_sexp);
    if (n_threads < 1) n_threads = 1;

    SEXP out_sexp = PROTECT(allocMatrix(REALSXP, S, N));
    double *out = REAL(out_sexp);

    if (N == 0 || S == 0) {
        UNPROTECT(1);
        return out_sexp;
    }

    /* Build L1-resident active-gene bitset (only ~4 KB for 32k genes) */
    const int n_act_words = (G + 63) >> 6;
    uint64_t *active_bits = (uint64_t *)calloc((size_t)(n_act_words > 0 ? n_act_words : 1), sizeof(uint64_t));
    if (!active_bits) {
        UNPROTECT(1);
        error("aucell_sparse_run_c: active_bits allocation failed");
    }
    for (int g = 0; g < G; ++g) {
        if (gs_ptr[g] < gs_ptr[g + 1]) {
            active_bits[g >> 6] |= (1ULL << (g & 63));
        }
    }

    int max_nnz = 0;
    for (int j = 0; j < N; ++j) {
        int c_nnz = col_p[j + 1] - col_p[j];
        if (c_nnz > max_nnz) max_nnz = c_nnz;
    }
    if (max_nnz < 1) max_nnz = 1;

    int has_na_global = 0;
    int alloc_fail_global = 0;
    n_threads = aucell_safe_threads(n_threads);

    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            double *acc = (double *)malloc((size_t)S * sizeof(double));
            int *bucket_cnt = (int *)calloc((size_t)(BUCKET_MAX + 1), sizeof(int));
            double *bucket_w = (double *)malloc((size_t)(BUCKET_MAX + 1) * sizeof(double));
            uint64_t bmask[BMASK_WORDS];
            memset(bmask, 0, sizeof(bmask));
            IntGene *active_int = (IntGene *)malloc((size_t)max_nnz * sizeof(IntGene));
            ValGene *pos_flt = (ValGene *)malloc((size_t)max_nnz * sizeof(ValGene));
            ValGene *neg_buf = (ValGene *)malloc((size_t)max_nnz * sizeof(ValGene));
            int thread_float_hint = 0;

            if (!acc || !bucket_cnt || !bucket_w || !active_int || !pos_flt || !neg_buf) {
                #pragma omp atomic write
                alloc_fail_global = 1;
            } else {
                #pragma omp for schedule(guided, 64)
                for (int j = 0; j < N; ++j) {
                    int na_seen;
                    #pragma omp atomic read
                    na_seen = has_na_global;
                    if (na_seen) continue;
                    if (aucell_sparse_run_cell(
                            j, col_p, row_i, val_x, G, S, T, K_lim,
                            active_bits, gs_ptr, gs_idx, set_sizes, inv_max_auc,
                            out, acc, bucket_cnt, bucket_w, bmask,
                            active_int, pos_flt, neg_buf, &thread_float_hint)) {
                        #pragma omp atomic write
                        has_na_global = 1;
                    }
                }
            }

            free(acc);
            free(bucket_cnt);
            free(bucket_w);
            free(active_int);
            free(pos_flt);
            free(neg_buf);
        }
    } else {
        double *acc = (double *)malloc((size_t)S * sizeof(double));
        int *bucket_cnt = (int *)calloc((size_t)(BUCKET_MAX + 1), sizeof(int));
        double *bucket_w = (double *)malloc((size_t)(BUCKET_MAX + 1) * sizeof(double));
        uint64_t bmask[BMASK_WORDS];
        memset(bmask, 0, sizeof(bmask));
        IntGene *active_int = (IntGene *)malloc((size_t)max_nnz * sizeof(IntGene));
        ValGene *pos_flt = (ValGene *)malloc((size_t)max_nnz * sizeof(ValGene));
        ValGene *neg_buf = (ValGene *)malloc((size_t)max_nnz * sizeof(ValGene));
        int thread_float_hint = 0;

        if (!acc || !bucket_cnt || !bucket_w || !active_int || !pos_flt || !neg_buf) {
            alloc_fail_global = 1;
        } else {
            for (int j = 0; j < N; ++j) {
                if (aucell_sparse_run_cell(
                        j, col_p, row_i, val_x, G, S, T, K_lim,
                        active_bits, gs_ptr, gs_idx, set_sizes, inv_max_auc,
                        out, acc, bucket_cnt, bucket_w, bmask,
                        active_int, pos_flt, neg_buf, &thread_float_hint)) {
                    has_na_global = 1;
                    break;
                }
            }
        }

        free(acc);
        free(bucket_cnt);
        free(bucket_w);
        free(active_int);
        free(pos_flt);
        free(neg_buf);
    }

    free(active_bits);
    UNPROTECT(1);
    if (alloc_fail_global) {
        error("aucell_sparse_run_c: memory allocation failed");
    }
    if (has_na_global) {
        return R_NilValue;
    }
    return out_sexp;
}

/* ============================================================================
 * 2. Dense matrix fused AUCell_run kernel (numeric or integer matrix)
 * ============================================================================ */
SEXP aucell_dense_run_c(
    SEXP mat_sexp,
    SEXP gs_ptr_sexp,
    SEXP gs_idx_sexp,
    SEXP set_sizes_sexp,
    SEXP inv_max_auc_sexp,
    SEXP T_sexp,
    SEXP n_threads_sexp
) {
    SEXP dim = getAttrib(mat_sexp, R_DimSymbol);
    if (Rf_xlength(dim) != 2) error("Expected a matrix");
    const int G = INTEGER(dim)[0];
    const int N = INTEGER(dim)[1];
    const int is_int = isInteger(mat_sexp);
    const double *mat_d = is_int ? NULL : REAL(mat_sexp);
    const int *mat_i = is_int ? INTEGER(mat_sexp) : NULL;

    const int *gs_ptr = INTEGER(gs_ptr_sexp);
    const int *gs_idx = INTEGER(gs_idx_sexp);
    const double *inv_max_auc = REAL(inv_max_auc_sexp);
    const int S = (int)XLENGTH(set_sizes_sexp);
    const int T = asInteger(T_sexp);
    const int K_lim = T - 1;
    int n_threads = asInteger(n_threads_sexp);
    if (n_threads < 1) n_threads = 1;

    SEXP out_sexp = PROTECT(allocMatrix(REALSXP, S, N));
    double *out = REAL(out_sexp);

    if (N == 0 || S == 0) {
        UNPROTECT(1);
        return out_sexp;
    }

    const int n_act_words = (G + 63) >> 6;
    uint64_t *active_bits = (uint64_t *)calloc((size_t)(n_act_words > 0 ? n_act_words : 1), sizeof(uint64_t));
    if (!active_bits) {
        UNPROTECT(1);
        error("aucell_dense_run_c: active_bits allocation failed");
    }
    for (int g = 0; g < G; ++g) {
        if (gs_ptr[g] < gs_ptr[g + 1]) {
            active_bits[g >> 6] |= (1ULL << (g & 63));
        }
    }

    int has_na_global = 0;
    int alloc_fail_global = 0;
    n_threads = aucell_safe_threads(n_threads);

    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            double *acc = (double *)malloc((size_t)S * sizeof(double));
            ValGene *col_buf = (ValGene *)malloc((size_t)(G > 0 ? G : 1) * sizeof(ValGene));
            if (!acc || !col_buf) {
                #pragma omp atomic write
                alloc_fail_global = 1;
            } else {
                #pragma omp for schedule(guided, 32)
                for (int j = 0; j < N; ++j) {
                    int na_seen;
                    #pragma omp atomic read
                    na_seen = has_na_global;
                    if (na_seen) continue;
                    int col_na = 0;
                    aucell_dense_run_cell(
                        j, is_int, mat_i, mat_d, G, S, T, K_lim,
                        active_bits, gs_ptr, gs_idx, inv_max_auc, out,
                        acc, col_buf, &col_na
                    );
                    if (col_na) {
                        #pragma omp atomic write
                        has_na_global = 1;
                    }
                }
            }
            free(acc);
            free(col_buf);
        }
    } else {
        double *acc = (double *)malloc((size_t)S * sizeof(double));
        ValGene *col_buf = (ValGene *)malloc((size_t)(G > 0 ? G : 1) * sizeof(ValGene));
        if (!acc || !col_buf) {
            alloc_fail_global = 1;
        } else {
            for (int j = 0; j < N; ++j) {
                int col_na = 0;
                aucell_dense_run_cell(
                    j, is_int, mat_i, mat_d, G, S, T, K_lim,
                    active_bits, gs_ptr, gs_idx, inv_max_auc, out,
                    acc, col_buf, &col_na
                );
                if (col_na) {
                    has_na_global = 1;
                    break;
                }
            }
        }
        free(acc);
        free(col_buf);
    }

    free(active_bits);
    UNPROTECT(1);
    if (alloc_fail_global) {
        error("aucell_dense_run_c: memory allocation failed");
    }
    if (has_na_global) {
        return R_NilValue;
    }
    return out_sexp;
}

/* ============================================================================
 * 3. Exact 0-error AUCell_calcAUC kernel on precomputed rankings matrix
 * ============================================================================ */
SEXP aucell_calc_auc_c(
    SEXP rankings_sexp,
    SEXP active_genes_sexp,
    SEXP gs_ptr_sexp,
    SEXP gs_idx_sexp,
    SEXP inv_max_auc_sexp,
    SEXP T_sexp,
    SEXP n_threads_sexp
) {
    SEXP dim = getAttrib(rankings_sexp, R_DimSymbol);
    if (Rf_xlength(dim) != 2) error("Expected a ranking matrix");
    const int G = INTEGER(dim)[0];
    const int N = INTEGER(dim)[1];
    const int is_int = isInteger(rankings_sexp);
    const double *rk_d = is_int ? NULL : REAL(rankings_sexp);
    const int *rk_i = is_int ? INTEGER(rankings_sexp) : NULL;

    const int *active_genes = INTEGER(active_genes_sexp);
    const int n_active = (int)XLENGTH(active_genes_sexp);
    const int *gs_ptr = INTEGER(gs_ptr_sexp);
    const int *gs_idx = INTEGER(gs_idx_sexp);
    const double *inv_max_auc = REAL(inv_max_auc_sexp);
    const int S = (int)XLENGTH(inv_max_auc_sexp);
    const double T_dbl = (double)asInteger(T_sexp);
    const int T_int = asInteger(T_sexp);
    int n_threads = asInteger(n_threads_sexp);
    if (n_threads < 1) n_threads = 1;

    SEXP out_sexp = PROTECT(allocMatrix(REALSXP, S, N));
    double *out = REAL(out_sexp);

    if (N == 0 || S == 0) {
        UNPROTECT(1);
        return out_sexp;
    }

    int alloc_fail_global = 0;
    n_threads = aucell_safe_threads(n_threads);

    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            double *acc = (double *)malloc((size_t)S * sizeof(double));
            if (!acc) {
                #pragma omp atomic write
                alloc_fail_global = 1;
            } else {
                #pragma omp for schedule(static)
                for (int j = 0; j < N; ++j) {
                    aucell_calc_auc_cell(
                        j, is_int, rk_i, rk_d, G, S, n_active, active_genes,
                        gs_ptr, gs_idx, inv_max_auc, T_int, T_dbl, out, acc
                    );
                }
            }
            free(acc);
        }
    } else {
        double *acc = (double *)malloc((size_t)S * sizeof(double));
        if (!acc) {
            alloc_fail_global = 1;
        } else {
            for (int j = 0; j < N; ++j) {
                aucell_calc_auc_cell(
                    j, is_int, rk_i, rk_d, G, S, n_active, active_genes,
                    gs_ptr, gs_idx, inv_max_auc, T_int, T_dbl, out, acc
                );
            }
        }
        free(acc);
    }

    UNPROTECT(1);
    if (alloc_fail_global) {
        error("aucell_calc_auc_c: memory allocation failed");
    }
    return out_sexp;
}

/* SplitMix64 streams are seeded on the R thread. Multiply-high with
 * rejection avoids modulo bias even when the bound is not a power of two. */
static inline uint64_t next_word(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static inline int below(uint64_t *state, uint32_t n) {
    uint64_t p = (next_word(state) >> 32) * n;
    if ((uint32_t)p < n) {
        uint32_t threshold = (uint32_t)(-n) % n;
        while ((uint32_t)p < threshold) p = (next_word(state) >> 32) * n;
    }
    return (int)(p >> 32);
}

/* Invert the hypergeometric PMF. Relative weights from the mode avoid
 * underflow at support endpoints and cancellation in log factorials.
 * Both tails decrease geometrically or faster. Sum to double precision. */
static int hyper_hits(int n, int k, int u, uint64_t *state) {
    int lo = u > n-k ? u-(n-k) : 0, hi = u < k ? u : k;
    if (lo == hi) return lo;
    int mode = (int)(((int64_t)k+1)*(u+1LL)/(n+2LL));
    double total = 1, target = 0;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) {
            target = (next_word(state) >> 11) * 0x1p-53 * total - 1;
            if (target < 0) return mode;
        }
        double left = 1, right = 1;
        int a = mode, b = mode;
        while (a > lo || b < hi) {
            if (a > lo) {
                left *= ((double)a * (n-k-u+a)) / ((k-a+1.0)*(u-a+1.0));
                --a;
                if (pass && (target -= left) < 0) return a;
            } else left = 0;
            if (b < hi) {
                right *= ((double)(k-b)*(u-b)) / ((b+1.0)*(n-k-u+b+1.0));
                ++b;
                if (pass && (target -= right) < 0) return b;
            } else right = 0;
            if (left + right < 1e-24) break;
            if (!pass) total += left + right;
        }
    }
    return mode; /* final rounding ulp */
}

static void swap_union(int *genes, int *index, int a, int b) {
    int x = genes[a], y = genes[b];
    genes[a] = y; genes[b] = x;
    index[x] = b; index[y] = a;
}

typedef struct {
    int G, N, S, T, nt;
    const int *p, *row, *xi, *ptr, *id;
    const double *x, *seed, *inv;
    double *out;
    int *mem;
    size_t stride;
    IntGene *pairs;
    ValGene *values;
} SampleJob;

/* Emit the prefix of each tie permutation. Once a gene is emitted,
 * only the still-unselected suffix of its run needs to be maintained. */
static void sample_sorted(ValGene *a, int n, int limit, uint64_t *state,
                          const int *ptr, const int *id, double *acc) {
    for (int i=0; i<n && i<limit;) {
        int end=i+1;
        while (end<n && a[end].val==a[i].val) ++end;
        for (int h=i; h<end && h<limit; ++h) {
            int k=h+below(state,end-h);
            int g=a[k].gene;
            a[k].gene=a[h].gene;
            scatter_gene_weight(g,limit-h,ptr,id,acc);
        }
        i=end;
    }
}

static int sample_partition(const SampleJob *job, int t) {
    int G = job->G, S = job->S, T = job->T;
    const int *p = job->p, *ptr = job->ptr, *id = job->id;
    int *genes = job->mem + job->stride*t, *index = genes+G, *undo = index+G;
    int *map = undo+G, *stamp = map+G, *chosen = stamp+G;
    int *count = chosen+G, *base = count+BUCKET_MAX+1;
    IntGene *active = job->pairs + (size_t)t*G;
    ValGene *v = job->values + (size_t)t*G;
    memset(stamp,0,(size_t)G*sizeof(int));
    memset(chosen,0,(size_t)G*sizeof(int));
    memset(count,0,(BUCKET_MAX+1)*sizeof(int));
    int U = 0;
    for (int g=0; g<G; ++g) {
        index[g] = -1;
        if (ptr[g] < ptr[g+1]) { index[g] = U; genes[U++] = g; }
    }
    int first = (int)((int64_t)job->N*t/job->nt);
    int last = (int)((int64_t)job->N*(t+1)/job->nt);
    for (int j=first; j<last; ++j) {
        uint64_t state = ((uint64_t)(job->seed[2*(size_t)j]*0x1p32)<<32)
                       | (uint64_t)(job->seed[2*(size_t)j+1]*0x1p32);
        double *acc = job->out + (size_t)j*S;
        memset(acc,0,(size_t)S*sizeof(double));
        size_t off = p ? (size_t)p[j] : (size_t)j*G;
        int len = p ? p[j+1]-p[j] : G;
        int pos=0, neg=0, na=0, high=0, fractional=0, overflow=0;
        for (int i=0; i<len; ++i) {
            double z = job->xi ? job->xi[off+i] : job->x[off+i];
            if (z == 0) continue;
            if (isnan(z) || (job->xi && z == NA_INTEGER)) return 1;
            if (z > BUCKET_MAX) {
                v[overflow++] = (ValGene){z,p ? job->row[off+i] : i};
                ++pos;
                continue;
            }
            if (z < 1 || z != (int)z) { fractional=1; break; }
            int b=(int)z, g=p ? job->row[off+i] : i;
            ++pos;
            ++count[b];
            if (b>high) high=b;
            if (index[g]>=0) active[na++] = (IntGene){b,g};
        }
        if (!fractional) {
            /* Outliers rank strictly before all buckets. Only sort those
             * values, even in high-depth columns with thousands of counts. */
            if (overflow) {
                vg_sort_desc(v,overflow);
                sample_sorted(v,overflow,T-1,&state,ptr,id,acc);
            }
            int r=overflow;
            for (int b=high; b>0; --b) {
                base[b]=r;
                r+=count[b];
            }
            for (int i=0; i<na; ++i) {
                int b=active[i].iv, a=base[b];
                if (a>=T-1) continue;
                int h=a+below(&state,count[b]);
                int r0=stamp[h]==j+1 ? map[h] : h;
                int tail=a+(--count[b]);
                map[h]=stamp[tail]==j+1 ? map[tail] : tail;
                stamp[h]=j+1;
                if (r0<T-1) scatter_gene_weight(active[i].gene,T-1-r0,ptr,id,acc);
            }
        } else {
            pos=0;
            for (int i=0; i<len; ++i) {
                double z=job->xi ? job->xi[off+i] : job->x[off+i];
                if (isnan(z) || (job->xi && z == NA_INTEGER)) return 1;
                if (z==0) continue;
                int g=p ? job->row[off+i] : i;
                v[z>0 ? pos++ : G-1-neg++] = (ValGene){z,g};
            }
            for (int part=0; part<2; ++part) {
                int start=part ? G-neg : 0, n=part ? neg : pos;
                int limit=T-1-start;
                if (limit<=0 || !n) continue;
                ValGene *a=v+start;
                if (n>limit) {
                    int gt,eq;
                    double cut;
                    vg_partial_top_k_desc(a,n,limit,&gt,&eq,&cut);
                    n=eq;
                } else vg_sort_desc(a,n);
                sample_sorted(a,n,limit,&state,ptr,id,acc);
            }
        }
        memset(count,0,((size_t)high+1)*sizeof(int));
        int zeros=G-pos-neg, slots=T-1-pos;
        if (slots>0 && zeros>0) {
            if (slots>zeros) slots=zeros;
            /* Remove detected genes by swapping to the tail. Undo all
             * swaps so the next column is independent of partitioning. */
            int u=U;
            for (int i=0; i<len; ++i) {
                int g=p ? job->row[off+i] : i;
                if (index[g]<0 || (job->xi ? job->xi[off+i] : job->x[off+i])==0) continue;
                int h=index[g];
                undo[--u]=h;
                swap_union(genes,index,h,u);
            }
            int hits=hyper_hits(zeros,slots,u,&state);
            /* Floyd selects an unordered slot subset. Pair its emission
             * order with an independent ordered Fisher-Yates gene sample. */
            for (int b=slots-hits; b<slots; ++b) {
                int r=below(&state,b+1);
                if (chosen[r]==j+1) r=b;
                chosen[r]=j+1;
                int h=below(&state,u);
                undo[--u]=h;
                swap_union(genes,index,h,u);
                scatter_gene_weight(genes[u],T-1-pos-r,ptr,id,acc);
            }
            for (; u<U; ++u) swap_union(genes,index,undo[u],u);
        }
        for (int s=0; s<S; ++s) acc[s]*=job->inv[s];
    }
    return 0;
}

/* One permutation per cell, shared by every set. Integer counts use
 * partial Fisher-Yates on rank intervals for queried genes only. */
SEXP aucell_sample_c(SEXP ps, SEXP rows, SEXP xs, SEXP dims, SEXP ptrs,
                     SEXP ids, SEXP norms, SEXP cutoff, SEXP workers, SEXP seeds) {
    if (Rf_xlength(dims) != 2) error("Expected two dimensions");
    int G = INTEGER(dims)[0], N = INTEGER(dims)[1], S = LENGTH(norms);
    if (G < 0 || N < 0 || XLENGTH(seeds) != 2*(R_xlen_t)N ||
        XLENGTH(ptrs) != (R_xlen_t)G+1 ||
        (isNull(ps) ? XLENGTH(xs) != (R_xlen_t)G*N :
         XLENGTH(ps) != (R_xlen_t)N+1 || XLENGTH(rows) != XLENGTH(xs)))
        error("Inconsistent sampler input dimensions");
    int T = asInteger(cutoff), nt = aucell_safe_threads(asInteger(workers));
    const int *p = isNull(ps) ? NULL : INTEGER(ps);
    const int *row = p ? INTEGER(rows) : NULL;
    const int *xi = isInteger(xs) ? INTEGER(xs) : NULL;
    const double *x = xi ? NULL : REAL(xs), *seed = REAL(seeds), *inv = REAL(norms);
    const int *ptr = INTEGER(ptrs), *id = INTEGER(ids);
    SEXP ans = PROTECT(allocMatrix(REALSXP,S,N));
    double *out = REAL(ans);
    if (nt > N) nt = N;
    if (nt < 1) nt = 1;
    /* Allocate before entering OpenMP. No R API calls in workers. */
    size_t stride = (size_t)G * 6 + 2*(BUCKET_MAX+1);
    int *mem = (int *)R_alloc(stride*nt,sizeof(int));
    IntGene *pairs = (IntGene *)R_alloc((size_t)G*nt,sizeof(IntGene));
    ValGene *values = (ValGene *)R_alloc((size_t)G*nt,sizeof(ValGene));
    int missing = 0;
    SampleJob job = {G,N,S,T,nt,p,row,xi,ptr,id,x,seed,inv,out,mem,stride,pairs,values};
    if (nt==1) missing=sample_partition(&job,0);
    else {
        #pragma omp parallel for num_threads(nt) reduction(|:missing)
        for (int t=0; t<nt; ++t) missing |= sample_partition(&job,t);
    }
    UNPROTECT(1);
    return missing ? R_NilValue : ans;
}

SEXP aucell_openmp_enabled_c(void) {
#ifdef _OPENMP
    return ScalarLogical(1);
#else
    return ScalarLogical(0);
#endif
}
