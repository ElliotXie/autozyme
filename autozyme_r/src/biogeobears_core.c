/*
 * biogeobears_fast.c — Portable C99 + OpenMP native engine for BioGeoBEARS
 *
 * Implements:
 *   1. Fox-Glynn Sparse Uniformization with uniform 1e-56 Poisson weight
 *      truncation and 4-wide SIMD-interleaved CSR SpMV (bgb_expmv_unif4) for
 *      branch-length-sorted wavefront batches, plus cherry (t, tip_state) dedup.
 *   2. Seamless BLAS/LAPACK Dense Pade(6,6) scaling-and-squaring fallback
 *      (exact match to EXPOKIT DGPADM) with precomputed Q^2..Q^6 for large
 *      mu*t > 100 or non-CTMC/dense custom Q matrices.
 *   3. Level-by-level topological wavefront OpenMP parallel downpass with
 *      R-exact 80-bit long double sums (summary.c::rsum parity) and compact
 *      float32 cladogenesis COO weights matching cladoRcpp.
 *   4. Top-down depth-wavefront OpenMP parallel uppass for marginal ancestral
 *      state probabilities.
 *   5. Fast C99 Qmat builder & 4-basis COO assembler matching cladoRcpp bit-exact.
 *
 * Portability & audit safety:
 *   - Pure C99 + optional OpenMP (#ifdef _OPENMP) + R BLAS/LAPACK (FCONE).
 *   - 64-bit size_t indexing, checked malloc/calloc, <= 8 MB OpenMP scratch cap.
 */

#define USE_FC_LEN_T
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>
#include <R_ext/Lapack.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef FCONE
#define FCONE
#endif

#define BGB_UNIF_LAMBDA_MAX 100.0
#define BGB_MAX_OMP_SCRATCH_BYTES ((size_t)(8UL * 1024UL * 1024UL))
#define BGB_PBUF_CAP 320

typedef struct {
    int S;
    int is_ctmc;
    int use_sparse_unif;
    int bounded_powers;
    double mu;
    double inf_norm;
    /* CSR of M = I + Q/mu (for downpass: exp(t*Q)*v) */
    size_t nnz;
    int *row_ptr;
    int *col_idx;
    double *val;
    /* CSR of M^T = I + Q^T/mu (for uppass: exp(t*Q^T)*v) */
    int *t_row_ptr;
    int *t_col_idx;
    double *t_val;
    /* Column-major dense Q (R-owned, read-only) */
    const double *Q_col;
    /* Lazily precomputed Q^2..Q^6 (column-major) for Pade(6,6) fallback */
    int has_powers;
    double *Q2;
    double *Q3;
    double *Q4;
    double *Q5;
    double *Q6;
} bgb_q_ctx_t;

static void bgb_q_ctx_free(bgb_q_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->row_ptr);
    free(ctx->col_idx);
    free(ctx->val);
    free(ctx->t_row_ptr);
    free(ctx->t_col_idx);
    free(ctx->t_val);
    free(ctx->Q2);
    free(ctx->Q3);
    free(ctx->Q4);
    free(ctx->Q5);
    free(ctx->Q6);
    memset(ctx, 0, sizeof(*ctx));
}

static int bgb_q_ctx_init(bgb_q_ctx_t *ctx, const double *Q_col, int S, int need_transpose) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->S = S;
    ctx->Q_col = Q_col;
    if (S <= 0) return -1;

    double max_exit = 0.0;
    double max_row_abs = 0.0;
    int is_ctmc = 1;
    size_t nnz = 0;
    size_t s_sz = (size_t)S;

    for (int i = 0; i < S; i++) {
        double rsum = 0.0;
        double rabs = 0.0;
        double diag_v = Q_col[(size_t)i * s_sz + (size_t)i];
        if (!R_FINITE(diag_v) || diag_v > 1e-12) is_ctmc = 0;
        if (-diag_v > max_exit) max_exit = -diag_v;
        for (int j = 0; j < S; j++) {
            double qij = Q_col[(size_t)j * s_sz + (size_t)i];
            if (!R_FINITE(qij)) { is_ctmc = 0; continue; }
            rsum += qij;
            rabs += fabs(qij);
            if (i != j && qij < -1e-12) is_ctmc = 0;
            if (i == j || qij != 0.0) nnz++;
        }
        if (fabs(rsum) > 1e-5 * (1.0 + fabs(diag_v))) is_ctmc = 0;
        if (rabs > max_row_abs) max_row_abs = rabs;
    }

    ctx->is_ctmc = is_ctmc;
    ctx->mu = (max_exit > 0.0) ? max_exit : 0.0;
    ctx->inf_norm = max_row_abs;

    int sparse_ok = is_ctmc && (ctx->mu > 0.0) && (nnz <= (s_sz * s_sz) / 2 + s_sz);
    ctx->use_sparse_unif = sparse_ok;

    if (sparse_ok) {
        ctx->row_ptr = (int *)malloc((s_sz + 1) * sizeof(int));
        ctx->col_idx = (int *)malloc((nnz > 0 ? nnz : 1) * sizeof(int));
        ctx->val     = (double *)malloc((nnz > 0 ? nnz : 1) * sizeof(double));
        if (!ctx->row_ptr || !ctx->col_idx || !ctx->val) {
            bgb_q_ctx_free(ctx);
            return -2;
        }

        size_t pos = 0;
        for (int i = 0; i < S; i++) {
            ctx->row_ptr[i] = (int)pos;
            for (int j = 0; j < S; j++) {
                double qij = Q_col[(size_t)j * s_sz + (size_t)i];
                if (i == j) {
                    double mij = (qij == -ctx->mu) ? 0.0 : (1.0 + qij / ctx->mu);
                    if (mij < 0.0 && mij > -1e-14) mij = 0.0;
                    if (mij != 0.0) {
                        ctx->col_idx[pos] = j;
                        ctx->val[pos] = mij;
                        pos++;
                    }
                } else if (qij != 0.0) {
                    ctx->col_idx[pos] = j;
                    ctx->val[pos] = qij / ctx->mu;
                    pos++;
                }
            }
        }
        ctx->row_ptr[S] = (int)pos;
        ctx->nnz = pos;
        /* Bound growth over the entire buffer, including rounding slack. */
        ctx->bounded_powers = 1;
        for (int i = 0; i < S; i++) {
            double norm = 0.0;
            for (int p = ctx->row_ptr[i]; p < ctx->row_ptr[i+1]; p++)
                norm += fabs(ctx->val[p]);
            if (!(norm <= 1.0001)) ctx->bounded_powers = 0;
        }

        if (need_transpose) {
            ctx->t_row_ptr = (int *)calloc(s_sz + 1, sizeof(int));
            ctx->t_col_idx = (int *)malloc((pos > 0 ? pos : 1) * sizeof(int));
            ctx->t_val     = (double *)malloc((pos > 0 ? pos : 1) * sizeof(double));
            if (!ctx->t_row_ptr || !ctx->t_col_idx || !ctx->t_val) {
                bgb_q_ctx_free(ctx);
                return -2;
            }
            for (size_t k = 0; k < pos; k++) ctx->t_row_ptr[ctx->col_idx[k] + 1]++;
            for (int i = 0; i < S; i++) ctx->t_row_ptr[i + 1] += ctx->t_row_ptr[i];
            int *cursor = (int *)malloc(s_sz * sizeof(int));
            if (!cursor) { bgb_q_ctx_free(ctx); return -2; }
            memcpy(cursor, ctx->t_row_ptr, s_sz * sizeof(int));
            for (int i = 0; i < S; i++) {
                for (int p = ctx->row_ptr[i]; p < ctx->row_ptr[i + 1]; p++) {
                    int j = ctx->col_idx[p];
                    int dst = cursor[j]++;
                    ctx->t_col_idx[dst] = i;
                    ctx->t_val[dst] = ctx->val[p];
                }
            }
            free(cursor);
        }
    }

    return 0;
}

static int bgb_q_ctx_ensure_powers(bgb_q_ctx_t *ctx) {
    if (ctx->has_powers) return 0;
    int S = ctx->S;
    size_t mm = (size_t)S * (size_t)S;
    ctx->Q2 = (double *)malloc(mm * sizeof(double));
    ctx->Q3 = (double *)malloc(mm * sizeof(double));
    ctx->Q4 = (double *)malloc(mm * sizeof(double));
    ctx->Q5 = (double *)malloc(mm * sizeof(double));
    ctx->Q6 = (double *)malloc(mm * sizeof(double));
    if (!ctx->Q2 || !ctx->Q3 || !ctx->Q4 || !ctx->Q5 || !ctx->Q6) return -2;
    const char trn = 'N';
    double one = 1.0, zero = 0.0;
    F77_CALL(dgemm)(&trn, &trn, &S, &S, &S, &one, ctx->Q_col, &S, ctx->Q_col, &S, &zero, ctx->Q2, &S FCONE FCONE);
    F77_CALL(dgemm)(&trn, &trn, &S, &S, &S, &one, ctx->Q2,    &S, ctx->Q_col, &S, &zero, ctx->Q3, &S FCONE FCONE);
    F77_CALL(dgemm)(&trn, &trn, &S, &S, &S, &one, ctx->Q2,    &S, ctx->Q2,    &S, &zero, ctx->Q4, &S FCONE FCONE);
    F77_CALL(dgemm)(&trn, &trn, &S, &S, &S, &one, ctx->Q4,    &S, ctx->Q_col, &S, &zero, ctx->Q5, &S FCONE FCONE);
    F77_CALL(dgemm)(&trn, &trn, &S, &S, &S, &one, ctx->Q4,    &S, ctx->Q2,    &S, &zero, ctx->Q6, &S FCONE FCONE);
    ctx->has_powers = 1;
    return 0;
}

/*
 * Build exact normalized Poisson weights in extended precision with dynamic
 * truncation shared by optimization and reporting. Even a tiny term can
 * be the first nonzero contribution to a widespread tip's likelihood.
 */
static inline void bgb_poisson_weights(double lam, double *pbuf, int *out_L, int *out_R) {
    const long double tol = 1e-56L;
    if (lam <= 0.0) {
        pbuf[0] = 1.0;
        *out_L = 0;
        *out_R = 0;
        return;
    }
    int mode = (int)floor(lam);
    long double lam_ld = (long double)lam;
    long double left_w[BGB_PBUF_CAP];
    long double right_w[BGB_PBUF_CAP];

    /* Sweep left from mode until weight < tol */
    int n_left = 0;
    long double cur = 1.0L;
    for (int k = mode; k > 0 && n_left < (BGB_PBUF_CAP / 2 - 1); k--) {
        cur *= ((long double)k / lam_ld);
        if (cur < tol) break;
        left_w[n_left++] = cur;
    }
    /* Sweep right from mode until weight < tol */
    int n_right = 0;
    cur = 1.0L;
    for (int k = mode; n_right < BGB_PBUF_CAP - n_left - 1; k++) {
        cur *= (lam_ld / (long double)(k + 1));
        if (cur < tol) break;
        right_w[n_right++] = cur;
    }

    int L = mode - n_left;
    int R = mode + n_right;
    long double wsum = 1.0L;
    for (int i = 0; i < n_left; i++)  wsum += left_w[i];
    for (int i = 0; i < n_right; i++) wsum += right_w[i];
    long double inv_wsum = 1.0L / wsum;

    for (int i = 0; i < n_left; i++) {
        pbuf[n_left - 1 - i] = (double)(left_w[i] * inv_wsum);
    }
    pbuf[n_left] = (double)inv_wsum;
    for (int i = 0; i < n_right; i++) {
        pbuf[n_left + 1 + i] = (double)(right_w[i] * inv_wsum);
    }
    *out_L = L;
    *out_R = R;
}

/* On the decreasing tail, skip only additions too small to change any
 * double accumulator. For M with infinity norm <= 1.0001, the remaining
 * <= 320 powers grow by < 2x. A zero requires the full tail unless it
 * stays zero in an absorbing row. Never use this bound for M transpose. */
static inline int bgb_tail_end(const bgb_q_ctx_t *ctx, const double *cur,
                               const double *out, int stride, const double *w,
                               int L, int k, int R) {
    double lo = INFINITY, hi = 0;
    for (int i = 0; i < ctx->S; i++) {
        double x = fabs(cur[(size_t)i * stride]);
        double y = fabs(out[(size_t)i * stride]);
        if (!isfinite(x) || !isfinite(y)) return R;
        if (x > hi) hi = x;
        if (y == 0 && x == 0 && ctx->row_ptr[i+1] == ctx->row_ptr[i]+1 &&
            ctx->col_idx[ctx->row_ptr[i]] == i) continue;
        if (y < lo) lo = y;
    }
    if (!(lo > 0 && hi > 0)) return R;
    double limit = (lo * 0x1p-58) / hi;
    while (R > k && w[R-L] < limit) --R;
    return R;
}

/*
 * Single-vector exact Fox-Glynn Sparse Uniformization:
 *   out = exp(t * Q) * v  (transpose==0)
 *   out = exp(t * Q^T) * v (transpose==1)
 */
static void bgb_expmv_unif(const bgb_q_ctx_t *ctx, double t, const double *v,
                           double *out, int transpose,
                           double *cur, double *nxt, double *pbuf) {
    int S = ctx->S;
    if (t == 0.0 || ctx->mu == 0.0) {
        memcpy(out, v, (size_t)S * sizeof(double));
        return;
    }
    int L = 0, R = 0;
    bgb_poisson_weights(ctx->mu * t, pbuf, &L, &R);
    int check = !transpose && ctx->bounded_powers;

    const int *rp = transpose ? ctx->t_row_ptr : ctx->row_ptr;
    const int *ci = transpose ? ctx->t_col_idx : ctx->col_idx;
    const double *mv = transpose ? ctx->t_val : ctx->val;

    memcpy(cur, v, (size_t)S * sizeof(double));
    memset(out, 0, (size_t)S * sizeof(double));

    for (int k = 0; k <= R; k++) {
        if (k >= L) {
            double pk = pbuf[k - L];
            for (int i = 0; i < S; i++) {
                out[i] += pk * cur[i];
            }
            if (check && pk < 1e-15 && k > ctx->mu * t) {
                R = bgb_tail_end(ctx, cur, out, 1, pbuf, L, k, R);
                check = 0;
            }
        }
        if (k < R) {
            for (int i = 0; i < S; i++) {
                double acc = 0.0;
                int p0 = rp[i];
                int p1 = rp[i + 1];
                for (int p = p0; p < p1; p++) {
                    acc += mv[p] * cur[ci[p]];
                }
                nxt[i] = acc;
            }
            double *tmp = cur; cur = nxt; nxt = tmp;
        }
    }
}

/*
 * 4-Wide SIMD-Interleaved Fox-Glynn Sparse Uniformization (downpass, transpose==0):
 * Computes out[b] = exp(t[b] * Q) * v[b] for b = 0..3 simultaneously with
 * 4-wide interleaved state vectors (4x lower CSR index/value traffic + SIMD FMA/SSE2).
 * Scratch required: cur4[4*S], nxt4[4*S], out4[4*S], pbuf4[4*BGB_PBUF_CAP].
 */
static void bgb_expmv_unif4(const bgb_q_ctx_t *ctx, const double t[4],
                            const double *v0, const double *v1, const double *v2, const double *v3,
                            double *o0, double *o1, double *o2, double *o3,
                            double *cur4, double *nxt4, double *out4, double *pbuf4) {
    const int S = ctx->S;
    int L[4], R[4];
    int Rmax = 0;
    for (int b = 0; b < 4; b++) {
        bgb_poisson_weights(ctx->mu * t[b], pbuf4 + (size_t)b * BGB_PBUF_CAP, &L[b], &R[b]);
        if (R[b] > Rmax) Rmax = R[b];
    }

    const int *rp = ctx->row_ptr;
    const int *ci = ctx->col_idx;
    const double *mv = ctx->val;

    for (int i = 0; i < S; i++) {
        size_t off = (size_t)i * 4;
        cur4[off + 0] = v0[i];
        cur4[off + 1] = v1[i];
        cur4[off + 2] = v2[i];
        cur4[off + 3] = v3[i];
        out4[off + 0] = 0.0;
        out4[off + 1] = 0.0;
        out4[off + 2] = 0.0;
        out4[off + 3] = 0.0;
    }

    int check = ctx->bounded_powers;
    double maxlam = ctx->mu * fmax(fmax(t[0],t[1]),fmax(t[2],t[3]));
    for (int k = 0; k <= Rmax; k++) {
        double pk0 = (k >= L[0] && k <= R[0]) ? pbuf4[0 * BGB_PBUF_CAP + (k - L[0])] : 0.0;
        double pk1 = (k >= L[1] && k <= R[1]) ? pbuf4[1 * BGB_PBUF_CAP + (k - L[1])] : 0.0;
        double pk2 = (k >= L[2] && k <= R[2]) ? pbuf4[2 * BGB_PBUF_CAP + (k - L[2])] : 0.0;
        double pk3 = (k >= L[3] && k <= R[3]) ? pbuf4[3 * BGB_PBUF_CAP + (k - L[3])] : 0.0;
        if (pk0 != 0.0 || pk1 != 0.0 || pk2 != 0.0 || pk3 != 0.0) {
            for (int i = 0; i < S; i++) {
                size_t off = (size_t)i * 4;
                out4[off + 0] += pk0 * cur4[off + 0];
                out4[off + 1] += pk1 * cur4[off + 1];
                out4[off + 2] += pk2 * cur4[off + 2];
                out4[off + 3] += pk3 * cur4[off + 3];
            }
        }
        if (check && k > maxlam && pk0+pk1+pk2+pk3 < 1e-15) {
            Rmax = k;
            for (int b = 0; b < 4; b++) {
                if (R[b] > k)
                    R[b] = bgb_tail_end(ctx, cur4+b, out4+b, 4,
                                        pbuf4 + b*BGB_PBUF_CAP, L[b], k, R[b]);
                if (R[b] > Rmax) Rmax = R[b];
            }
            check = 0;
        }
        if (k < Rmax) {
            for (int i = 0; i < S; i++) {
                double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                int p0 = rp[i];
                int p1 = rp[i + 1];
                for (int p = p0; p < p1; p++) {
                    double mval = mv[p];
                    const double *cv = cur4 + (size_t)ci[p] * 4;
                    a0 += mval * cv[0];
                    a1 += mval * cv[1];
                    a2 += mval * cv[2];
                    a3 += mval * cv[3];
                }
                size_t off = (size_t)i * 4;
                nxt4[off + 0] = a0;
                nxt4[off + 1] = a1;
                nxt4[off + 2] = a2;
                nxt4[off + 3] = a3;
            }
            double *tmp = cur4; cur4 = nxt4; nxt4 = tmp;
        }
    }

    for (int i = 0; i < S; i++) {
        size_t off = (size_t)i * 4;
        o0[i] = out4[off + 0];
        o1[i] = out4[off + 1];
        o2[i] = out4[off + 2];
        o3[i] = out4[off + 3];
    }
}

/*
 * Exact Dense Pade(6,6) scaling-and-squaring matching EXPOKIT DGPADM.
 */
static void bgb_dgpadm_apply(const bgb_q_ctx_t *ctx, double t, const double *v,
                             double *out, int transpose,
                             double *work_mat, int *ipiv) {
    int S = ctx->S;
    size_t mm = (size_t)S * (size_t)S;
    if (t == 0.0 || ctx->inf_norm == 0.0) {
        memcpy(out, v, (size_t)S * sizeof(double));
        return;
    }

    double hnorm = fabs(t * ctx->inf_norm);
    int ns = 0;
    if (hnorm > 0.0) {
        int cand = (int)floor(log(hnorm) / log(2.0)) + 2;
        if (cand > 0) ns = cand;
    }
    double scale = ldexp(t, -ns);
    double s1 = scale;
    double s2 = s1 * s1;
    double s3 = s2 * s1;
    double s4 = s2 * s2;
    double s5 = s4 * s1;
    double s6 = s4 * s2;

    const double c1 = 0.5 * s1;
    const double c2 = (5.0 / 44.0) * s2;
    const double c3 = (1.0 / 66.0) * s3;
    const double c4 = (1.0 / 792.0) * s4;
    const double c5 = (1.0 / 15840.0) * s5;
    const double c6 = (1.0 / 665280.0) * s6;

    double *U = work_mat;
    double *V = work_mat + mm;
    double *W = work_mat + 2 * mm;

    const double *Q1 = ctx->Q_col;
    const double *Q2 = ctx->Q2;
    const double *Q3 = ctx->Q3;
    const double *Q4 = ctx->Q4;
    const double *Q5 = ctx->Q5;
    const double *Q6 = ctx->Q6;

    for (size_t idx = 0; idx < mm; idx++) {
        double uval = c1 * Q1[idx] + c3 * Q3[idx] + c5 * Q5[idx];
        double vval = c2 * Q2[idx] + c4 * Q4[idx] + c6 * Q6[idx];
        U[idx] = 2.0 * uval;
        V[idx] = vval - uval;
    }
    for (int i = 0; i < S; i++) V[(size_t)i * (size_t)S + (size_t)i] += 1.0;

    int info = 0;
    F77_CALL(dgesv)(&S, &S, V, &S, ipiv, U, &S, &info);
    if (info != 0) {
        for (int i = 0; i < S; i++) out[i] = R_NaN;
        return;
    }
    for (int i = 0; i < S; i++) U[(size_t)i * (size_t)S + (size_t)i] += 1.0;

    const char trn = 'N';
    double one = 1.0, zero = 0.0;
    double *P_cur = U;
    double *P_nxt = W;
    for (int k = 0; k < ns; k++) {
        F77_CALL(dgemm)(&trn, &trn, &S, &S, &S, &one, P_cur, &S, P_cur, &S, &zero, P_nxt, &S FCONE FCONE);
        double *tmp = P_cur; P_cur = P_nxt; P_nxt = tmp;
    }

    const char tr_mv = transpose ? 'T' : 'N';
    int inc1 = 1;
    F77_CALL(dgemv)(&tr_mv, &S, &S, &one, P_cur, &S, v, &inc1, &zero, out, &inc1 FCONE);
}

static inline void bgb_apply_branch_expm(const bgb_q_ctx_t *ctx, double t,
                                         const double *v, double *out, int transpose,
                                         double *cur, double *nxt, double *pbuf,
                                         double *dense_work, int *ipiv) {
    if (ctx->use_sparse_unif && t >= 0.0 && (ctx->mu * t) <= BGB_UNIF_LAMBDA_MAX) {
        bgb_expmv_unif(ctx, t, v, out, transpose, cur, nxt, pbuf);
    } else {
        bgb_dgpadm_apply(ctx, t, v, out, transpose, dense_work, ipiv);
    }
}

typedef struct {
    int node;
    double bl;
    int tip_state; /* >=0 if 1-hot tip, -1 otherwise */
} bgb_branch_item_t;

static int cmp_branch_item(const void *a, const void *b) {
    const bgb_branch_item_t *x = (const bgb_branch_item_t *)a;
    const bgb_branch_item_t *y = (const bgb_branch_item_t *)b;
    if (x->bl < y->bl) return -1;
    if (x->bl > y->bl) return 1;
    if (x->tip_state < y->tip_state) return -1;
    if (x->tip_state > y->tip_state) return 1;
    return (x->node < y->node) ? -1 : ((x->node > y->node) ? 1 : 0);
}

/*
 * Fast C99 fused downpass + optional uppass for BioGeoBEARS::calc_loglike_sp().
 */
SEXP az_biogeobears_calc_loglike_sp_c(
    SEXP R_Qmat, SEXP R_tip_condlikes, SEXP R_edge, SEXP R_edge_length,
    SEXP R_min_branchlength, SEXP R_include_null, SEXP R_has_clado,
    SEXP R_coo_anc, SEXP R_coo_left, SEXP R_coo_right, SEXP R_coo_wt, SEXP R_rsp_rowsums,
    SEXP R_probs_root, SEXP R_root_edge_length,
    SEXP R_fixnode, SEXP R_fixlikes, SEXP R_states_allowed,
    SEXP R_calc_ancprobs, SEXP R_return_mode, SEXP R_n_threads,
    SEXP R_use_float_clado, SEXP R_stratified
) {
    const int S = Rf_nrows(R_Qmat);
    const int N_tips = Rf_nrows(R_tip_condlikes);
    const int N_edges = Rf_nrows(R_edge);
    const int N_int = N_edges / 2;
    /* CSR offsets and BLAS dimensions are int. Bound dense scratch,
       tree vectors and node-by-state arrays before computing products. */
    if (S < 1 || S > INT_MAX / S || N_tips < 2 || N_edges > INT_MAX / 2 ||
        N_tips > INT_MAX - N_int - 2 || sizeof(size_t) < 8 ||
        (size_t)S > SIZE_MAX / (size_t)S / (4 * sizeof(double)) ||
        (size_t)(N_tips + N_int) > SIZE_MAX / (size_t)S / sizeof(double))
        Rf_error("Unsupported likelihood dimensions");
    const int N_nodes = N_tips + N_int;

    if (Rf_ncols(R_Qmat) != S || Rf_ncols(R_tip_condlikes) != S || N_edges != 2 * N_int) {
        Rf_error("az_biogeobears_calc_loglike_sp_c: dimension mismatch (S=%d, N_tips=%d, N_edges=%d)", S, N_tips, N_edges);
    }

    const double *Q_col = REAL(R_Qmat);
    const double *tip_col = REAL(R_tip_condlikes);
    if (N_int < 1 || N_tips != N_int + 1 || Rf_ncols(R_edge) != 2 ||
        XLENGTH(R_edge_length) != N_edges)
        Rf_error("Invalid binary tree dimensions");
    const int *edge_col = INTEGER(R_edge);
    for (int e = 0; e < N_edges; ++e) {
        int parent = edge_col[e], child = edge_col[N_edges + e];
        if (parent <= N_tips || parent > N_nodes || child < 1 || child > N_nodes ||
            parent != edge_col[e ^ 1])
            Rf_error("Invalid pruningwise edge pair");
    }
    const double *el = REAL(R_edge_length);
    const double min_bl = Rf_asReal(R_min_branchlength);
    const int include_null = Rf_asInteger(R_include_null) ? 1 : 0;
    const int has_clado = Rf_asInteger(R_has_clado) ? 1 : 0;
    const int calc_ancprobs = Rf_asInteger(R_calc_ancprobs) ? 1 : 0;
    const int return_mode = Rf_asInteger(R_return_mode);
    int n_threads = Rf_asInteger(R_n_threads);
    if (n_threads < 1) n_threads = 1;
    const int use_float_clado = Rf_asInteger(R_use_float_clado) ? 1 : 0;
    const int stratified = Rf_asInteger(R_stratified) ? 1 : 0;
    const double root_edge_len = Rf_asReal(R_root_edge_length);
    const int has_rootedge = (R_FINITE(root_edge_len) && root_edge_len > 0.0) ? 1 : 0;

    const int *coo_anc = has_clado ? INTEGER(R_coo_anc) : NULL;
    const int *coo_left = has_clado ? INTEGER(R_coo_left) : NULL;
    const int *coo_right = has_clado ? INTEGER(R_coo_right) : NULL;
    const double *coo_wt = has_clado ? REAL(R_coo_wt) : NULL;
    const double *rsp_rowsums = has_clado ? REAL(R_rsp_rowsums) : NULL;
    const int nnz_coo = has_clado ? Rf_length(R_coo_anc) : 0;
    const int n_clado = has_clado ? Rf_length(R_rsp_rowsums) : 0;
    const int state_off = include_null ? 1 : 0;
    if (has_clado) {
        if (n_clado != S - state_off || Rf_length(R_coo_left) != nnz_coo ||
            Rf_length(R_coo_right) != nnz_coo || Rf_length(R_coo_wt) != nnz_coo)
            Rf_error("Invalid cladogenesis dimensions");
        for (int k = 0; k < nnz_coo; ++k)
            if ((unsigned)coo_anc[k] >= (unsigned)n_clado ||
                (unsigned)coo_left[k] >= (unsigned)n_clado ||
                (unsigned)coo_right[k] >= (unsigned)n_clado)
                Rf_error("Invalid cladogenesis state index");
    }

    const double *probs_root = Rf_isNull(R_probs_root) ? NULL : REAL(R_probs_root);
    const int n_fix = Rf_isNull(R_fixnode) ? 0 : Rf_length(R_fixnode);
    const int *fixnode = (n_fix > 0) ? INTEGER(R_fixnode) : NULL;
    const double *fixlikes_col = (n_fix > 0) ? REAL(R_fixlikes) : NULL;
    const int *states_allowed = Rf_isNull(R_states_allowed) ? NULL : LOGICAL(R_states_allowed);

    if ((probs_root && XLENGTH(R_probs_root) != S) ||
        (states_allowed && XLENGTH(R_states_allowed) != S) ||
        (n_fix && XLENGTH(R_fixlikes) != (R_xlen_t)n_fix * S))
        Rf_error("Invalid likelihood constraints");
    bgb_q_ctx_t qctx;
    int qrc = bgb_q_ctx_init(&qctx, Q_col, S, calc_ancprobs);
    if (qrc != 0) Rf_error("az_biogeobears_calc_loglike_sp_c: Q init failed (rc=%d)", qrc);

    int need_dense = (!qctx.use_sparse_unif);
    if (!need_dense) {
        for (int e = 0; e < N_edges; e++) {
            if (el[e] < 0.0 || (qctx.mu * el[e]) > BGB_UNIF_LAMBDA_MAX) { need_dense = 1; break; }
        }
        if (!need_dense && has_rootedge && (qctx.mu * root_edge_len) > BGB_UNIF_LAMBDA_MAX) need_dense = 1;
    }
    if (need_dense) {
        if (bgb_q_ctx_ensure_powers(&qctx) != 0) {
            bgb_q_ctx_free(&qctx);
            Rf_error("az_biogeobears_calc_loglike_sp_c: OOM computing Q powers");
        }
    }

    size_t n_sz = (size_t)N_nodes;
    size_t s_sz = (size_t)S;
    int *parent_of   = (int *)malloc(n_sz * sizeof(int));
    int *edge_of     = (int *)malloc(n_sz * sizeof(int));
    int *left_child  = (int *)malloc(n_sz * sizeof(int));
    int *right_child = (int *)malloc(n_sz * sizeof(int));
    int *is_hook     = (int *)calloc(n_sz, sizeof(int));
    int *level       = (int *)calloc(n_sz, sizeof(int));
    int *fix_map     = (int *)malloc(n_sz * sizeof(int));
    if (!parent_of || !edge_of || !left_child || !right_child || !is_hook || !level || !fix_map) {
        free(parent_of); free(edge_of); free(left_child); free(right_child);
        free(is_hook); free(level); free(fix_map);
        bgb_q_ctx_free(&qctx);
        Rf_error("az_biogeobears_calc_loglike_sp_c: OOM allocating topology");
    }
    for (int u = 0; u < N_nodes; u++) {
        parent_of[u] = -1; edge_of[u] = -1; left_child[u] = -1; right_child[u] = -1; fix_map[u] = -1;
    }
    for (int f = 0; f < n_fix; f++) {
        int nd = fixnode[f] - 1;
        if (nd >= 0 && nd < N_nodes) fix_map[nd] = f;
    }

    int rootnode = -1;
    int max_level = 0;
    for (int k = 0; k < N_int; k++) {
        int eL = 2 * k;
        int eR = 2 * k + 1;
        int anc = edge_col[eL] - 1;
        int L = edge_col[N_edges + eL] - 1;
        int R = edge_col[N_edges + eR] - 1;
        if (L == R || parent_of[L] != -1 || parent_of[R] != -1 ||
            left_child[anc] != -1 || (L >= N_tips && left_child[L] == -1) ||
            (R >= N_tips && left_child[R] == -1)) {
            free(parent_of); free(edge_of); free(left_child); free(right_child);
            free(is_hook); free(level); free(fix_map);
            bgb_q_ctx_free(&qctx);
            Rf_error("Invalid pruningwise tree topology");
        }
        parent_of[L] = anc; parent_of[R] = anc;
        edge_of[L] = eL;    edge_of[R] = eR;
        left_child[anc] = L; right_child[anc] = R;
        is_hook[anc] = (el[eL] < min_bl || el[eR] < min_bl) ? 1 : 0;
        int lv = (level[L] > level[R] ? level[L] : level[R]) + 1;
        level[anc] = lv;
        if (lv > max_level) max_level = lv;
        rootnode = anc;
    }

    int *lvl_counts  = (int *)calloc((size_t)(max_level + 2), sizeof(int));
    int *lvl_offsets = (int *)calloc((size_t)(max_level + 2), sizeof(int));
    int *lvl_nodes   = (int *)malloc((size_t)(N_int > 0 ? N_int : 1) * sizeof(int));
    int *lvl_cur     = (int *)malloc((size_t)(max_level + 2) * sizeof(int));
    if (!lvl_counts || !lvl_offsets || !lvl_nodes || !lvl_cur) {
        free(lvl_counts); free(lvl_offsets); free(lvl_nodes); free(lvl_cur);
        free(parent_of); free(edge_of); free(left_child); free(right_child);
        free(is_hook); free(level); free(fix_map);
        bgb_q_ctx_free(&qctx);
        Rf_error("az_biogeobears_calc_loglike_sp_c: OOM allocating wavefront");
    }
    for (int k = 0; k < N_int; k++) lvl_counts[level[edge_col[2 * k] - 1]]++;
    for (int lv = 1; lv <= max_level; lv++) lvl_offsets[lv + 1] = lvl_offsets[lv] + lvl_counts[lv];
    memcpy(lvl_cur, lvl_offsets, (size_t)(max_level + 2) * sizeof(int));
    for (int k = 0; k < N_int; k++) {
        int anc = edge_col[2 * k] - 1;
        lvl_nodes[lvl_cur[level[anc]]++] = anc;
    }
    free(lvl_cur);

    /* Pack float32 cladogenesis weights once for 2x tighter L1/L2 cache footprint */
    float *coo_wt_f = (has_clado && use_float_clado && nnz_coo > 0)
        ? (float *)malloc((size_t)nnz_coo * sizeof(float)) : NULL;
    if (coo_wt_f) {
        for (int k = 0; k < nnz_coo; k++) coo_wt_f[k] = (float)coo_wt[k];
    }

    double *rel_top_dp  = (double *)calloc(n_sz * s_sz, sizeof(double));
    double *cond_top_dp = (double *)calloc(n_sz * s_sz, sizeof(double));
    double *cond_bot_dp = (double *)calloc(n_sz * s_sz, sizeof(double));
    double *comp_like   = (double *)calloc(n_sz, sizeof(double));
    double *rel_bot_dp  = calc_ancprobs ? (double *)malloc(n_sz * s_sz * sizeof(double)) : NULL;
    double *coo_prob_norm = (has_clado && calc_ancprobs && nnz_coo > 0)
        ? (double *)malloc((size_t)nnz_coo * sizeof(double)) : NULL;
    bgb_branch_item_t *b_items = (bgb_branch_item_t *)malloc(n_sz * sizeof(bgb_branch_item_t));

    if (!rel_top_dp || !cond_top_dp || !cond_bot_dp || !comp_like || !b_items ||
        (calc_ancprobs && !rel_bot_dp) ||
        (has_clado && calc_ancprobs && nnz_coo > 0 && !coo_prob_norm) ||
        (has_clado && use_float_clado && nnz_coo > 0 && !coo_wt_f)) {
        free(coo_wt_f); free(b_items);
        free(rel_top_dp); free(cond_top_dp); free(cond_bot_dp); free(comp_like);
        free(rel_bot_dp); free(coo_prob_norm);
        free(lvl_counts); free(lvl_offsets); free(lvl_nodes);
        free(parent_of); free(edge_of); free(left_child); free(right_child);
        free(is_hook); free(level); free(fix_map);
        bgb_q_ctx_free(&qctx);
        Rf_error("az_biogeobears_calc_loglike_sp_c: OOM allocating node state arrays");
    }

    if (calc_ancprobs) {
        for (size_t idx = 0; idx < n_sz * s_sz; idx++) rel_bot_dp[idx] = NA_REAL;
    }
    if (coo_prob_norm) {
        for (int k = 0; k < nnz_coo; k++) coo_prob_norm[k] = coo_wt[k] / rsp_rowsums[coo_anc[k]];
    }

    /* Cap OpenMP threads so total scratch stays <= 8 MB */
    size_t per_thread_bytes = (size_t)(13 * S + 4 * BGB_PBUF_CAP) * sizeof(double);
    if (need_dense) per_thread_bytes += (3 * s_sz * s_sz) * sizeof(double) + s_sz * sizeof(int);
    int omp_threads = n_threads;
#ifdef _OPENMP
    int max_avail = omp_get_max_threads();
    if (omp_threads > max_avail) omp_threads = max_avail;
#else
    omp_threads = 1;
#endif
    if (per_thread_bytes > 0) {
        size_t max_t = BGB_MAX_OMP_SCRATCH_BYTES / per_thread_bytes;
        if (max_t < 1) max_t = 1;
        if ((size_t)omp_threads > max_t) omp_threads = (int)max_t;
    }

    double *t_cur4_pool  = (double *)malloc((size_t)omp_threads * 4 * s_sz * sizeof(double));
    double *t_nxt4_pool  = (double *)malloc((size_t)omp_threads * 4 * s_sz * sizeof(double));
    double *t_out4_pool  = (double *)malloc((size_t)omp_threads * 4 * s_sz * sizeof(double));
    double *t_nl_pool    = (double *)malloc((size_t)omp_threads * s_sz * sizeof(double));
    double *t_pbuf4_pool = (double *)malloc((size_t)omp_threads * 4 * BGB_PBUF_CAP * sizeof(double));
    double *t_dense_pool = need_dense ? (double *)malloc((size_t)omp_threads * 3 * s_sz * s_sz * sizeof(double)) : NULL;
    int    *t_ipiv_pool  = need_dense ? (int *)malloc((size_t)omp_threads * s_sz * sizeof(int)) : NULL;

    if (!t_cur4_pool || !t_nxt4_pool || !t_out4_pool || !t_nl_pool || !t_pbuf4_pool ||
        (need_dense && (!t_dense_pool || !t_ipiv_pool))) {
        free(t_cur4_pool); free(t_nxt4_pool); free(t_out4_pool); free(t_nl_pool); free(t_pbuf4_pool);
        free(t_dense_pool); free(t_ipiv_pool);
        free(coo_wt_f); free(b_items);
        free(rel_top_dp); free(cond_top_dp); free(cond_bot_dp); free(comp_like);
        free(rel_bot_dp); free(coo_prob_norm);
        free(lvl_counts); free(lvl_offsets); free(lvl_nodes);
        free(parent_of); free(edge_of); free(left_child); free(right_child);
        free(is_hook); free(level); free(fix_map);
        bgb_q_ctx_free(&qctx);
        Rf_error("az_biogeobears_calc_loglike_sp_c: OOM allocating scratch");
    }

    int nan_detected = 0;

    /* =====================================================================
     * STEP 1: Copy tip likelihoods, detect 1-hot states, sort by (bl, state),
     * deduplicate identical (bl, 1-hot tip_state) cherries, and run 4-wide SIMD!
     * ===================================================================== */
    for (int t_id = 0; t_id < N_tips; t_id++) {
        double *row_top  = rel_top_dp + (size_t)t_id * s_sz;
        double *row_ctop = cond_top_dp + (size_t)t_id * s_sz;
        long double rsum_ld = 0.0L;
        int nz_cnt = 0;
        int one_hot = -1;
        for (int s = 0; s < S; s++) {
            double v = tip_col[(size_t)s * (size_t)N_tips + (size_t)t_id];
            row_top[s] = v;
            row_ctop[s] = v;
            rsum_ld += (long double)v;
            if (v != 0.0) {
                nz_cnt++;
                one_hot = (v == 1.0) ? s : -1;
            }
        }
        double rsum = (double)rsum_ld;
        comp_like[t_id] = rsum / rsum;
        int e_idx = edge_of[t_id];
        b_items[t_id].node = t_id;
        b_items[t_id].bl = (e_idx >= 0) ? el[e_idx] : -1.0;
        b_items[t_id].tip_state = (nz_cnt == 1) ? one_hot : -1;
    }

    qsort(b_items, (size_t)N_tips, sizeof(bgb_branch_item_t), cmp_branch_item);

    /* Deduplicate identical (bl, 1-hot tip_state) items -> compute unique, then copy */
    int *uniq_idx  = (int *)malloc(n_sz * sizeof(int));
    int *dup_of    = (int *)malloc(n_sz * sizeof(int));
    if (!uniq_idx || !dup_of) {
        free(uniq_idx); free(dup_of);
        free(t_cur4_pool); free(t_nxt4_pool); free(t_out4_pool); free(t_nl_pool); free(t_pbuf4_pool);
        free(t_dense_pool); free(t_ipiv_pool);
        free(coo_wt_f); free(b_items);
        free(rel_top_dp); free(cond_top_dp); free(cond_bot_dp); free(comp_like);
        free(rel_bot_dp); free(coo_prob_norm);
        free(lvl_counts); free(lvl_offsets); free(lvl_nodes);
        free(parent_of); free(edge_of); free(left_child); free(right_child);
        free(is_hook); free(level); free(fix_map);
        bgb_q_ctx_free(&qctx);
        Rf_error("az_biogeobears_calc_loglike_sp_c: OOM allocating dedup buffers");
    }

    int n_uniq = 0;
    for (int i = 0; i < N_tips; i++) {
        dup_of[i] = -1;
        if (b_items[i].bl < 0.0) continue;
        if (n_uniq > 0 && b_items[i].tip_state >= 0) {
            int prev_i = uniq_idx[n_uniq - 1];
            if (b_items[i].bl == b_items[prev_i].bl &&
                b_items[i].tip_state == b_items[prev_i].tip_state) {
                dup_of[i] = b_items[prev_i].node;
                continue;
            }
        }
        uniq_idx[n_uniq++] = i;
    }

    /* Process unique terminal branches in 4-wide SIMD batches across OpenMP threads */
    int n_groups = (n_uniq + 3) / 4;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(omp_threads) schedule(static) if(omp_threads > 1 && n_groups >= 4)
#endif
    for (int g = 0; g < n_groups; g++) {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        int base = g * 4;
        int cnt = n_uniq - base;
        if (cnt > 4) cnt = 4;

        double *cur4  = t_cur4_pool  + (size_t)tid * 4 * s_sz;
        double *nxt4  = t_nxt4_pool  + (size_t)tid * 4 * s_sz;
        double *out4  = t_out4_pool  + (size_t)tid * 4 * s_sz;
        double *pbuf4 = t_pbuf4_pool + (size_t)tid * 4 * BGB_PBUF_CAP;
        double *dw    = need_dense ? (t_dense_pool + (size_t)tid * 3 * s_sz * s_sz) : NULL;
        int    *ipiv  = need_dense ? (t_ipiv_pool  + (size_t)tid * s_sz) : NULL;

        int all_unif = (cnt == 4) && qctx.use_sparse_unif;
        double ts[4];
        int nds[4];
        for (int b = 0; b < cnt; b++) {
            int bi = uniq_idx[base + b];
            nds[b] = b_items[bi].node;
            ts[b]  = b_items[bi].bl;
            if (ts[b] < 0.0 || (qctx.mu * ts[b]) > BGB_UNIF_LAMBDA_MAX) all_unif = 0;
        }

        if (all_unif) {
            bgb_expmv_unif4(
                &qctx, ts,
                rel_top_dp + (size_t)nds[0] * s_sz,
                rel_top_dp + (size_t)nds[1] * s_sz,
                rel_top_dp + (size_t)nds[2] * s_sz,
                rel_top_dp + (size_t)nds[3] * s_sz,
                cond_bot_dp + (size_t)nds[0] * s_sz,
                cond_bot_dp + (size_t)nds[1] * s_sz,
                cond_bot_dp + (size_t)nds[2] * s_sz,
                cond_bot_dp + (size_t)nds[3] * s_sz,
                cur4, nxt4, out4, pbuf4
            );
        } else {
            for (int b = 0; b < cnt; b++) {
                bgb_apply_branch_expm(
                    &qctx, ts[b],
                    rel_top_dp + (size_t)nds[b] * s_sz,
                    cond_bot_dp + (size_t)nds[b] * s_sz,
                    0, cur4, nxt4, pbuf4, dw, ipiv
                );
            }
        }

        for (int b = 0; b < cnt; b++) {
            int u = nds[b];
            double *row_bot = cond_bot_dp + (size_t)u * s_sz;
            int local_nan = 0;
            for (int s = 0; s < S; s++) if (ISNAN(row_bot[s])) local_nan = 1;
            if (local_nan) {
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                nan_detected = 1;
            }
            if (states_allowed != NULL) {
                for (int s = 0; s < S; s++) if (states_allowed[s] == 0) row_bot[s] = 0.0;
            }
            if (calc_ancprobs) {
                double *rbot = rel_bot_dp + (size_t)u * s_sz;
                long double bsum_ld = 0.0L;
                for (int s = 0; s < S; s++) bsum_ld += (long double)row_bot[s];
                double bsum = (double)bsum_ld;
                for (int s = 0; s < S; s++) rbot[s] = row_bot[s] / bsum;
            }
        }
    }

    /* Copy deduplicated cherry tip results */
    for (int i = 0; i < N_tips; i++) {
        if (dup_of[i] >= 0) {
            int dst_u = b_items[i].node;
            int src_u = dup_of[i];
            memcpy(cond_bot_dp + (size_t)dst_u * s_sz,
                   cond_bot_dp + (size_t)src_u * s_sz, s_sz * sizeof(double));
            if (calc_ancprobs) {
                memcpy(rel_bot_dp + (size_t)dst_u * s_sz,
                       rel_bot_dp + (size_t)src_u * s_sz, s_sz * sizeof(double));
            }
        }
    }

    /* =====================================================================
     * STEP 2: Level-by-level topological wavefront downpass over internal nodes
     *   2a. Parallel cladogenesis combine + normalize across all nodes in level
     *   2b. Sort non-root nodes in level by branch length & run 4-wide SIMD expm!
     * ===================================================================== */
    for (int lv = 1; lv <= max_level && !nan_detected; lv++) {
        int i0 = lvl_offsets[lv];
        int i1 = lvl_offsets[lv + 1];
        int n_lvl = i1 - i0;

        /* 2a: Cladogenesis combine + normalization */
#ifdef _OPENMP
        #pragma omp parallel for num_threads(omp_threads) schedule(static) if(omp_threads > 1 && n_lvl >= 4)
#endif
        for (int idx = i0; idx < i1; idx++) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            int anc = lvl_nodes[idx];
            int L = left_child[anc];
            int R = right_child[anc];
            const double *cl_L = cond_bot_dp + (size_t)L * s_sz;
            const double *cl_R = cond_bot_dp + (size_t)R * s_sz;
            double *nl = t_nl_pool + (size_t)tid * s_sz;

            if (is_hook[anc] || !has_clado) {
                for (int s = 0; s < S; s++) nl[s] = cl_L[s] * cl_R[s];
            } else {
                for (int s = 0; s < S; s++) nl[s] = 0.0;
                const double *ca = cl_L + state_off;
                const double *cb = cl_R + state_off;
                double *dst = nl + state_off;
                if (use_float_clado) {
                    for (int k = 0; k < nnz_coo; k++) {
                        float prod = (float)(ca[coo_left[k]] * cb[coo_right[k]] * (double)coo_wt_f[k]);
                        dst[coo_anc[k]] += (double)prod;
                    }
                    for (int a = 0; a < n_clado; a++) {
                        float qv = (float)(dst[a] / rsp_rowsums[a]);
                        dst[a] = (double)qv;
                    }
                } else {
                    for (int k = 0; k < nnz_coo; k++) {
                        dst[coo_anc[k]] += ca[coo_left[k]] * cb[coo_right[k]] * coo_wt[k];
                    }
                    for (int a = 0; a < n_clado; a++) dst[a] /= rsp_rowsums[a];
                }
            }

            /* Upstream skips fixlikes only in the hook downpass. */
            if (!is_hook[anc] && fix_map[anc] >= 0) {
                int f = fix_map[anc];
                for (int s = 0; s < S; s++) nl[s] *= fixlikes_col[(size_t)s * (size_t)n_fix + (size_t)f];
            }
            if (states_allowed != NULL) {
                for (int s = 0; s < S; s++) if (states_allowed[s] == 0) nl[s] = 0.0;
            }
            if (anc == rootnode && probs_root != NULL) {
                for (int s = 0; s < S; s++) nl[s] *= probs_root[s];
            }

            int local_nan = 0;
            long double tot_ld = 0.0L;
            for (int s = 0; s < S; s++) {
                if (ISNAN(nl[s])) local_nan = 1;
                tot_ld += (long double)nl[s];
            }
            if (local_nan) {
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                nan_detected = 1;
                continue;
            }
            double tot = (double)tot_ld;
            comp_like[anc] = tot;
            double *row_top  = rel_top_dp  + (size_t)anc * s_sz;
            double *row_ctop = cond_top_dp + (size_t)anc * s_sz;
            for (int s = 0; s < S; s++) {
                row_ctop[s] = nl[s];
                row_top[s]  = nl[s] / tot;
            }
        }

        if (nan_detected) break;

        /* 2b: Collect non-root nodes in this level, sort by branch length, run 4-wide SIMD expm */
        int n_prop = 0;
        for (int idx = i0; idx < i1; idx++) {
            int anc = lvl_nodes[idx];
            int e_idx = edge_of[anc];
            if (e_idx >= 0) {
                b_items[n_prop].node = anc;
                b_items[n_prop].bl = el[e_idx];
                b_items[n_prop].tip_state = -1;
                n_prop++;
            }
        }
        if (n_prop >= 8) {
            qsort(b_items, (size_t)n_prop, sizeof(bgb_branch_item_t), cmp_branch_item);
        }

        int n_pg = (n_prop + 3) / 4;
#ifdef _OPENMP
        #pragma omp parallel for num_threads(omp_threads) schedule(static) if(omp_threads > 1 && n_pg >= 2)
#endif
        for (int g = 0; g < n_pg; g++) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            int base = g * 4;
            int cnt = n_prop - base;
            if (cnt > 4) cnt = 4;

            double *cur4  = t_cur4_pool  + (size_t)tid * 4 * s_sz;
            double *nxt4  = t_nxt4_pool  + (size_t)tid * 4 * s_sz;
            double *out4  = t_out4_pool  + (size_t)tid * 4 * s_sz;
            double *pbuf4 = t_pbuf4_pool + (size_t)tid * 4 * BGB_PBUF_CAP;
            double *dw    = need_dense ? (t_dense_pool + (size_t)tid * 3 * s_sz * s_sz) : NULL;
            int    *ipiv  = need_dense ? (t_ipiv_pool  + (size_t)tid * s_sz) : NULL;

            int all_unif = (cnt == 4) && qctx.use_sparse_unif;
            double ts[4];
            int nds[4];
            for (int b = 0; b < cnt; b++) {
                nds[b] = b_items[base + b].node;
                ts[b]  = b_items[base + b].bl;
                if (ts[b] < 0.0 || (qctx.mu * ts[b]) > BGB_UNIF_LAMBDA_MAX) all_unif = 0;
            }

            if (all_unif) {
                bgb_expmv_unif4(
                    &qctx, ts,
                    rel_top_dp + (size_t)nds[0] * s_sz,
                    rel_top_dp + (size_t)nds[1] * s_sz,
                    rel_top_dp + (size_t)nds[2] * s_sz,
                    rel_top_dp + (size_t)nds[3] * s_sz,
                    cond_bot_dp + (size_t)nds[0] * s_sz,
                    cond_bot_dp + (size_t)nds[1] * s_sz,
                    cond_bot_dp + (size_t)nds[2] * s_sz,
                    cond_bot_dp + (size_t)nds[3] * s_sz,
                    cur4, nxt4, out4, pbuf4
                );
            } else {
                for (int b = 0; b < cnt; b++) {
                    bgb_apply_branch_expm(
                        &qctx, ts[b],
                        rel_top_dp + (size_t)nds[b] * s_sz,
                        cond_bot_dp + (size_t)nds[b] * s_sz,
                        0, cur4, nxt4, pbuf4, dw, ipiv
                    );
                }
            }

            for (int b = 0; b < cnt; b++) {
                int u = nds[b];
                double *row_bot = cond_bot_dp + (size_t)u * s_sz;
                int local_nan = 0;
                for (int s = 0; s < S; s++) if (ISNAN(row_bot[s])) local_nan = 1;
                if (local_nan) {
#ifdef _OPENMP
                    #pragma omp atomic write
#endif
                    nan_detected = 1;
                    continue;
                }
                if (states_allowed != NULL) {
                    for (int s = 0; s < S; s++) if (states_allowed[s] == 0) row_bot[s] = 0.0;
                }
                if (calc_ancprobs) {
                    double *rbot = rel_bot_dp + (size_t)u * s_sz;
                    long double bsum_ld = 0.0L;
                    for (int s = 0; s < S; s++) bsum_ld += (long double)row_bot[s];
                    double bsum = (double)bsum_ld;
                    for (int s = 0; s < S; s++) rbot[s] = row_bot[s] / bsum;
                }
            }
        }
    }

    free(uniq_idx); free(dup_of);

    if (nan_detected) {
        free(t_cur4_pool); free(t_nxt4_pool); free(t_out4_pool); free(t_nl_pool); free(t_pbuf4_pool);
        free(t_dense_pool); free(t_ipiv_pool);
        free(coo_wt_f); free(b_items);
        free(rel_top_dp); free(cond_top_dp); free(cond_bot_dp); free(comp_like);
        free(rel_bot_dp); free(coo_prob_norm);
        free(lvl_counts); free(lvl_offsets); free(lvl_nodes);
        free(parent_of); free(edge_of); free(left_child); free(right_child);
        free(is_hook); free(level); free(fix_map);
        bgb_q_ctx_free(&qctx);
        return Rf_ScalarReal(R_NaN);
    }

    double *root_bot_cond = NULL;
    double *root_bot_rel  = NULL;
    double root_bot_tot   = 0.0;
    if (has_rootedge) {
        root_bot_cond = (double *)malloc(s_sz * sizeof(double));
        root_bot_rel  = (double *)malloc(s_sz * sizeof(double));
        if (!root_bot_cond || !root_bot_rel) {
            free(root_bot_cond); free(root_bot_rel);
            free(t_cur4_pool); free(t_nxt4_pool); free(t_out4_pool); free(t_nl_pool); free(t_pbuf4_pool);
            free(t_dense_pool); free(t_ipiv_pool);
            free(coo_wt_f); free(b_items);
            free(rel_top_dp); free(cond_top_dp); free(cond_bot_dp); free(comp_like);
            free(rel_bot_dp); free(coo_prob_norm);
            free(lvl_counts); free(lvl_offsets); free(lvl_nodes);
            free(parent_of); free(edge_of); free(left_child); free(right_child);
            free(is_hook); free(level); free(fix_map);
            bgb_q_ctx_free(&qctx);
            Rf_error("az_biogeobears_calc_loglike_sp_c: OOM on rootedge");
        }
        bgb_apply_branch_expm(&qctx, root_edge_len,
                              rel_top_dp + (size_t)rootnode * s_sz,
                              root_bot_cond, 0,
                              t_cur4_pool, t_nxt4_pool, t_pbuf4_pool,
                              t_dense_pool, t_ipiv_pool);
        long double rbt_ld = 0.0L;
        for (int s = 0; s < S; s++) rbt_ld += (long double)root_bot_cond[s];
        root_bot_tot = (double)rbt_ld;
        for (int s = 0; s < S; s++) root_bot_rel[s] = root_bot_cond[s] / root_bot_tot;
        if (states_allowed != NULL) {
            long double r2 = 0.0L;
            for (int s = 0; s < S; s++) {
                if (states_allowed[s] == 0) root_bot_rel[s] = 0.0;
                r2 += (long double)root_bot_rel[s];
            }
            for (int s = 0; s < S; s++) root_bot_rel[s] /= (double)r2;
        }
    }

    long double total_loglike_ld = 0.0L;
    int negative_like = has_rootedge && root_bot_tot < 0;
    for (int u = 0; u < N_nodes; u++) {
        negative_like |= comp_like[u] < 0;
        total_loglike_ld += (long double)log(comp_like[u]);
    }
    if (has_rootedge) total_loglike_ld += (long double)log(root_bot_tot);
    double total_loglike = (double)total_loglike_ld;

    if (return_mode == 0 && !calc_ancprobs) {
        free(root_bot_cond); free(root_bot_rel);
        free(t_cur4_pool); free(t_nxt4_pool); free(t_out4_pool); free(t_nl_pool); free(t_pbuf4_pool);
        free(t_dense_pool); free(t_ipiv_pool);
        free(coo_wt_f); free(b_items);
        free(rel_top_dp); free(cond_top_dp); free(cond_bot_dp); free(comp_like);
        free(rel_bot_dp); free(coo_prob_norm);
        free(lvl_counts); free(lvl_offsets); free(lvl_nodes);
        free(parent_of); free(edge_of); free(left_child); free(right_child);
        free(is_hook); free(level); free(fix_map);
        bgb_q_ctx_free(&qctx);
        if (negative_like) Rf_warning("NaNs produced");
        return Rf_ScalarReal(total_loglike);
    }

    /* =====================================================================
     * STEP 3: Optional Top-Down Wavefront Parallel Uppass (calc_ancprobs==1)
     * ===================================================================== */
    double *rel_bot_up = NULL;
    double *rel_top_up = NULL;
    double *marg_bot   = NULL;
    double *marg_top   = NULL;

    if (calc_ancprobs) {
        rel_bot_up = (double *)malloc(n_sz * s_sz * sizeof(double));
        rel_top_up = (double *)malloc(n_sz * s_sz * sizeof(double));
        marg_bot   = (double *)malloc(n_sz * s_sz * sizeof(double));
        marg_top   = (double *)malloc(n_sz * s_sz * sizeof(double));
        int *depth = (int *)calloc(n_sz, sizeof(int));
        if (!rel_bot_up || !rel_top_up || !marg_bot || !marg_top || !depth) {
            free(rel_bot_up); free(rel_top_up); free(marg_bot); free(marg_top); free(depth);
            free(root_bot_cond); free(root_bot_rel);
            free(t_cur4_pool); free(t_nxt4_pool); free(t_out4_pool); free(t_nl_pool); free(t_pbuf4_pool);
            free(t_dense_pool); free(t_ipiv_pool);
            free(coo_wt_f); free(b_items);
            free(rel_top_dp); free(cond_top_dp); free(cond_bot_dp); free(comp_like);
            free(rel_bot_dp); free(coo_prob_norm);
            free(lvl_counts); free(lvl_offsets); free(lvl_nodes);
            free(parent_of); free(edge_of); free(left_child); free(right_child);
            free(is_hook); free(level); free(fix_map);
            bgb_q_ctx_free(&qctx);
            Rf_error("az_biogeobears_calc_loglike_sp_c: OOM allocating uppass");
        }
        for (size_t idx = 0; idx < n_sz * s_sz; idx++) {
            rel_bot_up[idx] = NA_REAL; rel_top_up[idx] = NA_REAL;
            marg_bot[idx]   = NA_REAL; marg_top[idx]   = NA_REAL;
        }

        int max_depth = 0;
        for (int k = N_int - 1; k >= 0; k--) {
            int anc = edge_col[2 * k] - 1;
            int d_anc = (anc == rootnode) ? 0 : (depth[parent_of[anc]] + 1);
            depth[anc] = d_anc;
            if (d_anc > max_depth) max_depth = d_anc;
        }
        int *dep_counts  = (int *)calloc((size_t)(max_depth + 2), sizeof(int));
        int *dep_offsets = (int *)calloc((size_t)(max_depth + 2), sizeof(int));
        int *dep_nodes   = (int *)malloc((size_t)(N_int > 0 ? N_int : 1) * sizeof(int));
        int *dep_cur     = (int *)malloc((size_t)(max_depth + 2) * sizeof(int));
        if (!dep_counts || !dep_offsets || !dep_nodes || !dep_cur) {
            free(dep_counts); free(dep_offsets); free(dep_nodes); free(dep_cur);
            free(rel_bot_up); free(rel_top_up); free(marg_bot); free(marg_top); free(depth);
            free(root_bot_cond); free(root_bot_rel);
            free(t_cur4_pool); free(t_nxt4_pool); free(t_out4_pool); free(t_nl_pool); free(t_pbuf4_pool);
            free(t_dense_pool); free(t_ipiv_pool);
            free(coo_wt_f); free(b_items);
            free(rel_top_dp); free(cond_top_dp); free(cond_bot_dp); free(comp_like);
            free(rel_bot_dp); free(coo_prob_norm);
            free(lvl_counts); free(lvl_offsets); free(lvl_nodes);
            free(parent_of); free(edge_of); free(left_child); free(right_child);
            free(is_hook); free(level); free(fix_map);
            bgb_q_ctx_free(&qctx);
            Rf_error("az_biogeobears_calc_loglike_sp_c: OOM allocating uppass buckets");
        }
        for (int k = N_int - 1; k >= 0; k--) dep_counts[depth[edge_col[2 * k] - 1]]++;
        for (int d = 0; d <= max_depth; d++) dep_offsets[d + 1] = dep_offsets[d] + dep_counts[d];
        memcpy(dep_cur, dep_offsets, (size_t)(max_depth + 2) * sizeof(int));
        for (int k = N_int - 1; k >= 0; k--) {
            int anc = edge_col[2 * k] - 1;
            dep_nodes[dep_cur[depth[anc]]++] = anc;
        }
        free(dep_cur);

        double *root_up_row = rel_top_up + (size_t)rootnode * s_sz;
        for (int s = 0; s < S; s++) root_up_row[s] = 1.0 / (double)S;

        for (int d = 0; d <= max_depth; d++) {
            int i0 = dep_offsets[d];
            int i1 = dep_offsets[d + 1];
            int n_dep = i1 - i0;

#ifdef _OPENMP
            #pragma omp parallel for num_threads(omp_threads) schedule(static) if(omp_threads > 1 && n_dep >= 4)
#endif
            for (int idx = i0; idx < i1; idx++) {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                int anc = dep_nodes[idx];
                int L = left_child[anc];
                int R = right_child[anc];
                double *cur  = t_cur4_pool  + (size_t)tid * 4 * s_sz;
                double *nxt  = t_nxt4_pool  + (size_t)tid * 4 * s_sz;
                double *pbuf = t_pbuf4_pool + (size_t)tid * 4 * BGB_PBUF_CAP;
                double *dw   = need_dense ? (t_dense_pool + (size_t)tid * 3 * s_sz * s_sz) : NULL;
                int    *ipiv = need_dense ? (t_ipiv_pool  + (size_t)tid * s_sz) : NULL;

                if (anc != rootnode) {
                    int mom = parent_of[anc];
                    int sis = (left_child[mom] == anc) ? right_child[mom] : left_child[mom];
                    int sis_is_right = (sis > anc) ? 1 : 0;

                    const double *p_mom = rel_top_up + (size_t)mom * s_sz;
                    const double *l_sis = rel_bot_dp + (size_t)sis * s_sz;
                    double *bot_out = rel_bot_up + (size_t)anc * s_sz;
                    for (int s = 0; s < S; s++) bot_out[s] = 0.0;

                    if (is_hook[anc]) {
                        long double psum = 0.0L;
                        for (int s = state_off; s < S; s++) {
                            double val = p_mom[s] * l_sis[s];
                            bot_out[s] = val; psum += (long double)val;
                        }
                        if (psum > 0.0L) for (int s = state_off; s < S; s++) bot_out[s] /= (double)psum;
                    } else if (has_clado) {
                        long double psum = 0.0L;
                        if (sis_is_right) {
                            for (int k = 0; k < nnz_coo; k++) {
                                double sc = p_mom[coo_anc[k] + state_off] * l_sis[coo_right[k] + state_off] * coo_prob_norm[k];
                                bot_out[coo_left[k] + state_off] += sc;
                                psum += (long double)sc;
                            }
                        } else {
                            for (int k = 0; k < nnz_coo; k++) {
                                double sc = p_mom[coo_anc[k] + state_off] * l_sis[coo_left[k] + state_off] * coo_prob_norm[k];
                                bot_out[coo_right[k] + state_off] += sc;
                                psum += (long double)sc;
                            }
                        }
                        if (psum > 0.0L) for (int s = 0; s < S; s++) bot_out[s] /= (double)psum;
                    }

                    double *top_out = rel_top_up + (size_t)anc * s_sz;
                    bgb_apply_branch_expm(&qctx, el[edge_of[anc]], bot_out, top_out, 1,
                                          cur, nxt, pbuf, dw, ipiv);
                }

                if (L < N_tips) {
                    const double *p_anc = rel_top_up + (size_t)anc * s_sz;
                    const double *r_dp  = rel_bot_dp + (size_t)R * s_sz;
                    double *bot_L = rel_bot_up + (size_t)L * s_sz;
                    double *top_L = rel_top_up + (size_t)L * s_sz;
                    for (int s = 0; s < S; s++) bot_L[s] = 0.0;

                    if (is_hook[anc]) {
                        long double psum = 0.0L;
                        for (int s = state_off; s < S; s++) {
                            double val = p_anc[s] * r_dp[s];
                            bot_L[s] = val; psum += (long double)val;
                        }
                        if (psum > 0.0L) for (int s = state_off; s < S; s++) bot_L[s] /= (double)psum;
                    } else if (has_clado) {
                        long double psum = 0.0L;
                        for (int k = 0; k < nnz_coo; k++) {
                            double sc = p_anc[coo_anc[k] + state_off] * r_dp[coo_right[k] + state_off] * coo_prob_norm[k];
                            bot_L[coo_left[k] + state_off] += sc;
                            psum += (long double)sc;
                        }
                        if (psum > 0.0L) for (int s = 0; s < S; s++) bot_L[s] /= (double)psum;
                    }
                    bgb_apply_branch_expm(&qctx, el[edge_of[L]], bot_L, top_L, 1,
                                          cur, nxt, pbuf, dw, ipiv);
                }

                if (R < N_tips) {
                    const double *p_anc = rel_top_up + (size_t)anc * s_sz;
                    const double *l_dp  = rel_bot_dp + (size_t)L * s_sz;
                    double *bot_R = rel_bot_up + (size_t)R * s_sz;
                    double *top_R = rel_top_up + (size_t)R * s_sz;
                    for (int s = 0; s < S; s++) bot_R[s] = 0.0;

                    if (is_hook[anc]) {
                        long double psum = 0.0L;
                        for (int s = state_off; s < S; s++) {
                            double val = p_anc[s] * l_dp[s];
                            bot_R[s] = val; psum += (long double)val;
                        }
                        if (psum > 0.0L) for (int s = state_off; s < S; s++) bot_R[s] /= (double)psum;
                    } else if (has_clado) {
                        long double psum = 0.0L;
                        for (int k = 0; k < nnz_coo; k++) {
                            double sc = p_anc[coo_anc[k] + state_off] * l_dp[coo_left[k] + state_off] * coo_prob_norm[k];
                            bot_R[coo_right[k] + state_off] += sc;
                            psum += (long double)sc;
                        }
                        if (psum > 0.0L) for (int s = 0; s < S; s++) bot_R[s] /= (double)psum;
                    }
                    bgb_apply_branch_expm(&qctx, el[edge_of[R]], bot_R, top_R, 1,
                                          cur, nxt, pbuf, dw, ipiv);
                }

                /* Match upstream calc_loglike_sp_v01.R ordering: apply states_allowed and fixnode
                 * to anc AFTER computing tip children of anc, BEFORE internal children at depth d+1. */
                if (states_allowed != NULL) {
                    double *top_a = rel_top_up + (size_t)anc * s_sz;
                    double *bot_a = (anc != rootnode) ? (rel_bot_up + (size_t)anc * s_sz) : NULL;
                    double *bot_L = (L < N_tips) ? (rel_bot_up + (size_t)L * s_sz) : NULL;
                    double *top_L = (L < N_tips) ? (rel_top_up + (size_t)L * s_sz) : NULL;
                    double *bot_R = (R < N_tips) ? (rel_bot_up + (size_t)R * s_sz) : NULL;
                    double *top_R = (R < N_tips) ? (rel_top_up + (size_t)R * s_sz) : NULL;
                    for (int s = 0; s < S; s++) {
                        if (states_allowed[s] == 0) {
                            top_a[s] = 0.0;
                            if (bot_a) bot_a[s] = 0.0;
                            if (bot_L) { bot_L[s] = 0.0; top_L[s] = 0.0; }
                            if (bot_R) { bot_R[s] = 0.0; top_R[s] = 0.0; }
                        }
                    }
                }
                if (fix_map[anc] >= 0) {
                    int f = fix_map[anc];
                    double *top_a = rel_top_up + (size_t)anc * s_sz;
                    for (int s = 0; s < S; s++) top_a[s] *= fixlikes_col[(size_t)s * (size_t)n_fix + (size_t)f];
                }
            }
        }

        for (int u = 0; u < N_nodes; u++) {
            if (u != rootnode) {
                double *mb = marg_bot + (size_t)u * s_sz;
                const double *db = rel_bot_dp + (size_t)u * s_sz;
                const double *ub = rel_bot_up + (size_t)u * s_sz;
                long double bsum = 0.0L;
                for (int s = 0; s < S; s++) { mb[s] = db[s] * ub[s]; bsum += (long double)mb[s]; }
                for (int s = 0; s < S; s++) mb[s] /= (double)bsum;
            }
            double *mt = marg_top + (size_t)u * s_sz;
            const double *dt = rel_top_dp + (size_t)u * s_sz;
            const double *ut = rel_top_up + (size_t)u * s_sz;
            long double tsum = 0.0L;
            if (stratified || u == rootnode) {
                for (int s = 0; s < S; s++) { mt[s] = dt[s]; tsum += (long double)mt[s]; }
            } else {
                for (int s = 0; s < S; s++) { mt[s] = dt[s] * ut[s]; tsum += (long double)mt[s]; }
            }
            for (int s = 0; s < S; s++) mt[s] /= (double)tsum;
        }

        free(dep_counts); free(dep_offsets); free(dep_nodes); free(depth);
    }

    int out_nrows = N_nodes + (has_rootedge ? 1 : 0);
    if (return_mode == 1) {
        SEXP R_dp = PROTECT(Rf_allocMatrix(REALSXP, out_nrows, S));
        double *dp_out = REAL(R_dp);
        for (int s = 0; s < S; s++) {
            for (int u = 0; u < N_nodes; u++) dp_out[(size_t)s * (size_t)out_nrows + (size_t)u] = rel_top_dp[(size_t)u * s_sz + (size_t)s];
            if (has_rootedge) dp_out[(size_t)s * (size_t)out_nrows + (size_t)N_nodes] = root_bot_rel[s];
        }
        free(rel_bot_up); free(rel_top_up); free(marg_bot); free(marg_top);
        free(root_bot_cond); free(root_bot_rel);
        free(t_cur4_pool); free(t_nxt4_pool); free(t_out4_pool); free(t_nl_pool); free(t_pbuf4_pool);
        free(t_dense_pool); free(t_ipiv_pool);
        free(coo_wt_f); free(b_items);
        free(rel_top_dp); free(cond_top_dp); free(cond_bot_dp); free(comp_like);
        free(rel_bot_dp); free(coo_prob_norm);
        free(lvl_counts); free(lvl_offsets); free(lvl_nodes);
        free(parent_of); free(edge_of); free(left_child); free(right_child);
        free(is_hook); free(level); free(fix_map);
        bgb_q_ctx_free(&qctx);
        if (negative_like) Rf_warning("NaNs produced");
        UNPROTECT(1);
        return R_dp;
    }

    int n_fields = calc_ancprobs ? 10 : 5;
    SEXP R_res = PROTECT(Rf_allocVector(VECSXP, n_fields));
    SEXP R_nms = PROTECT(Rf_allocVector(STRSXP, n_fields));

    SEXP R_comp = PROTECT(Rf_allocVector(REALSXP, out_nrows));
    memcpy(REAL(R_comp), comp_like, (size_t)N_nodes * sizeof(double));
    if (has_rootedge) REAL(R_comp)[N_nodes] = root_bot_tot;

    SEXP R_rel_top_dp = PROTECT(Rf_allocMatrix(REALSXP, out_nrows, S));
    SEXP R_cond_top   = PROTECT(Rf_allocMatrix(REALSXP, out_nrows, S));
    double *p_rtdp = REAL(R_rel_top_dp);
    double *p_ctop = REAL(R_cond_top);
    for (int s = 0; s < S; s++) {
        for (int u = 0; u < N_nodes; u++) {
            p_rtdp[(size_t)s * (size_t)out_nrows + (size_t)u] = rel_top_dp[(size_t)u * s_sz + (size_t)s];
            p_ctop[(size_t)s * (size_t)out_nrows + (size_t)u] = cond_top_dp[(size_t)u * s_sz + (size_t)s];
        }
        if (has_rootedge) {
            p_rtdp[(size_t)s * (size_t)out_nrows + (size_t)N_nodes] = root_bot_rel[s];
            p_ctop[(size_t)s * (size_t)out_nrows + (size_t)N_nodes] = root_bot_cond[s];
        }
    }

    SEXP R_root_rel = PROTECT(Rf_allocVector(REALSXP, S));
    if (has_rootedge) {
        memcpy(REAL(R_root_rel), root_bot_rel, s_sz * sizeof(double));
    } else {
        memcpy(REAL(R_root_rel), rel_top_dp + (size_t)rootnode * s_sz, s_sz * sizeof(double));
        if (states_allowed != NULL) {
            double *rr = REAL(R_root_rel);
            long double r2 = 0.0L;
            for (int s = 0; s < S; s++) { if (states_allowed[s] == 0) rr[s] = 0.0; r2 += (long double)rr[s]; }
            for (int s = 0; s < S; s++) rr[s] /= (double)r2;
        }
    }

    int fi = 0;
    SET_VECTOR_ELT(R_res, fi, R_comp);       SET_STRING_ELT(R_nms, fi++, Rf_mkChar("computed_likelihoods_at_each_node"));
    SET_VECTOR_ELT(R_res, fi, R_rel_top_dp); SET_STRING_ELT(R_nms, fi++, Rf_mkChar("relative_probs_of_each_state_at_branch_top_AT_node_DOWNPASS"));
    SET_VECTOR_ELT(R_res, fi, R_cond_top);   SET_STRING_ELT(R_nms, fi++, Rf_mkChar("condlikes_of_each_state"));

    if (calc_ancprobs) {
        SEXP R_rb_dp = PROTECT(Rf_allocMatrix(REALSXP, N_nodes, S));
        SEXP R_rb_up = PROTECT(Rf_allocMatrix(REALSXP, N_nodes, S));
        SEXP R_rt_up = PROTECT(Rf_allocMatrix(REALSXP, N_nodes, S));
        SEXP R_mb    = PROTECT(Rf_allocMatrix(REALSXP, N_nodes, S));
        SEXP R_mt    = PROTECT(Rf_allocMatrix(REALSXP, N_nodes, S));
        double *p_rb_dp = REAL(R_rb_dp); double *p_rb_up = REAL(R_rb_up);
        double *p_rt_up = REAL(R_rt_up); double *p_mb = REAL(R_mb); double *p_mt = REAL(R_mt);
        for (int s = 0; s < S; s++) {
            for (int u = 0; u < N_nodes; u++) {
                size_t dst_idx = (size_t)s * (size_t)N_nodes + (size_t)u;
                size_t src_idx = (size_t)u * s_sz + (size_t)s;
                p_rb_dp[dst_idx] = rel_bot_dp[src_idx];
                p_rb_up[dst_idx] = rel_bot_up[src_idx];
                p_rt_up[dst_idx] = rel_top_up[src_idx];
                p_mb[dst_idx]    = marg_bot[src_idx];
                p_mt[dst_idx]    = marg_top[src_idx];
            }
        }
        SET_VECTOR_ELT(R_res, fi, R_rb_dp); SET_STRING_ELT(R_nms, fi++, Rf_mkChar("relative_probs_of_each_state_at_branch_bottom_below_node_DOWNPASS"));
        SET_VECTOR_ELT(R_res, fi, R_rb_up); SET_STRING_ELT(R_nms, fi++, Rf_mkChar("relative_probs_of_each_state_at_branch_bottom_below_node_UPPASS"));
        SET_VECTOR_ELT(R_res, fi, R_rt_up); SET_STRING_ELT(R_nms, fi++, Rf_mkChar("relative_probs_of_each_state_at_branch_top_AT_node_UPPASS"));
        SET_VECTOR_ELT(R_res, fi, R_mb);    SET_STRING_ELT(R_nms, fi++, Rf_mkChar("ML_marginal_prob_each_state_at_branch_bottom_below_node"));
        SET_VECTOR_ELT(R_res, fi, R_mt);    SET_STRING_ELT(R_nms, fi++, Rf_mkChar("ML_marginal_prob_each_state_at_branch_top_AT_node"));
        UNPROTECT(5);
    }

    SET_VECTOR_ELT(R_res, fi, R_root_rel); SET_STRING_ELT(R_nms, fi++, Rf_mkChar("relative_probs_of_each_state_at_bottom_of_root_branch"));
    SET_VECTOR_ELT(R_res, fi, Rf_ScalarReal(total_loglike)); SET_STRING_ELT(R_nms, fi++, Rf_mkChar("total_loglikelihood"));

    Rf_setAttrib(R_res, R_NamesSymbol, R_nms);
    SEXP R_cls = PROTECT(Rf_mkString("calc_loglike_sp_results"));
    Rf_setAttrib(R_res, R_ClassSymbol, R_cls);
    free(rel_bot_up); free(rel_top_up); free(marg_bot); free(marg_top);
    free(root_bot_cond); free(root_bot_rel);
    free(t_cur4_pool); free(t_nxt4_pool); free(t_out4_pool); free(t_nl_pool); free(t_pbuf4_pool);
    free(t_dense_pool); free(t_ipiv_pool);
    free(coo_wt_f); free(b_items);
    free(rel_top_dp); free(cond_top_dp); free(cond_bot_dp); free(comp_like);
    free(rel_bot_dp); free(coo_prob_norm);
    free(lvl_counts); free(lvl_offsets); free(lvl_nodes);
    free(parent_of); free(edge_of); free(left_child); free(right_child);
    free(is_hook); free(level); free(fix_map);
    bgb_q_ctx_free(&qctx);
    if (negative_like) Rf_warning("NaNs produced");
    UNPROTECT(7);
    return R_res;
}

/*
 * Fast C99 Qmat builder matching cladoRcpp::cpp_states_list_to_DEmat bit-for-bit.
 */
SEXP az_biogeobears_fill_qmat_c(SEXP R_S, SEXP R_src, SEXP R_dst, SEXP R_kind,
                     SEXP R_afrom, SEXP R_ato,
                     SEXP R_dmat, SEXP R_elist, SEXP R_amat, SEXP R_normalize) {
    const int S = Rf_asInteger(R_S);
    const int n_tr = Rf_length(R_src);
    const int n_areas = Rf_nrows(R_dmat);
    const int *src = INTEGER(R_src);
    const int *dst = INTEGER(R_dst);
    const int *kind = INTEGER(R_kind);
    const int *afrom = INTEGER(R_afrom);
    const int *ato = INTEGER(R_ato);
    const double *dmat = REAL(R_dmat);
    const double *elist = REAL(R_elist);
    const double *amat = REAL(R_amat);
    const int normalize = Rf_asInteger(R_normalize) ? 1 : 0;

    if (S < 1 || S > INT_MAX / S || (size_t)S > SIZE_MAX / sizeof(double) / S ||
        n_areas < 1 || Rf_ncols(R_dmat) != n_areas ||
        XLENGTH(R_amat) != XLENGTH(R_dmat) || XLENGTH(R_elist) != n_areas ||
        XLENGTH(R_dst) != n_tr || XLENGTH(R_kind) != n_tr ||
        XLENGTH(R_afrom) != n_tr || XLENGTH(R_ato) != n_tr)
        Rf_error("Invalid transition dimensions");
    SEXP R_Q = PROTECT(Rf_allocMatrix(REALSXP, S, S));
    double *Q = REAL(R_Q);
    size_t s_sz = (size_t)S;
    memset(Q, 0, s_sz * s_sz * sizeof(double));

    for (int k = 0; k < n_tr; k++) {
        int i = src[k];
        int j = dst[k];
        if ((unsigned)i >= (unsigned)S || (unsigned)j >= (unsigned)S ||
            (unsigned)afrom[k] >= (unsigned)n_areas || (unsigned)ato[k] >= (unsigned)n_areas)
            Rf_error("Invalid transition index");
        int tp = kind[k];
        float v = 0.0f;
        if (tp == 0)      v = (float)dmat[(size_t)ato[k] * (size_t)n_areas + (size_t)afrom[k]];
        else if (tp == 1) v = (float)elist[afrom[k]];
        else              v = (float)amat[(size_t)ato[k] * (size_t)n_areas + (size_t)afrom[k]];
        float prev = (float)Q[(size_t)j * s_sz + (size_t)i];
        Q[(size_t)j * s_sz + (size_t)i] = (double)(prev + v);
    }

    if (normalize) {
        const float zero_14_prec = 1e-15f;
        for (int i = 0; i < S; i++) {
            float rsum = 0.0f;
            for (int j = 0; j < S; j++) {
                if (j != i) rsum = rsum + (float)Q[(size_t)j * s_sz + (size_t)i];
            }
            Q[(size_t)i * s_sz + (size_t)i] = (rsum < zero_14_prec) ? 0.0 : (double)(-1.0f * rsum);
        }
    }

    UNPROTECT(1);
    return R_Q;
}

/*
 * Fast C99 4-basis linear COO assembly with exact cladoRcpp float32 weight rounding.
 */
SEXP az_biogeobears_assemble_coo_c(SEXP R_n_clado,
                        SEXP R_y_anc, SEXP R_y_l, SEXP R_y_r, SEXP R_y_w, SEXP R_y_scale,
                        SEXP R_s_anc, SEXP R_s_l, SEXP R_s_r, SEXP R_s_w, SEXP R_s_scale,
                        SEXP R_v_anc, SEXP R_v_l, SEXP R_v_r, SEXP R_v_w, SEXP R_v_scale,
                        SEXP R_j_anc, SEXP R_j_l, SEXP R_j_r, SEXP R_j_w, SEXP R_j_scale) {
    const int n_clado = Rf_asInteger(R_n_clado);
    const float min_p = 1e-30f;
    const float sc[4] = {
        (float)Rf_asReal(R_y_scale),
        (float)Rf_asReal(R_s_scale),
        (float)Rf_asReal(R_v_scale),
        (float)Rf_asReal(R_j_scale)
    };
    SEXP anc_s[4] = { R_y_anc, R_s_anc, R_v_anc, R_j_anc };
    SEXP l_s[4]   = { R_y_l,   R_s_l,   R_v_l,   R_j_l };
    SEXP r_s[4]   = { R_y_r,   R_s_r,   R_v_r,   R_j_r };
    SEXP w_s[4]   = { R_y_w,   R_s_w,   R_v_w,   R_j_w };

    int total = 0;
    if (n_clado <= 0) Rf_error("Invalid cladogenesis state count");
    for (int b = 0; b < 4; b++) {
        if (!R_FINITE(sc[b])) Rf_error("Invalid cladogenesis scale");
        if (fabsf(sc[b]) <= min_p) continue;
        int n = Rf_length(anc_s[b]);
        if (Rf_length(l_s[b]) != n || Rf_length(r_s[b]) != n ||
            XLENGTH(w_s[b]) != (R_xlen_t)n * (b == 3 ? 2 : 1) || n > INT_MAX - total)
            Rf_error("Invalid cladogenesis basis dimensions");
        total += n;
    }

    SEXP R_out = PROTECT(Rf_allocVector(VECSXP, 5));
    SEXP R_anc = PROTECT(Rf_allocVector(INTSXP, total));
    SEXP R_l   = PROTECT(Rf_allocVector(INTSXP, total));
    SEXP R_r   = PROTECT(Rf_allocVector(INTSXP, total));
    SEXP R_w   = PROTECT(Rf_allocVector(REALSXP, total));
    SEXP R_rs  = PROTECT(Rf_allocVector(REALSXP, n_clado));

    int *o_anc = INTEGER(R_anc);
    int *o_l   = INTEGER(R_l);
    int *o_r   = INTEGER(R_r);
    double *o_w  = REAL(R_w);
    double *o_rs = REAL(R_rs);
    memset(o_rs, 0, (size_t)n_clado * sizeof(double));

    int pos = 0;
    for (int b = 0; b < 4; b++) {
        if (fabsf(sc[b]) <= min_p) continue;
        int nb = Rf_length(anc_s[b]);
        if (nb <= 0) continue;
        const int *ba = INTEGER(anc_s[b]);
        const int *bl = INTEGER(l_s[b]);
        const int *br = INTEGER(r_s[b]);
        const double *bw = REAL(w_s[b]);
        float fs = sc[b];
        for (int k = 0; k < nb; k++) {
            int a = ba[k];
            if ((unsigned)a >= (unsigned)n_clado || (unsigned)bl[k] >= (unsigned)n_clado ||
                (unsigned)br[k] >= (unsigned)n_clado)
                Rf_error("Invalid cladogenesis basis index");
            /* cladoRcpp takes a float scale, double maxent and, for jumps,
               a float distance average. Round only the completed product. */
            double product = fs * bw[k];
            if (b == 3) product *= bw[(size_t)nb + k];
            float wf = (float)product;
            if (!(fabsf(wf) > min_p)) continue;
            o_anc[pos] = a;
            o_l[pos]   = bl[k];
            o_r[pos]   = br[k];
            o_w[pos] = wf;
            o_rs[a] += wf;
            pos++;
        }
    }

    SET_VECTOR_ELT(R_out, 0, pos == total ? R_anc : Rf_lengthgets(R_anc, pos));
    SET_VECTOR_ELT(R_out, 1, pos == total ? R_l : Rf_lengthgets(R_l, pos));
    SET_VECTOR_ELT(R_out, 2, pos == total ? R_r : Rf_lengthgets(R_r, pos));
    SET_VECTOR_ELT(R_out, 3, pos == total ? R_w : Rf_lengthgets(R_w, pos));
    SET_VECTOR_ELT(R_out, 4, R_rs);
    UNPROTECT(6);
    return R_out;
}
