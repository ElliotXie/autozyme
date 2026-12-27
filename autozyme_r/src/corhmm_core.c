/* corHMM 2.10.5 pruning and ancestral reconstruction.
 * Persistent per-tree workspace, LAPACK eigensystems and Pade fallback.
 * Entry points are registered through corhmm.cpp.
 */
#ifdef _WIN32
# define WIN32_LEAN_AND_MEAN
# include <windows.h>
#endif
#include <limits.h>
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Complex.h>
#include <R_ext/BLAS.h>
#include <R_ext/Lapack.h>
#include <R_ext/Applic.h>
#include <R_ext/Linpack.h>
#include <R_ext/Rdynload.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) && !defined(__clang__)
# pragma GCC optimize("no-tree-vectorize")
# pragma GCC optimize("fp-contract=off")
#elif defined(__clang__)
# pragma clang fp contract(off)
#endif

#ifdef _OPENMP
# include <omp.h>
#endif

#ifndef FCONE
# define FCONE
#endif

/* -------------------------------------------------------------------------
 * Helpers: 80-bit long double sums (matching R summary.c::rsum)
 * ------------------------------------------------------------------------- */
/* On Windows another package dependency may link libopenblas ahead of
 * R's own DLLs. Even last-bit changes alter the subplex trajectory.
 * Resolve the same routines as R, once on the calling thread. */
#ifdef _WIN32
#define AZ_LA(name) az_corhmm_ ## name
#define AZ_DECLARE(name) static __typeof__(&F77_CALL(name)) AZ_LA(name)
AZ_DECLARE(dgemm);
AZ_DECLARE(dlange);
AZ_DECLARE(dgetrf);
AZ_DECLARE(dgecon);
AZ_DECLARE(dgetrs);
AZ_DECLARE(dsyevr);
AZ_DECLARE(dgeev);
AZ_DECLARE(zlange);
AZ_DECLARE(zgetrf);
AZ_DECLARE(zgecon);
AZ_DECLARE(zgetrs);
AZ_DECLARE(dgemv);
AZ_DECLARE(zgemv);
AZ_DECLARE(dgeqp3);
AZ_DECLARE(dormqr);
AZ_DECLARE(dgetri);
AZ_DECLARE(zgetri);

static int az_corhmm_bind(void) {
    static int ready = 0;
    if (ready) return 1;
    HMODULE blas = GetModuleHandleW(L"Rblas.dll");
    HMODULE lapack = GetModuleHandleW(L"Rlapack.dll");
    if (!blas || !lapack) return 0;
#define AZ_BIND(lib, name) do { \
    AZ_LA(name) = (__typeof__(AZ_LA(name)))(void *)GetProcAddress(lib, #name "_"); \
    if (!AZ_LA(name)) return 0; \
} while (0)
    AZ_BIND(blas, dgemm);
    AZ_BIND(lapack, dlange);
    AZ_BIND(lapack, dgetrf);
    AZ_BIND(lapack, dgecon);
    AZ_BIND(lapack, dgetrs);
    AZ_BIND(lapack, dsyevr);
    AZ_BIND(lapack, dgeev);
    AZ_BIND(lapack, zlange);
    AZ_BIND(lapack, zgetrf);
    AZ_BIND(lapack, zgecon);
    AZ_BIND(lapack, zgetrs);
    AZ_BIND(blas, dgemv);
    AZ_BIND(blas, zgemv);
    AZ_BIND(lapack, dgeqp3);
    AZ_BIND(lapack, dormqr);
    AZ_BIND(lapack, dgetri);
    AZ_BIND(lapack, zgetri);
#undef AZ_BIND
    ready = 1;
    return 1;
}
#else
#define AZ_LA(name) F77_CALL(name)
#endif

/* Only called from serial likelihood code, never from Padé workers. */
static double az_corhmm_log(double x) {
    if (x < 0) Rf_warning("NaNs produced");
    return log(x);
}

static inline double az_sum_ld(const double *x, int n) {
    long double s = 0.0L;
    for (int i = 0; i < n; ++i) s += (long double)x[i];
    return (double)s;
}

static inline double az_sum_log_ld(const double *x, int n) {
    long double s = 0.0L;
    for (int i = 0; i < n; ++i) {
        if (x[i] < 0.0) Rf_warning("NaNs produced");
        if (x[i] < 0.0 || ISNAN(x[i])) return NA_REAL;
        s += (long double)log(x[i]);
    }
    return (double)s;
}

/* -------------------------------------------------------------------------
 * Higham (2005) / Ward (1977) scaling-and-squaring Pade(13) matrix exponential
 * for small-to-medium dense K x K col-major matrices.
 * Uses LAPACK dgetrf + dgecon + dgetrs with conditioning guard.
 * Returns 1 on success (finite result), 0 on failure / singular denominator.
 *
 * Caller provides scratch buffer `work` of size >= 7*K*K + 4*K doubles and
 * `iwork` of size >= 2*K ints (all stack/heap thread-local, OpenMP-safe).
 * ------------------------------------------------------------------------- */
static int az_expm_pade13(
    int K,
    const double *A,
    double scale_t,
    double *Out,
    double *work,
    int *iwork
) {
    const size_t KK = (size_t)K * (size_t)K;
    double *B   = work;
    double *B2  = B   + KK;
    double *B4  = B2  + KK;
    double *B6  = B4  + KK;
    double *U   = B6  + KK;
    double *V   = U   + KK;
    double *Tmp = V   + KK;
    double *dcon_work = Tmp + KK; /* size >= 4*K */
    int *ipiv = iwork;
    int *icon_work = iwork + K;

    /* Scale B = scale_t * A and compute 1-norm ||B||_1 */
    double norm1 = 0.0;
    for (int j = 0; j < K; ++j) {
        double col_sum = 0.0;
        const size_t col_off = (size_t)j * (size_t)K;
        for (int i = 0; i < K; ++i) {
            double v = A[col_off + (size_t)i] * scale_t;
            if (!R_FINITE(v)) return 0;
            B[col_off + (size_t)i] = v;
            col_sum += fabs(v);
        }
        if (col_sum > norm1) norm1 = col_sum;
    }

    if (norm1 == 0.0) {
        memset(Out, 0, KK * sizeof(double));
        for (int i = 0; i < K; ++i) Out[(size_t)i * (size_t)(K + 1)] = 1.0;
        return 1;
    }

    /* Higham (2005) Table 2.3 theta_13 = 5.371920351148152 */
    const double theta13 = 5.371920351148152;
    int s = 0;
    if (norm1 > theta13) {
        double ratio = norm1 / theta13;
        int e = (int)ceil(log(ratio) / log(2.0));
        if (e < 0) e = 0;
        if (e > 60) return 0; /* extreme overflow guard */
        s = e;
        double inv_pow2 = ldexp(1.0, -s);
        for (size_t idx = 0; idx < KK; ++idx) B[idx] *= inv_pow2;
    }

    /* Pade(13) coefficients b_0..b_13 */
    static const double b[14] = {
        64764752532480000.0,
        32382376266240000.0,
        7771770303897600.0,
        1187353796428800.0,
        129060195264000.0,
        10559470521600.0,
        670442572800.0,
        33522128640.0,
        1323241920.0,
        40840800.0,
        960960.0,
        16380.0,
        182.0,
        1.0
    };

    const double one = 1.0, zero = 0.0;
    AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, B,  &K, B,  &K, &zero, B2, &K FCONE FCONE);
    AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, B2, &K, B2, &K, &zero, B4, &K FCONE FCONE);
    AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, B2, &K, B4, &K, &zero, B6, &K FCONE FCONE);

    /* Tmp = b13*B6 + b11*B4 + b9*B2 */
    for (size_t idx = 0; idx < KK; ++idx) {
        Tmp[idx] = b[13] * B6[idx] + b[11] * B4[idx] + b[9] * B2[idx];
    }
    /* U = B6 * Tmp + b7*B6 + b5*B4 + b3*B2 + b1*I */
    AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, B6, &K, Tmp, &K, &zero, U, &K FCONE FCONE);
    for (size_t idx = 0; idx < KK; ++idx) {
        U[idx] += b[7] * B6[idx] + b[5] * B4[idx] + b[3] * B2[idx];
    }
    for (int i = 0; i < K; ++i) U[(size_t)i * (size_t)(K + 1)] += b[1];
    /* U = B * U */
    AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, B, &K, U, &K, &zero, Tmp, &K FCONE FCONE);
    memcpy(U, Tmp, KK * sizeof(double));

    /* Tmp = b12*B6 + b10*B4 + b8*B2 */
    for (size_t idx = 0; idx < KK; ++idx) {
        Tmp[idx] = b[12] * B6[idx] + b[10] * B4[idx] + b[8] * B2[idx];
    }
    /* V = B6 * Tmp + b6*B6 + b4*B4 + b2*B2 + b0*I */
    AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, B6, &K, Tmp, &K, &zero, V, &K FCONE FCONE);
    for (size_t idx = 0; idx < KK; ++idx) {
        V[idx] += b[6] * B6[idx] + b[4] * B4[idx] + b[2] * B2[idx];
    }
    for (int i = 0; i < K; ++i) V[(size_t)i * (size_t)(K + 1)] += b[0];

    /* Solve (V - U) * Out = (V + U) */
    for (size_t idx = 0; idx < KK; ++idx) {
        double vi = V[idx], ui = U[idx];
        Tmp[idx] = vi - ui;
        Out[idx] = vi + ui;
    }

    /* Compute 1-norm of (V - U) for dgecon conditioning check */
    double anorm = AZ_LA(dlange)("1", &K, &K, Tmp, &K, dcon_work FCONE);
    if (!R_FINITE(anorm) || anorm == 0.0) return 0;

    int info = 0;
    AZ_LA(dgetrf)(&K, &K, Tmp, &K, ipiv, &info);
    if (info != 0) return 0;

    double rcond = 0.0;
    AZ_LA(dgecon)("1", &K, Tmp, &K, &anorm, &rcond, dcon_work, icon_work, &info FCONE);
    if (info != 0 || !R_FINITE(rcond) || rcond < 1e-14) return 0;

    AZ_LA(dgetrs)("N", &K, &K, Tmp, &K, ipiv, Out, &K, &info FCONE);
    if (info != 0) return 0;

    /* Squaring phase: Out <- Out^(2^s) */
    for (int k = 0; k < s; ++k) {
        AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, Out, &K, Out, &K, &zero, Tmp, &K FCONE FCONE);
        memcpy(Out, Tmp, KK * sizeof(double));
    }

    for (size_t idx = 0; idx < KK; ++idx) {
        if (!R_FINITE(Out[idx])) return 0;
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * Exact MASS::Null(Q) via R's LINPACK dqrdc2 + dqrqy (bit-for-bit identical
 * to base::qr(Q, tol = 1e-7) -> qr.Q(tmp, complete = TRUE)[, -(1:rank)]).
 * Returns nullity = K - rank. When nullity == 1, writes normalized stationary
 * distribution pi to `out_pi`.
 * ------------------------------------------------------------------------- */
static int az_null_space_1d(
    int K,
    const double *Q,
    double *out_pi,
    double *q_copy,
    int *jpvt,
    double *tau,
    double *work,
    int lwork
) {
    (void)lwork;
    const size_t KK = (size_t)K * (size_t)K;
    memcpy(q_copy, Q, KK * sizeof(double));
    for (int i = 0; i < K; ++i) jpvt[i] = i + 1;

    double tol = 1e-7;
    int k_rank = 0;
    int K_mut = K;
    F77_CALL(dqrdc2)(q_copy, &K_mut, &K_mut, &K_mut, &tol, &k_rank, tau, jpvt, work);

    int nullity = K - k_rank;
    if (nullity != 1) return nullity;

    /* Compute last column of complete Q factor: Q_orth %*% e_{K-1} */
    double *y_vec = work; /* reuse work[0..K-1] */
    for (int i = 0; i < K; ++i) y_vec[i] = 0.0;
    y_vec[K - 1] = 1.0;
    int one_i = 1;
    F77_CALL(dqrqy)(q_copy, &K_mut, &k_rank, tau, y_vec, &one_i, out_pi);

    double s = az_sum_ld(out_pi, K);
    if (!R_FINITE(s) || s == 0.0) return -1;
    for (int i = 0; i < K; ++i) out_pi[i] /= s;
    return 1;
}

/* -------------------------------------------------------------------------
 * Persistent corHMM pruning context (ExternalPtr)
 * ------------------------------------------------------------------------- */
typedef struct {
    int nb_tip;
    int nb_node;
    int n_total;
    int K;
    int n_edges;
    int rate_cat;
    int n_obs;
    int np;
    int n_uniq;
    int n_tip_pat;
    int has_fixed_nodes;
    int set_fog;
    int n_fog_uniq;

    /* Topology (pruningwise CSR) */
    int    *anc;          /* [nb_node], 0-based node id */
    int    *des_off;      /* [nb_node + 1] */
    int    *des_node;     /* [n_edges], 0-based node id */
    int    *des_uidx;     /* [n_edges], 0-based unique branch-length index */
    double *des_blen;     /* [n_edges] */
    double *u_el;         /* [n_uniq] */

    /* Parent lookup (for ancRECON up-pass & O(N) tip marginals) */
    int    *edge_parent;  /* [n_edges], 0-based */
    int    *edge_child;   /* [n_edges], 0-based */
    int    *parent_edge;  /* [n_total], edge index into edge_parent/child, -1 for root */
    int    *anc_pos;      /* [n_total], index in anc[0..nb_node-1] or -1 for tips */

    /* Model structure */
    int    *rate_idx;     /* [K*K], 0..np-1 or -1 for 0/diagonal */
    int    *node_fixed;   /* [nb_node], -1 or 0..n_obs-1 */
    int    *fog_vec;      /* [K], 0-based fog param index or -1 */

    /* Tip likelihoods & unique tip patterns */
    double *liks_tip;     /* [nb_tip * K], row-major: tip i at i*K */
    double *liks_tip_work;/* [nb_tip * K], used when set_fog == 1 */
    double *u_tip_pat;    /* [n_tip_pat * K], row-major */
    int    *tip_pat_id;   /* [nb_tip], 0..n_tip_pat-1 */

    /* Scratch matrices & vectors (all reused across dev calls) */
    double *Q;            /* [K*K] col-major */
    double *test_mat;     /* [K*K] col-major */
    double *V;            /* [K*K] real eigenvectors */
    double *Vi;           /* [K*K] real inverse eigenvectors */
    double *wr;           /* [K] */
    double *wi;           /* [K] */
    Rcomplex *Vz;         /* [K*K] complex eigenvectors */
    Rcomplex *Viz;        /* [K*K] complex inverse eigenvectors */
    Rcomplex *zlu;        /* [K*K] complex LU scratch */

    double *exp_r;        /* [n_uniq * K] */
    double *exp_i;        /* [n_uniq * K] */
    double *Vi_tip_r;     /* [n_tip_pat * K] */
    double *Vi_tip_i;     /* [n_tip_pat * K] */
    double *P_uniq;       /* [n_uniq * K * K], lazily allocated on Pade fallback */

    double *liks_int;     /* [nb_node * K], row-major */
    double *comp;         /* [nb_node] */
    double *v_tmp;        /* [K] */
    double *w_tmp;        /* [K] */
    double *zr_tmp;       /* [K] */
    double *zi_tmp;       /* [K] */
    double *root_p_buf;   /* [K] */
    double *rate01_buf;   /* [2 * rate_cat], original and sorted */
    double *p_exp_buf;    /* [np + n_fog_uniq + 1] */
    double *tip_fog_buf;  /* [K] */

    /* LAPACK workspaces */
    int     lwork_d;
    int     liwork_d;
    int     lwork_z;
    double *dwork;        /* sized >= max(lwork_d, 7*K*K + 4*K) */
    int    *iwork;        /* sized >= max(liwork_d, 2*K) */
    double *q_copy;       /* [K*K] */
    double *tau;          /* [K] */
    int    *jpvt;         /* [K] */
    Rcomplex *zwork;      /* [lwork_z] */
    double *rwork_z;      /* [2*K] */
    int    *isuppz;       /* [2*K] */
} az_corhmm_ctx;

static void az_corhmm_ctx_free(az_corhmm_ctx *ctx) {
    if (!ctx) return;
    free(ctx->anc);
    free(ctx->des_off);
    free(ctx->des_node);
    free(ctx->des_uidx);
    free(ctx->des_blen);
    free(ctx->u_el);
    free(ctx->edge_parent);
    free(ctx->edge_child);
    free(ctx->parent_edge);
    free(ctx->anc_pos);
    free(ctx->rate_idx);
    free(ctx->node_fixed);
    free(ctx->fog_vec);
    free(ctx->liks_tip);
    free(ctx->liks_tip_work);
    free(ctx->u_tip_pat);
    free(ctx->tip_pat_id);
    free(ctx->Q);
    free(ctx->test_mat);
    free(ctx->V);
    free(ctx->Vi);
    free(ctx->wr);
    free(ctx->wi);
    free(ctx->Vz);
    free(ctx->Viz);
    free(ctx->zlu);
    free(ctx->exp_r);
    free(ctx->exp_i);
    free(ctx->Vi_tip_r);
    free(ctx->Vi_tip_i);
    free(ctx->P_uniq);
    free(ctx->liks_int);
    free(ctx->comp);
    free(ctx->v_tmp);
    free(ctx->w_tmp);
    free(ctx->zr_tmp);
    free(ctx->zi_tmp);
    free(ctx->root_p_buf);
    free(ctx->rate01_buf);
    free(ctx->p_exp_buf);
    free(ctx->tip_fog_buf);
    free(ctx->dwork);
    free(ctx->iwork);
    free(ctx->q_copy);
    free(ctx->tau);
    free(ctx->jpvt);
    free(ctx->zwork);
    free(ctx->rwork_z);
    free(ctx->isuppz);
    free(ctx);
}

static void az_corhmm_ctx_finalizer(SEXP ext) {
    az_corhmm_ctx *ctx = (az_corhmm_ctx *)R_ExternalPtrAddr(ext);
    if (ctx) {
        az_corhmm_ctx_free(ctx);
        R_ClearExternalPtr(ext);
    }
}

/* -------------------------------------------------------------------------
 * Q decomposition mode:
 *   0 = failed / fallback to unique-branch Pade(13)
 *   1 = real eigen (V, Vi, wr)
 *   2 = complex eigen (Vz, Viz, wr, wi)
 * ------------------------------------------------------------------------- */
static int az_decompose_Q(
    az_corhmm_ctx *ctx,
    const double *Q,
    const double *ref_expm, /* NULL to skip cross-check */
    double tol_resid,
    double tol_ref
) {
    int K = ctx->K;
    const size_t KK = (size_t)K * (size_t)K;
    const double one = 1.0, zero = 0.0;

    /* Check exact symmetry of Q */
    int is_sym = 1;
    double q_max = 1.0;
    for (int j = 0; j < K; ++j) {
        for (int i = 0; i < K; ++i) {
            double v = Q[(size_t)j * (size_t)K + (size_t)i];
            double av = fabs(v);
            if (av > q_max) q_max = av;
            if (i > j && v != Q[(size_t)i * (size_t)K + (size_t)j]) {
                is_sym = 0;
            }
        }
    }

    if (is_sym) {
        memcpy(ctx->q_copy, Q, KK * sizeof(double));
        int m_found = 0, info = 0;
        double vl = 0.0, vu = 0.0, abstol = 0.0;
        int il = 0, iu = 0;
        AZ_LA(dsyevr)("V", "A", "L", &K, ctx->q_copy, &K,
                         &vl, &vu, &il, &iu, &abstol,
                         &m_found, ctx->wr, ctx->V, &K, ctx->isuppz,
                         ctx->dwork, &ctx->lwork_d, ctx->iwork, &ctx->liwork_d,
                         &info FCONE FCONE FCONE);
        if (info == 0 && m_found == K) {
            /* Reverse dsyevr ascending order -> R eigen(symmetric=TRUE) descending order */
            for (int i = 0; i < K / 2; ++i) {
                int j = K - 1 - i;
                double tw = ctx->wr[i]; ctx->wr[i] = ctx->wr[j]; ctx->wr[j] = tw;
                double *ci = ctx->V + (size_t)i * (size_t)K;
                double *cj = ctx->V + (size_t)j * (size_t)K;
                for (int r = 0; r < K; ++r) {
                    double tv = ci[r]; ci[r] = cj[r]; cj[r] = tv;
                }
            }
            for (int k = 0; k < K; ++k) ctx->wi[k] = 0.0;
            /* Compute Vi = solve(V) via dgetrf + dgetrs(I) matching R solve(ev$vectors) */
            memcpy(ctx->q_copy, ctx->V, KK * sizeof(double));
            int sinfo = 0;
            AZ_LA(dgetrf)(&K, &K, ctx->q_copy, &K, ctx->iwork, &sinfo);
            if (sinfo == 0) {
                memset(ctx->Vi, 0, KK * sizeof(double));
                for (int i = 0; i < K; ++i) ctx->Vi[(size_t)i * (size_t)(K + 1)] = 1.0;
                AZ_LA(dgetrs)("N", &K, &K, ctx->q_copy, &K, ctx->iwork, ctx->Vi, &K, &sinfo FCONE);
            }
            if (sinfo != 0) {
                /* Fallback to V^T if dgetrf somehow failed */
                for (int j = 0; j < K; ++j)
                    for (int i = 0; i < K; ++i)
                        ctx->Vi[(size_t)j * (size_t)K + (size_t)i] = ctx->V[(size_t)i * (size_t)K + (size_t)j];
            }
            /* Residual check ||V * diag(wr) * Vi - Q||_max */
            double *tmp1 = ctx->dwork;
            double *tmp2 = ctx->dwork + KK;
            for (int j = 0; j < K; ++j) {
                for (int i = 0; i < K; ++i) {
                    tmp1[(size_t)j * (size_t)K + (size_t)i] =
                        ctx->wr[i] * ctx->Vi[(size_t)j * (size_t)K + (size_t)i];
                }
            }
            AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, ctx->V, &K, tmp1, &K, &zero, tmp2, &K FCONE FCONE);
            double max_res = 0.0;
            for (size_t idx = 0; idx < KK; ++idx) {
                double d = fabs(tmp2[idx] - Q[idx]);
                if (!R_FINITE(d)) { max_res = 1e300; break; }
                if (d > max_res) max_res = d;
            }
            if (max_res <= tol_resid * q_max) {
                if (!ref_expm) return 1;
                int fin = 1;
                for (int j = 0; j < K; ++j) {
                    for (int i = 0; i < K; ++i) {
                        double ew = exp(ctx->wr[i]);
                        if (!R_FINITE(ew)) { fin = 0; break; }
                        tmp1[(size_t)j * (size_t)K + (size_t)i] =
                            ew * ctx->Vi[(size_t)j * (size_t)K + (size_t)i];
                    }
                    if (!fin) break;
                }
                if (fin) {
                    AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, ctx->V, &K, tmp1, &K, &zero, tmp2, &K FCONE FCONE);
                    double max_diff = 0.0;
                    for (size_t idx = 0; idx < KK; ++idx) {
                        double d = fabs(tmp2[idx] - ref_expm[idx]);
                        if (!R_FINITE(d)) { max_diff = 1e300; break; }
                        if (d > max_diff) max_diff = d;
                    }
                    if (max_diff <= tol_ref) return 1;
                }
            }
        }
    }

    /* General asymmetric eigendecomposition via dgeev */
    memcpy(ctx->q_copy, Q, KK * sizeof(double));
    int info = 0;
    double vl_dum = 0.0;
    int ldvl = 1;
    AZ_LA(dgeev)("N", "V", &K, ctx->q_copy, &K,
                    ctx->wr, ctx->wi, &vl_dum, &ldvl, ctx->V, &K,
                    ctx->dwork, &ctx->lwork_d, &info FCONE FCONE);
    if (info != 0) return 0;

    int has_complex = 0;
    for (int k = 0; k < K; ++k) {
        if (!R_FINITE(ctx->wr[k]) || !R_FINITE(ctx->wi[k])) return 0;
        if (ctx->wi[k] != 0.0) has_complex = 1;
    }

    if (!has_complex) {
        if (K > 256) return 0;
        /* Stable sort real eigenvalues/eigenvectors by decreasing |wr| (Mod(lambda)),
         * matching R src/modules/lapack/Lapack.c::La_rg for symmetric=FALSE! */
        for (int i = 1; i < K; ++i) {
            double key_w = ctx->wr[i];
            double key_m = fabs(key_w);
            double col_buf[256];
            memcpy(col_buf, ctx->V + (size_t)i * (size_t)K, (size_t)K * sizeof(double));
            int p = i - 1;
            while (p >= 0 && fabs(ctx->wr[p]) < key_m) {
                ctx->wr[p + 1] = ctx->wr[p];
                memcpy(ctx->V + (size_t)(p + 1) * (size_t)K,
                       ctx->V + (size_t)p * (size_t)K, (size_t)K * sizeof(double));
                p--;
            }
            ctx->wr[p + 1] = key_w;
            memcpy(ctx->V + (size_t)(p + 1) * (size_t)K, col_buf, (size_t)K * sizeof(double));
        }
        /* Invert real V with dgetrf + dgecon (matching R solve() tol = DBL_EPSILON) + dgetrs(I) */
        memcpy(ctx->q_copy, ctx->V, KK * sizeof(double));
        double anorm = AZ_LA(dlange)("1", &K, &K, ctx->q_copy, &K, ctx->dwork FCONE);
        if (!R_FINITE(anorm) || anorm == 0.0) return 0;
        AZ_LA(dgetrf)(&K, &K, ctx->q_copy, &K, ctx->iwork, &info);
        if (info != 0) return 0;
        double rcond = 0.0;
        AZ_LA(dgecon)("1", &K, ctx->q_copy, &K, &anorm, &rcond,
                         ctx->dwork, ctx->iwork + K, &info FCONE);
        if (info != 0 || !R_FINITE(rcond) || rcond < DBL_EPSILON) return 0;
        memset(ctx->Vi, 0, KK * sizeof(double));
        for (int i = 0; i < K; ++i) ctx->Vi[(size_t)i * (size_t)(K + 1)] = 1.0;
        AZ_LA(dgetrs)("N", &K, &K, ctx->q_copy, &K, ctx->iwork, ctx->Vi, &K, &info FCONE);
        if (info != 0) return 0;

        double *tmp1 = ctx->dwork;
        double *tmp2 = ctx->dwork + KK;
        for (int j = 0; j < K; ++j) {
            for (int i = 0; i < K; ++i) {
                tmp1[(size_t)j * (size_t)K + (size_t)i] =
                    ctx->wr[i] * ctx->Vi[(size_t)j * (size_t)K + (size_t)i];
            }
        }
        AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, ctx->V, &K, tmp1, &K, &zero, tmp2, &K FCONE FCONE);
        double max_res = 0.0;
        for (size_t idx = 0; idx < KK; ++idx) {
            double d = fabs(tmp2[idx] - Q[idx]);
            if (!R_FINITE(d)) return 0;
            if (d > max_res) max_res = d;
        }
        if (max_res > tol_resid * q_max) return 0;

        if (ref_expm) {
            for (int j = 0; j < K; ++j) {
                for (int i = 0; i < K; ++i) {
                    double ew = exp(ctx->wr[i]);
                    if (!R_FINITE(ew)) return 0;
                    tmp1[(size_t)j * (size_t)K + (size_t)i] =
                        ew * ctx->Vi[(size_t)j * (size_t)K + (size_t)i];
                }
            }
            AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, ctx->V, &K, tmp1, &K, &zero, tmp2, &K FCONE FCONE);
            double max_diff = 0.0;
            for (size_t idx = 0; idx < KK; ++idx) {
                double d = fabs(tmp2[idx] - ref_expm[idx]);
                if (!R_FINITE(d)) return 0;
                if (d > max_diff) max_diff = d;
            }
            if (max_diff > tol_ref) return 0;
        }
        return 1;
    }

    /* Complex conjugate eigenvectors from LAPACK dgeev */
    int j = 0;
    while (j < K) {
        if (ctx->wi[j] == 0.0) {
            for (int i = 0; i < K; ++i) {
                ctx->Vz[(size_t)j * (size_t)K + (size_t)i].r = ctx->V[(size_t)j * (size_t)K + (size_t)i];
                ctx->Vz[(size_t)j * (size_t)K + (size_t)i].i = 0.0;
            }
            j += 1;
        } else if (j + 1 < K) {
            for (int i = 0; i < K; ++i) {
                double vr = ctx->V[(size_t)j * (size_t)K + (size_t)i];
                double vi = ctx->V[(size_t)(j + 1) * (size_t)K + (size_t)i];
                ctx->Vz[(size_t)j * (size_t)K + (size_t)i].r = vr;
                ctx->Vz[(size_t)j * (size_t)K + (size_t)i].i = vi;
                ctx->Vz[(size_t)(j + 1) * (size_t)K + (size_t)i].r = vr;
                ctx->Vz[(size_t)(j + 1) * (size_t)K + (size_t)i].i = -vi;
            }
            j += 2;
        } else {
            return 0;
        }
    }

    /* Stable sort complex eigenvalues/eigenvectors by decreasing Mod(lambda)
     * (matching R src/modules/lapack/Lapack.c::La_rg) */
    if (K > 256) return 0;
    for (int i = 1; i < K; ++i) {
        double key_r = ctx->wr[i], key_i = ctx->wi[i];
        double key_m = hypot(key_r, key_i);
        Rcomplex col_buf[256];
        memcpy(col_buf, ctx->Vz + (size_t)i * (size_t)K, (size_t)K * sizeof(Rcomplex));
        int p = i - 1;
        while (p >= 0 && hypot(ctx->wr[p], ctx->wi[p]) < key_m) {
            ctx->wr[p + 1] = ctx->wr[p];
            ctx->wi[p + 1] = ctx->wi[p];
            memcpy(ctx->Vz + (size_t)(p + 1) * (size_t)K,
                   ctx->Vz + (size_t)p * (size_t)K, (size_t)K * sizeof(Rcomplex));
            p--;
        }
        ctx->wr[p + 1] = key_r;
        ctx->wi[p + 1] = key_i;
        memcpy(ctx->Vz + (size_t)(p + 1) * (size_t)K, col_buf, (size_t)K * sizeof(Rcomplex));
    }

    /* Invert complex Vz with zgetrf + zgecon (matching R solve() tol = DBL_EPSILON) + zgetrs(I) */
    memcpy(ctx->zlu, ctx->Vz, KK * sizeof(Rcomplex));
    double anorm = AZ_LA(zlange)("1", &K, &K, ctx->zlu, &K, ctx->rwork_z FCONE);
    if (!R_FINITE(anorm) || anorm == 0.0) return 0;
    AZ_LA(zgetrf)(&K, &K, ctx->zlu, &K, ctx->iwork, &info);
    if (info != 0) return 0;
    double rcond = 0.0;
    AZ_LA(zgecon)("1", &K, ctx->zlu, &K, &anorm, &rcond,
                     ctx->zwork, ctx->rwork_z, &info FCONE);
    if (info != 0 || !R_FINITE(rcond) || rcond < DBL_EPSILON) return 0;
    memset(ctx->Viz, 0, KK * sizeof(Rcomplex));
    for (int i = 0; i < K; ++i) ctx->Viz[(size_t)i * (size_t)(K + 1)].r = 1.0;
    AZ_LA(zgetrs)("N", &K, &K, ctx->zlu, &K, ctx->iwork, ctx->Viz, &K, &info FCONE);
    if (info != 0) return 0;

    /* Residual check ||Vz * diag(lambda) * Viz - Q||_max */
    double max_res = 0.0;
    for (int col = 0; col < K; ++col) {
        for (int row = 0; row < K; ++row) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < K; ++k) {
                Rcomplex v_rk = ctx->Vz[(size_t)k * (size_t)K + (size_t)row];
                Rcomplex vi_kc = ctx->Viz[(size_t)col * (size_t)K + (size_t)k];
                double lr = ctx->wr[k], li = ctx->wi[k];
                /* t = lambda[k] * vi_kc */
                double tr = lr * vi_kc.r - li * vi_kc.i;
                double ti = lr * vi_kc.i + li * vi_kc.r;
                sr += v_rk.r * tr - v_rk.i * ti;
                si += v_rk.r * ti + v_rk.i * tr;
            }
            double dr = sr - Q[(size_t)col * (size_t)K + (size_t)row];
            double d = hypot(dr, si);
            if (!R_FINITE(d)) return 0;
            if (d > max_res) max_res = d;
        }
    }
    if (max_res > tol_resid * q_max) return 0;

    if (ref_expm) {
        double max_diff = 0.0;
        for (int col = 0; col < K; ++col) {
            for (int row = 0; row < K; ++row) {
                double sr = 0.0;
                for (int k = 0; k < K; ++k) {
                    Rcomplex v_rk = ctx->Vz[(size_t)k * (size_t)K + (size_t)row];
                    Rcomplex vi_kc = ctx->Viz[(size_t)col * (size_t)K + (size_t)k];
                    double em = exp(ctx->wr[k]);
                    double er = em * cos(ctx->wi[k]);
                    double ei = em * sin(ctx->wi[k]);
                    double tr = er * vi_kc.r - ei * vi_kc.i;
                    double ti = er * vi_kc.i + ei * vi_kc.r;
                    sr += v_rk.r * tr - v_rk.i * ti;
                }
                double d = fabs(sr - ref_expm[(size_t)col * (size_t)K + (size_t)row]);
                if (!R_FINITE(d)) return 0;
                if (d > max_diff) max_diff = d;
            }
        }
        if (max_diff > tol_ref) return 0;
    }
    return 2;
}

/* -------------------------------------------------------------------------
 * Build unique-branch transition tables (eigen exp_r/exp_i OR Pade P_uniq).
 * Returns 1 on success, 0 on failure.
 * ------------------------------------------------------------------------- */
static int az_prepare_transitions(
    az_corhmm_ctx *ctx,
    const double *Q,
    int eig_mode,
    int n_threads
) {
    const int K = ctx->K;
    const int n_uniq = ctx->n_uniq;
    const size_t KK = (size_t)K * (size_t)K;

    if (eig_mode == 1) {
        for (int u = 0; u < n_uniq; ++u) {
            const double t = ctx->u_el[u];
            double *er = ctx->exp_r + (size_t)u * (size_t)K;
            for (int k = 0; k < K; ++k) {
                er[k] = exp(ctx->wr[k] * t);
            }
        }
        return 1;
    }
    if (eig_mode == 2) {
        for (int u = 0; u < n_uniq; ++u) {
            const double t = ctx->u_el[u];
            double *er = ctx->exp_r + (size_t)u * (size_t)K;
            double *ei = ctx->exp_i + (size_t)u * (size_t)K;
            for (int k = 0; k < K; ++k) {
                double em = exp(ctx->wr[k] * t);
                double ang = ctx->wi[k] * t;
                er[k] = em * cos(ang);
                ei[k] = em * sin(ang);
            }
        }
        return 1;
    }

    /* Fallback: unique-branch Pade(13) expm(Q * u_el[u]) */
    if (!ctx->P_uniq) {
        size_t total_sz = (size_t)n_uniq * KK;
        ctx->P_uniq = (double *)malloc(total_sz * sizeof(double));
        if (!ctx->P_uniq) return 0;
    }

    const size_t per_thr_d = 7 * KK + 4 * (size_t)K;
    const size_t per_thr_i = 2 * (size_t)K;
    const size_t per_thr_bytes = per_thr_d * sizeof(double) + per_thr_i * sizeof(int);

#ifdef _OPENMP
    int ok_all = 1;
    if (n_threads > 1 && n_uniq >= 64 && per_thr_bytes <= 8U * 1024U * 1024U) {
        #pragma omp parallel num_threads(n_threads) reduction(&:ok_all)
        {
            double *twork = (double *)malloc(per_thr_d * sizeof(double));
            int    *tiwork = (int *)malloc(per_thr_i * sizeof(int));
            /* All workers must reach the loop even on allocation failure. */
            if (!twork || !tiwork) ok_all = 0;
            #pragma omp for schedule(static)
            for (int u = 0; u < n_uniq; ++u) {
                if (!twork || !tiwork) continue;
                double *Pu = ctx->P_uniq + (size_t)u * KK;
                if (!az_expm_pade13(K, Q, ctx->u_el[u], Pu, twork, tiwork))
                    ok_all = 0;
            }
            free(twork);
            free(tiwork);
        }
        return ok_all;
    }
#else
    (void)n_threads;
    (void)per_thr_bytes;
#endif

    for (int u = 0; u < n_uniq; ++u) {
        double *Pu = ctx->P_uniq + (size_t)u * KK;
        if (!az_expm_pade13(K, Q, ctx->u_el[u], Pu, ctx->dwork, ctx->iwork)) {
            return 0;
        }
    }
    return 1;
}

/* Precompute Vi %*% tip_pat for all unique tip patterns using BLAS dgemv/zgemv */
static void az_precompute_vi_tips(az_corhmm_ctx *ctx, int eig_mode) {
    const int K = ctx->K;
    const int npat = ctx->n_tip_pat;
    const int one_i = 1;
    const double one_d = 1.0, zero_d = 0.0;
    if (eig_mode == 1) {
        for (int p = 0; p < npat; ++p) {
            const double *x = ctx->u_tip_pat + (size_t)p * (size_t)K;
            double *out = ctx->Vi_tip_r + (size_t)p * (size_t)K;
            AZ_LA(dgemv)("N", &K, &K, &one_d, ctx->Vi, &K, x, &one_i, &zero_d, out, &one_i FCONE);
        }
    } else if (eig_mode == 2) {
        const Rcomplex zone = {.r = 1.0, .i = 0.0}, zzero = {.r = 0.0, .i = 0.0};
        Rcomplex xz[256], oz[256];
        for (int p = 0; p < npat; ++p) {
            const double *x = ctx->u_tip_pat + (size_t)p * (size_t)K;
            double *or_ = ctx->Vi_tip_r + (size_t)p * (size_t)K;
            double *oi_ = ctx->Vi_tip_i + (size_t)p * (size_t)K;
            if (K <= 256) {
                for (int k = 0; k < K; ++k) { xz[k].r = x[k]; xz[k].i = 0.0; }
                AZ_LA(zgemv)("N", &K, &K, &zone, ctx->Viz, &K, xz, &one_i, &zzero, oz, &one_i FCONE);
                for (int k = 0; k < K; ++k) { or_[k] = oz[k].r; oi_[k] = oz[k].i; }
            } else {
                for (int k = 0; k < K; ++k) { or_[k] = 0.0; oi_[k] = 0.0; }
                for (int j = 0; j < K; ++j) {
                    double xj = x[j];
                    if (xj == 0.0) continue;
                    const Rcomplex *vi_col = ctx->Viz + (size_t)j * (size_t)K;
                    for (int k = 0; k < K; ++k) {
                        or_[k] += vi_col[k].r * xj;
                        oi_[k] += vi_col[k].i * xj;
                    }
                }
            }
        }
    }
}

/* Apply Pv(u_idx, x) -> w_out (length K), matching R 4.4 matprod (dgemv/zgemv) for 0-ULP parity */
static inline void az_apply_pv(
    const az_corhmm_ctx *ctx,
    int eig_mode,
    int uidx,
    const double *x,
    int precomp_tip_pat, /* >= 0 if Vi %*% x is precomputed in Vi_tip_{r,i}[precomp_tip_pat] */
    double *w_out
) {
    const int K = ctx->K;
    const int one_i = 1;
    const double one_d = 1.0, zero_d = 0.0;
    if (eig_mode == 1) {
        const double *er = ctx->exp_r + (size_t)uidx * (size_t)K;
        double *z = ctx->zr_tmp;
        if (precomp_tip_pat >= 0) {
            const double *vit = ctx->Vi_tip_r + (size_t)precomp_tip_pat * (size_t)K;
            for (int k = 0; k < K; ++k) z[k] = er[k] * vit[k];
        } else {
            AZ_LA(dgemv)("N", &K, &K, &one_d, ctx->Vi, &K, x, &one_i, &zero_d, z, &one_i FCONE);
            for (int k = 0; k < K; ++k) z[k] *= er[k];
        }
        AZ_LA(dgemv)("N", &K, &K, &one_d, ctx->V, &K, z, &one_i, &zero_d, w_out, &one_i FCONE);
    } else if (eig_mode == 2) {
        const double *er = ctx->exp_r + (size_t)uidx * (size_t)K;
        const double *ei = ctx->exp_i + (size_t)uidx * (size_t)K;
        if (K <= 256) {
            const Rcomplex zone = {.r = 1.0, .i = 0.0}, zzero = {.r = 0.0, .i = 0.0};
            Rcomplex z1[256], z2[256];
            if (precomp_tip_pat >= 0) {
                const double *vtr = ctx->Vi_tip_r + (size_t)precomp_tip_pat * (size_t)K;
                const double *vti = ctx->Vi_tip_i + (size_t)precomp_tip_pat * (size_t)K;
                for (int k = 0; k < K; ++k) {
                    z1[k].r = er[k] * vtr[k] - ei[k] * vti[k];
                    z1[k].i = er[k] * vti[k] + ei[k] * vtr[k];
                }
            } else {
                for (int k = 0; k < K; ++k) { z2[k].r = x[k]; z2[k].i = 0.0; }
                AZ_LA(zgemv)("N", &K, &K, &zone, ctx->Viz, &K, z2, &one_i, &zzero, z1, &one_i FCONE);
                for (int k = 0; k < K; ++k) {
                    const double tr = er[k] * z1[k].r - ei[k] * z1[k].i;
                    const double ti = er[k] * z1[k].i + ei[k] * z1[k].r;
                    z1[k].r = tr;
                    z1[k].i = ti;
                }
            }
            AZ_LA(zgemv)("N", &K, &K, &zone, ctx->Vz, &K, z1, &one_i, &zzero, z2, &one_i FCONE);
            for (int i = 0; i < K; ++i) w_out[i] = z2[i].r;
        } else {
            double *zr = ctx->zr_tmp;
            double *zi = ctx->zi_tmp;
            for (int k = 0; k < K; ++k) { zr[k] = 0.0; zi[k] = 0.0; }
            for (int j = 0; j < K; ++j) {
                const double xj = x[j];
                const Rcomplex *vi_col = ctx->Viz + (size_t)j * (size_t)K;
                for (int k = 0; k < K; ++k) {
                    zr[k] += vi_col[k].r * xj;
                    zi[k] += vi_col[k].i * xj;
                }
            }
            for (int k = 0; k < K; ++k) {
                const double tr = er[k] * zr[k] - ei[k] * zi[k];
                const double ti = er[k] * zi[k] + ei[k] * zr[k];
                zr[k] = tr;
                zi[k] = ti;
            }
            for (int i = 0; i < K; ++i) w_out[i] = 0.0;
            for (int k = 0; k < K; ++k) {
                const double zrk = zr[k], zik = zi[k];
                const Rcomplex *v_col = ctx->Vz + (size_t)k * (size_t)K;
                for (int i = 0; i < K; ++i) {
                    w_out[i] += v_col[i].r * zrk - v_col[i].i * zik;
                }
            }
        }
    } else {
        /* Pade fallback: P_uniq[uidx] %*% x via dgemv */
        const double *Pu = ctx->P_uniq + (size_t)uidx * (size_t)K * (size_t)K;
        AZ_LA(dgemv)("N", &K, &K, &one_d, Pu, &K, x, &one_i, &zero_d, w_out, &one_i FCONE);
    }
}

/* Apply Pv^T(u_idx, x) = P(t_u)^T %*% x = expm(t(Q) * t_u) %*% x -> w_out */
static inline void az_apply_pv_T(
    const az_corhmm_ctx *ctx,
    int eig_mode,
    int uidx,
    const double *x,
    double *w_out
) {
    /* Note: P(t) = V * diag(exp(lambda*t)) * Vi =>
     * P(t)^T * x = Vi^T * diag(exp(lambda*t)) * (V^T * x) !
     * This reuses the EXACT same (V, Vi, exp_r, exp_i) without re-decomposing t(Q)!
     */
    const int K = ctx->K;
    if (eig_mode == 1) {
        const double *er = ctx->exp_r + (size_t)uidx * (size_t)K;
        double *z = ctx->zr_tmp;
        for (int k = 0; k < K; ++k) {
            const double *v_col = ctx->V + (size_t)k * (size_t)K;
            double s = 0.0;
            for (int i = 0; i < K; ++i) s += v_col[i] * x[i];
            z[k] = er[k] * s;
        }
        for (int j = 0; j < K; ++j) {
            const double *vi_col = ctx->Vi + (size_t)j * (size_t)K;
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += vi_col[k] * z[k];
            w_out[j] = s;
        }
    } else if (eig_mode == 2) {
        const double *er = ctx->exp_r + (size_t)uidx * (size_t)K;
        const double *ei = ctx->exp_i + (size_t)uidx * (size_t)K;
        double *zr = ctx->zr_tmp;
        double *zi = ctx->zi_tmp;
        for (int k = 0; k < K; ++k) {
            const Rcomplex *v_col = ctx->Vz + (size_t)k * (size_t)K;
            double sr = 0.0, si = 0.0;
            for (int i = 0; i < K; ++i) {
                sr += v_col[i].r * x[i];
                si += v_col[i].i * x[i];
            }
            zr[k] = er[k] * sr - ei[k] * si;
            zi[k] = er[k] * si + ei[k] * sr;
        }
        for (int j = 0; j < K; ++j) {
            const Rcomplex *vi_col = ctx->Viz + (size_t)j * (size_t)K;
            double sr = 0.0;
            for (int k = 0; k < K; ++k) {
                sr += vi_col[k].r * zr[k] - vi_col[k].i * zi[k];
            }
            w_out[j] = sr;
        }
    } else {
        const double *Pu = ctx->P_uniq + (size_t)uidx * (size_t)K * (size_t)K;
        for (int j = 0; j < K; ++j) {
            const double *p_col = Pu + (size_t)j * (size_t)K;
            double s = 0.0;
            for (int i = 0; i < K; ++i) s += p_col[i] * x[i];
            w_out[j] = s;
        }
    }
}

/* Core postorder Felsenstein pruning pass.
 * If `dummy_state >= 0` (Lewis ascertainment bias), every tip has lik=1 on
 * `dummy_state + rc * n_obs` for rc=0..rate_cat-1 and 0 elsewhere.
 * Returns node_loglik = sum(log(comp[-TIPS])) (or NA_REAL if any comp <= 0 / NaN).
 */
static double az_prune_downpass(
    az_corhmm_ctx *ctx,
    int eig_mode,
    const double *tip_liks,
    int use_precomp_tips,
    int dummy_state,
    int apply_fixed
) {
    const int nb_tip = ctx->nb_tip;
    const int nb_node = ctx->nb_node;
    const int K = ctx->K;
    const int n_obs = ctx->n_obs;
    const int rc_n = ctx->rate_cat;

    double dummy_vec[256];
    if (dummy_state >= 0) {
        if (K > 256) return NA_REAL;
        for (int k = 0; k < K; ++k) dummy_vec[k] = 0.0;
        for (int rc = 0; rc < rc_n; ++rc) dummy_vec[dummy_state + rc * n_obs] = 1.0;
    }

    for (int i = 0; i < nb_node; ++i) {
        const int focal = ctx->anc[i];
        const int focal_int = focal - nb_tip;
        const int e_start = ctx->des_off[i];
        const int e_end   = ctx->des_off[i + 1];

        double *v = ctx->v_tmp;
        double *w = ctx->w_tmp;
        for (int k = 0; k < K; ++k) v[k] = 1.0;

        for (int e = e_start; e < e_end; ++e) {
            const int des = ctx->des_node[e];
            const int uidx = ctx->des_uidx[e];
            if (des < nb_tip) {
                if (dummy_state >= 0) {
                    az_apply_pv(ctx, eig_mode, uidx, dummy_vec, -1, w);
                } else if (use_precomp_tips) {
                    az_apply_pv(ctx, eig_mode, uidx, NULL, ctx->tip_pat_id[des], w);
                } else {
                    az_apply_pv(ctx, eig_mode, uidx, tip_liks + (size_t)des * (size_t)K, -1, w);
                }
            } else {
                const double *child_lik = ctx->liks_int + (size_t)(des - nb_tip) * (size_t)K;
                az_apply_pv(ctx, eig_mode, uidx, child_lik, -1, w);
            }
            for (int k = 0; k < K; ++k) v[k] *= w[k];
        }

        if (apply_fixed && ctx->has_fixed_nodes) {
            const int fstate = ctx->node_fixed[focal_int];
            if (fstate >= 0) {
                for (int k = 0; k < K; ++k) {
                    if ((k % n_obs) != fstate) v[k] = 0.0;
                }
            }
        }

        const double csum = az_sum_ld(v, K);
        ctx->comp[i] = csum;
        double *row = ctx->liks_int + (size_t)focal_int * (size_t)K;
        for (int k = 0; k < K; ++k) row[k] = v[k] / csum;
    }

    return az_sum_log_ld(ctx->comp, nb_node);
}

/* Compute root loglik given root_mode:
 *   0 = NULL (flat over non-NA equil.root)
 *   1 = "yang" (pi already in ctx->root_p_buf)
 *   2 = "maddfitz"
 *   3 = numeric user vector (in root_p_num)
 * Writes effective root_p into ctx->root_p_buf.
 */
static double az_combine_root_loglik(
    az_corhmm_ctx *ctx,
    double node_loglik,
    int root_mode,
    const double *root_p_num
) {
    const int K = ctx->K;
    /* root is node nb_tip + 1 (1-based) -> internal index 0 */
    const double *liks_root = ctx->liks_int;

    if (ISNAN(node_loglik)) return 1000000.0;

    if (root_mode == 0) {
        /* getEquilRoot(Q) -> flat over !is.na(equil.root) */
        int n_valid = 0;
        for (int i = 0; i < K; ++i) {
            double col_pos = 0.0, row_pos = 0.0;
            for (int j = 0; j < K; ++j) {
                double q_ji = ctx->Q[(size_t)i * (size_t)K + (size_t)j];
                double q_ij = ctx->Q[(size_t)j * (size_t)K + (size_t)i];
                if (q_ji >= 0.0) col_pos += q_ji;
                if (q_ij >= 0.0) row_pos += q_ij;
            }
            double denom = col_pos + row_pos;
            double eq = col_pos / denom;
            if (!ISNAN(eq)) {
                ctx->root_p_buf[i] = 1.0;
                n_valid++;
            } else {
                ctx->root_p_buf[i] = 0.0;
            }
        }
        double inv_n = (n_valid > 0) ? (1.0 / (double)n_valid) : R_PosInf;
        double s = 0.0;
        for (int i = 0; i < K; ++i) {
            ctx->root_p_buf[i] *= inv_n;
            s += ctx->root_p_buf[i] * liks_root[i];
        }
        return -(node_loglik + az_corhmm_log(s));
    }

    if (root_mode == 1) {
        /* yang: root_p_buf already holds pi */
        double s = 0.0;
        for (int i = 0; i < K; ++i) s += ctx->root_p_buf[i] * liks_root[i];
        double ll = -(node_loglik + az_corhmm_log(s));
        if (!R_FINITE(ll) && !ISNAN(ll)) return 1000000.0;
        return ll;
    }

    if (root_mode == 2) {
        /* maddfitz: root.p = liks.root / sum(liks.root) */
        double lr_sum = az_sum_ld(liks_root, K);
        double s = 0.0;
        for (int i = 0; i < K; ++i) {
            double rp = liks_root[i] / lr_sum;
            ctx->root_p_buf[i] = rp;
            s += exp(az_corhmm_log(rp) + az_corhmm_log(liks_root[i]));
        }
        return -(node_loglik + az_corhmm_log(s));
    }

    /* root_mode == 3: numeric root.p */
    double s = 0.0;
    for (int i = 0; i < K; ++i) {
        ctx->root_p_buf[i] = root_p_num[i];
        s += exp(az_corhmm_log(root_p_num[i]) + az_corhmm_log(liks_root[i]));
    }
    double ll = -(node_loglik + az_corhmm_log(s));
    if (!R_FINITE(ll) && !ISNAN(ll)) return 1000000.0;
    return ll;
}

/* =========================================================================
 * R .Call entry point 1: az_corhmm_ctx_create
 * ========================================================================= */
SEXP az_corhmm_ctx_create_c(
    SEXP s_nb_tip,
    SEXP s_nb_node,
    SEXP s_K,
    SEXP s_rate_cat,
    SEXP s_np,
    SEXP s_anc,
    SEXP s_des_off,
    SEXP s_des_node,
    SEXP s_des_uidx,
    SEXP s_des_blen,
    SEXP s_u_el,
    SEXP s_edge_parent,
    SEXP s_edge_child,
    SEXP s_rate_idx,
    SEXP s_liks_tip,      /* nb_tip x K col-major R matrix */
    SEXP s_u_tip_pat,     /* n_tip_pat x K col-major R matrix */
    SEXP s_tip_pat_id,    /* nb_tip 0-based ints */
    SEXP s_node_fixed,    /* nb_node ints (-1 if unfixed) */
    SEXP s_set_fog,
    SEXP s_fog_vec,       /* K ints (0-based or -1) */
    SEXP s_n_fog_uniq
) {
#ifdef _WIN32
    if (!az_corhmm_bind()) return R_NilValue;
#endif
    const int nb_tip = INTEGER(s_nb_tip)[0];
    const int nb_node = INTEGER(s_nb_node)[0];
    int K = INTEGER(s_K)[0];
    const int rate_cat = INTEGER(s_rate_cat)[0];
    const int np = INTEGER(s_np)[0];
    const int n_edges = LENGTH(s_des_node);
    const int n_uniq = LENGTH(s_u_el);
    const int n_fog_uniq = INTEGER(s_n_fog_uniq)[0];
    /* Bound int LAPACK work sizes, linear indices and the largest
       node/branch-by-K-squared buffers before forming any products. */
    if (nb_tip < 1 || nb_node < 1 || nb_node > INT_MAX - nb_tip ||
        K < 1 || K > 16383 || rate_cat < 1 || K % rate_cat ||
        np < 1 || n_fog_uniq < 0 || n_fog_uniq > K || np > INT_MAX - K - 2 ||
        n_edges != nb_tip + nb_node - 1 || n_uniq < 1 || n_uniq > n_edges ||
        nb_tip + nb_node > INT_MAX / K ||
        SIZE_MAX / sizeof(Rcomplex) / K / K < (size_t)(nb_tip + nb_node) ||
        SIZE_MAX / sizeof(double) / K / K < 12)
        return R_NilValue;
    const int n_tip_pat = INTEGER(s_tip_pat_id)[0] >= 0 ? (LENGTH(s_u_tip_pat) / K) : 0;
    const int set_fog = INTEGER(s_set_fog)[0];
    const int n_total = nb_tip + nb_node;
    const size_t KK = (size_t)K * (size_t)K;


    az_corhmm_ctx *ctx = (az_corhmm_ctx *)calloc(1, sizeof(az_corhmm_ctx));
    if (!ctx) Rf_error("az_corhmm_ctx_create: out of memory");

    ctx->nb_tip = nb_tip;
    ctx->nb_node = nb_node;
    ctx->n_total = n_total;
    ctx->K = K;
    ctx->n_edges = n_edges;
    ctx->rate_cat = rate_cat;
    ctx->n_obs = K / rate_cat;
    ctx->np = np;
    ctx->n_uniq = n_uniq;
    ctx->n_tip_pat = n_tip_pat;
    ctx->set_fog = set_fog;
    ctx->n_fog_uniq = n_fog_uniq;

    /* Query optimal LAPACK workspaces */
    int lwork_q = -1, info = 0;
    double wopt_d = 0.0, wopt_sym = 0.0, wopt_qr = 0.0, wopt_mq = 0.0, wopt_tri = 0.0;
    int liwork_sym = 0, m_dum = 0, one_i = 1, ldvl = 1;
    double dum = 0.0;
    int idum = 0;

    AZ_LA(dgeev)("N", "V", &K, &dum, &K, &dum, &dum, &dum, &ldvl, &dum, &K, &wopt_d, &lwork_q, &info FCONE FCONE);
    AZ_LA(dsyevr)("V", "A", "L", &K, &dum, &K, &dum, &dum, &idum, &idum, &dum,
                     &m_dum, &dum, &dum, &K, &idum, &wopt_sym, &lwork_q, &liwork_sym, &lwork_q, &info FCONE FCONE FCONE);
    AZ_LA(dgeqp3)(&K, &K, &dum, &K, &idum, &dum, &wopt_qr, &lwork_q, &info);
    AZ_LA(dormqr)("L", "N", &K, &one_i, &K, &dum, &K, &dum, &dum, &K, &wopt_mq, &lwork_q, &info FCONE FCONE);
    AZ_LA(dgetri)(&K, &dum, &K, &idum, &wopt_tri, &lwork_q, &info);

    int lw = (int)wopt_d;
    if ((int)wopt_sym > lw) lw = (int)wopt_sym;
    if ((int)wopt_qr  > lw) lw = (int)wopt_qr;
    if ((int)wopt_mq  > lw) lw = (int)wopt_mq;
    if ((int)wopt_tri > lw) lw = (int)wopt_tri;
    int pade_need = (int)(7 * KK + 4 * (size_t)K);
    if (pade_need > lw) lw = pade_need;
    if (lw < 64) lw = 64;
    ctx->lwork_d = lw;

    int liw = liwork_sym;
    if (2 * K + 16 > liw) liw = 2 * K + 16;
    ctx->liwork_d = liw;

    Rcomplex wopt_z = {.r = 0.0, .i = 0.0};
    Rcomplex zdum = {.r = 0.0, .i = 0.0};
    AZ_LA(zgetri)(&K, &zdum, &K, &idum, &wopt_z, &lwork_q, &info);
    int lwz = (int)wopt_z.r;
    if (4 * K > lwz) lwz = 4 * K;
    if (lwz < 32) lwz = 32;
    ctx->lwork_z = lwz;

    /* Allocate all arrays with checked malloc/calloc */
    int ok = 1;
    #define AZ_ALLOC(ptr, count, type) do { \
        (ptr) = (type *)calloc((size_t)((count) > 0 ? (count) : 1), sizeof(type)); \
        if (!(ptr)) ok = 0; \
    } while (0)

    AZ_ALLOC(ctx->anc, nb_node, int);
    AZ_ALLOC(ctx->des_off, nb_node + 1, int);
    AZ_ALLOC(ctx->des_node, n_edges, int);
    AZ_ALLOC(ctx->des_uidx, n_edges, int);
    AZ_ALLOC(ctx->des_blen, n_edges, double);
    AZ_ALLOC(ctx->u_el, n_uniq, double);
    AZ_ALLOC(ctx->edge_parent, n_edges, int);
    AZ_ALLOC(ctx->edge_child, n_edges, int);
    AZ_ALLOC(ctx->parent_edge, n_total, int);
    AZ_ALLOC(ctx->anc_pos, n_total, int);
    AZ_ALLOC(ctx->rate_idx, KK, int);
    AZ_ALLOC(ctx->node_fixed, nb_node, int);
    AZ_ALLOC(ctx->fog_vec, K, int);
    AZ_ALLOC(ctx->liks_tip, (size_t)nb_tip * (size_t)K, double);
    if (set_fog) AZ_ALLOC(ctx->liks_tip_work, (size_t)nb_tip * (size_t)K, double);
    AZ_ALLOC(ctx->u_tip_pat, (size_t)n_tip_pat * (size_t)K, double);
    AZ_ALLOC(ctx->tip_pat_id, nb_tip, int);

    AZ_ALLOC(ctx->Q, KK, double);
    AZ_ALLOC(ctx->test_mat, KK, double);
    AZ_ALLOC(ctx->V, KK, double);
    AZ_ALLOC(ctx->Vi, KK, double);
    AZ_ALLOC(ctx->wr, K, double);
    AZ_ALLOC(ctx->wi, K, double);
    AZ_ALLOC(ctx->Vz, KK, Rcomplex);
    AZ_ALLOC(ctx->Viz, KK, Rcomplex);
    AZ_ALLOC(ctx->zlu, KK, Rcomplex);
    AZ_ALLOC(ctx->exp_r, (size_t)n_uniq * (size_t)K, double);
    AZ_ALLOC(ctx->exp_i, (size_t)n_uniq * (size_t)K, double);
    AZ_ALLOC(ctx->Vi_tip_r, (size_t)n_tip_pat * (size_t)K, double);
    AZ_ALLOC(ctx->Vi_tip_i, (size_t)n_tip_pat * (size_t)K, double);
    AZ_ALLOC(ctx->liks_int, (size_t)nb_node * (size_t)K, double);
    AZ_ALLOC(ctx->comp, nb_node, double);
    AZ_ALLOC(ctx->v_tmp, K, double);
    AZ_ALLOC(ctx->w_tmp, K, double);
    AZ_ALLOC(ctx->zr_tmp, K, double);
    AZ_ALLOC(ctx->zi_tmp, K, double);
    AZ_ALLOC(ctx->root_p_buf, K, double);
    AZ_ALLOC(ctx->rate01_buf, 2 * (size_t)rate_cat, double);
    AZ_ALLOC(ctx->p_exp_buf, np + n_fog_uniq + 2, double);
    AZ_ALLOC(ctx->tip_fog_buf, K, double);
    AZ_ALLOC(ctx->dwork, ctx->lwork_d, double);
    AZ_ALLOC(ctx->iwork, ctx->liwork_d, int);
    AZ_ALLOC(ctx->q_copy, KK, double);
    AZ_ALLOC(ctx->tau, K, double);
    AZ_ALLOC(ctx->jpvt, K, int);
    AZ_ALLOC(ctx->zwork, ctx->lwork_z, Rcomplex);
    AZ_ALLOC(ctx->rwork_z, 2 * K, double);
    AZ_ALLOC(ctx->isuppz, 2 * K, int);
    #undef AZ_ALLOC

    if (!ok) {
        az_corhmm_ctx_free(ctx);
        Rf_error("az_corhmm_ctx_create: allocation failed");
    }

    memcpy(ctx->anc, INTEGER(s_anc), (size_t)nb_node * sizeof(int));
    memcpy(ctx->des_off, INTEGER(s_des_off), (size_t)(nb_node + 1) * sizeof(int));
    memcpy(ctx->des_node, INTEGER(s_des_node), (size_t)n_edges * sizeof(int));
    memcpy(ctx->des_uidx, INTEGER(s_des_uidx), (size_t)n_edges * sizeof(int));
    memcpy(ctx->des_blen, REAL(s_des_blen), (size_t)n_edges * sizeof(double));
    memcpy(ctx->u_el, REAL(s_u_el), (size_t)n_uniq * sizeof(double));
    memcpy(ctx->edge_parent, INTEGER(s_edge_parent), (size_t)n_edges * sizeof(int));
    memcpy(ctx->edge_child, INTEGER(s_edge_child), (size_t)n_edges * sizeof(int));
    memcpy(ctx->rate_idx, INTEGER(s_rate_idx), KK * sizeof(int));
    memcpy(ctx->node_fixed, INTEGER(s_node_fixed), (size_t)nb_node * sizeof(int));
    if (LENGTH(s_fog_vec) == K) {
        memcpy(ctx->fog_vec, INTEGER(s_fog_vec), (size_t)K * sizeof(int));
    }

    for (int i = 0; i < n_total; ++i) {
        ctx->parent_edge[i] = -1;
        ctx->anc_pos[i] = -1;
    }
    for (int e = 0; e < n_edges; ++e) {
        int ch = ctx->edge_child[e];
        if (ch >= 0 && ch < n_total) ctx->parent_edge[ch] = e;
    }
    for (int i = 0; i < nb_node; ++i) {
        int a = ctx->anc[i];
        if (a >= 0 && a < n_total) ctx->anc_pos[a] = i;
    }

    ctx->has_fixed_nodes = 0;
    for (int i = 0; i < nb_node; ++i) {
        if (ctx->node_fixed[i] >= 0) { ctx->has_fixed_nodes = 1; break; }
    }

    /* Convert col-major R matrices liks_tip (nb_tip x K) & u_tip_pat (n_tip_pat x K) to row-major */
    const double *lt_col = REAL(s_liks_tip);
    for (int i = 0; i < nb_tip; ++i) {
        for (int k = 0; k < K; ++k) {
            ctx->liks_tip[(size_t)i * (size_t)K + (size_t)k] =
                lt_col[(size_t)k * (size_t)nb_tip + (size_t)i];
        }
    }
    if (n_tip_pat > 0) {
        const double *ut_col = REAL(s_u_tip_pat);
        for (int p = 0; p < n_tip_pat; ++p) {
            for (int k = 0; k < K; ++k) {
                ctx->u_tip_pat[(size_t)p * (size_t)K + (size_t)k] =
                    ut_col[(size_t)k * (size_t)n_tip_pat + (size_t)p];
            }
        }
        memcpy(ctx->tip_pat_id, INTEGER(s_tip_pat_id), (size_t)nb_tip * sizeof(int));
    }

    SEXP ext = PROTECT(R_MakeExternalPtr(ctx, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ext, az_corhmm_ctx_finalizer, TRUE);
    UNPROTECT(1);
    return ext;
}

/* Helper to build Q from parameter vector p_pos (already exp()'d), matching R rowSums() */
static inline void az_fill_Q(az_corhmm_ctx *ctx, const double *p_pos) {
    const int K = ctx->K;
    const size_t KK = (size_t)K * (size_t)K;
    for (size_t idx = 0; idx < KK; ++idx) {
        int r = ctx->rate_idx[idx];
        ctx->Q[idx] = (r >= 0) ? p_pos[r] : 0.0;
    }
    for (int i = 0; i < K; ++i) {
        long double rs = 0.0L;
        for (int j = 0; j < K; ++j) {
            if (j != i) rs += (long double)ctx->Q[(size_t)j * (size_t)K + (size_t)i];
        }
        ctx->Q[(size_t)i * (size_t)(K + 1)] = -(double)rs;
    }
}

/* Exact order.test matching upstream R/corHMM.R:522-533 */
static int az_check_order_test(az_corhmm_ctx *ctx) {
    const int rc_n = ctx->rate_cat;
    if (rc_n <= 1) return 1;
    const int n_obs = ctx->n_obs;
    const int K = ctx->K;
    double *r01 = ctx->rate01_buf;

    for (int rc = 0; rc < rc_n; ++rc) {
        const int base = rc * n_obs;
        double found = NA_REAL;
        /* Column-major scan of diagonal block [base..base+n_obs-1, base..base+n_obs-1] */
        for (int cj = 0; cj < n_obs && ISNAN(found); ++cj) {
            const size_t col = (size_t)(base + cj) * (size_t)K;
            for (int ri = 0; ri < n_obs; ++ri) {
                double val = ctx->Q[col + (size_t)(base + ri)];
                if (val >= 0.0) { found = val; break; }
            }
        }
        r01[rc] = found;
    }

    /* Sort a copy decreasing (rc_n is tiny, typically 2..7) */
    double *sorted = r01 + rc_n;
    for (int i = 0; i < rc_n; ++i) sorted[i] = r01[i];
    for (int i = 0; i < rc_n; ++i) {
        for (int j = i + 1; j < rc_n; ++j) {
            if (sorted[j] > sorted[i]) {
                double t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t;
            }
        }
    }

    /* Match R all.equal.numeric(r01, sorted, tolerance = sqrt(.Machine$double.eps)) */
    const double tol = sqrt(DBL_EPSILON);
    /* countEQ = FALSE. R divides each term before summing in extended precision. */
    int n = 0;
    for (int i = 0; i < rc_n; ++i) {
        if (ISNAN(r01[i])) return 0;
        if (r01[i] != sorted[i]) ++n;
    }
    if (!n) return 1;
    long double target = 0, diff = 0;
    for (int i = 0; i < rc_n; ++i)
        if (r01[i] != sorted[i]) target += fabs(r01[i]) / n;
    double scale = (double)target;
    if (!R_FINITE(scale) || scale <= tol) scale = 1.0;
    for (int i = 0; i < rc_n; ++i)
        if (r01[i] != sorted[i]) diff += fabs(r01[i] - sorted[i]) / (n * scale);
    return (double)diff <= tol;
}

/* =========================================================================
 * R .Call entry point 2: az_corhmm_eval_dev
 * ========================================================================= */
SEXP az_corhmm_eval_dev_c(
    SEXP s_ext,
    SEXP s_log_p,
    SEXP s_root_mode,      /* 0=NULL, 1=yang, 2=maddfitz, 3=numeric */
    SEXP s_root_p_num,     /* numeric vector of length K if root_mode == 3 */
    SEXP s_order_test,
    SEXP s_lewis_asc_bias,
    SEXP s_n_threads
) {
    az_corhmm_ctx *ctx = (az_corhmm_ctx *)R_ExternalPtrAddr(s_ext);
    if (!ctx) Rf_error("az_corhmm_eval_dev: invalid/NULL context pointer");
    if (TYPEOF(s_log_p) != REALSXP) Rf_error("az_corhmm_eval_dev: p must be numeric double");

    const int n_in = LENGTH(s_log_p);
    const double *lp = REAL(s_log_p);
    const int root_mode = INTEGER(s_root_mode)[0];
    const int order_test = INTEGER(s_order_test)[0];
    const int lewis_bias = INTEGER(s_lewis_asc_bias)[0];
    const int n_threads = INTEGER(s_n_threads)[0];
    const int K = ctx->K;

    if (n_in != ctx->np + (ctx->set_fog ? ctx->n_fog_uniq : 0)) {
        Rf_error("az_corhmm_eval_dev: parameter length mismatch");
    }

    for (int i = 0; i < n_in; ++i) {
        double v = exp(lp[i]);
        if (ISNAN(v) || !R_FINITE(v)) return Rf_ScalarReal(1000000.0);
        ctx->p_exp_buf[i] = v;
    }

    const double *p_rates = ctx->p_exp_buf;
    const double *tip_liks = ctx->liks_tip;
    int use_precomp = (ctx->n_tip_pat > 0) ? 1 : 0;

    if (ctx->set_fog) {
        const int nf = ctx->n_fog_uniq;
        p_rates = ctx->p_exp_buf + nf;
        for (int k = 0; k < K; ++k) {
            int fi = ctx->fog_vec[k];
            ctx->tip_fog_buf[k] = (fi >= 0 && fi < nf) ? ctx->p_exp_buf[fi] : 0.0;
        }
        const double divisor = (ctx->rate_cat > 1) ? (double)ctx->rate_cat : 1.0;
        for (int t = 0; t < ctx->nb_tip; ++t) {
            const double *src = ctx->liks_tip + (size_t)t * (size_t)K;
            double *dst = ctx->liks_tip_work + (size_t)t * (size_t)K;
            int has_zero = 0;
            double fog_sum = 0.0;
            for (int k = 0; k < K; ++k) {
                if (src[k] == 0.0) has_zero = 1;
                if (src[k] != 1.0) fog_sum += ctx->tip_fog_buf[k];
            }
            if (!has_zero) {
                memcpy(dst, src, (size_t)K * sizeof(double));
            } else {
                double one_val = 1.0 - (fog_sum / divisor);
                for (int k = 0; k < K; ++k) {
                    if (src[k] == 1.0) dst[k] = one_val;
                    else if (src[k] == 0.0) dst[k] = ctx->tip_fog_buf[k];
                    else dst[k] = src[k];
                }
            }
        }
        tip_liks = ctx->liks_tip_work;
        use_precomp = 0;
    }

    az_fill_Q(ctx, p_rates);

    /* Fast order.test guard (10 ns; mathematically identical to checking after expm/Null) */
    if (order_test && !az_check_order_test(ctx)) {
        return Rf_ScalarReal(1000000.0);
    }

    /* root.p == "yang" stationary distribution & rank check (early exit before eigen/expm) */
    if (root_mode == 1) {
        int nullity = az_null_space_1d(K, ctx->Q, ctx->root_p_buf,
                                       ctx->q_copy, ctx->jpvt, ctx->tau,
                                       ctx->dwork, ctx->lwork_d);
        if (nullity != 1) {
            return Rf_ScalarReal(1000000.0);
        }
    }

    /* Fast path: attempt eigendecomposition first; only compute Pade(13) reference expm(Q)
     * when eigendecomposition fails, is borderline, or row-sums deviate from stochasticity! */
    int eig_mode = az_decompose_Q(ctx, ctx->Q, NULL, 1e-11, 1e-6);
    int need_pade_ref = 1;
    if (eig_mode > 0) {
        /* Verify stochastic row-sums of P_eig(1) = V * diag(exp(lambda)) * Vi */
        int p1_ok = 1;
        double max_rs_err = 0.0;
        if (eig_mode == 1) {
            const size_t KK = (size_t)K * (size_t)K;
            double *tmp1 = ctx->dwork;
            double *tmp2 = ctx->dwork + KK;
            for (int j = 0; j < K && p1_ok; ++j) {
                for (int i = 0; i < K; ++i) {
                    double ew = exp(ctx->wr[i]);
                    if (!R_FINITE(ew)) { p1_ok = 0; break; }
                    tmp1[(size_t)j * (size_t)K + (size_t)i] =
                        ew * ctx->Vi[(size_t)j * (size_t)K + (size_t)i];
                }
            }
            if (p1_ok) {
                const double one_d = 1.0, zero_d = 0.0;
                AZ_LA(dgemm)("N", "N", &K, &K, &K, &one_d, ctx->V, &K, tmp1, &K, &zero_d, tmp2, &K FCONE FCONE);
                for (int i = 0; i < K; ++i) {
                    double rs = 0.0;
                    for (int j = 0; j < K; ++j) {
                        double v = tmp2[(size_t)j * (size_t)K + (size_t)i];
                        if (!R_FINITE(v) || v < -1e-6 || v > 1.0 + 1e-6) { p1_ok = 0; break; }
                        rs += v;
                    }
                    if (!p1_ok) break;
                    double err = fabs(rs - 1.0);
                    if (err > max_rs_err) max_rs_err = err;
                }
            }
        } else {
            for (int row = 0; row < K && p1_ok; ++row) {
                double rs = 0.0;
                for (int col = 0; col < K; ++col) {
                    double sr = 0.0;
                    for (int k = 0; k < K; ++k) {
                        Rcomplex v_rk = ctx->Vz[(size_t)k * (size_t)K + (size_t)row];
                        Rcomplex vi_kc = ctx->Viz[(size_t)col * (size_t)K + (size_t)k];
                        double em = exp(ctx->wr[k]);
                        if (!R_FINITE(em)) { p1_ok = 0; break; }
                        double er = em * cos(ctx->wi[k]);
                        double ei = em * sin(ctx->wi[k]);
                        double tr = er * vi_kc.r - ei * vi_kc.i;
                        double ti = er * vi_kc.i + ei * vi_kc.r;
                        sr += v_rk.r * tr - v_rk.i * ti;
                    }
                    if (!p1_ok || !R_FINITE(sr) || sr < -1e-6 || sr > 1.0 + 1e-6) { p1_ok = 0; break; }
                    rs += sr;
                }
                if (!p1_ok) break;
                double err = fabs(rs - 1.0);
                if (err > max_rs_err) max_rs_err = err;
            }
        }
        if (p1_ok && max_rs_err < 1e-6) {
            need_pade_ref = 0;
        }
    }

    if (need_pade_ref) {
        int ref_ok = az_expm_pade13(K, ctx->Q, 1.0, ctx->test_mat, ctx->dwork, ctx->iwork);
        if (!ref_ok) {
            return Rf_ScalarReal(1000000.0);
        }
        for (int i = 0; i < K; ++i) {
            double rs = 0.0;
            for (int j = 0; j < K; ++j) rs += ctx->test_mat[(size_t)j * (size_t)K + (size_t)i];
            if (!R_FINITE(rs) || floor(rs + 0.5) > 2.0) {
                return Rf_ScalarReal(1000000.0);
            }
        }
        eig_mode = az_decompose_Q(ctx, ctx->Q, ctx->test_mat, 1e-8, 1e-6);
    }

    if (!az_prepare_transitions(ctx, ctx->Q, eig_mode, n_threads)) {
        return Rf_ScalarReal(1000000.0);
    }
    int use_precomp_eff = (use_precomp && eig_mode > 0) ? 1 : 0;
    if (use_precomp_eff) {
        az_precompute_vi_tips(ctx, eig_mode);
    }

    double node_loglik = az_prune_downpass(ctx, eig_mode, tip_liks, use_precomp_eff, -1, 1);
    const double *rp_num = (root_mode == 3) ? REAL(s_root_p_num) : NULL;
    double neg_loglik = az_combine_root_loglik(ctx, node_loglik, root_mode, rp_num);

    if (lewis_bias && R_FINITE(neg_loglik) && neg_loglik != 1000000.0) {
        /* Save effective root_p from main pass before dummy passes */
        double saved_rp[256];
        if (K <= 256) {
            memcpy(saved_rp, ctx->root_p_buf, (size_t)K * sizeof(double));
            double dummy_ll[256];
            for (int st = 0; st < ctx->n_obs; ++st) {
                double dll = az_prune_downpass(ctx, eig_mode, tip_liks, 0, st, 1);
                /* Restore yang root_p if needed before combining */
                if (root_mode == 1) memcpy(ctx->root_p_buf, saved_rp, (size_t)K * sizeof(double));
                double nll_d = az_combine_root_loglik(ctx, dll, root_mode, rp_num);
                dummy_ll[st] = -nll_d;
            }
            /* Note upstream: loglik <- loglik - log(sum(root.p * (1 - exp(dummy.liks.vec))))
             * with R recycling of dummy.liks.vec (length n_obs) across root.p (length K) */
            double asc_sum = 0.0;
            for (int k = 0; k < K; ++k) {
                asc_sum += saved_rp[k] * (1.0 - exp(dummy_ll[k % ctx->n_obs]));
            }
            neg_loglik -= az_corhmm_log(asc_sum);
        }
    }

    return Rf_ScalarReal(neg_loglik);
}

/* =========================================================================
 * R .Call entry point 3: az_corhmm_anc_marginal
 * Full C99 3-pass marginal ancestral reconstruction + optional exact O(N)
 * tip marginal posteriors (both fixed root.p AND exact Maddison-FitzJohn!).
 * ========================================================================= */
SEXP az_corhmm_anc_marginal_c(
    SEXP s_ext,
    SEXP s_p_pos,         /* positive rates (p[p==0] = exp(-21) already applied) */
    SEXP s_root_mode,     /* 0=NULL, 1=yang, 2=maddfitz, 3=numeric */
    SEXP s_root_p_num,
    SEXP s_get_tip_states,
    SEXP s_drop_mask,     /* logical/int length K (1 if dropped state, else 0) */
    SEXP s_n_threads
) {
    az_corhmm_ctx *ctx = (az_corhmm_ctx *)R_ExternalPtrAddr(s_ext);
    if (!ctx) Rf_error("az_corhmm_anc_marginal: invalid/NULL context pointer");

    const int nb_tip = ctx->nb_tip;
    const int nb_node = ctx->nb_node;
    const int K = ctx->K;
    const int n_obs = ctx->n_obs;
    const int root_mode = INTEGER(s_root_mode)[0];
    const int get_tips = INTEGER(s_get_tip_states)[0];
    const int n_threads = INTEGER(s_n_threads)[0];
    const int *drop_mask = INTEGER(s_drop_mask);

    az_fill_Q(ctx, REAL(s_p_pos));

    /* Check root.p == "yang" nullity (if != 1, return R_NilValue to signal R fallback) */
    if (root_mode == 1) {
        int nullity = az_null_space_1d(K, ctx->Q, ctx->root_p_buf,
                                       ctx->q_copy, ctx->jpvt, ctx->tau,
                                       ctx->dwork, ctx->lwork_d);
        if (nullity != 1) return R_NilValue;
    }

    /* Decompose Q (matching makeExpmFuns(Q) without ref check) */
    int eig_mode = az_decompose_Q(ctx, ctx->Q, NULL, 1e-8, 1e-6);
    if (!az_prepare_transitions(ctx, ctx->Q, eig_mode, n_threads)) {
        return R_NilValue;
    }
    if (ctx->n_tip_pat > 0 && eig_mode > 0) {
        az_precompute_vi_tips(ctx, eig_mode);
    }

    /* 1. Down-pass */
    az_prune_downpass(ctx, eig_mode, ctx->liks_tip, (ctx->n_tip_pat > 0 && eig_mode > 0), -1, 1);

    /* Root prior application matching ancRECON lines 560-590 */
    double *root_lik = ctx->liks_int; /* internal node 0 == root */
    if (root_mode == 0) {
        int n_valid = 0;
        for (int i = 0; i < K; ++i) {
            double col_pos = 0.0, row_pos = 0.0;
            for (int j = 0; j < K; ++j) {
                double q_ji = ctx->Q[(size_t)i * (size_t)K + (size_t)j];
                double q_ij = ctx->Q[(size_t)j * (size_t)K + (size_t)i];
                if (q_ji >= 0.0) col_pos += q_ji;
                if (q_ij >= 0.0) row_pos += q_ij;
            }
            double eq = col_pos / (col_pos + row_pos);
            if (!ISNAN(eq)) { ctx->root_p_buf[i] = 1.0; n_valid++; }
            else ctx->root_p_buf[i] = 0.0;
        }
        double inv_n = (n_valid > 0) ? (1.0 / (double)n_valid) : R_PosInf;
        for (int i = 0; i < K; ++i) ctx->root_p_buf[i] *= inv_n;
    } else if (root_mode == 2) {
        double rs = az_sum_ld(root_lik, K);
        for (int i = 0; i < K; ++i) ctx->root_p_buf[i] = root_lik[i] / rs;
    } else if (root_mode == 3) {
        memcpy(ctx->root_p_buf, REAL(s_root_p_num), (size_t)K * sizeof(double));
    }

    /* Save un-weighted root_lik before scaling root_lik by root_p */
    double *root_post = (double *)malloc((size_t)K * sizeof(double));
    double *liks_up   = (double *)calloc((size_t)nb_node * (size_t)K, sizeof(double));
    double *node_post = (double *)calloc((size_t)nb_node * (size_t)K, sizeof(double));
    if (!root_post || !liks_up || !node_post) {
        free(root_post); free(liks_up); free(node_post);
        Rf_error("az_corhmm_anc_marginal: out of memory");
    }

    for (int k = 0; k < K; ++k) root_post[k] = root_lik[k] * ctx->root_p_buf[k];
    double rps = az_sum_ld(root_post, K);
    for (int k = 0; k < K; ++k) {
        root_post[k] /= rps;
        root_lik[k] = root_post[k];
    }

    /* 2. Up-pass over internal nodes (root-to-tips = reverse anc order) */
    const int root_id = nb_tip; /* 0-based root node = nb_tip */
    for (int i = nb_node - 1; i >= 0; --i) {
        const int focal = ctx->anc[i];
        if (focal == root_id) continue;
        const int focal_int = focal - nb_tip;
        const int pe = ctx->parent_edge[focal];
        const int mother = ctx->edge_parent[pe];
        const int mother_pos = ctx->anc_pos[mother];

        double *v = ctx->v_tmp;
        double *w = ctx->w_tmp;
        if (mother != root_id) {
            const int m_pe = ctx->parent_edge[mother];
            const int m_uidx = ctx->des_uidx[m_pe];
            /* Note: pe indexes edge_parent/child which is aligned with des_* ONLY if ordered identically.
             * Use des_uidx via mother's parent_edge carefully: we store edge_uidx directly via des_uidx?
             * Wait: des_off/des_node/des_uidx are grouped by anc, NOT original edge order!
             * So we look up mother's edge length by scanning mother's parent's des_off (degree ~2)! */
            (void)m_pe; (void)m_uidx;
        }
        /* Clean lookup of incoming edge uidx for any node u != root: */
        int m_uidx_exact = -1;
        if (mother != root_id) {
            int gp = ctx->edge_parent[ctx->parent_edge[mother]];
            int gp_pos = ctx->anc_pos[gp];
            for (int e = ctx->des_off[gp_pos]; e < ctx->des_off[gp_pos + 1]; ++e) {
                if (ctx->des_node[e] == mother) { m_uidx_exact = ctx->des_uidx[e]; break; }
            }
            az_apply_pv_T(ctx, eig_mode, m_uidx_exact,
                          liks_up + (size_t)(mother - nb_tip) * (size_t)K, v);
            if (ctx->has_fixed_nodes) {
                int fstate = ctx->node_fixed[mother - nb_tip];
                if (fstate >= 0) {
                    for (int k = 0; k < K; ++k) if ((k % n_obs) != fstate) v[k] = 0.0;
                }
            }
        } else {
            memcpy(v, ctx->root_p_buf, (size_t)K * sizeof(double));
        }

        /* Multiply by sister downward messages */
        for (int e = ctx->des_off[mother_pos]; e < ctx->des_off[mother_pos + 1]; ++e) {
            int sib = ctx->des_node[e];
            if (sib == focal) continue;
            int s_uidx = ctx->des_uidx[e];
            if (sib < nb_tip) {
                if (ctx->n_tip_pat > 0 && eig_mode > 0) {
                    az_apply_pv(ctx, eig_mode, s_uidx, NULL, ctx->tip_pat_id[sib], w);
                } else {
                    az_apply_pv(ctx, eig_mode, s_uidx, ctx->liks_tip + (size_t)sib * (size_t)K, -1, w);
                }
            } else {
                az_apply_pv(ctx, eig_mode, s_uidx, ctx->liks_int + (size_t)(sib - nb_tip) * (size_t)K, -1, w);
            }
            for (int k = 0; k < K; ++k) v[k] *= w[k];
        }

        double cs = az_sum_ld(v, K);
        double *up_row = liks_up + (size_t)focal_int * (size_t)K;
        for (int k = 0; k < K; ++k) up_row[k] = v[k] / cs;
    }

    /* 3. Final pass for internal nodes */
    memcpy(node_post, root_post, (size_t)K * sizeof(double)); /* root at internal index 0 */
    for (int i = 0; i < nb_node; ++i) {
        const int focal = ctx->anc[i];
        if (focal == root_id) continue;
        const int focal_int = focal - nb_tip;
        const int mother = ctx->edge_parent[ctx->parent_edge[focal]];
        const int mother_pos = ctx->anc_pos[mother];
        int f_uidx = -1;
        for (int e = ctx->des_off[mother_pos]; e < ctx->des_off[mother_pos + 1]; ++e) {
            if (ctx->des_node[e] == focal) { f_uidx = ctx->des_uidx[e]; break; }
        }
        double *w = ctx->w_tmp;
        az_apply_pv_T(ctx, eig_mode, f_uidx, liks_up + (size_t)focal_int * (size_t)K, w);
        const double *dn = ctx->liks_int + (size_t)focal_int * (size_t)K;
        double *out = node_post + (size_t)focal_int * (size_t)K;
        for (int k = 0; k < K; ++k) out[k] = dn[k] * w[k];
        double cs = az_sum_ld(out, K);
        for (int k = 0; k < K; ++k) out[k] /= cs;
    }

    /* 4. Optional exact O(N) tip marginals (matches GetTipStateBruteForce!)
     * Upstream GetTipStateBruteForce (commit 3c4b1c7) uses Ward77 Pade(13) expm(Q*t)
     * rather than eigendecomposition so O(p^2) tiny tip probabilities (~1e-20) are
     * never lost to eigendecomposition cancellation. Since ancRECON runs once at the
     * end of corHMM(), computing Pade(13) P_uniq for the tip pass costs <1-3ms. */
    SEXP s_tip_out = PROTECT(Rf_allocMatrix(REALSXP, nb_tip, K));
    double *tip_out_col = REAL(s_tip_out);

    if (!get_tips) {
        /* Copy liks_tip directly into col-major R matrix */
        for (int t = 0; t < nb_tip; ++t) {
            for (int k = 0; k < K; ++k) {
                tip_out_col[(size_t)k * (size_t)nb_tip + (size_t)t] =
                    ctx->liks_tip[(size_t)t * (size_t)K + (size_t)k];
            }
        }
    } else {
        if (!az_prepare_transitions(ctx, ctx->Q, 0, n_threads)) {
            free(root_post); free(liks_up); free(node_post);
            UNPROTECT(1);
            return R_NilValue;
        }
        /* Recompute down-pass into ctx->liks_int using exact Pade(13) transitions
         * (safe: node_post is already finalized above). */
        az_prune_downpass(ctx, 0, ctx->liks_tip, 0, -1, 1);

        if (root_mode != 2) {
            /* Recompute up-pass into liks_up using exact Pade(13) transitions */
            for (int i = nb_node - 1; i >= 0; --i) {
                const int focal = ctx->anc[i];
                if (focal == root_id) continue;
                const int focal_int = focal - nb_tip;
                const int pe = ctx->parent_edge[focal];
                const int mother = ctx->edge_parent[pe];
                const int mother_pos = ctx->anc_pos[mother];
                double *v = ctx->v_tmp;
                double *w = ctx->w_tmp;
                if (mother != root_id) {
                    int gp = ctx->edge_parent[ctx->parent_edge[mother]];
                    int gp_pos = ctx->anc_pos[gp];
                    int m_uidx_exact = -1;
                    for (int e = ctx->des_off[gp_pos]; e < ctx->des_off[gp_pos + 1]; ++e) {
                        if (ctx->des_node[e] == mother) { m_uidx_exact = ctx->des_uidx[e]; break; }
                    }
                    az_apply_pv_T(ctx, 0, m_uidx_exact,
                                  liks_up + (size_t)(mother - nb_tip) * (size_t)K, v);
                    if (ctx->has_fixed_nodes) {
                        int fstate = ctx->node_fixed[mother - nb_tip];
                        if (fstate >= 0) {
                            for (int k = 0; k < K; ++k) if ((k % n_obs) != fstate) v[k] = 0.0;
                        }
                    }
                } else {
                    memcpy(v, ctx->root_p_buf, (size_t)K * sizeof(double));
                }
                for (int e = ctx->des_off[mother_pos]; e < ctx->des_off[mother_pos + 1]; ++e) {
                    int sib = ctx->des_node[e];
                    if (sib == focal) continue;
                    int s_uidx = ctx->des_uidx[e];
                    if (sib < nb_tip) {
                        az_apply_pv(ctx, 0, s_uidx, ctx->liks_tip + (size_t)sib * (size_t)K, -1, w);
                    } else {
                        az_apply_pv(ctx, 0, s_uidx, ctx->liks_int + (size_t)(sib - nb_tip) * (size_t)K, -1, w);
                    }
                    for (int k = 0; k < K; ++k) v[k] *= w[k];
                }
                double cs = az_sum_ld(v, K);
                double *up_row = liks_up + (size_t)focal_int * (size_t)K;
                for (int k = 0; k < K; ++k) up_row[k] = v[k] / cs;
            }
            /* Fixed root.p ("yang", NULL, numeric): exact O(N * K^2) Bayes up-pass to tips */
            for (int t = 0; t < nb_tip; ++t) {
                const int mother = ctx->edge_parent[ctx->parent_edge[t]];
                const int mother_pos = ctx->anc_pos[mother];
                double *v = ctx->v_tmp;
                double *w = ctx->w_tmp;
                if (mother != root_id) {
                    int gp = ctx->edge_parent[ctx->parent_edge[mother]];
                    int gp_pos = ctx->anc_pos[gp];
                    int m_uidx = -1;
                    for (int e = ctx->des_off[gp_pos]; e < ctx->des_off[gp_pos + 1]; ++e) {
                        if (ctx->des_node[e] == mother) { m_uidx = ctx->des_uidx[e]; break; }
                    }
                    az_apply_pv_T(ctx, 0, m_uidx,
                                  liks_up + (size_t)(mother - nb_tip) * (size_t)K, v);
                    if (ctx->has_fixed_nodes) {
                        int fstate = ctx->node_fixed[mother - nb_tip];
                        if (fstate >= 0) {
                            for (int k = 0; k < K; ++k) if ((k % n_obs) != fstate) v[k] = 0.0;
                        }
                    }
                } else {
                    memcpy(v, ctx->root_p_buf, (size_t)K * sizeof(double));
                }
                int t_uidx = -1;
                for (int e = ctx->des_off[mother_pos]; e < ctx->des_off[mother_pos + 1]; ++e) {
                    int sib = ctx->des_node[e];
                    if (sib == t) { t_uidx = ctx->des_uidx[e]; continue; }
                    int s_uidx = ctx->des_uidx[e];
                    if (sib < nb_tip) {
                        az_apply_pv(ctx, 0, s_uidx, ctx->liks_tip + (size_t)sib * (size_t)K, -1, w);
                    } else {
                        az_apply_pv(ctx, 0, s_uidx, ctx->liks_int + (size_t)(sib - nb_tip) * (size_t)K, -1, w);
                    }
                    for (int k = 0; k < K; ++k) v[k] *= w[k];
                }
                az_apply_pv_T(ctx, 0, t_uidx, v, w);
                const double *lt = ctx->liks_tip + (size_t)t * (size_t)K;
                double sum_p = 0.0;
                for (int k = 0; k < K; ++k) {
                    double val = (lt[k] != 0.0 && !drop_mask[k]) ? (lt[k] * w[k]) : 0.0;
                    if (val < 0.0) val = 0.0;
                    v[k] = val;
                    sum_p += val;
                }
                /* No normalizable mass: R penalizes each candidate separately.
                 * Recompute nodes too, since eigen roundoff can mask impossibility. */
                if (!(sum_p > 0.0) || !R_FINITE(sum_p)) {
                    free(root_post); free(liks_up); free(node_post);
                    UNPROTECT(1);
                    return R_NilValue;
                }
                for (int k = 0; k < K; ++k) {
                    tip_out_col[(size_t)k * (size_t)nb_tip + (size_t)t] =
                        v[k] / sum_p;
                }
            }
        } else {
            /* root_mode == 2 ("maddfitz"): exact O(N * K^3) root-Jacobian propagation with Pade(13)! */
            if (K > 256) {
                free(root_post); free(liks_up); free(node_post);
                UNPROTECT(1);
                return R_NilValue;
            }
            const size_t KK = (size_t)K * (size_t)K;
            double *M_up = (double *)calloc((size_t)nb_node * KK, sizeof(double));
            double *P_edge = (double *)malloc(KK * sizeof(double));
            double *M_tmp  = (double *)malloc(KK * sizeof(double));
            double *M_child = (double *)malloc(KK * sizeof(double));
            if (!M_up || !P_edge || !M_tmp || !M_child) {
                free(M_up); free(P_edge); free(M_tmp); free(M_child);
                free(root_post); free(liks_up); free(node_post);
                UNPROTECT(1);
                Rf_error("az_corhmm_anc_marginal: out of memory in maddfitz tip pass");
            }
            /* Initialize M_up[root_int = 0] = I_K */
            for (int k = 0; k < K; ++k) M_up[(size_t)k * (size_t)(K + 1)] = 1.0;

            /* Top-down traversal over internal nodes */
            const double one = 1.0, zero = 0.0;
            for (int i = nb_node - 1; i >= 0; --i) {
                const int parent = ctx->anc[i];
                const int p_int = parent - nb_tip;
                const double *Mp = M_up + (size_t)p_int * KK;
                const int e_start = ctx->des_off[i];
                const int e_end   = ctx->des_off[i + 1];

                for (int e = e_start; e < e_end; ++e) {
                    const int child = ctx->des_node[e];
                    const int c_uidx = ctx->des_uidx[e];

                    /* Compute sibling product S_c using exact Pade(13) P_uniq */
                    double *S = ctx->v_tmp;
                    double *w = ctx->w_tmp;
                    for (int k = 0; k < K; ++k) S[k] = 1.0;
                    if (ctx->has_fixed_nodes) {
                        int fstate = ctx->node_fixed[p_int];
                        if (fstate >= 0) {
                            for (int k = 0; k < K; ++k) if ((k % n_obs) != fstate) S[k] = 0.0;
                        }
                    }
                    for (int es = e_start; es < e_end; ++es) {
                        if (es == e) continue;
                        int sib = ctx->des_node[es];
                        int s_uidx = ctx->des_uidx[es];
                        if (sib < nb_tip) {
                            az_apply_pv(ctx, 0, s_uidx, ctx->liks_tip + (size_t)sib * (size_t)K, -1, w);
                        } else {
                            az_apply_pv(ctx, 0, s_uidx, ctx->liks_int + (size_t)(sib - nb_tip) * (size_t)K, -1, w);
                        }
                        for (int k = 0; k < K; ++k) S[k] *= w[k];
                    }

                    memcpy(P_edge, ctx->P_uniq + (size_t)c_uidx * KK, KK * sizeof(double));

                    /* M_tmp = Mp * diag(S) */
                    for (int col = 0; col < K; ++col) {
                        double sc = S[col];
                        const double *mp_col = Mp + (size_t)col * (size_t)K;
                        double *mt_col = M_tmp + (size_t)col * (size_t)K;
                        for (int row = 0; row < K; ++row) mt_col[row] = mp_col[row] * sc;
                    }
                    /* M_child = M_tmp * P_edge */
                    AZ_LA(dgemm)("N", "N", &K, &K, &K, &one, M_tmp, &K, P_edge, &K, &zero, M_child, &K FCONE FCONE);

                    double max_a = 0.0;
                    for (size_t idx = 0; idx < KK; ++idx) {
                        double a = fabs(M_child[idx]);
                        if (a > max_a) max_a = a;
                    }
                    if (max_a > 0.0) {
                        for (size_t idx = 0; idx < KK; ++idx) M_child[idx] /= max_a;
                    }

                    if (child >= nb_tip) {
                        memcpy(M_up + (size_t)(child - nb_tip) * KK, M_child, KK * sizeof(double));
                    } else {
                        /* Evaluate exact maddfitz log-likelihood for each admissible tip state s:
                         * L_root(s) = column s of M_child;
                         * log weight(s) = log(cmax) + log(sum_r (u_r^2) / sum_r (u_r)), u = col_s / cmax */
                        const double *lt = ctx->liks_tip + (size_t)child * (size_t)K;
                        double best_ll = -1e300;
                        double state_ll[256];
                        int active[256];
                        for (int s = 0; s < K; ++s) {
                            active[s] = (lt[s] != 0.0 && !drop_mask[s]) ? 1 : 0;
                            state_ll[s] = -1e300;
                            if (active[s]) {
                                const double *col_s = M_child + (size_t)s * (size_t)K;
                                double cmax = 0.0;
                                for (int r = 0; r < K; ++r) {
                                    double a = fabs(col_s[r]);
                                    if (a > cmax) cmax = a;
                                }
                                double val = -1e300;
                                if (cmax > 0.0) {
                                    double s1 = 0.0, s2 = 0.0;
                                    for (int r = 0; r < K; ++r) {
                                        double u = col_s[r] / cmax;
                                        s1 += u;
                                        s2 += u * u;
                                    }
                                    if (s1 > 0.0 && s2 > 0.0) {
                                        val = log(cmax) + log(s2 / s1);
                                    }
                                }
                                state_ll[s] = val;
                                if (val > best_ll) best_ll = val;
                            }
                        }
                        double sum_e = 0.0;
                        for (int s = 0; s < K; ++s) {
                            if (active[s]) {
                                state_ll[s] = exp(state_ll[s] - best_ll);
                                sum_e += state_ll[s];
                            } else {
                                state_ll[s] = 0.0;
                            }
                        }
                        if (!(sum_e > 0.0) || !R_FINITE(sum_e)) {
                            free(M_up); free(P_edge); free(M_tmp); free(M_child);
                            free(root_post); free(liks_up); free(node_post);
                            UNPROTECT(1);
                            return R_NilValue;
                        }
                        for (int s = 0; s < K; ++s) {
                            tip_out_col[(size_t)s * (size_t)nb_tip + (size_t)child] =
                                state_ll[s] / sum_e;
                        }
                    }
                }
            }
            free(M_up); free(P_edge); free(M_tmp); free(M_child);
        }
    }

    /* Pack node_post (row-major nb_node x K) into col-major R matrix */
    SEXP s_node_out = PROTECT(Rf_allocMatrix(REALSXP, nb_node, K));
    double *node_out_col = REAL(s_node_out);
    for (int i = 0; i < nb_node; ++i) {
        for (int k = 0; k < K; ++k) {
            node_out_col[(size_t)k * (size_t)nb_node + (size_t)i] =
                node_post[(size_t)i * (size_t)K + (size_t)k];
        }
    }

    SEXP res = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(res, 0, s_node_out);
    SET_VECTOR_ELT(res, 1, s_tip_out);

    free(root_post);
    free(liks_up);
    free(node_post);
    UNPROTECT(3);
    return res;
}

/* =========================================================================
 * R .Call entry point 4: az_corhmm_anc_scaled
 * ========================================================================= */
SEXP az_corhmm_anc_scaled_c(
    SEXP s_ext,
    SEXP s_p_pos,
    SEXP s_root_mode,
    SEXP s_root_p_num,
    SEXP s_n_threads
) {
    az_corhmm_ctx *ctx = (az_corhmm_ctx *)R_ExternalPtrAddr(s_ext);
    if (!ctx) Rf_error("az_corhmm_anc_scaled: invalid/NULL context pointer");

    const int nb_tip = ctx->nb_tip;
    const int nb_node = ctx->nb_node;
    const int K = ctx->K;
    const int root_mode = INTEGER(s_root_mode)[0];
    const int n_threads = INTEGER(s_n_threads)[0];

    az_fill_Q(ctx, REAL(s_p_pos));
    if (root_mode == 1) {
        int nullity = az_null_space_1d(K, ctx->Q, ctx->root_p_buf,
                                       ctx->q_copy, ctx->jpvt, ctx->tau,
                                       ctx->dwork, ctx->lwork_d);
        if (nullity != 1) return R_NilValue;
    }

    int eig_mode = az_decompose_Q(ctx, ctx->Q, NULL, 1e-8, 1e-6);
    if (!az_prepare_transitions(ctx, ctx->Q, eig_mode, n_threads)) return R_NilValue;
    if (ctx->n_tip_pat > 0 && eig_mode > 0) az_precompute_vi_tips(ctx, eig_mode);

    /* Upstream ancRECON(method = "scaled") does NOT apply phy$node.label fixed-node masking */
    az_prune_downpass(ctx, eig_mode, ctx->liks_tip, (ctx->n_tip_pat > 0 && eig_mode > 0), -1, 0);

    double *root_lik = ctx->liks_int;
    if (root_mode == 0) {
        int n_valid = 0;
        for (int i = 0; i < K; ++i) {
            double col_pos = 0.0, row_pos = 0.0;
            for (int j = 0; j < K; ++j) {
                double q_ji = ctx->Q[(size_t)i * (size_t)K + (size_t)j];
                double q_ij = ctx->Q[(size_t)j * (size_t)K + (size_t)i];
                if (q_ji >= 0.0) col_pos += q_ji;
                if (q_ij >= 0.0) row_pos += q_ij;
            }
            double eq = col_pos / (col_pos + row_pos);
            if (!ISNAN(eq)) { ctx->root_p_buf[i] = 1.0; n_valid++; }
            else ctx->root_p_buf[i] = 0.0;
        }
        double inv_n = (n_valid > 0) ? (1.0 / (double)n_valid) : R_PosInf;
        for (int i = 0; i < K; ++i) ctx->root_p_buf[i] *= inv_n;
    } else if (root_mode == 2) {
        double rs = az_sum_ld(root_lik, K);
        for (int i = 0; i < K; ++i) ctx->root_p_buf[i] = root_lik[i] / rs;
    } else if (root_mode == 3) {
        memcpy(ctx->root_p_buf, REAL(s_root_p_num), (size_t)K * sizeof(double));
    }

    for (int k = 0; k < K; ++k) root_lik[k] *= ctx->root_p_buf[k];
    double rs = az_sum_ld(root_lik, K);
    for (int k = 0; k < K; ++k) root_lik[k] /= rs;

    SEXP s_node_out = PROTECT(Rf_allocMatrix(REALSXP, nb_node, K));
    double *node_out_col = REAL(s_node_out);
    for (int i = 0; i < nb_node; ++i) {
        for (int k = 0; k < K; ++k) {
            node_out_col[(size_t)k * (size_t)nb_node + (size_t)i] =
                ctx->liks_int[(size_t)i * (size_t)K + (size_t)k];
        }
    }
    SEXP s_tip_out = PROTECT(Rf_allocMatrix(REALSXP, nb_tip, K));
    double *tip_out_col = REAL(s_tip_out);
    for (int t = 0; t < nb_tip; ++t) {
        for (int k = 0; k < K; ++k) {
            tip_out_col[(size_t)k * (size_t)nb_tip + (size_t)t] =
                ctx->liks_tip[(size_t)t * (size_t)K + (size_t)k];
        }
    }
    SEXP res = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(res, 0, s_node_out);
    SET_VECTOR_ELT(res, 1, s_tip_out);
    UNPROTECT(3);
    return res;
}
