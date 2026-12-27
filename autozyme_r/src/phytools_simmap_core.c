/*
 * C99 + runtime-resolved BLAS/LAPACK + bit-exact <Rmath.h> kernel for
 * autozyme's `phytools_simmap` patch (`phytools::fitMk` & `phytools::make.simmap`).
 *
 * Lifted from converged, audit-hardened task `test_phytools_simmap/pipeline/run.R`:
 *   1. Persistent 64-byte-aligned ExternalPtr workspace (`az_phytools_fitmk_ctx_create_c`)
 *      for zero-GC CSR postorder pruning in `fitMk`.
 *   2. Exact matrix exponentials on unique branch lengths:
 *      - Symmetric `Q`: calls `ape`'s native `mat_expo` via passed `NativeSymbol`
 *        with `vmaxget()`/`vmaxset()` L1 recycling (0-ULP match to `ape::matexpo`).
 *      - Asymmetric `Q`: C99 port of `expm::expm(method = "Higham08.b")` using
 *        runtime-resolved LAPACK `dgebal` + `dgemm` + `dgesv`, returning `R_NilValue`
 *        for R `.EXPM` fallback on non-finite/singular matrices.
 *   3. Bit-exact `<Rmath.h>` Gillespie rejection-sampled stochastic character
 *      mapping (`az_phytools_simmap_batch_c`) preserving exact `.Random.seed`,
 *      NaN/impossible-data error parity, periodic `R_CheckUserInterrupt()` inside
 *      rejection loops, `R_alloc` longjmp-safe scratch, and custom tree attributes.
 *   4. Runtime BLAS/LAPACK symbol resolution from the running R process's own
 *      loaded BLAS & LAPACK libraries (`GetModuleHandleA` on Windows; `dlopen`
 *      of R's `sessionInfo()$BLAS` / `base::La_library()` + `RTLD_DEFAULT` on
 *      Unix), avoiding link-time Makevars changes and guaranteeing matched
 *      BLAS/LAPACK between R and C on all platforms.
 */

#ifndef _WIN32
# ifndef _GNU_SOURCE
#  define _GNU_SOURCE
# endif
#endif

#define USE_FC_LEN_T
#include <R.h>
#include <Rinternals.h>
#include <Rmath.h>
#include <R_ext/BLAS.h>
#include <R_ext/Lapack.h>
#include <R_ext/Rdynload.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef FCONE
# define FCONE
#endif
#ifndef FCLEN
# define FCLEN
#endif

#if defined(__GNUC__) && !defined(__clang__)
# pragma GCC optimize("O2,no-tree-vectorize")
#elif defined(__clang__)
# pragma clang fp contract(off)
#endif

#ifdef _WIN32
# include <windows.h>
#else
# include <dlfcn.h>
#endif

/* =========================================================================
 * Exact helpers (inlined from autozyme_r_exact.h)
 * ========================================================================= */

static inline void *az_ps_aligned_calloc64(size_t count, size_t elem_size, void **raw_out) {
    size_t total = count * elem_size + 64U;
    void *raw = calloc(1U, total);
    if (raw == NULL) {
        if (raw_out != NULL) *raw_out = NULL;
        return NULL;
    }
    if (raw_out != NULL) *raw_out = raw;
    uintptr_t aligned = ((uintptr_t)raw + 63U) & ~(uintptr_t)63U;
    return (void *)aligned;
}

static inline double az_ps_r_sum_ldouble(const double *x, size_t n) {
    long double acc = 0.0L;
    for (size_t i = 0; i < n; ++i) {
        acc += (long double)x[i];
    }
    return (double)acc;
}

/* =========================================================================
 * Runtime BLAS / LAPACK symbol dispatch
 * ========================================================================= */

typedef void (*az_ps_dgemm_fn)(const char*, const char*, const int*, const int*, const int*,
                               const double*, const double*, const int*, const double*, const int*,
                               const double*, double*, const int* FCLEN FCLEN);
typedef void (*az_ps_dgemv_fn)(const char*, const int*, const int*, const double*,
                               const double*, const int*, const double*, const int*,
                               const double*, double*, const int* FCLEN);
typedef void (*az_ps_dgebal_fn)(const char*, const int*, double*, const int*,
                                int*, int*, double*, int* FCLEN);
typedef void (*az_ps_dgesv_fn)(const int*, const int*, double*, const int*, int*,
                               double*, const int*, int*);

static struct {
    int ready;
    az_ps_dgemm_fn  dgemm;
    az_ps_dgemv_fn  dgemv;
    az_ps_dgebal_fn dgebal;
    az_ps_dgesv_fn  dgesv;
} g_az_ps_la = {0};

#ifdef _WIN32
static void *az_ps_win_sym(HMODULE primary, HMODULE fallback, const char *name) {
    void *p = primary ? (void *)GetProcAddress(primary, name) : NULL;
    if (!p && fallback) p = (void *)GetProcAddress(fallback, name);
    return p;
}

static int az_ps_ensure_blas_lapack(const char *blas_path, const char *lapack_path) {
    (void)blas_path;
    (void)lapack_path;
    if (g_az_ps_la.ready) return 1;
    HMODULE hBlas = GetModuleHandleA("Rblas.dll");
    HMODULE hLap  = GetModuleHandleA("Rlapack.dll");
    if (!hLap) {
        HMODULE hRef = hBlas ? hBlas : GetModuleHandleA("R.dll");
        char path[MAX_PATH];
        if (hRef && GetModuleFileNameA(hRef, path, MAX_PATH)) {
            char *slash = strrchr(path, (int)92);
            if (!slash) slash = strrchr(path, (int)47);
            if (slash && (size_t)(slash - path) + 13U < MAX_PATH) {
                strcpy(slash + 1, "Rlapack.dll");
                hLap = LoadLibraryA(path);
            }
        }
    }
    if (!hBlas || !hLap) return 0;

    g_az_ps_la.dgemm  = (az_ps_dgemm_fn)  az_ps_win_sym(hBlas, hLap, "dgemm_");
    g_az_ps_la.dgemv  = (az_ps_dgemv_fn)  az_ps_win_sym(hBlas, hLap, "dgemv_");
    g_az_ps_la.dgebal = (az_ps_dgebal_fn) az_ps_win_sym(hLap, hBlas, "dgebal_");
    g_az_ps_la.dgesv  = (az_ps_dgesv_fn)  az_ps_win_sym(hLap, hBlas, "dgesv_");

    if (!g_az_ps_la.dgemm || !g_az_ps_la.dgemv || !g_az_ps_la.dgebal || !g_az_ps_la.dgesv) {
        return 0;
    }
    g_az_ps_la.ready = 1;
    return 1;
}
#else
static void *az_ps_unix_sym(void *primary, void *secondary, const char *name) {
    void *p = primary ? dlsym(primary, name) : NULL;
    if (!p) p = dlsym(RTLD_DEFAULT, name);
    if (!p && secondary) p = dlsym(secondary, name);
    return p;
}

static int az_ps_ensure_blas_lapack(const char *blas_path, const char *lapack_path) {
    if (g_az_ps_la.ready) return 1;
    void *hBlas = NULL;
    void *hLap  = NULL;
    if (blas_path && blas_path[0] != '\0') {
        hBlas = dlopen(blas_path, RTLD_LAZY | RTLD_LOCAL);
    }
    if (lapack_path && lapack_path[0] != '\0') {
        hLap = dlopen(lapack_path, RTLD_LAZY | RTLD_LOCAL);
    }

    g_az_ps_la.dgemm  = (az_ps_dgemm_fn)  az_ps_unix_sym(hBlas, hLap, "dgemm_");
    g_az_ps_la.dgemv  = (az_ps_dgemv_fn)  az_ps_unix_sym(hBlas, hLap, "dgemv_");
    g_az_ps_la.dgebal = (az_ps_dgebal_fn) az_ps_unix_sym(hLap, hBlas, "dgebal_");
    g_az_ps_la.dgesv  = (az_ps_dgesv_fn)  az_ps_unix_sym(hLap, hBlas, "dgesv_");

    if (!g_az_ps_la.dgemm || !g_az_ps_la.dgemv || !g_az_ps_la.dgebal || !g_az_ps_la.dgesv) {
        return 0;
    }
    g_az_ps_la.ready = 1;
    return 1;
}
#endif

#define AZ_PS_DGEMM(...)  g_az_ps_la.dgemm(__VA_ARGS__)
#define AZ_PS_DGEMV(...)  g_az_ps_la.dgemv(__VA_ARGS__)
#define AZ_PS_DGEBAL(...) g_az_ps_la.dgebal(__VA_ARGS__)
#define AZ_PS_DGESV(...)  g_az_ps_la.dgesv(__VA_ARGS__)

SEXP az_phytools_probe_symbols_c(SEXP s_blas_path, SEXP s_lapack_path) {
    const char *bp = "";
    const char *lp = "";
    if (isString(s_blas_path) && LENGTH(s_blas_path) > 0 && STRING_ELT(s_blas_path, 0) != NA_STRING) {
        bp = CHAR(STRING_ELT(s_blas_path, 0));
    }
    if (isString(s_lapack_path) && LENGTH(s_lapack_path) > 0 && STRING_ELT(s_lapack_path, 0) != NA_STRING) {
        lp = CHAR(STRING_ELT(s_lapack_path, 0));
    }
    return ScalarLogical(az_ps_ensure_blas_lapack(bp, lp) ? TRUE : FALSE);
}

/* =========================================================================
 * C99 Higham08.b Matrix Exponential (Asymmetric `Q`)
 * ========================================================================= */

typedef void (*az_ps_ape_mat_expo_fn)(double *, int *);

static int az_ps_expm_higham08b(double *A, int n, double *work, int *ipiv) {
    if (n <= 0) return 1;
    if (n == 1) {
        if (!R_FINITE(A[0])) return 0;
        A[0] = exp(A[0]);
        return 1;
    }
    if (!g_az_ps_la.ready) return 0;

    const size_t nn = (size_t)n * (size_t)n;
    double *scale_p = work;
    double *scale_s = scale_p + n;
    double *B       = scale_s + n;
    double *B2      = B  + nn;
    double *B4      = B2 + nn;
    double *B6      = B4 + nn;
    double *U       = B6 + nn;
    double *V       = U  + nn;
    double *T1      = V  + nn;
    double *T2      = T1 + nn;

    int ilo_p = 1, ihi_p = n, ilo_s = 1, ihi_s = n, info = 0;
    AZ_PS_DGEBAL("P", &n, A, &n, &ilo_p, &ihi_p, scale_p, &info FCONE);
    if (info != 0) return 0;
    AZ_PS_DGEBAL("S", &n, A, &n, &ilo_s, &ihi_s, scale_s, &info FCONE);
    if (info != 0) return 0;

    double nA = 0.0;
    for (int j = 0; j < n; ++j) {
        double col_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double v = fabs(A[i + j * n]);
            if (!R_FINITE(v)) return 0;
            col_sum += v;
        }
        if (col_sum > nA) nA = col_sum;
    }
    if (!R_FINITE(nA)) return 0;

    const double one = 1.0, zero = 0.0;

    if (nA <= 2.1) {
        static const double t_thr[4] = {0.015, 0.25, 0.95, 2.1};
        static const double C_tbl[4][10] = {
            {120.0, 60.0, 12.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
            {30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0, 0.0, 0.0, 0.0, 0.0},
            {17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0, 0.0, 0.0},
            {17643225600.0, 8821612800.0, 2075673600.0, 302702400.0, 30270240.0, 2162160.0, 110880.0, 3960.0, 90.0, 1.0}
        };
        int l = 1;
        while (l < 4 && !(nA <= t_thr[l - 1])) ++l;
        const double *Cl = C_tbl[l - 1];

        AZ_PS_DGEMM("N", "N", &n, &n, &n, &one, A, &n, A, &n, &zero, B2, &n FCONE FCONE);
        memset(B, 0, nn * sizeof(double));
        memset(U, 0, nn * sizeof(double));
        memset(V, 0, nn * sizeof(double));
        for (int i = 0; i < n; ++i) {
            B[i + i * n] = 1.0;
            U[i + i * n] = Cl[1];
            V[i + i * n] = Cl[0];
        }
        for (int k = 1; k <= l; ++k) {
            AZ_PS_DGEMM("N", "N", &n, &n, &n, &one, B, &n, B2, &n, &zero, T1, &n FCONE FCONE);
            memcpy(B, T1, nn * sizeof(double));
            const double cu = Cl[2 * k + 1];
            const double cv = Cl[2 * k];
            for (size_t idx = 0; idx < nn; ++idx) {
                U[idx] += cu * B[idx];
                V[idx] += cv * B[idx];
            }
        }
        AZ_PS_DGEMM("N", "N", &n, &n, &n, &one, A, &n, U, &n, &zero, T1, &n FCONE FCONE);
        for (size_t idx = 0; idx < nn; ++idx) {
            T2[idx] = V[idx] - T1[idx];
            A[idx]  = V[idx] + T1[idx];
        }
        AZ_PS_DGESV(&n, &n, T2, &n, ipiv, A, &n, &info);
        if (info != 0) return 0;
    } else {
        static const double c13[14] = {
            64764752532480000.0, 32382376266240000.0, 7771770303897600.0,
            1187353796428800.0, 129060195264000.0, 10559470521600.0,
            670442572800.0, 33522128640.0, 1323241920.0, 40840800.0,
            960960.0, 16380.0, 182.0, 1.0
        };
        double s_d = log2(nA / 5.4);
        int s = 0;
        if (s_d > 0.0) {
            if (s_d > 1000.0) return 0;
            s = (int)ceil(s_d);
            double scale_inv = ldexp(1.0, -s);
            for (size_t idx = 0; idx < nn; ++idx) B[idx] = A[idx] * scale_inv;
        } else {
            memcpy(B, A, nn * sizeof(double));
        }

        AZ_PS_DGEMM("N", "N", &n, &n, &n, &one, B,  &n, B,  &n, &zero, B2, &n FCONE FCONE);
        AZ_PS_DGEMM("N", "N", &n, &n, &n, &one, B2, &n, B2, &n, &zero, B4, &n FCONE FCONE);
        AZ_PS_DGEMM("N", "N", &n, &n, &n, &one, B2, &n, B4, &n, &zero, B6, &n FCONE FCONE);

        for (size_t idx = 0; idx < nn; ++idx) {
            T1[idx] = c13[13] * B6[idx] + c13[11] * B4[idx] + c13[9] * B2[idx];
        }
        AZ_PS_DGEMM("N", "N", &n, &n, &n, &one, B6, &n, T1, &n, &zero, T2, &n FCONE FCONE);
        for (size_t idx = 0; idx < nn; ++idx) {
            T2[idx] = T2[idx] + c13[7] * B6[idx] + c13[5] * B4[idx] + c13[3] * B2[idx];
        }
        for (int i = 0; i < n; ++i) T2[i + i * n] += c13[1];
        AZ_PS_DGEMM("N", "N", &n, &n, &n, &one, B, &n, T2, &n, &zero, U, &n FCONE FCONE);

        for (size_t idx = 0; idx < nn; ++idx) {
            T1[idx] = c13[12] * B6[idx] + c13[10] * B4[idx] + c13[8] * B2[idx];
        }
        AZ_PS_DGEMM("N", "N", &n, &n, &n, &one, B6, &n, T1, &n, &zero, V, &n FCONE FCONE);
        for (size_t idx = 0; idx < nn; ++idx) {
            V[idx] = V[idx] + c13[6] * B6[idx] + c13[4] * B4[idx] + c13[2] * B2[idx];
        }
        for (int i = 0; i < n; ++i) V[i + i * n] += c13[0];

        for (size_t idx = 0; idx < nn; ++idx) {
            T2[idx] = V[idx] - U[idx];
            A[idx]  = V[idx] + U[idx];
        }
        AZ_PS_DGESV(&n, &n, T2, &n, ipiv, A, &n, &info);
        if (info != 0) return 0;

        for (int t = 0; t < s; ++t) {
            AZ_PS_DGEMM("N", "N", &n, &n, &n, &one, A, &n, A, &n, &zero, T1, &n FCONE FCONE);
            memcpy(A, T1, nn * sizeof(double));
        }
    }

    for (int j = 0; j < n; ++j) {
        const double inv_dj = 1.0 / scale_s[j];
        for (int i = 0; i < n; ++i) {
            A[i + j * n] *= (scale_s[i] * inv_dj);
        }
    }
    if (ilo_p > 1) {
        for (int i = ilo_p - 1; i >= 1; --i) {
            int p = (int)scale_p[i - 1];
            if (p != i && p >= 1 && p <= n) {
                int ci = i - 1, cp = p - 1;
                for (int r = 0; r < n; ++r) {
                    double tmp = A[r + ci * n];
                    A[r + ci * n] = A[r + cp * n];
                    A[r + cp * n] = tmp;
                }
                for (int c = 0; c < n; ++c) {
                    double tmp = A[ci + c * n];
                    A[ci + c * n] = A[cp + c * n];
                    A[cp + c * n] = tmp;
                }
            }
        }
    }
    if (ihi_p < n) {
        for (int i = ihi_p + 1; i <= n; ++i) {
            int p = (int)scale_p[i - 1];
            if (p != i && p >= 1 && p <= n) {
                int ci = i - 1, cp = p - 1;
                for (int r = 0; r < n; ++r) {
                    double tmp = A[r + ci * n];
                    A[r + ci * n] = A[r + cp * n];
                    A[r + cp * n] = tmp;
                }
                for (int c = 0; c < n; ++c) {
                    double tmp = A[ci + c * n];
                    A[ci + c * n] = A[cp + c * n];
                    A[cp + c * n] = tmp;
                }
            }
        }
    }
    return 1;
}

static inline int az_ps_mat_is_symmetric_exact(const double *Q, int m) {
    for (int c = 0; c < m; ++c) {
        for (int r = c + 1; r < m; ++r) {
            if (Q[r + c * m] != Q[c + r * m]) return 0;
        }
    }
    return 1;
}

/* =========================================================================
 * Persistent `fitMk` CSR Postorder Workspace
 * ========================================================================= */

typedef struct {
    int N;
    int M;
    int m;
    int n_parents;
    int n_edges;
    int n_uniq;
    int root_node0;
    int pi_mode;         /* 0 = numeric pi_vec, 1 = fitzjohn */
    size_t vec_stride;   /* 64B aligned >= m */
    size_t slice_stride; /* 64B aligned >= m * m */

    int *parent_node0;   /* n_parents */
    int *edge_off;       /* n_parents + 1 */
    int *child_node0;    /* n_edges */
    int *edge_uidx0;     /* n_edges */
    int *tip_state0;     /* N: 0..m-1 if 1-hot tip, -1 otherwise */
    int *rate_map0;      /* m * m: 0 -> 0.0, 1..k -> p[idx - 1] */
    int *expm_ipiv;      /* m */
    double *u_el;        /* n_uniq */
    double *pi_given;    /* m */

    az_ps_ape_mat_expo_fn mat_expo_fn;

    void *raw_main;
    double *P_all;       /* n_uniq * slice_stride */
    double *liks;        /* (N + M) * vec_stride */
    double *tip_init;    /* N * vec_stride */
    double *comp;        /* M (indexed by node_id0 - N in ascending node order!) */
    double *Q_mat;       /* slice_stride */
    double *pi_out;      /* vec_stride */
    double *vv_buf;      /* vec_stride */
    double *v_buf;       /* vec_stride */
    double *expm_work;   /* 2*m + 8*m*m */
} AzPhytoolsFitMkCtx;

static void az_ps_fitmk_ctx_free(AzPhytoolsFitMkCtx *ctx) {
    if (!ctx) return;
    free(ctx->parent_node0);
    free(ctx->edge_off);
    free(ctx->child_node0);
    free(ctx->edge_uidx0);
    free(ctx->tip_state0);
    free(ctx->rate_map0);
    free(ctx->expm_ipiv);
    free(ctx->u_el);
    free(ctx->pi_given);
    free(ctx->raw_main);
    free(ctx);
}

static void az_ps_fitmk_ctx_finalizer(SEXP ext) {
    AzPhytoolsFitMkCtx *ctx = (AzPhytoolsFitMkCtx *) R_ExternalPtrAddr(ext);
    if (!ctx) return;
    az_ps_fitmk_ctx_free(ctx);
    R_ClearExternalPtr(ext);
}

SEXP az_phytools_extptr_is_null_c(SEXP s_ext) {
    if (TYPEOF(s_ext) != EXTPTRSXP) return ScalarLogical(TRUE);
    return ScalarLogical(R_ExternalPtrAddr(s_ext) == NULL);
}

SEXP az_phytools_fitmk_ctx_create_c(
    SEXP s_N,
    SEXP s_M,
    SEXP s_m,
    SEXP s_root_node0,
    SEXP s_pi_mode,
    SEXP s_pi_vec,
    SEXP s_parent_node0,
    SEXP s_edge_off,
    SEXP s_child_node0,
    SEXP s_edge_uidx0,
    SEXP s_u_el,
    SEXP s_tip_xx,
    SEXP s_rate_map0,
    SEXP s_mat_expo_sym
) {
    if (!g_az_ps_la.ready) {
        Rf_error("az_phytools_fitmk_ctx_create: BLAS/LAPACK symbols not initialized");
    }
    if (!Rf_inherits(s_mat_expo_sym, "NativeSymbol")) {
        Rf_error("az_phytools_fitmk_ctx_create: s_mat_expo_sym must be a NativeSymbol");
    }
    az_ps_ape_mat_expo_fn fn = (az_ps_ape_mat_expo_fn) R_ExternalPtrAddrFn(s_mat_expo_sym);
    if (!fn) {
        Rf_error("az_phytools_fitmk_ctx_create: null mat_expo function pointer");
    }

    AzPhytoolsFitMkCtx *ctx = (AzPhytoolsFitMkCtx *) calloc(1U, sizeof(AzPhytoolsFitMkCtx));
    if (!ctx) Rf_error("az_phytools_fitmk_ctx_create: out of memory");

    const int N         = INTEGER(s_N)[0];
    const int M         = INTEGER(s_M)[0];
    const int m         = INTEGER(s_m)[0];
    const int n_parents = LENGTH(s_parent_node0);
    const int n_edges   = LENGTH(s_child_node0);
    const int n_uniq    = LENGTH(s_u_el);

    ctx->N            = N;
    ctx->M            = M;
    ctx->m            = m;
    ctx->n_parents    = n_parents;
    ctx->n_edges      = n_edges;
    ctx->n_uniq       = n_uniq;
    ctx->root_node0   = INTEGER(s_root_node0)[0];
    ctx->pi_mode      = INTEGER(s_pi_mode)[0];
    ctx->vec_stride   = ((size_t)m + 7U) & ~(size_t)7U;
    ctx->slice_stride = ((size_t)(m * m) + 7U) & ~(size_t)7U;
    ctx->mat_expo_fn  = fn;

    ctx->parent_node0 = (int *) malloc((size_t)(n_parents > 0 ? n_parents : 1) * sizeof(int));
    ctx->edge_off     = (int *) malloc((size_t)(n_parents + 1) * sizeof(int));
    ctx->child_node0  = (int *) malloc((size_t)(n_edges > 0 ? n_edges : 1) * sizeof(int));
    ctx->edge_uidx0   = (int *) malloc((size_t)(n_edges > 0 ? n_edges : 1) * sizeof(int));
    ctx->tip_state0   = (int *) malloc((size_t)(N > 0 ? N : 1) * sizeof(int));
    ctx->rate_map0    = (int *) malloc((size_t)(m * m > 0 ? m * m : 1) * sizeof(int));
    ctx->expm_ipiv    = (int *) malloc((size_t)(m > 0 ? m : 1) * sizeof(int));
    ctx->u_el         = (double *) malloc((size_t)(n_uniq > 0 ? n_uniq : 1) * sizeof(double));
    ctx->pi_given     = (double *) malloc((size_t)(m > 0 ? m : 1) * sizeof(double));

    if (!ctx->parent_node0 || !ctx->edge_off || !ctx->child_node0 || !ctx->edge_uidx0 ||
        !ctx->tip_state0 || !ctx->rate_map0 || !ctx->expm_ipiv || !ctx->u_el || !ctx->pi_given) {
        az_ps_fitmk_ctx_free(ctx);
        Rf_error("az_phytools_fitmk_ctx_create: out of memory");
    }

    if (n_parents > 0) memcpy(ctx->parent_node0, INTEGER(s_parent_node0), (size_t)n_parents * sizeof(int));
    memcpy(ctx->edge_off, INTEGER(s_edge_off), (size_t)(n_parents + 1) * sizeof(int));
    if (n_edges > 0) {
        memcpy(ctx->child_node0, INTEGER(s_child_node0), (size_t)n_edges * sizeof(int));
        memcpy(ctx->edge_uidx0,  INTEGER(s_edge_uidx0),  (size_t)n_edges * sizeof(int));
    }
    if (m > 0) {
        memcpy(ctx->rate_map0, INTEGER(s_rate_map0), (size_t)(m * m) * sizeof(int));
        memcpy(ctx->pi_given,  REAL(s_pi_vec),       (size_t)m * sizeof(double));
    }
    if (n_uniq > 0) memcpy(ctx->u_el, REAL(s_u_el), (size_t)n_uniq * sizeof(double));

    const size_t ss = ctx->slice_stride;
    const size_t vs = ctx->vec_stride;
    const size_t m_al = ((size_t)M + 7U) & ~(size_t)7U;
    const size_t expm_wlen = (((size_t)(2 * m + 8 * m * m)) + 7U) & ~(size_t)7U;
    const size_t tot =
        (size_t)n_uniq * ss + (size_t)(N + M) * vs + (size_t)N * vs + m_al + ss + 3U * vs + expm_wlen;

    double *base = (double *) az_ps_aligned_calloc64(tot > 0 ? tot : 1U, sizeof(double), &ctx->raw_main);
    if (!base) {
        az_ps_fitmk_ctx_free(ctx);
        Rf_error("az_phytools_fitmk_ctx_create: aligned workspace allocation failed");
    }
    size_t off = 0;
    ctx->P_all     = base + off; off += (size_t)n_uniq * ss;
    ctx->liks      = base + off; off += (size_t)(N + M) * vs;
    ctx->tip_init  = base + off; off += (size_t)N * vs;
    ctx->comp      = base + off; off += m_al;
    ctx->Q_mat     = base + off; off += ss;
    ctx->pi_out    = base + off; off += vs;
    ctx->vv_buf    = base + off; off += vs;
    ctx->v_buf     = base + off; off += vs;
    ctx->expm_work = base + off; off += expm_wlen;

    const double *xx_p = REAL(s_tip_xx);
    for (int t = 0; t < N; ++t) {
        double *dst = ctx->tip_init + (size_t)t * vs;
        int n_ones = 0, n_zeros = 0, one_col = -1;
        for (int c = 0; c < m; ++c) {
            double val = xx_p[t + c * N];
            dst[c] = val;
            if (val == 1.0) { n_ones++; one_col = c; }
            else if (val == 0.0) { n_zeros++; }
        }
        ctx->tip_state0[t] = (n_ones == 1 && n_zeros == m - 1) ? one_col : -1;
    }

    SEXP ext = PROTECT(R_MakeExternalPtr(ctx, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ext, az_ps_fitmk_ctx_finalizer, TRUE);
    UNPROTECT(1);
    return ext;
}

static SEXP az_ps_fitmk_prune_core(AzPhytoolsFitMkCtx *ctx, int all_p_finite, int ret_mode) {
    const int N         = ctx->N;
    const int M         = ctx->M;
    const int m         = ctx->m;
    const int n_parents = ctx->n_parents;
    const int root0     = ctx->root_node0;
    const int pi_mode   = ctx->pi_mode;
    const size_t ss     = ctx->slice_stride;
    const size_t vs     = ctx->vec_stride;

    memcpy(ctx->liks, ctx->tip_init, (size_t)N * vs * sizeof(double));
    memcpy(ctx->pi_out, ctx->pi_given, (size_t)m * sizeof(double));

    double *liks   = ctx->liks;
    double *comp   = ctx->comp;
    double *vv     = ctx->vv_buf;
    double *v_buf  = ctx->v_buf;
    const double *P_all = ctx->P_all;

    const int one_i = 1;
    const double one_d = 1.0, zero_d = 0.0;

    for (int p_idx = 0; p_idx < n_parents; ++p_idx) {
        const int anc = ctx->parent_node0[p_idx];
        for (int r = 0; r < m; ++r) vv[r] = 1.0;

        const int e_start = ctx->edge_off[p_idx];
        const int e_end   = ctx->edge_off[p_idx + 1];
        for (int e = e_start; e < e_end; ++e) {
            const int des = ctx->child_node0[e];
            const double *P = P_all + (size_t)ctx->edge_uidx0[e] * ss;

            if (des < N && ctx->tip_state0[des] >= 0 && all_p_finite) {
                const double *p_col = P + (size_t)ctx->tip_state0[des] * (size_t)m;
                for (int r = 0; r < m; ++r) {
                    vv[r] *= p_col[r];
                }
                continue;
            }

            const double *ch_lik = liks + (size_t)des * vs;

            int fin = all_p_finite;
            if (fin) {
                for (int c = 0; c < m; ++c) {
                    if (!R_FINITE(ch_lik[c])) { fin = 0; break; }
                }
            }
            if (fin) {
                AZ_PS_DGEMV("N", &m, &m, &one_d,
                            P, &m, ch_lik, &one_i, &zero_d, v_buf, &one_i FCONE);
            } else {
                for (int r = 0; r < m; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < m; ++c) s += P[r + c * m] * ch_lik[c];
                    v_buf[r] = s;
                }
            }
            for (int r = 0; r < m; ++r) {
                vv[r] *= v_buf[r];
            }
        }

        if (anc == root0) {
            if (pi_mode == 0) {
                for (int r = 0; r < m; ++r) vv[r] *= ctx->pi_given[r];
            } else if (pi_mode == 1) {
                const double sum_d = az_ps_r_sum_ldouble(vv, (size_t)m);
                for (int r = 0; r < m; ++r) {
                    const double d_r = vv[r];
                    ctx->pi_out[r] = d_r / sum_d;
                    vv[r] = (d_r * d_r) / sum_d; /* exact (D * D) / sum(D) */
                }
            }
        }

        const double ca = az_ps_r_sum_ldouble(vv, (size_t)m);
        comp[anc - N] = ca;
        double *anc_lik = liks + (size_t)anc * vs;
        for (int r = 0; r < m; ++r) {
            anc_lik[r] = vv[r] / ca;
        }
    }

    if (ret_mode == 1) {
        SEXP out = PROTECT(Rf_allocMatrix(REALSXP, M, m));
        double *out_p = REAL(out);
        for (int c = 0; c < m; ++c) {
            for (int nd = 0; nd < M; ++nd) {
                out_p[nd + c * M] = liks[(size_t)(N + nd) * vs + (size_t)c];
            }
        }
        UNPROTECT(1);
        return out;
    }
    if (ret_mode == 2) {
        SEXP out = PROTECT(Rf_allocVector(REALSXP, m));
        memcpy(REAL(out), ctx->pi_out, (size_t)m * sizeof(double));
        UNPROTECT(1);
        return out;
    }

    /* Sum log(comp[N+1 .. N+M]) in ascending node ID order! */
    long double sum_log = 0.0L;
    for (int nd = 0; nd < M; ++nd) {
        if (comp[nd] <= 0.0 || ISNAN(comp[nd])) {
            return ScalarReal(R_PosInf);
        }
        sum_log += (long double)log(comp[nd]);
    }
    double neg_ll = -(double)sum_log;
    if (ISNAN(neg_ll)) {
        return ScalarReal(R_PosInf);
    }
    return ScalarReal(neg_ll);
}

static SEXP az_ps_fitmk_eval_Q_internal(AzPhytoolsFitMkCtx *ctx, const double *Q, int is_sym, int ret_mode) {
    const int m      = ctx->m;
    const int n_uniq = ctx->n_uniq;
    const size_t ss  = ctx->slice_stride;
    const size_t mat_len = (size_t)(m * m);

    for (size_t idx = 0; idx < mat_len; ++idx) {
        if (ISNAN(Q[idx]) || !R_FINITE(Q[idx])) {
            return ScalarReal(1e+50);
        }
    }

    int nr = m;
    int all_p_finite = 1;
    if (is_sym) {
        const void *vmax = vmaxget();
        for (int u = 0; u < n_uniq; ++u) {
            const double t = ctx->u_el[u];
            double *P_u = ctx->P_all + (size_t)u * ss;
            for (size_t idx = 0; idx < mat_len; ++idx) {
                P_u[idx] = Q[idx] * t;
            }
            ctx->mat_expo_fn(P_u, &nr);
            vmaxset(vmax);
            if (all_p_finite) {
                for (size_t idx = 0; idx < mat_len; ++idx) {
                    if (!R_FINITE(P_u[idx])) { all_p_finite = 0; break; }
                }
            }
        }
    } else {
        for (int u = 0; u < n_uniq; ++u) {
            const double t = ctx->u_el[u];
            double *P_u = ctx->P_all + (size_t)u * ss;
            for (size_t idx = 0; idx < mat_len; ++idx) {
                P_u[idx] = Q[idx] * t;
            }
            if (!az_ps_expm_higham08b(P_u, m, ctx->expm_work, ctx->expm_ipiv)) {
                return R_NilValue;
            }
            if (all_p_finite) {
                for (size_t idx = 0; idx < mat_len; ++idx) {
                    if (!R_FINITE(P_u[idx])) { all_p_finite = 0; break; }
                }
            }
        }
    }

    return az_ps_fitmk_prune_core(ctx, all_p_finite, ret_mode);
}

SEXP az_phytools_fitmk_eval_sym_Q_c(SEXP s_ctx, SEXP s_Q, SEXP s_ret_mode) {
    AzPhytoolsFitMkCtx *ctx = (AzPhytoolsFitMkCtx *) R_ExternalPtrAddr(s_ctx);
    if (!ctx) Rf_error("az_phytools_fitmk_eval_sym_Q: null context");
    const double *Q = REAL(s_Q);
    const int is_sym = az_ps_mat_is_symmetric_exact(Q, ctx->m);
    return az_ps_fitmk_eval_Q_internal(ctx, Q, is_sym, INTEGER(s_ret_mode)[0]);
}

SEXP az_phytools_fitmk_eval_sym_p_c(SEXP s_ctx, SEXP s_p, SEXP s_ret_mode) {
    AzPhytoolsFitMkCtx *ctx = (AzPhytoolsFitMkCtx *) R_ExternalPtrAddr(s_ctx);
    if (!ctx) Rf_error("az_phytools_fitmk_eval_sym_p: null context");

    const int m = ctx->m;
    const int k_len = LENGTH(s_p);
    const double *p = REAL(s_p);
    for (int i = 0; i < k_len; ++i) {
        if (ISNAN(p[i]) || !R_FINITE(p[i])) {
            return ScalarReal(1e+50);
        }
    }

    double *Q = ctx->Q_mat;
    const int *rmap = ctx->rate_map0;
    for (int c = 0; c < m; ++c) {
        for (int r = 0; r < m; ++r) {
            int idx = rmap[r + c * m];
            Q[r + c * m] = (idx > 0 && idx <= k_len) ? p[idx - 1] : 0.0;
        }
    }
    for (int r = 0; r < m; ++r) {
        Q[r + r * m] = 0.0;
        long double rsum = 0.0L;
        for (int c = 0; c < m; ++c) rsum += (long double)Q[r + c * m];
        Q[r + r * m] = -(double)rsum;
    }

    const int is_sym = az_ps_mat_is_symmetric_exact(Q, m);
    return az_ps_fitmk_eval_Q_internal(ctx, Q, is_sym, INTEGER(s_ret_mode)[0]);
}

SEXP az_phytools_expm_batch_c(SEXP s_Q, SEXP s_u_el, SEXP s_mat_expo_sym) {
    if (!Rf_inherits(s_mat_expo_sym, "NativeSymbol")) {
        Rf_error("az_phytools_expm_batch: s_mat_expo_sym must be a NativeSymbol");
    }
    az_ps_ape_mat_expo_fn mat_expo_fn = (az_ps_ape_mat_expo_fn) R_ExternalPtrAddrFn(s_mat_expo_sym);
    if (!mat_expo_fn) Rf_error("az_phytools_expm_batch: null mat_expo function pointer");

    SEXP s_dim = Rf_getAttrib(s_Q, R_DimSymbol);
    const int m = INTEGER(s_dim)[0];
    const int n_uniq = LENGTH(s_u_el);
    const size_t mat_len = (size_t)(m * m);
    const double *Q = REAL(s_Q);
    const double *u_el = REAL(s_u_el);
    const int is_sym = az_ps_mat_is_symmetric_exact(Q, m);

    SEXP s_out = PROTECT(Rf_alloc3DArray(REALSXP, m, m, n_uniq));
    double *out = REAL(s_out);

    if (is_sym) {
        int nr = m;
        const void *vmax = vmaxget();
        for (int u = 0; u < n_uniq; ++u) {
            const double t = u_el[u];
            double *P_u = out + (size_t)u * mat_len;
            for (size_t idx = 0; idx < mat_len; ++idx) P_u[idx] = Q[idx] * t;
            mat_expo_fn(P_u, &nr);
            vmaxset(vmax);
        }
    } else {
        double *work = (double *) R_alloc((size_t)(2 * m + 8 * m * m), sizeof(double));
        int *ipiv    = (int *)    R_alloc((size_t)m, sizeof(int));
        for (int u = 0; u < n_uniq; ++u) {
            const double t = u_el[u];
            double *P_u = out + (size_t)u * mat_len;
            for (size_t idx = 0; idx < mat_len; ++idx) P_u[idx] = Q[idx] * t;
            if (!az_ps_expm_higham08b(P_u, m, work, ipiv)) {
                UNPROTECT(1);
                return R_NilValue;
            }
        }
    }
    UNPROTECT(1);
    return s_out;
}

SEXP az_phytools_fitmk_eval_pstack_c(SEXP s_ctx, SEXP s_p_stack, SEXP s_ret_mode) {
    AzPhytoolsFitMkCtx *ctx = (AzPhytoolsFitMkCtx *) R_ExternalPtrAddr(s_ctx);
    if (!ctx) Rf_error("az_phytools_fitmk_eval_pstack: null context");

    const int m      = ctx->m;
    const int n_uniq = ctx->n_uniq;
    const size_t ss  = ctx->slice_stride;
    const size_t mat_len = (size_t)(m * m);
    const double *src = REAL(s_p_stack);

    int all_p_finite = 1;
    for (int u = 0; u < n_uniq; ++u) {
        const double *s_u = src + (size_t)u * mat_len;
        double *d_u = ctx->P_all + (size_t)u * ss;
        memcpy(d_u, s_u, mat_len * sizeof(double));
        if (all_p_finite) {
            for (size_t idx = 0; idx < mat_len; ++idx) {
                if (!R_FINITE(s_u[idx])) { all_p_finite = 0; break; }
            }
        }
    }
    return az_ps_fitmk_prune_core(ctx, all_p_finite, INTEGER(s_ret_mode)[0]);
}

/* =========================================================================
 * Bit-Exact `<Rmath.h>` Gillespie Stochastic Character Mapping (`smap` x `nsim`)
 * ========================================================================= */

static inline int az_ps_rstate(const double *y, int len, double *p_tmp, int *rN_tmp) {
    if (len <= 1) {
        if (len == 1 && !R_FINITE(y[0])) return -1;
        return 0;
    }
    for (int i = 0; i < len; ++i) {
        if (!R_FINITE(y[i])) return -1;
    }
    const double sy = az_ps_r_sum_ldouble(y, (size_t)len);
    if (!R_FINITE(sy) || sy <= 0.0) return -1;
    int any_neg = 0;
    for (int i = 0; i < len; ++i) {
        double v = y[i] / sy;
        if (!R_FINITE(v)) return -1;
        if (v < 0.0) {
            any_neg = 1;
            v = 0.0;
        }
        p_tmp[i] = v;
    }
    if (any_neg) {
        PutRNGstate();
        Rf_warning("Some probabilities (slightly?) < 0. Setting p < 0 to zero.");
        GetRNGstate();
    }
    const double sp = az_ps_r_sum_ldouble(p_tmp, (size_t)len);
    if (!R_FINITE(sp) || sp <= 0.0) return -1;
    rmultinom(1, p_tmp, len, rN_tmp);
    for (int i = 0; i < len; ++i) {
        if (rN_tmp[i] == 1) return i;
    }
    return -1;
}

SEXP az_phytools_simmap_batch_c(
    SEXP s_nsim,
    SEXP s_base_tree,
    SEXP s_N,
    SEXP s_M,
    SEXP s_m,
    SEXP s_root0,
    SEXP s_e1_0,
    SEXP s_e2_0,
    SEXP s_el,
    SEXP s_el_uidx0,
    SEXP s_root_edges0,
    SEXP s_child_off,
    SEXP s_child_edges0,
    SEXP s_P_stack,
    SEXP s_L,
    SEXP s_Q_obj,
    SEXP s_logL_obj,
    SEXP s_state_names,
    SEXP s_me_dimnames,
    SEXP s_tree_names_ext,
    SEXP s_simmap_class,
    SEXP s_order_attr,
    SEXP s_map_order_val,
    SEXP s_extra_attrs
) {
    const int nsim    = INTEGER(s_nsim)[0];
    const int N       = INTEGER(s_N)[0];
    const int M       = INTEGER(s_M)[0];
    const int n_nodes = N + M;
    const int m       = INTEGER(s_m)[0];
    const int root0   = INTEGER(s_root0)[0];
    const int E       = LENGTH(s_e2_0);
    const int n_root_e = LENGTH(s_root_edges0);
    (void)s_e1_0;

    const int *e2_0        = INTEGER(s_e2_0);
    const double *el       = REAL(s_el);
    const int *el_uidx0    = INTEGER(s_el_uidx0);
    const int *root_edges0 = INTEGER(s_root_edges0);
    const int *child_off   = INTEGER(s_child_off);
    const int *child_edges = INTEGER(s_child_edges0);
    const double *P_stack  = REAL(s_P_stack);
    const double *L_mat    = REAL(s_L);
    const double *Q_mat    = REAL(s_Q_obj);

    const int n_base_slots = LENGTH(s_base_tree);
    const size_t mat_len   = (size_t)(m * m);

    /* R_alloc scratch buffers: auto-freed on return, Rf_error, or R_CheckUserInterrupt */
    int *nn_col1   = (int *)    R_alloc((size_t)(E > 0 ? E : 1), sizeof(int));
    double *y_buf  = (double *) R_alloc((size_t)(m > 0 ? m : 1), sizeof(double));
    double *p_raw  = (double *) R_alloc((size_t)(m > 0 ? m : 1), sizeof(double));
    double *p_tmp  = (double *) R_alloc((size_t)(m > 0 ? m : 1), sizeof(double));
    int *rN_tmp    = (int *)    R_alloc((size_t)(m > 0 ? m : 1), sizeof(int));
    double *q_off  = (double *) R_alloc((size_t)(m > 1 ? m - 1 : 1), sizeof(double));
    double *y_off  = (double *) R_alloc((size_t)(m > 1 ? m - 1 : 1), sizeof(double));

    size_t seg_cap  = 256U;
    double *dt_vals = (double *) R_alloc(seg_cap, sizeof(double));
    int *dt_states  = (int *)    R_alloc(seg_cap, sizeof(int));

    /* Precompute row slice L[root0, ] and validate finiteness/positivity */
    double *L_root = (double *) R_alloc((size_t)(m > 0 ? m : 1), sizeof(double));
    int root_ok = 1;
    for (int c = 0; c < m; ++c) {
        L_root[c] = L_mat[root0 + c * n_nodes];
        if (!R_FINITE(L_root[c])) root_ok = 0;
    }
    const double sum_L_root = root_ok ? az_ps_r_sum_ldouble(L_root, (size_t)m) : R_NaN;

    /* Pre-install any extra tree attribute symbols once */
    int n_extra_attrs = 0;
    SEXP *extra_syms  = NULL;
    if (!Rf_isNull(s_extra_attrs) && LENGTH(s_extra_attrs) > 0) {
        n_extra_attrs = LENGTH(s_extra_attrs);
        SEXP s_ea_names = Rf_getAttrib(s_extra_attrs, R_NamesSymbol);
        extra_syms = (SEXP *) R_alloc((size_t)n_extra_attrs, sizeof(SEXP));
        for (int a = 0; a < n_extra_attrs; ++a) {
            extra_syms[a] = Rf_installTrChar(STRING_ELT(s_ea_names, a));
        }
    }

    SEXP sym_order     = Rf_install("order");
    SEXP sym_map_order = Rf_install("map.order");

    SEXP s_out_list = PROTECT(Rf_allocVector(VECSXP, nsim));

    GetRNGstate();

    for (int sim = 0; sim < nsim; ++sim) {
        /* 1. Sample root state: rstate(L[root, ] / sum(L[root, ])) */
        if (!root_ok || !R_FINITE(sum_L_root) || sum_L_root <= 0.0) {
            PutRNGstate();
            Rf_error("missing value where TRUE/FALSE needed");
        }
        for (int c = 0; c < m; ++c) {
            y_buf[c] = L_root[c] / sum_L_root;
        }
        const int root_state = az_ps_rstate(y_buf, m, p_tmp, rN_tmp);
        if (root_state < 0) {
            PutRNGstate();
            Rf_error("missing value where TRUE/FALSE needed");
        }
        for (int re = 0; re < n_root_e; ++re) {
            nn_col1[root_edges0[re]] = root_state;
        }

        SEXP s_maps = PROTECT(Rf_allocVector(VECSXP, E));
        SEXP s_me   = PROTECT(Rf_allocMatrix(REALSXP, E, m));
        Rf_setAttrib(s_me, R_DimNamesSymbol, s_me_dimnames);
        double *me_ptr = REAL(s_me);
        memset(me_ptr, 0, (size_t)E * (size_t)m * sizeof(double));

        /* 2. Walk edges in cladewise order 0 .. E-1 */
        for (int j = 0; j < E; ++j) {
            const int s_start = nn_col1[j];
            const int des     = e2_0[j];
            const double el_j = el[j];
            const double *P_j = P_stack + (size_t)el_uidx0[j] * mat_len;

            int p_ok = 1;
            for (int c = 0; c < m; ++c) {
                double pv = P_j[s_start + c * m] * L_mat[des + c * n_nodes];
                p_raw[c] = pv;
                if (!R_FINITE(pv)) p_ok = 0;
            }
            const double sum_p = p_ok ? az_ps_r_sum_ldouble(p_raw, (size_t)m) : R_NaN;
            if (!p_ok || !R_FINITE(sum_p) || sum_p <= 0.0) {
                PutRNGstate();
                Rf_error("missing value where TRUE/FALSE needed");
            }
            for (int c = 0; c < m; ++c) {
                y_buf[c] = p_raw[c] / sum_p;
            }
            const int s_end = az_ps_rstate(y_buf, m, p_tmp, rN_tmp);
            if (s_end < 0) {
                PutRNGstate();
                Rf_error("missing value where TRUE/FALSE needed");
            }

            const int ce_beg = child_off[des];
            const int ce_end = child_off[des + 1];
            for (int ce = ce_beg; ce < ce_end; ++ce) {
                nn_col1[child_edges[ce]] = s_end;
            }

            /* Guard impossible zero-length or absorbing-state transitions */
            if (el_j <= 0.0 && s_start != s_end) {
                PutRNGstate();
                Rf_error("impossible state transition on zero-length branch");
            }
            if (-Q_mat[s_start + s_start * m] <= 0.0 && s_start != s_end) {
                PutRNGstate();
                Rf_error("impossible state transition out of absorbing state");
            }

            /* 3. Rejection-sampled Gillespie forward chain `sch(s_start, el_j, Q)` */
            const double tol_j = el_j * 1e-12;
            int n_seg = 1;
            unsigned int rej_iter = 0U;
            for (;;) {
                if ((++rej_iter & 1023U) == 0U) {
                    PutRNGstate();
                    R_CheckUserInterrupt();
                    GetRNGstate();
                }
                n_seg = 1;
                dt_vals[0]   = 0.0;
                dt_states[0] = s_start;
                unsigned int inner_iter = 0U;

                while (az_ps_r_sum_ldouble(dt_vals, (size_t)n_seg) < (el_j - tol_j)) {
                    if ((++inner_iter & 4095U) == 0U) {
                        PutRNGstate();
                        R_CheckUserInterrupt();
                        GetRNGstate();
                    }
                    const int s_cur = dt_states[n_seg - 1];
                    const double neg_qss = -Q_mat[s_cur + s_cur * m];
                    if (neg_qss > 0.0) {
                        dt_vals[n_seg - 1] = Rf_rexp(1.0 / neg_qss);
                    } else {
                        dt_vals[n_seg - 1] = el_j - az_ps_r_sum_ldouble(dt_vals, (size_t)n_seg);
                    }

                    const double sum_dt = az_ps_r_sum_ldouble(dt_vals, (size_t)n_seg);
                    if (sum_dt < (el_j - tol_j)) {
                        if ((size_t)(n_seg + 1) >= seg_cap) {
                            size_t new_cap = seg_cap * 2U;
                            double *new_dt = (double *) R_alloc(new_cap, sizeof(double));
                            int    *new_st = (int *)    R_alloc(new_cap, sizeof(int));
                            memcpy(new_dt, dt_vals,   seg_cap * sizeof(double));
                            memcpy(new_st, dt_states, seg_cap * sizeof(int));
                            dt_vals   = new_dt;
                            dt_states = new_st;
                            seg_cap   = new_cap;
                        }
                        dt_vals[n_seg] = 0.0;
                        int u = 0;
                        for (int c = 0; c < m; ++c) {
                            if (c != s_cur) q_off[u++] = Q_mat[s_cur + c * m];
                        }
                        const double sum_off = az_ps_r_sum_ldouble(q_off, (size_t)(m - 1));
                        int next_s = s_cur;
                        if (sum_off > 0.0) {
                            for (int q = 0; q < m - 1; ++q) {
                                y_off[q] = q_off[q] / sum_off;
                            }
                            const int pick = az_ps_rstate(y_off, m - 1, p_tmp, rN_tmp);
                            if (pick < 0) {
                                PutRNGstate();
                                Rf_error("missing value where TRUE/FALSE needed");
                            }
                            next_s = (pick < s_cur) ? pick : (pick + 1);
                        }
                        dt_states[n_seg] = next_s;
                        n_seg += 1;
                    } else {
                        dt_vals[n_seg - 1] = dt_vals[n_seg - 1] - sum_dt + el_j;
                    }
                }

                if (dt_states[n_seg - 1] == s_end) {
                    break;
                }
            }

            /* 4. Materialize named `map` vector & accumulate `mapped.edge[j, ]` */
            SEXP s_map = PROTECT(Rf_allocVector(REALSXP, n_seg));
            SEXP s_nms = PROTECT(Rf_allocVector(STRSXP, n_seg));
            double *map_p = REAL(s_map);
            for (int seg = 0; seg < n_seg; ++seg) {
                const double d_v = dt_vals[seg];
                const int st_k   = dt_states[seg];
                map_p[seg] = d_v;
                SET_STRING_ELT(s_nms, seg, STRING_ELT(s_state_names, st_k));
                me_ptr[j + st_k * E] += d_v;
            }
            Rf_setAttrib(s_map, R_NamesSymbol, s_nms);
            SET_VECTOR_ELT(s_maps, j, s_map);
            UNPROTECT(2);
        }

        /* 5. Assemble `simmap` S3 object sharing immutable base `phylo` slots */
        SEXP s_mtree = PROTECT(Rf_allocVector(VECSXP, n_base_slots + 4));
        for (int sl = 0; sl < n_base_slots; ++sl) {
            SET_VECTOR_ELT(s_mtree, sl, VECTOR_ELT(s_base_tree, sl));
        }
        SET_VECTOR_ELT(s_mtree, n_base_slots + 0, s_maps);
        SET_VECTOR_ELT(s_mtree, n_base_slots + 1, s_me);
        SET_VECTOR_ELT(s_mtree, n_base_slots + 2, s_Q_obj);
        SET_VECTOR_ELT(s_mtree, n_base_slots + 3, s_logL_obj);

        Rf_setAttrib(s_mtree, R_NamesSymbol, s_tree_names_ext);
        if (!Rf_isNull(s_order_attr)) {
            Rf_setAttrib(s_mtree, sym_order, s_order_attr);
        }
        for (int a = 0; a < n_extra_attrs; ++a) {
            Rf_setAttrib(s_mtree, extra_syms[a], VECTOR_ELT(s_extra_attrs, a));
        }
        Rf_classgets(s_mtree, s_simmap_class);
        Rf_setAttrib(s_mtree, sym_map_order, s_map_order_val);

        SET_VECTOR_ELT(s_out_list, sim, s_mtree);
        UNPROTECT(3); /* s_maps, s_me, s_mtree */
    }

    PutRNGstate();

    UNPROTECT(1);
    return s_out_list;
}
