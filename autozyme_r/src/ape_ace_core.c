/*
 * C99 + LAPACK/BLAS kernel for autozyme's ape_ace patch (ape::ace discrete ML).
 *
 * Lifted from task `test_ape_ace/pipeline/run.R`:
 *   1. Persistent 64-byte-aligned ExternalPtr workspace (`az_ace_ctx_create_c`)
 *      with lazy complex workspace allocation (`raw_cplx`) for non-symmetric Q
 *      matrices yielding complex eigenvalues.
 *   2. Direct LAPACK dispatch inside C:
 *      - Symmetric models (`ER`, `SYM`, symmetric custom): `dsyevr("V","A","L")`
 *        with dedicated `lwork_sym` + `dlange`/`dgesv`/`dgecon` (exact upstream
 *        `La_solve` error propagation on singular/defective `GAMMA`).
 *      - Asymmetric models (`ARD`, asymmetric custom): exact-symmetric steps use
 *        `dsyevr`; non-symmetric steps use `dgeev("N","V")` with R's `La_rg`
 *        complex cutoff (`|Im| > 10 * DBL_EPSILON * |Re|`), real `dgesv`/`dgecon`
 *        + `dgemm`/`dgemv`, or complex `zlange`/`zgesv`/`zgecon` + `zgemm`
 *        preserving exact `CPLXSXP` `lik.anc` and complex `log(comp)` semantics.
 *   3. Unique branch-length transition table + O(K) 1-hot tip column lookup +
 *      64B-aligned `dgemv`/`zgemm` postorder pruning + 80-bit `long double` sums
 *      matching R `summary.c::rsum` and `array.c::do_colsum`.
 *   4. O(N * K^2) joint-scaled rerooting (`az_ace_reroot_joint_c`, real + complex,
 *      with strict matrix type/dimension and `P_stack` bounds validation).
 *   5. Runtime BLAS/LAPACK symbol resolution from the running R process's own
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
#include <R_ext/Complex.h>
#include <R_ext/BLAS.h>
#include <R_ext/Lapack.h>
#include <float.h>
#include <math.h>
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
 * Runtime BLAS / LAPACK symbol dispatch
 * ========================================================================= */

typedef void (*az_dgemm_fn)(const char*, const char*, const int*, const int*, const int*,
                            const double*, const double*, const int*, const double*, const int*,
                            const double*, double*, const int* FCLEN FCLEN);
typedef void (*az_dgemv_fn)(const char*, const int*, const int*, const double*,
                            const double*, const int*, const double*, const int*,
                            const double*, double*, const int* FCLEN);
typedef void (*az_zgemm_fn)(const char*, const char*, const int*, const int*, const int*,
                            const Rcomplex*, const Rcomplex*, const int*, const Rcomplex*, const int*,
                            const Rcomplex*, Rcomplex*, const int* FCLEN FCLEN);
typedef void (*az_zgemv_fn)(const char*, const int*, const int*, const Rcomplex*,
                            const Rcomplex*, const int*, const Rcomplex*, const int*,
                            const Rcomplex*, Rcomplex*, const int* FCLEN);
typedef void (*az_dsyevr_fn)(const char*, const char*, const char*, const int*, double*, const int*,
                             const double*, const double*, const int*, const int*, const double*,
                             int*, double*, double*, const int*, int*, double*, const int*,
                             int*, const int*, int* FCLEN FCLEN FCLEN);
typedef void (*az_dgesv_fn)(const int*, const int*, double*, const int*, int*,
                            double*, const int*, int*);
typedef void (*az_dgecon_fn)(const char*, const int*, const double*, const int*,
                             const double*, double*, double*, int*, int* FCLEN);
typedef double (*az_dlange_fn)(const char*, const int*, const int*, const double*,
                               const int*, double* FCLEN);
typedef void (*az_dgeev_fn)(const char*, const char*, const int*, double*, const int*,
                            double*, double*, double*, const int*, double*, const int*,
                            double*, const int*, int* FCLEN FCLEN);
typedef void (*az_zgesv_fn)(const int*, const int*, Rcomplex*, const int*, int*,
                            Rcomplex*, const int*, int*);
typedef void (*az_zgecon_fn)(const char*, const int*, const Rcomplex*, const int*,
                             const double*, double*, Rcomplex*, double*, int* FCLEN);
typedef double (*az_zlange_fn)(const char*, int*, int*, Rcomplex*, int*, double* FCLEN);

static struct {
    int ready;
    az_dgemm_fn  dgemm;
    az_dgemv_fn  dgemv;
    az_zgemm_fn  zgemm;
    az_zgemv_fn  zgemv;
    az_dsyevr_fn dsyevr;
    az_dgesv_fn  dgesv;
    az_dgecon_fn dgecon;
    az_dlange_fn dlange;
    az_dgeev_fn  dgeev;
    az_zgesv_fn  zgesv;
    az_zgecon_fn zgecon;
    az_zlange_fn zlange;
} g_az_ace_la = {0};

#ifdef _WIN32
static void *az_win_sym(HMODULE primary, HMODULE fallback, const char *name) {
    void *p = primary ? (void *)GetProcAddress(primary, name) : NULL;
    if (!p && fallback) p = (void *)GetProcAddress(fallback, name);
    return p;
}

static int az_ensure_blas_lapack(const char *blas_path, const char *lapack_path) {
    (void)blas_path;
    (void)lapack_path;
    if (g_az_ace_la.ready) return 1;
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

    g_az_ace_la.dgemm  = (az_dgemm_fn)  az_win_sym(hBlas, hLap, "dgemm_");
    g_az_ace_la.dgemv  = (az_dgemv_fn)  az_win_sym(hBlas, hLap, "dgemv_");
    g_az_ace_la.zgemm  = (az_zgemm_fn)  az_win_sym(hBlas, hLap, "zgemm_");
    g_az_ace_la.zgemv  = (az_zgemv_fn)  az_win_sym(hBlas, hLap, "zgemv_");
    g_az_ace_la.dsyevr = (az_dsyevr_fn) az_win_sym(hLap, hBlas, "dsyevr_");
    g_az_ace_la.dgesv  = (az_dgesv_fn)  az_win_sym(hLap, hBlas, "dgesv_");
    g_az_ace_la.dgecon = (az_dgecon_fn) az_win_sym(hLap, hBlas, "dgecon_");
    g_az_ace_la.dlange = (az_dlange_fn) az_win_sym(hLap, hBlas, "dlange_");
    g_az_ace_la.dgeev  = (az_dgeev_fn)  az_win_sym(hLap, hBlas, "dgeev_");
    g_az_ace_la.zgesv  = (az_zgesv_fn)  az_win_sym(hLap, hBlas, "zgesv_");
    g_az_ace_la.zgecon = (az_zgecon_fn) az_win_sym(hLap, hBlas, "zgecon_");
    g_az_ace_la.zlange = (az_zlange_fn) az_win_sym(hLap, hBlas, "zlange_");

    if (!g_az_ace_la.dgemm || !g_az_ace_la.dgemv || !g_az_ace_la.zgemm || !g_az_ace_la.zgemv ||
        !g_az_ace_la.dsyevr || !g_az_ace_la.dgesv || !g_az_ace_la.dgecon || !g_az_ace_la.dlange ||
        !g_az_ace_la.dgeev || !g_az_ace_la.zgesv || !g_az_ace_la.zgecon || !g_az_ace_la.zlange) {
        return 0;
    }
    g_az_ace_la.ready = 1;
    return 1;
}
#else
static void *az_unix_sym(void *primary, void *secondary, const char *name) {
    void *p = primary ? dlsym(primary, name) : NULL;
    if (!p) p = dlsym(RTLD_DEFAULT, name);
    if (!p && secondary) p = dlsym(secondary, name);
    return p;
}

static int az_ensure_blas_lapack(const char *blas_path, const char *lapack_path) {
    if (g_az_ace_la.ready) return 1;
    void *hBlas = NULL;
    void *hLap  = NULL;
    if (blas_path && blas_path[0] != '\0') {
        hBlas = dlopen(blas_path, RTLD_LAZY | RTLD_LOCAL);
    }
    if (lapack_path && lapack_path[0] != '\0') {
        hLap = dlopen(lapack_path, RTLD_LAZY | RTLD_LOCAL);
    }

    g_az_ace_la.dgemm  = (az_dgemm_fn)  az_unix_sym(hBlas, hLap, "dgemm_");
    g_az_ace_la.dgemv  = (az_dgemv_fn)  az_unix_sym(hBlas, hLap, "dgemv_");
    g_az_ace_la.zgemm  = (az_zgemm_fn)  az_unix_sym(hBlas, hLap, "zgemm_");
    g_az_ace_la.zgemv  = (az_zgemv_fn)  az_unix_sym(hBlas, hLap, "zgemv_");
    g_az_ace_la.dsyevr = (az_dsyevr_fn) az_unix_sym(hLap, hBlas, "dsyevr_");
    g_az_ace_la.dgesv  = (az_dgesv_fn)  az_unix_sym(hLap, hBlas, "dgesv_");
    g_az_ace_la.dgecon = (az_dgecon_fn) az_unix_sym(hLap, hBlas, "dgecon_");
    g_az_ace_la.dlange = (az_dlange_fn) az_unix_sym(hLap, hBlas, "dlange_");
    g_az_ace_la.dgeev  = (az_dgeev_fn)  az_unix_sym(hLap, hBlas, "dgeev_");
    g_az_ace_la.zgesv  = (az_zgesv_fn)  az_unix_sym(hLap, hBlas, "zgesv_");
    g_az_ace_la.zgecon = (az_zgecon_fn) az_unix_sym(hLap, hBlas, "zgecon_");
    g_az_ace_la.zlange = (az_zlange_fn) az_unix_sym(hLap, hBlas, "zlange_");

    if (!g_az_ace_la.dgemm || !g_az_ace_la.dgemv || !g_az_ace_la.zgemm || !g_az_ace_la.zgemv ||
        !g_az_ace_la.dsyevr || !g_az_ace_la.dgesv || !g_az_ace_la.dgecon || !g_az_ace_la.dlange ||
        !g_az_ace_la.dgeev || !g_az_ace_la.zgesv || !g_az_ace_la.zgecon || !g_az_ace_la.zlange) {
        return 0;
    }
    g_az_ace_la.ready = 1;
    return 1;
}
#endif

#define AZ_DGEMM(...)  g_az_ace_la.dgemm(__VA_ARGS__)
#define AZ_DGEMV(...)  g_az_ace_la.dgemv(__VA_ARGS__)
#define AZ_ZGEMM(...)  g_az_ace_la.zgemm(__VA_ARGS__)
#define AZ_ZGEMV(...)  g_az_ace_la.zgemv(__VA_ARGS__)
#define AZ_DSYEVR(...) g_az_ace_la.dsyevr(__VA_ARGS__)
#define AZ_DGESV(...)  g_az_ace_la.dgesv(__VA_ARGS__)
#define AZ_DGECON(...) g_az_ace_la.dgecon(__VA_ARGS__)
#define AZ_DLANGE(...) g_az_ace_la.dlange(__VA_ARGS__)
#define AZ_DGEEV(...)  g_az_ace_la.dgeev(__VA_ARGS__)
#define AZ_ZGESV(...)  g_az_ace_la.zgesv(__VA_ARGS__)
#define AZ_ZGECON(...) g_az_ace_la.zgecon(__VA_ARGS__)
#define AZ_ZLANGE(...) g_az_ace_la.zlange(__VA_ARGS__)

SEXP az_ace_probe_symbols_c(SEXP s_blas_path, SEXP s_lapack_path) {
    const char *bp = "";
    const char *lp = "";
    if (isString(s_blas_path) && LENGTH(s_blas_path) > 0 && STRING_ELT(s_blas_path, 0) != NA_STRING) {
        bp = CHAR(STRING_ELT(s_blas_path, 0));
    }
    if (isString(s_lapack_path) && LENGTH(s_lapack_path) > 0 && STRING_ELT(s_lapack_path, 0) != NA_STRING) {
        lp = CHAR(STRING_ELT(s_lapack_path, 0));
    }
    return ScalarLogical(az_ensure_blas_lapack(bp, lp) ? TRUE : FALSE);
}

static void *az_aligned_calloc(size_t count, size_t elem_size, void **raw_out) {
    size_t total = count * elem_size + 64U;
    void *raw = calloc(1U, total);
    if (!raw) {
        *raw_out = NULL;
        return NULL;
    }
    *raw_out = raw;
    uintptr_t p = ((uintptr_t)raw + 63U) & ~(uintptr_t)63U;
    return (void *)p;
}

static inline Rcomplex az_mk_cplx(double re, double im) {
    Rcomplex z;
    z.r = re;
    z.i = im;
    return z;
}

static inline int az_cfinite(Rcomplex z) {
    return R_FINITE(z.r) && R_FINITE(z.i);
}

static inline Rcomplex az_cmul(Rcomplex a, Rcomplex b) {
    Rcomplex out;
    out.r = a.r * b.r - a.i * b.i;
    out.i = a.r * b.i + a.i * b.r;
    return out;
}

static inline Rcomplex az_cdiv(Rcomplex a, Rcomplex b) {
    Rcomplex out;
    double ratio, den;
    if (fabs(b.r) >= fabs(b.i)) {
        ratio = b.i / b.r;
        den = b.r + b.i * ratio;
        out.r = (a.r + a.i * ratio) / den;
        out.i = (a.i - a.r * ratio) / den;
    } else {
        ratio = b.r / b.i;
        den = b.i + b.r * ratio;
        out.r = (a.r * ratio + a.i) / den;
        out.i = (a.i * ratio - a.r) / den;
    }
    return out;
}

static inline Rcomplex az_clog(Rcomplex z) {
    Rcomplex out;
    out.r = log(hypot(z.r, z.i));
    out.i = atan2(z.i, z.r);
    return out;
}

typedef struct {
    int nb_tip;
    int nb_node;
    int nl;
    int np;
    int n_edges;
    int n_uniq;
    size_t vec_stride;   /* multiple of 8 doubles (64B) >= nl */
    size_t slice_stride; /* multiple of 8 doubles (64B) >= nl * nl */

    int *e1;
    int *e2;
    int *el_uidx;
    int *tip_state;
    int *deg_tot;
    int *rate_map;       /* nl * nl, 0-based into p (or np for zero entry) */
    double *u_el;

    /* Persistent 64-byte-aligned real workspaces */
    void *raw_main;
    double *P_all;       /* n_uniq * slice_stride */
    double *int_liks;    /* nb_node * vec_stride */
    double *comp;        /* nb_node */
    double *Q_mat;       /* slice_stride */
    double *Z_eig;       /* slice_stride */
    double *GAMMA;       /* slice_stride */
    double *LU_tmp;      /* slice_stride */
    double *INVG;        /* slice_stride */
    double *A_tmp;       /* slice_stride */
    double *D_tmp;       /* slice_stride */
    double *w_eig;       /* vec_stride */
    double *wi_eig;      /* vec_stride */
    double *lambda;      /* vec_stride */
    double *ones_vec;    /* vec_stride */
    double *v_buf;       /* vec_stride */

    /* Lazily allocated persistent complex workspaces (only used on complex dgeev steps) */
    void *raw_cplx;
    Rcomplex *P_all_c;    /* n_uniq * slice_stride */
    Rcomplex *int_liks_c; /* nb_node * vec_stride */
    Rcomplex *comp_c;     /* nb_node */
    Rcomplex *GAMMA_c;    /* slice_stride */
    Rcomplex *LU_c;       /* slice_stride */
    Rcomplex *INVG_c;     /* slice_stride */
    Rcomplex *A_c;        /* slice_stride */
    Rcomplex *D_c;        /* slice_stride */
    Rcomplex *lambda_c;   /* vec_stride */
    Rcomplex *ones_c;     /* vec_stride */
    Rcomplex *v_buf_c;    /* vec_stride */
    Rcomplex *zwork_con;  /* 2 * vec_stride */

    int *deg_seen;       /* nb_node */
    int *ipiv;           /* nl */
    int *isuppz;         /* 2 * nl */
    double *work;
    int lwork;
    int lwork_sym;
    int *iwork;
    int liwork;
} AzAceCtx;

static void az_free_ctx_ptr(AzAceCtx *ctx) {
    if (!ctx) return;
    free(ctx->e1);
    free(ctx->e2);
    free(ctx->el_uidx);
    free(ctx->tip_state);
    free(ctx->deg_tot);
    free(ctx->rate_map);
    free(ctx->u_el);
    free(ctx->raw_main);
    free(ctx->raw_cplx);
    free(ctx->deg_seen);
    free(ctx->ipiv);
    free(ctx->isuppz);
    free(ctx->work);
    free(ctx->iwork);
    free(ctx);
}

static void az_ace_ctx_finalizer(SEXP ext) {
    AzAceCtx *ctx = (AzAceCtx *) R_ExternalPtrAddr(ext);
    if (!ctx) return;
    az_free_ctx_ptr(ctx);
    R_ClearExternalPtr(ext);
}

static void az_ensure_cplx_workspace(AzAceCtx *ctx) {
    if (ctx->raw_cplx) return;
    const size_t ss = ctx->slice_stride;
    const size_t vs = ctx->vec_stride;
    const size_t nb_al = ((size_t)ctx->nb_node + 7U) & ~(size_t)7U;
    const size_t total_cplx =
        (size_t)ctx->n_uniq * ss + (size_t)ctx->nb_node * vs + nb_al + 5U * ss + 5U * vs;

    Rcomplex *base = (Rcomplex *) az_aligned_calloc(total_cplx, sizeof(Rcomplex), &ctx->raw_cplx);
    if (!base) {
        Rf_error("az_ensure_cplx_workspace: out of memory");
    }
    size_t off = 0;
    ctx->P_all_c    = base + off; off += (size_t)ctx->n_uniq * ss;
    ctx->int_liks_c = base + off; off += (size_t)ctx->nb_node * vs;
    ctx->comp_c     = base + off; off += nb_al;
    ctx->GAMMA_c    = base + off; off += ss;
    ctx->LU_c       = base + off; off += ss;
    ctx->INVG_c     = base + off; off += ss;
    ctx->A_c        = base + off; off += ss;
    ctx->D_c        = base + off; off += ss;
    ctx->lambda_c   = base + off; off += vs;
    ctx->ones_c     = base + off; off += vs;
    ctx->v_buf_c    = base + off; off += vs;
    ctx->zwork_con  = base + off; off += 2U * vs;

    for (int c = 0; c < ctx->nl; ++c) {
        ctx->ones_c[c].r = 1.0;
        ctx->ones_c[c].i = 0.0;
    }
}

SEXP az_ace_ctx_create_c(
    SEXP s_nb_tip,
    SEXP s_nb_node,
    SEXP s_nl,
    SEXP s_np,
    SEXP s_e1,
    SEXP s_e2,
    SEXP s_el_uidx,
    SEXP s_unique_el,
    SEXP s_tip_state,
    SEXP s_deg_total,
    SEXP s_rate_map
) {
    if (!az_ensure_blas_lapack("", "")) {
        Rf_error("az_ace_ctx_create: failed to resolve BLAS/LAPACK symbols");
    }
    AzAceCtx *ctx = (AzAceCtx *) calloc(1U, sizeof(AzAceCtx));
    if (!ctx) Rf_error("az_ace_ctx_create: out of memory");

    const int nb_tip  = INTEGER(s_nb_tip)[0];
    const int nb_node = INTEGER(s_nb_node)[0];
    const int nl      = INTEGER(s_nl)[0];
    const int np      = INTEGER(s_np)[0];
    const int n_edges = LENGTH(s_e1);
    const int n_uniq  = LENGTH(s_unique_el);

    ctx->nb_tip  = nb_tip;
    ctx->nb_node = nb_node;
    ctx->nl      = nl;
    ctx->np      = np;
    ctx->n_edges = n_edges;
    ctx->n_uniq  = n_uniq;
    ctx->vec_stride   = ((size_t)nl + 7U) & ~(size_t)7U;
    ctx->slice_stride = ((size_t)(nl * nl) + 7U) & ~(size_t)7U;

    ctx->e1        = (int *) malloc((size_t)n_edges * sizeof(int));
    ctx->e2        = (int *) malloc((size_t)n_edges * sizeof(int));
    ctx->el_uidx   = (int *) malloc((size_t)n_edges * sizeof(int));
    ctx->tip_state = (int *) malloc((size_t)nb_tip * sizeof(int));
    ctx->deg_tot   = (int *) malloc((size_t)(nb_tip + nb_node) * sizeof(int));
    ctx->rate_map  = (int *) malloc((size_t)(nl * nl) * sizeof(int));
    ctx->u_el      = (double *) malloc((size_t)n_uniq * sizeof(double));
    ctx->deg_seen  = (int *) malloc((size_t)nb_node * sizeof(int));
    ctx->ipiv      = (int *) malloc((size_t)nl * sizeof(int));
    ctx->isuppz    = (int *) malloc((size_t)(2 * nl) * sizeof(int));

    if (!ctx->e1 || !ctx->e2 || !ctx->el_uidx || !ctx->tip_state ||
        !ctx->deg_tot || !ctx->rate_map || !ctx->u_el || !ctx->deg_seen ||
        !ctx->ipiv || !ctx->isuppz) {
        az_free_ctx_ptr(ctx);
        Rf_error("az_ace_ctx_create: out of memory");
    }

    memcpy(ctx->e1,        INTEGER(s_e1),        (size_t)n_edges * sizeof(int));
    memcpy(ctx->e2,        INTEGER(s_e2),        (size_t)n_edges * sizeof(int));
    memcpy(ctx->el_uidx,   INTEGER(s_el_uidx),   (size_t)n_edges * sizeof(int));
    memcpy(ctx->tip_state, INTEGER(s_tip_state), (size_t)nb_tip * sizeof(int));
    memcpy(ctx->deg_tot,   INTEGER(s_deg_total), (size_t)(nb_tip + nb_node) * sizeof(int));
    memcpy(ctx->rate_map,  INTEGER(s_rate_map),  (size_t)(nl * nl) * sizeof(int));
    memcpy(ctx->u_el,      REAL(s_unique_el),    (size_t)n_uniq * sizeof(double));

    const size_t ss = ctx->slice_stride;
    const size_t vs = ctx->vec_stride;
    const size_t nb_al = ((size_t)nb_node + 7U) & ~(size_t)7U;
    const size_t total_doubles =
        (size_t)n_uniq * ss + (size_t)nb_node * vs + nb_al + 7U * ss + 5U * vs;

    double *base = (double *) az_aligned_calloc(total_doubles, sizeof(double), &ctx->raw_main);
    if (!base) {
        az_free_ctx_ptr(ctx);
        Rf_error("az_ace_ctx_create: aligned workspace allocation failed");
    }
    size_t off = 0;
    ctx->P_all    = base + off; off += (size_t)n_uniq * ss;
    ctx->int_liks = base + off; off += (size_t)nb_node * vs;
    ctx->comp     = base + off; off += nb_al;
    ctx->Q_mat    = base + off; off += ss;
    ctx->Z_eig    = base + off; off += ss;
    ctx->GAMMA    = base + off; off += ss;
    ctx->LU_tmp   = base + off; off += ss;
    ctx->INVG     = base + off; off += ss;
    ctx->A_tmp    = base + off; off += ss;
    ctx->D_tmp    = base + off; off += ss;
    ctx->w_eig    = base + off; off += vs;
    ctx->wi_eig   = base + off; off += vs;
    ctx->lambda   = base + off; off += vs;
    ctx->ones_vec = base + off; off += vs;
    ctx->v_buf    = base + off; off += vs;

    for (int c = 0; c < nl; ++c) {
        ctx->ones_vec[c] = 1.0;
    }

    /* Query optimal dsyevr AND dgeev workspaces once */
    double wk_opt = 0.0, wk_geev = 0.0;
    int iwk_opt = 0, m_out = 0, info = 0;
    int lwork_q = -1, liwork_q = -1;
    double vl = 0.0, vu = 0.0, abstol = 0.0;
    int il = 0, iu = 0, one_i = 1;
    AZ_DSYEVR("V", "A", "L", &nl, ctx->Q_mat, &nl, &vl, &vu, &il, &iu,
              &abstol, &m_out, ctx->w_eig, ctx->Z_eig, &nl, ctx->isuppz,
              &wk_opt, &lwork_q, &iwk_opt, &liwork_q, &info FCONE FCONE FCONE);
    int lw_sym = (info == 0 && (int)wk_opt > 26 * nl) ? (int)wk_opt : (26 * nl);
    int lw = lw_sym;
    int liw = (info == 0 && iwk_opt > 10 * nl) ? iwk_opt : (10 * nl);

    info = 0;
    AZ_DGEEV("N", "V", &nl, ctx->Q_mat, &nl, ctx->w_eig, ctx->wi_eig,
             NULL, &one_i, ctx->Z_eig, &nl, &wk_geev, &lwork_q, &info FCONE FCONE);
    if (info == 0 && (int)wk_geev > lw) lw = (int)wk_geev;
    if (lw < 4 * nl) lw = 4 * nl;

    ctx->lwork     = lw;
    ctx->lwork_sym = lw_sym;
    ctx->liwork    = liw;
    ctx->work   = (double *) malloc((size_t)ctx->lwork * sizeof(double));
    ctx->iwork  = (int *)    malloc((size_t)ctx->liwork * sizeof(int));
    if (!ctx->work || !ctx->iwork) {
        az_free_ctx_ptr(ctx);
        Rf_error("az_ace_ctx_create: LAPACK workspace allocation failed");
    }

    SEXP ext = PROTECT(R_MakeExternalPtr(ctx, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ext, az_ace_ctx_finalizer, TRUE);
    UNPROTECT(1);
    return ext;
}

static SEXP az_run_pruning_on_ctx(AzAceCtx *ctx, int all_p_finite, int ret_liks) {
    const int nb_tip  = ctx->nb_tip;
    const int nb_node = ctx->nb_node;
    const int nl      = ctx->nl;
    const int n_edges = ctx->n_edges;
    const size_t ss   = ctx->slice_stride;
    const size_t vs   = ctx->vec_stride;

    double *int_liks = ctx->int_liks;
    for (int n = 0; n < nb_node; ++n) {
        double *row = int_liks + (size_t)n * vs;
        for (int r = 0; r < nl; ++r) row[r] = 1.0;
    }
    int *deg_seen = ctx->deg_seen;
    memset(deg_seen, 0, (size_t)nb_node * sizeof(int));
    double *comp  = ctx->comp;
    double *v_buf = ctx->v_buf;

    const int *e1        = ctx->e1;
    const int *e2        = ctx->e2;
    const int *el_uidx   = ctx->el_uidx;
    const int *tip_state = ctx->tip_state;
    const int *deg_tot   = ctx->deg_tot;
    const double *P_all  = ctx->P_all;

    const int one_i = 1;
    const double one_d = 1.0;
    const double zero_d = 0.0;

    for (int e = 0; e < n_edges; ++e) {
        const int anc_int = e1[e] - nb_tip;
        const int des     = e2[e];
        const double *P   = P_all + (size_t)el_uidx[e] * ss;
        double *anc_lik   = int_liks + (size_t)anc_int * vs;

        if (des < nb_tip) {
            const int st = tip_state[des];
            if (st >= 0) {
                if (all_p_finite) {
                    const double *p_col = P + (size_t)st * (size_t)nl;
                    for (int r = 0; r < nl; ++r) {
                        anc_lik[r] *= p_col[r];
                    }
                } else {
                    for (int r = 0; r < nl; ++r) {
                        double s = 0.0;
                        for (int c = 0; c < nl; ++c) {
                            s += P[r + c * nl] * (c == st ? 1.0 : 0.0);
                        }
                        anc_lik[r] *= s;
                    }
                }
            } else {
                if (all_p_finite) {
                    AZ_DGEMV("N", &nl, &nl, &one_d,
                             P, &nl, ctx->ones_vec, &one_i, &zero_d, v_buf, &one_i FCONE);
                } else {
                    for (int r = 0; r < nl; ++r) {
                        double s = 0.0;
                        for (int c = 0; c < nl; ++c) s += P[r + c * nl];
                        v_buf[r] = s;
                    }
                }
                for (int r = 0; r < nl; ++r) {
                    anc_lik[r] *= v_buf[r];
                }
            }
        } else {
            const double *child_lik = int_liks + (size_t)(des - nb_tip) * vs;
            int child_fin = all_p_finite;
            if (child_fin) {
                for (int c = 0; c < nl; ++c) {
                    if (!R_FINITE(child_lik[c])) { child_fin = 0; break; }
                }
            }
            if (child_fin) {
                AZ_DGEMV("N", &nl, &nl, &one_d,
                         P, &nl, child_lik, &one_i, &zero_d, v_buf, &one_i FCONE);
            } else {
                for (int r = 0; r < nl; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < nl; ++c) s += P[r + c * nl] * child_lik[c];
                    v_buf[r] = s;
                }
            }
            for (int r = 0; r < nl; ++r) {
                anc_lik[r] *= v_buf[r];
            }
        }

        deg_seen[anc_int] += 1;
        if (deg_seen[anc_int] == deg_tot[e1[e]]) {
            long double csum = 0.0L;
            for (int r = 0; r < nl; ++r) {
                csum += (long double)anc_lik[r];
            }
            const double csum_d = (double)csum;
            comp[anc_int] = csum_d;
            for (int r = 0; r < nl; ++r) {
                anc_lik[r] /= csum_d;
            }
        }
    }

    if (ret_liks) {
        SEXP out = PROTECT(allocMatrix(REALSXP, nb_node, nl));
        double *out_p = REAL(out);
        for (int r = 0; r < nl; ++r) {
            for (int n = 0; n < nb_node; ++n) {
                out_p[n + r * nb_node] = int_liks[(size_t)n * vs + (size_t)r];
            }
        }
        UNPROTECT(1);
        return out;
    }

    long double sum_log = 0.0L;
    int saw_neg_comp = 0;
    for (int n = 0; n < nb_node; ++n) {
        saw_neg_comp |= comp[n] < 0.0;
        sum_log += (long double)log(comp[n]);
    }
    /* Match one vectorized R log() warning per real objective evaluation. */
    if (saw_neg_comp) Rf_warning("NaNs produced");
    double dev = -2.0 * (double)sum_log;
    if (ISNAN(dev)) {
        return ScalarReal(R_PosInf);
    }
    return ScalarReal(dev);
}

static SEXP az_run_pruning_cplx_on_ctx(AzAceCtx *ctx, int all_p_finite, int ret_liks) {
    const int nb_tip  = ctx->nb_tip;
    const int nb_node = ctx->nb_node;
    const int nl      = ctx->nl;
    const int n_edges = ctx->n_edges;
    const size_t ss   = ctx->slice_stride;
    const size_t vs   = ctx->vec_stride;

    Rcomplex *int_liks = ctx->int_liks_c;
    for (int n = 0; n < nb_node; ++n) {
        Rcomplex *row = int_liks + (size_t)n * vs;
        for (int r = 0; r < nl; ++r) {
            row[r].r = 1.0;
            row[r].i = 0.0;
        }
    }
    int *deg_seen = ctx->deg_seen;
    memset(deg_seen, 0, (size_t)nb_node * sizeof(int));
    Rcomplex *comp  = ctx->comp_c;
    Rcomplex *v_buf = ctx->v_buf_c;

    const int *e1         = ctx->e1;
    const int *e2         = ctx->e2;
    const int *el_uidx    = ctx->el_uidx;
    const int *tip_state  = ctx->tip_state;
    const int *deg_tot    = ctx->deg_tot;
    const Rcomplex *P_all = ctx->P_all_c;

    const int one_i = 1;
    const Rcomplex one_c = az_mk_cplx(1.0, 0.0);
    const Rcomplex zero_c = az_mk_cplx(0.0, 0.0);

    for (int e = 0; e < n_edges; ++e) {
        const int anc_int   = e1[e] - nb_tip;
        const int des       = e2[e];
        const Rcomplex *P   = P_all + (size_t)el_uidx[e] * ss;
        Rcomplex *anc_lik   = int_liks + (size_t)anc_int * vs;

        if (des < nb_tip) {
            const int st = tip_state[des];
            if (st >= 0) {
                if (all_p_finite) {
                    const Rcomplex *p_col = P + (size_t)st * (size_t)nl;
                    for (int r = 0; r < nl; ++r) {
                        anc_lik[r] = az_cmul(anc_lik[r], p_col[r]);
                    }
                } else {
                    for (int r = 0; r < nl; ++r) {
                        Rcomplex s = az_mk_cplx(0.0, 0.0);
                        for (int c = 0; c < nl; ++c) {
                            Rcomplex tv = az_mk_cplx(c == st ? 1.0 : 0.0, 0.0);
                            Rcomplex pr = az_cmul(P[r + c * nl], tv);
                            s.r += pr.r;
                            s.i += pr.i;
                        }
                        anc_lik[r] = az_cmul(anc_lik[r], s);
                    }
                }
            } else {
                if (all_p_finite) {
                    AZ_ZGEMM("N", "N", &nl, &one_i, &nl, &one_c,
                             P, &nl, ctx->ones_c, &nl, &zero_c, v_buf, &nl FCONE FCONE);
                } else {
                    for (int r = 0; r < nl; ++r) {
                        Rcomplex s = az_mk_cplx(0.0, 0.0);
                        for (int c = 0; c < nl; ++c) {
                            s.r += P[r + c * nl].r;
                            s.i += P[r + c * nl].i;
                        }
                        v_buf[r] = s;
                    }
                }
                for (int r = 0; r < nl; ++r) {
                    anc_lik[r] = az_cmul(anc_lik[r], v_buf[r]);
                }
            }
        } else {
            const Rcomplex *child_lik = int_liks + (size_t)(des - nb_tip) * vs;
            int child_fin = all_p_finite;
            if (child_fin) {
                for (int c = 0; c < nl; ++c) {
                    if (!az_cfinite(child_lik[c])) { child_fin = 0; break; }
                }
            }
            if (child_fin) {
                AZ_ZGEMM("N", "N", &nl, &one_i, &nl, &one_c,
                         P, &nl, child_lik, &nl, &zero_c, v_buf, &nl FCONE FCONE);
            } else {
                for (int r = 0; r < nl; ++r) {
                    Rcomplex s = az_mk_cplx(0.0, 0.0);
                    for (int c = 0; c < nl; ++c) {
                        Rcomplex pr = az_cmul(P[r + c * nl], child_lik[c]);
                        s.r += pr.r;
                        s.i += pr.i;
                    }
                    v_buf[r] = s;
                }
            }
            for (int r = 0; r < nl; ++r) {
                anc_lik[r] = az_cmul(anc_lik[r], v_buf[r]);
            }
        }

        deg_seen[anc_int] += 1;
        if (deg_seen[anc_int] == deg_tot[e1[e]]) {
            long double csum_r = 0.0L, csum_i = 0.0L;
            for (int r = 0; r < nl; ++r) {
                csum_r += (long double)anc_lik[r].r;
                csum_i += (long double)anc_lik[r].i;
            }
            Rcomplex csum_c;
            csum_c.r = (double)csum_r;
            csum_c.i = (double)csum_i;
            comp[anc_int] = csum_c;
            for (int r = 0; r < nl; ++r) {
                anc_lik[r] = az_cdiv(anc_lik[r], csum_c);
            }
        }
    }

    if (ret_liks) {
        SEXP out = PROTECT(allocMatrix(CPLXSXP, nb_node, nl));
        Rcomplex *out_p = COMPLEX(out);
        for (int r = 0; r < nl; ++r) {
            for (int n = 0; n < nb_node; ++n) {
                out_p[n + r * nb_node] = int_liks[(size_t)n * vs + (size_t)r];
            }
        }
        UNPROTECT(1);
        return out;
    }

    long double sum_r = 0.0L, sum_i = 0.0L;
    for (int n = 0; n < nb_node; ++n) {
        Rcomplex lc = az_clog(comp[n]);
        sum_r += (long double)lc.r;
        sum_i += (long double)lc.i;
    }
    Rcomplex dev;
    dev.r = -2.0 * (double)sum_r;
    dev.i = -2.0 * (double)sum_i;
    if (ISNAN(dev.r) || ISNAN(dev.i)) {
        return ScalarReal(R_PosInf);
    }
    return ScalarComplex(dev);
}

static void az_build_q_matrix(AzAceCtx *ctx, const double *p) {
    const int nl = ctx->nl;
    const int np = ctx->np;
    double *Q = ctx->Q_mat;
    const int *rmap = ctx->rate_map;
    for (int c = 0; c < nl; ++c) {
        for (int r = 0; r < nl; ++r) {
            int idx = rmap[r + c * nl];
            Q[r + c * nl] = (idx < np) ? p[idx] : 0.0;
        }
    }
    for (int r = 0; r < nl; ++r) {
        Q[r + r * nl] = 0.0;
        long double rsum = 0.0L;
        for (int c = 0; c < nl; ++c) {
            rsum += (long double)Q[r + c * nl];
        }
        Q[r + r * nl] = -(double)rsum;
    }
}

static void az_invert_gamma_real(AzAceCtx *ctx) {
    const int nl = ctx->nl;
    int info = 0;
    double *GAMMA = ctx->GAMMA;
    double anorm = AZ_DLANGE("1", &nl, &nl, GAMMA, &nl, ctx->work FCONE);
    memcpy(ctx->LU_tmp, GAMMA, (size_t)(nl * nl) * sizeof(double));
    double *INVG = ctx->INVG;
    memset(INVG, 0, (size_t)(nl * nl) * sizeof(double));
    for (int k = 0; k < nl; ++k) INVG[k + k * nl] = 1.0;

    AZ_DGESV(&nl, &nl, ctx->LU_tmp, &nl, ctx->ipiv, INVG, &nl, &info);
    if (info > 0) {
        Rf_error("Lapack routine dgesv: system is exactly singular: U[%d,%d] = 0", info, info);
    }
    if (info < 0) {
        Rf_error("error code %d from Lapack routine %s", info, "'dgesv'");
    }
    double rcond = 0.0;
    AZ_DGECON("1", &nl, ctx->LU_tmp, &nl, &anorm, &rcond, ctx->work, ctx->iwork, &info FCONE);
    if (info != 0) {
        Rf_error("error code %d from Lapack routine %s", info, "'dgecon'");
    }
    if (rcond < DBL_EPSILON) {
        Rf_error("system is computationally singular: reciprocal condition number = %g", rcond);
    }
}

static SEXP az_build_real_pstack_and_prune(AzAceCtx *ctx, int ret_liks) {
    const int nl = ctx->nl;
    const int n_uniq = ctx->n_uniq;
    const size_t ss  = ctx->slice_stride;
    const size_t mat_len = (size_t)(nl * nl);
    const double *GAMMA  = ctx->GAMMA;
    const double *INVG   = ctx->INVG;
    const double *lambda = ctx->lambda;
    double *D_tmp = ctx->D_tmp;
    double *A_tmp = ctx->A_tmp;
    memset(D_tmp, 0, mat_len * sizeof(double));
    const double one_d = 1.0, zero_d = 0.0;

    int gi_finite = 1;
    for (size_t idx = 0; idx < mat_len; ++idx) {
        if (!R_FINITE(GAMMA[idx]) || !R_FINITE(INVG[idx])) {
            gi_finite = 0;
            break;
        }
    }
    int all_p_finite = gi_finite;

    for (int u = 0; u < n_uniq; ++u) {
        const double t = ctx->u_el[u];
        int d_fin = gi_finite;
        for (int k = 0; k < nl; ++k) {
            const double ek = exp(lambda[k] * t);
            D_tmp[k + k * nl] = ek;
            if (!R_FINITE(ek)) d_fin = 0;
        }
        double *P_u = ctx->P_all + (size_t)u * ss;
        if (d_fin) {
            AZ_DGEMM("N", "N", &nl, &nl, &nl, &one_d,
                     GAMMA, &nl, D_tmp, &nl, &zero_d, A_tmp, &nl FCONE FCONE);
            AZ_DGEMM("N", "N", &nl, &nl, &nl, &one_d,
                     A_tmp, &nl, INVG, &nl, &zero_d, P_u, &nl FCONE FCONE);
            for (size_t idx = 0; idx < mat_len; ++idx) {
                if (!R_FINITE(P_u[idx])) { all_p_finite = 0; break; }
            }
        } else {
            all_p_finite = 0;
            for (int c = 0; c < nl; ++c) {
                for (int r = 0; r < nl; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < nl; ++k) s += GAMMA[r + k * nl] * D_tmp[k + c * nl];
                    A_tmp[r + c * nl] = s;
                }
            }
            for (int c = 0; c < nl; ++c) {
                for (int r = 0; r < nl; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < nl; ++k) s += A_tmp[r + k * nl] * INVG[k + c * nl];
                    P_u[r + c * nl] = s;
                }
            }
        }
    }

    return az_run_pruning_on_ctx(ctx, all_p_finite, ret_liks);
}

static SEXP az_eval_sym_core(AzAceCtx *ctx, int ret_liks) {
    const int nl = ctx->nl;
    int m_out = 0, info = 0;
    double vl = 0.0, vu = 0.0, abstol = 0.0;
    int il = 0, iu = 0;
    AZ_DSYEVR("V", "A", "L", &nl, ctx->Q_mat, &nl, &vl, &vu, &il, &iu,
              &abstol, &m_out, ctx->w_eig, ctx->Z_eig, &nl, ctx->isuppz,
              ctx->work, &ctx->lwork_sym, ctx->iwork, &ctx->liwork,
              &info FCONE FCONE FCONE);
    if (info != 0) {
        Rf_error("error code %d from Lapack routine %s", info, "'dsyevr'");
    }

    double *lambda = ctx->lambda;
    double *GAMMA  = ctx->GAMMA;
    for (int k = 0; k < nl; ++k) {
        int src_k = nl - 1 - k;
        lambda[k] = ctx->w_eig[src_k];
        memcpy(GAMMA + (size_t)k * (size_t)nl,
               ctx->Z_eig + (size_t)src_k * (size_t)nl,
               (size_t)nl * sizeof(double));
    }

    az_invert_gamma_real(ctx);
    return az_build_real_pstack_and_prune(ctx, ret_liks);
}

SEXP az_ace_ctx_eval_sym_c(SEXP s_ctx, SEXP s_p, SEXP s_return_liks) {
    AzAceCtx *ctx = (AzAceCtx *) R_ExternalPtrAddr(s_ctx);
    if (!ctx) Rf_error("az_ace_ctx_eval_sym: null context");
    if (!isReal(s_p) || LENGTH(s_p) < ctx->np) {
        Rf_error("az_ace_ctx_eval_sym: s_p must be a double vector of length >= %d", ctx->np);
    }

    const int np = ctx->np;
    const double *p = REAL(s_p);
    for (int i = 0; i < np; ++i) {
        if (ISNAN(p[i]) || !R_FINITE(p[i])) {
            return ScalarReal(1e+50);
        }
    }

    az_build_q_matrix(ctx, p);
    return az_eval_sym_core(ctx, LOGICAL(s_return_liks)[0]);
}

SEXP az_ace_ctx_eval_gen_c(SEXP s_ctx, SEXP s_p, SEXP s_return_liks) {
    AzAceCtx *ctx = (AzAceCtx *) R_ExternalPtrAddr(s_ctx);
    if (!ctx) Rf_error("az_ace_ctx_eval_gen: null context");
    if (!isReal(s_p) || LENGTH(s_p) < ctx->np) {
        Rf_error("az_ace_ctx_eval_gen: s_p must be a double vector of length >= %d", ctx->np);
    }

    const int nl = ctx->nl;
    const int np = ctx->np;
    const int ret_liks = LOGICAL(s_return_liks)[0];
    const double *p = REAL(s_p);
    for (int i = 0; i < np; ++i) {
        if (ISNAN(p[i]) || !R_FINITE(p[i])) {
            return ScalarReal(1e+50);
        }
    }

    az_build_q_matrix(ctx, p);

    int q_sym = 1;
    const double *Q = ctx->Q_mat;
    for (int c = 0; c < nl && q_sym; ++c) {
        for (int r = c + 1; r < nl; ++r) {
            if (Q[r + c * nl] != Q[c + r * nl]) {
                q_sym = 0;
                break;
            }
        }
    }
    if (q_sym) {
        return az_eval_sym_core(ctx, ret_liks);
    }

    int info = 0, one_i = 1;
    AZ_DGEEV("N", "V", &nl, ctx->Q_mat, &nl, ctx->w_eig, ctx->wi_eig,
             NULL, &one_i, ctx->Z_eig, &nl, ctx->work, &ctx->lwork, &info FCONE FCONE);
    if (info != 0) {
        Rf_error("error code %d from Lapack routine %s", info, "'dgeev'");
    }

    /* Match R src/modules/lapack/Lapack.c::La_rg complex classification rule */
    int has_cplx = 0;
    for (int k = 0; k < nl; ++k) {
        if (fabs(ctx->wi_eig[k]) > 10.0 * DBL_EPSILON * fabs(ctx->w_eig[k])) {
            has_cplx = 1;
            break;
        }
    }

    if (!has_cplx) {
        int ord[256];
        int *ord_p = (nl <= 256) ? ord : (int *) R_alloc((size_t)nl, sizeof(int));
        for (int k = 0; k < nl; ++k) ord_p[k] = k;
        for (int i = 1; i < nl; ++i) {
            int key = ord_p[i];
            double key_mod = fabs(ctx->w_eig[key]);
            int j = i - 1;
            while (j >= 0 && fabs(ctx->w_eig[ord_p[j]]) < key_mod) {
                ord_p[j + 1] = ord_p[j];
                --j;
            }
            ord_p[j + 1] = key;
        }
        double *lambda = ctx->lambda;
        double *GAMMA  = ctx->GAMMA;
        for (int k = 0; k < nl; ++k) {
            int src_k = ord_p[k];
            lambda[k] = ctx->w_eig[src_k];
            memcpy(GAMMA + (size_t)k * (size_t)nl,
                   ctx->Z_eig + (size_t)src_k * (size_t)nl,
                   (size_t)nl * sizeof(double));
        }
        az_invert_gamma_real(ctx);
        return az_build_real_pstack_and_prune(ctx, ret_liks);
    }

    az_ensure_cplx_workspace(ctx);

    Rcomplex *raw_lam = ctx->v_buf_c;
    Rcomplex *raw_vec = ctx->A_c;
    for (int k = 0; k < nl; ) {
        if (ctx->wi_eig[k] == 0.0) {
            raw_lam[k].r = ctx->w_eig[k];
            raw_lam[k].i = 0.0;
            for (int r = 0; r < nl; ++r) {
                raw_vec[r + k * nl].r = ctx->Z_eig[r + k * nl];
                raw_vec[r + k * nl].i = 0.0;
            }
            k += 1;
        } else {
            raw_lam[k].r     = ctx->w_eig[k];
            raw_lam[k].i     = ctx->wi_eig[k];
            raw_lam[k + 1].r = ctx->w_eig[k + 1];
            raw_lam[k + 1].i = ctx->wi_eig[k + 1];
            for (int r = 0; r < nl; ++r) {
                double vr_re = ctx->Z_eig[r + k * nl];
                double vr_im = ctx->Z_eig[r + (k + 1) * nl];
                raw_vec[r + k * nl].r       = vr_re;
                raw_vec[r + k * nl].i       = vr_im;
                raw_vec[r + (k + 1) * nl].r = vr_re;
                raw_vec[r + (k + 1) * nl].i = -vr_im;
            }
            k += 2;
        }
    }

    int ord[256];
    int *ord_p = (nl <= 256) ? ord : (int *) R_alloc((size_t)nl, sizeof(int));
    for (int k = 0; k < nl; ++k) ord_p[k] = k;
    for (int i = 1; i < nl; ++i) {
        int key = ord_p[i];
        double key_mod = hypot(raw_lam[key].r, raw_lam[key].i);
        int j = i - 1;
        while (j >= 0 && hypot(raw_lam[ord_p[j]].r, raw_lam[ord_p[j]].i) < key_mod) {
            ord_p[j + 1] = ord_p[j];
            --j;
        }
        ord_p[j + 1] = key;
    }

    Rcomplex *lambda_c = ctx->lambda_c;
    Rcomplex *GAMMA_c  = ctx->GAMMA_c;
    for (int k = 0; k < nl; ++k) {
        int src_k = ord_p[k];
        lambda_c[k] = raw_lam[src_k];
        memcpy(GAMMA_c + (size_t)k * (size_t)nl,
               raw_vec + (size_t)src_k * (size_t)nl,
               (size_t)nl * sizeof(Rcomplex));
    }

    int nl_mut = nl;
    double anorm = AZ_ZLANGE("1", &nl_mut, &nl_mut, GAMMA_c, &nl_mut, ctx->work FCONE);
    const size_t mat_len = (size_t)(nl * nl);
    memcpy(ctx->LU_c, GAMMA_c, mat_len * sizeof(Rcomplex));
    Rcomplex *INVG_c = ctx->INVG_c;
    memset(INVG_c, 0, mat_len * sizeof(Rcomplex));
    for (int k = 0; k < nl; ++k) INVG_c[k + k * nl].r = 1.0;

    AZ_ZGESV(&nl, &nl, ctx->LU_c, &nl, ctx->ipiv, INVG_c, &nl, &info);
    if (info > 0) {
        Rf_error("Lapack routine zgesv: system is exactly singular: U[%d,%d] = 0", info, info);
    }
    if (info < 0) {
        Rf_error("error code %d from Lapack routine %s", info, "'zgesv'");
    }
    double rcond = 0.0;
    AZ_ZGECON("1", &nl, ctx->LU_c, &nl, &anorm, &rcond, ctx->zwork_con, ctx->work, &info FCONE);
    if (info != 0) {
        Rf_error("error code %d from Lapack routine %s", info, "'zgecon'");
    }
    if (rcond < DBL_EPSILON) {
        Rf_error("system is computationally singular: reciprocal condition number = %g", rcond);
    }

    const int n_uniq = ctx->n_uniq;
    const size_t ss  = ctx->slice_stride;
    Rcomplex *D_c = ctx->D_c;
    Rcomplex *A_c = ctx->A_c;
    memset(D_c, 0, mat_len * sizeof(Rcomplex));
    const Rcomplex one_c = az_mk_cplx(1.0, 0.0), zero_c = az_mk_cplx(0.0, 0.0);

    int gi_finite = 1;
    for (size_t idx = 0; idx < mat_len; ++idx) {
        if (!az_cfinite(GAMMA_c[idx]) || !az_cfinite(INVG_c[idx])) {
            gi_finite = 0;
            break;
        }
    }
    int all_p_finite = gi_finite;

    for (int u = 0; u < n_uniq; ++u) {
        const double t = ctx->u_el[u];
        int d_fin = gi_finite;
        for (int k = 0; k < nl; ++k) {
            double er = exp(lambda_c[k].r * t);
            double ang = lambda_c[k].i * t;
            Rcomplex ek;
            ek.r = er * cos(ang);
            ek.i = er * sin(ang);
            D_c[k + k * nl] = ek;
            if (!az_cfinite(ek)) d_fin = 0;
        }
        Rcomplex *P_u = ctx->P_all_c + (size_t)u * ss;
        if (d_fin) {
            AZ_ZGEMM("N", "N", &nl, &nl, &nl, &one_c,
                     GAMMA_c, &nl, D_c, &nl, &zero_c, A_c, &nl FCONE FCONE);
            AZ_ZGEMM("N", "N", &nl, &nl, &nl, &one_c,
                     A_c, &nl, INVG_c, &nl, &zero_c, P_u, &nl FCONE FCONE);
            for (size_t idx = 0; idx < mat_len; ++idx) {
                if (!az_cfinite(P_u[idx])) { all_p_finite = 0; break; }
            }
        } else {
            all_p_finite = 0;
            for (int c = 0; c < nl; ++c) {
                for (int r = 0; r < nl; ++r) {
                    Rcomplex s = az_mk_cplx(0.0, 0.0);
                    for (int k = 0; k < nl; ++k) {
                        Rcomplex pr = az_cmul(GAMMA_c[r + k * nl], D_c[k + c * nl]);
                        s.r += pr.r; s.i += pr.i;
                    }
                    A_c[r + c * nl] = s;
                }
            }
            for (int c = 0; c < nl; ++c) {
                for (int r = 0; r < nl; ++r) {
                    Rcomplex s = az_mk_cplx(0.0, 0.0);
                    for (int k = 0; k < nl; ++k) {
                        Rcomplex pr = az_cmul(A_c[r + k * nl], INVG_c[k + c * nl]);
                        s.r += pr.r; s.i += pr.i;
                    }
                    P_u[r + c * nl] = s;
                }
            }
        }
    }

    return az_run_pruning_cplx_on_ctx(ctx, all_p_finite, ret_liks);
}

SEXP az_ace_ctx_eval_pstack_c(SEXP s_ctx, SEXP s_p_stack, SEXP s_return_liks) {
    AzAceCtx *ctx = (AzAceCtx *) R_ExternalPtrAddr(s_ctx);
    if (!ctx) Rf_error("az_ace_ctx_eval_pstack: null context");

    const int nl     = ctx->nl;
    const int n_uniq = ctx->n_uniq;
    const size_t ss  = ctx->slice_stride;
    const size_t mat_len = (size_t)(nl * nl);
    if (!isReal(s_p_stack) || (size_t)LENGTH(s_p_stack) < (size_t)n_uniq * mat_len) {
        Rf_error("az_ace_ctx_eval_pstack: invalid s_p_stack length");
    }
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
    return az_run_pruning_on_ctx(ctx, all_p_finite, LOGICAL(s_return_liks)[0]);
}

static void az_reroot_edge_real(
    double *L, int nb_node, int nl, int anc_int, int des_int, const double *P, double *tmp
) {
    for (int c = 0; c < nl; ++c) {
        const double *p_col = P + (size_t)c * (size_t)nl;
        double s = 0.0;
        for (int r = 0; r < nl; ++r) {
            s += L[des_int + r * nb_node] * p_col[r];
        }
        tmp[c] = L[anc_int + c * nb_node] / s;
    }

    long double rsum = 0.0L;
    for (int c = 0; c < nl; ++c) {
        const double *p_col = P + (size_t)c * (size_t)nl;
        double tp = 0.0;
        for (int r = 0; r < nl; ++r) {
            tp += tmp[r] * p_col[r];
        }
        double val = tp * L[des_int + c * nb_node];
        L[des_int + c * nb_node] = val;
        rsum += (long double)val;
    }
    const double rsum_d = (double)rsum;
    for (int c = 0; c < nl; ++c) {
        L[des_int + c * nb_node] /= rsum_d;
    }
}

static void az_reroot_edge_cplx(
    Rcomplex *L, int nb_node, int nl, int anc_int, int des_int, const double *P, Rcomplex *tmp
) {
    for (int c = 0; c < nl; ++c) {
        const double *p_col = P + (size_t)c * (size_t)nl;
        Rcomplex s = az_mk_cplx(0.0, 0.0);
        for (int r = 0; r < nl; ++r) {
            Rcomplex lr = L[des_int + r * nb_node];
            s.r += lr.r * p_col[r];
            s.i += lr.i * p_col[r];
        }
        tmp[c] = az_cdiv(L[anc_int + c * nb_node], s);
    }

    long double rsum_r = 0.0L, rsum_i = 0.0L;
    for (int c = 0; c < nl; ++c) {
        const double *p_col = P + (size_t)c * (size_t)nl;
        Rcomplex tp = az_mk_cplx(0.0, 0.0);
        for (int r = 0; r < nl; ++r) {
            tp.r += tmp[r].r * p_col[r];
            tp.i += tmp[r].i * p_col[r];
        }
        Rcomplex val = az_cmul(tp, L[des_int + c * nb_node]);
        L[des_int + c * nb_node] = val;
        rsum_r += (long double)val.r;
        rsum_i += (long double)val.i;
    }
    Rcomplex rsum_c;
    rsum_c.r = (double)rsum_r;
    rsum_c.i = (double)rsum_i;
    for (int c = 0; c < nl; ++c) {
        L[des_int + c * nb_node] = az_cdiv(L[des_int + c * nb_node], rsum_c);
    }
}

SEXP az_ace_reroot_joint_c(
    SEXP s_lik_anc,
    SEXP s_nb_tip,
    SEXP s_nb_node,
    SEXP s_nl,
    SEXP s_e1,
    SEXP s_e2,
    SEXP s_int_uidx,
    SEXP s_p_stack
) {
    const int nb_tip  = INTEGER(s_nb_tip)[0];
    const int nb_node = INTEGER(s_nb_node)[0];
    const int nl      = INTEGER(s_nl)[0];
    const int n_edges = LENGTH(s_e1);

    if ((!isReal(s_lik_anc) && !isComplex(s_lik_anc)) || !isMatrix(s_lik_anc) ||
        nrows(s_lik_anc) != nb_node || ncols(s_lik_anc) != nl) {
        Rf_error("az_ace_reroot_joint: s_lik_anc must be a %d x %d numeric or complex matrix",
                 nb_node, nl);
    }
    if (LENGTH(s_e2) != n_edges || LENGTH(s_int_uidx) != n_edges || (n_edges & 1) != 0) {
        Rf_error("az_ace_reroot_joint: invalid edge arrays");
    }
    if (!isReal(s_p_stack)) {
        Rf_error("az_ace_reroot_joint: s_p_stack must be double");
    }

    const int *e1     = INTEGER(s_e1);
    const int *e2     = INTEGER(s_e2);
    const int *uidx   = INTEGER(s_int_uidx);
    const double *P_all = REAL(s_p_stack);
    const size_t slice_stride = (size_t)nl * (size_t)nl;
    const size_t p_total = (size_t)LENGTH(s_p_stack);

    SEXP out = PROTECT(duplicate(s_lik_anc));

    if (isReal(out)) {
        double *L = REAL(out);
        double *tmp = (double *) R_alloc((size_t)nl, sizeof(double));
        for (int i = n_edges - 2; i >= 0; i -= 2) {
            const int anc_int = e1[i] - nb_tip;
            const int des1    = e2[i] - nb_tip;
            if (des1 >= 0) {
                int u1 = uidx[i];
                if (u1 < 0 || (size_t)(u1 + 1) * slice_stride > p_total) {
                    UNPROTECT(1);
                    Rf_error("az_ace_reroot_joint: P_stack index out of bounds");
                }
                az_reroot_edge_real(L, nb_node, nl, anc_int, des1,
                                    P_all + (size_t)u1 * slice_stride, tmp);
            }
            const int j    = i + 1;
            const int des2 = e2[j] - nb_tip;
            if (des2 >= 0) {
                int u2 = uidx[j];
                if (u2 < 0 || (size_t)(u2 + 1) * slice_stride > p_total) {
                    UNPROTECT(1);
                    Rf_error("az_ace_reroot_joint: P_stack index out of bounds");
                }
                az_reroot_edge_real(L, nb_node, nl, anc_int, des2,
                                    P_all + (size_t)u2 * slice_stride, tmp);
            }
        }
    } else {
        Rcomplex *L = COMPLEX(out);
        Rcomplex *tmp = (Rcomplex *) R_alloc((size_t)nl, sizeof(Rcomplex));
        for (int i = n_edges - 2; i >= 0; i -= 2) {
            const int anc_int = e1[i] - nb_tip;
            const int des1    = e2[i] - nb_tip;
            if (des1 >= 0) {
                int u1 = uidx[i];
                if (u1 < 0 || (size_t)(u1 + 1) * slice_stride > p_total) {
                    UNPROTECT(1);
                    Rf_error("az_ace_reroot_joint: P_stack index out of bounds");
                }
                az_reroot_edge_cplx(L, nb_node, nl, anc_int, des1,
                                    P_all + (size_t)u1 * slice_stride, tmp);
            }
            const int j    = i + 1;
            const int des2 = e2[j] - nb_tip;
            if (des2 >= 0) {
                int u2 = uidx[j];
                if (u2 < 0 || (size_t)(u2 + 1) * slice_stride > p_total) {
                    UNPROTECT(1);
                    Rf_error("az_ace_reroot_joint: P_stack index out of bounds");
                }
                az_reroot_edge_cplx(L, nb_node, nl, anc_int, des2,
                                    P_all + (size_t)u2 * slice_stride, tmp);
            }
        }
    }

    UNPROTECT(1);
    return out;
}
