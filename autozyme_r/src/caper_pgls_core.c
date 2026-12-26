/*
 * caper_pgls_core.c — C99 + runtime-resolved LAPACK kernel for autozyme's
 * `caper_pgls` patch (`caper::pgls`, `pgls.likelihood`, `pgls.blenTransform`,
 * `pgls.confint`, `pgls.profile`, `VCV.array`).
 *
 * Lifted from converged, audit-hardened task `test_caper_pgls/pipeline/src/caper_fast.c`:
 *   1. Exact zero-cancellation O(N k^2) Felsenstein positive-contrast postorder
 *      GLS in 80-bit `long double` (`az_caper_tree_quadform_c`) with automatic
 *      dense LAPACK fallback for non-positive transformed branches.
 *   2. Direct tree-based transformed VCV construction (`az_caper_tree_blen_transform_c`)
 *      and 2D/3D `VCV.array` construction (`az_caper_vcv_array_c`).
 *   3. Exact full-matrix 2D (`32 * DBL_EPSILON * |h| + 1e-15`) and bit-exact 3D
 *      user-supplied `VCV.array` verification (`az_caper_verify_vcv_matches_tree_c`).
 *   4. Dense LAPACK Cholesky (`dpotrf`/`dpocon`/`dpotrs`) + LU (`dgetrf`/`dgecon`/`dgetrs`)
 *      fallback (`az_caper_dense_quadform_call_c`) matching upstream `solve(V, tol = .Machine$double.eps)`.
 *   5. 1-slot byte-verified `Vt^{-1/2}` eigendecomposition cache via `dpotrf`/`dpocon`/
 *      `dpotri` + `dsyevd` (`az_caper_phyres_dsyevd_c`) for `phyres` & `anova.pgls`.
 *   6. Runtime LAPACK symbol resolution from the running R process's own loaded
 *      LAPACK/BLAS libraries (`GetModuleHandleA`/`LoadLibraryA` on Windows;
 *      `dlopen` of `base::La_library()` / `sessionInfo()$BLAS` + `RTLD_DEFAULT`
 *      on Unix), keeping `autozyme_r/src/Makevars` fork-safe and portable.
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
#include <R_ext/Lapack.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef FCONE
# define FCONE
#endif
#ifndef FCLEN
# define FCLEN
#endif

#ifdef _WIN32
# include <windows.h>
#else
# include <dlfcn.h>
#endif

/* =========================================================================
 * Runtime LAPACK symbol dispatch
 * ========================================================================= */

typedef void (*az_cp_dpotrf_fn)(const char*, const int*, double*, const int*,
                                int* FCLEN);
typedef void (*az_cp_dpocon_fn)(const char*, const int*, const double*, const int*,
                                const double*, double*, double*, int*, int* FCLEN);
typedef void (*az_cp_dpotrs_fn)(const char*, const int*, const int*, const double*,
                                const int*, double*, const int*, int* FCLEN);
typedef void (*az_cp_dpotri_fn)(const char*, const int*, double*, const int*,
                                int* FCLEN);
typedef void (*az_cp_dgetrf_fn)(const int*, const int*, double*, const int*,
                                int*, int*);
typedef void (*az_cp_dgecon_fn)(const char*, const int*, const double*, const int*,
                                const double*, double*, double*, int*, int* FCLEN);
typedef void (*az_cp_dgetrs_fn)(const char*, const int*, const int*, const double*,
                                const int*, const int*, double*, const int*, int* FCLEN);
typedef void (*az_cp_dsyevd_fn)(const char*, const char*, const int*, double*, const int*,
                                double*, double*, const int*, int*, const int*,
                                int* FCLEN FCLEN);

static struct {
    int ready;
    az_cp_dpotrf_fn dpotrf;
    az_cp_dpocon_fn dpocon;
    az_cp_dpotrs_fn dpotrs;
    az_cp_dpotri_fn dpotri;
    az_cp_dgetrf_fn dgetrf;
    az_cp_dgecon_fn dgecon;
    az_cp_dgetrs_fn dgetrs;
    az_cp_dsyevd_fn dsyevd;
} g_az_caper_la = {0};

#ifdef _WIN32
static void *az_cp_win_sym(HMODULE primary, HMODULE fallback, const char *name) {
    void *p = primary ? (void *)GetProcAddress(primary, name) : NULL;
    if (!p && fallback) p = (void *)GetProcAddress(fallback, name);
    return p;
}

static int az_cp_ensure_lapack(const char *blas_path, const char *lapack_path) {
    (void)blas_path;
    (void)lapack_path;
    if (g_az_caper_la.ready) return 1;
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
    if (!hLap && !hBlas) return 0;

    g_az_caper_la.dpotrf = (az_cp_dpotrf_fn) az_cp_win_sym(hLap, hBlas, "dpotrf_");
    g_az_caper_la.dpocon = (az_cp_dpocon_fn) az_cp_win_sym(hLap, hBlas, "dpocon_");
    g_az_caper_la.dpotrs = (az_cp_dpotrs_fn) az_cp_win_sym(hLap, hBlas, "dpotrs_");
    g_az_caper_la.dpotri = (az_cp_dpotri_fn) az_cp_win_sym(hLap, hBlas, "dpotri_");
    g_az_caper_la.dgetrf = (az_cp_dgetrf_fn) az_cp_win_sym(hLap, hBlas, "dgetrf_");
    g_az_caper_la.dgecon = (az_cp_dgecon_fn) az_cp_win_sym(hLap, hBlas, "dgecon_");
    g_az_caper_la.dgetrs = (az_cp_dgetrs_fn) az_cp_win_sym(hLap, hBlas, "dgetrs_");
    g_az_caper_la.dsyevd = (az_cp_dsyevd_fn) az_cp_win_sym(hLap, hBlas, "dsyevd_");

    if (!g_az_caper_la.dpotrf || !g_az_caper_la.dpocon || !g_az_caper_la.dpotrs ||
        !g_az_caper_la.dpotri || !g_az_caper_la.dgetrf || !g_az_caper_la.dgecon ||
        !g_az_caper_la.dgetrs || !g_az_caper_la.dsyevd) {
        return 0;
    }
    g_az_caper_la.ready = 1;
    return 1;
}
#else
static void *az_cp_unix_sym(void *primary, void *secondary, const char *name) {
    void *p = primary ? dlsym(primary, name) : NULL;
    if (!p) p = dlsym(RTLD_DEFAULT, name);
    if (!p && secondary) p = dlsym(secondary, name);
    return p;
}

static int az_cp_ensure_lapack(const char *blas_path, const char *lapack_path) {
    if (g_az_caper_la.ready) return 1;
    void *hLap  = NULL;
    void *hBlas = NULL;
    if (lapack_path && lapack_path[0] != '\0') {
        hLap = dlopen(lapack_path, RTLD_LAZY | RTLD_LOCAL);
    }
    if (blas_path && blas_path[0] != '\0') {
        hBlas = dlopen(blas_path, RTLD_LAZY | RTLD_LOCAL);
    }

    g_az_caper_la.dpotrf = (az_cp_dpotrf_fn) az_cp_unix_sym(hLap, hBlas, "dpotrf_");
    g_az_caper_la.dpocon = (az_cp_dpocon_fn) az_cp_unix_sym(hLap, hBlas, "dpocon_");
    g_az_caper_la.dpotrs = (az_cp_dpotrs_fn) az_cp_unix_sym(hLap, hBlas, "dpotrs_");
    g_az_caper_la.dpotri = (az_cp_dpotri_fn) az_cp_unix_sym(hLap, hBlas, "dpotri_");
    g_az_caper_la.dgetrf = (az_cp_dgetrf_fn) az_cp_unix_sym(hLap, hBlas, "dgetrf_");
    g_az_caper_la.dgecon = (az_cp_dgecon_fn) az_cp_unix_sym(hLap, hBlas, "dgecon_");
    g_az_caper_la.dgetrs = (az_cp_dgetrs_fn) az_cp_unix_sym(hLap, hBlas, "dgetrs_");
    g_az_caper_la.dsyevd = (az_cp_dsyevd_fn) az_cp_unix_sym(hLap, hBlas, "dsyevd_");

    if (!g_az_caper_la.dpotrf || !g_az_caper_la.dpocon || !g_az_caper_la.dpotrs ||
        !g_az_caper_la.dpotri || !g_az_caper_la.dgetrf || !g_az_caper_la.dgecon ||
        !g_az_caper_la.dgetrs || !g_az_caper_la.dsyevd) {
        return 0;
    }
    g_az_caper_la.ready = 1;
    return 1;
}
#endif

SEXP az_caper_probe_symbols_c(SEXP s_blas_path, SEXP s_lapack_path) {
    const char *bp = (TYPEOF(s_blas_path) == STRSXP && LENGTH(s_blas_path) >= 1 &&
                      STRING_ELT(s_blas_path, 0) != NA_STRING)
                         ? CHAR(STRING_ELT(s_blas_path, 0))
                         : "";
    const char *lp = (TYPEOF(s_lapack_path) == STRSXP && LENGTH(s_lapack_path) >= 1 &&
                      STRING_ELT(s_lapack_path, 0) != NA_STRING)
                         ? CHAR(STRING_ELT(s_lapack_path, 0))
                         : "";
    return Rf_ScalarLogical(az_cp_ensure_lapack(bp, lp));
}

/* =========================================================================
 * Persistent tree workspace & 1-slot byte-verified Vt^{-1/2} cache
 * ========================================================================= */

typedef struct {
    int N;
    int n_all;
    int n_edge;
    int root; /* 0-based */
    double root_edge;

    int *edge_parent; /* [n_edge], 0-based, postorder */
    int *edge_child;  /* [n_edge], 0-based, postorder */
    double *edge_len; /* [n_edge] */

    /* CSR children + postorder internal nodes for positive-contrast GLS */
    int *child_off;      /* [n_all + 1] */
    int *child_idx;      /* [n_edge] */
    int n_int_order;
    int *post_internals; /* [n_int_order] */

    /* Cached kappa-transformed heights h[0 .. n_all-1] */
    int has_last_kappa;
    double last_kappa;
    double *h_node;
    double *g_node;
    double *l_node;

    /* Reusable postorder contrast buffers */
    long double *v_sub; /* [n_all] */
    int m_cap;
    long double *M_bar; /* [n_all * m_cap] */
} az_caper_tree_ws_t;

/* 1-slot exact byte-verified Vt^{-1/2} eigendecomposition cache (for anova.pgls sequential refits) */
static int g_az_cp_vt_cache_n = 0;
static double *g_az_cp_vt_cache_key = NULL;   /* [N * N] exact Vt bytes */
static double *g_az_cp_vt_cache_U = NULL;     /* [N * N] */
static double *g_az_cp_vt_cache_sqrtw = NULL; /* [N] */

SEXP az_caper_clear_cache_c(void) {
    free(g_az_cp_vt_cache_key);
    free(g_az_cp_vt_cache_U);
    free(g_az_cp_vt_cache_sqrtw);
    g_az_cp_vt_cache_n = 0;
    g_az_cp_vt_cache_key = NULL;
    g_az_cp_vt_cache_U = NULL;
    g_az_cp_vt_cache_sqrtw = NULL;
    return R_NilValue;
}

static void az_caper_ws_free(az_caper_tree_ws_t *ws) {
    if (!ws) return;
    free(ws->edge_parent);
    free(ws->edge_child);
    free(ws->edge_len);
    free(ws->child_off);
    free(ws->child_idx);
    free(ws->post_internals);
    free(ws->h_node);
    free(ws->g_node);
    free(ws->l_node);
    free(ws->v_sub);
    free(ws->M_bar);
    free(ws);
}

static void az_caper_tree_ws_finalizer(SEXP ext) {
    az_caper_tree_ws_t *ws = (az_caper_tree_ws_t *)R_ExternalPtrAddr(ext);
    if (!ws) return;
    az_caper_ws_free(ws);
    R_ClearExternalPtr(ext);
}

SEXP az_caper_tree_ws_create_c(
    SEXP s_ntip,
    SEXP s_nall,
    SEXP s_root,
    SEXP s_root_edge,
    SEXP s_ep,
    SEXP s_ec,
    SEXP s_el
) {
    int N = Rf_asInteger(s_ntip);
    int n_all = Rf_asInteger(s_nall);
    int root = Rf_asInteger(s_root) - 1;
    double root_edge = Rf_asReal(s_root_edge);
    int n_edge = LENGTH(s_ep);
    if (LENGTH(s_ec) != n_edge || LENGTH(s_el) != n_edge) {
        Rf_error("az_caper_tree_ws_create: edge array length mismatch");
    }

    az_caper_tree_ws_t *ws = (az_caper_tree_ws_t *)calloc(1, sizeof(az_caper_tree_ws_t));
    if (!ws) Rf_error("az_caper_tree_ws_create: allocation failed");

    ws->N = N;
    ws->n_all = n_all;
    ws->n_edge = n_edge;
    ws->root = root;
    ws->root_edge = (R_FINITE(root_edge) && root_edge > 0.0) ? root_edge : 0.0;

    ws->edge_parent    = (int *)calloc((size_t)n_edge, sizeof(int));
    ws->edge_child     = (int *)calloc((size_t)n_edge, sizeof(int));
    ws->edge_len       = (double *)calloc((size_t)n_edge, sizeof(double));
    ws->child_off      = (int *)calloc((size_t)(n_all + 1), sizeof(int));
    ws->child_idx      = (int *)calloc((size_t)n_edge, sizeof(int));
    ws->post_internals = (int *)calloc((size_t)n_all, sizeof(int));
    ws->h_node         = (double *)calloc((size_t)n_all, sizeof(double));
    ws->g_node         = (double *)calloc((size_t)n_all, sizeof(double));
    ws->l_node         = (double *)calloc((size_t)n_all, sizeof(double));
    ws->v_sub          = (long double *)calloc((size_t)n_all, sizeof(long double));
    ws->m_cap          = 16;
    ws->M_bar          = (long double *)calloc((size_t)n_all * (size_t)ws->m_cap, sizeof(long double));

    if (!ws->edge_parent || !ws->edge_child || !ws->edge_len ||
        !ws->child_off || !ws->child_idx || !ws->post_internals ||
        !ws->h_node || !ws->g_node || !ws->l_node || !ws->v_sub || !ws->M_bar) {
        az_caper_ws_free(ws);
        Rf_error("az_caper_tree_ws_create: buffer allocation failed");
    }

    const int *ep = INTEGER(s_ep);
    const int *ec = INTEGER(s_ec);
    const double *el = REAL(s_el);
    int *deg = (int *)calloc((size_t)n_all, sizeof(int));
    int *rem = (int *)calloc((size_t)n_all, sizeof(int));
    int *cur_pos = (int *)calloc((size_t)n_all, sizeof(int));
    if (!deg || !rem || !cur_pos) {
        free(deg); free(rem); free(cur_pos);
        az_caper_ws_free(ws);
        Rf_error("az_caper_tree_ws_create: scratch allocation failed");
    }

    for (int e = 0; e < n_edge; e++) {
        int p = ep[e] - 1;
        int c = ec[e] - 1;
        ws->edge_parent[e] = p;
        ws->edge_child[e]  = c;
        ws->edge_len[e]    = el[e];
        deg[p]++;
    }
    ws->child_off[0] = 0;
    for (int u = 0; u < n_all; u++) {
        ws->child_off[u + 1] = ws->child_off[u] + deg[u];
        cur_pos[u] = ws->child_off[u];
        rem[u] = deg[u];
    }
    int n_int_ord = 0;
    for (int e = 0; e < n_edge; e++) {
        int p = ws->edge_parent[e];
        int c = ws->edge_child[e];
        ws->child_idx[cur_pos[p]++] = c;
        rem[p]--;
        if (rem[p] == 0) {
            ws->post_internals[n_int_ord++] = p;
        }
    }
    ws->n_int_order = n_int_ord;
    free(deg);
    free(rem);
    free(cur_pos);

    SEXP ext = PROTECT(R_MakeExternalPtr(ws, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ext, az_caper_tree_ws_finalizer, TRUE);
    UNPROTECT(1);
    return ext;
}

static void az_caper_ws_update_heights(az_caper_tree_ws_t *ws, double kappa) {
    if (ws->has_last_kappa && kappa == ws->last_kappa) return;
    const int n_all = ws->n_all;
    const int n_edge = ws->n_edge;
    double * restrict h = ws->h_node;
    memset(h, 0, (size_t)n_all * sizeof(double));

    double r0 = 0.0;
    if (ws->root_edge > 0.0) {
        r0 = (kappa == 0.0) ? 1.0 : ((kappa == 1.0) ? ws->root_edge : R_pow(ws->root_edge, kappa));
    }
    h[ws->root] = r0;

    const int * restrict ep = ws->edge_parent;
    const int * restrict ec = ws->edge_child;
    const double * restrict el = ws->edge_len;
    if (kappa == 1.0) {
        for (int e = n_edge - 1; e >= 0; e--) {
            h[ec[e]] = h[ep[e]] + el[e];
        }
    } else if (kappa == 0.0) {
        for (int e = n_edge - 1; e >= 0; e--) {
            h[ec[e]] = h[ep[e]] + ((el[e] > 0.0) ? 1.0 : 0.0);
        }
    } else {
        for (int e = n_edge - 1; e >= 0; e--) {
            double len = el[e];
            double tr = (len > 0.0) ? R_pow(len, kappa) : 0.0;
            h[ec[e]] = h[ep[e]] + tr;
        }
    }
    ws->last_kappa = kappa;
    ws->has_last_kappa = 1;
}

static void az_caper_ws_fill_vt(
    az_caper_tree_ws_t *ws,
    double kappa,
    double lambda,
    double delta,
    double *out_V
) {
    az_caper_ws_update_heights(ws, kappa);
    const int N = ws->N;
    const int n_all = ws->n_all;
    const int n_edge = ws->n_edge;
    const double * restrict h = ws->h_node;
    double * restrict g = ws->g_node;

    if (delta == 0.0) {
        for (int i = 0; i < N; i++) g[i] = (h[i] > 0.0) ? 1.0 : 0.0;
        for (int u = N; u < n_all; u++) g[u] = (lambda * h[u] > 0.0) ? 1.0 : 0.0;
    } else if (delta == 1.0) {
        for (int i = 0; i < N; i++) g[i] = h[i];
        for (int u = N; u < n_all; u++) g[u] = lambda * h[u];
    } else {
        const double lam_d = (lambda == 1.0) ? 1.0 : ((lambda == 0.0) ? 0.0 : R_pow(lambda, delta));
        for (int i = 0; i < N; i++) g[i] = (h[i] > 0.0) ? R_pow(h[i], delta) : 0.0;
        for (int u = N; u < n_all; u++) g[u] = (h[u] > 0.0) ? (lam_d * R_pow(h[u], delta)) : 0.0;
    }

    int *head_tip = (int *)malloc((size_t)n_all * sizeof(int));
    int *tail_tip = (int *)malloc((size_t)n_all * sizeof(int));
    int *next_tip = (int *)malloc((size_t)N * sizeof(int));
    if (!head_tip || !tail_tip || !next_tip) {
        free(head_tip); free(tail_tip); free(next_tip);
        Rf_error("az_caper_ws_fill_vt: scratch allocation failed");
    }

    for (int u = 0; u < n_all; u++) { head_tip[u] = -1; tail_tip[u] = -1; }
    for (int i = 0; i < N; i++) {
        head_tip[i] = i;
        tail_tip[i] = i;
        next_tip[i] = -1;
        out_V[(size_t)i * (size_t)N + (size_t)i] = g[i];
    }

    const int * restrict ep = ws->edge_parent;
    const int * restrict ec = ws->edge_child;
    for (int e = 0; e < n_edge; e++) {
        int p = ep[e];
        int c = ec[e];
        if (head_tip[c] < 0) continue;
        if (head_tip[p] < 0) {
            head_tip[p] = head_tip[c];
            tail_tip[p] = tail_tip[c];
        } else {
            double gp = g[p];
            for (int t1 = head_tip[p]; t1 >= 0; t1 = next_tip[t1]) {
                for (int t2 = head_tip[c]; t2 >= 0; t2 = next_tip[t2]) {
                    out_V[(size_t)t1 * (size_t)N + (size_t)t2] = gp;
                    out_V[(size_t)t2 * (size_t)N + (size_t)t1] = gp;
                }
            }
            next_tip[tail_tip[p]] = head_tip[c];
            tail_tip[p] = tail_tip[c];
        }
    }

    free(head_tip);
    free(tail_tip);
    free(next_tip);
}

SEXP az_caper_tree_blen_transform_c(SEXP ext, SEXP s_kappa, SEXP s_lambda, SEXP s_delta) {
    az_caper_tree_ws_t *ws = (az_caper_tree_ws_t *)R_ExternalPtrAddr(ext);
    if (!ws) Rf_error("az_caper_tree_blen_transform: null workspace");
    double kappa  = Rf_asReal(s_kappa);
    double lambda = Rf_asReal(s_lambda);
    double delta  = Rf_asReal(s_delta);

    SEXP s_V = PROTECT(Rf_allocMatrix(REALSXP, ws->N, ws->N));
    az_caper_ws_fill_vt(ws, kappa, lambda, delta, REAL(s_V));
    UNPROTECT(1);
    return s_V;
}

static void az_caper_raise_dense_error(int rc) {
    if (rc == 1) Rf_error("az_caper_dense_quadform: allocation failed");
    if (rc == 2) Rf_error("Lapack routine dgesv: system is exactly singular");
    if (rc == 3) Rf_error("Lapack routine dgesv: system is computationally singular");
    if (rc == 4) Rf_error("Lapack routine dgesv: solve failed");
    if (rc == 5) Rf_error("az_caper_dense_quadform: LAPACK symbols not initialized");
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((warn_unused_result))
#endif
static int az_caper_dense_quadform(
    int N,
    int m,
    double *V,
    const double *M,
    double *out_Q,
    double *out_logdet
) {
    if (!g_az_caper_la.ready && !az_cp_ensure_lapack("", "")) {
        return 5;
    }
    double *rhs = (double *)malloc((size_t)N * (size_t)m * sizeof(double));
    double *V_bak = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    if (!rhs || !V_bak) {
        free(rhs); free(V_bak);
        return 1;
    }
    memcpy(rhs, M, (size_t)N * (size_t)m * sizeof(double));
    memcpy(V_bak, V, (size_t)N * (size_t)N * sizeof(double));

    double anorm = 0.0;
    for (int j = 0; j < N; j++) {
        double colsum = 0.0;
        const double *vcol = V_bak + (size_t)j * (size_t)N;
        for (int i = 0; i < N; i++) colsum += fabs(vcol[i]);
        if (colsum > anorm) anorm = colsum;
    }

    int is_sym = 1;
    for (int j = 0; j < N && is_sym; j++) {
        for (int i = j + 1; i < N; i++) {
            if (V[(size_t)i + (size_t)j * (size_t)N] != V[(size_t)j + (size_t)i * (size_t)N]) {
                is_sym = 0;
                break;
            }
        }
    }

    int info = (is_sym && anorm > 0.0) ? 0 : 1;
    double logdet = 0.0;
    if (info == 0) {
        g_az_caper_la.dpotrf("U", &N, V, &N, &info FCONE);
        if (info == 0) {
            for (int i = 0; i < N; i++) {
                double rii = V[(size_t)i * (size_t)N + (size_t)i];
                if (!(rii > 0.0)) { info = 1; break; }
                logdet += 2.0 * log(rii);
            }
        }
        if (info == 0) {
            double rcond = 0.0;
            double *pwork = (double *)malloc((size_t)(3 * N) * sizeof(double));
            int *piwork = (int *)malloc((size_t)N * sizeof(int));
            int pinfo = 0;
            if (pwork && piwork) {
                g_az_caper_la.dpocon("U", &N, V, &N, &anorm, &rcond, pwork, piwork, &pinfo FCONE);
            } else {
                pinfo = -1;
            }
            free(pwork);
            free(piwork);
            if (pinfo != 0 || !(rcond >= DBL_EPSILON)) {
                info = 1;
            }
        }
        if (info == 0) {
            g_az_caper_la.dpotrs("U", &N, &m, V, &N, rhs, &N, &info FCONE);
        }
    }

    if (info != 0) {
        memcpy(V, V_bak, (size_t)N * (size_t)N * sizeof(double));
        memcpy(rhs, M, (size_t)N * (size_t)m * sizeof(double));
        int *ipiv = (int *)malloc((size_t)N * sizeof(int));
        if (!ipiv) {
            free(rhs); free(V_bak);
            return 1;
        }
        info = 0;
        g_az_caper_la.dgetrf(&N, &N, V, &N, ipiv, &info);
        if (info != 0) {
            free(ipiv); free(rhs); free(V_bak);
            return 2;
        }
        double rcond = 0.0;
        double *cwork = (double *)malloc((size_t)(4 * N) * sizeof(double));
        int *ciwork = (int *)malloc((size_t)N * sizeof(int));
        int cinfo = 0;
        if (cwork && ciwork && anorm > 0.0) {
            g_az_caper_la.dgecon("1", &N, V, &N, &anorm, &rcond, cwork, ciwork, &cinfo FCONE);
        }
        free(cwork);
        free(ciwork);
        if (anorm == 0.0 || cinfo != 0 || !(rcond >= DBL_EPSILON)) {
            free(ipiv); free(rhs); free(V_bak);
            return 3;
        }
        logdet = 0.0;
        for (int i = 0; i < N; i++) {
            double uii = fabs(V[(size_t)i * (size_t)N + (size_t)i]);
            if (uii == 0.0) {
                free(ipiv); free(rhs); free(V_bak);
                return 2;
            }
            logdet += log(uii);
        }
        g_az_caper_la.dgetrs("N", &N, &m, V, &N, ipiv, rhs, &N, &info FCONE);
        free(ipiv);
        if (info != 0) {
            free(rhs); free(V_bak);
            return 4;
        }
    }

    for (int c2 = 0; c2 < m; c2++) {
        const double *vcol2 = rhs + (size_t)c2 * (size_t)N;
        for (int c1 = 0; c1 < m; c1++) {
            const double *col1 = M + (size_t)c1 * (size_t)N;
            long double acc = 0.0L;
            for (int i = 0; i < N; i++) {
                acc += (long double)col1[i] * (long double)vcol2[i];
            }
            out_Q[c1 + c2 * m] = (double)acc;
        }
    }
    *out_logdet = logdet;
    free(rhs);
    free(V_bak);
    return 0;
}

/*
 * Zero-cancellation O(N m^2) Felsenstein positive-contrast postorder GLS:
 *   Q = sum_{p internal} sum_{c in children(p)} w_c (M_bar[c] - M_bar[p])^T (M_bar[c] - M_bar[p])
 *       + (1 / (v_sub[root] + g[root])) * M_bar[root]^T M_bar[root],
 *   log|V| = sum_{p internal} (sum_{c in children(p)} log(v_c) + log(W_p))
 *            + log(v_sub[root] + g[root]).
 */
SEXP az_caper_tree_quadform_c(
    SEXP ext,
    SEXP s_M,
    SEXP s_kappa,
    SEXP s_lambda,
    SEXP s_delta
) {
    az_caper_tree_ws_t *ws = (az_caper_tree_ws_t *)R_ExternalPtrAddr(ext);
    if (!ws) Rf_error("az_caper_tree_quadform: null workspace");

    const int N = ws->N;
    const int n_all = ws->n_all;
    const int n_edge = ws->n_edge;
    SEXP dimM = Rf_getAttrib(s_M, R_DimSymbol);
    if (dimM == R_NilValue || INTEGER(dimM)[0] != N) {
        Rf_error("az_caper_tree_quadform: M row count must equal N");
    }
    const int m = INTEGER(dimM)[1];
    SEXP s_M_real = PROTECT(TYPEOF(s_M) == REALSXP ? s_M : Rf_coerceVector(s_M, REALSXP));
    const double * restrict M = REAL(s_M_real);

    const double kappa  = Rf_asReal(s_kappa);
    const double lambda = Rf_asReal(s_lambda);
    const double delta  = Rf_asReal(s_delta);

    SEXP s_Q = PROTECT(Rf_allocMatrix(REALSXP, m, m));
    SEXP s_ldet = PROTECT(Rf_ScalarReal(0.0));

    if (!(delta > 0.0) || kappa < 0.0 || lambda < 0.0) {
        double *V_tmp = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        if (!V_tmp) {
            UNPROTECT(3);
            Rf_error("az_caper_tree_quadform: fallback allocation failed");
        }
        az_caper_ws_fill_vt(ws, kappa, lambda, delta, V_tmp);
        double logdet = 0.0;
        int rc = az_caper_dense_quadform(N, m, V_tmp, M, REAL(s_Q), &logdet);
        free(V_tmp);
        if (rc != 0) {
            UNPROTECT(3);
            az_caper_raise_dense_error(rc);
        }
        REAL(s_ldet)[0] = logdet;
        SEXP ans = PROTECT(Rf_allocVector(VECSXP, 2));
        SET_VECTOR_ELT(ans, 0, s_Q);
        SET_VECTOR_ELT(ans, 1, s_ldet);
        UNPROTECT(4);
        return ans;
    }

    az_caper_ws_update_heights(ws, kappa);
    const double * restrict h = ws->h_node;
    double * restrict g = ws->g_node;
    double * restrict l_node = ws->l_node;

    if (delta == 1.0) {
        for (int i = 0; i < N; i++) g[i] = h[i];
        for (int u = N; u < n_all; u++) g[u] = lambda * h[u];
    } else {
        const double lam_d = (lambda == 1.0) ? 1.0 : ((lambda == 0.0) ? 0.0 : R_pow(lambda, delta));
        for (int i = 0; i < N; i++) g[i] = (h[i] > 0.0) ? R_pow(h[i], delta) : 0.0;
        for (int u = N; u < n_all; u++) g[u] = (h[u] > 0.0) ? (lam_d * R_pow(h[u], delta)) : 0.0;
    }

    double max_g = 0.0;
    for (int i = 0; i < N; i++) if (g[i] > max_g) max_g = g[i];

    const int * restrict ep = ws->edge_parent;
    const int * restrict ec = ws->edge_child;
    int need_dense = 0;
    for (int e = 0; e < n_edge; e++) {
        int p = ep[e];
        int c = ec[e];
        double len = g[c] - g[p];
        l_node[c] = len;
        if (c < N) {
            if (!(len > 0.0)) { need_dense = 1; break; }
        } else {
            if (len < -1.0e-13 * (max_g > 1.0 ? max_g : 1.0)) { need_dense = 1; break; }
            if (len < 0.0) l_node[c] = 0.0;
        }
    }

    if (!need_dense) {
        if (m > ws->m_cap) {
            long double *new_M = (long double *)calloc((size_t)n_all * (size_t)m, sizeof(long double));
            if (!new_M) {
                UNPROTECT(3);
                Rf_error("az_caper_tree_quadform: M_bar realloc failed");
            }
            free(ws->M_bar);
            ws->M_bar = new_M;
            ws->m_cap = m;
        }

        long double * restrict v_sub = ws->v_sub;
        long double * restrict M_bar = ws->M_bar;
        for (int i = 0; i < N; i++) {
            v_sub[i] = 0.0L;
            long double *mi = M_bar + (size_t)i * (size_t)m;
            for (int a = 0; a < m; a++) {
                mi[a] = (long double)M[(size_t)i + (size_t)a * (size_t)N];
            }
        }

        long double *Q_acc = (long double *)calloc((size_t)m * (size_t)m, sizeof(long double));
        long double *diff = (long double *)malloc((size_t)m * sizeof(long double));
        if (!Q_acc || !diff) {
            free(Q_acc); free(diff);
            UNPROTECT(3);
            Rf_error("az_caper_tree_quadform: Q_acc allocation failed");
        }
        long double ldet = 0.0L;

        const int * restrict child_off = ws->child_off;
        const int * restrict child_idx = ws->child_idx;
        const int * restrict post_int = ws->post_internals;
        const int n_int = ws->n_int_order;

        for (int idx = 0; idx < n_int; idx++) {
            int p = post_int[idx];
            int c_beg = child_off[p];
            int c_end = child_off[p + 1];
            int d = c_end - c_beg;
            long double *mp = M_bar + (size_t)p * (size_t)m;

            if (d == 1) {
                int c = child_idx[c_beg];
                v_sub[p] = v_sub[c] + (long double)l_node[c];
                memcpy(mp, M_bar + (size_t)c * (size_t)m, (size_t)m * sizeof(long double));
                continue;
            }

            long double W_p = 0.0L;
            for (int a = 0; a < m; a++) mp[a] = 0.0L;

            for (int k = c_beg; k < c_end; k++) {
                int c = child_idx[k];
                long double vc = v_sub[c] + (long double)l_node[c];
                if (!(vc > 0.0L)) { need_dense = 1; break; }
                long double wc = 1.0L / vc;
                W_p += wc;
                ldet += logl(vc);
                const long double *mc = M_bar + (size_t)c * (size_t)m;
                for (int a = 0; a < m; a++) {
                    mp[a] += wc * mc[a];
                }
            }
            if (need_dense || !(W_p > 0.0L)) { need_dense = 1; break; }

            long double inv_Wp = 1.0L / W_p;
            v_sub[p] = inv_Wp;
            ldet += logl(W_p);
            for (int a = 0; a < m; a++) mp[a] *= inv_Wp;

            for (int k = c_beg; k < c_end; k++) {
                int c = child_idx[k];
                long double vc = v_sub[c] + (long double)l_node[c];
                long double wc = 1.0L / vc;
                const long double *mc = M_bar + (size_t)c * (size_t)m;
                for (int a = 0; a < m; a++) {
                    diff[a] = mc[a] - mp[a];
                }
                for (int a = 0; a < m; a++) {
                    long double wa = wc * diff[a];
                    long double *Qa = Q_acc + (size_t)a * (size_t)m;
                    for (int b = 0; b <= a; b++) {
                        Qa[b] += wa * diff[b];
                    }
                }
            }
        }

        if (!need_dense) {
            int r = ws->root;
            long double v_root = v_sub[r] + (long double)g[r];
            if (!(v_root > 0.0L)) {
                need_dense = 1;
            } else {
                long double w_root = 1.0L / v_root;
                ldet += logl(v_root);
                const long double *mr = M_bar + (size_t)r * (size_t)m;
                for (int a = 0; a < m; a++) {
                    long double wa = w_root * mr[a];
                    long double *Qa = Q_acc + (size_t)a * (size_t)m;
                    for (int b = 0; b <= a; b++) {
                        Qa[b] += wa * mr[b];
                    }
                }

                double *Q_out = REAL(s_Q);
                for (int a = 0; a < m; a++) {
                    for (int b = 0; b <= a; b++) {
                        double val = (double)Q_acc[(size_t)a * (size_t)m + (size_t)b];
                        Q_out[a * m + b] = val;
                        Q_out[b * m + a] = val;
                    }
                }
                REAL(s_ldet)[0] = (double)ldet;
            }
        }
        free(Q_acc);
        free(diff);
    }

    if (need_dense) {
        double *V_tmp = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        if (!V_tmp) {
            UNPROTECT(3);
            Rf_error("az_caper_tree_quadform: fallback allocation failed");
        }
        az_caper_ws_fill_vt(ws, kappa, lambda, delta, V_tmp);
        double logdet = 0.0;
        int rc = az_caper_dense_quadform(N, m, V_tmp, M, REAL(s_Q), &logdet);
        free(V_tmp);
        if (rc != 0) {
            UNPROTECT(3);
            az_caper_raise_dense_error(rc);
        }
        REAL(s_ldet)[0] = logdet;
    }

    SEXP ans = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(ans, 0, s_Q);
    SET_VECTOR_ELT(ans, 1, s_ldet);
    UNPROTECT(4);
    return ans;
}

SEXP az_caper_dense_quadform_call_c(SEXP s_V, SEXP s_M) {
    SEXP dimV = Rf_getAttrib(s_V, R_DimSymbol);
    SEXP dimM = Rf_getAttrib(s_M, R_DimSymbol);
    int N = INTEGER(dimV)[0];
    int m = INTEGER(dimM)[1];
    SEXP s_V_real = PROTECT(TYPEOF(s_V) == REALSXP ? s_V : Rf_coerceVector(s_V, REALSXP));
    SEXP s_M_real = PROTECT(TYPEOF(s_M) == REALSXP ? s_M : Rf_coerceVector(s_M, REALSXP));
    double *V_cp = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
    if (!V_cp) {
        UNPROTECT(2);
        Rf_error("az_caper_dense_quadform_call: allocation failed");
    }
    memcpy(V_cp, REAL(s_V_real), (size_t)N * (size_t)N * sizeof(double));

    SEXP s_Q = PROTECT(Rf_allocMatrix(REALSXP, m, m));
    SEXP s_ldet = PROTECT(Rf_ScalarReal(0.0));
    double logdet = 0.0;
    int rc = az_caper_dense_quadform(N, m, V_cp, REAL(s_M_real), REAL(s_Q), &logdet);
    free(V_cp);
    if (rc != 0) {
        UNPROTECT(4);
        az_caper_raise_dense_error(rc);
    }
    REAL(s_ldet)[0] = logdet;

    SEXP ans = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(ans, 0, s_Q);
    SET_VECTOR_ELT(ans, 1, s_ldet);
    UNPROTECT(5);
    return ans;
}

SEXP az_caper_phyres_dsyevd_c(SEXP s_Vt, SEXP s_res) {
    if (TYPEOF(s_Vt) != REALSXP || TYPEOF(s_res) != REALSXP) return R_NilValue;
    if (!g_az_caper_la.ready && !az_cp_ensure_lapack("", "")) return R_NilValue;
    SEXP dimV = Rf_getAttrib(s_Vt, R_DimSymbol);
    if (dimV == R_NilValue || LENGTH(dimV) != 2) return R_NilValue;
    int N = INTEGER(dimV)[0];
    if (INTEGER(dimV)[1] != N || LENGTH(s_res) != N) {
        Rf_error("az_caper_phyres_dsyevd: dimension mismatch");
    }

    size_t nn = (size_t)N * (size_t)N;
    const double *Vt_ptr = REAL(s_Vt);
    for (int j = 0; j < N; j++) {
        for (int i = j + 1; i < N; i++) {
            if (Vt_ptr[(size_t)i + (size_t)j * (size_t)N] != Vt_ptr[(size_t)j + (size_t)i * (size_t)N]) {
                return R_NilValue;
            }
        }
    }

    int hit = (g_az_cp_vt_cache_n == N && g_az_cp_vt_cache_key != NULL &&
               memcmp(g_az_cp_vt_cache_key, Vt_ptr, nn * sizeof(double)) == 0);

    if (!hit) {
        double *U = (double *)malloc(nn * sizeof(double));
        double *w = (double *)malloc((size_t)N * sizeof(double));
        if (!U || !w) {
            free(U); free(w);
            Rf_error("az_caper_phyres_dsyevd: allocation failed");
        }
        memcpy(U, Vt_ptr, nn * sizeof(double));

        double anorm = 0.0;
        for (int j = 0; j < N; j++) {
            double colsum = 0.0;
            const double *vcol = Vt_ptr + (size_t)j * (size_t)N;
            for (int i = 0; i < N; i++) colsum += fabs(vcol[i]);
            if (colsum > anorm) anorm = colsum;
        }
        int info = (anorm > 0.0) ? 0 : 1;
        if (info == 0) {
            g_az_caper_la.dpotrf("U", &N, U, &N, &info FCONE);
        }
        if (info == 0) {
            double rcond = 0.0;
            double *pwork = (double *)malloc((size_t)(3 * N) * sizeof(double));
            int *piwork = (int *)malloc((size_t)N * sizeof(int));
            int pinfo = 0;
            if (pwork && piwork) {
                g_az_caper_la.dpocon("U", &N, U, &N, &anorm, &rcond, pwork, piwork, &pinfo FCONE);
            } else {
                pinfo = -1;
            }
            free(pwork);
            free(piwork);
            if (pinfo != 0 || !(rcond >= DBL_EPSILON)) {
                info = 1;
            }
        }
        if (info == 0) {
            g_az_caper_la.dpotri("U", &N, U, &N, &info FCONE);
        }
        if (info != 0) {
            free(U); free(w);
            return R_NilValue;
        }

        int lwork = -1, liwork = -1;
        double wk_opt = 0.0;
        int iwk_opt = 0;
        g_az_caper_la.dsyevd("V", "U", &N, U, &N, w, &wk_opt, &lwork, &iwk_opt, &liwork, &info FCONE FCONE);
        if (info != 0) {
            free(U); free(w);
            return R_NilValue;
        }
        lwork = (int)wk_opt + 1;
        liwork = iwk_opt + 1;
        double *work = (double *)malloc((size_t)lwork * sizeof(double));
        int *iwork = (int *)malloc((size_t)liwork * sizeof(int));
        if (!work || !iwork) {
            free(work); free(iwork); free(U); free(w);
            Rf_error("az_caper_phyres_dsyevd: workspace allocation failed");
        }

        g_az_caper_la.dsyevd("V", "U", &N, U, &N, w, work, &lwork, iwork, &liwork, &info FCONE FCONE);
        free(work);
        free(iwork);

        if (info != 0 || !(w[0] > 0.0)) {
            free(U); free(w);
            return R_NilValue;
        }

        double *key_cp = (double *)malloc(nn * sizeof(double));
        if (!key_cp) { free(U); free(w); Rf_error("az_caper_phyres_dsyevd: key alloc failed"); }
        memcpy(key_cp, Vt_ptr, nn * sizeof(double));
        for (int k = 0; k < N; k++) w[k] = sqrt(w[k]);

        free(g_az_cp_vt_cache_key);
        free(g_az_cp_vt_cache_U);
        free(g_az_cp_vt_cache_sqrtw);
        g_az_cp_vt_cache_n = N;
        g_az_cp_vt_cache_key = key_cp;
        g_az_cp_vt_cache_U = U;
        g_az_cp_vt_cache_sqrtw = w;
    }

    const double * restrict U_use = g_az_cp_vt_cache_U;
    const double * restrict sw_use = g_az_cp_vt_cache_sqrtw;
    const double * restrict r = REAL(s_res);
    double *tmp = (double *)calloc((size_t)N, sizeof(double));
    if (!tmp) Rf_error("az_caper_phyres_dsyevd: tmp allocation failed");

    for (int k = 0; k < N; k++) {
        const double *uk = U_use + (size_t)k * (size_t)N;
        double acc = 0.0;
        for (int i = 0; i < N; i++) acc += uk[i] * r[i];
        tmp[k] = acc * sw_use[k];
    }

    SEXP s_out = PROTECT(Rf_allocMatrix(REALSXP, N, 1));
    double * restrict out = REAL(s_out);
    memset(out, 0, (size_t)N * sizeof(double));
    for (int k = 0; k < N; k++) {
        const double *uk = U_use + (size_t)k * (size_t)N;
        double tk = tmp[k];
        for (int i = 0; i < N; i++) out[i] += uk[i] * tk;
    }

    free(tmp);
    UNPROTECT(1);
    return s_out;
}

SEXP az_caper_vcv_array_c(
    SEXP s_ntip,
    SEXP s_nall,
    SEXP s_root,
    SEXP s_root_edge,
    SEXP s_ep,
    SEXP s_ec,
    SEXP s_el,
    SEXP s_dim
) {
    const int N = Rf_asInteger(s_ntip);
    const int n_all = Rf_asInteger(s_nall);
    const int root = Rf_asInteger(s_root) - 1;
    const double root_edge = Rf_asReal(s_root_edge);
    const int dim = Rf_asInteger(s_dim);
    const int n_edge = LENGTH(s_ep);
    const int *ep = INTEGER(s_ep);
    const int *ec = INTEGER(s_ec);
    const double *el = REAL(s_el);

    if (dim == 2) {
        double *height = (double *)calloc((size_t)n_all, sizeof(double));
        int *head_tip = (int *)malloc((size_t)n_all * sizeof(int));
        int *tail_tip = (int *)malloc((size_t)n_all * sizeof(int));
        int *next_tip = (int *)malloc((size_t)N * sizeof(int));
        if (!height || !head_tip || !tail_tip || !next_tip) {
            free(height); free(head_tip); free(tail_tip); free(next_tip);
            Rf_error("az_caper_vcv_array_c: allocation failed");
        }
        height[root] = (R_FINITE(root_edge) && root_edge > 0.0) ? root_edge : 0.0;
        for (int e = n_edge - 1; e >= 0; e--) {
            height[ec[e] - 1] = height[ep[e] - 1] + el[e];
        }

        SEXP s_V = PROTECT(Rf_allocMatrix(REALSXP, N, N));
        double * restrict V = REAL(s_V);
        for (int u = 0; u < n_all; u++) { head_tip[u] = -1; tail_tip[u] = -1; }
        for (int i = 0; i < N; i++) {
            head_tip[i] = i;
            tail_tip[i] = i;
            next_tip[i] = -1;
            V[(size_t)i * (size_t)N + (size_t)i] = height[i];
        }

        for (int e = 0; e < n_edge; e++) {
            int p = ep[e] - 1;
            int c = ec[e] - 1;
            if (head_tip[c] < 0) continue;
            if (head_tip[p] < 0) {
                head_tip[p] = head_tip[c];
                tail_tip[p] = tail_tip[c];
            } else {
                double hp = height[p];
                for (int t1 = head_tip[p]; t1 >= 0; t1 = next_tip[t1]) {
                    for (int t2 = head_tip[c]; t2 >= 0; t2 = next_tip[t2]) {
                        V[(size_t)t1 * (size_t)N + (size_t)t2] = hp;
                        V[(size_t)t2 * (size_t)N + (size_t)t1] = hp;
                    }
                }
                next_tip[tail_tip[p]] = head_tip[c];
                tail_tip[p] = tail_tip[c];
            }
        }
        free(height); free(head_tip); free(tail_tip); free(next_tip);
        UNPROTECT(1);
        return s_V;
    }

    int *parent_of = (int *)malloc((size_t)n_all * sizeof(int));
    double *node_el = (double *)calloc((size_t)n_all, sizeof(double));
    int *depth = (int *)calloc((size_t)n_all, sizeof(int));
    if (!parent_of || !node_el || !depth) {
        free(parent_of); free(node_el); free(depth);
        Rf_error("az_caper_vcv_array_c: 3d metadata allocation failed");
    }
    for (int u = 0; u < n_all; u++) parent_of[u] = -1;
    node_el[root] = (R_FINITE(root_edge) && root_edge > 0.0) ? root_edge : 0.0;
    depth[root] = 1;

    for (int e = n_edge - 1; e >= 0; e--) {
        int p = ep[e] - 1;
        int c = ec[e] - 1;
        parent_of[c] = p;
        node_el[c] = el[e];
        depth[c] = depth[p] + 1;
    }

    int max_depth = 1;
    for (int i = 0; i < N; i++) {
        if (depth[i] > max_depth) max_depth = depth[i];
    }

    double *anc_vals = (double *)calloc((size_t)n_all * (size_t)max_depth, sizeof(double));
    int *anc_cnt = (int *)calloc((size_t)n_all, sizeof(int));
    int *tmp_ids = (int *)malloc((size_t)(max_depth + 2) * sizeof(int));
    int *head_tip = (int *)malloc((size_t)n_all * sizeof(int));
    int *tail_tip = (int *)malloc((size_t)n_all * sizeof(int));
    int *next_tip = (int *)malloc((size_t)N * sizeof(int));
    if (!anc_vals || !anc_cnt || !tmp_ids || !head_tip || !tail_tip || !next_tip) {
        free(parent_of); free(node_el); free(depth);
        free(anc_vals); free(anc_cnt); free(tmp_ids);
        free(head_tip); free(tail_tip); free(next_tip);
        Rf_error("az_caper_vcv_array_c: 3d ancestor buffer allocation failed");
    }

    for (int u = 0; u < n_all; u++) {
        int k = 0;
        for (int cur = u; cur >= 0; cur = parent_of[cur]) {
            if (node_el[cur] > 0.0) {
                tmp_ids[k++] = cur;
            }
        }
        for (int a = 1; a < k; a++) {
            int key = tmp_ids[a];
            int b = a - 1;
            while (b >= 0 && tmp_ids[b] > key) {
                tmp_ids[b + 1] = tmp_ids[b];
                b--;
            }
            tmp_ids[b + 1] = key;
        }
        anc_cnt[u] = k;
        double *dst = anc_vals + (size_t)u * (size_t)max_depth;
        for (int a = 0; a < k; a++) {
            dst[a] = node_el[tmp_ids[a]];
        }
    }

    SEXP s_dims = PROTECT(Rf_allocVector(INTSXP, 3));
    INTEGER(s_dims)[0] = N;
    INTEGER(s_dims)[1] = N;
    INTEGER(s_dims)[2] = max_depth;
    size_t n2 = (size_t)N * (size_t)N;
    size_t total = n2 * (size_t)max_depth;
    SEXP s_V = PROTECT(Rf_allocArray(REALSXP, s_dims));
    double * restrict V = REAL(s_V);
    memset(V, 0, total * sizeof(double));

    for (int u = 0; u < n_all; u++) { head_tip[u] = -1; tail_tip[u] = -1; }
    for (int i = 0; i < N; i++) {
        head_tip[i] = i;
        tail_tip[i] = i;
        next_tip[i] = -1;
        int cnt = anc_cnt[i];
        const double *vals = anc_vals + (size_t)i * (size_t)max_depth;
        size_t base = (size_t)i * (size_t)N + (size_t)i;
        for (int s = 0; s < cnt; s++) {
            V[base + (size_t)s * n2] = vals[s];
        }
    }

    for (int e = 0; e < n_edge; e++) {
        int p = ep[e] - 1;
        int c = ec[e] - 1;
        if (head_tip[c] < 0) continue;
        if (head_tip[p] < 0) {
            head_tip[p] = head_tip[c];
            tail_tip[p] = tail_tip[c];
        } else {
            int cnt = anc_cnt[p];
            const double *vals = anc_vals + (size_t)p * (size_t)max_depth;
            if (cnt > 0) {
                for (int t1 = head_tip[p]; t1 >= 0; t1 = next_tip[t1]) {
                    for (int t2 = head_tip[c]; t2 >= 0; t2 = next_tip[t2]) {
                        size_t idx12 = (size_t)t1 * (size_t)N + (size_t)t2;
                        size_t idx21 = (size_t)t2 * (size_t)N + (size_t)t1;
                        for (int s = 0; s < cnt; s++) {
                            double v = vals[s];
                            size_t off = (size_t)s * n2;
                            V[idx12 + off] = v;
                            V[idx21 + off] = v;
                        }
                    }
                }
            }
            next_tip[tail_tip[p]] = head_tip[c];
            tail_tip[p] = tail_tip[c];
        }
    }

    free(parent_of); free(node_el); free(depth);
    free(anc_vals); free(anc_cnt); free(tmp_ids);
    free(head_tip); free(tail_tip); free(next_tip);
    UNPROTECT(2);
    return s_V;
}

static int az_caper_dbl_cmp(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static int az_caper_check_3d_cell(
    const double * restrict V,
    size_t base,
    size_t n2,
    int D,
    const double * restrict exp_nodeorder,
    const double * restrict exp_sorted,
    int cnt,
    double * restrict buf
) {
    int direct_ok = (cnt <= D);
    if (direct_ok) {
        for (int s = 0; s < cnt; s++) {
            double v = V[base + (size_t)s * n2];
            double e = exp_nodeorder[s];
            if (!R_FINITE(v) || !(v > 0.0) || v != e) {
                direct_ok = 0;
                break;
            }
        }
        if (direct_ok) {
            for (int s = cnt; s < D; s++) {
                double v = V[base + (size_t)s * n2];
                if (v != 0.0) {
                    direct_ok = 0;
                    break;
                }
            }
        }
    }
    if (direct_ok) return 1;

    int found = 0;
    for (int s = 0; s < D; s++) {
        double v = V[base + (size_t)s * n2];
        if (!R_FINITE(v) || v < 0.0) return 0;
        if (v > 0.0) {
            if (found >= cnt) return 0;
            buf[found++] = v;
        }
    }
    if (found != cnt) return 0;
    if (cnt == 0) return 1;
    if (cnt <= 32) {
        for (int a = 1; a < cnt; a++) {
            double key = buf[a];
            int b = a - 1;
            while (b >= 0 && buf[b] > key) {
                buf[b + 1] = buf[b];
                b--;
            }
            buf[b + 1] = key;
        }
    } else {
        qsort(buf, (size_t)cnt, sizeof(double), az_caper_dbl_cmp);
    }
    for (int a = 0; a < cnt; a++) {
        double e = exp_sorted[a];
        if (buf[a] != e) return 0;
    }
    return 1;
}

/*
 * Exact full-matrix / full-3D-array verification of a user-supplied VCV.array
 * against the tree workspace. Checks every diagonal AND every off-diagonal
 * pair (both (i,j) and (j,i)) in a single O(N^2) (2D) or O(N^2 * D) (3D) pass
 * with immediate early exit on the first mismatch.
 */
SEXP az_caper_verify_vcv_matches_tree_c(SEXP ext, SEXP s_V) {
    az_caper_tree_ws_t *ws = (az_caper_tree_ws_t *)R_ExternalPtrAddr(ext);
    if (!ws || TYPEOF(s_V) != REALSXP) return Rf_ScalarLogical(0);
    SEXP s_dim = Rf_getAttrib(s_V, R_DimSymbol);
    if (s_dim == R_NilValue || TYPEOF(s_dim) != INTSXP) return Rf_ScalarLogical(0);
    const int nd = LENGTH(s_dim);
    if (nd != 2 && nd != 3) return Rf_ScalarLogical(0);
    const int N = ws->N;
    if (INTEGER(s_dim)[0] != N || INTEGER(s_dim)[1] != N) return Rf_ScalarLogical(0);

    const int n_all = ws->n_all;
    const int n_edge = ws->n_edge;
    const int * restrict ep = ws->edge_parent;
    const int * restrict ec = ws->edge_child;
    const double * restrict el = ws->edge_len;
    const double * restrict V = REAL(s_V);
    const size_t n2 = (size_t)N * (size_t)N;
    const long long expected_pairs = ((long long)N * (long long)(N - 1)) / 2;

    if (nd == 2) {
        az_caper_ws_update_heights(ws, 1.0);
        const double * restrict h = ws->h_node;
        for (int i = 0; i < N; i++) {
            if (!R_FINITE(h[i])) return Rf_ScalarLogical(0);
        }
        const double floor_tol = 1.0e-15;
        const double rel_tol = 32.0 * 2.2204460492503131e-16;

        int *head_tip = (int *)malloc((size_t)n_all * sizeof(int));
        int *tail_tip = (int *)malloc((size_t)n_all * sizeof(int));
        int *next_tip = (int *)malloc((size_t)N * sizeof(int));
        if (!head_tip || !tail_tip || !next_tip) {
            free(head_tip); free(tail_tip); free(next_tip);
            Rf_error("az_caper_verify_vcv_matches_tree_c: allocation failed");
        }

        int match = 1;
        for (int u = 0; u < n_all; u++) { head_tip[u] = -1; tail_tip[u] = -1; }
        for (int i = 0; i < N; i++) {
            head_tip[i] = i;
            tail_tip[i] = i;
            next_tip[i] = -1;
            double vii = V[(size_t)i * (size_t)N + (size_t)i];
            double tol = rel_tol * fabs(h[i]) + floor_tol;
            if (!R_FINITE(vii) || fabs(vii - h[i]) > tol) {
                match = 0;
                break;
            }
        }

        long long pairs_checked = 0;
        for (int e = 0; e < n_edge && match; e++) {
            int p = ep[e];
            int c = ec[e];
            if (head_tip[c] < 0) continue;
            if (head_tip[p] < 0) {
                head_tip[p] = head_tip[c];
                tail_tip[p] = tail_tip[c];
            } else {
                double hp = h[p];
                if (!R_FINITE(hp)) {
                    match = 0;
                    break;
                }
                double tol = rel_tol * fabs(hp) + floor_tol;
                for (int t1 = head_tip[p]; t1 >= 0 && match; t1 = next_tip[t1]) {
                    for (int t2 = head_tip[c]; t2 >= 0; t2 = next_tip[t2]) {
                        double v12 = V[(size_t)t1 + (size_t)t2 * (size_t)N];
                        double v21 = V[(size_t)t2 + (size_t)t1 * (size_t)N];
                        if (!R_FINITE(v12) || fabs(v12 - hp) > tol ||
                            !R_FINITE(v21) || fabs(v21 - hp) > tol) {
                            match = 0;
                            break;
                        }
                        pairs_checked++;
                    }
                }
                next_tip[tail_tip[p]] = head_tip[c];
                tail_tip[p] = tail_tip[c];
            }
        }

        free(head_tip);
        free(tail_tip);
        free(next_tip);
        if (match && pairs_checked != expected_pairs) match = 0;
        return Rf_ScalarLogical(match);
    }

    /* nd == 3: verify every (i, j, 1..D) branch-length multiset exactly */
    const int D = INTEGER(s_dim)[2];
    if (D <= 0) return Rf_ScalarLogical(0);
    for (int e = 0; e < n_edge; e++) {
        if (!R_FINITE(el[e]) || el[e] < 0.0) return Rf_ScalarLogical(0);
    }

    int *parent_of = (int *)malloc((size_t)n_all * sizeof(int));
    double *node_el = (double *)calloc((size_t)n_all, sizeof(double));
    int *depth = (int *)calloc((size_t)n_all, sizeof(int));
    if (!parent_of || !node_el || !depth) {
        free(parent_of); free(node_el); free(depth);
        Rf_error("az_caper_verify_vcv_matches_tree_c: 3d metadata allocation failed");
    }
    for (int u = 0; u < n_all; u++) parent_of[u] = -1;
    node_el[ws->root] = ws->root_edge;
    depth[ws->root] = 1;
    for (int e = n_edge - 1; e >= 0; e--) {
        int p = ep[e];
        int c = ec[e];
        parent_of[c] = p;
        node_el[c] = el[e];
        depth[c] = depth[p] + 1;
    }

    int max_depth = 1;
    for (int i = 0; i < N; i++) {
        if (depth[i] > max_depth) max_depth = depth[i];
    }

    double *anc_no = (double *)calloc((size_t)n_all * (size_t)max_depth, sizeof(double));
    double *anc_so = (double *)calloc((size_t)n_all * (size_t)max_depth, sizeof(double));
    int *anc_cnt = (int *)calloc((size_t)n_all, sizeof(int));
    int *tmp_ids = (int *)malloc((size_t)(max_depth + 2) * sizeof(int));
    double *buf = (double *)malloc((size_t)(max_depth + 2) * sizeof(double));
    int *head_tip = (int *)malloc((size_t)n_all * sizeof(int));
    int *tail_tip = (int *)malloc((size_t)n_all * sizeof(int));
    int *next_tip = (int *)malloc((size_t)N * sizeof(int));
    if (!anc_no || !anc_so || !anc_cnt || !tmp_ids || !buf ||
        !head_tip || !tail_tip || !next_tip) {
        free(parent_of); free(node_el); free(depth);
        free(anc_no); free(anc_so); free(anc_cnt); free(tmp_ids); free(buf);
        free(head_tip); free(tail_tip); free(next_tip);
        Rf_error("az_caper_verify_vcv_matches_tree_c: 3d buffer allocation failed");
    }

    int match = 1;
    for (int u = 0; u < n_all; u++) {
        int k = 0;
        for (int cur = u; cur >= 0; cur = parent_of[cur]) {
            if (node_el[cur] > 0.0) {
                tmp_ids[k++] = cur;
            }
        }
        if (k > D) {
            if (u < N) { match = 0; break; }
        }
        for (int a = 1; a < k; a++) {
            int key = tmp_ids[a];
            int b = a - 1;
            while (b >= 0 && tmp_ids[b] > key) {
                tmp_ids[b + 1] = tmp_ids[b];
                b--;
            }
            tmp_ids[b + 1] = key;
        }
        anc_cnt[u] = k;
        double *dst_no = anc_no + (size_t)u * (size_t)max_depth;
        double *dst_so = anc_so + (size_t)u * (size_t)max_depth;
        for (int a = 0; a < k; a++) {
            double v = node_el[tmp_ids[a]];
            dst_no[a] = v;
            dst_so[a] = v;
        }
        if (k > 1) {
            if (k <= 32) {
                for (int a = 1; a < k; a++) {
                    double key = dst_so[a];
                    int b = a - 1;
                    while (b >= 0 && dst_so[b] > key) {
                        dst_so[b + 1] = dst_so[b];
                        b--;
                    }
                    dst_so[b + 1] = key;
                }
            } else {
                qsort(dst_so, (size_t)k, sizeof(double), az_caper_dbl_cmp);
            }
        }
    }

    for (int u = 0; u < n_all; u++) { head_tip[u] = -1; tail_tip[u] = -1; }
    for (int i = 0; i < N && match; i++) {
        head_tip[i] = i;
        tail_tip[i] = i;
        next_tip[i] = -1;
        size_t base = (size_t)i * (size_t)N + (size_t)i;
        const double *no = anc_no + (size_t)i * (size_t)max_depth;
        const double *so = anc_so + (size_t)i * (size_t)max_depth;
        if (!az_caper_check_3d_cell(V, base, n2, D, no, so, anc_cnt[i], buf)) {
            match = 0;
            break;
        }
    }

    long long pairs_checked = 0;
    for (int e = 0; e < n_edge && match; e++) {
        int p = ep[e];
        int c = ec[e];
        if (head_tip[c] < 0) continue;
        if (head_tip[p] < 0) {
            head_tip[p] = head_tip[c];
            tail_tip[p] = tail_tip[c];
        } else {
            int cnt = anc_cnt[p];
            if (cnt > D) {
                match = 0;
                break;
            }
            const double *no = anc_no + (size_t)p * (size_t)max_depth;
            const double *so = anc_so + (size_t)p * (size_t)max_depth;
            for (int t1 = head_tip[p]; t1 >= 0 && match; t1 = next_tip[t1]) {
                for (int t2 = head_tip[c]; t2 >= 0; t2 = next_tip[t2]) {
                    size_t idx12 = (size_t)t1 + (size_t)t2 * (size_t)N;
                    size_t idx21 = (size_t)t2 + (size_t)t1 * (size_t)N;
                    if (!az_caper_check_3d_cell(V, idx12, n2, D, no, so, cnt, buf) ||
                        !az_caper_check_3d_cell(V, idx21, n2, D, no, so, cnt, buf)) {
                        match = 0;
                        break;
                    }
                    pairs_checked++;
                }
            }
            next_tip[tail_tip[p]] = head_tip[c];
            tail_tip[p] = tail_tip[c];
        }
    }

    free(parent_of); free(node_el); free(depth);
    free(anc_no); free(anc_so); free(anc_cnt); free(tmp_ids); free(buf);
    free(head_tip); free(tail_tip); free(next_tip);
    if (match && pairs_checked != expected_pairs) match = 0;
    return Rf_ScalarLogical(match);
}
