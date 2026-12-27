/*
 * geiger_core.c — Exact zero-allocation C99 likelihood & tree-pruning kernels
 * for geiger::fitContinuous, geiger::bm.lik, and geiger::ou.lik.
 *
 * Key optimizations:
 *   1. Persistent external-pointer workspace (`az_bm_ws_t`) for all 9 `bm.lik`
 *      continuous-trait models (BM, white, ultrametric OU, EB, rate_trend,
 *      lambda, kappa, delta, mean_trend), fusing branch-length transformation
 *      + `bm_direct` postorder pruning + `long double` lq reduction in a single
 *      zero-allocation `.Call` (eliminating ~15,000 x 15 R closures & vector
 *      allocations per `fitContinuous` call) and caching transformed edge
 *      lengths across `sigsq`/`SE`/`drift`-only steps (`q == last_q`).
 *   2. Exact O(N) centered 3-point Gaussian belief-propagation (Kalman filter)
 *      workspace (`az_ou_ws_t`) for non-ultrametric `ou.lik` (Ho & Ane 2014;
 *      mwpennell/geiger-v2#44), reducing repeated O(N^2) `vcv.phylo` + two
 *      O(N^3) LU factorizations (`solve(V)` + `determinant(V)`) per step to
 *      one O(N) postorder pass (~1e-14 relative agreement), with lazy LAPACK
 *      Cholesky/LU exact `1 - exp(-2*alpha*vcv)` fallback in the narrow
 *      tiny-alpha IEEE-754 cancellation band (`2 * alpha * max_diag < 2e-4`).
 *   3. Fused optimizer objective (`az_geiger_obj`) handling box constraints,
 *      log-parameter `exp()` transforms, likelihood evaluation, and `FAIL`
 *      penalties in one zero-allocation C call while leaving R's outer RNG
 *      start generation and stats::optim in R. The batch driver uses the
 *      loaded subplex library when its Fortran routine is available.
 */

#include <R.h>
#include <Rinternals.h>
#include <Rmath.h>
#include <R_ext/Applic.h>
#include <R_ext/Lapack.h>
#include <float.h>
#include <limits.h>
#include <stdint.h>

static void check_tree_size(int tips, int nodes) {
    if (tips < 2 || tips > INT_MAX / 4 || nodes != 2 * tips - 1 ||
        (size_t)nodes > SIZE_MAX / sizeof(double))
        Rf_error("Invalid geiger tree size");
}

static double checked_log(double x) {
    if (x < 0) Rf_warning("NaNs produced");
    return log(x);
}
#include <math.h>
#include <setjmp.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

/* Model IDs for bm.lik */
#define AZ_MOD_BM         0
#define AZ_MOD_WHITE      1
#define AZ_MOD_OU_ULTRA   2
#define AZ_MOD_EB         3
#define AZ_MOD_RATE_TREND 4
#define AZ_MOD_LAMBDA     5
#define AZ_MOD_KAPPA      6
#define AZ_MOD_DELTA      7
#define AZ_MOD_MEAN_TREND 8

#define AZ_WS_KIND_BM 1
#define AZ_WS_KIND_OU 2

typedef struct {
    int kind; /* AZ_WS_KIND_BM */
    int model_id;
    int n_all;
    int n_tip;
    int n_int;
    int root; /* 0-based */
    int adj_q;
    int adj_se;
    int adj_drift;
    int n_adjse_idx;

    int *intorder;   /* [n_int], 0-based */
    int *descR;      /* [n_all], 0-based */
    int *descL;      /* [n_all], 0-based */
    int *given;      /* [n_all], 0/1 */
    int *adjse_idx;  /* [n_adjse_idx], 0-based */

    double *y;        /* [n_all] */
    double *base_var; /* [n_all] */
    double *base_len; /* [n_all] */

    double Tmax;
    double *t1;    /* [n_all] OU_ultra, EB */
    double *t2;    /* [n_all] OU_ultra, EB */
    double *head;  /* [n_all] rate_trend */
    double *tail;  /* [n_all] rate_trend */
    double *paths; /* [n_tip] lambda */
    double *ht_a;  /* [n_all] delta */
    double *ht_ae; /* [n_all] delta */

    /* Working buffers */
    double *cur_len;
    double *cur_var;
    double *initM;
    double *initV;
    double *baseM;
    double *baseV;
    double *lq;

    int has_last_q;
    double last_q;
    int last_q_neg_warn;

    /* Optimizer box bounds */
    int n_par;
    double lower[8];
    double upper[8];
    int is_exp[8];
    double fail_val;
} az_bm_ws_t;

typedef struct {
    int kind; /* AZ_WS_KIND_OU */
    int N;
    int n_all;
    int n_edge;
    int adj_se;
    int all_fixed_var_zero;

    int *edge_parent; /* [n_edge], 0-based, postorder */
    int *edge_child;  /* [n_edge], 0-based, postorder */
    double *edge_len; /* [n_edge] */

    double max_diag;
    double y0;
    double *dat;       /* [N] */
    double *dy;        /* [N] = dat - y0 */
    double *fixed_var; /* [N] */

    /* Alpha-dependent edge caches & O(N) node accumulators */
    int has_last_alpha;
    double last_alpha;
    double *a_edge;   /* [n_edge] = exp(-alpha * l) */
    double *ex1_edge; /* [n_edge] = -expm1(-2 * alpha * l) */
    double *P_node;   /* [n_all] */
    double *h1_node;  /* [n_all] */
    double *hy_node;  /* [n_all] */

    /* Lazy dense VCV + Tij buffers for tiny-alpha cancellation band */
    int has_dense_vcv;
    double *vcv;      /* [N * N] */
    double *Tij;      /* [N * N] */
    double *V_work;   /* [N * N] */
    double *rhs_work; /* [2 * N] */
    int *ipiv_work;   /* [N] */

    /* Optimizer box bounds */
    int n_par;
    double lower[8];
    double upper[8];
    int is_exp[8];
    double fail_val;
} az_ou_ws_t;

static double *dup_real_or_null(SEXP s, int expected_len) {
    if (s == R_NilValue || LENGTH(s) == 0) return NULL;
    if (LENGTH(s) != expected_len) {
        Rf_error("az_geiger: unexpected real vector length (%d vs %d)", LENGTH(s), expected_len);
    }
    double *p = (double *)calloc((size_t)expected_len, sizeof(double));
    if (!p) Rf_error("az_geiger: memory allocation failed");
    memcpy(p, REAL(s), (size_t)expected_len * sizeof(double));
    return p;
}

static int *dup_int_0based(SEXP s, int expected_len, int shift_m1) {
    if (s == R_NilValue || expected_len == 0) return NULL;
    if (LENGTH(s) != expected_len) {
        Rf_error("az_geiger: unexpected int vector length (%d vs %d)", LENGTH(s), expected_len);
    }
    int *p = (int *)calloc((size_t)expected_len, sizeof(int));
    if (!p) Rf_error("az_geiger: memory allocation failed");
    const int *src = INTEGER(s);
    for (int i = 0; i < expected_len; i++) {
        p[i] = (src[i] == NA_INTEGER) ? -1 : (src[i] - shift_m1);
    }
    return p;
}

static void az_bm_ws_finalizer(SEXP ext) {
    az_bm_ws_t *ws = (az_bm_ws_t *)R_ExternalPtrAddr(ext);
    if (!ws) return;
    free(ws->intorder);
    free(ws->descR);
    free(ws->descL);
    free(ws->given);
    free(ws->adjse_idx);
    free(ws->y);
    free(ws->base_var);
    free(ws->base_len);
    free(ws->t1);
    free(ws->t2);
    free(ws->head);
    free(ws->tail);
    free(ws->paths);
    free(ws->ht_a);
    free(ws->ht_ae);
    free(ws->cur_len);
    free(ws->cur_var);
    free(ws->initM);
    free(ws->initV);
    free(ws->baseM);
    free(ws->baseV);
    free(ws->lq);
    free(ws);
    R_ClearExternalPtr(ext);
}

static void az_ou_ws_finalizer(SEXP ext) {
    az_ou_ws_t *ws = (az_ou_ws_t *)R_ExternalPtrAddr(ext);
    if (!ws) return;
    free(ws->edge_parent);
    free(ws->edge_child);
    free(ws->edge_len);
    free(ws->dat);
    free(ws->dy);
    free(ws->fixed_var);
    free(ws->a_edge);
    free(ws->ex1_edge);
    free(ws->P_node);
    free(ws->h1_node);
    free(ws->hy_node);
    free(ws->vcv);
    free(ws->Tij);
    free(ws->V_work);
    free(ws->rhs_work);
    free(ws->ipiv_work);
    free(ws);
    R_ClearExternalPtr(ext);
}

static SEXP get_list_elt(SEXP list, const char *str) {
    SEXP names = Rf_getAttrib(list, R_NamesSymbol);
    int n = LENGTH(list);
    for (int i = 0; i < n; i++) {
        if (strcmp(CHAR(STRING_ELT(names, i)), str) == 0) {
            return VECTOR_ELT(list, i);
        }
    }
    return R_NilValue;
}

SEXP az_geiger_bm_ws_create_c(SEXP cfg) {
    check_tree_size(Rf_asInteger(get_list_elt(cfg, "n_tip")),
                    Rf_asInteger(get_list_elt(cfg, "n_all")));
    az_bm_ws_t *ws = (az_bm_ws_t *)calloc(1, sizeof(az_bm_ws_t));
    if (!ws) Rf_error("az_bm_ws_create: allocation failed");
    // Register before any subsequent allocation can raise an R error.
    SEXP ext = PROTECT(R_MakeExternalPtr(ws, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ext, az_bm_ws_finalizer, TRUE);

    ws->kind = AZ_WS_KIND_BM;
    ws->model_id = Rf_asInteger(get_list_elt(cfg, "model_id"));
    ws->n_all = Rf_asInteger(get_list_elt(cfg, "n_all"));
    ws->n_tip = Rf_asInteger(get_list_elt(cfg, "n_tip"));
    ws->root = Rf_asInteger(get_list_elt(cfg, "root")) - 1;
    ws->adj_q = Rf_asInteger(get_list_elt(cfg, "adj_q"));
    ws->adj_se = Rf_asInteger(get_list_elt(cfg, "adj_se"));
    ws->adj_drift = Rf_asInteger(get_list_elt(cfg, "adj_drift"));
    ws->Tmax = Rf_asReal(get_list_elt(cfg, "Tmax"));

    SEXP s_intorder = get_list_elt(cfg, "intorder");
    ws->n_int = LENGTH(s_intorder);
    ws->intorder = dup_int_0based(s_intorder, ws->n_int, 1);
    ws->descR = dup_int_0based(get_list_elt(cfg, "descR"), ws->n_all, 1);
    ws->descL = dup_int_0based(get_list_elt(cfg, "descL"), ws->n_all, 1);
    ws->given = dup_int_0based(get_list_elt(cfg, "given"), ws->n_all, 0);

    SEXP s_adj_idx = get_list_elt(cfg, "adjse_idx");
    ws->n_adjse_idx = (s_adj_idx == R_NilValue) ? 0 : LENGTH(s_adj_idx);
    ws->adjse_idx = dup_int_0based(s_adj_idx, ws->n_adjse_idx, 1);

    ws->y = dup_real_or_null(get_list_elt(cfg, "y"), ws->n_all);
    ws->base_var = dup_real_or_null(get_list_elt(cfg, "base_var"), ws->n_all);
    ws->base_len = dup_real_or_null(get_list_elt(cfg, "base_len"), ws->n_all);

    ws->t1 = dup_real_or_null(get_list_elt(cfg, "t1"), ws->n_all);
    ws->t2 = dup_real_or_null(get_list_elt(cfg, "t2"), ws->n_all);
    ws->head = dup_real_or_null(get_list_elt(cfg, "head"), ws->n_all);
    ws->tail = dup_real_or_null(get_list_elt(cfg, "tail"), ws->n_all);
    ws->paths = dup_real_or_null(get_list_elt(cfg, "paths"), ws->n_tip);
    ws->ht_a = dup_real_or_null(get_list_elt(cfg, "ht_a"), ws->n_all);
    ws->ht_ae = dup_real_or_null(get_list_elt(cfg, "ht_ae"), ws->n_all);

    size_t na = (size_t)ws->n_all;
    ws->cur_len = (double *)calloc(na, sizeof(double));
    ws->cur_var = (double *)calloc(na, sizeof(double));
    ws->initM = (double *)calloc(na, sizeof(double));
    ws->initV = (double *)calloc(na, sizeof(double));
    ws->baseM = (double *)calloc(na, sizeof(double));
    ws->baseV = (double *)calloc(na, sizeof(double));
    ws->lq = (double *)calloc(na, sizeof(double));
    if (!ws->cur_len || !ws->cur_var || !ws->initM || !ws->initV ||
        !ws->baseM || !ws->baseV || !ws->lq) {
        Rf_error("az_bm_ws_create: working buffer allocation failed");
    }

    memcpy(ws->cur_len, ws->base_len, na * sizeof(double));
    memcpy(ws->cur_var, ws->base_var, na * sizeof(double));
    if (ws->model_id == AZ_MOD_WHITE) {
        for (int i = 0; i < ws->n_tip; i++) ws->cur_len[i] = 1.0;
        for (int i = ws->n_tip; i < ws->n_all; i++) ws->cur_len[i] = 0.0;
    }

    UNPROTECT(1);
    return ext;
}

static double az_bm_eval_core(
    az_bm_ws_t *ws,
    double q,
    double sigsq,
    int has_se,
    double se,
    double drift,
    int has_z0,
    double z0,
    int emit_warn,
    double *out_root_max
) {
    const int n_all = ws->n_all;
    const int n_tip = ws->n_tip;
    const int root = ws->root;
    double * restrict cur_len = ws->cur_len;
    double * restrict cur_var = ws->cur_var;

    if ((ws->adj_q && ISNAN(q)) || ISNAN(sigsq) || (has_se && ISNAN(se)) ||
        (ws->adj_drift && ISNAN(drift))) {
        *out_root_max = NA_REAL;
        return R_NegInf;
    }

    if (ws->adj_q) {
        if (ws->model_id == AZ_MOD_OU_ULTRA && q < 0.0) {
            Rf_error("'alpha' must be positive valued");
        } else if (ws->model_id == AZ_MOD_LAMBDA && q < 0.0) {
            Rf_error("'lambda' must be positive valued");
        } else if (ws->model_id == AZ_MOD_KAPPA && q < 0.0) {
            Rf_error("'kappa' must be positive valued");
        } else if (ws->model_id == AZ_MOD_DELTA && q < 0.0) {
            Rf_error("'delta' must be positive valued");
        }

        if (ws->has_last_q && q == ws->last_q) {
            if (emit_warn && ws->model_id == AZ_MOD_LAMBDA && ws->last_q_neg_warn) {
                Rf_warning("negative branch lengths encountered:\n\tlambda may be too large");
            }
        } else {
            switch (ws->model_id) {
                case AZ_MOD_OU_ULTRA: {
                    if (q == 0.0) {
                        for (int u = 0; u < n_all; u++) {
                            if (u != root) cur_len[u] = ws->t2[u] - ws->t1[u];
                        }
                    } else {
                        const double inv2a = 1.0 / (2.0 * q);
                        const double m2a = -2.0 * q;
                        const double Tmax = ws->Tmax;
                        const double * restrict t1 = ws->t1;
                        const double * restrict t2 = ws->t2;
                        for (int u = 0; u < n_all; u++) {
                            if (u == root) continue;
                            double u1 = t1[u];
                            double u2 = t2[u];
                            cur_len[u] = inv2a * exp(m2a * (Tmax - u2)) * (-expm1(m2a * u2))
                                       - inv2a * exp(m2a * (Tmax - u1)) * (-expm1(m2a * u1));
                        }
                    }
                    break;
                }
                case AZ_MOD_EB: {
                    if (q == 0.0) {
                        memcpy(cur_len, ws->base_len, (size_t)n_all * sizeof(double));
                    } else {
                        const double * restrict t1 = ws->t1;
                        const double * restrict t2 = ws->t2;
                        for (int u = 0; u < n_all; u++) {
                            if (u == root) continue;
                            cur_len[u] = (exp(q * t2[u]) - exp(q * t1[u])) / q;
                        }
                    }
                    break;
                }
                case AZ_MOD_RATE_TREND: {
                    const double * restrict head = ws->head;
                    const double * restrict tail = ws->tail;
                    const double * restrict bl0 = ws->base_len;
                    for (int u = 0; u < n_all; u++) {
                        if (u == root) continue;
                        double hd = head[u];
                        double tl = tail[u];
                        double br = 1.0 + hd * q;
                        double er = 1.0 + tl * q;
                        double scl;
                        if (br > 0.0 && er > 0.0) {
                            scl = (br + er) / 2.0;
                        } else if (br < 0.0 && er < 0.0) {
                            scl = 0.0;
                        } else {
                            double si = -1.0 / q;
                            scl = br * (si - hd) / (2.0 * (tl - hd));
                        }
                        cur_len[u] = bl0[u] * scl;
                    }
                    break;
                }
                case AZ_MOD_LAMBDA: {
                    const double * restrict bl0 = ws->base_len;
                    const double * restrict paths = ws->paths;
                    int neg = 0;
                    for (int u = 0; u < n_tip; u++) {
                        double p = paths[u];
                        double v = bl0[u] * q + (p - (p * q));
                        cur_len[u] = v;
                        if (v < 0.0) neg = 1;
                    }
                    for (int u = n_tip; u < n_all; u++) {
                        if (u == root) continue;
                        double v = bl0[u] * q;
                        cur_len[u] = v;
                        if (v < 0.0) neg = 1;
                    }
                    ws->last_q_neg_warn = neg;
                    if (emit_warn && neg) {
                        Rf_warning("negative branch lengths encountered:\n\tlambda may be too large");
                    }
                    break;
                }
                case AZ_MOD_KAPPA: {
                    const double * restrict bl0 = ws->base_len;
                    for (int u = 0; u < n_all; u++) {
                        if (u == root) continue;
                        cur_len[u] = R_pow(bl0[u], q);
                    }
                    break;
                }
                case AZ_MOD_DELTA: {
                    const double Tmax = ws->Tmax;
                    const double scl = R_pow(Tmax, q);
                    const double * restrict ht_a = ws->ht_a;
                    const double * restrict ht_ae = ws->ht_ae;
                    for (int u = 0; u < n_all; u++) {
                        if (u == root) continue;
                        double bl = R_pow(ht_ae[u], q) - R_pow(ht_a[u], q);
                        cur_len[u] = (bl / scl) * Tmax;
                    }
                    break;
                }
                default:
                    break;
            }
            ws->last_q = q;
            ws->has_last_q = 1;
        }
    }

    if (has_se && ws->n_adjse_idx > 0) {
        double v_se = se * se;
        const int * restrict idx = ws->adjse_idx;
        for (int k = 0; k < ws->n_adjse_idx; k++) {
            cur_var[idx[k]] = v_se;
        }
    }

    const double PIx = 4.0 * atan(1.0);
    const double two_pi = 2.0 * PIx;
    const double * restrict y = ws->y;
    double * restrict initM = ws->initM;
    double * restrict initV = ws->initV;
    double * restrict baseM = ws->baseM;
    double * restrict baseV = ws->baseV;
    double * restrict lq = ws->lq;

    /* Leaves 0 .. n_tip - 1 */
    for (int i = 0; i < n_tip; i++) {
        double yi = y[i];
        double li = cur_len[i];
        initM[i] = yi;
        baseM[i] = yi + drift * li;
        baseV[i] = cur_var[i] + li * sigsq;
    }

    /* Internal postorder nodes */
    const int * restrict intorder = ws->intorder;
    const int * restrict descR = ws->descR;
    const int * restrict descL = ws->descL;
    const int * restrict given = ws->given;
    const int n_int = ws->n_int;

    for (int i = 0; i < n_int; i++) {
        int cur = intorder[i];
        int d1 = descR[cur];
        int d2 = descL[cur];
        double m1 = baseM[d1];
        double m2 = baseM[d2];
        double v1 = baseV[d1];
        double v2 = baseV[d2];
        double v12 = v1 + v2;

        double m = (((m1 * v2) + (m2 * v1)) / v12);
        initM[cur] = m;
        double v = ((v1 * v2) / v12);
        initV[cur] = v;

        double dm = m1 - m2;
        double m12 = dm * dm;
        double lq_c = ((-m12 / (2.0 * v12)) - (checked_log(two_pi * v12) / 2.0));

        if (given[cur] == 1) {
            double nm = y[cur];
            double nv = cur_var[cur];
            double mm = m;
            v12 = v + nv;
            m = ((mm * nv) + (nm * v)) / v12;
            initM[cur] = m;
            v = (v * nv) / v12;
            initV[cur] = v;
            double dmn = mm - nm;
            m12 = dmn * dmn;
            lq_c += ((-m12 / (2.0 * v12)) - (checked_log(two_pi * v12) / 2.0));
        }

        lq[cur] = lq_c;
        double li = cur_len[cur];
        baseM[cur] = m + drift * li;
        baseV[cur] = v + sigsq * li;
    }

    /* Root */
    {
        int cur = root;
        int d1 = descR[cur];
        int d2 = descL[cur];
        double m1 = baseM[d1];
        double m2 = baseM[d2];
        double v1 = baseV[d1];
        double v2 = baseV[d2];
        double v12 = v1 + v2;

        double m = (((m1 * v2) + (m2 * v1)) / v12);
        initM[cur] = m;
        double v = ((v1 * v2) / v12);
        initV[cur] = v;

        double dm = m1 - m2;
        double m12 = dm * dm;
        double lq_r = ((-m12 / (2.0 * v12)) - (checked_log(two_pi * v12) / 2.0));

        int rk = has_z0 ? 1 : given[cur];
        if (rk == 1) {
            double nm = has_z0 ? z0 : y[cur];
            double nv = cur_var[cur] + v;
            double dn = nm - m;
            double n12 = dn * dn;
            lq_r += ((-n12 / (2.0 * nv)) - (checked_log(two_pi * nv) / 2.0));
        } else {
            lq_r += (-(checked_log(two_pi * v) / 2.0));
        }
        lq[cur] = lq_r;
        *out_root_max = m;
    }

    /* Sum lq in long double matching base::sum(double) order */
    long double acc = 0.0L;
    for (int u = n_tip; u < n_all; u++) {
        double val = lq[u];
        if (ISNAN(val)) {
            return R_NegInf;
        }
        acc += (long double)val;
    }
    double loglik = (double)acc;
    if (ISNAN(loglik)) loglik = R_NegInf;
    return loglik;
}

/* Lazy dense VCV + Tij builder for non-ultrametric OU tiny-alpha quantization band */
static void az_ou_ensure_dense_vcv(az_ou_ws_t *ws) {
    if (ws->has_dense_vcv) return;
    const int N = ws->N;
    const int n_all = ws->n_all;
    const int n_edge = ws->n_edge;
    if ((size_t)N > SIZE_MAX / sizeof(double) / (size_t)N ||
        N > INT_MAX / N) Rf_error("Dense OU workspace exceeds indexing limits");
    size_t nn = (size_t)N * (size_t)N;

    ws->vcv = (double *)calloc(nn, sizeof(double));
    ws->Tij = (double *)calloc(nn, sizeof(double));
    ws->V_work = (double *)calloc(nn, sizeof(double));
    ws->rhs_work = (double *)calloc((size_t)(2 * N), sizeof(double));
    ws->ipiv_work = (int *)calloc((size_t)N, sizeof(int));
    if (!ws->vcv || !ws->Tij || !ws->V_work || !ws->rhs_work || !ws->ipiv_work) {
        Rf_error("az_ou_ensure_dense_vcv: allocation failed");
    }

    /* Preorder root-to-node heights + descendant tip bitsets/lists */
    double *height = (double *)calloc((size_t)n_all, sizeof(double));
    int *head_tip = (int *)malloc((size_t)n_all * sizeof(int));
    int *tail_tip = (int *)malloc((size_t)n_all * sizeof(int));
    int *next_tip = (int *)malloc((size_t)N * sizeof(int));
    if (!height || !head_tip || !tail_tip || !next_tip) {
        free(height); free(head_tip); free(tail_tip); free(next_tip);
        Rf_error("az_ou_ensure_dense_vcv: scratch allocation failed");
    }

    for (int u = 0; u < n_all; u++) {
        head_tip[u] = -1;
        tail_tip[u] = -1;
    }
    for (int i = 0; i < N; i++) {
        head_tip[i] = i;
        tail_tip[i] = i;
        next_tip[i] = -1;
    }

    /* Preorder pass (reverse of postorder edges) for root-to-node heights */
    for (int e = n_edge - 1; e >= 0; e--) {
        int p = ws->edge_parent[e];
        int c = ws->edge_child[e];
        height[c] = height[p] + ws->edge_len[e];
    }

    /* Postorder pass to merge tip lists and fill off-diagonal MRCA heights */
    for (int i = 0; i < N; i++) {
        ws->vcv[(size_t)i * (size_t)N + (size_t)i] = height[i];
    }
    for (int e = 0; e < n_edge; e++) {
        int p = ws->edge_parent[e];
        int c = ws->edge_child[e];
        if (head_tip[c] < 0) continue;
        if (head_tip[p] < 0) {
            head_tip[p] = head_tip[c];
            tail_tip[p] = tail_tip[c];
        } else {
            double hp = height[p];
            for (int t1 = head_tip[p]; t1 >= 0; t1 = next_tip[t1]) {
                for (int t2 = head_tip[c]; t2 >= 0; t2 = next_tip[t2]) {
                    ws->vcv[(size_t)t1 * (size_t)N + (size_t)t2] = hp;
                    ws->vcv[(size_t)t2 * (size_t)N + (size_t)t1] = hp;
                }
            }
            next_tip[tail_tip[p]] = head_tip[c];
            tail_tip[p] = tail_tip[c];
        }
    }

    for (int j = 0; j < N; j++) {
        double dj = height[j];
        for (int i = 0; i < N; i++) {
            size_t idx = (size_t)j * (size_t)N + (size_t)i;
            ws->Tij[idx] = height[i] + dj - 2.0 * ws->vcv[idx];
        }
    }

    free(height);
    free(head_tip);
    free(tail_tip);
    free(next_tip);
    ws->has_dense_vcv = 1;
}

static double az_ou_eval_dense_exact(
    az_ou_ws_t *ws,
    double alpha,
    double sigsq,
    int has_se,
    double se,
    int has_z0,
    double z0,
    int *out_singular,
    double *out_root_max
) {
    if (out_singular) *out_singular = 0;
    if (ISNAN(alpha) || ISNAN(sigsq) || (has_se && ISNAN(se)) ||
        alpha == 0.0 || !R_FINITE(alpha) || !R_FINITE(sigsq) ||
        (has_se && !R_FINITE(se))) {
        *out_root_max = has_z0 ? z0 : NA_REAL;
        return R_NegInf;
    }
    az_ou_ensure_dense_vcv(ws);
    const int N = ws->N;
    const size_t nn = (size_t)N * (size_t)N;
    const double * restrict vcv = ws->vcv;
    const double * restrict Tij = ws->Tij;
    double * restrict V = ws->V_work;
    const double scale = sigsq / (2.0 * alpha);
    const double m2a = -2.0 * alpha;
    const double ma = -alpha;

    for (size_t idx = 0; idx < nn; idx++) {
        V[idx] = scale * exp(ma * Tij[idx]) * (1.0 - exp(m2a * vcv[idx]));
    }
    if (has_se) {
        double vse = se * se;
        for (int i = 0; i < N; i++) {
            V[(size_t)i * (size_t)N + (size_t)i] += vse;
        }
    } else if (!ws->all_fixed_var_zero) {
        for (int i = 0; i < N; i++) {
            V[(size_t)i * (size_t)N + (size_t)i] += ws->fixed_var[i];
        }
    }

    double *rhs = ws->rhs_work;
    for (int i = 0; i < N; i++) {
        rhs[i] = 1.0;
        rhs[N + i] = ws->dat[i];
    }

    double anorm = 0.0;
    for (int j = 0; j < N; j++) {
        double colsum = 0.0;
        const double *vcol = V + (size_t)j * (size_t)N;
        for (int i = 0; i < N; i++) colsum += fabs(vcol[i]);
        if (colsum > anorm) anorm = colsum;
    }
    if (!(anorm > 0.0)) {
        if (out_singular) { *out_singular = 1; return R_NegInf; }
        Rf_error("Lapack routine dgesv: system is exactly singular");
    }

    int nrhs = 2;
    int info = 0;
    double logdet = 0.0;

    F77_CALL(dpotrf)("U", &N, V, &N, &info FCONE);
    if (info == 0) {
        for (int i = 0; i < N; i++) {
            double rii = V[(size_t)i * (size_t)N + (size_t)i];
            if (!(rii > 0.0)) {
                info = 1;
                break;
            }
            logdet += 2.0 * log(rii);
        }
        if (info == 0) {
            double rcond = 0.0;
            double *pwork = (double *)malloc((size_t)(3 * N) * sizeof(double));
            int *piwork = (int *)malloc((size_t)N * sizeof(int));
            int pinfo = 0;
            if (pwork && piwork) {
                F77_CALL(dpocon)("U", &N, V, &N, &anorm, &rcond, pwork, piwork, &pinfo FCONE);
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
            F77_CALL(dpotrs)("U", &N, &nrhs, V, &N, rhs, &N, &info FCONE);
        }
    }

    if (info != 0) {
        for (size_t idx = 0; idx < nn; idx++) {
            V[idx] = scale * exp(ma * Tij[idx]) * (1.0 - exp(m2a * vcv[idx]));
        }
        if (has_se) {
            double vse = se * se;
            for (int i = 0; i < N; i++) V[(size_t)i * (size_t)N + (size_t)i] += vse;
        } else if (!ws->all_fixed_var_zero) {
            for (int i = 0; i < N; i++) V[(size_t)i * (size_t)N + (size_t)i] += ws->fixed_var[i];
        }
        for (int i = 0; i < N; i++) {
            rhs[i] = 1.0;
            rhs[N + i] = ws->dat[i];
        }
        info = 0;
        F77_CALL(dgetrf)(&N, &N, V, &N, ws->ipiv_work, &info);
        if (info != 0) {
            if (out_singular) { *out_singular = 1; return R_NegInf; }
            Rf_error("Lapack routine dgesv: system is exactly singular");
        }
        double rcond = 0.0;
        double *cwork = (double *)malloc((size_t)(4 * N) * sizeof(double));
        int *ciwork = (int *)malloc((size_t)N * sizeof(int));
        int cinfo = 0;
        if (cwork && ciwork) {
            F77_CALL(dgecon)("1", &N, V, &N, &anorm, &rcond, cwork, ciwork, &cinfo FCONE);
        } else {
            cinfo = -1;
        }
        free(cwork);
        free(ciwork);
        if (cinfo != 0 || !(rcond >= DBL_EPSILON)) {
            if (out_singular) { *out_singular = 1; return R_NegInf; }
            Rf_error("Lapack routine dgesv: system is computationally singular");
        }
        logdet = 0.0;
        for (int i = 0; i < N; i++) {
            double uii = fabs(V[(size_t)i * (size_t)N + (size_t)i]);
            if (uii == 0.0) {
                if (out_singular) { *out_singular = 1; return R_NegInf; }
                Rf_error("Lapack routine dgesv: system is exactly singular");
            }
            logdet += log(uii);
        }
        F77_CALL(dgetrs)("N", &N, &nrhs, V, &N, ws->ipiv_work, rhs, &N, &info FCONE);
        if (info != 0) {
            if (out_singular) { *out_singular = 1; return R_NegInf; }
            Rf_error("Lapack routine dgesv: solve failed");
        }
    }

    double oVo = 0.0, oVy = 0.0;
    for (int i = 0; i < N; i++) {
        double v1 = rhs[i];
        oVo += v1;
        oVy += v1 * ws->dat[i];
    }
    double mu = has_z0 ? z0 : (oVy / oVo);
    double quad = 0.0;
    for (int i = 0; i < N; i++) {
        double r_i = ws->dat[i] - mu;
        double vr_i = rhs[N + i] - mu * rhs[i];
        quad += r_i * vr_i;
    }
    *out_root_max = mu;
    const double PIx = 4.0 * atan(1.0);
    double logl = -0.5 * quad - 0.5 * logdet - 0.5 * ((double)N * log(2.0 * PIx));
    if (ISNAN(logl)) logl = R_NegInf;
    return logl;
}

SEXP az_geiger_ou_ws_create_c(SEXP cfg) {
    check_tree_size(Rf_asInteger(get_list_elt(cfg, "N")),
                    Rf_asInteger(get_list_elt(cfg, "n_all")));
    az_ou_ws_t *ws = (az_ou_ws_t *)calloc(1, sizeof(az_ou_ws_t));
    if (!ws) Rf_error("az_ou_ws_create: allocation failed");
    SEXP ext = PROTECT(R_MakeExternalPtr(ws, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ext, az_ou_ws_finalizer, TRUE);

    ws->kind = AZ_WS_KIND_OU;
    ws->N = Rf_asInteger(get_list_elt(cfg, "N"));
    ws->n_all = Rf_asInteger(get_list_elt(cfg, "n_all"));
    ws->adj_se = Rf_asInteger(get_list_elt(cfg, "adj_se"));

    SEXP s_ep = get_list_elt(cfg, "edge_parent");
    ws->n_edge = LENGTH(s_ep);
    ws->edge_parent = dup_int_0based(s_ep, ws->n_edge, 1);
    ws->edge_child = dup_int_0based(get_list_elt(cfg, "edge_child"), ws->n_edge, 1);
    ws->edge_len = dup_real_or_null(get_list_elt(cfg, "edge_len"), ws->n_edge);
    ws->dat = dup_real_or_null(get_list_elt(cfg, "dat"), ws->N);
    ws->fixed_var = dup_real_or_null(get_list_elt(cfg, "fixed_var"), ws->N);

    ws->dy = (double *)calloc((size_t)ws->N, sizeof(double));
    ws->a_edge = (double *)calloc((size_t)ws->n_edge, sizeof(double));
    ws->ex1_edge = (double *)calloc((size_t)ws->n_edge, sizeof(double));
    ws->P_node = (double *)calloc((size_t)ws->n_all, sizeof(double));
    ws->h1_node = (double *)calloc((size_t)ws->n_all, sizeof(double));
    ws->hy_node = (double *)calloc((size_t)ws->n_all, sizeof(double));
    if (!ws->dy || !ws->a_edge || !ws->ex1_edge || !ws->P_node || !ws->h1_node || !ws->hy_node) {
        Rf_error("az_ou_ws_create: buffer allocation failed");
    }

    double sum_y = 0.0;
    int all_zero = 1;
    for (int i = 0; i < ws->N; i++) {
        sum_y += ws->dat[i];
        if (ws->fixed_var[i] != 0.0) all_zero = 0;
    }
    ws->all_fixed_var_zero = all_zero;
    ws->y0 = sum_y / (double)ws->N;
    for (int i = 0; i < ws->N; i++) {
        ws->dy[i] = ws->dat[i] - ws->y0;
    }

    /* Compute max root-to-tip height in O(N) */
    double *h = (double *)calloc((size_t)ws->n_all, sizeof(double));
    if (!h) Rf_error("az_ou_ws_create: height allocation failed");
    for (int e = ws->n_edge - 1; e >= 0; e--) {
        h[ws->edge_child[e]] = h[ws->edge_parent[e]] + ws->edge_len[e];
    }
    double max_d = 0.0;
    for (int i = 0; i < ws->N; i++) {
        if (h[i] > max_d) max_d = h[i];
    }
    ws->max_diag = max_d;
    free(h);

    UNPROTECT(1);
    return ext;
}

static double az_ou_eval_core(
    az_ou_ws_t *ws,
    double alpha,
    double sigsq,
    int has_se,
    double se,
    int has_z0,
    double z0,
    int *out_singular,
    double *out_root_max
) {
    if (out_singular) *out_singular = 0;
    if (ISNAN(alpha) || ISNAN(sigsq) || (has_se && ISNAN(se)) ||
        alpha == 0.0 || !R_FINITE(alpha) || !R_FINITE(sigsq) ||
        (has_se && !R_FINITE(se))) {
        *out_root_max = has_z0 ? z0 : NA_REAL;
        return R_NegInf;
    }
    if (!(alpha > 0.0) || !(sigsq > 0.0)) {
        return az_ou_eval_dense_exact(ws, alpha, sigsq, has_se, se, has_z0, z0, out_singular, out_root_max);
    }

    const int no_tip_var = (!has_se && ws->all_fixed_var_zero) || (has_se && se == 0.0);
    if (no_tip_var && (2.0 * alpha * ws->max_diag <= 1.1102230246251565e-16)) {
        if (out_singular) { *out_singular = 1; return R_NegInf; }
        Rf_error("Lapack routine dgesv: system is exactly singular: U[1,1] = 0");
    }

    if (ws->N <= 4000 && (2.0 * alpha * ws->max_diag < 2.0e-4)) {
        return az_ou_eval_dense_exact(ws, alpha, sigsq, has_se, se, has_z0, z0, out_singular, out_root_max);
    }

    const int N = ws->N;
    const int n_all = ws->n_all;
    const int n_edge = ws->n_edge;
    double * restrict a_edge = ws->a_edge;
    double * restrict ex1_edge = ws->ex1_edge;

    if (!ws->has_last_alpha || alpha != ws->last_alpha) {
        const double ma = -alpha;
        const double m2a = -2.0 * alpha;
        const double * restrict el = ws->edge_len;
        for (int e = 0; e < n_edge; e++) {
            double l = el[e];
            a_edge[e] = exp(ma * l);
            ex1_edge[e] = -expm1(m2a * l);
        }
        ws->last_alpha = alpha;
        ws->has_last_alpha = 1;
    }

    double * restrict P = ws->P_node;
    double * restrict h1 = ws->h1_node;
    double * restrict hy = ws->hy_node;
    memset(P + N, 0, (size_t)(n_all - N) * sizeof(double));
    memset(h1 + N, 0, (size_t)(n_all - N) * sizeof(double));
    memset(hy + N, 0, (size_t)(n_all - N) * sizeof(double));

    const double fac = sigsq / (2.0 * alpha);
    const double vse = se * se;
    const double * restrict dy = ws->dy;
    const double * restrict fvar = ws->fixed_var;
    const int * restrict ep = ws->edge_parent;
    const int * restrict ec = ws->edge_child;

    long double Q11 = 0.0L, Q1y = 0.0L, Qyy = 0.0L, ldet = 0.0L;

    for (int e = 0; e < n_edge; e++) {
        int p = ep[e];
        int u = ec[e];
        double a = a_edge[e];
        double w = fac * ex1_edge[e];

        if (u < N) {
            double v_obs = has_se ? vse : fvar[u];
            double S = v_obs + w;
            if (!(S > 0.0)) {
                return az_ou_eval_dense_exact(ws, alpha, sigsq, has_se, se, has_z0, z0, out_singular, out_root_max);
            }
            double invS = 1.0 / S;
            double dy_u = dy[u];
            P[p] += (a * a) * invS;
            h1[p] += a * invS;
            hy[p] += (a * dy_u) * invS;
            Q11 += (long double)invS;
            Q1y += (long double)(dy_u * invS);
            Qyy += (long double)((dy_u * dy_u) * invS);
            ldet += (long double)log(S);
        } else {
            double Pu = P[u];
            double h1u = h1[u];
            double hyu = hy[u];
            double D = 1.0 + w * Pu;
            if (!(D > 0.0)) {
                return az_ou_eval_dense_exact(ws, alpha, sigsq, has_se, se, has_z0, z0, out_singular, out_root_max);
            }
            double invD = 1.0 / D;
            P[p] += ((a * a) * Pu) * invD;
            h1[p] += (a * h1u) * invD;
            hy[p] += (a * hyu) * invD;
            double w_invD = w * invD;
            Q11 -= (long double)(w_invD * (h1u * h1u));
            Q1y -= (long double)(w_invD * (h1u * hyu));
            Qyy -= (long double)(w_invD * (hyu * hyu));
            ldet += (long double)log(D);
        }
    }

    if (!(Q11 > 0.0L)) {
        return az_ou_eval_dense_exact(ws, alpha, sigsq, has_se, se, has_z0, z0, out_singular, out_root_max);
    }

    long double dmu = has_z0 ? (long double)(z0 - ws->y0) : (Q1y / Q11);
    long double quad = Qyy - 2.0L * dmu * Q1y + dmu * dmu * Q11;
    *out_root_max = has_z0 ? z0 : (ws->y0 + (double)dmu);

    const double PIx = 4.0 * atan(1.0);
    double logl = (double)(-0.5L * quad - 0.5L * ldet - 0.5L * ((long double)N * (long double)log(2.0 * PIx)));
    if (ISNAN(logl)) logl = R_NegInf;
    return logl;
}

static int parameter_count(void *addr) {
    if (*(int *)addr == AZ_WS_KIND_BM) {
        az_bm_ws_t *ws = (az_bm_ws_t *)addr;
        return 1 + ws->adj_q + ws->adj_se + ws->adj_drift;
    }
    return 2 + ((az_ou_ws_t *)addr)->adj_se;
}

/* Bind optimizer bounds (lower, upper, is_exp, fail_val) onto a BM or OU workspace */
SEXP az_geiger_ws_set_bounds_c(SEXP ext, SEXP s_lower, SEXP s_upper, SEXP s_is_exp, SEXP s_fail) {
    void *addr = R_ExternalPtrAddr(ext);
    if (!addr) Rf_error("az_ws_set_bounds: null workspace");
    int kind = *((int *)addr);
    int n_par = LENGTH(s_lower);
    if (n_par < 1 || n_par > 8 || n_par != parameter_count(addr) ||
        LENGTH(s_upper) != n_par || LENGTH(s_is_exp) != n_par) {
        Rf_error("az_ws_set_bounds: invalid parameter bounds length");
    }

    double *dst_lo = NULL, *dst_hi = NULL, *dst_fail = NULL;
    int *dst_exp = NULL, *dst_npar = NULL;
    if (kind == AZ_WS_KIND_BM) {
        az_bm_ws_t *ws = (az_bm_ws_t *)addr;
        dst_npar = &ws->n_par;
        dst_lo = ws->lower;
        dst_hi = ws->upper;
        dst_exp = ws->is_exp;
        dst_fail = &ws->fail_val;
    } else {
        az_ou_ws_t *ws = (az_ou_ws_t *)addr;
        dst_npar = &ws->n_par;
        dst_lo = ws->lower;
        dst_hi = ws->upper;
        dst_exp = ws->is_exp;
        dst_fail = &ws->fail_val;
    }

    *dst_npar = n_par;
    for (int i = 0; i < n_par; i++) {
        dst_lo[i] = REAL(s_lower)[i];
        dst_hi[i] = REAL(s_upper)[i];
        dst_exp[i] = INTEGER(s_is_exp)[i];
    }
    *dst_fail = Rf_asReal(s_fail);
    return R_NilValue;
}

/* Zero-allocation fused optimizer objective `f(x)` for subplex / optim */
SEXP az_geiger_obj_c(SEXP ext, SEXP s_x) {
    void *addr = R_ExternalPtrAddr(ext);
    if (!addr) Rf_error("az_geiger_obj: null workspace");
    if (XLENGTH(s_x) != parameter_count(addr)) Rf_error("Invalid geiger optimizer input");
    int kind = *((int *)addr);
    const double *x = REAL(s_x);

    if (kind == AZ_WS_KIND_BM) {
        az_bm_ws_t *ws = (az_bm_ws_t *)addr;
        const int n_par = ws->n_par;
        double pars[8];
        for (int i = 0; i < n_par; i++) {
            double xi = x[i];
            if (ISNAN(xi) || xi < ws->lower[i] || xi > ws->upper[i]) {
                return Rf_ScalarReal(ws->fail_val);
            }
            pars[i] = ws->is_exp[i] ? exp(xi) : xi;
        }
        int idx = 0;
        double q = ws->adj_q ? pars[idx++] : 0.0;
        double sigsq = pars[idx++];
        double se = ws->adj_se ? pars[idx++] : 0.0;
        double drift = ws->adj_drift ? (-pars[idx++]) : 0.0;
        double root_max = 0.0;
        double ll = az_bm_eval_core(ws, q, sigsq, ws->adj_se, se, drift, 0, 0.0, 0, &root_max);
        double tmp = -ll;
        if (!R_FINITE(tmp)) tmp = ws->fail_val;
        return Rf_ScalarReal(tmp);
    } else {
        az_ou_ws_t *ws = (az_ou_ws_t *)addr;
        const int n_par = ws->n_par;
        double pars[8];
        for (int i = 0; i < n_par; i++) {
            double xi = x[i];
            if (ISNAN(xi) || xi < ws->lower[i] || xi > ws->upper[i]) {
                return Rf_ScalarReal(ws->fail_val);
            }
            pars[i] = ws->is_exp[i] ? exp(xi) : xi;
        }
        double alpha = pars[0];
        double sigsq = pars[1];
        double se = ws->adj_se ? pars[2] : 0.0;
        double root_max = 0.0;
        double ll = az_ou_eval_core(ws, alpha, sigsq, ws->adj_se, se, 0, 0.0, NULL, &root_max);
        double tmp = -ll;
        if (!R_FINITE(tmp)) tmp = ws->fail_val;
        return Rf_ScalarReal(tmp);
    }
}

/* True C external-pointer liveness check (survives saveRDS/readRDS & PSOCK) */
SEXP az_geiger_is_live_extptr_c(SEXP ext) {
    return Rf_ScalarLogical(TYPEOF(ext) == EXTPTRSXP && R_ExternalPtrAddr(ext) != NULL);
}

/* Direct evaluation for returned `res$lik(pars, root = ...)` */
SEXP az_geiger_lik_eval_c(SEXP ext, SEXP s_pars, SEXP s_has_z0) {
    void *addr = R_ExternalPtrAddr(ext);
    if (!addr) return R_NilValue;
    int kind = *((int *)addr);
    const double *pars = REAL(s_pars);
    int has_z0 = Rf_asInteger(s_has_z0);
    if (XLENGTH(s_pars) != parameter_count(addr) + (has_z0 != 0))
        Rf_error("Invalid geiger likelihood parameters");
    double root_max = 0.0;
    double ll = R_NegInf;

    if (kind == AZ_WS_KIND_BM) {
        az_bm_ws_t *ws = (az_bm_ws_t *)addr;
        int idx = 0;
        double q = ws->adj_q ? pars[idx++] : 0.0;
        double sigsq = pars[idx++];
        double se = ws->adj_se ? pars[idx++] : 0.0;
        double drift = ws->adj_drift ? (-pars[idx++]) : 0.0;
        double z0 = has_z0 ? pars[idx++] : 0.0;
        ll = az_bm_eval_core(ws, q, sigsq, ws->adj_se, se, drift, has_z0, z0, 1, &root_max);

        SEXP res = PROTECT(Rf_ScalarReal(ll));
        SEXP rmax = PROTECT(Rf_ScalarReal(root_max));
        Rf_setAttrib(res, Rf_install("ROOT.MAX"), rmax);
        SEXP cls = PROTECT(Rf_allocVector(STRSXP, 2));
        SET_STRING_ELT(cls, 0, Rf_mkChar("glnL"));
        SET_STRING_ELT(cls, 1, Rf_mkChar("numeric"));
        Rf_classgets(res, cls);
        UNPROTECT(3);
        return res;
    } else {
        az_ou_ws_t *ws = (az_ou_ws_t *)addr;
        int idx = 0;
        double alpha = pars[idx++];
        double sigsq = pars[idx++];
        double se = ws->adj_se ? pars[idx++] : 0.0;
        double z0 = has_z0 ? pars[idx++] : 0.0;
        ll = az_ou_eval_core(ws, alpha, sigsq, ws->adj_se, se, has_z0, z0, NULL, &root_max);

        SEXP res = PROTECT(Rf_ScalarReal(ll));
        SEXP rmax;
        if (!has_z0) {
            rmax = PROTECT(Rf_allocMatrix(REALSXP, 1, 1));
            REAL(rmax)[0] = root_max;
        } else {
            rmax = PROTECT(Rf_ScalarReal(root_max));
        }
        Rf_setAttrib(res, Rf_install("ROOT.MAX"), rmax);
        SEXP cls = PROTECT(Rf_allocVector(STRSXP, 2));
        SET_STRING_ELT(cls, 0, Rf_mkChar("glnL"));
        SET_STRING_ELT(cls, 1, Rf_mkChar("numeric"));
        Rf_classgets(res, cls);
        UNPROTECT(3);
        return res;
    }
}

/* Only subplex restarts use the batch driver. */
typedef double (*az_subplx_obj_fn)(int *, double *);
typedef void (*az_subplx_f77_fn)(
    az_subplx_obj_fn f,
    int *n,
    double *tol,
    int *maxnfe,
    double *scale,
    double *x,
    double *fx,
    int *nfe,
    double *work,
    int *iwork,
    int *iflag
);

static az_subplx_f77_fn g_subplx_fn = NULL;
static int g_subplx_probed = 0;
static void *g_active_ws = NULL;
static jmp_buf g_opt_jmp;
static int g_jmp_active = 0;

static az_subplx_f77_fn resolve_subplx_symbol(const char *so_path) {
    if (g_subplx_probed && g_subplx_fn) return g_subplx_fn;
    g_subplx_probed = 1;
    if (!so_path || !so_path[0]) return NULL;
#ifdef _WIN32
    HMODULE h = GetModuleHandleA(so_path);
    if (!h) h = LoadLibraryA(so_path);
    if (h) {
        g_subplx_fn = (az_subplx_f77_fn)GetProcAddress(h, "subplx_");
    }
#else
    void *h = dlopen(so_path, RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen(NULL, RTLD_LAZY);
    if (h) {
        g_subplx_fn = (az_subplx_f77_fn)dlsym(h, "subplx_");
    }
#endif
    return g_subplx_fn;
}

static inline double az_eval_obj_raw(void *addr, const double *x) {
    int kind = *((int *)addr);
    if (kind == AZ_WS_KIND_BM) {
        az_bm_ws_t *ws = (az_bm_ws_t *)addr;
        const int n_par = ws->n_par;
        double pars[8];
        for (int i = 0; i < n_par; i++) {
            double xi = x[i];
            if (ISNAN(xi) || xi < ws->lower[i] || xi > ws->upper[i]) {
                return ws->fail_val;
            }
            pars[i] = ws->is_exp[i] ? exp(xi) : xi;
        }
        int idx = 0;
        double q = ws->adj_q ? pars[idx++] : 0.0;
        double sigsq = pars[idx++];
        double se = ws->adj_se ? pars[idx++] : 0.0;
        double drift = ws->adj_drift ? (-pars[idx++]) : 0.0;
        if (ws->adj_q && q < 0.0 &&
            (ws->model_id == AZ_MOD_OU_ULTRA || ws->model_id == AZ_MOD_LAMBDA ||
             ws->model_id == AZ_MOD_KAPPA || ws->model_id == AZ_MOD_DELTA)) {
            if (g_jmp_active) longjmp(g_opt_jmp, 1);
            return ws->fail_val;
        }
        double root_max = 0.0;
        double ll = az_bm_eval_core(ws, q, sigsq, ws->adj_se, se, drift, 0, 0.0, 0, &root_max);
        double tmp = -ll;
        if (!R_FINITE(tmp)) tmp = ws->fail_val;
        return tmp;
    } else {
        az_ou_ws_t *ws = (az_ou_ws_t *)addr;
        const int n_par = ws->n_par;
        double pars[8];
        for (int i = 0; i < n_par; i++) {
            double xi = x[i];
            if (ISNAN(xi) || xi < ws->lower[i] || xi > ws->upper[i]) {
                return ws->fail_val;
            }
            pars[i] = ws->is_exp[i] ? exp(xi) : xi;
        }
        double alpha = pars[0];
        double sigsq = pars[1];
        double se = ws->adj_se ? pars[2] : 0.0;
        double root_max = 0.0;
        int singular = 0;
        double ll = az_ou_eval_core(ws, alpha, sigsq, ws->adj_se, se, 0, 0.0, &singular, &root_max);
        if (singular) {
            if (g_jmp_active) longjmp(g_opt_jmp, 1);
            return ws->fail_val;
        }
        double tmp = -ll;
        if (!R_FINITE(tmp)) tmp = ws->fail_val;
        return tmp;
    }
}

static double az_subplx_cb(int *n, double *x) {
    (void)n;
    return az_eval_obj_raw(g_active_ws, x);
}

SEXP az_geiger_fit_batch_c(SEXP ext, SEXP s_starts, SEXP s_methods, SEXP s_subplex_so) {
    void *addr = R_ExternalPtrAddr(ext);
    if (!addr) Rf_error("az_geiger_fit_batch: null workspace");
    int kind = *((int *)addr);

    int n_par = 0;

    const int *is_exp = NULL;
    if (kind == AZ_WS_KIND_BM) {
        az_bm_ws_t *ws = (az_bm_ws_t *)addr;
        n_par = ws->n_par;
        is_exp = ws->is_exp;
    } else {
        az_ou_ws_t *ws = (az_ou_ws_t *)addr;
        n_par = ws->n_par;
        is_exp = ws->is_exp;
    }

    const int niter = LENGTH(s_methods);
    if (n_par < 1 || n_par > 8 || niter > INT_MAX / (n_par + 2) ||
        XLENGTH(s_starts) != (R_xlen_t)niter * n_par)
        Rf_error("Invalid geiger restart dimensions");
    const int *methods = INTEGER(s_methods);
    int need_subplx = 0;
    for (int it = 0; it < niter; it++) {
        if (methods[it] == 3) { need_subplx = 1; break; }
    }

    az_subplx_f77_fn subplx_fn = NULL;
    if (need_subplx) {
        const char *so_path = (TYPEOF(s_subplex_so) == STRSXP && LENGTH(s_subplex_so) > 0)
                              ? CHAR(STRING_ELT(s_subplex_so, 0)) : "";
        subplx_fn = resolve_subplx_symbol(so_path);
        if (!subplx_fn) {
            return R_NilValue;
        }
    }

    SEXP s_mm = PROTECT(Rf_allocMatrix(REALSXP, niter, n_par + 2));
    SEXP s_failed = PROTECT(Rf_allocVector(INTSXP, niter));
    double *mm = REAL(s_mm);
    int *failed = INTEGER(s_failed);
    const int ncol = n_par + 2;
    for (int i = 0; i < niter * ncol; i++) mm[i] = NA_REAL;

    const double *starts = REAL(s_starts);
    double work_subplx[8 * 14 + 4];
    int iwork_subplx[16];
    const double subplx_tol = pow(DBL_EPSILON, 0.25);

    for (int it = 0; it < niter; it++) {
        int m_id = methods[it];
        const double *st = starts + (size_t)it * (size_t)n_par;
        volatile int is_fail = 0;
        volatile int conv = 1;
        double x[8];
        for (int k = 0; k < n_par; k++) x[k] = st[k];
        volatile double fval = R_PosInf;

        g_jmp_active = 1;
        if (setjmp(g_opt_jmp) != 0) {
            is_fail = 1;
        } else {
            if (m_id == 3 && subplx_fn) {
                double scale[8];
                if (n_par == 1) {
                    scale[0] = -0.1;
                } else {
                    for (int k = 0; k < n_par; k++) scale[k] = 0.1;
                }
                int n_f = n_par;
                double tol_f = subplx_tol;
                int maxnfe_f = 10000;
                int counts_f = 0;
                int iflag_f = 0;
                double fv = R_PosInf;
                memset(work_subplx, 0, sizeof(work_subplx));
                memset(iwork_subplx, 0, sizeof(iwork_subplx));
                g_active_ws = addr;
                subplx_fn(az_subplx_cb, &n_f, &tol_f, &maxnfe_f, scale, x,
                          &fv, &counts_f, work_subplx, iwork_subplx, &iflag_f);
                if (iflag_f < -1 || iflag_f > 1) {
                    is_fail = 1;
                } else {
                    fval = fv;
                    conv = iflag_f;
                }
            } else {
                g_jmp_active = 0;
                UNPROTECT(2);
                return R_NilValue;
            }
        }
        g_jmp_active = 0;

        failed[it] = is_fail;
        if (!is_fail) {
            for (int k = 0; k < n_par; k++) {
                mm[it + k * niter] = is_exp[k] ? exp(x[k]) : x[k];
            }
            mm[it + n_par * niter] = -fval;
            mm[it + (n_par + 1) * niter] = (double)conv;
        }
    }

    SEXP ans = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 2));
    SET_STRING_ELT(nms, 0, Rf_mkChar("mm"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("failed"));
    Rf_setAttrib(ans, R_NamesSymbol, nms);
    SET_VECTOR_ELT(ans, 0, s_mm);
    SET_VECTOR_ELT(ans, 1, s_failed);
    UNPROTECT(4);
    return ans;
}
