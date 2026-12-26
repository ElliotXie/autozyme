/*
 * rpanda_core.c — Portable ANSI C99 (+ optional OpenMP) kernels for
 * RPANDA::likelihood_bd, RPANDA::fit_bd, and RPANDA::fit_env.
 *
 * Strictly replicates upstream RPANDA 2.5 (hmorlon/PANDA@ce35323) semantics:
 *   - O(N) branching-time extraction matching picante::node.age(phylo)$ages
 *   - Mode 1: cst.lamb & cst.mu closed-form exact evaluation
 *   - Mode 2: (cst.lamb & expo.mu) | (expo.lamb & cst.mu) | (expo.lamb & expo.mu)
 *             using R's own Rdqags (<R_ext/Applic.h>) on stack-allocated buffers
 *             (exact .Integrate(..., stop.on.error = FALSE) semantics)
 *   - Mode 3: dt > 0 piecewise-constant Riemann sum with O(1) memory per node
 *             (zero heap churn, exact per-tj index semantics, OpenMP over nodes)
 *   - Mode 4: dt == 0 general/env nested Rdqags integration
 *
 * Portable compilation: R default CFLAGS (+ -fopenmp when supported).
 */

#include <R.h>
#include <Rinternals.h>
#include <Rmath.h>
#include <R_ext/Applic.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#endif

/* Validate scalar arguments before indexing, including direct .Call use. */
static double scalar_real(SEXP x) {
    if (TYPEOF(x) != REALSXP || XLENGTH(x) != 1)
        Rf_error("expected one double");
    return REAL(x)[0];
}

static int scalar_integer(SEXP x) {
    if (TYPEOF(x) != INTSXP || XLENGTH(x) != 1)
        Rf_error("expected one integer");
    return INTEGER(x)[0];
}

/* Another DLL can prime the shared OpenMP pool before our first fit.
 * Record ownership at load time. Unknown owners also run serially. */
#if defined(_OPENMP) && !defined(_WIN32)
static pid_t load_pid;
#endif

void az_rpanda_init(void) {
#if defined(_OPENMP) && !defined(_WIN32)
    load_pid = getpid();
#endif
}

static int fit_threads(int requested) {
#if defined(_OPENMP) && !defined(_WIN32)
    if (load_pid != getpid()) return 1;
#endif
    return requested > 1 ? requested : 1;
}

/* Rate-function tags (verified via AST + environment binding inspection in R) */
enum {
    RATE_ZERO        = 0,  /* 0.0 */
    RATE_CST         = 1,  /* abs(p0) */
    RATE_LIN_T       = 2,  /* abs(p0 + p1 * t) */
    RATE_LIN_T_POS   = 3,  /* max(0, p0 + p1 * t) */
    RATE_EXP_T       = 4,  /* abs(p0 * exp(p1 * t)) */
    RATE_EXP_ENV     = 5,  /* abs(p0 * exp(p1 * env(t))) */
    RATE_LIN_ENV     = 6,  /* abs(p0 + p1 * env(t)) */
    RATE_LIN_ENV_POS = 7,  /* max(0, p0 + p1 * env(t)) */
    RATE_EXP_T_ENV   = 8,  /* abs(p0 * exp(p1 * t * env(t))) */
    RATE_LIN_T_ENV   = 9,  /* abs(p0 + p1 * t * env(t)) */
    RATE_EXP_ADDITIVE = 10
};

typedef struct {
    int type;
    double p0;
    double p1, p2;
} RateSpec;

static RateSpec read_rate(SEXP type, SEXP p) {
    int tag = Rf_asInteger(type);
    int required = tag == RATE_ZERO ? 0 : tag == RATE_CST ? 1 : tag == RATE_EXP_ADDITIVE ? 3 : 2;
    if (tag < RATE_ZERO || tag > RATE_EXP_ADDITIVE || XLENGTH(p) < required)
        Rf_error("invalid rate specification or missing rate parameters");
    RateSpec r = {tag, required ? REAL(p)[0] : NA_REAL,
                       required >= 2 ? REAL(p)[1] : NA_REAL,
                       required == 3 ? REAL(p)[2] : NA_REAL};
    return r;
}

typedef struct {
    const double *tab;
    size_t len;
    double a;
    double b;
    double n_intervals;
} EnvTab;

/* Match RPANDA's operation order even at integer index boundaries. */
static inline double env_position(const EnvTab *env, double t) {
    return ((t - env->a) * env->n_intervals) / (env->b - env->a);
}

static inline double eval_env(const EnvTab *env, double t) {
    if (!env->tab || env->len == 0) return NA_REAL;
    double pos = env_position(env, t);
    if (!R_FINITE(pos)) return NA_REAL;
    /* R: index <- 1 + as.integer((t - a) * n / (b - a)) -> 0-based trunc toward 0 */
    if (pos < 0.0 || pos >= env->len) return NA_REAL;
    size_t idx = (size_t)pos;
    if (idx >= env->len) return NA_REAL;
    return env->tab[idx];
}

static inline double eval_rate(const RateSpec *rs, const EnvTab *env, double t) {
    switch (rs->type) {
        case RATE_ZERO:
            return 0.0;
        case RATE_CST:
            return fabs(rs->p0);
        case RATE_LIN_T:
            return fabs(rs->p0 + rs->p1 * t);
        case RATE_LIN_T_POS: {
            double v = rs->p0 + rs->p1 * t;
            return (v < 0.0) ? 0.0 : v;
        }
        case RATE_EXP_T:
            return fabs(rs->p0 * exp(rs->p1 * t));
        case RATE_EXP_ADDITIVE:
            return fabs(rs->p0 * exp(rs->p1 * eval_env(env, t) + rs->p2 * t));
        case RATE_EXP_ENV: {
            double x = eval_env(env, t);
            return fabs(rs->p0 * exp(rs->p1 * x));
        }
        case RATE_LIN_ENV: {
            double x = eval_env(env, t);
            return fabs(rs->p0 + rs->p1 * x);
        }
        case RATE_LIN_ENV_POS: {
            double x = eval_env(env, t);
            double v = rs->p0 + rs->p1 * x;
            return (v < 0.0) ? 0.0 : v;
        }
        case RATE_EXP_T_ENV: {
            double x = eval_env(env, t);
            return fabs(rs->p0 * exp(rs->p1 * t * x));
        }
        case RATE_LIN_T_ENV: {
            double x = eval_env(env, t);
            return fabs(rs->p0 + rs->p1 * t * x);
        }
        default:
            return NA_REAL;
    }
}

/* ============================================================================
 * 1. O(N) Branching-time extraction matching likelihood_bd.R + picante::node.age
 * ============================================================================ */
SEXP az_rpanda_branching_times_c(SEXP edge_sexp, SEXP elen_sexp, SEXP nbtips_sexp, SEXP nnode_sexp) {
    int nbtips = scalar_integer(nbtips_sexp);
    int nnode  = scalar_integer(nnode_sexp);
    int nedge  = LENGTH(elen_sexp);
    const int *edge = INTEGER(edge_sexp);
    const double *elen = REAL(elen_sexp);

    if (nbtips < 2 || nnode != nbtips - 1 || nedge > INT_MAX / 2 ||
        XLENGTH(edge_sexp) != 2 * nedge || nedge != (int64_t)nbtips + nnode - 1 ||
        (uint64_t)nedge + 2 > SIZE_MAX / sizeof(double))
        Rf_error("invalid tree dimensions");
    int total_nodes = nbtips + nnode;
    int root = nbtips + 1;

    int *parent = (int *)calloc((size_t)(total_nodes + 1), sizeof(int));
    double *plen = (double *)calloc((size_t)(total_nodes + 1), sizeof(double));
    double *dist = (double *)malloc((size_t)(total_nodes + 1) * sizeof(double));
    unsigned char *state = (unsigned char *)calloc((size_t)(total_nodes + 1), sizeof(unsigned char));
    unsigned char *has_out = (unsigned char *)calloc((size_t)(total_nodes + 1), sizeof(unsigned char));
    int *stack = (int *)malloc((size_t)(total_nodes + 1) * sizeof(int));

    if (!parent || !plen || !dist || !state || !has_out || !stack) {
        free(parent); free(plen); free(dist); free(state); free(has_out); free(stack);
        Rf_error("az_rpanda_branching_times: out of memory");
    }

    for (int i = 0; i < nedge; i++) {
        int u = edge[i];
        int v = edge[i + nedge];
        if (u >= 1 && u <= total_nodes) has_out[u] = 1;
        if (v >= 1 && v <= total_nodes) {
            parent[v] = u;
            plen[v]   = elen[i];
        }
    }

    dist[root]  = 0.0;
    state[root] = 2;

    for (int v = 1; v <= total_nodes; v++) {
        if (state[v] == 2) continue;
        int top = 0;
        int cur = v;
        while (cur >= 1 && cur <= total_nodes && state[cur] == 0) {
            stack[top++] = cur;
            state[cur] = 1;
            cur = parent[cur];
        }
        double base_d = (cur >= 1 && cur <= total_nodes && state[cur] == 2) ? dist[cur] : 0.0;
        while (top > 0) {
            int node = stack[--top];
            base_d += plen[node];
            dist[node]  = base_d;
            state[node] = 2;
        }
    }

    double max_age = dist[1];
    for (int v = 2; v <= total_nodes; v++) {
        if (dist[v] > max_age) max_age = dist[v];
    }

    int m = nbtips - 1;
    SEXP out = PROTECT(Rf_allocVector(REALSXP, m));
    double *tj = REAL(out);
    for (int j = 0; j < m; j++) {
        int node = nbtips + 1 + j;
        if (node <= total_nodes && has_out[node]) {
            tj[j] = max_age - dist[node];
        } else {
            tj[j] = NA_REAL;
        }
    }

    free(parent); free(plen); free(dist); free(state); free(has_out); free(stack);
    UNPROTECT(1);
    return out;
}

/* ============================================================================
 * 2. Mode 1: cst.lamb & cst.mu closed-form exact evaluation
 * ============================================================================ */
/* Called only on the R thread. Worker log arguments are nonnegative
 * rates or products of exponentials and inverse squares. */
static double main_log(double x) {
    if (x < 0) Rf_warning("NaNs produced");
    return log(x);
}

SEXP az_rpanda_lik_cst_c(SEXP tj_sexp, SEXP tot_time_sexp, SEXP lamb_sexp, SEXP mu_sexp,
                       SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp) {
    const double *tj = REAL(tj_sexp);
    size_t m = (size_t)LENGTH(tj_sexp);
    double tot_time = scalar_real(tot_time_sexp);
    double lamb = scalar_real(lamb_sexp);
    double mu   = scalar_real(mu_sexp);
    double f    = scalar_real(f_sexp);
    int cond    = scalar_integer(cond_sexp); /* 0=FALSE, 1=stem, 2=crown */
    int nbtips  = scalar_integer(nbtips_sexp);

    double r = lamb - mu;
    double r_over_f = r / f;
    double log_lamb = main_log(lamb);

    double log_sum = 0.0;
    for (size_t j = 0; j < m; j++) {
        double t = tj[j];
        double ert = exp(r * t);
        double psi = ert * pow(fabs(1.0 + (lamb * (ert - 1.0)) / r_over_f), -2.0);
        log_sum += log_lamb + log(psi);
    }

    double ert_tot = exp(r * tot_time);
    double psi_tot = ert_tot * pow(fabs(1.0 + (lamb * (ert_tot - 1.0)) / r_over_f), -2.0);
    log_sum += log(psi_tot) + (double)nbtips * main_log(f);

    if (cond == 1) {
        double phi = 1.0 - r * ert_tot / (r_over_f + lamb * (ert_tot - 1.0));
        log_sum -= main_log(1.0 - phi);
    } else if (cond == 2) {
        double phi = 1.0 - r * ert_tot / (r_over_f + lamb * (ert_tot - 1.0));
        log_sum -= log_lamb + 2.0 * main_log(1.0 - phi);
    }

    return Rf_ScalarReal(log_sum);
}

/* ============================================================================
 * 3. Mode 2: Exponential-analytic inner integral using R's own Rdqags
 *    mode_code: 1 = (cst.lamb & expo.mu), 2 = (expo.lamb & cst.mu), 3 = (expo.lamb & expo.mu)
 * ============================================================================ */
typedef struct {
    int mode_code;
    double lamb0;
    double alpha;
    double mu0;
    double beta;
    int non_finite;
} ExpoIntegrCtx;

static inline double expo_r_int(const ExpoIntegrCtx *ctx, double y) {
    if (ctx->mode_code == 1) {
        return ctx->lamb0 * y - (ctx->mu0 / ctx->beta) * (exp(ctx->beta * y) - 1.0);
    } else if (ctx->mode_code == 2) {
        return (ctx->lamb0 / ctx->alpha) * (exp(ctx->alpha * y) - 1.0) - ctx->mu0 * y;
    } else {
        return (ctx->lamb0 / ctx->alpha) * (exp(ctx->alpha * y) - 1.0)
             - (ctx->mu0 / ctx->beta) * (exp(ctx->beta * y) - 1.0);
    }
}

static inline double expo_f_lamb(const ExpoIntegrCtx *ctx, double y) {
    if (ctx->mode_code == 1) {
        return ctx->lamb0;
    } else {
        return ctx->lamb0 * exp(ctx->alpha * y);
    }
}

static void expo_integrand(double *x, int n, void *ex) {
    ExpoIntegrCtx *ctx = (ExpoIntegrCtx *)ex;
    if (ctx->non_finite) {
        for (int i = 0; i < n; i++) x[i] = 0.0;
        return;
    }
    for (int i = 0; i < n; i++) {
        double y = x[i];
        double val = exp(expo_r_int(ctx, y)) * expo_f_lamb(ctx, y);
        if (!R_FINITE(val)) {
            ctx->non_finite = 1;
            for (int k = i; k < n; k++) x[k] = 0.0;
            return;
        }
        x[i] = val;
    }
}

static double rdqags_integrate_0_t(const ExpoIntegrCtx *base_ctx, double t, double tol) {
    if (t == 0.0) return 0.0;
    ExpoIntegrCtx ctx = *base_ctx;
    ctx.non_finite = 0;

    double a = 0.0;
    double b = t;
    double epsabs = tol;
    double epsrel = tol;
    double result = 0.0;
    double abserr = 0.0;
    int neval = 0;
    int ier = 0;
    int limit = 100;
    int lenw = 400;
    int last = 0;
    int iwork[100];
    double work[400];

    Rdqags(expo_integrand, (void *)&ctx, &a, &b, &epsabs, &epsrel,
           &result, &abserr, &neval, &ier, &limit, &lenw, &last, iwork, work);

    if (ctx.non_finite || ier == 6) {
        return R_NegInf;
    }
    return result;
}

SEXP az_rpanda_lik_expo_c(SEXP tj_sexp, SEXP tot_time_sexp,
                        SEXP mode_sexp, SEXP lamb0_sexp, SEXP alpha_sexp,
                        SEXP mu0_sexp, SEXP beta_sexp,
                        SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp,
                        SEXP nthreads_sexp) {
    const double *tj = REAL(tj_sexp);
    size_t m = (size_t)LENGTH(tj_sexp);
    double tot_time = scalar_real(tot_time_sexp);
    int mode_code = scalar_integer(mode_sexp);
    double f = scalar_real(f_sexp);
    int cond = scalar_integer(cond_sexp);
    int nbtips = scalar_integer(nbtips_sexp);
    int nthreads = fit_threads(scalar_integer(nthreads_sexp));

    ExpoIntegrCtx ctx;
    ctx.mode_code = mode_code;
    ctx.lamb0 = scalar_real(lamb0_sexp);
    ctx.alpha = scalar_real(alpha_sexp);
    ctx.mu0   = scalar_real(mu0_sexp);
    ctx.beta  = scalar_real(beta_sexp);
    ctx.non_finite = 0;

    /* R stats::integrate default rel.tol = .Machine$double.eps^0.25 */
    double tol = pow(DBL_EPSILON, 0.25);
    double inv_f = 1.0 / f;
    /* Check if tot_time equals any branching time (always true at j=0 for crown-age calls) */
    ptrdiff_t tot_match = -1;
    for (size_t j = 0; j < m; j++) {
        if (tj[j] == tot_time) { tot_match = (ptrdiff_t)j; break; }
    }
    size_t n_tasks = (tot_match >= 0) ? m : (m + 1);
    if (m > SIZE_MAX / sizeof(double)) Rf_error("too many nodes");
    double *terms = (double *)malloc(m * sizeof(double));
    if (!terms) Rf_error("az_rpanda_lik_expo: out of memory");

    double rst_tot = 0.0, rist_tot = 0.0;

    /* Note: Rdqags uses pure caller-provided work arrays; safe across OpenMP threads */
#ifdef _OPENMP
    int use_omp = (nthreads > 1 && n_tasks >= 64);
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads) if(use_omp)
#endif
    for (ptrdiff_t j = 0; j < (ptrdiff_t)n_tasks; j++) {
        if ((size_t)j < m) {
            double t = tj[j];
            double rst = expo_r_int(&ctx, t);
            double rist = rdqags_integrate_0_t(&ctx, t, tol);
            if (j == tot_match) {
                rst_tot = rst;
                rist_tot = rist;
            }
            double psi = exp(rst) * pow(fabs(1.0 + rist / inv_f), -2.0);
            double fl = expo_f_lamb(&ctx, t);
            terms[j] = log(fl) + log(psi);
        } else {
            rst_tot = expo_r_int(&ctx, tot_time);
            rist_tot = rdqags_integrate_0_t(&ctx, tot_time, tol);
        }
    }

    double log_sum = 0.0;
    for (size_t j = 0; j < m; j++) {
        log_sum += terms[j];
    }
    free(terms);

    double psi_tot = exp(rst_tot) * pow(fabs(1.0 + rist_tot / inv_f), -2.0);
    log_sum += log(psi_tot) + (double)nbtips * main_log(f);

    if (cond == 1) {
        double phi = 1.0 - exp(rst_tot) / (inv_f + rist_tot);
        log_sum -= main_log(1.0 - phi);
    } else if (cond == 2) {
        double phi = 1.0 - exp(rst_tot) / (inv_f + rist_tot);
        double fl_tot = expo_f_lamb(&ctx, tot_time);
        log_sum -= log(fl_tot) + 2.0 * main_log(1.0 - phi);
    }

    return Rf_ScalarReal(log_sum);
}

/* ============================================================================
 * 4. Mode 3: dt > 0 exact piecewise-constant Riemann sum (O(1) stack memory)
 *    Replicates Psi.R:74-95 & Phi.R:71-89 with exact R seq.default & indy_end
 *    semantics, hoisted 256-step exp() anchor + degree-4 Horner incremental exp
 *    (|dr| <= 1e-3 => err < 8.3e-18 < 0.1 ULP), and optional <= 8 MB precomputed
 *    fl_env[0..used_len-1] table to eliminate redundant exp(p1*env(t)) across N nodes.
 * ============================================================================ */
static inline double fast_exp_deg4(double u) {
    /* For |u| <= 1e-3: |u|^5 / 120 <= 8.3e-18 < 0.1 ULP */
    return 1.0 + u * (1.0 + u * (0.5 + u * ((1.0 / 6.0) + u * (1.0 / 24.0))));
}

static inline double fast_exp_deg6(double u) {
    /* For |u| <= 0.02: |u|^7 / 5040 <= 2.5e-16 */
    return 1.0 + u * (1.0 + u * (0.5 + u * ((1.0 / 6.0) + u * ((1.0 / 24.0)
           + u * ((1.0 / 120.0) + u * (1.0 / 720.0))))));
}

/* Persistent <= 8 MB scratch buffer for fl_env_cache to avoid per-eval mmap page-faults */
static double *g_fl_env_buf = NULL;
static size_t  g_fl_env_cap = 0;

void az_rpanda_unload(void) {
    free(g_fl_env_buf);
    g_fl_env_buf = NULL;
    g_fl_env_cap = 0;
}

static void psi_dt_exact_0_t(double t, double dt, double inv_f,
                             const RateSpec *rl, const RateSpec *rm, const EnvTab *env,
                             const double *fl_env_cache, size_t fl_env_len,
                             double *out_rst, double *out_rist) {
    (void)inv_f;
    if (t <= 0.0) {
        *out_rst = 0.0;
        *out_rist = 0.0;
        return;
    }
    size_t Nintervals = 1 + (size_t)(t / dt);
    double dN = (double)Nintervals;
    double h  = t / dN; /* matches R seq.default: from + seq_len(N-1) * (del / n1) to 0 ULP */

    /* Match Psi.R:82 / Phi.R:79: indy <- 1 + as.integer(t * Nintervals / t) */
    size_t indy_end = (size_t)((t * dN) / t);
    if (indy_end > Nintervals) indy_end = Nintervals;

    double fl0 = eval_rate(rl, env, 0.0);
    double fm0 = eval_rate(rm, env, 0.0);
    double r_cumsum = fl0 - fm0;
    double exp_r_cur = exp((r_cumsum * t) / dN);
    double i_cumsum = 0.0; /* r.int.int(0, t) = tab[N+1] - tab[1], omits i = 0 */

    const int rm_simple = (rm->type == RATE_ZERO || rm->type == RATE_CST);
    const double fm_cst = (rm->type == RATE_CST) ? fabs(rm->p0) : 0.0;

    if (fl_env_cache != NULL) {
        const double *death = rm_simple ? NULL : fl_env_cache + fl_env_len;
        /* Hot path A: fit_env with precomputed fl_env_cache[eidx] (zero exp(p1*x), zero bounds checks) */

        const double epos_end = env_position(env, t);
        if (R_FINITE(epos_end) && epos_end >= 0.0 && epos_end < fl_env_len) {
            for (size_t b0 = 1; b0 <= indy_end; b0 += 256) {
                size_t b_end = b0 + 255;
                if (b_end > indy_end) b_end = indy_end;
                if (b0 > 1) {
                    exp_r_cur = exp(r_cumsum * h);
                }
                for (size_t i = b0; i <= b_end; i++) {
                    double xi = (i == Nintervals) ? t : ((double)i * h);
                    size_t eidx = (size_t)(env_position(env, xi));
                    double fl = fl_env_cache[eidx];
                    double d  = fl - (death ? death[eidx] : fm_cst);
                    r_cumsum += d;
                    double dr = d * h;
                    double exp_r_prev = exp_r_cur;
                    if (fabs(dr) <= 1e-3 && R_FINITE(exp_r_prev)) {
                        exp_r_cur = exp_r_prev * fast_exp_deg4(dr);
                    } else if (fabs(dr) <= 0.02 && R_FINITE(exp_r_prev)) {
                        exp_r_cur = exp_r_prev * fast_exp_deg6(dr);
                    } else {
                        exp_r_cur = exp(r_cumsum * h);
                    }
                    size_t idx = (size_t)((xi * dN) / t);
                    double er_use = (idx < i) ? exp_r_prev : exp_r_cur;
                    i_cumsum += er_use * fl;
                }
            }
            for (size_t i = indy_end + 1; i <= Nintervals; i++) {
                double xi = (i == Nintervals) ? t : ((double)i * h);
                size_t eidx = (size_t)(env_position(env, xi));
                r_cumsum += (fl_env_cache[eidx] - (death ? death[eidx] : fm_cst));
            }
            *out_rst  = (r_cumsum * t) / dN;
            *out_rist = (i_cumsum * t) / dN;
            return;
        }
    }

    if (rl->type == RATE_LIN_T && rm_simple) {
        /* Hot path B: linear time-varying speciation (bd_blin_pb / bd_blin_dcst) */
        const double p0 = rl->p0;
        const double p1 = rl->p1;
        for (size_t b0 = 1; b0 <= indy_end; b0 += 256) {
            size_t b_end = b0 + 255;
            if (b_end > indy_end) b_end = indy_end;
            if (b0 > 1) {
                exp_r_cur = exp(r_cumsum * h);
            }
            for (size_t i = b0; i <= b_end; i++) {
                double xi = (i == Nintervals) ? t : ((double)i * h);
                double fl = fabs(p0 + p1 * xi);
                double d  = fl - fm_cst;
                r_cumsum += d;
                double dr = d * h;
                double exp_r_prev = exp_r_cur;
                if (fabs(dr) <= 1e-3 && R_FINITE(exp_r_prev)) {
                    exp_r_cur = exp_r_prev * fast_exp_deg4(dr);
                } else if (fabs(dr) <= 0.02 && R_FINITE(exp_r_prev)) {
                    exp_r_cur = exp_r_prev * fast_exp_deg6(dr);
                } else {
                    exp_r_cur = exp(r_cumsum * h);
                }
                size_t idx = (size_t)((xi * dN) / t);
                double er_use = (idx < i) ? exp_r_prev : exp_r_cur;
                i_cumsum += er_use * fl;
            }
        }
        for (size_t i = indy_end + 1; i <= Nintervals; i++) {
            double xi = (i == Nintervals) ? t : ((double)i * h);
            r_cumsum += (fabs(p0 + p1 * xi) - fm_cst);
        }
        *out_rst  = (r_cumsum * t) / dN;
        *out_rist = (i_cumsum * t) / dN;
        return;
    }

    if (rl->type == RATE_EXP_ENV && rm_simple) {
        /* Hot path C: RATE_EXP_ENV without precomputed cache (small trees where cache build > reuse) */
        const double p0_abs = fabs(rl->p0);
        const double p1     = rl->p1;
        const double *etab  = env->tab;
        const size_t elen   = env->len;

        const double epos_s = env_position(env, 0.0);
        const double epos_e = env_position(env, t);
        const int in_bounds = (etab != NULL && R_FINITE(epos_s) && R_FINITE(epos_e) &&
                               epos_s >= 0.0 && epos_e >= 0.0 && epos_e < elen);

        double prev_x = eval_env(env, 0.0);
        double exp_p1x = exp(p1 * prev_x);
        size_t prev_eidx = (size_t)-1;

        for (size_t b0 = 1; b0 <= indy_end; b0 += 256) {
            size_t b_end = b0 + 255;
            if (b_end > indy_end) b_end = indy_end;
            if (b0 > 1) {
                exp_r_cur = exp(r_cumsum * h);
                if (prev_eidx < elen) exp_p1x = exp(p1 * prev_x);
            }
            for (size_t i = b0; i <= b_end; i++) {
                double xi = (i == Nintervals) ? t : ((double)i * h);
                double fl;
                if (in_bounds) {
                    size_t eidx = (size_t)(env_position(env, xi));
                    if (eidx != prev_eidx) {
                        double x = etab[eidx];
                        double u = p1 * (x - prev_x);
                        if (fabs(u) <= 1e-3 && R_FINITE(exp_p1x)) {
                            exp_p1x *= fast_exp_deg4(u);
                        } else if (fabs(u) <= 0.02 && R_FINITE(exp_p1x)) {
                            exp_p1x *= fast_exp_deg6(u);
                        } else {
                            exp_p1x = exp(p1 * x);
                        }
                        prev_x = x;
                        prev_eidx = eidx;
                    }
                    fl = p0_abs * exp_p1x;
                } else {
                    fl = eval_rate(rl, env, xi);
                }

                double d  = fl - fm_cst;
                r_cumsum += d;
                double dr = d * h;
                double exp_r_prev = exp_r_cur;
                if (fabs(dr) <= 1e-3 && R_FINITE(exp_r_prev)) {
                    exp_r_cur = exp_r_prev * fast_exp_deg4(dr);
                } else if (fabs(dr) <= 0.02 && R_FINITE(exp_r_prev)) {
                    exp_r_cur = exp_r_prev * fast_exp_deg6(dr);
                } else {
                    exp_r_cur = exp(r_cumsum * h);
                }
                size_t idx = (size_t)((xi * dN) / t);
                double er_use = (idx < i) ? exp_r_prev : exp_r_cur;
                i_cumsum += er_use * fl;
            }
        }
        for (size_t i = indy_end + 1; i <= Nintervals; i++) {
            double xi = (i == Nintervals) ? t : ((double)i * h);
            r_cumsum += (eval_rate(rl, env, xi) - fm_cst);
        }
        *out_rst  = (r_cumsum * t) / dN;
        *out_rist = (i_cumsum * t) / dN;
        return;
    }

    /* General Mode 3 path for all other rate combinations */
    for (size_t b0 = 1; b0 <= indy_end; b0 += 256) {
        size_t b_end = b0 + 255;
        if (b_end > indy_end) b_end = indy_end;
        if (b0 > 1) {
            exp_r_cur = exp(r_cumsum * h);
        }
        for (size_t i = b0; i <= b_end; i++) {
            double xi = (i == Nintervals) ? t : ((double)i * h);
            double fl = eval_rate(rl, env, xi);
            double fm = eval_rate(rm, env, xi);
            double d  = fl - fm;
            r_cumsum += d;
            double dr = d * h;
            double exp_r_prev = exp_r_cur;
            if (fabs(dr) <= 1e-3 && R_FINITE(exp_r_prev)) {
                exp_r_cur = exp_r_prev * fast_exp_deg4(dr);
            } else if (fabs(dr) <= 0.02 && R_FINITE(exp_r_prev)) {
                exp_r_cur = exp_r_prev * fast_exp_deg6(dr);
            } else {
                exp_r_cur = exp(r_cumsum * h);
            }
            size_t idx = (size_t)((xi * dN) / t);
            double er_use = (idx < i) ? exp_r_prev : exp_r_cur;
            i_cumsum += er_use * fl;
        }
    }
    for (size_t i = indy_end + 1; i <= Nintervals; i++) {
        double xi = (i == Nintervals) ? t : ((double)i * h);
        r_cumsum += (eval_rate(rl, env, xi) - eval_rate(rm, env, xi));
    }

    *out_rst  = (r_cumsum * t) / dN;
    *out_rist = (i_cumsum * t) / dN;
}

static double *build_fl_env_cache(const RateSpec *rl, const RateSpec *rm, const EnvTab *env,
                                  const double *tj, size_t m, double tot_time, double dt,
                                  int nthreads, size_t *out_len) {
    *out_len = 0;
    if (!env->tab || env->len == 0) return NULL;
    if (rl->type != RATE_EXP_ENV && rl->type != RATE_LIN_ENV && rl->type != RATE_LIN_ENV_POS) {
        return NULL;
    }

    const int paired = rm->type != RATE_ZERO && rm->type != RATE_CST;
    if (paired && rm->type != RATE_EXP_ENV && rm->type != RATE_LIN_ENV &&
        rm->type != RATE_LIN_ENV_POS) return NULL;
    double max_t = tot_time;
    size_t total_steps = 1 + (size_t)(tot_time / dt);
    for (size_t j = 0; j < m; j++) {
        if (tj[j] > max_t) max_t = tj[j];
        if (tj[j] > 0.0) total_steps += 1 + (size_t)(tj[j] / dt);
    }

    double epos_s = env_position(env, 0.0);
    double epos_e = env_position(env, max_t);
    if (!R_FINITE(epos_s) || !R_FINITE(epos_e) || epos_s < 0.0 || epos_e < 0.0 || epos_e >= env->len) return NULL;
    size_t used_len = (size_t)epos_e + 1;
    if (used_len > env->len) return NULL;

    /* Strict <= 8 MB scratch cap; build whenever total node lookups >= used_len */
    const size_t max_elems = (8U * 1024U * 1024U) / sizeof(double); /* 1,048,576 doubles = 8 MB */
    /* Share one allocation. Older nodes outside the prefix use the general loop. */
    if (paired && used_len > max_elems / 2) used_len = max_elems / 2;
    if (used_len > max_elems || total_steps < used_len) return NULL;
    size_t capacity = paired ? 2 * used_len : used_len;

    if (capacity > g_fl_env_cap) {
        double *nbuf = (double *)realloc(g_fl_env_buf, capacity * sizeof(double));
        if (!nbuf) return NULL;
        g_fl_env_buf = nbuf;
        g_fl_env_cap = capacity;
    }
    double *cache = g_fl_env_buf;

    const double *etab = env->tab;
    const double p0 = rl->p0;
    const double p0_abs = fabs(p0);
    const double p1 = rl->p1;

    if (rl->type == RATE_EXP_ENV) {
        /* Chunked parallel build using incremental fast_exp_deg4/deg6 with 256-step exact re-anchor */
        const size_t chunk = 256;
        size_t n_chunks = (used_len + chunk - 1) / chunk;
#ifdef _OPENMP
        int use_omp = (nthreads > 1 && n_chunks >= 32);
        #pragma omp parallel for schedule(static) num_threads(nthreads) if(use_omp)
#endif
        for (ptrdiff_t c = 0; c < (ptrdiff_t)n_chunks; c++) {
            size_t start = (size_t)c * chunk;
            size_t end   = start + chunk;
            if (end > used_len) end = used_len;
            double x_prev = etab[start];
            double ex = exp(p1 * x_prev);
            cache[start] = p0_abs * ex;
            for (size_t k = start + 1; k < end; k++) {
                double x = etab[k];
                double u = p1 * (x - x_prev);
                if (fabs(u) <= 1e-3 && R_FINITE(ex)) {
                    ex *= fast_exp_deg4(u);
                } else if (fabs(u) <= 0.02 && R_FINITE(ex)) {
                    ex *= fast_exp_deg6(u);
                } else {
                    ex = exp(p1 * x);
                }
                x_prev = x;
                cache[k] = p0_abs * ex;
            }
        }
    } else if (rl->type == RATE_LIN_ENV) {
#ifdef _OPENMP
        int use_omp = (nthreads > 1 && used_len >= 65536);
        #pragma omp parallel for schedule(static) num_threads(nthreads) if(use_omp)
#endif
        for (ptrdiff_t k = 0; k < (ptrdiff_t)used_len; k++) {
            cache[k] = fabs(p0 + p1 * etab[k]);
        }
    } else { /* RATE_LIN_ENV_POS */
#ifdef _OPENMP
        int use_omp = (nthreads > 1 && used_len >= 65536);
        #pragma omp parallel for schedule(static) num_threads(nthreads) if(use_omp)
#endif
        for (ptrdiff_t k = 0; k < (ptrdiff_t)used_len; k++) {
            double v = p0 + p1 * etab[k];
            cache[k] = (v < 0.0) ? 0.0 : v;
        }
    }

    if (paired) {
        double *death = cache + used_len;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nthreads) if(nthreads > 1 && used_len >= 65536)
#endif
        for (ptrdiff_t k = 0; k < (ptrdiff_t)used_len; k++) {
            double v = rm->p1 * etab[k];
            if (rm->type == RATE_EXP_ENV) death[k] = fabs(rm->p0 * exp(v));
            else {
                v += rm->p0;
                death[k] = rm->type == RATE_LIN_ENV ? fabs(v) : (v < 0.0 ? 0.0 : v);
            }
        }
    }
    *out_len = used_len;
    return cache;
}

SEXP az_rpanda_lik_dt_c(SEXP tj_sexp, SEXP tot_time_sexp, SEXP dt_sexp,
                      SEXP lamb_type_sexp, SEXP lamb_p_sexp,
                      SEXP mu_type_sexp, SEXP mu_p_sexp,
                      SEXP env_tab_sexp, SEXP env_a_sexp, SEXP env_b_sexp,
                      SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp,
                      SEXP nthreads_sexp) {
    const double *tj = REAL(tj_sexp);
    size_t m = (size_t)LENGTH(tj_sexp);
    double tot_time = scalar_real(tot_time_sexp);
    double dt = scalar_real(dt_sexp);
    double f  = scalar_real(f_sexp);
    int cond   = scalar_integer(cond_sexp);
    int nbtips = scalar_integer(nbtips_sexp);
    int nthreads = fit_threads(scalar_integer(nthreads_sexp));

    RateSpec rl = read_rate(lamb_type_sexp, lamb_p_sexp);
    RateSpec rm = read_rate(mu_type_sexp, mu_p_sexp);

    EnvTab env;
    if (!Rf_isNull(env_tab_sexp)) {
        env.tab = REAL(env_tab_sexp);
        env.len = (size_t)LENGTH(env_tab_sexp);
        env.a   = scalar_real(env_a_sexp);
        env.b   = scalar_real(env_b_sexp);
        env.n_intervals = (double)(env.len - 1);
    } else {
        env.tab = NULL;
        env.len = 0;
        env.a   = 0.0;
        env.b   = 1.0;
        env.n_intervals = 0.0;
    }

    if (!(dt > 0) || !(tot_time > 0) || !(tot_time / dt < INT_MAX - 1) ||
        tot_time > DBL_MAX / INT_MAX)
        Rf_error("invalid time step");
    for (size_t j = 0; j < m; ++j)
        if (!(tj[j] >= 0) || !(tj[j] / dt < INT_MAX - 1) || tj[j] > DBL_MAX / INT_MAX)
            Rf_error("invalid branching time");
    size_t fl_env_len = 0;
    double *fl_env_cache = build_fl_env_cache(&rl, &rm, &env, tj, m, tot_time, dt, nthreads, &fl_env_len);

    double inv_f = 1.0 / f;
    ptrdiff_t tot_match = -1;
    for (size_t j = 0; j < m; j++) {
        if (tj[j] == tot_time) { tot_match = (ptrdiff_t)j; break; }
    }
    size_t n_tasks = (tot_match >= 0) ? m : (m + 1);
    if (m > SIZE_MAX / sizeof(double)) Rf_error("too many nodes");
    double *terms = (double *)malloc(m * sizeof(double));
    if (!terms) Rf_error("az_rpanda_lik_dt: out of memory");

    double rst_tot = 0.0, rist_tot = 0.0;

#ifdef _OPENMP
    int use_omp = (nthreads > 1 && n_tasks >= 16);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads) if(use_omp)
#endif
    for (ptrdiff_t idx_task = 0; idx_task < (ptrdiff_t)n_tasks; idx_task++) {
        /* Place tot_time (if distinct) at idx_task == 0 so the longest work item starts first */
        if (tot_match < 0 && idx_task == 0) {
            psi_dt_exact_0_t(tot_time, dt, inv_f, &rl, &rm, &env, fl_env_cache, fl_env_len, &rst_tot, &rist_tot);
        } else {
            ptrdiff_t j = (tot_match < 0) ? (idx_task - 1) : idx_task;
            double t = tj[j];
            double rst = 0.0, rist = 0.0;
            psi_dt_exact_0_t(t, dt, inv_f, &rl, &rm, &env, fl_env_cache, fl_env_len, &rst, &rist);
            if (j == tot_match) {
                rst_tot = rst;
                rist_tot = rist;
            }
            double psi = exp(rst) * pow(fabs(1.0 + rist / inv_f), -2.0);
            double fl = eval_rate(&rl, &env, t);
            terms[j] = log(fl) + log(psi);
        }
    }

    double log_sum = 0.0;
    for (size_t j = 0; j < m; j++) {
        log_sum += terms[j];
    }
    free(terms);

    double psi_tot = exp(rst_tot) * pow(fabs(1.0 + rist_tot / inv_f), -2.0);
    log_sum += log(psi_tot) + (double)nbtips * main_log(f);

    if (cond == 1) {
        double phi = 1.0 - exp(rst_tot) / (inv_f + rist_tot);
        log_sum -= main_log(1.0 - phi);
    } else if (cond == 2) {
        double phi = 1.0 - exp(rst_tot) / (inv_f + rist_tot);
        double fl_tot = eval_rate(&rl, &env, tot_time);
        log_sum -= log(fl_tot) + 2.0 * main_log(1.0 - phi);
    }

    return Rf_ScalarReal(log_sum);
}

/* ============================================================================
 * 5. Mode 4: dt == 0 general/env nested Rdqags integration
 * Like .Psi and .Phi, restart both integrals at zero for each endpoint.
 * Carrying partial integrals across nodes changes adaptive subdivisions.
 * ============================================================================ */
typedef struct {
    const RateSpec *birth, *death;
    const EnvTab *env;
    int invalid;
} Integral;

static double integrate_rate(Integral ctx, double end, integr_fn fn) {
    double start = 0, abs_tol = 0x1p-13, rel_tol = abs_tol; /* DBL_EPSILON^0.25 */
    double result, error, work[400];
    int evaluations, status, limit = 100, len = 400, last, indices[100];
    ctx.invalid = 0;
    Rdqags(fn, &ctx, &start, &end, &abs_tol, &rel_tol, &result, &error,
           &evaluations, &status, &limit, &len, &last, indices, work);
    /* .Integrate uses stop.on.error=FALSE and maps thrown errors to -Inf. */
    return ctx.invalid || status == 6 ? R_NegInf : result;
}

static void net_rate(double *x, int n, void *data) {
    Integral *ctx = data;
    for (int i = 0; i < n; ++i) {
        double t = x[i];
        x[i] = eval_rate(ctx->birth, ctx->env, t) - eval_rate(ctx->death, ctx->env, t);
        if (!R_FINITE(x[i])) { ctx->invalid = 1; x[i] = 0; }
    }
}

static void weighted_birth(double *x, int n, void *data) {
    Integral *ctx = data;
    for (int i = 0; i < n; ++i) {
        double t = x[i];
        x[i] = exp(integrate_rate(*ctx, t, net_rate)) * eval_rate(ctx->birth, ctx->env, t);
        if (!R_FINITE(x[i])) { ctx->invalid = 1; x[i] = 0; }
    }
}

SEXP az_rpanda_lik_general_dt0_c(SEXP tj_sexp, SEXP tot_time_sexp,
                               SEXP lamb_type_sexp, SEXP lamb_p_sexp,
                               SEXP mu_type_sexp, SEXP mu_p_sexp,
                               SEXP env_tab_sexp, SEXP env_a_sexp, SEXP env_b_sexp,
                               SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp) {
    const double *tj = REAL(tj_sexp);
    size_t m = (size_t)LENGTH(tj_sexp);
    double tot_time = scalar_real(tot_time_sexp);
    double f  = scalar_real(f_sexp);
    int cond   = scalar_integer(cond_sexp);
    int nbtips = scalar_integer(nbtips_sexp);

    RateSpec rl = read_rate(lamb_type_sexp, lamb_p_sexp);
    RateSpec rm = read_rate(mu_type_sexp, mu_p_sexp);

    EnvTab env;
    if (!Rf_isNull(env_tab_sexp)) {
        env.tab = REAL(env_tab_sexp);
        env.len = (size_t)LENGTH(env_tab_sexp);
        env.a   = scalar_real(env_a_sexp);
        env.b   = scalar_real(env_b_sexp);
        env.n_intervals = (double)(env.len - 1);
    } else {
        env.tab = NULL;
        env.len = 0;
        env.a   = 0.0;
        env.b   = 1.0;
        env.n_intervals = 0.0;
    }

    Integral ctx = {&rl, &rm, &env, 0};
    double inv_f = 1.0 / f;
    long double sum = 0;
    double growth = 0, integral = 0;
    for (size_t j = 0; j <= m; ++j) {
        if ((j & 63) == 0) R_CheckUserInterrupt();
        double t = j == m ? tot_time : tj[j];
        growth = integrate_rate(ctx, t, net_rate);
        integral = integrate_rate(ctx, t, weighted_birth);
        double psi = exp(growth) * pow(fabs(1.0 + integral / inv_f), -2.0);
        sum += j == m ? log(psi) : log(eval_rate(&rl, &env, t)) + log(psi);
    }
    double log_sum = (double)sum + (double)nbtips * main_log(f);
    if (cond) {
        double phi = 1.0 - exp(growth) / (inv_f + integral);
        if (cond == 2) log_sum -= log(eval_rate(&rl, &env, tot_time));
        log_sum -= (cond == 2 ? 2.0 : 1.0) * main_log(1.0 - phi);
    }
    return Rf_ScalarReal(log_sum);
}
