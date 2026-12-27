// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>

extern "C" {
void az_rpanda_init(void);
void az_rpanda_unload(void);
SEXP az_rpanda_branching_times_c(SEXP edge_sexp, SEXP elen_sexp, SEXP nbtips_sexp, SEXP nnode_sexp);
SEXP az_rpanda_lik_cst_c(SEXP tj_sexp, SEXP tot_time_sexp, SEXP lamb_sexp, SEXP mu_sexp,
                       SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp);
SEXP az_rpanda_lik_expo_c(SEXP tj_sexp, SEXP tot_time_sexp,
                        SEXP mode_sexp, SEXP lamb0_sexp, SEXP alpha_sexp,
                        SEXP mu0_sexp, SEXP beta_sexp,
                        SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp,
                        SEXP nthreads_sexp);
SEXP az_rpanda_lik_dt_c(SEXP tj_sexp, SEXP tot_time_sexp, SEXP dt_sexp,
                      SEXP lamb_type_sexp, SEXP lamb_p_sexp,
                      SEXP mu_type_sexp, SEXP mu_p_sexp,
                      SEXP env_tab_sexp, SEXP env_a_sexp, SEXP env_b_sexp,
                      SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp,
                      SEXP nthreads_sexp);
SEXP az_rpanda_lik_general_dt0_c(SEXP tj_sexp, SEXP tot_time_sexp,
                               SEXP lamb_type_sexp, SEXP lamb_p_sexp,
                               SEXP mu_type_sexp, SEXP mu_p_sexp,
                               SEXP env_tab_sexp, SEXP env_a_sexp, SEXP env_b_sexp,
                               SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp);
}

// Record the loading process before any fork and release scratch at DLL unload.
namespace {
struct RpandaLifetime {
    RpandaLifetime() { az_rpanda_init(); }
    ~RpandaLifetime() { az_rpanda_unload(); }
} rpanda_lifetime;
}

// [[Rcpp::export(rng = false)]]
SEXP az_rpanda_branching_times(SEXP edge_sexp, SEXP elen_sexp, SEXP nbtips_sexp, SEXP nnode_sexp) {
    return az_rpanda_branching_times_c(edge_sexp, elen_sexp, nbtips_sexp, nnode_sexp);
}

// [[Rcpp::export(rng = false)]]
SEXP az_rpanda_lik_cst(SEXP tj_sexp, SEXP tot_time_sexp, SEXP lamb_sexp, SEXP mu_sexp,
                       SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp) {
    return az_rpanda_lik_cst_c(tj_sexp, tot_time_sexp, lamb_sexp, mu_sexp,
                       f_sexp, cond_sexp, nbtips_sexp);
}

// [[Rcpp::export(rng = false)]]
SEXP az_rpanda_lik_expo(SEXP tj_sexp, SEXP tot_time_sexp,
                        SEXP mode_sexp, SEXP lamb0_sexp, SEXP alpha_sexp,
                        SEXP mu0_sexp, SEXP beta_sexp,
                        SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp,
                        SEXP nthreads_sexp) {
    return az_rpanda_lik_expo_c(tj_sexp, tot_time_sexp,
                        mode_sexp, lamb0_sexp, alpha_sexp,
                        mu0_sexp, beta_sexp,
                        f_sexp, cond_sexp, nbtips_sexp,
                        nthreads_sexp);
}

// [[Rcpp::export(rng = false)]]
SEXP az_rpanda_lik_dt(SEXP tj_sexp, SEXP tot_time_sexp, SEXP dt_sexp,
                      SEXP lamb_type_sexp, SEXP lamb_p_sexp,
                      SEXP mu_type_sexp, SEXP mu_p_sexp,
                      SEXP env_tab_sexp, SEXP env_a_sexp, SEXP env_b_sexp,
                      SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp,
                      SEXP nthreads_sexp) {
    return az_rpanda_lik_dt_c(tj_sexp, tot_time_sexp, dt_sexp,
                      lamb_type_sexp, lamb_p_sexp,
                      mu_type_sexp, mu_p_sexp,
                      env_tab_sexp, env_a_sexp, env_b_sexp,
                      f_sexp, cond_sexp, nbtips_sexp,
                      nthreads_sexp);
}

// [[Rcpp::export(rng = false)]]
SEXP az_rpanda_lik_general_dt0(SEXP tj_sexp, SEXP tot_time_sexp,
                               SEXP lamb_type_sexp, SEXP lamb_p_sexp,
                               SEXP mu_type_sexp, SEXP mu_p_sexp,
                               SEXP env_tab_sexp, SEXP env_a_sexp, SEXP env_b_sexp,
                               SEXP f_sexp, SEXP cond_sexp, SEXP nbtips_sexp) {
    return az_rpanda_lik_general_dt0_c(tj_sexp, tot_time_sexp,
                               lamb_type_sexp, lamb_p_sexp,
                               mu_type_sexp, mu_p_sexp,
                               env_tab_sexp, env_a_sexp, env_b_sexp,
                               f_sexp, cond_sexp, nbtips_sexp);
}
