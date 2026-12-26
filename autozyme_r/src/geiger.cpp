// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>

extern "C" SEXP az_geiger_bm_ws_create_c(SEXP cfg);

// [[Rcpp::export(rng = false)]]
SEXP az_geiger_bm_ws_create(SEXP cfg) {
    return az_geiger_bm_ws_create_c(cfg);
}

extern "C" SEXP az_geiger_ou_ws_create_c(SEXP cfg);

// [[Rcpp::export(rng = false)]]
SEXP az_geiger_ou_ws_create(SEXP cfg) {
    return az_geiger_ou_ws_create_c(cfg);
}

extern "C" SEXP az_geiger_ws_set_bounds_c(SEXP ext, SEXP s_lower, SEXP s_upper, SEXP s_is_exp, SEXP s_fail);

// [[Rcpp::export(rng = false)]]
SEXP az_geiger_ws_set_bounds(SEXP ext, SEXP s_lower, SEXP s_upper, SEXP s_is_exp, SEXP s_fail) {
    return az_geiger_ws_set_bounds_c(ext, s_lower, s_upper, s_is_exp, s_fail);
}

extern "C" SEXP az_geiger_obj_c(SEXP ext, SEXP s_x);

// [[Rcpp::export(rng = false)]]
SEXP az_geiger_obj(SEXP ext, SEXP s_x) {
    return az_geiger_obj_c(ext, s_x);
}

extern "C" SEXP az_geiger_is_live_extptr_c(SEXP ext);

// [[Rcpp::export(rng = false)]]
SEXP az_geiger_is_live_extptr(SEXP ext) {
    return az_geiger_is_live_extptr_c(ext);
}

extern "C" SEXP az_geiger_lik_eval_c(SEXP ext, SEXP s_pars, SEXP s_has_z0);

// [[Rcpp::export(rng = false)]]
SEXP az_geiger_lik_eval(SEXP ext, SEXP s_pars, SEXP s_has_z0) {
    return az_geiger_lik_eval_c(ext, s_pars, s_has_z0);
}

extern "C" SEXP az_geiger_fit_batch_c(SEXP ext, SEXP s_starts, SEXP s_methods, SEXP s_subplex_so);

// [[Rcpp::export(rng = false)]]
SEXP az_geiger_fit_batch(SEXP ext, SEXP s_starts, SEXP s_methods, SEXP s_subplex_so) {
    return az_geiger_fit_batch_c(ext, s_starts, s_methods, s_subplex_so);
}
