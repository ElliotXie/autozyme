// Thin Rcpp export glue for autozyme's `caper_pgls` patch
// (C99 core in `src/caper_pgls_core.c`).
//
// Exports the 9 compiled C99 entry points into autozyme's registered native
// routine table (`RcppExports.cpp` / `R_init_autozyme`) with `rng = false` so
// inner `optim()` likelihood evaluations avoid per-call RNG state overhead.

// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>

extern "C" {
SEXP az_caper_probe_symbols_c(SEXP s_blas_path, SEXP s_lapack_path);
SEXP az_caper_clear_cache_c(void);
SEXP az_caper_tree_ws_create_c(
    SEXP s_ntip, SEXP s_nall, SEXP s_root, SEXP s_root_edge,
    SEXP s_ep, SEXP s_ec, SEXP s_el
);
SEXP az_caper_tree_blen_transform_c(SEXP ext, SEXP s_kappa, SEXP s_lambda, SEXP s_delta);
SEXP az_caper_tree_quadform_c(SEXP ext, SEXP s_M, SEXP s_kappa, SEXP s_lambda, SEXP s_delta);
SEXP az_caper_dense_quadform_call_c(SEXP s_V, SEXP s_M);
SEXP az_caper_phyres_dsyevd_c(SEXP s_Vt, SEXP s_res);
SEXP az_caper_vcv_array_c(
    SEXP s_ntip, SEXP s_nall, SEXP s_root, SEXP s_root_edge,
    SEXP s_ep, SEXP s_ec, SEXP s_el, SEXP s_dim
);
SEXP az_caper_verify_vcv_matches_tree_c(SEXP ext, SEXP s_V);
}

// [[Rcpp::export(rng = false)]]
SEXP az_caper_probe_symbols(SEXP s_blas_path, SEXP s_lapack_path) {
    return az_caper_probe_symbols_c(s_blas_path, s_lapack_path);
}

// [[Rcpp::export(rng = false)]]
SEXP az_caper_clear_cache() {
    return az_caper_clear_cache_c();
}

// [[Rcpp::export(rng = false)]]
SEXP az_caper_tree_ws_create(
    SEXP s_ntip, SEXP s_nall, SEXP s_root, SEXP s_root_edge,
    SEXP s_ep, SEXP s_ec, SEXP s_el
) {
    return az_caper_tree_ws_create_c(
        s_ntip, s_nall, s_root, s_root_edge, s_ep, s_ec, s_el
    );
}

// [[Rcpp::export(rng = false)]]
SEXP az_caper_tree_blen_transform(SEXP ext, SEXP s_kappa, SEXP s_lambda, SEXP s_delta) {
    return az_caper_tree_blen_transform_c(ext, s_kappa, s_lambda, s_delta);
}

// [[Rcpp::export(rng = false)]]
SEXP az_caper_tree_quadform(SEXP ext, SEXP s_M, SEXP s_kappa, SEXP s_lambda, SEXP s_delta) {
    return az_caper_tree_quadform_c(ext, s_M, s_kappa, s_lambda, s_delta);
}

// [[Rcpp::export(rng = false)]]
SEXP az_caper_dense_quadform_call(SEXP s_V, SEXP s_M) {
    return az_caper_dense_quadform_call_c(s_V, s_M);
}

// [[Rcpp::export(rng = false)]]
SEXP az_caper_phyres_dsyevd(SEXP s_Vt, SEXP s_res) {
    return az_caper_phyres_dsyevd_c(s_Vt, s_res);
}

// [[Rcpp::export(rng = false)]]
SEXP az_caper_vcv_array(
    SEXP s_ntip, SEXP s_nall, SEXP s_root, SEXP s_root_edge,
    SEXP s_ep, SEXP s_ec, SEXP s_el, SEXP s_dim
) {
    return az_caper_vcv_array_c(
        s_ntip, s_nall, s_root, s_root_edge, s_ep, s_ec, s_el, s_dim
    );
}

// [[Rcpp::export(rng = false)]]
SEXP az_caper_verify_vcv_matches_tree(SEXP ext, SEXP s_V) {
    return az_caper_verify_vcv_matches_tree_c(ext, s_V);
}
