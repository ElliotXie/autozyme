#include <Rcpp.h>

// Seed each column independently before workers start. Exact upstream
// RNG advancement is available via options(AUCell.randomTies = TRUE).
static Rcpp::NumericVector session_seeds(int n) {
    Rcpp::NumericVector seeds(2 * R_xlen_t(n));
    GetRNGstate();
    for (R_xlen_t i = 0; i < seeds.size(); ++i) seeds[i] = unif_rand();
    PutRNGstate();
    return seeds;
}

extern "C" SEXP aucell_sparse_run_c(SEXP p_sexp, SEXP i_sexp, SEXP x_sexp, SEXP n_genes_sexp, SEXP gs_ptr_sexp, SEXP gs_idx_sexp, SEXP set_sizes_sexp, SEXP inv_max_auc_sexp, SEXP T_sexp, SEXP n_threads_sexp);
// [[Rcpp::export(rng = false)]]
SEXP az_aucell_sparse_run(SEXP p_sexp, SEXP i_sexp, SEXP x_sexp, SEXP n_genes_sexp, SEXP gs_ptr_sexp, SEXP gs_idx_sexp, SEXP set_sizes_sexp, SEXP inv_max_auc_sexp, SEXP T_sexp, SEXP n_threads_sexp) {
    return aucell_sparse_run_c(p_sexp, i_sexp, x_sexp, n_genes_sexp, gs_ptr_sexp, gs_idx_sexp, set_sizes_sexp, inv_max_auc_sexp, T_sexp, n_threads_sexp);
}

extern "C" SEXP aucell_dense_run_c(SEXP mat_sexp, SEXP gs_ptr_sexp, SEXP gs_idx_sexp, SEXP set_sizes_sexp, SEXP inv_max_auc_sexp, SEXP T_sexp, SEXP n_threads_sexp);
// [[Rcpp::export(rng = false)]]
SEXP az_aucell_dense_run(SEXP mat_sexp, SEXP gs_ptr_sexp, SEXP gs_idx_sexp, SEXP set_sizes_sexp, SEXP inv_max_auc_sexp, SEXP T_sexp, SEXP n_threads_sexp) {
    return aucell_dense_run_c(mat_sexp, gs_ptr_sexp, gs_idx_sexp, set_sizes_sexp, inv_max_auc_sexp, T_sexp, n_threads_sexp);
}

extern "C" SEXP aucell_calc_auc_c(SEXP rankings_sexp, SEXP active_genes_sexp, SEXP gs_ptr_sexp, SEXP gs_idx_sexp, SEXP inv_max_auc_sexp, SEXP T_sexp, SEXP n_threads_sexp);
// [[Rcpp::export(rng = false)]]
SEXP az_aucell_calc_auc(SEXP rankings_sexp, SEXP active_genes_sexp, SEXP gs_ptr_sexp, SEXP gs_idx_sexp, SEXP inv_max_auc_sexp, SEXP T_sexp, SEXP n_threads_sexp) {
    return aucell_calc_auc_c(rankings_sexp, active_genes_sexp, gs_ptr_sexp, gs_idx_sexp, inv_max_auc_sexp, T_sexp, n_threads_sexp);
}

extern "C" SEXP aucell_sample_c(SEXP ps, SEXP rows, SEXP xs, SEXP dims, SEXP ptrs, SEXP ids, SEXP norms, SEXP cutoff, SEXP workers, SEXP seeds);
// [[Rcpp::export(rng = false)]]
SEXP az_aucell_sample(SEXP ps, SEXP rows, SEXP xs, SEXP dims, SEXP ptrs, SEXP ids, SEXP norms, SEXP cutoff, SEXP workers, SEXP seeds) {
    if (Rf_isNull(seeds)) {
        auto stream = session_seeds(INTEGER(dims)[1]);
        return aucell_sample_c(ps, rows, xs, dims, ptrs, ids, norms, cutoff, workers, stream);
    }
    return aucell_sample_c(ps, rows, xs, dims, ptrs, ids, norms, cutoff, workers, seeds);
}

extern "C" SEXP aucell_openmp_enabled_c();
// [[Rcpp::export(rng = false)]]
SEXP az_aucell_openmp_enabled() {
    return aucell_openmp_enabled_c();
}
