// Thin Rcpp export glue for autozyme's `phytools_simmap` patch
// (C99 core in `src/phytools_simmap_core.c`).
//
// Exports the 8 compiled C99 entry points into autozyme's registered native
// routine table (`RcppExports.cpp` / `R_init_autozyme`) with `rng = false`:
//   - `fitMk` likelihood callbacks avoid per-evaluation GetRNGstate/PutRNGstate overhead;
//   - `az_phytools_simmap_batch_c` explicitly brackets its Gillespie rejection loop
//     with `GetRNGstate()` / `PutRNGstate()` (including around `R_CheckUserInterrupt()`
//     and `Rf_warning()`/`Rf_error()`).

// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>

extern "C" {
SEXP az_phytools_probe_symbols_c(SEXP s_blas_path, SEXP s_lapack_path);
SEXP az_phytools_extptr_is_null_c(SEXP s_ext);
SEXP az_phytools_fitmk_ctx_create_c(
    SEXP s_N, SEXP s_M, SEXP s_m, SEXP s_root_node0, SEXP s_pi_mode, SEXP s_pi_vec,
    SEXP s_parent_node0, SEXP s_edge_off, SEXP s_child_node0, SEXP s_edge_uidx0,
    SEXP s_u_el, SEXP s_tip_xx, SEXP s_rate_map0, SEXP s_mat_expo_sym
);
SEXP az_phytools_fitmk_eval_sym_Q_c(SEXP s_ctx, SEXP s_Q, SEXP s_ret_mode);
SEXP az_phytools_fitmk_eval_sym_p_c(SEXP s_ctx, SEXP s_p, SEXP s_ret_mode);
SEXP az_phytools_fitmk_eval_pstack_c(SEXP s_ctx, SEXP s_p_stack, SEXP s_ret_mode);
SEXP az_phytools_expm_batch_c(SEXP s_Q, SEXP s_u_el, SEXP s_mat_expo_sym);
SEXP az_phytools_simmap_batch_c(
    SEXP s_nsim, SEXP s_base_tree, SEXP s_N, SEXP s_M, SEXP s_m, SEXP s_root0,
    SEXP s_e1_0, SEXP s_e2_0, SEXP s_el, SEXP s_el_uidx0, SEXP s_root_edges0,
    SEXP s_child_off, SEXP s_child_edges0, SEXP s_P_stack, SEXP s_L,
    SEXP s_Q_obj, SEXP s_logL_obj, SEXP s_state_names, SEXP s_me_dimnames,
    SEXP s_tree_names_ext, SEXP s_simmap_class, SEXP s_order_attr,
    SEXP s_map_order_val, SEXP s_extra_attrs
);
}

// [[Rcpp::export(rng = false)]]
SEXP az_phytools_probe_symbols(SEXP s_blas_path, SEXP s_lapack_path) {
    return az_phytools_probe_symbols_c(s_blas_path, s_lapack_path);
}

// [[Rcpp::export(rng = false)]]
SEXP az_phytools_extptr_is_null(SEXP s_ext) {
    return az_phytools_extptr_is_null_c(s_ext);
}

// [[Rcpp::export(rng = false)]]
SEXP az_phytools_fitmk_ctx_create(
    SEXP s_N, SEXP s_M, SEXP s_m, SEXP s_root_node0, SEXP s_pi_mode, SEXP s_pi_vec,
    SEXP s_parent_node0, SEXP s_edge_off, SEXP s_child_node0, SEXP s_edge_uidx0,
    SEXP s_u_el, SEXP s_tip_xx, SEXP s_rate_map0, SEXP s_mat_expo_sym
) {
    return az_phytools_fitmk_ctx_create_c(
        s_N, s_M, s_m, s_root_node0, s_pi_mode, s_pi_vec,
        s_parent_node0, s_edge_off, s_child_node0, s_edge_uidx0,
        s_u_el, s_tip_xx, s_rate_map0, s_mat_expo_sym
    );
}

// [[Rcpp::export(rng = false)]]
SEXP az_phytools_fitmk_eval_sym_Q(SEXP s_ctx, SEXP s_Q, SEXP s_ret_mode) {
    return az_phytools_fitmk_eval_sym_Q_c(s_ctx, s_Q, s_ret_mode);
}

// [[Rcpp::export(rng = false)]]
SEXP az_phytools_fitmk_eval_sym_p(SEXP s_ctx, SEXP s_p, SEXP s_ret_mode) {
    return az_phytools_fitmk_eval_sym_p_c(s_ctx, s_p, s_ret_mode);
}

// [[Rcpp::export(rng = false)]]
SEXP az_phytools_fitmk_eval_pstack(SEXP s_ctx, SEXP s_p_stack, SEXP s_ret_mode) {
    return az_phytools_fitmk_eval_pstack_c(s_ctx, s_p_stack, s_ret_mode);
}

// [[Rcpp::export(rng = false)]]
SEXP az_phytools_expm_batch(SEXP s_Q, SEXP s_u_el, SEXP s_mat_expo_sym) {
    return az_phytools_expm_batch_c(s_Q, s_u_el, s_mat_expo_sym);
}

// [[Rcpp::export(rng = false)]]
SEXP az_phytools_simmap_batch(
    SEXP s_nsim, SEXP s_base_tree, SEXP s_N, SEXP s_M, SEXP s_m, SEXP s_root0,
    SEXP s_e1_0, SEXP s_e2_0, SEXP s_el, SEXP s_el_uidx0, SEXP s_root_edges0,
    SEXP s_child_off, SEXP s_child_edges0, SEXP s_P_stack, SEXP s_L,
    SEXP s_Q_obj, SEXP s_logL_obj, SEXP s_state_names, SEXP s_me_dimnames,
    SEXP s_tree_names_ext, SEXP s_simmap_class, SEXP s_order_attr,
    SEXP s_map_order_val, SEXP s_extra_attrs
) {
    return az_phytools_simmap_batch_c(
        s_nsim, s_base_tree, s_N, s_M, s_m, s_root0,
        s_e1_0, s_e2_0, s_el, s_el_uidx0, s_root_edges0,
        s_child_off, s_child_edges0, s_P_stack, s_L,
        s_Q_obj, s_logL_obj, s_state_names, s_me_dimnames,
        s_tree_names_ext, s_simmap_class, s_order_attr,
        s_map_order_val, s_extra_attrs
    );
}
