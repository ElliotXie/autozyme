// Thin Rcpp export glue for autozyme's ape_ace patch (C99 core in ape_ace_core.c).
//
// Exports the 6 compiled C99 entry points into autozyme's registered native
// routine table (RcppExports.cpp / R_init_autozyme) with rng = false so the
// hot `dev(p)` callback avoids per-evaluation GetRNGstate/PutRNGstate overhead.

// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>

extern "C" {
SEXP az_ace_probe_symbols_c(SEXP s_blas_path, SEXP s_lapack_path);
SEXP az_ace_ctx_create_c(
    SEXP s_nb_tip, SEXP s_nb_node, SEXP s_nl, SEXP s_np,
    SEXP s_e1, SEXP s_e2, SEXP s_el_uidx, SEXP s_unique_el,
    SEXP s_tip_state, SEXP s_deg_total, SEXP s_rate_map
);
SEXP az_ace_ctx_eval_sym_c(SEXP s_ctx, SEXP s_p, SEXP s_return_liks);
SEXP az_ace_ctx_eval_gen_c(SEXP s_ctx, SEXP s_p, SEXP s_return_liks);
SEXP az_ace_ctx_eval_pstack_c(SEXP s_ctx, SEXP s_p_stack, SEXP s_return_liks);
SEXP az_ace_reroot_joint_c(
    SEXP s_lik_anc, SEXP s_nb_tip, SEXP s_nb_node, SEXP s_nl,
    SEXP s_e1, SEXP s_e2, SEXP s_int_uidx, SEXP s_p_stack
);
}

// [[Rcpp::export(rng = false)]]
SEXP az_ace_probe_symbols(SEXP s_blas_path, SEXP s_lapack_path) {
    return az_ace_probe_symbols_c(s_blas_path, s_lapack_path);
}

// [[Rcpp::export(rng = false)]]
SEXP az_ace_ctx_create(
    SEXP s_nb_tip, SEXP s_nb_node, SEXP s_nl, SEXP s_np,
    SEXP s_e1, SEXP s_e2, SEXP s_el_uidx, SEXP s_unique_el,
    SEXP s_tip_state, SEXP s_deg_total, SEXP s_rate_map
) {
    return az_ace_ctx_create_c(
        s_nb_tip, s_nb_node, s_nl, s_np,
        s_e1, s_e2, s_el_uidx, s_unique_el,
        s_tip_state, s_deg_total, s_rate_map
    );
}

// [[Rcpp::export(rng = false)]]
SEXP az_ace_ctx_eval_sym(SEXP s_ctx, SEXP s_p, SEXP s_return_liks) {
    return az_ace_ctx_eval_sym_c(s_ctx, s_p, s_return_liks);
}

// [[Rcpp::export(rng = false)]]
SEXP az_ace_ctx_eval_gen(SEXP s_ctx, SEXP s_p, SEXP s_return_liks) {
    return az_ace_ctx_eval_gen_c(s_ctx, s_p, s_return_liks);
}

// [[Rcpp::export(rng = false)]]
SEXP az_ace_ctx_eval_pstack(SEXP s_ctx, SEXP s_p_stack, SEXP s_return_liks) {
    return az_ace_ctx_eval_pstack_c(s_ctx, s_p_stack, s_return_liks);
}

// [[Rcpp::export(rng = false)]]
SEXP az_ace_reroot_joint(
    SEXP s_lik_anc, SEXP s_nb_tip, SEXP s_nb_node, SEXP s_nl,
    SEXP s_e1, SEXP s_e2, SEXP s_int_uidx, SEXP s_p_stack
) {
    return az_ace_reroot_joint_c(
        s_lik_anc, s_nb_tip, s_nb_node, s_nl,
        s_e1, s_e2, s_int_uidx, s_p_stack
    );
}
