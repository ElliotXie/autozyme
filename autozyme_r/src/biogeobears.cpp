// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>

extern "C" SEXP az_biogeobears_calc_loglike_sp_c(
    SEXP R_Qmat, SEXP R_tip_condlikes, SEXP R_edge, SEXP R_edge_length,
    SEXP R_min_branchlength, SEXP R_include_null, SEXP R_has_clado, SEXP R_coo_anc,
    SEXP R_coo_left, SEXP R_coo_right, SEXP R_coo_wt, SEXP R_rsp_rowsums,
    SEXP R_probs_root, SEXP R_root_edge_length, SEXP R_fixnode, SEXP R_fixlikes,
    SEXP R_states_allowed, SEXP R_calc_ancprobs, SEXP R_return_mode, SEXP R_n_threads,
    SEXP R_use_float_clado, SEXP R_stratified);

// [[Rcpp::export(rng = false)]]
SEXP az_biogeobears_calc_loglike_sp(
    SEXP R_Qmat, SEXP R_tip_condlikes, SEXP R_edge, SEXP R_edge_length,
    SEXP R_min_branchlength, SEXP R_include_null, SEXP R_has_clado, SEXP R_coo_anc,
    SEXP R_coo_left, SEXP R_coo_right, SEXP R_coo_wt, SEXP R_rsp_rowsums,
    SEXP R_probs_root, SEXP R_root_edge_length, SEXP R_fixnode, SEXP R_fixlikes,
    SEXP R_states_allowed, SEXP R_calc_ancprobs, SEXP R_return_mode, SEXP R_n_threads,
    SEXP R_use_float_clado, SEXP R_stratified) {
    return az_biogeobears_calc_loglike_sp_c(
    R_Qmat, R_tip_condlikes, R_edge, R_edge_length,
    R_min_branchlength, R_include_null, R_has_clado, R_coo_anc,
    R_coo_left, R_coo_right, R_coo_wt, R_rsp_rowsums,
    R_probs_root, R_root_edge_length, R_fixnode, R_fixlikes,
    R_states_allowed, R_calc_ancprobs, R_return_mode, R_n_threads,
    R_use_float_clado, R_stratified);
}

extern "C" SEXP az_biogeobears_fill_qmat_c(
    SEXP R_S, SEXP R_src, SEXP R_dst, SEXP R_kind,
    SEXP R_afrom, SEXP R_ato, SEXP R_dmat, SEXP R_elist,
    SEXP R_amat, SEXP R_normalize);

// [[Rcpp::export(rng = false)]]
SEXP az_biogeobears_fill_qmat(
    SEXP R_S, SEXP R_src, SEXP R_dst, SEXP R_kind,
    SEXP R_afrom, SEXP R_ato, SEXP R_dmat, SEXP R_elist,
    SEXP R_amat, SEXP R_normalize) {
    return az_biogeobears_fill_qmat_c(
    R_S, R_src, R_dst, R_kind,
    R_afrom, R_ato, R_dmat, R_elist,
    R_amat, R_normalize);
}

extern "C" SEXP az_biogeobears_assemble_coo_c(
    SEXP R_n_clado, SEXP R_y_anc, SEXP R_y_l, SEXP R_y_r,
    SEXP R_y_w, SEXP R_y_scale, SEXP R_s_anc, SEXP R_s_l,
    SEXP R_s_r, SEXP R_s_w, SEXP R_s_scale, SEXP R_v_anc,
    SEXP R_v_l, SEXP R_v_r, SEXP R_v_w, SEXP R_v_scale,
    SEXP R_j_anc, SEXP R_j_l, SEXP R_j_r, SEXP R_j_w,
    SEXP R_j_scale);

// [[Rcpp::export(rng = false)]]
SEXP az_biogeobears_assemble_coo(
    SEXP R_n_clado, SEXP R_y_anc, SEXP R_y_l, SEXP R_y_r,
    SEXP R_y_w, SEXP R_y_scale, SEXP R_s_anc, SEXP R_s_l,
    SEXP R_s_r, SEXP R_s_w, SEXP R_s_scale, SEXP R_v_anc,
    SEXP R_v_l, SEXP R_v_r, SEXP R_v_w, SEXP R_v_scale,
    SEXP R_j_anc, SEXP R_j_l, SEXP R_j_r, SEXP R_j_w,
    SEXP R_j_scale) {
    return az_biogeobears_assemble_coo_c(
    R_n_clado, R_y_anc, R_y_l, R_y_r,
    R_y_w, R_y_scale, R_s_anc, R_s_l,
    R_s_r, R_s_w, R_s_scale, R_v_anc,
    R_v_l, R_v_r, R_v_w, R_v_scale,
    R_j_anc, R_j_l, R_j_r, R_j_w,
    R_j_scale);
}
