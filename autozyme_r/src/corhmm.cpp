// [[Rcpp::depends(Rcpp)]]
#include <Rcpp.h>

extern "C" {
SEXP az_corhmm_eval_dev_c(SEXP s_ext, SEXP s_log_p, SEXP s_root_mode, SEXP s_root_p_num, SEXP s_order_test, SEXP s_lewis_asc_bias, SEXP s_n_threads);
SEXP az_corhmm_anc_scaled_c(SEXP s_ext, SEXP s_p_pos, SEXP s_root_mode, SEXP s_root_p_num, SEXP s_n_threads);
SEXP az_corhmm_ctx_create_c(SEXP s_nb_tip, SEXP s_nb_node, SEXP s_K, SEXP s_rate_cat, SEXP s_np, SEXP s_anc, SEXP s_des_off, SEXP s_des_node, SEXP s_des_uidx, SEXP s_des_blen, SEXP s_u_el, SEXP s_edge_parent, SEXP s_edge_child, SEXP s_rate_idx, SEXP s_liks_tip, SEXP s_u_tip_pat, SEXP s_tip_pat_id, SEXP s_node_fixed, SEXP s_set_fog, SEXP s_fog_vec, SEXP s_n_fog_uniq);
SEXP az_corhmm_anc_marginal_c(SEXP s_ext, SEXP s_p_pos, SEXP s_root_mode, SEXP s_root_p_num, SEXP s_get_tip_states, SEXP s_drop_mask, SEXP s_n_threads);
}

// [[Rcpp::export(rng = false)]]
SEXP az_corhmm_eval_dev(SEXP s_ext, SEXP s_log_p, SEXP s_root_mode, SEXP s_root_p_num, SEXP s_order_test, SEXP s_lewis_asc_bias, SEXP s_n_threads) {
    return az_corhmm_eval_dev_c(s_ext, s_log_p, s_root_mode, s_root_p_num, s_order_test, s_lewis_asc_bias, s_n_threads);
}

// [[Rcpp::export(rng = false)]]
SEXP az_corhmm_anc_scaled(SEXP s_ext, SEXP s_p_pos, SEXP s_root_mode, SEXP s_root_p_num, SEXP s_n_threads) {
    return az_corhmm_anc_scaled_c(s_ext, s_p_pos, s_root_mode, s_root_p_num, s_n_threads);
}

// [[Rcpp::export(rng = false)]]
SEXP az_corhmm_ctx_create(SEXP s_nb_tip, SEXP s_nb_node, SEXP s_K, SEXP s_rate_cat, SEXP s_np, SEXP s_anc, SEXP s_des_off, SEXP s_des_node, SEXP s_des_uidx, SEXP s_des_blen, SEXP s_u_el, SEXP s_edge_parent, SEXP s_edge_child, SEXP s_rate_idx, SEXP s_liks_tip, SEXP s_u_tip_pat, SEXP s_tip_pat_id, SEXP s_node_fixed, SEXP s_set_fog, SEXP s_fog_vec, SEXP s_n_fog_uniq) {
    return az_corhmm_ctx_create_c(s_nb_tip, s_nb_node, s_K, s_rate_cat, s_np, s_anc, s_des_off, s_des_node, s_des_uidx, s_des_blen, s_u_el, s_edge_parent, s_edge_child, s_rate_idx, s_liks_tip, s_u_tip_pat, s_tip_pat_id, s_node_fixed, s_set_fog, s_fog_vec, s_n_fog_uniq);
}

// [[Rcpp::export(rng = false)]]
SEXP az_corhmm_anc_marginal(SEXP s_ext, SEXP s_p_pos, SEXP s_root_mode, SEXP s_root_p_num, SEXP s_get_tip_states, SEXP s_drop_mask, SEXP s_n_threads) {
    return az_corhmm_anc_marginal_c(s_ext, s_p_pos, s_root_mode, s_root_p_num, s_get_tip_states, s_drop_mask, s_n_threads);
}
