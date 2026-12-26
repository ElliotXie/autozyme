# Lifted from autozyme task `test_biogeobears`.
# BioGeoBEARS 1.1.4 (e7813b62), cladoRcpp 0.15.1. Dense, binary-tree
# DEC, DEC+J, DIVALIKE and BAYAREALIKE+J fits use cached transitions,
# linked parameters and native pruning with optional ancestral probabilities.
# Extended long doubles required. Marginals may differ at floating-point
# precision. Hooks, sparse/COO, state restrictions, empty speciation rows,
# unsupported cladogenesis, verbose diagnostics, nonfinite likelihoods
# and full active-root-edge likelihoods use upstream.
# zyme = FALSE, with_disabled(), AUTOZYME_DISABLE_NATIVE=1 and
# AUTOZYME_PORTABLE_KERNEL=0 bypass the acceleration.

if (requireNamespace("BioGeoBEARS", quietly = TRUE) &&
    requireNamespace("cladoRcpp", quietly = TRUE)) {
  ns <- asNamespace("BioGeoBEARS")
  imports <- parent.env(ns)
  orig_calc_loglike_sp <- ns$calc_loglike_sp
  orig_calc_linked <- ns$calc_linked_params_BioGeoBEARS_model_object
  orig_bears_optim_run <- ns$bears_optim_run
  orig_DEmat <- cladoRcpp::rcpp_states_list_to_DEmat

  dispatch <- function(fast, original) {
    force(fast)
    force(original)
    function(..., zyme = TRUE) {
      if (!isTRUE(zyme)) return(autozyme::with_disabled(original(...)))
      if (autozyme::is_disabled() ||
          !isTRUE(.Machine$longdouble.digits > .Machine$double.digits) ||
          .Machine$sizeof.pointer < 8L ||
          Sys.getenv("AUTOZYME_DISABLE_NATIVE") == "1" ||
          Sys.getenv("AUTOZYME_PORTABLE_KERNEL") == "0") return(original(...))
      fast(...)
    }
  }

  valid_ranges <- function(states, n) {
    is.list(states) && length(states) > 0L && all(vapply(states, function(x)
      is.numeric(x) && length(x) > 0L && all(is.finite(x)) &&
        all(x >= 0 & x < n & x == trunc(x)) && !is.unsorted(x, strictly = TRUE),
      logical(1)))
  }

  .az_bgb_state <- new.env(parent = emptyenv())
  .az_bgb_state$pw_cache   <- new.env(parent = emptyenv())
  .az_bgb_state$coo_cache  <- new.env(parent = emptyenv())
  .az_bgb_state$qtr_cache  <- new.env(parent = emptyenv())
  .az_bgb_state$expr_cache <- new.env(parent = emptyenv())
  .az_bgb_state$last_qtr   <- NULL
  .az_bgb_state$last_basis <- NULL
  .az_bgb_state$last_coo   <- NULL
  .az_bgb_state$last_pw    <- NULL
  .az_bgb_state$n_threads  <- 1L
  # Build & cache sparse Qmat transition table (with O(1) pointer fast-path)
  .get_q_transitions <- function(areas_list, states_list, include_null_range) {
    lq <- .az_bgb_state$last_qtr
    if (!is.null(lq) && identical(lq$areas_list, areas_list) &&
        identical(lq$states_list, states_list) && identical(lq$include_null_range, include_null_range)) {
      return(lq$res)
    }

    S <- length(states_list)
    n_areas <- length(areas_list)
    s_parts <- vapply(states_list, function(st) {
      if (length(st) == 1L && (is.na(st) || identical(st, "_") || st < 0L)) return("N")
      paste(as.integer(st), collapse = ",")
    }, character(1))
    key <- paste0(n_areas, "|", as.integer(include_null_range), "|", S, "|", paste(s_parts, collapse = ";"))
    if (nchar(key, type = "bytes") > 10000L) return(NULL)
    cached <- .az_bgb_state$qtr_cache[[key]]
    if (!is.null(cached)) {
      .az_bgb_state$last_qtr <- list(areas_list = areas_list, states_list = states_list,
                                     include_null_range = include_null_range, res = cached)
      return(cached)
    }

    is_null <- logical(S)
    st_int <- vector("list", S)
    st_map <- new.env(hash = TRUE, parent = emptyenv())
    null_idx <- -1L
    for (i in seq_len(S)) {
      v <- states_list[[i]]
      if (length(v) == 1L && (is.na(v) || identical(v, "_") || identical(v, "-") || as.integer(v) < 0L)) {
        is_null[i] <- TRUE; st_int[[i]] <- integer(0); null_idx <- i - 1L
      } else {
        iv <- sort(as.integer(v))
        st_int[[i]] <- iv
        assign(paste(iv, collapse = ","), i - 1L, envir = st_map)
      }
    }

    areas_int <- as.integer(areas_list)
    cap <- S * (n_areas + 2L) * 2L + 64L
    src_buf <- integer(cap); dst_buf <- integer(cap); knd_buf <- integer(cap)
    af_buf  <- integer(cap); at_buf  <- integer(cap)
    cnt <- 0L
    push_tr <- function(s0, d0, kd, af, at) {
      cnt <<- cnt + 1L
      if (cnt > cap) {
        cap <<- cap * 2L
        length(src_buf) <<- cap; length(dst_buf) <<- cap; length(knd_buf) <<- cap
        length(af_buf)  <<- cap; length(at_buf)  <<- cap
      }
      src_buf[cnt] <<- s0; dst_buf[cnt] <<- d0; knd_buf[cnt] <<- kd
      af_buf[cnt]  <<- af; at_buf[cnt]  <<- at
    }

    for (i in seq_len(S)) {
      if (is_null[i]) next
      sv <- st_int[[i]]; ns <- length(sv); s0 <- i - 1L
      for (a_to in areas_int) {
        if (!(a_to %in% sv)) {
          d0 <- get0(paste(sort(c(sv, a_to)), collapse = ","), envir = st_map, ifnotfound = -1L)
          if (d0 >= 0L) for (a_from in sv) push_tr(s0, d0, 0L, a_from, a_to)
        }
      }
      if (ns == 1L) {
        if (null_idx >= 0L) push_tr(s0, null_idx, 1L, sv[1L], 0L)
        for (a_to in areas_int) {
          if (a_to != sv[1L]) {
            d0 <- get0(as.character(a_to), envir = st_map, ifnotfound = -1L)
            if (d0 >= 0L) push_tr(s0, d0, 2L, sv[1L], a_to)
          }
        }
      } else {
        for (pos in seq_len(ns)) {
          d0 <- get0(paste(sv[-pos], collapse = ","), envir = st_map, ifnotfound = -1L)
          if (d0 >= 0L) push_tr(s0, d0, 1L, sv[pos], 0L)
        }
      }
    }

    res <- list(S = as.integer(S), src = src_buf[seq_len(cnt)], dst = dst_buf[seq_len(cnt)],
                kind = knd_buf[seq_len(cnt)], afrom = af_buf[seq_len(cnt)], ato = at_buf[seq_len(cnt)])
    if (length(ls(.az_bgb_state$qtr_cache)) > 64L) rm(list = ls(.az_bgb_state$qtr_cache), envir = .az_bgb_state$qtr_cache)
    assign(key, res, envir = .az_bgb_state$qtr_cache)
    .az_bgb_state$last_qtr <- list(areas_list = areas_list, states_list = states_list,
                                   include_null_range = include_null_range, res = res)
    res
  }

  # Build & cache 4-component linear COO cladogenesis basis (with O(1) fast-path)
  .get_coo_basis <- function(spPmat_inputs, numstates_clado, include_null_range) {
    dmat <- spPmat_inputs$dmat
    # Single-stratum multiplier files arrive as numeric data frames.
    if (is.data.frame(dmat)) dmat <- as.matrix(dmat)
    mx_s <- as.numeric(spPmat_inputs$maxent01s_param)
    mx_v <- as.numeric(spPmat_inputs$maxent01v_param)
    mx_j <- as.numeric(spPmat_inputs$maxent01j_param)
    mx_y <- as.numeric(spPmat_inputs$maxent01y_param)
    raw_l <- spPmat_inputs$l

    lb <- .az_bgb_state$last_basis
    if (!is.null(lb) && lb$n_clado == numstates_clado && lb$inc_null == include_null_range &&
        lb$mx_s == mx_s && lb$mx_v == mx_v && lb$mx_j == mx_j && lb$mx_y == mx_y &&
        identical(lb$raw_l, raw_l) && identical(lb$dmat, dmat)) {
      return(lb$basis)
    }

    l <- raw_l
    l[l == "_"] <- NULL; l[l == "-"] <- NULL; l[l == "-1"] <- NULL
    l_sig <- paste(vapply(l, function(x) paste(as.integer(x), collapse = ","), character(1)), collapse = ";")
    d_sig <- paste(c(dim(dmat), sprintf("%.17g", as.numeric(dmat))), collapse = ",")
    key <- sprintf("%d|%d|%.17g|%.17g|%.17g|%.17g|%s|%s",
                   numstates_clado, as.integer(include_null_range),
                   mx_s, mx_v, mx_j, mx_y, d_sig, l_sig)

    if (nchar(key, type = "bytes") > 10000L) return(NULL)
    cached <- .az_bgb_state$coo_cache[[key]]
    if (!is.null(cached)) {
      .az_bgb_state$last_basis <- list(n_clado = numstates_clado, inc_null = include_null_range,
                                       mx_s = mx_s, mx_v = mx_v, mx_j = mx_j, mx_y = mx_y,
                                       raw_l = raw_l, dmat = dmat, basis = cached)
      return(cached)
    }

    numareas <- max(vapply(l, length, integer(1)), na.rm = TRUE)
    maxent01s <- BioGeoBEARS::relative_probabilities_of_subsets(max_numareas = numareas, maxent_constraint_01 = mx_s, NA_val = 0)
    maxent01v <- BioGeoBEARS::relative_probabilities_of_vicariants(max_numareas = numareas, maxent_constraint_01v = mx_v, NA_val = 0)
    maxent01j <- BioGeoBEARS::relative_probabilities_of_subsets(max_numareas = numareas, maxent_constraint_01 = mx_j, NA_val = 0)
    maxent01y <- BioGeoBEARS::relative_probabilities_of_subsets(max_numareas = numareas, maxent_constraint_01 = mx_y, NA_val = 0)

    maxprob <- matrix(pmax(maxent01s, maxent01v, maxent01j, maxent01y, na.rm = TRUE),
                      nrow = nrow(maxent01s), ncol = ncol(maxent01s))
    maxprob[maxprob > 0] <- 1; maxprob[maxprob <= 0] <- 0
    max_minsize <- apply(maxprob, 1L, BioGeoBEARS::maxsize)

    ones <- rep(1.0, numstates_clado)
    # Ask cladoRcpp for the source cell of each split, including mirrored
    # splits. Small integer cell indices survive its float conversion exactly.
    cells <- function(m) {
      m[m != 0] <- which(m != 0)
      m
    }
    # For jumps retain the float distance average independently of maxent.
    jump_mask <- 1.0 * (maxent01j != 0)
    call_one <- function(sv, vv, jv, yv) {
      coo <- cladoRcpp::rcpp_calc_anclikes_sp_COOweights_faster(
        Rcpp_leftprobs = ones, Rcpp_rightprobs = ones, l = l,
        s = sv, v = vv, j = jv, y = yv, dmat = dmat,
        maxent01s = cells(maxent01s), maxent01v = cells(maxent01v),
        maxent01j = jump_mask, maxent01y = cells(maxent01y),
        max_minsize_as_function_of_ancsize = max_minsize,
        printmat = FALSE, m = NULL, m_null_range = include_null_range, jts_matrix = NULL
      )
      a <- as.integer(coo[[1L]])
      left <- as.integer(coo[[2L]])
      right <- as.integer(coo[[3L]])
      if (jv != 0) {
        # One child inherits the ancestor, the other is the founder.
        founder <- ifelse(left == a, right, left)
        sizes <- lengths(l)
        prob <- maxent01j[cbind(sizes[a + 1L], sizes[founder + 1L])]
        wt <- c(prob, as.double(coo[[4L]]))
      } else {
        m <- if (sv != 0) maxent01s else if (vv != 0) maxent01v else maxent01y
        wt <- m[as.integer(coo[[4L]])]
      }
      list(anc = a, left = left, right = right, wt = wt)
    }

    basis <- list(
      id = key,
      y = call_one(0.0, 0.0, 0.0, 1.0),
      s = call_one(1.0, 0.0, 0.0, 0.0),
      v = call_one(0.0, 1.0, 0.0, 0.0),
      j = call_one(0.0, 0.0, 1.0, 0.0)
    )
    if (length(ls(.az_bgb_state$coo_cache)) > 64L) rm(list = ls(.az_bgb_state$coo_cache), envir = .az_bgb_state$coo_cache)
    assign(key, basis, envir = .az_bgb_state$coo_cache)
    .az_bgb_state$last_basis <- list(n_clado = numstates_clado, inc_null = include_null_range,
                                     mx_s = mx_s, mx_v = mx_v, mx_j = mx_j, mx_y = mx_y,
                                     raw_l = raw_l, dmat = dmat, basis = basis)
    basis
  }

  .assemble_coo_from_basis <- function(basis, s, v, j, y, numstates_clado) {
    lc <- .az_bgb_state$last_coo
    if (!is.null(lc) && identical(lc$id, basis$id) &&
        lc$s == s && lc$v == v && lc$j == j && lc$y == y && lc$n_clado == numstates_clado) {
      return(lc$coo)
    }

    out <- az_biogeobears_assemble_coo(
      as.integer(numstates_clado),
      basis$y$anc, basis$y$left, basis$y$right, basis$y$wt, as.double(y),
      basis$s$anc, basis$s$left, basis$s$right, basis$s$wt, as.double(s),
      basis$v$anc, basis$v$left, basis$v$right, basis$v$wt, as.double(v),
      basis$j$anc, basis$j$left, basis$j$right, basis$j$wt, as.double(j)
    )
    coo <- list(anc = out[[1L]], left = out[[2L]], right = out[[3L]], wt = out[[4L]], rowsums = out[[5L]])
    .az_bgb_state$last_coo <- list(id = basis$id, s = s, v = v, j = j, y = y, n_clado = numstates_clado, coo = coo)
    coo
  }

  # Cache pruningwise edge permutation index per tree topology (with O(1) pointer fast-path)
  .get_pruningwise_order <- function(phy) {
    lp <- .az_bgb_state$last_pw
    input_order <- attr(phy, "order", exact = TRUE)
    if (!is.null(lp) && identical(lp$orig_edge, phy$edge) && identical(lp$order, input_order)) return(lp)

    ne <- nrow(phy$edge); nt <- length(phy$tip.label)
    e1 <- phy$edge[, 1L]; e2 <- phy$edge[, 2L]
    sig <- sprintf("%d|%d|%d|%d|%.0f|%.0f", nt, phy$Nnode, ne, e1[1L],
                   sum(as.numeric(e1) * seq_len(ne)), sum(as.numeric(e2) * seq_len(ne)))
    cached <- .az_bgb_state$pw_cache[[sig]]
    if (!is.null(cached) && identical(cached$orig_edge, phy$edge) && identical(cached$order, input_order)) {
      .az_bgb_state$last_pw <- cached
      return(cached)
    }
    # ape's pruningwise indices refer to a cladewise intermediate. Each
    # non-root node identifies one incoming edge in the original tree.
    pw_edge <- ape::reorder.phylo(phy, order = "pruningwise")$edge
    storage.mode(pw_edge) <- "integer"
    ord <- match(pw_edge[, 2L], e2)
    if (anyNA(ord) || anyDuplicated(ord)) stop("Invalid tree edge permutation")
    entry <- list(orig_edge = phy$edge, order = input_order, ord = ord, pw_edge = pw_edge)
    if (length(ls(.az_bgb_state$pw_cache)) > 32L) rm(list = ls(.az_bgb_state$pw_cache), envir = .az_bgb_state$pw_cache)
    assign(sig, entry, envir = .az_bgb_state$pw_cache)
    .az_bgb_state$last_pw <- entry
    entry
  }

  # Fast cached-expression linked-parameter evaluator (eliminates gregexpr + parse per eval)
  fast_calc_linked <- function(BioGeoBEARS_model_object, update_init = FALSE) {
    pt <- BioGeoBEARS_model_object@params_table
    types <- pt$type
    if (!is.character(types) || anyNA(types) ||
        any(!grepl("^[[:alnum:]_.+*/() -]+$", types))) {
      return(orig_calc_linked(BioGeoBEARS_model_object, update_init))
    }
    linked_idx <- which(types != "free" & types != "fixed")
    if (length(linked_idx) == 0L) return(BioGeoBEARS_model_object)

    est <- pt$est
    rnames <- rownames(pt)
    env <- as.environment(stats::setNames(as.list(est), rnames))
    parent.env(env) <- baseenv()

    u_types <- unique(types[linked_idx])
    for (lt in u_types) {
      expr <- .az_bgb_state$expr_cache[[lt]]
      if (is.null(expr)) {
        expr <- tryCatch(parse(text = lt), error = function(e) NULL)
        if (is.null(expr)) return(orig_calc_linked(BioGeoBEARS_model_object, update_init = update_init))
        assign(lt, expr, envir = .az_bgb_state$expr_cache)
      }
      newval <- tryCatch(eval(expr, envir = env), error = function(e) NULL)
      if (is.null(newval)) return(orig_calc_linked(BioGeoBEARS_model_object, update_init = update_init))
      hit <- which(types == lt)
      est[hit] <- newval
      for (h in hit) assign(rnames[h], newval, envir = env)
      if (isTRUE(update_init)) pt$init[hit] <- newval
    }
    pt$est <- est
    if (isTRUE(update_init)) pt$init <- est
    BioGeoBEARS_model_object@params_table <- pt
    BioGeoBEARS_model_object
  }

  # Use native threads for dense unstratified fits without an existing cluster.
  fast_bears_optim_run <- function(BioGeoBEARS_run_object = BioGeoBEARS::define_BioGeoBEARS_run(),
                                   skip_optim = FALSE, skip_optim_option = "return_loglike") {
    old_nt <- .az_bgb_state$n_threads
    on.exit({ .az_bgb_state$n_threads <- old_nt }, add = TRUE)
    nc <- BioGeoBEARS_run_object$num_cores_to_use
    cl_open <- BioGeoBEARS_run_object$cluster_already_open
    non_strat <- !is.numeric(BioGeoBEARS_run_object$timeperiods)
    fs <- BioGeoBEARS_run_object$force_sparse
    dense_ok <- isFALSE(fs) || (isTRUE(is.na(fs)) && !is.null(BioGeoBEARS_run_object$states_list) &&
                                length(BioGeoBEARS_run_object$states_list) <= 128L)
    if (non_strat && dense_ok && is.numeric(nc) && length(nc) == 1L &&
        is.finite(nc) && nc > 1L && nc <= .Machine$integer.max && nc == trunc(nc) &&
        (is.null(cl_open) || (is.logical(cl_open) && isFALSE(cl_open)))) {
      .az_bgb_state$n_threads <- as.integer(nc)
      BioGeoBEARS_run_object$num_cores_to_use <- 1L
    }
    orig_bears_optim_run(BioGeoBEARS_run_object = BioGeoBEARS_run_object,
                         skip_optim = skip_optim, skip_optim_option = skip_optim_option)
  }

  fast_DEmat <- function(areas_list, states_list, dmat, elist, amat = NULL,
                         include_null_range = TRUE, normalize_TF = TRUE,
                         makeCOO_TF = FALSE, min_precision = 1e-26) {
    n <- length(areas_list)
    ranges <- if (isTRUE(include_null_range)) states_list[-1L] else states_list
    if (!isFALSE(makeCOO_TF) || !is.logical(normalize_TF) || length(normalize_TF) != 1L ||
        length(states_list) * (as.double(n) + 2) * 2 + 64 > .Machine$integer.max ||
        is.na(normalize_TF) || !is.matrix(dmat) || !is.numeric(dmat) ||
        !is.numeric(areas_list) || n < 1L || !identical(dim(dmat), c(n, n)) ||
        !isTRUE(all(areas_list == seq_len(n) - 1L)) ||
        !is.numeric(elist) || length(elist) != n ||
        (!is.null(amat) && (!is.numeric(amat) || !identical(dim(amat), dim(dmat)))) ||
        !(isTRUE(include_null_range) || isFALSE(include_null_range)) || !length(states_list) ||
        (isTRUE(include_null_range) && !isTRUE(states_list[[1L]] %in% c(NA, "_", "-", "-1"))) ||
        !valid_ranges(ranges, n) || anyDuplicated(ranges) || length(states_list) > 46340L) {
      return(orig_DEmat(areas_list = areas_list, states_list = states_list, dmat = dmat,
                        elist = elist, amat = amat, include_null_range = include_null_range,
                        normalize_TF = normalize_TF, makeCOO_TF = makeCOO_TF, min_precision = min_precision))
    }
    if (is.null(amat)) amat <- matrix(0.0, nrow = nrow(dmat), ncol = ncol(dmat))
    tr_tab <- .get_q_transitions(areas_list, states_list, include_null_range)
    if (is.null(tr_tab)) return(orig_DEmat(areas_list, states_list, dmat, elist, amat,
                                          include_null_range, normalize_TF, makeCOO_TF, min_precision))
    storage.mode(dmat) <- "double"; storage.mode(amat) <- "double"
    az_biogeobears_fill_qmat(
      tr_tab$S, tr_tab$src, tr_tab$dst, tr_tab$kind,
      tr_tab$afrom, tr_tab$ato, dmat, as.double(elist), amat, as.integer(isTRUE(normalize_TF)))
  }

  fast_calc_loglike_sp <- function(
      tip_condlikes_of_data_on_each_state, phy, Qmat, spPmat = NULL,
      min_branchlength = 0.000001, return_what = "loglike",
      probs_of_states_at_root = NULL, rootedge = FALSE, sparse = FALSE,
      printlevel = 0, use_cpp = TRUE, input_is_COO = FALSE, spPmat_inputs = NULL,
      cppSpMethod = 3, cluster_already_open = NULL, calc_ancprobs = FALSE,
      include_null_range = TRUE, fixnode = NULL, fixlikes = NULL,
      stratified = FALSE, states_allowed_TF = NULL, m = NULL, jts_matrix = NULL,
      BioGeoBEARS_model_object = NULL, on_NaN_error = NULL) {

    fallback <- function() {
      return(orig_calc_loglike_sp(
        tip_condlikes_of_data_on_each_state = tip_condlikes_of_data_on_each_state,
        phy = phy, Qmat = Qmat, spPmat = spPmat, min_branchlength = min_branchlength,
        return_what = return_what, probs_of_states_at_root = probs_of_states_at_root,
        rootedge = rootedge, sparse = sparse, printlevel = printlevel, use_cpp = use_cpp,
        input_is_COO = input_is_COO, spPmat_inputs = spPmat_inputs, cppSpMethod = cppSpMethod,
        cluster_already_open = cluster_already_open, calc_ancprobs = calc_ancprobs,
        include_null_range = include_null_range, fixnode = fixnode, fixlikes = fixlikes,
        stratified = stratified, states_allowed_TF = states_allowed_TF, m = m,
        jts_matrix = jts_matrix, BioGeoBEARS_model_object = BioGeoBEARS_model_object,
        on_NaN_error = on_NaN_error
      ))
    }
    if (!inherits(phy, "phylo") || !is.matrix(phy$edge)) return(fallback())
    if (!is.null(fixnode) && (!is.numeric(fixnode) || !all(is.finite(fixnode)) ||
        any(fixnode != trunc(fixnode) | fixnode < 1 | fixnode > nrow(phy$edge) + 1L) ||
        !is.numeric(fixlikes) || !all(is.finite(fixlikes)))) return(fallback())
    if (!is.matrix(Qmat) || !is.numeric(Qmat) || nrow(Qmat) != ncol(Qmat) ||
        nrow(Qmat) < 1L || nrow(Qmat) > 46340L || !all(is.finite(Qmat)) ||
        !is.numeric(tip_condlikes_of_data_on_each_state) ||
        !all(is.finite(tip_condlikes_of_data_on_each_state)) ||
        ncol(phy$edge) != 2L ||
        !is.numeric(phy$edge) || !all(is.finite(phy$edge)) ||
        any(phy$edge != trunc(phy$edge)) || any(phy$edge < 1 | phy$edge > nrow(phy$edge) + 1) ||
        anyDuplicated(phy$edge[, 2L]) || !is.numeric(phy$edge.length) ||
        length(phy$edge.length) != nrow(phy$edge) || !all(is.finite(phy$edge.length)) ||
        (!is.null(states_allowed_TF) && !isTRUE(all(states_allowed_TF))) || !isFALSE(sparse) || !isFALSE(input_is_COO) ||
        !isTRUE(cppSpMethod == 3) || !isTRUE(printlevel == 0)) return(fallback())

    ntips <- length(phy$tip.label)
    eligible <- (
      isTRUE(use_cpp) && is.null(m) && is.null(jts_matrix) &&
      is.matrix(tip_condlikes_of_data_on_each_state) &&
      (is.null(spPmat_inputs) || length(spPmat_inputs$l) + as.integer(isTRUE(include_null_range)) ==
         ncol(tip_condlikes_of_data_on_each_state)) &&
      nrow(tip_condlikes_of_data_on_each_state) == length(phy$tip.label) &&
      (is.null(fixnode) || length(fixlikes) == length(fixnode) * ncol(Qmat)) &&
      (is.null(probs_of_states_at_root) || length(probs_of_states_at_root) == ncol(Qmat)) &&
      (is.null(states_allowed_TF) || length(states_allowed_TF) == ncol(Qmat)) &&
      (is.null(spPmat) || !is.null(spPmat_inputs)) &&
      (return_what %in% c("loglike", "nodelikes", "rootprobs", "all")) &&
      ntips >= 2L && phy$Nnode == ntips - 1L &&
      all(phy$edge[, 1L] > ntips) && !any(phy$edge[, 2L] == ntips + 1L) &&
      all(tabulate(phy$edge[, 1L] - ntips, nbins = ntips - 1L) == 2L) &&
      # Hooks multiply in double precision. Even last-bit shifts can redirect bobyqa.
      # Check current lengths before either likelihood or ancestral dispatch.
      isTRUE(min(phy$edge.length) >= min_branchlength) &&
      (nrow(phy$edge) == 2L * as.integer(phy$Nnode))
    )
    has_re <- isTRUE(rootedge) && !is.null(phy$root.edge) && is.finite(phy$root.edge) && (phy$root.edge > 0)
    if (has_re && (isTRUE(calc_ancprobs) || return_what == "all")) eligible <- FALSE
    if (isTRUE(calc_ancprobs) && (is.null(spPmat_inputs) || return_what != "all")) eligible <- FALSE

    if (!isTRUE(eligible)) return(fallback())

    fixnode_i <- NULL; fixlikes_m <- NULL
    if (!is.null(fixnode)) {
      if (is.null(dim(fixlikes)) && length(fixnode) == 1L) {
        fixnode_i <- as.integer(fixnode); fixlikes_m <- matrix(as.double(fixlikes), nrow = 1L)
      } else if (!is.null(dim(fixlikes)) && nrow(fixlikes) == length(fixnode)) {
        if (!all(order(fixnode) == seq_along(fixnode))) {
          stop("ERROR in calc_loglike_sp(): Multiple nodes in 'fixnode' MUST be sorted in increasing order.")
        }
        fixnode_i <- as.integer(fixnode); fixlikes_m <- matrix(as.double(fixlikes), nrow = length(fixnode))
      } else {
        stop("ERROR: fixnode/fixlikes dimensions mismatch.")
      }
    }

    S <- ncol(tip_condlikes_of_data_on_each_state)
    if (ncol(Qmat) != S || nrow(Qmat) != S) return(fallback())

    pw <- tryCatch(.get_pruningwise_order(phy), error = function(e) NULL)
    if (is.null(pw) || length(pw$ord) != nrow(phy$edge) ||
        !all(pw$pw_edge == phy$edge[pw$ord, , drop = FALSE])) return(fallback())
    pw_el <- as.double(phy$edge.length[pw$ord])
    odd <- seq.int(1L, nrow(pw$pw_edge), 2L)
    incoming <- match(pw$pw_edge[, 1L], pw$pw_edge[, 2L], nomatch = nrow(pw$pw_edge) + 1L)
    if (any(incoming <= seq_len(nrow(pw$pw_edge)))) return(fallback())
    if (any(pw$pw_edge[odd, 1L] != pw$pw_edge[odd + 1L, 1L]) ||
        any(pw$pw_edge[, 1L] == pw$pw_edge[, 2L])) return(fallback())

    has_clado <- !is.null(spPmat_inputs)
    coo_anc <- integer(0); coo_left <- integer(0); coo_right <- integer(0)
    coo_wt  <- numeric(0); rsp_rowsums <- numeric(0)
    if (has_clado) {
      numstates_clado <- S - (if (isTRUE(include_null_range)) 1L else 0L)
      dm <- spPmat_inputs$dmat
      if (is.data.frame(dm)) dm <- as.matrix(dm)
      if (!is.matrix(dm) || !is.numeric(dm) || nrow(dm) != ncol(dm) ||
          !all(is.finite(dm)) || !valid_ranges(spPmat_inputs$l, nrow(dm))) return(fallback())
      fields <- c("s", "v", "j", "y", "maxent01s_param", "maxent01v_param",
                  "maxent01j_param", "maxent01y_param")
      if (!all(vapply(spPmat_inputs[fields], function(x)
          is.numeric(x) && length(x) == 1L && is.finite(x) && x >= 0, logical(1)))) return(fallback())
      basis <- .get_coo_basis(spPmat_inputs, numstates_clado, isTRUE(include_null_range))
      if (is.null(basis)) return(fallback())
      coo <- .assemble_coo_from_basis(
        basis, as.numeric(spPmat_inputs$s), as.numeric(spPmat_inputs$v),
        as.numeric(spPmat_inputs$j), as.numeric(spPmat_inputs$y), numstates_clado
      )
      coo_anc <- coo$anc; coo_left <- coo$left; coo_right <- coo$right
      coo_wt  <- coo$wt;  rsp_rowsums <- coo$rowsums
      if (any(!is.finite(rsp_rowsums) | rsp_rowsums <= 0)) return(fallback())
    }

    storage.mode(Qmat) <- "double"
    storage.mode(tip_condlikes_of_data_on_each_state) <- "double"
    probs_root_d <- if (is.null(probs_of_states_at_root)) NULL else as.double(probs_of_states_at_root)
    states_al_l  <- if (is.null(states_allowed_TF)) NULL else as.logical(states_allowed_TF)
    re_len <- if (has_re) as.double(phy$root.edge) else 0.0
    ret_mode <- if (return_what == "all") 2L else if (return_what == "nodelikes") 1L else 0L

    nt <- .az_bgb_state$n_threads
    if (!is.null(cluster_already_open) && is.list(cluster_already_open) && length(cluster_already_open) > 1L) {
      nt <- max(nt, as.integer(length(cluster_already_open)))
    }

    res <- az_biogeobears_calc_loglike_sp(
      Qmat, tip_condlikes_of_data_on_each_state, pw$pw_edge, pw_el,
      as.double(min_branchlength), as.integer(isTRUE(include_null_range)),
      as.integer(has_clado),
      coo_anc, coo_left, coo_right, coo_wt, rsp_rowsums,
      probs_root_d, re_len,
      fixnode_i, fixlikes_m, states_al_l,
      as.integer(isTRUE(calc_ancprobs)), as.integer(ret_mode), as.integer(nt),
      1L, as.integer(isTRUE(stratified))
    )

    # Let upstream diagnose impossible histories and populate undefined cells.
    if (is.list(res)) {
      if (!is.finite(res$total_loglikelihood)) return(fallback())
    } else if (any(!is.finite(res))) return(fallback())
    res
  }

  # Only replace the imported transition builder used by BioGeoBEARS.
  builder <- "rcpp_states_list_to_DEmat"
  on_activate <- function() {
    if (exists(builder, imports, inherits = FALSE)) {
      .az_bgb_state$import <- imports[[builder]]
      .rebind(imports, builder, dispatch(fast_DEmat, .az_bgb_state$import))
    }
  }
  on_deactivate <- function() {
    if (!is.null(.az_bgb_state$import)) .rebind(imports, builder, .az_bgb_state$import)
  }

  make_base_run <- function(trfn, geogfn, max_range_size, include_null_range, threads, cl) {
    r <- BioGeoBEARS::define_BioGeoBEARS_run()
    r$trfn <- trfn
    r$geogfn <- geogfn
    r$max_range_size <- as.integer(max_range_size)
    r$min_branchlength <- 0.000001
    r$include_null_range <- isTRUE(include_null_range)
    r$on_NaN_error <- -1e50
    r$speedup <- TRUE
    r$use_optimx <- TRUE
    r$num_cores_to_use <- as.integer(threads)
    if (!is.null(cl)) {
      r$cluster_already_open <- cl
    }
    r$force_sparse <- FALSE
    r$print_optim <- FALSE
    r$printlevel <- 0
    r$return_condlikes_table <- TRUE
    r$calc_TTL_loglike_from_condlikes_table <- TRUE
    r$calc_ancprobs <- TRUE
    r <- BioGeoBEARS::readfiles_BioGeoBEARS_run(r)
    r
  }

  configure_model <- function(r, model_name) {
    pt <- r$BioGeoBEARS_model_object@params_table
    if (model_name == "DEC") {
      # Default BioGeoBEARS model is DEC (d, e free; j=0 fixed)
    } else if (model_name == "DEC_J") {
      pt["j", "type"] <- "free"
      pt["j", "init"] <- 0.0001
      pt["j", "est"]  <- 0.0001
    } else if (model_name == "DIVALIKE") {
      pt["s", "type"] <- "fixed"; pt["s", "init"] <- 0.0; pt["s", "est"] <- 0.0
      pt["ysv", "type"] <- "2-j"
      pt["ys", "type"]  <- "ysv*1/2"
      pt["y", "type"]   <- "ysv*1/2"
      pt["v", "type"]   <- "ysv*1/2"
      pt["mx01v", "type"] <- "fixed"; pt["mx01v", "init"] <- 0.5; pt["mx01v", "est"] <- 0.5
    } else if (model_name == "BAYAREALIKE_J") {
      pt["s", "type"] <- "fixed"; pt["s", "init"] <- 0.0; pt["s", "est"] <- 0.0
      pt["v", "type"] <- "fixed"; pt["v", "init"] <- 0.0; pt["v", "est"] <- 0.0
      pt["j", "type"] <- "free";  pt["j", "init"] <- 0.0001; pt["j", "est"] <- 0.0001
      pt["j", "max"]  <- 0.99999
      pt["ysv", "type"] <- "1-j"
      pt["ys", "type"]  <- "ysv*1/1"
      pt["y", "type"]   <- "1-j"
      pt["mx01y", "type"] <- "fixed"; pt["mx01y", "init"] <- 0.9999; pt["mx01y", "est"] <- 0.9999
    } else {
      stop("Unknown model: ", model_name)
    }
    r$BioGeoBEARS_model_object@params_table <- pt
    r <- BioGeoBEARS::fix_BioGeoBEARS_params_minmax(BioGeoBEARS_run_object = r)
    r
  }

  pack_res <- function(res) {
    pt <- res$outputs@params_table
    list(
      class_res = class(res),
      slot_names = sort(names(res)),
      total_loglikelihood = as.numeric(res$total_loglikelihood),
      d = as.numeric(pt["d", "est"]),
      e = as.numeric(pt["e", "est"]),
      j = as.numeric(pt["j", "est"]),
      computed_likelihoods_at_each_node = as.numeric(res$computed_likelihoods_at_each_node),
      condlikes = unname(as.matrix(res$condlikes_of_each_state)),
      downpass_bot = unname(as.matrix(res$relative_probs_of_each_state_at_branch_bottom_below_node_DOWNPASS)),
      uppass_top = unname(as.matrix(res$relative_probs_of_each_state_at_branch_top_AT_node_UPPASS)),
      uppass_bot = unname(as.matrix(res$relative_probs_of_each_state_at_branch_bottom_below_node_UPPASS)),
      downpass = unname(as.matrix(res$relative_probs_of_each_state_at_branch_top_AT_node_DOWNPASS)),
      marg_top = unname(as.matrix(res$ML_marginal_prob_each_state_at_branch_top_AT_node)),
      marg_bot = unname(as.matrix(res$ML_marginal_prob_each_state_at_branch_bottom_below_node)),
      root_probs = as.numeric(res$relative_probs_of_each_state_at_bottom_of_root_branch)
    )
  }


  smoke_load <- function(task_dir, tier) {
    suppressPackageStartupMessages({
      library(ape)
      library(parallel)
      library(optimx)
      library(rexpokit)
      library(cladoRcpp)
      library(BioGeoBEARS)
    })
    task <- yaml::read_yaml(file.path(task_dir, "task.yaml"), fileEncoding = "UTF-8")
    ds <- Filter(function(x) identical(x$tier, tier), task$datasets)
    inp <- readRDS(resolve_dataset_path(task_dir, ds[[1L]]$path))
    trfn <- tempfile(fileext = ".newick")
    geogfn <- tempfile(fileext = ".data")
    writeLines(inp$newick_text, trfn)
    writeLines(inp$geog_text, geogfn)
    threads <- as.integer(Sys.getenv("ZYME_THREADS", as.character(task$baseline_threads[[1L]])))
    models <- c("DEC", "DEC_J", "DIVALIKE", "BAYAREALIKE_J")
    stats::setNames(lapply(models, function(model) {
      r <- make_base_run(trfn, geogfn, inp$max_range_size, inp$include_null_range, threads, NULL)
      configure_model(r, model)
    }), models)
  }

  smoke_call <- function(inputs) {
    lapply(inputs, function(r) {
      invisible(utils::capture.output(fit <- BioGeoBEARS::bears_optim_run(r)))
      fit
    })
  }

  smoke_save <- function(result, dir, tier = "small", ...) {
    saveRDS(lapply(result, pack_res), file.path(dir, "biogeobears_eval.rds"))
  }

  register_patch(
    name = "biogeobears",
    upstream = "BioGeoBEARS",
    targets = list(
      bears_optim_run = dispatch(fast_bears_optim_run, orig_bears_optim_run),
      calc_loglike_sp = dispatch(fast_calc_loglike_sp, orig_calc_loglike_sp),
      calc_loglike_sp_prebyte = dispatch(fast_calc_loglike_sp, ns$calc_loglike_sp_prebyte),
      calc_linked_params_BioGeoBEARS_model_object = dispatch(fast_calc_linked, orig_calc_linked)
    ),
    on_activate = on_activate,
    on_deactivate = on_deactivate,
    smoke = list(load = smoke_load, call = smoke_call, save = smoke_save),
    tested_against = "BioGeoBEARS 1.1.4",
    tested_upstream_versions = list(BioGeoBEARS = "1.1.4")
  )
}
