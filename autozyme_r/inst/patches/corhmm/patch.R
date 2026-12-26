# Lifted from autozyme task `test_corhmm`.
# corHMM 2.10.5 (3c4b1c75). Single-core likelihood pruning and marginal
# or scaled reconstruction reuse a C workspace. RTMB, parallel restarts,
# joint reconstruction, likelihood extraction and fog with tip reconstruction
# retain upstream execution for those stages. Disconnected or directional
# transition graphs and unsupported layouts use R. Flat likelihoods can
# amplify floating point differences into different rates and posteriors.
# Compare sensitive fits with zyme = FALSE. Timings and call metadata vary.

if (requireNamespace("corHMM", quietly = TRUE) &&
    !identical(as.character(getNamespaceVersion("corHMM")), "2.10.5")) {
  message("Skipping corhmm activation. This patch requires corHMM 2.10.5 (GitHub), found ",
          getNamespaceVersion("corHMM"), ".")
} else if (isNamespaceLoaded("corHMM") &&
    all(c("CorData", "matching") %in%
        names(formals(asNamespace("corHMM")$rate.cat.set.corHMM.JDB)))) {
  ns <- asNamespace("corHMM")
  orig_corHMM <- ns$corHMM
  orig_ancRECON <- ns$ancRECON
  corProcessData_fn   <- get("corProcessData", envir = ns)
  match_tree_data_fn  <- get("match.tree.data", envir = ns)
  rate_cat_set_fn     <- get("rate.cat.set.corHMM.JDB", envir = ns)
  getInfoPerNode_fn   <- get("getInfoPerNode", envir = ns)

  native_kernels_disabled <- function() {
    is_disabled() || isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE"))) ||
      identical(Sys.getenv("AUTOZYME_PORTABLE_KERNEL"), "0")
  }

  get_threads <- function() {
    n <- suppressWarnings(as.integer(Sys.getenv("ZYME_THREADS")))
    if (is.na(n) || n < 1L) 1L else n
  }

  # Require a connected transition graph with bidirectional support.
  # One-way chains can have nearly defective eigensystems. Disconnected
  # observations may have zero likelihood even if rounding hides it.
  .supported_rates <- function(rate, np, K) {
    if (!is.matrix(rate) || !is.numeric(rate) || !all(dim(rate) == K) ||
        !is.finite(np) || np < 1 || np > K * K || any(!is.finite(rate)) ||
        any(rate != trunc(rate) | rate < 1 | rate > np + 1)) return(FALSE)
    links <- rate <= np
    if (any(diag(links)) || any(links != t(links))) return(FALSE)
    seen <- seq_len(K) == 1L
    while (!all(seen)) {
      more <- seen | colSums(links[seen, , drop = FALSE]) > 0
      if (all(more == seen)) return(FALSE)
      seen <- more
    }
    TRUE
  }

  .build_corhmm_ctx <- function(phy, liks, rate, rate.cat, np,
                                set.fog = FALSE, fog.vec = NULL) {
    nb.tip  <- length(phy$tip.label)
    nb.node <- phy$Nnode
    K       <- ncol(liks)
    total <- as.double(nb.tip) + nb.node
    if (!is.matrix(liks) || !is.numeric(liks) || any(!is.finite(liks)) ||
        !is.numeric(phy$edge.length) || length(rate.cat) != 1L ||
        !isTRUE(nb.node >= 1 && nb.node == trunc(nb.node) && nb.tip >= 1 &&
                K >= 2 && K <= 16383 && total * K <= .Machine$integer.max &&
                nrow(liks) == total && rate.cat >= 1 && rate.cat == trunc(rate.cat) &&
                K %% rate.cat == 0) ||
        !.supported_rates(rate, np, K) ||
        !is.matrix(phy$edge) || !is.numeric(phy$edge) ||
        !all(dim(phy$edge) == c(total - 1, 2)) ||
        any(!is.finite(phy$edge) | phy$edge != trunc(phy$edge)) ||
        length(phy$edge.length) != total - 1) return(NULL)
    edge1   <- as.integer(phy$edge[, 1L])
    edge2   <- as.integer(phy$edge[, 2L])
    el      <- as.double(phy$edge.length)

    anc <- unique(edge1)
    n_anc <- length(anc)
    if (n_anc != nb.node || anyNA(edge1) || anyNA(edge2) ||
        any(edge1 <= nb.tip | edge1 > total) ||
        any(edge2 < 1 | edge2 > total | edge2 == nb.tip + 1L) ||
        anyDuplicated(edge2) || any(!is.finite(el) | el <= 0)) return(NULL)
    internal <- edge2 > nb.tip
    if (any(match(edge2[internal], anc) >= match(edge1[internal], anc))) return(NULL)

    # CSR descendant grouping in pruningwise anc order
    des_list <- split(seq_along(edge1), factor(match(edge1, anc), levels = seq_len(n_anc)))
    deg <- lengths(des_list)
    des_off <- c(0L, cumsum(as.integer(deg)))
    edge_order <- unlist(des_list, use.names = FALSE)

    des_node <- as.integer(edge2[edge_order] - 1L)
    des_blen <- as.double(el[edge_order])

    # Deduplicate unique branch lengths
    u_el <- unique(des_blen)
    des_uidx <- as.integer(match(des_blen, u_el) - 1L)

    # Map rate (1..np, np+1 -> 0) to 0-based (-1 for zero/diagonal)
    rate_int <- as.integer(rate)
    rate_idx <- ifelse(is.na(rate_int) | rate_int > np, -1L, rate_int - 1L)

    # Tip likelihood matrix & deduplicated tip patterns
    liks_tip <- matrix(as.double(liks[seq_len(nb.tip), , drop = FALSE]), nrow = nb.tip, ncol = K)
    pat_keys <- apply(liks_tip, 1L, paste, collapse = ",")
    u_keys   <- unique(pat_keys)
    tip_pat_id <- as.integer(match(pat_keys, u_keys) - 1L)
    first_idx  <- match(u_keys, pat_keys)
    u_tip_pat  <- matrix(as.double(liks_tip[first_idx, , drop = FALSE]),
                         nrow = length(first_idx), ncol = K)
    if (any(u_tip_pat[tip_pat_id + 1L, , drop = FALSE] != liks_tip)) return(NULL)

    # Fixed node labels
    node_fixed <- rep.int(-1L, nb.node)
    if (!is.null(phy$node.label)) {
      # R indexes by name for character labels. Only encode numeric state indices.
      labels <- phy$node.label
      if (!is.numeric(labels) || length(labels) != nb.node || !is.null(dim(labels))) return(NULL)
      known <- !is.na(labels)
      idx <- labels[known]
      if (any(!is.finite(idx) | idx != trunc(idx) | idx < 1 | idx > K %/% rate.cat)) return(NULL)
      node_fixed[known] <- as.integer(idx) - 1L
    }

    # Tip fog mapping
    n_fog_uniq <- 0L
    fog_idx0 <- rep.int(-1L, K)
    if (isTRUE(set.fog) && !is.null(fog.vec)) {
      if (length(fog.vec) != K) return(NULL)
      n_fog_uniq <- as.integer(length(unique(fog.vec)))
      fv_i <- as.integer(fog.vec) - 1L
      fv_i[is.na(fv_i) | fv_i < 0L | fv_i >= n_fog_uniq] <- -1L
      fog_idx0 <- as.integer(fv_i)
    }

    # Ensure R has loaded its own LAPACK before binding the Windows DLLs.
    if (.Platform$OS.type == "windows") La_version()
    az_corhmm_ctx_create(
      as.integer(nb.tip),
      as.integer(nb.node),
      as.integer(K),
      as.integer(rate.cat),
      as.integer(np),
      as.integer(anc - 1L),
      as.integer(des_off),
      as.integer(des_node),
      as.integer(des_uidx),
      as.double(des_blen),
      as.double(u_el),
      as.integer(edge1 - 1L),
      as.integer(edge2 - 1L),
      as.integer(rate_idx),
      liks_tip,
      u_tip_pat,
      tip_pat_id,
      as.integer(node_fixed),
      as.integer(if (isTRUE(set.fog)) 1L else 0L),
      as.integer(fog_idx0),
      as.integer(n_fog_uniq)
    )
  }

  .encode_root_p <- function(root.p, K) {
    if (is.null(root.p)) {
      return(list(mode = 0L, num = numeric(0)))
    }
    if (is.character(root.p)) {
      if (length(root.p) != 1L || !root.p %in% c("yang", "maddfitz")) return(NULL)
      if (identical(root.p[1L], "yang")) {
        return(list(mode = 1L, num = numeric(0)))
      }
      return(list(mode = 2L, num = numeric(0)))
    }
    if (is.numeric(root.p)) {
      rp <- as.double(root.p)
      # Upstream normalizes before recycling. Keep the original prior on the fit.
      if (any(!is.finite(rp) | rp < 0) || !length(rp) || K %% length(rp) != 0L) return(NULL)
      if (length(rp) != K) rp <- rep_len(rp, K)
      return(list(mode = 3L, num = rp))
    }
    NULL
  }

  fast_ancRECON <- function(phy, data, p, method = c("joint", "marginal", "scaled"),
                            rate.cat, ntraits = NULL, rate.mat = NULL, model = "ARD",
                            root.p = NULL, get.likelihood = FALSE, get.tip.states = FALSE,
                            tip.fog = NULL, get.info = FALSE, collapse = TRUE, zyme = TRUE) {
    # Fast C99 path for marginal & scaled without get.likelihood / tip.fog brute-force quirk
    meth <- if (length(method) > 1L) method[1L] else method
    can_fast <- (
      isTRUE(zyme) && !native_kernels_disabled() &&
      is.numeric(p) && all(is.finite(p) & p >= 0) &&
      meth %in% c("marginal", "scaled") &&
      !isTRUE(get.likelihood) &&
      (is.null(tip.fog) || !isTRUE(get.tip.states))
    )
    if (!can_fast) {
      return(orig_ancRECON(phy = phy, data = data, p = p, method = method,
                           rate.cat = rate.cat, ntraits = ntraits, rate.mat = rate.mat,
                           model = model, root.p = root.p, get.likelihood = get.likelihood,
                           get.tip.states = get.tip.states, tip.fog = tip.fog,
                           get.info = get.info, collapse = collapse))
    }

    root.p_input <- root.p
    if (!is.null(root.p) && !is.character(root.p)) {
      root.p <- root.p / sum(root.p)
    }
    if (is.null(rate.cat)) rate.cat <- 1L

    input.data <- data
    corData <- corProcessData_fn(data, collapse = collapse)
    dat2 <- corData$corData
    matching <- match_tree_data_fn(phy, dat2)
    dat2 <- matching$data
    phy2 <- matching$phy
    phy2$edge.length[phy2$edge.length <= 1e-5] <- 1e-5

    nb.tip  <- length(phy2$tip.label)
    nb.node <- phy2$Nnode
    drop.states <- integer(0)

    if (is.null(rate.mat)) {
      msf <- rate_cat_set_fn(phy = phy2, data = input.data, rate.cat = rate.cat,
                             ntraits = ntraits, model = model, rate.mat = NULL,
                             collapse = collapse, CorData = corData, matching = matching)
      rate.mat2 <- msf$index.matrix
      rate <- msf$rate
    } else {
      msf <- rate_cat_set_fn(phy = phy2, data = input.data, rate.cat = rate.cat,
                             ntraits = ntraits, model = model, rate.mat = rate.mat,
                             collapse = collapse, CorData = corData, matching = matching)
      rate <- rate.mat
      col.sums <- which(colSums(rate.mat, na.rm = TRUE) == 0)
      row.sums <- which(rowSums(rate.mat, na.rm = TRUE) == 0)
      drop.states <- col.sums[which(col.sums == row.sums)]
      if (length(drop.states) > 0L) {
        msf$liks[, drop.states] <- 0
      }
      rate[is.na(rate)] <- max(rate, na.rm = TRUE) + 1L
      rate.mat2 <- rate.mat
    }

    if (!is.null(tip.fog) && sum(tip.fog) != 0) {
      tf <- tip.fog
      if (length(tf) == 1L) tf <- rep(tf, ncol(msf$Q))
      # Upstream indexes only the first K entries. Fixed fog may already span K.
      K <- ncol(msf$liks)
      if (length(tf) < K) tf <- rep(tf, rate.cat)
      if (length(tf) < K) {
        # Partially shared estimates can leave missing entries in upstream.
        return(orig_ancRECON(phy, data, p, method, rate.cat, ntraits, rate.mat,
                             model, root.p_input, get.likelihood, get.tip.states,
                             tip.fog, get.info, collapse))
      }
      tf <- tf[seq_len(K)]
      msf$liks <- get("applyTipFog", envir = ns)(
        msf$liks, nb.tip, tf, if (rate.cat > 1L) rate.cat else 1L
      )
    }

    liks <- msf$liks
    if (length(drop.states) > 0L) liks[, drop.states] <- 0
    K <- ncol(liks)
    n.par <- max(rate, na.rm = TRUE) - 1L
    if (!isTRUE(length(p) == n.par)) {
      return(orig_ancRECON(phy, data, p, method, rate.cat, ntraits, rate.mat,
                           model, root.p_input, get.likelihood, get.tip.states,
                           tip.fog, get.info, collapse))
    }

    p_pos <- as.double(p)
    p_pos[p_pos == 0] <- exp(-21)
    phy2 <- stats::reorder(phy2, "pruningwise")

    rp_enc <- .encode_root_p(root.p, K)
    if (is.null(rp_enc)) {
      return(orig_ancRECON(phy = phy, data = data, p = p, method = method,
                           rate.cat = rate.cat, ntraits = ntraits, rate.mat = rate.mat,
                           model = model, root.p = root.p_input, get.likelihood = get.likelihood,
                           get.tip.states = get.tip.states, tip.fog = tip.fog,
                           get.info = get.info, collapse = collapse))
    }

    ctx <- .build_corhmm_ctx(phy2, liks, rate, rate.cat, n.par,
                             set.fog = FALSE, fog.vec = NULL)
    if (is.null(ctx)) {
      return(orig_ancRECON(phy = phy, data = data, p = p, method = method,
                           rate.cat = rate.cat, ntraits = ntraits, rate.mat = rate.mat,
                           model = model, root.p = root.p_input, get.likelihood = get.likelihood,
                           get.tip.states = get.tip.states, tip.fog = tip.fog,
                           get.info = get.info, collapse = collapse))
    }

    n_thr <- as.integer(max(1L, get_threads()))
    if (meth == "marginal") {
      drop_mask <- integer(K)
      if (length(drop.states) > 0L) drop_mask[drop.states] <- 1L
      res <- az_corhmm_anc_marginal(ctx, p_pos, rp_enc$mode, rp_enc$num,
                   as.integer(if (isTRUE(get.tip.states)) 1L else 0L),
                   drop_mask, n_thr)
    } else {
      res <- az_corhmm_anc_scaled(ctx, p_pos, rp_enc$mode, rp_enc$num, n_thr)
    }

    if (is.null(res)) {
      return(orig_ancRECON(phy = phy, data = data, p = p, method = method,
                           rate.cat = rate.cat, ntraits = ntraits, rate.mat = rate.mat,
                           model = model, root.p = root.p_input, get.likelihood = get.likelihood,
                           get.tip.states = get.tip.states, tip.fog = tip.fog,
                           get.info = get.info, collapse = collapse))
    }

    tip_mat  <- res[[2L]]
    node_mat <- res[[1L]]
    if (is.matrix(node_mat) && nrow(node_mat) == 1L) {
      node_mat <- as.numeric(node_mat[1L, ])
    }
    if (is.matrix(tip_mat) && nrow(tip_mat) == 1L) {
      tip_mat <- as.numeric(tip_mat[1L, ])
    }
    obj <- list(
      lik.tip.states  = tip_mat,
      lik.anc.states  = node_mat,
      info.anc.states = NULL
    )
    if (meth == "marginal" && isTRUE(get.info)) {
      Q_mat <- msf$Q
      Q_mat[] <- c(p_pos, 0)[rate]
      diag(Q_mat) <- -rowSums(Q_mat)
      obj$info.anc.states <- getInfoPerNode_fn(obj$lik.anc.states, Q_mat)
    }
    obj
  }

  fast_corHMM <- function(phy, data, rate.cat, rate.mat = NULL, model = "ARD",
                          node.states = "marginal", fixed.nodes = FALSE, p = NULL,
                          root.p = "yang", tip.fog = NULL, ip = NULL, fog.ip = 0.01,
                          nstarts = 0, n.cores = 1, get.tip.states = FALSE,
                          lewis.asc.bias = FALSE, collapse = TRUE,
                          lower.bound = 1e-9, upper.bound = 100, opts = NULL,
                          return.devfun = FALSE, use_RTMB = FALSE, verbose = TRUE, zyme = TRUE) {
    call <- match.call()

    # Portable fallback & RTMB opt-in path delegate directly to unmodified upstream
    if (!isTRUE(zyme) || native_kernels_disabled() || !isTRUE(n.cores == 1) ||
        (!is.null(p) && (!is.numeric(p) || any(!is.finite(p) | p < 0))) || isTRUE(use_RTMB) ||
        (lewis.asc.bias && is.null(root.p)) ||
        (!is.null(tip.fog) && sum(tip.fog) >= 1 && (!is.null(ip) || !is.null(p)))) {
      res <- with_disabled(orig_corHMM(phy = phy, data = data, rate.cat = rate.cat, rate.mat = rate.mat,
                         model = model, node.states = node.states, fixed.nodes = fixed.nodes,
                         p = p, root.p = root.p, tip.fog = tip.fog, ip = ip, fog.ip = fog.ip,
                         nstarts = nstarts, n.cores = n.cores, get.tip.states = get.tip.states,
                         lewis.asc.bias = lewis.asc.bias, collapse = collapse,
                         lower.bound = lower.bound, upper.bound = upper.bound, opts = opts,
                         return.devfun = return.devfun, use_RTMB = use_RTMB, verbose = verbose))
      call$zyme <- NULL
      res$call <- call
      return(res)
    }

    input_rate_mat_states <- NULL
    if (!is.null(rate.mat)) {
      input_rate_mat_states <- colnames(rate.mat)
    }

    if (is.null(node.states)) {
      obj <- NULL
      obj$loglik <- NULL
      obj$diagnostic <- paste("No model for ancestral states selected.  Please pass one of the following to corHMM command for parameter 'node.states': joint, marginal, scaled, or none.")
      return(obj)
    } else {
      valid.models <- c("joint", "marginal", "scaled", "none")
      if (!any(valid.models == node.states)) {
        obj <- NULL
        obj$loglik <- NULL
        obj$diagnostic <- paste("'", node.states, "' is not valid for ancestral state reconstruction method.  Please pass one of the following to corHMM command for parameter 'node.states': joint, marginal, scaled, or none.", sep = "")
        return(obj)
      }
      if (length(node.states) > 1L) {
        node.states <- "marginal"
        message("No model selected for 'node.states'. Will perform marginal ancestral state estimation.\n")
      }
    }

    if (fixed.nodes == FALSE) {
      if (!is.null(phy$node.label)) {
        phy$node.label <- NULL
        message("You specified 'fixed.nodes=FALSE' but included a phy object with node labels. These node labels have been removed.\n")
      }
    }

    if (!inherits(data, "data.frame")) {
      data <- as.data.frame(data)
      message("Input data is required to be of class 'data.frame' - converting now.")
    }

    if (!is.null(root.p)) {
      if (!is.character(root.p)) {
        root.p <- root.p / sum(root.p)
      }
    }

    input.data <- data
    CorData <- corProcessData_fn(data, collapse = collapse)
    data.legend <- data <- CorData$corData

    if (length(grep("&", CorData$corData[, 2L])) > 0L) {
      non_and_chars <- as.numeric(CorData$corData[, 2L][-grep("&", CorData$corData[, 2L])])
      and_chars <- as.numeric(unlist(strsplit(CorData$corData[, 2L][grep("&", CorData$corData[, 2L])], "&")))
      nObs <- max(c(non_and_chars, and_chars))
    } else {
      nObs <- max(as.numeric(CorData$corData[, 2L]))
    }

    matching <- match_tree_data_fn(phy, data)
    data <- matching$data
    phy <- matching$phy

    if (nlevels(as.factor(data[, 1L])) <= 1L && !is.null(p)) {
      obj <- NULL
      obj$loglik <- NULL
      obj$diagnostic <- paste("Character is invariant. Analysis stopped.", sep = "")
      return(obj)
    } else {
      lvls <- as.factor(data[, 1L])
      if (nlevels(lvls) == 2L && length(which(lvls == "?")) > 0L) {
        obj <- NULL
        obj$loglik <- NULL
        obj$diagnostic <- paste("Character is invariant. Analysis stopped.", sep = "")
        return(obj)
      }
    }

    if (any(phy$edge.length <= .Machine$double.eps)) {
      warning(paste0("Branch lengths of 0 detected. Adding ", sqrt(.Machine$double.eps)), immediate. = TRUE)
      phy$edge.length <- phy$edge.length + sqrt(.Machine$double.eps)
    }

    data.sort <- data.frame(data[, 2L], data[, 2L], row.names = data[, 1L])
    data.sort <- data.sort[phy$tip.label, ]
    counts <- table(data.sort[, 1L])
    levels <- levels(as.factor(data.sort[, 1L]))

    if (upper.bound < lower.bound) {
      message("Your upper bound is smaller than your lower bound.\n")
    }
    lb <- log(lower.bound)
    ub <- log(upper.bound)
    order.test <- TRUE
    set.fog <- FALSE

    nb.tip  <- length(phy$tip.label)
    nb.node <- phy$Nnode

    model.set.final <- rate_cat_set_fn(phy = phy, data = input.data, rate.cat = rate.cat,
                                       ntraits = nObs, model = model, rate.mat = rate.mat,
                                       collapse = collapse, CorData = CorData, matching = matching)
    phy <- stats::reorder(phy, "pruningwise")

    if (!is.null(rate.mat)) {
      order.test <- FALSE
      rate.mat[rate.mat == 0] <- NA
      rate <- rate.mat
      model.set.final$np <- max(rate, na.rm = TRUE)
      rate[is.na(rate)] <- max(rate, na.rm = TRUE) + 1L
      model.set.final$rate <- rate
      model.set.final$index.matrix <- rate.mat
      model.set.final$Q <- matrix(0, dim(rate.mat)[1L], dim(rate.mat)[2L])
      col.sums <- which(colSums(rate.mat, na.rm = TRUE) == 0)
      row.sums <- which(rowSums(rate.mat, na.rm = TRUE) == 0)
      drop.states <- col.sums[which(col.sums == row.sums)]
      if (length(drop.states) > 0L) {
        model.set.final$liks[, drop.states] <- 0
      }
    }

    if (collapse) {
      StateNames <- gsub("_", "|", CorData$ObservedTraits)
    } else {
      StateNames <- gsub("_", "|", CorData$PossibleTraits)
    }
    print_counts <- rep(0, length(StateNames))
    if (length(grep("&", names(counts))) > 0L) {
      counts <- counts[-grep("&", names(counts))]
    }
    if (verbose == TRUE) {
      print_counts[as.numeric(names(counts))] <- counts
      message("State distribution in data:\n")
      message("States:", StateNames, "\n", sep = "\t")
      message("Counts:", print_counts, "\n", sep = "\t")
    }

    lower <- rep(lb, model.set.final$np)
    upper <- rep(ub, model.set.final$np)

    if (!is.null(tip.fog)) {
      if (sum(tip.fog) < 1) {
        if (length(tip.fog) == 1L) {
          tip.fog <- rep(tip.fog, length(StateNames))
        }
        if (rate.cat > 1L) {
          tip.fog <- rep(tip.fog, rate.cat)
          model.set.final$liks <- get("applyTipFog", envir = ns)(model.set.final$liks, nb.tip, tip.fog, rate.cat)
        } else {
          model.set.final$liks <- get("applyTipFog", envir = ns)(model.set.final$liks, nb.tip, tip.fog, 1L)
        }
        set.fog <- FALSE
      } else {
        if (rate.cat > 1L) {
          tip.fog <- rep(tip.fog, rate.cat)
          model.set.final$fog.vec <- tip.fog
        } else {
          model.set.final$fog.vec <- tip.fog
        }
        set.fog <- TRUE
      }
    }

    K <- ncol(model.set.final$liks)
    rp_enc <- .encode_root_p(root.p, K)
    # Lewis sums over the original prior and observed states, not K entries.
    if (lewis.asc.bias && is.numeric(root.p) && length(root.p) != K) rp_enc <- NULL
    ctx <- if (!is.null(rp_enc)) {
      .build_corhmm_ctx(phy, model.set.final$liks, model.set.final$rate,
                        rate.cat, model.set.final$np, set.fog = set.fog,
                        fog.vec = model.set.final$fog.vec)
    } else {
      NULL
    }

    n_thr <- as.integer(max(1L, get_threads()))
    use_c_dev <- !is.null(ctx)
    if (use_c_dev) {
      rp_mode_i  <- rp_enc$mode
      rp_num_d   <- rp_enc$num
      ord_i      <- as.integer(if (isTRUE(order.test)) 1L else 0L)
      lew_i      <- as.integer(if (isTRUE(lewis.asc.bias)) 1L else 0L)
      eval_dev_c <- function(p_arg) {
        az_corhmm_eval_dev(ctx, p_arg, rp_mode_i, rp_num_d, ord_i, lew_i, n_thr)
      }
    }

    if (is.null(opts)) {
      opts <- list("algorithm" = "NLOPT_LN_SBPLX", "maxeval" = "1000000", "ftol_rel" = .Machine$double.eps^0.5)
    }

    if (!is.null(p)) {
      if (verbose == TRUE) {
        message("Calculating likelihood from a set of fixed parameters", "\n")
      }
      out <- NULL
      est.pars <- log(p)
      if (use_c_dev) {
        out$objective <- eval_dev_c(est.pars)
      } else {
        out$objective <- with(model.set.final,
                              get("dev.corhmm", envir = ns)(
                                est.pars, phy = phy, liks = liks, Q = Q, rate = rate,
                                root.p = root.p, rate.cat = rate.cat, order.test = order.test,
                                lewis.asc.bias = lewis.asc.bias, set.fog = set.fog,
                                fog.vec = model.set.final$fog.vec
                              ))
      }
      loglik <- -out$objective
      est.pars <- exp(est.pars)
      if (set.fog) {
        fog.est <- est.pars[1:length(unique(model.set.final$fog.vec))]
        est.pars <- est.pars[-c(1:length(unique(model.set.final$fog.vec)))]
      } else {
        fog.est <- if (is.numeric(tip.fog)) tip.fog else NULL
      }
    } else {
      if (is.null(ip)) {
        if (verbose == TRUE) {
          message("Beginning thorough optimization search -- performing", nstarts, "random restarts", "\n")
        }
        taxa.missing.data.drop <- which(is.na(data.sort[, 1L]))
        if (length(taxa.missing.data.drop) != 0L) {
          dat <- as.matrix(data.sort)
          dat.red <- dat[-taxa.missing.data.drop, ]
          phy.red <- ape::drop.tip(phy, taxa.missing.data.drop)
          dat.red <- phangorn::phyDat(dat.red, type = "USER", levels = levels)
          phy.tmp <- ape::multi2di(phy.red)
          par.score <- phangorn::parsimony(phy.tmp, dat.red, method = "fitch") / 2
        } else {
          dat <- as.matrix(data.sort)
          dat <- phangorn::phyDat(dat, type = "USER", levels = levels)
          phy.tmp <- ape::multi2di(phy)
          par.score <- phangorn::parsimony(phy.tmp, dat, method = "fitch") / 2
        }
        tl <- sum(phy$edge.length)
        mean.change <- par.score / tl

        restart_seq <- 1:nstarts
        n_fog_u <- if (set.fog) length(unique(model.set.final$fog.vec)) else 0L
        lower_r <- if (set.fog) c(rep(lb, n_fog_u), lower) else lower
        upper_r <- if (set.fog) c(rep(log(0.50), n_fog_u), upper) else upper

        # Draw inside each restart.
        draw_one_start <- function(dummy_i) {
          if (mean.change == 0) {
            starts <- rep(0.01 + exp(lb), model.set.final$np)
          } else {
            starts <- sort(stats::rexp(model.set.final$np, 1 / mean.change), decreasing = TRUE)
          }
          if (set.fog) {
            starts <- c(rep(fog.ip, n_fog_u), starts)
          }
          starts[starts < exp(lb)] <- exp(lb)
          starts[starts > exp(ub)] <- exp(lb)
          starts
        }

        run_one_restart <- function(starts) {
          if (use_c_dev) {
            opt_out <- nloptr::nloptr(
              x0 = log(starts), eval_f = eval_dev_c,
              lb = lower_r, ub = upper_r, opts = opts
            )
          } else {
            opt_out <- nloptr::nloptr(
              x0 = log(starts), eval_f = get("dev.corhmm", envir = ns),
              lb = lower_r, ub = upper_r, opts = opts,
              phy = phy, liks = model.set.final$liks, Q = model.set.final$Q,
              rate = model.set.final$rate, root.p = root.p, rate.cat = rate.cat,
              order.test = order.test, lewis.asc.bias = lewis.asc.bias,
              set.fog = set.fog, fog.vec = model.set.final$fog.vec
            )
          }
          tmp <- matrix(NA_real_, 1L, ncol = 1L + model.set.final$np + n_fog_u)
          tmp[, 1L] <- opt_out$objective
          tmp[, 2L:(1L + model.set.final$np + n_fog_u)] <- opt_out$solution
          tmp
        }

        restart <- function(i) run_one_restart(draw_one_start(i))
        opt.time <- system.time({
          restart.set <- lapply(restart_seq, restart)
        }, gcFirst = FALSE)

        best.fit <- which.min(unlist(lapply(restart.set, function(x) x[1L])))
        out <- list()
        out$opt.time <- opt.time
        out$objective <- unlist(restart.set[[best.fit]][, 1L])
        out$solution <- unlist(restart.set[[best.fit]][, 2L:(model.set.final$np + 1L + n_fog_u)])
        loglik <- -out$objective
        est.pars <- exp(out$solution)
        if (set.fog == TRUE) {
          fog.est <- est.pars[1:n_fog_u]
          est.pars <- est.pars[-c(1:n_fog_u)]
        } else {
          fog.est <- if (is.numeric(tip.fog)) tip.fog else NULL
        }
      } else {
        if (verbose == TRUE) {
          message("Beginning subplex optimization routine -- Starting value(s):", ip, "\n")
        }
        ip_use <- ip
        lower_r <- lower
        upper_r <- upper
        if (set.fog == TRUE) {
          n_fog_u <- length(unique(model.set.final$fog.vec))
          ip_use <- c(rep(0.01, n_fog_u), rep(ip_use, length.out = model.set.final$np))
          lower_r <- c(rep(lb, n_fog_u), lower_r)
          upper_r <- c(rep(log(0.50), n_fog_u), upper_r)
          x0_vec <- log(ip_use)
        } else {
          x0_vec <- rep(log(ip_use), length.out = model.set.final$np)
        }
        if (use_c_dev) {
          out <- nloptr::nloptr(x0 = x0_vec, eval_f = eval_dev_c,
                                lb = lower_r, ub = upper_r, opts = opts)
        } else {
          out <- nloptr::nloptr(x0 = x0_vec, eval_f = get("dev.corhmm", envir = ns),
                                lb = lower_r, ub = upper_r, opts = opts,
                                phy = phy, liks = model.set.final$liks, Q = model.set.final$Q,
                                rate = model.set.final$rate, root.p = root.p, rate.cat = rate.cat,
                                order.test = order.test, lewis.asc.bias = lewis.asc.bias,
                                set.fog = set.fog, fog.vec = model.set.final$fog.vec)
        }
        loglik <- -out$objective
        est.pars <- exp(out$solution)
        if (set.fog == TRUE) {
          n_fog_u <- length(unique(model.set.final$fog.vec))
          fog.est <- est.pars[1:n_fog_u]
          est.pars <- est.pars[-c(1:n_fog_u)]
        } else {
          fog.est <- if (is.numeric(tip.fog)) tip.fog else NULL
        }
      }
    }

    args.list <- list(phy = phy, liks = model.set.final$liks,
                      Q = model.set.final$Q, rate = model.set.final$rate,
                      root.p = root.p, rate.cat = rate.cat,
                      order.test = order.test, lewis.asc.bias = lewis.asc.bias)

    if (node.states != "none" && verbose == TRUE) {
      message("Finished. Inferring ancestral states using", node.states, "reconstruction.", "\n")
    }

    if (node.states == "marginal" || node.states == "scaled") {
      lik.anc <- fast_ancRECON(phy, input.data, est.pars, method = node.states,
                               rate.cat = rate.cat, rate.mat = rate.mat,
                               ntraits = NULL, root.p = root.p, model = model,
                               get.tip.states = get.tip.states, tip.fog = fog.est,
                               collapse = collapse)
      pr <- apply(lik.anc$lik.anc.states, 1L, which.max)
      phy$node.label <- pr
      tip.states <- lik.anc$lik.tip.states
      row.names(tip.states) <- phy$tip.label
    } else if (node.states == "joint") {
      lik.anc <- fast_ancRECON(phy, input.data, est.pars, method = node.states,
                               rate.cat = rate.cat, rate.mat = rate.mat,
                               ntraits = NULL, root.p = root.p, model = model,
                               get.tip.states = get.tip.states, tip.fog = fog.est,
                               collapse = collapse)
      phy$node.label <- lik.anc$lik.anc.states
      tip.states <- lik.anc$lik.tip.states
    } else {
      lik.anc <- list(lik.tip.states = NA, lik.anc.states = NA, info.anc.states = NA)
      phy$node.label <- NA
      tip.states <- NA
    }

    solution <- matrix(est.pars[model.set.final$index.matrix], dim(model.set.final$index.matrix))
    if (collapse) {
      StateNames <- rep(gsub("_", "|", CorData$ObservedTraits), rate.cat)
      RCNames <- rep(paste("R", 1:rate.cat, sep = ""), each = length(CorData$ObservedTraits))
    } else {
      StateNames <- rep(gsub("_", "|", CorData$PossibleTraits), rate.cat)
      RCNames <- rep(paste("R", 1:rate.cat, sep = ""), each = length(CorData$PossibleTraits))
    }
    if (rate.cat > 1L) {
      StateNames <- paste(RCNames, StateNames)
    }
    try({ rownames(solution) <- colnames(solution) <- StateNames })

    if (set.fog == TRUE) {
      tip.fog.probs <- numeric(length(model.set.final$fog.vec))
      tip.fog.probs[] <- c(fog.est, 0)[model.set.final$fog.vec]
      names(tip.fog.probs) <- StateNames
      model.set.final$np <- model.set.final$np + length(unique(model.set.final$fog.vec))
      AIC  <- -2 * loglik + 2 * model.set.final$np
      AICc <- -2 * loglik + (2 * model.set.final$np * (nb.tip / (nb.tip - model.set.final$np - 1)))
    } else {
      tip.fog.probs <- NULL
      AIC  <- -2 * loglik + 2 * model.set.final$np
      AICc <- -2 * loglik + (2 * model.set.final$np * (nb.tip / (nb.tip - model.set.final$np - 1)))
    }

    if (is.character(node.states) && (node.states == "marginal" || node.states == "scaled")) {
      try({ colnames(lik.anc$lik.anc.states) <- StateNames })
      try({ colnames(tip.states) <- StateNames })
    }

    args.list <- c(list(p = log(est.pars)), args.list)
    if (loglik == -1e+06) {
      warning("corHMM may have failed to optimize correctly, consider checking inputs and running again.", immediate. = TRUE)
    }

    # RDS-safe return.devfun closure (captures ONLY plain R objects, NEVER an ExternalPtr!)
    if (!return.devfun) {
      fun <- NA
    } else {
      fun <- function(...) {
        L <- list(...)
        for (n in names(L)) {
          assign(n, L[[n]])
        }
        dev.corhmm(p, phy, liks, Q, rate, root.p, rate.cat, order.test, lewis.asc.bias)
      }
      environment(fun) <- list2env(
        list(p = log(est.pars), phy = phy, liks = model.set.final$liks,
             Q = model.set.final$Q, rate = model.set.final$rate,
             root.p = root.p, rate.cat = rate.cat,
             order.test = order.test, lewis.asc.bias = lewis.asc.bias),
        parent = asNamespace("corHMM")
      )
    }

    obj <- list(
      loglik       = loglik,
      AIC          = AIC,
      AICc         = AICc,
      rate.cat     = rate.cat,
      solution     = solution,
      tip.fog.probs = tip.fog.probs,
      index.mat    = model.set.final$index.matrix,
      fog.vec      = model.set.final$fog.vec,
      data         = input.data,
      data.legend  = data.legend,
      phy          = phy,
      states       = lik.anc$lik.anc.states,
      tip.states   = tip.states,
      states.info  = lik.anc$info.anc.states,
      iterations   = out$iterations,
      collapse     = collapse,
      root.p       = root.p,
      args.list    = args.list,
      call         = call,
      devfun       = fun,
      opt.time     = out$opt.time
    )
    if (!is.null(input_rate_mat_states[1L])) {
      colnames(obj$solution) <- rownames(obj$solution) <- input_rate_mat_states
    }
    class(obj) <- "corhmm"
    obj
  }

  .smoke_load <- function(task_dir, tier) {
    task <- yaml::yaml.load(readLines(file.path(task_dir, "task.yaml"), encoding = "UTF-8"))
    ds <- Filter(function(x) identical(x$tier, tier), task$datasets)
    if (length(ds) != 1L) stop("Unknown tier ", tier)
    if (!nzchar(Sys.getenv("ZYME_THREADS")))
      Sys.setenv(ZYME_THREADS = task$baseline_threads[[1L]])
    inp <- readRDS(resolve_dataset_path(task_dir, ds[[1L]]$path))
    RNGkind("Mersenne-Twister", "Inversion", "Rejection")
    set.seed(2026L)
    inp
  }

  .smoke_call <- function(inp) {
    fit <- suppressMessages(corHMM::corHMM(
      phy            = inp$phy,
      data           = inp$data,
      rate.cat       = inp$rate.cat,
      model          = inp$model,
      node.states    = inp$node.states,
      root.p         = inp$root.p,
      get.tip.states = inp$get.tip.states,
      nstarts        = inp$nstarts,
      n.cores        = 1L,
      collapse       = inp$collapse,
      verbose        = FALSE
    ))
    list(fit = fit, requested_tips = inp$get.tip.states, seed = .GlobalEnv$.Random.seed)
  }

  .smoke_save <- function(result, dir, tier = "small", ...) {
    fit <- result$fit
    seed_after <- result$seed
    states_rowsum_err <- if (is.matrix(fit$states)) {
      max(abs(rowSums(fit$states) - 1.0))
    } else {
      0.0
    }
    # Without reconstruction these are input likelihoods, not posteriors.
    tip_rowsum_err <- if (isTRUE(result$requested_tips) && is.matrix(fit$tip.states)) {
      max(abs(rowSums(fit$tip.states) - 1.0))
    } else {
      0.0
    }

    eval_bundle <- list(
      class_fit         = class(fit),
      loglik            = as.numeric(fit$loglik),
      AIC               = as.numeric(fit$AIC),
      AICc              = as.numeric(fit$AICc),
      rate.cat          = as.integer(fit$rate.cat),
      collapse          = isTRUE(fit$collapse),
      root.p            = fit$root.p,
      solution          = fit$solution,
      index.mat         = fit$index.mat,
      states            = fit$states,
      tip.states        = fit$tip.states,
      phy_node_label    = fit$phy$node.label,
      states_rowsum_err = states_rowsum_err,
      tip_rowsum_err    = tip_rowsum_err,
      seed_after        = seed_after
    )

    saveRDS(eval_bundle, file.path(dir, "corhmm_eval.rds"))
  }

  register_patch(
    name = "corhmm",
    upstream = "corHMM",
    targets = list(corHMM = fast_corHMM, ancRECON = fast_ancRECON),
    smoke = list(load = .smoke_load, call = .smoke_call, save = .smoke_save),
    tested_against = "corHMM 2.10.5",
    tested_upstream_versions = list(corHMM = "2.10.5")
  )
}
