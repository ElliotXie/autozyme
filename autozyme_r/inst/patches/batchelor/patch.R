# Lifted from autozyme task `test_batchelor`.
# batchelor 1.26.0, fastMNN(logcounts, batch = batch, BPPARAM = BPPARAM).
# Single dgCMatrix (including SCE assays) uses fused cosine normalization
# and IRLBA. ExactParam also accepts dense input up to min(5000, cells)
# genes. Separate batches, delayed arrays, finite folds and unsupported
# PCA options retain upstream PCA. Exact Euclidean neighbors can still
# accelerate. Small separate batches and all-gene runs may see little gain.
# BPPARAM supplies worker count. PCA signs and rounding can differ. Tied
# distances (especially duplicate cells) can change pair identities with
# input order and move individual coordinates by more than 0.001.
# zyme = FALSE, with_disabled(), AUTOZYME_DISABLE_NATIVE=1 and
# AUTOZYME_PORTABLE_KERNEL=0 route directly to the original public API.

if (requireNamespace("batchelor", quietly = TRUE)) {
  # Rebind only the fastMNN call chain in a private environment. This leaves
  # reducedMNN and mnnCorrect untouched, including during fallback.
  ns <- asNamespace("batchelor")
  # batchelor imports the S4-aware AsIs generic for merge metadata.
  I <- get("I", envir = ns)
  original <- ns$fastMNN
  private <- new.env(parent = ns)
  local_copy <- function(fn) {
    environment(fn) <- private
    fn
  }
  for (nm in c(".fast_mnn_list", ".fast_mnn_core", ".orthogonalize_other",
               ".initialize_auto_search", ".update_remainders", ".count_mnn_pairs")) {
    private[[nm]] <- local_copy(ns[[nm]])
  }
  accelerated <- local_copy(original)
  orig_fast_mnn_single <- local_copy(ns$.fast_mnn_single)
  orig_fast_mnn <- local_copy(ns$.fast_mnn)
  scalar <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x)
  flag <- function(x) is.logical(x) && length(x) == 1L && !is.na(x)
  valid_matrix <- function(x) {
    is.matrix(x) && is.numeric(x) && all(dim(x) > 0L) &&
      length(x) <= .Machine$integer.max && all(is.finite(x))
  }
  valid_index <- function(x, n) {
    is.null(x) || (is.numeric(x) && length(x) > 0L && length(x) <= n &&
      all(is.finite(x)) && all(x == floor(x)) && all(x >= 1 & x <= n) && !anyDuplicated(x))
  }
  orig_restricted_mnn     <- get(".restricted_mnn", envir = ns, inherits = FALSE)
  orig_tricube_corr       <- get(".tricube_weighted_correction", envir = ns, inherits = FALSE)
  orig_construct_weights  <- get(".construct_weight_vector", envir = ns, inherits = FALSE)
  orig_fix_names          <- get(".fix_names_in_merge_info", envir = ns, inherits = FALSE)
  orig_restore_order      <- get(".restore_original_order", envir = ns, inherits = FALSE)
  orig_reindex_pairings   <- get(".reindex_pairings", envir = ns, inherits = FALSE)
  orig_check_valid_batch  <- get(".check_valid_batch", envir = ns, inherits = FALSE)
  orig_choose_k           <- get(".choose_k", envir = ns, inherits = FALSE)
  orig_unrestrict         <- get(".unrestrict_indices", envir = ns, inherits = FALSE)

  get_bp_threads <- function(BPPARAM) {
    nw <- tryCatch(as.integer(BiocParallel::bpnworkers(BPPARAM)), error = function(e) 1L)
    if (length(nw) != 1L || is.na(nw) || nw < 1L) 1L else nw
  }

  has_bn_na_check <- tryCatch(utils::packageVersion("BiocNeighbors") >= "2.2.0", error = function(e) FALSE)

  is_exact_bn <- function(BNPARAM) {
    if (is.null(BNPARAM)) return(TRUE)
    if (!(methods::is(BNPARAM, "KmknnParam") ||
          methods::is(BNPARAM, "VptreeParam") ||
          methods::is(BNPARAM, "ExhaustiveParam"))) {
      return(FALSE)
    }
    identical(tryCatch(BiocNeighbors::bndistance(BNPARAM), error = function(e) NULL), "Euclidean")
  }

  # Extract standard IrlbaParam args; returns NULL if exotic options are set
  extract_irlba_opts <- function(BSPARAM, d_int, G, N) {
    if (!methods::is(BSPARAM, "IrlbaParam")) return(NULL)
    # Delegate finite fold to upstream (BiocSingular cross-product SVD path)
    fold_val <- tryCatch(BiocSingular::bsfold(BSPARAM),
                         error = function(e) tryCatch(BSPARAM@fold, error = function(e2) Inf))
    if (length(fold_val) != 1L || is.na(fold_val) || is.finite(fold_val)) return(NULL)
    # Delegate tiny matrices where irlba::irlba warns (>= 50% singular values) or switches to svd()
    if (d_int >= 0.5 * min(G, N)) return(NULL)
    ea <- tryCatch(BSPARAM@args, error = function(e) list())
    if (!is.list(ea)) ea <- list()
    supported <- c("tol", "svtol", "maxit", "maxritz", "reorth", "extra.work")
    if (length(ea) > 0L && any(!(names(ea) %in% supported))) return(NULL)
    extra_work <- tryCatch(as.integer(BSPARAM@extra.work), error = function(e) 7L)
    if (length(extra_work) != 1L || is.na(extra_work)) extra_work <- 7L
    work <- min(G, N, d_int + extra_work)
    if (!scalar(work) || max(G, N) * as.double(work) > .Machine$integer.max || work <= d_int) return(NULL)
    tol     <- if (!is.null(ea$tol)) as.numeric(ea$tol) else 1e-5
    svtol   <- if (!is.null(ea$svtol)) as.numeric(ea$svtol) else tol
    maxit   <- if (!is.null(ea$maxit)) as.integer(ea$maxit) else 1000L
    maxritz <- if (!is.null(ea$maxritz)) as.integer(ea$maxritz) else 3L
    reorth  <- if (!is.null(ea$reorth)) isTRUE(ea$reorth) else TRUE
    if (!all(vapply(list(tol, svtol, maxit, maxritz), scalar, logical(1))) ||
        tol < 0 || svtol < 0 || maxit < 1 || maxritz < 1) return(NULL)
    list(work = work, tol = tol, svtol = svtol, maxit = maxit, maxritz = maxritz, reorth = reorth)
  }

  resolve_linear_merge_order <- function(merge.order, batches) {
    nb <- length(batches)
    if (is.null(merge.order)) return(seq_len(nb))
    if (is.list(merge.order)) return(NULL)
    if (length(merge.order) != nb) return(NULL)
    if (is.factor(merge.order)) merge.order <- as.character(merge.order)
    if (is.numeric(merge.order)) {
      if (!all(is.finite(merge.order)) || any(merge.order != floor(merge.order)) ||
          any(merge.order < 1 | merge.order > nb)) return(NULL)
      ord <- as.integer(merge.order)
    } else if (is.character(merge.order)) {
      ord <- match(merge.order, names(batches))
    } else {
      return(NULL)
    }
    if (any(is.na(ord)) || anyDuplicated(ord) || any(ord < 1L) || any(ord > nb)) {
      return(NULL)
    }
    ord
  }

  # Fuse cosineNorm and multiBatchPCA when eligible.
  fast_mnn_single_fn <- function(x, batch, restrict = NULL, ..., subset.row = NULL, cos.norm = TRUE,
      d = 50, weights = NULL, get.variance = FALSE,
      correct.all = FALSE, BSPARAM = BiocSingular::ExactParam(), BPPARAM = BiocParallel::SerialParam())
  {
    batch <- factor(batch)
    orig_check_valid_batch(x, batch)

    is_irlba <- methods::is(BSPARAM, "IrlbaParam")
    is_exact <- methods::is(BSPARAM, "ExactParam")
    can_fast_pca <- !anyNA(batch) && is.numeric(d) && length(d) == 1L &&
      is.finite(d) && d >= 1 && d == floor(d) && d <= .Machine$integer.max &&
      !(isTRUE(correct.all) && !is.null(subset.row)) &&
      (is_irlba || is_exact) &&
      (methods::is(x, "dgCMatrix") || (is_exact && is.matrix(x) && is.numeric(x)))

    if (!can_fast_pca) {
      return(orig_fast_mnn_single(
        x = x, batch = batch, restrict = restrict, ...,
        subset.row = subset.row, cos.norm = cos.norm, d = d,
        weights = weights, get.variance = get.variance,
        correct.all = correct.all, BSPARAM = BSPARAM, BPPARAM = BPPARAM
      ))
    }

    x_sub <- if (!is.null(subset.row)) x[subset.row, , drop = FALSE] else x
    G <- nrow(x_sub)
    N <- ncol(x_sub)
    d_int <- as.integer(d)
    sparse <- methods::is(x_sub, "dgCMatrix")
    valid <- if (sparse) isTRUE(methods::validObject(x_sub, test = TRUE)) else
      is_exact && valid_matrix(x_sub)
    if (!valid || N != length(batch) || d_int >= min(G, N) || nlevels(batch) < 2L ||
        as.double(d_int) * max(G, N) > .Machine$integer.max ||
        (is_exact && (G > 5000L || G > N))) {
      return(orig_fast_mnn_single(
        x = x, batch = batch, restrict = restrict, ...,
        subset.row = subset.row, cos.norm = cos.norm, d = d,
        weights = weights, get.variance = get.variance,
        correct.all = correct.all, BSPARAM = BSPARAM, BPPARAM = BPPARAM
      ))
    }

    tab <- table(batch)
    nms <- names(tab)
    tab_num <- as.numeric(tab)
    names(tab_num) <- nms
    bwt_raw <- orig_construct_weights(tab_num, weights)
    bwt <- as.numeric(bwt_raw[nms])
    if (anyNA(bwt) || any(!is.finite(bwt)) || any(bwt <= 0)) {
      return(orig_fast_mnn_single(
        x = x, batch = batch, restrict = restrict, ...,
        subset.row = subset.row, cos.norm = cos.norm, d = d,
        weights = weights, get.variance = get.variance,
        correct.all = correct.all, BSPARAM = BSPARAM, BPPARAM = BPPARAM
      ))
    }
    n_threads <- get_bp_threads(BPPARAM)

    pca_res <- NULL
    if (is_irlba && methods::is(x_sub, "dgCMatrix")) {
      opts <- extract_irlba_opts(BSPARAM, d_int, G, N)
      if (!is.null(opts)) {
        # Save RNG state so if native IRLBA falls back to upstream, .Random.seed is restored cleanly
        had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
        old_seed <- if (had_seed) get(".Random.seed", envir = .GlobalEnv, inherits = FALSE) else NULL
        # Draw exact same starting vector v0 = rnorm(N) as irlba::irlba!
        v0 <- stats::rnorm(N)
        res_ir <- az_batchelor_fast_irlba_multibatch_pca_csc(
          x_sub@p, x_sub@i, x_sub@x, G, N,
          as.integer(batch) - 1L, bwt,
          isTRUE(cos.norm), d_int,
          opts$work, opts$tol, opts$svtol, opts$maxit, opts$maxritz, opts$reorth,
          v0, isTRUE(get.variance), n_threads
        )
        if (isTRUE(res_ir$converged)) {
          pca_res <- res_ir
        } else {
          if (had_seed) {
            assign(".Random.seed", old_seed, envir = .GlobalEnv)
          } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
            rm(".Random.seed", envir = .GlobalEnv)
          }
        }
      }
    } else if (is_exact && methods::is(x_sub, "dgCMatrix") && all(is.finite(x_sub@x))) {
      pca_res <- az_batchelor_fast_multibatch_pca_csc(
        x_sub@p, x_sub@i, x_sub@x, G, N,
        as.integer(batch) - 1L, bwt,
        isTRUE(cos.norm), d_int, isTRUE(get.variance), n_threads
      )
    } else if (is_exact && is.matrix(x_sub) && all(is.finite(x_sub))) {
      storage.mode(x_sub) <- "double"
      pca_res <- az_batchelor_fast_multibatch_pca_dense(
        x_sub, as.integer(batch) - 1L, bwt,
        isTRUE(cos.norm), d_int, isTRUE(get.variance), n_threads
      )
    }

    if (is.null(pca_res)) {
      return(orig_fast_mnn_single(
        x = x, batch = batch, restrict = restrict, ...,
        subset.row = subset.row, cos.norm = cos.norm, d = d,
        weights = weights, get.variance = get.variance,
        correct.all = correct.all, BSPARAM = BSPARAM, BPPARAM = BPPARAM
      ))
    }

    pcs_mat <- pca_res$pcs
    rownames(pcs_mat) <- colnames(x_sub)
    rot_mat <- pca_res$rotation
    rownames(rot_mat) <- rownames(x_sub)
    cen_vec <- pca_res$centers
    names(cen_vec) <- rownames(x_sub)
    pca_meta <- list(rotation = rot_mat, centers = cen_vec)
    if (isTRUE(get.variance)) {
      pca_meta$var.explained <- pca_res$var.explained
      pca_meta$var.total     <- pca_res$var.total
    }

    divided <- batchelor::divideIntoBatches(pcs_mat, batch = batch, restrict = restrict, byrow = TRUE)
    output <- fast_mnn_fn(batches = divided$batches, restrict = divided$restricted, ..., BPPARAM = BPPARAM)

    d.reo <- divided$reorder
    output <- output[d.reo, , drop = FALSE]
    S4Vectors::metadata(output)$merge.info$pairs <- orig_reindex_pairings(
      S4Vectors::metadata(output)$merge.info$pairs, d.reo
    )

    batchelor::convertPCsToSCE(output, pca_meta)
  }

  # Progressive linear merges
  fast_mnn_fn <- function(batches, k = 20, prop.k = NULL, restrict = NULL, ndist = 3,
      merge.order = NULL, auto.merge = FALSE,
      min.batch.skip = 0, BNPARAM = BiocNeighbors::KmknnParam(), BPPARAM = BiocParallel::SerialParam())
  {
    nbatches <- length(batches)
    ord <- if (!isTRUE(auto.merge)) resolve_linear_merge_order(merge.order, batches) else NULL
    all_mat_num <- all(vapply(batches, function(b) is.matrix(b) && is.numeric(b), logical(1)))
    any_na <- all_mat_num && any(vapply(batches, anyNA, logical(1)))
    if (any_na && !has_bn_na_check && is_exact_bn(BNPARAM)) {
      stop("NA values are not supported")
    }
    sizes <- vapply(batches, nrow, integer(1))
    total <- sum(as.double(sizes))
    all_dense <- all_mat_num && nbatches <= 46340L &&
      length(unique(vapply(batches, ncol, integer(1)))) == 1L &&
      (is.null(restrict) || (is.list(restrict) && length(restrict) == nbatches))

    valid_kn <- is.numeric(k) && length(k) == 1L && is.finite(k) && k >= 1 &&
                is.numeric(ndist) && length(ndist) == 1L && is.finite(ndist) && ndist > 0

    if (valid_kn && all_dense && nbatches >= 2L &&
        total * max(k, ncol(batches[[1L]]), if (is.null(prop.k)) 0 else round(prop.k * total)) <= .Machine$integer.max &&
        !is.null(ord) && is_exact_bn(BNPARAM)) {
      n_threads <- get_bp_threads(BPPARAM)
      batches_ord <- lapply(batches[ord], function(m) {
        if (storage.mode(m) != "double") storage.mode(m) <- "double"
        m
      })
      restrict_ord <- if (is.null(restrict)) {
        vector("list", nbatches)
      } else {
        restrict[ord]
      }
      b_sizes <- vapply(batches_ord, nrow, integer(1))
      if (!all(vapply(batches_ord, valid_matrix, logical(1))) ||
          !all(mapply(valid_index, restrict_ord, b_sizes))) {
        return(ns$.fast_mnn(batches, k = k, prop.k = prop.k, restrict = restrict,
          ndist = ndist, merge.order = merge.order, auto.merge = auto.merge,
          min.batch.skip = min.batch.skip, BNPARAM = BNPARAM, BPPARAM = BPPARAM))
      }
      restrict_ord <- lapply(restrict_ord, function(r) if (!is.null(r)) as.integer(r))

      prop_k_val <- if (is.null(prop.k)) -1.0 else as.numeric(prop.k)
      skip_val <- if (is.na(min.batch.skip)) NA_real_ else as.numeric(min.batch.skip)

      core <- az_batchelor_fast_mnn_progressive_cpp(
        batches_ord, restrict_ord,
        as.integer(k), prop_k_val, as.numeric(ndist), skip_val, n_threads
      )
      n_k_cap <- as.integer(core$n_k_capped)
      if (length(n_k_cap) == 1L && !is.na(n_k_cap) && n_k_cap > 0L) {
        for (wi in seq_len(n_k_cap)) {
          warning("'k' capped at the number of observations", call. = FALSE)
        }
      }

      full.data <- core$corrected
      full.origin <- rep(ord, b_sizes)

      rn_list <- lapply(batches_ord, rownames)
      if (any(!vapply(rn_list, is.null, logical(1)))) {
        rnames <- unlist(
          Map(function(rn, nr) if (is.null(rn)) character(nr) else rn, rn_list, b_sizes),
          use.names = FALSE
        )
        rownames(full.data) <- rnames
      }
      cnames <- colnames(batches_ord[[1]])
      if (!is.null(cnames)) {
        colnames(full.data) <- cnames
      }

      nmerges <- nbatches - 1L
      left.set  <- vector("list", nmerges)
      right.set <- vector("list", nmerges)
      mnn.pairings <- vector("list", nmerges)
      b_offsets <- c(0L, cumsum(b_sizes))

      for (mdx in seq_len(nmerges)) {
        left.set[[mdx]]  <- ord[seq_len(mdx)]
        right.set[[mdx]] <- ord[mdx + 1L]
        mnn.pairings[[mdx]] <- S4Vectors::DataFrame(
          left  = core$pairs_left[[mdx]],
          right = core$pairs_right[[mdx]] + b_offsets[mdx + 1L]
        )
      }

      var.kept <- matrix(1, nmerges, nbatches)
      var.kept[, ord] <- core$var_kept

      if (is.unsorted(ord)) {
        ncells.per.batch <- tabulate(full.origin, nbins = nbatches)
        ordering <- orig_restore_order(ord, ncells.per.batch)
        full.data <- full.data[ordering, , drop = FALSE]
        full.origin <- full.origin[ordering]
        mnn.pairings <- orig_reindex_pairings(mnn.pairings, ordering)
      }

      output <- S4Vectors::DataFrame(corrected = I(full.data), batch = full.origin)
      mdf <- S4Vectors::DataFrame(
        left       = I(methods::as(left.set, "List")),
        right      = I(methods::as(right.set, "List")),
        pairs      = I(methods::as(mnn.pairings, "List")),
        batch.size = as.numeric(core$batch_size),
        skipped    = as.logical(core$skipped),
        lost.var   = I(1 - var.kept)
      )
      S4Vectors::metadata(output)$merge.info <- mdf

      nms <- names(batches)
      if (!is.null(nms)) {
        if (anyDuplicated(nms)) stop("names of batches should be unique")
        output$batch <- nms[output$batch]
        output <- orig_fix_names(output, nms)
        colnames(S4Vectors::metadata(output)$merge.info$lost.var) <- nms
      }
      return(output)
    }

    orig_fast_mnn(
      batches = batches, k = k, prop.k = prop.k, restrict = restrict, ndist = ndist,
      merge.order = merge.order, auto.merge = auto.merge,
      min.batch.skip = min.batch.skip, BNPARAM = BNPARAM, BPPARAM = BPPARAM
    )
  }

  # 4. Accelerated helpers for tree and automatic merges
  fast_perbatch_var_fn <- function(data, index, origin) {
    ref.var <- numeric(length(index))
    for (i in seq_along(index)) {
      sub <- data[origin == index[i], , drop = FALSE]
      nr <- nrow(sub)
      if (nr <= 1L) {
        ref.var[i] <- NA_real_
      } else {
        cm <- colMeans(sub)
        centered <- sub - rep(cm, each = nr)
        ref.var[i] <- sum(centered * centered) / (nr - 1)
      }
    }
    ref.var
  }

  fast_center_vec_fn <- function(mat, batch.vec, restrict = NULL) {
    batch.vec <- batch.vec / sqrt(sum(batch.vec * batch.vec))
    batch.loc <- as.vector(mat %*% batch.vec)
    central.loc <- if (is.null(restrict)) mean(batch.loc) else mean(batch.loc[restrict])
    mat + tcrossprod(central.loc - batch.loc, batch.vec)
  }

  fast_avg_corr_fn <- function(refdata, mnn1, curdata, mnn2) {
    if (length(mnn2) == 0L) {
      return(list(averaged = matrix(0, 0L, ncol(curdata)), second = integer(0)))
    }
    corvec <- refdata[mnn1, , drop = FALSE] - curdata[mnn2, , drop = FALSE]
    u <- sort(unique(mnn2))
    grp <- match(mnn2, u)
    sums <- rowsum(corvec, grp, reorder = TRUE)
    npairs <- tabulate(grp, nbins = length(u))
    list(averaged = unname(sums) / npairs, second = as.integer(u))
  }

  fast_restricted_mnn_fn <- function(left.data, left.restrict, right.data, right.restrict,
                                     k, prop.k = NULL, BNPARAM = BiocNeighbors::KmknnParam(),
                                     BPPARAM = BiocParallel::SerialParam(), ...) {
    has_na <- (is.matrix(left.data) && anyNA(left.data)) || (is.matrix(right.data) && anyNA(right.data))
    if (has_na && !has_bn_na_check && is_exact_bn(BNPARAM)) {
      stop("NA values are not supported")
    }
    valid_k <- is.numeric(k) && length(k) == 1L && is.finite(k) && k >= 1
    if (!valid_k || !is_exact_bn(BNPARAM) || !is.matrix(left.data) || !is.matrix(right.data) || has_na) {
      return(orig_restricted_mnn(
        left.data, left.restrict, right.data, right.restrict,
        k = k, prop.k = prop.k, BNPARAM = BNPARAM, BPPARAM = BPPARAM, ...
      ))
    }
    ld <- if (!is.null(left.restrict)) left.data[left.restrict, , drop = FALSE] else left.data
    rd <- if (!is.null(right.restrict)) right.data[right.restrict, , drop = FALSE] else right.data
    if (storage.mode(ld) != "double") storage.mode(ld) <- "double"
    if (storage.mode(rd) != "double") storage.mode(rd) <- "double"
    k1 <- orig_choose_k(k, prop.k, nrow(ld))
    k2 <- orig_choose_k(k, prop.k, nrow(rd))
    if (!valid_matrix(ld) || !valid_matrix(rd) || ncol(ld) != ncol(rd) ||
        max(k1 * as.double(nrow(rd)), k2 * as.double(nrow(ld))) > .Machine$integer.max)
      return(orig_restricted_mnn(left.data, left.restrict, right.data, right.restrict,
                                 k, prop.k, BNPARAM = BNPARAM, BPPARAM = BPPARAM, ...))
    if (k1 > nrow(ld)) warning("'k' capped at the number of observations", call. = FALSE)
    if (k2 > nrow(rd)) warning("'k' capped at the number of observations", call. = FALSE)
    pairs <- az_batchelor_fast_find_mutual_nn_cpp(ld, rd, as.integer(k1), as.integer(k2), get_bp_threads(BPPARAM))
    pairs$first  <- orig_unrestrict(pairs$first, left.restrict)
    pairs$second <- orig_unrestrict(pairs$second, right.restrict)
    pairs
  }

  fast_tricube_fn <- function(curdata, correction, in.mnn, k = 20, ndist = 3,
                              BNPARAM = BiocNeighbors::KmknnParam(),
                              BPPARAM = BiocParallel::SerialParam()) {
    has_na <- (is.matrix(curdata) && anyNA(curdata)) || (is.matrix(correction) && anyNA(correction))
    if (has_na && !has_bn_na_check && is_exact_bn(BNPARAM)) {
      stop("NA values are not supported")
    }
    valid_kn <- is.numeric(k) && length(k) == 1L && is.finite(k) && k >= 1 &&
                is.numeric(ndist) && length(ndist) == 1L && is.finite(ndist) && ndist > 0
    if (!valid_kn || !valid_matrix(curdata) || !valid_matrix(correction) ||
        !valid_index(in.mnn, nrow(curdata)) || length(in.mnn) != nrow(correction) ||
        ncol(curdata) != ncol(correction) || as.double(k) * nrow(curdata) > .Machine$integer.max ||
        !is_exact_bn(BNPARAM) || !is.matrix(curdata) || !is.matrix(correction) || has_na) {
      return(orig_tricube_corr(
        curdata, correction, in.mnn, k = k, ndist = ndist,
        BNPARAM = BNPARAM, BPPARAM = BPPARAM
      ))
    }
    if (storage.mode(curdata) != "double") storage.mode(curdata) <- "double"
    if (storage.mode(correction) != "double") storage.mode(correction) <- "double"
    out_tc <- az_batchelor_fast_tricube_correction_cpp(
      curdata, correction, as.integer(in.mnn), as.integer(k), as.numeric(ndist), get_bp_threads(BPPARAM)
    )
    dimnames(out_tc) <- dimnames(curdata)
    out_tc
  }


  private$.fast_mnn_single <- fast_mnn_single_fn
  private$.fast_mnn <- fast_mnn_fn
  private$.compute_perbatch_var <- fast_perbatch_var_fn
  private$.center_along_batch_vector <- fast_center_vec_fn
  private$.average_correction <- fast_avg_corr_fn
  private$.restricted_mnn <- fast_restricted_mnn_fn
  private$.tricube_weighted_correction <- fast_tricube_fn

  fast_mnn <- function(..., zyme = TRUE) {
    if (!isTRUE(zyme) || is_disabled() ||
        Sys.getenv("AUTOZYME_DISABLE_NATIVE") == "1" ||
        Sys.getenv("AUTOZYME_PORTABLE_KERNEL") == "0") return(original(...))
    args <- list(...)
    prop <- args[["prop.k"]]
    skip <- args[["min.batch.skip"]]
    k <- args[["k"]]
    if ((!is.null(prop) && (!scalar(prop) || prop < 0 || prop > 1)) ||
        ("min.batch.skip" %in% names(args) && !scalar(skip)) ||
        ("k" %in% names(args) && (!scalar(k) || k < 1 || k != floor(k) || k > .Machine$integer.max)) ||
        ("ndist" %in% names(args) && (!scalar(args$ndist) || args$ndist <= 0)) ||
        any(vapply(intersect(names(args), c("cos.norm", "get.variance", "correct.all", "auto.merge")),
                   function(nm) !flag(args[[nm]]), logical(1)))) return(original(...))
    accelerated(...)
  }

  smoke_load <- function(task_dir, tier) {
    task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
    ds <- Filter(function(d) identical(d$tier, tier), task$datasets)
    obj <- readRDS(resolve_dataset_path(task_dir, ds[[1L]]$path))
    n <- as.integer(Sys.getenv("ZYME_THREADS", as.character(task$baseline_threads[[1L]])))
    bp <- if (n > 1L && .Platform$OS.type != "windows") {
      BiocParallel::MulticoreParam(workers = n)
    } else BiocParallel::SerialParam()
    list(logcounts = obj$logcounts, batch = obj$batch, BPPARAM = bp)
  }
  smoke_call <- function(inputs) {
    set.seed(as.integer(Sys.getenv("ZYME_RANDOM_SEED", "42")))
    batchelor::fastMNN(inputs$logcounts, batch = inputs$batch, BPPARAM = inputs$BPPARAM)
  }
  smoke_save <- function(result, dir, tier = "small", ...) {
    corrected <- as.matrix(SingleCellExperiment::reducedDim(result, "corrected"))
    rotation  <- as.matrix(SummarizedExperiment::rowData(result)$rotation)
    mi        <- S4Vectors::metadata(result)$merge.info
    pi_meta   <- S4Vectors::metadata(result)$pca.info

    # Deterministic sample of reconstructed LowRankMatrix for sign-invariant check
    ng <- nrow(result)
    nc <- ncol(result)
    g_idx <- unique(as.integer(round(seq(1, ng, length.out = min(200L, ng)))))
    c_idx <- unique(as.integer(round(seq(1, nc, length.out = min(500L, nc)))))
    recon_sample <- as.matrix(SummarizedExperiment::assay(result, "reconstructed")[g_idx, c_idx, drop = FALSE])

    payload <- list(
      corrected            = corrected,
      rotation             = rotation,
      batch                = as.character(SummarizedExperiment::colData(result)$batch),
      merge_left           = lapply(as.list(mi$left), as.character),
      merge_right          = lapply(as.list(mi$right), as.character),
      batch_size           = as.numeric(mi$batch.size),
      skipped              = as.logical(mi$skipped),
      lost_var             = as.matrix(mi$lost.var),
      n_pairs              = vapply(as.list(mi$pairs), nrow, integer(1)),
      centers              = as.numeric(pi_meta$centers),
      reconstructed_sample = recon_sample,
      dim_out              = as.integer(dim(result)),
      rownames_out         = rownames(result),
      colnames_out         = colnames(result)
    )

    saveRDS(payload, file.path(dir, "result.rds"), compress = FALSE)
  }

  register_patch(
    name = "batchelor",
    upstream = "batchelor",
    targets = list(fastMNN = fast_mnn),
    smoke = list(load = smoke_load, call = smoke_call, save = smoke_save),
    tested_against = "batchelor 1.26.0",
    tested_upstream_versions = list(batchelor = "1.26.0")
  )
}
