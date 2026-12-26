# Lifted from autozyme task `test_geiger`.
# Tested with geiger 2.0.12. Binary trees, finite univariate traits, scalar SE
# and all nine models use cached pruning or centered non-ultrametric OU.
# Preserve geiger's parallel dispatch. Batch subplex only for serial fits.
# Extra arguments, vector SE, irregular caches, zero edges, nearly coincident
# sisters, multivariate fits and non-ultrametric OU Hessians or >4000 tips
# use upstream. Other geiger versions also delegate. Serialized
# likelihoods retain the original closure. OU rounding can change individual
# restarts and ill-conditioned optima. NaN trials may differ in FAIL labels.
# AUTOZYME_DISABLE_NATIVE=1, AUTOZYME_PORTABLE_KERNEL=0, with_disabled()
# and zyme = FALSE use the upstream functions.

if (requireNamespace("geiger", quietly = TRUE)) {
  ns <- asNamespace("geiger")
  orig_fit <- ns$fitContinuous
  orig_bm <- ns$bm.lik
  orig_ou <- ns$ou.lik
  supported <- utils::packageVersion("geiger") == "2.0.12"
  enabled <- function() {
    supported && !is_disabled() && !isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE"))) &&
      Sys.getenv("AUTOZYME_PORTABLE_KERNEL") != "0"
  }

  # Keep geiger's own namespace for its internal helpers and imports.
  env <- new.env(parent = ns)
  env$enabled <- enabled
  env$orig_fit <- orig_fit
  env$orig_bm <- orig_bm
  env$orig_ou <- orig_ou
  env$with_disabled <- with_disabled
  env$bm_create <- az_geiger_bm_ws_create
  env$ou_create <- az_geiger_ou_ws_create
  env$set_bounds <- az_geiger_ws_set_bounds
  env$fit_batch <- az_geiger_fit_batch
  env$sym_obj <- `_autozyme_az_geiger_obj`$address
  env$subplex_so_path <- if (requireNamespace("subplex", quietly = TRUE))
    unclass(getLoadedDLLs()[["subplex"]])$path else ""

  # Check the actual prepared tree, including both traversal orders consumed
  # by the C kernels. A stale 'order' attribute can bypass ape's reorder().
  env$valid_cache <- function(x) tryCatch({
    n <- x$N
    z <- x$z
    if (n < 2 || n > .Machine$integer.max / 4 || x$n != n - 1 ||
        z != 2 * n - 1 || x$root != n + 1 || !isTRUE(x$binary) ||
        !identical(x$edge, x$phy$edge) || nrow(x$edge) != z - 1 ||
        !identical(dim(x$children), c(as.integer(z), 2L)) ||
        !identical(names(x$dat), x$phy$tip.label) || anyDuplicated(names(x$dat)) ||
        !is.numeric(x$dat) || length(x$dat) != n || any(!is.finite(x$dat)) ||
        !identical(dim(x$y), c(2L, as.integer(z))) ||
        !all(x$y["m", seq_len(n)] == x$dat) ||
        length(attr(x$y, "given")) != z || length(attr(x$y, "adjse")) != n)
      return(FALSE)
    pa <- x$edge[, 1L]
    ch <- x$edge[, 2L]
    len <- x$phy$edge.length
    if (anyNA(x$edge) || any(x$edge != trunc(x$edge)) ||
        any(pa <= n | pa > z) || any(ch < 1 | ch > z | ch == x$root) ||
        anyDuplicated(ch) || length(len) != z - 1 || any(!is.finite(len) | len <= 0) ||
        !all(x$len[ch] == len) || length(x$order) != n - 1 ||
        !setequal(x$order, (n + 1):z) || utils::tail(x$order, 1) != x$root)
      return(FALSE)
    kids <- x$children[x$order, , drop = FALSE]
    pos <- match(pa, ch, nomatch = z)
    rank <- match(seq_len(z), x$order, nomatch = 0L)
    all(pos > seq_along(ch)) && all(rank[pa] > rank[ch]) &&
      !anyNA(kids) && !anyDuplicated(c(kids)) && setequal(c(kids), ch) &&
      all(matrix(pa[match(kids, ch)], ncol = 2L) == x$order) &&
      all(rowSums(matrix(x$len[kids], ncol = 2L)) > sqrt(.Machine$double.eps) * max(len))
  }, error = function(e) FALSE)

  # Keep the original callable for node constraints, unsupported parameter
  # forms, disabled execution and saveRDS/readRDS (pointers become NULL).
  env$wrap_lik <- function(original, ptr, ou = FALSE) {
    force(original)
    force(ptr)
    expected <- attr(original, "argn")
    eval_native <- function(pars, root) {
      if (!isNamespaceLoaded("autozyme") || !az_geiger_is_live_extptr(ptr)) return(NULL)
      if (!is.character(root) || length(root) != 1L) return(NULL)
      given <- root %in% c("obs", "given")
      keys <- if (given) c(expected, "z0") else expected
      if (!is.numeric(pars) || length(pars) != length(keys) || any(!is.finite(pars)) ||
          !(root %in% c("max", "given", "obs")) || !enabled()) return(NULL)
      p <- as.double(ns$.repars(pars, keys))
      if (length(p) != length(keys) || any(!is.finite(p))) return(NULL)
      if (p[match("sigsq", keys)] <= 0 || (ou && p[1L] <= 0)) return(NULL)
      az_geiger_lik_eval(ptr, p, as.integer(given))
    }
    lik <- if (ou) function(pars, root = "max", ...) {
      if (!missing(pars) && !...length()) {
        ans <- eval_native(pars, root)
        if (!is.null(ans)) return(ans)
      }
      original(pars, root, ...)
    } else function(pars, ...) {
      if (!missing(pars) && (!...length() || identical(...names(), "root"))) {
        ans <- eval_native(pars, if (...length()) ..1 else "max")
        if (!is.null(ans)) return(ans)
      }
      original(pars, ...)
    }
    attributes(lik) <- attributes(original)
    attr(lik, "az_extptr") <- ptr
    lik
  }

  fast_bm_lik <- function(phy, dat, SE = NA,
                          model = c("BM", "OU", "EB", "rate_trend", "lambda", "kappa", "delta", "mean_trend", "white"),
                          ..., zyme = TRUE) {
    original <- orig_bm(phy, dat, SE, model, ...)
    if (!isTRUE(zyme) || !enabled() || ...length() || length(SE) != 1L) return(original)
    cache <- attr(original, "cache")
    if (!isTRUE(valid_cache(cache))) return(original)
    if (length(model) == 1L) {
      if (model == "trend") model <- "rate_trend"
      else if (model == "drift") model <- "mean_trend"
    }
    model <- match.arg(model, c("BM", "OU", "EB", "rate_trend", "lambda", "kappa", "delta", "mean_trend", "white"))

    N <- cache$N
    z <- cache$z
    root_idx <- as.integer(cache$root)
    base_len <- as.double(cache$len)
    Tmax <- 0.0
    t1 <- NULL; t2 <- NULL; head_v <- NULL; tail_v <- NULL
    paths_v <- NULL; ht_a <- NULL; ht_ae <- NULL
    qq <- NULL
    model_id <- switch(model,
      BM = 0L, white = 1L, OU = 2L, EB = 3L, rate_trend = 4L,
      lambda = 5L, kappa = 6L, delta = 7L, mean_trend = 8L
    )

    if (model == "white") {
      base_len[] <- 0.0
      base_len[1:N] <- 1.0
    } else if (model == "OU" || model == "EB") {
      ht <- .heights.cache(cache)
      Tmax <- as.double(ht$start[N + 1L])
      mm <- match(1:nrow(ht), cache$edge[, 2L])
      t1 <- as.double(Tmax - ht$end[cache$edge[mm, 1L]])
      t2 <- as.double(ht$start - ht$end + t1)
      qq <- if (model == "OU") "alpha" else "a"
    } else if (model == "rate_trend") {
      ht <- .heights.cache(cache)
      Tmax <- as.double(ht$start[N + 1L])
      mm <- match(1:nrow(ht), cache$edge[, 2L])
      head_v <- as.double(Tmax - ht$end[cache$edge[mm, 1L]])
      tail_v <- as.double(head_v + (ht$start - ht$end))
      qq <- "slope"
    } else if (model == "lambda") {
      paths_v <- as.double(.paths.cache(cache))
      qq <- "lambda"
    } else if (model == "kappa") {
      qq <- "kappa"
    } else if (model == "delta") {
      ht <- .heights.cache(cache)
      Tmax <- as.double(ht$start[N + 1L])
      ht_t <- Tmax - ht$end
      ht_e <- ht$start - ht$end
      ht_a <- as.double(ht_t - ht_e)
      ht_ae <- as.double(ht_a + ht_e)
      qq <- "delta"
    }

    adjQ <- !is.null(qq)
    adjvar <- as.integer(attr(cache$y, "adjse"))
    adjse_idx <- which(adjvar == 1L)
    adjSE <- length(adjse_idx) > 0L
    adjDrift <- (model == "mean_trend")

    attb <- character(0)
    if (adjQ) attb <- c(attb, qq)
    attb <- c(attb, "sigsq")
    if (adjSE) attb <- c(attb, "SE")
    if (adjDrift) attb <- c(attb, "drift")
    cache$attb <- attb

    y_vec <- as.double(cache$y["m", ])
    base_var <- as.double(cache$y["s", ]^2)
    base_var[is.na(base_var)] <- 0.0
    given_vec <- as.integer(attr(cache$y, "given"))
    descR <- as.integer(cache$children[, 1L])
    descL <- as.integer(cache$children[, 2L])
    if (!identical(attb, attr(original, "argn"))) return(original)
    cfg <- list(
      model_id  = as.integer(model_id),
      n_all     = as.integer(z),
      n_tip     = as.integer(N),
      root      = root_idx,
      adj_q     = as.integer(adjQ),
      adj_se    = as.integer(adjSE),
      adj_drift = as.integer(adjDrift),
      Tmax      = as.double(Tmax),
      intorder  = cache$intorder,
      descR     = descR,
      descL     = descL,
      given     = given_vec,
      adjse_idx = as.integer(adjse_idx),
      y         = y_vec,
      base_var  = base_var,
      base_len  = base_len,
      t1        = t1,
      t2        = t2,
      head      = head_v,
      tail      = tail_v,
      paths     = paths_v,
      ht_a      = ht_a,
      ht_ae     = ht_ae
    )
    wrap_lik(original, bm_create(cfg))
  }

  fast_ou_lik <- function(phy, dat, SE = NA, ..., zyme = TRUE) {
    original <- orig_ou(phy, dat, SE, ...)
    if (!isTRUE(zyme) || !enabled() || ...length()) return(original)
    cache <- attr(original, "cache")
    if (!isTRUE(valid_cache(cache)) || cache$N > 4000L) return(original)
    N <- cache$N
    adjSE <- any(attr(cache$y, "adjse") == 1)

    fixed_var <- numeric(N)
    if (any(attr(cache$y, "given") == 1)) {
      v_tmp <- cache$y["s", ][attributes(cache$y)$given == 1]^2
      v_tmp[is.na(v_tmp)] <- 0.0
      fixed_var <- as.double(v_tmp)
    }
    cfg <- list(
      N           = as.integer(N),
      n_all       = as.integer(cache$N + cache$n),
      adj_se      = as.integer(adjSE),
      edge_parent = as.integer(cache$phy$edge[, 1L]),
      edge_child  = as.integer(cache$phy$edge[, 2L]),
      edge_len    = as.double(cache$phy$edge.length),
      dat         = as.double(cache$dat),
      fixed_var   = fixed_var
    )
    wrap_lik(original, ou_create(cfg), TRUE)
  }

  fast_fitContinuous <- function(
    phy,
    dat,
    SE = 0,
    model = c("BM", "OU", "EB", "rate_trend", "lambda", "kappa", "delta", "mean_trend", "white"),
    bounds = list(),
    control = list(method = c("subplex", "L-BFGS-B"), niter = 100, FAIL = 1e200, hessian = FALSE, CI = 0.95),
    ncores = NULL, ..., zyme = TRUE
  ) {
    upstream <- function() with_disabled(orig_fit(phy, dat, SE, model, bounds, control, ncores, ...))
    if (!isTRUE(zyme) || !enabled() || ...length() || !inherits(phy, "phylo") ||
        !is.numeric(dat) || NCOL(dat) != 1L || length(SE) != 1L ||
        !is.list(control) || !is.list(bounds) || any(!is.finite(dat)) ||
        any(phy$edge.length <= 0, na.rm = TRUE)) return(upstream())
    iter <- control[["niter"]]
    if ("hessian" %in% names(control) && !identical(control$hessian, TRUE) &&
        !identical(control$hessian, FALSE)) return(upstream())
    if (!is.null(iter) && (!is.numeric(iter) || length(iter) != 1L ||
        !is.finite(iter) || iter != trunc(iter) || iter > .Machine$integer.max / 10))
      return(upstream())
    td <- treedata(phy, dat)
    if (nrow(td$data) != length(unique(rownames(td$data))))
      stop("Multiple records per tip label")

    phy <- td$phy
    dat <- td$data[, 1L]
    ct <- list(method = c("subplex", "L-BFGS-B"), niter = 100, FAIL = 1e200, hessian = FALSE, CI = 0.95)
    if (any(!names(control) %in% names(ct) -> tmp))
      warning("Unexpected 'control' parameters:\n\t", paste(names(control)[tmp], collapse = "\n\t"), sep = "")
    control <- control[which(!tmp)]
    if ("method" %in% names(control))
      control$method <- match.arg(control$method, c("Nelder-Mead", "BFGS", "CG", "L-BFGS-B", "SANN", "Brent", "subplex"), several.ok = TRUE)
    ct[names(control)] <- control
    if (ct$niter < 2) stop("'niter' must be equal to or greater than 2")
    ct$hessian_P <- 1 - ct$CI

    if (length(model) == 1L) {
      if (model == "trend") model <- "rate_trend"
      else if (model == "drift") model <- "mean_trend"
    }
    model <- match.arg(model, c("BM", "OU", "EB", "rate_trend", "lambda", "kappa", "delta", "mean_trend", "white"))

    if (model == "OU" & !is.ultrametric(phy)) {
      if (isTRUE(ct$hessian)) return(upstream())
      lik <- fast_ou_lik(phy, dat, SE)
      if (is.null(attr(lik, "az_extptr"))) return(upstream())
      warning("Non-ultrametric tree with OU model, using VCV method.")
    } else {
      lik <- fast_bm_lik(phy, dat, SE, model)
      if (is.null(attr(lik, "az_extptr"))) return(upstream())
    }
    attr(lik, "model") <- model
    argn <- argn(lik)

    mn <- c(-500, -500, (log(10^(-5)) / max(node.depth.edgelength(phy))), -100, -100, -500, -500, -500, -500)
    mx <- c(100, 1, -0.000001, 100, 100, 0, 0, log(2.999999), 100)
    bnds <- as.data.frame(cbind(mn, mx))
    bnds$typ <- c("exp", "exp", "nat", "nat", "nat", "exp", "exp", "exp", "exp")
    rownames(bnds) <- c("sigsq", "alpha", "a", "drift", "slope", "lambda", "kappa", "delta", "SE")
    bnds$model <- c("BM", "OU", "EB", "mean_trend", "rate_trend", "lambda", "kappa", "delta", "SE")
    typs <- bnds[argn, "typ"]

    if (length(bounds) > 0L) {
      mm_b <- match(names(bounds), rownames(bnds))
      if (any(is.na(mm_b))) {
        warning("Unexpected 'bounds' parameters:\n\t", paste(names(bounds)[is.na(mm_b)], collapse = "\n\t"), sep = "")
      }
      mm_b <- mm_b[!is.na(mm_b)]
      if (length(mm_b)) {
        for (i in 1:length(mm_b)) {
          ww <- mm_b[i]
          tmp_b <- sort(bounds[[i]])
          if (bnds$typ[ww] == "exp") {
            if (any(tmp_b == 0)) tmp_b[tmp_b == 0] <- exp(-500)
            bnd <- log(tmp_b)
          } else {
            bnd <- tmp_b
          }
          bnds[ww, c("mn", "mx")] <- bnd
        }
      }
    }
    if (any(!is.finite(as.matrix(bnds[, c("mn", "mx")])))) {
      stop("All bounds should be finite")
    }

    par <- argn[1L]
    npar <- length(argn)
    lower_v <- as.double(bnds[argn, "mn"])
    upper_v <- as.double(bnds[argn, "mx"])
    is_exp_v <- (typs == "exp")
    fail_v <- as.double(ct$FAIL)

    extptr <- attr(lik, "az_extptr")
    set_bounds(extptr, lower_v, upper_v, as.integer(is_exp_v), fail_v)
    f <- compiler::cmpfun(function(x) .Call(sym_obj, extptr, x))

    if (par %in% c("alpha", "lambda", "delta", "kappa")) {
      bmstart <- try(.bm.smartstart(phy, dat), silent = TRUE)
      if (inherits(bmstart, "try-error")) bmstart <- 0.01
      bmstart <- log(bmstart)
    }

    niter <- as.integer(ct$niter)
    mm <- matrix(NA_real_, nrow = niter, ncol = npar + 2L)
    mt <- character(niter)
    min <- lower_v
    max <- upper_v
    fxopt <- .get.parallel(ncores)
    out <- NULL
    used_c_batch <- FALSE

    eff_cores <- if ((Sys.getenv("R_PARALLEL") == "FALSE") || !(.check.parallel() & Sys.info()["sysname"] != "Windows")) {
      1L
    } else if (is.null(ncores)) {
      as.integer(min(2L, parallel::detectCores()))
    } else {
      as.integer(ncores)
    }

    if (!isTRUE(ct$hessian) && (eff_cores <= 1L) &&
        all(ct$method %in% if (npar == 1L) c("subplex", "L-BFGS-B", "Brent") else c("subplex", "L-BFGS-B"))) {
      bnds_mn_all <- as.double(bnds$mn)
      bnds_mx_all <- as.double(bnds$mx)
      nb_all <- nrow(bnds)
      argn_rows <- match(argn, rownames(bnds))
      idx_sig_par <- if (par %in% c("alpha", "lambda", "delta", "kappa")) match(c("sigsq", par), argn) else NULL
      ww_pagel <- if (par %in% c("lambda", "delta", "kappa")) match(par, rownames(bnds)) else NULL
      ou_alpha_rng <- if (par == "alpha") unlist(exp(bnds["alpha", c("mx", "mn")])) else NULL

      start_mat <- matrix(0.0, nrow = npar, ncol = niter)
      method_ids <- integer(niter)
      for (i in 1:niter) {
        st_all <- runif(nb_all, bnds_mn_all, bnds_mx_all)
        start <- st_all[argn_rows]
        if (par == "alpha") {
          oustart <- log(.ou.smartstart(dat, ou_alpha_rng))
          if (i == 1L | runif(1L) < 0.25) start[idx_sig_par] <- c(bmstart, oustart)
          if (runif(1L) < 0.5) start[idx_sig_par] <- c(0, oustart)
        }
        if (par %in% c("lambda", "delta", "kappa")) {
          if (runif(1L) < 0.5) {
            if (runif(1L) < 0.5) {
              start[idx_sig_par] <- c(bmstart, bnds_mx_all[ww_pagel])
            } else {
              start[idx_sig_par] <- c(bmstart, bnds_mn_all[ww_pagel])
            }
          }
        }
        if (par == "white") {
          if (runif(1L) < 0.5) {
            start[match("sigsq", argn)] <- var(dat)
          }
        }
        if (npar == 1L) {
          m_ch <- "Brent"
          m_id <- 1L
        } else {
          m_ch <- sample(ct$method, 1L)
          m_id <- if (m_ch == "L-BFGS-B") 2L else 3L
        }
        start_mat[, i] <- start
        mt[i] <- m_ch
        method_ids[i] <- m_id
      }

      # Batch only subplex. Keep Brent and L-BFGS-B in stats::optim.
      sub_idx <- which(method_ids == 3L)
      sub_ok <- TRUE
      if (length(sub_idx) > 0L) {
        sub_res <- fit_batch(extptr, start_mat[, sub_idx, drop = FALSE],
                         rep.int(3L, length(sub_idx)), subplex_so_path)
        if (!is.null(sub_res)) {
          mm[sub_idx, ] <- sub_res$mm
          mt[sub_idx[sub_res$failed == 1L]] <- "FAIL"
        } else {
          sub_ok <- FALSE
        }
      }
      opt_idx <- if (sub_ok) which(method_ids != 3L) else seq_len(niter)
      for (i in opt_idx) {
        start <- start_mat[, i]
        names(start) <- argn
        method <- mt[i]
        if (method == "subplex") {
          op <- try(suppressWarnings(subplex(par = start, fn = f,
                                             control = list(reltol = .Machine$double.eps^0.25,
                                                            parscale = rep(0.1, npar)),
                                             hessian = FALSE)), silent = TRUE)
        } else {
          op <- try(suppressWarnings(optim(par = start, fn = f, upper = max, lower = min,
                                           method = method, hessian = FALSE)), silent = TRUE)
        }
        if (!inherits(op, "try-error")) {
          p_tr <- ifelse(is_exp_v, exp(op$par), op$par)
          mm[i, ] <- c(p_tr, -op$value, op$convergence)
        } else {
          mt[i] <- "FAIL"
        }
      }
      out <- vector("list", niter)
      used_c_batch <- TRUE
    }

    if (!used_c_batch) {
      if (is.null(out)) {
        out <- fxopt(1:niter, function(i) {
          bnds$st <- sapply(1:nrow(bnds), function(x) runif(1, bnds$mn[x], bnds$mx[x]))
          start <- bnds[argn, "st"]

          if (par == "alpha") {
            oustart <- log(.ou.smartstart(dat, unlist(exp(bnds["alpha", c("mx", "mn")]))))
            if (i == 1 | runif(1) < 0.25) start[match(c("sigsq", par), argn)] <- c(bmstart, oustart)
            if (runif(1) < 0.5) start[match(c("sigsq", par), argn)] <- c(0, oustart)
          }

          if (par %in% c("lambda", "delta", "kappa")) {
            ww <- match(par, rownames(bnds))
            if (runif(1) < 0.5) {
              if (runif(1) < 0.5) {
                start[match(c("sigsq", par), argn)] <- c(bmstart, bnds$mx[ww])
              } else {
                start[match(c("sigsq", par), argn)] <- c(bmstart, bnds$mn[ww])
              }
            }
          }

          if (par == "white") {
            if (runif(1) < 0.5) {
              start[match("sigsq", argn)] <- var(dat)
            }
          }
          names(start) <- argn

          if (npar == 1L) {
            method <- "Brent"
          } else {
            method <- sample(ct$method, 1)
          }

          if (method == "subplex") {
            op <- try(suppressWarnings(subplex(par = start, fn = f,
                                               control = list(reltol = .Machine$double.eps^0.25,
                                                              parscale = rep(0.1, npar)),
                                               hessian = ct$hessian)), silent = TRUE)
          } else {
            op <- try(suppressWarnings(optim(par = start, fn = f, upper = max, lower = min,
                                             method = method, hessian = ct$hessian)), silent = TRUE)
          }

          if (!inherits(op, "try-error")) {
            op$method <- method
            op$value <- -op$value
            names(op)[names(op) == "value"] <- "lnL"
            names(op$par) <- argn
            op$par <- ifelse(is_exp_v, exp(op$par), op$par)
            names(op$par) <- argn
            op$mm <- c(op$par, op$lnL, op$convergence)
          } else {
            op <- list(par = structure(rep(NA, npar), names = argn), lnL = -Inf, convergence = 1, method = "FAIL")
          }
          op
        })
      }

      for (i in 1:length(out)) {
        cur <- out[[i]]
        if (cur$method != "FAIL") mm[i, ] <- cur$mm
        mt[i] <- cur$method
      }
    }

    res <- mm
    colnames(res) <- c(argn, "lnL", "convergence")
    rownames(res) <- mt

    colnames(mm) <- c(argn, "lnL", "convergence")
    conv <- mm[, "convergence"] == 0
    mm <- mm[, -which(colnames(mm) == "convergence")]
    valid <- apply(mm, 1, function(x) !any(is.na(x)))
    if (sum(valid & conv) >= 1) {
      mm <- matrix(mm[valid, ], nrow = sum(valid), dimnames = dimnames(mm))
      mt <- mt[valid]
      out <- out[valid]
      mm <- mm[z <- min(which(mm[, "lnL"] == max(mm[, "lnL"]))), ]
    } else {
      z <- NA
      mm <- c(rep(NA, npar), -Inf)
      names(mm) <- c(argn, "lnL")
    }
    zz <- mm[-which(names(mm) %in% c("lnL"))]
    mm <- as.list(mm)
    tmp <- lik(unlist(mm[argn]))
    mm <- c(mm[argn], z0 = attributes(tmp)$ROOT.MAX, mm[names(mm)[!names(mm) %in% argn]])

    mm$method <- ifelse(is.na(z), NA, mt[z])
    mm$k <- npar + 1

    if (ct$hessian) {
      hessian <- out[[z]]$hessian
      CI <- .bnd.hessian(hessian, zz, typs, ct$hessian_P)
      if (!all(is.na(CI))) {
        if (is.constrained(lik)) {
          CI <- rbind(lik(CI[1, ], pars.only = TRUE), rbind(lik(CI[2, ], pars.only = TRUE)))
        }
        dimnames(hessian) <- NULL
        rownames(CI) <- c("lb", "ub")
      }
    } else {
      hessian <- NULL
      CI <- NULL
    }

    range <- as.data.frame(cbind(min, max))
    range$typ <- typs
    range$mn <- ifelse(range$typ == "exp", exp(range$min), range$min)
    range$mx <- ifelse(range$typ == "exp", exp(range$max), range$max)
    par_est <- mm[argn]
    rownames(range) <- argn
    chk <- sapply(1:length(par_est), function(idx) {
      p <- par_est[[idx]]
      if (!is.na(p)) (p <= range$mn[idx] | p >= range$mx[idx]) else FALSE
    })
    if (any(chk)) {
      warning(paste("\nParameter estimates appear at bounds:\n\t",
                    paste(names(par_est)[chk], collapse = "\n\t", sep = ""), sep = ""))
    }

    mm <- .aic(mm, n = length(dat))
    mm$CI <- CI
    mm$hessian <- hessian
    ret <- list(lik = lik, bnd = range[, c("mn", "mx")], res = res, opt = mm)
    class(ret) <- c("gfit", class(ret))
    ret
  }
  environment(fast_bm_lik) <- environment(fast_ou_lik) <- environment(fast_fitContinuous) <- env
  env$fast_bm_lik <- fast_bm_lik
  env$fast_ou_lik <- fast_ou_lik

  smoke_load <- function(task_dir, tier) {
    task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
    ds <- Filter(function(d) identical(d$tier, tier), task$datasets)
    inputs <- readRDS(resolve_dataset_path(task_dir, ds[[1L]]$path))
    inputs$threads <- as.integer(Sys.getenv("ZYME_THREADS", as.character(task$baseline_threads[[1L]])))
    inputs
  }

  smoke_call <- function(inputs) {
    phy <- inputs$phy
    dat <- inputs$dat
    models <- inputs$models
    threads <- inputs$threads
    RNGkind("Mersenne-Twister", "Inversion", "Rejection")
    set.seed(2026L)
    fits <- lapply(models, function(m) {
      suppressWarnings(geiger::fitContinuous(
        phy     = phy,
        dat     = dat,
        SE      = 0,
        model   = m,
        control = list(method = c("subplex", "L-BFGS-B"), niter = 100L, FAIL = 1e200, hessian = FALSE, CI = 0.95),
        ncores  = threads
      ))
    })
    names(fits) <- models
    list(fits = fits, seed = .Random.seed)
  }

  smoke_save <- function(result, dir, tier = "small", ...) {
    fits <- result$fits
    models <- names(fits)
    seed_after <- result$seed
    lnL_vec  <- vapply(fits, function(f) as.numeric(f$opt$lnL), numeric(1))
    aic_vec  <- vapply(fits, function(f) as.numeric(f$opt$aic), numeric(1))
    aicc_vec <- vapply(fits, function(f) as.numeric(f$opt$aicc), numeric(1))
    z0_vec   <- vapply(fits, function(f) as.numeric(f$opt$z0), numeric(1))
    k_vec    <- vapply(fits, function(f) as.integer(f$opt$k), integer(1))
    aicw_mat <- as.matrix(geiger::aicw(aicc_vec))

    opt_pars <- lapply(fits, function(f) {
      an <- geiger::argn(f$lik)
      unlist(f$opt[an])
    })
    lik_recheck_max <- vapply(seq_along(fits), function(i) {
      f <- fits[[i]]
      as.numeric(f$lik(opt_pars[[i]], root = "max"))
    }, numeric(1))
    names(lik_recheck_max) <- models

    lik_recheck_given <- vapply(seq_along(fits), function(i) {
      f <- fits[[i]]
      p_giv <- c(opt_pars[[i]], z0 = as.numeric(f$opt$z0))
      as.numeric(f$lik(p_giv, root = "given"))
    }, numeric(1))
    names(lik_recheck_given) <- models

    eval_bundle <- list(
      models            = models,
      classes           = lapply(fits, class),
      argn_list         = lapply(fits, function(f) geiger::argn(f$lik)),
      bnd_list          = lapply(fits, function(f) as.matrix(f$bnd)),
      lnL_vec           = lnL_vec,
      aic_vec           = aic_vec,
      aicc_vec          = aicc_vec,
      z0_vec            = z0_vec,
      k_vec             = k_vec,
      aicw_mat          = aicw_mat,
      opt_pars          = opt_pars,
      res_lnL_quantiles = lapply(fits, function(f) {
        v <- f$res[, "lnL"]
        v <- v[is.finite(v)]
        as.numeric(stats::quantile(v, probs = c(0.5, 0.9, 1.0), names = FALSE))
      }),
      lik_recheck_max   = lik_recheck_max,
      lik_recheck_given = lik_recheck_given,
      seed_after        = seed_after
    )

    saveRDS(eval_bundle, file.path(dir, "geiger_eval.rds"))
  }

  register_patch(
    name = "geiger", upstream = "geiger",
    targets = list(fitContinuous = fast_fitContinuous, bm.lik = fast_bm_lik, ou.lik = fast_ou_lik),
    smoke = list(load = smoke_load, call = smoke_call, save = smoke_save),
    tested_against = "geiger 2.0.12",
    tested_upstream_versions = list(geiger = "2.0.12")
  )
}
