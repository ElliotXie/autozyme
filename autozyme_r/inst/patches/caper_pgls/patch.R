# Patch for caper::pgls, pgls.likelihood, pgls.blenTransform, pgls.confint,
# pgls.profile, and VCV.array (Phylogenetic Generalized Least Squares).
#
# Lifted from autozyme task `test_caper_pgls`.
#
# Six coordinated namespace-function overrides in `caper` backed by a compiled
# C99 + runtime-resolved LAPACK kernel (`src/caper_pgls_core.c` +
# `src/caper_pgls.cpp`):
#
#   1. Zero-cancellation O(N k^2) Felsenstein positive-contrast postorder GLS
#      in 80-bit `long double` (`az_caper_tree_quadform`) replacing O(N^3)
#      dense matrix inversion + 3D array `apply(..., sum)` on every `optim()`
#      and `uniroot()` evaluation during `pgls`, `pgls.confint`, and
#      `pgls.profile`.
#   2. Direct O(N^2) tree-based transformed VCV (`az_caper_tree_blen_transform`)
#      and fast C 2D/3D `VCV.array` construction (`az_caper_vcv_array`), fixing
#      upstream `caper 1.0.4`'s 1-row-matrix drop corruption on outgroup-rooted
#      3D arrays while routing any user-supplied modified `data$vcv` (2D within
#      `32 * DBL_EPSILON * |h| + 1e-15`, bit-exact 3D) to the exact dense
#      LAPACK Cholesky/LU path (`az_caper_dense_quadform_call`).
#   3. 1-slot byte-verified `Vt^{-1/2}` eigendecomposition cache
#      (`az_caper_phyres_dsyevd`) via `dpotrf`/`dpocon`/`dpotri` + `dsyevd`,
#      eliminating redundant `La.svd(solve(Vt))` across `anova.pgls` sequential
#      refits and matching upstream singularity errors (`rcond >= DBL_EPSILON`).
#   4. Escape hatches & portable fallback:
#        - `zyme = FALSE` or `autozyme::is_disabled()` runs unmodified upstream
#          `caper` via `autozyme::with_disabled()`.
#        - `AUTOZYME_DISABLE_NATIVE=1` or `AUTOZYME_PORTABLE_KERNEL=0` disables
#          the C99 kernel and runs the pure-R O(N k^2) Felsenstein postorder
#          fallback (still faster than upstream O(N^3) with zero slowdown).
#
# Patch kind: namespace functions + compiled C99/Rcpp kernel. Deterministic,
# single-threaded (no built-in parallelism knob in upstream `caper::pgls`).

if (requireNamespace("caper", quietly = TRUE)) {

  .orig_VCV_array          <- utils::getFromNamespace("VCV.array",          "caper")
  .orig_pgls_blenTransform <- utils::getFromNamespace("pgls.blenTransform", "caper")
  .orig_pgls_likelihood    <- utils::getFromNamespace("pgls.likelihood",    "caper")
  .orig_pgls               <- utils::getFromNamespace("pgls",               "caper")
  .orig_pgls_confint       <- utils::getFromNamespace("pgls.confint",       "caper")
  .orig_pgls_profile       <- utils::getFromNamespace("pgls.profile",       "caper")
  .caper_clade_matrix      <- utils::getFromNamespace("clade.matrix",       "caper")

  .az_caper_native_state <- new.env(parent = emptyenv())

  .az_caper_native_disabled <- function() {
    isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE", unset = ""))) ||
      isTRUE(.az_truthy(Sys.getenv("DISABLE_NATIVE_KERNELS", unset = ""))) ||
      identical(tolower(trimws(Sys.getenv("AUTOZYME_PORTABLE_KERNEL", unset = ""))), "0")
  }

  .az_caper_has_native <- function() {
    if (.az_caper_native_disabled()) return(FALSE)
    if (isTRUE(.az_caper_native_state$ready)) return(TRUE)
    if (identical(.az_caper_native_state$failed, TRUE)) return(FALSE)

    blas_path <- tryCatch(as.character(utils::sessionInfo()$BLAS)[1L], error = function(e) "")
    if (is.na(blas_path)) blas_path <- ""
    lapack_path <- tryCatch(as.character(base::La_library())[1L], error = function(e) "")
    if (is.na(lapack_path)) lapack_path <- ""

    err_msg <- NULL
    ok <- tryCatch(
      isTRUE(az_caper_probe_symbols(blas_path, lapack_path)),
      error = function(e) {
        err_msg <<- conditionMessage(e)
        FALSE
      }
    )
    if (ok) {
      .az_caper_native_state$ready <- TRUE
      return(TRUE)
    }

    .az_caper_native_state$failed <- TRUE
    reason <- if (!is.null(err_msg)) err_msg else "LAPACK symbol resolution failed"
    warning(
      sprintf(
        "autozyme caper_pgls native kernel unavailable (%s); falling back to pure-R O(N k^2) postorder path.",
        reason
      ),
      call. = FALSE
    )
    FALSE
  }

  .az_caper_prep_r_tree_info <- function(phy) {
    phy_po <- stats::reorder(phy, "postorder")
    N <- length(phy_po$tip.label)
    n_all <- N + phy_po$Nnode
    ep <- as.integer(phy_po$edge[, 1L])
    ec <- as.integer(phy_po$edge[, 2L])
    el <- as.double(phy_po$edge.length)
    is_child <- logical(n_all)
    is_child[ec] <- TRUE
    int_roots <- which(!is_child[(N + 1L):n_all]) + N
    root_id <- if (length(int_roots) >= 1L) as.integer(int_roots[1L]) else as.integer(N + 1L)
    re_val <- if (!is.null(phy_po$root.edge) && is.finite(phy_po$root.edge) && phy_po$root.edge > 0) {
      as.double(phy_po$root.edge)
    } else {
      0.0
    }
    list(
      N = N, n_all = n_all, root = root_id, root_edge = re_val,
      ep = ep, ec = ec, el = el, tip_labels = phy_po$tip.label
    )
  }

  .az_caper_make_tree_ws <- function(phy, use_native) {
    ti <- .az_caper_prep_r_tree_info(phy)
    ti$ext <- if (isTRUE(use_native)) {
      az_caper_tree_ws_create(ti$N, ti$n_all, ti$root, ti$root_edge, ti$ep, ti$ec, ti$el)
    } else {
      NULL
    }
    ti
  }

  .az_caper_r_tree_quadform <- function(ti, M, kappa, lambda, delta) {
    N <- ti$N
    n_all <- ti$n_all
    ep <- ti$ep; ec <- ti$ec; el <- ti$el
    if (!(delta > 0) || kappa < 0 || lambda < 0) return(NULL)
    h <- numeric(n_all)
    if (ti$root_edge > 0) {
      h[ti$root] <- if (kappa == 0) 1.0 else ti$root_edge ^ kappa
    }
    tr_el <- if (kappa == 1) {
      el
    } else if (kappa == 0) {
      as.double(el > 0)
    } else {
      ifelse(el > 0, el ^ kappa, 0.0)
    }
    for (e in length(ep):1L) {
      h[ec[e]] <- h[ep[e]] + tr_el[e]
    }
    g <- numeric(n_all)
    if (delta == 1) {
      g[1:N] <- h[1:N]
      g[(N + 1L):n_all] <- lambda * h[(N + 1L):n_all]
    } else {
      lam_d <- if (lambda == 1) 1.0 else if (lambda == 0) 0.0 else lambda ^ delta
      g[1:N] <- ifelse(h[1:N] > 0, h[1:N] ^ delta, 0.0)
      g[(N + 1L):n_all] <- ifelse(h[(N + 1L):n_all] > 0, lam_d * (h[(N + 1L):n_all] ^ delta), 0.0)
    }
    l_vec <- numeric(n_all)
    l_vec[ec] <- g[ec] - g[ep]
    if (any(l_vec[1:N] <= 0.0) || any(l_vec[(N + 1L):n_all] < -1e-13 * max(1.0, max(g)))) {
      return(NULL)
    }
    l_vec[(N + 1L):n_all] <- pmax(0.0, l_vec[(N + 1L):n_all])

    m <- ncol(M)
    v_sub <- numeric(n_all)
    M_bar <- matrix(0.0, nrow = n_all, ncol = m)
    M_bar[1:N, ] <- M
    Q <- matrix(0.0, nrow = m, ncol = m)
    ldet <- 0.0

    ch_list <- split(ec, ep)
    rev_ep <- rev(ep)
    post_int <- rev(rev_ep[!duplicated(rev_ep)])

    for (p in post_int) {
      chs <- ch_list[[as.character(p)]]
      if (length(chs) == 1L) {
        v_sub[p] <- v_sub[chs] + l_vec[chs]
        M_bar[p, ] <- M_bar[chs, ]
      } else {
        vc <- v_sub[chs] + l_vec[chs]
        if (any(vc <= 0.0)) return(NULL)
        wc <- 1.0 / vc
        Wp <- sum(wc)
        v_sub[p] <- 1.0 / Wp
        ldet <- ldet + sum(log(vc)) + log(Wp)
        mp <- as.numeric(crossprod(wc, M_bar[chs, , drop = FALSE])) / Wp
        M_bar[p, ] <- mp
        diffs <- sweep(M_bar[chs, , drop = FALSE], 2L, mp, "-")
        Q <- Q + crossprod(diffs, diffs * wc)
      }
    }
    vr <- v_sub[ti$root] + g[ti$root]
    if (!(vr > 0.0)) return(NULL)
    ldet <- ldet + log(vr)
    mr <- M_bar[ti$root, ]
    Q <- Q + (1.0 / vr) * tcrossprod(mr)
    list(Q, ldet)
  }

  .az_caper_blen_transform_impl <- function(V, fixedPar) {
    if (!is.null(fixedPar["kappa"]) && fixedPar["kappa"] != 1) {
      if (length(dim(V)) < 3L) {
        stop("Kappa transformation requires a 3 dimensional VCV array.")
      }
    }
    kp <- fixedPar["kappa"]
    lm <- fixedPar["lambda"]
    dl <- fixedPar["delta"]
    if (length(dim(V)) == 3L) {
      if (kp == 0) {
        V <- rowSums(V > 0, dims = 2L, na.rm = TRUE)
      } else if (kp == 1) {
        V <- rowSums(V, dims = 2L, na.rm = TRUE)
      } else {
        V <- rowSums(V ^ kp, dims = 2L, na.rm = TRUE)
      }
    } else {
      if (kp == 0) V <- (V > 0) * 1.0 else if (kp != 1) V <- V ^ kp
      if (anyNA(V)) V[is.na(V)] <- 0.0
    }
    if (lm != 1) {
      d_orig <- diag(V)
      V <- V * lm
      diag(V) <- d_orig
    }
    if (dl == 0) {
      V <- (V > 0) * 1.0
    } else if (dl != 1) {
      V <- V ^ dl
    }
    attr(V, "blenTransform") <- fixedPar
    V
  }

  .az_caper_eval_quadform <- function(ti, V_dense, M, kappa, lambda, delta, use_native) {
    if (!is.null(ti)) {
      if (isTRUE(use_native) && !is.null(ti$ext)) {
        return(az_caper_tree_quadform(
          ti$ext, M, as.double(kappa), as.double(lambda), as.double(delta)
        ))
      }
      rq <- .az_caper_r_tree_quadform(ti, M, kappa, lambda, delta)
      if (!is.null(rq)) return(rq)
    }
    Vt <- .az_caper_blen_transform_impl(V_dense, c(kappa = kappa, lambda = lambda, delta = delta))
    if (!is.double(Vt)) storage.mode(Vt) <- "double"
    if (isTRUE(use_native)) {
      return(az_caper_dense_quadform_call(Vt, M))
    }
    if (isSymmetric.matrix(Vt, tol = 0)) {
      Rc <- tryCatch(chol(Vt), error = function(e) NULL)
      if (!is.null(Rc) && isTRUE(rcond(Rc, triangular = TRUE) >= sqrt(.Machine$double.eps))) {
        Z <- forwardsolve(t(Rc), M)
        return(list(crossprod(Z), 2.0 * sum(log(diag(Rc)))))
      }
    }
    iV <- solve(Vt, tol = .Machine$double.eps)
    list(crossprod(M, iV %*% M), as.double(determinant(unclass(Vt), logarithm = TRUE)$modulus[1L]))
  }

  .az_caper_verify_vcv_matches_tree <- function(V, ti, use_native) {
    if (is.null(V) || is.null(ti) || !inherits(V, "VCV.array")) return(FALSE)
    if (!is.double(V)) return(FALSE)
    d <- dim(V)
    N <- ti$N
    if (length(d) != 2L && length(d) != 3L) return(FALSE)
    if (d[1L] != N || d[2L] != N) return(FALSE)
    dn <- dimnames(V)
    if (!is.null(dn)) {
      if (!is.null(dn[[1L]]) && !identical(dn[[1L]], ti$tip_labels)) return(FALSE)
      if (length(dn) >= 2L && !is.null(dn[[2L]]) && !identical(dn[[2L]], ti$tip_labels)) return(FALSE)
    }
    if (isTRUE(use_native) && !is.null(ti$ext)) {
      return(isTRUE(az_caper_verify_vcv_matches_tree(ti$ext, V)))
    }
    if (length(d) != 2L) return(FALSE)
    # Pure-R exact full-matrix 2D verification (diagonal + all off-diagonals)
    h <- numeric(ti$n_all)
    h[ti$root] <- ti$root_edge
    for (e in length(ti$ep):1L) {
      h[ti$ec[e]] <- h[ti$ep[e]] + ti$el[e]
    }
    if (!all(is.finite(h)) || !all(is.finite(V))) return(FALSE)
    V_exp <- matrix(0.0, nrow = N, ncol = N)
    diag(V_exp) <- h[1:N]
    sub_tips <- vector("list", ti$n_all)
    for (i in seq_len(N)) sub_tips[[i]] <- i
    for (e in seq_along(ti$ep)) {
      p <- ti$ep[e]
      c_node <- ti$ec[e]
      tc <- sub_tips[[c_node]]
      if (is.null(tc)) next
      tp <- sub_tips[[p]]
      if (is.null(tp)) {
        sub_tips[[p]] <- tc
      } else {
        V_exp[tp, tc] <- h[p]
        V_exp[tc, tp] <- h[p]
        sub_tips[[p]] <- c(tp, tc)
      }
    }
    all(abs(V - V_exp) <= 32.0 * .Machine$double.eps * abs(V_exp) + 1e-15)
  }

  .az_caper_eval_gls_from_ti <- function(ti, V_dense, y, x, allPar, optim.output = TRUE, use_native = TRUE) {
    kp <- as.double(allPar["kappa"])
    lm <- as.double(allPar["lambda"])
    dl <- as.double(allPar["delta"])
    n <- nrow(x)
    k <- ncol(x)
    M <- cbind(x, y)
    ql <- .az_caper_eval_quadform(ti, V_dense, M, kp, lm, dl, use_native)
    Q <- ql[[1L]]
    logDetV <- ql[[2L]]

    xVix <- Q[1:k, 1:k, drop = FALSE]
    xViy <- Q[1:k, k + 1L, drop = FALSE]
    inv_xVix <- solve(xVix, tol = .Machine$double.eps)
    mu <- inv_xVix %*% xViy
    rownames(mu) <- colnames(x)

    e_vec <- matrix(as.double(y - x %*% mu), ncol = 1L)
    qe <- .az_caper_eval_quadform(ti, V_dense, e_vec, kp, lm, dl, use_native)[[1L]][1L, 1L]
    s2 <- matrix(qe / (n - k), 1L, 1L)
    ll <- -n / 2.0 * log(2.0 * pi) - n / 2.0 * log((n - k) * s2 / n) - logDetV / 2.0 - n / 2.0
    if (optim.output) {
      return(ll)
    }
    list(ll = ll, mu = mu, s2 = s2, inv_xVix = inv_xVix)
  }

  .az_caper_confint_internal <- function(pgls_obj, which = c("lambda", "kappa", "delta"),
                                         param.CI = 0.95, ti = NULL, use_native = TRUE) {
    if (!is.numeric(param.CI) || param.CI <= 0 || param.CI > 1) {
      stop("ci is not a number between 0 and 1.")
    }
    which <- match.arg(which)
    if (pgls_obj$mlVals[which] == FALSE) {
      stop("The pgls object contains a fixed, not ML, estimate of ", which)
    }
    ML <- pgls_obj$model$log.lik

    fix <- pgls_obj$param
    whichNum <- which(names(fix) == which)
    opt <- fix[whichNum]
    fix <- fix[-whichNum]

    bounds <- pgls_obj$bounds[[which]]
    belowML <- c(bounds[1L], opt)
    aboveML <- c(opt, bounds[2L])

    MLdelta <- (stats::qchisq(param.CI, 1) / 2)
    offset <- (-ML) + MLdelta

    y <- pgls_obj$y
    x <- pgls_obj$x
    V <- pgls_obj$data$vcv
    if (is.null(ti) && !is.null(pgls_obj$data$phy)) {
      ti_c <- .az_caper_make_tree_ws(pgls_obj$data$phy, use_native)
      if (.az_caper_verify_vcv_matches_tree(V, ti_c, use_native)) ti <- ti_c
    }

    lowerBound.ll <- .az_caper_eval_gls_from_ti(
      ti, V, y, x, c(structure(bounds[1L], names = which), fix),
      optim.output = TRUE, use_native = use_native
    )
    upperBound.ll <- .az_caper_eval_gls_from_ti(
      ti, V, y, x, c(structure(bounds[2L], names = which), fix),
      optim.output = TRUE, use_native = use_native
    )

    lrt0 <- 2 * (ML - lowerBound.ll)
    lrt1 <- 2 * (ML - upperBound.ll)
    lowerBound.p <- 1 - stats::pchisq(lrt0, 1)
    upperBound.p <- 1 - stats::pchisq(lrt1, 1)

    ll.fun <- function(opt_v) {
      pg <- .az_caper_eval_gls_from_ti(
        ti, V, y, x, c(structure(opt_v, names = which), fix),
        optim.output = TRUE, use_native = use_native
      )
      as.double(pg + offset)
    }

    lowerCI <- if (lowerBound.ll < (ML - MLdelta)) stats::uniroot(ll.fun, interval = belowML)$root else NA
    upperCI <- if (upperBound.ll < (ML - MLdelta)) stats::uniroot(ll.fun, interval = aboveML)$root else NA

    list(
      opt = opt, bounds.val = bounds, bounds.p = c(lowerBound.p, upperBound.p),
      ci.val = c(lowerCI, upperCI), ci = param.CI
    )
  }

  # =========================================================================
  # Patched namespace target functions
  # =========================================================================

  fast_VCV_array <- function(phy, dim = 2, compact = TRUE, zyme = TRUE) {
    if (!isTRUE(zyme) || autozyme::is_disabled()) {
      return(autozyme::with_disabled(.orig_VCV_array(phy = phy, dim = dim, compact = compact)))
    }
    if (!inherits(phy, "phylo")) {
      stop("object \"phy\" is not of class \"phylo\"")
    }
    if (is.null(phy$edge.length)) {
      stop("Object \"phy\" is missing edge lengths. Cannot provide VCV matrix.")
    }
    if (!dim %in% 2:3) stop("dim must be 2 or 3, for a VCV matrix or array respectively. ")

    use_native <- .az_caper_has_native()
    if (isTRUE(use_native) && (dim == 2 || isTRUE(compact))) {
      ti <- .az_caper_prep_r_tree_info(phy)
      V <- az_caper_vcv_array(
        ti$N, ti$n_all, ti$root, ti$root_edge,
        ti$ep, ti$ec, ti$el, as.integer(dim)
      )
      if (dim == 2) {
        dimnames(V) <- list(phy$tip.label, phy$tip.label)
      } else {
        dimnames(V) <- list(phy$tip.label, phy$tip.label, NULL)
      }
      class(V) <- "VCV.array"
      return(V)
    }

    cm <- .caper_clade_matrix(phy)
    cmM <- cm$clade.matrix
    cmE <- cm$edge.length
    cmEM <- cmM * cmE
    if (dim == 2) {
      V <- crossprod(cmM, cmEM)
      dimnames(V) <- list(phy$tip.label, phy$tip.label)
    } else if (compact) {
      nTip <- dim(cmM)[2L]
      max.node.depth <- max(colSums(cmM))
      V <- array(0, dim = c(nTip, nTip, max.node.depth), dimnames = list(phy$tip.label, phy$tip.label, NULL))
      for (i in 1:nTip) {
        Vslice <- cmEM * cmM[, i]
        Vind <- which(Vslice > 0, arr.ind = TRUE)
        Vval <- Vslice[Vind]
        Vrle <- rle(Vind[, 2L])
        Vind[, 1L] <- unlist(mapply(seq, from = 1, Vrle$lengths))
        V[i, , ][Vind[, c(2L, 1L)]] <- Vval
      }
    } else {
      V <- apply(cmEM, 2L, function(X) X * cmM)
      dims <- dim(cmM)
      V <- array(V, rep(dims, c(1L, 2L)))
      V <- aperm(V, c(2L, 3L, 1L))
    }
    class(V) <- "VCV.array"
    V
  }

  fast_pgls_blenTransform <- function(V, fixedPar, zyme = TRUE) {
    if (!isTRUE(zyme) || autozyme::is_disabled()) {
      return(autozyme::with_disabled(.orig_pgls_blenTransform(V = V, fixedPar = fixedPar)))
    }
    .az_caper_blen_transform_impl(V, fixedPar)
  }

  fast_pgls_likelihood <- function(optimPar, fixedPar, y, x, V,
                                   optim.output = TRUE, names.optim = NULL,
                                   zyme = TRUE) {
    if (!isTRUE(zyme) || autozyme::is_disabled()) {
      return(autozyme::with_disabled(
        .orig_pgls_likelihood(
          optimPar = optimPar, fixedPar = fixedPar, y = y, x = x, V = V,
          optim.output = optim.output, names.optim = names.optim
        )
      ))
    }
    if (!is.null(names.optim)) names(optimPar) <- names.optim
    allPar <- c(optimPar, fixedPar)
    ti <- attr(V, "az_caper_ti")
    use_native <- .az_caper_has_native()
    res <- .az_caper_eval_gls_from_ti(ti, V, y, x, allPar, optim.output = optim.output, use_native = use_native)
    if (optim.output) return(res)
    list(ll = res$ll, mu = res$mu, s2 = res$s2)
  }

  fast_pgls <- function(formula, data, lambda = 1.0, kappa = 1.0, delta = 1.0,
                        param.CI = 0.95, control = list(fnscale = -1),
                        bounds = NULL, zyme = TRUE) {
    dname <- deparse(substitute(data))
    call <- match.call()
    if ("zyme" %in% names(call)) call[["zyme"]] <- NULL

    if (!isTRUE(zyme) || autozyme::is_disabled()) {
      res <- autozyme::with_disabled(
        .orig_pgls(
          formula = formula, data = data, lambda = lambda, kappa = kappa,
          delta = delta, param.CI = param.CI, control = control, bounds = bounds
        )
      )
      res$call <- call
      res$dname <- dname
      return(res)
    }

    phylo.residuals.scale <- function(V) {
      iV <- solve(V, tol = .Machine$double.eps)
      svdV <- La.svd(iV)
      D <- svdV$u %*% diag(sqrt(svdV$d)) %*% svdV$v
      t(D)
    }

    if (!inherits(data, "comparative.data")) stop("data is not a 'comparative' data object.")

    miss <- stats::model.frame(formula, data$data, na.action = stats::na.pass)
    miss.na <- apply(miss, 1L, function(X) any(is.na(X)))
    if (any(miss.na)) {
      miss.names <- data$phy$tip.label[miss.na]
      data <- data[-which(miss.na), ]
    }

    m <- stats::model.frame(formula, data$data)
    y <- m[, 1L]
    x <- stats::model.matrix(formula, m)
    k <- ncol(x)
    namey <- names(m)[1L]

    xVar <- apply(x, 2L, stats::var)[-1L]
    badCols <- xVar < .Machine$double.eps
    if (any(badCols)) {
      stop("Model matrix contains columns with zero variance: ", paste(names(xVar)[badCols], collapse = ", "))
    }

    use_native <- .az_caper_has_native()

    had_null_vcv <- is.null(data$vcv)
    if (had_null_vcv) {
      V <- if (kappa == 1) {
        fast_VCV_array(data$phy, dim = 2)
      } else {
        fast_VCV_array(data$phy, dim = 3)
      }
      data$vcv <- V
    } else {
      V <- data$vcv
    }

    n <- nrow(data$data)

    if (!is.null(param.CI)) {
      if (!is.numeric(param.CI) || param.CI <= 0 || param.CI > 1) {
        stop("param.CI is not a number between 0 and 1.")
      }
    }

    usrBounds <- bounds
    bounds <- list(kappa = c(1e-6, 3), lambda = c(1e-6, 1), delta = c(1e-6, 3))
    if (!is.null(usrBounds)) {
      if (!is.list(usrBounds)) {
        stop("Bounds must be a list of named bounds for any or all of kappa, lambda and delta")
      }
      usrNames <- names(usrBounds)
      badNames <- setdiff(usrNames, c("kappa", "lambda", "delta"))
      if (length(badNames) > 0L) {
        stop("The list of bounds contains names other than kappa, lambda and delta")
      }
      for (unm in usrNames) {
        bounds[unm] <- usrBounds[unm]
      }
    }

    parVals <- list(kappa = kappa, lambda = lambda, delta = delta)
    for (i in seq_along(parVals)) {
      p <- parVals[[i]]
      pnm <- names(parVals)[i]
      if (length(p) > 1L) stop(pnm, " not of length one.")
      if (is.character(p) & p != "ML") stop(pnm, " is character and not 'ML'.")
      bnds <- bounds[[pnm]]
      if (length(bnds) > 2L) stop("Bounds specified for ", pnm, " not of length one.")
      if (!is.numeric(bnds)) stop("Non-numeric bounds specified for ", pnm, ".")
      if (any(bnds < 0)) stop("Negative values in bounds specified for ", pnm, ".")
      lb <- bnds[1L]
      ub <- bnds[2L]
      if (lb > ub) stop("Lower bound greater than upper bound for ", pnm, ".")
      if (is.numeric(p) & (p < lb | p > ub)) {
        stop(sprintf("%s value (%0.2f) is out of specified bounds [%0.2f, %0.2f]", pnm, p, lb, ub))
      }
    }

    if (kappa != 1 && length(dim(V)) != 3L) stop("3D VCV.array needed for kappa transformation.")

    ti_cand <- .az_caper_make_tree_ws(data$phy, use_native)
    ti <- if (had_null_vcv || .az_caper_verify_vcv_matches_tree(V, ti_cand, use_native)) ti_cand else NULL

    mlVals <- sapply(parVals, "==", "ML")
    if (any(mlVals)) {
      parVals[mlVals] <- lapply(bounds, mean)[mlVals]
      parVals <- as.numeric(parVals)
      names(parVals) <- c("kappa", "lambda", "delta")
      optimPar <- parVals[mlVals]
      fixedPar <- parVals[!mlVals]
      lower.b <- sapply(bounds, "[", 1L)[mlVals]
      upper.b <- sapply(bounds, "[", 2L)[mlVals]
      opt_names <- names(optimPar)

      obj_fn <- function(p) {
        names(p) <- opt_names
        as.double(.az_caper_eval_gls_from_ti(
          ti, V, y, x, c(p, fixedPar), optim.output = TRUE, use_native = use_native
        ))
      }
      optim.param.vals <- stats::optim(
        optimPar,
        fn = obj_fn,
        method = "L-BFGS-B",
        control = control,
        upper = upper.b,
        lower = lower.b
      )
      if (optim.param.vals$convergence != "0") {
        stop("Problem with optim:", optim.param.vals$convergence, optim.param.vals$message)
      }
      fixedPar <- c(optim.param.vals$par, fixedPar)
      fixedPar <- fixedPar[c("kappa", "lambda", "delta")]
    } else {
      fixedPar <- as.numeric(parVals)
      names(fixedPar) <- c("kappa", "lambda", "delta")
    }

    ll <- .az_caper_eval_gls_from_ti(ti, V, y, x, fixedPar, optim.output = FALSE, use_native = use_native)
    log.lik <- ll$ll

    if (!is.null(ti) && isTRUE(use_native) && !is.null(ti$ext)) {
      Vt <- az_caper_tree_blen_transform(
        ti$ext,
        as.double(fixedPar["kappa"]),
        as.double(fixedPar["lambda"]),
        as.double(fixedPar["delta"])
      )
      dimnames(Vt) <- list(data$phy$tip.label, data$phy$tip.label)
      attr(Vt, "blenTransform") <- fixedPar
    } else {
      Vt <- .az_caper_blen_transform_impl(V, fixedPar)
    }

    aic <- -2 * log.lik + 2 * k
    aicc <- -2 * log.lik + 2 * k + ((2 * k * (k + 1)) / (n - k - 1))

    coeffs <- ll$mu
    names(coeffs) <- colnames(x)
    varNames <- names(m)
    pred <- x %*% ll$mu
    res <- y - pred

    pres <- NULL
    if (isTRUE(use_native)) {
      pres <- az_caper_phyres_dsyevd(Vt, as.double(res))
    }
    if (is.null(pres)) {
      pres <- phylo.residuals.scale(Vt) %*% res
    }

    fm <- list(coef = coeffs, aic = aic, log.lik = log.lik)
    RMS <- ll$s2
    RSSQ <- ll$s2 * (n - k)

    xdummy <- matrix(rep(1, length(y)))
    nullMod <- .az_caper_eval_gls_from_ti(ti, V, y, xdummy, fixedPar, optim.output = FALSE, use_native = use_native)
    NMS <- nullMod$s2
    NSSQ <- nullMod$s2 * (n - 1)

    errMat <- ll$inv_xVix * RMS[1L]
    dimnames(errMat) <- list(colnames(x), colnames(x))
    sterr <- sqrt(diag(errMat))

    RET <- list(
      model = fm, formula = formula, call = call, RMS = RMS, NMS = NMS,
      NSSQ = NSSQ[1L], RSSQ = RSSQ[1L], aic = aic, aicc = aicc, n = n, k = k,
      sterr = sterr, fitted = pred, residuals = res, phyres = pres,
      x = x, data = data, varNames = varNames, y = y, param = fixedPar, mlVals = mlVals,
      namey = namey, bounds = bounds, Vt = Vt, dname = dname
    )
    class(RET) <- "pgls"

    if (any(miss.na)) {
      RET$na.action <- structure(which(miss.na), class = "omit", .Names = miss.names)
    }

    if (!is.null(param.CI) && any(mlVals)) {
      param.CI.list <- list(kappa = NULL, lambda = NULL, delta = NULL)
      mlNames <- names(mlVals)[which(mlVals)]
      for (param in mlNames) {
        param.CI.list[[param]] <- .az_caper_confint_internal(
          RET, param, param.CI, ti = ti, use_native = use_native
        )
      }
      RET$param.CI <- param.CI.list
    }
    RET
  }

  fast_pgls_confint <- function(pgls, which = c("lambda", "kappa", "delta"),
                                param.CI = 0.95, zyme = TRUE) {
    if (!isTRUE(zyme) || autozyme::is_disabled()) {
      return(autozyme::with_disabled(
        .orig_pgls_confint(pgls = pgls, which = which, param.CI = param.CI)
      ))
    }
    .az_caper_confint_internal(
      pgls, which = which, param.CI = param.CI,
      ti = NULL, use_native = .az_caper_has_native()
    )
  }

  fast_pgls_profile <- function(pgls, which = c("lambda", "kappa", "delta"),
                                N = 50, param.CI = NULL, zyme = TRUE) {
    if (!isTRUE(zyme) || autozyme::is_disabled()) {
      return(autozyme::with_disabled(
        .orig_pgls_profile(pgls = pgls, which = which, N = N, param.CI = param.CI)
      ))
    }
    which <- match.arg(which)
    V <- pgls$data$vcv
    if (identical(which, "kappa") && length(dim(V)) < 3L) {
      stop("Kappa transformation requires a 3 dimensional VCV array.")
    }

    bnds <- pgls$bounds[[which]]
    x_seq <- seq(from = bnds[1L], to = bnds[2L], length = N)

    pars <- matrix(pgls$param, nrow = N, ncol = 3L, byrow = TRUE)
    colnames(pars) <- names(pgls$param)
    pars[, which] <- x_seq

    use_native <- .az_caper_has_native()
    ti <- NULL
    if (!is.null(pgls$data$phy)) {
      ti_c <- .az_caper_make_tree_ws(pgls$data$phy, use_native)
      if (.az_caper_verify_vcv_matches_tree(V, ti_c, use_native)) ti <- ti_c
    }

    logLik <- vapply(seq_along(x_seq), function(idx) {
      as.double(.az_caper_eval_gls_from_ti(
        ti, V, pgls$y, pgls$x, pars[idx, ], optim.output = TRUE, use_native = use_native
      ))
    }, numeric(1L))

    RET <- list(
      x = x_seq, logLik = logLik, which = which, pars = pgls$param,
      dname = pgls$dname, formula = pgls$formula
    )
    class(RET) <- "pgls.profile"

    if (!is.null(pgls$param.CI[which])) {
      RET$ci <- pgls$param.CI[[which]]
    } else if (!is.null(param.CI)) {
      RET$ci <- .az_caper_confint_internal(pgls, which, param.CI, ti = ti, use_native = use_native)
    }
    RET
  }

  .az_caper_on_deactivate <- function() {
    tryCatch(az_caper_clear_cache(), error = function(e) NULL)
    invisible(NULL)
  }

  # =========================================================================
  # Smoke recipe (load / call / save) — mirrors reference.R / evaluate.R
  # =========================================================================

  .caper_pgls_smoke_load <- function(task_dir, tier) {
    suppressPackageStartupMessages({
      library(ape)
      library(MASS)
      library(mvtnorm)
      library(caper)
    })
    task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
    ds <- Filter(function(d) identical(d$tier, tier), task$datasets)
    if (length(ds) == 0L) {
      stop("no dataset for tier '", tier, "' in task.yaml")
    }
    data_path <- resolve_dataset_path(task_dir, ds[[1L]]$path)
    inp <- readRDS(data_path)
    list(phy = inp$phy, df = inp$df, fmla = stats::as.formula(inp$formula))
  }

  .caper_pgls_smoke_call <- function(inputs) {
    cd <- comparative.data(
      phy = inputs$phy, data = inputs$df, names.col = taxon_id,
      vcv = FALSE, na.omit = TRUE, warn.dropped = FALSE
    )
    m_lambda <- pgls(inputs$fmla, data = cd, lambda = "ML", kappa = 1.0,  delta = 1.0,  param.CI = 0.95)
    m_kappa  <- pgls(inputs$fmla, data = cd, lambda = 1.0,  kappa = "ML", delta = 1.0,  param.CI = 0.95)
    m_delta  <- pgls(inputs$fmla, data = cd, lambda = 1.0,  kappa = 1.0,  delta = "ML", param.CI = 0.95)
    m_ld     <- pgls(inputs$fmla, data = cd, lambda = "ML", kappa = 1.0,  delta = "ML", param.CI = 0.95)
    prof_l   <- pgls.profile(m_lambda, which = "lambda", N = 25)
    anv_l    <- stats::anova(m_lambda)
    sum_l    <- summary(m_lambda)
    list(
      fits   = list(lambda = m_lambda, kappa = m_kappa, delta = m_delta, lambda_delta = m_ld),
      prof_l = prof_l,
      anv_l  = anv_l,
      sum_l  = sum_l
    )
  }

  .caper_pgls_smoke_save <- function(result, dir, tier = "small", ...) {
    pack_fit <- function(f) {
      ci_vals <- lapply(f$param.CI, function(ci) {
        if (is.null(ci)) return(NULL)
        list(
          opt      = as.numeric(ci$opt),
          bounds.p = as.numeric(ci$bounds.p),
          ci.val   = as.numeric(ci$ci.val)
        )
      })
      list(
        class     = class(f),
        log_lik   = as.numeric(f$model$log.lik),
        aic       = as.numeric(f$aic),
        aicc      = as.numeric(f$aicc),
        rms       = as.numeric(f$RMS),
        rssq      = as.numeric(f$RSSQ),
        nms       = as.numeric(f$NMS),
        nssq      = as.numeric(f$NSSQ),
        n         = as.integer(f$n),
        k         = as.integer(f$k),
        coef      = as.numeric(stats::coef(f)),
        coef_nms  = names(stats::coef(f)),
        sterr     = as.numeric(f$sterr),
        param     = as.numeric(f$param),
        param_nms = names(f$param),
        mlVals    = as.logical(f$mlVals),
        fitted    = as.numeric(f$fitted),
        residuals = as.numeric(f$residuals),
        phyres    = as.numeric(f$phyres),
        vt_diag   = as.numeric(diag(f$Vt)),
        vt_sum    = as.numeric(sum(f$Vt)),
        ci        = ci_vals
      )
    }

    bundle <- list(
      fits        = lapply(result$fits, pack_fit),
      prof_logLik = as.numeric(result$prof_l$logLik),
      prof_x      = as.numeric(result$prof_l$x),
      anova_mat   = as.matrix(result$anv_l),
      sum_coef    = as.matrix(result$sum_l$coefficients),
      sum_r2      = c(as.numeric(result$sum_l$r.squared), as.numeric(result$sum_l$adj.r.squared))
    )
    saveRDS(bundle, file.path(dir, "caper_eval.rds"))
  }

  # Keep match.call() and substitute(data) in the caller-facing frame.
  attr(fast_pgls, "autozyme_self_dispatch") <- TRUE
  register_patch(
    name     = "caper_pgls",
    upstream = "caper",
    targets  = list(
      VCV.array          = fast_VCV_array,
      pgls.blenTransform = fast_pgls_blenTransform,
      pgls.likelihood    = fast_pgls_likelihood,
      pgls               = fast_pgls,
      pgls.confint       = fast_pgls_confint,
      pgls.profile       = fast_pgls_profile
    ),
    smoke = list(
      load = .caper_pgls_smoke_load,
      call = .caper_pgls_smoke_call,
      save = .caper_pgls_smoke_save
    ),
    on_deactivate = .az_caper_on_deactivate,
    tested_against = "caper 1.0.4",
    tested_upstream_versions = list(caper = "1.0.4")
  )
}
