# Patch for ape::ace (Discrete Character Maximum-Likelihood Ancestral Reconstruction).
#
# Lifted from autozyme task `test_ape_ace`.
#
# Single namespace-function override (`ape::ace` -> `fast_ace`) backed by a
# compiled C99 + LAPACK/BLAS kernel (`src/ape_ace_core.c` + `src/ape_ace.cpp`):
#
#   1. Persistent 64-byte-aligned ExternalPtr workspace (`az_ace_ctx_create`)
#      eliminating per-evaluation R heap allocations during `nlminb` / `nlm`.
#   2. Single-call direct LAPACK inside C for BOTH symmetric (`ER`, `SYM`,
#      symmetric custom `model` via `dsyevr` + `dgesv`/`dgecon`) and asymmetric
#      (`ARD`, asymmetric custom `model` via `dgeev` + real/complex `gesv`/`gecon`
#      preserving `CPLXSXP` `lik.anc` and exact `La_solve` error propagation).
#   3. Unique branch-length transition table + O(K) 1-hot tip column lookup +
#      64B-aligned `dgemv`/`zgemm` postorder pruning + 80-bit `long double` sums.
#   4. O(N * K^2) joint-scaled rerooting (`az_ace_reroot_joint`, real & complex)
#      for `CI = TRUE, marginal = FALSE`.
#   5. Continuous traits (`type = "continuous"`), `zyme = FALSE`, and
#      `autozyme::is_disabled()` delegate directly to upstream `ape::ace`
#      without double-evaluating `phy`. `AUTOZYME_DISABLE_NATIVE=1` (or
#      `AUTOZYME_PORTABLE_KERNEL=0`) runs the pure-R deduplicated fallback.
#
# Patch kind: namespace function + compiled C99/Rcpp kernel. Deterministic,
# single-threaded (no user-facing parallelism knob in upstream `ape::ace`).
#
# Packaged Platform R benchmarks for type = "discrete", model = "SYM"
# (6–7 states) measured 33–89×. Local Windows audit timings for default
# discrete ER were 39–116× on the five task trees and 2.5–10× at 10–40
# states. ER with use.eigen = FALSE measured 1.1–3.8×. The default
# type = "continuous" delegates to unmodified upstream (1×).

if (requireNamespace("ape", quietly = TRUE)) {

  .orig_ace   <- utils::getFromNamespace("ace",     "ape")
  .getSEs_ape <- utils::getFromNamespace(".getSEs", "ape")

  .az_ace_native_state <- new.env(parent = emptyenv())

  .az_ace_native_disabled <- function() {
    isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE", unset = ""))) ||
      identical(tolower(trimws(Sys.getenv("AUTOZYME_PORTABLE_KERNEL", unset = ""))), "0")
  }

  .az_ace_has_native <- function() {
    if (.az_ace_native_disabled()) return(FALSE)
    if (isTRUE(.az_ace_native_state$ready)) return(TRUE)
    if (identical(.az_ace_native_state$failed, TRUE)) return(FALSE)

    blas_path <- tryCatch(as.character(utils::sessionInfo()$BLAS)[1L], error = function(e) "")
    if (is.na(blas_path)) blas_path <- ""
    lapack_path <- tryCatch(as.character(base::La_library())[1L], error = function(e) "")
    if (is.na(lapack_path)) lapack_path <- ""

    err_msg <- NULL
    ok <- tryCatch(
      isTRUE(az_ace_probe_symbols(blas_path, lapack_path)),
      error = function(e) {
        err_msg <<- conditionMessage(e)
        FALSE
      }
    )
    if (ok) {
      .az_ace_native_state$ready <- TRUE
      return(TRUE)
    }

    .az_ace_native_state$failed <- TRUE
    reason <- if (!is.null(err_msg)) err_msg else "BLAS/LAPACK symbol resolution failed"
    warning(
      sprintf(
        "autozyme ape::ace native kernel unavailable (%s); falling back to pure-R path (speedup will be substantially lower).",
        reason
      ),
      call. = FALSE
    )
    FALSE
  }

  # Pure-R deduplicated fallback when `AUTOZYME_DISABLE_NATIVE=1` or native
  # BLAS/LAPACK symbol resolution fails.
  .az_prune_pure_r_dedup <- function(GAMMA, invGAMMA, lambda, u_el, el_uidx1, liks_init,
                                     e1, e2, nb_tip, nb_node, nl, output_liks = FALSE) {
    n_u <- length(u_el)
    P_list <- vector("list", n_u)
    E_u <- exp(tcrossprod(lambda, u_el))
    for (u in seq_len(n_u)) {
      P_list[[u]] <- (GAMMA %*% diag(E_u[, u], nl, nl)) %*% invGAMMA
    }
    liks <- liks_init
    comp <- numeric(nb_tip + nb_node)
    for (i in seq(from = 1L, by = 2L, length.out = nb_node)) {
      j <- i + 1L
      anc <- e1[i]
      vl <- P_list[[el_uidx1[i]]] %*% liks[e2[i], ]
      vr <- P_list[[el_uidx1[j]]] %*% liks[e2[j], ]
      v  <- vl * vr
      ca <- sum(v)
      comp[anc] <- ca
      liks[anc, ] <- v / ca
    }
    if (output_liks) return(liks[-seq_len(nb_tip), , drop = FALSE])
    dev <- -2.0 * sum(log(comp[-seq_len(nb_tip)]))
    if (is.na(dev)) Inf else dev
  }

  fast_ace <- function(x, phy, type = "continuous",
                       method = if (type == "continuous") "REML" else "ML",
                       CI = TRUE,
                       model = if (type == "continuous") "BM" else "ER",
                       scaled = TRUE, kappa = 1, corStruct = NULL, ip = 0.1,
                       use.expm = FALSE, use.eigen = TRUE, marginal = FALSE,
                       zyme = TRUE) {
    mc <- match.call()
    mc_clean <- mc
    if ("zyme" %in% names(mc_clean)) mc_clean[["zyme"]] <- NULL

    # Check escape / non-discrete BEFORE touching `phy` so expressions like
    # `ace(y, multi2di(tree))` are evaluated at most once.
    upstream <- function() {
      res <- .orig_ace(
        x = x, phy = phy, type = type, method = method, CI = CI,
        model = model, scaled = scaled, kappa = kappa, corStruct = corStruct,
        ip = ip, use.expm = use.expm, use.eigen = use.eigen, marginal = marginal
      )
      res$call <- mc_clean
      return(res)
    }

    if (!isTRUE(zyme) || autozyme::is_disabled()) return(upstream())
    type_resolved <- match.arg(type, c("continuous", "discrete"))
    if (type_resolved != "discrete") return(upstream())

    if (!inherits(phy, "phylo"))
      stop("object \"phy\" is not of class \"phylo\"")
    if (is.null(phy$edge.length))
      stop("tree has no branch lengths")

    nb.tip  <- length(phy$tip.label)
    nb.node <- phy$Nnode
    if (nb.node != nb.tip - 1L)
      stop("\"phy\" is not rooted AND fully dichotomous.")
    # A singleton can offset a trifurcation in the node count. Validate
    # both pairwise loops before transforming x or raising lengths to kappa.
    phy_ord <- ape::reorder.phylo(phy, "postorder")
    odd_idx <- seq(from = 1L, by = 2L, length.out = nb.node)
    e1 <- phy_ord$edge[, 1L]
    if (!identical(e1[odd_idx], e1[odd_idx + 1L])) {
      phy_ord <- ape::reorder.phylo(phy, "pruningwise")
      e1 <- phy_ord$edge[, 1L]
    }
    deg_total <- tabulate(e1, nbins = nb.tip + nb.node)
    if (length(e1) != 2L * nb.node ||
        !identical(e1[odd_idx], e1[odd_idx + 1L]) ||
        any(deg_total[nb.tip + seq_len(nb.node)] != 2L)) {
      return(autozyme::with_disabled(upstream()))
    }
    if (length(x) != nb.tip)
      stop("length of phenotypic and of phylogenetic data do not match.")
    if (!is.null(names(x))) {
      if (all(names(x) %in% phy$tip.label))
        x <- x[phy$tip.label]
      else warning("the names of 'x' and the tip labels of the tree do not match: the former were ignored in the analysis.")
    }
    obj <- list()
    if (kappa != 1)
      phy_ord$edge.length <- phy_ord$edge.length^kappa

    if (method != "ML")
      stop("only ML estimation is possible for discrete characters.")
    if (any(phy_ord$edge.length < 0))
      stop("some branches have negative length")
    if (!is.factor(x))
      x <- factor(x)
    nl   <- nlevels(x)
    lvls <- levels(x)
    x    <- as.integer(x)

    if (is.character(model)) {
      rate <- matrix(NA, nl, nl)
      switch(model,
        ER = np <- rate[] <- 1,
        ARD = {
          np <- nl * (nl - 1)
          rate[col(rate) != row(rate)] <- 1:np
        },
        SYM = {
          np <- nl * (nl - 1) / 2
          sel <- col(rate) < row(rate)
          rate[sel] <- 1:np
          rate <- t(rate)
          rate[sel] <- 1:np
        }
      )
    } else {
      if (ncol(model) != nrow(model))
        stop("the matrix given as 'model' is not square")
      if (ncol(model) != nl)
        stop("the matrix 'model' must have as many rows as the number of categories in 'x'")
      rate <- model
      np <- max(rate)
    }

    index.matrix <- rate
    tmp_diag <- cbind(1:nl, 1:nl)
    index.matrix[tmp_diag] <- NA
    rate[tmp_diag] <- 0
    rate[rate == 0] <- np + 1

    TIPS <- 1:nb.tip
    e2 <- phy_ord$edge[, 2L]
    EL <- as.double(phy_ord$edge.length)

    u_el     <- unique(EL)
    el_uidx1 <- match(EL, u_el)
    el_uidx0 <- as.integer(el_uidx1 - 1L)

    has_native <- .az_ace_has_native()

    e1_0       <- as.integer(e1 - 1L)
    e2_0       <- as.integer(e2 - 1L)
    tip_state0 <- ifelse(is.na(x), -1L, as.integer(x - 1L))
    rate_map0  <- as.integer(rate - 1L)
    is_sym_struct <- isSymmetric.matrix(rate)

    ctx <- NULL
    liks_init <- NULL
    if (has_native) {
      ctx <- az_ace_ctx_create(
        as.integer(nb.tip), as.integer(nb.node), as.integer(nl), as.integer(np),
        e1_0, e2_0, el_uidx0, u_el, tip_state0, deg_total, rate_map0
      )
    } else {
      liks_init <- matrix(0.0, nb.tip + nb.node, nl)
      valid_tips <- which(!is.na(x))
      liks_init[cbind(valid_tips, x[valid_tips])] <- 1.0
      if (anyNA(x)) liks_init[which(is.na(x)), ] <- 1.0
    }

    Q <- matrix(0.0, nl, nl)

    if (use.eigen) {
      if (has_native) {
        if (is_sym_struct) {
          dev <- function(p, output.liks = FALSE) {
            az_ace_ctx_eval_sym(ctx, as.double(p), as.logical(output.liks))
          }
        } else {
          dev <- function(p, output.liks = FALSE) {
            az_ace_ctx_eval_gen(ctx, as.double(p), as.logical(output.liks))
          }
        }
      } else {
        dev <- function(p, output.liks = FALSE) {
          if (any(is.nan(p)) || any(is.infinite(p))) return(1e+50)
          Q[] <- c(p, 0.0)[rate]
          diag(Q) <- -rowSums(Q)
          decompo  <- if (is_sym_struct) eigen(Q, symmetric = TRUE) else eigen(Q)
          lambda   <- decompo$values
          GAMMA    <- decompo$vectors
          invGAMMA <- solve(GAMMA)
          .az_prune_pure_r_dedup(
            GAMMA, invGAMMA, lambda, u_el, el_uidx1, liks_init,
            e1, e2, nb.tip, nb.node, nl, output_liks = output.liks
          )
        }
      }
    } else {
      if (!requireNamespace("expm", quietly = TRUE) && use.expm) {
        warning("package 'expm' not available; using function 'matexpo' from 'ape'")
        use.expm <- FALSE
      }
      E_fn <- if (use.expm) expm::expm else ape::matexpo
      dev <- function(p, output.liks = FALSE) {
        if (any(is.nan(p)) || any(is.infinite(p))) return(1e+50)
        Q[] <- c(p, 0.0)[rate]
        diag(Q) <- -rowSums(Q)
        P_stack <- array(0.0, dim = c(nl, nl, length(u_el)))
        for (u in seq_along(u_el)) P_stack[, , u] <- as.matrix(E_fn(Q * u_el[u]))
        if (has_native) {
          return(az_ace_ctx_eval_pstack(ctx, P_stack, as.logical(output.liks)))
        }
        liks <- liks_init
        comp <- numeric(nb.tip + nb.node)
        for (i in seq(from = 1L, by = 2L, length.out = nb.node)) {
          j <- i + 1L
          anc <- e1[i]
          v <- (P_stack[, , el_uidx1[i]] %*% liks[e2[i], ]) * (P_stack[, , el_uidx1[j]] %*% liks[e2[j], ])
          comp[anc] <- sum(v)
          liks[anc, ] <- v / comp[anc]
        }
        if (output.liks) return(liks[-TIPS, , drop = FALSE])
        dval <- -2.0 * sum(log(comp[-TIPS]))
        if (is.na(dval)) Inf else dval
      }
    }

    out <- stats::nlminb(rep(ip, length.out = np), function(p) dev(p),
                         lower = rep(0, np), upper = rep(1e+50, np))
    obj$loglik <- -out$objective / 2
    obj$rates  <- out$par

    oldwarn <- options("warn")
    options(warn = -1)
    out.nlm <- try(stats::nlm(function(p) dev(p), p = obj$rates,
                              iterlim = 1, stepmax = 0, hessian = TRUE),
                   silent = TRUE)
    options(oldwarn)

    obj$se <- if (inherits(out.nlm, "try-error")) {
      warning("model fit suspicious: gradients apparently non-finite")
      rep(NaN, np)
    } else {
      .getSEs_ape(out.nlm)
    }
    obj$index.matrix <- index.matrix

    if (CI) {
      la <- dev(obj$rates, TRUE)
      if (!is.matrix(la) || nrow(la) != nb.node || ncol(la) != nl) {
        stop("internal error: ancestral likelihood evaluation did not return an nb.node x nl matrix")
      }
      if (!marginal) {
        Q[] <- c(obj$rates, 0.0)[rate]
        diag(Q) <- -rowSums(Q)
        is_int_edge <- e2 > nb.tip
        if (any(is_int_edge)) {
          u_int_el <- unique(EL[is_int_edge])
          P_int <- array(0.0, dim = c(nl, nl, length(u_int_el)))
          for (u in seq_along(u_int_el)) P_int[, , u] <- ape::matexpo(Q * u_int_el[u])
          int_uidx0 <- integer(length(EL))
          int_uidx0[!is_int_edge] <- -1L
          int_uidx0[is_int_edge]  <- as.integer(match(EL[is_int_edge], u_int_el) - 1L)
          if (has_native) {
            la <- az_ace_reroot_joint(
              la, as.integer(nb.tip), as.integer(nb.node), as.integer(nl),
              e1_0, e2_0, int_uidx0, P_int
            )
          } else {
            for (i in seq(to = 1L, by = -2L, length.out = nb.node)) {
              anc <- e1[i] - nb.tip
              des1 <- e2[i] - nb.tip
              if (des1 > 0L) {
                P <- P_int[, , int_uidx0[i] + 1L]
                tmp <- la[anc, ] / as.vector(la[des1, ] %*% P)
                v1 <- as.vector(tmp %*% P) * la[des1, ]
                la[des1, ] <- v1 / sum(v1)
              }
              j <- i + 1L
              des2 <- e2[j] - nb.tip
              if (des2 > 0L) {
                P <- P_int[, , int_uidx0[j] + 1L]
                tmp <- la[anc, ] / as.vector(la[des2, ] %*% P)
                v2 <- as.vector(tmp %*% P) * la[des2, ]
                la[des2, ] <- v2 / sum(v2)
              }
            }
          }
        }
      }
      rownames(la) <- nb.tip + 1:nb.node
      colnames(la) <- lvls
      obj$lik.anc <- la
    }

    if (!is.null(phy$node.label)) {
      if (!is.null(obj$ace))     names(obj$ace)       <- phy$node.label
      if (!is.null(obj$CI95))    rownames(obj$CI95)   <- phy$node.label
      if (!is.null(obj$lik.anc)) rownames(obj$lik.anc) <- phy$node.label
    }
    obj$call <- mc_clean
    class(obj) <- "ace"
    obj
  }

  # ============================================================
  # Smoke recipe (load / call / save) — mirrors reference.R / evaluate.R
  # ============================================================
  .ape_ace_smoke_load <- function(task_dir, tier) {
    suppressPackageStartupMessages(library(ape))
    task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
    ds <- Filter(function(d) identical(d$tier, tier), task$datasets)
    if (length(ds) == 0L) {
      stop("no dataset for tier '", tier, "' in task.yaml")
    }
    data_path <- resolve_dataset_path(task_dir, ds[[1]]$path)
    inp <- readRDS(data_path)
    list(x = inp$x, phy = inp$phy)
  }

  .ape_ace_smoke_call <- function(inputs) {
    ace(
      inputs$x, inputs$phy,
      type      = "discrete",
      method    = "ML",
      CI        = TRUE,
      model     = "SYM",
      use.eigen = TRUE,
      marginal  = FALSE
    )
  }

  .ape_ace_smoke_save <- function(result, dir, tier = "small", ...) {
    saveRDS(result, file.path(dir, "ace_fit.rds"))
  }

  register_patch(
    name     = "ape_ace",
    upstream = "ape",
    targets  = list(
      ace = fast_ace
    ),
    smoke = list(
      load = .ape_ace_smoke_load,
      call = .ape_ace_smoke_call,
      save = .ape_ace_smoke_save
    ),
    tested_against = "ape 5.8.1",
    tested_upstream_versions = list(ape = "5.8.1")
  )
}
