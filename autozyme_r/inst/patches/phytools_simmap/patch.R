# Patch for phytools::make.simmap and phytools::fitMk
# (Stochastic Character Mapping & Discrete-Character Mk Model Fitting).
#
# Lifted from autozyme task `test_phytools_simmap`.
#
# Two coordinated namespace-function overrides in `phytools` backed by a
# compiled C99 + runtime-resolved BLAS/LAPACK + <Rmath.h> kernel
# (`src/phytools_simmap_core.c` + `src/phytools_simmap.cpp`):
#
#   1. `phytools::fitMk` -> `fast_fitMk`:
#        Pre-indexes postorder CSR parent topology and unique branch lengths once
#        per tree, runs zero-GC C99 pruning in a persistent 64B-aligned
#        ExternalPtr workspace using `ape`'s native `mat_expo` (with L1
#        `vmaxget`/`vmaxset` heap recycling) for symmetric `Q` and a C99 port of
#        `expm::expm(method = "Higham08.b")` (with automatic R `.EXPM` fallback)
#        for asymmetric `Q`. Returns a self-contained, `saveRDS`/`readRDS`-safe
#        `obj$lik` closure that lazily rebuilds dead ExternalPtrs or falls back
#        to pure R when `autozyme` is unloaded or native kernels are disabled.
#        Delegates `opt.method == "optimParallel"`, `lik.func != "lik"`, and
#        `pi == "mle"` directly to unmodified upstream `phytools::fitMk`.
#
#   2. `phytools::make.simmap` -> `fast_make_simmap`:
#        For `Q = "empirical"` and user-supplied `Q` (with matching dimnames),
#        precomputes unique branch transition matrices `EXPM(Q * u_el)` once
#        across all `nsim` replicates and runs bit-exact `<Rmath.h>` Gillespie
#        rejection-sampled stochastic character mapping (`az_phytools_simmap_batch`),
#        preserving exact `.Random.seed`, NaN/impossible-data error parity,
#        periodic `R_CheckUserInterrupt()` inside rejection loops, and custom
#        tree attributes. `Q = "mcmc"` delegates its outer MCMC loop to upstream
#        (still accelerating inner `fitMk` calls); unnamed/misordered `Q`
#        delegates to upstream `smap`.
#
# Escape hatches & portable fallback:
#   - `zyme = FALSE` or `autozyme::is_disabled()` runs 100% unmodified upstream
#     `phytools::fitMk` / `phytools::make.simmap` via `autozyme::with_disabled()`.
#   - `AUTOZYME_DISABLE_NATIVE=1` or `AUTOZYME_PORTABLE_KERNEL=0` disables the
#     C99 kernels and uses the pure-R deduplicated `fitMk` path + upstream `smap`.
#
# Patch kind: namespace functions + compiled C99/Rcpp kernel. Single-threaded
# (no built-in parallelism knob in upstream `make.simmap` / default `fitMk`).

if (requireNamespace("phytools", quietly = TRUE)) {

  .orig_fitMk       <- utils::getFromNamespace("fitMk",       "phytools")
  .orig_make_simmap <- utils::getFromNamespace("make.simmap", "phytools")

  .az_simmap_native_state <- new.env(parent = emptyenv())

  .az_simmap_native_disabled <- function() {
    isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE", unset = ""))) ||
      isTRUE(.az_truthy(Sys.getenv("DISABLE_NATIVE_KERNELS", unset = ""))) ||
      identical(tolower(trimws(Sys.getenv("AUTOZYME_PORTABLE_KERNEL", unset = ""))), "0")
  }

  .az_simmap_has_native <- function() {
    if (.az_simmap_native_disabled()) return(FALSE)
    if (isTRUE(.az_simmap_native_state$ready)) return(TRUE)
    if (identical(.az_simmap_native_state$failed, TRUE)) return(FALSE)

    blas_path <- tryCatch(as.character(utils::sessionInfo()$BLAS)[1L], error = function(e) "")
    if (is.na(blas_path)) blas_path <- ""
    lapack_path <- tryCatch(as.character(base::La_library())[1L], error = function(e) "")
    if (is.na(lapack_path)) lapack_path <- ""

    err_msg <- NULL
    la_ok <- tryCatch(
      isTRUE(az_phytools_probe_symbols(blas_path, lapack_path)),
      error = function(e) {
        err_msg <<- conditionMessage(e)
        FALSE
      }
    )
    mat_sym <- if (la_ok) {
      tryCatch(
        base::getNativeSymbolInfo("mat_expo", PACKAGE = "ape")$address,
        error = function(e) {
          err_msg <<- conditionMessage(e)
          NULL
        }
      )
    } else {
      NULL
    }

    if (la_ok && !is.null(mat_sym)) {
      .az_simmap_native_state$mat_expo_sym <- mat_sym
      .az_simmap_native_state$ready        <- TRUE
      return(TRUE)
    }

    .az_simmap_native_state$failed <- TRUE
    reason <- if (!is.null(err_msg)) err_msg else "BLAS/LAPACK or ape::mat_expo symbol resolution failed"
    warning(
      sprintf(
        "autozyme phytools_simmap native kernel unavailable (%s); falling back to pure-R path (speedup will be substantially lower).",
        reason
      ),
      call. = FALSE
    )
    FALSE
  }

  # Pre-index postorder parent CSR topology once per tree (`O(N)` instead of `O(N^2)` `which()`)
  .az_index_postorder <- function(pw, N, M) {
    e1 <- pw$edge[, 1L]
    e2 <- pw$edge[, 2L]
    el <- as.double(pw$edge.length)
    parents <- unique(e1)
    n_p <- length(parents)

    p_rank <- integer(N + M)
    p_rank[parents] <- seq_len(n_p)
    erank <- p_rank[e1]
    ord_e <- order(erank) # stable sort preserves edge row order within each parent
    counts <- tabulate(erank, nbins = n_p)
    edge_off <- c(0L, cumsum(counts))

    u_el <- unique(el)
    el_uidx1 <- match(el, u_el)

    list(
      parents      = parents,
      root         = min(parents),
      ord_e        = ord_e,
      parent_node0 = as.integer(parents - 1L),
      edge_off     = as.integer(edge_off),
      child_node0  = as.integer(e2[ord_e] - 1L),
      edge_uidx0   = as.integer(el_uidx1[ord_e] - 1L),
      el_uidx1     = el_uidx1,
      u_el         = u_el
    )
  }

  # Pure-R deduplicated fallback when `AUTOZYME_DISABLE_NATIVE=1`
  .az_fitmk_lik_pure_r <- function(Q, topo, xx, N, M, m, pi, EXPM_fn,
                                   output_liks = FALSE, output_pi = FALSE) {
    if (any(is.nan(Q)) || any(is.infinite(Q))) return(1e+50)
    n_u <- length(topo$u_el)
    P_list <- vector("list", n_u)
    for (u in seq_len(n_u)) {
      P_list[[u]] <- EXPM_fn(Q * topo$u_el[u])
    }
    liks <- rbind(xx, matrix(0.0, M, m, dimnames = list(seq_len(M) + N, colnames(xx))))
    comp <- numeric(N + M)
    parents  <- topo$parents
    root     <- topo$root
    edge_off <- topo$edge_off
    ch_nodes <- topo$child_node0 + 1L
    e_uidx1  <- topo$edge_uidx0 + 1L

    for (p_i in seq_along(parents)) {
      anc <- parents[p_i]
      vv <- rep(1.0, m)
      for (idx in seq.int(edge_off[p_i] + 1L, edge_off[p_i + 1L])) {
        vv <- vv * as.vector(P_list[[e_uidx1[idx]]] %*% liks[ch_nodes[idx], ])
      }
      if (anc == root) {
        if (is.numeric(pi)) {
          vv <- vv * pi
        } else if (pi[1L] == "fitzjohn") {
          D <- vv
          sD <- sum(D)
          pi <- D / sD
          vv <- (D * D) / sD
        }
      }
      ca <- sum(vv)
      comp[anc] <- ca
      liks[anc, ] <- vv / ca
    }
    if (output_liks) return(liks[seq_len(M) + N, , drop = FALSE])
    if (output_pi)   return(pi)
    logL <- -sum(log(comp[seq_len(M) + N]))
    if (is.na(logL)) Inf else logL
  }

  # =========================================================================
  # Drop-in replacement for `phytools::fitMk`
  # =========================================================================

  fast_fitMk <- function(tree, x, model = "SYM", fixedQ = NULL, ..., zyme = TRUE) {
    if (!isTRUE(zyme) || autozyme::is_disabled()) {
      return(autozyme::with_disabled(
        .orig_fitMk(tree, x, model = model, fixedQ = fixedQ, ...)
      ))
    }

    dots <- list(...)
    opt.method <- if (!is.null(dots$opt.method)) dots$opt.method else "nlminb"
    lik.func   <- if (!is.null(dots$lik.func))   dots$lik.func   else "lik"

    # Delegate non-default `optimParallel`, `pruning`, `parallel`, or `pi="mle"` directly to upstream
    pi_arg <- if (!is.null(dots$pi)) dots$pi else "equal"
    if (opt.method == "optimParallel" || lik.func != "lik" ||
        (!is.numeric(pi_arg) && identical(pi_arg[1L], "mle"))) {
      return(autozyme::with_disabled(
        .orig_fitMk(tree, x, model = model, fixedQ = fixedQ, ...)
      ))
    }

    output.liks <- if (!is.null(dots$output.liks)) dots$output.liks else FALSE
    smart_start <- if (!is.null(dots$smart_start)) dots$smart_start else FALSE
    q.init      <- if (!is.null(dots$q.init))      dots$q.init      else length(unique(x)) / sum(tree$edge.length)
    rand_start  <- if (!is.null(dots$rand_start))  dots$rand_start  else FALSE
    min.q       <- if (!is.null(dots$min.q))       dots$min.q       else 1e-12
    max.q       <- if (!is.null(dots$max.q))       dots$max.q       else max(phytools::nodeHeights(tree)) * 100
    logscale    <- if (!is.null(dots$logscale))    dots$logscale    else FALSE

    .to_matrix  <- utils::getFromNamespace("to.matrix",  "phytools")
    .statdist   <- utils::getFromNamespace("statdist",   "phytools")
    .makeQ      <- utils::getFromNamespace("makeQ",      "phytools")
    .is_Qmatrix <- utils::getFromNamespace("is.Qmatrix", "phytools")
    .EXPM       <- utils::getFromNamespace("EXPM",       "phytools")

    N <- ape::Ntip(tree)
    M <- tree$Nnode
    if (is.matrix(x)) {
      x <- x[tree$tip.label, ]
      m <- ncol(x)
      states <- colnames(x)
    } else {
      x <- .to_matrix(x, sort(unique(x)))
      x <- x[tree$tip.label, ]
      m <- ncol(x)
      states <- colnames(x)
    }

    pi <- pi_arg
    if (is.numeric(pi)) root.prior <- "given"
    if (pi[1L] == "equal") {
      pi <- stats::setNames(rep(1 / m, m), states)
      root.prior <- "flat"
    } else if (pi[1L] == "estimated") {
      pi <- if (!is.null(fixedQ)) .statdist(fixedQ) else .statdist(summary(fast_fitMk(tree, x, model), quiet = TRUE)$Q)
      cat(paste("Using pi estimated from the stationary", "distribution of Q assuming a flat prior.\npi =\n"))
      print(round(pi, 6))
      cat("\n")
      root.prior <- "stationary"
    } else if (pi[1L] == "fitzjohn") {
      root.prior <- "nuisance"
    }
    if (is.numeric(pi)) {
      pi <- pi / sum(pi)
      if (is.null(names(pi))) pi <- stats::setNames(pi, states)
      pi <- pi[states]
    }

    if (is.null(fixedQ)) {
      if (is.character(model)) {
        rate <- matrix(NA, m, m)
        if (model == "ER") {
          k <- rate[] <- 1
          diag(rate) <- NA
        } else if (model == "ARD") {
          k <- m * (m - 1)
          rate[col(rate) != row(rate)] <- 1:k
        } else if (model == "SYM") {
          k <- m * (m - 1) / 2
          ii <- col(rate) < row(rate)
          rate[ii] <- 1:k
          rate <- t(rate)
          rate[ii] <- 1:k
        }
      } else {
        if (ncol(model) != nrow(model)) stop("model is not a square matrix")
        if (ncol(model) != ncol(x)) stop("model does not have the right number of columns")
        rate <- model
        k <- max(rate)
      }
      Q <- matrix(0, m, m)
    } else {
      if (.is_Qmatrix(fixedQ)) fixedQ <- unclass(fixedQ)
      if (!is.matrix(fixedQ) || nrow(fixedQ) != m || ncol(fixedQ) != m) {
        stop("non-conformable arguments")
      }
      rate <- matrix(NA, m, m)
      k <- m * (m - 1)
      rate[col(rate) != row(rate)] <- 1:k
      Q <- fixedQ
    }

    index.matrix <- rate
    rate_clean <- index.matrix
    rate_clean[is.na(rate_clean)] <- 0L
    diag(rate_clean) <- 0L

    pw   <- ape::reorder.phylo(tree, "postorder")
    topo <- .az_index_postorder(pw, N, M)

    # Match upstream `if (pi[1] == "fitzjohn")` semantics (raises on NA from misnamed `pi`)
    pi_mode <- if (pi[1L] == "fitzjohn") 1L else 0L
    pi_vec  <- if (pi_mode == 0L) as.double(pi) else rep(1.0 / m, m)

    has_native <- .az_simmap_has_native()
    ctx <- NULL
    if (has_native) {
      ctx <- az_phytools_fitmk_ctx_create(
        as.integer(N), as.integer(M), as.integer(m),
        as.integer(topo$root - 1L), as.integer(pi_mode), pi_vec,
        topo$parent_node0, topo$edge_off, topo$child_node0, topo$edge_uidx0,
        topo$u_el,
        matrix(as.double(x), N, m),
        as.integer(rate_clean),
        .az_simmap_native_state$mat_expo_sym
      )
    }

    eval_Q_lik <- function(Q_in, output.liks = FALSE, pi_cur = pi, output.pi = FALSE) {
      if (.is_Qmatrix(Q_in)) Q_in <- unclass(Q_in)
      if (!is.matrix(Q_in) || nrow(Q_in) != m || ncol(Q_in) != m) {
        stop("non-conformable arguments")
      }
      if (any(is.nan(Q_in)) || any(is.infinite(Q_in))) return(1e+50)
      ret_mode <- if (output.liks) 1L else if (output.pi) 2L else 0L
      if (has_native) {
        res <- az_phytools_fitmk_eval_sym_Q(ctx, matrix(as.double(Q_in), m, m), as.integer(ret_mode))
        if (is.null(res)) {
          n_u <- length(topo$u_el)
          P_stack <- array(0.0, dim = c(m, m, n_u))
          for (u in seq_len(n_u)) P_stack[, , u] <- .EXPM(Q_in * topo$u_el[u])
          res <- az_phytools_fitmk_eval_pstack(ctx, P_stack, as.integer(ret_mode))
        }
        if (output.liks) {
          dimnames(res) <- list(seq_len(M) + N, states)
        }
        return(res)
      }
      .az_fitmk_lik_pure_r(Q_in, topo, x, N, M, m, pi_cur, .EXPM,
                           output_liks = output.liks, output_pi = output.pi)
    }

    if (is.null(fixedQ)) {
      if (smart_start && max(index.matrix, na.rm = TRUE) > 1) {
        MM <- index.matrix
        MM[is.na(MM)] <- 0
        MM[MM > 0] <- 1
        q.init <- fast_fitMk(pw, x, model = MM, pi = pi, opt.method = "nlminb")$rates
      }
      if (length(q.init) != k) q.init <- rep(q.init[1L], k)
      if (rand_start) q.init <- q.init * stats::rexp(length(q.init), 1)
      q.init <- if (logscale) log(q.init) else q.init

      obj_fn <- if (has_native) {
        if (logscale) {
          function(p) {
            ep <- as.double(exp(p))
            res <- az_phytools_fitmk_eval_sym_p(ctx, ep, 0L)
            if (is.null(res)) eval_Q_lik(.makeQ(m, ep, index.matrix), pi_cur = pi) else res
          }
        } else {
          function(p) {
            dp <- as.double(p)
            res <- az_phytools_fitmk_eval_sym_p(ctx, dp, 0L)
            if (is.null(res)) eval_Q_lik(.makeQ(m, dp, index.matrix), pi_cur = pi) else res
          }
        }
      } else {
        if (logscale) {
          function(p) eval_Q_lik(.makeQ(m, exp(p), index.matrix), pi_cur = pi)
        } else {
          function(p) eval_Q_lik(.makeQ(m, p, index.matrix), pi_cur = pi)
        }
      }

      if (opt.method == "optim") {
        fit <- if (logscale) {
          stats::optim(q.init, obj_fn, method = "L-BFGS-B", lower = rep(log(min.q), k), upper = rep(log(max.q), k))
        } else {
          stats::optim(q.init, obj_fn, method = "L-BFGS-B", lower = rep(min.q, k), upper = rep(max.q, k))
        }
      } else if (opt.method == "none") {
        fit <- list(objective = obj_fn(q.init), par = q.init)
      } else {
        fit <- if (logscale) {
          stats::nlminb(q.init, obj_fn, lower = rep(log(min.q), k), upper = rep(log(max.q), k))
        } else {
          stats::nlminb(q.init, obj_fn, lower = rep(0, k), upper = rep(max.q, k))
        }
      }

      if (logscale) fit$par <- exp(fit$par)
      Q_hat <- .makeQ(m, fit$par, index.matrix)
      if (pi[1L] == "fitzjohn") {
        pi <- stats::setNames(eval_Q_lik(Q_hat, FALSE, pi_cur = pi, output.pi = TRUE), states)
      }
      obj <- list(
        logLik       = if (opt.method == "optim") -fit$value else -fit$objective,
        rates        = fit$par,
        index.matrix = index.matrix,
        states       = states,
        pi           = pi,
        method       = opt.method,
        root.prior   = root.prior
      )
      if (opt.method == "nlminb") {
        obj$opt_results <- fit[c("convergence", "iterations", "evaluations", "message")]
      } else if (opt.method == "optim") {
        obj$opt_results <- fit[c("counts", "convergence", "message")]
      }
      if (output.liks) {
        obj$lik.anc <- eval_Q_lik(Q_hat, TRUE, pi_cur = pi)
      }
    } else {
      if (.is_Qmatrix(Q)) Q <- unclass(Q)
      fit_val <- -eval_Q_lik(Q, pi_cur = pi)
      if (pi[1L] == "fitzjohn") {
        pi <- stats::setNames(eval_Q_lik(Q, FALSE, pi_cur = pi, output.pi = TRUE), states)
      }
      rates_fixed <- Q[sapply(1:k, function(idx, y) which(idx == y), index.matrix)]
      obj <- list(
        logLik       = fit_val,
        rates        = rates_fixed,
        index.matrix = index.matrix,
        states       = states,
        pi           = pi,
        root.prior   = root.prior
      )
      if (output.liks) {
        obj$lik.anc <- eval_Q_lik(.makeQ(m, obj$rates, index.matrix), TRUE, pi_cur = pi)
      }
    }

    pi_closure <- if (root.prior == "nuisance") "fitzjohn" else pi
    obj$data <- x
    obj$tree <- tree
    obj$lik  <- local({
      lik_env <- new.env(parent = baseenv())
      lik_env$topo_c       <- topo
      lik_env$x_c          <- x
      lik_env$x_dbl        <- matrix(as.double(x), N, m)
      lik_env$N_c          <- as.integer(N)
      lik_env$M_c          <- as.integer(M)
      lik_env$m_c          <- as.integer(m)
      lik_env$pi_c         <- pi_closure
      lik_env$pi_mode_c    <- as.integer(pi_mode)
      lik_env$pi_vec_c     <- as.double(pi_vec)
      lik_env$rate_clean_c <- as.integer(rate_clean)
      lik_env$ctx_env      <- new.env(parent = emptyenv())
      lik_env$ctx_env$ctx  <- ctx
      evalq({
        pure_r_eval <- function(Q_in) {
          n_u <- length(topo_c$u_el)
          P_list <- vector("list", n_u)
          for (u in seq_len(n_u)) {
            M_u <- Q_in * topo_c$u_el[u]
            P_list[[u]] <- if (isSymmetric(M_u)) ape::matexpo(M_u) else expm::expm(M_u)
          }
          liks <- rbind(x_c, matrix(0.0, M_c, m_c, dimnames = list(seq_len(M_c) + N_c, colnames(x_c))))
          comp <- numeric(N_c + M_c)
          parents  <- topo_c$parents
          root     <- topo_c$root
          edge_off <- topo_c$edge_off
          ch_nodes <- topo_c$child_node0 + 1L
          e_uidx1  <- topo_c$edge_uidx0 + 1L
          pi_loc   <- pi_c
          for (p_i in seq_along(parents)) {
            anc <- parents[p_i]
            vv <- rep(1.0, m_c)
            for (idx in seq.int(edge_off[p_i] + 1L, edge_off[p_i + 1L])) {
              vv <- vv * as.vector(P_list[[e_uidx1[idx]]] %*% liks[ch_nodes[idx], ])
            }
            if (anc == root) {
              if (is.numeric(pi_loc)) {
                vv <- vv * pi_loc
              } else if (pi_loc[1L] == "fitzjohn") {
                D <- vv
                sD <- sum(D)
                pi_loc <- D / sD
                vv <- (D * D) / sD
              }
            }
            ca <- sum(vv)
            comp[anc] <- ca
            liks[anc, ] <- vv / ca
          }
          logL <- -sum(log(comp[seq_len(M_c) + N_c]))
          if (is.na(logL)) Inf else logL
        }
        native_disabled_local <- function() {
          for (ev in c("AUTOZYME_DISABLE_NATIVE", "DISABLE_NATIVE_KERNELS")) {
            if (tolower(Sys.getenv(ev, unset = "")) %in% c("1", "true", "yes", "on")) return(TRUE)
          }
          for (ev in c("AUTOZYME_PORTABLE_KERNEL")) {
            if (tolower(Sys.getenv(ev, unset = "")) %in% c("0", "false", "no", "off")) return(TRUE)
          }
          FALSE
        }
        function(q_mat) {
          Q_in <- if (inherits(q_mat, "Qmatrix")) unclass(q_mat) else q_mat
          if (!is.matrix(Q_in) || nrow(Q_in) != m_c || ncol(Q_in) != m_c) {
            stop("non-conformable arguments")
          }
          if (any(is.nan(Q_in)) || any(is.infinite(Q_in))) return(-1e+50)
          can_native <- !native_disabled_local() && isNamespaceLoaded("autozyme")
          if (can_native) {
            az_ns <- asNamespace("autozyme")
            fn_is_null <- get0("az_phytools_extptr_is_null", envir = az_ns, inherits = FALSE)
            fn_eval_Q  <- get0("az_phytools_fitmk_eval_sym_Q", envir = az_ns, inherits = FALSE)
            fn_create  <- get0("az_phytools_fitmk_ctx_create", envir = az_ns, inherits = FALSE)
            fn_probe   <- get0("az_phytools_probe_symbols", envir = az_ns, inherits = FALSE)
            if (is.function(fn_is_null) && is.function(fn_eval_Q) &&
                is.function(fn_create) && is.function(fn_probe)) {
              cur_ctx <- ctx_env$ctx
              need_rebuild <- is.null(cur_ctx) || isTRUE(fn_is_null(cur_ctx))
              if (need_rebuild) {
                bp <- tryCatch(as.character(utils::sessionInfo()$BLAS)[1L], error = function(e) "")
                if (is.na(bp)) bp <- ""
                lp <- tryCatch(as.character(base::La_library())[1L], error = function(e) "")
                if (is.na(lp)) lp <- ""
                la_ok <- tryCatch(isTRUE(fn_probe(bp, lp)), error = function(e) FALSE)
                mat_sym <- if (la_ok) {
                  tryCatch(base::getNativeSymbolInfo("mat_expo", PACKAGE = "ape")$address,
                           error = function(e) NULL)
                } else {
                  NULL
                }
                if (!is.null(mat_sym)) {
                  cur_ctx <- fn_create(
                    N_c, M_c, m_c,
                    as.integer(topo_c$root - 1L), pi_mode_c, pi_vec_c,
                    topo_c$parent_node0, topo_c$edge_off, topo_c$child_node0, topo_c$edge_uidx0,
                    topo_c$u_el, x_dbl, rate_clean_c, mat_sym
                  )
                  ctx_env$ctx <- cur_ctx
                } else {
                  can_native <- FALSE
                }
              }
              if (can_native && !is.null(cur_ctx)) {
                res <- fn_eval_Q(cur_ctx, matrix(as.double(Q_in), m_c, m_c), 0L)
                if (!is.null(res)) return(-res)
              }
            }
          }
          -pure_r_eval(Q_in)
        }
      }, envir = lik_env)
    })
    class(obj) <- "fitMk"
    obj
  }

  # =========================================================================
  # Drop-in replacement for `phytools::make.simmap`
  # =========================================================================

  .az_run_smap_batch <- function(tree, x, N, m, root, L, Q, pi, logL, nsim) {
    .EXPM <- utils::getFromNamespace("EXPM", "phytools")
    .smap <- utils::getFromNamespace("smap", "phytools")

    has_native <- .az_simmap_has_native()
    state_names <- colnames(L)
    q_names_ok <- !is.null(rownames(Q)) && !is.null(colnames(Q)) &&
                  identical(rownames(Q), state_names) && identical(colnames(Q), state_names)
    if (!has_native || !q_names_ok) {
      return(replicate(nsim, .smap(tree, x, N, m, root, L, Q, pi, logL), simplify = FALSE))
    }

    e1 <- tree$edge[, 1L]
    e2 <- tree$edge[, 2L]
    el <- as.double(tree$edge.length)
    M  <- tree$Nnode

    # Precompute unique transition matrices `EXPM(Q * u_el)` once across all `nsim` replicates in C
    u_el     <- unique(el)
    el_uidx1 <- match(el, u_el)
    n_u      <- length(u_el)
    P_stack  <- az_phytools_expm_batch(
      matrix(as.double(Q), m, m),
      u_el,
      .az_simmap_native_state$mat_expo_sym
    )
    if (is.null(P_stack)) {
      P_stack <- array(0.0, dim = c(m, m, n_u))
      for (u in seq_len(n_u)) P_stack[, , u] <- .EXPM(Q * u_el[u])
    }

    # Precompute CSR outgoing child-edge lookup for every node `1 .. (N + M)`
    n_nodes <- N + M
    counts  <- tabulate(e1, nbins = n_nodes)
    child_off <- c(0L, cumsum(counts))
    ord_e1 <- order(e1)
    child_edges0 <- as.integer(ord_e1 - 1L)
    root_edges0  <- as.integer(which(e1 == root) - 1L)

    # Clean base `phylo` template slots & preserve any custom tree attributes
    keep_slots <- setdiff(names(tree), c("maps", "mapped.edge", "Q", "logL"))
    base_tree  <- unclass(tree)[keep_slots]
    ext_names  <- c(keep_slots, "maps", "mapped.edge", "Q", "logL")
    simmap_cls <- c("simmap", setdiff(class(tree), "simmap"))
    me_dimnames <- list(
      paste(e1, ",", e2, sep = ""),
      state_names
    )
    tree_attrs <- attributes(tree)
    extra_attr_names <- setdiff(names(tree_attrs), c("names", "class", "order", "map.order"))
    extra_attrs <- if (length(extra_attr_names) > 0L) tree_attrs[extra_attr_names] else NULL

    # Ensure L rows are ordered strictly `1 .. (N + M)` matching `as.character(node_id)`
    rn_int <- suppressWarnings(as.integer(rownames(L)))
    if (!anyNA(rn_int) && !identical(rn_int, seq_len(n_nodes))) {
      L_ord <- matrix(0.0, n_nodes, m)
      L_ord[rn_int, ] <- L
    } else {
      L_ord <- matrix(as.double(L), n_nodes, m)
    }

    # The kernel reads REAL(), but upstream returns the user's Q unchanged.
    native_Q <- Q
    if (!is.double(native_Q)) storage.mode(native_Q) <- "double"
    maps <- az_phytools_simmap_batch(
      as.integer(nsim),
      base_tree,
      as.integer(N), as.integer(M), as.integer(m),
      as.integer(root - 1L),
      as.integer(e1 - 1L), as.integer(e2 - 1L),
      el, as.integer(el_uidx1 - 1L),
      root_edges0,
      as.integer(child_off), child_edges0,
      P_stack,
      L_ord,
      native_Q,
      logL,
      as.character(state_names),
      me_dimnames,
      as.character(ext_names),
      as.character(simmap_cls),
      attr(tree, "order"),
      "right-to-left",
      extra_attrs
    )
    if (!is.double(Q)) {
      for (i in seq_along(maps)) maps[[i]]$Q <- Q
    }
    maps
  }

  fast_make_simmap <- function(tree, x, model = "SYM", nsim = 1, ..., zyme = TRUE) {
    if (!isTRUE(zyme) || autozyme::is_disabled()) {
      return(autozyme::with_disabled(
        .orig_make_simmap(tree, x, model = model, nsim = nsim, ...)
      ))
    }

    if (inherits(tree, "multiPhylo")) {
      ff <- function(yy, x, model, nsim, ...) {
        zz <- fast_make_simmap(yy, x, model = model, nsim = nsim, ..., zyme = zyme)
        if (nsim > 1) class(zz) <- NULL
        zz
      }
      if (nsim > 1) {
        mtrees <- unlist(sapply(tree, ff, x, model, nsim, ..., simplify = FALSE), recursive = FALSE)
      } else {
        mtrees <- sapply(tree, ff, x, model, nsim, ..., simplify = FALSE)
      }
      class(mtrees) <- c("multiSimmap", "multiPhylo")
      return(mtrees)
    }

    dots <- list(...)
    pi         <- if (!is.null(dots$pi))         dots$pi         else "equal"
    pm         <- if (!is.null(dots$message))    dots$message    else TRUE
    tol        <- if (!is.null(dots$tol))        dots$tol        else 0
    Q          <- if (!is.null(dots$Q))          dots$Q          else "empirical"

    if (!inherits(tree, "phylo")) stop("tree should be object of class \"phylo\".")

    # MCMC mode delegates outer loop to upstream (which still benefits from patched `fitMk`)
    if (is.character(Q) && identical(Q, "mcmc")) {
      return(.orig_make_simmap(tree, x, model = model, nsim = nsim, ...))
    }

    .to_matrix    <- utils::getFromNamespace("to.matrix",    "phytools")
    .getPars      <- utils::getFromNamespace("getPars",      "phytools")
    .statdist     <- utils::getFromNamespace("statdist",     "phytools")
    .printmessage <- utils::getFromNamespace("printmessage", "phytools")

    xx <- if (!is.matrix(x)) .to_matrix(x, sort(unique(x))) else x
    xx <- xx[tree$tip.label, ]
    xx <- xx / rowSums(xx)
    tree <- bt <- ape::reorder.phylo(tree, "cladewise")
    N <- ape::Ntip(tree)
    m <- ncol(xx)
    root <- N + 1L

    if (is.character(Q) && identical(Q, "empirical")) {
      XX   <- .getPars(bt, xx, model, Q = NULL, tree, tol, m, pi = pi, args = dots)
      L    <- XX$L
      Q    <- XX$Q
      logL <- XX$loglik
      pi   <- XX$pi
      if (pi[1L] == "equal")          pi <- stats::setNames(rep(1 / m, m), colnames(L))
      else if (pi[1L] == "estimated") pi <- .statdist(Q)
      else if (pi[1L] == "fitzjohn")  pi <- "fitzjohn"
      else                            pi <- pi / sum(pi)
      if (pm) .printmessage(Q, pi, method = "empirical")
      mtrees <- .az_run_smap_batch(tree, x, N, m, root, L, Q, pi, logL, nsim)
    } else if (inherits(Q, "Qmatrix") || is.matrix(Q)) {
      if (inherits(Q, "Qmatrix")) Q <- unclass(Q)
      XX   <- .getPars(bt, xx, model, Q = Q, tree, tol, m, pi = pi, args = dots)
      L    <- XX$L
      logL <- XX$loglik
      pi   <- XX$pi
      if (pi[1L] == "equal")          pi <- stats::setNames(rep(1 / m, m), colnames(L))
      else if (pi[1L] == "estimated") pi <- .statdist(Q)
      else if (pi[1L] == "fitzjohn")  pi <- "fitzjohn"
      else                            pi <- pi / sum(pi)
      if (pm) .printmessage(Q, pi, method = "fixed")
      mtrees <- .az_run_smap_batch(tree, x, N, m, root, L, Q, pi, logL, nsim)
    } else {
      return(autozyme::with_disabled(
        .orig_make_simmap(tree, x, model = model, nsim = nsim, ...)
      ))
    }

    if (length(mtrees) == 1L) {
      mtrees <- mtrees[[1L]]
    } else {
      class(mtrees) <- c("multiSimmap", "multiPhylo")
    }
    if (pm && inherits(tree, "phylo")) message("Done.")
    mtrees
  }

  # =========================================================================
  # Smoke recipe (load / call / save) — mirrors reference.R / evaluate.R
  # =========================================================================

  .phytools_simmap_smoke_load <- function(task_dir, tier) {
    suppressPackageStartupMessages({
      library(ape)
      library(phytools)
    })
    task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
    ds <- Filter(function(d) identical(d$tier, tier), task$datasets)
    if (length(ds) == 0L) {
      stop("no dataset for tier '", tier, "' in task.yaml")
    }
    data_path <- resolve_dataset_path(task_dir, ds[[1L]]$path)
    inp <- readRDS(data_path)
    list(tree = inp$tree, x = inp$x)
  }

  .phytools_simmap_smoke_call <- function(inputs) {
    RNGkind("Mersenne-Twister", "Inversion", "Rejection")
    set.seed(2026L)
    make.simmap(
      inputs$tree, inputs$x,
      model   = "SYM",
      nsim    = 100L,
      pi      = "equal",
      Q       = "empirical",
      message = FALSE
    )
  }

  .phytools_simmap_smoke_save <- function(result, dir, tier = "small", ...) {
    seed_after <- if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
      get(".Random.seed", envir = globalenv(), inherits = FALSE)
    } else {
      NULL
    }
    mtrees <- result
    nsim   <- length(mtrees)
    t1     <- mtrees[[1L]]
    mean_me <- Reduce("+", lapply(mtrees, `[[`, "mapped.edge")) / nsim
    el_ref  <- t1$edge.length
    dwell_prop <- sweep(mean_me, 1L, el_ref, "/")
    trans_counts <- vapply(
      mtrees,
      function(tr) as.integer(sum(lengths(tr$maps)) - nrow(tr$edge)),
      integer(1)
    )
    max_rowsum_err <- max(vapply(
      mtrees,
      function(tr) max(abs(rowSums(tr$mapped.edge) - tr$edge.length)),
      numeric(1)
    ))
    eval_bundle <- list(
      class_outer      = class(mtrees),
      n_trees          = nsim,
      class_elem1      = class(t1),
      map_order1       = attr(t1, "map.order"),
      logL             = t1$logL,
      Q                = unclass(t1$Q),
      edge1            = t1$edge,
      edge_length1     = t1$edge.length,
      tip_label1       = t1$tip.label,
      mapped_edge_1    = t1$mapped.edge,
      mapped_edge_100  = mtrees[[nsim]]$mapped.edge,
      mean_mapped_edge = mean_me,
      dwell_prop       = dwell_prop,
      trans_counts     = trans_counts,
      maps1_head       = t1$maps[seq_len(min(30L, length(t1$maps)))],
      max_rowsum_err   = max_rowsum_err,
      seed_after       = seed_after
    )
    saveRDS(eval_bundle, file.path(dir, "simmap_eval.rds"))
  }

  register_patch(
    name     = "phytools_simmap",
    upstream = "phytools",
    targets  = list(
      fitMk       = fast_fitMk,
      make.simmap = fast_make_simmap
    ),
    smoke = list(
      load = .phytools_simmap_smoke_load,
      call = .phytools_simmap_smoke_call,
      save = .phytools_simmap_smoke_save
    ),
    tested_against = "phytools 2.5.2",
    tested_upstream_versions = list(phytools = "2.5.2")
  )
}
