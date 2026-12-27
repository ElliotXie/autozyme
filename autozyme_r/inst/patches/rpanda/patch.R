# Lifted from autozyme task `test_rpanda`.
# RPANDA 2.5 (ce35323). Binary parent-first trees, constant, signed linear,
# clipped linear and exponential time/environment rates recognized below.
# Direct likelihoods require recognizable constant or exponential callbacks
# and matching flags. Other expressions, invalid trees and unsupported flags
# delegate to RPANDA. Fits retain optim, fit.bd/fit.env and rate closures.
# Floating-point summation and stepped integration can shift low-order digits.
# ZYME_THREADS defaults to one. General dt=0 integration stays serial.
# zyme=FALSE, with_disabled(), AUTOZYME_DISABLE_NATIVE=1,
# RPANDA_DISABLE_NATIVE=1 or AUTOZYME_PORTABLE_KERNEL=0 use upstream.

if (requireNamespace("RPANDA", quietly = TRUE)) {
  orig_lik <- RPANDA::likelihood_bd

  .threads <- function() {
    raw <- Sys.getenv("ZYME_THREADS")
    if (!nzchar(raw)) raw <- Sys.getenv("AUTOZYME_THREADS", "1")
    n <- suppressWarnings(as.integer(raw))
    if (is.na(n) || n < 1L) 1L else min(n, 1024L)
  }

  .dispatch <- function(fast, original) {
    force(fast)
    force(original)
    function(..., zyme = TRUE) {
      if (isTRUE(zyme) && !autozyme::is_disabled() &&
          !any(Sys.getenv(c("AUTOZYME_DISABLE_NATIVE", "RPANDA_DISABLE_NATIVE")) == "1") &&
          Sys.getenv("AUTOZYME_PORTABLE_KERNEL") != "0") {
        result <- fast(...)
        if (!is.null(result)) return(result)
      }
      # fit_env calls fit_bd, which calls likelihood_bd. Bypass all three.
      autozyme::with_disabled(original(...))
    }
  }

  .valid_flags <- function(...) {
    all(vapply(list(...), function(x)
      (is.logical(x) || is.numeric(x)) && !is.object(x) &&
      length(x) == 1L && is.null(dim(x)) && x %in% c(0, 1), logical(1)))
  }

  .az_is_base_op <- function(env, sym_name) {
    if (is.null(env)) return(FALSE)
    val <- tryCatch(get(sym_name, envir = env, inherits = TRUE), error = function(e) NULL)
    bval <- tryCatch(get(sym_name, envir = baseenv(), inherits = FALSE), error = function(e) NULL)
    !is.null(val) && identical(val, bval)
  }

  .az_unwrap_expr <- function(expr, env) {
    while (is.call(expr)) {
      op <- as.character(expr[[1L]])
      if (length(op) != 1L) break
      if (op == "(" && length(expr) == 2L && .az_is_base_op(env, "(")) {
        expr <- expr[[2L]]
      } else if (op == "{" && length(expr) == 2L && .az_is_base_op(env, "{")) {
        expr <- expr[[2L]]
      } else if (op == "return" && length(expr) == 2L && .az_is_base_op(env, "return")) {
        expr <- expr[[2L]]
      } else {
        break
      }
    }
    expr
  }

  .az_is_param_idx <- function(expr, y_name, idx, env) {
    expr <- .az_unwrap_expr(expr, env)
    if (!is.call(expr) || length(expr) != 3L) return(FALSE)
    op <- as.character(expr[[1L]])
    if (!is.null(names(expr))) return(FALSE)
    if (length(op) != 1L || !op %in% c("[", "[[") || !.az_is_base_op(env, op)) return(FALSE)
    is.symbol(expr[[2L]]) && identical(as.character(expr[[2L]]), y_name) &&
      is.numeric(expr[[3L]]) && length(expr[[3L]]) == 1L && isTRUE(expr[[3L]] == idx)
  }

  .az_is_sym <- function(expr, nm, env) {
    expr <- .az_unwrap_expr(expr, env)
    is.symbol(expr) && identical(as.character(expr), nm)
  }

  .az_is_mul_pair <- function(expr, check_a, check_b, env) {
    expr <- .az_unwrap_expr(expr, env)
    if (!is.call(expr) || length(expr) != 3L) return(FALSE)
    op <- as.character(expr[[1L]])
    if (length(op) != 1L || op != "*" || !.az_is_base_op(env, "*")) return(FALSE)
    (check_a(expr[[2L]]) && check_b(expr[[3L]])) ||
      (check_a(expr[[3L]]) && check_b(expr[[2L]]))
  }

  .az_is_prod3 <- function(expr, y_name, idx, s1, s2, env) {
    expr <- .az_unwrap_expr(expr, env)
    if (!is.call(expr) || length(expr) != 3L) return(FALSE)
    op <- as.character(expr[[1L]])
    if (length(op) != 1L || op != "*" || !.az_is_base_op(env, "*")) return(FALSE)
    a <- expr[[2L]]; b <- expr[[3L]]
    c_y  <- function(e) .az_is_param_idx(e, y_name, idx, env)
    c_s1 <- function(e) .az_is_sym(e, s1, env)
    c_s2 <- function(e) .az_is_sym(e, s2, env)
    (c_y(a) && .az_is_mul_pair(b, c_s1, c_s2, env)) ||
      (c_y(b) && .az_is_mul_pair(a, c_s1, c_s2, env)) ||
      (c_s1(a) && .az_is_mul_pair(b, c_y, c_s2, env)) ||
      (c_s1(b) && .az_is_mul_pair(a, c_y, c_s2, env)) ||
      (c_s2(a) && .az_is_mul_pair(b, c_y, c_s1, env)) ||
      (c_s2(b) && .az_is_mul_pair(a, c_y, c_s1, env))
  }

  .az_classify_rate_fn <- function(fn, is_env = FALSE, parameters = NULL) {
    if (!is.function(fn)) return(NULL)
    fmls <- names(formals(fn))
    if (is_env) {
      if (length(fmls) != 3L) return(NULL)
      t_nm <- fmls[1L]; x_nm <- fmls[2L]; y_nm <- fmls[3L]
    } else {
      if (length(fmls) != 2L) return(NULL)
      t_nm <- fmls[1L]; x_nm <- NULL; y_nm <- fmls[2L]
    }
    env <- environment(fn)
    expr <- .az_unwrap_expr(body(fn), env)

    # Unwrap outer abs(...) because fit_bd always wraps in abs(...)
    if (is.call(expr) && length(expr) == 2L && identical(as.character(expr[[1L]]), "abs") && .az_is_base_op(env, "abs")) {
      expr <- .az_unwrap_expr(expr[[2L]], env)
    }

    # Constant numeric literal 0 (e.g. function(t, y) 0)
    if (is.numeric(expr) && length(expr) == 1L && isTRUE(expr == 0)) {
      return(list(type = 0L, literal = 0.0))
    }
    if (is.numeric(expr) && length(expr) == 1L && is.finite(expr)) {
      return(list(type = 1L, literal = as.double(expr)))
    }

    # Returning the whole coefficient vector is constant only for a scalar.
    if (identical(expr, as.name(y_nm)) && y_nm != "..." &&
        is.numeric(parameters) && !is.object(parameters) &&
        is.null(dim(parameters)) && length(parameters) == 1L) {
      return(list(type = 1L, literal = NULL))
    }
    if (.az_is_param_idx(expr, y_nm, 1L, env)) {
      return(list(type = 1L, literal = NULL))
    }

    c_y1 <- function(e) .az_is_param_idx(e, y_nm, 1L, env)
    c_y2 <- function(e) .az_is_param_idx(e, y_nm, 2L, env)
    c_t  <- function(e) .az_is_sym(e, t_nm, env)

    # Parse signed slopes once per fit. Keep optimizer coordinates unchanged.
    call_of <- function(z, op, n) is.call(z) && length(z)==n+1L &&
      identical(z[[1L]], as.name(op)) && .az_is_base_op(env, op)
    slope <- function(z, variable) {
      z <- .az_unwrap_expr(z, env)
      if (call_of(z, "-", 1L)) return(-slope(z[[2L]], variable))
      if (!call_of(z, "*", 2L)) return(NA_integer_)
      a <- z[[2L]]
      b <- z[[3L]]
      if (.az_is_sym(a, variable, env)) {
        a <- z[[3L]]
      } else if (!.az_is_sym(b, variable, env)) return(NA_integer_)
      a <- .az_unwrap_expr(a, env)
      sign <- 1L
      if (call_of(a, "-", 1L)) {
        sign <- -1L
        a <- a[[2L]]
      }
      for (i in 2:3) if (.az_is_param_idx(a, y_nm, i, env)) return(sign*i)
      NA_integer_
    }
    # Clipped and plain linear forms share the exponential slope parser.
    clipped <- call_of(expr, "pmax", 2L)
    lin <- expr
    if (clipped) {
      zero <- function(z) is.numeric(z) && length(z)==1L && isTRUE(z==0)
      a <- .az_unwrap_expr(expr[[2L]], env)
      b <- .az_unwrap_expr(expr[[3L]], env)
      if (!is.null(names(expr))) return(NULL)
      lin <- if (zero(a)) b else if (zero(b)) a else return(NULL)
    }
    if (call_of(lin, "+", 2L) || call_of(lin, "-", 2L)) {
      s <- if (call_of(lin, "-", 2L)) -1L else 1L
      if (c_y1(lin[[2L]])) term <- lin[[3L]]
      else if (s == 1L && c_y1(lin[[3L]])) term <- lin[[2L]]
      else return(NULL)
      linear <- function(type, idx) {
        if (s*idx == -2L) list(type=type, slopes=-2L)
        else list(type=type, literal=NULL)
      }
      idx <- slope(term, t_nm)
      if (abs(idx) %in% 2L) return(linear(if (clipped) 3L else 2L, idx))
      if (is_env) {
        idx <- slope(term, x_nm)
        if (abs(idx) %in% 2L) return(linear(if (clipped) 7L else 6L, idx))
        if (!clipped && .az_is_prod3(term, y_nm, 2L, t_nm, x_nm, env))
          return(linear(9L, 2L))
      }
      return(NULL)
    }
    if (clipped) return(NULL)

    is_exp_of <- function(e, check_arg) {
      e <- .az_unwrap_expr(e, env)
      is.call(e) && length(e) == 2L && identical(as.character(e[[1L]]), "exp") &&
        .az_is_base_op(env, "exp") && check_arg(e[[2L]])
    }
    if (.az_is_mul_pair(expr, c_y1, function(e) is_exp_of(e, function(arg) .az_is_mul_pair(arg, c_y2, c_t, env)), env)) {
      return(list(type = 4L, literal = NULL))
    }
    if (is_env) {
      c_x <- function(e) .az_is_sym(e, x_nm, env)
      if (.az_is_mul_pair(expr, c_y1, function(e) is_exp_of(e, function(arg) .az_is_mul_pair(arg, c_y2, c_x, env)), env)) {
        return(list(type = 5L, literal = NULL))
      }
      if (.az_is_mul_pair(expr, c_y1, function(e) is_exp_of(e, function(arg) .az_is_prod3(arg, y_nm, 2L, t_nm, x_nm, env)), env)) {
        return(list(type = 8L, literal = NULL))
      }
    }
    if (call_of(expr, "*", 2L)) {
      z <- if (c_y1(expr[[2L]])) expr[[3L]] else if (c_y1(expr[[3L]])) expr[[2L]]
      z <- .az_unwrap_expr(z, env)
      if (call_of(z, "exp", 1L)) {
        arg <- .az_unwrap_expr(z[[2L]], env)
        if (identical(slope(arg,t_nm), -2L)) return(list(type=4L, slopes=-2L))
        if (is_env) {
          if (identical(slope(arg,x_nm), -2L)) return(list(type=5L, slopes=-2L))
          if (call_of(arg,"+",2L) || call_of(arg,"-",2L)) {
            s <- if (call_of(arg,"-",2L)) -1L else 1L
            a <- arg[[2L]]
            b <- arg[[3L]]
            for (idx in list(c(slope(a,x_nm),s*slope(b,t_nm)),
                             c(s*slope(b,x_nm),slope(a,t_nm)))) {
              if (identical(sort(abs(idx)),2:3)) return(list(type=10L, slopes=idx))
            }
          }
        }
      }
    }
    NULL
  }

  # Direct calls have no parameter vector. Only accept scalar coefficients
  # independent of the time argument and base arithmetic with known semantics.
  .az_birth_shape <- function(fn, exponential) {
    if (!is.function(fn) || length(formals(fn)) != 1L) return(FALSE)
    time <- names(formals(fn))[1L]
    env <- environment(fn)
    op <- function(z,name,n) is.call(z) && length(z)==n+1L &&
      identical(z[[1L]],as.name(name)) && .az_is_base_op(env,name)
    scalar <- function(z) {
      z <- .az_unwrap_expr(z,env)
      if (op(z,"-",1L)) return(scalar(z[[2L]]))
      if (is.numeric(z)) return(length(z)==1L && is.finite(z))
      if (op(z,"[",2L) && is.numeric(z[[3L]]) && length(z[[3L]])==1L) {
        obj <- z[[2L]]
        if (op(obj,"$",2L) && is.symbol(obj[[3L]])) obj <- obj[[2L]]
        if (!is.symbol(obj) || identical(as.character(obj),time)) return(FALSE)
      } else if (!is.symbol(z) || identical(as.character(z),time)) return(FALSE)
      value <- tryCatch(eval(z,env),error=function(e) NULL)
      is.numeric(value) && !is.object(value) && length(value)==1L && is.finite(value)
    }
    z <- .az_unwrap_expr(body(fn),env)
    if (op(z,"abs",1L)) z <- .az_unwrap_expr(z[[2L]],env)
    if (!exponential) return(scalar(z))
    exponential_term <- function(e) {
      e <- .az_unwrap_expr(e,env)
      op(e,"exp",1L) && .az_is_mul_pair(e[[2L]], scalar,
        function(x) .az_is_sym(x,time,env),env)
    }
    .az_is_mul_pair(z,scalar,exponential_term,env)
  }

  .az_cond_code <- function(cond) {
    if (isFALSE(cond)) return(0L)
    if (identical(cond, "stem")) return(1L)
    if (identical(cond, "crown")) return(2L)
    -1L
  }

  .az_compute_tj <- function(phylo) {
    if (!inherits(phylo, "phylo") || !is.list(phylo) ||
        is.null(phylo$edge) || is.null(phylo$edge.length)) return(NULL)
    nbtips <- length(phylo$tip.label)
    if (!is.numeric(phylo$Nnode) || length(phylo$Nnode) != 1L ||
        !isTRUE(phylo$Nnode == nbtips - 1L) || nbtips > .Machine$integer.max / 4 ||
        !is.matrix(phylo$edge) || !is.numeric(phylo$edge) || is.object(phylo$edge) ||
        !is.numeric(phylo$edge.length) || is.object(phylo$edge.length) ||
        !is.null(dim(phylo$edge.length)) || any(!is.finite(phylo$edge.length)) ||
        any(phylo$edge.length < 0)) return(NULL)
    nnode <- as.integer(phylo$Nnode)
    if (nbtips < 2L || nnode != (nbtips - 1L)) return(NULL)
    # node.age walks the supplied rows in order. Defer if a child comes first.
    edge <- phylo$edge
    if (ncol(edge) != 2L || nrow(edge) != nbtips + nnode - 1L) return(NULL)
    # A missing terminal length also invalidates the tree-wide maximum age.
    if (length(phylo$edge.length) != nrow(edge) || anyNA(phylo$edge.length) || anyNA(edge) ||
        any(edge != trunc(edge)) || any(edge < 1 | edge > nbtips+nnode) ||
        any(tabulate(edge[,1L]-nbtips, nnode) != 2L) ||
        anyDuplicated(edge[,2L]) || any(edge[,2L] == nbtips+1L)) return(NULL)
    parent_row <- match(edge[,1L], edge[,2L], nomatch = 0L)
    if (any(parent_row >= seq_len(nrow(edge)))) return(NULL)
    tj <- az_rpanda_branching_times(as.integer(phylo$edge), as.double(phylo$edge.length),
                as.integer(nbtips), as.integer(nnode))
    if (any(!is.finite(tj)) || any(tj < 0)) return(NULL)
    tj
  }

  .az_valid_inputs <- function(f, tot_time, dt) {
    scalar <- function(x) is.numeric(x) && !is.object(x) && is.null(dim(x)) &&
      length(x) == 1L && is.finite(x)
    scalar(f) && f > 0 && f <= 1 && scalar(tot_time) && tot_time > 0 && scalar(dt) && dt >= 0
  }

  # Core fast likelihood evaluator given precomputed branching times `tj`
  eval_lik_fast_spec <- function(tj, nbtips, tot_time,
                                 lamb_spec, lamb_p, mu_spec, mu_p, f.mu,
                                 env_ctx, f, cst.lamb, cst.mu, expo.lamb, expo.mu, dt, cond_code) {
    # Mode 1: cst.lamb & cst.mu
    # The R callback must see the original signs and coefficient order.
    if (isTRUE(cst.lamb) && isTRUE(cst.mu)) {
      l0 <- if (!is.null(lamb_spec$literal)) abs(lamb_spec$literal) else abs(lamb_p[1L])
      # Psi and Phi use extinction at zero, but node births still use f.lamb(tj).
      if (lamb_spec$type > 1L) return(NULL)
      m0 <- abs(f.mu(0, mu_p))
      return(az_rpanda_lik_cst(tj, as.double(tot_time), as.double(l0), as.double(m0),
                   as.double(f), as.integer(cond_code), as.integer(nbtips)))
    }

    # Canonicalize signs and coefficient order only for the native evaluation.
    if (!is.null(lamb_spec$slopes)) {
      idx <- lamb_spec$slopes
      lamb_p <- c(lamb_p[1L],sign(idx)*lamb_p[abs(idx)])
    }
    if (!is.null(mu_spec$slopes)) {
      idx <- mu_spec$slopes
      mu_p <- c(mu_p[1L],sign(idx)*mu_p[abs(idx)])
    }

    # Mode 2: (cst.lamb & expo.mu) | (expo.lamb & cst.mu) | (expo.lamb & expo.mu)
    if ((isTRUE(cst.lamb) && isTRUE(expo.mu)) ||
        (isTRUE(expo.lamb) && isTRUE(cst.mu)) ||
        (isTRUE(expo.lamb) && isTRUE(expo.mu))) {
      # Verify specs actually match cst / exp(t) as declared
      lamb_ok <- (isTRUE(cst.lamb)  && lamb_spec$type %in% c(0L, 1L)) ||
                 (isTRUE(expo.lamb) && lamb_spec$type == 4L)
      mu_ok   <- (isTRUE(cst.mu)    && mu_spec$type %in% c(0L, 1L)) ||
                 (isTRUE(expo.mu)   && mu_spec$type == 4L)
      if (lamb_ok && mu_ok) {
        mode_code <- if (isTRUE(cst.lamb) && isTRUE(expo.mu)) 1L else if (isTRUE(expo.lamb) && isTRUE(cst.mu)) 2L else 3L
        # Match exact upstream Psi.R scalar extraction:
        # lamb0 = f.lamb(0); alpha = log(f.lamb(1)/lamb0); mu0 = f.mu(0); beta = log(f.mu(1)/mu0)
        lamb0 <- if (!is.null(lamb_spec$literal)) abs(lamb_spec$literal) else abs(lamb_p[1L])
        alpha <- if (isTRUE(expo.lamb)) log(abs(lamb_p[1L] * exp(lamb_p[2L])) / lamb0) else 0.0
        mu0   <- if (!is.null(mu_spec$literal)) abs(mu_spec$literal) else abs(mu_p[1L])
        beta  <- if (isTRUE(expo.mu))   log(abs(mu_p[1L] * exp(mu_p[2L])) / mu0) else 0.0
        return(az_rpanda_lik_expo(tj, as.double(tot_time),
                     as.integer(mode_code), as.double(lamb0), as.double(alpha),
                     as.double(mu0), as.double(beta),
                     as.double(f), as.integer(cond_code), as.integer(nbtips),
                     .threads()))
      }
      return(NULL)
    }

    # Mode 3 (dt > 0) and Mode 4 (dt == 0)
    lp <- if (!is.null(lamb_spec$literal)) as.double(lamb_spec$literal) else as.double(lamb_p)
    mp <- if (!is.null(mu_spec$literal))   as.double(mu_spec$literal)   else as.double(mu_p)
    env_tab <- if (!is.null(env_ctx)) env_ctx$tab else NULL
    env_a   <- if (!is.null(env_ctx)) as.double(env_ctx$a) else 0.0
    env_b   <- if (!is.null(env_ctx)) as.double(env_ctx$b) else 1.0

    if (dt > 0) {
      return(az_rpanda_lik_dt(tj, as.double(tot_time), as.double(dt),
                   as.integer(lamb_spec$type), lp,
                   as.integer(mu_spec$type), mp,
                   env_tab, env_a, env_b,
                   as.double(f), as.integer(cond_code), as.integer(nbtips),
                   .threads()))
    } else if (dt == 0) {
      return(az_rpanda_lik_general_dt0(tj, as.double(tot_time),
                   as.integer(lamb_spec$type), lp,
                   as.integer(mu_spec$type), mp,
                   env_tab, env_a, env_b,
                   as.double(f), as.integer(cond_code), as.integer(nbtips)))
    }
    NULL
  }

  fast_likelihood_bd <- function(phylo, tot_time, f.lamb, f.mu, f,
                                 cst.lamb = FALSE, cst.mu = FALSE,
                                 expo.lamb = FALSE, expo.mu = FALSE,
                                 dt = 0, cond = "crown") {
    if (!inherits(phylo, "phylo") || missing(f) ||
        !.valid_flags(cst.lamb, cst.mu, expo.lamb, expo.mu)) return(NULL)
    if (!(cst.lamb || expo.lamb) || !(cst.mu || expo.mu) ||
        (cst.lamb && expo.lamb) || (cst.mu && expo.mu)) return(NULL)
    cond_code <- .az_cond_code(cond)
    tj <- if (cond_code >= 0L && .az_valid_inputs(f, tot_time, dt)) .az_compute_tj(phylo) else NULL
    if (is.null(tj) || !.az_birth_shape(f.lamb, isTRUE(expo.lamb == TRUE)) ||
        !.az_birth_shape(f.mu, isTRUE(expo.mu == TRUE)) ||
        !isTRUE(f.lamb(0) >= 0) || !isTRUE(f.mu(0) >= 0)) return(NULL)
    nbtips <- length(phylo$tip.label)

    # Mode 1: cst.lamb & cst.mu requires constant speciation at the nodes
    cst.lamb <- cst.lamb == TRUE
    cst.mu <- cst.mu == TRUE
    expo.lamb <- expo.lamb == TRUE
    expo.mu <- expo.mu == TRUE
    if (cst.lamb && cst.mu) {
      if (!isTRUE(all(vapply(c(tj, tot_time), f.lamb, numeric(1)) == f.lamb(0))))
        return(NULL)
      return(az_rpanda_lik_cst(tj, as.double(tot_time),
                   as.double(f.lamb(0)), as.double(f.mu(0)),
                   as.double(f), as.integer(cond_code), as.integer(nbtips)))
    }

    if (expo.lamb || expo.mu) {
      lamb0 <- as.double(f.lamb(0))
      mu0   <- as.double(f.mu(0))
      alpha <- if (isTRUE(expo.lamb)) log(as.double(f.lamb(1)) / lamb0) else 0.0
      beta  <- if (isTRUE(expo.mu))   log(as.double(f.mu(1)) / mu0) else 0.0
      if (all(is.finite(c(lamb0, mu0, alpha, beta)))) {
        mode_code <- if (isTRUE(cst.lamb) && isTRUE(expo.mu)) 1L else if (isTRUE(expo.lamb) && isTRUE(cst.mu)) 2L else 3L
        return(az_rpanda_lik_expo(tj, as.double(tot_time),
                     as.integer(mode_code), as.double(lamb0), as.double(alpha),
                     as.double(mu0), as.double(beta),
                     as.double(f), as.integer(cond_code), as.integer(nbtips),
                     .threads()))
      }
    }

    NULL
  }

  fast_fit_bd_core <- function(phylo, tot_time, f.lamb, f.mu, lamb_par, mu_par, f = 1,
                               meth = "Nelder-Mead", cst.lamb = FALSE, cst.mu = FALSE,
                               expo.lamb = FALSE, expo.mu = FALSE, fix.mu = FALSE,
                               dt = 0, cond = "crown",
                               lamb_spec = NULL, mu_spec = NULL, env_ctx = NULL) {
    if (!inherits(phylo, "phylo") ||
        !.valid_flags(cst.lamb, cst.mu, expo.lamb, expo.mu)) return(NULL)

    plain <- function(x) is.numeric(x) && !is.object(x) && is.null(dim(x)) && all(is.finite(x))
    if (missing(mu_par) || !.valid_flags(fix.mu) || !plain(lamb_par) || !length(lamb_par) ||
        (!is.null(mu_par) && !plain(mu_par))) return(NULL)
    cond_code <- .az_cond_code(cond)
    tj <- if (cond_code >= 0L && .az_valid_inputs(f, tot_time, dt)) .az_compute_tj(phylo) else NULL
    if (is.null(tj)) return(NULL)
    nobs <- ape::Ntip(phylo)
    if (!isTRUE(nobs == length(tj) + 1L)) return(NULL)
    if (is.null(lamb_spec) && is.null(env_ctx)) lamb_spec <- .az_classify_rate_fn(f.lamb, is_env = FALSE, parameters = lamb_par)
    if (is.null(mu_spec)   && is.null(env_ctx)) mu_spec   <- .az_classify_rate_fn(f.mu, is_env = FALSE, parameters = mu_par)

    # Validate the original vectors before optim slices or recycles indices.
    has_parameters <- function(spec, p) {
      !is.null(spec) && (!is.null(spec$literal) || length(p) >= if (spec$type == 1L) 1L else if (spec$type == 10L) 3L else 2L)
    }
    use_c <- has_parameters(lamb_spec, lamb_par) && has_parameters(mu_spec, mu_par)
    # Preserve R indexing for incomplete proxy records and scalar cumsum inputs.
    if (use_c && !is.null(env_ctx))
      use_c <- env_ctx$a <= 0 && max(tj, tot_time) <= env_ctx$b
    if (use_c && dt > 0 && lamb_spec$type <= 1L && mu_spec$type <= 1L &&
        !(cst.lamb == TRUE && (fix.mu || cst.mu == TRUE))) use_c <- FALSE
    # Psi and Phi test equality to TRUE, including numeric flags.
    cst.lamb <- cst.lamb == TRUE
    cst.mu <- cst.mu == TRUE
    expo.lamb <- expo.lamb == TRUE
    expo.mu <- if (fix.mu) FALSE else expo.mu == TRUE
    if (use_c && ((cst.lamb && expo.lamb) || (cst.mu && expo.mu))) use_c <- FALSE
    # Only the stepped integral divides by node age. Closed forms ignore dt.
    if (use_c && dt > 0 && any(tj == 0) &&
        !((cst.lamb || expo.lamb) && (fix.mu || cst.mu || expo.mu))) use_c <- FALSE
    if (!use_c || (dt > 0 && (max(tj, tot_time) / dt >= .Machine$integer.max - 1 ||
                              max(tj, tot_time) > .Machine$double.xmax / .Machine$integer.max)))
      return(NULL)
    n_lamb <- length(lamb_par)

    if (fix.mu == FALSE) {
      init <- c(lamb_par, mu_par)
      p <- length(init)
      optimLH <- function(init_cur) {
        lp <- init_cur[1:n_lamb]
        mp <- init_cur[(1L + n_lamb):length(init_cur)]
        if (use_c) {
          LH <- eval_lik_fast_spec(tj, nobs, tot_time,
                                   lamb_spec, lp, mu_spec, mp, f.mu,
                                   env_ctx, f, cst.lamb, cst.mu, expo.lamb, expo.mu, dt, cond_code)
          if (!is.null(LH)) return(-LH)
        }
        f.lamb.par <- function(t) { abs(f.lamb(t, lp)) }
        f.mu.par   <- function(t) { abs(f.mu(t, mp)) }
        LH <- orig_lik(phylo, tot_time, f.lamb.par, f.mu.par, f,
                                 cst.lamb = cst.lamb, cst.mu = cst.mu,
                                 expo.lamb = expo.lamb, expo.mu = expo.mu, dt = dt, cond = cond)
        return(-LH)
      }
      temp <- suppressWarnings(stats::optim(init, optimLH, method = meth))
      lamb.par <- temp$par[1:n_lamb]
      mu.par   <- temp$par[(1L + n_lamb):length(init)]
      f.lamb.par <- function(t) { abs(f.lamb(t, lamb.par)) }
      f.mu.par   <- function(t) { abs(f.mu(t, mu.par)) }
      res <- list(
        model    = "birth death",
        LH       = -temp$value,
        aicc     = 2 * temp$value + 2 * p + (2 * p * (p + 1)) / (nobs - p - 1),
        lamb_par = lamb.par,
        mu_par   = mu.par,
        f.lamb   = Vectorize(f.lamb.par),
        f.mu     = Vectorize(f.mu.par)
      )
    } else {
      # For exponential births Psi and Phi need only the fixed rate at zero.
      # Evaluate the original callback before normalizing any signed slopes.
      if (use_c && expo.lamb && lamb_spec$type == 4L && mu_spec$type > 1L) {
        m0 <- abs(f.mu(0, mu_par))
        if (length(m0) == 1L && is.finite(m0))
          mu_spec <- list(type = 0L, literal = m0)
        else use_c <- FALSE
      }
      init <- c(lamb_par)
      p <- length(init)
      optimLH <- function(init_cur) {
        lp <- init_cur[1:n_lamb]
        if (use_c) {
          LH <- eval_lik_fast_spec(tj, nobs, tot_time,
                                   lamb_spec, lp, mu_spec, mu_par, f.mu,
                                   env_ctx, f, cst.lamb, TRUE, expo.lamb, expo.mu, dt, cond_code)
          if (!is.null(LH)) return(-LH)
        }
        f.lamb.par <- function(t) { abs(f.lamb(t, lp)) }
        f.mu.par   <- function(t) { abs(f.mu(t, mu_par)) }
        LH <- orig_lik(phylo, tot_time, f.lamb.par, f.mu.par, f,
                                 cst.lamb = cst.lamb, cst.mu = TRUE,
                                 expo.lamb = expo.lamb, dt = dt, cond = cond)
        return(-LH)
      }
      temp <- suppressWarnings(stats::optim(init, optimLH, method = meth))
      lamb.par <- temp$par[1:n_lamb]
      f.lamb.par <- function(t) { abs(f.lamb(t, lamb.par)) }
      res <- list(
        model    = "birth.death",
        LH       = -temp$value,
        aicc     = 2 * temp$value + 2 * p + (2 * p * (p + 1)) / (nobs - p - 1),
        lamb_par = lamb.par,
        f.lamb   = Vectorize(f.lamb.par)
      )
    }
    class(res) <- "fit.bd"
    return(res)
  }

  fast_fit_bd <- function(phylo, tot_time, f.lamb, f.mu, lamb_par, mu_par, f = 1,
                          meth = "Nelder-Mead", cst.lamb = FALSE, cst.mu = FALSE,
                          expo.lamb = FALSE, expo.mu = FALSE, fix.mu = FALSE,
                          dt = 0, cond = "crown") {
    fast_fit_bd_core(phylo, tot_time, f.lamb, f.mu, lamb_par, mu_par, f = f,
                     meth = meth, cst.lamb = cst.lamb, cst.mu = cst.mu,
                     expo.lamb = expo.lamb, expo.mu = expo.mu, fix.mu = fix.mu,
                     dt = dt, cond = cond)
  }

  fast_fit_env <- function(phylo, env_data, tot_time, f.lamb, f.mu, lamb_par, mu_par,
                           df = NULL, f = 1, meth = "Nelder-Mead",
                           cst.lamb = FALSE, cst.mu = FALSE,
                           expo.lamb = FALSE, expo.mu = FALSE, fix.mu = FALSE,
                           dt = 0, cond = "crown") {
    if (!.az_valid_inputs(f, tot_time, dt) ||
        !(is.matrix(env_data) || is.data.frame(env_data)) || ncol(env_data) < 2L ||
        !is.numeric(env_data[, 1]) || !is.numeric(env_data[, 2]) ||
        any(!is.finite(env_data[, 1])) || any(!is.finite(env_data[, 2]))) return(NULL)
    if (missing(mu_par) || !nrow(env_data) || tot_time > max(env_data[, 1]) ||
        min(env_data[, 1]) > 0 || !is.finite(max(env_data[, 1]) * 1.1)) return(NULL)
    # Delegate unsupported rates before paying for the million-point spline.
    lamb_spec <- .az_classify_rate_fn(f.lamb, is_env = TRUE, parameters = lamb_par)
    mu_spec   <- .az_classify_rate_fn(f.mu, is_env = TRUE, parameters = mu_par)
    if (is.null(lamb_spec) || is.null(mu_spec)) return(NULL)
    if (is.null(df)) {
      df <- stats::smooth.spline(x = env_data[, 1], env_data[, 2])$df
    }
    spline_result <- pspline::sm.spline(env_data[, 1], env_data[, 2], df = df)
    env_func <- function(t) { stats::predict(spline_result, t) }

    lower_bound_control <- 0.10
    upper_bound_control <- 0.10
    lower_bound <- min(env_data[, 1])
    upper_bound <- max(env_data[, 1])
    a_bound <- lower_bound * (1.0 - lower_bound_control)
    b_bound <- upper_bound * (1.0 + upper_bound_control)
    time_tabulated <- seq(from = a_bound, to = b_bound, length.out = 1 + 1e6)
    env_tabulated  <- as.double(env_func(time_tabulated))

    env_func_tab <- function(t) {
      b <- b_bound
      a <- a_bound
      n <- length(env_tabulated) - 1
      index <- 1 + as.integer((t - a) * n / (b - a))
      return(env_tabulated[index])
    }
    f.lamb.env <- function(t, y) { f.lamb(t, env_func_tab(t), y) }
    f.mu.env   <- function(t, y) { f.mu(t, env_func_tab(t), y) }

    env_ctx   <- list(tab = env_tabulated, a = a_bound, b = b_bound)

    res <- fast_fit_bd_core(
      phylo, tot_time, f.lamb.env, f.mu.env, lamb_par, mu_par,
      f = f, meth = meth, cst.lamb = cst.lamb, cst.mu = cst.mu,
      expo.lamb = expo.lamb, expo.mu = expo.mu, fix.mu = fix.mu,
      dt = dt, cond = cond,
      lamb_spec = lamb_spec, mu_spec = mu_spec, env_ctx = env_ctx
    )
    # The returned rate closures retain this frame. Keep only the lookup table.
    env_ctx <- time_tabulated <- NULL
    if (is.null(res)) return(NULL)
    res$model  <- "environmental birth death"
    res$f.lamb <- function(t) { abs(f.lamb(t, env_func_tab(t), res$lamb_par)) }
    if (fix.mu == FALSE) {
      res$f.mu <- function(t) { abs(f.mu(t, env_func_tab(t), res$mu_par)) }
    }
    class(res) <- "fit.env"
    return(res)
  }

  smoke_load <- function(task_dir, tier) {
    task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
    if (!nzchar(Sys.getenv("ZYME_THREADS")))
      Sys.setenv(ZYME_THREADS = as.character(task$baseline_threads[[1L]]))
    ds <- Filter(function(d) identical(d$tier, tier), task$datasets)
    inp <- readRDS(resolve_dataset_path(task_dir, ds[[1L]]$path))
    phylo    <- inp$phylo
    tot_time <- inp$tot_time
    f_samp   <- inp$f
    dt_step  <- inp$dt
    env_data <- inp$env_data
    env_df   <- inp$env_df
    r0       <- log(ape::Ntip(phylo) / 2.0) / tot_time
    alpha0   <- 0.1 / tot_time
    lin_slp0 <- 0.1 * r0 / tot_time
    env_sd   <- stats::sd(env_data[, 2], na.rm = TRUE)
    env_slp0 <- if (is.finite(env_sd) && env_sd > 0) 0.05 / env_sd else 0.01

    f_lamb_exp     <- function(t, y) y[1] * exp(y[2] * t)
    f_lamb_lin     <- function(t, y) y[1] + y[2] * t
    f_mu_zero      <- function(t, y) 0
    f_mu_cst       <- function(t, y) y[1]
    f_env_lamb_exp <- function(t, x, y) y[1] * exp(y[2] * x)
    f_env_mu_zero  <- function(t, x, y) 0
    f_env_mu_cst   <- function(t, x, y) y[1]
    list(phylo = phylo, tot_time = tot_time, f_samp = f_samp, dt_step = dt_step,
         env_data = env_data, env_df = env_df, r0 = r0, alpha0 = alpha0,
         lin_slp0 = lin_slp0, env_slp0 = env_slp0, f_lamb_exp = f_lamb_exp,
         f_lamb_lin = f_lamb_lin, f_mu_zero = f_mu_zero, f_mu_cst = f_mu_cst,
         f_env_lamb_exp = f_env_lamb_exp, f_env_mu_zero = f_env_mu_zero,
         f_env_mu_cst = f_env_mu_cst)
  }

  smoke_call <- function(inputs) with(inputs, {
    fit_bd_bexp_pb <- RPANDA::fit_bd(
      phylo, tot_time, f_lamb_exp, f_mu_zero,
      lamb_par = c(r0, alpha0), mu_par = numeric(0),
      f = f_samp, expo.lamb = TRUE, fix.mu = TRUE, dt = 0, cond = "crown"
    )

    fit_bd_bexp_dcst <- RPANDA::fit_bd(
      phylo, tot_time, f_lamb_exp, f_mu_cst,
      lamb_par = c(r0, alpha0), mu_par = c(0.1 * r0),
      f = f_samp, expo.lamb = TRUE, cst.mu = TRUE, dt = 0, cond = "crown"
    )

    fit_bd_blin_pb <- RPANDA::fit_bd(
      phylo, tot_time, f_lamb_lin, f_mu_zero,
      lamb_par = c(r0, lin_slp0), mu_par = numeric(0),
      f = f_samp, fix.mu = TRUE, dt = dt_step, cond = "crown"
    )

    fit_env_bexp_pb <- RPANDA::fit_env(
      phylo, env_data, tot_time, f_env_lamb_exp, f_env_mu_zero,
      lamb_par = c(r0, env_slp0), mu_par = numeric(0),
      df = env_df, f = f_samp, fix.mu = TRUE, dt = dt_step, cond = "crown"
    )

    fit_env_bexp_dcst <- RPANDA::fit_env(
      phylo, env_data, tot_time, f_env_lamb_exp, f_env_mu_cst,
      lamb_par = c(r0, env_slp0), mu_par = c(0.1 * r0),
      df = env_df, f = f_samp, cst.mu = TRUE, dt = dt_step, cond = "crown"
    )
    fits <- list(
      bd_bexp_pb    = fit_bd_bexp_pb,
      bd_bexp_dcst  = fit_bd_bexp_dcst,
      bd_blin_pb    = fit_bd_blin_pb,
      env_bexp_pb   = fit_env_bexp_pb,
      env_bexp_dcst = fit_env_bexp_dcst
    )
    list(fits = fits, phylo = phylo, tot_time = tot_time, f_samp = f_samp)
  })

  smoke_save <- function(result, dir, tier = "small", ...) {
    fits <- result$fits
    phylo <- result$phylo
    tot_time <- result$tot_time
    f_samp <- result$f_samp
    fit_bd_bexp_dcst <- fits$bd_bexp_dcst
    model_names <- names(fits)

    lh_vec   <- vapply(fits, function(z) as.numeric(z$LH), numeric(1))
    aicc_vec <- vapply(fits, function(z) as.numeric(z$aicc), numeric(1))
    delta_aicc <- aicc_vec - min(aicc_vec)
    aicw_vec <- exp(-0.5 * delta_aicc) / sum(exp(-0.5 * delta_aicc))
    t_grid <- seq(0, tot_time, length.out = 20L)
    lamb_curves <- lapply(fits, function(z) as.numeric(z$f.lamb(t_grid)))
    mu_curves   <- lapply(fits, function(z) {
      if (!is.null(z$f.mu)) as.numeric(z$f.mu(t_grid)) else rep(0.0, length(t_grid))
    })

    # Direct likelihood_bd parity checks at fitted parameters across cond="crown", "stem", FALSE
    lh_direct <- c(
      bexp_dcst_crown = RPANDA::likelihood_bd(
        phylo, tot_time,
        function(t) abs(fit_bd_bexp_dcst$lamb_par[1] * exp(fit_bd_bexp_dcst$lamb_par[2] * t)),
        function(t) abs(fit_bd_bexp_dcst$mu_par[1]),
        f = f_samp, expo.lamb = TRUE, cst.mu = TRUE, dt = 0, cond = "crown"
      ),
      bexp_dcst_stem = RPANDA::likelihood_bd(
        phylo, tot_time,
        function(t) abs(fit_bd_bexp_dcst$lamb_par[1] * exp(fit_bd_bexp_dcst$lamb_par[2] * t)),
        function(t) abs(fit_bd_bexp_dcst$mu_par[1]),
        f = f_samp, expo.lamb = TRUE, cst.mu = TRUE, dt = 0, cond = "stem"
      ),
      bexp_dcst_false = RPANDA::likelihood_bd(
        phylo, tot_time,
        function(t) abs(fit_bd_bexp_dcst$lamb_par[1] * exp(fit_bd_bexp_dcst$lamb_par[2] * t)),
        function(t) abs(fit_bd_bexp_dcst$mu_par[1]),
        f = f_samp, expo.lamb = TRUE, cst.mu = TRUE, dt = 0, cond = FALSE
      )
    )

    eval_bundle <- list(
      models       = model_names,
      classes      = lapply(fits, class),
      model_labels = vapply(fits, function(z) as.character(z$model), character(1)),
      slot_names   = lapply(fits, names),
      lh_vec       = lh_vec,
      aicc_vec     = aicc_vec,
      aicw_vec     = aicw_vec,
      lamb_pars    = lapply(fits, function(z) as.numeric(z$lamb_par)),
      mu_pars      = lapply(fits, function(z) if (!is.null(z$mu_par)) as.numeric(z$mu_par) else numeric(0)),
      lamb_curves  = lamb_curves,
      mu_curves    = mu_curves,
      lh_direct    = lh_direct
    )

    saveRDS(eval_bundle, file.path(dir, "rpanda_eval.rds"))
  }

  register_patch(
    name = "rpanda",
    upstream = "RPANDA",
    targets = list(
      fit_bd = .dispatch(fast_fit_bd, RPANDA::fit_bd),
      fit_env = .dispatch(fast_fit_env, RPANDA::fit_env),
      likelihood_bd = .dispatch(fast_likelihood_bd, orig_lik)
    ),
    smoke = list(load = smoke_load, call = smoke_call, save = smoke_save),
    tested_against = "RPANDA 2.5",
    tested_upstream_versions = list(RPANDA = "2.5")
  )
}
