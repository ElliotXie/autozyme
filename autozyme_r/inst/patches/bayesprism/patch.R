# Lifted from autozyme task `test_bayesprism` (direct patch layout).
if (requireNamespace("BayesPrism", quietly = TRUE)) {
original_joint <- BayesPrism::sample.Z.theta_n
original_theta <- BayesPrism::sample.theta_n
original_optimize_psi <- BayesPrism:::optimize.psi
original_run_gibbs_refTumor <- BayesPrism:::run.gibbs.refTumor
supported_version <- utils::packageVersion("BayesPrism") == "2.2.3"
if (!supported_version) message("BayesPrism sampler tested on 2.2.3 only. Using upstream.")

native_enabled <- function(sym = "az_bayesprism_chain") {
  if (!supported_version || !isNamespaceLoaded("autozyme")) return(FALSE)
  ns <- asNamespace("autozyme")
  exists(sym, ns, mode = "function", inherits = FALSE) &&
    !ns$is_disabled() &&
    !isTRUE(ns$.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE")))
}

fallback_state <- new.env(parent = emptyenv())
positive_phi <- function(phi) {
  if (all(phi > 0)) return(TRUE)
  if (!isTRUE(fallback_state$zero_phi) && any(phi == 0)) {
    fallback_state$zero_phi <- TRUE
    message("BayesPrism: phi contains zeros (possible with pseudo.min = 0). Using upstream for this call.")
  }
  FALSE
}

eligible <- function(x, phi, alpha, idx) {
  # snowfall exports these closures even to workers without this package build.
  if (!native_enabled("az_bayesprism_chain")) return(FALSE)
  is.matrix(phi) && is.numeric(phi) && !is.object(phi) &&
    nrow(phi) > 0L && ncol(phi) > 0L &&
    all(is.finite(phi)) && positive_phi(phi) && all(phi <= 1) &&
    is.numeric(x) && !is.object(x) && is.null(dim(x)) && length(x) == ncol(phi) &&
    all(is.finite(x)) && all(x >= 0 & x < .Machine$integer.max + 1) &&
    is.numeric(alpha) && !is.object(alpha) && is.null(attributes(alpha)) &&
    length(alpha) == 1L && is.finite(alpha) && alpha >= 1 &&
    is.numeric(idx) && !is.object(idx) && length(idx) > 0L &&
    all(is.finite(idx)) && all(idx >= 1 & idx <= .Machine$integer.max & idx == floor(idx))
}

sample_chain <- function(x, phi, alpha, idx, joint) {
  storage.mode(phi) <- "double"
  # Match rmultinom's truncation of nonnegative expected counts once per chain.
  counts <- as.integer(x)
  az_bayesprism_chain(phi, counts, as.double(alpha), as.integer(idx), joint)
}

joint <- function(X_n, phi, alpha, gibbs.idx, compute.elbo = FALSE) {
  if (!identical(compute.elbo, FALSE) || !eligible(X_n, phi, alpha, gibbs.idx))
    return(original_joint(X_n, phi, alpha, gibbs.idx, compute.elbo))
  sample_chain(X_n, phi, alpha, gibbs.idx, TRUE)
}

theta <- function(X_n, phi, alpha, gibbs.idx) {
  if (!eligible(X_n, phi, alpha, gibbs.idx))
    return(original_theta(X_n, phi, alpha, gibbs.idx))
  sample_chain(X_n, phi, alpha, gibbs.idx, FALSE)
}

opt_psi <- function(phi, Z_gt, prior.num, opt.control) {
  if (!native_enabled("az_bayesprism_optimize_psi") ||
      !is.list(opt.control) ||
      !is.matrix(phi) || !is.numeric(phi) || is.object(phi) ||
      !is.matrix(Z_gt) || !is.numeric(Z_gt) || is.object(Z_gt) ||
      nrow(phi) <= 0L || ncol(phi) <= 0L ||
      nrow(Z_gt) != ncol(phi) || ncol(Z_gt) != nrow(phi) ||
      !all(is.finite(phi)) || !positive_phi(phi) ||
      !all(is.finite(Z_gt)) ||
      !is.numeric(prior.num) || length(prior.num) != 1L || !is.finite(prior.num)) {
    return(original_optimize_psi(phi, Z_gt, prior.num, opt.control))
  }
  ctrl <- list(maxit = 500, maximize = FALSE, trace = 0, eps = 1e-07,
               dowarn = TRUE, tol = 0, maxNA = 500)
  n_cores <- if (!is.null(opt.control$n.cores)) opt.control$n.cores else 1L
  opt_clean <- opt.control
  opt_clean$n.cores <- NULL
  namc <- names(opt_clean)
  if (length(namc) > 0L && !all(namc %in% names(ctrl))) {
    return(original_optimize_psi(phi, Z_gt, prior.num, opt.control))
  }
  ctrl[namc] <- opt_clean
  if (isTRUE(ctrl$maximize) || !identical(as.numeric(ctrl$trace), 0) ||
      !is.numeric(ctrl$maxit) || !is.finite(ctrl$maxit) || ctrl$maxit < 1 ||
      !is.numeric(ctrl$tol) || !is.finite(ctrl$tol) || ctrl$tol < 0 ||
      !is.numeric(ctrl$maxNA) || !is.finite(ctrl$maxNA) || ctrl$maxNA < 1 ||
      !is.numeric(n_cores) || length(n_cores) != 1L || !is.finite(n_cores) || n_cores < 1) {
    return(original_optimize_psi(phi, Z_gt, prior.num, opt.control))
  }
  phi.dimnames <- dimnames(phi)
  storage.mode(phi) <- "double"
  storage.mode(Z_gt) <- "double"
  res <- az_bayesprism_optimize_psi(phi, Z_gt, as.double(prior.num),
                                    as.integer(ctrl$maxit), as.double(ctrl$tol),
                                    as.integer(ctrl$maxNA), as.integer(n_cores))
  dimnames(res$psi) <- phi.dimnames
  res
}

# Bypass snowfall PSOCK spawn and temp-file disk I/O in run.gibbs.refTumor when n.cores == 1.
# Preserves master .Random.seed (since upstream PSOCK workers do not mutate master RNG).
run_gibbs_refTumor_fast <- function(gibbsSampler.obj) {
  if (!native_enabled("az_bayesprism_chain"))
    return(original_run_gibbs_refTumor(gibbsSampler.obj))
  gibbs.control <- gibbsSampler.obj@gibbs.control
  if (!is.list(gibbs.control) || is.null(gibbs.control$n.cores) ||
      !is.numeric(gibbs.control$n.cores) || length(gibbs.control$n.cores) != 1L ||
      gibbs.control$n.cores != 1 || is.null(gibbs.control$seed)) {
    return(original_run_gibbs_refTumor(gibbsSampler.obj))
  }
  psi_mal <- gibbsSampler.obj@reference@psi_mal
  psi_env <- gibbsSampler.obj@reference@psi_env
  key <- gibbsSampler.obj@reference@key
  X <- gibbsSampler.obj@X
  alpha <- gibbs.control$alpha
  gibbs.idx <- BayesPrism:::get.gibbs.idx(gibbs.control)
  seed <- gibbs.control$seed
  had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (had_seed) saved_seed <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  old_kind <- RNGkind()
  on.exit({
    # Changing kinds can rewrite .Random.seed, so restore the seed last.
    do.call(RNGkind, as.list(old_kind))
    if (had_seed) assign(".Random.seed", saved_seed, envir = .GlobalEnv)
    else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
      rm(".Random.seed", envir = .GlobalEnv)
  }, add = TRUE)
  cat("Start run... \n")
  gibbs.list <- lapply(seq_len(nrow(X)), function(n) {
    # Each upstream sample is seeded in a fresh PSOCK worker.
    set.seed(seed, kind = "default", normal.kind = "default", sample.kind = "default")
    phi_n <- rbind(psi_mal[n, ], psi_env)
    nonzero.idx <- apply(phi_n, 2, max) > 0
    theta(X_n = X[n, nonzero.idx],
          phi = phi_n[, nonzero.idx, drop = FALSE],
          alpha = alpha,
          gibbs.idx = gibbs.idx)
  })
  BayesPrism:::newThetaPost(bulkID = rownames(X),
                            cellType = c(key, rownames(psi_env)),
                            gibbs.list = gibbs.list)
}

# Check worker availability before consulting the package disable switch.
attr(joint, "autozyme_self_dispatch") <- TRUE
attr(theta, "autozyme_self_dispatch") <- TRUE
attr(opt_psi, "autozyme_self_dispatch") <- TRUE
attr(run_gibbs_refTumor_fast, "autozyme_self_dispatch") <- TRUE
register_patch(
  name = "bayesprism", upstream = "BayesPrism",
  targets = list(sample.Z.theta_n = joint, sample.theta_n = theta,
                 optimize.psi = opt_psi, run.gibbs.refTumor = run_gibbs_refTumor_fast),
  smoke = list(
    load = function(task_dir, tier = "small", threads = 1L) {
      source(file.path(task_dir, "setup", "workload.R"), local = TRUE)
      ctx <- load_prism(file.path(task_dir, "data", paste0(tier, ".tsv")))
      list(input = ctx, run = run_prism)
    },
    call = function(ctx) ctx$run(ctx$input),
    save = function(res, dir, ...) saveRDS(res, file.path(dir, "result.rds"))
  ),
  tested_against = "BayesPrism 2.2.3",
  tested_upstream_versions = list(BayesPrism = "2.2.3")
)
}
