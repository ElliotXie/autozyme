# Lifted from autozyme task `test_bayesprism` (direct patch layout).
if (requireNamespace("BayesPrism", quietly = TRUE)) {
original_joint <- BayesPrism::sample.Z.theta_n
original_theta <- BayesPrism::sample.theta_n
supported_version <- utils::packageVersion("BayesPrism") == "2.2.3"
if (!supported_version) message("BayesPrism sampler tested on 2.2.3 only. Using upstream.")

eligible <- function(x, phi, alpha, idx) {
  # snowfall exports these closures even to workers without this package build.
  if (!supported_version || !isNamespaceLoaded("autozyme")) return(FALSE)
  ns <- asNamespace("autozyme")
  exists("az_bayesprism_step", ns, mode = "function", inherits = FALSE) &&
    !ns$is_disabled() &&
    !isTRUE(ns$.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE"))) &&
    is.matrix(phi) && is.numeric(phi) && !is.object(phi) &&
    nrow(phi) > 0L && ncol(phi) > 0L &&
    all(is.finite(phi)) && all(phi > 0 & phi <= 1) &&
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
  k <- nrow(phi)
  weights <- rep(1 / k, k)
  first <- second <- numeric(k)
  if (joint) z <- matrix(0, ncol(phi), k)
  retained <- unique(idx)
  for (i in seq_len(max(idx))) {
    keep <- i %in% retained
    draw <- az_bayesprism_step(phi, counts, weights, joint && keep)
    # Keep R's gamma generator and extended-precision sum in the original order.
    gamma <- stats::rgamma(k, draw[[1L]] + alpha)
    weights <- gamma / sum(gamma)
    if (keep) {
      if (joint) z <- z + draw[[2L]]
      first <- first + weights
      second <- second + weights^2
    }
  }
  n <- length(idx)
  mean <- first / n
  ans <- list(theta_n = mean, theta.cv_n = sqrt(second / n - mean^2) / mean)
  if (joint) c(list(Z_n = z / n), ans, list(gibbs.constant = 0)) else ans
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
# Check worker availability before consulting the package disable switch.
attr(joint, "autozyme_self_dispatch") <- TRUE
attr(theta, "autozyme_self_dispatch") <- TRUE
register_patch(
  name = "bayesprism", upstream = "BayesPrism",
  targets = list(sample.Z.theta_n = joint, sample.theta_n = theta),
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
