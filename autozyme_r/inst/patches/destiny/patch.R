# Lifted from autozyme task `test_destiny`.
# Tested with destiny 3.27.0 (theislab/destiny@60d1159).
# DiffusionMap(data, n_pcs = NA) and defaults use fused Euclidean covertree-
# compatible kNN, sparse normalization and symmetric RSpectra on finite scores.
# Upstream handles preprocessing (including PCA), diagnostics, other metrics,
# censoring, custom neighbors, global sigma estimation and unsupported shapes.
# Ties at k use cell index order, so discrete graphs may differ from covertree.
# Floating point reductions affect low bits. Signs and repeated-eigenvalue
# bases (e.g. disconnected graphs) may differ. ZYME_THREADS defaults to one.
# zyme = FALSE, with_disabled(), AUTOZYME_DISABLE_NATIVE=1 and
# AUTOZYME_PORTABLE_KERNEL=0 delegate the entire call to destiny.

if (requireNamespace("destiny", quietly = TRUE)) {
  original <- destiny::DiffusionMap

  threads <- function() {
    t <- suppressWarnings(as.integer(Sys.getenv("ZYME_THREADS",
      as.character(getOption("autozyme.threads", Sys.getenv("AUTOZYME_THREADS", "1"))))))
    if (is.na(t) || t < 1L || t > 1024L) 1L else t
  }

  extract <- function(data, vars) {
    if (!is.matrix(data) || is.object(data) || !is.numeric(data) || nrow(data) < 1L ||
        !is.null(vars) || ncol(data) < 2L || !all(is.finite(data)))
      return(utils::getFromNamespace("dataset_extract_doublematrix", "destiny")(data, vars))
    mat <- data
    storage.mode(mat) <- "double"
    dupes <- az_destiny_duplicated_rows(mat, threads())
    if (any(dupes)) {
      data <- data[!dupes, ]
      warning("Duplicate rows removed from data. Consider explicitly using `df[!duplicated(df), ]`")
    }
    data
  }

  solve_graph <- function(m, count, t) {
    n <- nrow(m)
    opts <- list(initvec = stats::runif(n) - 0.5)
    if (t > 1L && length(m@x) >= 50000L) {
      splits <- az_destiny_compute_col_splits(m@p, t)
      multiply <- function(x, args) az_destiny_sym_spmv(m@p, m@i, m@x, x, splits, t, TRUE)
      RSpectra::eigs_sym(multiply, count, which = "LM", n = n, opts = opts)
    } else {
      tri <- methods::new("dgCMatrix", i = m@i, p = m@p, x = m@x, Dim = m@Dim)
      RSpectra::eigs_sym(tri, count, which = "LM", lower = FALSE, opts = opts)
    }
  }

  positive <- function(x) is.numeric(x) && !is.object(x) && length(x) == 1L &&
    is.finite(x) && x >= 1 && x <= .Machine$integer.max && x == floor(x)

  graph <- function(mat, n, k, count, ranks, sigma, norm, params) {
    if (!positive(k) || k >= n || !positive(count) || count + 1 >= n ||
        as.double(n) * k > .Machine$integer.max ||
        !is.logical(norm) || length(norm) != 1L || is.na(norm) ||
        !is.list(params) || is.object(params) || anyDuplicated(names(params)) ||
        (length(params) && (is.null(names(params)) ||
          !all(names(params) %in% c("method", "sym", "verbose")))) ||
        ("method" %in% names(params) && !identical(params$method, "covertree")) ||
        ("sym" %in% names(params) && !isTRUE(params$sym))) return(NULL)

    local <- identical(sigma, "local")
    if (local) {
      if (!is.numeric(ranks) || is.object(ranks) || !length(ranks) ||
          any(!is.finite(ranks) | ranks < 1 | ranks > k)) return(NULL)
      value <- NULL
    } else {
      value <- if (methods::is(sigma, "Sigmas")) destiny::optimal_sigma(sigma) else sigma
      if (!is.numeric(value) || is.object(value) || !is.null(dim(value)) ||
          !length(value) %in% c(1L, n) || any(!is.finite(value) |
            value < sqrt(.Machine$double.xmin) |
            value > sqrt(.Machine$double.xmax / 2))) return(NULL)
    }

    convert <- !is.double(mat)
    if (methods::is(mat, "Matrix") && prod(as.double(dim(mat))) <= 2e8)
      mat <- as.matrix(mat)
    if (!is.matrix(mat) || !(is.integer(mat) || is.double(mat)) ||
        nrow(mat) != n || ncol(mat) < 1L || !all(is.finite(mat)) ||
        max(abs(range(mat))) > sqrt(.Machine$double.xmax / (4 * ncol(mat)))) return(NULL)
    storage.mode(mat) <- "double"
    if (convert) warning("find_knn does not yet support sparse matrices, converting data to a dense matrix.")
    t <- threads()
    core <- az_destiny_diffusion_core(mat, as.integer(k), "euclidean",
      if (local) as.integer(ranks) else integer(),
      if (local) NULL else as.double(value), norm, t)
    if (local) {
      value <- core$sigma
      names(value) <- rownames(mat)
    }
    sigmas <- if (methods::is(sigma, "Sigmas")) sigma else methods::new("Sigmas",
      log_sigmas = NULL, dim_norms = NULL, optimal_sigma = value,
      optimal_idx = NULL, avrd_norms = NULL)
    m <- methods::new("dsCMatrix", i = core$i, p = core$p, x = core$x,
                      Dim = as.integer(c(n, n)), uplo = "U")
    list(m = m, sigmas = sigmas, d = core$d, d_norm = core$d_norm,
         eig = solve_graph(m, count + 1L, t))
  }

  # Keep upstream promises, argument checks, PCA, imputation and S4 assembly.
  # Replace only the contiguous graph block in a private copy. On an unsupported
  # branch execute the original expressions in place so PCA and RNG run once.
  build <- function(fn) {
    expr <- as.list(body(fn))
    assigns <- function(name) which(vapply(expr, function(e)
      is.call(e) && identical(e[[1L]], quote(`<-`)) &&
        identical(e[[2L]], as.name(name)), logical(1)))
    start <- assigns("knn")
    end <- assigns("eig_transitions")
    if (length(start) != 1L || length(end) != 1L || start >= end ||
        !identical(expr[[start]][[3L]][[1L]], quote(get_knn)) ||
        !identical(expr[[end]][[3L]][[1L]], quote(decomp_transitions))) return(fn)
    fallback <- as.call(c(list(quote(`{`)), expr[start:end]))
    block <- substitute({
      result <- if (!censor && identical(verbose, FALSE) && identical(distance, "euclidean"))
        .graph(data_or_pca, n, k, n_eigs, n_local, sigma, density_norm, knn_params)
      if (is.null(result)) ORIGINAL else {
        sigmas <- result$sigmas
        transitions <- result$m
        d <- result$d
        d_norm <- result$d_norm
        if (rotate) d_rot <- Diagonal(x = d_norm ^ -.5)
        eig_transitions <- result$eig
      }
    }, list(ORIGINAL = fallback))
    body(fn) <- as.call(append(expr[-(start:end)], list(block), after = start - 1L))
    environment(fn) <- list2env(list(.graph = graph, dataset_extract_doublematrix = extract),
                               parent = environment(original))
    fn
  }
  accelerated <- build(original)
  fast_dm <- function(..., zyme = TRUE) {
    if (!isTRUE(zyme) || autozyme::is_disabled() ||
        isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE"))) ||
        identical(Sys.getenv("AUTOZYME_PORTABLE_KERNEL"), "0"))
      return(original(...))
    accelerated(...)
  }

  smoke_load <- function(task_dir, tier) {
    task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
    ds <- Filter(function(d) identical(d$tier, tier), task$datasets)
    options(mc.cores = threads())
    x <- readRDS(resolve_dataset_path(task_dir, ds[[1L]]$path))
    set.seed(as.integer(Sys.getenv("ZYME_RANDOM_SEED", "42")))
    x
  }
  smoke_save <- function(dm, dir, tier = "small", ...) {
    res <- list(
      eigenvalues  = destiny::eigenvalues(dm),
      eigenvectors = destiny::eigenvectors(dm),
      eigenvec0    = dm@eigenvec0,
      sigmas       = destiny::optimal_sigma(dm),
      d            = dm@d,
      d_norm       = dm@d_norm,
      transitions  = dm@transitions,
      k            = dm@k,
      distance     = dm@distance,
      density_norm = dm@density_norm
    )
    saveRDS(res, file.path(dir, "result.rds"))
  }

  register_patch(
    name = "destiny",
    upstream = "destiny",
    targets = list(DiffusionMap = fast_dm),
    smoke = list(load = smoke_load,
                 call = function(inputs) destiny::DiffusionMap(inputs, n_pcs = NA),
                 save = smoke_save),
    tested_against = "destiny 3.27.0",
    tested_upstream_versions = list(destiny = "3.27.0")
  )
}
