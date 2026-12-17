# Patch for miloR::calcNhoodDistance.
#
# Lifted from autozyme task `test_milor` (best.ref 7cb8071).
#
# Upstream computes every neighbourhood's pairwise Euclidean distance matrix
# with an R double loop (`.calc_distance`: lapply over rows x apply over rows),
# re-forcing `reducedDim(x, reduced.dim)` (S4 dispatch + updateObject) once per
# neighbourhood, then assembles each result through `sparseMatrix(repr = "T")`.
#
# The fast path is the converged pipeline/run.R implementation:
#   * resolve the reduced dimension once and coerce it to a base double matrix;
#   * pass the neighbourhood membership (`which(nhoods(x) != 0, arr.ind = TRUE)`)
#     to one C++ call (`fast_milor_pdist_batch`, src/milor.cpp);
#   * build each per-neighbourhood dgCMatrix directly, sharing the `i`, `p`
#     and `Dim` slots across neighbourhoods of equal size; dimnames are the
#     neighbourhood's cell names (rownames of the reduced dimension) on both
#     axes, as upstream;
#   * fill the distances with a std::thread work-stealing pool over
#     neighbourhoods (same per-pair accumulation order as upstream: squared
#     differences summed left to right over the d columns, then sqrt);
#   * store the list with a direct slot assignment.
#
# Output contract: per-neighbourhood dgCMatrix with the neighbourhood's cell
# names as rownames and colnames, the same class and dimnames upstream stores
# (its setter converts the dgTMatrix values to dgCMatrix). Distances use the
# same accumulation order; on x86_64 they can differ from upstream by ~1e-14
# because R's sum() accumulates in long double there.
#
# Threads: autozyme::auto_threads() (ZYME_THREADS / AUTOZYME_THREADS /
# OMP_NUM_THREADS, option autozyme.threads, else min(4, physical cores)).
# Upstream has no parallel knob (outcome B), so multi-thread speedups include
# this new parallel layer; the 1-thread number is algorithmic only.
#
# The internal helper miloR:::.calc_distance is not replaced: upstream calls it
# only from calcNhoodDistance, which this patch replaces.

if (requireNamespace("miloR", quietly = TRUE) &&
    requireNamespace("SingleCellExperiment", quietly = TRUE) &&
    requireNamespace("SummarizedExperiment", quietly = TRUE) &&
    requireNamespace("Matrix", quietly = TRUE)) {

  .milor_upstream_calcNhoodDistance <-
    utils::getFromNamespace("calcNhoodDistance", "miloR")

  fast_milor_calcNhoodDistance <- function(
      x, d, reduced.dim = NULL, use.assay = "logcounts", zyme = TRUE) {
    if (!isTRUE(zyme)) {
      return(.milor_upstream_calcNhoodDistance(
        x, d, reduced.dim = reduced.dim, use.assay = use.assay
      ))
    }
    if (!methods::is(x, "Milo")) stop("Input is not a valid Milo object")

    if (length(SingleCellExperiment::reducedDimNames(x)) == 0L &&
        is.null(reduced.dim)) {
      message("Computing PCA on input")
      x_pca <- irlba::prcomp_irlba(
        t(SummarizedExperiment::assay(x, use.assay)),
        n = min(d + 1L, ncol(x) - 1L),
        scale. = TRUE,
        center = TRUE
      )
      SingleCellExperiment::reducedDim(x, "PCA") <- x_pca$x
    } else if (length(SingleCellExperiment::reducedDimNames(x)) == 0L &&
               is.character(reduced.dim)) {
      stop(reduced.dim, " not found in reducedDim slot")
    }

    non_zero_nhoods <- Matrix::which(miloR::nhoods(x) != 0, arr.ind = TRUE)
    n_nhoods <- ncol(miloR::nhoods(x))

    # Resolve the reduced dimension once (upstream re-evaluates
    # reducedDim(x, reduced.dim) inside the per-neighbourhood closure).
    if (is.character(reduced.dim)) {
      if (!any(names(SingleCellExperiment::reducedDims(x)) %in% reduced.dim)) {
        stop(reduced.dim, " not found in the reducedDim slot")
      }
      reduced_matrix <- SingleCellExperiment::reducedDim(x, reduced.dim)[
        , seq_len(d), drop = FALSE
      ]
      name_output <- TRUE
    } else if (methods::is(reduced.dim, "matrix")) {
      reduced_matrix <- reduced.dim[, seq_len(d), drop = FALSE]
      name_output <- FALSE
    } else if (is.null(reduced.dim)) {
      if (!any(names(SingleCellExperiment::reducedDims(x)) %in% "PCA")) {
        stop("No reduced.dim slot specified")
      }
      reduced_matrix <- SingleCellExperiment::reducedDim(x, "PCA")[
        , seq_len(d), drop = FALSE
      ]
      name_output <- TRUE
    } else {
      # Upstream has no branch for other types and fails later; keep its
      # behaviour for anything outside the fast path.
      return(.milor_upstream_calcNhoodDistance(
        x, d, reduced.dim = reduced.dim, use.assay = use.assay
      ))
    }

    if (!is.matrix(reduced_matrix)) reduced_matrix <- as.matrix(reduced_matrix)
    if (typeof(reduced_matrix) != "double") {
      storage.mode(reduced_matrix) <- "double"
    }
    storage.mode(non_zero_nhoods) <- "integer"

    distances <- fast_milor_pdist_batch(
      reduced_matrix,
      non_zero_nhoods,
      as.integer(n_nhoods),
      rownames(reduced_matrix),
      as.integer(autozyme::auto_threads())
    )
    if (name_output) names(distances) <- miloR::nhoodIndex(x)

    # Direct slot assignment, as in the converged pipeline. Upstream's
    # `nhoodDistances<-` method stores only values it converts from dgTMatrix;
    # it would drop this list of dgCMatrix values.
    x@nhoodDistances <- distances
    x
  }

  .milor_smoke_load <- function(task_dir, tier) {
    suppressPackageStartupMessages({
      library(miloR)
      library(SingleCellExperiment)
      library(Matrix)
    })
    task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
    ds <- Filter(function(entry) identical(entry$tier, tier), task$datasets)
    if (length(ds) == 0L) stop("no dataset for tier '", tier, "' in task.yaml")
    payload <- readRDS(resolve_dataset_path(task_dir, ds[[1L]]$path))
    list(
      milo = payload$milo,
      d = if (is.null(payload$d)) 30L else payload$d,
      reduced.dim = if (is.null(payload$reduced.dim)) "PCA" else payload$reduced.dim
    )
  }

  .milor_smoke_call <- function(input) {
    miloR::calcNhoodDistance(
      input$milo, d = input$d, reduced.dim = input$reduced.dim
    )
  }

  .milor_smoke_save <- function(result, dir, tier, ...) {
    saveRDS(
      list(nhoodDistances = miloR::nhoodDistances(result)),
      file.path(dir, "result.rds")
    )
  }

  register_patch(
    name = "milor",
    upstream = "miloR",
    targets = list(calcNhoodDistance = fast_milor_calcNhoodDistance),
    smoke = list(
      load = .milor_smoke_load,
      call = .milor_smoke_call,
      save = .milor_smoke_save
    ),
    tested_against = "miloR 2.9.1",
    tested_upstream_versions = list(miloR = "2.9.1")
  )
}
