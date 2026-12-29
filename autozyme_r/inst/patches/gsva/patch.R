# Patch for GSVA::gsva on gsvaParam objects (explicit Gaussian-kernel GSVA).
#
# Lifted from autozyme task `test_gsva`. Kernels live in src/gsva.cpp.
# See `inst/patches/gsva/SCOPE.md` for full scope and limitations.
#
# Attested contract: gsva(gsvaParam(<dense double matrix>, <gene sets>,
# kcdf = "Gaussian")) with default rowNorm = "ecdf" and filterRows = TRUE,
# finite values, at least 200 samples, and at most 25% of values tied at their
# gene's minimum, on Unix with exact GSVA 2.7.28 (archived Bioconductor devel
# snapshot; current Bioconductor releases such as 2.4.9, 2.6.15, 3.0.14 and
# devel 3.1.9 fall back unchanged to upstream and receive no speedup).
#
# Important default-path note: upstream GSVA defaults to kcdf = "auto", which
# selects direct ECDF for dense matrices at >= 200 samples and Gaussian only
# below 200 samples. Consequently, a default gsva(gsvaParam(expr, sets)) call
# never enters this fast path and always delegates unchanged to upstream GSVA.
# SummarizedExperiment inputs, cohorts < 200 samples, Windows, non-2.7.28 GSVA
# builds, and zero-heavy matrices also delegate unchanged to upstream.
#
# Algorithm: tiled Gaussian CDF convolution (step = bw / 2, half-width = +/- 4 bw,
# cubic Lagrange binning and evaluation on every row, with 64-knot exact-tail
# fallback on wide spans), 14-bit quantization (16,384 levels) with exact
# double-precision upstream-order refinement for any crowded tail (> max(2, p/50))
# or crowded bin (>= max(2, p/80)), fused with a branchless counting-sort column
# ranker (exact ties.method = "last" among active genes) and 8-bit radix
# event-scan KS scorer via per-call std::thread workers honoring
# BiocParallel::bpworkers(BPPARAM) (avoiding GNU OpenMP post-fork deadlocks even
# when autozyme is late-loaded inside a forked worker). Every other input falls
# back to upstream.

if (requireNamespace("GSVA", quietly = TRUE) &&
    requireNamespace("BiocParallel", quietly = TRUE)) {

  .gsva_orig_method <- methods::getMethod(
    "gsva", "gsvaParam", where = asNamespace("GSVA"), optional = TRUE
  )
  .gsva_map_gene_sets <- get0(".filterAndMapGeneSets", envir = asNamespace("GSVA"),
                              inherits = FALSE)
  .gsva_wrap_data <- get0("wrapData", envir = asNamespace("GSVA"), inherits = FALSE)
  .gsva_set_names <- get0(".geneSetsIndices2Names", envir = asNamespace("GSVA"),
                          inherits = FALSE)
  .gsva_param_as_list <- get0(".gsvaParam_as_list", envir = asNamespace("GSVA"),
                              inherits = FALSE)
  .gsva_version_str <- tryCatch(
    utils::packageDescription("GSVA")[["Version"]],
    error = function(e) NULL
  )
  .gsva_fast_available <- .Platform$OS.type == "unix" &&
    !is.null(.gsva_map_gene_sets) && !is.null(.gsva_wrap_data) &&
    !is.null(.gsva_set_names) &&
    as.character(utils::packageVersion("GSVA")) == "2.7.28"

  .gsva_native_disabled <- function() {
    isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE", unset = ""))) ||
      isTRUE(.az_truthy(Sys.getenv("DISABLE_NATIVE_KERNELS", unset = "")))
  }

  # Fast bit-exact replacement for GSVA:::.filterAndMapGeneSets on plain character-vector
  # gene set lists with NullIdentifier/NULL annotation, avoiding S4 IRanges::CharacterList
  # construction and dispatch (~100ms saved per call). Returns NULL to delegate edge cases.
  .gsva_fast_map_sets <- function(param, features) {
    gs <- param@geneSets
    anno <- param@annotation
    if (!is.list(gs) || is.object(gs) || length(gs) == 0L ||
        !is.character(gs[[1L]]) || !is.character(features) ||
        (!is.null(anno) && !identical(class(anno)[1L], "NullIdentifier")) ||
        anyNA(features)) {
      return(NULL)
    }
    lens <- lengths(gs)
    if (sum(lens) == 0L) return(NULL)
    u <- unlist(gs, use.names = FALSE)
    if (!is.character(u)) return(NULL)
    m_all <- data.table::chmatch(u, features)
    ok <- !is.na(m_all)
    if (!any(ok)) return(NULL)

    grp <- rep.int(seq_along(gs), lens)[ok]
    vals <- m_all[ok]
    o <- order(grp, vals)
    grp_o <- grp[o]
    vals_o <- vals[o]
    n_o <- length(vals_o)
    if (n_o > 1L) {
      keep <- c(TRUE, grp_o[-1L] != grp_o[-n_o] | vals_o[-1L] != vals_o[-n_o])
      grp_k <- grp_o[keep]
      vals_k <- vals_o[keep]
    } else {
      grp_k <- grp_o
      vals_k <- vals_o
    }

    min_sz <- max(1L, as.integer(ceiling(param@minSize)))
    max_sz <- as.numeric(param@maxSize)
    counts <- tabulate(grp_k, nbins = length(gs))
    keep_sets <- which(counts >= min_sz & counts <= max_sz)
    if (length(keep_sets) == 0L) return(NULL)
    nms <- names(gs)
    if (!is.null(nms) && anyDuplicated(nms[keep_sets]) > 0L) return(NULL)
    in_keep <- counts[grp_k] >= min_sz & counts[grp_k] <= max_sz
    sp <- split(vals_k[in_keep], factor(grp_k[in_keep], levels = keep_sets))
    names(sp) <- if (!is.null(nms)) nms[keep_sets] else NULL
    if (any(counts[keep_sets] == 1L)) attr(sp, "gsva_has_size_one") <- TRUE
    sp
  }

  .gsva_on_fast_path <- function(param) {
    if (!.gsva_fast_available || .gsva_native_disabled()) return(FALSE)
    expr <- param@exprData
    is.matrix(expr) && is.double(expr) && !is.object(expr) &&
      ncol(expr) >= 200L && nrow(expr) >= 2L &&
      identical(param@kcdf, "Gaussian") &&
      identical(param@rowNorm, "ecdf") &&
      isTRUE(param@filterRows) &&
      !identical(param@ondisk, "yes")
  }

  fast_gsva <- function(param, verbose = TRUE,
                        BPPARAM = BiocParallel::SerialParam(progressbar = verbose),
                        ...) {
    upstream <- function() {
      .gsva_orig_method(param, verbose = verbose, BPPARAM = BPPARAM, ...)
    }
    if (autozyme::is_disabled() || ...length() > 0L ||
        !methods::is(BPPARAM, "BiocParallelParam") ||
        !.gsva_on_fast_path(param)) {
      return(upstream())
    }

    expr <- param@exprData
    n_threads <- tryCatch(
      as.integer(BiocParallel::bpworkers(BPPARAM)),
      error = function(e) NA_integer_
    )
    if (length(n_threads) != 1L || is.na(n_threads) || n_threads < 1L) {
      return(upstream())
    }

    # Optimistically map gene sets on full expr (zero copy); C++ verifies finiteness,
    # non-constant rows, and <=25% min-tie gate inside Stage 1's single pass over expr.
    rn <- rownames(expr)
    sets <- .gsva_fast_map_sets(param, rn)
    if (is.null(sets)) {
      sets <- tryCatch(
        .gsva_map_gene_sets(param = param, filteredDataMatrix = expr, verbose = FALSE),
        error = function(e) NULL
      )
    }
    if (is.null(sets)) return(upstream())

    payload <- structure(
      list(expr = expr, keep_idx = integer(0L), sets = sets,
           n_threads = n_threads, check_input = TRUE),
      class = "gsva_fused_payload"
    )
    es <- gsva_score_dense_cpp(matrix(0L, 0L, 0L), payload,
                               param@maxDiff, param@absRanking, param@tau)
    if (ncol(es) == 0L) return(upstream())

    rn_keep <- rn
    if (isTRUE(attr(es, "gsva_needs_filter", exact = TRUE))) {
      keep_idx <- as.integer(es[1L, ])
      n_const <- nrow(expr) - length(keep_idx)
      if (isTRUE(verbose) && n_const > 0L) {
        message(sprintf("%d rows with constant values throughout the columns", n_const))
        message("Rows with constant values are discarded")
      }
      rn_keep <- if (is.null(rn)) NULL else rn[keep_idx]
      sets <- .gsva_fast_map_sets(param, rn_keep)
      if (is.null(sets)) {
        stub <- structure(numeric(0L), dim = c(length(keep_idx), 0L),
                          dimnames = list(rn_keep, NULL))
        sets <- .gsva_map_gene_sets(param = param, filteredDataMatrix = stub, verbose = FALSE)
      }
      payload <- structure(
        list(expr = expr, keep_idx = keep_idx, sets = sets,
             n_threads = n_threads, check_input = FALSE),
        class = "gsva_fused_payload"
      )
      es <- gsva_score_dense_cpp(matrix(0L, 0L, 0L), payload,
                                 param@maxDiff, param@absRanking, param@tau)
    }

    if (isTRUE(verbose) && isTRUE(attr(sets, "gsva_has_size_one", exact = TRUE))) {
      message("Some gene sets have size one. Consider setting minSize > 1")
    }

    dimnames(es) <- list(names(sets), colnames(expr))
    if (!is.null(.gsva_param_as_list) && !is.null(.gsva_version_str)) {
      attr(es, "gsvaParam") <- .gsva_param_as_list(param)
      attr(es, "assay") <- "es"
      attr(es, "gsvaVersion") <- .gsva_version_str
      attr(es, "geneSets") <- lapply(sets, function(i) rn_keep[i])
      return(es)
    }
    .gsva_wrap_data(
      param@exprData, es, param, "es", NA_real_, NA_real_, rem = 0, whdim = 2,
      dropAssays = TRUE, .gsva_set_names(indices = sets, names = rn_keep)
    )
  }

  register_patch(
    name = "gsva",
    upstream = "GSVA",
    targets = list(
      gsva = list(kind = "s4", signature = "gsvaParam", fn = fast_gsva)
    ),
    smoke = list(
      load = function(task_dir, tier) {
        task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
        ds <- Filter(function(d) d$tier == tier, task$datasets)
        if (length(ds) == 0L) stop("no dataset for tier '", tier, "' in task.yaml")
        list(
          expr = readRDS(resolve_dataset_path(task_dir, ds[[1]]$path)),
          gene_sets = readRDS(file.path(task_dir, "data", "genesets_hallmark.rds"))
        )
      },
      call = function(input) {
        param <- GSVA::gsvaParam(input$expr, input$gene_sets, kcdf = "Gaussian")
        GSVA::gsva(param, verbose = FALSE)
      },
      save = function(es, dir, tier, ...) {
        saveRDS(list(es = as.matrix(es)), file.path(dir, "result.rds"))
      }
    ),
    tested_against = "GSVA 2.7.28",
    tested_upstream_versions = list(GSVA = "2.7.28")
  )
}
