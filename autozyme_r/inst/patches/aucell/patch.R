# Lifted from autozyme task `test_aucell`.
# AUCell Option A. Standalone rankings stay upstream for exact RNG and S4
# semantics. Fused scores share one sampled permutation across overlapping sets.
if (requireNamespace("AUCell", quietly = TRUE)) {
upstream <- asNamespace("AUCell")
original_run <- upstream$.AUCell_run
original_calc <- upstream$.AUCell_calcAUC
original_build <- upstream$.AUCell_buildRankings

replay <- function() {
  mode <- getOption("AUCell.randomTies")
  isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE"))) ||
    identical(Sys.getenv("AUTOZYME_PORTABLE_KERNEL"), "0") ||
    isTRUE(mode) || identical(mode, "upstream")
}

valid_count <- function(x) {
  is.numeric(x) && length(x) == 1L && is.finite(x) &&
    x >= 1 && x <= .Machine$integer.max && x == floor(x)
}

.aucell_sample <- function(x, prep, cutoff, threads, sparse, BPPARAM = NULL) {
  seeds <- NULL
  seed <- if (!is.null(BPPARAM))
    tryCatch(BiocParallel::bpRNGseed(BPPARAM), error = function(e) NULL)
  if (is.numeric(seed) && length(seed) == 1L && !is.na(seed)) {
    # Scope both column seeds and tie sampling to the backend seed.
    had_seed <- exists(".Random.seed", globalenv(), inherits = FALSE)
    if (had_seed) saved <- get(".Random.seed", globalenv(), inherits = FALSE)
    kinds <- RNGkind()
    on.exit({
      if (!identical(RNGkind(), kinds)) do.call(RNGkind, as.list(kinds))
      if (had_seed) assign(".Random.seed", saved, globalenv())
      else if (exists(".Random.seed", globalenv(), inherits = FALSE))
        rm(list = ".Random.seed", envir = globalenv())
    })
    set.seed(as.integer(seed), "Mersenne-Twister", "Inversion", "Rejection")
    seeds <- stats::runif(2 * ncol(x))
  }
  az_aucell_sample(if (sparse) x@p else NULL, if (sparse) x@i else NULL,
                   if (sparse) x@x else x, dim(x), prep$gs_ptr, prep$gs_idx,
                   prep$inv_max_auc, cutoff, as.integer(threads), seeds)
}

.aucell_worker_threads <- function(n) {
  if (n > 1L && .Platform$OS.type == "unix") {
    child <- get0("isChild", envir = asNamespace("parallel"), inherits = FALSE)
    if (is.null(child) || child()) return(1L)
  }
  n
}

# Normalize all 4 AUCell geneSets input classes + exact upstream validation
.aucell_normalize_genesets <- function(geneSets) {
  if (is.character(geneSets)) {
    return(list(geneSet = geneSets))
  }
  if (methods::is(geneSets, "GeneSet")) {
    return(stats::setNames(list(GSEABase::geneIds(geneSets)),
                           GSEABase::setName(geneSets)))
  }
  if (methods::is(geneSets, "GeneSetCollection")) {
    return(GSEABase::geneIds(geneSets))
  }
  if (is.list(geneSets)) {
    return(geneSets)
  }
  NULL
}

.aucell_prepare_genesets <- function(geneSets, row_names, T_int, verbose = TRUE) {
  gs_list <- .aucell_normalize_genesets(geneSets)
  if (is.null(gs_list)) return(NULL)
  if (!is.list(gs_list) || is.null(names(gs_list))) {
    stop("geneSets should be a named list.")
  }
  if (anyNA(names(gs_list)) || any(!nzchar(names(gs_list))) ||
      anyDuplicated(names(gs_list))) return(NULL)
  lens_raw <- lengths(gs_list)
  if (any(lens_raw <= 0L)) {
    warning("Ignoring the following empty sets: ",
            paste0(names(lens_raw)[which(lens_raw <= 0L)], collapse = ", "))
    gs_list <- gs_list[which(lens_raw > 0L)]
  }
  if (length(gs_list) <= 0L) stop("No geneSets provided or remaining.")

  if ((T_int < 300L) && isTRUE(verbose)) {
    warning("Using only the first ", T_int,
            " genes (aucMaxRank) to calculate the AUC.", immediate. = TRUE)
  }
  if (T_int <= 0L) stop("aucMaxRank should be a positive value.")

  S_raw <- length(gs_list)
  set_names <- names(gs_list)
  G <- length(row_names)

  # Map deduplicated gene names to 1-based row indices (preserving all rows on duplicate rownames)
  if (anyNA(row_names)) return(NULL)
  n_genes_orig <- integer(S_raw)
  missing_cnt  <- integer(S_raw)
  mapped_list  <- vector("list", S_raw)

  uniq_sets <- lapply(gs_list, function(x) unique(as.character(x)))
  n_genes_orig <- lengths(uniq_sets)
  all_genes_flat <- unlist(uniq_sets, use.names = FALSE)
  offsets <- c(0L, cumsum(n_genes_orig))
  if (anyDuplicated(row_names)) {
    # Exact upstream semantics: rankings[which(rownames(rankings) %in% geneSet), , drop = FALSE]
    uniq_all <- unique(all_genes_flat)
    keep_rows <- which(row_names %in% uniq_all)
    idx_map <- vector("list", length(uniq_all))
    if (length(keep_rows) > 0L) {
      grp <- match(row_names[keep_rows], uniq_all)
      rows_by_u <- split(keep_rows, grp)
      idx_map[as.integer(names(rows_by_u))] <- rows_by_u
    }
    all_u_idx <- match(all_genes_flat, uniq_all)
    for (s in seq_len(S_raw)) {
      ui <- all_u_idx[(offsets[s] + 1L):offsets[s + 1L]]
      row_lists <- idx_map[ui]
      lens_u <- lengths(row_lists)
      missing_cnt[s] <- sum(lens_u == 0L)
      mapped_list[[s]] <- if (any(lens_u > 0L)) unlist(row_lists, use.names = FALSE) else integer(0)
    }
  } else {
    all_match <- match(all_genes_flat, row_names)
    for (s in seq_len(S_raw)) {
      m <- all_match[(offsets[s] + 1L):offsets[s + 1L]]
      present <- m[!is.na(m)]
      mapped_list[[s]] <- present
      missing_cnt[s] <- n_genes_orig[s] - length(present)
    }
  }

  missing_pct <- as.numeric(missing_cnt) / as.numeric(n_genes_orig)
  names(missing_pct) <- set_names

  if (all(missing_pct >= 0.80)) {
    stop("Fewer than 20% of the genes in the gene sets are included in the rankings.",
         "Check wether the gene IDs in the 'rankings' and 'geneSets' match.")
  }

  keep_mask <- rep(TRUE, S_raw)
  if (any(missing_pct > 0.80)) {
    warning("The following gene sets will be excluded from the analysis",
            "(less than 20% of their genes are available):\n",
            paste(names(missing_pct)[which(missing_pct >= 0.80)], collapse = ", "),
            sep = "", immediate. = TRUE)
    keep_mask <- (missing_pct < 0.80)
  }

  mapped_list  <- mapped_list[keep_mask]
  set_names    <- set_names[keep_mask]
  missing_cnt  <- missing_cnt[keep_mask]
  n_genes_orig <- n_genes_orig[keep_mask]
  missing_pct  <- missing_pct[keep_mask]

  if (sum(missing_cnt) > 0L && isTRUE(verbose)) {
    msg1 <- "Genes in the gene sets NOT available in the dataset: \n"
    idx_m <- which(missing_cnt > 0.01)
    msg2 <- vapply(idx_m, function(k) {
      paste0("\t", set_names[k], ": \t", missing_cnt[k],
             " (", round(missing_pct[k] * 100), "% of ", n_genes_orig[k], ")")
    }, character(1))
    message(msg1, paste(msg2, collapse = "\n"), sep = "")
  }

  S <- length(mapped_list)
  set_sizes <- lengths(mapped_list)

  # Exact maxAUC for normAUC=TRUE: sum_{k=1}^{K} (T - k) where K = min(|g_s|, T - 1)
  K_s <- pmin(set_sizes, T_int - 1L)
  max_auc <- as.numeric(K_s) * as.numeric(T_int) -
             0.5 * as.numeric(K_s) * as.numeric(K_s + 1L)
  inv_max_auc <- ifelse(max_auc > 0, 1.0 / max_auc, NaN)

  # Build inverted CSR gene (0-based) -> geneSet (0-based) index
  gene_flat <- unlist(mapped_list, use.names = FALSE)          # 1-based gene idx
  set_flat  <- rep.int(seq_len(S) - 1L, set_sizes)             # 0-based set idx

  if (length(gene_flat) > 0L) {
    ord <- order(gene_flat, set_flat)
    g_sorted <- gene_flat[ord]
    s_sorted <- as.integer(set_flat[ord])
    g_counts <- tabulate(g_sorted, nbins = G)
    gs_ptr   <- c(0L, cumsum(g_counts))
    active_genes <- which(g_counts > 0L) - 1L
  } else {
    g_sorted <- integer(0)
    s_sorted <- integer(0)
    gs_ptr   <- integer(G + 1L)
    active_genes <- integer(0)
  }

  list(
    S = S,
    G = G,
    set_names = set_names,
    set_sizes = as.integer(set_sizes),
    inv_max_auc = as.numeric(inv_max_auc),
    gs_ptr = as.integer(gs_ptr),
    gs_idx = as.integer(s_sorted),
    active_genes = as.integer(active_genes),
    gene_flat = as.integer(gene_flat),
    set_flat_1 = rep.int(seq_len(S), set_sizes)
  )
}

# Extract OpenMP worker count from BPPARAM; returns NA if exotic BPPARAM requires fallback
.aucell_resolve_threads <- function(BPPARAM, default_threads = 1L) {
  if (is.null(BPPARAM)) {
    return(max(1L, as.integer(default_threads)))
  }
  if (methods::is(BPPARAM, "SerialParam")) {
    return(1L)
  }
  if (methods::is(BPPARAM, "MulticoreParam") || methods::is(BPPARAM, "SnowParam")) {
    raw_w <- tryCatch(BiocParallel::bpworkers(BPPARAM), error = function(e) NA_integer_)
    if (is.numeric(raw_w) && length(raw_w) == 1L) {
      w <- as.integer(raw_w)
      if (is.na(w) || w < 1L) w <- 1L
      return(w)
    }
    return(NA_integer_)
  }
  NA_integer_
}


# Keep AUCell's block grid, detection statistics and plotting behavior.
build <- function(...) original_build(...)

run <- function(exprMat, geneSets, featureType = "genes", keepZeroesAsNA = FALSE,
                normAUC = TRUE, aucMaxRank = ceiling(0.05 * nrow(exprMat)),
                BPPARAM = NULL) {
  fallback <- function() original_run(exprMat, geneSets, featureType, keepZeroesAsNA,
                                      normAUC, aucMaxRank, BPPARAM)
  if (replay() || !identical(keepZeroesAsNA, FALSE) || !isTRUE(normAUC) ||
      !valid_count(aucMaxRank) || aucMaxRank <= 1L) return(fallback())
  # AUCell's S4 methods select assays before calling this helper.
  x <- exprMat
  if (methods::is(x, "DelayedMatrix")) {
    seed <- DelayedArray::seed(x)
    if (!identical(DelayedArray::DelayedArray(seed), x)) return(fallback())
    x <- seed
  }
  if (methods::is(x, "dgRMatrix")) x <- methods::as(x, "CsparseMatrix")
  sparse <- methods::is(x, "dgCMatrix")
  if ((!sparse && !(is.matrix(x) && is.numeric(x))) ||
      is.null(rownames(x)) || is.null(colnames(x)) || !ncol(x) ||
      anyNA(if (sparse) x@x else x)) return(fallback())
  threads <- .aucell_resolve_threads(BPPARAM)
  if (is.na(threads)) return(fallback())
  threads <- .aucell_worker_threads(threads)
  cutoff <- as.integer(aucMaxRank)
  prep <- .aucell_prepare_genesets(geneSets, rownames(x), cutoff, FALSE)
  if (is.null(prep)) return(fallback())
  auc <- .aucell_sample(x, prep, cutoff, threads, sparse, BPPARAM)
  if (is.null(auc)) return(fallback())
  result(auc, prep$set_names, colnames(x))
}

result <- function(auc, sets, cells) {
  dimnames(auc) <- list("gene sets" = sets, cells = cells)
  methods::new("aucellResults",
    SummarizedExperiment::SummarizedExperiment(assays = list(AUC = auc)))
}

calc <- function(geneSets, rankings, nCores = 1, mctype = "domc", normAUC = TRUE,
                 aucMaxRank = ceiling(0.05 * nrow(rankings)), verbose = TRUE) {
  fallback <- function() original_calc(geneSets, rankings, nCores, mctype, normAUC,
                                       aucMaxRank, verbose)
  if (replay() || !isTRUE(normAUC) || !valid_count(nCores) ||
      (nCores > 1 && !identical(mctype, "domc")) ||
      !valid_count(aucMaxRank) || aucMaxRank <= 1L ||
      !methods::is(rankings, "aucellResults") ||
      !identical(SummarizedExperiment::assayNames(rankings), "ranking")) return(fallback())
  rk <- AUCell::getRanking(rankings)
  if (!is.matrix(rk) || !is.numeric(rk) || is.null(rownames(rk)) ||
      is.null(colnames(rk)) || !ncol(rk)) return(fallback())
  cutoff <- as.integer(aucMaxRank)
  prep <- .aucell_prepare_genesets(geneSets, rownames(rk), cutoff, verbose)
  if (is.null(prep)) return(fallback())
  threads <- .aucell_worker_threads(min(as.integer(nCores), prep$S))
  auc <- az_aucell_calc_auc(rk, prep$active_genes, prep$gs_ptr, prep$gs_idx,
                            prep$inv_max_auc, cutoff, threads)
  result(auc, prep$set_names, colnames(rk))
}

smoke_load <- function(task_dir, tier) {
  task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
  ds <- Filter(function(d) identical(d$tier, tier), task$datasets)[[1L]]
  x <- readRDS(resolve_dataset_path(task_dir, ds$path))
  n <- ds$params$n_sets
  if (!is.null(n) && n < length(x$geneSets)) x$geneSets <- x$geneSets[seq_len(n)]
  workers <- as.integer(Sys.getenv("ZYME_THREADS", as.character(getOption("mc.cores", 1L))))
  seed <- as.integer(Sys.getenv("ZYME_RANDOM_SEED", "42"))
  backend <- if (.Platform$OS.type == "windows") BiocParallel::SnowParam else BiocParallel::MulticoreParam
  x$param <- if (workers <= 1L) BiocParallel::SerialParam() else backend(workers, RNGseed = seed)
  set.seed(seed)
  x
}

register_patch(
  name = "aucell", upstream = "AUCell",
  targets = list(.AUCell_run = run, .AUCell_calcAUC = calc, .AUCell_buildRankings = build),
  smoke = list(load = smoke_load,
    call = function(inputs) AUCell::AUCell_run(inputs$exprMat, inputs$geneSets, BPPARAM = inputs$param),
    save = function(res, dir, tier = "small", ...)
      saveRDS(list(auc = AUCell::getAUC(res)), file.path(dir, "result.rds"))),
  tested_against = "AUCell 1.28.0, 1.32.0",
  tested_upstream_versions = list(AUCell = c("1.28.0", "1.32.0"))
)
}
