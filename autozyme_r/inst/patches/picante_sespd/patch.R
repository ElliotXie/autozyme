# Patch for picante::ses.pd (and picante::pd) — Faith's Phylogenetic Diversity
# and its Standardized Effect Size.
#
# The attested 341.9×–1,615.8× speedup (one thread, five empirical tiers,
# ratio of median times) covers rooted trees with the default
# `ses.pd(samp, tree, null.model = "taxa.labels", include.root = TRUE)`.
# Unrooted trees require `include.root = FALSE`, which delegates to unmodified
# `picante` (~1×, no speedup). The other six models (`richness`, `frequency`,
# `sample.pool`, `phylogeny.pool`, `independentswap`, `trialswap`) keep upstream
# `randomizeMatrix()` and accelerate PD evaluation per replicate. Expect lower
# speedups for these models, which the attested table excludes.
#
# Neumaier compensated summation and a rank tolerance of
# `16 * DBL_EPSILON * max(1, |obs|)` preserve mathematical ties. For a
# single species on an ultrametric tree, equal compensated path lengths give
# the exact mid-rank and a `NaN` z-score (zero null SD). Upstream compares
# uncompensated sums for exact equality, so rounding can split ties and
# change the rank, z-score and p-value. A single community returns a one-row
# data frame. Upstream's `t(replicate(...))` can instead error with row names
# or produce `runs` spurious rows without them. Non-numeric, fractional,
# non-finite or non-scalar `runs` and trees exceeding the 32-bit path offset
# limit delegate to upstream.
#
# Lifted from autozyme task `test_picante_sespd`.
#
# Two coordinated namespace-function overrides in `picante` backed by compiled
# C++ / OpenMP kernels (`src/picante_sespd.cpp`):
#
#   1. `picante::pd` -> `fast_pd`:
#        Replaces the per-community `ape::drop.tip` + `node.age` loop for
#        `include.root = TRUE` with cached CSR root-to-tip edge paths
#        (`az_picante_build_tree_paths_cpp`) and Neumaier-compensated edge-length
#        summation (`az_picante_pd_only_cpp`). Validates `tree` before inspecting
#        `samp` to preserve exact upstream R lazy argument-evaluation order
#        (critical for `phylogeny.pool` calling `pd(randomizeMatrix(samp), tipShuffle(tree))`).
#
#   2. `picante::ses.pd` -> `fast_ses_pd`:
#        For `null.model = "taxa.labels"` and `include.root = TRUE`, draws all
#        `runs x n_tips` permutations serially via R's `R_unif_index()` (exact
#        R >= 3.6 `sample()` rejection parity and identical post-call `.Random.seed`),
#        evaluates all replicate PDs in parallel across OpenMP threads with
#        bounded <= 8 MB per-thread community-blocked scratch, and performs fused
#        two-pass mean/sd and `16 * DBL_EPSILON` tie-tolerant ranking in C++
#        (`az_picante_pd_taxa_labels_cpp`).
#        For non-default `include.root = TRUE` null models (`richness`, `frequency`,
#        `sample.pool`, `phylogeny.pool`, `independentswap`, `trialswap`), runs
#        the upstream replicate loop through `fast_pd` + `az_picante_summarize_ses_cpp`.
#        `include.root = FALSE`, `zyme = FALSE`, `autozyme::is_disabled()`,
#        `AUTOZYME_DISABLE_NATIVE=1` / `AUTOZYME_PORTABLE_KERNEL=0`, NA branch
#        lengths, `runs < 1`, and unmatched-only / NA-only error rows delegate
#        directly to unmodified upstream `picante` via `autozyme::with_disabled()`.
#
# Threading: `autozyme::auto_threads()` (honors ZYME_THREADS / AUTOZYME_THREADS /
# OMP_NUM_THREADS and `getOption("autozyme.threads")`). Upstream `picante::ses.pd`
# exposes no built-in parallelism knob (Outcome B): 1-thread speedups are purely
# algorithmic, while multi-thread speedups add an OpenMP layer over replicates.
#
# Patch kind: namespace functions + compiled Rcpp/OpenMP kernel. Stochastic.

if (requireNamespace("picante", quietly = TRUE)) {

  .orig_pd     <- utils::getFromNamespace("pd",     "picante")
  .orig_ses_pd <- utils::getFromNamespace("ses.pd", "picante")

  .az_picante_cache <- new.env(parent = emptyenv())

  .az_picante_native_disabled <- function() {
    isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE", unset = ""))) ||
      identical(tolower(trimws(Sys.getenv("AUTOZYME_PORTABLE_KERNEL", unset = ""))), "0")
  }

  .az_picante_ensure_paths <- function(tree) {
    n_tips <- length(tree$tip.label)
    if (is.null(.az_picante_cache$path_idx) ||
        !identical(.az_picante_cache$n_tips,      n_tips) ||
        !identical(.az_picante_cache$edge,        tree$edge) ||
        !identical(.az_picante_cache$edge_length, tree$edge.length)) {
      s <- az_picante_build_tree_paths_cpp(tree$edge, n_tips)
      if (!length(s)) return(FALSE)  # Oversized paths leave the previous cache intact.
      .az_picante_cache$n_tips       <- n_tips
      .az_picante_cache$path_idx     <- s$path_idx
      .az_picante_cache$path_offsets <- s$path_offsets
      .az_picante_cache$edge         <- tree$edge
      .az_picante_cache$edge_length  <- tree$edge.length
    }
    TRUE
  }

  # Matrix/data.frame preparation helper — ALWAYS called AFTER `tree` is forced
  # to preserve exact upstream R lazy argument-evaluation order.
  # Supports NA abundance cells (when every NA row has >= 1 matched tip) and
  # duplicate species column names (OR-collapsed matching upstream `%in%`),
  # while returning NULL to delegate unmatched-only / NA-only error rows.
  .az_picante_prep_samp <- function(samp, tip_labels) {
    if (is.null(dim(samp)) || is.null(colnames(samp))) return(NULL)
    samp_mat <- if (is.matrix(samp)) samp else as.matrix(samp)
    species  <- colnames(samp_mat)
    n_comm   <- nrow(samp_mat)
    gt0      <- samp_mat > 0
    has_na   <- anyNA(gt0)
    SR       <- rowSums(gt0)  # NA on rows containing NA, matching pd()$SR & vegan::specnumber()

    if (has_na) {
      na_rows   <- rowSums(is.na(gt0)) > 0L
      gt0_clean <- gt0
      gt0_clean[is.na(gt0_clean)] <- FALSE
    } else {
      na_rows   <- NULL
      gt0_clean <- gt0
    }

    pos_total <- rowSums(gt0_clean)
    if (anyDuplicated(species) > 0L) {
      uniq_sp <- unique(species)
      col_grp <- match(species, uniq_sp)
      presence_pa <- matrix(0L, nrow = n_comm, ncol = length(uniq_sp))
      for (j in seq_along(col_grp)) {
        idx <- which(gt0_clean[, j])
        if (length(idx) > 0L) presence_pa[idx, col_grp[j]] <- 1L
      }
      tip_to_species_orig <- match(tip_labels, uniq_sp)
    } else {
      presence_pa <- gt0_clean * 1L
      storage.mode(presence_pa) <- "integer"
      tip_to_species_orig <- match(tip_labels, species)
    }
    storage.mode(tip_to_species_orig) <- "integer"

    valid_s <- unique(tip_to_species_orig[!is.na(tip_to_species_orig)])
    matched_sr <- if (length(valid_s) > 0L) {
      rowSums(presence_pa[, valid_s, drop = FALSE])
    } else {
      integer(n_comm)
    }
    non_empty_row <- if (has_na) (pos_total > 0L | na_rows) else (pos_total > 0L)
    if (any(non_empty_row & matched_sr == 0L)) {
      return(NULL)
    }

    list(
      presence_pa         = presence_pa,
      tip_to_species_orig = tip_to_species_orig,
      SR                  = SR,
      empty_mask          = as.logical(pos_total == 0L),
      has_na              = has_na
    )
  }

  fast_pd <- function(samp, tree, include.root = TRUE, zyme = TRUE) {
    if (!isTRUE(zyme) || autozyme::is_disabled() || .az_picante_native_disabled()) {
      return(.orig_pd(samp, tree, include.root = include.root))
    }
    # Force `tree` BEFORE touching `samp` to match upstream picante::pd's
    # exact lazy argument-evaluation order.
    if (is.null(tree$edge.length)) {
      stop("Tree has no branch lengths, cannot compute pd")
    }
    if (!isTRUE(include.root)) {
      return(.orig_pd(samp, tree, include.root = include.root))
    }
    if (!ape::is.rooted(tree)) {
      stop("Rooted tree required to calculate PD with include.root=TRUE argument")
    }
    if (anyNA(tree$edge.length)) {
      return(.orig_pd(samp, tree, include.root = include.root))
    }

    prep <- .az_picante_prep_samp(samp, tree$tip.label)
    if (is.null(prep) || !.az_picante_ensure_paths(tree)) {
      return(.orig_pd(samp, tree, include.root = include.root))
    }

    PDs <- az_picante_pd_only_cpp(
      prep$presence_pa,
      prep$tip_to_species_orig,
      .az_picante_cache$path_idx,
      .az_picante_cache$path_offsets,
      as.double(tree$edge.length),
      prep$empty_mask
    )

    PDout <- data.frame(PD = PDs, SR = as.numeric(prep$SR))
    rownames(PDout) <- rownames(samp)
    PDout
  }

  fast_ses_pd <- function(samp, tree,
                          null.model   = c("taxa.labels", "richness", "frequency",
                                           "sample.pool", "phylogeny.pool",
                                           "independentswap", "trialswap"),
                          runs         = 999,
                          iterations   = 1000,
                          include.root = TRUE,
                          zyme         = TRUE) {
    if (!isTRUE(zyme) || autozyme::is_disabled() ||
        .az_picante_native_disabled() || !isTRUE(include.root)) {
      return(autozyme::with_disabled(
        .orig_ses_pd(samp, tree, null.model = null.model,
                     runs = runs, iterations = iterations,
                     include.root = include.root)
      ))
    }
    if (is.null(tree$edge.length)) {
      stop("Tree has no branch lengths, cannot compute pd")
    }
    if (!ape::is.rooted(tree)) {
      stop("Rooted tree required to calculate PD with include.root=TRUE argument")
    }
    null.model <- match.arg(null.model)

    if (anyNA(tree$edge.length) || !is.numeric(runs) || length(runs) != 1L ||
        !is.finite(runs) || runs != floor(runs) || runs < 1L ||
        runs > .Machine$integer.max || !.az_picante_ensure_paths(tree)) {
      return(autozyme::with_disabled(
        .orig_ses_pd(samp, tree, null.model = null.model,
                     runs = runs, iterations = iterations,
                     include.root = include.root)
      ))
    }

    if (null.model != "taxa.labels") {
      pd.obs <- as.vector(picante::pd(samp, tree, include.root = TRUE)$PD)
      pd.rand <- switch(
        null.model,
        richness        = t(replicate(runs, as.vector(picante::pd(picante::randomizeMatrix(samp, null.model = "richness"), tree, include.root = TRUE)$PD))),
        frequency       = t(replicate(runs, as.vector(picante::pd(picante::randomizeMatrix(samp, null.model = "frequency"), tree, include.root = TRUE)$PD))),
        sample.pool     = t(replicate(runs, as.vector(picante::pd(picante::randomizeMatrix(samp, null.model = "richness"), tree, include.root = TRUE)$PD))),
        phylogeny.pool  = t(replicate(runs, as.vector(picante::pd(picante::randomizeMatrix(samp, null.model = "richness"), picante::tipShuffle(tree), include.root = TRUE)$PD))),
        independentswap = t(replicate(runs, as.vector(picante::pd(picante::randomizeMatrix(samp, null.model = "independentswap", iterations), tree, include.root = TRUE)$PD))),
        trialswap       = t(replicate(runs, as.vector(picante::pd(picante::randomizeMatrix(samp, null.model = "trialswap", iterations), tree, include.root = TRUE)$PD)))
      )
      if (nrow(samp) == 1L) {
        pd.rand <- matrix(as.numeric(pd.rand), nrow = runs, ncol = 1L)
      } else if (runs == 1L) {
        pd.rand <- matrix(as.numeric(pd.rand), nrow = 1L, ncol = nrow(samp))
      }
      stats <- az_picante_summarize_ses_cpp(as.double(pd.obs), pd.rand)
      return(data.frame(
        ntaxa        = vegan::specnumber(samp),
        pd.obs       = pd.obs,
        pd.rand.mean = stats$pd_rand_mean,
        pd.rand.sd   = stats$pd_rand_sd,
        pd.obs.rank  = stats$pd_obs_rank,
        pd.obs.z     = stats$pd_obs_z,
        pd.obs.p     = stats$pd_obs_p,
        runs         = runs,
        row.names    = row.names(samp)
      ))
    }

    prep <- .az_picante_prep_samp(samp, tree$tip.label)
    if (is.null(prep)) {
      return(autozyme::with_disabled(
        .orig_ses_pd(samp, tree, null.model = null.model,
                     runs = runs, iterations = iterations,
                     include.root = include.root)
      ))
    }

    n_threads <- as.integer(autozyme::auto_threads())
    cpp_out <- az_picante_pd_taxa_labels_cpp(
      prep$presence_pa,
      prep$tip_to_species_orig,
      .az_picante_cache$path_idx,
      .az_picante_cache$path_offsets,
      as.double(tree$edge.length),
      prep$empty_mask,
      as.integer(runs),
      n_threads
    )

    ntaxa_vec <- if (prep$has_na) vegan::specnumber(samp) else as.integer(prep$SR)
    data.frame(
      ntaxa        = ntaxa_vec,
      pd.obs       = cpp_out$pd_obs,
      pd.rand.mean = cpp_out$pd_rand_mean,
      pd.rand.sd   = cpp_out$pd_rand_sd,
      pd.obs.rank  = cpp_out$pd_obs_rank,
      pd.obs.z     = cpp_out$pd_obs_z,
      pd.obs.p     = cpp_out$pd_obs_p,
      runs         = runs,
      row.names    = row.names(samp)
    )
  }

  # ============================================================
  # Smoke recipe (load / call / save) — mirrors reference.R / evaluate.R
  # ============================================================
  .picante_sespd_smoke_load <- function(task_dir, tier) {
    suppressPackageStartupMessages({
      library(picante)
      library(ape)
    })
    task <- yaml::read_yaml(file.path(task_dir, "task.yaml"))
    ds <- Filter(function(d) identical(d$tier, tier), task$datasets)
    if (length(ds) == 0L) {
      stop("no dataset for tier '", tier, "' in task.yaml")
    }
    data_path <- resolve_dataset_path(task_dir, ds[[1L]]$path)
    inp <- readRDS(data_path)
    seed <- suppressWarnings(as.integer(Sys.getenv("ZYME_RANDOM_SEED", "42")))
    if (is.na(seed)) seed <- 42L
    list(samp = inp$samp, tree = inp$tree, seed = seed)
  }

  .picante_sespd_smoke_call <- function(inputs) {
    set.seed(inputs$seed)
    ses.pd(
      inputs$samp, inputs$tree,
      null.model   = "taxa.labels",
      runs         = 999,
      iterations   = 1000,
      include.root = TRUE
    )
  }

  .picante_sespd_smoke_save <- function(result, dir, tier = "small", ...) {
    saveRDS(result, file.path(dir, "result.rds"))
  }

  register_patch(
    name     = "picante_sespd",
    upstream = "picante",
    targets  = list(
      pd     = fast_pd,
      ses.pd = fast_ses_pd
    ),
    smoke = list(
      load = .picante_sespd_smoke_load,
      call = .picante_sespd_smoke_call,
      save = .picante_sespd_smoke_save
    ),
    tested_against = "picante 1.8.4",
    tested_upstream_versions = list(picante = c("1.8.2", "1.8.4"))
  )
}
