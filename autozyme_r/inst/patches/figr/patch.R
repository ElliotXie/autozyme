# AutoZyme Direct-to-Patch module for `figr` (buenrostrolab/FigR).
# Lifted from autozyme task test_figr.

if (requireNamespace("FigR", quietly = TRUE)) {
  .az_figr_ns <- asNamespace("FigR")
  .az_figr_orig <- .az_figr_ns$runGenePeakcorr
  .az_figr_expected_formals <- c(
    "ATAC.se", "RNAmat", "genome", "geneList", "windowPadSize",
    "normalizeATACmat", "nCores", "keepPosCorOnly",
    "keepMultiMappingPeaks", "n_bg", "p.cut"
  )
  .az_figr_compat <- is.function(.az_figr_orig) &&
    identical(names(formals(.az_figr_orig)), .az_figr_expected_formals)

  if (!.az_figr_compat) {
    message("autozyme declined figr due to incompatible FigR::runGenePeakcorr signature")
  } else {
    .az_figr_use_native <- function() {
      isNamespaceLoaded("autozyme") &&
        !isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE", unset = "")))
    }

    # Fast column-centering for dgCMatrix: matches FigR::centerCounts(m)
    # without double transpose, chunking, cbind, or gc().
    .az_figr_center_dgc <- function(m) {
      cell_means <- Matrix::colMeans(m)
      if (any(!is.finite(cell_means)) || any(cell_means == 0)) {
        return(NULL)
      }
      p <- m@p
      lens <- diff(p)
      res <- m
      res@x <- m@x / rep.int(cell_means, lens)
      res
    }

    # Compute unit-normalized centered average-rank matrix (n_cells x n_feat)
    # from a dense matrix (n_cells x n_feat). Returns list(U, zero_var).
    .az_figr_rank_unit_cols <- function(M) {
      nc <- nrow(M)
      nf <- ncol(M)
      U <- matrix(0.0, nrow = nc, ncol = nf)
      mean_r <- 0.5 * (nc + 1.0)
      zero_var <- logical(nf)
      for (j in seq_len(nf)) {
        r <- rank(M[, j], ties.method = "average") - mean_r
        ss <- sum(r * r)
        if (!is.finite(ss) || ss <= 0) {
          zero_var[j] <- TRUE
        } else {
          U[, j] <- r / sqrt(ss)
        }
      }
      list(U = U, zero_var = zero_var)
    }

    # Sparse-aware unit-normalized rank for a dgCMatrix of selected features
    # stored as (n_cells x n_feat) where every column is a feature (peak).
    # Only sorts the non-zero entries when all non-zeros > 0.
    .az_figr_rank_unit_dgc_cols <- function(M_dgc) {
      nc <- nrow(M_dgc)
      nf <- ncol(M_dgc)
      p <- M_dgc@p
      idx <- M_dgc@i
      x <- M_dgc@x
      mean_r <- 0.5 * (nc + 1.0)
      U <- matrix(0.0, nrow = nc, ncol = nf)
      zero_var <- logical(nf)
      all_pos <- (length(x) == 0L) || (min(x) > 0)
      if (!all_pos) {
        return(.az_figr_rank_unit_cols(as.matrix(M_dgc)))
      }
      for (j in seq_len(nf)) {
        s <- p[j] + 1L
        e <- p[j + 1L]
        k <- e - s + 1L
        if (k <= 0L) {
          zero_var[j] <- TRUE
          next
        }
        z <- nc - k
        if (k == nc) {
          r <- rank(x[s:e], ties.method = "average") - mean_r
          ss <- sum(r * r)
          if (!is.finite(ss) || ss <= 0) {
            zero_var[j] <- TRUE
          } else {
            U[idx[s:e] + 1L, j] <- r / sqrt(ss)
          }
        } else {
          r0 <- 0.5 * (1.0 + z) - mean_r # = -0.5 * k
          r_nz <- (z + rank(x[s:e], ties.method = "average")) - mean_r
          ss <- z * (r0 * r0) + sum(r_nz * r_nz)
          if (!is.finite(ss) || ss <= 0) {
            zero_var[j] <- TRUE
          } else {
            inv_norm <- 1.0 / sqrt(ss)
            col_vec <- rep.int(r0 * inv_norm, nc)
            col_vec[idx[s:e] + 1L] <- r_nz * inv_norm
            U[, j] <- col_vec
          }
        }
      }
      list(U = U, zero_var = zero_var)
    }

    .az_figr_fast_runGenePeakcorr <- function(ATAC.se,
                                              RNAmat,
                                              genome,
                                              geneList = NULL,
                                              windowPadSize = 50000,
                                              normalizeATACmat = TRUE,
                                              nCores = 4,
                                              keepPosCorOnly = TRUE,
                                              keepMultiMappingPeaks = FALSE,
                                              n_bg = 100,
                                              p.cut = NULL) {
      prof_on <- nzchar(Sys.getenv("ZYME_PROFILE"))
      sp_t <- if (prof_on) proc.time()[["elapsed"]] else 0
      sp_mark <- function(label) {
        if (prof_on) {
          now <- proc.time()[["elapsed"]]
          cat(sprintf("[subprofile] %s: %.4fs\n", label, now - sp_t), file = stderr())
          sp_t <<- now
        }
      }

      stopifnot(inherits(ATAC.se, "RangedSummarizedExperiment"))
      stopifnot(inherits(RNAmat, c("Matrix", "matrix")))

      if (!isTRUE(all.equal(ncol(ATAC.se), ncol(RNAmat)))) {
        stop("Input ATAC and RNA objects must have same number of cells")
      }
      if (is.null(rownames(RNAmat))) {
        stop("RNA matrix must have gene names as rownames")
      }
      if (!genome %in% c("hg19", "hg38", "mm10")) {
        stop("You must specify one of hg19, hg38 or mm10 as a genome build for currently supported TSS annotations..\n")
      }

      # Check simple edge cases / unsupported exotic matrix types; delegate cleanly.
      ATACraw <- SummarizedExperiment::assay(ATAC.se)
      is_dgc_atac <- inherits(ATACraw, "dgCMatrix")
      is_dgc_rna <- inherits(RNAmat, "dgCMatrix")
      is_mat_rna <- is.matrix(RNAmat)
      if (!is_dgc_atac || (!is_dgc_rna && !is_mat_rna) ||
          !is.numeric(n_bg) || length(n_bg) != 1L || is.na(n_bg) || n_bg < 2 ||
          ncol(ATACraw) < 2L || nrow(ATACraw) < 2L || nrow(RNAmat) < 2L) {
        return(.az_figr_orig(
          ATAC.se = ATAC.se, RNAmat = RNAmat, genome = genome,
          geneList = geneList, windowPadSize = windowPadSize,
          normalizeATACmat = normalizeATACmat, nCores = nCores,
          keepPosCorOnly = keepPosCorOnly,
          keepMultiMappingPeaks = keepMultiMappingPeaks,
          n_bg = n_bg, p.cut = p.cut
        ))
      }

      use_native <- .az_figr_use_native()
      n_threads <- suppressWarnings(as.integer(nCores))
      if (length(n_threads) != 1L || is.na(n_threads) || n_threads < 1L) n_threads <- 1L

      if ((is_dgc_rna && (anyNA(RNAmat@x) || any(!is.finite(RNAmat@x)))) ||
          (is_mat_rna && (anyNA(RNAmat) || any(!is.finite(RNAmat))))) {
        return(.az_figr_orig(
          ATAC.se = ATAC.se, RNAmat = RNAmat, genome = genome,
          geneList = geneList, windowPadSize = windowPadSize,
          normalizeATACmat = normalizeATACmat, nCores = nCores,
          keepPosCorOnly = keepPosCorOnly,
          keepMultiMappingPeaks = keepMultiMappingPeaks,
          n_bg = n_bg, p.cut = p.cut
        ))
      }

      peakRanges.OG <- GenomicRanges::granges(ATAC.se)
      n_peaks_og <- nrow(ATAC.se)
      orig_peak_idx <- seq_len(n_peaks_og)
      row_nnz <- integer(0)

      if (use_native) {
        ast <- az_figr_exec(4L, list(
          p = ATACraw@p,
          i = ATACraw@i,
          x = as.double(ATACraw@x),
          n_peaks = n_peaks_og,
          n_cells = ncol(ATACraw),
          n_threads = n_threads
        ))
        if (isTRUE(ast$has_bad_x) || (isTRUE(normalizeATACmat) && isTRUE(ast$has_zero_col_mean))) {
          return(.az_figr_orig(
            ATAC.se = ATAC.se, RNAmat = RNAmat, genome = genome,
            geneList = geneList, windowPadSize = windowPadSize,
            normalizeATACmat = normalizeATACmat, nCores = nCores,
            keepPosCorOnly = keepPosCorOnly,
            keepMultiMappingPeaks = keepMultiMappingPeaks,
            n_bg = n_bg, p.cut = p.cut
          ))
        }
        cell_means <- if (isTRUE(normalizeATACmat)) ast$col_means else numeric(0)
        atac_rsums <- ast$row_sums
        row_nnz <- ast$row_nnz
        ATACmat <- ATACraw
        sp_mark("validate_stats")
        if (isTRUE(ast$any_zero_row)) {
          peaksToKeep <- atac_rsums != 0
          ATAC.se <- ATAC.se[peaksToKeep, ]
          ATACmat <- ATACmat[peaksToKeep, , drop = FALSE]
          orig_peak_idx <- orig_peak_idx[peaksToKeep]
          atac_rsums <- atac_rsums[peaksToKeep]
          row_nnz <- row_nnz[peaksToKeep]
        }
      } else {
        if (anyNA(ATACraw@x) || any(!is.finite(ATACraw@x))) {
          return(.az_figr_orig(
            ATAC.se = ATAC.se, RNAmat = RNAmat, genome = genome,
            geneList = geneList, windowPadSize = windowPadSize,
            normalizeATACmat = normalizeATACmat, nCores = nCores,
            keepPosCorOnly = keepPosCorOnly,
            keepMultiMappingPeaks = keepMultiMappingPeaks,
            n_bg = n_bg, p.cut = p.cut
          ))
        }
        sp_mark("validate")
        cell_means <- numeric(0)
        if (isTRUE(normalizeATACmat)) {
          cell_means <- Matrix::colMeans(ATACraw)
          if (any(!is.finite(cell_means)) || any(cell_means == 0)) {
            return(.az_figr_orig(
              ATAC.se = ATAC.se, RNAmat = RNAmat, genome = genome,
              geneList = geneList, windowPadSize = windowPadSize,
              normalizeATACmat = normalizeATACmat, nCores = nCores,
              keepPosCorOnly = keepPosCorOnly,
              keepMultiMappingPeaks = keepMultiMappingPeaks,
              n_bg = n_bg, p.cut = p.cut
            ))
          }
          ATACmat <- ATACraw
          ATACmat@x <- ATACraw@x / rep.int(cell_means, diff(ATACraw@p))
        } else {
          ATACmat <- ATACraw
        }
        sp_mark("center_counts")
        atac_rsums <- Matrix::rowSums(ATACraw)
        if (any(atac_rsums == 0)) {
          peaksToKeep <- atac_rsums != 0
          ATAC.se <- ATAC.se[peaksToKeep, ]
          ATACmat <- ATACmat[peaksToKeep, , drop = FALSE]
          orig_peak_idx <- orig_peak_idx[peaksToKeep]
          atac_rsums <- atac_rsums[peaksToKeep]
        }
      }
      peakRanges <- GenomicRanges::granges(ATAC.se)

      rna_rsums <- Matrix::rowSums(RNAmat)
      rna_keep_mask <- rna_rsums != 0
      rna_keep_rows <- if (all(rna_keep_mask)) seq_len(nrow(RNAmat)) else which(rna_keep_mask)
      rna_names_kept <- rownames(RNAmat)[rna_keep_rows]

      TSSg <- switch(
        genome,
        hg19 = FigR::hg19TSSRanges,
        hg38 = FigR::hg38TSSRanges,
        mm10 = FigR::mm10TSSRanges
      )
      tss_all_names <- as.character(TSSg@elementMetadata@listData[["gene_name"]])

      if (!is.null(geneList)) {
        if (length(geneList) == 1L) {
          stop("Please specify more than 1 valid gene symbol")
        }
        if (any(!geneList %in% tss_all_names)) {
          cat("One or more of the gene names supplied is not present in the TSS annotation specified: \n")
          cat(geneList[!geneList %in% tss_all_names], sep = ", ")
          cat("\n")
          stop()
        }
        tss_sub_idx <- match(geneList, tss_all_names)
        tss_sub_names <- geneList
      } else {
        tss_sub_idx <- seq_along(tss_all_names)
        tss_sub_names <- tss_all_names
      }

      genesToKeep <- intersect(tss_sub_names, rna_names_kept)
      tss_keep_idx <- tss_sub_idx[match(genesToKeep, tss_sub_names)]
      rna_mat_idx <- rna_keep_rows[match(genesToKeep, rna_names_kept)]
      sp_mark("filter_setup")

      ov_done <- FALSE
      if (use_native &&
          identical(as.character(class(peakRanges)), "GRanges") &&
          identical(as.character(class(TSSg)), "GRanges") &&
          is.numeric(windowPadSize) && length(windowPadSize) == 1L &&
          is.finite(windowPadSize) && windowPadSize >= 1 &&
          !any(peakRanges@seqinfo@is_circular %in% TRUE) &&
          !any(TSSg@seqinfo@is_circular %in% TRUE)) {
        ov_res <- az_figr_exec(5L, list(
          tss_seq_vals = as.integer(TSSg@seqnames@values),
          tss_seq_lens = TSSg@seqnames@lengths,
          tss_seq_levels = levels(TSSg@seqnames@values),
          tss_starts = TSSg@ranges@start,
          tss_widths = TSSg@ranges@width,
          tss_str_vals = as.integer(TSSg@strand@values),
          tss_str_lens = TSSg@strand@lengths,
          tss_idx = as.integer(tss_keep_idx),
          window_pad = as.double(windowPadSize),
          pk_seq_vals = as.integer(peakRanges@seqnames@values),
          pk_seq_lens = peakRanges@seqnames@lengths,
          pk_seq_levels = levels(peakRanges@seqnames@values),
          pk_starts = peakRanges@ranges@start,
          pk_widths = peakRanges@ranges@width,
          pk_str_vals = as.integer(peakRanges@strand@values),
          pk_str_lens = peakRanges@strand@lengths
        ))
        if (isTRUE(ov_res$ok)) {
          ov_genes <- ov_res$query_hits
          ov_peaks <- ov_res$subject_hits
          numPairs <- length(ov_genes)
          ov_done <- TRUE
        }
      }
      if (!ov_done) {
        TSSg_sub <- TSSg[tss_keep_idx]
        TSSflank <- GenomicRanges::flank(TSSg_sub, width = windowPadSize, both = TRUE)
        peakSummits <- GenomicRanges::resize(peakRanges, width = 1L, fix = "center")
        genePeakOv <- GenomicRanges::findOverlaps(query = TSSflank, subject = peakSummits)
        numPairs <- length(genePeakOv)
        ov_genes <- S4Vectors::queryHits(genePeakOv)
        ov_peaks <- S4Vectors::subjectHits(genePeakOv)
      }
      if (numPairs == 0L) {
        return(.az_figr_orig(
          ATAC.se = ATAC.se, RNAmat = RNAmat, genome = genome,
          geneList = geneList, windowPadSize = windowPadSize,
          normalizeATACmat = normalizeATACmat, nCores = nCores,
          keepPosCorOnly = keepPosCorOnly,
          keepMultiMappingPeaks = keepMultiMappingPeaks,
          n_bg = n_bg, p.cut = p.cut
        ))
      }
      ov_rna_genes <- rna_mat_idx[ov_genes]
      sp_mark("overlaps")

      # Sparse products round differently from cor(). Use the distance only
      # to select work, never as an equality rule in FigR's filters.
      tol <- 32 * .Machine$double.eps * ncol(ATACmat)
      refine_obs <- function(r) {
        at <- if (isTRUE(keepPosCorOnly)) which(abs(r) <= tol) else integer()
        if (!isTRUE(keepMultiMappingPeaks)) {
          ord <- order(ov_peaks, r, method = "radix", na.last = NA)
          close <- which(diff(ov_peaks[ord]) == 0L & diff(r[ord]) <= tol)
          at <- unique(c(at, ord[close], ord[close + 1L]))
        }
        if (!length(at)) return(r)
        r[at] <- exact_pairs(ov_peaks[at], ov_rna_genes[at])
        r
      }
      exact_pairs <- function(peaks, genes) {
        # Slice sparse rows together before densifying individual pairs.
        a <- ATACmat[peaks, , drop = FALSE]
        g <- RNAmat[genes, , drop = FALSE]
        if (use_native && isTRUE(normalizeATACmat))
          a@x <- a@x / rep.int(cell_means, diff(a@p))
        a <- Matrix::t(a)
        g <- Matrix::t(g)
        vapply(seq_along(peaks), function(i)
          stats::cor(as.numeric(a[, i]), as.numeric(g[, i]), method = "spearman"),
          numeric(1))
      }

      # GC bias + chromVAR background peaks (preserve exact set.seed(123) points)
      set.seed(123)
      gc_bias <- SummarizedExperiment::rowData(ATAC.se)$bias
      if (is.null(gc_bias)) {
        gc_done <- FALSE
        if (use_native && identical(as.character(class(peakRanges)), "GRanges")) {
          genome_pkg <- switch(
            genome,
            hg19 = "BSgenome.Hsapiens.UCSC.hg19",
            mm10 = "BSgenome.Mmusculus.UCSC.mm10",
            hg38 = "BSgenome.Hsapiens.UCSC.hg38"
          )
          tb_path <- system.file("extdata", "single_sequences.2bit", package = genome_pkg)
          if (nzchar(tb_path) && file.exists(tb_path)) {
            gc_res <- az_figr_exec(2L, list(
              path = tb_path,
              seq_vals = as.integer(peakRanges@seqnames@values),
              seq_lens = peakRanges@seqnames@lengths,
              seq_levels = levels(peakRanges@seqnames@values),
              starts = peakRanges@ranges@start,
              widths = peakRanges@ranges@width,
              n_threads = n_threads
            ))
            if (isTRUE(gc_res$ok)) {
              gc_bias <- gc_res$bias
              gc_done <- TRUE
            }
          }
        }
        if (!gc_done) {
          myGenome <- switch(
            genome,
            hg19 = BSgenome.Hsapiens.UCSC.hg19::BSgenome.Hsapiens.UCSC.hg19,
            mm10 = BSgenome.Mmusculus.UCSC.mm10::BSgenome.Mmusculus.UCSC.mm10,
            hg38 = BSgenome.Hsapiens.UCSC.hg38::BSgenome.Hsapiens.UCSC.hg38
          )
          ATAC.se <- chromVAR::addGCBias(ATAC.se, genome = myGenome)
          gc_bias <- SummarizedExperiment::rowData(ATAC.se)$bias
        }
      }
      sp_mark("add_gc_bias")

      # Try fused native path: filter-first obs Spearman + exact chromVAR Walker-alias BG
      used_fused <- FALSE
      # FigR correlates the first assay. chromVAR validates and samples
      # from the named counts assay, which may be different or absent.
      if (use_native && identical(SummarizedExperiment::assayNames(ATAC.se)[1L], "counts") &&
          !is.null(gc_bias) && length(gc_bias) == nrow(ATACmat) &&
          !anyNA(gc_bias) && all(is.finite(gc_bias)) &&
          all(atac_rsums > 0)) {
        norm_mat <- cbind(log10(atac_rsums), as.double(gc_bias))
        chol_cov <- tryCatch(chol(stats::cov(norm_mat)), error = function(e) NULL)
        if (!is.null(chol_cov)) {
          tnm <- t(forwardsolve(t(chol_cov), t(norm_mat)))
          bs <- 50L
          bins1 <- seq(min(tnm[, 1L]), max(tnm[, 1L]), length.out = bs)
          bins2 <- seq(min(tnm[, 2L]), max(tnm[, 2L]), length.out = bs)
          sp_mark("bg_prep")

          set.seed(123)
          rna_args <- if (is_dgc_rna) {
            list(
              rna_is_dgc = TRUE,
              rna_p = RNAmat@p,
              rna_i = RNAmat@i,
              rna_x = as.double(RNAmat@x),
              rna_nrow = nrow(RNAmat)
            )
          } else {
            rmat <- RNAmat
            if (!is.double(rmat)) storage.mode(rmat) <- "double"
            list(
              rna_is_dgc = FALSE,
              rna_dense = rmat,
              rna_nrow = nrow(rmat)
            )
          }
          cpp_res <- az_figr_exec(3L, c(
            list(
              atac_p = ATACmat@p,
              atac_i = ATACmat@i,
              atac_x = as.double(ATACmat@x),
              row_nnz = row_nnz,
              n_peaks = nrow(ATACmat),
              n_cells = ncol(ATACmat),
              normalize = isTRUE(normalizeATACmat),
              cell_means = as.double(cell_means),
              ov_genes = as.integer(ov_rna_genes),
              ov_peaks = as.integer(ov_peaks),
              refine_obs = refine_obs,
              trans_norm_mat = tnm,
              bins1 = as.double(bins1),
              bins2 = as.double(bins2),
              w = 0.1,
              n_bg = as.integer(n_bg),
              keep_pos_only = isTRUE(keepPosCorOnly),
              keep_multi_mapping = isTRUE(keepMultiMappingPeaks),
              n_threads = n_threads,
              profile = prof_on
            ),
            rna_args
          ))
          sp_mark("cpp_fused_cor_bg")
          if (isTRUE(cpp_res$has_na_bg)) {
            stop("One or more of the chunk processes failed unexpectedly (returned NULL) .. Please check to see you have enough cores/memory allocated")
          }
          keep_idx <- cpp_res$keep_idx
          if (length(keep_idx) == 0L) {
            return(data.frame(
              Peak = numeric(0),
              PeakRanges = character(0),
              Gene = character(0),
              rObs = numeric(0),
              pvalZ = numeric(0),
              stringsAsFactors = FALSE
            ))
          }
          keep_peaks <- ov_peaks[keep_idx]
          keep_rObs <- cpp_res$rObs
          pvalZ <- cpp_res$pvalZ
          used_fused <- TRUE
        }
      }

      if (!used_fused) {
        if (is.null(SummarizedExperiment::rowData(ATAC.se)$bias) && !is.null(gc_bias)) {
          SummarizedExperiment::rowData(ATAC.se)$bias <- gc_bias
        }
        set.seed(123)
        bg <- chromVAR::getBackgroundPeaks(ATAC.se, niterations = n_bg)
        sp_mark("get_bg_peaks")

        if (use_native) {
          if (!is.integer(bg)) storage.mode(bg) <- "integer"
          rna_args <- if (is_dgc_rna) {
            list(
              rna_is_dgc = TRUE,
              rna_p = RNAmat@p,
              rna_i = RNAmat@i,
              rna_x = as.double(RNAmat@x),
              rna_nrow = nrow(RNAmat)
            )
          } else {
            rmat <- RNAmat
            if (!is.double(rmat)) storage.mode(rmat) <- "double"
            list(
              rna_is_dgc = FALSE,
              rna_dense = rmat,
              rna_nrow = nrow(rmat)
            )
          }
          cpp_res <- az_figr_exec(1L, c(
            list(
              atac_p = ATACmat@p,
              atac_i = ATACmat@i,
              atac_x = as.double(ATACmat@x),
              row_nnz = row_nnz,
              n_peaks = nrow(ATACmat),
              n_cells = ncol(ATACmat),
              normalize = isTRUE(normalizeATACmat),
              cell_means = as.double(cell_means),
              ov_genes = as.integer(ov_rna_genes),
              ov_peaks = as.integer(ov_peaks),
              refine_obs = refine_obs,
              bg = bg,
              keep_pos_only = isTRUE(keepPosCorOnly),
              keep_multi_mapping = isTRUE(keepMultiMappingPeaks),
              n_threads = n_threads,
              profile = prof_on
            ),
            rna_args
          ))
          sp_mark("cpp_cor_ztest")
          if (isTRUE(cpp_res$has_na_bg)) {
            stop("One or more of the chunk processes failed unexpectedly (returned NULL) .. Please check to see you have enough cores/memory allocated")
          }
          keep_idx <- cpp_res$keep_idx
          if (length(keep_idx) == 0L) {
            return(data.frame(
              Peak = numeric(0),
              PeakRanges = character(0),
              Gene = character(0),
              rObs = numeric(0),
              pvalZ = numeric(0),
              stringsAsFactors = FALSE
            ))
          }
          keep_peaks <- ov_peaks[keep_idx]
          keep_rObs <- cpp_res$rObs
          pvalZ <- cpp_res$pvalZ
        } else {
          # Portable pure-R exact sparse-Spearman correlation engine
          u_genes <- unique(ov_rna_genes)
          g_map <- match(ov_rna_genes, u_genes)
          R_sub <- as.matrix(Matrix::t(RNAmat[u_genes, , drop = FALSE]))
          g_rank <- .az_figr_rank_unit_cols(R_sub)
          U_gene <- g_rank$U
          rm(R_sub)

          u_obs_peaks <- unique(ov_peaks)
          p_map <- match(ov_peaks, u_obs_peaks)
          A_obs_t <- Matrix::t(ATACmat[u_obs_peaks, , drop = FALSE])
          p_rank <- .az_figr_rank_unit_dgc_cols(A_obs_t)
          U_obs <- p_rank$U
          rm(A_obs_t)

          rObs <- colSums(U_obs[, p_map, drop = FALSE] * U_gene[, g_map, drop = FALSE])
          if (any(p_rank$zero_var[p_map]) || any(g_rank$zero_var[g_map])) {
            rObs[p_rank$zero_var[p_map] | g_rank$zero_var[g_map]] <- NA_real_
          }
          rm(U_obs)
          rObs <- refine_obs(rObs)
          sp_mark("obs_cor")

          keep_idx <- seq_len(numPairs)
          if (isTRUE(keepPosCorOnly)) {
            keep_idx <- keep_idx[!is.na(rObs[keep_idx]) & rObs[keep_idx] > 0]
          }
          if (!isTRUE(keepMultiMappingPeaks) && length(keep_idx) > 0L) {
            pk_k <- ov_peaks[keep_idx]
            ro_k <- rObs[keep_idx]
            max_by_pk <- tapply(ro_k, pk_k, max)
            pk_max <- unname(max_by_pk[as.character(pk_k)])
            sel <- !is.na(pk_max) & (ro_k == pk_max)
            keep_idx <- keep_idx[sel]
          }
          sp_mark("filter_obs")

          n_keep <- length(keep_idx)
          if (n_keep == 0L) {
            return(data.frame(
              Peak = numeric(0),
              PeakRanges = character(0),
              Gene = character(0),
              rObs = numeric(0),
              pvalZ = numeric(0),
              stringsAsFactors = FALSE
            ))
          }

          keep_genes <- g_map[keep_idx]
          keep_peaks <- ov_peaks[keep_idx]
          keep_rObs <- rObs[keep_idx]

          n_iter <- ncol(bg)
          bg_sub <- bg[keep_peaks, , drop = FALSE]
          bg_vec <- as.integer(bg_sub)
          u_bg_peaks <- sort.int(unique(bg_vec))
          n_ubg <- length(u_bg_peaks)

          bg_pos <- match(bg_vec, u_bg_peaks)
          n_q <- length(bg_vec)
          q_gene <- rep.int(keep_genes, n_iter)
          rBg_vec <- numeric(n_q)

          chunk_sz <- 2048L
          n_chunks <- (n_ubg + chunk_sz - 1L) %/% chunk_sz
          chunk_id <- ((bg_pos - 1L) %/% chunk_sz) + 1L
          q_by_chunk <- split(seq_len(n_q), chunk_id)

          ATAC_t <- Matrix::t(ATACmat)
          for (ci in seq_len(n_chunks)) {
            qs <- q_by_chunk[[as.character(ci)]]
            if (is.null(qs) || length(qs) == 0L) next
            lo <- (ci - 1L) * chunk_sz + 1L
            hi <- min(ci * chunk_sz, n_ubg)
            c_peaks <- u_bg_peaks[lo:hi]
            c_rank <- .az_figr_rank_unit_dgc_cols(ATAC_t[, c_peaks, drop = FALSE])
            U_c <- c_rank$U
            local_p <- bg_pos[qs] - lo + 1L
            local_g <- q_gene[qs]
            g_split <- split(seq_along(qs), local_g)
            for (gn in names(g_split)) {
              gi <- as.integer(gn)
              sub_idx <- g_split[[gn]]
              lp <- local_p[sub_idx]
              vals <- as.numeric(crossprod(U_c[, lp, drop = FALSE], U_gene[, gi]))
              if (g_rank$zero_var[gi] || any(c_rank$zero_var[lp])) {
                vals[g_rank$zero_var[gi] | c_rank$zero_var[lp]] <- NA_real_
              }
              rBg_vec[qs[sub_idx]] <- vals
            }
          }
          rm(ATAC_t)
          sp_mark("bg_cor")

          rBg_mat <- matrix(rBg_vec, nrow = n_keep, ncol = n_iter)
          if (anyNA(rBg_mat)) {
            stop("One or more of the chunk processes failed unexpectedly (returned NULL) .. Please check to see you have enough cores/memory allocated")
          }

          rBgMean <- rowMeans(rBg_mat)
          rBgSD <- matrixStats::rowSds(rBg_mat)
          pvalZ <- 1.0 - stats::pnorm(q = keep_rObs, mean = rBgMean, sd = rBgSD)
          pvalZ[rBgSD <= tol & abs(keep_rObs - rBgMean) <= tol] <- -1
        }
      }

      # At a degenerate background, a rounding error can change p from 0 to 1.
      # Replay only the flagged pairs with their original draws, without resampling.
      retry <- which(pvalZ == -1)
      if (length(retry)) {
        draws <- if (used_fused) cpp_res$retry_bg else bg[keep_peaks[retry], , drop = FALSE]
        genes <- ov_rna_genes[keep_idx[retry]]
        keep_rObs[retry] <- exact_pairs(keep_peaks[retry], genes)
        rb <- matrix(exact_pairs(as.vector(draws), rep(genes, ncol(draws))), nrow = length(retry))
        pvalZ[retry] <- 1 - stats::pnorm(keep_rObs[retry], rowMeans(rb), matrixStats::rowSds(rb))
      }
      out_peaks <- as.numeric(orig_peak_idx[keep_peaks])
      out_genes <- genesToKeep[ov_genes[keep_idx]]

      if (!is.null(p.cut)) {
        sig <- pvalZ <= p.cut
        out_peaks <- out_peaks[sig]
        out_genes <- out_genes[sig]
        keep_rObs <- keep_rObs[sig]
        pvalZ <- pvalZ[sig]
      }

      og_sub <- peakRanges.OG[out_peaks]
      peak_ranges_str <- paste0(
        as.character(GenomicRanges::seqnames(og_sub)), ":",
        BiocGenerics::start(og_sub), "-",
        BiocGenerics::end(og_sub)
      )
      sp_mark("assemble")

      data.frame(
        Peak = out_peaks,
        PeakRanges = peak_ranges_str,
        Gene = out_genes,
        rObs = keep_rObs,
        pvalZ = pvalZ,
        stringsAsFactors = FALSE
      )
    }

    register_patch(
      name = "figr",
      upstream = "FigR",
      targets = list(runGenePeakcorr = .az_figr_fast_runGenePeakcorr),
      smoke = list(
        load = function(task_dir, tier = "small", threads = Sys.getenv("AUTOZYME_THREADS", Sys.getenv("ZYME_THREADS", "4"))) {
          suppressPackageStartupMessages(library(FigR))
          path <- file.path(task_dir, "data", paste0(tier, ".rds"))
          ctx <- readRDS(Sys.getenv("ZYME_DATA_PATH", path))
          ctx$threads <- as.integer(threads)
          stopifnot(ctx$threads > 0L, identical(colnames(ctx$atac), colnames(ctx$rna)))
          ctx
        },
        call = function(ctx) FigR::runGenePeakcorr(ATAC.se = ctx$atac, RNAmat = ctx$rna, genome = "hg38", nCores = ctx$threads),
        save = function(res, out_dir, ...) {
          dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
          saveRDS(res, file.path(out_dir, "result.rds"), compress = FALSE)
        }
      ),
      tested_against = "FigR 0.1.0"
    )
  }
}
