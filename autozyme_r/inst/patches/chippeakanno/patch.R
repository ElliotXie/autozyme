# AutoZyme Direct-to-Patch module for `chippeakanno` (jianhong/ChIPpeakAnno).
# Lifted from autozyme task test_chippeakanno.
if (requireNamespace("ChIPpeakAnno", quietly = TRUE)) {
  .az_cpa_ns <- asNamespace("ChIPpeakAnno")
  .az_cpa_orig <- .az_cpa_ns$findOverlapsOfPeaks
  .az_cpa_expected_formals <- c("...", "maxgap", "minoverlap", "ignore.strand", "connectedPeaks")
  .az_cpa_compat <- is.function(.az_cpa_orig) &&
    identical(names(formals(.az_cpa_orig)), .az_cpa_expected_formals) &&
    is.function(.az_cpa_ns$trimPeakList) &&
    is.function(.az_cpa_ns$findOverlaps1) &&
    is.function(.az_cpa_ns$getRelationship)

  if (!.az_cpa_compat) {
    message("autozyme declined chippeakanno due to incompatible ChIPpeakAnno::findOverlapsOfPeaks signature")
  } else {
    .az_cpa_use_native <- function() {
      isNamespaceLoaded("autozyme") &&
        !isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE", unset = "")))
    }

    .az_cpa_fast_findOverlapsOfPeaks <- function(..., maxgap = -1L, minoverlap = 0L,
                                                 ignore.strand = TRUE,
                                                 connectedPeaks = c("keepAll", "min", "merge")) {
      NAME_conn_string <- "___conn___"
      NAME_short_string <- "__"
      NAME_long_string <- "///"
      prof_on <- nzchar(Sys.getenv("ZYME_PROFILE"))
      sp_t <- if (prof_on) proc.time()[["elapsed"]] else 0
      sp_gc <- if (prof_on) gc.time()[[3L]] else 0
      sp_mark <- function(label) {
        if (prof_on) {
          now <- proc.time()[["elapsed"]]
          gnow <- gc.time()[[3L]]
          cat(sprintf("[subprofile] %s: %.4fs (gc=%.4fs)\n", label, now - sp_t, gnow - sp_gc), file = stderr())
          sp_t <<- now
          sp_gc <<- gnow
        }
      }

      PeaksList <- list(...)
      n <- length(PeaksList)
      if (n == 1L) {
        PeaksList <- PeaksList[[1L]]
        n <- length(PeaksList)
        names <- names(PeaksList)
        if (is.null(names)) names <- paste("peaks", seq_len(n), sep = "")
      } else {
        dots <- substitute(list(...))[-1L]
        names <- make.names(unlist(sapply(dots, deparse)))
        names(PeaksList) <- names
      }
      if (any(grepl(NAME_short_string, names))) {
        stop(paste("The name of peaks could not contain", NAME_short_string))
      }
      if (n < 2L) {
        stop("Missing required argument Peaks!")
      }
      if (n > 5L) {
        stop("The length of input peaks list should no more than 5")
      }
      connectedPeaks <- match.arg(connectedPeaks)
      if (any(duplicated(names))) {
        stop("Same input Peaks detected!")
      }

      # Validate core scalar arguments so invalid inputs match upstream errors.
      if (!is.logical(ignore.strand) || length(ignore.strand) != 1L || is.na(ignore.strand) ||
          !is.numeric(maxgap) || length(maxgap) != 1L || !is.finite(maxgap) ||
          abs(maxgap) > .Machine$integer.max ||
          !is.numeric(minoverlap) || length(minoverlap) != 1L || !is.finite(minoverlap) ||
          abs(minoverlap) > .Machine$integer.max ||
          any(Encoding(names) != "unknown")) {
        names(PeaksList) <- names
        return(.az_cpa_orig(PeaksList, maxgap = maxgap, minoverlap = minoverlap,
                            ignore.strand = ignore.strand, connectedPeaks = connectedPeaks))
      }

      # Both native pair builders assume plain GRanges with plain atomic vectors
      # and native/ASCII names. Delegate before trimming so upstream retains S4
      # subclasses, annotations, attributed columns, encodings, and circular seqinfo.
      for (i in seq_len(n)) {
        g <- PeaksList[[i]]
        if (!inherits(g, "GRanges")) next
        md <- g@elementMetadata
        gn <- g@ranges@NAMES
        if (!identical(as.character(class(g)), "GRanges") ||
            (!is.null(gn) && any(Encoding(gn) != "unknown")) ||
            any(g@seqinfo@is_circular %in% TRUE) ||
            length(g@metadata) || length(md@metadata) || !is.null(md@elementMetadata) ||
            anyDuplicated(names(md@listData)) ||
            any(c("shortestDistance", "overlapFeature") %in% names(md@listData)) ||
            !all(vapply(md@listData, function(x)
              is.null(attributes(x)) && typeof(x) %in% c("integer", "double", "logical", "character"),
              logical(1L)))) {
          names(PeaksList) <- names
          return(.az_cpa_orig(PeaksList, maxgap = maxgap, minoverlap = minoverlap,
                              ignore.strand = ignore.strand, connectedPeaks = connectedPeaks))
        }
      }

      use_native <- .az_cpa_use_native()
      n_threads <- if (use_native) as.integer(auto_threads()) else 1L

      if (use_native) {
        if (!is.list(PeaksList)) PeaksList <- as.list(PeaksList)
        for (i in seq_len(n)) {
          if (!inherits(PeaksList[[i]], "GRanges")) {
            stop("No valid Peaks passed in. It needs to be GRanges object")
          }
        }
        seq_vals_list <- vector("list", n)
        seq_lens_list <- vector("list", n)
        starts_list   <- vector("list", n)
        widths_list   <- vector("list", n)
        str_vals_list <- vector("list", n)
        str_lens_list <- vector("list", n)
        raw_names_list <- vector("list", n)
        for (i in seq_len(n)) {
          g <- PeaksList[[i]]
          seq_vals_list[[i]] <- g@seqnames@values
          seq_lens_list[[i]] <- g@seqnames@lengths
          starts_list[[i]]   <- g@ranges@start
          widths_list[[i]]   <- g@ranges@width
          str_vals_list[[i]] <- g@strand@values
          str_lens_list[[i]] <- g@strand@lengths
          if (!is.null(g@ranges@NAMES)) raw_names_list[[i]] <- g@ranges@NAMES
        }
        dup_args <- list(
          seq_vals_list = seq_vals_list,
          seq_lens_list = seq_lens_list,
          starts_list = starts_list,
          widths_list = widths_list,
          names_list = raw_names_list,
          ignore_strand = isTRUE(ignore.strand),
          n_threads = n_threads
        )
        if (!isTRUE(ignore.strand)) {
          dup_args$str_vals_list <- str_vals_list
          dup_args$str_lens_list <- str_lens_list
        }
        chk <- az_chippeakanno_exec(2L, dup_args)
        if (isTRUE(chk$has_dup)) {
          stop("Inputs contains duplicated ranges. \n             please recheck your inputs.")
        }
        nm_status <- chk$name_status
        for (i in seq_len(n)) {
          st_i <- nm_status[i]
          if (st_i == 1L || (st_i == 2L && anyDuplicated(raw_names_list[[i]]) != 0L)) {
            message("duplicated or NA names found. \n                Rename all the names by numbers.")
            n_p <- length(starts_list[[i]])
            new_nm <- formatC(seq_len(n_p), width = nchar(n_p), flag = "0")
            PeaksList[[i]]@ranges@NAMES <- new_nm
            raw_names_list[[i]] <- new_nm
          }
        }
      } else {
        PeaksList <- lapply(PeaksList, .az_cpa_ns$trimPeakList, by = "region",
                            ignore.strand = ignore.strand, keepMetadata = TRUE)
      }
      names(PeaksList) <- names
      sp_mark("1_trimPeakList")

      lens <- lengths(PeaksList)
      if (sum(lens) == 0L || any(lens == 0L)) {
        return(.az_cpa_orig(PeaksList, maxgap = maxgap, minoverlap = minoverlap,
                            ignore.strand = ignore.strand, connectedPeaks = connectedPeaks))
      }

      ncontrasts <- n
      noutcomes <- as.integer(2L^ncontrasts)
      outcomes <- matrix(0, noutcomes, ncontrasts)
      colnames(outcomes) <- names
      for (j in seq_len(ncontrasts)) {
        outcomes[, j] <- rep(0:1, times = 2L^(j - 1L), each = 2L^(ncontrasts - j))
      }

      listname <- character(noutcomes - 1L)
      pair_a_idx <- integer(0L)
      pair_b_idx <- integer(0L)
      pair_names_vec <- character(0L)
      for (r in 2L:noutcomes) {
        bits <- which(outcomes[r, ] != 0)
        nm_r <- paste(names[bits], collapse = NAME_long_string)
        listname[r - 1L] <- nm_r
        if (length(bits) == 2L) {
          pair_a_idx <- c(pair_a_idx, bits[1L])
          pair_b_idx <- c(pair_b_idx, bits[2L])
          pair_names_vec <- c(pair_names_vec, nm_r)
        }
      }

      # Compute shared mcols column names without mutating GRanges.
      mc_list0 <- PeaksList[[1L]]@elementMetadata@listData
      sharedColnames <- names(mc_list0)
      if (length(sharedColnames) > 0L) {
        cls0 <- lapply(mc_list0, class)
        for (i in 2L:n) {
          mci <- PeaksList[[i]]@elementMetadata@listData
          sharedColnames <- intersect(sharedColnames, names(mci))
          if (length(sharedColnames) == 0L) break
          keep_c <- vapply(sharedColnames, function(cn) identical(cls0[[cn]], class(mci[[cn]])), logical(1L))
          sharedColnames <- sharedColnames[keep_c]
        }
      }

      # With wildcard strands, let findOverlaps supply the pair order.
      can_full <- use_native &&
        (isTRUE(ignore.strand) || !any(vapply(str_vals_list, function(s) "*" %in% s, logical(1L)))) &&
        is.numeric(maxgap) && length(maxgap) == 1L && is.finite(maxgap) && maxgap >= -1 &&
        is.numeric(minoverlap) && length(minoverlap) == 1L && is.finite(minoverlap) &&
        (minoverlap == 0 || minoverlap >= 1) &&
        !(maxgap >= 0 && minoverlap >= 1) &&
        (maxgap == floor(maxgap)) && (minoverlap == floor(minoverlap))

      full_res <- NULL
      if (can_full) {
        all_seqlevels <- unique(unlist(lapply(PeaksList, function(g) levels(g@seqnames@values)),
                                       use.names = FALSE))
        seq_map_list <- lapply(PeaksList, function(g) match(levels(g@seqnames@values), all_seqlevels))
        same_seqlevels <- all(vapply(seq_map_list, function(m) {
          identical(m, seq_len(length(all_seqlevels)))
        }, logical(1L)))
        mcols_per_set <- lapply(PeaksList, function(g) g@elementMetadata@listData)
        mcols_lists <- if (same_seqlevels && length(sharedColnames) > 0L) {
          lapply(sharedColnames, function(cn) {
            lapply(mcols_per_set, `[[`, cn)
          })
        } else {
          list()
        }
        conn_mode <- if (connectedPeaks == "keepAll") 0L else if (connectedPeaks == "min") 1L else 2L

        full_res <- az_chippeakanno_exec(10L, list(
          seq_vals_list = seq_vals_list,
          seq_lens_list = seq_lens_list,
          seq_map_list = seq_map_list,
          starts_list = starts_list,
          widths_list = widths_list,
          str_vals_list = str_vals_list,
          str_lens_list = str_lens_list,
          raw_names_list = raw_names_list,
          set_names = names,
          mcols_lists = mcols_lists,
          mcols_per_set = mcols_per_set,
          pair_a = pair_a_idx,
          pair_b = pair_b_idx,
          n_chr = length(all_seqlevels),
          maxgap = as.integer(maxgap),
          minoverlap = as.integer(minoverlap),
          ignore_strand = isTRUE(ignore.strand),
          connected_mode = conn_mode,
          same_seqlevels = same_seqlevels,
          n_threads = n_threads
        ))
        sp_mark("2_cpp_full_pipeline")
      }

      if (!is.null(full_res)) {
        counts <- full_res$counts
        if (connectedPeaks == "keepAll") {
          all.count <- full_res$all_count
          colnames(all.count) <- paste("count", names, sep = ".")
          venn_cnt <- structure(cbind(outcomes, Counts = counts, all.count), class = "VennCounts")
        } else {
          venn_cnt <- structure(cbind(outcomes, Counts = counts), class = "VennCounts")
        }

        same_seqinfo <- all(vapply(PeaksList[-1L], function(g) {
          identical(g@seqinfo, PeaksList[[1L]]@seqinfo)
        }, logical(1L)))
        if (same_seqinfo) {
          tpl_gr <- PeaksList[[1L]][0L]
          S4Vectors::mcols(tpl_gr) <- NULL
          names(tpl_gr) <- NULL
        } else {
          empty_list <- lapply(PeaksList, function(g) {
            e <- g[0L]
            S4Vectors::mcols(e) <- NULL
            names(e) <- NULL
            e
          })
          tpl_gr <- unlist(GenomicRanges::GRangesList(empty_list), use.names = FALSE)
          names(tpl_gr) <- NULL
        }
        tpl_ir <- tpl_gr@ranges
        tpl_ir@NAMES <- NULL
        tpl_seq <- tpl_gr@seqnames
        tpl_str <- tpl_gr@strand
        tpl_df <- tpl_gr@elementMetadata
        tpl_cl <- IRanges::CharacterList(character(0))
        tpl_part <- tpl_cl@partitioning
        unified_lvls <- levels(tpl_seq@values)
        strand_lvls <- c("+", "-", "*")

        # Assemble peaklist
        n_grp <- length(full_res$codes)
        peaklist <- vector("list", n_grp)
        names(peaklist) <- listname[full_res$codes]
        for (gi in seq_len(n_grp)) {
          gd <- full_res$groups[[gi]]
          ir <- tpl_ir
          ir@start <- gd$starts
          ir@width <- gd$widths
          part <- tpl_part
          part@end <- gd$part_end
          part@NAMES <- gd$part_names
          cl <- tpl_cl
          cl@unlistData <- gd$peak_names
          cl@partitioning <- part
          df <- tpl_df
          df@nrows <- length(gd$starts)
          df@listData <- list(peakNames = cl)
          r_seq <- tpl_seq
          r_seq@values <- structure(gd$seq_vals, levels = unified_lvls, class = "factor")
          r_seq@lengths <- gd$seq_lens
          r_str <- tpl_str
          r_str@values <- structure(gd$str_vals, levels = strand_lvls, class = "factor")
          r_str@lengths <- gd$str_lens
          gr <- tpl_gr
          gr@seqnames <- r_seq
          gr@ranges <- ir
          gr@strand <- r_str
          gr@elementMetadata <- df
          peaklist[[gi]] <- gr
        }

        # Assemble overlappingPeaks
        n_pairs <- length(pair_names_vec)
        overlappingPeaks <- vector("list", n_pairs)
        names(overlappingPeaks) <- pair_names_vec
        for (pi in seq_len(n_pairs)) {
          pt <- full_res$pairs[[pi]]
          ia <- pair_a_idx[pi]
          ib <- pair_b_idx[pi]
          g1 <- PeaksList[[ia]]
          g2 <- PeaksList[[ib]]
          if (is.null(pt)) {
            q <- g1[integer(0)]
            s <- g2[integer(0)]
            cl <- .az_cpa_ns$getRelationship(q, s)[, c("insideFeature", "shortestDistance")]
            colnames(cl)[grepl("insideFeature", colnames(cl))] <- "overlapFeature"
            correlation <- cbind(peaks1 = names(q), as.data.frame(unname(q)),
                                 peaks2 = names(s), as.data.frame(unname(s)),
                                 cl)
            rownames(correlation) <- make.names(paste(names(q), names(s), sep = "_"))
            overlappingPeaks[[pi]] <- correlation
          } else {
            seq1 <- structure(pt$seq1, levels = levels(g1@seqnames@values), class = "factor")
            str1 <- structure(pt$strand1, levels = strand_lvls, class = "factor")
            seq2 <- structure(pt$seq2, levels = levels(g2@seqnames@values), class = "factor")
            str2 <- structure(pt$strand2, levels = strand_lvls, class = "factor")
            mc1_names <- names(mcols_per_set[[ia]])
            mc2_names <- names(mcols_per_set[[ib]])
            mc1_cols <- pt$mc1
            if (length(mc1_names) > 0L) {
              if (!is.null(pt$keep_q)) {
                kq <- pt$keep_q
                for (ci in seq_along(mc1_names)) {
                  if (is.null(mc1_cols[[ci]])) {
                    mc1_cols[[ci]] <- as.data.frame(S4Vectors::mcols(g1)[kq, ci, drop = FALSE])[[1L]]
                  }
                }
              }
              names(mc1_cols) <- make.names(mc1_names, unique = TRUE)
            }
            mc2_cols <- pt$mc2
            if (length(mc2_names) > 0L) {
              if (!is.null(pt$keep_s)) {
                ks <- pt$keep_s
                for (ci in seq_along(mc2_names)) {
                  if (is.null(mc2_cols[[ci]])) {
                    mc2_cols[[ci]] <- as.data.frame(S4Vectors::mcols(g2)[ks, ci, drop = FALSE])[[1L]]
                  }
                }
              }
              names(mc2_cols) <- make.names(mc2_names, unique = TRUE)
            }
            cols <- c(
              list(peaks1 = pt$peaks1, seqnames = seq1, start = pt$start1,
                   end = pt$end1, width = pt$width1, strand = str1),
              mc1_cols,
              list(peaks2 = pt$peaks2, seqnames = seq2, start = pt$start2,
                   end = pt$end2, width = pt$width2, strand = str2),
              mc2_cols,
              list(overlapFeature = pt$overlapFeature,
                   shortestDistance = pt$shortestDistance)
            )
            rn <- pt$row_names
            if (!isTRUE(pt$clean_names)) {
              rn <- make.names(rn)
              if (anyDuplicated(rn) != 0L) {
                stop("duplicate 'row.names' are not allowed")
              }
            }
            overlappingPeaks[[pi]] <- structure(cols, row.names = rn, class = "data.frame")
          }
        }

        # Rename all.peaks directly via @ranges@NAMES
        for (i in seq_len(n)) {
          PeaksList[[i]]@ranges@NAMES <- full_res$prefixed_names[[i]]
        }

        # Assemble uniquePeaks, mergedPeaks, peaksInMergedPeaks
        um_done <- FALSE
        if (!is.null(full_res$um)) {
          um <- full_res$um
          build_gathered_gr <- function(gd, raw_idx) {
            ir <- tpl_ir
            ir@start <- gd$starts
            ir@width <- gd$widths
            ir@NAMES <- gd$names
            df <- tpl_df
            df@nrows <- length(gd$starts)
            if (length(sharedColnames) > 0L) {
              mc_out <- gd$mcols
              if (!is.null(raw_idx)) {
                for (ci in seq_along(sharedColnames)) {
                  if (is.null(mc_out[[ci]])) {
                    mc_out[[ci]] <- do.call(c, mcols_lists[[ci]])[raw_idx]
                  }
                }
              }
              names(mc_out) <- sharedColnames
              df@listData <- mc_out
            }
            r_seq <- tpl_seq
            r_seq@values <- structure(gd$seq_vals, levels = unified_lvls, class = "factor")
            r_seq@lengths <- gd$seq_lens
            r_str <- tpl_str
            r_str@values <- structure(gd$str_vals, levels = strand_lvls, class = "factor")
            r_str@lengths <- gd$str_lens
            gr <- tpl_gr
            gr@seqnames <- r_seq
            gr@ranges <- ir
            gr@strand <- r_str
            gr@elementMetadata <- df
            gr
          }

          uniquePeaks <- build_gathered_gr(um$unique, um$uniq_idx)
          peaksInMergedPeaks <- build_gathered_gr(um$in_merged, um$merged_rev_idx)

          mg <- um$merged
          ir_m <- tpl_ir
          ir_m@start <- mg$starts
          ir_m@width <- mg$widths
          part_m <- tpl_part
          part_m@end <- mg$part_end
          part_m@NAMES <- mg$part_names
          cl_m <- tpl_cl
          cl_m@unlistData <- mg$peak_names
          cl_m@partitioning <- part_m
          df_m <- tpl_df
          df_m@nrows <- length(mg$starts)
          df_m@listData <- list(peakNames = cl_m)
          r_seq_m <- tpl_seq
          r_seq_m@values <- structure(mg$seq_vals, levels = unified_lvls, class = "factor")
          r_seq_m@lengths <- mg$seq_lens
          r_str_m <- tpl_str
          r_str_m@values <- structure(mg$str_vals, levels = strand_lvls, class = "factor")
          r_str_m@lengths <- mg$str_lens
          mergedPeaks <- tpl_gr
          mergedPeaks@seqnames <- r_seq_m
          mergedPeaks@ranges <- ir_m
          mergedPeaks@strand <- r_str_m
          mergedPeaks@elementMetadata <- df_m
          um_done <- TRUE
        }
        sp_mark("3_assemble_R_objects")
      } else {
        # Fallback path: fractional minoverlap, 0-width intervals, or AUTOZYME_DISABLE_NATIVE=1.
        PeaksNoMeta <- vector("list", n)
        for (i in seq_len(n)) {
          g <- PeaksList[[i]]
          S4Vectors::mcols(g) <- NULL
          names(g) <- paste(names[i], names(g), sep = if (use_native) NAME_short_string else NAME_conn_string)
          PeaksNoMeta[[i]] <- g
        }
        Peaks <- unlist(GenomicRanges::GRangesList(PeaksNoMeta))
        rm(PeaksNoMeta)
        if (ignore.strand) {
          old_strand <- GenomicRanges::strand(Peaks)
          GenomicRanges::strand(Peaks) <- "*"
        } else {
          old_strand <- NULL
        }

        peak_src <- rep.int(seq_len(n), lens)
        if (use_native) {
          ol <- .az_cpa_ns$findOverlaps1(Peaks, maxgap = maxgap, minoverlap = minoverlap,
                                         select = "all", drop.self = TRUE, drop.redundant = TRUE)
          conn_mode <- if (connectedPeaks == "keepAll") 0L else if (connectedPeaks == "min") 1L else 2L
          cc <- az_chippeakanno_exec(1L, list(
            n_peaks = length(Peaks), n_sets = n, peak_src = peak_src,
            qh = S4Vectors::queryHits(ol), sh = S4Vectors::subjectHits(ol),
            connected_mode = conn_mode
          ))
          all_idx <- cc$all_idx
          peak_code <- cc$peak_code
          counts <- cc$counts
          if (connectedPeaks == "keepAll") {
            all.count <- cc$all_count
            colnames(all.count) <- paste("count", names, sep = ".")
            venn_cnt <- structure(cbind(outcomes, Counts = counts, all.count), class = "VennCounts")
          } else {
            venn_cnt <- structure(cbind(outcomes, Counts = counts), class = "VennCounts")
          }
        } else {
          peak_names <- names(Peaks)
          if (length(Peaks) < 10000L) {
            ol <- .az_cpa_ns$findOverlaps1(Peaks, maxgap = maxgap, minoverlap = minoverlap,
                                           select = "all", drop.self = TRUE, drop.redundant = TRUE)
            qh <- S4Vectors::queryHits(ol)
            sh <- S4Vectors::subjectHits(ol)
            keep <- peak_src[qh] != peak_src[sh]
            olm <- cbind(peak_names[qh[keep]], peak_names[sh[keep]])
            edgeL <- c(split(olm[, 2L], olm[, 1L]), split(olm[, 1L], olm[, 2L]))
            nodes <- unique(as.character(olm))
            gR <- methods::new("graphNEL", nodes = nodes, edgeL = edgeL)
            Merged <- RBGL::connectedComp(graph::ugraph(gR))
          } else {
            sn <- GenomicRanges::seqnames(Peaks)
            Peaks.list <- S4Vectors::split(Peaks, sn)
            src.list <- split(peak_src, as.factor(sn))
            Merged <- mapply(function(.peaks.list, .src) {
              .ol <- .az_cpa_ns$findOverlaps1(.peaks.list, maxgap = maxgap, minoverlap = minoverlap,
                                              select = "all", drop.self = TRUE, drop.redundant = TRUE)
              qh <- S4Vectors::queryHits(.ol)
              sh <- S4Vectors::subjectHits(.ol)
              keep <- .src[qh] != .src[sh]
              pnames <- names(.peaks.list)
              olm <- cbind(pnames[qh[keep]], pnames[sh[keep]])
              edgeL <- c(split(olm[, 2L], olm[, 1L]), split(olm[, 1L], olm[, 2L]))
              nodes <- unique(as.character(olm))
              gR <- methods::new("graphNEL", nodes = nodes, edgeL = edgeL)
              RBGL::connectedComp(graph::ugraph(gR))
            }, Peaks.list, src.list, SIMPLIFY = FALSE)
            Merged <- unlist(Merged, recursive = FALSE)
            nodes <- unique(as.character(unlist(Merged)))
            rm(Peaks.list, src.list)
          }
          Left <- as.list(peak_names[!peak_names %in% nodes])
          all <- c(Merged, Left)
          n_comp <- length(all)
          comp_len <- lengths(all)
          all_idx <- match(unlist(all, use.names = FALSE), peak_names)
          all_src <- peak_src[all_idx]
          all_cid <- rep.int(seq_len(n_comp), comp_len)
          cnt_mat <- tabulate((all_src - 1L) * n_comp + all_cid, nbins = n_comp * n)
          dim(cnt_mat) <- c(n_comp, n)
          code <- integer(n_comp)
          for (j in seq_len(n)) code <- code * 2L + as.integer(cnt_mat[, j] > 0L)
          if (connectedPeaks == "merge") {
            counts <- as.numeric(tabulate(code + 1L, nbins = noutcomes))
          } else {
            min_pos <- rep.int(2147483647L, n_comp)
            for (j in seq_len(n)) {
              v <- cnt_mat[, j]
              pos <- v > 0L & v < min_pos
              min_pos[pos] <- v[pos]
            }
            min_pos[min_pos == 2147483647L] <- 0L
            counts <- numeric(noutcomes)
            for (r in 2L:noutcomes) {
              idx <- which(code == (r - 1L))
              if (length(idx)) counts[r] <- sum(min_pos[idx])
            }
          }
          if (connectedPeaks == "keepAll") {
            all.count <- matrix(0, nrow = noutcomes, ncol = n)
            colnames(all.count) <- paste("count", names, sep = ".")
            for (r in 2L:noutcomes) {
              idx <- which(code == (r - 1L))
              if (length(idx)) all.count[r, ] <- colSums(cnt_mat[idx, , drop = FALSE])
            }
            venn_cnt <- structure(cbind(outcomes, Counts = counts, all.count), class = "VennCounts")
          } else {
            venn_cnt <- structure(cbind(outcomes, Counts = counts), class = "VennCounts")
          }
          peak_code <- rep.int(code, comp_len)
        }

        if (!is.null(old_strand)) GenomicRanges::strand(Peaks) <- old_strand
        all.peaks <- Peaks[all_idx]
        if (!use_native) {
          names(all.peaks) <- gsub(NAME_conn_string, NAME_short_string, names(all.peaks), fixed = TRUE)
        }
        all.peaks.split <- S4Vectors::split(all.peaks, peak_code)
        names(all.peaks.split) <- listname[as.integer(names(all.peaks.split))]

        peaklist <- lapply(all.peaks.split, IRanges::reduce,
                           min.gapwidth = maxgap + 1L, with.revmap = TRUE,
                           ignore.strand = ignore.strand)
        peaklist <- mapply(function(peaks, info) {
          revmap <- peaks$revmap
          m <- length(revmap)
          part <- IRanges::PartitioningByEnd(revmap@partitioning@end, names = as.character(seq_len(m)))
          peaks$peakNames <- IRanges::relist(names(info)[revmap@unlistData], part)
          if (ignore.strand) {
            st_rle <- info@strand
            st_vals <- st_rle@values
            if (length(st_vals) == 1L) {
              if (!identical(as.integer(st_vals), 3L)) peaks@strand <- S4Vectors::Rle(st_vals, m)
            } else if (use_native) {
              cs <- az_chippeakanno_exec(3L, list(
                strand_vals = st_rle@values, strand_lens = st_rle@lengths,
                rev_idx = revmap@unlistData, part_end = revmap@partitioning@end,
                n_info = length(info)
              ))
              st_fac <- structure(cs$values, levels = c("+", "-", "*"), class = "factor")
              peaks@strand <- S4Vectors::Rle(st_fac, cs$lengths)
            } else {
              rev_u <- revmap@unlistData
              gp <- rep.int(seq_len(m), IRanges::width(revmap@partitioning))
              strand_v <- split(as.character(st_rle)[rev_u], gp)
              strand_v <- lapply(strand_v, unique)
              strand_v[lengths(strand_v) >= 2L] <- "*"
              GenomicRanges::strand(peaks) <- unlist(strand_v, use.names = FALSE)
            }
          }
          peaks$revmap <- NULL
          peaks
        }, peaklist, all.peaks.split, SIMPLIFY = FALSE)

        overlappingPeaks <- sapply(pair_names_vec, function(.ele) {
          peakListName <- strsplit(.ele, NAME_long_string, fixed = TRUE)[[1L]]
          ps <- PeaksList[peakListName]
          g1 <- ps[[1L]]
          g2 <- ps[[2L]]
          ol <- IRanges::findOverlaps(query = g1, subject = g2,
                                      maxgap = maxgap, minoverlap = minoverlap,
                                      ignore.strand = ignore.strand)
          qh <- S4Vectors::queryHits(ol)
          sh <- S4Vectors::subjectHits(ol)
          if (use_native && length(qh) > 0L) {
            pt <- az_chippeakanno_exec(4L, list(
              q_seq_vals = g1@seqnames@values, q_seq_lens = g1@seqnames@lengths,
              q_starts = g1@ranges@start, q_widths = g1@ranges@width,
              q_str_vals = g1@strand@values, q_str_lens = g1@strand@lengths, q_names = names(g1),
              s_seq_vals = g2@seqnames@values, s_seq_lens = g2@seqnames@lengths,
              s_starts = g2@ranges@start, s_widths = g2@ranges@width,
              s_str_vals = g2@strand@values, s_str_lens = g2@strand@lengths, s_names = names(g2),
              qh = qh, sh = sh, maxgap = as.numeric(maxgap)
            ))
            seq1 <- structure(pt$seq1, levels = levels(g1@seqnames@values), class = "factor")
            str1 <- structure(pt$strand1, levels = c("+", "-", "*"), class = "factor")
            seq2 <- structure(pt$seq2, levels = levels(g2@seqnames@values), class = "factor")
            str2 <- structure(pt$strand2, levels = c("+", "-", "*"), class = "factor")
            kq <- pt$keep_q; ks <- pt$keep_s
            mc1 <- g1@elementMetadata@listData; mc2 <- g2@elementMetadata@listData
            mc1_cols <- if (length(mc1) == 0L) list()
              else if (all(vapply(mc1, function(col) is.atomic(col) || is.factor(col), logical(1L)))) lapply(mc1, `[`, kq)
              else as.list(as.data.frame(S4Vectors::mcols(g1)[kq, , drop = FALSE]))
            mc2_cols <- if (length(mc2) == 0L) list()
              else if (all(vapply(mc2, function(col) is.atomic(col) || is.factor(col), logical(1L)))) lapply(mc2, `[`, ks)
              else as.list(as.data.frame(S4Vectors::mcols(g2)[ks, , drop = FALSE]))
            if (length(mc1_cols)) names(mc1_cols) <- make.names(names(mc1_cols), unique = TRUE)
            if (length(mc2_cols)) names(mc2_cols) <- make.names(names(mc2_cols), unique = TRUE)
            cols <- c(
              list(peaks1 = pt$peaks1, seqnames = seq1, start = pt$start1, end = pt$end1, width = pt$width1, strand = str1),
              mc1_cols,
              list(peaks2 = pt$peaks2, seqnames = seq2, start = pt$start2, end = pt$end2, width = pt$width2, strand = str2),
              mc2_cols,
              list(overlapFeature = pt$overlapFeature, shortestDistance = pt$shortestDistance)
            )
            rn <- pt$row_names
            if (!isTRUE(pt$clean_names)) {
              rn <- make.names(rn)
              if (anyDuplicated(rn) != 0L) stop("duplicate 'row.names' are not allowed")
            }
            structure(cols, row.names = rn, class = "data.frame")
          } else {
            q <- g1[qh]; s <- g2[sh]
            cl <- .az_cpa_ns$getRelationship(q, s)[, c("insideFeature", "shortestDistance")]
            colnames(cl)[grepl("insideFeature", colnames(cl))] <- "overlapFeature"
            correlation <- cbind(peaks1 = names(q), as.data.frame(unname(q)),
                                 peaks2 = names(s), as.data.frame(unname(s)), cl)
            rownames(correlation) <- make.names(paste(names(q), names(s), sep = "_"))
            correlation[correlation[, "shortestDistance"] < maxgap |
                          correlation[, "overlapFeature"] %in%
                          c("includeFeature", "inside", "overlapEnd", "overlapStart", "overlap"), ]
          }
        }, simplify = FALSE)

        for (i in seq_len(n)) {
          names(PeaksList[[i]]) <- paste(names[i], names(PeaksList[[i]]), sep = NAME_short_string)
        }
        um_done <- FALSE
      }

      if (!um_done) {
        uniquePeaks <- peaklist[names(peaklist) %in%
                                  listname[!grepl(NAME_long_string, listname, fixed = TRUE)]]
        uniquePeaks <- mapply(function(a, b) {
          b <- b[unlist(a$peakNames)]
          if (length(sharedColnames) > 0L) {
            S4Vectors::mcols(b) <- S4Vectors::mcols(b)[, sharedColnames, drop = FALSE]
          } else {
            S4Vectors::mcols(b) <- NULL
          }
          b
        }, uniquePeaks, PeaksList[names(uniquePeaks)])
        if (!methods::is(uniquePeaks, "GRangesList")) uniquePeaks <- GenomicRanges::GRangesList(uniquePeaks)
        uniquePeaks <- unlist(uniquePeaks, use.names = FALSE)

        mergedPeaks <- peaklist[names(peaklist) %in%
                                  listname[grepl(NAME_long_string, listname, fixed = TRUE)]]
        if (!methods::is(mergedPeaks, "GRangesList")) mergedPeaks <- GenomicRanges::GRangesList(mergedPeaks)
        mergedPeaks <- unlist(mergedPeaks, use.names = FALSE)

        peaksInMergedPeaks <- lapply(PeaksList, function(.ele) {
          if (length(sharedColnames) > 0L) {
            S4Vectors::mcols(.ele) <- S4Vectors::mcols(.ele)[, sharedColnames, drop = FALSE]
          } else {
            S4Vectors::mcols(.ele) <- NULL
          }
          .ele
        })
        peaksInMergedPeaks <- unlist(GenomicRanges::GRangesList(peaksInMergedPeaks), use.names = FALSE)
        peaksInMergedPeaks <- peaksInMergedPeaks[unlist(mergedPeaks$peakNames)]
      }

      structure(list(venn_cnt = venn_cnt,
                     peaklist = peaklist,
                     uniquePeaks = uniquePeaks,
                     mergedPeaks = mergedPeaks,
                     peaksInMergedPeaks = peaksInMergedPeaks,
                     overlappingPeaks = overlappingPeaks,
                     all.peaks = PeaksList),
                class = "overlappingPeaks")
    }

    register_patch(
      name = "chippeakanno",
      upstream = "ChIPpeakAnno",
      targets = list(findOverlapsOfPeaks = .az_cpa_fast_findOverlapsOfPeaks),
      smoke = list(
        load = function(task_dir, tier = "small", threads = 1L) {
          path <- file.path(task_dir, "data", paste0(tier, ".rds"))
          if (!file.exists(path)) {
            zp <- Sys.getenv("ZYME_DATA_PATH", "")
            if (nzchar(zp) && file.exists(zp)) path <- zp
          }
          as.list(readRDS(path))
        },
        call = function(ctx) ChIPpeakAnno::findOverlapsOfPeaks(ctx),
        save = function(res, out_dir, ...) {
          dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
          saveRDS(res, file.path(out_dir, "output.rds"))
        }
      ),
      tested_against = "ChIPpeakAnno 3.49.0"
    )
  }
}
