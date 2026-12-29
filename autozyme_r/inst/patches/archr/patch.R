# AutoZyme Direct-to-Patch module for `archr` (GreenleafLab/ArchR).
# Lifted from autozyme task test_archr.

if (requireNamespace("ArchR", quietly = TRUE)) {
  .az_archr_ns <- asNamespace("ArchR")
  .az_archr_orig <- .az_archr_ns$addPeak2GeneLinks
  .az_archr_expected_formals <- c(
    "ArchRProj", "reducedDims", "useMatrix", "dimsToUse", "scaleDims",
    "corCutOff", "cellsToUse", "excludeChr", "k", "knnIteration",
    "overlapCutoff", "maxDist", "scaleTo", "log2Norm", "predictionCutoff",
    "addEmpiricalPval", "addPermutedPval", "nperm", "seed", "threads",
    "verbose", "logFile"
  )
  .az_archr_compat <- is.function(.az_archr_orig) &&
    identical(names(formals(.az_archr_orig)), .az_archr_expected_formals)

  if (!.az_archr_compat) {
    message("autozyme declined archr due to incompatible ArchR::addPeak2GeneLinks signature")
  } else {
    .az_archr_use_native <- function() {
      isNamespaceLoaded("autozyme") &&
        !isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE", unset = "")))
    }

    # Build one sparse cell-to-group indicator matrix (n_arrow_cells x n_groups)
    # preserving exact upstream membership semantics: each arrow cell appearing in
    # groupList[[z]] has entry 1 in column z, regardless of duplicates in groupList[[z]].
    .az_archr_build_group_map <- function(mat_col_names, group_list) {
      n_cells <- length(mat_col_names)
      n_groups <- length(group_list)
      if (n_cells == 0L || n_groups == 0L) {
        return(NULL)
      }
      # Vectorized match of all group cell names at once against ArrowFile cells
      gl_lens <- lengths(group_list)
      total_len <- sum(gl_lens)
      if (total_len == 0L) {
        return(NULL)
      }
      all_g_cells <- unlist(group_list, use.names = FALSE)
      cell_idx <- match(all_g_cells, mat_col_names, nomatch = 0L)
      keep <- cell_idx > 0L
      if (!any(keep)) {
        return(NULL)
      }
      grp_idx <- rep.int(seq_len(n_groups), gl_lens)[keep]
      cell_idx <- cell_idx[keep]
      # Deduplicate within each group and ensure ascending row order per column
      # (matches upstream `which(colnames(maty) %in% cellsGroupz)`).
      key <- as.double(grp_idx - 1L) * as.double(n_cells) + as.double(cell_idx)
      ord <- order(key)
      key_s <- key[ord]
      uniq <- !duplicated(key_s)
      ci <- cell_idx[ord][uniq]
      gi <- grp_idx[ord][uniq]
      p <- c(0L, cumsum(tabulate(gi, nbins = n_groups)))
      methods::new(
        "dgCMatrix",
        i = as.integer(ci - 1L),
        p = as.integer(p),
        x = rep.int(1.0, length(ci)),
        Dim = c(as.integer(n_cells), as.integer(n_groups))
      )
    }

    # Fast portable R implementation of ArchR:::.getGroupMatrix:
    # - Single H5Fopen per ArrowFile (no repeated h5ls / H5Fopen / H5Fclose)
    # - Direct CSC dgCMatrix construction for Arrow v2 (no Rle / COO->CSC sort)
    # - Single sparse SpMM (maty %*% G_mat) per chromosome (replaces 419x slice + rowSums)
    # - Single preallocated dense output matrix (no quadratic Reduce("rbind") / row reorder copy)
    # - No per-chromosome explicit gc()
    .az_archr_get_group_matrix_r <- function(ArrowFiles, featureDF, groupList,
                                             excludeSeqnames = NULL,
                                             useMatrix = "TileMatrix",
                                             threads = 1L,
                                             prof_on = FALSE) {
      ns <- .az_archr_ns
      seq_chr <- as.character(featureDF$seqnames)
      if (!is.null(excludeSeqnames)) {
        keep_f <- !(seq_chr %in% excludeSeqnames)
        featureDF <- featureDF[keep_f, , drop = FALSE]
        seq_chr <- seq_chr[keep_f]
      }
      n_feat <- nrow(featureDF)
      n_groups <- length(groupList)
      use_native <- .az_archr_use_native()
      n_threads <- as.integer(max(1L, threads))

      if (use_native) {
        t_al <- if (prof_on) proc.time()[["elapsed"]] else 0
        mat <- az_archr_exec(5L, list(
          n_feat = as.integer(n_feat),
          n_groups = as.integer(n_groups),
          col_names = names(groupList),
          n_threads = n_threads
        ))
        if (prof_on) {
          cat(sprintf("[subprofile]   %s_alloc_mat: %.4fs\n", useMatrix, proc.time()[["elapsed"]] - t_al), file = stderr())
        }
      } else {
        out_rownames <- paste0("f", seq_len(n_feat))
        mat <- matrix(0.0, nrow = n_feat, ncol = n_groups)
        rownames(mat) <- out_rownames
        colnames(mat) <- names(groupList)
      }

      if (n_feat == 0L || n_groups == 0L || length(ArrowFiles) == 0L) {
        return(mat)
      }

      chr_order <- unique(seq_chr)
      chr_rows <- split(seq_len(n_feat), factor(seq_chr, levels = chr_order))
      feat_idx <- as.integer(featureDF$idx)
      rhdf5_so <- ""
      if (use_native) {
        dlls <- getLoadedDLLs()
        if ("rhdf5" %in% names(dlls)) {
          rhdf5_so <- as.character(dlls[["rhdf5"]][["path"]])
        }
      }

      rhdf5::h5closeAll()
      all_int_exact <- TRUE
      for (y in seq_along(ArrowFiles)) {
        af <- ArrowFiles[y]
        fid <- rhdf5::H5Fopen(af, "H5F_ACC_RDONLY")
        meta <- tryCatch({
          read_ds <- function(path) {
            did <- rhdf5::H5Dopen(fid, path)
            on.exit(rhdf5::H5Dclose(did), add = TRUE)
            rhdf5::H5Dread(did)
          }

          mat_class <- as.character(read_ds(paste0(useMatrix, "/Info/Class")))
          if (!(mat_class %in% c(
            "Sparse.Binary.Matrix", "Sparse.Integer.Matrix",
            "Sparse.Double.Matrix", "Sparse.Assays.Matrix"
          ))) {
            stop("Arrow Mat is not a valid Sparse Matrix!")
          }
          binarize <- (mat_class == "Sparse.Binary.Matrix")
          is_int_cls <- (mat_class %in% c("Sparse.Binary.Matrix", "Sparse.Integer.Matrix"))

          sample_name <- as.character(read_ds("Metadata/Sample"))
          raw_cells <- as.character(read_ds(paste0(useMatrix, "/Info/CellNames")))
          mat_col_names <- paste0(sample_name, "#", raw_cells)
          n_arrow_cells <- length(mat_col_names)

          G_mat <- .az_archr_build_group_map(mat_col_names, groupList)
          if (is.null(G_mat)) {
            NULL
          } else {
            version <- 0L
            for (ch in chr_order) {
              base_p <- paste0(useMatrix, "/", ch)
              if (rhdf5::H5Lexists(fid, paste0(base_p, "/indptr"))) {
                version <- 2L
                break
              } else if (rhdf5::H5Lexists(fid, paste0(base_p, "/jValues"))) {
                version <- 1L
                break
              }
            }
            list(
              binarize = binarize,
              is_int_cls = is_int_cls,
              n_arrow_cells = n_arrow_cells,
              G_mat = G_mat,
              version = version
            )
          }
        }, finally = {
          try(rhdf5::H5Fclose(fid), silent = TRUE)
        })

        if (is.null(meta) || meta$version == 0L) {
          next
        }
        if (!isTRUE(meta$is_int_cls)) all_int_exact <- FALSE

        if (use_native && meta$version == 2L && nzchar(rhdf5_so)) {
          ok_c <- az_archr_exec(6L, list(
            rhdf5_so = rhdf5_so,
            mat = mat,
            arrow_file = af,
            use_matrix = useMatrix,
            chr_order = chr_order,
            chr_rows = chr_rows,
            feat_idx = feat_idx,
            n_arrow_cells = as.integer(meta$n_arrow_cells),
            binarize = meta$binarize,
            is_first_arrow = (y == 1L),
            g_ptr = meta$G_mat@p,
            g_cells = meta$G_mat@i,
            n_threads = n_threads,
            prof_on = isTRUE(prof_on)
          ))
          if (isTRUE(ok_c)) {
            next
          }
        }

        # Fallback path: R rhdf5 read + Op 2 (native) or Matrix SpMM (portable)
        fid <- rhdf5::H5Fopen(af, "H5F_ACC_RDONLY")
        tryCatch({
          read_ds <- function(path) {
            did <- rhdf5::H5Dopen(fid, path)
            on.exit(rhdf5::H5Dclose(did), add = TRUE)
            rhdf5::H5Dread(did)
          }
          G_mat <- meta$G_mat
          g_ptr <- G_mat@p
          g_cells <- G_mat@i
          n_arrow_cells <- meta$n_arrow_cells
          binarize <- meta$binarize
          version <- meta$version

          for (ch in chr_order) {
            out_r <- chr_rows[[ch]]
            idx_rows <- feat_idx[out_r]
            n_r <- length(out_r)
            base_p <- paste0(useMatrix, "/", ch)

            if (version == 2L) {
              if (!rhdf5::H5Lexists(fid, paste0(base_p, "/indptr"))) {
                next
              }
              indptr_raw <- read_ds(paste0(base_p, "/indptr"))
              if (length(indptr_raw) != n_arrow_cells + 1L) {
                next
              }
              nnz <- as.integer(indptr_raw[n_arrow_cells + 1L])
              if (nnz == 0L) {
                next
              }
              indices_raw <- read_ds(paste0(base_p, "/indices"))
              vals_raw <- if (binarize) NULL else read_ds(paste0(base_p, "/data"))
              if (use_native) {
                n_h5_rows <- if (rhdf5::H5Lexists(fid, paste0(base_p, "/shape"))) {
                  as.integer(read_ds(paste0(base_p, "/shape"))[1L])
                } else {
                  as.integer(max(max(idx_rows), max(indices_raw) + 1L))
                }
                az_archr_exec(2L, list(
                  mat = mat,
                  out_r = out_r,
                  idx_rows = idx_rows,
                  indptr = indptr_raw,
                  indices = indices_raw,
                  data = vals_raw,
                  binarize = binarize,
                  is_first_arrow = (y == 1L),
                  n_h5_rows = n_h5_rows,
                  g_ptr = g_ptr,
                  g_cells = g_cells,
                  n_threads = n_threads
                ))
              } else {
                indptr <- as.integer(indptr_raw)
                indices <- as.integer(indices_raw)
                vals <- if (binarize) rep.int(1.0, nnz) else as.double(vals_raw)
                n_h5_rows <- if (rhdf5::H5Lexists(fid, paste0(base_p, "/shape"))) {
                  as.integer(read_ds(paste0(base_p, "/shape"))[1L])
                } else {
                  max(max(idx_rows), max(indices) + 1L)
                }
                maty <- methods::new(
                  "dgCMatrix",
                  i = indices,
                  p = indptr,
                  x = vals,
                  Dim = c(as.integer(n_h5_rows), as.integer(n_arrow_cells))
                )
                if (n_r != n_h5_rows || !identical(idx_rows, seq_len(n_h5_rows))) {
                  maty <- maty[idx_rows, , drop = FALSE]
                }
                prod_chr <- as.matrix(maty %*% G_mat)
                if (y == 1L) {
                  mat[out_r, ] <- prod_chr
                } else {
                  mat[out_r, ] <- mat[out_r, , drop = FALSE] + prod_chr
                }
              }
            } else {
              if (!rhdf5::H5Lexists(fid, paste0(base_p, "/jValues"))) {
                next
              }
              jv <- as.integer(read_ds(paste0(base_p, "/jValues")))
              jl <- as.integer(read_ds(paste0(base_p, "/jLengths")))
              j_col <- rep.int(jv, jl)
              i_row <- as.integer(read_ds(paste0(base_p, "/i")))
              vals <- if (binarize) {
                rep.int(1.0, length(i_row))
              } else {
                as.double(read_ds(paste0(base_p, "/x")))
              }
              n_h5_rows <- max(max(idx_rows), if (length(i_row) > 0L) max(i_row) else 0L)
              maty <- Matrix::sparseMatrix(
                i = i_row,
                j = j_col,
                x = vals,
                dims = c(as.integer(n_h5_rows), as.integer(n_arrow_cells))
              )
              if (n_r != n_h5_rows || !identical(idx_rows, seq_len(n_h5_rows))) {
                maty <- maty[idx_rows, , drop = FALSE]
              }
              prod_chr <- as.matrix(maty %*% G_mat)
              if (y == 1L) {
                mat[out_r, ] <- prod_chr
              } else {
                mat[out_r, ] <- mat[out_r, , drop = FALSE] + prod_chr
              }
            }
          }
        }, finally = {
          try(rhdf5::H5Fclose(fid), silent = TRUE)
        })
      }
      rhdf5::h5closeAll()
      list(mat = mat, is_int = all_int_exact)
    }

    # Fused dual-modality (RNA + ATAC) native group matrix loader:
    # Opens each ArrowFile once, reuses G_mat when cell names match, and schedules
    # all ~48 (modality, chr) tasks in one unified LPT OpenMP pool (Op 10).
    # Returns NULL if fallback to per-modality loader is needed (e.g. Arrow v1 or Windows).
    .az_archr_get_group_matrices_dual <- function(ArrowFiles, geneDF, peakDF, groupList,
                                                  excludeSeqnames = NULL,
                                                  useMatrix = "GeneIntegrationMatrix",
                                                  threads = 1L, prof_on = FALSE) {
      if (!.az_archr_use_native() || .Platform$OS.type == "windows") {
        return(NULL)
      }
      dlls <- getLoadedDLLs()
      if (!("rhdf5" %in% names(dlls))) return(NULL)
      rhdf5_so <- as.character(dlls[["rhdf5"]][["path"]])
      if (!nzchar(rhdf5_so)) return(NULL)

      prep_df <- function(fdf) {
        seq_chr <- as.character(fdf$seqnames)
        if (!is.null(excludeSeqnames)) {
          keep_f <- !(seq_chr %in% excludeSeqnames)
          fdf <- fdf[keep_f, , drop = FALSE]
          seq_chr <- seq_chr[keep_f]
        }
        n_feat <- nrow(fdf)
        chr_order <- unique(seq_chr)
        chr_rows <- if (n_feat > 0L) split(seq_len(n_feat), factor(seq_chr, levels = chr_order)) else list()
        list(n_feat = n_feat, chr_order = chr_order, chr_rows = chr_rows, feat_idx = as.integer(fdf$idx))
      }

      rna_p <- prep_df(geneDF)
      atac_p <- prep_df(peakDF)
      n_groups <- length(groupList)
      n_threads <- as.integer(max(1L, threads))

      mat_rna <- az_archr_exec(5L, list(
        n_feat = as.integer(rna_p$n_feat),
        n_groups = as.integer(n_groups),
        col_names = names(groupList),
        n_threads = n_threads
      ))
      mat_atac <- az_archr_exec(5L, list(
        n_feat = as.integer(atac_p$n_feat),
        n_groups = as.integer(n_groups),
        col_names = names(groupList),
        n_threads = n_threads
      ))

      if (n_groups == 0L || length(ArrowFiles) == 0L) {
        return(list(rna = list(mat = mat_rna, is_int = TRUE),
                    atac = list(mat = mat_atac, is_int = TRUE)))
      }

      all_int_rna <- TRUE
      all_int_atac <- TRUE
      rhdf5::h5closeAll()

      for (y in seq_along(ArrowFiles)) {
        af <- ArrowFiles[y]
        fid <- rhdf5::H5Fopen(af, "H5F_ACC_RDONLY")
        meta <- tryCatch({
          read_ds <- function(path) {
            did <- rhdf5::H5Dopen(fid, path)
            on.exit(rhdf5::H5Dclose(did), add = TRUE)
            rhdf5::H5Dread(did)
          }
          check_mod <- function(um, chr_ord) {
            mc <- as.character(read_ds(paste0(um, "/Info/Class")))
            if (!(mc %in% c("Sparse.Binary.Matrix", "Sparse.Integer.Matrix",
                            "Sparse.Double.Matrix", "Sparse.Assays.Matrix"))) {
              stop("Arrow Mat is not a valid Sparse Matrix!")
            }
            ver <- 0L
            for (ch in chr_ord) {
              bp <- paste0(um, "/", ch)
              if (rhdf5::H5Lexists(fid, paste0(bp, "/indptr"))) {
                ver <- 2L; break
              } else if (rhdf5::H5Lexists(fid, paste0(bp, "/jValues"))) {
                ver <- 1L; break
              }
            }
            list(
              binarize = (mc == "Sparse.Binary.Matrix"),
              is_int = (mc %in% c("Sparse.Binary.Matrix", "Sparse.Integer.Matrix")),
              cells = as.character(read_ds(paste0(um, "/Info/CellNames"))),
              version = ver
            )
          }
          sample_name <- as.character(read_ds("Metadata/Sample"))
          m_rna <- check_mod(useMatrix, rna_p$chr_order)
          m_atac <- check_mod("PeakMatrix", atac_p$chr_order)
          list(sample_name = sample_name, rna = m_rna, atac = m_atac)
        }, finally = {
          try(rhdf5::H5Fclose(fid), silent = TRUE)
        })

        # If either modality is Arrow v1, abort dual path and let caller fall back cleanly
        if (meta$rna$version == 1L || meta$atac$version == 1L) {
          return(NULL)
        }
        if (!isTRUE(meta$rna$is_int)) all_int_rna <- FALSE
        if (!isTRUE(meta$atac$is_int)) all_int_atac <- FALSE

        cells_rna <- paste0(meta$sample_name, "#", meta$rna$cells)
        G_rna <- .az_archr_build_group_map(cells_rna, groupList)
        if (identical(meta$rna$cells, meta$atac$cells)) {
          G_atac <- G_rna
        } else {
          cells_atac <- paste0(meta$sample_name, "#", meta$atac$cells)
          G_atac <- .az_archr_build_group_map(cells_atac, groupList)
        }

        mod_list <- list()
        if (!is.null(G_rna) && meta$rna$version == 2L && rna_p$n_feat > 0L) {
          mod_list[[length(mod_list) + 1L]] <- list(
            mat = mat_rna,
            use_matrix = useMatrix,
            chr_order = rna_p$chr_order,
            chr_rows = rna_p$chr_rows,
            feat_idx = rna_p$feat_idx,
            n_arrow_cells = length(cells_rna),
            binarize = meta$rna$binarize,
            g_ptr = G_rna@p,
            g_cells = G_rna@i
          )
        }
        if (!is.null(G_atac) && meta$atac$version == 2L && atac_p$n_feat > 0L) {
          mod_list[[length(mod_list) + 1L]] <- list(
            mat = mat_atac,
            use_matrix = "PeakMatrix",
            chr_order = atac_p$chr_order,
            chr_rows = atac_p$chr_rows,
            feat_idx = atac_p$feat_idx,
            n_arrow_cells = length(meta$atac$cells),
            binarize = meta$atac$binarize,
            g_ptr = G_atac@p,
            g_cells = G_atac@i
          )
        }

        if (length(mod_list) > 0L) {
          ok_dual <- az_archr_exec(10L, list(
            rhdf5_so = rhdf5_so,
            arrow_file = af,
            is_first_arrow = (y == 1L),
            n_threads = n_threads,
            prof_on = isTRUE(prof_on),
            modalities = mod_list
          ))
          if (!isTRUE(ok_dual)) {
            return(NULL)
          }
        }
      }

      rhdf5::h5closeAll()
      list(
        rna = list(mat = mat_rna, is_int = all_int_rna),
        atac = list(mat = mat_atac, is_int = all_int_atac)
      )
    }

    .az_archr_fast_addPeak2GeneLinks <- function(
      ArchRProj = NULL,
      reducedDims = "IterativeLSI",
      useMatrix = "GeneIntegrationMatrix",
      dimsToUse = 1:30,
      scaleDims = NULL,
      corCutOff = 0.75,
      cellsToUse = NULL,
      excludeChr = NULL,
      k = 100,
      knnIteration = 500,
      overlapCutoff = 0.8,
      maxDist = 250000,
      scaleTo = 10^4,
      log2Norm = TRUE,
      predictionCutoff = 0.4,
      addEmpiricalPval = FALSE,
      addPermutedPval = FALSE,
      nperm = 100,
      seed = 1,
      threads = max(floor(ArchR::getArchRThreads() / 2), 1),
      verbose = TRUE,
      logFile = ArchR::createLogFile("addPeak2GeneLinks")
    ) {
      prof_on <- nzchar(Sys.getenv("ZYME_PROFILE"))
      sp_t <- if (prof_on) proc.time()[["elapsed"]] else 0
      sp_mark <- function(label) {
        if (prof_on) {
          now <- proc.time()[["elapsed"]]
          cat(sprintf("[subprofile] %s: %.4fs\n", label, now - sp_t), file = stderr())
          sp_t <<- now
        }
      }

      ns <- .az_archr_ns
      .validInput <- ns$.validInput
      `%ni%` <- ns$`%ni%`
      `%bcni%` <- ns$`%bcni%`

      .validInput(input = ArchRProj, name = "ArchRProj", valid = c("ArchRProj"))
      .validInput(input = reducedDims, name = "reducedDims", valid = c("character"))
      .validInput(input = useMatrix, name = "useMatrix", valid = c("character"))
      .validInput(input = dimsToUse, name = "dimsToUse", valid = c("numeric", "null"))
      .validInput(input = scaleDims, name = "scaleDims", valid = c("boolean", "null"))
      .validInput(input = corCutOff, name = "corCutOff", valid = c("numeric", "null"))
      .validInput(input = cellsToUse, name = "cellsToUse", valid = c("character", "null"))
      .validInput(input = excludeChr, name = "excludeChr", valid = c("character", "null"))
      .validInput(input = k, name = "k", valid = c("integer"))
      .validInput(input = knnIteration, name = "knnIteration", valid = c("integer"))
      .validInput(input = overlapCutoff, name = "overlapCutoff", valid = c("numeric"))
      .validInput(input = maxDist, name = "maxDist", valid = c("integer"))
      .validInput(input = scaleTo, name = "scaleTo", valid = c("numeric"))
      .validInput(input = log2Norm, name = "log2Norm", valid = c("boolean"))
      .validInput(input = predictionCutoff, name = "predictionCutoff", valid = c("numeric", "null"))
      .validInput(input = addEmpiricalPval, name = "addEmpiricalPval", valid = c("boolean"))
      .validInput(input = addPermutedPval, name = "addPermutedPval", valid = c("boolean"))
      .validInput(input = nperm, name = "nperm", valid = c("integer"))
      .validInput(input = threads, name = "threads", valid = c("integer"))
      .validInput(input = verbose, name = "verbose", valid = c("boolean"))
      .validInput(input = logFile, name = "logFile", valid = c("character"))

      tstart <- Sys.time()
      ns$.startLogging(logFile = logFile)
      ns$.logThis(mget(names(formals()), sys.frame(sys.nframe())),
                  "addPeak2GeneLinks Input-Parameters", logFile = logFile)

      ns$.logDiffTime(main = "Getting Available Matrices", t1 = tstart,
                      verbose = verbose, logFile = logFile)
      AvailableMatrices <- ArchR::getAvailableMatrices(ArchRProj)
      if ("PeakMatrix" %ni% AvailableMatrices) {
        stop("PeakMatrix not in AvailableMatrices")
      }
      if (useMatrix %ni% AvailableMatrices) {
        stop(paste0(useMatrix, " not in AvailableMatrices"))
      }

      ArrowFiles <- ArchR::getArrowFiles(ArchRProj)
      tstart <- Sys.time()

      # Preserve predictionScore logging/side-effects using single H5Fopen per ArrowFile
      n_low_pred <- 0L
      n_total_pred <- 0L
      for (x in seq_along(ArrowFiles)) {
        fid <- rhdf5::H5Fopen(ArrowFiles[x], "H5F_ACC_RDONLY")
        tryCatch({
          did_c <- rhdf5::H5Dopen(fid, paste0(useMatrix, "/Info/CellNames"))
          c_len <- length(rhdf5::H5Dread(did_c))
          rhdf5::H5Dclose(did_c)
          ps_path <- paste0(useMatrix, "/Info/predictionScore")
          if (rhdf5::H5Lexists(fid, ps_path)) {
            did_p <- rhdf5::H5Dopen(fid, ps_path)
            pSx <- as.numeric(rhdf5::H5Dread(did_p))
            rhdf5::H5Dclose(did_p)
            n_low_pred <- n_low_pred + sum(pSx < predictionCutoff)
          } else {
            if (ArchR::getArchRVerbose()) {
              message("No predictionScore found. Continuing without predictionScore!")
            }
          }
          n_total_pred <- n_total_pred + c_len
        }, finally = {
          try(rhdf5::H5Fclose(fid), silent = TRUE)
        })
      }

      ns$.logDiffTime(
        sprintf(
          "Filtered Low Prediction Score Cells (%s of %s, %s)",
          n_low_pred, n_total_pred,
          round(n_low_pred / max(n_total_pred, 1L), 3)
        ),
        t1 = tstart, verbose = verbose, logFile = logFile
      )

      set.seed(seed)

      # Get Peak Set
      peakSet <- ArchR::getPeakSet(ArchRProj)
      if (!is.null(excludeChr)) {
        peakSet <- peakSet[BiocGenerics::which(paste0(GenomicRanges::seqnames(peakSet)) %bcni% excludeChr)]
      }
      ns$.logThis(peakSet, "peakSet", logFile = logFile)

      # Gene Info
      geneSet <- ns$.getFeatureDF(ArrowFiles, useMatrix, threads = threads)
      if (!is.null(excludeChr)) {
        geneSet <- geneSet[BiocGenerics::which(geneSet$seqnames %bcni% excludeChr), , drop = FALSE]
      }
      geneStart <- GenomicRanges::GRanges(
        geneSet$seqnames,
        IRanges::IRanges(geneSet$start, width = 1),
        name = geneSet$name,
        idx = geneSet$idx
      )
      ns$.logThis(geneStart, "geneStart", logFile = logFile)

      # Get Reduced Dims
      rD <- ArchR::getReducedDims(
        ArchRProj,
        reducedDims = reducedDims,
        corCutOff = corCutOff,
        dimsToUse = dimsToUse
      )
      if (!is.null(cellsToUse)) {
        rD <- rD[cellsToUse, , drop = FALSE]
      }

      sp_mark("setup_and_metadata")

      # Subsample
      idx <- sample(seq_len(nrow(rD)), knnIteration, replace = !nrow(rD) >= knnIteration)

      # KNN Matrix
      ns$.logDiffTime(main = "Computing KNN", t1 = tstart, verbose = verbose, logFile = logFile)
      knnObj <- NULL
      if (.az_archr_use_native() && is.matrix(rD) && is.double(rD)) {
        knnObj <- az_archr_exec(8L, list(
          data = rD,
          query_idx = as.integer(idx),
          k = as.integer(k),
          n_threads = as.integer(max(1L, threads))
        ))
      }
      if (is.null(knnObj)) {
        knnObj <- ns$.computeKNN(data = rD, query = rD[idx, , drop = FALSE], k = k)
      }
      sp_mark("compute_knn")

      # Determine Overlap
      ns$.logDiffTime(main = "Identifying Non-Overlapping KNN pairs", t1 = tstart,
                      verbose = verbose, logFile = logFile)
      overlap_cut <- as.integer(floor(overlapCutoff * k))
      keepKnn <- if (.az_archr_use_native()) {
        az_archr_exec(1L, list(m = knnObj, overlap_cut = overlap_cut))
      } else {
        ns$determineOverlapCpp(knnObj, overlap_cut)
      }
      knnObj <- knnObj[keepKnn == 0, , drop = FALSE]
      ns$.logDiffTime(paste0("Identified ", nrow(knnObj), " Groupings!"), t1 = tstart,
                      verbose = verbose, logFile = logFile)

      # Convert To Names List
      rd_names <- rownames(rD)
      knnObj <- S4Vectors::SimpleList(lapply(seq_len(nrow(knnObj)), function(x) {
        rd_names[knnObj[x, ]]
      }))
      sp_mark("overlap_and_knnlist")

      # Features
      geneDF <- S4Vectors::mcols(geneStart)
      peakDF <- S4Vectors::mcols(peakSet)
      geneDF$seqnames <- GenomicRanges::seqnames(geneStart)
      peakDF$seqnames <- GenomicRanges::seqnames(peakSet)

      # Group Matrices (RNA + ATAC): fused dual-modality LPT parallel loader when native
      ns$.logDiffTime(main = "Getting Group RNA Matrix", t1 = tstart,
                      verbose = verbose, logFile = logFile)
      dual_res <- .az_archr_get_group_matrices_dual(
        ArrowFiles = ArrowFiles,
        geneDF = geneDF,
        peakDF = peakDF,
        groupList = knnObj,
        excludeSeqnames = excludeChr,
        useMatrix = useMatrix,
        threads = threads,
        prof_on = prof_on
      )
      if (!is.null(dual_res)) {
        resRNA <- dual_res$rna
        resATAC <- dual_res$atac
        rawMatRNA <- resRNA$mat
        rawMatATAC <- resATAC$mat
        ns$.logThis(rawMatRNA, "groupMatRNA", logFile = logFile)
        ns$.logDiffTime(main = "Getting Group ATAC Matrix", t1 = tstart,
                        verbose = verbose, logFile = logFile)
        ns$.logThis(rawMatATAC, "groupMatATAC", logFile = logFile)
        sp_mark("group_mats_dual")
      } else {
        resRNA <- .az_archr_get_group_matrix_r(
          ArrowFiles = ArrowFiles,
          featureDF = geneDF,
          groupList = knnObj,
          excludeSeqnames = excludeChr,
          useMatrix = useMatrix,
          threads = threads,
          prof_on = prof_on
        )
        rawMatRNA <- resRNA$mat
        ns$.logThis(rawMatRNA, "groupMatRNA", logFile = logFile)
        sp_mark("group_mat_rna")

        # Group Matrix ATAC
        ns$.logDiffTime(main = "Getting Group ATAC Matrix", t1 = tstart,
                        verbose = verbose, logFile = logFile)
        resATAC <- .az_archr_get_group_matrix_r(
          ArrowFiles = ArrowFiles,
          featureDF = peakDF,
          groupList = knnObj,
          excludeSeqnames = excludeChr,
          useMatrix = "PeakMatrix",
          threads = threads,
          prof_on = prof_on
        )
        rawMatATAC <- resATAC$mat
        ns$.logThis(rawMatATAC, "groupMatATAC", logFile = logFile)
        sp_mark("group_mat_atac")
      }

      ns$.logDiffTime(main = "Normalizing Group Matrices", t1 = tstart,
                      verbose = verbose, logFile = logFile)

      meanRNA <- NULL
      meanATAC <- NULL
      if (.az_archr_use_native()) {
        n_th <- as.integer(max(1L, threads))
        nrna <- az_archr_exec(3L, list(
          mat = rawMatRNA, scale_to = as.double(scaleTo),
          log2_norm = isTRUE(log2Norm), is_int_mat = isTRUE(resRNA$is_int),
          want_means = TRUE, n_threads = n_th
        ))
        groupMatRNA <- nrna$mat
        meanRNA <- nrna$row_means
        natac <- az_archr_exec(3L, list(
          mat = rawMatATAC, scale_to = as.double(scaleTo),
          log2_norm = isTRUE(log2Norm), is_int_mat = isTRUE(resATAC$is_int),
          want_means = TRUE, n_threads = n_th
        ))
        groupMatATAC <- natac$mat
        meanATAC <- natac$row_means
      } else {
        cs_rna <- colSums(rawMatRNA)
        cs_atac <- colSums(rawMatATAC)
        groupMatRNA <- (rawMatRNA / rep(cs_rna, each = nrow(rawMatRNA))) * scaleTo
        groupMatATAC <- (rawMatATAC / rep(cs_atac, each = nrow(rawMatATAC))) * scaleTo
        if (log2Norm) {
          groupMatRNA <- log2(groupMatRNA + 1)
          groupMatATAC <- log2(groupMatATAC + 1)
        }
      }
      sp_mark("normalize_and_log2")

      names(geneStart) <- NULL
      seRNA <- SummarizedExperiment::SummarizedExperiment(
        assays = S4Vectors::SimpleList(RNA = groupMatRNA, RawRNA = rawMatRNA),
        rowRanges = geneStart
      )
      S4Vectors::metadata(seRNA)$KNNList <- knnObj
      ns$.logThis(seRNA, "seRNA", logFile = logFile)

      names(peakSet) <- NULL
      seATAC <- SummarizedExperiment::SummarizedExperiment(
        assays = S4Vectors::SimpleList(ATAC = groupMatATAC, RawATAC = rawMatATAC),
        rowRanges = peakSet
      )
      S4Vectors::metadata(seATAC)$KNNList <- knnObj
      ns$.logThis(seATAC, "seATAC", logFile = logFile)
      sp_mark("construct_se")

      # Overlaps (note: upstream computes o$distance then immediately discards it)
      ns$.logDiffTime(main = "Finding Peak Gene Pairings", t1 = tstart,
                      verbose = verbose, logFile = logFile)
      if (.az_archr_use_native()) {
        g_seq <- GenomicRanges::seqnames(geneStart)
        p_seq <- GenomicRanges::seqnames(peakSet)
        p_str <- GenomicRanges::strand(peakSet)
        g_lev <- levels(S4Vectors::runValue(g_seq))
        p_lev <- levels(S4Vectors::runValue(p_seq))
        glev_to_plev <- match(g_lev, p_lev, nomatch = 0L)
        ov <- az_archr_exec(9L, list(
          g_chr_vals = as.integer(S4Vectors::runValue(g_seq)),
          g_chr_lens = as.integer(S4Vectors::runLength(g_seq)),
          g_start = as.integer(IRanges::start(geneStart)),
          g_width = as.integer(IRanges::width(geneStart)),
          p_chr_vals = as.integer(S4Vectors::runValue(p_seq)),
          p_chr_lens = as.integer(S4Vectors::runLength(p_seq)),
          p_start = as.integer(IRanges::start(peakSet)),
          p_width = as.integer(IRanges::width(peakSet)),
          p_strand_vals = as.integer(S4Vectors::runValue(p_str)),
          p_strand_lens = as.integer(S4Vectors::runLength(p_str)),
          glev_to_plev = as.integer(glev_to_plev),
          n_plev = length(p_lev),
          max_dist = as.double(maxDist)
        ))
        o <- S4Vectors::DataFrame(B = ov$B, A = ov$A)
      } else {
        hits <- IRanges::findOverlaps(
          ns$.suppressAll(GenomicRanges::resize(seRNA, 2 * maxDist + 1, "center")),
          GenomicRanges::resize(SummarizedExperiment::rowRanges(seATAC), 1, "center"),
          ignore.strand = TRUE
        )
        o <- S4Vectors::DataFrame(
          B = S4Vectors::queryHits(hits),
          A = S4Vectors::subjectHits(hits)
        )
      }
      sp_mark("find_overlaps")

      # Compute PVal Stats
      ns$.logDiffTime(main = "Computing Correlations", t1 = tstart,
                      verbose = verbose, logFile = logFile)
      n_col_atac <- ncol(seATAC)
      if (.az_archr_use_native()) {
        n_th <- as.integer(max(1L, threads))
        # Build chromosome block bounds when both geneStart and peakSet are chr-contiguous
        chr_a_lo <- NULL; chr_a_hi <- NULL; chr_b_lo <- NULL; chr_b_hi <- NULL
        g_rv <- as.character(S4Vectors::runValue(GenomicRanges::seqnames(geneStart)))
        g_rl <- as.integer(S4Vectors::runLength(GenomicRanges::seqnames(geneStart)))
        p_rv <- as.character(S4Vectors::runValue(GenomicRanges::seqnames(peakSet)))
        p_rl <- as.integer(S4Vectors::runLength(GenomicRanges::seqnames(peakSet)))
        if (!anyDuplicated(g_rv) && !anyDuplicated(p_rv)) {
          g_ends <- cumsum(g_rl)
          g_starts <- c(0L, g_ends[-length(g_ends)])
          p_ends <- cumsum(p_rl)
          p_starts <- c(0L, p_ends[-length(p_ends)])
          pm <- match(g_rv, p_rv, nomatch = 0L)
          keep_c <- pm > 0L
          if (any(keep_c)) {
            chr_b_lo <- g_starts[keep_c]
            chr_b_hi <- g_ends[keep_c]
            chr_a_lo <- p_starts[pm[keep_c]]
            chr_a_hi <- p_ends[pm[keep_c]]
          }
        }
        need_extra <- isTRUE(addEmpiricalPval) || isTRUE(addPermutedPval)
        st <- az_archr_exec(4L, list(
          mat_atac = groupMatATAC,
          mat_rna = groupMatRNA,
          idx_a = as.integer(o$A),
          idx_b = as.integer(o$B),
          mean_atac = meanATAC,
          mean_rna = meanRNA,
          chr_a_lo = chr_a_lo,
          chr_a_hi = chr_a_hi,
          chr_b_lo = chr_b_lo,
          chr_b_hi = chr_b_hi,
          need_extra = need_extra,
          prof_on = isTRUE(prof_on),
          n_threads = n_th
        ))
        o$Correlation <- st$Correlation
        o$VarAssayA <- st$VarQATAC
        o$VarAssayB <- st$VarQRNA
        if (need_extra) {
          o$TStat <- st$TStat
          o$Pval <- st$Pval
        }
        o$FDR <- st$FDR
        sp_mark("cor_vars_stats_native")
      } else {
        o$Correlation <- ns$rowCorCpp(
          as.integer(o$A), as.integer(o$B), groupMatATAC, groupMatRNA
        )
        sp_mark("row_cor")
        o$VarAssayA <- ns$.getQuantiles(matrixStats::rowVars(groupMatATAC))[o$A]
        o$VarAssayB <- ns$.getQuantiles(matrixStats::rowVars(groupMatRNA))[o$B]
        sp_mark("row_vars_quantiles")
        o$TStat <- o$Correlation / sqrt(pmax(1 - o$Correlation^2, 1e-17, na.rm = TRUE) / (n_col_atac - 2))
        o$Pval <- 2 * stats::pt(-abs(o$TStat), n_col_atac - 2)
        o$FDR <- stats::p.adjust(o$Pval, method = "fdr")
        sp_mark("tstat_pval_fdr")
      }

      out <- o[, c("A", "B", "Correlation", "FDR", "VarAssayA", "VarAssayB")]
      colnames(out) <- c("idxATAC", "idxRNA", "Correlation", "FDR", "VarQATAC", "VarQRNA")
      S4Vectors::mcols(peakSet) <- NULL
      names(peakSet) <- NULL
      S4Vectors::metadata(out)$peakSet <- peakSet
      S4Vectors::metadata(out)$geneSet <- geneStart

      # Null Correlations
      if (addEmpiricalPval) {
        ns$.logDiffTime(main = "Computing Background Correlations", t1 = tstart,
                        verbose = verbose, logFile = logFile)
        nullCor <- ns$.getNullCorrelations(seATAC, seRNA, o, 1000)
        out$EmpPval <- 2 * stats::pnorm(-abs((out$Correlation - mean(nullCor[[2]])) / stats::sd(nullCor[[2]])))
        out$EmpFDR <- stats::p.adjust(out$EmpPval, method = "fdr")
      }

      # Permuted Pval
      if (addPermutedPval) {
        message("Performing Permuted P-values similar to Regner et al., 2021")
        p <- o
        o$PermPval <- 0
        for (i in seq_len(nperm)) {
          message("Running Permutation ", i, " of ", nperm)
          pidx <- sample(n_col_atac)
          p$Correlation <- ns$rowCorCpp(as.integer(p$A), as.integer(p$B), groupMatATAC[, pidx, drop = FALSE], groupMatRNA)
          p$TStat <- p$Correlation / sqrt((1 - p$Correlation^2) / (n_col_atac - 2))
          p$Pval <- 2 * stats::pt(-abs(p$TStat), n_col_atac - 2)
          o$PermPval <- o$PermPval + p$Pval
        }
        o$PermPval <- o$PermPval / nperm
        o$PermFDR <- pmin(stats::ecdf(o$PermPval)(o$Pval) / stats::ecdf(o$Pval)(o$Pval), 1)
      }

      # Save Group Matrices
      p2g_dir <- file.path(ArchR::getOutputDirectory(ArchRProj), "Peak2GeneLinks")
      dir.create(p2g_dir, showWarnings = FALSE)
      outATAC <- file.path(p2g_dir, "seATAC-Group-KNN.rds")
      outRNA <- file.path(p2g_dir, "seRNA-Group-KNN.rds")
      if (.az_archr_use_native()) {
        if (!isTRUE(az_archr_exec(7L, list(object = seATAC, file = outATAC)))) {
          ns$.safeSaveRDS(seATAC, outATAC, compress = FALSE)
        }
        if (!isTRUE(az_archr_exec(7L, list(object = seRNA, file = outRNA)))) {
          ns$.safeSaveRDS(seRNA, outRNA, compress = FALSE)
        }
      } else {
        ns$.safeSaveRDS(seATAC, outATAC, compress = FALSE)
        ns$.safeSaveRDS(seRNA, outRNA, compress = FALSE)
      }
      sp_mark("save_rds")

      S4Vectors::metadata(out)$seATAC <- outATAC
      S4Vectors::metadata(out)$seRNA <- outRNA
      S4Vectors::metadata(ArchRProj@peakSet)$Peak2GeneLinks <- out

      ns$.logDiffTime(main = "Completed Peak2Gene Correlations!", t1 = tstart,
                      verbose = verbose, logFile = logFile)
      ns$.endLogging(logFile = logFile)

      ArchRProj
    }

    register_patch(
      name = "archr",
      upstream = "ArchR",
      targets = list(addPeak2GeneLinks = .az_archr_fast_addPeak2GeneLinks),
      smoke = list(
        load = function(task_dir, tier = "small",
                        threads = Sys.getenv("AUTOZYME_THREADS",
                                             Sys.getenv("ZYME_THREADS",
                                                        as.character(max(floor(ArchR::getArchRThreads() / 2), 1))))) {
          input <- readRDS(Sys.getenv("ZYME_DATA_PATH", file.path(task_dir, "data", paste0(tier, ".rds"))))
          work <- tempfile("archr-")
          dir.create(work)
          arrow <- file.path(work, "sample.arrow")
          writeBin(input$arrow, arrow)
          project <- input$project
          project@sampleColData$ArrowFiles <- arrow
          project@projectMetadata$outputDirectory <- work
          stopifnot(
            methods::validObject(project),
            all(c("PeakMatrix", "GeneIntegrationMatrix") %in% ArchR::getAvailableMatrices(project))
          )
          list(project = project, threads = as.integer(threads))
        },
        call = function(ctx) ArchR::addPeak2GeneLinks(ArchRProj = ctx$project, threads = ctx$threads),
        save = function(res, out_dir, ...) {
          links <- S4Vectors::metadata(res@peakSet)$Peak2GeneLinks
          md <- S4Vectors::metadata(links)
          stopifnot(nrow(links) > 0L)
          dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
          result <- as.list(as.data.frame(links))
          result$peakSet <- as.data.frame(md$peakSet)
          result$geneSet <- as.data.frame(md$geneSet)
          for (key in c("seATAC", "seRNA")) {
            se <- readRDS(md[[key]])
            result[[key]] <- as.list(S4Vectors::metadata(se)$KNNList)
            result[[paste0(key, "Ranges")]] <- as.data.frame(SummarizedExperiment::rowRanges(se))
            for (a in SummarizedExperiment::assayNames(se)) {
              result[[a]] <- digest::digest(SummarizedExperiment::assay(se, a), algo = "sha256")
            }
          }
          saveRDS(result, file.path(out_dir, "result.rds"))
        }
      ),
      tested_against = "ArchR 1.0.3"
    )
  }
}
