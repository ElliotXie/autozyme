# AutoZyme Direct-to-Patch module for `bsseq` (hansenlab/bsseq).
# Lifted from autozyme task test_bsseq.
if (requireNamespace("bsseq", quietly = TRUE)) {
  .az_bs_ns <- asNamespace("bsseq")
  .az_bs_orig <- .az_bs_ns$BSmooth
  .az_bs_plogis <- get("plogis", envir = .az_bs_ns, inherits = TRUE)
  .az_bs_expected_formals <- c(
    "BSseq", "ns", "h", "maxGap", "keep.se", "BPPARAM",
    "chunkdim", "level", "verbose"
  )
  .az_bs_compat <- is.function(.az_bs_orig) &&
    identical(names(formals(.az_bs_orig)), .az_bs_expected_formals) &&
    is.function(.az_bs_ns$.getBSseqBackends) &&
    is.function(.az_bs_ns$.areBackendsInMemory) &&
    is.function(.az_bs_ns$.rowTickmarks)

  if (!.az_bs_compat) {
    message("autozyme declined bsseq due to incompatible bsseq::BSmooth signature")
  } else {
    .az_bs_use_native <- function() {
      isNamespaceLoaded("autozyme") &&
        !isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE", unset = "")))
    }

    .az_bs_smooth_block_r <- function(idx, M, Cov, pos, row_starts, row_ends,
                                      n_row_blocks, ns, h) {
      b_row <- ((idx - 1L) %% n_row_blocks) + 1L
      s_col <- ((idx - 1L) %/% n_row_blocks) + 1L
      lo <- row_starts[b_row]
      hi <- row_ends[b_row]
      n_loci <- hi - lo + 1L

      p_blk <- as.numeric(pos[lo:hi])
      m_blk <- M[lo:hi, s_col]
      c_blk <- Cov[lo:hi, s_col]

      # Fall back to locfit formula path if NA present (matches na.omit in model.frame)
      if (anyNA(m_blk) || anyNA(c_blk) || anyNA(p_blk)) {
        sdata <- data.frame(pos = p_blk, M = m_blk, Cov = c_blk)
        sdata[["M"]] <- pmin(pmax(sdata[["M"]], 0.01), pmax(sdata[["Cov"]] - 0.01))
        n_nz <- sum(sdata[["Cov"]] > 0)
        if (n_nz <= ns) return(rep(NA_real_, n_loci))
        nn <- ns / n_nz
        fit <- locfit::locfit(
          M ~ locfit::lp(pos, nn = nn, h = h),
          data = sdata,
          weights = Cov,
          family = "binomial",
          subset = Cov > 0,
          maxk = 10000
        )
        return(locfit:::preplot.locfit(
          object = fit, newdata = sdata["pos"], band = "none"
        )$fit)
      }

      nz <- c_blk > 0
      n_nz <- sum(nz)
      if (n_nz <= ns) {
        return(rep(NA_real_, n_loci))
      }

      m_nz <- as.numeric(m_blk[nz])
      c_nz <- as.numeric(c_blk[nz])
      m_nz <- pmin(pmax(m_nz, 0.01), pmax(c_nz - 0.01))
      p_nz <- p_blk[nz]

      nn <- ns / n_nz
      fit <- tryCatch(
        locfit::locfit.raw(
          x = p_nz,
          y = m_nz,
          weights = c_nz,
          alpha = c(nn, h, 0),
          deg = 2,
          family = "binomial",
          maxk = 200
        ),
        error = function(e) {
          locfit::locfit.raw(
            x = p_nz,
            y = m_nz,
            weights = c_nz,
            alpha = c(nn, h, 0),
            deg = 2,
            family = "binomial",
            maxk = 10000
          )
        }
      )

      # Exact 1D O(N + V) Hermite cubic interpolation over sorted tree vertices.
      if (any(fit$cell$s != 0L)) {
        return(locfit:::preplot.locfit.raw(
          object = fit, newdata = matrix(p_blk, ncol = 1L),
          where = "vect", what = "coef", band = "none"
        )$y)
      }

      xev <- fit$eva$xev
      nv <- length(xev)
      if (nv == 1L) {
        val <- rep(fit$eva$coef[1L, 1L], n_loci)
      } else {
        ord <- order(xev)
        xs <- xev[ord]
        fs <- fit$eva$coef[ord, 1L]
        ds <- fit$eva$coef[ord, 2L]
        if (any(fs < -1e90)) {
          return(locfit:::preplot.locfit.raw(
            object = fit, newdata = matrix(p_blk, ncol = 1L),
            where = "vect", what = "coef", band = "none"
          )$y)
        }
        iv <- findInterval(p_blk, xs, rightmost.closed = TRUE)
        iv[iv < 1L] <- 1L
        iv[iv >= nv] <- nv - 1L
        x0 <- xs[iv]
        z <- xs[iv + 1L] - x0
        zero_z <- (z == 0)
        u <- ifelse(zero_z, 0, (p_blk - x0) / z)
        phi1 <- u * u * (3 - 2 * u)
        phi0 <- 1 - phi1
        phi2 <- u * (1 - u) * (1 - u) * z
        phi3 <- u * u * (u - 1) * z
        if (any(zero_z)) {
          phi0[zero_z] <- 1
          phi1[zero_z] <- 0
          phi2[zero_z] <- 0
          phi3[zero_z] <- 0
        }
        lo_out <- u < 0
        if (any(lo_out)) {
          phi0[lo_out] <- 1
          phi1[lo_out] <- 0
          phi2[lo_out] <- p_blk[lo_out] - x0[lo_out]
          phi3[lo_out] <- 0
        }
        hi_out <- u > 1
        if (any(hi_out)) {
          phi0[hi_out] <- 0
          phi1[hi_out] <- 1
          phi2[hi_out] <- 0
          phi3[hi_out] <- p_blk[hi_out] - xs[iv[hi_out] + 1L]
        }
        val <- phi0 * fs[iv] + phi1 * fs[iv + 1L] +
          phi2 * ds[iv] + phi3 * ds[iv + 1L]
      }

      if (identical(as.integer(fit$mi["pc"]), 1L)) {
        wpc <- fit$eva$pc
        dx <- p_blk - wpc[1L]
        val <- val + wpc[2L] + wpc[3L] * dx + wpc[4L] * (0.5 * dx * dx)
      }
      val
    }
    environment(.az_bs_smooth_block_r) <- baseenv()

    .az_bs_fast_BSmooth <- function(BSseq,
                                    ns = 70,
                                    h = 1000,
                                    maxGap = 10^8,
                                    keep.se = FALSE,
                                    BPPARAM = BiocParallel::bpparam(),
                                    chunkdim = NULL,
                                    level = NULL,
                                    verbose = getOption("verbose")) {
      prof_on <- nzchar(Sys.getenv("ZYME_PROFILE"))
      sp_t <- if (prof_on) proc.time()[["elapsed"]] else 0
      sp_mark <- function(label) {
        if (prof_on) {
          now <- proc.time()[["elapsed"]]
          cat(sprintf("[subprofile] %s: %.4fs\n", label, now - sp_t), file = stderr())
          sp_t <<- now
        }
      }

      use_native <- .az_bs_use_native()
      is_bsseq <- identical(as.character(class(BSseq)), "BSseq") ||
        methods::is(BSseq, "BSseq")
      if (!is_bsseq ||
          !S4Vectors::isTRUEorFALSE(keep.se) ||
          !S4Vectors::isTRUEorFALSE(verbose) ||
          isTRUE(keep.se) ||
          !is.numeric(ns) || length(ns) != 1L || !is.finite(ns) || ns < 1 ||
          !is.numeric(h) || length(h) != 1L || !is.finite(h) || h < 0 ||
          !is.numeric(maxGap) || length(maxGap) != 1L || !is.finite(maxGap) || maxGap < 0) {
        return(.az_bs_orig(
          BSseq = BSseq, ns = ns, h = h, maxGap = maxGap, keep.se = keep.se,
          BPPARAM = BPPARAM, chunkdim = chunkdim, level = level, verbose = verbose
        ))
      }

      gr <- BSseq@rowRanges
      fast_gr <- use_native && identical(as.character(class(gr)), "GRanges")
      if (fast_gr) {
        pos <- gr@ranges@start
        vt <- az_bsseq_exec(2L, list(
          seq_vals = gr@seqnames@values,
          seq_lens = gr@seqnames@lengths,
          str_vals = gr@strand@values,
          str_lens = gr@strand@lengths,
          starts = pos,
          widths = gr@ranges@width,
          max_gap = as.numeric(maxGap)
        ))
        if (!isTRUE(vt$width_ok)) {
          stop("All loci in 'BSseq' must have width == 1.")
        }
        if (!isTRUE(vt$sorted_ok)) {
          stop("'BSseq' must be sorted before smoothing. Use 'sort(BSseq)'.")
        }
        row_tickmarks <- vt$tickmarks
      } else {
        if (!isTRUE(all(BiocGenerics::width(BSseq) == 1L))) {
          stop("All loci in 'BSseq' must have width == 1.")
        }
        if (BiocGenerics::is.unsorted(BSseq)) {
          stop("'BSseq' must be sorted before smoothing. Use 'sort(BSseq)'.")
        }
        pos <- BiocGenerics::start(BSseq)
        row_tickmarks <- .az_bs_ns$.rowTickmarks(BSseq, maxGap)
      }
      sp_mark("validate_tickmarks")

      assays_raw <- if ((identical(as.character(class(BSseq@assays)), "SimpleAssays") ||
                         methods::is(BSseq@assays, "SimpleAssays")) &&
                        is.list(BSseq@assays@data@listData)) {
        BSseq@assays@data@listData
      } else {
        as.list(SummarizedExperiment::assays(BSseq, withDimnames = FALSE))
      }
      M <- assays_raw[["M"]]
      Cov <- assays_raw[["Cov"]]
      if (!is.matrix(M) || !is.matrix(Cov) || nrow(M) == 0L || ncol(M) == 0L ||
          !(typeof(M) %in% c("integer", "double")) ||
          !(typeof(Cov) %in% c("integer", "double"))) {
        return(.az_bs_orig(
          BSseq = BSseq, ns = ns, h = h, maxGap = maxGap, keep.se = keep.se,
          BPPARAM = BPPARAM, chunkdim = chunkdim, level = level, verbose = verbose
        ))
      }
      # Ensure no non-matrix assay backend (e.g. HDF5Array) exists on other slots.
      if (!all(vapply(assays_raw, is.matrix, logical(1L)))) {
        BACKEND <- .az_bs_ns$.getBSseqBackends(BSseq)
        if (!is.null(BACKEND)) {
          return(.az_bs_orig(
            BSseq = BSseq, ns = ns, h = h, maxGap = maxGap, keep.se = keep.se,
            BPPARAM = BPPARAM, chunkdim = chunkdim, level = level, verbose = verbose
          ))
        }
      }

      n_row_blocks <- length(row_tickmarks)
      if (n_row_blocks == 0L) {
        return(.az_bs_orig(
          BSseq = BSseq, ns = ns, h = h, maxGap = maxGap, keep.se = keep.se,
          BPPARAM = BPPARAM, chunkdim = chunkdim, level = level, verbose = verbose
        ))
      }
      row_starts <- c(1L, row_tickmarks[-n_row_blocks] + 1L)
      row_ends <- as.integer(row_tickmarks)
      sp_mark("setup")

      # Guard native C++ solver to standard smoothing windows (ns >= 50, h >= 1000);
      # narrow windows (e.g. ns=5..30 or h < 1000) can produce ill-conditioned local
      # quadratics where locfit's eigen-decomposition differs from fast LDL^T — route
      # them cleanly to the parallel BPPARAM locfit.raw + O(N) Hermite R path (exact to ~1e-13).
      if (use_native && as.numeric(ns) >= 50 && as.numeric(h) >= 1000) {
        bp_cls <- as.character(class(BPPARAM))
        is_serial <- identical(bp_cls, "SerialParam")
        single_machine <- is_serial ||
          identical(bp_cls, "MulticoreParam") ||
          identical(bp_cls, "SnowParam") ||
          isTRUE(tryCatch(.az_bs_ns$.isSingleMachineBackend(BPPARAM), error = function(e) FALSE))
        if (!single_machine) {
          return(.az_bs_orig(
            BSseq = BSseq, ns = ns, h = h, maxGap = maxGap, keep.se = keep.se,
            BPPARAM = BPPARAM, chunkdim = chunkdim, level = level, verbose = verbose
          ))
        }
        n_threads <- 1L
        if (!is_serial) {
          w <- tryCatch(as.integer(BiocParallel::bpnworkers(BPPARAM)), error = function(e) 1L)
          if (length(w) == 1L && !is.na(w) && w >= 1L) n_threads <- w
        }
        res <- az_bsseq_exec(1L, list(
          pos = pos,
          M = M,
          Cov = Cov,
          row_starts = as.integer(row_starts),
          row_ends = row_ends,
          ns = as.numeric(ns),
          h = as.numeric(h),
          n_threads = n_threads,
          profile = prof_on
        ))
        coef <- res$coef
        fb <- res$fallback
        if (length(fb) > 0L) {
          if (length(fb) > 1L && n_threads > 1L) {
            if (methods::is(BPPARAM, "SnowParam") && BiocParallel::bpprogressbar(BPPARAM)) {
              BiocParallel::bptasks(BPPARAM) <- length(fb)
            }
            fb_res <- BiocParallel::bptry(BiocParallel::bplapply(
              X = fb,
              FUN = .az_bs_smooth_block_r,
              M = M,
              Cov = Cov,
              pos = pos,
              row_starts = row_starts,
              row_ends = row_ends,
              n_row_blocks = n_row_blocks,
              ns = ns,
              h = h,
              BPPARAM = BPPARAM
            ))
            if (!all(BiocParallel::bpok(fb_res))) {
              stop(
                "BSmooth() encountered errors: ",
                sum(!BiocParallel::bpok(fb_res)), " of ", length(fb_res),
                " smoothing tasks failed."
              )
            }
            for (k in seq_along(fb)) {
              idx <- fb[[k]]
              b_row <- ((idx - 1L) %% n_row_blocks) + 1L
              s_col <- ((idx - 1L) %/% n_row_blocks) + 1L
              lo <- row_starts[b_row]
              hi <- row_ends[b_row]
              coef[lo:hi, s_col] <- fb_res[[k]]
            }
          } else {
            for (idx in fb) {
              b_row <- ((idx - 1L) %% n_row_blocks) + 1L
              s_col <- ((idx - 1L) %/% n_row_blocks) + 1L
              lo <- row_starts[b_row]
              hi <- row_ends[b_row]
              coef[lo:hi, s_col] <- .az_bs_smooth_block_r(
                idx = idx, M = M, Cov = Cov, pos = pos,
                row_starts = row_starts, row_ends = row_ends,
                n_row_blocks = n_row_blocks, ns = ns, h = h
              )
            }
          }
        }
        sp_mark("native_smooth")
      } else {
        n_tasks <- n_row_blocks * ncol(M)
        if (methods::is(BPPARAM, "SnowParam") && BiocParallel::bpprogressbar(BPPARAM)) {
          BiocParallel::bptasks(BPPARAM) <- n_tasks
        }
        smooth <- BiocParallel::bptry(BiocParallel::bplapply(
          X = seq_len(n_tasks),
          FUN = .az_bs_smooth_block_r,
          M = M,
          Cov = Cov,
          pos = pos,
          row_starts = row_starts,
          row_ends = row_ends,
          n_row_blocks = n_row_blocks,
          ns = ns,
          h = h,
          BPPARAM = BPPARAM
        ))
        if (!all(BiocParallel::bpok(smooth))) {
          stop(
            "BSmooth() encountered errors: ",
            sum(!BiocParallel::bpok(smooth)), " of ", length(smooth),
            " smoothing tasks failed."
          )
        }
        coef <- do.call(c, smooth)
        attr(coef, "dim") <- dim(M)
        sp_mark("r_smooth")
      }

      params_out <- list(
        smoothText = sprintf(
          "BSmooth (ns = %d, h = %d, maxGap = %d)", ns, h, maxGap
        ),
        ns = ns,
        h = h,
        maxGap = maxGap
      )
      if (identical(as.character(class(BSseq)), "BSseq") &&
          identical(as.character(class(BSseq@assays)), "SimpleAssays") &&
          identical(as.character(class(BSseq@assays@data)), "SimpleList") &&
          is.null(BSseq@assays@data@elementMetadata) &&
          length(BSseq@assays@data@metadata) == 0L) {
        out_obj <- BSseq
        na <- BSseq@assays
        nd <- na@data
        nd@listData <- list(M = M, Cov = Cov, coef = coef)
        na@data <- nd
        out_obj@assays <- na
        out_obj@trans <- .az_bs_plogis
        out_obj@parameters <- params_out
      } else {
        assays_list <- c(
          SummarizedExperiment::assays(BSseq, withDimnames = FALSE)[c("M", "Cov")],
          S4Vectors::SimpleList(coef = coef)
        )
        out_obj <- BiocGenerics:::replaceSlots(
          object = BSseq,
          assays = SummarizedExperiment::Assays(assays_list),
          trans = .az_bs_plogis,
          parameters = params_out,
          check = FALSE
        )
      }
      sp_mark("assemble")
      out_obj
    }

    register_patch(
      name = "bsseq",
      upstream = "bsseq",
      targets = list(BSmooth = .az_bs_fast_BSmooth),
      smoke = list(
        load = function(task_dir, tier = "small", threads = 1L) {
          path <- file.path(task_dir, "data", paste0(tier, ".rds"))
          if (!file.exists(path)) {
            zp <- Sys.getenv("ZYME_DATA_PATH", "")
            if (nzchar(zp) && file.exists(zp)) path <- zp
          }
          t_int <- suppressWarnings(as.integer(threads))
          if (length(t_int) != 1L || is.na(t_int) || t_int < 1L) t_int <- 1L
          param <- if (t_int <= 1L) {
            BiocParallel::SerialParam()
          } else {
            BiocParallel::MulticoreParam(workers = t_int)
          }
          list(obj = readRDS(path), param = param)
        },
        call = function(ctx) bsseq::BSmooth(ctx$obj, BPPARAM = ctx$param),
        save = function(res, out_dir, ...) {
          dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
          saveRDS(res, file.path(out_dir, "result.rds"), compress = FALSE)
        }
      ),
      tested_against = "bsseq 1.50.0"
    )
  }
}
