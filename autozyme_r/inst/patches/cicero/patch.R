# AutoZyme Direct-to-Patch module for `cicero` (cole-trapnell-lab/cicero-release).
# Lifted from autozyme task test_cicero.
if (requireNamespace("cicero", quietly = TRUE)) {
  .az_cic_ns <- asNamespace("cicero")
  .az_cic_orig <- .az_cic_ns$run_cicero
  .az_cic_gen_windows <- .az_cic_ns$generate_windows
  .az_cic_expected_formals <- c("cds", "genomic_coords", "window", "silent", "sample_num")

  .az_cic_compat <- is.function(.az_cic_orig) &&
    identical(names(formals(.az_cic_orig)), .az_cic_expected_formals) &&
    is.function(.az_cic_gen_windows)

  if (!.az_cic_compat) {
    message("autozyme declined cicero due to incompatible cicero::run_cicero signature")
  } else {
    .az_cic_glasso_sym <- NULL
    .az_cic_get_glasso_sym <- function() {
      if (!is.null(.az_cic_glasso_sym)) return(.az_cic_glasso_sym)
      if (requireNamespace("glasso", quietly = TRUE)) {
        sym <- tryCatch(
          getNativeSymbolInfo("glasso", PACKAGE = "glasso"),
          error = function(e) NULL
        )
        if (!is.null(sym)) .az_cic_glasso_sym <<- sym
      }
      .az_cic_glasso_sym
    }

    .az_cic_glasso_fortran <- function(cov_mat, rho_mat, p) {
      sym <- .az_cic_get_glasso_sym()
      if (is.null(sym)) {
        gl <- glasso::glasso(cov_mat, rho_mat)
        return(list(w = gl$w, wi = gl$wi))
      }
      n_int <- as.integer(p)
      ww <- matrix(0.0, n_int, n_int)
      xx <- matrix(0.0, n_int, n_int)
      res <- .Fortran(
        sym,
        n_int,
        cov_mat,
        rho_mat,
        0L,
        0L,
        0L,
        1L,
        1e-4,
        maxit = 10000L,
        ww = ww,
        xx = xx,
        niter = integer(1L),
        del = double(1L),
        ierr = integer(1L)
      )
      if (res$ierr != 0L) stop("memory allocation error")
      list(w = matrix(res$ww, n_int, n_int), wi = matrix(res$xx, n_int, n_int))
    }

    .az_cic_build_chr_index <- function(chr, bp1, bp2) {
      by_chr <- split(seq_along(chr), chr)
      idx_map <- vector("list", length(by_chr))
      names(idx_map) <- names(by_chr)
      for (nm in names(by_chr)) {
        ids <- by_chr[[nm]]
        b1 <- bp1[ids]
        b2 <- bp2[ids]
        o1 <- order(b1)
        o2 <- order(b2)
        idx_map[[nm]] <- list(
          s_bp1 = b1[o1],
          s_id1 = ids[o1],
          s_bp2 = b2[o2],
          s_id2 = ids[o2]
        )
      }
      idx_map
    }

    .az_cic_window_peaks <- function(entry, st, en) {
      if (is.null(entry)) return(integer(0L))
      s1 <- entry$s_bp1
      lo1 <- findInterval(st, s1) + 1L
      hi1 <- findInterval(en, s1, left.open = TRUE)
      a <- if (lo1 <= hi1) entry$s_id1[lo1:hi1] else integer(0L)

      s2 <- entry$s_bp2
      lo2 <- findInterval(st, s2) + 1L
      hi2 <- findInterval(en, s2, left.open = TRUE)
      b <- if (lo2 <= hi2) entry$s_id2[lo2:hi2] else integer(0L)

      if (length(a) == 0L) {
        if (length(b) == 0L) return(integer(0L))
        return(sort.int(b))
      }
      if (length(b) == 0L) return(sort.int(a))
      sort.int(unique(c(a, b)))
    }

    .az_cic_window_cov <- function(ex, idx, n_agg, has_na, is_dense_dbl) {
      if (is_dense_dbl && !has_na && n_agg > 1L) {
        vals <- ex[idx, , drop = FALSE]
        vc <- vals - rowMeans(vals)
        cm <- tcrossprod(vc) / (n_agg - 1.0)
      } else {
        vals <- as.matrix(ex[idx, , drop = FALSE])
        cm <- stats::cov(t(vals))
      }
      diag(cm) <- diag(cm) + 1e-4
      cm
    }

    .az_cic_find_dist_param_r <- function(dist_mat, cov_mat, maxit, s,
                                          distance_constraint,
                                          distance_parameter_convergence) {
      long_mask <- dist_mat > distance_constraint
      big_entries <- sum(long_mask)
      if (big_entries < 2L) return("No long edges")

      p <- nrow(dist_mat)
      p2 <- p * p
      base_rho <- 1.0 - (1000.0 / dist_mat)^s
      base_rho[!is.finite(base_rho) | base_rho < 0.0] <- 0.0
      storage.mode(base_rho) <- "double"
      storage.mode(cov_mat) <- "double"

      found <- FALSE
      starting_max <- 2.0
      distance_parameter <- 2.0
      distance_parameter_max <- 2.0
      distance_parameter_min <- 0.0
      it <- 0L
      while (!found && it < maxit) {
        rho <- base_rho * distance_parameter
        gl <- .az_cic_glasso_fortran(cov_mat, rho, p)
        wi <- gl$wi
        longs_zero <- !(((sum(wi[long_mask] != 0.0) / big_entries) > 0.05) ||
                          ((sum(wi == 0.0) / p2) < 0.2))
        if (!longs_zero || (distance_parameter == 0.0)) {
          distance_parameter_min <- distance_parameter
        } else {
          distance_parameter_max <- distance_parameter
        }
        new_distance_parameter <- (distance_parameter_min + distance_parameter_max) / 2.0
        if (new_distance_parameter == starting_max) {
          new_distance_parameter <- 2.0 * starting_max
          starting_max <- new_distance_parameter
        }
        if (distance_parameter_convergence > abs(distance_parameter - new_distance_parameter)) {
          found <- TRUE
        } else {
          distance_parameter <- new_distance_parameter
        }
        it <- it + 1L
      }
      if (maxit == it) warning("maximum iterations hit")
      distance_parameter
    }

    .az_cic_run_r <- function(cds, genomic_coords, window, silent, sample_num) {
      # Preserve upstream input assertions
      assertthat::assert_that(methods::is(cds, "CellDataSet"))
      assertthat::assert_that(is.logical(silent))
      assertthat::assert_that(assertthat::is.number(window))
      assertthat::assert_that(assertthat::is.count(sample_num))
      if (!is.data.frame(genomic_coords)) {
        assertthat::is.readable(genomic_coords)
      }

      if (!silent) print("Starting Cicero")
      if (!silent) print("Calculating distance_parameter value")

      distance_constraint <- 250000
      assertthat::assert_that(distance_constraint < window)

      ex <- Biobase::exprs(cds)
      fd <- Biobase::fData(cds)
      peak_names <- rownames(ex)
      if (is.null(peak_names)) peak_names <- rownames(fd)
      n_peaks <- nrow(ex)
      n_agg <- ncol(ex)

      # Guard unusual peak names lacking digits (upstream melt uses patterns("[0-9]"))
      if (n_peaks == 0L || n_agg < 2L || !all(grepl("[0-9]", peak_names)) ||
          is.null(fd$chr) || anyNA(fd$chr)) {
        return(.az_cic_orig(
          cds = cds, genomic_coords = genomic_coords,
          window = window, silent = silent, sample_num = sample_num
        ))
      }

      is_dense_dbl <- is.matrix(ex) && is.double(ex)
      has_na <- if (is_dense_dbl) anyNA(ex) else TRUE

      chr <- gsub("chr", "", fd$chr)
      bp1 <- as.numeric(as.character(fd$bp1))
      bp2 <- as.numeric(as.character(fd$bp2))
      if (length(bp1) != n_peaks || length(bp2) != n_peaks || anyNA(bp1) || anyNA(bp2)) {
        return(.az_cic_orig(
          cds = cds, genomic_coords = genomic_coords,
          window = window, silent = silent, sample_num = sample_num
        ))
      }
      mean_bp <- (bp1 + bp2) / 2.0

      grs <- .az_cic_gen_windows(window, genomic_coords)
      n_win <- length(grs)
      w_chr <- gsub("chr", "", as.character(GenomicRanges::seqnames(grs)))
      w_st <- as.numeric(GenomicRanges::start(grs))
      w_en <- as.numeric(GenomicRanges::end(grs))

      chr_index <- .az_cic_build_chr_index(chr, bp1, bp2)

      # Stage 1: estimate_distance_parameter (exact RNG order preserved)
      s_pow <- 0.75
      maxit <- 100L
      max_elements <- 200L
      max_sample_windows <- 500L
      distance_constraint <- 250000
      distance_parameter_convergence <- 1e-22

      win_cache <- vector("list", n_win)
      distance_parameters <- numeric(sample_num)
      distance_parameters_calced <- 0L
      it <- 0L
      while (sample_num > distance_parameters_calced && it < max_sample_windows) {
        it <- it + 1L
        win <- sample(seq_len(n_win), 1L)
        idx <- win_cache[[win]]
        if (is.null(idx)) {
          idx <- .az_cic_window_peaks(chr_index[[w_chr[win]]], w_st[win], w_en[win])
          win_cache[[win]] <- idx
        }
        p <- length(idx)
        if (p <= 1L || p > max_elements) next
        dist_mat <- as.matrix(stats::dist(mean_bp[idx]))
        if (sum(dist_mat > distance_constraint) < 2L) next
        cov_mat <- .az_cic_window_cov(ex, idx, n_agg, has_na, is_dense_dbl)
        dp <- .az_cic_find_dist_param_r(
          dist_mat, cov_mat, maxit, s_pow,
          distance_constraint, distance_parameter_convergence
        )
        if (!is.numeric(dp)) next
        distance_parameters_calced <- distance_parameters_calced + 1L
        distance_parameters[distance_parameters_calced] <- dp
      }
      if (distance_parameters_calced < sample_num) {
        warning(paste0(
          "Could not calculate sample_num distance_parameters (",
          distance_parameters_calced, " were calculated) - see ",
          "documentation details"
        ))
      }
      if (distance_parameters_calced == 0L) {
        stop("No distance_parameters calculated")
      }
      mean_distance_parameter <- mean(distance_parameters[seq_len(distance_parameters_calced)])

      if (!silent) print("Running models")

      # Stage 2: generate_cicero_models + Stage 3: assemble_connections
      n_valid <- 0L
      n_le1 <- 0L
      n_gtmax <- 0L
      win_peaks_list <- vector("list", n_win)
      win_cor_list <- vector("list", n_win)
      seen_flag <- logical(n_peaks)
      seen_order <- integer(n_peaks)
      n_seen <- 0L
      total_pairs <- 0L

      for (w in seq_len(n_win)) {
        idx <- win_cache[[w]]
        if (is.null(idx)) {
          idx <- .az_cic_window_peaks(chr_index[[w_chr[w]]], w_st[w], w_en[w])
        }
        p <- length(idx)
        if (p <= 1L) {
          n_le1 <- n_le1 + 1L
          next
        }
        if (p > max_elements) {
          n_gtmax <- n_gtmax + 1L
          next
        }
        n_valid <- n_valid + 1L
        for (k in seq_len(p)) {
          pk <- idx[k]
          if (!seen_flag[pk]) {
            seen_flag[pk] <- TRUE
            n_seen <- n_seen + 1L
            seen_order[n_seen] <- pk
          }
        }
        dist_mat <- as.matrix(stats::dist(mean_bp[idx]))
        rho_mat <- (1.0 - (1000.0 / dist_mat)^s_pow) * mean_distance_parameter
        rho_mat[!is.finite(rho_mat) | rho_mat < 0.0] <- 0.0
        storage.mode(rho_mat) <- "double"

        cov_mat <- .az_cic_window_cov(ex, idx, n_agg, has_na, is_dense_dbl)
        gl <- .az_cic_glasso_fortran(cov_mat, rho_mat, p)
        ww <- gl$w
        inv_sd <- 1.0 / sqrt(diag(ww))
        cm <- ww * tcrossprod(inv_sd)
        diag(cm) <- 1.0

        win_peaks_list[[n_valid]] <- idx
        win_cor_list[[n_valid]] <- cm
        total_pairs <- total_pairs + p * (p - 1L)
      }

      if (!silent) {
        print("Assembling connections")
        print(paste("Successful cicero models: ", n_valid))
        print("Other models: ")
        other_vec <- c(
          rep("Zero or one element in range", n_le1),
          rep("Too many elements in range", n_gtmax)
        )
        print(table(other_vec))
        print("Models with errors:  0")
      }

      if (n_valid == 0L || total_pairs == 0L) {
        out <- data.frame(
          Peak1 = character(0L),
          Peak2 = factor(character(0L)),
          coaccess = numeric(0L),
          stringsAsFactors = FALSE
        )
        if (!silent) print("Done")
        return(out)
      }

      seen_order <- seen_order[seq_len(n_seen)]
      peak2_levels <- peak_names[seen_order]
      fcode_of <- integer(n_peaks)
      fcode_of[seen_order] <- seq_len(n_seen)

      # Exact C-locale (data.table::setkey) rank of active Peak1 names
      dt_names <- data.table::data.table(name = peak2_levels, id = seen_order)
      data.table::setkeyv(dt_names, "name")
      rank_of <- integer(n_peaks)
      rank_of[dt_names$id] <- seq_len(n_seen)
      id_by_rank <- dt_names$id

      # Pack directed off-diagonal pairs (r1, fc2, val)
      r1_all <- integer(total_pairs)
      fc2_all <- integer(total_pairs)
      val_all <- numeric(total_pairs)
      pos <- 0L
      for (m in seq_len(n_valid)) {
        idx <- win_peaks_list[[m]]
        cm <- win_cor_list[[m]]
        p <- length(idx)
        rk <- rank_of[idx]
        fc <- fcode_of[idx]
        off_idx <- which(row(cm) != col(cm))
        np <- length(off_idx)
        rng <- (pos + 1L):(pos + np)
        r1_all[rng] <- rep(rk, times = p)[off_idx]
        fc2_all[rng] <- rep(fc, each = p)[off_idx]
        val_all[rng] <- cm[off_idx]
        pos <- pos + np
      }

      dt <- data.table::data.table(r1 = r1_all, fc2 = fc2_all, val = val_all)
      data.table::setorderv(dt, c("r1", "fc2"))

      agg <- dt[, list(
        coaccess = mean(val),
        mn = min(val),
        mx = max(val)
      ), by = list(r1, fc2)]
      co <- agg$coaccess
      conflict <- (agg$mn < 0.0) & (agg$mx > 0.0)
      if (any(conflict)) co[conflict] <- NA_real_

      r1_u <- agg$r1
      fc2_u <- agg$fc2
      self_fc <- fcode_of[id_by_rank[r1_u]]
      # Pre-filter row index: every peak r1 had 1 diagonal row (r1, self_fc) before
      # cors_rec[Peak1 != Peak2, ]. Row i has (r1_u - 1) prior peaks' diagonals plus
      # 1 if fc2_u > self_fc.
      rn <- seq_along(r1_u) + (r1_u - 1L) + as.integer(fc2_u > self_fc)

      p2_fac <- fc2_u
      attr(p2_fac, "levels") <- peak2_levels
      class(p2_fac) <- "factor"

      out <- structure(
        list(
          Peak1 = peak_names[id_by_rank[r1_u]],
          Peak2 = p2_fac,
          coaccess = co
        ),
        names = c("Peak1", "Peak2", "coaccess"),
        row.names = rn,
        class = "data.frame"
      )

      if (!silent) print("Done")
      out
    }

    .az_cic_use_native <- function() {
      isNamespaceLoaded("autozyme") &&
        !isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE", unset = "")))
    }

    .az_cic_n_threads <- function() {
      raw <- Sys.getenv("ZYME_THREADS", unset = "")
      if (!nzchar(raw)) raw <- Sys.getenv("AUTOZYME_THREADS", unset = "")
      if (nzchar(raw)) {
        n <- suppressWarnings(as.integer(raw))
        if (!is.na(n) && n >= 1L) return(n)
      }
      if (isNamespaceLoaded("autozyme") &&
          exists("auto_threads", envir = asNamespace("autozyme"), inherits = FALSE)) {
        return(as.integer(auto_threads()))
      }
      1L
    }

    .az_cic_generate_windows_fast <- function(window, genomic_coords) {
      if (!is.data.frame(genomic_coords)) {
        chr_maxes <- utils::read.table(genomic_coords)
      } else {
        chr_maxes <- genomic_coords
      }
      v1 <- chr_maxes[[1L]]
      v2 <- as.numeric(chr_maxes[[2L]])
      v1_chr <- as.character(v1)
      # Preserve exact plyr::ddply(chr_maxes, .(V1), ...) chromosome ordering
      if (is.factor(v1)) {
        lvls <- levels(v1)
        u_chr <- lvls[lvls %in% v1_chr]
      } else {
        # read.table can infer integer labels. Sort before converting to lookup keys.
        u_chr <- as.character(sort(unique(v1)))
      }
      first_idx <- match(u_chr, v1_chr)
      chr_lens <- v2[first_idx]
      step <- window / 2.0
      n_chr <- length(u_chr)
      starts_list <- vector("list", n_chr)
      counts <- integer(n_chr)
      for (i in seq_len(n_chr)) {
        r <- seq(from = 1, to = chr_lens[i], by = step)
        starts_list[[i]] <- r
        counts[i] <- length(r)
      }
      w_st_raw <- as.double(unlist(starts_list, use.names = FALSE))
      w_en_raw <- w_st_raw + (window - 1.0)
      # Match upstream IRanges::IRanges(start, end) integer truncation (e.g. odd windows)
      w_st_int <- suppressWarnings(as.integer(w_st_raw))
      w_en_int <- suppressWarnings(as.integer(w_en_raw))
      if (anyNA(w_st_int) || anyNA(w_en_int)) {
        return(NULL)
      }
      w_st <- as.double(w_st_int)
      w_en <- as.double(w_en_int)
      w_chr_id <- rep.int(seq_len(n_chr), counts)
      list(u_chr = u_chr, w_chr_id = w_chr_id, w_st = w_st, w_en = w_en)
    }

    .az_cic_run_native <- function(cds, genomic_coords, window, silent, sample_num) {
      assertthat::assert_that(methods::is(cds, "CellDataSet"))
      assertthat::assert_that(is.logical(silent))
      assertthat::assert_that(assertthat::is.number(window))
      assertthat::assert_that(assertthat::is.count(sample_num))
      if (!is.data.frame(genomic_coords)) {
        assertthat::is.readable(genomic_coords)
      }

      if (!silent) print("Starting Cicero")
      if (!silent) print("Calculating distance_parameter value")

      distance_constraint <- 250000
      assertthat::assert_that(distance_constraint < window)

      ex <- Biobase::exprs(cds)
      fd <- Biobase::fData(cds)
      peak_names <- rownames(ex)
      if (is.null(peak_names)) peak_names <- rownames(fd)
      n_peaks <- nrow(ex)
      n_agg <- ncol(ex)

      if (n_peaks == 0L || n_agg < 2L) {
        return(.az_cic_orig(
          cds = cds, genomic_coords = genomic_coords,
          window = window, silent = silent, sample_num = sample_num
        ))
      }

      if (!is.matrix(ex) || !is.double(ex)) {
        return(.az_cic_run_r(cds, genomic_coords, window, silent, sample_num))
      }

      bp1_raw <- fd$bp1
      bp2_raw <- fd$bp2
      # Guard S3/S4 classed vectors (e.g. bit64::integer64 backed by double)
      bp1 <- if (!is.object(bp1_raw) && is.double(bp1_raw)) {
        bp1_raw
      } else if (!is.object(bp1_raw) && is.integer(bp1_raw)) {
        as.double(bp1_raw)
      } else {
        as.numeric(as.character(bp1_raw))
      }
      bp2 <- if (!is.object(bp2_raw) && is.double(bp2_raw)) {
        bp2_raw
      } else if (!is.object(bp2_raw) && is.integer(bp2_raw)) {
        as.double(bp2_raw)
      } else {
        as.numeric(as.character(bp2_raw))
      }

      if (length(bp1) != n_peaks || length(bp2) != n_peaks) {
        return(.az_cic_orig(
          cds = cds, genomic_coords = genomic_coords,
          window = window, silent = silent, sample_num = sample_num
        ))
      }

      wf <- .az_cic_generate_windows_fast(window, genomic_coords)
      if (is.null(wf)) {
        return(.az_cic_orig(
          cds = cds, genomic_coords = genomic_coords,
          window = window, silent = silent, sample_num = sample_num
        ))
      }
      u_chr <- wf$u_chr
      w_chr_id <- wf$w_chr_id
      w_st <- wf$w_st
      w_en <- wf$w_en
      n_win <- length(w_chr_id)

      s_pow <- 0.75
      maxit <- 100L
      max_elements <- 200L
      max_sample_windows <- 500L
      distance_parameter_convergence <- 1e-22

      idx_res <- az_cicero_exec(1L, list(
        chr = fd$chr,
        u_chr = u_chr,
        peak_names = peak_names,
        bp1 = bp1,
        bp2 = bp2,
        w_chr_id = w_chr_id,
        w_st = w_st,
        w_en = w_en,
        max_elements = max_elements,
        distance_constraint = as.double(distance_constraint)
      ))
      if (isTRUE(idx_res$fallback)) {
        return(.az_cic_orig(
          cds = cds, genomic_coords = genomic_coords,
          window = window, silent = silent, sample_num = sample_num
        ))
      }

      mean_bp <- idx_res$mean_bp
      win_ptr <- idx_res$win_ptr
      win_peaks <- idx_res$win_peaks
      win_status <- idx_res$win_status
      win_has_long <- idx_res$win_has_long

      # Replay sampling on non-finite input or a solver iteration limit.
      has_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
      saved_seed <- if (has_seed) get(".Random.seed", envir = .GlobalEnv, inherits = FALSE) else NULL

      # Stage 1: Exact RNG sampling sequence
      sampled_wins <- integer(sample_num)
      n_sampled <- 0L
      it <- 0L
      while (sample_num > n_sampled && it < max_sample_windows) {
        it <- it + 1L
        win <- sample(seq_len(n_win), 1L)
        if (win_status[win] != 1L || !win_has_long[win]) next
        n_sampled <- n_sampled + 1L
        sampled_wins[n_sampled] <- win
      }
      if (n_sampled < sample_num) {
        warning(paste0(
          "Could not calculate sample_num distance_parameters (",
          n_sampled, " were calculated) - see ",
          "documentation details"
        ))
      }
      if (n_sampled == 0L) {
        stop("No distance_parameters calculated")
      }
      sampled_wins <- sampled_wins[seq_len(n_sampled)]
      valid_wins <- which(win_status == 1L)
      n_valid <- length(valid_wins)

      if (n_valid == 0L) {
        if (!silent) {
          n_le1 <- sum(win_status == 0L)
          n_gtmax <- sum(win_status == 2L)
          print("Running models")
          print("Assembling connections")
          print("Successful cicero models:  0")
          print("Other models: ")
          other_vec <- c(
            rep("Zero or one element in range", n_le1),
            rep("Too many elements in range", n_gtmax)
          )
          print(table(other_vec))
          print("Models with errors:  0")
          print("Done")
        }
        return(data.frame(
          Peak1 = character(0L),
          Peak2 = factor(character(0L)),
          coaccess = numeric(0L),
          stringsAsFactors = FALSE
        ))
      }

      res <- az_cicero_exec(4L, list(
        exprs = ex,
        mean_bp = mean_bp,
        win_ptr = win_ptr,
        win_peaks = win_peaks,
        w_chr_id = w_chr_id,
        sampled_wins = sampled_wins,
        valid_wins = valid_wins,
        peak_names = peak_names,
        s_pow = as.double(s_pow),
        dp_maxit = as.integer(maxit),
        distance_constraint = as.double(distance_constraint),
        distance_parameter_convergence = as.double(distance_parameter_convergence),
        glasso_thr = 1e-4,
        glasso_maxit = 10000L,
        n_threads = .az_cic_n_threads()
      ))

      if (isTRUE(res$has_na) || isTRUE(res$solver_failed)) {
        if (has_seed) {
          assign(".Random.seed", saved_seed, envir = .GlobalEnv)
        } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
          rm(".Random.seed", envir = .GlobalEnv)
        }
        return(.az_cic_orig(cds, genomic_coords, window, silent, sample_num))
      }

      if (res$maxit_warnings > 0L) {
        for (wi in seq_len(res$maxit_warnings)) warning("maximum iterations hit")
      }

      if (!silent) {
        n_le1 <- sum(win_status == 0L)
        n_gtmax <- sum(win_status == 2L)
        print("Running models")
        print("Assembling connections")
        print(paste("Successful cicero models: ", n_valid))
        print("Other models: ")
        other_vec <- c(
          rep("Zero or one element in range", n_le1),
          rep("Too many elements in range", n_gtmax)
        )
        print(table(other_vec))
        print("Models with errors:  0")
        print("Done")
      }

      res$df
    }

    .az_cicero_run_cicero <- function(cds,
                                      genomic_coords,
                                      window = 500000,
                                      silent = FALSE,
                                      sample_num = 100) {
      # The Monocle 3 fork has identical formals but accepts cell_data_set.
      if (!methods::is(cds, "CellDataSet")) {
        return(.az_cic_orig(cds, genomic_coords, window, silent, sample_num))
      }
      if (.az_cic_use_native()) {
        return(.az_cic_run_native(cds, genomic_coords, window, silent, sample_num))
      }
      .az_cic_run_r(cds, genomic_coords, window, silent, sample_num)
    }

    register_patch(
      name = "cicero",
      upstream = "cicero",
      targets = list(run_cicero = .az_cicero_run_cicero),
      tested_against = "cicero 1.29.2"
    )
  }
}
