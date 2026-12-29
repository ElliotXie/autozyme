// AutoZyme native kernel for FigR::runGenePeakcorr.
// Exact sparse Spearman rank correlation, on-the-fly column centering,
// filter-before-background, and exact two-pass Z-test significance.

#include <Rcpp.h>
#include <Rmath.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#ifndef _WIN32
#include <pthread.h>
#include <unistd.h>
#endif
#endif

namespace {

#ifdef _OPENMP
#ifndef _WIN32
static volatile int g_figr_forked = 0;
static pid_t g_figr_init_pid = 0;

static void figr_atfork_child(void) {
  g_figr_forked = 1;
}

__attribute__((constructor))
static void figr_register_atfork(void) {
  g_figr_init_pid = getpid();
  pthread_atfork(nullptr, nullptr, figr_atfork_child);
}

static inline int figr_safe_threads(int req) {
  if (req <= 1) return 1;
  if (g_figr_forked) return 1;
  if (g_figr_init_pid != 0 && getpid() != g_figr_init_pid) {
    g_figr_forked = 1;
    return 1;
  }
  const int max_procs = omp_get_num_procs();
  return (max_procs > 0 && req > max_procs) ? max_procs : req;
}
#else
static inline int figr_safe_threads(int req) {
  if (req <= 1) return 1;
  const int max_procs = omp_get_num_procs();
  return (max_procs > 0 && req > max_procs) ? max_procs : req;
}
#endif
#else
static inline int figr_safe_threads(int) {
  return 1;
}
#endif

struct ValIdx {
  double v;
  int idx;
};

struct BitsIdx {
  uint64_t b;
  int idx;
};

static inline uint64_t double_to_u64(double v) {
  uint64_t u;
  std::memcpy(&u, &v, 8);
  return u;
}

static inline void sort_val_idx(ValIdx* a, int n) {
  if (n <= 32) {
    for (int i = 1; i < n; ++i) {
      const ValIdx key = a[i];
      int j = i - 1;
      while (j >= 0 && a[j].v > key.v) {
        a[j + 1] = a[j];
        --j;
      }
      a[j + 1] = key;
    }
  } else {
    std::sort(a, a + n, [](const ValIdx& x, const ValIdx& y) {
      return x.v < y.v;
    });
  }
}

static inline void sort_bits_idx_small(BitsIdx* a, int n) {
  if (n <= 32) {
    for (int i = 1; i < n; ++i) {
      const BitsIdx key = a[i];
      int j = i - 1;
      while (j >= 0 && a[j].b > key.b) {
        a[j + 1] = a[j];
        --j;
      }
      a[j + 1] = key;
    }
  } else {
    std::sort(a, a + n, [](const BitsIdx& x, const BitsIdx& y) {
      return x.b < y.b;
    });
  }
}

struct SparseRankScratch {
  std::vector<BitsIdx> in;
  std::vector<BitsIdx> out;
  std::vector<double> deltas;
  std::vector<ValIdx> fallback_buf;
  void reserve(size_t n) {
    in.reserve(n);
    out.reserve(n);
    deltas.reserve(n);
  }
};

// Compute unit-normalized centered average ranks for a dense vector of length n.
// Returns true if zero-variance (constant).
static bool rank_dense_unit(const double* src, int n, double* dst, std::vector<ValIdx>& buf) {
  buf.resize(n);
  for (int i = 0; i < n; ++i) {
    buf[i].v = src[i];
    buf[i].idx = i;
  }
  sort_val_idx(buf.data(), n);

  const double mean_r = 0.5 * static_cast<double>(n + 1);
  double ss = 0.0;
  int i = 0;
  while (i < n) {
    int j = i + 1;
    const double v0 = buf[i].v;
    while (j < n && buf[j].v == v0) ++j;
    const double rc = 0.5 * static_cast<double>(i + 1 + j) - mean_r;
    ss += static_cast<double>(j - i) * rc * rc;
    for (int t = i; t < j; ++t) {
      dst[buf[t].idx] = rc;
    }
    i = j;
  }
  if (!(ss > 0.0) || !std::isfinite(ss)) {
    std::fill(dst, dst + n, 0.0);
    return true;
  }
  const double inv_norm = 1.0 / std::sqrt(ss);
  for (int t = 0; t < n; ++t) {
    dst[t] *= inv_norm;
  }
  return false;
}

// General fallback sparse ranker (handles negative values or explicit zeros)
static bool rank_sparse_unit_general_inplace(double* vals, int k, int n_cells, std::vector<ValIdx>& buf) {
  if (k <= 0) return true;
  const int z_imp = n_cells - k;
  const double mean_r = 0.5 * static_cast<double>(n_cells + 1);

  buf.resize(k);
  for (int t = 0; t < k; ++t) {
    buf[t].v = vals[t];
    buf[t].idx = t;
  }
  sort_val_idx(buf.data(), k);

  int n_neg = 0;
  while (n_neg < k && buf[n_neg].v < 0.0) ++n_neg;
  int n_ez = 0;
  while (n_neg + n_ez < k && buf[n_neg + n_ez].v == 0.0) ++n_ez;
  const int z_tot = z_imp + n_ez;
  const double r0 = static_cast<double>(n_neg) + 0.5 * static_cast<double>(1 + z_tot);
  const double r0_c = r0 - mean_r;
  double ss = static_cast<double>(z_tot) * r0_c * r0_c;

  int i = 0;
  while (i < n_neg) {
    int j = i + 1;
    const double v0 = buf[i].v;
    while (j < n_neg && buf[j].v == v0) ++j;
    const double r_avg = 0.5 * static_cast<double>(i + 1 + j);
    const double rc = r_avg - mean_r;
    const double delta = (z_tot > 0) ? (r_avg - r0) : rc;
    ss += static_cast<double>(j - i) * rc * rc;
    for (int t = i; t < j; ++t) vals[buf[t].idx] = delta;
    i = j;
  }
  for (int t = n_neg; t < n_neg + n_ez; ++t) {
    vals[buf[t].idx] = 0.0;
  }
  i = n_neg + n_ez;
  const int pos_offset = z_imp;
  while (i < k) {
    int j = i + 1;
    const double v0 = buf[i].v;
    while (j < k && buf[j].v == v0) ++j;
    const double r_avg = static_cast<double>(pos_offset) + 0.5 * static_cast<double>(i + 1 + j);
    const double rc = r_avg - mean_r;
    const double delta = (z_tot > 0) ? (r_avg - r0) : rc;
    ss += static_cast<double>(j - i) * rc * rc;
    for (int t = i; t < j; ++t) vals[buf[t].idx] = delta;
    i = j;
  }

  if (!(ss > 0.0) || !std::isfinite(ss)) {
    std::fill(vals, vals + k, 0.0);
    return true;
  }
  const double inv_norm = 1.0 / std::sqrt(ss);
  for (int t = 0; t < k; ++t) {
    vals[t] *= inv_norm;
  }
  return false;
}

// Fast exact MSB-radix-bucketed uint64_t sparse ranker (0-ULP bit-identical to std::sort).
// For positive finite doubles, IEEE-754 uint64_t bit order is strictly monotonic;
// bucketing on top 14 bits (bits 62..49 = exponent + 3 mantissa bits) splits typical
// scATAC peak rows into ~30-60 tiny buckets (avg size ~2) with zero branch mispredictions.
static bool rank_sparse_unit_fast_inplace(double* vals, int k, int n_cells, SparseRankScratch& sc) {
  if (k <= 0) return true;
  const int z_imp = n_cells - k;
  const double mean_r = 0.5 * static_cast<double>(n_cells + 1);

  sc.in.resize(k);
  BitsIdx* inp = sc.in.data();
  uint32_t min_top = 0xFFFFFFFFu;
  uint32_t max_top = 0u;
  for (int t = 0; t < k; ++t) {
    const double v = vals[t];
    if (!(v > 0.0)) {
      return rank_sparse_unit_general_inplace(vals, k, n_cells, sc.fallback_buf);
    }
    const uint64_t ub = double_to_u64(v);
    inp[t].b = ub;
    inp[t].idx = t;
    const uint32_t top = static_cast<uint32_t>(ub >> 49);
    if (top < min_top) min_top = top;
    if (top > max_top) max_top = top;
  }

  const BitsIdx* sorted = inp;
  if (k <= 32) {
    sort_bits_idx_small(inp, k);
  } else {
    const uint32_t span = (max_top - min_top) + 1u;
    if (span <= 256u) {
      int cnt[256];
      int off[257];
      std::memset(cnt, 0, span * sizeof(int));
      for (int t = 0; t < k; ++t) {
        cnt[static_cast<uint32_t>(inp[t].b >> 49) - min_top]++;
      }
      int acc = 0;
      for (uint32_t b = 0; b < span; ++b) {
        off[b] = acc;
        acc += cnt[b];
      }
      off[span] = acc;
      sc.out.resize(k);
      BitsIdx* outp = sc.out.data();
      int cur[256];
      std::memcpy(cur, off, span * sizeof(int));
      for (int t = 0; t < k; ++t) {
        const uint32_t bkt = static_cast<uint32_t>(inp[t].b >> 49) - min_top;
        outp[cur[bkt]++] = inp[t];
      }
      for (uint32_t b = 0; b < span; ++b) {
        const int len = off[b + 1] - off[b];
        if (len > 1) {
          sort_bits_idx_small(outp + off[b], len);
        }
      }
      sorted = outp;
    } else {
      sort_bits_idx_small(inp, k);
    }
  }

  // Single-write rank assignment: compute deltas + ss in L1 scratch, write vals once
  sc.deltas.resize(k);
  double* dp = sc.deltas.data();
  double ss = 0.0;
  if (z_imp > 0) {
    const double r0_c = -0.5 * static_cast<double>(k);
    ss = static_cast<double>(z_imp) * r0_c * r0_c;
    const double dz = static_cast<double>(z_imp);
    const double z_minus_mean = dz - mean_r;
    int i = 0;
    while (i < k) {
      int j = i + 1;
      const uint64_t b0 = sorted[i].b;
      while (j < k && sorted[j].b == b0) ++j;
      const double mid = 0.5 * static_cast<double>(i + 1 + j);
      const double rc = z_minus_mean + mid;
      const double delta = 0.5 * static_cast<double>(z_imp + i + j);
      ss += static_cast<double>(j - i) * rc * rc;
      for (int t = i; t < j; ++t) dp[t] = delta;
      i = j;
    }
  } else {
    int i = 0;
    while (i < k) {
      int j = i + 1;
      const uint64_t b0 = sorted[i].b;
      while (j < k && sorted[j].b == b0) ++j;
      const double rc = 0.5 * static_cast<double>(i + 1 + j) - mean_r;
      ss += static_cast<double>(j - i) * rc * rc;
      for (int t = i; t < j; ++t) dp[t] = rc;
      i = j;
    }
  }

  if (!(ss > 0.0) || !std::isfinite(ss)) {
    std::fill(vals, vals + k, 0.0);
    return true;
  }
  const double inv_norm = 1.0 / std::sqrt(ss);
  for (int t = 0; t < k; ++t) {
    vals[sorted[t].idx] = dp[t] * inv_norm;
  }
  return false;
}

struct SparseCsr {
  std::vector<int> row_ptr;
  std::vector<int> col_idx;
  std::vector<double> val;
  std::vector<uint8_t> zero_var;
};

// Extract a subset of rows marked by row_to_compact[raw_row] >= 0 from a CSC matrix
// into CSR, dividing by cell_means[col] on the fly if normalize == true.
// When compact_nnz != nullptr, skips Pass 1 entirely (O(n_selected) prefix sum).
static void extract_csc_subset_to_csr(
    const int* p, const int* i_idx, const double* x,
    int n_cells,
    const std::vector<int>& row_to_compact,
    int n_selected,
    const int* compact_nnz,
    bool normalize,
    const double* cell_means,
    int n_threads,
    SparseCsr& out
) {
  out.row_ptr.assign(n_selected + 1, 0);
  if (n_selected == 0) {
    out.col_idx.clear();
    out.val.clear();
    out.zero_var.clear();
    return;
  }

  if (compact_nnz != nullptr) {
    for (int r = 0; r < n_selected; ++r) {
      out.row_ptr[r + 1] = out.row_ptr[r] + compact_nnz[r];
    }
  } else {
    for (int c = 0; c < n_cells; ++c) {
      const int s = p[c];
      const int e = p[c + 1];
      for (int k = s; k < e; ++k) {
        const int cid = row_to_compact[i_idx[k]];
        if (cid >= 0) {
          out.row_ptr[cid + 1]++;
        }
      }
    }
    for (int r = 0; r < n_selected; ++r) {
      out.row_ptr[r + 1] += out.row_ptr[r];
    }
  }

  const int total_nnz = out.row_ptr[n_selected];
  const bool use_branchless = (n_threads <= 1 || total_nnz < 200000) &&
                              (n_selected * 4 >= static_cast<int>(row_to_compact.size()));
  out.col_idx.resize(total_nnz + (use_branchless ? 1 : 0));
  out.val.resize(total_nnz + (use_branchless ? 1 : 0));
  out.zero_var.assign(n_selected, 0);

  const int* r2c = row_to_compact.data();
  int* out_col = out.col_idx.data();
  double* out_val = out.val.data();

  if (n_threads <= 1 || total_nnz < 200000) {
    if (use_branchless) {
      // Branchless dummy-slot scatter (eliminates ~62/38 branch mispredictions)
      // + exact per-column div_lut[1..16] (eliminates ~99.5% of scalar FP divisions, 0-ULP exact!)
      const int n_all_rows = static_cast<int>(row_to_compact.size());
      std::vector<int> r2c_b(n_all_rows);
      for (int r = 0; r < n_all_rows; ++r) {
        r2c_b[r] = (r2c[r] >= 0) ? r2c[r] : n_selected;
      }
      const int* r2cb = r2c_b.data();
      std::vector<int> cursor(n_selected + 1);
      std::memcpy(cursor.data(), out.row_ptr.data(), static_cast<size_t>(n_selected) * sizeof(int));
      cursor[n_selected] = total_nnz;
      int* cur = cursor.data();

      if (normalize) {
        double div_lut[17];
        for (int c = 0; c < n_cells; ++c) {
          const double cm = cell_means[c];
          for (int v = 1; v <= 16; ++v) div_lut[v] = static_cast<double>(v) / cm;
          const int s = p[c];
          const int e = p[c + 1];
          for (int k = s; k < e; ++k) {
            const int cid = r2cb[i_idx[k]];
            const int pos = cur[cid];
            cur[cid] = pos + (cid < n_selected);
            out_col[pos] = c;
            const double xv = x[k];
            const int vi = static_cast<int>(xv);
            out_val[pos] = (vi >= 1 && vi <= 16 && static_cast<double>(vi) == xv)
                               ? div_lut[vi]
                               : (xv / cm);
          }
        }
      } else {
        for (int c = 0; c < n_cells; ++c) {
          const int s = p[c];
          const int e = p[c + 1];
          for (int k = s; k < e; ++k) {
            const int cid = r2cb[i_idx[k]];
            const int pos = cur[cid];
            cur[cid] = pos + (cid < n_selected);
            out_col[pos] = c;
            out_val[pos] = x[k];
          }
        }
      }
      out.col_idx.resize(total_nnz);
      out.val.resize(total_nnz);
    } else {
      std::vector<int> cursor(out.row_ptr.begin(), out.row_ptr.begin() + n_selected);
      int* cur = cursor.data();
      if (normalize) {
        double div_lut[17];
        for (int c = 0; c < n_cells; ++c) {
          const double cm = cell_means[c];
          for (int v = 1; v <= 16; ++v) div_lut[v] = static_cast<double>(v) / cm;
          const int s = p[c];
          const int e = p[c + 1];
          for (int k = s; k < e; ++k) {
            const int cid = r2c[i_idx[k]];
            if (cid >= 0) {
              const int pos = cur[cid]++;
              out_col[pos] = c;
              const double xv = x[k];
              const int vi = static_cast<int>(xv);
              out_val[pos] = (vi >= 1 && vi <= 16 && static_cast<double>(vi) == xv)
                                 ? div_lut[vi]
                                 : (xv / cm);
            }
          }
        }
      } else {
        for (int c = 0; c < n_cells; ++c) {
          const int s = p[c];
          const int e = p[c + 1];
          for (int k = s; k < e; ++k) {
            const int cid = r2c[i_idx[k]];
            if (cid >= 0) {
              const int pos = cur[cid]++;
              out_col[pos] = c;
              out_val[pos] = x[k];
            }
          }
        }
      }
    }
  } else {
    const int eff_t = std::min(n_threads, 8);
    #ifdef _OPENMP
    #pragma omp parallel num_threads(eff_t)
    #endif
    {
      #ifdef _OPENMP
      const int tid = omp_get_thread_num();
      const int nt = omp_get_num_threads();
      #else
      const int tid = 0;
      const int nt = 1;
      #endif
      const int r_lo = (static_cast<int64_t>(n_selected) * tid) / nt;
      const int r_hi = (static_cast<int64_t>(n_selected) * (tid + 1)) / nt;
      if (r_lo < r_hi) {
        std::vector<int> cur(out.row_ptr.begin() + r_lo, out.row_ptr.begin() + r_hi);
        int* cur_p = cur.data();
        if (normalize) {
          double div_lut[17];
          for (int c = 0; c < n_cells; ++c) {
            const double cm = cell_means[c];
            for (int v = 1; v <= 16; ++v) div_lut[v] = static_cast<double>(v) / cm;
            const int s = p[c];
            const int e = p[c + 1];
            for (int k = s; k < e; ++k) {
              const int cid = r2c[i_idx[k]];
              if (cid >= r_lo && cid < r_hi) {
                const int pos = cur_p[cid - r_lo]++;
                out_col[pos] = c;
                const double xv = x[k];
                const int vi = static_cast<int>(xv);
                out_val[pos] = (vi >= 1 && vi <= 16 && static_cast<double>(vi) == xv)
                                   ? div_lut[vi]
                                   : (xv / cm);
              }
            }
          }
        } else {
          for (int c = 0; c < n_cells; ++c) {
            const int s = p[c];
            const int e = p[c + 1];
            for (int k = s; k < e; ++k) {
              const int cid = r2c[i_idx[k]];
              if (cid >= r_lo && cid < r_hi) {
                const int pos = cur_p[cid - r_lo]++;
                out_col[pos] = c;
                out_val[pos] = x[k];
              }
            }
          }
        }
      }
    }
  }
}

static inline double sparse_dot(const int* cols, const double* vals, int k, const double* u) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  int t = 0;
  for (; t + 3 < k; t += 4) {
    s0 += vals[t]     * u[cols[t]];
    s1 += vals[t + 1] * u[cols[t + 1]];
    s2 += vals[t + 2] * u[cols[t + 2]];
    s3 += vals[t + 3] * u[cols[t + 3]];
  }
  double acc = (s0 + s1) + (s2 + s3);
  for (; t < k; ++t) {
    acc += vals[t] * u[cols[t]];
  }
  return acc;
}

// Run on the R thread after ranking, before either exact selection predicate.
static void refine_observed(Rcpp::List args, std::vector<double>& r_obs) {
  Rcpp::Function refine = args["refine_obs"];
  Rcpp::NumericVector values = refine(Rcpp::wrap(r_obs));
  if (values.size() != static_cast<R_xlen_t>(r_obs.size()))
    Rcpp::stop("Unexpected observed correlation count");
  std::copy(values.begin(), values.end(), r_obs.begin());
}

static SEXP az_figr_sparse_spearman(Rcpp::List args) {
  using Clock = std::chrono::steady_clock;
  const bool prof = Rcpp::as<bool>(args["profile"]);
  auto t_prev = Clock::now();
  auto mark = [&](const char* lbl) {
    if (prof) {
      auto now = Clock::now();
      double dt = std::chrono::duration<double>(now - t_prev).count();
      REprintf("[subprofile] cpp.%s: %.4fs\n", lbl, dt);
      t_prev = now;
    }
  };

  Rcpp::IntegerVector atac_p = args["atac_p"];
  Rcpp::IntegerVector atac_i = args["atac_i"];
  Rcpp::NumericVector atac_x = args["atac_x"];
  const int n_peaks = Rcpp::as<int>(args["n_peaks"]);
  const int n_cells = Rcpp::as<int>(args["n_cells"]);
  const bool normalize = Rcpp::as<bool>(args["normalize"]);
  Rcpp::NumericVector cell_means_v = args["cell_means"];
  const double* cell_means = normalize ? REAL(cell_means_v) : nullptr;

  const bool rna_is_dgc = Rcpp::as<bool>(args["rna_is_dgc"]);
  const int rna_nrow = Rcpp::as<int>(args["rna_nrow"]);
  Rcpp::IntegerVector ov_genes = args["ov_genes"];
  Rcpp::IntegerVector ov_peaks = args["ov_peaks"];
  Rcpp::IntegerMatrix bg = args["bg"];
  const bool keep_pos_only = Rcpp::as<bool>(args["keep_pos_only"]);
  const bool keep_multi_mapping = Rcpp::as<bool>(args["keep_multi_mapping"]);
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const int n_threads = figr_safe_threads(req_threads);

  const int num_pairs = ov_genes.size();
  const int n_iter = bg.ncol();
  const int* ov_g = INTEGER(ov_genes);
  const int* ov_p = INTEGER(ov_peaks);
  const int* ap = INTEGER(atac_p);
  const int* ai = INTEGER(atac_i);
  const double* ax = REAL(atac_x);

  // 1. Compact unique overlapping genes
  std::vector<int> gene_to_compact(rna_nrow, -1);
  std::vector<int> u_genes;
  u_genes.reserve(rna_nrow);
  std::vector<int> pair_g(num_pairs);
  for (int q = 0; q < num_pairs; ++q) {
    const int g0 = ov_g[q] - 1;
    int cid = gene_to_compact[g0];
    if (cid < 0) {
      cid = static_cast<int>(u_genes.size());
      gene_to_compact[g0] = cid;
      u_genes.push_back(g0);
    }
    pair_g[q] = cid;
  }
  const int n_ug = static_cast<int>(u_genes.size());

  // Extract dense (n_ug x n_cells) RNA values and rank each unique gene once
  std::vector<double> U_gene(static_cast<size_t>(n_ug) * n_cells, 0.0);
  std::vector<uint8_t> gene_zv(n_ug, 0);

  if (rna_is_dgc) {
    Rcpp::IntegerVector rna_p = args["rna_p"];
    Rcpp::IntegerVector rna_i = args["rna_i"];
    Rcpp::NumericVector rna_x = args["rna_x"];
    const int* rp = INTEGER(rna_p);
    const int* ri = INTEGER(rna_i);
    const double* rx = REAL(rna_x);
    for (int c = 0; c < n_cells; ++c) {
      const int s = rp[c];
      const int e = rp[c + 1];
      for (int k = s; k < e; ++k) {
        const int cid = gene_to_compact[ri[k]];
        if (cid >= 0) {
          U_gene[static_cast<size_t>(cid) * n_cells + c] = rx[k];
        }
      }
    }
  } else {
    Rcpp::NumericMatrix rna_dense = args["rna_dense"];
    const double* rd = REAL(rna_dense);
    for (int c = 0; c < n_cells; ++c) {
      const double* col_ptr = rd + static_cast<size_t>(c) * rna_nrow;
      for (int cid = 0; cid < n_ug; ++cid) {
        U_gene[static_cast<size_t>(cid) * n_cells + c] = col_ptr[u_genes[cid]];
      }
    }
  }

  #ifdef _OPENMP
  #pragma omp parallel num_threads(n_threads) if(n_threads > 1 && n_ug >= 8)
  #endif
  {
    std::vector<ValIdx> buf;
    buf.reserve(n_cells);
    #ifdef _OPENMP
    #pragma omp for schedule(static)
    #endif
    for (int cid = 0; cid < n_ug; ++cid) {
      double* row = U_gene.data() + static_cast<size_t>(cid) * n_cells;
      gene_zv[cid] = rank_dense_unit(row, n_cells, row, buf) ? 1 : 0;
    }
  }
  mark("rank_genes");

  // 2. Compact unique observed peaks, extract sparse CSR from ATACraw, rank in place
  std::vector<int> obs_to_compact(n_peaks, -1);
  int n_uobs = 0;
  std::vector<int> pair_p_compact(num_pairs);
  for (int q = 0; q < num_pairs; ++q) {
    const int p0 = ov_p[q] - 1;
    int cid = obs_to_compact[p0];
    if (cid < 0) {
      cid = n_uobs++;
      obs_to_compact[p0] = cid;
    }
    pair_p_compact[q] = cid;
  }

  SparseCsr obs_csr;
  extract_csc_subset_to_csr(ap, ai, ax, n_cells, obs_to_compact, n_uobs,
                            nullptr, normalize, cell_means, n_threads, obs_csr);
  mark("extract_obs_csr");

  #ifdef _OPENMP
  #pragma omp parallel num_threads(n_threads) if(n_threads > 1 && n_uobs >= 64)
  #endif
  {
    SparseRankScratch sc;
    sc.reserve(256);
    #ifdef _OPENMP
    #pragma omp for schedule(dynamic, 32)
    #endif
    for (int cid = 0; cid < n_uobs; ++cid) {
      const int s = obs_csr.row_ptr[cid];
      const int k = obs_csr.row_ptr[cid + 1] - s;
      obs_csr.zero_var[cid] = rank_sparse_unit_fast_inplace(
          obs_csr.val.data() + s, k, n_cells, sc) ? 1 : 0;
    }
  }
  mark("rank_obs_peaks");

  // 3. Observed correlations + exact filtering
  std::vector<double> r_obs(num_pairs);
  for (int q = 0; q < num_pairs; ++q) {
    const int gcid = pair_g[q];
    const int pcid = pair_p_compact[q];
    if (gene_zv[gcid] || obs_csr.zero_var[pcid]) {
      r_obs[q] = NA_REAL;
    } else {
      const int s = obs_csr.row_ptr[pcid];
      const int k = obs_csr.row_ptr[pcid + 1] - s;
      const double* ug = U_gene.data() + static_cast<size_t>(gcid) * n_cells;
      r_obs[q] = sparse_dot(obs_csr.col_idx.data() + s, obs_csr.val.data() + s, k, ug);
    }
  }

  refine_observed(args, r_obs);
  std::vector<int> keep_idx;
  keep_idx.reserve(num_pairs);
  if (keep_pos_only) {
    for (int q = 0; q < num_pairs; ++q) {
      if (!ISNAN(r_obs[q]) && r_obs[q] > 0.0) {
        keep_idx.push_back(q);
      }
    }
  } else {
    for (int q = 0; q < num_pairs; ++q) keep_idx.push_back(q);
  }

  if (!keep_multi_mapping && !keep_idx.empty()) {
    std::vector<double> peak_max(n_uobs, -std::numeric_limits<double>::infinity());
    std::vector<uint8_t> peak_has_na(n_uobs, 0);
    for (int q : keep_idx) {
      const int pcid = pair_p_compact[q];
      const double rv = r_obs[q];
      if (ISNAN(rv)) {
        peak_has_na[pcid] = 1;
      } else if (rv > peak_max[pcid]) {
        peak_max[pcid] = rv;
      }
    }
    std::vector<int> filtered;
    filtered.reserve(keep_idx.size());
    for (int q : keep_idx) {
      const int pcid = pair_p_compact[q];
      if (!peak_has_na[pcid] && !ISNAN(r_obs[q]) && r_obs[q] == peak_max[pcid]) {
        filtered.push_back(q);
      }
    }
    keep_idx.swap(filtered);
  }
  mark("obs_cor_filter");

  const int n_keep = static_cast<int>(keep_idx.size());
  if (n_keep == 0) {
    return Rcpp::List::create(
      Rcpp::Named("keep_idx") = Rcpp::IntegerVector(0),
      Rcpp::Named("rObs") = Rcpp::NumericVector(0),
      Rcpp::Named("pvalZ") = Rcpp::NumericVector(0),
      Rcpp::Named("has_na_bg") = false
    );
  }

  // 4. Collect unique unranked background peaks needed for surviving pairs
  const int* bg_ptr = INTEGER(bg);
  const int bg_nrow = bg.nrow();
  std::vector<int> bg_to_compact(n_peaks, -1);
  int n_ubg_new = 0;
  for (int it = 0; it < n_iter; ++it) {
    const int* bg_col = bg_ptr + static_cast<size_t>(it) * bg_nrow;
    for (int ki = 0; ki < n_keep; ++ki) {
      const int p0 = ov_p[keep_idx[ki]] - 1;
      const int bp0 = bg_col[p0] - 1;
      if (obs_to_compact[bp0] < 0 && bg_to_compact[bp0] < 0) {
        bg_to_compact[bp0] = n_ubg_new++;
      }
    }
  }

  SparseCsr bg_csr;
  extract_csc_subset_to_csr(ap, ai, ax, n_cells, bg_to_compact, n_ubg_new,
                            nullptr, normalize, cell_means, n_threads, bg_csr);
  mark("extract_bg_csr");
  Rcpp::checkUserInterrupt();

  #ifdef _OPENMP
  #pragma omp parallel num_threads(n_threads) if(n_threads > 1 && n_ubg_new >= 64)
  #endif
  {
    SparseRankScratch sc;
    sc.reserve(256);
    #ifdef _OPENMP
    #pragma omp for schedule(dynamic, 64)
    #endif
    for (int cid = 0; cid < n_ubg_new; ++cid) {
      const int s = bg_csr.row_ptr[cid];
      const int k = bg_csr.row_ptr[cid + 1] - s;
      bg_csr.zero_var[cid] = rank_sparse_unit_fast_inplace(
          bg_csr.val.data() + s, k, n_cells, sc) ? 1 : 0;
    }
  }
  mark("rank_bg_peaks");

  // 5. Group surviving pairs by gene so each gene's U_gene vector stays L1-hot
  std::vector<int> gene_counts(n_ug, 0);
  for (int ki = 0; ki < n_keep; ++ki) {
    gene_counts[pair_g[keep_idx[ki]]]++;
  }
  std::vector<int> gene_off(n_ug + 1, 0);
  for (int g = 0; g < n_ug; ++g) gene_off[g + 1] = gene_off[g] + gene_counts[g];
  std::vector<int> gene_pairs(n_keep);
  {
    std::vector<int> cur(gene_off.begin(), gene_off.begin() + n_ug);
    for (int ki = 0; ki < n_keep; ++ki) {
      const int g = pair_g[keep_idx[ki]];
      gene_pairs[cur[g]++] = ki;
    }
  }

  Rcpp::IntegerVector out_keep(n_keep);
  Rcpp::NumericVector out_robs(n_keep);
  Rcpp::NumericVector out_pval(n_keep);
  int* out_keep_p = INTEGER(out_keep);
  double* out_robs_p = REAL(out_robs);
  double* out_pval_p = REAL(out_pval);

  for (int ki = 0; ki < n_keep; ++ki) {
    out_keep_p[ki] = keep_idx[ki] + 1;
    out_robs_p[ki] = r_obs[keep_idx[ki]];
  }

  int any_na_bg = 0;
  const double inv_n_iter = 1.0 / static_cast<double>(n_iter);
  const double inv_n_iter_m1 = 1.0 / static_cast<double>(n_iter - 1);

  #ifdef _OPENMP
  #pragma omp parallel num_threads(n_threads) reduction(|:any_na_bg) if(n_threads > 1 && n_keep >= 16)
  #endif
  {
    std::vector<double> rb(n_iter);
    #ifdef _OPENMP
    #pragma omp for schedule(dynamic, 4)
    #endif
    for (int g = 0; g < n_ug; ++g) {
      const int gs = gene_off[g];
      const int ge = gene_off[g + 1];
      if (gs == ge) continue;
      const double* ug = U_gene.data() + static_cast<size_t>(g) * n_cells;
      const bool gzv = (gene_zv[g] != 0);

      for (int idx = gs; idx < ge; ++idx) {
        const int ki = gene_pairs[idx];
        const int p0 = ov_p[keep_idx[ki]] - 1;
        if (gzv) {
          any_na_bg = 1;
          out_pval_p[ki] = NA_REAL;
          continue;
        }
        bool row_na = false;
        double sum1 = 0.0;
        for (int it = 0; it < n_iter; ++it) {
          const int bp0 = bg_ptr[static_cast<size_t>(it) * bg_nrow + p0] - 1;
          double rv = 0.0;
          const int ocid = obs_to_compact[bp0];
          if (ocid >= 0) {
            if (obs_csr.zero_var[ocid]) {
              row_na = true;
              break;
            }
            const int s = obs_csr.row_ptr[ocid];
            const int k = obs_csr.row_ptr[ocid + 1] - s;
            rv = sparse_dot(obs_csr.col_idx.data() + s, obs_csr.val.data() + s, k, ug);
          } else {
            const int bcid = bg_to_compact[bp0];
            if (bg_csr.zero_var[bcid]) {
              row_na = true;
              break;
            }
            const int s = bg_csr.row_ptr[bcid];
            const int k = bg_csr.row_ptr[bcid + 1] - s;
            rv = sparse_dot(bg_csr.col_idx.data() + s, bg_csr.val.data() + s, k, ug);
          }
          rb[it] = rv;
          sum1 += rv;
        }
        if (row_na) {
          any_na_bg = 1;
          out_pval_p[ki] = NA_REAL;
          continue;
        }
        // Exact two-pass base R mean + sample SD + 1 - pnorm(rObs, mean, sd)
        double m = sum1 * inv_n_iter;
        double s2 = 0.0;
        for (int it = 0; it < n_iter; ++it) s2 += (rb[it] - m);
        m += s2 * inv_n_iter;
        double ss = 0.0;
        for (int it = 0; it < n_iter; ++it) {
          const double d = rb[it] - m;
          ss += d * d;
        }
        const double sd = std::sqrt(ss * inv_n_iter_m1);
        const double tol = 32 * std::numeric_limits<double>::epsilon() * n_cells;
        out_pval_p[ki] = sd <= tol && std::abs(out_robs_p[ki] - m) <= tol
          ? -1.0 : 1.0 - Rf_pnorm5(out_robs_p[ki], m, sd, 1, 0);
      }
    }
  }
  mark("bg_cor_ztest");

  return Rcpp::List::create(
    Rcpp::Named("keep_idx") = out_keep,
    Rcpp::Named("rObs") = out_robs,
    Rcpp::Named("pvalZ") = out_pval,
    Rcpp::Named("has_na_bg") = (any_na_bg != 0)
  );
}

// ============================================================================
// Op 2: Exact UCSC .2bit GC bias reader (0-ULP bit-identical to chromVAR::addGCBias)
// ============================================================================

static inline uint32_t read_u32(const uint8_t* p, bool swap) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  if (swap) {
    v = ((v & 0x000000FFu) << 24) |
        ((v & 0x0000FF00u) << 8)  |
        ((v & 0x00FF0000u) >> 8)  |
        ((v & 0xFF000000u) >> 24);
  }
  return v;
}

static inline uint64_t read_u64(const uint8_t* p, bool swap) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  if (swap) {
    v = ((v & 0x00000000000000FFULL) << 56) |
        ((v & 0x000000000000FF00ULL) << 40) |
        ((v & 0x0000000000FF0000ULL) << 24) |
        ((v & 0x00000000FF000000ULL) << 8)  |
        ((v & 0x000000FF00000000ULL) >> 8)  |
        ((v & 0x0000FF0000000000ULL) >> 24) |
        ((v & 0x00FF000000000000ULL) >> 40) |
        ((v & 0xFF00000000000000ULL) >> 56);
  }
  return v;
}

static inline uint32_t popcount_u64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<uint32_t>(__builtin_popcountll(x));
#else
  x = x - ((x >> 1) & 0x5555555555555555ULL);
  x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
  return static_cast<uint32_t>((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

static inline uint32_t popcount_u8_gc(uint8_t b) {
  uint8_t m = b & 0x55u;
  m = (m & 0x33u) + ((m >> 2) & 0x33u);
  return static_cast<uint32_t>((m & 0x0Fu) + (m >> 4));
}

// Count G/C bases in 0-based half-open [s, e) of UCSC 2bit packed DNA
// (T=00, C=01, A=10, G=11 -> GC iff LSB==1; 4 bases per byte MSB->LSB).
static inline uint32_t count_gc_2bit(const uint8_t* dna, uint32_t s, uint32_t e) {
  uint32_t gc = 0;
  while (s < e && (s & 3u) != 0u) {
    gc += (dna[s >> 2] >> (6u - 2u * (s & 3u))) & 1u;
    ++s;
  }
  if (s < e) {
    uint32_t bi = s >> 2;
    const uint32_t be = e >> 2;
    while (bi + 8u <= be) {
      uint64_t w;
      std::memcpy(&w, dna + bi, 8);
      gc += popcount_u64(w & 0x5555555555555555ULL);
      bi += 8u;
    }
    while (bi < be) {
      gc += popcount_u8_gc(dna[bi]);
      ++bi;
    }
    s = be << 2;
    while (s < e) {
      gc += (dna[s >> 2] >> (6u - 2u * (s & 3u))) & 1u;
      ++s;
    }
  }
  return gc;
}

struct TwoBitChrom {
  uint32_t dna_size = 0;
  std::vector<uint32_t> n_starts;
  std::vector<uint32_t> n_sizes;
  uint64_t dna_offset = 0;
  const uint8_t* dna_ptr = nullptr;
};

static SEXP az_figr_twobit_gc_bias(Rcpp::List args) {
  auto fail = []() {
    return Rcpp::List::create(Rcpp::Named("ok") = false);
  };

  std::string path = Rcpp::as<std::string>(args["path"]);
  Rcpp::IntegerVector seq_vals = args["seq_vals"];
  Rcpp::IntegerVector seq_lens = args["seq_lens"];
  Rcpp::CharacterVector seq_levels = args["seq_levels"];
  Rcpp::IntegerVector starts = args["starts"];
  Rcpp::IntegerVector widths = args["widths"];
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const int n_threads = figr_safe_threads(req_threads);

  const int n_peaks = starts.size();
  if (widths.size() != n_peaks) return fail();
  if (n_peaks == 0) {
    return Rcpp::List::create(Rcpp::Named("ok") = true, Rcpp::Named("bias") = Rcpp::NumericVector(0));
  }

#ifndef _WIN32
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return fail();
  struct stat st;
  if (::fstat(fd, &st) != 0 || st.st_size < 16) {
    ::close(fd);
    return fail();
  }
  const uint64_t fsize = static_cast<uint64_t>(st.st_size);
  void* mapped = ::mmap(nullptr, static_cast<size_t>(fsize), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) return fail();

  struct MunmapGuard {
    void* ptr;
    size_t sz;
    ~MunmapGuard() { if (ptr && ptr != MAP_FAILED) ::munmap(ptr, sz); }
  } guard{mapped, static_cast<size_t>(fsize)};

  const uint8_t* base = static_cast<const uint8_t*>(mapped);

  uint32_t raw_sig;
  std::memcpy(&raw_sig, base, 4);
  bool swap = false;
  if (raw_sig == 0x1A412743u) {
    swap = false;
  } else if (raw_sig == 0x4327411Au) {
    swap = true;
  } else {
    return fail();
  }
  const uint32_t version = read_u32(base + 4, swap);
  if (version != 0u && version != 1u) return fail();
  const uint32_t seq_count = read_u32(base + 8, swap);

  // Parse sequence index
  std::unordered_map<std::string, uint64_t> seq_offsets;
  seq_offsets.reserve(seq_count * 2u + 1u);
  uint64_t pos = 16u;
  const uint64_t off_sz = (version == 0u) ? 4u : 8u;
  for (uint32_t s = 0; s < seq_count; ++s) {
    if (pos + 1u > fsize) return fail();
    const uint8_t nlen = base[pos++];
    if (pos + nlen + off_sz > fsize) return fail();
    std::string nm(reinterpret_cast<const char*>(base + pos), nlen);
    pos += nlen;
    const uint64_t off = (version == 0u) ? static_cast<uint64_t>(read_u32(base + pos, swap))
                                         : read_u64(base + pos, swap);
    pos += off_sz;
    seq_offsets.emplace(std::move(nm), off);
  }

  // Map only used seq_levels to TwoBitChrom records
  const int n_levels = seq_levels.size();
  const int n_runs = seq_vals.size();
  const int* sv = INTEGER(seq_vals);
  const int* sl = INTEGER(seq_lens);
  std::vector<int> level_to_chr(n_levels, -1);
  std::vector<TwoBitChrom> chroms;
  chroms.reserve(32);

  int total_rle = 0;
  for (int r = 0; r < n_runs; ++r) {
    const int len = sl[r];
    if (len <= 0) continue;
    total_rle += len;
    const int lv = sv[r] - 1;
    if (lv < 0 || lv >= n_levels) return fail();
    if (level_to_chr[lv] < 0) {
      SEXP nm_sexp = seq_levels[lv];
      if (nm_sexp == NA_STRING) return fail();
      std::string nm(CHAR(nm_sexp));
      auto it = seq_offsets.find(nm);
      if (it == seq_offsets.end()) return fail();
      uint64_t off = it->second;
      if (off + 8u > fsize) return fail();
      TwoBitChrom ch;
      ch.dna_size = read_u32(base + off, swap);
      off += 4u;
      const uint32_t n_cnt = read_u32(base + off, swap);
      off += 4u;
      if (off + 8u * static_cast<uint64_t>(n_cnt) + 4u > fsize) return fail();
      ch.n_starts.resize(n_cnt);
      ch.n_sizes.resize(n_cnt);
      for (uint32_t b = 0; b < n_cnt; ++b) {
        ch.n_starts[b] = read_u32(base + off + 4u * b, swap);
      }
      off += 4u * static_cast<uint64_t>(n_cnt);
      for (uint32_t b = 0; b < n_cnt; ++b) {
        ch.n_sizes[b] = read_u32(base + off + 4u * b, swap);
      }
      off += 4u * static_cast<uint64_t>(n_cnt);
      const uint32_t m_cnt = read_u32(base + off, swap);
      off += 4u;
      off += 8u * static_cast<uint64_t>(m_cnt);
      off += 4u; // reserved
      const uint64_t n_bytes = (static_cast<uint64_t>(ch.dna_size) + 3u) >> 2;
      if (off + n_bytes > fsize) return fail();
      ch.dna_offset = off;
      ch.dna_ptr = base + off;
      level_to_chr[lv] = static_cast<int>(chroms.size());
      chroms.push_back(std::move(ch));
    }
  }
  if (total_rle != n_peaks) return fail();

  std::vector<int> peak_chr(n_peaks);
  {
    int p = 0;
    for (int r = 0; r < n_runs; ++r) {
      const int len = sl[r];
      if (len <= 0) continue;
      const int cid = level_to_chr[sv[r] - 1];
      for (int k = 0; k < len; ++k) peak_chr[p++] = cid;
    }
  }

  const int* st_p = INTEGER(starts);
  const int* wd_p = INTEGER(widths);

  // Validate bounds before parallel compute
  for (int p = 0; p < n_peaks; ++p) {
    const int s1 = st_p[p];
    const int w = wd_p[p];
    if (s1 == NA_INTEGER || w == NA_INTEGER || s1 < 1 || w < 0) return fail();
    const uint64_t e0 = static_cast<uint64_t>(s1 - 1) + static_cast<uint64_t>(w);
    if (e0 > static_cast<uint64_t>(chroms[peak_chr[p]].dna_size)) return fail();
  }

  Rcpp::NumericVector out_bias(n_peaks);
  double* bias_p = REAL(out_bias);

  #ifdef _OPENMP
  #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1024) if(n_threads > 1 && n_peaks >= 2048)
  #endif
  for (int p = 0; p < n_peaks; ++p) {
    const TwoBitChrom& ch = chroms[peak_chr[p]];
    const uint32_t s0 = static_cast<uint32_t>(st_p[p] - 1);
    const uint32_t e0 = s0 + static_cast<uint32_t>(wd_p[p]);
    uint32_t gc = 0;
    uint32_t acgt = 0;

    if (ch.n_starts.empty()) {
      gc = count_gc_2bit(ch.dna_ptr, s0, e0);
      acgt = e0 - s0;
    } else {
      const auto it = std::upper_bound(ch.n_starts.begin(), ch.n_starts.end(), s0);
      size_t idx = static_cast<size_t>(it - ch.n_starts.begin());
      if (idx > 0 && ch.n_starts[idx - 1] + ch.n_sizes[idx - 1] > s0) {
        --idx;
      }
      uint32_t cur = s0;
      const size_t n_cnt = ch.n_starts.size();
      while (idx < n_cnt && ch.n_starts[idx] < e0) {
        const uint32_t nb_s = ch.n_starts[idx];
        const uint32_t nb_e = nb_s + ch.n_sizes[idx];
        if (nb_s > cur) {
          gc += count_gc_2bit(ch.dna_ptr, cur, nb_s);
          acgt += (nb_s - cur);
        }
        if (nb_e > cur) {
          cur = (nb_e < e0) ? nb_e : e0;
        }
        ++idx;
      }
      if (cur < e0) {
        gc += count_gc_2bit(ch.dna_ptr, cur, e0);
        acgt += (e0 - cur);
      }
    }
    bias_p[p] = (acgt > 0u) ? (static_cast<double>(gc) / static_cast<double>(acgt)) : NA_REAL;
  }

  return Rcpp::List::create(
    Rcpp::Named("ok") = true,
    Rcpp::Named("bias") = out_bias
  );
#else
  return fail();
#endif
}

// ============================================================================
// Op 3: Fused Filter-First Sparse Spearman + Exact chromVAR Walker-Alias BG
// ============================================================================

// Exact O(1) nearest-neighbor on separable 2D uniform grid bins1 x bins2
// matching nabor::knn(bin_data, query = trans_norm_mat, k = 1)$nn.idx.
static inline int nearest_1d_grid(double val, const double* grid, int bs, double g0, double inv_step) {
  if (bs <= 1 || !(inv_step > 0.0)) return 0;
  double pos = (val - g0) * inv_step;
  int idx = static_cast<int>(std::floor(pos));
  if (idx < 0) idx = 0;
  if (idx >= bs - 1) idx = bs - 2;
  const double d0 = std::fabs(val - grid[idx]);
  const double d1 = std::fabs(val - grid[idx + 1]);
  return (d1 < d0) ? (idx + 1) : idx;
}

static SEXP az_figr_fused_cor_bg(Rcpp::List args) {
  using Clock = std::chrono::steady_clock;
  const bool prof = Rcpp::as<bool>(args["profile"]);
  auto t_prev = Clock::now();
  auto mark = [&](const char* lbl) {
    if (prof) {
      auto now = Clock::now();
      double dt = std::chrono::duration<double>(now - t_prev).count();
      REprintf("[subprofile] cpp.%s: %.4fs\n", lbl, dt);
      t_prev = now;
    }
  };

  Rcpp::IntegerVector atac_p = args["atac_p"];
  Rcpp::IntegerVector atac_i = args["atac_i"];
  Rcpp::NumericVector atac_x = args["atac_x"];
  const int n_peaks = Rcpp::as<int>(args["n_peaks"]);
  const int n_cells = Rcpp::as<int>(args["n_cells"]);
  const bool normalize = Rcpp::as<bool>(args["normalize"]);
  Rcpp::NumericVector cell_means_v = args["cell_means"];
  const double* cell_means = normalize ? REAL(cell_means_v) : nullptr;

  const bool rna_is_dgc = Rcpp::as<bool>(args["rna_is_dgc"]);
  const int rna_nrow = Rcpp::as<int>(args["rna_nrow"]);
  Rcpp::IntegerVector ov_genes = args["ov_genes"];
  Rcpp::IntegerVector ov_peaks = args["ov_peaks"];

  Rcpp::NumericMatrix tnm = args["trans_norm_mat"]; // n_peaks x 2
  Rcpp::NumericVector bins1_v = args["bins1"];
  Rcpp::NumericVector bins2_v = args["bins2"];
  const double bw_w = Rcpp::as<double>(args["w"]);
  const int n_iter = Rcpp::as<int>(args["n_bg"]);

  const bool keep_pos_only = Rcpp::as<bool>(args["keep_pos_only"]);
  const bool keep_multi_mapping = Rcpp::as<bool>(args["keep_multi_mapping"]);
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const int n_threads = figr_safe_threads(req_threads);

  const int num_pairs = ov_genes.size();
  const int* ov_g = INTEGER(ov_genes);
  const int* ov_p = INTEGER(ov_peaks);
  const int* ap = INTEGER(atac_p);
  const int* ai = INTEGER(atac_i);
  const double* ax = REAL(atac_x);

  // 1. Compact & rank unique overlapping genes ONCE
  std::vector<int> gene_to_compact(rna_nrow, -1);
  std::vector<int> u_genes;
  u_genes.reserve(rna_nrow);
  std::vector<int> pair_g(num_pairs);
  for (int q = 0; q < num_pairs; ++q) {
    const int g0 = ov_g[q] - 1;
    int cid = gene_to_compact[g0];
    if (cid < 0) {
      cid = static_cast<int>(u_genes.size());
      gene_to_compact[g0] = cid;
      u_genes.push_back(g0);
    }
    pair_g[q] = cid;
  }
  const int n_ug = static_cast<int>(u_genes.size());

  std::vector<double> U_gene(static_cast<size_t>(n_ug) * n_cells, 0.0);
  std::vector<uint8_t> gene_zv(n_ug, 0);

  if (rna_is_dgc) {
    Rcpp::IntegerVector rna_p = args["rna_p"];
    Rcpp::IntegerVector rna_i = args["rna_i"];
    Rcpp::NumericVector rna_x = args["rna_x"];
    const int* rp = INTEGER(rna_p);
    const int* ri = INTEGER(rna_i);
    const double* rx = REAL(rna_x);
    for (int c = 0; c < n_cells; ++c) {
      const int s = rp[c];
      const int e = rp[c + 1];
      for (int k = s; k < e; ++k) {
        const int cid = gene_to_compact[ri[k]];
        if (cid >= 0) {
          U_gene[static_cast<size_t>(cid) * n_cells + c] = rx[k];
        }
      }
    }
  } else {
    Rcpp::NumericMatrix rna_dense = args["rna_dense"];
    const double* rd = REAL(rna_dense);
    for (int c = 0; c < n_cells; ++c) {
      const double* col_ptr = rd + static_cast<size_t>(c) * rna_nrow;
      for (int cid = 0; cid < n_ug; ++cid) {
        U_gene[static_cast<size_t>(cid) * n_cells + c] = col_ptr[u_genes[cid]];
      }
    }
  }

  #ifdef _OPENMP
  #pragma omp parallel num_threads(n_threads) if(n_threads > 1 && n_ug >= 8)
  #endif
  {
    std::vector<ValIdx> buf;
    buf.reserve(n_cells);
    #ifdef _OPENMP
    #pragma omp for schedule(static)
    #endif
    for (int cid = 0; cid < n_ug; ++cid) {
      double* row = U_gene.data() + static_cast<size_t>(cid) * n_cells;
      gene_zv[cid] = rank_dense_unit(row, n_cells, row, buf) ? 1 : 0;
    }
  }
  mark("rank_genes");

  // 2. Extract & sparse-rank unique observed peaks, compute rObs, filter FIRST!
  Rcpp::IntegerVector row_nnz_v = args["row_nnz"];
  const int* row_nnz_p = (row_nnz_v.size() == n_peaks) ? INTEGER(row_nnz_v) : nullptr;

  std::vector<int> obs_to_compact(n_peaks, -1);
  std::vector<int> obs_nnz;
  obs_nnz.reserve(num_pairs);
  int n_uobs = 0;
  std::vector<int> pair_p_compact(num_pairs);
  for (int q = 0; q < num_pairs; ++q) {
    const int p0 = ov_p[q] - 1;
    int cid = obs_to_compact[p0];
    if (cid < 0) {
      cid = n_uobs++;
      obs_to_compact[p0] = cid;
      if (row_nnz_p) obs_nnz.push_back(row_nnz_p[p0]);
    }
    pair_p_compact[q] = cid;
  }

  SparseCsr obs_csr;
  extract_csc_subset_to_csr(ap, ai, ax, n_cells, obs_to_compact, n_uobs,
                            row_nnz_p ? obs_nnz.data() : nullptr,
                            normalize, cell_means, n_threads, obs_csr);
  mark("extract_obs_csr");

  #ifdef _OPENMP
  #pragma omp parallel num_threads(n_threads) if(n_threads > 1 && n_uobs >= 64)
  #endif
  {
    SparseRankScratch sc;
    sc.reserve(256);
    #ifdef _OPENMP
    #pragma omp for schedule(dynamic, 32)
    #endif
    for (int cid = 0; cid < n_uobs; ++cid) {
      const int s = obs_csr.row_ptr[cid];
      const int k = obs_csr.row_ptr[cid + 1] - s;
      obs_csr.zero_var[cid] = rank_sparse_unit_fast_inplace(
          obs_csr.val.data() + s, k, n_cells, sc) ? 1 : 0;
    }
  }
  mark("rank_obs_peaks");

  std::vector<double> r_obs(num_pairs);
  for (int q = 0; q < num_pairs; ++q) {
    const int gcid = pair_g[q];
    const int pcid = pair_p_compact[q];
    if (gene_zv[gcid] || obs_csr.zero_var[pcid]) {
      r_obs[q] = NA_REAL;
    } else {
      const int s = obs_csr.row_ptr[pcid];
      const int k = obs_csr.row_ptr[pcid + 1] - s;
      const double* ug = U_gene.data() + static_cast<size_t>(gcid) * n_cells;
      r_obs[q] = sparse_dot(obs_csr.col_idx.data() + s, obs_csr.val.data() + s, k, ug);
    }
  }

  refine_observed(args, r_obs);
  std::vector<int> keep_idx;
  keep_idx.reserve(num_pairs);
  if (keep_pos_only) {
    for (int q = 0; q < num_pairs; ++q) {
      if (!ISNAN(r_obs[q]) && r_obs[q] > 0.0) keep_idx.push_back(q);
    }
  } else {
    for (int q = 0; q < num_pairs; ++q) keep_idx.push_back(q);
  }

  if (!keep_multi_mapping && !keep_idx.empty()) {
    std::vector<double> peak_max(n_uobs, -std::numeric_limits<double>::infinity());
    std::vector<uint8_t> peak_has_na(n_uobs, 0);
    for (int q : keep_idx) {
      const int pcid = pair_p_compact[q];
      const double rv = r_obs[q];
      if (ISNAN(rv)) peak_has_na[pcid] = 1;
      else if (rv > peak_max[pcid]) peak_max[pcid] = rv;
    }
    std::vector<int> filtered;
    filtered.reserve(keep_idx.size());
    for (int q : keep_idx) {
      const int pcid = pair_p_compact[q];
      if (!peak_has_na[pcid] && !ISNAN(r_obs[q]) && r_obs[q] == peak_max[pcid]) {
        filtered.push_back(q);
      }
    }
    keep_idx.swap(filtered);
  }
  mark("obs_cor_filter");

  const int n_keep = static_cast<int>(keep_idx.size());

  // 3. Exact chromVAR background sampling ONLY for surviving unique peaks
  //    while advancing unif_rand() identically to upstream for all peaks!
  const int bs = bins1_v.size();
  const int n_bins = bs * bs;
  const double* b1 = REAL(bins1_v);
  const double* b2 = REAL(bins2_v);
  const double* tnm_c1 = REAL(tnm);
  const double* tnm_c2 = tnm_c1 + n_peaks;
  const double inv_s1 = (bs > 1 && b1[bs - 1] > b1[0]) ? static_cast<double>(bs - 1) / (b1[bs - 1] - b1[0]) : 0.0;
  const double inv_s2 = (bs > 1 && b2[bs - 1] > b2[0]) ? static_cast<double>(bs - 1) / (b2[bs - 1] - b2[0]) : 0.0;

  std::vector<uint16_t> bin_mem(n_peaks);
  std::vector<int> bin_den(n_bins, 0);
  for (int p = 0; p < n_peaks; ++p) {
    const int i1 = nearest_1d_grid(tnm_c1[p], b1, bs, b1[0], inv_s1);
    const int i2 = nearest_1d_grid(tnm_c2[p], b2, bs, b2[0], inv_s2);
    const int b = i1 * bs + i2;
    bin_mem[p] = static_cast<uint16_t>(b);
    bin_den[b]++;
  }

  // Unique surviving peaks (in compact index 0..n_ukeep-1)
  std::vector<int> peak_to_needed(n_peaks, -1);
  int n_ukeep = 0;
  std::vector<int> keep_p_needed(n_keep);
  for (int ki = 0; ki < n_keep; ++ki) {
    const int p0 = ov_p[keep_idx[ki]] - 1;
    int nid = peak_to_needed[p0];
    if (nid < 0) {
      nid = n_ukeep++;
      peak_to_needed[p0] = nid;
    }
    keep_p_needed[ki] = nid;
  }

  // Group peaks by bin (preserving ascending peak order within each bin)
  std::vector<int> bin_off(n_bins + 1, 0);
  for (int b = 0; b < n_bins; ++b) bin_off[b + 1] = bin_off[b] + bin_den[b];
  std::vector<int> bin_peaks(n_peaks);
  {
    std::vector<int> cur(bin_off.begin(), bin_off.begin() + n_bins);
    for (int p = 0; p < n_peaks; ++p) {
      bin_peaks[cur[bin_mem[p]]++] = p;
    }
  }

  // Identify bins that contain at least one needed peak, and list non-empty bins
  std::vector<int> needed_bins;
  std::vector<int> nonempty_bins;
  needed_bins.reserve(512);
  nonempty_bins.reserve(n_bins);
  std::vector<uint8_t> bin_has_needed(n_bins, 0);
  for (int b = 0; b < n_bins; ++b) {
    if (bin_den[b] == 0) continue;
    nonempty_bins.push_back(b);
    for (int idx = bin_off[b]; idx < bin_off[b + 1]; ++idx) {
      if (peak_to_needed[bin_peaks[idx]] >= 0) {
        bin_has_needed[b] = 1;
        needed_bins.push_back(b);
        break;
      }
    }
  }

  // Exact RNG stream replay: capture unif_rand() ONLY for needed peaks,
  // advance RNG identically for all non-needed peaks.
  // (Rcpp::RNGScope in _autozyme_az_figr_exec manages GetRNGstate/PutRNGstate.)
  std::vector<double> U_needed(static_cast<size_t>(n_ukeep) * n_iter);
  for (int b = 0; b < n_bins; ++b) {
    const int s = bin_off[b];
    const int e = bin_off[b + 1];
    if (s == e) continue;
    if (!bin_has_needed[b]) {
      const size_t n_skip = static_cast<size_t>(e - s) * static_cast<size_t>(n_iter);
      for (size_t t = 0; t < n_skip; ++t) (void)unif_rand();
    } else {
      for (int idx = s; idx < e; ++idx) {
        const int nid = peak_to_needed[bin_peaks[idx]];
        if (nid >= 0) {
          double* dst = U_needed.data() + static_cast<size_t>(nid) * n_iter;
          for (int it = 0; it < n_iter; ++it) dst[it] = unif_rand();
        } else {
          for (int it = 0; it < n_iter; ++it) (void)unif_rand();
        }
      }
    }
  }
  mark("bg_rng_stream");

  if (n_keep == 0) {
    return Rcpp::List::create(
      Rcpp::Named("keep_idx") = Rcpp::IntegerVector(0),
      Rcpp::Named("rObs") = Rcpp::NumericVector(0),
      Rcpp::Named("pvalZ") = Rcpp::NumericVector(0),
      Rcpp::Named("has_na_bg") = false
    );
  }

  // Precompute separable 1D Gaussian factors for the bs x bs grid (2500 exps once)
  const double inv_2w2 = -0.5 / (bw_w * bw_w);
  std::vector<double> g1(static_cast<size_t>(bs) * bs);
  std::vector<double> g2(static_cast<size_t>(bs) * bs);
  for (int i = 0; i < bs; ++i) {
    for (int j = 0; j < bs; ++j) {
      const double d1 = b1[i] - b1[j];
      const double d2 = b2[i] - b2[j];
      g1[static_cast<size_t>(i) * bs + j] = std::exp(d1 * d1 * inv_2w2);
      g2[static_cast<size_t>(i) * bs + j] = std::exp(d2 * d2 * inv_2w2);
    }
  }

  // Pre-unpack non-empty bin coordinates and inverse densities
  const int n_neb = static_cast<int>(nonempty_bins.size());
  std::vector<int> neb_i1(n_neb), neb_i2(n_neb);
  std::vector<double> neb_inv_den(n_neb);
  for (int ti = 0; ti < n_neb; ++ti) {
    const int tb = nonempty_bins[ti];
    neb_i1[ti] = tb / bs;
    neb_i2[ti] = tb % bs;
    neb_inv_den[ti] = 1.0 / static_cast<double>(bin_den[tb]);
  }

  // Parallel exact Walker alias sampling ONLY for the needed_bins (~200-400 bins!):
  // Uses branchless HL partition + sequential q_hl streaming + L1 queried bitset
  // (eliminates random q[n_peaks] reads and random alias[n_peaks] writes).
  std::vector<int> bg_needed(static_cast<size_t>(n_ukeep) * n_iter); // 0-based peak indices
  const int n_nb = static_cast<int>(needed_bins.size());
  const double dn_peaks = static_cast<double>(n_peaks);
  const size_t n_qwords = (static_cast<size_t>(n_peaks) + 63u) >> 6;
  const uint16_t* bm_ptr = bin_mem.data();

  struct DrawQuery {
    int k;
    int out_pos;
    double frac;
  };

  #ifdef _OPENMP
  #pragma omp parallel num_threads(n_threads) if(n_threads > 1 && n_nb >= 4)
  #endif
  {
    std::vector<double> bin_q(n_bins, 0.0);
    std::vector<int> L_asc;
    std::vector<int> L_tmp;
    std::vector<int> L_desc;
    std::vector<double> L_q;
    L_asc.reserve(n_peaks / 4 + 64);
    L_tmp.reserve(n_peaks / 4 + 64);
    L_desc.reserve(n_peaks / 4 + 64);
    L_q.reserve(n_peaks / 4 + 64);
    std::vector<uint64_t> qbits(n_qwords, 0ULL);
    std::vector<DrawQuery> queries;
    std::vector<int> uniq_k;
    std::vector<double> res_q;
    std::vector<int> res_alias;
    queries.reserve(512);
    uniq_k.reserve(512);
    int rcnt[1024];

    #ifdef _OPENMP
    #pragma omp for schedule(dynamic, 4)
    #endif
    for (int bi = 0; bi < n_nb; ++bi) {
      const int b = needed_bins[bi];
      const double* g1_row = g1.data() + static_cast<size_t>(b / bs) * bs;
      const double* g2_row = g2.data() + static_cast<size_t>(b % bs) * bs;

      // 1. Collect queries for needed peaks in bin b and populate L1 qbits
      queries.clear();
      uniq_k.clear();
      const int s = bin_off[b];
      const int e = bin_off[b + 1];
      for (int idx = s; idx < e; ++idx) {
        const int nid = peak_to_needed[bin_peaks[idx]];
        if (nid < 0) continue;
        const double* u_row = U_needed.data() + static_cast<size_t>(nid) * n_iter;
        const int base_pos = nid * n_iter;
        for (int it = 0; it < n_iter; ++it) {
          const double rU = u_row[it] * dn_peaks;
          int k = static_cast<int>(rU);
          if (k >= n_peaks) k = n_peaks - 1;
          queries.push_back({k, base_pos + it, rU - static_cast<double>(k)});
          const uint64_t bit = 1ULL << (k & 63);
          uint64_t& w = qbits[k >> 6];
          if ((w & bit) == 0ULL) {
            w |= bit;
            uniq_k.push_back(k);
          }
        }
      }
      std::sort(uniq_k.begin(), uniq_k.end());
      const int m = static_cast<int>(uniq_k.size());
      res_q.assign(m, 1.0);
      res_alias = uniq_k;

      // 2. Compute scaled bin weights bin_q[tb] AND collect ONLY large peaks (bin_q >= 1.0)
      double sum_p = 0.0;
      for (int ti = 0; ti < n_neb; ++ti) {
        const double pval = g1_row[neb_i1[ti]] * g2_row[neb_i2[ti]];
        bin_q[nonempty_bins[ti]] = pval;
        sum_p += pval;
      }
      const double scale = dn_peaks / sum_p;
      L_asc.clear();
      for (int ti = 0; ti < n_neb; ++ti) {
        const int tb = nonempty_bins[ti];
        const double bq = (bin_q[tb] * neb_inv_den[ti]) * scale;
        bin_q[tb] = bq;
        if (bq >= 1.0) {
          const int bs_lo = bin_off[tb];
          const int bs_hi = bin_off[tb + 1];
          L_asc.insert(L_asc.end(), bin_peaks.begin() + bs_lo, bin_peaks.begin() + bs_hi);
        }
      }

      const int n_L = static_cast<int>(L_asc.size());
      const int n_small = n_peaks - n_L;
      if (n_small > 0 && n_L > 0) {
        // 3. Sort L_asc ascending (2-pass 10-bit radix when n_peaks <= 1048576)
        if (n_L > 256 && n_peaks <= 1048576) {
          L_tmp.resize(n_L);
          const int* src = L_asc.data();
          int* dst = L_tmp.data();
          std::memset(rcnt, 0, sizeof(rcnt));
          for (int t = 0; t < n_L; ++t) rcnt[src[t] & 1023]++;
          int acc = 0;
          for (int k = 0; k < 1024; ++k) { const int c = rcnt[k]; rcnt[k] = acc; acc += c; }
          for (int t = 0; t < n_L; ++t) dst[rcnt[src[t] & 1023]++] = src[t];

          int* dst2 = L_asc.data();
          std::memset(rcnt, 0, sizeof(rcnt));
          for (int t = 0; t < n_L; ++t) rcnt[(dst[t] >> 10) & 1023]++;
          acc = 0;
          for (int k = 0; k < 1024; ++k) { const int c = rcnt[k]; rcnt[k] = acc; acc += c; }
          for (int t = 0; t < n_L; ++t) dst2[rcnt[(dst[t] >> 10) & 1023]++] = dst[t];
        } else {
          std::sort(L_asc.begin(), L_asc.end());
        }

        // Build L_desc (descending order matching walker_ProbSampleReplace L) and L_q
        L_desc.resize(n_L);
        L_q.resize(n_L);
        const double* bq_p = bin_q.data();
        const int* la_p = L_asc.data();
        int* ld_p = L_desc.data();
        double* lq_p = L_q.data();
        for (int t = 0; t < n_L; ++t) {
          const int pk = la_p[n_L - 1 - t];
          ld_p[t] = pk;
          lq_p[t] = bq_p[bm_ptr[pk]];
        }

        // 4. Direct zero-HL, zero-q_hl streaming Walker pairing!
        // Phase A: stream ONLY small intervals [j_start, j_end) directly from uint16_t bin_mem
        // using monotonic register pointer next_q (zero qbits/lower_bound/k_paired in Phase A!).
        int L_pos = 0;
        int cur_j = ld_p[0];
        double cur_qj = lq_p[0];
        const uint64_t* qb_p = qbits.data();
        const int* uq_p = uniq_k.data();
        int q_pos = 0;
        int next_q = (m > 0) ? uq_p[0] : n_peaks;
        const int n_m1 = n_peaks - 1;
        bool done = false;

        for (int seg = 0; seg <= n_L; ++seg) {
          const int j_start = (seg == 0) ? 0 : (la_p[seg - 1] + 1);
          const int j_end = (seg == n_L) ? n_peaks : la_p[seg];
          if (next_q < j_start) {
            while (q_pos < m && uq_p[q_pos] < j_start) ++q_pos;
            next_q = (q_pos < m) ? uq_p[q_pos] : n_peaks;
          }
          for (int j = j_start; j < j_end; ++j) {
            const double qi = bq_p[bm_ptr[j]];
            if (j == next_q) {
              res_q[q_pos] = qi;
              res_alias[q_pos] = cur_j;
              ++q_pos;
              next_q = (q_pos < m) ? uq_p[q_pos] : n_peaks;
            }
            cur_qj += qi - 1.0;
            if (cur_qj < 1.0) {
              lq_p[L_pos] = cur_qj;
              ++L_pos;
              if (L_pos >= n_L) { done = true; break; }
              cur_j = ld_p[L_pos];
              cur_qj = lq_p[L_pos];
            }
          }
          if (done) break;
        }

        // Phase B: pair any large peaks that dropped < 1.0 (at L_desc[0 .. L_pos-1])
        int k_paired = n_small;
        while (!done && k_paired < n_m1) {
          const int hl_i = k_paired - n_small;
          const int i = ld_p[hl_i];
          const double qi = lq_p[hl_i];
          if ((qb_p[i >> 6] >> (i & 63)) & 1ULL) {
            const int pos = static_cast<int>(
                std::lower_bound(uniq_k.begin(), uniq_k.end(), i) - uniq_k.begin());
            res_q[pos] = qi;
            res_alias[pos] = cur_j;
          }
          cur_qj += qi - 1.0;
          ++k_paired;
          if (cur_qj < 1.0) {
            lq_p[L_pos] = cur_qj;
            ++L_pos;
            if (L_pos >= n_L) break;
            cur_j = ld_p[L_pos];
            cur_qj = lq_p[L_pos];
          }
        }
      }

      // 5. Resolve queries and clear only touched qbits words
      for (const DrawQuery& dq : queries) {
        const int pos = static_cast<int>(
            std::lower_bound(uniq_k.begin(), uniq_k.end(), dq.k) - uniq_k.begin());
        bg_needed[dq.out_pos] = (dq.frac < res_q[pos]) ? dq.k : res_alias[pos];
      }
      for (int k : uniq_k) {
        qbits[k >> 6] = 0ULL;
      }
    }
  }
  mark("bg_walker_sample");
  Rcpp::checkUserInterrupt();

  // 4. Collect unique unranked background peaks from bg_needed, extract CSR & rank
  std::vector<int> bg_to_compact(n_peaks, -1);
  std::vector<int> bg_nnz;
  int n_ubg_new = 0;
  const size_t total_bg_entries = static_cast<size_t>(n_ukeep) * n_iter;
  if (row_nnz_p) bg_nnz.reserve(std::min<size_t>(n_peaks, total_bg_entries));
  for (size_t idx = 0; idx < total_bg_entries; ++idx) {
    const int bp0 = bg_needed[idx];
    if (obs_to_compact[bp0] < 0 && bg_to_compact[bp0] < 0) {
      bg_to_compact[bp0] = n_ubg_new++;
      if (row_nnz_p) bg_nnz.push_back(row_nnz_p[bp0]);
    }
  }

  SparseCsr bg_csr;
  extract_csc_subset_to_csr(ap, ai, ax, n_cells, bg_to_compact, n_ubg_new,
                            row_nnz_p ? bg_nnz.data() : nullptr,
                            normalize, cell_means, n_threads, bg_csr);
  mark("extract_bg_csr");
  Rcpp::checkUserInterrupt();

  #ifdef _OPENMP
  #pragma omp parallel num_threads(n_threads) if(n_threads > 1 && n_ubg_new >= 64)
  #endif
  {
    SparseRankScratch sc;
    sc.reserve(256);
    #ifdef _OPENMP
    #pragma omp for schedule(dynamic, 64)
    #endif
    for (int cid = 0; cid < n_ubg_new; ++cid) {
      const int s = bg_csr.row_ptr[cid];
      const int k = bg_csr.row_ptr[cid + 1] - s;
      bg_csr.zero_var[cid] = rank_sparse_unit_fast_inplace(
          bg_csr.val.data() + s, k, n_cells, sc) ? 1 : 0;
    }
  }
  mark("rank_bg_peaks");

  // 5. Gene-grouped sparse-dense dot products + exact two-pass Z-test
  std::vector<int> gene_counts(n_ug, 0);
  for (int ki = 0; ki < n_keep; ++ki) gene_counts[pair_g[keep_idx[ki]]]++;
  std::vector<int> gene_off(n_ug + 1, 0);
  for (int g = 0; g < n_ug; ++g) gene_off[g + 1] = gene_off[g] + gene_counts[g];
  std::vector<int> gene_pairs(n_keep);
  {
    std::vector<int> cur(gene_off.begin(), gene_off.begin() + n_ug);
    for (int ki = 0; ki < n_keep; ++ki) {
      gene_pairs[cur[pair_g[keep_idx[ki]]]++] = ki;
    }
  }

  Rcpp::IntegerVector out_keep(n_keep);
  Rcpp::NumericVector out_robs(n_keep);
  Rcpp::NumericVector out_pval(n_keep);
  int* out_keep_p = INTEGER(out_keep);
  double* out_robs_p = REAL(out_robs);
  double* out_pval_p = REAL(out_pval);

  for (int ki = 0; ki < n_keep; ++ki) {
    out_keep_p[ki] = keep_idx[ki] + 1;
    out_robs_p[ki] = r_obs[keep_idx[ki]];
  }

  int any_na_bg = 0;
  const double inv_n_iter = 1.0 / static_cast<double>(n_iter);
  const double inv_n_iter_m1 = 1.0 / static_cast<double>(n_iter - 1);

  #ifdef _OPENMP
  #pragma omp parallel num_threads(n_threads) reduction(|:any_na_bg) if(n_threads > 1 && n_keep >= 16)
  #endif
  {
    std::vector<double> rb(n_iter);
    #ifdef _OPENMP
    #pragma omp for schedule(dynamic, 4)
    #endif
    for (int g = 0; g < n_ug; ++g) {
      const int gs = gene_off[g];
      const int ge = gene_off[g + 1];
      if (gs == ge) continue;
      const double* ug = U_gene.data() + static_cast<size_t>(g) * n_cells;
      const bool gzv = (gene_zv[g] != 0);

      for (int idx = gs; idx < ge; ++idx) {
        const int ki = gene_pairs[idx];
        const int nid = keep_p_needed[ki];
        if (gzv) {
          any_na_bg = 1;
          out_pval_p[ki] = NA_REAL;
          continue;
        }
        const int* bg_row = bg_needed.data() + static_cast<size_t>(nid) * n_iter;
        bool row_na = false;
        double sum1 = 0.0;
        for (int it = 0; it < n_iter; ++it) {
          const int bp0 = bg_row[it];
          double rv = 0.0;
          const int ocid = obs_to_compact[bp0];
          if (ocid >= 0) {
            if (obs_csr.zero_var[ocid]) { row_na = true; break; }
            const int s = obs_csr.row_ptr[ocid];
            const int k = obs_csr.row_ptr[ocid + 1] - s;
            rv = sparse_dot(obs_csr.col_idx.data() + s, obs_csr.val.data() + s, k, ug);
          } else {
            const int bcid = bg_to_compact[bp0];
            if (bg_csr.zero_var[bcid]) { row_na = true; break; }
            const int s = bg_csr.row_ptr[bcid];
            const int k = bg_csr.row_ptr[bcid + 1] - s;
            rv = sparse_dot(bg_csr.col_idx.data() + s, bg_csr.val.data() + s, k, ug);
          }
          rb[it] = rv;
          sum1 += rv;
        }
        if (row_na) {
          any_na_bg = 1;
          out_pval_p[ki] = NA_REAL;
          continue;
        }
        double m = sum1 * inv_n_iter;
        double s2 = 0.0;
        for (int it = 0; it < n_iter; ++it) s2 += (rb[it] - m);
        m += s2 * inv_n_iter;
        double ss = 0.0;
        for (int it = 0; it < n_iter; ++it) {
          const double d = rb[it] - m;
          ss += d * d;
        }
        const double sd = std::sqrt(ss * inv_n_iter_m1);
        const double tol = 32 * std::numeric_limits<double>::epsilon() * n_cells;
        out_pval_p[ki] = sd <= tol && std::abs(out_robs_p[ki] - m) <= tol
          ? -1.0 : 1.0 - Rf_pnorm5(out_robs_p[ki], m, sd, 1, 0);
      }
    }
  }
  mark("bg_cor_ztest");

  // Only ambiguous rows need their sampled indices back on the R thread.
  int ambiguous = std::count(out_pval_p, out_pval_p + n_keep, -1.0);
  Rcpp::IntegerMatrix retry_bg(ambiguous, n_iter);
  if (ambiguous) {
    int row = 0;
    for (int ki = 0; ki < n_keep; ++ki) {
      if (out_pval_p[ki] != -1.0) continue;
      const size_t off = static_cast<size_t>(keep_p_needed[ki]) * n_iter;
      for (int it = 0; it < n_iter; ++it) retry_bg(row, it) = bg_needed[off + it] + 1;
      ++row;
    }
  }
  return Rcpp::List::create(
    Rcpp::Named("retry_bg") = retry_bg,
    Rcpp::Named("keep_idx") = out_keep,
    Rcpp::Named("rObs") = out_robs,
    Rcpp::Named("pvalZ") = out_pval,
    Rcpp::Named("has_na_bg") = (any_na_bg != 0)
  );
}

// ============================================================================
// Op 4: Single-pass ATAC dgCMatrix validation + exact col_means + row_sums + row_nnz
// ============================================================================
static SEXP az_figr_atac_stats(Rcpp::List args) {
  Rcpp::IntegerVector p_v = args["p"];
  Rcpp::IntegerVector i_v = args["i"];
  Rcpp::NumericVector x_v = args["x"];
  const int n_peaks = Rcpp::as<int>(args["n_peaks"]);
  const int n_cells = Rcpp::as<int>(args["n_cells"]);
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const int n_threads = figr_safe_threads(req_threads);

  const int* p = INTEGER(p_v);
  const int* ii = INTEGER(i_v);
  const double* x = REAL(x_v);

  Rcpp::NumericVector col_means(n_cells);
  Rcpp::NumericVector row_sums(n_peaks);
  Rcpp::IntegerVector row_nnz(n_peaks);
  double* cm_p = REAL(col_means);
  double* rs_p = REAL(row_sums);
  int* rn_p = INTEGER(row_nnz);
  std::fill(rs_p, rs_p + n_peaks, 0.0);
  std::fill(rn_p, rn_p + n_peaks, 0);

  const double dn_peaks = static_cast<double>(n_peaks);
  int bad_x = 0;
  int zero_cm = 0;

  if (n_threads <= 1 || p[n_cells] < 500000) {
    for (int c = 0; c < n_cells; ++c) {
      const int s = p[c];
      const int e = p[c + 1];
      double csum = 0.0;
      for (int k = s; k < e; ++k) {
        const double v = x[k];
        if (!std::isfinite(v)) bad_x = 1;
        csum += v;
        const int r = ii[k];
        rs_p[r] += v;
        rn_p[r]++;
      }
      const double cm = csum / dn_peaks;
      cm_p[c] = cm;
      if (cm == 0.0) zero_cm = 1;
    }
  } else {
    const int eff_t = std::min(n_threads, 8);
    std::vector<std::vector<double>> tls_rs(eff_t);
    std::vector<std::vector<int>> tls_rn(eff_t);
    #ifdef _OPENMP
    #pragma omp parallel num_threads(eff_t) reduction(|:bad_x,zero_cm)
    #endif
    {
      #ifdef _OPENMP
      const int tid = omp_get_thread_num();
      const int nt = omp_get_num_threads();
      #else
      const int tid = 0;
      const int nt = 1;
      #endif
      tls_rs[tid].assign(n_peaks, 0.0);
      tls_rn[tid].assign(n_peaks, 0);
      double* lrs = tls_rs[tid].data();
      int* lrn = tls_rn[tid].data();
      const int c_lo = (static_cast<int64_t>(n_cells) * tid) / nt;
      const int c_hi = (static_cast<int64_t>(n_cells) * (tid + 1)) / nt;
      for (int c = c_lo; c < c_hi; ++c) {
        const int s = p[c];
        const int e = p[c + 1];
        double csum = 0.0;
        for (int k = s; k < e; ++k) {
          const double v = x[k];
          if (!std::isfinite(v)) bad_x = 1;
          csum += v;
          const int r = ii[k];
          lrs[r] += v;
          lrn[r]++;
        }
        const double cm = csum / dn_peaks;
        cm_p[c] = cm;
        if (cm == 0.0) zero_cm = 1;
      }
    }
    std::vector<int> active_t;
    active_t.reserve(eff_t);
    for (int t = 0; t < eff_t; ++t) {
      if (!tls_rs[t].empty()) active_t.push_back(t);
    }
    const int n_active_t = static_cast<int>(active_t.size());
    #ifdef _OPENMP
    #pragma omp parallel for num_threads(eff_t) schedule(static)
    #endif
    for (int r = 0; r < n_peaks; ++r) {
      double s = 0.0;
      int nn = 0;
      for (int ai = 0; ai < n_active_t; ++ai) {
        const int t = active_t[ai];
        s += tls_rs[t][r];
        nn += tls_rn[t][r];
      }
      rs_p[r] = s;
      rn_p[r] = nn;
    }
  }

  bool any_zero_row = false;
  for (int r = 0; r < n_peaks; ++r) {
    if (rs_p[r] == 0.0) {
      any_zero_row = true;
      break;
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("has_bad_x") = (bad_x != 0),
    Rcpp::Named("has_zero_col_mean") = (zero_cm != 0),
    Rcpp::Named("any_zero_row") = any_zero_row,
    Rcpp::Named("col_means") = col_means,
    Rcpp::Named("row_sums") = row_sums,
    Rcpp::Named("row_nnz") = row_nnz
  );
}

// ============================================================================
// Op 5: Exact TSS-flank x peak-summit interval overlap (0-S4 overhead)
// ============================================================================
static SEXP az_figr_find_overlaps(Rcpp::List args) {
  // TSS GRanges slots (full TSSg + 1-based tss_idx selecting genesToKeep)
  Rcpp::IntegerVector t_svals = args["tss_seq_vals"];
  Rcpp::IntegerVector t_slens = args["tss_seq_lens"];
  Rcpp::CharacterVector t_slevs = args["tss_seq_levels"];
  Rcpp::IntegerVector t_starts = args["tss_starts"];
  Rcpp::IntegerVector t_widths = args["tss_widths"];
  Rcpp::IntegerVector t_str_vals = args["tss_str_vals"];
  Rcpp::IntegerVector t_str_lens = args["tss_str_lens"];
  Rcpp::IntegerVector tss_idx = args["tss_idx"];
  const int64_t pad = static_cast<int64_t>(Rcpp::as<double>(args["window_pad"]));

  // Peak GRanges slots
  Rcpp::IntegerVector p_svals = args["pk_seq_vals"];
  Rcpp::IntegerVector p_slens = args["pk_seq_lens"];
  Rcpp::CharacterVector p_slevs = args["pk_seq_levels"];
  Rcpp::IntegerVector p_starts = args["pk_starts"];
  Rcpp::IntegerVector p_widths = args["pk_widths"];
  Rcpp::IntegerVector p_str_vals = args["pk_str_vals"];
  Rcpp::IntegerVector p_str_lens = args["pk_str_lens"];

  const int n_tss_all = t_starts.size();
  const int n_q = tss_idx.size();
  const int n_p = p_starts.size();

  if (n_q == 0 || n_p == 0) {
    return Rcpp::List::create(
      Rcpp::Named("ok") = true,
      Rcpp::Named("query_hits") = Rcpp::IntegerVector(0),
      Rcpp::Named("subject_hits") = Rcpp::IntegerVector(0)
    );
  }

  // Expand TSS seqnames and strands
  std::vector<int> t_chr_lv(n_tss_all);
  {
    const int* sv = INTEGER(t_svals);
    const int* sl = INTEGER(t_slens);
    int pos = 0;
    for (int r = 0; r < t_svals.size(); ++r) {
      const int lv = sv[r] - 1;
      const int len = sl[r];
      for (int k = 0; k < len; ++k) t_chr_lv[pos++] = lv;
    }
    if (pos != n_tss_all) return Rcpp::List::create(Rcpp::Named("ok") = false);
  }
  std::vector<uint8_t> t_strand(n_tss_all);
  {
    const int* sv = INTEGER(t_str_vals);
    const int* sl = INTEGER(t_str_lens);
    int pos = 0;
    for (int r = 0; r < t_str_vals.size(); ++r) {
      const uint8_t st = static_cast<uint8_t>(sv[r]);
      const int len = sl[r];
      for (int k = 0; k < len; ++k) t_strand[pos++] = st;
    }
    if (pos != n_tss_all) return Rcpp::List::create(Rcpp::Named("ok") = false);
  }

  // Map peak seqlevels to compact chromosome IDs
  const int n_plevs = p_slevs.size();
  std::unordered_map<std::string, int> chr_name_to_id;
  chr_name_to_id.reserve(n_plevs * 2 + 1);
  for (int l = 0; l < n_plevs; ++l) {
    SEXP s = p_slevs[l];
    if (s != NA_STRING) chr_name_to_id.emplace(CHAR(s), l);
  }

  // Expand peak strands
  std::vector<uint8_t> p_strand(n_p);
  {
    const int* sv = INTEGER(p_str_vals);
    const int* sl = INTEGER(p_str_lens);
    int pos = 0;
    for (int r = 0; r < p_str_vals.size(); ++r) {
      const uint8_t st = static_cast<uint8_t>(sv[r]);
      const int len = sl[r];
      for (int k = 0; k < len; ++k) p_strand[pos++] = st;
    }
    if (pos != n_p) return Rcpp::List::create(Rcpp::Named("ok") = false);
  }

  // Bucket peak summits by peak seqlevel
  struct PeakSummit {
    int64_t pos;
    int idx1;
    uint8_t strand;
  };
  std::vector<std::vector<PeakSummit>> chr_peaks(n_plevs);
  {
    const int* sv = INTEGER(p_svals);
    const int* sl = INTEGER(p_slens);
    const int* ps = INTEGER(p_starts);
    const int* pw = INTEGER(p_widths);
    // Count per chromosome first
    std::vector<int> cnt(n_plevs, 0);
    int total = 0;
    for (int r = 0; r < p_svals.size(); ++r) {
      const int lv = sv[r] - 1;
      if (lv < 0 || lv >= n_plevs) return Rcpp::List::create(Rcpp::Named("ok") = false);
      cnt[lv] += sl[r];
      total += sl[r];
    }
    if (total != n_p) return Rcpp::List::create(Rcpp::Named("ok") = false);
    for (int l = 0; l < n_plevs; ++l) {
      if (cnt[l] > 0) chr_peaks[l].reserve(cnt[l]);
    }
    int p = 0;
    for (int r = 0; r < p_svals.size(); ++r) {
      const int lv = sv[r] - 1;
      const int len = sl[r];
      auto& vec = chr_peaks[lv];
      for (int k = 0; k < len; ++k, ++p) {
        const uint8_t st = p_strand[p];
        const int64_t s1 = static_cast<int64_t>(ps[p]);
        const int64_t w1 = static_cast<int64_t>(pw[p]);
        // Exact IRanges::resize(width = 1, fix = "center") for all strands (+, -, *)
        const int64_t summit = s1 + ((w1 - 1) / 2);
        vec.push_back({summit, p + 1, st});
      }
    }
  }

  // Sort peaks within each chromosome by (summit ASC, idx1 ASC) if not already sorted
  for (int l = 0; l < n_plevs; ++l) {
    auto& vec = chr_peaks[l];
    if (vec.size() <= 1) continue;
    bool sorted = true;
    for (size_t i = 1; i < vec.size(); ++i) {
      if (vec[i].pos < vec[i - 1].pos ||
          (vec[i].pos == vec[i - 1].pos && vec[i].idx1 < vec[i - 1].idx1)) {
        sorted = false;
        break;
      }
    }
    if (!sorted) {
      std::sort(vec.begin(), vec.end(), [](const PeakSummit& a, const PeakSummit& b) {
        if (a.pos != b.pos) return a.pos < b.pos;
        return a.idx1 < b.idx1;
      });
    }
  }

  // Map TSS seqlevels -> peak seqlevels
  const int n_tlevs = t_slevs.size();
  std::vector<int> tlev_to_plev(n_tlevs, -1);
  for (int l = 0; l < n_tlevs; ++l) {
    SEXP s = t_slevs[l];
    if (s == NA_STRING) continue;
    auto it = chr_name_to_id.find(CHAR(s));
    if (it != chr_name_to_id.end()) tlev_to_plev[l] = it->second;
  }

  const int* ts_p = INTEGER(t_starts);
  const int* tw_p = INTEGER(t_widths);
  const int* tidx_p = INTEGER(tss_idx);

  std::vector<int> out_q;
  std::vector<int> out_s;
  out_q.reserve(static_cast<size_t>(n_q) * 16u);
  out_s.reserve(static_cast<size_t>(n_q) * 16u);
  std::vector<int> q_hits;
  q_hits.reserve(64);

  for (int qi = 0; qi < n_q; ++qi) {
    const int ti = tidx_p[qi] - 1;
    if (ti < 0 || ti >= n_tss_all) return Rcpp::List::create(Rcpp::Named("ok") = false);
    const int plv = tlev_to_plev[t_chr_lv[ti]];
    if (plv < 0) continue;
    const auto& vec = chr_peaks[plv];
    if (vec.empty()) continue;

    const uint8_t qst = t_strand[ti];
    const int64_t s1 = static_cast<int64_t>(ts_p[ti]);
    const int64_t w1 = static_cast<int64_t>(tw_p[ti]);
    // Exact GenomicRanges::flank(width = pad, both = TRUE)
    int64_t f_lo, f_hi;
    if (qst == 2) {
      const int64_t e1 = s1 + w1 - 1;
      f_lo = e1 - pad + 1;
      f_hi = e1 + pad;
    } else {
      f_lo = s1 - pad;
      f_hi = s1 + pad - 1;
    }

    auto it = std::lower_bound(vec.begin(), vec.end(), f_lo,
                               [](const PeakSummit& a, int64_t val) { return a.pos < val; });
    q_hits.clear();
    for (; it != vec.end() && it->pos <= f_hi; ++it) {
      if (qst == 3 || it->strand == 3 || qst == it->strand) {
        q_hits.push_back(it->idx1);
      }
    }
    if (q_hits.size() > 1) {
      std::sort(q_hits.begin(), q_hits.end());
    }
    const int q1 = qi + 1;
    for (int sh : q_hits) {
      out_q.push_back(q1);
      out_s.push_back(sh);
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("ok") = true,
    Rcpp::Named("query_hits") = Rcpp::wrap(out_q),
    Rcpp::Named("subject_hits") = Rcpp::wrap(out_s)
  );
}

}  // namespace

// [[Rcpp::export]]
SEXP az_figr_exec(int op, Rcpp::List args) {
  switch (op) {
    case 1: return az_figr_sparse_spearman(args);
    case 2: return az_figr_twobit_gc_bias(args);
    case 3: return az_figr_fused_cor_bg(args);
    case 4: return az_figr_atac_stats(args);
    case 5: return az_figr_find_overlaps(args);
    default: Rcpp::stop("az_figr_exec: unknown op %d", op);
  }
  return R_NilValue;
}
