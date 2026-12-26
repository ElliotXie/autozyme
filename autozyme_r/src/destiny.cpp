// destiny_fast.cpp — Lossless native acceleration kernels for destiny::DiffusionMap
// Uses header-only single-threaded Eigen SIMD GEMM (EIGEN_DONT_PARALLELIZE) inside
// OpenMP parallel loops: ZERO OpenBLAS/OpenMP thread-pool contention, ZERO locks/atomics.
// Implements:
//   1. az_destiny_duplicated_rows: Parallel O(n*d) exact row duplicate detection
//   2. az_destiny_diffusion_core:  Three-regime exact kNN + fused symmetric transition builder:
//      - Dense-k direct (n <= 8192 && k > n/8): symmetric lower-tri Eigen GEMM + in-place
//        thresholding & compaction (ZERO edge buffers, ZERO random-write bucketing!)
//      - Sparse-k tiled (n > 2048 && k <= n/8): 1-factorized round-robin symmetric L2-tiled
//        Eigen GEMM + lock-free exact top-k heaps
//      - General fallback: per-thread row-block Eigen GEMM + nth_element
//   3. az_destiny_sym_spmv:        OpenMP-parallel balanced symmetric SpMV on dsCMatrix (uplo='U')

// [[Rcpp::depends(RcppEigen)]]
#define EIGEN_DONT_PARALLELIZE
#define EIGEN_NO_DEBUG
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif
#include <RcppEigen.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace Rcpp;

namespace {

using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMatConstMap = Eigen::Map<const RowMat>;
using RowMatMap = Eigen::Map<RowMat>;

// Bound all implicit products (including thread-local tiles and heap padding)
// before allocation. Leave room for signed block offsets and CSC sentinels.
inline void check_workspace(int n, int d, int k, int threads) {
  if (n < 1 || n > INT_MAX - 1024 || d < 1 || threads < 1 || threads > 1024 ||
      static_cast<int64_t>(n) * k > INT_MAX ||
      static_cast<size_t>(n) > SIZE_MAX / 32 / std::max({d, k + 16, threads, 8192}))
    stop("Unsupported diffusion workspace dimensions");
}

struct DistIdx {
  double dist;
  int idx;
};

inline bool dist_idx_less(const DistIdx& a, const DistIdx& b) {
  return (a.dist < b.dist) || (a.dist == b.dist && a.idx < b.idx);
}

inline bool dist_idx_heap_greater(const DistIdx& a, const DistIdx& b) {
  return (a.dist > b.dist) || (a.dist == b.dist && a.idx > b.idx);
}

inline void max_heap_sift_up(DistIdx* h, int pos) {
  DistIdx v = h[pos];
  while (pos > 0) {
    int parent = (pos - 1) >> 1;
    if (dist_idx_heap_greater(v, h[parent])) {
      h[pos] = h[parent];
      pos = parent;
    } else {
      break;
    }
  }
  h[pos] = v;
}

inline void max_heap_sift_down(DistIdx* h, int sz, int pos) {
  DistIdx v = h[pos];
  int half = sz >> 1;
  while (pos < half) {
    int left = (pos << 1) + 1;
    int right = left + 1;
    int best = left;
    if (right < sz && dist_idx_heap_greater(h[right], h[left])) {
      best = right;
    }
    if (dist_idx_heap_greater(h[best], v)) {
      h[pos] = h[best];
      pos = best;
    } else {
      break;
    }
  }
  h[pos] = v;
}

inline void max_heap_push_fast(DistIdx* h, int& sz, int cap, double d, int j, double& thresh) {
  DistIdx cand{d, j};
  if (sz < cap) {
    h[sz] = cand;
    max_heap_sift_up(h, sz);
    ++sz;
    if (sz == cap) {
      thresh = h[0].dist;
    }
  } else if (dist_idx_less(cand, h[0])) {
    h[0] = cand;
    max_heap_sift_down(h, cap, 0);
    thresh = h[0].dist;
  }
}

inline double exact_euclidean_d2(const double* a, const double* b, int d) {
  double s = 0.0;
  for (int m = 0; m < d; ++m) {
    double diff = a[m] - b[m];
    s += diff * diff;
  }
  return s;
}

inline double exact_cosine_dist(const double* a, const double* b, int d) {
  double dot = 0.0;
  for (int m = 0; m < d; ++m) {
    dot += a[m] * b[m];
  }
  double val = 1.0 - dot;
  return val < 0.0 ? 0.0 : val;
}

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t canon_double_bits(double v) {
  if (v == 0.0) v = 0.0; // normalize -0.0 to +0.0
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(uint64_t));
  return bits;
}

struct EdgeUD {
  int u;
  double d;
};

} // namespace

// [[Rcpp::export(rng = false)]]
LogicalVector az_destiny_duplicated_rows(NumericMatrix X, int n_threads = 1) {
  const int n = X.nrow();
  const int d = X.ncol();
  check_workspace(n, d, 0, n_threads);
  LogicalVector dupes(n, false);
  if (n <= 1) return dupes;

  if (n_threads < 1) n_threads = 1;
#ifndef _OPENMP
  n_threads = 1;
#endif

  const double* xptr = REAL(X);
  std::vector<uint64_t> hashes(n);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
  for (int i = 0; i < n; ++i) {
    uint64_t h = 0x123456789abcdef0ULL;
    for (int c = 0; c < d; ++c) {
      double v = xptr[static_cast<size_t>(c) * static_cast<size_t>(n) + i];
      h = splitmix64(h ^ canon_double_bits(v));
    }
    hashes[i] = h;
  }

  size_t cap = 16;
  while (cap < static_cast<size_t>(n) * 2) cap <<= 1;
  const size_t mask = cap - 1;
  std::vector<int> table(cap, -1);

  for (int i = 0; i < n; ++i) {
    const uint64_t hi = hashes[i];
    size_t slot = static_cast<size_t>(hi) & mask;
    bool found = false;
    while (table[slot] != -1) {
      int j = table[slot];
      if (hashes[j] == hi) {
        bool eq = true;
        for (int c = 0; c < d; ++c) {
          size_t off = static_cast<size_t>(c) * static_cast<size_t>(n);
          if (xptr[off + i] != xptr[off + j]) {
            eq = false;
            break;
          }
        }
        if (eq) {
          found = true;
          break;
        }
      }
      slot = (slot + 1) & mask;
    }
    if (found) {
      dupes[i] = true;
    } else {
      table[slot] = i;
    }
  }
  return dupes;
}

// [[Rcpp::export(rng = false)]]
List az_destiny_diffusion_core(NumericMatrix X_in,
                         int k,
                         std::string distance,
                         IntegerVector n_local_1based,
                         Nullable<NumericVector> sigma_in,
                         bool density_norm,
                         int n_threads) {
  const int n = X_in.nrow();
  const int d = X_in.ncol();
  if (k <= 0 || k >= n) {
    stop("az_destiny_diffusion_core: k must satisfy 0 < k < nrow(X)");
  }
  check_workspace(n, d, k, n_threads);
  if (n_local_1based.size() > INT_MAX) stop("Too many local ranks");
  const bool is_euclidean = (distance == "euclidean");
  const bool is_cosine = (distance == "cosine");
  if (!is_euclidean && !is_cosine) {
    stop("az_destiny_diffusion_core: unsupported distance '%s'", distance.c_str());
  }
  if (n_threads < 1) n_threads = 1;
#ifndef _OPENMP
  n_threads = 1;
#endif

  const bool local_sigma = sigma_in.isNull();
  int max_n_local = 0;
  std::vector<int> n_local_0;
  if (local_sigma) {
    n_local_0.resize(n_local_1based.size());
    for (int idx = 0; idx < n_local_1based.size(); ++idx) {
      if (n_local_1based[idx] < 1) stop("Invalid local rank");
      int v = n_local_1based[idx] - 1;
      if (v < 0 || v >= k) stop("n_local out of range");
      n_local_0[idx] = v;
      if (v + 1 > max_n_local) max_n_local = v + 1;
    }
  }

  // 1. Copy column-major R matrix to row-major X (n x d), computing norm2 (or centering+normalizing for cosine)
  const double* xptr = REAL(X_in);
  std::unique_ptr<double[]> X_arr(new double[static_cast<size_t>(n) * static_cast<size_t>(d)]);
  double* X_data = X_arr.get();
  std::vector<double> norm2(n, 0.0);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
  for (int i = 0; i < n; ++i) {
    double* row = X_data + static_cast<size_t>(i) * static_cast<size_t>(d);
    if (is_euclidean) {
      double s2 = 0.0;
      for (int c = 0; c < d; ++c) {
        double v = xptr[static_cast<size_t>(c) * static_cast<size_t>(n) + i];
        row[c] = v;
        s2 += v * v;
      }
      norm2[i] = s2;
    } else {
      double mean = 0.0;
      for (int c = 0; c < d; ++c) {
        double v = xptr[static_cast<size_t>(c) * static_cast<size_t>(n) + i];
        row[c] = v;
        mean += v;
      }
      mean /= static_cast<double>(d);
      double s2 = 0.0;
      for (int c = 0; c < d; ++c) {
        double v = row[c] - mean;
        row[c] = v;
        s2 += v * v;
      }
      double inv_norm = (s2 > 0.0) ? (1.0 / std::sqrt(s2)) : 0.0;
      for (int c = 0; c < d; ++c) {
        row[c] *= inv_norm;
      }
      norm2[i] = (s2 > 0.0) ? 1.0 : 0.0;
    }
  }

  NumericVector sigma_out;
  double* sigma_out_ptr = nullptr;
  bool scalar_sigma = false;
  double sigma_scalar = 0.0;
  std::vector<double> sig_vec;
  std::vector<double> sig2_vec;

  if (local_sigma) {
    sigma_out = NumericVector(n);
    sigma_out_ptr = REAL(sigma_out);
    sig_vec.resize(n);
    sig2_vec.resize(n);
  } else {
    NumericVector s_in(sigma_in);
    sigma_out = clone(s_in);
    sigma_out_ptr = REAL(sigma_out);
    if (s_in.size() == 1) {
      scalar_sigma = true;
      sigma_scalar = s_in[0];
    } else if (s_in.size() == n) {
      sig_vec.assign(s_in.begin(), s_in.end());
      sig2_vec.resize(n);
      for (int i = 0; i < n; ++i) sig2_vec[i] = sig_vec[i] * sig_vec[i];
    } else {
      stop("sigma must have length 1 or nrow(X)");
    }
  }

  const bool val_is_sq = is_euclidean;
  const double alpha = is_euclidean ? -2.0 : -1.0;
  const double inv_denom = local_sigma ? (1.0 / (2.0 * static_cast<double>(n_local_0.size()))) : 0.0;
  const int nl = static_cast<int>(n_local_0.size());
  const double inv_2sig2 = scalar_sigma ? (1.0 / (2.0 * sigma_scalar * sigma_scalar)) : 0.0;

  const bool use_dense_direct = (n <= 8192 && k > n / 8);
  const bool use_sym_tiled = (!use_dense_direct && n > 2048 && k <= n / 8);

  const int P = n_threads;
  IntegerVector p_out(n + 1);
  IntegerVector i_out;
  NumericVector x_out;
  NumericVector d_out(n);
  double* d_ptr = REAL(d_out);
  std::vector<int> col_splits(P + 1, 0);
  std::vector<double> d_tls(static_cast<size_t>(P) * static_cast<size_t>(n), 0.0);

  if (use_dense_direct) {
    // =========================================================================
    // REGIME 0: Direct Dense-k Symmetric Path (n <= 8192 && k > n/8)
    // Eliminates nn_idx, nn_val, raw_edges, random-write bucketing, and sorting!
    // =========================================================================
    const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
    std::unique_ptr<double[]> D_arr(new double[nn]);
    double* D = D_arr.get();

    // Pass 1: Parallel symmetric lower-triangular Eigen GEMM + exact near-zero refinement
    const int B = 64;
    const int n_blocks = (n + B - 1) / B;

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
      std::vector<double> tile(static_cast<size_t>(B) * static_cast<size_t>(n));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
      for (int b = 0; b < n_blocks; ++b) {
        const int i0 = b * B;
        const int rows = std::min(B, n - i0);
        const int cols = i0 + rows; // only compute j <= i0 + rows - 1 (half FLOPs!)
        RowMatConstMap Xi(X_data + static_cast<size_t>(i0) * static_cast<size_t>(d), rows, d);
        RowMatConstMap Xj(X_data, cols, d);
        RowMatMap T(tile.data(), rows, cols);
        T.noalias() = alpha * (Xi * Xj.transpose());

        for (int r = 0; r < rows; ++r) {
          const int i = i0 + r;
          const double ni = norm2[i];
          const double* xi = X_data + static_cast<size_t>(i) * static_cast<size_t>(d);
          const double* tp = tile.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
          double* dp = D + static_cast<size_t>(i) * static_cast<size_t>(n);
          if (is_euclidean) {
            for (int j = 0; j < i; ++j) {
              double dv = ni + norm2[j] + tp[j];
              double scale = ni + norm2[j];
              if (dv < 1e-2 * scale) {
                dv = exact_euclidean_d2(xi, X_data + static_cast<size_t>(j) * static_cast<size_t>(d), d);
              } else if (dv < 0.0) {
                dv = 0.0;
              }
              dp[j] = dv;
            }
          } else {
            for (int j = 0; j < i; ++j) {
              double dv = 1.0 + tp[j];
              if (dv < 1e-2) {
                dv = exact_cosine_dist(xi, X_data + static_cast<size_t>(j) * static_cast<size_t>(d), d);
              } else if (dv < 0.0) {
                dv = 0.0;
              }
              dp[j] = dv;
            }
          }
          dp[i] = 0.0;
        }
      }
    }

    // Free X early
    X_arr.reset();

    // Pass 2: Parallel cache-tiled mirror lower -> upper so D[i,j] === D[j,i] bit-for-bit
    const int MB = 64;
    const int m_blocks = (n + MB - 1) / MB;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
    for (int bj = 0; bj < m_blocks; ++bj) {
      const int j0 = bj * MB;
      const int j1 = std::min(n, j0 + MB);
      for (int bi = bj; bi < m_blocks; ++bi) {
        const int i0 = bi * MB;
        const int i1 = std::min(n, i0 + MB);
        for (int i = i0; i < i1; ++i) {
          const int j_end = (bi == bj) ? i : j1;
          const double* src = D + static_cast<size_t>(i) * static_cast<size_t>(n);
          for (int j = j0; j < j_end; ++j) {
            D[static_cast<size_t>(j) * static_cast<size_t>(n) + i] = src[j];
          }
        }
      }
    }

    // Pass 3: Parallel exact k-th cutoff (tau_val, tau_idx) and local sigma per row
    std::vector<double> tau_val(n);
    std::vector<int> tau_idx(n);

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
      std::vector<DistIdx> buf(n - 1);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int i = 0; i < n; ++i) {
        const double* row = D + static_cast<size_t>(i) * static_cast<size_t>(n);
        int cnt = 0;
        for (int j = 0; j < i; ++j) buf[cnt++] = {row[j], j};
        for (int j = i + 1; j < n; ++j) buf[cnt++] = {row[j], j};

        std::nth_element(buf.begin(), buf.begin() + (k - 1), buf.begin() + cnt, dist_idx_less);
        tau_val[i] = buf[k - 1].dist;
        tau_idx[i] = buf[k - 1].idx;

        if (local_sigma && max_n_local > 0) {
          std::partial_sort(buf.begin(), buf.begin() + max_n_local, buf.begin() + k, dist_idx_less);
          double sum_s = 0.0;
          for (int m = 0; m < nl; ++m) {
            double v_m = buf[n_local_0[m]].dist;
            sum_s += is_euclidean ? std::sqrt(v_m) : v_m;
          }
          double s = sum_s * inv_denom;
          sigma_out_ptr[i] = s;
          sig_vec[i] = s;
          sig2_vec[i] = s * s;
        }
      }
    }

    // Pass 4: Parallel sequential scan of lower triangle D[v, 0..v-1]
    // In-place kernel weight computation (w > 0) or sentinel (-1.0) + col_nnz[v]
    std::vector<int> col_nnz(n, 0);
    double max_w_global = 0.0;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32) num_threads(n_threads) reduction(max: max_w_global)
#endif
    for (int v = 0; v < n; ++v) {
      double* row_v = D + static_cast<size_t>(v) * static_cast<size_t>(n);
      const double tv = tau_val[v];
      const int tiv = tau_idx[v];
      const double two_sv = scalar_sigma ? 0.0 : (2.0 * sig_vec[v]);
      const double s2v = scalar_sigma ? 0.0 : sig2_vec[v];
      int cnt = 0;

      for (int u = 0; u < v; ++u) {
        const double dv = row_v[u];
        const bool in_v = (dv < tv) || (dv == tv && u <= tiv);
        const bool in_u = in_v || (dv < tau_val[u]) || (dv == tau_val[u] && v <= tau_idx[u]);
        if (in_u) {
          const double d2 = val_is_sq ? dv : (dv * dv);
          double w;
          if (scalar_sigma) {
            w = std::exp(-d2 * inv_2sig2);
          } else {
            const double inv_s2 = 1.0 / (sig2_vec[u] + s2v);
            w = std::sqrt((two_sv * sig_vec[u]) * inv_s2) * std::exp(-d2 * inv_s2);
          }
          if (w > 0.0) {
            if (w > max_w_global) max_w_global = w;
            row_v[u] = w;
            ++cnt;
          } else {
            row_v[u] = -1.0;
          }
        } else {
          row_v[u] = -1.0;
        }
      }
      col_nnz[v] = cnt;
    }

    if (density_norm && max_w_global < std::numeric_limits<double>::epsilon()) {
      stop("The supplied sigma is not large enough. Please select a larger one. "
           "find_sigmas(data) should return one with the right order of magnitude. "
           "(max dist. is %.3e)", max_w_global);
    }

    // Pass 5: Build compacted CSC arrays directly from D[v, 0..v-1] + accumulate d
    p_out[0] = 0;
    int64_t total_nnz64 = 0;
    for (int v = 0; v < n; ++v) {
      total_nnz64 += col_nnz[v];
      if (total_nnz64 > std::numeric_limits<int>::max()) {
        stop("Transition matrix nnz exceeds 32-bit CSC index limit");
      }
      p_out[v + 1] = static_cast<int>(total_nnz64);
    }
    const int nnz = static_cast<int>(total_nnz64);

    i_out = IntegerVector(nnz);
    x_out = NumericVector(nnz);
    int* i_ptr = INTEGER(i_out);
    double* x_ptr = REAL(x_out);
    const int* p_ptr = INTEGER(p_out);

    col_splits[P] = n;
    for (int t = 1; t < P; ++t) {
      int target = static_cast<int>((static_cast<int64_t>(t) * nnz) / P);
      const int* it = std::lower_bound(p_ptr, p_ptr + n + 1, target);
      int col = static_cast<int>(it - p_ptr);
      if (col < col_splits[t - 1]) col = col_splits[t - 1];
      if (col > n) col = n;
      col_splits[t] = col;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int chunk = 0; chunk < P; ++chunk) {
      double* d_loc = d_tls.data() + static_cast<size_t>(chunk) * static_cast<size_t>(n);
      const int c_start = col_splits[chunk];
      const int c_end = col_splits[chunk + 1];
      for (int v = c_start; v < c_end; ++v) {
        if (col_nnz[v] == 0) continue;
        const double* row_v = D + static_cast<size_t>(v) * static_cast<size_t>(n);
        int dst = p_ptr[v];
        double sum_v = 0.0;
        for (int u = 0; u < v; ++u) {
          const double w = row_v[u];
          if (w > 0.0) {
            i_ptr[dst] = u;
            x_ptr[dst] = w;
            ++dst;
            d_loc[u] += w;
            sum_v += w;
          }
        }
        d_loc[v] += sum_v;
      }
    }
    D_arr.reset();
  } else {
    // =========================================================================
    // REGIME B (sparse-k symmetric L2-tiled) & Fallback (large dense-k n>8192)
    // =========================================================================
    const size_t total_raw = static_cast<size_t>(n) * static_cast<size_t>(k);
    std::unique_ptr<int[]> nn_idx_arr(new int[total_raw]);
    std::unique_ptr<double[]> nn_val_arr(new double[total_raw]);
    int* nn_idx = nn_idx_arr.get();
    double* nn_val = nn_val_arr.get();

    if (!use_sym_tiled) {
      const int B = std::min(64, n);
      const int n_blocks = (n + B - 1) / B;
      const int k_cand = std::min(n - 1, k + 16);
      RowMatConstMap Xall(X_data, n, d);

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
      {
        std::vector<double> tile(static_cast<size_t>(B) * static_cast<size_t>(n));
        std::vector<DistIdx> buf(n - 1);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int b = 0; b < n_blocks; ++b) {
          const int i0 = b * B;
          const int rows = std::min(B, n - i0);
          RowMatConstMap Xi(X_data + static_cast<size_t>(i0) * static_cast<size_t>(d), rows, d);
          RowMatMap T(tile.data(), rows, n);
          T.noalias() = alpha * (Xi * Xall.transpose());

          for (int r = 0; r < rows; ++r) {
            const int i = i0 + r;
            const double* rp = tile.data() + static_cast<size_t>(r) * static_cast<size_t>(n);
            const double ni = norm2[i];
            int cnt = 0;
            if (is_euclidean) {
              for (int j = 0; j < i; ++j) buf[cnt++] = {ni + norm2[j] + rp[j], j};
              for (int j = i + 1; j < n; ++j) buf[cnt++] = {ni + norm2[j] + rp[j], j};
            } else {
              for (int j = 0; j < i; ++j) buf[cnt++] = {1.0 + rp[j], j};
              for (int j = i + 1; j < n; ++j) buf[cnt++] = {1.0 + rp[j], j};
            }

            if (k_cand < cnt) {
              std::nth_element(buf.begin(), buf.begin() + k_cand, buf.begin() + cnt, dist_idx_less);
            }

            const double* xi = X_data + static_cast<size_t>(i) * static_cast<size_t>(d);
            const double kth_approx = (k_cand < cnt) ? buf[k_cand].dist : std::numeric_limits<double>::infinity();

            for (int t = 0; t < k_cand; ++t) {
              const int j = buf[t].idx;
              if (is_euclidean) {
                double d2 = buf[t].dist;
                double scale = ni + norm2[j];
                if (k <= 512 || d2 < 1e-2 * scale || std::abs(d2 - kth_approx) <= 1e-6 * scale) {
                  buf[t].dist = exact_euclidean_d2(xi, X_data + static_cast<size_t>(j) * static_cast<size_t>(d), d);
                } else if (d2 < 0.0) {
                  buf[t].dist = 0.0;
                }
              } else {
                double val = buf[t].dist;
                if (k <= 512 || val < 1e-2 || std::abs(val - kth_approx) <= 1e-6) {
                  buf[t].dist = exact_cosine_dist(xi, X_data + static_cast<size_t>(j) * static_cast<size_t>(d), d);
                } else if (val < 0.0) {
                  buf[t].dist = 0.0;
                }
              }
            }

            if (k < k_cand) {
              std::nth_element(buf.begin(), buf.begin() + k, buf.begin() + k_cand, dist_idx_less);
            }
            if (local_sigma && max_n_local > 0) {
              std::partial_sort(buf.begin(), buf.begin() + max_n_local, buf.begin() + k, dist_idx_less);
              double sum_s = 0.0;
              for (int m = 0; m < nl; ++m) {
                double v_m = buf[n_local_0[m]].dist;
                sum_s += is_euclidean ? std::sqrt(v_m) : v_m;
              }
              double s = sum_s * inv_denom;
              sigma_out_ptr[i] = s;
              sig_vec[i] = s;
              sig2_vec[i] = s * s;
            }

            int* out_i = nn_idx + static_cast<size_t>(i) * static_cast<size_t>(k);
            double* out_d = nn_val + static_cast<size_t>(i) * static_cast<size_t>(k);
            for (int t = 0; t < k; ++t) {
              out_i[t] = buf[t].idx;
              out_d[t] = buf[t].dist;
            }
          }
        }
      }
    } else {
      // Regime B: 1-factorized round-robin symmetric L2-tiled Eigen SIMD GEMM (B=256 -> 512KB/thread)
      const int B = (n < 4096 && n_threads > 4) ? 128 : 256;
      const int nb = (n + B - 1) / B;
      const int k_buf = std::min(n - 1, k + 16);

      std::unique_ptr<DistIdx[]> heaps_arr(new DistIdx[static_cast<size_t>(n) * static_cast<size_t>(k_buf)]);
      DistIdx* heaps = heaps_arr.get();
      std::vector<int> heap_sz(n, 0);
      std::vector<double> row_thresh(n, std::numeric_limits<double>::infinity());

      const int M = (nb & 1) ? (nb + 1) : nb;
      const int n_rounds = M - 1;
      const int half_M = M >> 1;

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
      {
        std::vector<double> tile(static_cast<size_t>(B) * static_cast<size_t>(B));

        // Round 0: diagonal tiles (all nb blocks disjoint)
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int b = 0; b < nb; ++b) {
          const int i0 = b * B;
          const int rows = std::min(B, n - i0);
          RowMatConstMap Xi(X_data + static_cast<size_t>(i0) * static_cast<size_t>(d), rows, d);
          RowMatMap T(tile.data(), rows, rows);
          T.noalias() = alpha * (Xi * Xi.transpose());

          for (int r = 0; r < rows; ++r) {
            const int i = i0 + r;
            const double ni = norm2[i];
            DistIdx* h = heaps + static_cast<size_t>(i) * static_cast<size_t>(k_buf);
            int sz = heap_sz[i];
            double ti = row_thresh[i];
            const double* rp = tile.data() + static_cast<size_t>(r) * static_cast<size_t>(rows);
            if (is_euclidean) {
              for (int c = 0; c < r; ++c) {
                double dval = ni + norm2[i0 + c] + rp[c];
                if (dval <= ti) max_heap_push_fast(h, sz, k_buf, dval, i0 + c, ti);
              }
              for (int c = r + 1; c < rows; ++c) {
                double dval = ni + norm2[i0 + c] + rp[c];
                if (dval <= ti) max_heap_push_fast(h, sz, k_buf, dval, i0 + c, ti);
              }
            } else {
              for (int c = 0; c < r; ++c) {
                double dval = 1.0 + rp[c];
                if (dval <= ti) max_heap_push_fast(h, sz, k_buf, dval, i0 + c, ti);
              }
              for (int c = r + 1; c < rows; ++c) {
                double dval = 1.0 + rp[c];
                if (dval <= ti) max_heap_push_fast(h, sz, k_buf, dval, i0 + c, ti);
              }
            }
            heap_sz[i] = sz;
            row_thresh[i] = ti;
          }
        }

        // Off-diagonal rounds: circle-method 1-factorization
        for (int round = 0; round < n_rounds; ++round) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
          for (int p = 0; p < half_M; ++p) {
            int a, b;
            if (p == 0) {
              a = 0;
              b = (round % (M - 1)) + 1;
            } else {
              a = ((round + p) % (M - 1)) + 1;
              b = ((round + (M - 1) - p) % (M - 1)) + 1;
            }
            if (a >= nb || b >= nb) continue;
            const int bi = (a < b) ? a : b;
            const int bj = (a < b) ? b : a;
            const int i0 = bi * B;
            const int j0 = bj * B;
            const int rows = std::min(B, n - i0);
            const int cols = std::min(B, n - j0);

            RowMatConstMap Xi(X_data + static_cast<size_t>(i0) * static_cast<size_t>(d), rows, d);
            RowMatConstMap Xj(X_data + static_cast<size_t>(j0) * static_cast<size_t>(d), cols, d);
            RowMatMap T(tile.data(), rows, cols);
            T.noalias() = alpha * (Xi * Xj.transpose());

            for (int r = 0; r < rows; ++r) {
              const int i = i0 + r;
              const double ni = norm2[i];
              DistIdx* h = heaps + static_cast<size_t>(i) * static_cast<size_t>(k_buf);
              int sz = heap_sz[i];
              double ti = row_thresh[i];
              const double* rp = tile.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
              if (is_euclidean) {
                for (int c = 0; c < cols; ++c) {
                  double dval = ni + norm2[j0 + c] + rp[c];
                  if (dval <= ti) max_heap_push_fast(h, sz, k_buf, dval, j0 + c, ti);
                }
              } else {
                for (int c = 0; c < cols; ++c) {
                  double dval = 1.0 + rp[c];
                  if (dval <= ti) max_heap_push_fast(h, sz, k_buf, dval, j0 + c, ti);
                }
              }
              heap_sz[i] = sz;
              row_thresh[i] = ti;
            }

            const int strip = 32;
            for (int c0 = 0; c0 < cols; c0 += strip) {
              const int c_len = std::min(strip, cols - c0);
              double local_nj[32];
              double local_th[32];
              int local_sz[32];
              DistIdx* local_h[32];
              for (int l = 0; l < c_len; ++l) {
                const int j = j0 + c0 + l;
                local_nj[l] = norm2[j];
                local_th[l] = row_thresh[j];
                local_sz[l] = heap_sz[j];
                local_h[l] = heaps + static_cast<size_t>(j) * static_cast<size_t>(k_buf);
              }
              if (is_euclidean) {
                for (int r = 0; r < rows; ++r) {
                  const int i = i0 + r;
                  const double ni = norm2[i];
                  const double* rp = tile.data() + static_cast<size_t>(r) * static_cast<size_t>(cols) + c0;
                  for (int l = 0; l < c_len; ++l) {
                    double dval = ni + local_nj[l] + rp[l];
                    if (dval <= local_th[l]) {
                      max_heap_push_fast(local_h[l], local_sz[l], k_buf, dval, i, local_th[l]);
                    }
                  }
                }
              } else {
                for (int r = 0; r < rows; ++r) {
                  const int i = i0 + r;
                  const double* rp = tile.data() + static_cast<size_t>(r) * static_cast<size_t>(cols) + c0;
                  for (int l = 0; l < c_len; ++l) {
                    double dval = 1.0 + rp[l];
                    if (dval <= local_th[l]) {
                      max_heap_push_fast(local_h[l], local_sz[l], k_buf, dval, i, local_th[l]);
                    }
                  }
                }
              }
              for (int l = 0; l < c_len; ++l) {
                const int j = j0 + c0 + l;
                heap_sz[j] = local_sz[l];
                row_thresh[j] = local_th[l];
              }
            }
          }
        }
      }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
      for (int i = 0; i < n; ++i) {
        DistIdx* h = heaps + static_cast<size_t>(i) * static_cast<size_t>(k_buf);
        const int sz = heap_sz[i];
        const double* xi = X_data + static_cast<size_t>(i) * static_cast<size_t>(d);
        for (int t = 0; t < sz; ++t) {
          const double* xj = X_data + static_cast<size_t>(h[t].idx) * static_cast<size_t>(d);
          h[t].dist = is_euclidean ? exact_euclidean_d2(xi, xj, d) : exact_cosine_dist(xi, xj, d);
        }
        std::sort(h, h + sz, dist_idx_less);
        if (local_sigma) {
          double sum_s = 0.0;
          for (int m = 0; m < nl; ++m) {
            double v_m = h[n_local_0[m]].dist;
            sum_s += is_euclidean ? std::sqrt(v_m) : v_m;
          }
          double s = sum_s * inv_denom;
          sigma_out_ptr[i] = s;
          sig_vec[i] = s;
          sig2_vec[i] = s * s;
        }
        int* out_i = nn_idx + static_cast<size_t>(i) * static_cast<size_t>(k);
        double* out_d = nn_val + static_cast<size_t>(i) * static_cast<size_t>(k);
        for (int t = 0; t < k; ++t) {
          out_i[t] = h[t].idx;
          out_d[t] = h[t].dist;
        }
      }
    }

    // Free X early
    X_arr.reset();

    // 3. Parallel lock-free bucketing over P logical chunks
    std::vector<size_t> raw_p(static_cast<size_t>(n) + 1, 0);
    std::unique_ptr<EdgeUD[]> raw_edges_arr(new EdgeUD[total_raw]);
    EdgeUD* raw_edges = raw_edges_arr.get();

    if (n_threads <= 1) {
      for (int i = 0; i < n; ++i) {
        const int* row_idx = nn_idx + static_cast<size_t>(i) * static_cast<size_t>(k);
        for (int t = 0; t < k; ++t) {
          int j = row_idx[t];
          int v = (i > j) ? i : j;
          raw_p[static_cast<size_t>(v) + 1]++;
        }
      }
      for (int v = 0; v < n; ++v) raw_p[static_cast<size_t>(v) + 1] += raw_p[v];
      std::vector<size_t> write_pos(raw_p.begin(), raw_p.begin() + n);
      for (int i = 0; i < n; ++i) {
        const int* row_idx = nn_idx + static_cast<size_t>(i) * static_cast<size_t>(k);
        const double* row_d = nn_val + static_cast<size_t>(i) * static_cast<size_t>(k);
        for (int t = 0; t < k; ++t) {
          int j = row_idx[t];
          int u = (i < j) ? i : j;
          int v = (i > j) ? i : j;
          raw_edges[write_pos[v]++] = {u, row_d[t]};
        }
      }
    } else {
      std::vector<int> t_counts(static_cast<size_t>(P) * static_cast<size_t>(n), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
      for (int chunk = 0; chunk < P; ++chunk) {
        const int i_start = static_cast<int>((static_cast<int64_t>(chunk) * n) / P);
        const int i_end = static_cast<int>((static_cast<int64_t>(chunk + 1) * n) / P);
        int* cnt = t_counts.data() + static_cast<size_t>(chunk) * static_cast<size_t>(n);
        for (int i = i_start; i < i_end; ++i) {
          const int* row_idx = nn_idx + static_cast<size_t>(i) * static_cast<size_t>(k);
          for (int t = 0; t < k; ++t) {
            int j = row_idx[t];
            int v = (i > j) ? i : j;
            cnt[v]++;
          }
        }
      }

      std::vector<size_t> t_offsets(static_cast<size_t>(P) * static_cast<size_t>(n));
      size_t running = 0;
      for (int v = 0; v < n; ++v) {
        raw_p[v] = running;
        for (int chunk = 0; chunk < P; ++chunk) {
          t_offsets[static_cast<size_t>(chunk) * static_cast<size_t>(n) + v] = running;
          running += static_cast<size_t>(t_counts[static_cast<size_t>(chunk) * static_cast<size_t>(n) + v]);
        }
      }
      raw_p[n] = running;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
      for (int chunk = 0; chunk < P; ++chunk) {
        const int i_start = static_cast<int>((static_cast<int64_t>(chunk) * n) / P);
        const int i_end = static_cast<int>((static_cast<int64_t>(chunk + 1) * n) / P);
        size_t* wp = t_offsets.data() + static_cast<size_t>(chunk) * static_cast<size_t>(n);
        for (int i = i_start; i < i_end; ++i) {
          const int* row_idx = nn_idx + static_cast<size_t>(i) * static_cast<size_t>(k);
          const double* row_d = nn_val + static_cast<size_t>(i) * static_cast<size_t>(k);
          for (int t = 0; t < k; ++t) {
            int j = row_idx[t];
            int u = (i < j) ? i : j;
            int v = (i > j) ? i : j;
            raw_edges[wp[v]++] = {u, row_d[t]};
          }
        }
      }
    }

    nn_idx_arr.reset();
    nn_val_arr.reset();

    // 4. Parallel per-column sort dedup + Gaussian kernel weight computation
    std::vector<int> col_nnz(n, 0);
    double max_w_global = 0.0;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) num_threads(n_threads) reduction(max: max_w_global)
#endif
    for (int v = 0; v < n; ++v) {
      const size_t start = raw_p[v];
      const size_t end = raw_p[static_cast<size_t>(v) + 1];
      if (start == end) continue;

      EdgeUD* ptr = raw_edges + start;
      const size_t len = end - start;
      const double two_sv = scalar_sigma ? 0.0 : (2.0 * sig_vec[v]);
      const double s2v = scalar_sigma ? 0.0 : sig2_vec[v];
      size_t out = 0;

      std::sort(ptr, ptr + len, [](const EdgeUD& a, const EdgeUD& b) {
        return a.u < b.u;
      });
      size_t pos = 0;
      while (pos < len) {
        const int u = ptr[pos].u;
        const double dv = ptr[pos].d;
        ++pos;
        while (pos < len && ptr[pos].u == u) ++pos;

        double d2 = val_is_sq ? dv : (dv * dv);
        double w;
        if (scalar_sigma) {
          w = std::exp(-d2 * inv_2sig2);
        } else {
          double inv_s2 = 1.0 / (sig2_vec[u] + s2v);
          w = std::sqrt((two_sv * sig_vec[u]) * inv_s2) * std::exp(-d2 * inv_s2);
        }
        if (w != 0.0) {
          if (w > max_w_global) max_w_global = w;
          ptr[out++] = {u, w};
        }
      }
      col_nnz[v] = static_cast<int>(out);
    }

    if (density_norm && max_w_global < std::numeric_limits<double>::epsilon()) {
      stop("The supplied sigma is not large enough. Please select a larger one. "
           "find_sigmas(data) should return one with the right order of magnitude. "
           "(max dist. is %.3e)", max_w_global);
    }

    // 5. Build compacted CSC arrays directly as R vectors
    p_out[0] = 0;
    int64_t total_nnz64 = 0;
    for (int v = 0; v < n; ++v) {
      total_nnz64 += col_nnz[v];
      if (total_nnz64 > std::numeric_limits<int>::max()) {
        stop("Transition matrix nnz exceeds 32-bit CSC index limit");
      }
      p_out[v + 1] = static_cast<int>(total_nnz64);
    }
    const int nnz = static_cast<int>(total_nnz64);

    i_out = IntegerVector(nnz);
    x_out = NumericVector(nnz);
    int* i_ptr = INTEGER(i_out);
    double* x_ptr = REAL(x_out);
    const int* p_ptr = INTEGER(p_out);

    col_splits[P] = n;
    for (int t = 1; t < P; ++t) {
      int target = static_cast<int>((static_cast<int64_t>(t) * nnz) / P);
      const int* it = std::lower_bound(p_ptr, p_ptr + n + 1, target);
      int col = static_cast<int>(it - p_ptr);
      if (col < col_splits[t - 1]) col = col_splits[t - 1];
      if (col > n) col = n;
      col_splits[t] = col;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int chunk = 0; chunk < P; ++chunk) {
      double* d_loc = d_tls.data() + static_cast<size_t>(chunk) * static_cast<size_t>(n);
      const int c_start = col_splits[chunk];
      const int c_end = col_splits[chunk + 1];
      for (int v = c_start; v < c_end; ++v) {
        const int cnt = col_nnz[v];
        if (cnt == 0) continue;
        const EdgeUD* src = raw_edges + raw_p[v];
        const int dst_start = p_ptr[v];
        double sum_v = 0.0;
        for (int t = 0; t < cnt; ++t) {
          const int u = src[t].u;
          const double w = src[t].d;
          i_ptr[dst_start + t] = u;
          x_ptr[dst_start + t] = w;
          d_loc[u] += w;
          sum_v += w;
        }
        d_loc[v] += sum_v;
      }
    }
    raw_edges_arr.reset();
  }

  const int* p_ptr = INTEGER(p_out);
  const int* i_ptr = INTEGER(i_out);
  double* x_ptr = REAL(x_out);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
  for (int i = 0; i < n; ++i) {
    double s = 1.0;
    for (int chunk = 0; chunk < P; ++chunk) {
      s += d_tls[static_cast<size_t>(chunk) * static_cast<size_t>(n) + i];
    }
    d_ptr[i] = s;
  }

  // 6. Density normalization + d_norm
  NumericVector d_norm_out(n);
  double* d_norm_ptr = REAL(d_norm_out);

  if (density_norm) {
    std::fill(d_tls.begin(), d_tls.end(), 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int chunk = 0; chunk < P; ++chunk) {
      double* dn_loc = d_tls.data() + static_cast<size_t>(chunk) * static_cast<size_t>(n);
      const int c_start = col_splits[chunk];
      const int c_end = col_splits[chunk + 1];
      for (int v = c_start; v < c_end; ++v) {
        const int start = p_ptr[v];
        const int end = p_ptr[v + 1];
        const double inv_dv = 1.0 / d_ptr[v];
        double sum_v = 0.0;
        for (int idx = start; idx < end; ++idx) {
          const int u = i_ptr[idx];
          const double nw = x_ptr[idx] * (inv_dv / d_ptr[u]);
          x_ptr[idx] = nw;
          dn_loc[u] += nw;
          sum_v += nw;
        }
        dn_loc[v] += sum_v;
      }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int i = 0; i < n; ++i) {
      double s = 0.0;
      for (int chunk = 0; chunk < P; ++chunk) {
        s += d_tls[static_cast<size_t>(chunk) * static_cast<size_t>(n) + i];
      }
      d_norm_ptr[i] = s;
    }
  } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
    for (int i = 0; i < n; ++i) {
      d_norm_ptr[i] = d_ptr[i] - 1.0;
    }
  }

  // 7. Symmetric degree rotation: T_uv = norm_p_uv * d_norm[u]^(-0.5) * d_norm[v]^(-0.5)
  std::vector<double> d_rot(n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
  for (int i = 0; i < n; ++i) {
    d_rot[i] = 1.0 / std::sqrt(d_norm_ptr[i]);
  }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
  for (int chunk = 0; chunk < P; ++chunk) {
    const int c_start = col_splits[chunk];
    const int c_end = col_splits[chunk + 1];
    for (int v = c_start; v < c_end; ++v) {
      const int start = p_ptr[v];
      const int end = p_ptr[v + 1];
      const double rv = d_rot[v];
      for (int idx = start; idx < end; ++idx) {
        x_ptr[idx] *= d_rot[i_ptr[idx]] * rv;
      }
    }
  }

  return List::create(
    Named("p") = p_out,
    Named("i") = i_out,
    Named("x") = x_out,
    Named("d") = d_out,
    Named("d_norm") = d_norm_out,
    Named("sigma") = sigma_out
  );
}

// [[Rcpp::export(rng = false)]]
IntegerVector az_destiny_compute_col_splits(IntegerVector p, int n_threads) {
  if (p.size() < 2 || p.size() > INT_MAX || n_threads > 1024)
    stop("Invalid split dimensions");
  const int n = p.size() - 1;
  if (n_threads < 1) n_threads = 1;
  IntegerVector splits(n_threads + 1);
  splits[0] = 0;
  splits[n_threads] = n;
  const int* p_ptr = INTEGER(p);
  const int nnz = p_ptr[n];
  for (int t = 1; t < n_threads; ++t) {
    int target = static_cast<int>((static_cast<int64_t>(t) * nnz) / n_threads);
    const int* it = std::lower_bound(p_ptr, p_ptr + n + 1, target);
    int col = static_cast<int>(it - p_ptr);
    if (col < splits[t - 1]) col = splits[t - 1];
    if (col > n) col = n;
    splits[t] = col;
  }
  return splits;
}

// [[Rcpp::export(rng = false)]]
NumericVector az_destiny_sym_spmv(IntegerVector p,
                            IntegerVector row_i,
                            NumericVector val_x,
                            NumericVector x,
                            IntegerVector col_splits,
                            int n_threads,
                            bool strict_upper = true) {
  const int n = x.size();
  check_workspace(n, 1, 0, n_threads);
  if (p.size() != n + 1 || col_splits.size() != n_threads + 1 ||
      row_i.size() != val_x.size() || p[n] != val_x.size())
    stop("Incompatible sparse matrix dimensions");
  NumericVector y(n);
  double* y_ptr = REAL(y);
  const int* p_ptr = INTEGER(p);
  const int* i_ptr = INTEGER(row_i);
  const double* v_ptr = REAL(val_x);
  const double* x_ptr = REAL(x);

#ifndef _OPENMP
  n_threads = 1;
#endif

  const int P = col_splits.size() - 1;
  if (n_threads <= 1 || P <= 1) {
    std::memset(y_ptr, 0, static_cast<size_t>(n) * sizeof(double));
    if (strict_upper) {
      for (int v = 0; v < n; ++v) {
        const double xv = x_ptr[v];
        double sum_v = 0.0;
        const int start = p_ptr[v];
        const int end = p_ptr[v + 1];
        for (int idx = start; idx < end; ++idx) {
          const int u = i_ptr[idx];
          const double w = v_ptr[idx];
          sum_v += w * x_ptr[u];
          y_ptr[u] += w * xv;
        }
        y_ptr[v] += sum_v;
      }
    } else {
      for (int v = 0; v < n; ++v) {
        const double xv = x_ptr[v];
        double sum_v = 0.0;
        const int start = p_ptr[v];
        const int end = p_ptr[v + 1];
        for (int idx = start; idx < end; ++idx) {
          const int u = i_ptr[idx];
          const double w = v_ptr[idx];
          if (u == v) {
            sum_v += w * xv;
          } else {
            sum_v += w * x_ptr[u];
            y_ptr[u] += w * xv;
          }
        }
        y_ptr[v] += sum_v;
      }
    }
    return y;
  }

  const int* splits = INTEGER(col_splits);
  static std::vector<double> y_buf;
  const size_t need = static_cast<size_t>(P) * static_cast<size_t>(n);
  if (y_buf.size() < need) y_buf.resize(need);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
  for (int chunk = 0; chunk < P; ++chunk) {
    double* yt = y_buf.data() + static_cast<size_t>(chunk) * static_cast<size_t>(n);
    std::memset(yt, 0, static_cast<size_t>(n) * sizeof(double));
    const int c_start = splits[chunk];
    const int c_end = splits[chunk + 1];
    if (strict_upper) {
      for (int v = c_start; v < c_end; ++v) {
        const double xv = x_ptr[v];
        double sum_v = 0.0;
        const int start = p_ptr[v];
        const int end = p_ptr[v + 1];
        for (int idx = start; idx < end; ++idx) {
          const int u = i_ptr[idx];
          const double w = v_ptr[idx];
          sum_v += w * x_ptr[u];
          yt[u] += w * xv;
        }
        yt[v] += sum_v;
      }
    } else {
      for (int v = c_start; v < c_end; ++v) {
        const double xv = x_ptr[v];
        double sum_v = 0.0;
        const int start = p_ptr[v];
        const int end = p_ptr[v + 1];
        for (int idx = start; idx < end; ++idx) {
          const int u = i_ptr[idx];
          const double w = v_ptr[idx];
          if (u == v) {
            sum_v += w * xv;
          } else {
            sum_v += w * x_ptr[u];
            yt[u] += w * xv;
          }
        }
        yt[v] += sum_v;
      }
    }
  }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads)
#endif
  for (int i = 0; i < n; ++i) {
    double s = 0.0;
    for (int chunk = 0; chunk < P; ++chunk) {
      s += y_buf[static_cast<size_t>(chunk) * static_cast<size_t>(n) + i];
    }
    y_ptr[i] = s;
  }
  return y;
}
