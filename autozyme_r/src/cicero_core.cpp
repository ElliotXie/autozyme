#define USE_FC_LEN_T
#include <Rcpp.h>
#include <R_ext/BLAS.h>
#ifndef FCONE
#define FCONE
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#define AZ_CIC_POSIX_FORK_GUARD 1
#else
#define AZ_CIC_POSIX_FORK_GUARD 0
#endif
#else
#define AZ_CIC_POSIX_FORK_GUARD 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define AZ_CIC_HAS_AVX2_TARGET 1
#else
#define AZ_CIC_HAS_AVX2_TARGET 0
#endif

namespace {

#ifdef _OPENMP
#if AZ_CIC_POSIX_FORK_GUARD
static volatile int g_cicero_forked = 0;
static pid_t g_cicero_init_pid = 0;

static void cicero_atfork_child(void) {
  g_cicero_forked = 1;
}

__attribute__((constructor))
static void cicero_register_atfork(void) {
  g_cicero_init_pid = getpid();
  pthread_atfork(nullptr, nullptr, cicero_atfork_child);
}

static inline int cicero_safe_threads(int req) {
  if (req <= 1) return 1;
  if (g_cicero_forked) return 1;
  if (g_cicero_init_pid != 0 && getpid() != g_cicero_init_pid) {
    g_cicero_forked = 1;
    return 1;
  }
  const int max_procs = omp_get_num_procs();
  return (max_procs > 0 && req > max_procs) ? max_procs : req;
}
#else
static inline int cicero_safe_threads(int req) {
  if (req <= 1) return 1;
  const int max_procs = omp_get_num_procs();
  return (max_procs > 0 && req > max_procs) ? max_procs : req;
}
#endif
#else
static inline int cicero_safe_threads(int) {
  return 1;
}
#endif

static bool az_cic_cpu_has_avx2_fma() {
#if AZ_CIC_HAS_AVX2_TARGET
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  }();
  return supported;
#else
  return false;
#endif
}

// 32-byte aligned uninitialized reusable double buffer (portable C++17, zero memset)
struct RawDoubleBuf {
  void* raw = nullptr;
  double* ptr = nullptr;
  size_t cap = 0;
  ~RawDoubleBuf() { std::free(raw); }
  RawDoubleBuf() = default;
  RawDoubleBuf(const RawDoubleBuf&) = delete;
  RawDoubleBuf& operator=(const RawDoubleBuf&) = delete;
  void ensure(size_t n) {
    if (n > cap) {
      std::free(raw);
      raw = std::malloc(n * sizeof(double) + 64);
      if (!raw) {
        ptr = nullptr;
        cap = 0;
        throw std::bad_alloc();
      }
      uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
      uintptr_t aligned = (addr + 31u) & ~static_cast<uintptr_t>(31u);
      ptr = reinterpret_cast<double*>(aligned);
      cap = n;
    }
  }
  double* data() { return ptr; }
  const double* data() const { return ptr; }
};

inline bool az_cic_subprofile_enabled() {
  const char* v = std::getenv("ZYME_PROFILE");
  return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline double az_cic_now_sec() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct PeakCoord {
  double bp;
  int idx;  // 0-based original peak index
};

struct EdgeEntry {
  int fc2;
  double val;
};

// Reusable scratch workspace for dense graphical lasso (32-byte aligned W & r,
// padded stride ld = (p + 3) & ~3 for zero-peel/zero-tail AVX2+FMA AXPY).
struct GlassoScratch {
  RawDoubleBuf W;
  RawDoubleBuf r;
  std::vector<double> X;
  std::vector<double> diag_w;
  std::vector<double> inv_diag_w;
  int ld = 0;
};

static bool glasso_loop_scalar(int p, int ld, const double* __restrict__ S,
                               const double* __restrict__ rho,
                               double tol_outer, double norm,
                               int maxit,
                               double* __restrict__ W, double* __restrict__ X,
                               double* __restrict__ r,
                               const double* __restrict__ diag_w,
                               const double* __restrict__ inv_diag_w) {
  for (int iter = 0; iter < maxit; ++iter) {
    double dw = 0.0;
    const bool has_prev_x = (iter > 0);
    for (int j = 0; j < p; ++j) {
      double* __restrict__ beta = X + j * p;
      const double* __restrict__ sj = S + j * p;
      const double* __restrict__ rj = rho + j * p;
      std::fill(r, r + p, 0.0);
      if (has_prev_x) {
        for (int k = 0; k < p; ++k) {
          const double bk = beta[k];
          if (bk != 0.0) {
            const double* __restrict__ wk = W + k * ld;
            for (int l = 0; l < p; ++l) r[l] += bk * wk[l];
          }
        }
      }
      // glasso.f uses the L1 norm of W excluding row and column j.
      double col = 0.0;
      for (int k = 0; k < p; ++k) col += std::abs(W[j * ld + k]);
      const double tol_inner = tol_outer / (norm - 2 * col + diag_w[j]);
      for (int in_it = 0; in_it < maxit; ++in_it) {
        double max_dl = 0.0;
        for (int k = 0; k < p; ++k) {
          if (k == j) continue;
          const double bk_old = beta[k];
          const double wkk = diag_w[k];
          const double gk = sj[k] - r[k] + wkk * bk_old;
          const double rk = rj[k];
          double bk_new = 0.0;
          if (gk > rk) {
            bk_new = (gk - rk) * inv_diag_w[k];
          } else if (gk < -rk) {
            bk_new = (gk + rk) * inv_diag_w[k];
          }
          const double del = bk_new - bk_old;
          if (del != 0.0) {
            beta[k] = bk_new;
            const double* __restrict__ wk = W + k * ld;
            for (int l = 0; l < p; ++l) r[l] += del * wk[l];
            const double dl = std::abs(del);
            if (dl > max_dl) max_dl = dl;
          }
        }
        if (max_dl < tol_inner) break;
        if (in_it + 1 == maxit) return false;
      }
      double change = 0.0, next = diag_w[j];
      double* __restrict__ wj = W + j * ld;
      for (int k = 0; k < p; ++k) {
        if (k == j) continue;
        const double wnew = r[k];
        change += std::abs(wnew - wj[k]);
        next += std::abs(wnew);
        wj[k] = wnew;
        W[k * ld + j] = wnew;
      }
      norm += 2 * (next - col);
      dw = std::max(dw, change);
    }
    if (dw < tol_outer) return true;
  }
  return false;
}

#if AZ_CIC_HAS_AVX2_TARGET
__attribute__((target("avx2,fma")))
static bool glasso_loop_avx2(int p, int ld, const double* __restrict__ S,
                             const double* __restrict__ rho,
                             double tol_outer, double norm,
                             int maxit,
                             double* __restrict__ W, double* __restrict__ X,
                             double* __restrict__ r,
                             const double* __restrict__ diag_w,
                             const double* __restrict__ inv_diag_w) {
  const __m256d vzero = _mm256_setzero_pd();
  for (int iter = 0; iter < maxit; ++iter) {
    double dw = 0.0;
    const bool has_prev_x = (iter > 0);
    for (int j = 0; j < p; ++j) {
      double* __restrict__ beta = X + j * p;
      const double* __restrict__ sj = S + j * p;
      const double* __restrict__ rj = rho + j * p;

      for (int l = 0; l < ld; l += 4) _mm256_store_pd(r + l, vzero);
      if (has_prev_x) {
        for (int k = 0; k < p; ++k) {
          const double bk = beta[k];
          if (bk != 0.0) {
            const __m256d vb = _mm256_set1_pd(bk);
            const double* __restrict__ wk = W + k * ld;
            for (int l = 0; l < ld; l += 4) {
              _mm256_store_pd(r + l, _mm256_fmadd_pd(vb, _mm256_load_pd(wk + l), _mm256_load_pd(r + l)));
            }
          }
        }
      }

      // glasso.f uses the L1 norm of W excluding row and column j.
      double col = 0.0;
      for (int k = 0; k < p; ++k) col += std::abs(W[j * ld + k]);
      const double tol_inner = tol_outer / (norm - 2 * col + diag_w[j]);
      for (int in_it = 0; in_it < maxit; ++in_it) {
        double max_dl = 0.0;
        for (int k = 0; k < p; ++k) {
          if (k == j) continue;
          const double bk_old = beta[k];
          const double wkk = diag_w[k];
          const double gk = sj[k] - r[k] + wkk * bk_old;
          const double rk = rj[k];
          double bk_new = 0.0;
          if (gk > rk) {
            bk_new = (gk - rk) * inv_diag_w[k];
          } else if (gk < -rk) {
            bk_new = (gk + rk) * inv_diag_w[k];
          }
          const double del = bk_new - bk_old;
          if (del != 0.0) {
            beta[k] = bk_new;
            const __m256d vd = _mm256_set1_pd(del);
            const double* __restrict__ wk = W + k * ld;
            for (int l = 0; l < ld; l += 4) {
              _mm256_store_pd(r + l, _mm256_fmadd_pd(vd, _mm256_load_pd(wk + l), _mm256_load_pd(r + l)));
            }
            const double dl = std::abs(del);
            if (dl > max_dl) max_dl = dl;
          }
        }
        if (max_dl < tol_inner) break;
        if (in_it + 1 == maxit) return false;
      }

      double change = 0.0, next = diag_w[j];
      double* __restrict__ wj = W + j * ld;
      for (int k = 0; k < p; ++k) {
        if (k == j) continue;
        const double wnew = r[k];
        change += std::abs(wnew - wj[k]);
        next += std::abs(wnew);
        wj[k] = wnew;
        W[k * ld + j] = wnew;
      }
      norm += 2 * (next - col);
      dw = std::max(dw, change);
    }
    if (dw < tol_outer) return true;
  }
  return false;
}
#endif

static bool glasso_solve_dense(int p, const double* S, const double* rho,
                               double thr, int maxit,
                               GlassoScratch& ws) {
  const int ld = (p + 3) & ~3;
  const size_t p2 = static_cast<size_t>(p) * static_cast<size_t>(p);
  const size_t w_sz = static_cast<size_t>(p) * static_cast<size_t>(ld);
  ws.ld = ld;

  {
    ws.W.ensure(w_sz);
    ws.r.ensure(static_cast<size_t>(ld));
    ws.X.assign(p2, 0.0);
    ws.diag_w.resize(p);
    ws.inv_diag_w.resize(p);
    double* W = ws.W.data();
    for (int j = 0; j < p; ++j) {
      double* wj = W + j * ld;
      std::memcpy(wj, S + j * p, static_cast<size_t>(p) * sizeof(double));
      for (int i = p; i < ld; ++i) wj[i] = 0.0;
      const double wjj = S[j * p + j] + rho[j * p + j];
      wj[j] = wjj;
      ws.diag_w[j] = wjj;
      ws.inv_diag_w[j] = (wjj > 0.0) ? (1.0 / wjj) : 0.0;
    }
  }

  double* W = ws.W.data();
  double* X = ws.X.data();
  double* r = ws.r.data();

  // Exact O(1) closed form for p == 2
  if (p == 2) {
    const double s01 = S[1];
    const double r01 = rho[1];
    double w01 = 0.0;
    if (s01 > r01) w01 = s01 - r01;
    else if (s01 < -r01) w01 = s01 + r01;
    W[0] = ws.diag_w[0];
    W[ld + 1] = ws.diag_w[1];
    W[1] = w01;
    W[ld] = w01;
    X[0] = 0.0;
    X[3] = 0.0;
    X[1] = w01 * ws.inv_diag_w[0];
    X[2] = w01 * ws.inv_diag_w[1];
    return true;
  }

  double off = 0.0, norm = 0.0;
  for (int j = 0; j < p; ++j) {
    norm += ws.diag_w[j];
    for (int k = 0; k < j; ++k) off += std::abs(S[j*p+k]);
  }
  norm += 2 * off;
  const double tol_outer = thr * (2 * off) / (p - 1);
#if AZ_CIC_HAS_AVX2_TARGET
  if (p >= 5 && az_cic_cpu_has_avx2_fma()) {
    return glasso_loop_avx2(p, ld, S, rho, tol_outer, norm, maxit,
                     W, X, r, ws.diag_w.data(), ws.inv_diag_w.data());
  }
#endif
  return glasso_loop_scalar(p, ld, S, rho, tol_outer, norm, maxit,
                     W, X, r, ws.diag_w.data(), ws.inv_diag_w.data());
}

// Follow glasso.f connect() order. Every penalty starts from S, including
// bisection trials. Scatter only within blocks so cross-block zeros stay exact.
struct WindowScratch : GlassoScratch {
  GlassoScratch block;
  std::vector<int> order;
  std::vector<int> comp_ptr;
  std::vector<uint8_t> seen;
  std::vector<double> cov, penalty;
};

// Exact KKT block-diagonal sparsity predicate for find_distance_parameter.
// Returns 1 if longs_zero == true, 0 if longs_zero == false, -1 on solver_failed.
static int check_dp_longs_zero(int p, const double* S, const double* rho,
                               const uint8_t* long_mask,
                               double inv_big, double inv_p2,
                               double thr, int maxit, WindowScratch& ws) {
  if (p == 2) {
    if (std::abs(S[1]) <= rho[1]) {
      // Both off-diagonal entries are zero: long_nz=0, tot_zero=2 (2/4 >= 0.2)
      return 1;
    }
    // Both off-diagonal entries are nonzero: tot_zero=0 (< 0.2 * 4)
    return 0;
  }

  ws.order.resize(p);
  ws.seen.assign(p, 0);
  ws.comp_ptr.clear();
  int* order = ws.order.data();
  int end = 0;

  size_t comp_off_total = 0;
  int max_possible_long_nz = 0;
  int known_long_nz = 0;
  int known_nz = 0;
  bool has_ge3 = false;

  for (int root = 0; root < p; ++root) {
    if (ws.seen[root]) continue;
    const int start = end;
    order[end++] = root;
    ws.seen[root] = 1;
    for (int t = start; t < end && end < p; ++t) {
      const int offset = order[t] * p;
      for (int i = 0; i < p; ++i) {
        if (!ws.seen[i] && std::abs(S[offset + i]) > rho[offset + i]) {
          ws.seen[i] = 1;
          order[end++] = i;
        }
      }
    }
    const int n = end - start;
    if (n == 1) continue;
    const int* ids = order + start;
    if (n == 2) {
      comp_off_total += 2;
      known_nz += 2;
      if (long_mask[ids[0] * p + ids[1]]) {
        known_long_nz += 2;
        max_possible_long_nz += 2;
      }
      continue;
    }
    has_ge3 = true;
    ws.comp_ptr.push_back(start);
    ws.comp_ptr.push_back(end);
    comp_off_total += static_cast<size_t>(n) * static_cast<size_t>(n - 1);
    for (int j = 0; j < n; ++j) {
      const uint8_t* lmj = long_mask + ids[j] * p;
      for (int i = 0; i < j; ++i) {
        if (lmj[ids[i]]) max_possible_long_nz += 2;
      }
    }
  }

  const size_t all_off = static_cast<size_t>(p) * static_cast<size_t>(p - 1);
  const size_t guaranteed_zeros = all_off - comp_off_total;

  // Exact KKT short-circuit: inter-component zeros alone guarantee longs_zero == true.
  if ((static_cast<double>(max_possible_long_nz) * inv_big <= 0.05) &&
      (static_cast<double>(guaranteed_zeros) * inv_p2 >= 0.2)) {
    return 1;
  }

  if (!has_ge3) {
    const size_t tot_zero = all_off - static_cast<size_t>(known_nz);
    const bool longs_zero =
      !(((static_cast<double>(known_long_nz) * inv_big) > 0.05) ||
        ((static_cast<double>(tot_zero) * inv_p2) < 0.2));
    return longs_zero ? 1 : 0;
  }

  int long_nz = known_long_nz;
  size_t tot_zero = guaranteed_zeros;
  size_t tot_nz = static_cast<size_t>(known_nz);
  int rem_max_long_nz = max_possible_long_nz - known_long_nz;

  for (size_t ci = 0; ci < ws.comp_ptr.size(); ci += 2) {
    const int start = ws.comp_ptr[ci];
    const int cend = ws.comp_ptr[ci + 1];
    const int n = cend - start;
    const int* ids = order + start;
    const double* X = nullptr;

    if (n == p && std::is_sorted(ids, ids + p)) {
      if (!glasso_solve_dense(p, S, rho, thr, maxit, ws)) return -1;
      X = ws.X.data();
    } else {
      ws.cov.resize(static_cast<size_t>(n) * static_cast<size_t>(n));
      ws.penalty.resize(static_cast<size_t>(n) * static_cast<size_t>(n));
      for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
          const int k = ids[j] * p + ids[i];
          ws.cov[j * n + i] = S[k];
          ws.penalty[j * n + i] = rho[k];
        }
      }
      if (!glasso_solve_dense(n, ws.cov.data(), ws.penalty.data(), thr, maxit, ws.block)) {
        return -1;
      }
      X = ws.block.X.data();
    }

    int comp_possible_long = 0;
    for (int j = 0; j < n; ++j) {
      const double* xj = X + j * n;
      const uint8_t* lmj = long_mask + ids[j] * p;
      for (int i = 0; i < n; ++i) {
        if (i == j) continue;
        const bool is_long = (lmj[ids[i]] != 0);
        if (is_long) ++comp_possible_long;
        if (xj[i] == 0.0) {
          ++tot_zero;
        } else {
          ++tot_nz;
          if (is_long) ++long_nz;
        }
      }
    }
    rem_max_long_nz -= comp_possible_long;

    // Exact early exits once the final longs_zero decision is mathematically locked.
    if ((static_cast<double>(long_nz) * inv_big > 0.05) ||
        (static_cast<double>(all_off - tot_nz) * inv_p2 < 0.2)) {
      return 0;
    }
    if ((static_cast<double>(long_nz + rem_max_long_nz) * inv_big <= 0.05) &&
        (static_cast<double>(tot_zero) * inv_p2 >= 0.2)) {
      return 1;
    }
  }

  const bool longs_zero =
    !(((static_cast<double>(long_nz) * inv_big) > 0.05) ||
      ((static_cast<double>(tot_zero) * inv_p2) < 0.2));
  return longs_zero ? 1 : 0;
}

static bool solve_window(int p, const double* S, const double* rho,
                         double thr, int maxit, WindowScratch& ws) {
  if (p == 2) return glasso_solve_dense(p, S, rho, thr, maxit, ws);
  ws.order.resize(p);
  ws.seen.assign(p, 0);
  int* order = ws.order.data();
  int end = 0;
  for (int root = 0; root < p; ++root) {
    if (ws.seen[root]) continue;
    const int start = end;
    order[end++] = root;
    ws.seen[root] = 1;
    for (int t = start; t < end && end < p; ++t) {
      const int offset = order[t] * p;
      for (int i = 0; i < p; ++i) {
        if (!ws.seen[i] && std::abs(S[offset+i]) > rho[offset+i]) {
          ws.seen[i] = 1;
          order[end++] = i;
        }
      }
    }
    const int n = end - start;
    if (n == p && std::is_sorted(order, order+p))
      return glasso_solve_dense(p, S, rho, thr, maxit, ws);
    if (start == 0) {
      ws.ld = (p + 3) & ~3;
      ws.W.ensure(ws.ld*p);
      std::fill_n(ws.W.data(), ws.ld*p, 0.0);
      ws.X.assign(p*p, 0.0);
    }
    if (n == 1) {
      ws.W.data()[root*ws.ld+root] = S[root*p+root] + rho[root*p+root];
      continue;
    }
    ws.cov.resize(n*n);
    ws.penalty.resize(n*n);
    const int* ids = order + start;
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const int k = ids[j]*p + ids[i];
        ws.cov[j*n+i] = S[k];
        ws.penalty[j*n+i] = rho[k];
      }
    }
    auto& block = ws.block;
    if (!glasso_solve_dense(n, ws.cov.data(), ws.penalty.data(), thr, maxit, block))
      return false;
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        ws.W.data()[ids[j]*ws.ld+ids[i]] = block.W.data()[j*block.ld+i];
        ws.X[ids[j]*p+ids[i]] = block.X[j*n+i];
      }
    }
  }
  return true;
}

inline double fast_pow_s(double x, double s_pow, bool is_075) {
  if (is_075) {
    const double r = std::sqrt(x);
    return r * std::sqrt(r);
  }
  return std::pow(x, s_pow);
}

// Helper: TLB-friendly 2D cache-blocked transpose + centering of active peaks.
// Outer loop over CTILE=32 columns limits active TLB pages to <=64 (eliminating
// millions of DTLB page-table walks on large 70k-125k peak matrices!).
// Deterministic across 1T / 4T / 8T via per-slab row sums reduced in fixed cb order.
static bool transpose_and_center_subset(const double* ex, int n_peaks, int n_agg,
                                        const std::vector<int>& active_ids,
                                        RawDoubleBuf& xc, int n_threads) {
  const int m = static_cast<int>(active_ids.size());
  xc.ensure(static_cast<size_t>(m) * static_cast<size_t>(n_agg));
  double* xc_data = xc.data();

  constexpr int RTILE = 32;
  constexpr int CTILE = 32;
  const double d_n_agg = static_cast<double>(n_agg);

  if (n_threads <= 1 || static_cast<size_t>(m) * static_cast<size_t>(n_agg) < 200000u) {
    std::vector<double> rsum(m, 0.0);
    double tile[RTILE * CTILE];

    for (int c0 = 0; c0 < n_agg; c0 += CTILE) {
      const int clen = std::min(CTILE, n_agg - c0);
      for (int i0 = 0; i0 < m; i0 += RTILE) {
        const int rlen = std::min(RTILE, m - i0);
        const int base_orig = active_ids[i0];
        const bool contig = (active_ids[i0 + rlen - 1] == base_orig + rlen - 1);

        if (contig) {
          for (int cc = 0; cc < clen; ++cc) {
            const double* src =
              ex + static_cast<size_t>(c0 + cc) * static_cast<size_t>(n_peaks) + base_orig;
            for (int rr = 0; rr < rlen; ++rr) {
              tile[rr * CTILE + cc] = src[rr];
            }
          }
        } else {
          for (int cc = 0; cc < clen; ++cc) {
            const double* col =
              ex + static_cast<size_t>(c0 + cc) * static_cast<size_t>(n_peaks);
            for (int rr = 0; rr < rlen; ++rr) {
              tile[rr * CTILE + cc] = col[active_ids[i0 + rr]];
            }
          }
        }

        for (int rr = 0; rr < rlen; ++rr) {
          const double* t_row = tile + rr * CTILE;
          double* dst =
            xc_data + static_cast<size_t>(i0 + rr) * static_cast<size_t>(n_agg) + c0;
          double s = 0.0;
          for (int cc = 0; cc < clen; ++cc) {
            const double v = t_row[cc];
            dst[cc] = v;
            s += v;
          }
          rsum[i0 + rr] += s;
        }
      }
    }

    for (int i = 0; i < m; ++i) {
      if (!std::isfinite(rsum[i])) return true;
      double* row = xc_data + static_cast<size_t>(i) * static_cast<size_t>(n_agg);
      const double v0 = row[0];
      bool is_const = true;
      for (int c = 1; c < n_agg; ++c) {
        if (row[c] != v0) {
          is_const = false;
          break;
        }
      }
      if (is_const) {
        std::fill_n(row, n_agg, 0.0);
      } else {
        const double mu = rsum[i] / d_n_agg;
        for (int c = 0; c < n_agg; ++c) {
          row[c] -= mu;
        }
      }
    }
    return false;
  }

  const int n_cb = (n_agg + CTILE - 1) / CTILE;
  std::vector<double> rsum_cb(static_cast<size_t>(n_cb) * static_cast<size_t>(m), 0.0);

  #pragma omp parallel num_threads(n_threads)
  {
    double tile[RTILE * CTILE];
    #pragma omp for schedule(static)
    for (int cb = 0; cb < n_cb; ++cb) {
      const int c0 = cb * CTILE;
      const int clen = std::min(CTILE, n_agg - c0);
      double* rsum_out = rsum_cb.data() + static_cast<size_t>(cb) * static_cast<size_t>(m);

      for (int i0 = 0; i0 < m; i0 += RTILE) {
        const int rlen = std::min(RTILE, m - i0);
        const int base_orig = active_ids[i0];
        const bool contig = (active_ids[i0 + rlen - 1] == base_orig + rlen - 1);

        if (contig) {
          for (int cc = 0; cc < clen; ++cc) {
            const double* src =
              ex + static_cast<size_t>(c0 + cc) * static_cast<size_t>(n_peaks) + base_orig;
            for (int rr = 0; rr < rlen; ++rr) {
              tile[rr * CTILE + cc] = src[rr];
            }
          }
        } else {
          for (int cc = 0; cc < clen; ++cc) {
            const double* col =
              ex + static_cast<size_t>(c0 + cc) * static_cast<size_t>(n_peaks);
            for (int rr = 0; rr < rlen; ++rr) {
              tile[rr * CTILE + cc] = col[active_ids[i0 + rr]];
            }
          }
        }

        for (int rr = 0; rr < rlen; ++rr) {
          const double* t_row = tile + rr * CTILE;
          double* dst =
            xc_data + static_cast<size_t>(i0 + rr) * static_cast<size_t>(n_agg) + c0;
          double s = 0.0;
          for (int cc = 0; cc < clen; ++cc) {
            const double v = t_row[cc];
            dst[cc] = v;
            s += v;
          }
          rsum_out[i0 + rr] = s;
        }
      }
    }
  }

  std::atomic<int> found_na(0);
  #pragma omp parallel for schedule(static) num_threads(n_threads)
  for (int i = 0; i < m; ++i) {
    if (found_na.load(std::memory_order_relaxed)) continue;
    double rs = 0.0;
    for (int cb = 0; cb < n_cb; ++cb) {
      rs += rsum_cb[static_cast<size_t>(cb) * static_cast<size_t>(m) + i];
    }
    if (!std::isfinite(rs)) {
      found_na.store(1, std::memory_order_relaxed);
      continue;
    }
    double* row = xc_data + static_cast<size_t>(i) * static_cast<size_t>(n_agg);
    const double v0 = row[0];
    bool is_const = true;
    for (int c = 1; c < n_agg; ++c) {
      if (row[c] != v0) {
        is_const = false;
        break;
      }
    }
    if (is_const) {
      std::fill_n(row, n_agg, 0.0);
    } else {
      const double mu = rs / d_n_agg;
      for (int c = 0; c < n_agg; ++c) {
        row[c] -= mu;
      }
    }
  }
  return found_na.load(std::memory_order_relaxed) != 0;
}

#if AZ_CIC_HAS_AVX2_TARGET
__attribute__((target("avx2,fma")))
static inline double hsum256_pd(__m256d v) {
  __m128d lo = _mm256_castpd256_pd128(v);
  __m128d hi = _mm256_extractf128_pd(v, 1);
  lo = _mm_add_pd(lo, hi);
  __m128d hi64 = _mm_unpackhi_pd(lo, lo);
  return _mm_cvtsd_f64(_mm_add_sd(lo, hi64));
}

// Single-accumulator 4-wide FMA reduction matching sym_gram_tail_avx2's 3x3
// blocks bit-for-bit, so overlap reuse and chunked parallelism stay 0-ULP identical.
__attribute__((target("avx2,fma")))
static double dot_avx2(const double* __restrict__ a, const double* __restrict__ b, int n) {
  __m256d s0 = _mm256_setzero_pd();
  int c = 0;
  for (; c + 3 < n; c += 4) {
    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + c), _mm256_loadu_pd(b + c), s0);
  }
  double sum = hsum256_pd(s0);
  for (; c < n; ++c) sum += a[c] * b[c];
  return sum;
}

// 3x3 register-blocked AVX2+FMA symmetric Gram update (13 YMM regs, zero spills,
// zero packing, zero BLAS thread-pool interaction). Computes upper triangle for
// columns j = overlap_k .. p - 1 directly from xc row pointers.
__attribute__((target("avx2,fma")))
static void sym_gram_tail_avx2(int p, int n_agg, int overlap_k,
                               const double* const* row_ptrs, double inv_am1,
                               double* __restrict__ C) {
  int j = overlap_k;
  for (; j + 2 < p; j += 3) {
    const double* B0 = row_ptrs[j];
    const double* B1 = row_ptrs[j + 1];
    const double* B2 = row_ptrs[j + 2];

    // Off-diagonal 3x3 blocks above row j
    int i = 0;
    for (; i + 2 < j; i += 3) {
      const double* A0 = row_ptrs[i];
      const double* A1 = row_ptrs[i + 1];
      const double* A2 = row_ptrs[i + 2];
      __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd(), c02 = _mm256_setzero_pd();
      __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd(), c12 = _mm256_setzero_pd();
      __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd(), c22 = _mm256_setzero_pd();
      int c = 0;
      for (; c + 3 < n_agg; c += 4) {
        __m256d a0 = _mm256_loadu_pd(A0 + c);
        __m256d a1 = _mm256_loadu_pd(A1 + c);
        __m256d a2 = _mm256_loadu_pd(A2 + c);
        __m256d b0 = _mm256_loadu_pd(B0 + c);
        c00 = _mm256_fmadd_pd(a0, b0, c00);
        c10 = _mm256_fmadd_pd(a1, b0, c10);
        c20 = _mm256_fmadd_pd(a2, b0, c20);
        __m256d b1 = _mm256_loadu_pd(B1 + c);
        c01 = _mm256_fmadd_pd(a0, b1, c01);
        c11 = _mm256_fmadd_pd(a1, b1, c11);
        c21 = _mm256_fmadd_pd(a2, b1, c21);
        __m256d b2 = _mm256_loadu_pd(B2 + c);
        c02 = _mm256_fmadd_pd(a0, b2, c02);
        c12 = _mm256_fmadd_pd(a1, b2, c12);
        c22 = _mm256_fmadd_pd(a2, b2, c22);
      }
      double s00 = hsum256_pd(c00), s01 = hsum256_pd(c01), s02 = hsum256_pd(c02);
      double s10 = hsum256_pd(c10), s11 = hsum256_pd(c11), s12 = hsum256_pd(c12);
      double s20 = hsum256_pd(c20), s21 = hsum256_pd(c21), s22 = hsum256_pd(c22);
      for (; c < n_agg; ++c) {
        const double a0 = A0[c], a1 = A1[c], a2 = A2[c];
        const double b0 = B0[c], b1 = B1[c], b2 = B2[c];
        s00 += a0 * b0; s01 += a0 * b1; s02 += a0 * b2;
        s10 += a1 * b0; s11 += a1 * b1; s12 += a1 * b2;
        s20 += a2 * b0; s21 += a2 * b1; s22 += a2 * b2;
      }
      C[j * p + i]           = s00 * inv_am1;
      C[j * p + i + 1]       = s10 * inv_am1;
      C[j * p + i + 2]       = s20 * inv_am1;
      C[(j + 1) * p + i]     = s01 * inv_am1;
      C[(j + 1) * p + i + 1] = s11 * inv_am1;
      C[(j + 1) * p + i + 2] = s21 * inv_am1;
      C[(j + 2) * p + i]     = s02 * inv_am1;
      C[(j + 2) * p + i + 1] = s12 * inv_am1;
      C[(j + 2) * p + i + 2] = s22 * inv_am1;
    }
    // Remainder rows i < j
    for (; i < j; ++i) {
      const double* Ai = row_ptrs[i];
      __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd(), c2 = _mm256_setzero_pd();
      int c = 0;
      for (; c + 3 < n_agg; c += 4) {
        __m256d a = _mm256_loadu_pd(Ai + c);
        c0 = _mm256_fmadd_pd(a, _mm256_loadu_pd(B0 + c), c0);
        c1 = _mm256_fmadd_pd(a, _mm256_loadu_pd(B1 + c), c1);
        c2 = _mm256_fmadd_pd(a, _mm256_loadu_pd(B2 + c), c2);
      }
      double s0 = hsum256_pd(c0), s1 = hsum256_pd(c1), s2 = hsum256_pd(c2);
      for (; c < n_agg; ++c) {
        const double a = Ai[c];
        s0 += a * B0[c]; s1 += a * B1[c]; s2 += a * B2[c];
      }
      C[j * p + i]       = s0 * inv_am1;
      C[(j + 1) * p + i] = s1 * inv_am1;
      C[(j + 2) * p + i] = s2 * inv_am1;
    }
    // Diagonal 3x3 upper triangle: (j,j), (j,j+1), (j+1,j+1), (j,j+2), (j+1,j+2), (j+2,j+2)
    __m256d d00 = _mm256_setzero_pd(), d01 = _mm256_setzero_pd(), d02 = _mm256_setzero_pd();
    __m256d d11 = _mm256_setzero_pd(), d12 = _mm256_setzero_pd(), d22 = _mm256_setzero_pd();
    int c = 0;
    for (; c + 3 < n_agg; c += 4) {
      __m256d b0 = _mm256_loadu_pd(B0 + c);
      __m256d b1 = _mm256_loadu_pd(B1 + c);
      __m256d b2 = _mm256_loadu_pd(B2 + c);
      d00 = _mm256_fmadd_pd(b0, b0, d00);
      d01 = _mm256_fmadd_pd(b0, b1, d01);
      d02 = _mm256_fmadd_pd(b0, b2, d02);
      d11 = _mm256_fmadd_pd(b1, b1, d11);
      d12 = _mm256_fmadd_pd(b1, b2, d12);
      d22 = _mm256_fmadd_pd(b2, b2, d22);
    }
    double s00 = hsum256_pd(d00), s01 = hsum256_pd(d01), s02 = hsum256_pd(d02);
    double s11 = hsum256_pd(d11), s12 = hsum256_pd(d12), s22 = hsum256_pd(d22);
    for (; c < n_agg; ++c) {
      const double b0 = B0[c], b1 = B1[c], b2 = B2[c];
      s00 += b0 * b0; s01 += b0 * b1; s02 += b0 * b2;
      s11 += b1 * b1; s12 += b1 * b2; s22 += b2 * b2;
    }
    C[j * p + j]             = s00 * inv_am1 + 1e-4;
    C[(j + 1) * p + j]       = s01 * inv_am1;
    C[(j + 1) * p + (j + 1)] = s11 * inv_am1 + 1e-4;
    C[(j + 2) * p + j]       = s02 * inv_am1;
    C[(j + 2) * p + (j + 1)] = s12 * inv_am1;
    C[(j + 2) * p + (j + 2)] = s22 * inv_am1 + 1e-4;
  }
  // Remainder columns j < p
  for (; j < p; ++j) {
    const double* Bj = row_ptrs[j];
    for (int i = 0; i < j; ++i) {
      C[j * p + i] = dot_avx2(row_ptrs[i], Bj, n_agg) * inv_am1;
    }
    C[j * p + j] = dot_avx2(Bj, Bj, n_agg) * inv_am1 + 1e-4;
  }
}
#endif

static void sym_gram_tail_scalar(int p, int n_agg, int overlap_k,
                                 const double* const* row_ptrs, double inv_am1,
                                 double* __restrict__ C) {
  for (int j = overlap_k; j < p; ++j) {
    const double* Bj = row_ptrs[j];
    for (int i = 0; i <= j; ++i) {
      const double* Ai = row_ptrs[i];
      double s = 0.0;
      for (int c = 0; c < n_agg; ++c) s += Ai[c] * Bj[c];
      C[j * p + i] = s * inv_am1 + (i == j ? 1e-4 : 0.0);
    }
  }
}

static void compute_window_cov_fast(int p, int n_agg, const int* win_pks_1b,
                                    const std::vector<int>& local_map,
                                    const RawDoubleBuf& xc,
                                    int prev_p, const int* prev_pks_1b,
                                    const std::vector<double>& prev_cov,
                                    std::vector<const double*>& row_ptrs,
                                    std::vector<double>& cov_buf) {
  int overlap_k = 0;
  if (prev_p > 0 && prev_pks_1b != nullptr) {
    const int first_cur = win_pks_1b[0];
    int pos = -1;
    for (int t = 0; t < prev_p; ++t) {
      if (prev_pks_1b[t] == first_cur) { pos = t; break; }
      if (prev_pks_1b[t] > first_cur) break;
    }
    if (pos >= 0) {
      const int k_cand = prev_p - pos;
      if (k_cand <= p) {
        bool ok = true;
        for (int t = 0; t < k_cand; ++t) {
          if (prev_pks_1b[pos + t] != win_pks_1b[t]) { ok = false; break; }
        }
        if (ok) overlap_k = k_cand;
      }
    }
  }

  cov_buf.resize(static_cast<size_t>(p) * static_cast<size_t>(p));
  double* c_ptr = cov_buf.data();

  if (overlap_k > 0) {
    const int prev_off = prev_p - overlap_k;
    for (int j = 0; j < overlap_k; ++j) {
      const double* src_col = prev_cov.data() + (prev_off + j) * prev_p + prev_off;
      double* dst_col = c_ptr + j * p;
      for (int i = 0; i <= j; ++i) dst_col[i] = src_col[i];
    }
  }

  if (overlap_k < p) {
    row_ptrs.resize(p);
    const double* xc_base = xc.data();
    for (int k = 0; k < p; ++k) {
      const int loc = local_map[win_pks_1b[k] - 1];
      row_ptrs[k] = xc_base + static_cast<size_t>(loc) * static_cast<size_t>(n_agg);
    }
    const double inv_am1 = 1.0 / static_cast<double>(n_agg - 1);
#if AZ_CIC_HAS_AVX2_TARGET
    if (az_cic_cpu_has_avx2_fma()) {
      sym_gram_tail_avx2(p, n_agg, overlap_k, row_ptrs.data(), inv_am1, c_ptr);
    } else {
      sym_gram_tail_scalar(p, n_agg, overlap_k, row_ptrs.data(), inv_am1, c_ptr);
    }
#else
    sym_gram_tail_scalar(p, n_agg, overlap_k, row_ptrs.data(), inv_am1, c_ptr);
#endif
  }

  for (int j = 0; j < p; ++j) {
    for (int i = 0; i < j; ++i) {
      c_ptr[i * p + j] = c_ptr[j * p + i];
    }
  }
}

static std::string strip_chr_all(const char* s) {
  if (s[0] == 'c' && s[1] == 'h' && s[2] == 'r') {
    const char* rest = s + 3;
    if (std::strstr(rest, "chr") == nullptr) return std::string(rest);
  } else if (std::strstr(s, "chr") == nullptr) {
    return std::string(s);
  }
  std::string out;
  const char* p = s;
  while (const char* q = std::strstr(p, "chr")) {
    out.append(p, static_cast<size_t>(q - p));
    p = q + 3;
  }
  out.append(p);
  return out;
}

// op = 1: Chromosome-partitioned binary-search window indexing + fast preamble checks
// (chr stripping, digit check, bp NA check, mean_bp calculation all in C++).
SEXP az_cic_index_windows(Rcpp::List args) {
  const double t0 = az_cic_subprofile_enabled() ? az_cic_now_sec() : 0.0;

  SEXP chr_sexp = args["chr"];
  SEXP u_chr_sexp = args["u_chr"];
  SEXP peak_names_sexp = args["peak_names"];
  Rcpp::NumericVector bp1 = args["bp1"];
  Rcpp::NumericVector bp2 = args["bp2"];
  Rcpp::IntegerVector w_chr_id = args["w_chr_id"];
  Rcpp::NumericVector w_st = args["w_st"];
  Rcpp::NumericVector w_en = args["w_en"];
  const int max_elements = Rcpp::as<int>(args["max_elements"]);
  const double dist_constraint = Rcpp::as<double>(args["distance_constraint"]);

  const int n_peaks = bp1.size();
  const int n_win = w_chr_id.size();
  const int n_chr = Rf_length(u_chr_sexp);
  if (bp2.size() != n_peaks || Rf_length(peak_names_sexp) != n_peaks ||
      Rf_length(chr_sexp) != n_peaks) {
    return Rcpp::List::create(Rcpp::Named("fallback") = true);
  }
  const double* p_bp1 = REAL(bp1);
  const double* p_bp2 = REAL(bp2);
  const int* p_wchr = INTEGER(w_chr_id);
  const double* p_wst = REAL(w_st);
  const double* p_wen = REAL(w_en);

  for (int i = 0; i < n_peaks; ++i) {
    const char* s = CHAR(STRING_ELT(peak_names_sexp, i));
    bool has_d = false;
    for (const char* q = s; *q; ++q) {
      if (*q >= '0' && *q <= '9') {
        has_d = true;
        break;
      }
    }
    if (!has_d) {
      return Rcpp::List::create(Rcpp::Named("fallback") = true);
    }
  }

  Rcpp::NumericVector mean_bp(n_peaks);
  double* p_mbp = REAL(mean_bp);
  for (int i = 0; i < n_peaks; ++i) {
    const double b1 = p_bp1[i];
    const double b2 = p_bp2[i];
    if (std::isnan(b1) || std::isnan(b2)) {
      return Rcpp::List::create(Rcpp::Named("fallback") = true);
    }
    p_mbp[i] = (b1 + b2) * 0.5;
  }

  std::unordered_map<std::string, int> chr_map;
  chr_map.reserve(static_cast<size_t>(n_chr) * 2 + 8);
  for (int c = 0; c < n_chr; ++c) {
    std::string key = strip_chr_all(CHAR(STRING_ELT(u_chr_sexp, c)));
    if (chr_map.find(key) == chr_map.end()) {
      chr_map.emplace(std::move(key), c + 1);
    }
  }
  std::vector<int> u_chr_canon(n_chr + 1, 0);
  for (int c = 0; c < n_chr; ++c) {
    u_chr_canon[c + 1] = chr_map[strip_chr_all(CHAR(STRING_ELT(u_chr_sexp, c)))];
  }

  std::vector<int> peak_chr(n_peaks, 0);
  if (Rf_isFactor(chr_sexp)) {
    SEXP lvls = Rf_getAttrib(chr_sexp, R_LevelsSymbol);
    const int n_lvls = Rf_length(lvls);
    std::vector<int> lvl_map(n_lvls + 1, 0);
    for (int l = 0; l < n_lvls; ++l) {
      SEXP ls = STRING_ELT(lvls, l);
      if (ls == NA_STRING) {
        lvl_map[l + 1] = -1;
      } else {
        auto it = chr_map.find(strip_chr_all(CHAR(ls)));
        if (it != chr_map.end()) lvl_map[l + 1] = it->second;
      }
    }
    const int* codes = INTEGER(chr_sexp);
    for (int i = 0; i < n_peaks; ++i) {
      int code = codes[i];
      if (code == NA_INTEGER || code < 1 || code > n_lvls || lvl_map[code] < 0) {
        return Rcpp::List::create(Rcpp::Named("fallback") = true);
      }
      peak_chr[i] = lvl_map[code];
    }
  } else if (TYPEOF(chr_sexp) == STRSXP) {
    SEXP last_s = nullptr;
    int last_id = 0;
    for (int i = 0; i < n_peaks; ++i) {
      SEXP cur = STRING_ELT(chr_sexp, i);
      if (cur == NA_STRING) {
        return Rcpp::List::create(Rcpp::Named("fallback") = true);
      }
      if (cur == last_s) {
        peak_chr[i] = last_id;
      } else {
        last_s = cur;
        auto it = chr_map.find(strip_chr_all(CHAR(cur)));
        last_id = (it != chr_map.end()) ? it->second : 0;
        peak_chr[i] = last_id;
      }
    }
  } else if (!Rf_isObject(chr_sexp) && TYPEOF(chr_sexp) == INTSXP) {
    std::unordered_map<int, int> int_map;
    int_map.reserve(chr_map.size() * 2 + 8);
    for (const auto& kv : chr_map) {
      const std::string& k = kv.first;
      if (!k.empty()) {
        char* endp = nullptr;
        long v = std::strtol(k.c_str(), &endp, 10);
        if (endp == k.c_str() + k.size() && v > INT_MIN && v <= INT_MAX &&
            std::to_string(static_cast<int>(v)) == k) {
          int_map.emplace(static_cast<int>(v), kv.second);
        }
      }
    }
    const int* vals = INTEGER(chr_sexp);
    int last_v = 0;
    int last_id = 0;
    bool has_last = false;
    for (int i = 0; i < n_peaks; ++i) {
      const int v = vals[i];
      if (v == NA_INTEGER) {
        return Rcpp::List::create(Rcpp::Named("fallback") = true);
      }
      if (has_last && v == last_v) {
        peak_chr[i] = last_id;
      } else {
        last_v = v;
        has_last = true;
        auto it = int_map.find(v);
        last_id = (it != int_map.end()) ? it->second : 0;
        peak_chr[i] = last_id;
      }
    }
  } else {
    return Rcpp::List::create(Rcpp::Named("fallback") = true);
  }

  std::vector<int> chr_counts(n_chr + 1, 0);
  for (int i = 0; i < n_peaks; ++i) {
    int c = peak_chr[i];
    if (c >= 1 && c <= n_chr) ++chr_counts[c];
  }
  std::vector<std::vector<PeakCoord>> by_bp1(n_chr + 1);
  std::vector<std::vector<PeakCoord>> by_bp2(n_chr + 1);
  for (int c = 1; c <= n_chr; ++c) {
    by_bp1[c].reserve(chr_counts[c]);
    by_bp2[c].reserve(chr_counts[c]);
  }
  for (int i = 0; i < n_peaks; ++i) {
    int c = peak_chr[i];
    if (c >= 1 && c <= n_chr) {
      by_bp1[c].push_back({p_bp1[i], i});
      by_bp2[c].push_back({p_bp2[i], i});
    }
  }
  auto cmp_bp = [](const PeakCoord& a, const PeakCoord& b) {
    return a.bp < b.bp;
  };
  for (int c = 1; c <= n_chr; ++c) {
    if (!by_bp1[c].empty()) {
      std::sort(by_bp1[c].begin(), by_bp1[c].end(), cmp_bp);
      std::sort(by_bp2[c].begin(), by_bp2[c].end(), cmp_bp);
    }
  }

  Rcpp::IntegerVector win_ptr(n_win + 1);
  Rcpp::IntegerVector win_status(n_win);
  Rcpp::LogicalVector win_has_long(n_win);
  int* p_wptr = INTEGER(win_ptr);
  int* p_wstat = INTEGER(win_status);
  int* p_wlong = LOGICAL(win_has_long);

  std::vector<int> all_peaks;
  all_peaks.reserve(static_cast<size_t>(n_win) * 16);
  std::vector<int> buf;
  buf.reserve(512);

  p_wptr[0] = 0;
  for (int w = 0; w < n_win; ++w) {
    int raw_c = p_wchr[w];
    int c = (raw_c >= 1 && raw_c <= n_chr) ? u_chr_canon[raw_c] : 0;
    buf.clear();
    if (c >= 1 && c <= n_chr && !by_bp1[c].empty()) {
      const double st = p_wst[w];
      const double en = p_wen[w];
      const auto& v1 = by_bp1[c];
      auto lo1 = std::upper_bound(v1.begin(), v1.end(), st,
                                  [](double val, const PeakCoord& x) { return val < x.bp; });
      auto hi1 = std::lower_bound(lo1, v1.end(), en,
                                  [](const PeakCoord& x, double val) { return x.bp < val; });
      for (auto it = lo1; it != hi1; ++it) buf.push_back(it->idx);

      const auto& v2 = by_bp2[c];
      auto lo2 = std::upper_bound(v2.begin(), v2.end(), st,
                                  [](double val, const PeakCoord& x) { return val < x.bp; });
      auto hi2 = std::lower_bound(lo2, v2.end(), en,
                                  [](const PeakCoord& x, double val) { return x.bp < val; });
      for (auto it = lo2; it != hi2; ++it) buf.push_back(it->idx);

      if (buf.size() > 1) {
        std::sort(buf.begin(), buf.end());
        buf.erase(std::unique(buf.begin(), buf.end()), buf.end());
      }
    }

    const int p = static_cast<int>(buf.size());
    if (p <= 1) {
      p_wstat[w] = 0;
      p_wlong[w] = 0;
      p_wptr[w + 1] = static_cast<int>(all_peaks.size());
    } else if (p > max_elements) {
      p_wstat[w] = 2;
      p_wlong[w] = 0;
      p_wptr[w + 1] = static_cast<int>(all_peaks.size());
    } else {
      p_wstat[w] = 1;
      double mn = p_mbp[buf[0]];
      double mx = mn;
      for (int k = 1; k < p; ++k) {
        double v = p_mbp[buf[k]];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      p_wlong[w] = (mx - mn > dist_constraint) ? 1 : 0;
      for (int k = 0; k < p; ++k) all_peaks.push_back(buf[k] + 1);
      p_wptr[w + 1] = static_cast<int>(all_peaks.size());
    }
  }

  Rcpp::IntegerVector win_peaks(all_peaks.size());
  if (!all_peaks.empty()) {
    std::memcpy(INTEGER(win_peaks), all_peaks.data(), all_peaks.size() * sizeof(int));
  }

  if (az_cic_subprofile_enabled()) {
    REprintf("[subprofile] cicero_index: %.4fs\n", az_cic_now_sec() - t0);
  }

  return Rcpp::List::create(
    Rcpp::Named("fallback") = false,
    Rcpp::Named("mean_bp") = mean_bp,
    Rcpp::Named("win_ptr") = win_ptr,
    Rcpp::Named("win_peaks") = win_peaks,
    Rcpp::Named("win_status") = win_status,
    Rcpp::Named("win_has_long") = win_has_long
  );
}

// op = 4: Fused end-to-end C++ pipeline:
//   Stage 1: find_distance_parameter on deduplicated sampled_wins (cold-start bisection)
//   Stage 2: per-chromosome tiled transpose + dsyrk cov + C++ glasso (skipping wi)
//   Stage 3: zero-data.table CSR pair reconciliation + exact SEXP data.frame assembly
SEXP az_cic_run_pipeline(Rcpp::List args) {
  const bool prof = az_cic_subprofile_enabled();
  const double t_all0 = prof ? az_cic_now_sec() : 0.0;

  Rcpp::NumericMatrix exprs_mat = args["exprs"];
  Rcpp::NumericVector mean_bp = args["mean_bp"];
  Rcpp::IntegerVector win_ptr = args["win_ptr"];
  Rcpp::IntegerVector win_peaks = args["win_peaks"];
  Rcpp::IntegerVector w_chr_id = args["w_chr_id"];
  Rcpp::IntegerVector sampled_wins = args["sampled_wins"];  // 1-based (may have dups)
  Rcpp::IntegerVector valid_wins = args["valid_wins"];      // 1-based
  SEXP peak_names_sexp = args["peak_names"];
  const double s_pow = Rcpp::as<double>(args["s_pow"]);
  const int dp_maxit = Rcpp::as<int>(args["dp_maxit"]);
  const double dist_constraint = Rcpp::as<double>(args["distance_constraint"]);
  const double dp_conv = Rcpp::as<double>(args["distance_parameter_convergence"]);
  const double glasso_thr = Rcpp::as<double>(args["glasso_thr"]);
  const int glasso_maxit = Rcpp::as<int>(args["glasso_maxit"]);
  const int req_threads = args.containsElementNamed("n_threads")
    ? Rcpp::as<int>(args["n_threads"]) : 1;
  const int n_threads = cicero_safe_threads(req_threads);

  const int n_peaks = exprs_mat.nrow();
  const int n_agg = exprs_mat.ncol();
  const double* ex = REAL(exprs_mat);
  const double* p_mbp = REAL(mean_bp);
  const int* p_wptr = INTEGER(win_ptr);
  const int* p_wpks = INTEGER(win_peaks);
  const int* p_wchr = INTEGER(w_chr_id);
  const int n_samp = sampled_wins.size();
  const int* p_samp = INTEGER(sampled_wins);
  const int n_valid = valid_wins.size();
  const int* p_vw = INTEGER(valid_wins);

  // ---------------------------------------------------------------------------
  // Stage 1: find_distance_parameter on unique sampled windows
  // ---------------------------------------------------------------------------
  const double t_dp0 = prof ? az_cic_now_sec() : 0.0;
  std::vector<int> u_samp;
  std::vector<int> samp_mult;
  u_samp.reserve(n_samp);
  samp_mult.reserve(n_samp);
  for (int i = 0; i < n_samp; ++i) {
    const int w = p_samp[i];
    bool found = false;
    for (size_t k = 0; k < u_samp.size(); ++k) {
      if (u_samp[k] == w) {
        ++samp_mult[k];
        found = true;
        break;
      }
    }
    if (!found) {
      u_samp.push_back(w);
      samp_mult.push_back(1);
    }
  }

  std::vector<int> local_map(n_peaks, -1);
  std::vector<int> active_ids;
  RawDoubleBuf xc;
  std::vector<const double*> row_ptrs;
  std::vector<double> cov_buf;
  std::vector<double> prev_cov;
  std::vector<double> base_rho;
  std::vector<double> rho_buf;
  std::vector<uint8_t> long_mask;
  WindowScratch gs;

  // Gather active peaks across unique sampled windows
  active_ids.clear();
  for (int w1 : u_samp) {
    const int w = w1 - 1;
    for (int k = p_wptr[w]; k < p_wptr[w + 1]; ++k) {
      const int pk = p_wpks[k] - 1;
      if (local_map[pk] < 0) {
        local_map[pk] = 1;
        active_ids.push_back(pk);
      }
    }
  }
  std::sort(active_ids.begin(), active_ids.end());
  for (size_t i = 0; i < active_ids.size(); ++i) {
    local_map[active_ids[i]] = static_cast<int>(i);
  }
  if (transpose_and_center_subset(ex, n_peaks, n_agg, active_ids, xc, n_threads)) {
    return Rcpp::List::create(Rcpp::Named("has_na") = true);
  }

  const bool s_is_075 = (s_pow == 0.75);
  std::atomic<bool> failed(false);
  auto retry = []() {
    return Rcpp::List::create(Rcpp::Named("solver_failed") = true);
  };
  double dp_sum = 0.0;
  int maxit_warnings = 0;
  double t_dp_cov = 0.0;
  double t_dp_glasso = 0.0;

  if (n_threads <= 1 || u_samp.size() < 2u) {
    for (size_t ui = 0; ui < u_samp.size(); ++ui) {
      const int w = u_samp[ui] - 1;
      const int lo = p_wptr[w];
      const int hi = p_wptr[w + 1];
      const int p = hi - lo;
      const size_t p2 = static_cast<size_t>(p) * static_cast<size_t>(p);

      const double tc0 = prof ? az_cic_now_sec() : 0.0;
      compute_window_cov_fast(p, n_agg, p_wpks + lo, local_map, xc,
                              0, nullptr, prev_cov, row_ptrs, cov_buf);
      if (prof) t_dp_cov += az_cic_now_sec() - tc0;

      base_rho.resize(p2);
      rho_buf.resize(p2);
      long_mask.resize(p2);
      int big_entries = 0;
      for (int j = 0; j < p; ++j) {
        const double mj = p_mbp[p_wpks[lo + j] - 1];
        base_rho[j * p + j] = 0.0;
        long_mask[j * p + j] = 0;
        for (int i = 0; i < j; ++i) {
          const double d = std::abs(p_mbp[p_wpks[lo + i] - 1] - mj);
          double br = 0.0;
          if (d > 1000.0) {
            br = 1.0 - fast_pow_s(1000.0 / d, s_pow, s_is_075);
            if (!std::isfinite(br) || br < 0.0) br = 0.0;
          }
          base_rho[j * p + i] = br;
          base_rho[i * p + j] = br;
          const uint8_t is_long = (d > dist_constraint) ? 1 : 0;
          long_mask[j * p + i] = is_long;
          long_mask[i * p + j] = is_long;
          if (is_long) big_entries += 2;
        }
      }

      const double tg0 = prof ? az_cic_now_sec() : 0.0;
      bool found = false;
      double starting_max = 2.0;
      double dp = 2.0;
      double dp_max = 2.0;
      double dp_min = 0.0;
      int it = 0;
      const double inv_big = 1.0 / static_cast<double>(big_entries);
      const double inv_p2 = 1.0 / static_cast<double>(p2);

      while (!found && it < dp_maxit) {
        for (size_t idx = 0; idx < p2; ++idx) rho_buf[idx] = base_rho[idx] * dp;
        const int lz_res = check_dp_longs_zero(
          p, cov_buf.data(), rho_buf.data(), long_mask.data(),
          inv_big, inv_p2, glasso_thr, glasso_maxit, gs
        );
        if (lz_res < 0) return retry();
        const bool longs_zero = (lz_res != 0);

        if (!longs_zero || (dp == 0.0)) {
          dp_min = dp;
        } else {
          dp_max = dp;
        }
        double new_dp = (dp_min + dp_max) * 0.5;
        if (new_dp == starting_max) {
          new_dp = 2.0 * starting_max;
          starting_max = new_dp;
        }
        const double rel_conv = (dp_min > 0.0) ? (0.001 * glasso_thr * dp_min) : 0.0;
        const double eff_dp_conv = std::max(dp_conv, rel_conv);
        if (eff_dp_conv > std::abs(dp - new_dp)) {
          found = true;
        } else {
          dp = new_dp;
        }
        ++it;
      }
      if (it == dp_maxit) ++maxit_warnings;
      dp_sum += dp * static_cast<double>(samp_mult[ui]);
      if (prof) t_dp_glasso += az_cic_now_sec() - tg0;
    }
  } else {
    const int n_u = static_cast<int>(u_samp.size());
    std::vector<double> dp_vals(n_u, 0.0);
    std::vector<int> warn_flags(n_u, 0);
    const int nt_dp = std::min(n_threads, n_u);

    #pragma omp parallel num_threads(nt_dp)
    {
      WindowScratch gs_t;
      std::vector<const double*> rp_t;
      std::vector<double> cov_t, prev_t, br_t, rho_t;
      std::vector<uint8_t> lm_t;

      #pragma omp for schedule(dynamic, 1)
      for (int ui = 0; ui < n_u; ++ui) {
        const int w = u_samp[ui] - 1;
        const int lo = p_wptr[w];
        const int hi = p_wptr[w + 1];
        const int p = hi - lo;
        const size_t p2 = static_cast<size_t>(p) * static_cast<size_t>(p);

        compute_window_cov_fast(p, n_agg, p_wpks + lo, local_map, xc,
                                0, nullptr, prev_t, rp_t, cov_t);

        br_t.resize(p2);
        rho_t.resize(p2);
        lm_t.resize(p2);
        int big_entries = 0;
        for (int j = 0; j < p; ++j) {
          const double mj = p_mbp[p_wpks[lo + j] - 1];
          br_t[j * p + j] = 0.0;
          lm_t[j * p + j] = 0;
          for (int i = 0; i < j; ++i) {
            const double d = std::abs(p_mbp[p_wpks[lo + i] - 1] - mj);
            double br = 0.0;
            if (d > 1000.0) {
              br = 1.0 - fast_pow_s(1000.0 / d, s_pow, s_is_075);
              if (!std::isfinite(br) || br < 0.0) br = 0.0;
            }
            br_t[j * p + i] = br;
            br_t[i * p + j] = br;
            const uint8_t is_long = (d > dist_constraint) ? 1 : 0;
            lm_t[j * p + i] = is_long;
            lm_t[i * p + j] = is_long;
            if (is_long) big_entries += 2;
          }
        }


        bool found = false;
        double starting_max = 2.0;
        double dp = 2.0;
        double dp_max = 2.0;
        double dp_min = 0.0;
        int it = 0;
        const double inv_big = 1.0 / static_cast<double>(big_entries);
        const double inv_p2 = 1.0 / static_cast<double>(p2);

        while (!found && it < dp_maxit) {
          for (size_t idx = 0; idx < p2; ++idx) rho_t[idx] = br_t[idx] * dp;
          const int lz_res = check_dp_longs_zero(
            p, cov_t.data(), rho_t.data(), lm_t.data(),
            inv_big, inv_p2, glasso_thr, glasso_maxit, gs_t
          );
          if (lz_res < 0) {
            failed.store(true);
            break;
          }
          const bool longs_zero = (lz_res != 0);

          if (!longs_zero || (dp == 0.0)) {
            dp_min = dp;
          } else {
            dp_max = dp;
          }
          double new_dp = (dp_min + dp_max) * 0.5;
          if (new_dp == starting_max) {
            new_dp = 2.0 * starting_max;
            starting_max = new_dp;
          }
          const double rel_conv = (dp_min > 0.0) ? (0.001 * glasso_thr * dp_min) : 0.0;
          const double eff_dp_conv = std::max(dp_conv, rel_conv);
          if (eff_dp_conv > std::abs(dp - new_dp)) {
            found = true;
          } else {
            dp = new_dp;
          }
          ++it;
        }
        dp_vals[ui] = dp;
        if (it == dp_maxit) warn_flags[ui] = 1;
      }
    }

    if (failed.load()) return retry();
    for (int ui = 0; ui < n_u; ++ui) {
      dp_sum += dp_vals[ui] * static_cast<double>(samp_mult[ui]);
      maxit_warnings += warn_flags[ui];
    }
  }

  for (int pk : active_ids) local_map[pk] = -1;
  const double mean_dp = dp_sum / static_cast<double>(n_samp);
  if (prof) {
    REprintf("[subprofile] cicero_dist_param(u=%zu): total=%.4fs (cov=%.4fs, glasso=%.4fs)\n",
             u_samp.size(), az_cic_now_sec() - t_dp0, t_dp_cov, t_dp_glasso);
  }

  // ---------------------------------------------------------------------------
  // Stage 2 + 3 setup: First-seen Peak2 factor codes & ASCII rank of Peak1
  // ---------------------------------------------------------------------------
  const double t_mod0 = prof ? az_cic_now_sec() : 0.0;
  std::vector<int> fcode_of(n_peaks, 0);
  std::vector<int> seen_order;
  seen_order.reserve(n_peaks);
  for (int m = 0; m < n_valid; ++m) {
    const int w = p_vw[m] - 1;
    for (int k = p_wptr[w]; k < p_wptr[w + 1]; ++k) {
      const int pk = p_wpks[k] - 1;
      if (fcode_of[pk] == 0) {
        seen_order.push_back(pk);
        fcode_of[pk] = static_cast<int>(seen_order.size());
      }
    }
  }
  const int n_seen = static_cast<int>(seen_order.size());
  if (n_seen == 0) {
    SEXP p1 = PROTECT(Rf_allocVector(STRSXP, 0));
    SEXP p2 = PROTECT(Rf_allocVector(INTSXP, 0));
    SEXP p2_lvls = PROTECT(Rf_allocVector(STRSXP, 0));
    Rf_setAttrib(p2, R_LevelsSymbol, p2_lvls);
    Rf_setAttrib(p2, R_ClassSymbol, Rf_mkString("factor"));
    SEXP co = PROTECT(Rf_allocVector(REALSXP, 0));
    SEXP df = PROTECT(Rf_allocVector(VECSXP, 3));
    SET_VECTOR_ELT(df, 0, p1);
    SET_VECTOR_ELT(df, 1, p2);
    SET_VECTOR_ELT(df, 2, co);
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 3));
    SET_STRING_ELT(nms, 0, Rf_mkChar("Peak1"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("Peak2"));
    SET_STRING_ELT(nms, 2, Rf_mkChar("coaccess"));
    Rf_setAttrib(df, R_NamesSymbol, nms);
    SEXP rn = PROTECT(Rf_allocVector(INTSXP, 0));
    Rf_setAttrib(df, R_RowNamesSymbol, rn);
    Rf_setAttrib(df, R_ClassSymbol, Rf_mkString("data.frame"));
    UNPROTECT(7);
    return Rcpp::List::create(
      Rcpp::Named("df") = df,
      Rcpp::Named("maxit_warnings") = maxit_warnings,
      Rcpp::Named("mean_dp") = mean_dp
    );
  }

  std::vector<const char*> cstr_cache(n_peaks, nullptr);
  for (int i = 0; i < n_seen; ++i) {
    const int pk = seen_order[i];
    cstr_cache[pk] = CHAR(STRING_ELT(peak_names_sexp, pk));
  }
  std::vector<int> id_by_rank = seen_order;
  std::sort(id_by_rank.begin(), id_by_rank.end(), [&](int a, int b) {
    return std::strcmp(cstr_cache[a], cstr_cache[b]) < 0;
  });
  std::vector<int> rank_of(n_peaks, -1);
  for (int r = 0; r < n_seen; ++r) {
    rank_of[id_by_rank[r]] = r;
  }

  // Pre-allocate flat CSR edge buffer
  std::vector<int> deg(n_seen, 0);
  for (int m = 0; m < n_valid; ++m) {
    const int w = p_vw[m] - 1;
    const int lo = p_wptr[w];
    const int hi = p_wptr[w + 1];
    const int dm = (hi - lo) - 1;
    for (int k = lo; k < hi; ++k) {
      deg[rank_of[p_wpks[k] - 1]] += dm;
    }
  }
  std::vector<size_t> adj_off(n_seen + 1, 0);
  for (int r = 0; r < n_seen; ++r) {
    adj_off[r + 1] = adj_off[r] + static_cast<size_t>(deg[r]);
  }
  std::vector<EdgeEntry> edges(adj_off[n_seen]);
  std::vector<size_t> cursor(adj_off.begin(), adj_off.begin() + n_seen);

  // Group valid windows by chromosome
  int max_chr = 0;
  for (int m = 0; m < n_valid; ++m) {
    int c = p_wchr[p_vw[m] - 1];
    if (c > max_chr) max_chr = c;
  }
  std::vector<std::vector<int>> chr_wins(max_chr + 1);
  for (int m = 0; m < n_valid; ++m) {
    int c = p_wchr[p_vw[m] - 1];
    if (c >= 0 && c <= max_chr) chr_wins[c].push_back(p_vw[m] - 1);
  }

  double t_mod_trans = 0.0;
  double t_mod_cov = 0.0;
  double t_mod_glasso = 0.0;
  std::vector<double> inv_sd;
  std::vector<int> w_ranks;
  std::vector<int> w_fcs;

  for (int c = 0; c <= max_chr; ++c) {
    const auto& wins = chr_wins[c];
    if (wins.empty()) continue;

    active_ids.clear();
    for (int w : wins) {
      for (int k = p_wptr[w]; k < p_wptr[w + 1]; ++k) {
        const int pk = p_wpks[k] - 1;
        if (local_map[pk] < 0) {
          local_map[pk] = 1;
          active_ids.push_back(pk);
        }
      }
    }
    std::sort(active_ids.begin(), active_ids.end());
    for (size_t i = 0; i < active_ids.size(); ++i) {
      local_map[active_ids[i]] = static_cast<int>(i);
    }

    const double tt0 = prof ? az_cic_now_sec() : 0.0;
    if (transpose_and_center_subset(ex, n_peaks, n_agg, active_ids, xc, n_threads)) {
      return Rcpp::List::create(Rcpp::Named("has_na") = true);
    }
    if (prof) t_mod_trans += az_cic_now_sec() - tt0;

    const int n_cw = static_cast<int>(wins.size());
    if (n_threads <= 1 || n_cw < 4) {
      int prev_p = 0;
      const int* prev_pks_1b = nullptr;
      for (int w : wins) {
        const int lo = p_wptr[w];
        const int hi = p_wptr[w + 1];
        const int p = hi - lo;
        const size_t p2 = static_cast<size_t>(p) * static_cast<size_t>(p);

        const double tc0 = prof ? az_cic_now_sec() : 0.0;
        compute_window_cov_fast(p, n_agg, p_wpks + lo, local_map, xc,
                                prev_p, prev_pks_1b, prev_cov, row_ptrs, cov_buf);
        if (prof) t_mod_cov += az_cic_now_sec() - tc0;
        std::swap(prev_cov, cov_buf);
        prev_p = p;
        prev_pks_1b = p_wpks + lo;
        const double* cur_cov_ptr = prev_cov.data();

        const double tg0 = prof ? az_cic_now_sec() : 0.0;
        rho_buf.resize(p2);
        for (int j = 0; j < p; ++j) {
          const double mj = p_mbp[p_wpks[lo + j] - 1];
          rho_buf[j * p + j] = 0.0;
          for (int i = 0; i < j; ++i) {
            const double d = std::abs(p_mbp[p_wpks[lo + i] - 1] - mj);
            double rv = 0.0;
            if (d > 1000.0) {
              rv = (1.0 - fast_pow_s(1000.0 / d, s_pow, s_is_075)) * mean_dp;
              if (!std::isfinite(rv) || rv < 0.0) rv = 0.0;
            }
            rho_buf[j * p + i] = rv;
            rho_buf[i * p + j] = rv;
          }
        }

        if (!solve_window(p, cur_cov_ptr, rho_buf.data(),
                          glasso_thr, glasso_maxit, gs)) return retry();
        if (prof) t_mod_glasso += az_cic_now_sec() - tg0;

        const double* ww = gs.W.data();
        const int ld = gs.ld;
        inv_sd.resize(p);
        w_ranks.resize(p);
        w_fcs.resize(p);
        for (int a = 0; a < p; ++a) {
          const int pk = p_wpks[lo + a] - 1;
          inv_sd[a] = 1.0 / std::sqrt(ww[a * ld + a]);
          w_ranks[a] = rank_of[pk];
          w_fcs[a] = fcode_of[pk];
        }
        for (int b = 0; b < p; ++b) {
          const double isd_b = inv_sd[b];
          const int rb = w_ranks[b];
          const int fcb = w_fcs[b];
          const double* col_b = ww + b * ld;
          for (int a = 0; a < b; ++a) {
            const double val = col_b[a] * inv_sd[a] * isd_b;
            edges[cursor[w_ranks[a]]++] = {fcb, val};
            edges[cursor[rb]++] = {w_fcs[a], val};
          }
        }
      }
    } else {
      // Deterministic lock-free parallel window solving with chunked overlap cov reuse
      std::vector<size_t> win_edge_off(n_cw + 1, 0);
      for (int wi = 0; wi < n_cw; ++wi) {
        const int w = wins[wi];
        const size_t p = static_cast<size_t>(p_wptr[w + 1] - p_wptr[w]);
        win_edge_off[wi + 1] = win_edge_off[wi] + (p * (p - 1)) / 2;
      }
      std::vector<double> chr_cors(win_edge_off[n_cw]);
      const int chunk = std::max(1, std::min(16, (n_cw + 2 * n_threads - 1) / (2 * n_threads)));
      const int n_chunks = (n_cw + chunk - 1) / chunk;
      const int nt_chr = std::min(n_threads, n_chunks);

      const double tg0 = prof ? az_cic_now_sec() : 0.0;
      #pragma omp parallel num_threads(nt_chr)
      {
        WindowScratch gs_t;
        std::vector<const double*> rp_t;
        std::vector<double> cov_t, prev_t, rho_t, isd_t;

        #pragma omp for schedule(dynamic, 1)
        for (int ch = 0; ch < n_chunks; ++ch) {
          const int wi_s = ch * chunk;
          const int wi_e = std::min(wi_s + chunk, n_cw);
          int prev_p = 0;
          const int* prev_pks_1b = nullptr;

          for (int wi = wi_s; wi < wi_e; ++wi) {
            const int w = wins[wi];
            const int lo = p_wptr[w];
            const int hi = p_wptr[w + 1];
            const int p = hi - lo;
            const size_t p2 = static_cast<size_t>(p) * static_cast<size_t>(p);

            compute_window_cov_fast(p, n_agg, p_wpks + lo, local_map, xc,
                                    prev_p, prev_pks_1b, prev_t, rp_t, cov_t);
            std::swap(prev_t, cov_t);
            prev_p = p;
            prev_pks_1b = p_wpks + lo;
            const double* cur_cov_ptr = prev_t.data();

            rho_t.resize(p2);
            for (int j = 0; j < p; ++j) {
              const double mj = p_mbp[p_wpks[lo + j] - 1];
              rho_t[j * p + j] = 0.0;
              for (int i = 0; i < j; ++i) {
                const double d = std::abs(p_mbp[p_wpks[lo + i] - 1] - mj);
                double rv = 0.0;
                if (d > 1000.0) {
                  rv = (1.0 - fast_pow_s(1000.0 / d, s_pow, s_is_075)) * mean_dp;
                  if (!std::isfinite(rv) || rv < 0.0) rv = 0.0;
                }
                rho_t[j * p + i] = rv;
                rho_t[i * p + j] = rv;
              }
            }

            if (!solve_window(p, cur_cov_ptr, rho_t.data(),
                              glasso_thr, glasso_maxit, gs_t)) {
              failed.store(true);
              break;
            }

            const double* ww = gs_t.W.data();
            const int ld = gs_t.ld;
            isd_t.resize(p);
            for (int a = 0; a < p; ++a) isd_t[a] = 1.0 / std::sqrt(ww[a * ld + a]);
            double* dst = chr_cors.data() + win_edge_off[wi];
            size_t pos = 0;
            for (int b = 0; b < p; ++b) {
              const double isd_b = isd_t[b];
              const double* col_b = ww + b * ld;
              for (int a = 0; a < b; ++a) {
                dst[pos++] = col_b[a] * isd_t[a] * isd_b;
              }
            }
          }
        }
      }
      if (prof) t_mod_glasso += az_cic_now_sec() - tg0;

      if (failed.load()) return retry();
      // Deterministic scatter in exact window order
      for (int wi = 0; wi < n_cw; ++wi) {
        const int w = wins[wi];
        const int lo = p_wptr[w];
        const int hi = p_wptr[w + 1];
        const int p = hi - lo;
        w_ranks.resize(p);
        w_fcs.resize(p);
        for (int a = 0; a < p; ++a) {
          const int pk = p_wpks[lo + a] - 1;
          w_ranks[a] = rank_of[pk];
          w_fcs[a] = fcode_of[pk];
        }
        const double* src = chr_cors.data() + win_edge_off[wi];
        size_t pos = 0;
        for (int b = 0; b < p; ++b) {
          const int rb = w_ranks[b];
          const int fcb = w_fcs[b];
          for (int a = 0; a < b; ++a) {
            const double val = src[pos++];
            edges[cursor[w_ranks[a]]++] = {fcb, val};
            edges[cursor[rb]++] = {w_fcs[a], val};
          }
        }
      }
    }

    for (int pk : active_ids) local_map[pk] = -1;
  }

  if (prof) {
    REprintf("[subprofile] cicero_models(n=%d): total=%.4fs (transpose=%.4fs, dsyrk=%.4fs, glasso=%.4fs)\n",
             n_valid, az_cic_now_sec() - t_mod0, t_mod_trans, t_mod_cov, t_mod_glasso);
  }

  // ---------------------------------------------------------------------------
  // Stage 3: Sort & reconcile per peak rank + build exact R data.frame
  // ---------------------------------------------------------------------------
  const double t_asm0 = prof ? az_cic_now_sec() : 0.0;
  size_t total_uniq = 0;
  std::vector<int> uniq_cnt(n_seen, 0);
  auto cmp_fc = [](const EdgeEntry& a, const EdgeEntry& b) {
    return a.fc2 < b.fc2;
  };
  if (n_threads > 1 && n_seen >= 1024) {
    #pragma omp parallel for schedule(dynamic, 256) num_threads(n_threads)
    for (int r = 0; r < n_seen; ++r) {
      const size_t s = adj_off[r];
      const size_t e = adj_off[r + 1];
      if (s == e) continue;
      std::sort(edges.begin() + s, edges.begin() + e, cmp_fc);
      size_t write_pos = s;
      size_t i = s;
      while (i < e) {
        const int fc = edges[i].fc2;
        double sum = edges[i].val;
        double mn = sum;
        double mx = sum;
        int cnt = 1;
        ++i;
        while (i < e && edges[i].fc2 == fc) {
          const double v = edges[i].val;
          sum += v;
          if (v < mn) mn = v;
          if (v > mx) mx = v;
          ++cnt;
          ++i;
        }
        const double co = (mn < 0.0 && mx > 0.0) ? NA_REAL : (sum / static_cast<double>(cnt));
        edges[write_pos++] = {fc, co};
      }
      uniq_cnt[r] = static_cast<int>(write_pos - s);
    }
    for (int r = 0; r < n_seen; ++r) total_uniq += static_cast<size_t>(uniq_cnt[r]);
  } else {
    for (int r = 0; r < n_seen; ++r) {
      const size_t s = adj_off[r];
      const size_t e = adj_off[r + 1];
      if (s == e) continue;
      std::sort(edges.begin() + s, edges.begin() + e, cmp_fc);
      size_t write_pos = s;
      size_t i = s;
      while (i < e) {
        const int fc = edges[i].fc2;
        double sum = edges[i].val;
        double mn = sum;
        double mx = sum;
        int cnt = 1;
        ++i;
        while (i < e && edges[i].fc2 == fc) {
          const double v = edges[i].val;
          sum += v;
          if (v < mn) mn = v;
          if (v > mx) mx = v;
          ++cnt;
          ++i;
        }
        const double co = (mn < 0.0 && mx > 0.0) ? NA_REAL : (sum / static_cast<double>(cnt));
        edges[write_pos++] = {fc, co};
      }
      const int u = static_cast<int>(write_pos - s);
      uniq_cnt[r] = u;
      total_uniq += static_cast<size_t>(u);
    }
  }

  const R_xlen_t n_out = static_cast<R_xlen_t>(total_uniq);
  SEXP out_p1 = PROTECT(Rf_allocVector(STRSXP, n_out));
  SEXP out_p2 = PROTECT(Rf_allocVector(INTSXP, n_out));
  SEXP out_co = PROTECT(Rf_allocVector(REALSXP, n_out));
  SEXP out_rn = PROTECT(Rf_allocVector(INTSXP, n_out));
  SEXP p2_lvls = PROTECT(Rf_allocVector(STRSXP, n_seen));

  for (int i = 0; i < n_seen; ++i) {
    SET_STRING_ELT(p2_lvls, i, STRING_ELT(peak_names_sexp, seen_order[i]));
  }

  int* p2_ptr = INTEGER(out_p2);
  double* co_ptr = REAL(out_co);
  int* rn_ptr = INTEGER(out_rn);

  R_xlen_t out_idx = 0;
  for (int r = 0; r < n_seen; ++r) {
    const int u = uniq_cnt[r];
    if (u == 0) continue;
    const int pk = id_by_rank[r];
    SEXP pk_char = STRING_ELT(peak_names_sexp, pk);
    const int self_fc = fcode_of[pk];
    const size_t s = adj_off[r];
    for (int k = 0; k < u; ++k) {
      const int fc = edges[s + k].fc2;
      SET_STRING_ELT(out_p1, out_idx, pk_char);
      p2_ptr[out_idx] = fc;
      co_ptr[out_idx] = edges[s + k].val;
      rn_ptr[out_idx] = static_cast<int>(out_idx) + 1 + r + (fc > self_fc ? 1 : 0);
      ++out_idx;
    }
  }

  Rf_setAttrib(out_p2, R_LevelsSymbol, p2_lvls);
  Rf_setAttrib(out_p2, R_ClassSymbol, Rf_mkString("factor"));

  SEXP df = PROTECT(Rf_allocVector(VECSXP, 3));
  SET_VECTOR_ELT(df, 0, out_p1);
  SET_VECTOR_ELT(df, 1, out_p2);
  SET_VECTOR_ELT(df, 2, out_co);

  SEXP nms = PROTECT(Rf_allocVector(STRSXP, 3));
  SET_STRING_ELT(nms, 0, Rf_mkChar("Peak1"));
  SET_STRING_ELT(nms, 1, Rf_mkChar("Peak2"));
  SET_STRING_ELT(nms, 2, Rf_mkChar("coaccess"));
  Rf_setAttrib(df, R_NamesSymbol, nms);
  Rf_setAttrib(df, R_RowNamesSymbol, out_rn);
  Rf_setAttrib(df, R_ClassSymbol, Rf_mkString("data.frame"));

  UNPROTECT(7);

  if (prof) {
    REprintf("[subprofile] cicero_assemble(rows=%lld): %.4fs | pipeline_total=%.4fs\n",
             static_cast<long long>(n_out), az_cic_now_sec() - t_asm0,
             az_cic_now_sec() - t_all0);
  }

  return Rcpp::List::create(
    Rcpp::Named("has_na") = false,
    Rcpp::Named("df") = df,
    Rcpp::Named("maxit_warnings") = maxit_warnings,
    Rcpp::Named("mean_dp") = mean_dp
  );
}

}  // namespace

// [[Rcpp::export]]
SEXP az_cicero_exec(int op, Rcpp::List args) {
  switch (op) {
    case 1: return az_cic_index_windows(args);
    case 4: return az_cic_run_pipeline(args);
    default: Rcpp::stop("az_cicero_exec: unknown op %d", op);
  }
  return R_NilValue;
}
