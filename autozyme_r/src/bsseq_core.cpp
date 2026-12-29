// AutoZyme native kernel for bsseq::BSmooth (1D adaptive-tree local binomial quadratic smoother).
#include <Rcpp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#ifndef _WIN32
#include <pthread.h>
#include <unistd.h>
#endif
#endif
#if defined(__GNUC__) && defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

#ifdef _OPENMP
#ifndef _WIN32
static volatile int g_bsseq_forked = 0;
static pid_t g_bsseq_init_pid = 0;

static void bsseq_atfork_child(void) {
  g_bsseq_forked = 1;
}

__attribute__((constructor))
static void bsseq_register_atfork(void) {
  g_bsseq_init_pid = getpid();
  pthread_atfork(nullptr, nullptr, bsseq_atfork_child);
}

static inline int bsseq_safe_threads(int req) {
  if (req <= 1) return 1;
  if (g_bsseq_forked) return 1;
  if (g_bsseq_init_pid != 0 && getpid() != g_bsseq_init_pid) {
    g_bsseq_forked = 1;
    return 1;
  }
  const int max_procs = omp_get_num_procs();
  return (max_procs > 0 && req > max_procs) ? max_procs : req;
}
#else
static inline int bsseq_safe_threads(int req) {
  if (req <= 1) return 1;
  const int max_procs = omp_get_num_procs();
  return (max_procs > 0 && req > max_procs) ? max_procs : req;
}
#endif
#else
static inline int bsseq_safe_threads(int) {
  return 1;
}
#endif

constexpr int LF_OK   = 0;
constexpr int LF_NOPT = 1;
constexpr int LF_INFA = 2;
constexpr int LF_NCON = 3;
constexpr int LF_OOB  = 4;
constexpr int LF_PF   = 5;

constexpr int NR_OK     = 0;
constexpr int NR_BREAK  = 1;
constexpr int NR_REDUCE = 2;

struct ProfStats {
  bool enabled = false;
  double t_alloc   = 0.0;
  double t_extract = 0.0;
  double t_parcomp = 0.0;
  double t_nbhd    = 0.0;
  double t_nr      = 0.0;
  double t_interp  = 0.0;
  int64_t n_verts     = 0;
  int64_t n_nr_iters  = 0;
  int64_t n_eval_pts  = 0;
  int64_t n_fb_verts  = 0;
};

// Precomputed exact entropy constant for clamped integer (M, Cov) in fallback vertices.
struct LogLut {
  static constexpr int MAX_K = 512;
  double log_int[MAX_K + 1];
  double cll_lo[MAX_K + 1];  // m = 0.01, c = k (same value for m = k - 0.01 by symmetry!)
  LogLut() {
    log_int[0] = 0.0;
    cll_lo[0] = 0.0;
    for (int k = 1; k <= MAX_K; ++k) {
      const double dk = static_cast<double>(k);
      log_int[k] = std::log(dk);
      const double p = 0.01 / dk;
      cll_lo[k] = 0.01 * std::log(p) + (dk - 0.01) * std::log(1.0 - p);
    }
  }
  inline double cll(double y, double w) const {
    const int wi = static_cast<int>(w);
    if (wi >= 1 && wi <= MAX_K && static_cast<double>(wi) == w) {
      if (y == 0.01 || y == w - 0.01) return cll_lo[wi];
      const int yi = static_cast<int>(y);
      if (yi >= 1 && yi < wi && static_cast<double>(yi) == y) {
        return y * (log_int[yi] - log_int[wi]) + (w - y) * (log_int[wi - yi] - log_int[wi]);
      }
    }
    double cl = 0.0;
    if (y > 0.0 && y <= w) cl += y * std::log(y / w);
    if (y < w && y >= 0.0) cl += (w - y) * std::log(1.0 - y / w);
    return cl;
  }
};

static inline const LogLut& get_log_lut() {
  static const LogLut lut;
  return lut;
}

static inline double now_sec() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct Jac3 {
  double Z[9];
  double Q[9];
  double dg[3];
  bool decomposed;
};

static inline void eig_dec3(double* X, double* P) {
  for (int i = 0; i < 9; ++i) P[i] = 0.0;
  P[0] = P[4] = P[8] = 1.0;
  for (int iter = 0; iter < 20; ++iter) {
    int ms = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = i + 1; j < 3; ++j) {
        double xij = X[i * 3 + j];
        if (xij * xij > 1.0e-15 * std::fabs(X[i * 3 + i] * X[j * 3 + j])) {
          double c = (X[j * 3 + j] - X[i * 3 + i]) * 0.5;
          double s = -xij;
          double r = std::sqrt(c * c + s * s);
          c /= r;
          s = std::sqrt((1.0 - c) * 0.5) * (s > 0.0 ? 1.0 : -1.0);
          c = std::sqrt((1.0 + c) * 0.5);
          for (int k = 0; k < 3; ++k) {
            double u = X[i * 3 + k], v = X[j * 3 + k];
            X[i * 3 + k] = u * c + v * s;
            X[j * 3 + k] = v * c - u * s;
          }
          for (int k = 0; k < 3; ++k) {
            double u = X[k * 3 + i], v = X[k * 3 + j];
            X[k * 3 + i] = u * c + v * s;
            X[k * 3 + j] = v * c - u * s;
          }
          X[i * 3 + j] = X[j * 3 + i] = 0.0;
          for (int k = 0; k < 3; ++k) {
            double u = P[k * 3 + i], v = P[k * 3 + j];
            P[k * 3 + i] = u * c + v * s;
            P[k * 3 + j] = v * c - u * s;
          }
          ms = 1;
        }
      }
    }
    if (!ms) return;
  }
}

static inline int jac_eigd_solve3(Jac3& J, double* v) {
  if (!J.decomposed) {
    for (int i = 0; i < 3; ++i) {
      double d = J.Z[i * 4];
      J.dg[i] = (d <= 0.0) ? 0.0 : 1.0 / std::sqrt(d);
    }
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        J.Z[i * 3 + j] *= J.dg[i] * J.dg[j];
    eig_dec3(J.Z, J.Q);
    J.decomposed = true;
  }
  for (int i = 0; i < 3; ++i) v[i] *= J.dg[i];
  double mx = J.Z[0];
  if (J.Z[4] > mx) mx = J.Z[4];
  if (J.Z[8] > mx) mx = J.Z[8];
  double tol = 1.0e-8 * mx;
  double w[3];
  int rank = 0;
  for (int i = 0; i < 3; ++i) {
    w[i] = J.Q[0 * 3 + i] * v[0] + J.Q[1 * 3 + i] * v[1] + J.Q[2 * 3 + i] * v[2];
  }
  for (int i = 0; i < 3; ++i) {
    if (J.Z[i * 4] > tol) {
      w[i] /= J.Z[i * 4];
      rank++;
    }
  }
  for (int i = 0; i < 3; ++i) {
    v[i] = J.Q[i * 3 + 0] * w[0] + J.Q[i * 3 + 1] * w[1] + J.Q[i * 3 + 2] * w[2];
  }
  for (int i = 0; i < 3; ++i) v[i] *= J.dg[i];
  return rank;
}

// Fast diagonally-scaled 3x3 LDL^T solve (~12 FLOPs) with exact JAC_EIGD fallback.
static inline int jac_fast_solve3(Jac3& J, double* v) {
  const double d00 = J.Z[0], d11 = J.Z[4], d22 = J.Z[8];
  if (d00 > 0.0 && d11 > 0.0 && d22 > 0.0) {
    const double s0 = 1.0 / std::sqrt(d00);
    const double s1 = 1.0 / std::sqrt(d11);
    const double s2 = 1.0 / std::sqrt(d22);
    const double a = J.Z[1] * s0 * s1;
    const double b = J.Z[2] * s0 * s2;
    const double c = J.Z[5] * s1 * s2;
    const double d1 = 1.0 - a * a;
    if (d1 > 1.0e-6) {
      const double inv_d1 = 1.0 / d1;
      const double l21 = (c - a * b) * inv_d1;
      const double d2 = 1.0 - b * b - l21 * l21 * d1;
      if (d2 > 1.0e-6) {
        const double r0 = v[0] * s0;
        const double r1 = v[1] * s1;
        const double r2 = v[2] * s2;
        const double y0 = r0;
        const double y1 = r1 - a * y0;
        const double y2 = r2 - b * y0 - l21 * y1;
        const double x2 = y2 / d2;
        const double x1 = y1 * inv_d1 - l21 * x2;
        const double x0 = y0 - a * x1 - b * x2;
        v[0] = x0 * s0;
        v[1] = x1 * s1;
        v[2] = x2 * s2;
        return 3;
      }
    }
  }
  return jac_eigd_solve3(J, v);
}

struct Vertex {
  double x;
  double h;
  double f;
  double d;
  int z;
};

static inline bool cpu_has_avx2_fma() {
#if defined(__GNUC__) && defined(__x86_64__)
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

#if defined(__GNUC__) && defined(__x86_64__)
__attribute__((target("avx2,fma")))
static inline __m256d avx2_exp_neg(__m256d x) {
  const __m256d v_min = _mm256_set1_pd(-708.0);
  const __m256d mask_ok = _mm256_cmp_pd(x, v_min, _CMP_GT_OQ);
  const __m256d xc = _mm256_max_pd(x, v_min);
  const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
  const __m256d ln2_hi  = _mm256_set1_pd(0.69314718036912381649);
  const __m256d ln2_lo  = _mm256_set1_pd(1.90821492927058770002e-10);
  const __m256d kd = _mm256_round_pd(_mm256_mul_pd(xc, inv_ln2),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256d r = _mm256_fnmadd_pd(kd, ln2_hi, xc);
  r = _mm256_fnmadd_pd(kd, ln2_lo, r);
  const __m256d r2 = _mm256_mul_pd(r, r);
  const __m256d r4 = _mm256_mul_pd(r2, r2);
  const __m256d p01 = _mm256_add_pd(_mm256_set1_pd(1.0), r);
  const __m256d p23 = _mm256_fmadd_pd(_mm256_set1_pd(1.0/6.0), r, _mm256_set1_pd(0.5));
  const __m256d p45 = _mm256_fmadd_pd(_mm256_set1_pd(1.0/120.0), r, _mm256_set1_pd(1.0/24.0));
  const __m256d p67 = _mm256_fmadd_pd(_mm256_set1_pd(1.0/5040.0), r, _mm256_set1_pd(1.0/720.0));
  const __m256d p89 = _mm256_fmadd_pd(_mm256_set1_pd(1.0/362880.0), r, _mm256_set1_pd(1.0/40320.0));
  const __m256d lo  = _mm256_fmadd_pd(r2, p23, p01);
  const __m256d hi  = _mm256_fmadd_pd(r2, p67, p45);
  const __m256d hi2 = _mm256_fmadd_pd(r4, p89, hi);
  const __m256d p   = _mm256_fmadd_pd(r4, hi2, lo);
  __m128i k32 = _mm256_cvtpd_epi32(kd);
  k32 = _mm_add_epi32(k32, _mm_set1_epi32(1023));
  __m256i k64 = _mm256_cvtepi32_epi64(k32);
  __m256d scale = _mm256_castsi256_pd(_mm256_slli_epi64(k64, 52));
  return _mm256_and_pd(mask_ok, _mm256_mul_pd(p, scale));
}

__attribute__((target("avx2,fma")))
static inline double hsum256_pd(__m256d v) {
  __m128d lo = _mm256_castpd256_pd128(v);
  __m128d hi = _mm256_extractf128_pd(v, 1);
  __m128d s = _mm_add_pd(lo, hi);
  __m128d sh = _mm_unpackhi_pd(s, s);
  return _mm_cvtsd_f64(_mm_add_sd(s, sh));
}

__attribute__((target("avx2,fma")))
static void grad_hess_global_avx2(
    const double* __restrict x, const double* __restrict y, const double* __restrict w,
    int n, double xev, const double* coef, double* f1, double* Z) {
  const __m256d vxev  = _mm256_set1_pd(xev);
  const __m256d vc0   = _mm256_set1_pd(coef[0]);
  const __m256d vc1   = _mm256_set1_pd(coef[1]);
  const __m256d vc2   = _mm256_set1_pd(coef[2]);
  const __m256d vhalf = _mm256_set1_pd(0.5);
  const __m256d vone  = _mm256_set1_pd(1.0);
  const __m256d vsign = _mm256_set1_pd(-0.0);

  __m256d vg0 = _mm256_setzero_pd(), vg1 = _mm256_setzero_pd(), vg2 = _mm256_setzero_pd();
  __m256d vz00 = _mm256_setzero_pd(), vz01 = _mm256_setzero_pd(), vz02 = _mm256_setzero_pd();
  __m256d vz11 = _mm256_setzero_pd(), vz12 = _mm256_setzero_pd(), vz22 = _mm256_setzero_pd();

  int i = 0;
  for (; i + 3 < n; i += 4) {
    const __m256d vx = _mm256_loadu_pd(x + i);
    const __m256d vy = _mm256_loadu_pd(y + i);
    const __m256d vw = _mm256_loadu_pd(w + i);
    const __m256d dx  = _mm256_sub_pd(vx, vxev);
    const __m256d dx2 = _mm256_mul_pd(dx, dx);
    const __m256d x2  = _mm256_mul_pd(vhalf, dx2);
    const __m256d th  = _mm256_fmadd_pd(vc2, x2, _mm256_fmadd_pd(vc1, dx, vc0));
    const __m256d neg_abs = _mm256_or_pd(th, vsign);
    const __m256d ve = avx2_exp_neg(neg_abs);
    const __m256d inv1pe = _mm256_div_pd(vone, _mm256_add_pd(vone, ve));
    const __m256d vp = _mm256_blendv_pd(inv1pe, _mm256_mul_pd(ve, inv1pe), th);
    const __m256d dll  = _mm256_fnmadd_pd(vw, vp, vy);
    const __m256d ddll = _mm256_mul_pd(vw, _mm256_mul_pd(vp, _mm256_sub_pd(vone, vp)));
    vg0  = _mm256_add_pd(vg0, dll);
    vg1  = _mm256_fmadd_pd(dx, dll, vg1);
    vg2  = _mm256_fmadd_pd(x2, dll, vg2);
    vz00 = _mm256_add_pd(vz00, ddll);
    vz01 = _mm256_fmadd_pd(dx, ddll, vz01);
    vz02 = _mm256_fmadd_pd(x2, ddll, vz02);
    vz11 = _mm256_fmadd_pd(dx2, ddll, vz11);
    vz12 = _mm256_fmadd_pd(_mm256_mul_pd(dx, x2), ddll, vz12);
    vz22 = _mm256_fmadd_pd(_mm256_mul_pd(x2, x2), ddll, vz22);
  }
  double g0 = hsum256_pd(vg0), g1 = hsum256_pd(vg1), g2 = hsum256_pd(vg2);
  double z00 = hsum256_pd(vz00), z01 = hsum256_pd(vz01), z02 = hsum256_pd(vz02);
  double z11 = hsum256_pd(vz11), z12 = hsum256_pd(vz12), z22 = hsum256_pd(vz22);
  const double c0 = coef[0], c1 = coef[1], c2 = coef[2];
  for (; i < n; ++i) {
    const double dx = x[i] - xev;
    const double x2 = 0.5 * dx * dx;
    const double th = c0 + c1 * dx + c2 * x2;
    double p = (th < 0.0) ? (std::exp(th) / (1.0 + std::exp(th))) : (1.0 / (1.0 + std::exp(-th)));
    const double wi = w[i];
    const double dll = y[i] - wi * p;
    const double ddll = wi * p * (1.0 - p);
    g0 += dll; g1 += dx * dll; g2 += x2 * dll;
    z00 += ddll; z01 += dx * ddll; z02 += x2 * ddll;
    z11 += dx * dx * ddll; z12 += dx * x2 * ddll; z22 += x2 * x2 * ddll;
  }
  f1[0] = g0; f1[1] = g1; f1[2] = g2;
  Z[0] = z00; Z[1] = Z[3] = z01; Z[2] = Z[6] = z02;
  Z[4] = z11; Z[5] = Z[7] = z12; Z[8] = z22;
}

__attribute__((target("avx2,fma")))
static void grad_hess_local_avx2(
    const double* __restrict x, const double* __restrict y,
    const double* __restrict w, const double* __restrict kw,
    int m, double xev, const double* coef, double* f1, double* Z) {
  const __m256d vxev  = _mm256_set1_pd(xev);
  const __m256d vc0   = _mm256_set1_pd(coef[0]);
  const __m256d vc1   = _mm256_set1_pd(coef[1]);
  const __m256d vc2   = _mm256_set1_pd(coef[2]);
  const __m256d vhalf = _mm256_set1_pd(0.5);
  const __m256d vone  = _mm256_set1_pd(1.0);
  const __m256d vsign = _mm256_set1_pd(-0.0);

  __m256d vg0 = _mm256_setzero_pd(), vg1 = _mm256_setzero_pd(), vg2 = _mm256_setzero_pd();
  __m256d vz00 = _mm256_setzero_pd(), vz01 = _mm256_setzero_pd(), vz02 = _mm256_setzero_pd();
  __m256d vz11 = _mm256_setzero_pd(), vz12 = _mm256_setzero_pd(), vz22 = _mm256_setzero_pd();

  int j = 0;
  for (; j + 3 < m; j += 4) {
    const __m256d vx  = _mm256_loadu_pd(x + j);
    const __m256d vy  = _mm256_loadu_pd(y + j);
    const __m256d vw  = _mm256_loadu_pd(w + j);
    const __m256d vkw = _mm256_loadu_pd(kw + j);
    const __m256d dx  = _mm256_sub_pd(vx, vxev);
    const __m256d dx2 = _mm256_mul_pd(dx, dx);
    const __m256d x2  = _mm256_mul_pd(vhalf, dx2);
    const __m256d th  = _mm256_fmadd_pd(vc2, x2, _mm256_fmadd_pd(vc1, dx, vc0));
    const __m256d neg_abs = _mm256_or_pd(th, vsign);
    const __m256d ve = avx2_exp_neg(neg_abs);
    const __m256d inv1pe = _mm256_div_pd(vone, _mm256_add_pd(vone, ve));
    const __m256d vp = _mm256_blendv_pd(inv1pe, _mm256_mul_pd(ve, inv1pe), th);
    const __m256d wdll  = _mm256_mul_pd(vkw, _mm256_fnmadd_pd(vw, vp, vy));
    const __m256d wddll = _mm256_mul_pd(_mm256_mul_pd(vkw, vw), _mm256_mul_pd(vp, _mm256_sub_pd(vone, vp)));
    vg0  = _mm256_add_pd(vg0, wdll);
    vg1  = _mm256_fmadd_pd(dx, wdll, vg1);
    vg2  = _mm256_fmadd_pd(x2, wdll, vg2);
    vz00 = _mm256_add_pd(vz00, wddll);
    vz01 = _mm256_fmadd_pd(dx, wddll, vz01);
    vz02 = _mm256_fmadd_pd(x2, wddll, vz02);
    vz11 = _mm256_fmadd_pd(dx2, wddll, vz11);
    vz12 = _mm256_fmadd_pd(_mm256_mul_pd(dx, x2), wddll, vz12);
    vz22 = _mm256_fmadd_pd(_mm256_mul_pd(x2, x2), wddll, vz22);
  }
  double g0 = hsum256_pd(vg0), g1 = hsum256_pd(vg1), g2 = hsum256_pd(vg2);
  double z00 = hsum256_pd(vz00), z01 = hsum256_pd(vz01), z02 = hsum256_pd(vz02);
  double z11 = hsum256_pd(vz11), z12 = hsum256_pd(vz12), z22 = hsum256_pd(vz22);
  const double c0 = coef[0], c1 = coef[1], c2 = coef[2];
  for (; j < m; ++j) {
    const double ww = kw[j];
    const double dx = x[j] - xev;
    const double x2 = 0.5 * dx * dx;
    const double th = c0 + c1 * dx + c2 * x2;
    double p = (th < 0.0) ? (std::exp(th) / (1.0 + std::exp(th))) : (1.0 / (1.0 + std::exp(-th)));
    const double wi = w[j];
    const double wdll = ww * (y[j] - wi * p);
    const double wddll = ww * wi * p * (1.0 - p);
    g0 += wdll; g1 += dx * wdll; g2 += x2 * wdll;
    z00 += wddll; z01 += dx * wddll; z02 += x2 * wddll;
    z11 += dx * dx * wddll; z12 += dx * x2 * wddll; z22 += x2 * x2 * wddll;
  }
  f1[0] = g0; f1[1] = g1; f1[2] = g2;
  Z[0] = z00; Z[1] = Z[3] = z01; Z[2] = Z[6] = z02;
  Z[4] = z11; Z[5] = Z[7] = z12; Z[8] = z22;
}
__attribute__((target("avx2,fma")))
static inline __m256d avx2_log1p_unit(__m256d e) {
  // Branchless 4-wide log1p(e) for e in [0, 1]; max abs error < 4.5e-13.
  const __m256d vsplit = _mm256_set1_pd(0.41421356237309504880);
  const __m256d vln2   = _mm256_set1_pd(0.69314718055994530942);
  const __m256d v1     = _mm256_set1_pd(1.0);
  const __m256d v2     = _mm256_set1_pd(2.0);
  const __m256d v3     = _mm256_set1_pd(3.0);
  const __m256d mask_hi = _mm256_cmp_pd(e, vsplit, _CMP_GT_OQ);
  const __m256d u_lo = _mm256_div_pd(e, _mm256_add_pd(v2, e));
  const __m256d u_hi = _mm256_div_pd(_mm256_sub_pd(e, v1), _mm256_add_pd(e, v3));
  const __m256d u    = _mm256_blendv_pd(u_lo, u_hi, mask_hi);
  const __m256d base = _mm256_and_pd(mask_hi, vln2);
  const __m256d u2   = _mm256_mul_pd(u, u);
  __m256d p = _mm256_set1_pd(1.0 / 13.0);
  p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 11.0));
  p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 9.0));
  p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 7.0));
  p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 5.0));
  p = _mm256_fmadd_pd(p, u2, _mm256_set1_pd(1.0 / 3.0));
  p = _mm256_fmadd_pd(p, u2, v1);
  return _mm256_fmadd_pd(_mm256_mul_pd(v2, u), p, base);
}

__attribute__((target("avx2,fma")))
static int likereg_local_exact_avx2(
    const double* __restrict x, const double* __restrict y,
    const double* __restrict w, const double* __restrict kw,
    int m, double xev, const double* coef, double s0, double sum_kw_cll,
    double& lk_out, double* f1, double* Z, int& lf_status) {
  lf_status = LF_OK;
  const __m256d vxev  = _mm256_set1_pd(xev);
  const __m256d vc0   = _mm256_set1_pd(coef[0]);
  const __m256d vc1   = _mm256_set1_pd(coef[1]);
  const __m256d vc2   = _mm256_set1_pd(coef[2]);
  const __m256d vhalf = _mm256_set1_pd(0.5);
  const __m256d vone  = _mm256_set1_pd(1.0);
  const __m256d vsign = _mm256_set1_pd(-0.0);

  __m256d vlk = _mm256_setzero_pd();
  __m256d vg0 = _mm256_setzero_pd(), vg1 = _mm256_setzero_pd(), vg2 = _mm256_setzero_pd();
  __m256d vz00 = _mm256_setzero_pd(), vz01 = _mm256_setzero_pd(), vz02 = _mm256_setzero_pd();
  __m256d vz11 = _mm256_setzero_pd(), vz12 = _mm256_setzero_pd(), vz22 = _mm256_setzero_pd();

  int j = 0;
  for (; j + 3 < m; j += 4) {
    const __m256d vx  = _mm256_loadu_pd(x + j);
    const __m256d vy  = _mm256_loadu_pd(y + j);
    const __m256d vw  = _mm256_loadu_pd(w + j);
    const __m256d vkw = _mm256_loadu_pd(kw + j);
    const __m256d dx  = _mm256_sub_pd(vx, vxev);
    const __m256d dx2 = _mm256_mul_pd(dx, dx);
    const __m256d x2  = _mm256_mul_pd(vhalf, dx2);
    const __m256d th  = _mm256_fmadd_pd(vc2, x2, _mm256_fmadd_pd(vc1, dx, vc0));
    const __m256d neg_abs = _mm256_or_pd(th, vsign);
    const __m256d ve = avx2_exp_neg(neg_abs);
    const __m256d inv1pe = _mm256_div_pd(vone, _mm256_add_pd(vone, ve));
    const __m256d vp = _mm256_blendv_pd(inv1pe, _mm256_mul_pd(ve, inv1pe), th);
    const __m256d vlog1p = avx2_log1p_unit(ve);
    const __m256d y_term = _mm256_blendv_pd(_mm256_sub_pd(vy, vw), vy, th);
    const __m256d ll = _mm256_fnmadd_pd(vw, vlog1p, _mm256_mul_pd(th, y_term));
    vlk = _mm256_fmadd_pd(vkw, ll, vlk);
    const __m256d wdll  = _mm256_mul_pd(vkw, _mm256_fnmadd_pd(vw, vp, vy));
    const __m256d wddll = _mm256_mul_pd(_mm256_mul_pd(vkw, vw), _mm256_mul_pd(vp, _mm256_sub_pd(vone, vp)));
    vg0  = _mm256_add_pd(vg0, wdll);
    vg1  = _mm256_fmadd_pd(dx, wdll, vg1);
    vg2  = _mm256_fmadd_pd(x2, wdll, vg2);
    vz00 = _mm256_add_pd(vz00, wddll);
    vz01 = _mm256_fmadd_pd(dx, wddll, vz01);
    vz02 = _mm256_fmadd_pd(x2, wddll, vz02);
    vz11 = _mm256_fmadd_pd(dx2, wddll, vz11);
    vz12 = _mm256_fmadd_pd(_mm256_mul_pd(dx, x2), wddll, vz12);
    vz22 = _mm256_fmadd_pd(_mm256_mul_pd(x2, x2), wddll, vz22);
  }
  double lk = hsum256_pd(vlk) - sum_kw_cll;
  double g0 = hsum256_pd(vg0), g1 = hsum256_pd(vg1), g2 = hsum256_pd(vg2);
  double z00 = hsum256_pd(vz00), z01 = hsum256_pd(vz01), z02 = hsum256_pd(vz02);
  double z11 = hsum256_pd(vz11), z12 = hsum256_pd(vz12), z22 = hsum256_pd(vz22);
  const double c0 = coef[0], c1 = coef[1], c2 = coef[2];
  for (; j < m; ++j) {
    const double ww = kw[j];
    const double dx = x[j] - xev;
    const double x2 = 0.5 * dx * dx;
    const double th = c0 + c1 * dx + c2 * x2;
    const double yi = y[j], wi = w[j];
    double p;
    if (th < 0.0) {
      const double e = std::exp(th);
      p = e / (1.0 + e);
      lk += ww * (th * yi - wi * std::log1p(e));
    } else {
      const double e = std::exp(-th);
      p = 1.0 / (1.0 + e);
      lk += ww * (th * (yi - wi) - wi * std::log1p(e));
    }
    const double wdll = ww * (yi - wi * p);
    const double wddll = ww * wi * p * (1.0 - p);
    g0 += wdll; g1 += dx * wdll; g2 += x2 * wdll;
    z00 += wddll; z01 += dx * wddll; z02 += x2 * wddll;
    z11 += dx * dx * wddll; z12 += dx * x2 * wddll; z22 += x2 * x2 * wddll;
  }
  f1[0] = g0; f1[1] = g1; f1[2] = g2;
  Z[0] = z00; Z[1] = Z[3] = z01; Z[2] = Z[6] = z02;
  Z[4] = z11; Z[5] = Z[7] = z12; Z[8] = z22;
  lk_out = lk;
  if (lk > -1.0e-5 * s0) { lf_status = LF_PF; return NR_REDUCE; }
  if (std::fabs(c0) > 700.0) { lf_status = LF_OOB; return NR_REDUCE; }
  return NR_OK;
}

__attribute__((target("avx2,fma")))
static void tricube_weights_avx2(
    const double* __restrict x, const double* __restrict y,
    const double* __restrict w, double* __restrict kw,
    int m, double xv, double inv_h, double& s0_out, double& s1_out) {
  const __m256d vxv    = _mm256_set1_pd(xv);
  const __m256d vinvh  = _mm256_set1_pd(inv_h);
  const __m256d vone   = _mm256_set1_pd(1.0);
  const __m256d vabsm  = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFULL));
  __m256d vs0 = _mm256_setzero_pd();
  __m256d vs1 = _mm256_setzero_pd();
  int j = 0;
  for (; j + 3 < m; j += 4) {
    const __m256d vx = _mm256_loadu_pd(x + j);
    const __m256d vy = _mm256_loadu_pd(y + j);
    const __m256d vw = _mm256_loadu_pd(w + j);
    const __m256d u  = _mm256_mul_pd(_mm256_and_pd(_mm256_sub_pd(vx, vxv), vabsm), vinvh);
    const __m256d u3 = _mm256_mul_pd(_mm256_mul_pd(u, u), u);
    const __m256d t  = _mm256_sub_pd(vone, u3);
    const __m256d wv = _mm256_mul_pd(_mm256_mul_pd(t, t), t);
    _mm256_storeu_pd(kw + j, wv);
    vs0 = _mm256_fmadd_pd(wv, vw, vs0);
    vs1 = _mm256_fmadd_pd(wv, vy, vs1);
  }
  double s0 = hsum256_pd(vs0), s1 = hsum256_pd(vs1);
  for (; j < m; ++j) {
    const double u = std::fabs(x[j] - xv) * inv_h;
    const double t = 1.0 - u * u * u;
    const double wv = t * t * t;
    kw[j] = wv;
    s0 += wv * w[j];
    s1 += wv * y[j];
  }
  s0_out = s0;
  s1_out = s1;
}
#endif

struct BlockData {
  const double* x;
  const double* y;
  const double* w;
  int n;
  int k_nn;
  double fixh;
  double fl_lo;
  double fl_hi;
  bool has_pc;
  bool use_avx2;
  double pc_xbar;
  double pc_coef[3];
};

// Zero-log1p gradient + Hessian for strictly-concave global binomial quadratic fit.
static inline void grad_hess_global(
    const BlockData& bd, double xev, const double* coef, double* f1, double* Z) {
#if defined(__GNUC__) && defined(__x86_64__)
  if (bd.use_avx2) {
    grad_hess_global_avx2(bd.x, bd.y, bd.w, bd.n, xev, coef, f1, Z);
    return;
  }
#endif
  double g0 = 0.0, g1 = 0.0, g2 = 0.0;
  double z00 = 0.0, z01 = 0.0, z02 = 0.0, z11 = 0.0, z12 = 0.0, z22 = 0.0;
  const double c0 = coef[0], c1 = coef[1], c2 = coef[2];
  const int n = bd.n;
  for (int i = 0; i < n; ++i) {
    const double dx = bd.x[i] - xev;
    const double x2 = 0.5 * dx * dx;
    const double th = c0 + c1 * dx + c2 * x2;
    double p;
    if (th < 0.0) {
      const double e = std::exp(th);
      p = e / (1.0 + e);
    } else {
      const double e = std::exp(-th);
      p = 1.0 / (1.0 + e);
    }
    const double w = bd.w[i];
    const double dll = bd.y[i] - w * p;
    const double ddll = w * p * (1.0 - p);
    g0 += dll;
    g1 += dx * dll;
    g2 += x2 * dll;
    z00 += ddll;
    z01 += dx * ddll;
    z02 += x2 * ddll;
    z11 += dx * dx * ddll;
    z12 += dx * x2 * ddll;
    z22 += x2 * x2 * ddll;
  }
  f1[0] = g0; f1[1] = g1; f1[2] = g2;
  Z[0] = z00; Z[1] = Z[3] = z01; Z[2] = Z[6] = z02;
  Z[4] = z11; Z[5] = Z[7] = z12; Z[8] = z22;
}

static inline int likereg_global_exact(
    const BlockData& bd, double xev, const double* coef, double s0, double sum_cll,
    double& lk_out, double* f1, double* Z, int& lf_status) {
  lf_status = LF_OK;
  double lk = -sum_cll;
  double g0 = 0.0, g1 = 0.0, g2 = 0.0;
  double z00 = 0.0, z01 = 0.0, z02 = 0.0, z11 = 0.0, z12 = 0.0, z22 = 0.0;
  const double c0 = coef[0], c1 = coef[1], c2 = coef[2];
  const int n = bd.n;
  for (int i = 0; i < n; ++i) {
    const double dx = bd.x[i] - xev;
    const double x2 = 0.5 * dx * dx;
    const double th = c0 + c1 * dx + c2 * x2;
    const double y = bd.y[i], w = bd.w[i];
    double p;
    if (th < 0.0) {
      const double e = std::exp(th);
      p = e / (1.0 + e);
      lk += th * y - w * std::log1p(e);
    } else {
      const double e = std::exp(-th);
      p = 1.0 / (1.0 + e);
      lk += th * (y - w) - w * std::log1p(e);
    }
    const double dll = y - w * p;
    const double ddll = w * p * (1.0 - p);
    g0 += dll;
    g1 += dx * dll;
    g2 += x2 * dll;
    z00 += ddll;
    z01 += dx * ddll;
    z02 += x2 * ddll;
    z11 += dx * dx * ddll;
    z12 += dx * x2 * ddll;
    z22 += x2 * x2 * ddll;
  }
  f1[0] = g0; f1[1] = g1; f1[2] = g2;
  Z[0] = z00; Z[1] = Z[3] = z01; Z[2] = Z[6] = z02;
  Z[4] = z11; Z[5] = Z[7] = z12; Z[8] = z22;
  lk_out = lk;
  if (lk > -1.0e-5 * s0) { lf_status = LF_PF; return NR_REDUCE; }
  if (std::fabs(c0) > 700.0) { lf_status = LF_OOB; return NR_REDUCE; }
  return NR_OK;
}

static inline int run_nr_global(const BlockData& bd, double xev, double* coef) {
  double s0 = 0.0, s1 = 0.0;
  for (int i = 0; i < bd.n; ++i) { s0 += bd.w[i]; s1 += bd.y[i]; }
  if (s0 == 0.0) return LF_NOPT;
  coef[1] = coef[2] = 0.0;
  if (s1 <= 0.0) { coef[0] = -1000.0; return LF_INFA; }
  if (s1 >= s0)  { coef[0] =  1000.0; return LF_INFA; }
  const double c0_init = std::log(s1 / (s0 - s1));
  coef[0] = c0_init;
  const double tol = 1.0e-6 * s0;

  Jac3 J;
  double f1[3];
  bool ok_fast = (std::fabs(c0_init) <= 3.5);
  if (ok_fast) {
    grad_hess_global(bd, xev, coef, f1, J.Z);
    J.decomposed = false;
    bool converged = false;
    for (int iter = 0; iter < 20; ++iter) {
      const double g0 = f1[0], g1 = f1[1], g2 = f1[2];
      int rank = jac_fast_solve3(J, f1);
      const double d0 = f1[0], d1 = f1[1], d2 = f1[2];
      const double ndec = 0.5 * (g0 * d0 + g1 * d1 + g2 * d2);
      if (rank < 3 || ndec < 0.0 || !std::isfinite(ndec) || std::fabs(d0) > 5.0) {
        ok_fast = false;
        break;
      }
      coef[0] += d0; coef[1] += d1; coef[2] += d2;
      if (std::fabs(coef[0]) > 3.5) { ok_fast = false; break; }
      if (ndec < tol) { converged = true; break; }
      grad_hess_global(bd, xev, coef, f1, J.Z);
      J.decomposed = false;
      const double dir_new = f1[0] * d0 + f1[1] * d1 + f1[2] * d2;
      if (dir_new < -ndec) { ok_fast = false; break; }
    }
    if (ok_fast && converged) return LF_OK;
  }

  // Exact lk-tracked fallback
  coef[0] = c0_init; coef[1] = 0.0; coef[2] = 0.0;
  double sum_cll = 0.0;
  for (int i = 0; i < bd.n; ++i) {
    const double y = bd.y[i], w = bd.w[i];
    if (y > 0.0 && y <= w) sum_cll += y * std::log(y / w);
    if (y < w && y >= 0.0) sum_cll += (w - y) * std::log(1.0 - y / w);
  }
  double delta[3], old_coef[3];
  double f = 0.0;
  int lf_status = LF_OK;
  int fr = likereg_global_exact(bd, xev, coef, s0, sum_cll, f, f1, J.Z, lf_status);
  J.decomposed = false;

  for (int iter = 0; iter < 20; ++iter) {
    old_coef[0] = coef[0]; old_coef[1] = coef[1]; old_coef[2] = coef[2];
    double old_f = f;
    int rank = jac_eigd_solve3(J, f1);
    delta[0] = f1[0]; delta[1] = f1[1]; delta[2] = f1[2];
    if (rank == 0) delta[0] = -f / f1[0];

    double nc = old_coef[0]*old_coef[0] + old_coef[1]*old_coef[1] + old_coef[2]*old_coef[2];
    double nd = delta[0]*delta[0] + delta[1]*delta[1] + delta[2]*delta[2];
    double cut = std::sqrt(nc / nd);
    if (cut > 1.0) cut = 1.0;
    cut *= 0.0001;
    double lambda = 1.0;
    do {
      coef[0] = old_coef[0] + lambda * delta[0];
      coef[1] = old_coef[1] + lambda * delta[1];
      coef[2] = old_coef[2] + lambda * delta[2];
      f = old_f - 1.0;
      fr = likereg_global_exact(bd, xev, coef, s0, sum_cll, f, f1, J.Z, lf_status);
      J.decomposed = false;
      if (fr == NR_BREAK) return lf_status;
      lambda = (fr == NR_REDUCE) ? lambda * 0.5 : lambda * 0.1;
    } while ((lambda > cut) && (f <= old_f - 1.0e-3));
    if (f < old_f - 1.0e-3) return LF_NCON;
    if (fr == NR_REDUCE) return lf_status;
    if (std::fabs(f - old_f) < tol) return lf_status;
  }
  return LF_NCON;
}

static inline void grad_hess_local(
    const BlockData& bd, int idx_lo, int idx_hi, double xev, const double* kw,
    const double* coef, double* f1, double* Z) {
#if defined(__GNUC__) && defined(__x86_64__)
  if (bd.use_avx2) {
    grad_hess_local_avx2(bd.x + idx_lo, bd.y + idx_lo, bd.w + idx_lo, kw,
                         idx_hi - idx_lo + 1, xev, coef, f1, Z);
    return;
  }
#endif
  double g0 = 0.0, g1 = 0.0, g2 = 0.0;
  double z00 = 0.0, z01 = 0.0, z02 = 0.0, z11 = 0.0, z12 = 0.0, z22 = 0.0;
  const double c0 = coef[0], c1 = coef[1], c2 = coef[2];
  for (int j = 0, i = idx_lo; i <= idx_hi; ++i, ++j) {
    const double ww = kw[j];
    const double dx = bd.x[i] - xev;
    const double x2 = 0.5 * dx * dx;
    const double th = c0 + c1 * dx + c2 * x2;
    double p;
    if (th < 0.0) {
      const double e = std::exp(th);
      p = e / (1.0 + e);
    } else {
      const double e = std::exp(-th);
      p = 1.0 / (1.0 + e);
    }
    const double w = bd.w[i];
    const double wdll = ww * (bd.y[i] - w * p);
    const double wddll = ww * w * p * (1.0 - p);
    g0 += wdll;
    g1 += dx * wdll;
    g2 += x2 * wdll;
    z00 += wddll;
    z01 += dx * wddll;
    z02 += x2 * wddll;
    z11 += dx * dx * wddll;
    z12 += dx * x2 * wddll;
    z22 += x2 * x2 * wddll;
  }
  f1[0] = g0; f1[1] = g1; f1[2] = g2;
  Z[0] = z00; Z[1] = Z[3] = z01; Z[2] = Z[6] = z02;
  Z[4] = z11; Z[5] = Z[7] = z12; Z[8] = z22;
}

static inline int likereg_local_exact(
    const BlockData& bd, int idx_lo, int idx_hi, double xev, const double* kw,
    const double* coef, double s0, double sum_kw_cll,
    double& lk_out, double* f1, double* Z, int& lf_status) {
#if defined(__GNUC__) && defined(__x86_64__)
  if (bd.use_avx2) {
    return likereg_local_exact_avx2(bd.x + idx_lo, bd.y + idx_lo, bd.w + idx_lo, kw,
                                    idx_hi - idx_lo + 1, xev, coef, s0, sum_kw_cll,
                                    lk_out, f1, Z, lf_status);
  }
#endif
  lf_status = LF_OK;
  double lk = -sum_kw_cll;
  double g0 = 0.0, g1 = 0.0, g2 = 0.0;
  double z00 = 0.0, z01 = 0.0, z02 = 0.0, z11 = 0.0, z12 = 0.0, z22 = 0.0;
  const double c0 = coef[0], c1 = coef[1], c2 = coef[2];
  for (int j = 0, i = idx_lo; i <= idx_hi; ++i, ++j) {
    const double ww = kw[j];
    const double dx = bd.x[i] - xev;
    const double x2 = 0.5 * dx * dx;
    const double th = c0 + c1 * dx + c2 * x2;
    const double y = bd.y[i], w = bd.w[i];
    double p;
    if (th < 0.0) {
      const double e = std::exp(th);
      p = e / (1.0 + e);
      lk += ww * (th * y - w * std::log1p(e));
    } else {
      const double e = std::exp(-th);
      p = 1.0 / (1.0 + e);
      lk += ww * (th * (y - w) - w * std::log1p(e));
    }
    const double wdll = ww * (y - w * p);
    const double wddll = ww * w * p * (1.0 - p);
    g0 += wdll;
    g1 += dx * wdll;
    g2 += x2 * wdll;
    z00 += wddll;
    z01 += dx * wddll;
    z02 += x2 * wddll;
    z11 += dx * dx * wddll;
    z12 += dx * x2 * wddll;
    z22 += x2 * x2 * wddll;
  }
  f1[0] = g0; f1[1] = g1; f1[2] = g2;
  Z[0] = z00; Z[1] = Z[3] = z01; Z[2] = Z[6] = z02;
  Z[4] = z11; Z[5] = Z[7] = z12; Z[8] = z22;
  lk_out = lk;
  if (lk > -1.0e-5 * s0) { lf_status = LF_PF; return NR_REDUCE; }
  if (std::fabs(c0) > 700.0) { lf_status = LF_OOB; return NR_REDUCE; }
  return NR_OK;
}

static inline Vertex fit_vertex(const BlockData& bd, double xv,
                                int z_lo, int z_hi,
                                std::vector<double>& kw_buf, ProfStats& ps) {
  double t0 = ps.enabled ? now_sec() : 0.0;
  const double* xd = bd.x;
  const int n = bd.n;
  const int k = bd.k_nn;

  // Bracketed binary search within [z_lo, z_hi] for closest point z to xv.
  int z;
  if (xv <= xd[z_lo]) z = z_lo;
  else if (xv >= xd[z_hi]) z = z_hi;
  else {
    int l = z_lo, r = z_hi;
    while (r - l > 1) {
      int mid = (l + r) >> 1;
      if (xd[mid] > xv) r = mid; else l = mid;
    }
    z = ((xv - xd[l]) > (xd[r] - xv)) ? r : l;
  }

  // O(log k) exact nearest-neighbor bandwidth search matching nbhd1 tie-break.
  double hv = 0.0;
  if (k > 0) {
    int lo = z - k + 1;
    if (lo < 0) lo = 0;
    int hi = z;
    if (hi > n - k) hi = n - k;
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if ((xd[mid + k] - xv) <= (xv - xd[mid])) lo = mid + 1;
      else hi = mid;
    }
    hv = xv - xd[lo];
    const double hr = xd[lo + k - 1] - xv;
    if (hr > hv) hv = hr;
  }
  if (hv < bd.fixh) hv = bd.fixh;

  int z0 = (xd[z] > xv) ? z - 1 : z;
  int idx_lo = z0 + 1;
  for (int i = z0; i >= 0; --i) {
    double dist = xv - xd[i];
    if (hv == 0.0 ? (dist == 0.0) : (dist < hv)) idx_lo = i;
    else break;
  }
  int idx_hi = z0;
  for (int i = z0 + 1; i < n; ++i) {
    double dist = xd[i] - xv;
    if (hv == 0.0 ? (dist == 0.0) : (dist < hv)) idx_hi = i;
    else break;
  }

  const int m = idx_hi - idx_lo + 1;
  if (static_cast<int>(kw_buf.size()) < m) kw_buf.resize(m * 2);
  double* kw = kw_buf.data();

  double s0 = 0.0, s1 = 0.0;
  if (hv == 0.0) {
    for (int j = 0, i = idx_lo; i <= idx_hi; ++i, ++j) {
      kw[j] = 1.0;
      s0 += bd.w[i];
      s1 += bd.y[i];
    }
  } else {
    const double inv_h = 1.0 / hv;
#if defined(__GNUC__) && defined(__x86_64__)
    if (bd.use_avx2) {
      tricube_weights_avx2(xd + idx_lo, bd.y + idx_lo, bd.w + idx_lo, kw, m, xv, inv_h, s0, s1);
    } else
#endif
    {
      for (int j = 0, i = idx_lo; i <= idx_hi; ++i, ++j) {
        const double u = std::fabs(xd[i] - xv) * inv_h;
        const double t = 1.0 - u * u * u;
        const double wv = t * t * t;
        kw[j] = wv;
        s0 += wv * bd.w[i];
        s1 += wv * bd.y[i];
      }
    }
  }

  double t1 = ps.enabled ? now_sec() : 0.0;
  if (ps.enabled) {
    ps.t_nbhd += (t1 - t0);
    ps.n_verts += 1;
  }

  double coef[3] = {0.0, 0.0, 0.0};
  int lf_status = LF_OK;
  if (s0 == 0.0) {
    lf_status = LF_NOPT;
  } else if (s1 <= 0.0) {
    coef[0] = -1000.0; lf_status = LF_INFA;
  } else if (s1 >= s0) {
    coef[0] =  1000.0; lf_status = LF_INFA;
  } else {
    const double c0_init = std::log(s1 / (s0 - s1));
    coef[0] = c0_init;
    const double tol = 1.0e-6 * s0;
    Jac3 J;
    double f1[3];

    bool ok_fast = (std::fabs(c0_init) <= 3.5);
    bool converged = false;
    if (ok_fast) {
      grad_hess_local(bd, idx_lo, idx_hi, xv, kw, coef, f1, J.Z);
      if (ps.enabled) ps.n_eval_pts += m;
      J.decomposed = false;
      for (int iter = 0; iter < 20; ++iter) {
        if (ps.enabled) ps.n_nr_iters += 1;
        const double g0 = f1[0], g1 = f1[1], g2 = f1[2];
        int rank = jac_fast_solve3(J, f1);
        const double d0 = f1[0], d1 = f1[1], d2 = f1[2];
        const double ndec = 0.5 * (g0 * d0 + g1 * d1 + g2 * d2);
        if (rank < 3 || ndec < 0.0 || !std::isfinite(ndec) || std::fabs(d0) > 5.0) {
          ok_fast = false;
          break;
        }
        coef[0] += d0; coef[1] += d1; coef[2] += d2;
        if (std::fabs(coef[0]) > 3.5) {
          ok_fast = false;
          break;
        }
        if (ndec < tol) {
          converged = true;
          break;
        }
        grad_hess_local(bd, idx_lo, idx_hi, xv, kw, coef, f1, J.Z);
        if (ps.enabled) ps.n_eval_pts += m;
        J.decomposed = false;
        const double dir_new = f1[0] * d0 + f1[1] * d1 + f1[2] * d2;
        if (dir_new < -ndec) {
          ok_fast = false;
          break;
        }
      }
    }

    if (!ok_fast || !converged) {
      if (ps.enabled) ps.n_fb_verts += 1;
      coef[0] = c0_init; coef[1] = 0.0; coef[2] = 0.0;
      const LogLut& lut = get_log_lut();
      double sum_kw_cll = 0.0;
      for (int j = 0, i = idx_lo; i <= idx_hi; ++i, ++j) {
        sum_kw_cll += kw[j] * lut.cll(bd.y[i], bd.w[i]);
      }
      double delta[3], old_coef[3];
      double f = 0.0;
      int fr = likereg_local_exact(bd, idx_lo, idx_hi, xv, kw, coef, s0, sum_kw_cll, f, f1, J.Z, lf_status);
      if (ps.enabled) ps.n_eval_pts += m;
      J.decomposed = false;
      for (int iter = 0; iter < 20; ++iter) {
        if (ps.enabled) ps.n_nr_iters += 1;
        old_coef[0] = coef[0]; old_coef[1] = coef[1]; old_coef[2] = coef[2];
        double old_f = f;
        int rank = jac_fast_solve3(J, f1);
        delta[0] = f1[0]; delta[1] = f1[1]; delta[2] = f1[2];
        if (rank == 0) delta[0] = -f / f1[0];
        double nc = old_coef[0]*old_coef[0] + old_coef[1]*old_coef[1] + old_coef[2]*old_coef[2];
        double nd = delta[0]*delta[0] + delta[1]*delta[1] + delta[2]*delta[2];
        double cut = std::sqrt(nc / nd);
        if (cut > 1.0) cut = 1.0;
        cut *= 0.0001;
        double lambda = 1.0;
        do {
          coef[0] = old_coef[0] + lambda * delta[0];
          coef[1] = old_coef[1] + lambda * delta[1];
          coef[2] = old_coef[2] + lambda * delta[2];
          f = old_f - 1.0;
          fr = likereg_local_exact(bd, idx_lo, idx_hi, xv, kw, coef, s0, sum_kw_cll, f, f1, J.Z, lf_status);
          if (ps.enabled) ps.n_eval_pts += m;
          J.decomposed = false;
          if (fr == NR_BREAK) break;
          lambda = (fr == NR_REDUCE) ? lambda * 0.5 : lambda * 0.1;
        } while ((lambda > cut) && (f <= old_f - 1.0e-3));
        if (fr == NR_BREAK || f < old_f - 1.0e-3 || fr == NR_REDUCE || std::fabs(f - old_f) < tol) break;
      }
      if (lf_status == LF_OOB) coef[0] = coef[1] = coef[2] = 0.0;
    }
  }

  double f_res = coef[0];
  double d_res = coef[1];
  if (bd.has_pc) {
    double dx_pc = xv - bd.pc_xbar;
    f_res -= bd.pc_coef[0] + bd.pc_coef[1] * dx_pc + bd.pc_coef[2] * (0.5 * dx_pc * dx_pc);
    d_res -= bd.pc_coef[1] + bd.pc_coef[2] * dx_pc;
  }
  if (ps.enabled) ps.t_nr += (now_sec() - t1);
  return Vertex{xv, hv, f_res, d_res, z};
}

static void grow_1d(const BlockData& bd, const Vertex& vl, const Vertex& vr,
                    std::vector<Vertex>& out, std::vector<double>& kw_buf,
                    int depth, ProfStats& ps) {
  double hmin = 0.0;
  if (vl.h > 0.0) hmin = vl.h;
  if (vr.h > 0.0 && (hmin == 0.0 || vr.h < hmin)) hmin = vr.h;
  double le = vr.x - vl.x;
  double score = (hmin == 0.0) ? (2.0 * le / (bd.fl_hi - bd.fl_lo)) : (le / hmin);
  if (score <= 0.8 || depth >= 40) return;
  double xm = 0.5 * (vl.x + vr.x);
  if (xm <= vl.x || xm >= vr.x) return;
  Vertex vm = fit_vertex(bd, xm, vl.z, vr.z, kw_buf, ps);
  grow_1d(bd, vl, vm, out, kw_buf, depth + 1, ps);
  out.push_back(vm);
  grow_1d(bd, vm, vr, out, kw_buf, depth + 1, ps);
}

// Grow top `max_depth` levels of 1D adaptive tree, recording left-to-right
// boundary vertices and per-gap depth (-1 if already leaf, else max_depth).
static void grow_1d_top(const BlockData& bd, const Vertex& vl, const Vertex& vr,
                        std::vector<Vertex>& top_verts, std::vector<int>& gap_depths,
                        std::vector<double>& kw_buf, int depth, int max_depth, ProfStats& ps) {
  double hmin = 0.0;
  if (vl.h > 0.0) hmin = vl.h;
  if (vr.h > 0.0 && (hmin == 0.0 || vr.h < hmin)) hmin = vr.h;
  double le = vr.x - vl.x;
  double score = (hmin == 0.0) ? (2.0 * le / (bd.fl_hi - bd.fl_lo)) : (le / hmin);
  if (score <= 0.8 || depth >= 40) {
    gap_depths.push_back(-1);
    return;
  }
  double xm = 0.5 * (vl.x + vr.x);
  if (xm <= vl.x || xm >= vr.x) {
    gap_depths.push_back(-1);
    return;
  }
  if (depth >= max_depth) {
    gap_depths.push_back(depth);
    return;
  }
  Vertex vm = fit_vertex(bd, xm, vl.z, vr.z, kw_buf, ps);
  grow_1d_top(bd, vl, vm, top_verts, gap_depths, kw_buf, depth + 1, max_depth, ps);
  top_verts.push_back(vm);
  grow_1d_top(bd, vm, vr, top_verts, gap_depths, kw_buf, depth + 1, max_depth, ps);
}

static inline void interp_range(
    const std::vector<Vertex>& verts, const BlockData& bd,
    bool pos_is_int, const int* pos_ip, const double* pos_dp,
    int lo, int start_i, int end_i, double* out_blk) {
  const int nv = static_cast<int>(verts.size());
  if (start_i >= end_i) return;
  int iv = 0;
  if (nv > 1 && start_i > 0) {
    const double px0 = pos_is_int ? static_cast<double>(pos_ip[lo + start_i])
                                  : pos_dp[lo + start_i];
    // Find largest iv in [0, nv-2] such that verts[iv].x <= px0 (or 0 if px0 < verts[0].x).
    int l = 0, r = nv - 1;
    while (l + 1 < r) {
      int mid = (l + r) >> 1;
      if (verts[mid].x <= px0) l = mid;
      else r = mid;
    }
    iv = l;
  }
  for (int i = start_i; i < end_i; ++i) {
    const double px = pos_is_int ? static_cast<double>(pos_ip[lo + i]) : pos_dp[lo + i];
    double val;
    if (nv == 1) {
      val = verts[0].f;
    } else {
      while (iv + 1 < nv - 1 && px >= verts[iv + 1].x) iv++;
      const Vertex& v0 = verts[iv];
      const Vertex& v1 = verts[iv + 1];
      const double z = v1.x - v0.x;
      if (z == 0.0) {
        val = v0.f;
      } else {
        const double u = (px - v0.x) / z;
        if (u < 0.0) {
          val = v0.f + (px - v0.x) * v0.d;
        } else if (u > 1.0) {
          val = v1.f + (px - v1.x) * v1.d;
        } else {
          const double phi1 = u * u * (3.0 - 2.0 * u);
          const double phi0 = 1.0 - phi1;
          const double u1 = 1.0 - u;
          const double phi2 = u * u1 * u1 * z;
          const double phi3 = u * u * (u - 1.0) * z;
          val = phi0 * v0.f + phi1 * v1.f + phi2 * v0.d + phi3 * v1.d;
        }
      }
    }
    if (bd.has_pc) {
      const double dx = px - bd.pc_xbar;
      val += bd.pc_coef[0] + bd.pc_coef[1] * dx + bd.pc_coef[2] * (0.5 * dx * dx);
    }
    out_blk[i] = val;
  }
}

// A quadratic across separated islands can be nearly rank deficient even
// when the Newton decrement is small. Route the entire fit (including the
// global polynomial) to locfit before either native solver runs.
static bool island_spacing(const std::vector<double>& x) {
  if (x.size() < 3) return false;
  const size_t n = x.size() - 1;
  const double span = x.back() - x.front();
  const double mean = span / n;
  double clipped = 0;
  // Sum min(gap, mean) / span equals one minus the fraction of the
  // span in excess of uniform spacing. This is invariant to position units.
  // Also screen local runs in mixed blocks, discounting one isolated gap
  // (e.g. a centromere) in each run to detect repeated separation.
  constexpr size_t window = 1024;
  for (size_t i = 0; i < n; i += window) {
    const size_t end = std::min(n, i + window);
    double largest = 0;
    for (size_t j = i; j < end; ++j) {
      const double gap = x[j+1] - x[j];
      clipped += std::min(gap, mean);
      largest = std::max(largest, gap);
    }
    if (end - i == window) {
      const double rest = x[end] - x[i] - largest;
      const double avg = rest / (window - 1);
      double local = -std::min(largest, avg);
      for (size_t j = i; j < end; ++j)
        local += std::min(x[j+1] - x[j], avg);
      if (6 * local < rest) return true;
    }
  }
  return clipped <= 0.4 * span;
}

static inline bool extract_block_raw(
    bool pos_is_int, const int* pos_ip, const double* pos_dp,
    bool m_is_int, const int* m_ip, const double* m_dp,
    bool c_is_int, const int* c_ip, const double* c_dp,
    R_xlen_t col_off, int lo, int n_loci,
    std::vector<double>& xc, std::vector<double>& yc, std::vector<double>& wc) {
  xc.clear(); yc.clear(); wc.clear();
  if (static_cast<int>(xc.capacity()) < n_loci) {
    xc.reserve(n_loci); yc.reserve(n_loci); wc.reserve(n_loci);
  }
  if (pos_is_int && m_is_int && c_is_int) {
    const int* p_ptr = pos_ip + lo;
    const int* m_ptr = m_ip + col_off + lo;
    const int* c_ptr = c_ip + col_off + lo;
    for (int i = 0; i < n_loci; ++i) {
      const int pi = p_ptr[i], mi = m_ptr[i], ci = c_ptr[i];
      if (pi == NA_INTEGER || mi == NA_INTEGER || ci == NA_INTEGER) return false;
      if (ci > 0) {
        double mv = static_cast<double>(mi);
        const double cv = static_cast<double>(ci);
        if (mv < 0.01) mv = 0.01;
        const double hi_m = cv - 0.01;
        if (hi_m < mv) mv = hi_m;
        xc.push_back(static_cast<double>(pi));
        yc.push_back(mv);
        wc.push_back(cv);
      }
    }
    return !island_spacing(xc);
  }
  for (int i = 0; i < n_loci; ++i) {
    double px, mv, cv;
    if (pos_is_int) {
      int v = pos_ip[lo + i];
      if (v == NA_INTEGER) return false;
      px = static_cast<double>(v);
    } else {
      px = pos_dp[lo + i];
      if (!std::isfinite(px)) return false;
    }
    if (m_is_int) {
      int v = m_ip[col_off + lo + i];
      if (v == NA_INTEGER) return false;
      mv = static_cast<double>(v);
    } else {
      mv = m_dp[col_off + lo + i];
      if (!std::isfinite(mv)) return false;
    }
    if (c_is_int) {
      int v = c_ip[col_off + lo + i];
      if (v == NA_INTEGER) return false;
      cv = static_cast<double>(v);
    } else {
      cv = c_dp[col_off + lo + i];
      if (!std::isfinite(cv)) return false;
    }
    if (cv > 0.0) {
      if (cv <= 0.02) return false;
      if (mv < 0.01) mv = 0.01;
      const double hi_m = cv - 0.01;
      if (hi_m < mv) mv = hi_m;
      xc.push_back(px);
      yc.push_back(mv);
      wc.push_back(cv);
    }
  }
  return !island_spacing(xc);
}

static SEXP az_bs_smooth_all(const Rcpp::List& args) {
  SEXP pos_s = args["pos"];
  SEXP M_s   = args["M"];
  SEXP Cov_s = args["Cov"];
  Rcpp::IntegerVector row_starts = args["row_starts"];
  Rcpp::IntegerVector row_ends   = args["row_ends"];
  const double ns   = Rcpp::as<double>(args["ns"]);
  const double fixh = Rcpp::as<double>(args["h"]);
  const bool prof   = Rcpp::as<bool>(args["profile"]);
  const int req_threads = args.containsElementNamed("n_threads")
                            ? Rcpp::as<int>(args["n_threads"])
                            : 1;

  if ((TYPEOF(pos_s) != INTSXP && TYPEOF(pos_s) != REALSXP) ||
      (TYPEOF(M_s) != INTSXP && TYPEOF(M_s) != REALSXP) ||
      (TYPEOF(Cov_s) != INTSXP && TYPEOF(Cov_s) != REALSXP)) {
    Rcpp::stop("az_bs_smooth_all: pos, M, Cov must be integer or numeric");
  }

  const R_xlen_t n_rows = Rf_nrows(M_s);
  const R_xlen_t n_cols = Rf_ncols(M_s);
  const int n_blocks = row_starts.size();

  const int n_threads = bsseq_safe_threads(req_threads);

  ProfStats ps;
  ps.enabled = prof;

  double t_al0 = prof ? now_sec() : 0.0;
  Rcpp::NumericMatrix coef_mat = Rcpp::no_init(static_cast<int>(n_rows), static_cast<int>(n_cols));
  if (prof) ps.t_alloc = now_sec() - t_al0;

  double* coef_out = REAL(coef_mat);
  std::vector<int> fallback_tasks;

  const bool use_avx2 = cpu_has_avx2_fma();
  const bool pos_is_int = (TYPEOF(pos_s) == INTSXP);
  const bool m_is_int   = (TYPEOF(M_s) == INTSXP);
  const bool c_is_int   = (TYPEOF(Cov_s) == INTSXP);
  const int* pos_ip = pos_is_int ? INTEGER(pos_s) : nullptr;
  const double* pos_dp = pos_is_int ? nullptr : REAL(pos_s);
  const int* m_ip = m_is_int ? INTEGER(M_s) : nullptr;
  const double* m_dp = m_is_int ? nullptr : REAL(M_s);
  const int* c_ip = c_is_int ? INTEGER(Cov_s) : nullptr;
  const double* c_dp = c_is_int ? nullptr : REAL(Cov_s);

  std::vector<int> rstarts(n_blocks), rends(n_blocks);
  for (int b = 0; b < n_blocks; ++b) {
    rstarts[b] = row_starts[b] - 1;
    rends[b]   = row_ends[b] - 1;
  }

  if (n_threads <= 1) {
    std::vector<double> xc, yc, wc;
    std::vector<double> kw_buf(256);
    std::vector<Vertex> verts;

    for (R_xlen_t col = 0; col < n_cols; ++col) {
      const R_xlen_t col_off = col * n_rows;
      for (int b = 0; b < n_blocks; ++b) {
        Rcpp::checkUserInterrupt();
        const int task_idx = static_cast<int>(col * n_blocks + b + 1);
        const int lo = rstarts[b];
        const int hi = rends[b];
        const int n_loci = hi - lo + 1;
        double* out_blk = coef_out + col_off + lo;

        double t_ex0 = prof ? now_sec() : 0.0;
        bool ok_ex = extract_block_raw(
          pos_is_int, pos_ip, pos_dp, m_is_int, m_ip, m_dp, c_is_int, c_ip, c_dp,
          col_off, lo, n_loci, xc, yc, wc);
        if (prof) ps.t_extract += (now_sec() - t_ex0);

        if (!ok_ex) {
          fallback_tasks.push_back(task_idx);
          continue;
        }

        const int n_nz = static_cast<int>(xc.size());
        if (n_nz <= ns) {
          for (int i = 0; i < n_loci; ++i) out_blk[i] = NA_REAL;
          continue;
        }

        const double nn = ns / static_cast<double>(n_nz);
        const int k_nn = static_cast<int>(n_nz * nn + 1.0e-12);

        BlockData bd;
        bd.x = xc.data();
        bd.y = yc.data();
        bd.w = wc.data();
        bd.n = n_nz;
        bd.k_nn = k_nn;
        bd.fixh = fixh;
        bd.fl_lo = xc.front();
        bd.fl_hi = xc.back();
        bd.has_pc = true;
        bd.use_avx2 = use_avx2;

        double t_pc0 = prof ? now_sec() : 0.0;
        double sw = 0.0, sxw = 0.0;
        for (int i = 0; i < n_nz; ++i) { sw += wc[i]; sxw += xc[i] * wc[i]; }
        bd.pc_xbar = sxw / sw;
        int pc_st = run_nr_global(bd, bd.pc_xbar, bd.pc_coef);
        if (prof) ps.t_parcomp += (now_sec() - t_pc0);

        if (pc_st != LF_OK && pc_st != LF_PF) {
          fallback_tasks.push_back(task_idx);
          continue;
        }

        verts.clear();
        if (verts.capacity() < 65536) verts.reserve(65536);

        Vertex vl = fit_vertex(bd, bd.fl_lo, 0, n_nz - 1, kw_buf, ps);
        verts.push_back(vl);
        if (bd.fl_hi > bd.fl_lo) {
          Vertex vr = fit_vertex(bd, bd.fl_hi, vl.z, n_nz - 1, kw_buf, ps);
          grow_1d(bd, vl, vr, verts, kw_buf, 0, ps);
          verts.push_back(vr);
        }

        double t_in0 = prof ? now_sec() : 0.0;
        interp_range(verts, bd, pos_is_int, pos_ip, pos_dp, lo, 0, n_loci, out_blk);
        if (prof) ps.t_interp += (now_sec() - t_in0);
      }
    }
  } else {
    // Multi-threaded OpenMP path: 0.0 ULP bit-identical to serial via top-depth=5 subtree decomposition.
    const int total_blocks = static_cast<int>(n_cols) * n_blocks;
    struct BlockState {
      R_xlen_t col_off = 0;
      int lo = 0, n_loci = 0, task_idx = 0;
      bool fallback = false;
      bool done_short = false;
      std::vector<double> xc, yc, wc;
      BlockData bd;
      std::vector<Vertex> top_verts;
      std::vector<int> gap_depths;
      std::vector<int> gap_sub_idx;
      std::vector<Vertex> final_verts;
    };
    std::vector<BlockState> blocks(total_blocks);
    for (R_xlen_t col = 0; col < n_cols; ++col) {
      for (int b = 0; b < n_blocks; ++b) {
        const int idx = static_cast<int>(col) * n_blocks + b;
        blocks[idx].col_off = col * n_rows;
        blocks[idx].lo = rstarts[b];
        blocks[idx].n_loci = rends[b] - rstarts[b] + 1;
        blocks[idx].task_idx = idx + 1;
      }
    }

    constexpr int TOP_DEPTH = 5;
    double t_s1 = prof ? now_sec() : 0.0;
#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
      std::vector<double> kw_buf(256);
      ProfStats lps;
      lps.enabled = false;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (int idx = 0; idx < total_blocks; ++idx) {
        BlockState& blk = blocks[idx];
        double* out_blk = coef_out + blk.col_off + blk.lo;
        bool ok_ex = extract_block_raw(
          pos_is_int, pos_ip, pos_dp, m_is_int, m_ip, m_dp, c_is_int, c_ip, c_dp,
          blk.col_off, blk.lo, blk.n_loci, blk.xc, blk.yc, blk.wc);
        if (!ok_ex) {
          blk.fallback = true;
          continue;
        }
        const int n_nz = static_cast<int>(blk.xc.size());
        if (n_nz <= ns) {
          for (int i = 0; i < blk.n_loci; ++i) out_blk[i] = NA_REAL;
          blk.done_short = true;
          continue;
        }
        const double nn = ns / static_cast<double>(n_nz);
        const int k_nn = static_cast<int>(n_nz * nn + 1.0e-12);
        BlockData& bd = blk.bd;
        bd.x = blk.xc.data();
        bd.y = blk.yc.data();
        bd.w = blk.wc.data();
        bd.n = n_nz;
        bd.k_nn = k_nn;
        bd.fixh = fixh;
        bd.fl_lo = blk.xc.front();
        bd.fl_hi = blk.xc.back();
        bd.has_pc = true;
        bd.use_avx2 = use_avx2;

        double sw = 0.0, sxw = 0.0;
        for (int i = 0; i < n_nz; ++i) { sw += blk.wc[i]; sxw += blk.xc[i] * blk.wc[i]; }
        bd.pc_xbar = sxw / sw;
        int pc_st = run_nr_global(bd, bd.pc_xbar, bd.pc_coef);
        if (pc_st != LF_OK && pc_st != LF_PF) {
          blk.fallback = true;
          continue;
        }

        blk.top_verts.reserve(64);
        blk.gap_depths.reserve(64);
        Vertex vl = fit_vertex(bd, bd.fl_lo, 0, n_nz - 1, kw_buf, lps);
        blk.top_verts.push_back(vl);
        if (bd.fl_hi > bd.fl_lo) {
          Vertex vr = fit_vertex(bd, bd.fl_hi, vl.z, n_nz - 1, kw_buf, lps);
          grow_1d_top(bd, vl, vr, blk.top_verts, blk.gap_depths, kw_buf, 0, TOP_DEPTH, lps);
          blk.top_verts.push_back(vr);
        }
      }
    }
    if (prof) ps.t_extract += (now_sec() - t_s1);
    Rcpp::checkUserInterrupt();

    // Collect fine-grained subtree tasks across all blocks.
    struct SubTask {
      int blk_idx;
      int depth;
      Vertex vl;
      Vertex vr;
    };
    std::vector<SubTask> subtasks;
    subtasks.reserve(total_blocks * 32);
    for (int idx = 0; idx < total_blocks; ++idx) {
      BlockState& blk = blocks[idx];
      if (blk.fallback) {
        fallback_tasks.push_back(blk.task_idx);
        continue;
      }
      if (blk.done_short) continue;
      const int ngaps = static_cast<int>(blk.gap_depths.size());
      blk.gap_sub_idx.assign(ngaps, -1);
      for (int g = 0; g < ngaps; ++g) {
        if (blk.gap_depths[g] >= 0) {
          blk.gap_sub_idx[g] = static_cast<int>(subtasks.size());
          subtasks.push_back(SubTask{idx, blk.gap_depths[g], blk.top_verts[g], blk.top_verts[g + 1]});
        }
      }
    }

    const int n_sub = static_cast<int>(subtasks.size());
    std::vector<std::vector<Vertex>> sub_verts(n_sub);

    double t_s2 = prof ? now_sec() : 0.0;
#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
      std::vector<double> kw_buf(256);
      ProfStats lps;
      lps.enabled = false;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (int s = 0; s < n_sub; ++s) {
        const SubTask& st = subtasks[s];
        sub_verts[s].reserve(2048);
        grow_1d(blocks[st.blk_idx].bd, st.vl, st.vr, sub_verts[s], kw_buf, st.depth, lps);
      }
    }
    if (prof) ps.t_nr += (now_sec() - t_s2);
    Rcpp::checkUserInterrupt();

    // Assemble deterministic left-to-right vertex arrays and chunked interp jobs.
    struct InterpJob {
      int blk_idx;
      int start_i;
      int end_i;
    };
    std::vector<InterpJob> ijobs;
    constexpr int INTERP_CHUNK = 65536;
    for (int idx = 0; idx < total_blocks; ++idx) {
      BlockState& blk = blocks[idx];
      if (blk.fallback || blk.done_short) continue;
      const int ntop = static_cast<int>(blk.top_verts.size());
      size_t total_v = static_cast<size_t>(ntop);
      for (int sidx : blk.gap_sub_idx) {
        if (sidx >= 0) total_v += sub_verts[sidx].size();
      }
      blk.final_verts.reserve(total_v);
      for (int g = 0; g + 1 < ntop; ++g) {
        blk.final_verts.push_back(blk.top_verts[g]);
        const int sidx = blk.gap_sub_idx[g];
        if (sidx >= 0) {
          const auto& sv = sub_verts[sidx];
          blk.final_verts.insert(blk.final_verts.end(), sv.begin(), sv.end());
        }
      }
      if (ntop > 0) blk.final_verts.push_back(blk.top_verts[ntop - 1]);
      if (prof) ps.n_verts += static_cast<int64_t>(blk.final_verts.size());

      for (int start_i = 0; start_i < blk.n_loci; start_i += INTERP_CHUNK) {
        int end_i = start_i + INTERP_CHUNK;
        if (end_i > blk.n_loci) end_i = blk.n_loci;
        ijobs.push_back(InterpJob{idx, start_i, end_i});
      }
    }

    const int n_ijobs = static_cast<int>(ijobs.size());
    double t_s3 = prof ? now_sec() : 0.0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
    for (int j = 0; j < n_ijobs; ++j) {
      const InterpJob& jb = ijobs[j];
      const BlockState& blk = blocks[jb.blk_idx];
      double* out_blk = coef_out + blk.col_off + blk.lo;
      interp_range(blk.final_verts, blk.bd, pos_is_int, pos_ip, pos_dp,
                   blk.lo, jb.start_i, jb.end_i, out_blk);
    }
    if (prof) ps.t_interp += (now_sec() - t_s3);
  }

  if (prof) {
    REprintf(
      "[subprofile] bsseq_cpp: alloc=%.4fs extract=%.4fs parcomp=%.4fs nbhd=%.4fs nr=%.4fs interp=%.4fs verts=%lld fb=%lld nr_iters=%lld eval_pts=%lld\n",
      ps.t_alloc, ps.t_extract, ps.t_parcomp, ps.t_nbhd, ps.t_nr, ps.t_interp,
      static_cast<long long>(ps.n_verts),
      static_cast<long long>(ps.n_fb_verts),
      static_cast<long long>(ps.n_nr_iters),
      static_cast<long long>(ps.n_eval_pts)
    );
  }

  return Rcpp::List::create(
    Rcpp::Named("coef") = coef_mat,
    Rcpp::Named("fallback") = Rcpp::wrap(fallback_tasks)
  );
}

static SEXP az_bs_validate_tickmarks(const Rcpp::List& args) {
  Rcpp::IntegerVector seq_vals = args["seq_vals"];
  Rcpp::IntegerVector seq_lens = args["seq_lens"];
  Rcpp::IntegerVector str_vals = args["str_vals"];
  Rcpp::IntegerVector str_lens = args["str_lens"];
  Rcpp::IntegerVector starts   = args["starts"];
  Rcpp::IntegerVector widths   = args["widths"];
  const double max_gap         = Rcpp::as<double>(args["max_gap"]);

  const int n = starts.size();
  const int* st = INTEGER(starts);
  const int* wd = INTEGER(widths);
  const int* sv = INTEGER(seq_vals);
  const int* sl = INTEGER(seq_lens);
  const int* tv = INTEGER(str_vals);
  const int* tl = INTEGER(str_lens);
  const int n_seq_runs = seq_vals.size();
  const int n_str_runs = str_vals.size();

  if (n == 0) {
    return Rcpp::List::create(
      Rcpp::Named("width_ok") = true,
      Rcpp::Named("sorted_ok") = true,
      Rcpp::Named("tickmarks") = Rcpp::IntegerVector(0)
    );
  }

  std::vector<int> ticks;
  ticks.reserve(64);

  int s_run = 0, s_rem = (n_seq_runs > 0) ? sl[0] : 0;
  int t_run = 0, t_rem = (n_str_runs > 0) ? tl[0] : 0;
  int prev_seq = 0, prev_str = 0, prev_st = 0;

  for (int i = 0; i < n; ++i) {
    if (wd[i] != 1) {
      return Rcpp::List::create(
        Rcpp::Named("width_ok") = false,
        Rcpp::Named("sorted_ok") = true,
        Rcpp::Named("tickmarks") = Rcpp::IntegerVector(0)
      );
    }
    while (s_rem == 0) {
      ++s_run;
      if (s_run >= n_seq_runs) Rcpp::stop("seqnames Rle length mismatch");
      s_rem = sl[s_run];
    }
    while (t_rem == 0) {
      ++t_run;
      if (t_run >= n_str_runs) Rcpp::stop("strand Rle length mismatch");
      t_rem = tl[t_run];
    }
    int cur_seq = sv[s_run];
    int cur_str = tv[t_run];
    int cur_st  = st[i];
    if (cur_seq == NA_INTEGER || cur_str == NA_INTEGER || cur_st == NA_INTEGER) {
      return Rcpp::List::create(
        Rcpp::Named("width_ok") = true,
        Rcpp::Named("sorted_ok") = false,
        Rcpp::Named("tickmarks") = Rcpp::IntegerVector(0)
      );
    }
    if (i > 0) {
      if (cur_seq < prev_seq ||
          (cur_seq == prev_seq && (cur_str < prev_str ||
                                   (cur_str == prev_str && cur_st < prev_st)))) {
        return Rcpp::List::create(
          Rcpp::Named("width_ok") = true,
          Rcpp::Named("sorted_ok") = false,
          Rcpp::Named("tickmarks") = Rcpp::IntegerVector(0)
        );
      }
      if (cur_seq != prev_seq || cur_str != prev_str ||
          (static_cast<double>(cur_st) - static_cast<double>(prev_st) - 1.0) >= max_gap) {
        ticks.push_back(i);
      }
    }
    prev_seq = cur_seq;
    prev_str = cur_str;
    prev_st  = cur_st;
    --s_rem;
    --t_rem;
  }
  ticks.push_back(n);

  return Rcpp::List::create(
    Rcpp::Named("width_ok") = true,
    Rcpp::Named("sorted_ok") = true,
    Rcpp::Named("tickmarks") = Rcpp::wrap(ticks)
  );
}

}  // namespace

// [[Rcpp::export]]
SEXP az_bsseq_exec(int op, Rcpp::List args) {
  switch (op) {
    case 1: return az_bs_smooth_all(args);
    case 2: return az_bs_validate_tickmarks(args);
    default: Rcpp::stop("az_bsseq_exec: unknown op %d", op);
  }
  return R_NilValue;
}
