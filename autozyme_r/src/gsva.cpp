// Dense-matrix kernels for the GSVA::gsva patch (kcdf = "Gaussian").
//
// gsva_kernel_cdf_quantile_cpp approximates GSVA's per-gene Gaussian kernel ECDF
// from uniformly spaced quantile knots with a tabulated normal CDF.
// gsva_score_dense_cpp computes the random-walk statistic from sorted gene-set
// events, which skips the walk's flat stretches between them.
#include <Rcpp.h>
#include <R_ext/Utils.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace {

static inline int gsva_safe_threads(int req) {
  if (req <= 1) return 1;
  const unsigned hw = std::thread::hardware_concurrency();
  const int max_procs = (hw > 0u) ? static_cast<int>(hw) : req;
  return (req > max_procs) ? max_procs : req;
}

// Per-call std::thread static range dispatcher: creates fresh POSIX threads and
// joins them before returning, completely avoiding GNU OpenMP's global thread
// pool and post-fork deadlocks (even when the library is first loaded inside a
// forked child whose parent already ran OpenMP code).
template <typename Fn>
void parallel_for_range(int total, int n_threads, Fn &&fn) {
  if (total <= 0) return;
  const int workers = std::min(total, std::max(1, n_threads));
  if (workers <= 1) {
    fn(0, total);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(workers - 1));
  std::exception_ptr first_exc = nullptr;
  std::mutex exc_mtx;
  auto run_chunk = [&](int begin, int end) {
    try {
      fn(begin, end);
    } catch (...) {
      std::lock_guard<std::mutex> lk(exc_mtx);
      if (!first_exc) first_exc = std::current_exception();
    }
  };
  const int base = total / workers;
  const int rem = total % workers;
  const int c0_end = base + (0 < rem ? 1 : 0);
  int start = c0_end;
  for (int w = 1; w < workers; ++w) {
    const int len = base + (w < rem ? 1 : 0);
    const int end = start + len;
    threads.emplace_back(run_chunk, start, end);
    start = end;
  }
  run_chunk(0, c0_end);
  for (auto &th : threads) {
    if (th.joinable()) th.join();
  }
  if (first_exc) std::rethrow_exception(first_exc);
}

const double SIGMA_FACTOR = 4.0;
const int CDF_RESOLUTION = 4096;
const double CDF_MAX = 10.0;
const double CDF_SCALE = static_cast<double>(CDF_RESOLUTION) / CDF_MAX;

double sd_no_na(const double *x, int n) {
  if (n < 2) return NA_REAL;

  long double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += x[i];
  long double tmp = sum / n;
  if (R_FINITE(static_cast<double>(tmp))) {
    sum = 0.0;
    for (int i = 0; i < n; ++i) sum += x[i] - tmp;
    tmp = tmp + sum / n;
  }

  const double mean = static_cast<double>(tmp);
  sum = 0.0;
  for (int i = 0; i < n; ++i) {
    const long double d = static_cast<long double>(x[i]) - mean;
    sum += d * d;
  }
  return std::sqrt(static_cast<double>(sum / static_cast<long double>(n - 1)));
}

inline double tabulated_cdf(double v, const double *table) {
  if (v < -CDF_MAX) return 0.0;
  if (v > CDF_MAX) return 1.0;
  int idx = static_cast<int>(std::fabs(v) * CDF_SCALE);
  if (idx > CDF_RESOLUTION) idx = CDF_RESOLUTION;
  const double cdf = table[idx];
  return v < 0.0 ? 1.0 - cdf : cdf;
}

struct ScoreEvent {
  int pos;
  double weight;
};

}  // namespace

// [[Rcpp::export]]
Rcpp::NumericMatrix gsva_kernel_cdf_quantile_cpp(Rcpp::NumericMatrix expr, int max_knots) {
  const int n_genes = expr.nrow();
  const int n_samples = expr.ncol();

  // Mode max_knots <= -1: zero-allocation OpenMP-parallel pre-check for the fused fast path.
  // -max_knots gives requested thread count (from BiocParallel::bpworkers(BPPARAM)).
  // Verifies finiteness, identifies non-constant rows, and checks the <=25% min-tie gate.
  // Returns:
  //   0x0 matrix -> fallback to upstream (non-finite, <2 kept rows, or >25% min ties)
  //   1x1 matrix containing 0.0 -> all rows kept
  //   1x(n_keep) matrix containing 1-based kept row indices -> subset kept
  if (max_knots <= -1) {
    if (n_genes < 2 || n_samples < 1) return Rcpp::NumericMatrix(0, 0);
    const int n_threads = gsva_safe_threads(-max_knots);
    const double *x = REAL(expr);
    std::vector<double> row_min(n_genes);
    std::vector<double> row_max(n_genes);
    std::vector<int> min_cnt(n_genes);
    std::atomic<bool> has_nonfinite(false);
    constexpr int BLOCK_G = 256;
    const int n_blocks = (n_genes + BLOCK_G - 1) / BLOCK_G;

    parallel_for_range(n_blocks, (n_blocks >= 2) ? n_threads : 1, [&](int blk_begin, int blk_end) {
    for (int blk = blk_begin; blk < blk_end; ++blk) {
      if (has_nonfinite.load(std::memory_order_relaxed)) continue;
      const int g0 = blk * BLOCK_G;
      const int g_end = std::min(g0 + BLOCK_G, n_genes);

      for (int g = g0; g < g_end; ++g) {
        const double v = x[g];
        if (!std::isfinite(v)) {
          has_nonfinite.store(true, std::memory_order_relaxed);
          break;
        }
        row_min[g] = v;
        row_max[g] = v;
        min_cnt[g] = 1;
      }
      if (has_nonfinite.load(std::memory_order_relaxed)) continue;

      for (int s = 1; s < n_samples; ++s) {
        const double *col = x + static_cast<R_xlen_t>(s) * n_genes;
        for (int g = g0; g < g_end; ++g) {
          const double v = col[g];
          if (!std::isfinite(v)) {
            has_nonfinite.store(true, std::memory_order_relaxed);
            break;
          }
          if (v < row_min[g]) {
            row_min[g] = v;
            min_cnt[g] = 1;
          } else if (v == row_min[g]) {
            min_cnt[g]++;
          }
          if (v > row_max[g]) {
            row_max[g] = v;
          }
        }
        if (has_nonfinite.load(std::memory_order_relaxed)) break;
      }
    }
    });

    if (has_nonfinite.load(std::memory_order_relaxed)) {
      return Rcpp::NumericMatrix(0, 0);
    }

    int n_keep = 0;
    long long total_min_ties = 0;
    for (int g = 0; g < n_genes; ++g) {
      if (row_min[g] != row_max[g]) {
        n_keep++;
        total_min_ties += min_cnt[g];
      }
    }
    if (n_keep < 2) return Rcpp::NumericMatrix(0, 0);
    const double tie_frac =
        static_cast<double>(total_min_ties) /
        (static_cast<double>(n_keep) * static_cast<double>(n_samples));
    if (tie_frac > 0.25) return Rcpp::NumericMatrix(0, 0);

    if (n_keep == n_genes) {
      Rcpp::NumericMatrix all_ok(1, 1);
      all_ok[0] = 0.0;
      return all_ok;
    }
    Rcpp::NumericMatrix keep_out(Rcpp::no_init(1, n_keep));
    double *kp = REAL(keep_out);
    int pos = 0;
    for (int g = 0; g < n_genes; ++g) {
      if (row_min[g] != row_max[g]) {
        kp[pos++] = static_cast<double>(g + 1);
      }
    }
    return keep_out;
  }

  Rcpp::NumericMatrix out(Rcpp::no_init(n_genes, n_samples));
  if (n_genes == 0 || n_samples == 0) return out;

  const double *x = REAL(expr);
  double *z = REAL(out);
  const double inv_n = 1.0 / static_cast<double>(n_samples);

  // Linear binning at S = 4 grid steps per bandwidth h = sd / 4.
  // Convolution half-width R = 6 * S = 24 covers +/- 6 bandwidths (Phi(-6) < 1e-9).
  constexpr int S = 4;
  constexpr int R = 6 * S;
  constexpr int K_LEN = 2 * R + 1;
  constexpr double MAX_SPAN_BW = 256.0;
  constexpr int TILE_G = 64;

  double K_rev[K_LEN];
  for (int t = 0; t < K_LEN; ++t) {
    K_rev[t] = R::pnorm(static_cast<double>(R - t) / static_cast<double>(S), 0.0, 1.0, 1, 0);
  }

  // Fallback table only initialized lazily if a pathological gene exceeds MAX_SPAN_BW.
  std::vector<double> table;
  std::vector<double> sorted, knots;
  std::vector<int> weights, prefix_k;

  std::vector<double> tile_in(static_cast<size_t>(TILE_G) * n_samples);
  std::vector<double> tile_out(static_cast<size_t>(TILE_G) * n_samples);
  std::vector<double> h_pad(1024 + 2 * R + 16);
  std::vector<double> pref(1024 + 16);
  std::vector<double> F(1024 + 16);
  std::vector<int> idx_buf(n_samples);
  std::vector<double> frac_buf(n_samples);

  for (int g0 = 0; g0 < n_genes; g0 += TILE_G) {
    if ((g0 & 1023) == 0) Rcpp::checkUserInterrupt();
    const int bg = std::min(TILE_G, n_genes - g0);

    // Cache-tiled gather from column-major expr into row-major tile_in.
    for (int s = 0; s < n_samples; ++s) {
      const double *src = x + static_cast<R_xlen_t>(s) * n_genes + g0;
      for (int b = 0; b < bg; ++b) {
        tile_in[static_cast<size_t>(b) * n_samples + s] = src[b];
      }
    }

    for (int b = 0; b < bg; ++b) {
      const double *row = tile_in.data() + static_cast<size_t>(b) * n_samples;
      double *out_row = tile_out.data() + static_cast<size_t>(b) * n_samples;

      double xmin = row[0], xmax = row[0], sum = 0.0;
      for (int s = 0; s < n_samples; ++s) {
        const double v = row[s];
        sum += v;
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
      }
      if (xmax <= xmin) {
        for (int s = 0; s < n_samples; ++s) out_row[s] = 0.5;
        continue;
      }

      const double mean = sum * inv_n;
      double ss = 0.0;
      for (int s = 0; s < n_samples; ++s) {
        const double d = row[s] - mean;
        ss += d * d;
      }
      double bw = (n_samples > 1)
          ? std::sqrt(ss / static_cast<double>(n_samples - 1)) / SIGMA_FACTOR
          : 0.001;
      if (!R_FINITE(bw) || bw == 0.0) bw = 0.001;
      const double inv_bw = 1.0 / bw;
      const double span_bw = (xmax - xmin) * inv_bw;

      if (span_bw <= MAX_SPAN_BW) {
        const double inv_delta = static_cast<double>(S) * inv_bw;
        const int G = static_cast<int>(std::floor(span_bw * static_cast<double>(S))) + 2;
        if (static_cast<int>(h_pad.size()) < G + 2 * R) {
          h_pad.resize(G + 2 * R);
          pref.resize(G + 1);
          F.resize(G);
        }
        std::fill(h_pad.begin(), h_pad.begin() + G + 2 * R, 0.0);
        double *hist = h_pad.data() + R;

        for (int s = 0; s < n_samples; ++s) {
          const double u = (row[s] - xmin) * inv_delta;
          int idx = static_cast<int>(u);
          double frac = u - static_cast<double>(idx);
          if (idx < 0) {
            idx = 0;
            frac = 0.0;
          } else if (idx >= G - 1) {
            idx = G - 2;
            frac = 1.0;
          }
          idx_buf[s] = idx;
          frac_buf[s] = frac;
          hist[idx] += 1.0 - frac;
          hist[idx + 1] += frac;
        }

        double psum = 0.0;
        for (int k = 0; k < G; ++k) {
          pref[k] = psum;
          psum += hist[k];
        }

        for (int j = 0; j < G; ++j) {
          double acc = (j > R) ? pref[j - R] : 0.0;
          const double *hp = h_pad.data() + j;
          for (int t = 0; t < K_LEN; ++t) {
            acc += hp[t] * K_rev[t];
          }
          F[j] = acc * inv_n;
        }

        for (int s = 0; s < n_samples; ++s) {
          const int idx = idx_buf[s];
          out_row[s] = F[idx] + frac_buf[s] * (F[idx + 1] - F[idx]);
        }
      } else {
        // Extreme-outlier fallback: quantile-knot Gaussian CDF on [0, 1].
        if (table.empty()) {
          table.resize(CDF_RESOLUTION + 1);
          for (int i = 0; i <= CDF_RESOLUTION; ++i) {
            table[i] = R::pnorm(
                CDF_MAX * static_cast<double>(i) / static_cast<double>(CDF_RESOLUTION),
                0.0, 1.0, 1, 0);
          }
        }
        const int m = std::min(std::max(max_knots, 32), n_samples);
        sorted.assign(row, row + n_samples);
        R_qsort(sorted.data(), 1, n_samples);
        knots.resize(m);
        weights.resize(m);
        prefix_k.resize(m + 1);
        prefix_k[0] = 0;
        for (int k = 0; k < m; ++k) {
          const int start = static_cast<int>((static_cast<long long>(k) * n_samples) / m);
          int end = static_cast<int>((static_cast<long long>(k + 1) * n_samples) / m) - 1;
          if (end < start) end = start;
          knots[k] = sorted[start + (end - start) / 2];
          weights[k] = end - start + 1;
          prefix_k[k + 1] = prefix_k[k] + weights[k];
        }
        for (int s = 0; s < n_samples; ++s) {
          const double y = row[s];
          const int lo = std::lower_bound(knots.begin(), knots.end(), y - CDF_MAX / inv_bw) - knots.begin();
          const int hi = std::upper_bound(knots.begin() + lo, knots.end(), y + CDF_MAX / inv_bw) - knots.begin();
          double left_tail = static_cast<double>(prefix_k[lo]);
          for (int k = lo; k < hi; ++k) {
            left_tail += static_cast<double>(weights[k]) *
                         tabulated_cdf((y - knots[k]) * inv_bw, table.data());
          }
          out_row[s] = left_tail * inv_n;
        }
      }
    }

    // Cache-tiled scatter back to column-major out.
    for (int s = 0; s < n_samples; ++s) {
      double *dst = z + static_cast<R_xlen_t>(s) * n_genes + g0;
      for (int b = 0; b < bg; ++b) {
        dst[b] = tile_out[static_cast<size_t>(b) * n_samples + s];
      }
    }
  }
  return out;
}

namespace {

struct HugeAlignedDeleter {
  void operator()(void *p) const noexcept { std::free(p); }
};

std::unique_ptr<uint16_t[], HugeAlignedDeleter> alloc_fquant_buffer(size_t n_elems) {
  const size_t bytes = n_elems * sizeof(uint16_t);
  void *raw = nullptr;
#ifdef __linux__
  constexpr size_t HP_ALIGN = 2u * 1024u * 1024u;
  if (bytes >= HP_ALIGN) {
    const size_t alloc_bytes = (bytes + HP_ALIGN - 1u) & ~(HP_ALIGN - 1u);
    if (posix_memalign(&raw, HP_ALIGN, alloc_bytes) == 0 && raw != nullptr) {
#ifdef MADV_HUGEPAGE
      (void)madvise(raw, alloc_bytes, MADV_HUGEPAGE);
#endif
      return std::unique_ptr<uint16_t[], HugeAlignedDeleter>(static_cast<uint16_t *>(raw));
    }
  }
#endif
  raw = std::malloc(bytes > 0 ? bytes : sizeof(uint16_t));
  if (raw == nullptr) throw std::bad_alloc();
  return std::unique_ptr<uint16_t[], HugeAlignedDeleter>(static_cast<uint16_t *>(raw));
}

constexpr int QUANT_BINS = 16384;  // 14-bit quantization: uint16_t[16384] = 32 KB, L1-resident
constexpr float QUANT_MAX_F = static_cast<float>(QUANT_BINS - 1);
constexpr double QUANT_MAX_D = static_cast<double>(QUANT_BINS - 1);
constexpr uint16_t QUANT_MID = static_cast<uint16_t>(QUANT_BINS / 2);

// Resolve crowded quantization intervals before scoring. When one or more
// outlying or shallow libraries collapse many genes into a narrow CDF band,
// 14-bit quantization can erase their relative order even while cohort-wide
// error quantiles stay small. Recompute only the affected interval(s) in exact
// upstream double precision, sample order, and log-odds ranking.
void refine_range(const double *x, int stride, const int *keep, const double *bw,
                  const double *table, int n, int col, int p, const uint16_t *q,
                  int lo_bin, int hi_bin, int pos0,
                  const std::vector<int> &active,
                  std::vector<int> &positions) {
  std::vector<int> genes;
  for (int g = 0; g < p; ++g) {
    const int qb = static_cast<int>(q[g]);
    if (qb >= lo_bin && qb <= hi_bin) genes.push_back(g);
  }
  if (genes.size() <= 1) return;
  std::vector<double> scores(genes.size(), 0.0);
  const double *y = x + static_cast<size_t>(col) * stride;
  for (int s = 0; s < n; ++s) {
    const double *row = x + static_cast<size_t>(s) * stride;
    for (size_t i = 0; i < genes.size(); ++i) {
      const int g = genes[i], orig = keep ? keep[g] - 1 : g;
      const double v = (y[orig] - row[orig]) / bw[g];
      const double cdf = std::fabs(v) > 10.0 ? 1.0 :
          table[static_cast<int>(std::fabs(v) / 10.0 * 10000.0)];
      scores[i] += v < 0.0 ? 1.0 - cdf : cdf;
    }
  }
  std::vector<int> order(genes.size());
  for (size_t i = 0; i < genes.size(); ++i) {
    const double f = std::min(1.0 - 1e-15, std::max(1e-15, scores[i] / n));
    scores[i] = -std::log((1.0 - f) / f);
    order[i] = static_cast<int>(i);
  }
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
  });
  int pos = pos0;
  for (int i : order) {
    auto it = std::lower_bound(active.begin(), active.end(), genes[i]);
    if (it != active.end() && *it == genes[i]) positions[it - active.begin()] = pos;
    ++pos;
  }
}

template <typename CountT>
void score_columns_u16_impl(const uint16_t *F_quant,
                            const double *x, int stride, const int *keep,
                            const double *bw, const double *table,
                            int p,
                            int n_samples,
                            int m,
                            const std::vector<int> &active_genes,
                            const std::vector<std::vector<int>> &sets_act,
                            int max_set_size,
                            bool max_diff,
                            bool abs_ranking,
                            double tau,
                            int n_threads,
                            double *es_ptr) {
  const int n_active = static_cast<int>(active_genes.size());
  const double half_p = 0.5 * static_cast<double>(p);
  n_threads = gsva_safe_threads(n_threads);

  parallel_for_range(n_samples, (n_samples >= 4) ? n_threads : 1, [&](int col_begin, int col_end) {
    std::vector<CountT> cnt(QUANT_BINS);
    std::vector<int> dec_pos_act(n_active);
    std::vector<ScoreEvent> events(max_set_size);
    std::vector<ScoreEvent> tmp_events(max_set_size);
    std::vector<std::pair<int, int>> intervals;
    std::vector<int> interval_pos0;
    int rcount[256];

    for (int col = col_begin; col < col_end; ++col) {
      const uint16_t *__restrict__ qcol = F_quant + static_cast<size_t>(col) * p;
      CountT *__restrict__ cp = cnt.data();

      std::memset(cp, 0, QUANT_BINS * sizeof(CountT));
      for (int g = 0; g < p; ++g) {
        cp[qcol[g]]++;
      }

      // Detect both crowded edge tails (single outlier) and any crowded bin
      // anywhere in [0, QUANT_BINS - 1] (multi-outlier / shallow-library clusters).
      const int tail_limit = std::min(QUANT_BINS / 2 - 1,
                                      static_cast<int>(QUANT_MAX_D / n_samples) + 2);
      const int crowded_tail = std::max(2, p / 50);
      const int crowded_bin = std::max(2, p / 80);
      constexpr int PAD_BINS = 32;
      constexpr int EDGE_SNAP = 512;

      int lower = 0, upper = 0;
      for (int i = 0; i <= tail_limit; ++i) {
        lower += cp[i];
        upper += cp[QUANT_BINS - 1 - i];
      }

      intervals.clear();
      if (lower > crowded_tail) intervals.push_back({0, tail_limit});
      if (upper > crowded_tail) intervals.push_back({QUANT_BINS - 1 - tail_limit, QUANT_BINS - 1});

      for (int b = 0; b < QUANT_BINS; ++b) {
        if (static_cast<int>(cp[b]) >= crowded_bin) {
          int lo = std::max(0, b - PAD_BINS);
          int hi = std::min(QUANT_BINS - 1, b + PAD_BINS);
          if (lo <= EDGE_SNAP) lo = 0;
          if (hi >= QUANT_BINS - 1 - EDGE_SNAP) hi = QUANT_BINS - 1;
          intervals.push_back({lo, hi});
        }
      }

      if (intervals.size() > 1) {
        std::sort(intervals.begin(), intervals.end());
        size_t w = 0;
        for (size_t r = 1; r < intervals.size(); ++r) {
          if (intervals[r].first <= intervals[w].second + 1) {
            intervals[w].second = std::max(intervals[w].second, intervals[r].second);
          } else {
            intervals[++w] = intervals[r];
          }
        }
        intervals.resize(w + 1);
      }

      CountT acc = 0;
      for (int v = 0; v < QUANT_BINS; ++v) {
        const CountT c = cp[v];
        cp[v] = acc;
        acc = static_cast<CountT>(acc + c);
      }

      interval_pos0.clear();
      if (!intervals.empty()) {
        for (const auto &iv : intervals) {
          const int hi_end = (iv.second + 1 < QUANT_BINS)
              ? static_cast<int>(cp[iv.second + 1])
              : p;
          interval_pos0.push_back(p - hi_end);
        }
      }

      // Iterate active genes in descending original gene index order (ties.method="last").
      for (int a = n_active - 1; a >= 0; --a) {
        const int g = active_genes[a];
        const int r0 = static_cast<int>(cp[qcol[g]]++);
        dec_pos_act[a] = p - 1 - r0;
      }

      for (size_t idx = 0; idx < intervals.size(); ++idx) {
        refine_range(x, stride, keep, bw, table, n_samples, col, p, qcol,
                     intervals[idx].first, intervals[idx].second,
                     interval_pos0[idx], active_genes, dec_pos_act);
      }
      for (int j = 0; j < m; ++j) {
        const std::vector<int> &set = sets_act[j];
        const int k = static_cast<int>(set.size());
        double total_in = 0.0;
        for (int s = 0; s < k; ++s) {
          const int pos = dec_pos_act[set[s]];
          const double sym_val = std::fabs(static_cast<double>(pos) - half_p);
          const double w = (tau == 1.0) ? sym_val : std::pow(sym_val, tau);
          events[s].pos = pos;
          events[s].weight = w;
          total_in += w;
        }

        // Sort gene-set event positions: insertion sort for small sets, 8-bit LSD radix sort otherwise.
        ScoreEvent *ev = events.data();
        if (k < 32) {
          for (int i = 1; i < k; ++i) {
            const ScoreEvent key = ev[i];
            int r = i - 1;
            while (r >= 0 && ev[r].pos > key.pos) {
              ev[r + 1] = ev[r];
              --r;
            }
            ev[r + 1] = key;
          }
        } else {
          ScoreEvent *src = events.data();
          ScoreEvent *dst = tmp_events.data();
          for (int shift = 0; shift < 31 && ((p - 1) >> shift) > 0; shift += 8) {
            std::memset(rcount, 0, sizeof(rcount));
            for (int i = 0; i < k; ++i) {
              rcount[(src[i].pos >> shift) & 0xFF]++;
            }
            if (rcount[(src[0].pos >> shift) & 0xFF] == k) continue;
            int rsum = 0;
            for (int d = 0; d < 256; ++d) {
              const int c = rcount[d];
              rcount[d] = rsum;
              rsum += c;
            }
            for (int i = 0; i < k; ++i) {
              dst[rcount[(src[i].pos >> shift) & 0xFF]++] = src[i];
            }
            std::swap(src, dst);
          }
          ev = src;
        }

        double score = NA_REAL;
        const int total_out = p - k;
        if (total_in > 0.0 && total_out > 0) {
          const double inv_in = 1.0 / total_in;
          const double inv_out = 1.0 / static_cast<double>(total_out);
          double cum_in = 0.0;
          double walk_pos = 0.0;
          double walk_neg = 0.0;
          for (int s = 0; s < k; ++s) {
            const int pos = ev[s].pos;
            const double neg_pen = static_cast<double>(pos - s) * inv_out;
            const double before = cum_in * inv_in - neg_pen;
            if (before > walk_pos) walk_pos = before;
            if (before < walk_neg) walk_neg = before;

            cum_in += ev[s].weight;
            const double after = cum_in * inv_in - neg_pen;
            if (after > walk_pos) walk_pos = after;
            if (after < walk_neg) walk_neg = after;
          }
          if (max_diff) {
            score = abs_ranking ? (walk_pos - walk_neg) : (walk_pos + walk_neg);
          } else {
            score = (walk_pos > std::fabs(walk_neg)) ? walk_pos : walk_neg;
          }
        }
        es_ptr[j + static_cast<R_xlen_t>(col) * m] = score;
      }
    }
  });
}

Rcpp::NumericMatrix gsva_fused_dense_impl(Rcpp::List payload,
                                          bool max_diff, bool abs_ranking, double tau) {
  const char *sub_env = std::getenv("ZYME_SUBPROFILE");
  const bool do_sub = (sub_env != nullptr && sub_env[0] != '\0' && sub_env[0] != '0');
  using Clock = std::chrono::steady_clock;
  const auto t0 = do_sub ? Clock::now() : Clock::time_point{};

  Rcpp::NumericMatrix expr = payload["expr"];
  Rcpp::IntegerVector keep_idx = payload["keep_idx"];
  Rcpp::List sets_list = payload["sets"];
  int n_threads = 1;
  if (payload.containsElementNamed("n_threads")) {
    n_threads = gsva_safe_threads(Rcpp::as<int>(payload["n_threads"]));
  }
  bool check_input = false;
  if (payload.containsElementNamed("check_input")) {
    check_input = Rcpp::as<bool>(payload["check_input"]);
  }

  const int orig_n_genes = expr.nrow();
  const int n_samples = expr.ncol();
  const bool all_kept = (keep_idx.size() == 0);
  const int p = all_kept ? orig_n_genes : static_cast<int>(keep_idx.size());
  const int m = sets_list.size();

  if (p < 2 || n_samples == 0 || m == 0) {
    return check_input ? Rcpp::NumericMatrix(0, 0) : Rcpp::NumericMatrix(m, n_samples);
  }

  // Build active-gene index sorted in ascending original gene index order.
  std::vector<uint8_t> is_active(p, 0);
  std::vector<std::vector<int>> raw_sets(m);
  int max_set_size = 0;
  for (int j = 0; j < m; ++j) {
    Rcpp::IntegerVector sv = Rcpp::as<Rcpp::IntegerVector>(sets_list[j]);
    const int k = static_cast<int>(sv.size());
    if (k > max_set_size) max_set_size = k;
    raw_sets[j].resize(k);
    for (int s = 0; s < k; ++s) {
      const int idx = sv[s];
      if (idx < 1 || idx > p) Rcpp::stop("gene set index out of range");
      const int g = idx - 1;
      raw_sets[j][s] = g;
      is_active[g] = 1;
    }
  }

  std::vector<int> gene_to_active(p, -1);
  std::vector<int> active_genes;
  active_genes.reserve(std::min(p, std::max(64, m * 200)));
  for (int g = 0; g < p; ++g) {
    if (is_active[g]) {
      gene_to_active[g] = static_cast<int>(active_genes.size());
      active_genes.push_back(g);
    }
  }
  std::vector<std::vector<int>> sets_act(m);
  for (int j = 0; j < m; ++j) {
    const int k = static_cast<int>(raw_sets[j].size());
    sets_act[j].resize(k);
    for (int s = 0; s < k; ++s) {
      sets_act[j][s] = gene_to_active[raw_sets[j][s]];
    }
  }

  const double *x = REAL(expr);
  const double inv_n = 1.0 / static_cast<double>(n_samples);
  const float inv_n_f = static_cast<float>(inv_n);

  // Stage 1: Fused OpenMP-parallel gather+stats (double shifted variance vectorized across
  // TILE_G=128 genes into float tile_d) + linear-binned Gaussian CDF convolution (S=2, R=8) -> uint16_t.
  constexpr int S = 2;
  constexpr int R = 4 * S;  // +/- 4 bandwidths (Phi(-4) = 3.17e-5)
  constexpr int K_LEN = 2 * R + 1;
  constexpr double MAX_SPAN_BW = 256.0;
  constexpr int TILE_G = 128;

  float K_rev[K_LEN];
  for (int t = 0; t < K_LEN; ++t) {
    K_rev[t] = static_cast<float>(
        R::pnorm(static_cast<double>(R - t) / static_cast<double>(S), 0.0, 1.0, 1, 0));
  }

  std::vector<double> table(CDF_RESOLUTION + 1);
  for (int i = 0; i <= CDF_RESOLUTION; ++i) {
    table[i] = R::pnorm(
        CDF_MAX * static_cast<double>(i) / static_cast<double>(CDF_RESOLUTION),
        0.0, 1.0, 1, 0);
  }

  std::vector<double> bandwidth(p), tail_table(10001);
  for (int i = 0; i <= 10000; ++i)
    tail_table[i] = R::pnorm(10.0 * i / 10000, 0.0, 1.0, 1, 0);
  auto F_quant_buf = alloc_fquant_buffer(static_cast<size_t>(p) * static_cast<size_t>(n_samples));
  uint16_t *F_quant = F_quant_buf.get();
  const int *keep_ptr = all_kept ? nullptr : INTEGER(keep_idx);
  const int n_tiles = (p + TILE_G - 1) / TILE_G;

  std::atomic<bool> abort_fallback(false);
  std::atomic<long long> total_min_ties(0);
  std::atomic<int> total_kept(0);
  const long long early_tie_limit =
      static_cast<long long>(0.25 * static_cast<double>(p) * static_cast<double>(n_samples)) + 1LL;
  std::vector<uint8_t> row_kept_flag;
  if (check_input) row_kept_flag.assign(p, 0);

  parallel_for_range(n_tiles, (n_tiles >= 2) ? n_threads : 1, [&](int tile_begin, int tile_end) {
    std::vector<float> tile_d(static_cast<size_t>(TILE_G) * n_samples);
    std::vector<uint16_t> tile_q(static_cast<size_t>(TILE_G) * n_samples);
    std::vector<float> h_pad(1024 + 2 * R + 16);
    std::vector<float> F(1024 + 16);
    std::vector<uint16_t> idx_buf(n_samples);
    std::vector<float> frac_buf(n_samples);
    std::vector<double> sorted, knots;
    std::vector<int> weights, prefix_k;
    int orig_rows[TILE_G];
    double x0_arr[TILE_G];
    double dmin_arr[TILE_G];
    double dmax_arr[TILE_G];
    double sum_d_arr[TILE_G];
    double sum_d2_arr[TILE_G];

    for (int tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
      if (check_input && abort_fallback.load(std::memory_order_relaxed)) continue;
      const int g0 = tile_idx * TILE_G;
      const int bg = std::min(TILE_G, p - g0);

      bool tile_ok = true;
      if (all_kept) {
        const double *src0 = x + g0;
        for (int b = 0; b < bg; ++b) {
          const double v0 = src0[b];
          if (check_input && !std::isfinite(v0)) tile_ok = false;
          x0_arr[b] = v0;
          dmin_arr[b] = 0.0;
          dmax_arr[b] = 0.0;
          sum_d_arr[b] = 0.0;
          sum_d2_arr[b] = 0.0;
          tile_d[static_cast<size_t>(b) * n_samples] = 0.0f;
        }
        if (!tile_ok) {
          abort_fallback.store(true, std::memory_order_relaxed);
          continue;
        }
        // Fuse gather + min/max + shifted variance across contiguous b = 0..bg-1 (SIMD-vectorizable).
        for (int s = 1; s < n_samples; ++s) {
          const double *__restrict__ src = x + static_cast<R_xlen_t>(s) * orig_n_genes + g0;
          for (int b = 0; b < bg; ++b) {
            const double d = src[b] - x0_arr[b];
            tile_d[static_cast<size_t>(b) * n_samples + s] = static_cast<float>(d);
            if (d < dmin_arr[b]) dmin_arr[b] = d;
            if (d > dmax_arr[b]) dmax_arr[b] = d;
            sum_d_arr[b] += d;
            sum_d2_arr[b] += d * d;
          }
        }
      } else {
        for (int b = 0; b < bg; ++b) {
          orig_rows[b] = keep_ptr[g0 + b] - 1;
          const double v0 = x[orig_rows[b]];
          if (check_input && !std::isfinite(v0)) tile_ok = false;
          x0_arr[b] = v0;
          dmin_arr[b] = 0.0;
          dmax_arr[b] = 0.0;
          sum_d_arr[b] = 0.0;
          sum_d2_arr[b] = 0.0;
          tile_d[static_cast<size_t>(b) * n_samples] = 0.0f;
        }
        if (!tile_ok) {
          abort_fallback.store(true, std::memory_order_relaxed);
          continue;
        }
        for (int s = 1; s < n_samples; ++s) {
          const double *__restrict__ src = x + static_cast<R_xlen_t>(s) * orig_n_genes;
          for (int b = 0; b < bg; ++b) {
            const double d = src[orig_rows[b]] - x0_arr[b];
            tile_d[static_cast<size_t>(b) * n_samples + s] = static_cast<float>(d);
            if (d < dmin_arr[b]) dmin_arr[b] = d;
            if (d > dmax_arr[b]) dmax_arr[b] = d;
            sum_d_arr[b] += d;
            sum_d2_arr[b] += d * d;
          }
        }
      }

      long long tile_ties = 0;
      int tile_kept = 0;

      for (int b = 0; b < bg; ++b) {
        if (check_input && !std::isfinite(sum_d2_arr[b])) {
          tile_ok = false;
          break;
        }
        const float *__restrict__ row_f = tile_d.data() + static_cast<size_t>(b) * n_samples;
        uint16_t *__restrict__ out_q = tile_q.data() + static_cast<size_t>(b) * n_samples;

        const double dmin = dmin_arr[b];
        const double dmax = dmax_arr[b];
        if (dmax <= dmin) {
          for (int s = 0; s < n_samples; ++s) out_q[s] = QUANT_MID;
          continue;
        }

        const double sum_d = sum_d_arr[b];
        const double sum_d2 = sum_d2_arr[b];
        double ss = sum_d2 - (sum_d * sum_d) * inv_n;
        if (ss < 1e-12 * sum_d2) {
          const double mean_d = sum_d * inv_n;
          ss = 0.0;
          for (int s = 0; s < n_samples; ++s) {
            const double dd = static_cast<double>(row_f[s]) - mean_d;
            ss += dd * dd;
          }
        }
        double bw = (n_samples > 1)
            ? std::sqrt(ss / static_cast<double>(n_samples - 1)) / SIGMA_FACTOR
            : 0.001;
        if (!std::isfinite(bw) || bw == 0.0) bw = 0.001;
        bandwidth[g0 + b] = bw;
        const double inv_bw = 1.0 / bw;
        const double span_bw = (dmax - dmin) * inv_bw;

        if (span_bw <= MAX_SPAN_BW) {
          const float dmin_f = static_cast<float>(dmin);
          const float inv_delta_f = static_cast<float>(static_cast<double>(S) * inv_bw);
          const int G = static_cast<int>(std::floor(span_bw * static_cast<double>(S))) + 3;
          const int G_lim = G - 2;
          const int pad_len = G + 2 + 2 * R;
          if (static_cast<int>(h_pad.size()) < pad_len) {
            h_pad.resize(pad_len);
            F.resize(G + 2);
          }
          std::memset(h_pad.data(), 0, static_cast<size_t>(pad_len) * sizeof(float));
          float *__restrict__ h0 = h_pad.data() + R;
          float *__restrict__ hist = h0 + 1;  // hist[-1..G] == h0[0..G+1]
          uint16_t *__restrict__ ibuf = idx_buf.data();
          float *__restrict__ fbuf = frac_buf.data();

          // Unconditional cubic Lagrange binning on every row eliminates coherent
          // rounding bias for both narrow low-count clusters and coarsely rounded
          // (e.g. 1-decimal) expression matrices.
          int min_cnt = 0;
          for (int s = 0; s < n_samples; ++s) {
            const float dv = row_f[s];
            min_cnt += (dv == dmin_f);
            const float u_pos = (dv - dmin_f) * inv_delta_f;
            int idx = static_cast<int>(u_pos);
            if (idx > G_lim) idx = G_lim;
            float t = u_pos - static_cast<float>(idx);
            if (t > 1.0f) t = 1.0f;
            ibuf[s] = static_cast<uint16_t>(idx);
            fbuf[s] = t;
            const float u = 1.0f - t;
            const float tu = t * u;
            float *h = hist + idx;
            h[-1] -= tu * (1.0f + u) * (1.0f / 6.0f);
            h[0]  += (1.0f + t) * u * (1.0f + u) * 0.5f;
            h[1]  += (1.0f + t) * t * (1.0f + u) * 0.5f;
            h[2]  -= tu * (1.0f + t) * (1.0f / 6.0f);
          }
          if (check_input) {
            row_kept_flag[g0 + b] = 1;
            tile_kept++;
            tile_ties += min_cnt;
          }

          const float *__restrict__ hp_base = h_pad.data();
          const float *__restrict__ kr = K_rev;
          float *__restrict__ F_ptr = F.data();
          float prefix = 0.0f;
          const int M = G + 2;
          for (int m = 0; m < M; ++m) {
            if (m > R) prefix += h0[m - R - 1];
            float acc = prefix;
            const float *__restrict__ hp = hp_base + m;
            for (int t = 0; t < K_LEN; ++t) {
              acc += hp[t] * kr[t];
            }
            F_ptr[m] = acc * inv_n_f;
          }

          for (int s = 0; s < n_samples; ++s) {
            const float *v = F_ptr + ibuf[s];
            const float t = fbuf[s];
            const float u = 1.0f - t;
            const float val = ((1.0f + t) * (1.0f + u) * (u * v[1] + t * v[2])) * 0.5f -
                t * u * ((1.0f + u) * v[0] + (1.0f + t) * v[3]) * (1.0f / 6.0f);
            const float clamped = val < 0.0f ? 0.0f : (val > 1.0f ? 1.0f : val);
            out_q[s] = static_cast<uint16_t>(clamped * QUANT_MAX_F + 0.5f);
          }
        } else {
          const float dmin_f = static_cast<float>(dmin);
          if (check_input) {
            int min_cnt = 0;
            for (int s = 0; s < n_samples; ++s) min_cnt += (row_f[s] == dmin_f);
            row_kept_flag[g0 + b] = 1;
            tile_kept++;
            tile_ties += min_cnt;
          }
          const int mk = std::min(64, n_samples);
          sorted.resize(n_samples);
          for (int s = 0; s < n_samples; ++s) sorted[s] = static_cast<double>(row_f[s]);
          std::sort(sorted.begin(), sorted.end());
          knots.resize(mk);
          weights.resize(mk);
          prefix_k.resize(mk + 1);
          prefix_k[0] = 0;
          for (int k = 0; k < mk; ++k) {
            const int start = static_cast<int>((static_cast<long long>(k) * n_samples) / mk);
            int end = static_cast<int>((static_cast<long long>(k + 1) * n_samples) / mk) - 1;
            if (end < start) end = start;
            knots[k] = sorted[start + (end - start) / 2];
            weights[k] = end - start + 1;
            prefix_k[k + 1] = prefix_k[k] + weights[k];
          }
          for (int s = 0; s < n_samples; ++s) {
            const double y = static_cast<double>(row_f[s]);
            const int lo = std::lower_bound(knots.begin(), knots.end(), y - CDF_MAX / inv_bw) - knots.begin();
            const int hi = std::upper_bound(knots.begin() + lo, knots.end(), y + CDF_MAX / inv_bw) - knots.begin();
            double left_tail = static_cast<double>(prefix_k[lo]);
            for (int k = lo; k < hi; ++k) {
              left_tail += static_cast<double>(weights[k]) *
                           tabulated_cdf((y - knots[k]) * inv_bw, table.data());
            }
            double fv = left_tail * inv_n;
            if (fv < 0.0) fv = 0.0;
            else if (fv > 1.0) fv = 1.0;
            out_q[s] = static_cast<uint16_t>(fv * QUANT_MAX_D + 0.5);
          }
        }
      }

      if (!tile_ok) {
        abort_fallback.store(true, std::memory_order_relaxed);
        continue;
      }
      if (check_input) {
        total_kept.fetch_add(tile_kept, std::memory_order_relaxed);
        if (total_min_ties.fetch_add(tile_ties, std::memory_order_relaxed) + tile_ties >= early_tie_limit) {
          abort_fallback.store(true, std::memory_order_relaxed);
          continue;
        }
      }

      for (int s = 0; s < n_samples; ++s) {
        uint16_t *dst = F_quant + static_cast<size_t>(s) * p + g0;
        for (int b = 0; b < bg; ++b) {
          dst[b] = tile_q[static_cast<size_t>(b) * n_samples + s];
        }
      }
    }
  });

  if (check_input) {
    if (abort_fallback.load(std::memory_order_relaxed)) {
      return Rcpp::NumericMatrix(0, 0);
    }
    const int n_keep = total_kept.load(std::memory_order_relaxed);
    if (n_keep < 2) {
      return Rcpp::NumericMatrix(0, 0);
    }
    const double tie_frac =
        static_cast<double>(total_min_ties.load(std::memory_order_relaxed)) /
        (static_cast<double>(n_keep) * static_cast<double>(n_samples));
    if (tie_frac > 0.25) {
      return Rcpp::NumericMatrix(0, 0);
    }
    if (n_keep < p) {
      Rcpp::NumericMatrix keep_out(Rcpp::no_init(1, n_keep));
      double *kp = REAL(keep_out);
      int pos = 0;
      for (int g = 0; g < p; ++g) {
        if (row_kept_flag[g]) kp[pos++] = static_cast<double>(g + 1);
      }
      keep_out.attr("gsva_needs_filter") = true;
      return keep_out;
    }
  }

  Rcpp::NumericMatrix es(Rcpp::no_init(m, n_samples));
  double *es_ptr = REAL(es);

  const auto t1 = do_sub ? Clock::now() : Clock::time_point{};

  // Stage 2: OpenMP-parallel branchless 16-bit counting sort + 8-bit LSD radix event-scan KS scorer.
  if (p <= 65534) {
    score_columns_u16_impl<uint16_t>(F_quant, x, orig_n_genes, keep_ptr, bandwidth.data(),
                                     tail_table.data(), p, n_samples, m, active_genes, sets_act,
                                     max_set_size, max_diff, abs_ranking, tau, n_threads, es_ptr);
  } else {
    score_columns_u16_impl<uint32_t>(F_quant, x, orig_n_genes, keep_ptr, bandwidth.data(),
                                     tail_table.data(), p, n_samples, m, active_genes, sets_act,
                                     max_set_size, max_diff, abs_ranking, tau, n_threads, es_ptr);
  }

  if (do_sub) {
    const auto t2 = Clock::now();
    const double s1 = std::chrono::duration<double>(t1 - t0).count();
    const double s2 = std::chrono::duration<double>(t2 - t1).count();
    REprintf("[subprofile] gsva_stage1_ecdf: %.4fs | gsva_stage2_rank_score: %.4fs\n", s1, s2);
  }
  return es;
}

}  // namespace

// [[Rcpp::export]]
Rcpp::NumericMatrix gsva_score_dense_cpp(Rcpp::IntegerMatrix ranks, Rcpp::List gene_sets,
                                         bool max_diff, bool abs_ranking, double tau) {
  if (ranks.size() == 0 && gene_sets.inherits("gsva_fused_payload")) {
    return gsva_fused_dense_impl(gene_sets, max_diff, abs_ranking, tau);
  }

  const int p = ranks.nrow();
  const int n = ranks.ncol();
  const int m = gene_sets.size();
  Rcpp::NumericMatrix es(Rcpp::no_init(m, n));

  std::vector<Rcpp::IntegerVector> sets(m);
  R_xlen_t max_size = 0;
  for (int j = 0; j < m; ++j) {
    sets[j] = Rcpp::as<Rcpp::IntegerVector>(gene_sets[j]);
    max_size = std::max(max_size, sets[j].size());
    for (R_xlen_t s = 0; s < sets[j].size(); ++s) {
      if (sets[j][s] < 1 || sets[j][s] > p) Rcpp::stop("gene set index out of range");
    }
  }

  std::vector<int> dec(p);
  std::vector<double> sym(p);
  std::vector<ScoreEvent> events(max_size);

  for (int col = 0; col < n; ++col) {
    if ((col & 63) == 0) Rcpp::checkUserInterrupt();
    for (int g = 0; g < p; ++g) {
      const int rank = ranks(g, col);
      if (rank == NA_INTEGER) Rcpp::stop("NA ranks are not supported");
      dec[g] = p - rank + 1;
      sym[g] = std::fabs(static_cast<double>(p) / 2.0 - static_cast<double>(rank));
    }

    for (int j = 0; j < m; ++j) {
      const Rcpp::IntegerVector &set = sets[j];
      const int k = set.size();

      double total_in = 0.0;
      for (int s = 0; s < k; ++s) {
        const int gene = set[s] - 1;
        const double w = tau == 1.0 ? sym[gene] : std::pow(sym[gene], tau);
        events[s].pos = dec[gene] - 1;
        events[s].weight = w;
        total_in += w;
      }
      std::sort(events.begin(), events.begin() + k,
                [](const ScoreEvent &a, const ScoreEvent &b) { return a.pos < b.pos; });

      double score = NA_REAL;
      const int total_out = p - k;
      if (total_in > 0.0 && total_out > 0) {
        double cum_in = 0.0;
        double walk_pos = 0.0;
        double walk_neg = 0.0;
        for (int s = 0; s < k; ++s) {
          const int pos = events[s].pos;
          const double before = cum_in / total_in -
            static_cast<double>(pos - s) / static_cast<double>(total_out);
          if (before > walk_pos) walk_pos = before;
          if (before < walk_neg) walk_neg = before;

          cum_in += events[s].weight;
          const double after = cum_in / total_in -
            static_cast<double>(pos - s) / static_cast<double>(total_out);
          if (after > walk_pos) walk_pos = after;
          if (after < walk_neg) walk_neg = after;
        }
        if (max_diff) {
          score = abs_ranking ? walk_pos - walk_neg : walk_pos + walk_neg;
        } else {
          score = walk_pos > std::fabs(walk_neg) ? walk_pos : walk_neg;
        }
      }
      es(j, col) = score;
    }
  }
  return es;
}
