// seurat_normalize.cpp — Parallel LogNormalize for the @x/@p slots of a dgCMatrix.
// Ported from seurat-zyme (turbo_normalize.cpp). Used by the Seurat patch in
// inst/patches/seurat.R to replace Seurat::NormalizeData.Seurat.
#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace Rcpp;

inline double seurat_fast_log(double x) {
    static const double LN2 = 0.6931471805599453;
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    int exp_raw = (int)((bits >> 52) & 0x7FF) - 1023;
    bits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m;
    std::memcpy(&m, &bits, sizeof(m));
    if (m > 1.4142135623730951) { m *= 0.5; exp_raw++; }
    double f = (m - 1.0) / (m + 1.0);
    double f2 = f * f;
    double poly = 1.0 + f2 * (1.0/3.0 + f2 * (1.0/5.0 + f2 * (1.0/7.0 + f2 * (1.0/9.0 + f2 * (1.0/11.0)))));
    return (double)exp_raw * LN2 + 2.0 * f * poly;
}

inline double seurat_fast_log1p(double x) {
    if (x < 1e-4) return x * (1.0 - x * 0.5);
    return seurat_fast_log(1.0 + x);
}

// Returns the normalized values in a new vector; `x` is only read. Writing the
// output inside the parallel loop avoids a serial copy of @x beforehand.
// Columns whose sum is not positive are copied unchanged.
// [[Rcpp::export]]
NumericVector seurat_log_normalize_x(NumericVector x, IntegerVector p,
                                     double scale_factor, int grain_size = 100) {
  const R_xlen_t n = x.size();
  const int ncol = p.size() - 1;
  NumericVector out(no_init(n));
  const double* in = REAL(x);
  const int* pptr = INTEGER(p);
  double* res = REAL(out);

  #ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, grain_size)
  #endif
  for (int j = 0; j < ncol; j++) {
    const int s = pptr[j];
    const int e = pptr[j + 1];
    double col_sum = 0.0;
    for (int idx = s; idx < e; idx++) {
      col_sum += in[idx];
    }
    if (col_sum > 0.0) {
      const double factor = scale_factor / col_sum;
      for (int idx = s; idx < e; idx++) {
        res[idx] = seurat_fast_log1p(in[idx] * factor);
      }
    } else {
      std::copy(in + s, in + e, res + s);
    }
  }
  // @x may be longer than p[ncol]; keep the unused tail defined.
  std::copy(in + pptr[ncol], in + n, res + pptr[ncol]);
  return out;
}
