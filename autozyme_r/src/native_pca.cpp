// native_pca.cpp - Python-free native RunPCA + RunCCA cross-product, on a
// runtime-dlopen'd fast BLAS/LAPACK. Removes the reticulate -> numpy/scipy
// dependency from the Seurat patch's RunPCA / RunCCA fast paths.
//
// FORK-SAFETY / LINKING: like wgcna.cpp and native_blas.cpp, we NEVER link a
// fast BLAS at build time. Link-time `-framework Accelerate` (or -lopenblas)
// poisons every BLAS symbol in autozyme.so to route through that backend,
// breaking fork-safety (Accelerate's BLAS thread pool segfaults in mclapply
// children). Instead we resolve cblas_dgemm / cblas_dsyrk / dsyevr_ lazily on
// first use, RTLD_LOCAL, cached - scoping the fast backend to these kernels only.
//
// BACKEND: macOS -> Apple Accelerate (always present). Linux/Windows -> OpenBLAS
// (libopenblas.so/.dll), incl. env override AUTOZYME_NATIVE_BLAS /
// AUTOZYME_OPENBLAS_DLL. If none resolves (LP64 cblas_dgemm + cblas_dsyrk +
// dsyevr_), native_pca_available() is FALSE and patch.R falls back to scipy.
// Master off-switch: AUTOZYME_NATIVE_PCA=0.
//
// PCA: Gram G = X X^T (dsyrk) -> top-npcs eig (dsyevr, partial) -> embeddings
//      X^T V (dgemm). Bit-identical to the scipy Gram+eigh path up to sign.
// CCA: top-k SVD of A = X1^T X2 through the two feature x feature Grams, without
//      forming the cell x cell matrix A (native_cca_svd). When A is the smaller
//      matrix, A is formed (dgemm) and irlba in R does the SVD.

// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using namespace Rcpp;

namespace {

enum { CblasColMajor = 102, CblasNoTrans = 111, CblasTrans = 112,
       CblasUpper = 121, CblasLower = 122 };

using dgemm_fn = void (*)(int, int, int, int, int, int, double,
                          const double*, int, const double*, int,
                          double, double*, int);
using dgemv_fn = void (*)(int, int, int, int, double,
                          const double*, int, const double*, int,
                          double, double*, int);
using dsyrk_fn = void (*)(int, int, int, int, int, double,
                          const double*, int, double, double*, int);
// LAPACK dsyevr_ (Fortran, column-major). LP64 ints.
using dsyevr_fn = void (*)(const char*, const char*, const char*, const int*,
  double*, const int*, const double*, const double*, const int*, const int*,
  const double*, int*, double*, double*, const int*, int*, double*,
  const int*, int*, const int*, int*);

struct Backend {
  void* handle = nullptr;
  dgemm_fn  gemm  = nullptr;
  dgemv_fn  gemv  = nullptr;   // optional: matvec fast path for native_matmul
  dsyrk_fn  syrk  = nullptr;
  dsyevr_fn syevr = nullptr;
  bool ok() const { return gemm && syrk && syevr; }
};
static Backend g_be;
static bool g_tried = false;

static std::string env_var(const char* n) {
  const char* v = std::getenv(n); return v ? std::string(v) : std::string();
}
#ifdef _WIN32
static void* open_lib(const std::string& p) { return (void*)LoadLibraryA(p.c_str()); }
static void* sym(void* h, const char* n) { return (void*)GetProcAddress((HMODULE)h, n); }
#else
static void* open_lib(const std::string& p) { return dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL); }
static void* sym(void* h, const char* n) { return dlsym(h, n); }
#endif

static std::vector<std::string> candidates() {
  std::vector<std::string> c;
#ifdef __APPLE__
  c.push_back("/System/Library/Frameworks/Accelerate.framework/Accelerate");
#endif
  for (const char* e : {"AUTOZYME_NATIVE_BLAS", "AUTOZYME_OPENBLAS_DLL", "OPENBLAS_DLL"}) {
    std::string v = env_var(e); if (!v.empty()) c.push_back(v);
  }
#ifdef _WIN32
  c.push_back("libopenblas.dll"); c.push_back("openblas.dll");
#elif defined(__APPLE__)
  c.push_back("libopenblas.dylib");
#else
  c.push_back("libopenblas.so"); c.push_back("libopenblas.so.0");
#endif
  return c;
}

static Backend* resolve() {
  if (g_tried) return g_be.ok() ? &g_be : nullptr;
  g_tried = true;
  for (const auto& p : candidates()) {
    void* h = open_lib(p);
    if (!h) continue;
    Backend b;
    b.handle = h;
    b.gemm  = (dgemm_fn)  sym(h, "cblas_dgemm");
    b.gemv  = (dgemv_fn)  sym(h, "cblas_dgemv");   // optional; ok() doesn't require it
    b.syrk  = (dsyrk_fn)  sym(h, "cblas_dsyrk");
    b.syevr = (dsyevr_fn) sym(h, "dsyevr_");
    if (b.ok()) { g_be = b; return &g_be; }
  }
  return nullptr;
}

} // namespace

// [[Rcpp::export]]
bool native_pca_available() {
  if (env_var("AUTOZYME_NATIVE_PCA") == "0") return false;   // live master off-switch
  return resolve() != nullptr;
}

// Full native RunPCA. X: p features x n cells, already centered (scale.data).
// Returns embeddings (n x npcs), loadings (p x npcs), sdev. Matches the patch.
// [[Rcpp::export]]
List native_pca_run(const arma::mat& X, int npcs, bool weight_by_var = true) {
  Backend* be = resolve();
  if (!be) stop("native_pca_run: no fast BLAS/LAPACK backend");
  int p = X.n_rows, n = X.n_cols;
  npcs = std::min(npcs, std::min(p, n - 1));

  // Gram G = X X^T (lower triangle), p x p.
  arma::mat G(p, p, arma::fill::zeros);
  be->syrk(CblasColMajor, CblasLower, CblasNoTrans, p, n, 1.0,
           X.memptr(), p, 0.0, G.memptr(), p);

  // Top-npcs eigenpairs of lower-tri G via dsyevr (RANGE='I'), descending.
  int il = p - npcs + 1, iu = p, m = 0, info = 0, ldz = p;
  double vl = 0, vu = 0, abstol = -1.0;
  std::vector<double> w(p), z((size_t)p * npcs);
  std::vector<int> isuppz(2 * npcs);
  double wq; int iwq, lwork = -1, liwork = -1;
  be->syevr("V","I","L", &p, G.memptr(), &p, &vl,&vu,&il,&iu,&abstol,&m,
            w.data(), z.data(), &ldz, isuppz.data(), &wq,&lwork,&iwq,&liwork,&info);
  lwork = (int)wq; liwork = iwq;
  std::vector<double> work(lwork); std::vector<int> iwork(liwork);
  be->syevr("V","I","L", &p, G.memptr(), &p, &vl,&vu,&il,&iu,&abstol,&m,
            w.data(), z.data(), &ldz, isuppz.data(), work.data(),&lwork,iwork.data(),&liwork,&info);
  if (info != 0) stop("native_pca_run: dsyevr failed (info=%d)", info);
  arma::vec ev(npcs); arma::mat V(p, npcs);                 // descending
  for (int j = 0; j < npcs; ++j) {
    ev(j) = w[npcs - 1 - j];
    std::copy(z.begin()+(size_t)(npcs-1-j)*p, z.begin()+(size_t)(npcs-j)*p, V.colptr(j));
  }

  // Cell embeddings = X^T V (n x npcs) via dgemm.
  arma::mat emb(n, npcs);
  be->gemm(CblasColMajor, CblasTrans, CblasNoTrans, n, npcs, p, 1.0,
           X.memptr(), p, V.memptr(), p, 0.0, emb.memptr(), n);

  arma::vec d = arma::sqrt(arma::clamp(ev, 0.0, arma::datum::inf));
  arma::vec sdev = d / std::sqrt((double)std::max(1, n - 1));
  if (!weight_by_var) for (int j = 0; j < npcs; ++j) if (d(j) > 0) emb.col(j) /= d(j);
  return List::create(_["embeddings"]=emb, _["loadings"]=V, _["sdev"]=sdev, _["eigvals"]=ev);
}

// Top-k SVD of A = X1^T X2 (cells1 x cells2) without forming A.
//
// Right singular vectors with a nonzero singular value lie in the row space of
// X2, so write v = X2^T y. With G1 = X1 X1^T and G2 = X2 X2^T (features x
// features), A^T A v = X2^T (G1 G2 y), and |v|^2 = y^T G2 y. G1 G2 is
// self-adjoint in that inner product, so Lanczos on G1 G2 (full
// reorthogonalization) gives the exact leading triplets of A:
//   d = sqrt(theta), V = X2^T Y, U = A V / d = X1^T (G2 Y) / d.
// The start vector uses R's RNG. Errors out if it has not converged, and the
// caller falls back to the dense path.
// [[Rcpp::export]]
List native_cca_svd(const arma::mat& X1, const arma::mat& X2, int k,
                    double tol = 1e-10, int maxit = 600) {
  Backend* be = resolve();
  if (!be || !be->gemv) stop("native_cca_svd: no fast BLAS backend");
  const int f = X1.n_rows, n1 = X1.n_cols, n2 = X2.n_cols;
  if ((int)X2.n_rows != f) stop("native_cca_svd: feature counts differ");
  const int rank = std::min(f, std::min(n1, n2));
  if (k < 1 || k > rank) stop("native_cca_svd: k out of range");
  maxit = std::min(std::max(maxit, k), rank + 5);           // the start vector can add a dimension

  arma::mat G1(f, f, arma::fill::zeros), G2(f, f, arma::fill::zeros);
  be->syrk(CblasColMajor, CblasLower, CblasNoTrans, f, n1, 1.0, X1.memptr(), f, 0.0, G1.memptr(), f);
  be->syrk(CblasColMajor, CblasLower, CblasNoTrans, f, n2, 1.0, X2.memptr(), f, 0.0, G2.memptr(), f);
  G1 = arma::symmatl(G1); G2 = arma::symmatl(G2);
  auto mv = [&](int trans, int m, int n, double alpha, const double* A, const double* x,
                double beta, double* y) {
    be->gemv(CblasColMajor, trans, m, n, alpha, A, f, x, 1, beta, y, 1);
  };

  arma::mat Y(f, maxit), Z(f, maxit);                       // basis and G2 * basis
  arma::vec w = as<arma::vec>(Rcpp::rnorm(f)), z(f), c(maxit), alpha(maxit), beta(maxit);
  arma::vec theta; arma::mat S;
  mv(CblasNoTrans, f, f, 1.0, G2.memptr(), w.memptr(), 0.0, z.memptr());
  double b = std::sqrt(std::max(0.0, arma::dot(w, z)));
  if (!(b > 0)) stop("native_cca_svd: zero matrix");
  int m = 0; bool done = false; double scale = 0;
  while (m < maxit && !done) {
    Y.col(m) = w / b; Z.col(m) = z / b; ++m;
    mv(CblasNoTrans, f, f, 1.0, G1.memptr(), Z.colptr(m - 1), 0.0, w.memptr());
    alpha(m - 1) = 0;
    for (int pass = 0; pass < 2; ++pass) {
      mv(CblasTrans, f, m, 1.0, Z.memptr(), w.memptr(), 0.0, c.memptr());
      mv(CblasNoTrans, f, m, -1.0, Y.memptr(), c.memptr(), 1.0, w.memptr());
      alpha(m - 1) += c(m - 1);
    }
    mv(CblasNoTrans, f, f, 1.0, G2.memptr(), w.memptr(), 0.0, z.memptr());
    b = std::sqrt(std::max(0.0, arma::dot(w, z)));
    beta(m - 1) = b;
    scale = std::max(scale, std::max(alpha(m - 1), b));
    const bool exhausted = b <= 1e-11 * scale;
    if (exhausted || m == maxit || (m >= k + 10 && m % 10 == 0)) {
      Rcpp::checkUserInterrupt();
      arma::mat T = arma::diagmat(alpha.head(m));
      for (int i = 0; i + 1 < m; ++i) T(i, i + 1) = T(i + 1, i) = beta(i);
      if (!arma::eig_sym(theta, S, T)) stop("native_cca_svd: eigen step failed");
      done = m >= k;                                        // theta is ascending
      for (int j = 0; done && j < k; ++j)
        done = b * std::abs(S(m - 1, m - 1 - j)) <= tol * theta(m - 1);
      if (exhausted && !done) stop("native_cca_svd: rank below k");
    }
  }
  if (!done) stop("native_cca_svd: not converged in %d steps", m);

  arma::mat Sk(m, k); arma::vec d(k);
  for (int j = 0; j < k; ++j) {
    const double t = theta(m - 1 - j);
    if (!(t > 1e-14 * theta(m - 1))) stop("native_cca_svd: rank below k");
    d(j) = std::sqrt(t); Sk.col(j) = S.col(m - 1 - j);
  }
  arma::mat YS(f, k), ZS(f, k), U(n1, k), V(n2, k);
  be->gemm(CblasColMajor, CblasNoTrans, CblasNoTrans, f, k, m, 1.0, Y.memptr(), f, Sk.memptr(), m, 0.0, YS.memptr(), f);
  be->gemm(CblasColMajor, CblasNoTrans, CblasNoTrans, f, k, m, 1.0, Z.memptr(), f, Sk.memptr(), m, 0.0, ZS.memptr(), f);
  be->gemm(CblasColMajor, CblasTrans, CblasNoTrans, n2, k, f, 1.0, X2.memptr(), f, YS.memptr(), f, 0.0, V.memptr(), n2);
  be->gemm(CblasColMajor, CblasTrans, CblasNoTrans, n1, k, f, 1.0, X1.memptr(), f, ZS.memptr(), f, 0.0, U.memptr(), n1);
  U.each_row() /= d.t();
  return List::create(_["u"] = U, _["v"] = V, _["d"] = d, _["steps"] = m);
}

// CCA cross-product A = X1^T X2 (cells1 x cells2) via dgemm. Used when A is
// smaller than the feature x feature Grams. The truncated
// top-k SVD is computed by irlba in R (native_RunCCA in patch.R).
// [[Rcpp::export]]
arma::mat native_cca_formA(const arma::mat& X1, const arma::mat& X2) {
  Backend* be = resolve();
  if (!be) stop("native_cca_formA: no fast BLAS backend");
  int n1 = X1.n_cols, n2 = X2.n_cols, f = X1.n_rows;
  arma::mat A(n1, n2);
  be->gemm(CblasColMajor, CblasTrans, CblasNoTrans, n1, n2, f, 1.0,
           X1.memptr(), f, X2.memptr(), f, 0.0, A.memptr(), n1);
  return A;
}

// General C = A %*% B on the fast BLAS. Passed as the `mult` argument of
// irlba inside fast_RunCCA_default so every matvec / matmat in the Krylov
// loop avoids R's reference Rblas.dll and binds to the same fast BLAS that
// formed A. Without this, even after forming A on a fast BLAS the irlba
// inner `%*%` routed through Rblas and on Windows that left CCA SVD ~2.5x
// slower than scipy.svds(propack); with this it lands 1.2-1.4x faster than
// scipy on real-size pairs.
//
// Fast path: irlba's mult is called overwhelmingly with one degenerate
// dimension (single column or single row). cblas_dgemm with n=1 dispatches
// to the generic GEMM kernel and is measurably slower than cblas_dgemv on
// OpenBLAS; we route those calls to dgemv when the symbol resolved.
// [[Rcpp::export]]
arma::mat native_matmul(const arma::mat& A, const arma::mat& B) {
  Backend* be = resolve();
  if (!be) stop("native_matmul: no fast BLAS backend");
  int m = A.n_rows, k = A.n_cols, n = B.n_cols;
  arma::mat C(m, n);
  if (n == 1 && be->gemv) {                                // C = A * b
    be->gemv(CblasColMajor, CblasNoTrans, m, k, 1.0,
             A.memptr(), m, B.memptr(), 1, 0.0, C.memptr(), 1);
    return C;
  }
  if (m == 1 && be->gemv) {                                // c^T = a * B = (B^T a^T)^T
    be->gemv(CblasColMajor, CblasTrans, k, n, 1.0,
             B.memptr(), k, A.memptr(), 1, 0.0, C.memptr(), 1);
    return C;
  }
  be->gemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0,
           A.memptr(), m, B.memptr(), k, 0.0, C.memptr(), m);
  return C;
}
