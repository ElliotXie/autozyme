// [[Rcpp::depends(Rcpp)]]
//
// Fast replacement for miloR::calcNhoodDistance (inst/patches/milor/patch.R).
// Same per-nhood Euclidean accumulation order as upstream (summed
// left-to-right over PCA columns). Bit-identical on arm64 macOS; on x86_64
// upstream's R sum() accumulates in long double, so values differ by
// <= ~1e-14 there. Concordance pearson=1.0, max_abs_diff=0 (8 decimals) on
// dev tiers small/medium/large and OOD tiers ood_large/ood_xlarge (see
// test_milor/memory/discoveries.md).
//
// Wins lifted from converged optimization (rounds 1-14 in test_milor):
//   * Pure-C++ per-nhood pairwise Euclidean — replaces `sapply` + `stats::dist`
//     + `as.matrix(dist)` + `methods::new("dgCMatrix")` (~50% spent in S4
//     initialize, ~22% in dense intermediate).
//   * Batch all nhoods in one Rcpp call. The R-side `for (X in seq_len(nh_n))`
//     plus per-iter SEXP roundtrip was the main floor before round 4.
//   * Cache dgCMatrix `@i`, `@p`, `@Dim` slots per unique n (nhood size).
//     ~70 unique sizes on dev small vs 1356 nhoods → 20x fewer SEXP allocs.
//     Safe because dgCMatrix consumers treat slots read-only; R's
//     copy-on-modify semantics catch any pathological writer.
//   * Per-nhood Dimnames as upstream: the nhood's cell names (rownames of
//     the reduced dimension) as both rownames and colnames, one shared
//     character vector per nhood. The main thread attaches them while the
//     worker threads compute distances, so they add no serial time at
//     threads > 1. graphSpatialFDR (k-distance) needs them for its named
//     branch.
//   * std::thread parallel pdist (work-stealing on an atomic counter over
//     nhoods). Heterogeneous nhood sizes → free load balancing. Apple Clang
//     ships no libomp by default so std::thread is the portable choice;
//     no `-fopenmp` needed at build time.
//
// Threading: n_threads is taken as an explicit argument from R. The R-side
// wrapper calls autozyme::auto_threads(), which honors ZYME_THREADS /
// AUTOZYME_THREADS / OMP_NUM_THREADS, getOption("autozyme.threads"), else a
// conservative hardware default, so attest's --threads drives the pool.
//
// Outcome B disclosure: miloR 2.9.1's `calcNhoodDistance` is strictly
// serial (sapply, no BPPARAM hook). The parallel layer added here is a
// strict superset of upstream behavior — multi-thread speedup includes
// both the algorithmic wins and the new parallel layer. Single-thread
// (n_threads=1) is algorithm-only.

#include <Rcpp.h>
#include <cmath>
#include <thread>
#include <atomic>
#include <vector>
#include <unordered_map>
using namespace Rcpp;

// Thread-safe distance kernel: fills raw double buffer with n x n pairwise
// Euclidean (col-major). Reads rd_px at indices row_idx[]; writes x_px[n*n].
// All R objects allocated by caller (main thread); we touch only doubles/ints.
static void pdist_into(const double* rd_px, int N, int d,
                       const int* row_idx, int n,
                       double* x_px,
                       std::vector<double>& y_buf) {
  y_buf.resize((size_t)n * (size_t)d);
  for (int t = 0; t < n; t++) {
    int idx = row_idx[t];
    double* y_row = y_buf.data() + (size_t)t * d;
    for (int k = 0; k < d; k++) y_row[k] = rd_px[(R_xlen_t)k * N + idx];
  }
  const double* yb = y_buf.data();
  for (int jc = 0; jc < n - 1; jc++) {
    const double* y_jc = yb + (size_t)jc * d;
    for (int ir = jc + 1; ir < n; ir++) {
      const double* y_ir = yb + (size_t)ir * d;
      double s = 0.0;
      for (int k = 0; k < d; k++) {
        double dv = y_ir[k] - y_jc[k];
        s += dv * dv;
      }
      double v = std::sqrt(s);
      x_px[(R_xlen_t)jc * n + ir] = v;
      x_px[(R_xlen_t)ir * n + jc] = v;
    }
  }
}

static S4 build_dgC_empty(SEXP cell_names_sexp, const int* row_idx, int n) {
  // Used for n == 0 and n == 1.
  if (n == 0) {
    S4 out("dgCMatrix");
    out.slot("i") = IntegerVector(0);
    out.slot("p") = IntegerVector::create(0);
    out.slot("x") = NumericVector(0);
    out.slot("Dim") = IntegerVector::create(0, 0);
    out.slot("Dimnames") = List::create(R_NilValue, R_NilValue);
    out.slot("factors") = List::create();
    return out;
  }
  CharacterVector rn_slice(1);
  if (cell_names_sexp != R_NilValue && TYPEOF(cell_names_sexp) == STRSXP) {
    rn_slice[0] = STRING_ELT(cell_names_sexp, row_idx[0]);
  } else {
    rn_slice[0] = NA_STRING;
  }
  S4 out("dgCMatrix");
  out.slot("i") = IntegerVector::create(0);
  out.slot("p") = IntegerVector::create(0, 1);
  out.slot("x") = NumericVector::create(0.0);
  out.slot("Dim") = IntegerVector::create(1, 1);
  out.slot("Dimnames") = List::create(rn_slice, rn_slice);
  out.slot("factors") = List::create();
  return out;
}

// Helpers for attaching per-nhood Dimnames (the nhood's cell names on both
// axes, as upstream's sparseMatrix(dimnames = list(rn, rn))) from the main
// thread while the distance workers run. Plain R C API only, so an R error
// can be caught by R_UnwindProtect.
struct MilorNamesCtx {
  SEXP out;
  SEXP cell_names;
  const int* row_idx_packed;
  const int* starts;
  const int* n_per;
  int nh_n;
};

struct MilorJoinCtx {
  std::vector<std::thread>* workers;
  std::atomic<int>* next_nh;
  int nh_n;
};

static SEXP milor_attach_names(void* data) {
  MilorNamesCtx* ctx = static_cast<MilorNamesCtx*>(data);
  SEXP dimnames_sym = Rf_install("Dimnames");
  for (int X = 0; X < ctx->nh_n; X++) {
    int n = ctx->n_per[X];
    if (n <= 1) continue;  // 0/1-cell nhoods are built by build_dgC_empty
    const int* row_idx = ctx->row_idx_packed + ctx->starts[X];
    SEXP rn = PROTECT(Rf_allocVector(STRSXP, n));
    for (int t = 0; t < n; t++) SET_STRING_ELT(rn, t, STRING_ELT(ctx->cell_names, row_idx[t]));
    SEXP dn = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(dn, 0, rn);
    SET_VECTOR_ELT(dn, 1, rn);
    R_do_slot_assign(VECTOR_ELT(ctx->out, X), dimnames_sym, dn);
    UNPROTECT(2);
  }
  return R_NilValue;
}

static void milor_join_on_jump(void* data, Rboolean jump) {
  if (!jump) return;
  MilorJoinCtx* ctx = static_cast<MilorJoinCtx*>(data);
  ctx->next_nh->store(ctx->nh_n);
  for (auto& th : *ctx->workers) {
    if (th.joinable()) th.join();
  }
}

// Batch entry point used by the calcNhoodDistance namespace patch.
// - rd_mat: full N x d base matrix
// - non_zero: nz x 2 integer matrix; col 1 = 1-based row, col 2 = 1-based nhood col
// - nh_n: total nhood count (length of output)
// - cell_names: rownames of rd_mat (or R_NilValue)
// - n_threads: parallel worker count; main thread also acts as a worker.
//   1 collapses to fully serial. autozyme::auto_threads() resolves this on
//   the R side.
// [[Rcpp::export]]
List fast_milor_pdist_batch(NumericMatrix rd_mat, IntegerMatrix non_zero,
                            int nh_n, SEXP cell_names, int n_threads) {
  int N = rd_mat.nrow();
  int d = rd_mat.ncol();
  const double* rd_px = REAL(rd_mat);
  int nz = non_zero.nrow();

  // First pass: count entries per nhood col.
  std::vector<int> counts(nh_n, 0);
  for (int t = 0; t < nz; t++) {
    int col1b = non_zero(t, 1);
    if (col1b >= 1 && col1b <= nh_n) counts[col1b - 1]++;
  }

  // Cumulative starts (length nh_n + 1).
  std::vector<int> starts(nh_n + 1, 0);
  for (int X = 0; X < nh_n; X++) starts[X + 1] = starts[X] + counts[X];

  // Second pass: write 0-based row indices into a packed buffer.
  std::vector<int> row_idx_packed(starts[nh_n], 0);
  std::vector<int> cursor(nh_n, 0);
  for (int t = 0; t < nz; t++) {
    int col1b = non_zero(t, 1);
    if (col1b < 1 || col1b > nh_n) continue;
    int X = col1b - 1;
    row_idx_packed[starts[X] + cursor[X]++] = non_zero(t, 0) - 1;
  }

  // Two-phase: (1) main-thread allocate Rcpp vectors / S4 wrappers; capture
  // raw x-pointers. (2) parallel-compute distances into raw pointers.
  //
  // Per-size SEXP sharing for `i` and `p` slots: these only depend on n
  // (i = rep(0:(n-1), n); p = c(0, n, ..., n^2)). On dev-small with ~1356
  // nhoods there are only ~70 unique sizes — we allocate ~70 instead of 1356
  // of each. Safe because dgCMatrix consumers treat slots read-only and R
  // copy-on-modify guards any consumer that writes via `obj@i <- ...` or
  // `slot(.)`.
  List out(nh_n);
  std::vector<double*> x_ptrs(nh_n, nullptr);
  std::vector<int> n_per(nh_n, 0);

  // Dimnames match upstream (sparseMatrix(dimnames = list(rn, rn))): the
  // nhood's cell names, one character vector shared by rows and columns, or
  // NULL dimnames when the reduced dimension has no rownames.
  const bool have_names =
      cell_names != R_NilValue && TYPEOF(cell_names) == STRSXP;

  std::unordered_map<int, IntegerVector> i_cache, p_cache, dim_cache;
  auto get_i = [&](int n) -> IntegerVector& {
    auto it = i_cache.find(n);
    if (it != i_cache.end()) return it->second;
    R_xlen_t total = (R_xlen_t)n * (R_xlen_t)n;
    IntegerVector iv(total);
    int* ip = INTEGER(iv);
    for (int jc = 0; jc < n; jc++) {
      int base = jc * n;
      for (int ir = 0; ir < n; ir++) ip[base + ir] = ir;
    }
    auto ins = i_cache.emplace(n, std::move(iv));
    return ins.first->second;
  };
  auto get_p = [&](int n) -> IntegerVector& {
    auto it = p_cache.find(n);
    if (it != p_cache.end()) return it->second;
    IntegerVector pv(n + 1);
    int* pp = INTEGER(pv);
    for (int jc = 0; jc <= n; jc++) pp[jc] = jc * n;
    auto ins = p_cache.emplace(n, std::move(pv));
    return ins.first->second;
  };
  auto get_dim = [&](int n) -> IntegerVector& {
    auto it = dim_cache.find(n);
    if (it != dim_cache.end()) return it->second;
    auto ins = dim_cache.emplace(n, IntegerVector::create(n, n));
    return ins.first->second;
  };

  for (int X = 0; X < nh_n; X++) {
    int n = counts[X];
    const int* row_idx = row_idx_packed.data() + starts[X];
    if (n <= 1) {
      out[X] = build_dgC_empty(cell_names, row_idx, n);
      continue;
    }
    n_per[X] = n;

    R_xlen_t total = (R_xlen_t)n * (R_xlen_t)n;
    NumericVector x_vec(total);

    S4 dgc("dgCMatrix");
    dgc.slot("i") = get_i(n);
    dgc.slot("p") = get_p(n);
    dgc.slot("x") = x_vec;
    dgc.slot("Dim") = get_dim(n);
    // Named Dimnames are attached in phase 2, while the workers compute.
    dgc.slot("Dimnames") = List::create(R_NilValue, R_NilValue);
    out[X] = dgc;

    x_ptrs[X] = x_vec.begin();
  }

  // Phase 2: parallel distance compute via std::thread.
  unsigned int n_workers = (n_threads > 0) ? (unsigned int)n_threads : 1u;
  if ((int)n_workers > nh_n) n_workers = (unsigned int)nh_n;
  if (n_workers == 0) n_workers = 1;

  std::atomic<int> next_nh(0);
  std::vector<std::thread> workers;
  workers.reserve(n_workers - 1);

  auto worker = [&]() {
    std::vector<double> y_buf;
    while (true) {
      int X = next_nh.fetch_add(1, std::memory_order_relaxed);
      if (X >= nh_n) break;
      int n = n_per[X];
      if (n <= 1) continue;
      const int* row_idx = row_idx_packed.data() + starts[X];
      pdist_into(rd_px, N, d, row_idx, n, x_ptrs[X], y_buf);
    }
  };
  for (unsigned int t = 0; t + 1 < n_workers; t++) workers.emplace_back(worker);

  // While the workers compute, the main thread (the only one that touches
  // the R API) attaches each nhood's cell names; it then joins the pool.
  // Workers only write the preallocated x buffers, and R's GC does not move
  // objects. If R signals an error here, the cleanup stops and joins the
  // workers before the error unwinds past this frame.
  if (have_names) {
    MilorNamesCtx names_ctx{out, cell_names, row_idx_packed.data(),
                            starts.data(), n_per.data(), nh_n};
    MilorJoinCtx join_ctx{&workers, &next_nh, nh_n};
    SEXP cont = PROTECT(R_MakeUnwindCont());
    R_UnwindProtect(milor_attach_names, &names_ctx,
                    milor_join_on_jump, &join_ctx, cont);
    UNPROTECT(1);
  }

  worker();
  for (auto& th : workers) th.join();

  return out;
}
