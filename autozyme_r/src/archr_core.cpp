// AutoZyme native kernel for ArchR::addPeak2GeneLinks.
// Single-entry dispatcher `az_archr_exec(int op, Rcpp::List args)`.

#include <Rcpp.h>
#include <Rmath.h>
#include <R_ext/Altrep.h>
#include <R_ext/BLAS.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifndef _WIN32
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__GNUC__) && defined(__x86_64__)
#include <immintrin.h>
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
static volatile int g_archr_forked = 0;
static pid_t g_archr_init_pid = 0;

static void archr_atfork_child(void) {
  g_archr_forked = 1;
}

__attribute__((constructor))
static void archr_register_atfork(void) {
  g_archr_init_pid = getpid();
  pthread_atfork(nullptr, nullptr, archr_atfork_child);
}

static inline int archr_safe_threads(int req) {
  if (req <= 1) return 1;
  if (g_archr_forked) return 1;
  if (g_archr_init_pid != 0 && getpid() != g_archr_init_pid) {
    g_archr_forked = 1;
    return 1;
  }
  const int max_procs = omp_get_num_procs();
  return (max_procs > 0 && req > max_procs) ? max_procs : req;
}
#else
static inline int archr_safe_threads(int req) {
  if (req <= 1) return 1;
  const int max_procs = omp_get_num_procs();
  return (max_procs > 0 && req > max_procs) ? max_procs : req;
}
#endif
#else
static inline int archr_safe_threads(int) {
  return 1;
}
#endif

// ============================================================================
// ALTREP external-memory double matrix (bypasses R Vcells heap so large
// temporary 60-300 MB group matrices do not trigger 430 ms full R GCs).
// Serializes via standard R_Serialize as a plain REALSXP (zero ALTREP tag on disk).
// ============================================================================
struct AzExtRealBuf {
  double* ptr = nullptr;
  R_xlen_t len = 0;
  size_t mmap_bytes = 0;
};

static R_altrep_class_t g_az_ext_real_cls;
static bool g_az_ext_real_cls_init = false;

static void az_ext_real_finalizer(SEXP ext) {
  auto* b = static_cast<AzExtRealBuf*>(R_ExternalPtrAddr(ext));
  if (b) {
    if (b->ptr) {
#ifndef _WIN32
      if (b->mmap_bytes > 0) {
        ::munmap(b->ptr, b->mmap_bytes);
      } else {
        std::free(b->ptr);
      }
#else
      std::free(b->ptr);
#endif
      b->ptr = nullptr;
    }
    delete b;
    R_ClearExternalPtr(ext);
  }
}

static inline AzExtRealBuf* az_ext_real_get(SEXP x) {
  return static_cast<AzExtRealBuf*>(R_ExternalPtrAddr(R_altrep_data1(x)));
}

static R_xlen_t az_ext_real_length(SEXP x) {
  auto* b = az_ext_real_get(x);
  return b ? b->len : 0;
}

static Rboolean az_ext_real_inspect(SEXP x, int pre, int deep, int pvec,
                                    void (*inspect_subtree)(SEXP, int, int, int)) {
  auto* b = az_ext_real_get(x);
  Rprintf(" az_archr_ext_real (len=%lld)\n", static_cast<long long>(b ? b->len : 0));
  return TRUE;
}

static void* az_ext_real_dataptr(SEXP x, Rboolean writeable) {
  auto* b = az_ext_real_get(x);
  return b ? static_cast<void*>(b->ptr) : nullptr;
}

static const void* az_ext_real_dataptr_or_null(SEXP x) {
  auto* b = az_ext_real_get(x);
  return b ? static_cast<const void*>(b->ptr) : nullptr;
}

static double az_ext_real_elt(SEXP x, R_xlen_t i) {
  auto* b = az_ext_real_get(x);
  return (b && b->ptr && i >= 0 && i < b->len) ? b->ptr[i] : NA_REAL;
}

static R_xlen_t az_ext_real_get_region(SEXP x, R_xlen_t i, R_xlen_t n, double* buf) {
  auto* b = az_ext_real_get(x);
  if (!b || !b->ptr || i < 0 || i >= b->len) return 0;
  const R_xlen_t avail = b->len - i;
  const R_xlen_t take = (n < avail) ? n : avail;
  if (take > 0) {
    std::memcpy(buf, b->ptr + i, static_cast<size_t>(take) * sizeof(double));
  }
  return take;
}

static SEXP az_ext_real_duplicate(SEXP x, Rboolean deep) {
  auto* b = az_ext_real_get(x);
  const R_xlen_t len = b ? b->len : 0;
  SEXP ans = PROTECT(Rf_allocVector(REALSXP, len));
  if (len > 0 && b && b->ptr) {
    std::memcpy(REAL(ans), b->ptr, static_cast<size_t>(len) * sizeof(double));
  }
  DUPLICATE_ATTRIB(ans, x);
  UNPROTECT(1);
  return ans;
}

static void az_init_ext_real_class() {
  if (g_az_ext_real_cls_init) return;
  g_az_ext_real_cls = R_make_altreal_class("az_archr_ext_real", "autozyme", nullptr);
  R_set_altrep_Length_method(g_az_ext_real_cls, az_ext_real_length);
  R_set_altrep_Inspect_method(g_az_ext_real_cls, az_ext_real_inspect);
  R_set_altrep_Duplicate_method(g_az_ext_real_cls, az_ext_real_duplicate);
  R_set_altvec_Dataptr_method(g_az_ext_real_cls, az_ext_real_dataptr);
  R_set_altvec_Dataptr_or_null_method(g_az_ext_real_cls, az_ext_real_dataptr_or_null);
  R_set_altreal_Elt_method(g_az_ext_real_cls, az_ext_real_elt);
  R_set_altreal_Get_region_method(g_az_ext_real_cls, az_ext_real_get_region);
  g_az_ext_real_cls_init = true;
}

static SEXP az_make_ext_real_matrix(int nr, int nc, bool zero_init) {
  az_init_ext_real_class();
  const R_xlen_t len = static_cast<R_xlen_t>(nr) * static_cast<R_xlen_t>(nc);
  const size_t nbytes = static_cast<size_t>(len > 0 ? len : 1) * sizeof(double);
  double* ptr = nullptr;
  size_t mmap_bytes = 0;
#ifndef _WIN32
  if (nbytes >= 4 * 1024 * 1024) {
    constexpr size_t HP_SZ = 2 * 1024 * 1024;
    const size_t aligned = (nbytes + HP_SZ - 1) & ~(HP_SZ - 1);
    void* mem = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
      ::madvise(mem, aligned, MADV_HUGEPAGE);
#endif
      ptr = static_cast<double*>(mem);
      mmap_bytes = aligned;
    }
  }
#endif
  if (!ptr) {
    ptr = static_cast<double*>(zero_init ? std::calloc(1, nbytes) : std::malloc(nbytes));
  }
  if (!ptr) {
    Rcpp::stop("Failed to allocate %zu bytes for external group matrix", nbytes);
  }
  auto* b = new AzExtRealBuf();
  b->ptr = ptr;
  b->len = len;
  b->mmap_bytes = mmap_bytes;
  SEXP ext = PROTECT(R_MakeExternalPtr(b, R_NilValue, R_NilValue));
  R_RegisterCFinalizerEx(ext, az_ext_real_finalizer, TRUE);
  SEXP mat = PROTECT(R_new_altrep(g_az_ext_real_cls, ext, R_NilValue));
  SEXP dims = PROTECT(Rf_allocVector(INTSXP, 2));
  INTEGER(dims)[0] = nr;
  INTEGER(dims)[1] = nc;
  Rf_setAttrib(mat, R_DimSymbol, dims);
  UNPROTECT(3);
  return mat;
}

// Op 1: Exact replacement for ArchR::determineOverlapCpp(m, overlapCut).
// Upstream computes for each i = 1..nr-1 and each kept j < i:
//   nOverlap(i, j) = 2*k - |union(row_i, row_j)|
//                  = (2*k - |U_i| - |U_j|) + |U_i intersect U_j|
// and rejects row i (testVector[i] = -1) iff max_{kept j < i} nOverlap(i, j) > overlapCut.
SEXP az_archr_determine_overlap(const Rcpp::List& args) {
  Rcpp::IntegerMatrix m = Rcpp::as<Rcpp::IntegerMatrix>(args["m"]);
  const int overlap_cut = Rcpp::as<int>(args["overlap_cut"]);
  const int nr = m.nrow();
  const int nc = m.ncol();

  Rcpp::IntegerVector test_vec(nr, 0);
  if (nr <= 1 || nc <= 0) {
    return test_vec;
  }

  const int* mp = INTEGER(m);
  const int k2 = 2 * nc;

  // Transpose to row-major, sort & deduplicate each row once.
  std::vector<int> rows(static_cast<size_t>(nr) * static_cast<size_t>(nc));
  std::vector<int> row_len(static_cast<size_t>(nr), 0);
  int min_v = std::numeric_limits<int>::max();
  int max_v = std::numeric_limits<int>::min();

  for (int c = 0; c < nc; ++c) {
    const int* col_ptr = mp + static_cast<size_t>(c) * static_cast<size_t>(nr);
    for (int r = 0; r < nr; ++r) {
      const int v = col_ptr[r];
      rows[static_cast<size_t>(r) * static_cast<size_t>(nc) + static_cast<size_t>(c)] = v;
      if (v < min_v) min_v = v;
      if (v > max_v) max_v = v;
    }
  }

  for (int r = 0; r < nr; ++r) {
    int* rp = rows.data() + static_cast<size_t>(r) * static_cast<size_t>(nc);
    std::sort(rp, rp + nc);
    int* end_u = std::unique(rp, rp + nc);
    row_len[static_cast<size_t>(r)] = static_cast<int>(end_u - rp);
  }

  const int64_t span = static_cast<int64_t>(max_v) - static_cast<int64_t>(min_v) + 1;
  const bool use_stamp = (span > 0 && span <= 4000000);

  std::vector<int> kept;
  kept.reserve(static_cast<size_t>(nr));
  kept.push_back(0);
  int* out_p = INTEGER(test_vec);

  if (use_stamp) {
    std::vector<int32_t> stamp(static_cast<size_t>(span), 0);
    // Shift values to 0-based offsets in-place for zero-subtraction inner loop.
    for (int r = 0; r < nr; ++r) {
      int* rp = rows.data() + static_cast<size_t>(r) * static_cast<size_t>(nc);
      const int len = row_len[static_cast<size_t>(r)];
      for (int c = 0; c < len; ++c) {
        rp[c] -= min_v;
      }
    }

    for (int i = 1; i < nr; ++i) {
      const int* ri = rows.data() + static_cast<size_t>(i) * static_cast<size_t>(nc);
      const int si = row_len[static_cast<size_t>(i)];
      for (int c = 0; c < si; ++c) {
        stamp[static_cast<size_t>(ri[c])] = i;
      }
      const int base_i = k2 - si;
      bool reject = false;
      const size_t n_kept = kept.size();
      for (size_t idx_k = 0; idx_k < n_kept; ++idx_k) {
        const int j = kept[idx_k];
        const int sj = row_len[static_cast<size_t>(j)];
        const int thresh = overlap_cut - (base_i - sj);
        if (thresh < 0) {
          reject = true;
          break;
        }
        if (sj <= thresh) {
          continue;
        }
        const int* rj = rows.data() + static_cast<size_t>(j) * static_cast<size_t>(nc);
        int inter = 0;
        for (int c = 0; c < sj; ++c) {
          inter += (stamp[static_cast<size_t>(rj[c])] == i);
        }
        if (inter > thresh) {
          reject = true;
          break;
        }
      }
      if (reject) {
        out_p[i] = -1;
      } else {
        kept.push_back(i);
      }
    }
  } else {
    // Fallback for huge/arbitrary integer ranges: sorted two-pointer intersection.
    for (int i = 1; i < nr; ++i) {
      const int* ri = rows.data() + static_cast<size_t>(i) * static_cast<size_t>(nc);
      const int si = row_len[static_cast<size_t>(i)];
      const int base_i = k2 - si;
      bool reject = false;
      const size_t n_kept = kept.size();
      for (size_t idx_k = 0; idx_k < n_kept; ++idx_k) {
        const int j = kept[idx_k];
        const int sj = row_len[static_cast<size_t>(j)];
        const int thresh = overlap_cut - (base_i - sj);
        if (thresh < 0) {
          reject = true;
          break;
        }
        if (sj <= thresh) {
          continue;
        }
        const int* rj = rows.data() + static_cast<size_t>(j) * static_cast<size_t>(nc);
        int a = 0, b = 0, inter = 0;
        while (a < si && b < sj) {
          const int va = ri[a];
          const int vb = rj[b];
          if (va == vb) {
            ++inter;
            ++a;
            ++b;
          } else if (va < vb) {
            ++a;
          } else {
            ++b;
          }
        }
        if (inter > thresh) {
          reject = true;
          break;
        }
      }
      if (reject) {
        out_p[i] = -1;
      } else {
        kept.push_back(i);
      }
    }
  }

  return test_vec;
}

// Helper: read integer-like R vector (INTSXP or REALSXP) into pointer or temp vector.
struct IntView {
  const int* ptr = nullptr;
  std::vector<int> buf;
  R_xlen_t len = 0;

  void bind(SEXP s) {
    len = Rf_xlength(s);
    if (TYPEOF(s) == INTSXP) {
      ptr = INTEGER(s);
    } else if (TYPEOF(s) == REALSXP) {
      buf.resize(static_cast<size_t>(len));
      const double* dp = REAL(s);
      for (R_xlen_t i = 0; i < len; ++i) {
        buf[static_cast<size_t>(i)] = static_cast<int>(dp[i]);
      }
      ptr = buf.data();
    } else {
      Rcpp::stop("Expected integer or numeric vector");
    }
  }
};

// Op 2: Direct HDF5-CSC (Arrow v2) to preallocated dense group matrix accumulator.
// Mutates `mat` (freshly allocated n_feat x n_groups double matrix) in place.
// Parallelized across disjoint groups g with OpenMP; exact ascending-cell summation
// order matches Matrix::rowSums(maty[, idx]) to 0 ULP across 1T/4T/8T.
SEXP az_archr_accum_v2(const Rcpp::List& args) {
  SEXP mat_sexp = args["mat"];
  if (TYPEOF(mat_sexp) != REALSXP || !Rf_isMatrix(mat_sexp)) {
    Rcpp::stop("mat must be a double matrix");
  }
  const int n_feat = Rf_nrows(mat_sexp);
  const int n_groups = Rf_ncols(mat_sexp);
  double* mat_p = REAL(mat_sexp);

  IntView out_r_v, idx_rows_v, indptr_v, indices_v, g_ptr_v, g_cells_v;
  out_r_v.bind(args["out_r"]);
  idx_rows_v.bind(args["idx_rows"]);
  indptr_v.bind(args["indptr"]);
  indices_v.bind(args["indices"]);
  g_ptr_v.bind(args["g_ptr"]);
  g_cells_v.bind(args["g_cells"]);

  const bool binarize = Rcpp::as<bool>(args["binarize"]);
  const bool is_first_arrow = Rcpp::as<bool>(args["is_first_arrow"]);
  const int n_h5_rows = Rcpp::as<int>(args["n_h5_rows"]);
  const int n_arrow_cells = static_cast<int>(indptr_v.len) - 1;
  const int n_r = static_cast<int>(out_r_v.len);
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const int nth = archr_safe_threads(req_threads);

  if (n_r == 0 || n_groups == 0 || n_arrow_cells <= 0) {
    return R_NilValue;
  }

  SEXP data_sexp = args["data"];
  const bool data_is_real = (!binarize && TYPEOF(data_sexp) == REALSXP);
  const bool data_is_int = (!binarize && TYPEOF(data_sexp) == INTSXP);
  const double* data_d = data_is_real ? REAL(data_sexp) : nullptr;
  const int* data_i = data_is_int ? INTEGER(data_sexp) : nullptr;
  std::vector<double> data_fallback;
  if (!binarize && !data_is_real && !data_is_int) {
    Rcpp::NumericVector dv = Rcpp::as<Rcpp::NumericVector>(data_sexp);
    data_fallback.assign(dv.begin(), dv.end());
    data_d = data_fallback.data();
  }

  const int* out_r = out_r_v.ptr;
  const int* idx_rows = idx_rows_v.ptr;
  const int* indptr = indptr_v.ptr;
  const int* indices = indices_v.ptr;
  const int* g_ptr = g_ptr_v.ptr;
  const int* g_cells = g_cells_v.ptr;

  // Check fast path: contiguous out_r AND identity idx_rows (1..n_r)
  bool is_contig_identity = true;
  const int out_base = out_r[0] - 1;
  for (int k = 0; k < n_r; ++k) {
    if (out_r[k] - 1 != out_base + k || idx_rows[k] != k + 1) {
      is_contig_identity = false;
      break;
    }
  }

  // General path mapping: h5_row (0-based) -> output row(s)
  std::vector<int> h5_to_out;
  bool has_dup_idx = false;
  std::vector<int> dup_ptr;
  std::vector<int> dup_out;
  if (!is_contig_identity) {
    int max_h5 = n_h5_rows;
    for (int k = 0; k < n_r; ++k) {
      if (idx_rows[k] > max_h5) max_h5 = idx_rows[k];
    }
    h5_to_out.assign(static_cast<size_t>(max_h5), -1);
    for (int k = 0; k < n_r; ++k) {
      const int hr = idx_rows[k] - 1;
      if (hr >= 0 && hr < max_h5) {
        if (h5_to_out[static_cast<size_t>(hr)] != -1) {
          has_dup_idx = true;
        } else {
          h5_to_out[static_cast<size_t>(hr)] = out_r[k] - 1;
        }
      }
    }
    if (has_dup_idx) {
      std::vector<int> counts(static_cast<size_t>(max_h5), 0);
      for (int k = 0; k < n_r; ++k) {
        const int hr = idx_rows[k] - 1;
        if (hr >= 0 && hr < max_h5) ++counts[static_cast<size_t>(hr)];
      }
      dup_ptr.resize(static_cast<size_t>(max_h5) + 1, 0);
      for (int hr = 0; hr < max_h5; ++hr) {
        dup_ptr[static_cast<size_t>(hr) + 1] = dup_ptr[static_cast<size_t>(hr)] + counts[static_cast<size_t>(hr)];
      }
      dup_out.resize(static_cast<size_t>(dup_ptr[static_cast<size_t>(max_h5)]));
      std::fill(counts.begin(), counts.end(), 0);
      for (int k = 0; k < n_r; ++k) {
        const int hr = idx_rows[k] - 1;
        if (hr >= 0 && hr < max_h5) {
          const int pos = dup_ptr[static_cast<size_t>(hr)] + counts[static_cast<size_t>(hr)]++;
          dup_out[static_cast<size_t>(pos)] = out_r[k] - 1;
        }
      }
    }
  }

  const unsigned u_nr = static_cast<unsigned>(n_r);
  const unsigned u_h5_map_sz = static_cast<unsigned>(h5_to_out.size());
  const size_t stride = static_cast<size_t>(n_feat);

  if (is_contig_identity && is_first_arrow) {
    #pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1 && n_groups >= 4)
    for (int g = 0; g < n_groups; ++g) {
      const int gs = g_ptr[g];
      const int ge = g_ptr[g + 1];
      if (gs >= ge) continue;
      double* __restrict__ dst = mat_p + static_cast<size_t>(g) * stride + static_cast<size_t>(out_base);
      if (binarize) {
        for (int gi = gs; gi < ge; ++gi) {
          const int c = g_cells[gi];
          const int p0 = indptr[c];
          const int p1 = indptr[c + 1];
          for (int p = p0; p < p1; ++p) {
            const unsigned r = static_cast<unsigned>(indices[p]);
            if (r < u_nr) dst[r] += 1.0;
          }
        }
      } else if (data_is_real || !data_fallback.empty()) {
        for (int gi = gs; gi < ge; ++gi) {
          const int c = g_cells[gi];
          const int p0 = indptr[c];
          const int p1 = indptr[c + 1];
          for (int p = p0; p < p1; ++p) {
            const unsigned r = static_cast<unsigned>(indices[p]);
            if (r < u_nr) dst[r] += data_d[p];
          }
        }
      } else {
        for (int gi = gs; gi < ge; ++gi) {
          const int c = g_cells[gi];
          const int p0 = indptr[c];
          const int p1 = indptr[c + 1];
          for (int p = p0; p < p1; ++p) {
            const unsigned r = static_cast<unsigned>(indices[p]);
            if (r < u_nr) dst[r] += static_cast<double>(data_i[p]);
          }
        }
      }
    }
  } else if (is_contig_identity) {
    // Subsequent ArrowFile: accumulate into per-thread zeroed buffer then add to dst
    // so multi-Arrow double addition matches `matChr[, z] <- matChr[, z] + rowSums(maty[, idx])`.
    #pragma omp parallel num_threads(nth) if(nth > 1 && n_groups >= 4)
    {
      std::vector<double> buf(static_cast<size_t>(n_r), 0.0);
      #pragma omp for schedule(static)
      for (int g = 0; g < n_groups; ++g) {
        const int gs = g_ptr[g];
        const int ge = g_ptr[g + 1];
        if (gs >= ge) continue;
        std::fill(buf.begin(), buf.end(), 0.0);
        if (binarize) {
          for (int gi = gs; gi < ge; ++gi) {
            const int c = g_cells[gi];
            for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
              const unsigned r = static_cast<unsigned>(indices[p]);
              if (r < u_nr) buf[r] += 1.0;
            }
          }
        } else if (data_is_real || !data_fallback.empty()) {
          for (int gi = gs; gi < ge; ++gi) {
            const int c = g_cells[gi];
            for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
              const unsigned r = static_cast<unsigned>(indices[p]);
              if (r < u_nr) buf[r] += data_d[p];
            }
          }
        } else {
          for (int gi = gs; gi < ge; ++gi) {
            const int c = g_cells[gi];
            for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
              const unsigned r = static_cast<unsigned>(indices[p]);
              if (r < u_nr) buf[r] += static_cast<double>(data_i[p]);
            }
          }
        }
        double* __restrict__ dst = mat_p + static_cast<size_t>(g) * stride + static_cast<size_t>(out_base);
        for (int k = 0; k < n_r; ++k) {
          dst[k] += buf[static_cast<size_t>(k)];
        }
      }
    }
  } else {
    // General row-remapped path (handles arbitrary subsetting/reordering/duplicates).
    const int* h5_map = h5_to_out.data();
    #pragma omp parallel num_threads(nth) if(nth > 1 && n_groups >= 4)
    {
      std::vector<double> buf;
      if (!is_first_arrow) buf.assign(static_cast<size_t>(n_r), 0.0);
      std::vector<int> local_map;
      if (!is_first_arrow && !has_dup_idx) {
        local_map.assign(static_cast<size_t>(u_h5_map_sz), -1);
        for (int k = 0; k < n_r; ++k) {
          const int hr = idx_rows[k] - 1;
          if (hr >= 0 && static_cast<unsigned>(hr) < u_h5_map_sz) local_map[static_cast<size_t>(hr)] = k;
        }
      }
      #pragma omp for schedule(static)
      for (int g = 0; g < n_groups; ++g) {
        const int gs = g_ptr[g];
        const int ge = g_ptr[g + 1];
        if (gs >= ge) continue;
        double* dst_col = mat_p + static_cast<size_t>(g) * stride;
        if (is_first_arrow && !has_dup_idx) {
          for (int gi = gs; gi < ge; ++gi) {
            const int c = g_cells[gi];
            for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
              const unsigned r = static_cast<unsigned>(indices[p]);
              if (r < u_h5_map_sz) {
                const int orow = h5_map[r];
                if (orow >= 0) {
                  const double v = binarize ? 1.0 : (data_is_int ? static_cast<double>(data_i[p]) : data_d[p]);
                  dst_col[orow] += v;
                }
              }
            }
          }
        } else if (!has_dup_idx) {
          std::fill(buf.begin(), buf.end(), 0.0);
          for (int gi = gs; gi < ge; ++gi) {
            const int c = g_cells[gi];
            for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
              const unsigned r = static_cast<unsigned>(indices[p]);
              if (r < u_h5_map_sz) {
                const int lk = local_map[r];
                if (lk >= 0) {
                  const double v = binarize ? 1.0 : (data_is_int ? static_cast<double>(data_i[p]) : data_d[p]);
                  buf[static_cast<size_t>(lk)] += v;
                }
              }
            }
          }
          for (int k = 0; k < n_r; ++k) {
            dst_col[out_r[k] - 1] += buf[static_cast<size_t>(k)];
          }
        } else {
          // Duplicate idx_rows edge case
          for (int gi = gs; gi < ge; ++gi) {
            const int c = g_cells[gi];
            for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
              const unsigned r = static_cast<unsigned>(indices[p]);
              if (r < u_h5_map_sz) {
                const int ds = dup_ptr[r];
                const int de = dup_ptr[r + 1];
                if (ds < de) {
                  const double v = binarize ? 1.0 : (data_is_int ? static_cast<double>(data_i[p]) : data_d[p]);
                  for (int di = ds; di < de; ++di) {
                    dst_col[dup_out[static_cast<size_t>(di)]] += v;
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  return R_NilValue;
}

// Op 3: Fused OpenMP column normalization + optional log2(x + 1) + fused rowMeans.
// Uses dynamic per-column 0-ULP integer LUT (up to 2048) and fast double colSum
// when input is integer/binary (0-ULP exact up to 2^53), falling back to long double
// colSum for general double matrices. Also accumulates rowMeans during the write pass
// so Op 4 skips its Pass 1 full-matrix read.
SEXP az_archr_normalize_group_mat(const Rcpp::List& args) {
  SEXP raw_sexp = args["mat"];
  if (TYPEOF(raw_sexp) != REALSXP || !Rf_isMatrix(raw_sexp)) {
    Rcpp::stop("mat must be a double matrix");
  }
  const int nr = Rf_nrows(raw_sexp);
  const int nc = Rf_ncols(raw_sexp);
  const double scale_to = Rcpp::as<double>(args["scale_to"]);
  const bool log2_norm = Rcpp::as<bool>(args["log2_norm"]);
  const bool is_int_mat = args.containsElementNamed("is_int_mat") ? Rcpp::as<bool>(args["is_int_mat"]) : false;
  const bool want_means = args.containsElementNamed("want_means") ? Rcpp::as<bool>(args["want_means"]) : false;
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const int nth = archr_safe_threads(req_threads);

  SEXP out_sexp = PROTECT(az_make_ext_real_matrix(nr, nc, false));
  SEXP dn = Rf_getAttrib(raw_sexp, R_DimNamesSymbol);
  if (!Rf_isNull(dn)) {
    Rf_setAttrib(out_sexp, R_DimNamesSymbol, Rf_duplicate(dn));
  }

  SEXP means_sexp = R_NilValue;
  double* means_p = nullptr;
  if (want_means) {
    means_sexp = PROTECT(Rf_allocVector(REALSXP, nr));
    means_p = REAL(means_sexp);
    std::memset(means_p, 0, static_cast<size_t>(nr) * sizeof(double));
  }

  if (nr > 0 && nc > 0) {
    const double* __restrict__ raw_p = REAL(raw_sexp);
    double* __restrict__ out_p = REAL(out_sexp);
    const size_t stride = static_cast<size_t>(nr);
    const bool scale_finite = std::isfinite(scale_to);
    const int use_nth = (nth > 1 && nc >= 4) ? nth : 1;

    std::vector<double> thr_sums;
    if (want_means && use_nth > 1) {
      thr_sums.assign(static_cast<size_t>(use_nth) * static_cast<size_t>(nr), 0.0);
    }

    #pragma omp parallel num_threads(use_nth) if(use_nth > 1)
    {
      constexpr int LUT_CAP = 2048;
      double lut[LUT_CAP + 1];
      int tid = 0;
#ifdef _OPENMP
      tid = (use_nth > 1) ? omp_get_thread_num() : 0;
#endif
      double* __restrict__ rsum = want_means
          ? ((use_nth > 1) ? (thr_sums.data() + static_cast<size_t>(tid) * static_cast<size_t>(nr)) : means_p)
          : nullptr;

      #pragma omp for schedule(static)
      for (int g = 0; g < nc; ++g) {
        const double* __restrict__ src = raw_p + static_cast<size_t>(g) * stride;
        double* __restrict__ dst = out_p + static_cast<size_t>(g) * stride;

        double cs = 0.0;
        double col_max = 0.0;
        if (is_int_mat) {
          // Exact integer entries (<= 2^53): 4-way double accumulation is 0-ULP exact and vectorizes.
          double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
          int i = 0;
          for (; i + 4 <= nr; i += 4) {
            const double v0 = src[i], v1 = src[i + 1], v2 = src[i + 2], v3 = src[i + 3];
            s0 += v0; s1 += v1; s2 += v2; s3 += v3;
            const double m01 = v0 > v1 ? v0 : v1;
            const double m23 = v2 > v3 ? v2 : v3;
            const double m = m01 > m23 ? m01 : m23;
            if (m > col_max) col_max = m;
          }
          for (; i < nr; ++i) {
            const double v = src[i];
            s0 += v;
            if (v > col_max) col_max = v;
          }
          cs = (s0 + s1) + (s2 + s3);
        } else {
          long double cs_ld = 0.0L;
          for (int i = 0; i < nr; ++i) {
            const double v = src[i];
            cs_ld += static_cast<long double>(v);
            if (v > col_max) col_max = v;
          }
          cs = static_cast<double>(cs_ld);
        }

        const bool fast_ok = (cs > 0.0 && std::isfinite(cs) && scale_finite);

        if (log2_norm) {
          if (fast_ok) {
            const int lut_hi = std::min(LUT_CAP, std::max(0, static_cast<int>(col_max)));
            lut[0] = 0.0;
            for (int k = 1; k <= lut_hi; ++k) {
              lut[k] = std::log2((static_cast<double>(k) / cs) * scale_to + 1.0);
            }
            if (is_int_mat) {
              if (rsum) {
                for (int i = 0; i < nr; ++i) {
                  const double x = src[i];
                  const int xi = static_cast<int>(x);
                  const double y = (static_cast<unsigned>(xi) <= static_cast<unsigned>(lut_hi))
                      ? lut[xi]
                      : std::log2((x / cs) * scale_to + 1.0);
                  dst[i] = y;
                  rsum[i] += y;
                }
              } else {
                for (int i = 0; i < nr; ++i) {
                  const double x = src[i];
                  const int xi = static_cast<int>(x);
                  dst[i] = (static_cast<unsigned>(xi) <= static_cast<unsigned>(lut_hi))
                      ? lut[xi]
                      : std::log2((x / cs) * scale_to + 1.0);
                }
              }
            } else {
              for (int i = 0; i < nr; ++i) {
                const double x = src[i];
                double y;
                if (x == 0.0 && !std::signbit(x)) {
                  y = 0.0;
                } else if (x > 0.0 && x <= static_cast<double>(lut_hi)) {
                  const int xi = static_cast<int>(x);
                  y = (static_cast<double>(xi) == x) ? lut[xi] : std::log2((x / cs) * scale_to + 1.0);
                } else {
                  y = std::log2((x / cs) * scale_to + 1.0);
                }
                dst[i] = y;
                if (rsum) rsum[i] += y;
              }
            }
          } else {
            for (int i = 0; i < nr; ++i) {
              const double y = std::log2((src[i] / cs) * scale_to + 1.0);
              dst[i] = y;
              if (rsum) rsum[i] += y;
            }
          }
        } else {
          if (fast_ok) {
            for (int i = 0; i < nr; ++i) {
              const double x = src[i];
              const double y = (x == 0.0 && !std::signbit(x)) ? 0.0 : ((x / cs) * scale_to);
              dst[i] = y;
              if (rsum) rsum[i] += y;
            }
          } else {
            for (int i = 0; i < nr; ++i) {
              const double y = (src[i] / cs) * scale_to;
              dst[i] = y;
              if (rsum) rsum[i] += y;
            }
          }
        }
      }
    }

    if (want_means) {
      const double inv_nc = 1.0 / static_cast<double>(nc);
      if (use_nth > 1) {
        for (int t = 0; t < use_nth; ++t) {
          const double* ts = thr_sums.data() + static_cast<size_t>(t) * static_cast<size_t>(nr);
          for (int i = 0; i < nr; ++i) {
            means_p[i] += ts[i];
          }
        }
      }
      for (int i = 0; i < nr; ++i) {
        means_p[i] *= inv_nc;
      }
    }
  }

  if (want_means) {
    SEXP res = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(res, 0, out_sexp);
    SET_VECTOR_ELT(res, 1, means_sexp);
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 2));
    SET_STRING_ELT(nms, 0, Rf_mkChar("mat"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("row_means"));
    Rf_setAttrib(res, R_NamesSymbol, nms);
    UNPROTECT(4);
    return res;
  }

  UNPROTECT(1);
  return out_sexp;
}

#if defined(__GNUC__) && defined(__x86_64__)
__attribute__((target("avx2,fma")))
static inline double hsum256_pd(__m256d v) {
  __m128d hi = _mm256_extractf128_pd(v, 1);
  __m128d lo = _mm256_castpd256_pd128(v);
  __m128d s = _mm_add_pd(lo, hi);
  __m128d shuf = _mm_unpackhi_pd(s, s);
  return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}

__attribute__((target("avx2,fma")))
static inline double dot_avx2_fma(const double* __restrict__ a,
                                  const double* __restrict__ b,
                                  int n_pad) {
  __m256d acc0 = _mm256_setzero_pd();
  __m256d acc1 = _mm256_setzero_pd();
  int i = 0;
  for (; i + 8 <= n_pad; i += 8) {
    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
    acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), acc1);
  }
  for (; i < n_pad; i += 4) {
    acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc0);
  }
  return hsum256_pd(_mm256_add_pd(acc0, acc1));
}

__attribute__((target("avx2,fma")))
static inline void dot4_avx2_fma(const double* __restrict__ b,
                                 const double* __restrict__ a0,
                                 const double* __restrict__ a1,
                                 const double* __restrict__ a2,
                                 const double* __restrict__ a3,
                                 int n_pad,
                                 double& r0, double& r1, double& r2, double& r3) {
  __m256d c0 = _mm256_setzero_pd();
  __m256d c1 = _mm256_setzero_pd();
  __m256d c2 = _mm256_setzero_pd();
  __m256d c3 = _mm256_setzero_pd();
  for (int i = 0; i < n_pad; i += 4) {
    const __m256d vb = _mm256_loadu_pd(b + i);
    c0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + i), vb, c0);
    c1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + i), vb, c1);
    c2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + i), vb, c2);
    c3 = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + i), vb, c3);
  }
  r0 = hsum256_pd(c0);
  r1 = hsum256_pd(c1);
  r2 = hsum256_pd(c2);
  r3 = hsum256_pd(c3);
}
#endif

static inline double dot_scalar(const double* __restrict__ a,
                                const double* __restrict__ b,
                                int n_pad) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  for (int i = 0; i < n_pad; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  return (s0 + s1) + (s2 + s3);
}

#if defined(__GNUC__) && defined(__x86_64__)
__attribute__((target("avx2,fma")))
static inline void transpose4x4_store_avx2(const double* __restrict__ c0,
                                           const double* __restrict__ c1,
                                           const double* __restrict__ c2,
                                           const double* __restrict__ c3,
                                           double* __restrict__ d0,
                                           double* __restrict__ d1,
                                           double* __restrict__ d2,
                                           double* __restrict__ d3) {
  const __m256d v0 = _mm256_loadu_pd(c0);
  const __m256d v1 = _mm256_loadu_pd(c1);
  const __m256d v2 = _mm256_loadu_pd(c2);
  const __m256d v3 = _mm256_loadu_pd(c3);
  const __m256d t0 = _mm256_unpacklo_pd(v0, v1);
  const __m256d t1 = _mm256_unpackhi_pd(v0, v1);
  const __m256d t2 = _mm256_unpacklo_pd(v2, v3);
  const __m256d t3 = _mm256_unpackhi_pd(v2, v3);
  _mm256_storeu_pd(d0, _mm256_permute2f128_pd(t0, t2, 0x20));
  _mm256_storeu_pd(d1, _mm256_permute2f128_pd(t1, t3, 0x20));
  _mm256_storeu_pd(d2, _mm256_permute2f128_pd(t0, t2, 0x31));
  _mm256_storeu_pd(d3, _mm256_permute2f128_pd(t1, t3, 0x31));
}

__attribute__((target("avx2,fma")))
static inline void prep_strip_avx2(const double* __restrict__ col,
                                   const double* __restrict__ tmean,
                                   double* __restrict__ tss,
                                   double* __restrict__ tcol,
                                   int rb) {
  int r = 0;
  for (; r + 4 <= rb; r += 4) {
    const __m256d vc = _mm256_loadu_pd(col + r);
    const __m256d vm = _mm256_loadu_pd(tmean + r);
    const __m256d vd = _mm256_sub_pd(vc, vm);
    const __m256d vs = _mm256_loadu_pd(tss + r);
    _mm256_storeu_pd(tss + r, _mm256_fmadd_pd(vd, vd, vs));
    _mm256_storeu_pd(tcol + r, vd);
  }
  for (; r < rb; ++r) {
    const double d = col[r] - tmean[r];
    tss[r] += d * d;
    tcol[r] = d;
  }
}
#endif

// Compute exact rowVars for rows [r_start, r_end) of column-major M (nr x nc),
// and populate contiguous 0-padded unit-normalized rows U_blk for active rows
// (where row_to_local[r - r_start] >= 0). Uses L1-resident column-major strips
// + AVX2 FMA + 4x4 in-register block transpose!
static void prep_range_rows(const double* __restrict__ M,
                            int nr, int nc, int nc_pad,
                            int r_start, int r_end,
                            const double* __restrict__ pre_means,
                            const int* __restrict__ row_to_local,
                            double* __restrict__ row_vars,
                            double* __restrict__ U_blk,
                            uint8_t* __restrict__ act_bad,
                            int nth) {
  const int n_sub = r_end - r_start;
  if (n_sub <= 0 || nc == 0) return;

  const double inv_nc = 1.0 / static_cast<double>(nc);
  const double inv_nc_m1 = (nc > 1) ? (1.0 / static_cast<double>(nc - 1)) : std::numeric_limits<double>::quiet_NaN();
  const size_t stride = static_cast<size_t>(nr);
  constexpr int TILE_R = 64;
  constexpr int STRIP_G = 32;
  const int n_tiles = (n_sub + TILE_R - 1) / TILE_R;
  const int pad_rem = nc_pad - nc;
  bool use_avx2 = false;
#if defined(__GNUC__) && defined(__x86_64__)
  use_avx2 = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
#endif

  #pragma omp parallel num_threads(nth) if(nth > 1 && n_tiles >= 2)
  {
    alignas(32) double tile_mean[TILE_R];
    alignas(32) double tile_ss[TILE_R];
    alignas(32) double tile_col[STRIP_G * TILE_R];

    #pragma omp for schedule(static)
    for (int t = 0; t < n_tiles; ++t) {
      const int rel0 = t * TILE_R;
      const int r0 = r_start + rel0;
      const int rb = std::min(TILE_R, r_end - r0);

      if (pre_means) {
        for (int r = 0; r < rb; ++r) {
          tile_mean[r] = pre_means[r0 + r];
          tile_ss[r] = 0.0;
        }
      } else {
        for (int r = 0; r < rb; ++r) {
          tile_mean[r] = 0.0;
          tile_ss[r] = 0.0;
        }
        for (int g = 0; g < nc; ++g) {
          const double* __restrict__ col = M + static_cast<size_t>(g) * stride + static_cast<size_t>(r0);
          for (int r = 0; r < rb; ++r) {
            tile_mean[r] += col[r];
          }
        }
        for (int r = 0; r < rb; ++r) {
          tile_mean[r] *= inv_nc;
        }
      }

      // Check whether any rows in this tile are active
      bool any_act = false;
      if (row_to_local && U_blk) {
        for (int r = 0; r < rb; ++r) {
          if (row_to_local[rel0 + r] >= 0) {
            any_act = true;
            break;
          }
        }
      }

      if (!any_act) {
        // Variance-only fast path (no transpose needed!)
        for (int g = 0; g < nc; ++g) {
          const double* __restrict__ col = M + static_cast<size_t>(g) * stride + static_cast<size_t>(r0);
          for (int r = 0; r < rb; ++r) {
            const double d = col[r] - tile_mean[r];
            tile_ss[r] += d * d;
          }
        }
      } else {
        // Single pass over M[r0..r0+rb-1, 0..nc-1]: contiguous L1d strip + AVX2 4x4 transpose
        for (int g0 = 0; g0 < nc; g0 += STRIP_G) {
          const int gb = std::min(STRIP_G, nc - g0);
          for (int gg = 0; gg < gb; ++gg) {
            const double* __restrict__ col = M + static_cast<size_t>(g0 + gg) * stride + static_cast<size_t>(r0);
            double* __restrict__ tc = tile_col + gg * TILE_R;
#if defined(__GNUC__) && defined(__x86_64__)
            if (use_avx2) {
              prep_strip_avx2(col, tile_mean, tile_ss, tc, rb);
            } else {
              for (int r = 0; r < rb; ++r) {
                const double d = col[r] - tile_mean[r];
                tile_ss[r] += d * d;
                tc[r] = d;
              }
            }
#else
            for (int r = 0; r < rb; ++r) {
              const double d = col[r] - tile_mean[r];
              tile_ss[r] += d * d;
              tc[r] = d;
            }
#endif
          }

          int r = 0;
#if defined(__GNUC__) && defined(__x86_64__)
          if (use_avx2) {
            for (; r + 4 <= rb; r += 4) {
              const int lp0 = row_to_local[rel0 + r];
              const int lp1 = row_to_local[rel0 + r + 1];
              const int lp2 = row_to_local[rel0 + r + 2];
              const int lp3 = row_to_local[rel0 + r + 3];
              if (lp0 >= 0 && lp1 >= 0 && lp2 >= 0 && lp3 >= 0) {
                double* d0 = U_blk + static_cast<size_t>(lp0) * static_cast<size_t>(nc_pad) + static_cast<size_t>(g0);
                double* d1 = U_blk + static_cast<size_t>(lp1) * static_cast<size_t>(nc_pad) + static_cast<size_t>(g0);
                double* d2 = U_blk + static_cast<size_t>(lp2) * static_cast<size_t>(nc_pad) + static_cast<size_t>(g0);
                double* d3 = U_blk + static_cast<size_t>(lp3) * static_cast<size_t>(nc_pad) + static_cast<size_t>(g0);
                int gg = 0;
                for (; gg + 4 <= gb; gg += 4) {
                  transpose4x4_store_avx2(
                    tile_col + (gg + 0) * TILE_R + r,
                    tile_col + (gg + 1) * TILE_R + r,
                    tile_col + (gg + 2) * TILE_R + r,
                    tile_col + (gg + 3) * TILE_R + r,
                    d0 + gg, d1 + gg, d2 + gg, d3 + gg
                  );
                }
                for (; gg < gb; ++gg) {
                  d0[gg] = tile_col[gg * TILE_R + r];
                  d1[gg] = tile_col[gg * TILE_R + r + 1];
                  d2[gg] = tile_col[gg * TILE_R + r + 2];
                  d3[gg] = tile_col[gg * TILE_R + r + 3];
                }
              } else {
                const int lps[4] = {lp0, lp1, lp2, lp3};
                for (int m = 0; m < 4; ++m) {
                  if (lps[m] >= 0) {
                    double* dst = U_blk + static_cast<size_t>(lps[m]) * static_cast<size_t>(nc_pad) + static_cast<size_t>(g0);
                    for (int gg = 0; gg < gb; ++gg) dst[gg] = tile_col[gg * TILE_R + r + m];
                  }
                }
              }
            }
          }
#endif
          for (; r < rb; ++r) {
            const int lp = row_to_local[rel0 + r];
            if (lp >= 0) {
              double* dst = U_blk + static_cast<size_t>(lp) * static_cast<size_t>(nc_pad) + static_cast<size_t>(g0);
              for (int gg = 0; gg < gb; ++gg) dst[gg] = tile_col[gg * TILE_R + r];
            }
          }
        }
      }

      for (int r = 0; r < rb; ++r) {
        double ss = tile_ss[r];
        const double m_r = tile_mean[r];
        if (__builtin_expect(ss > 0.0 && ss <= 1e-26 * (m_r * m_r) * static_cast<double>(nc), 0)) {
          const double v0 = M[static_cast<size_t>(r0 + r)];
          bool all_eq = true;
          for (int g = 1; g < nc; ++g) {
            if (M[static_cast<size_t>(g) * stride + static_cast<size_t>(r0 + r)] != v0) {
              all_eq = false;
              break;
            }
          }
          if (all_eq) ss = 0.0;
        }
        row_vars[r0 + r] = ss * inv_nc_m1;
        if (any_act) {
          const int lp = row_to_local[rel0 + r];
          if (lp >= 0) {
            double* __restrict__ row_u = U_blk + static_cast<size_t>(lp) * static_cast<size_t>(nc_pad);
            if (!(ss > 0.0) || !std::isfinite(ss)) {
              act_bad[lp] = 1;
            } else {
              act_bad[lp] = 0;
              const double inv_norm = 1.0 / std::sqrt(ss);
              for (int g = 0; g < nc; ++g) {
                row_u[g] *= inv_norm;
              }
              for (int p = 0; p < pad_rem; ++p) {
                row_u[nc + p] = 0.0;
              }
            }
          }
        }
      }
    }
  }
}

// Exact match for ArchR:::.getQuantiles(v) = trunc(rank(v)) / length(v)
static void compute_var_quantiles(const std::vector<double>& v, std::vector<double>& out_q) {
  const int n = static_cast<int>(v.size());
  out_q.assign(static_cast<size_t>(n), 0.0);
  if (n == 0) return;

  struct ValIdx {
    double val;
    int idx;
  };
  std::vector<ValIdx> vi(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    vi[static_cast<size_t>(i)] = {v[static_cast<size_t>(i)], i};
  }
  // R rank() places NaN/NA last (na.last = TRUE).
  std::sort(vi.begin(), vi.end(), [](const ValIdx& a, const ValIdx& b) {
    const bool an = std::isnan(a.val);
    const bool bn = std::isnan(b.val);
    if (an != bn) return !an;
    if (an) return a.idx < b.idx;
    return a.val < b.val;
  });

  const double inv_n = 1.0 / static_cast<double>(n);
  int i = 0;
  while (i < n) {
    if (std::isnan(vi[static_cast<size_t>(i)].val)) {
      // Each NaN/NA gets its unique rank (i + 1) just like R rank(na.last = TRUE)
      out_q[static_cast<size_t>(vi[static_cast<size_t>(i)].idx)] =
          static_cast<double>(i + 1) * inv_n;
      ++i;
      continue;
    }
    int j = i + 1;
    const double val_i = vi[static_cast<size_t>(i)].val;
    while (j < n && vi[static_cast<size_t>(j)].val == val_i) {
      ++j;
    }
    // Average 1-based rank over [i..j-1] is ((i + 1) + j) / 2.0
    const double avg_rank = 0.5 * static_cast<double>((i + 1) + j);
    const double q = std::trunc(avg_rank) * inv_n;
    for (int k = i; k < j; ++k) {
      out_q[static_cast<size_t>(vi[static_cast<size_t>(k)].idx)] = q;
    }
    i = j;
  }
}

// Op 4: Fused OpenMP AVX2+FMA chromosome-blocked L3-resident active-feature
// rowCor + rowVars + VarQ + TStat + Pval + BH-FDR.
// Uses precomputed rowMeans from Op 3 (1 pass over M instead of 2) and reuses
// small L3-resident per-chromosome U_a/U_b buffers (no 272-530 MB U_a allocation!).
SEXP az_archr_cor_and_stats(const Rcpp::List& args) {
  const bool prof_on = args.containsElementNamed("prof_on") ? Rcpp::as<bool>(args["prof_on"]) : false;
  auto clk_now = [&]() {
    return prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  };
  auto t_start = clk_now();

  SEXP mat_a_sexp = args["mat_atac"];
  SEXP mat_b_sexp = args["mat_rna"];
  if (TYPEOF(mat_a_sexp) != REALSXP || !Rf_isMatrix(mat_a_sexp) ||
      TYPEOF(mat_b_sexp) != REALSXP || !Rf_isMatrix(mat_b_sexp)) {
    Rcpp::stop("mat_atac and mat_rna must be double matrices");
  }
  const int nr_a = Rf_nrows(mat_a_sexp);
  const int nc = Rf_ncols(mat_a_sexp);
  const int nr_b = Rf_nrows(mat_b_sexp);
  if (Rf_ncols(mat_b_sexp) != nc) {
    Rcpp::stop("Columns of Matrix X and Y must be equal length!");
  }

  Rcpp::IntegerVector idx_a = Rcpp::as<Rcpp::IntegerVector>(args["idx_a"]);
  Rcpp::IntegerVector idx_b = Rcpp::as<Rcpp::IntegerVector>(args["idx_b"]);
  const int n_pairs = static_cast<int>(idx_a.size());
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const bool need_extra = args.containsElementNamed("need_extra") ? Rcpp::as<bool>(args["need_extra"]) : false;
  const int nth = archr_safe_threads(req_threads);

  const double* pre_mean_a = nullptr;
  const double* pre_mean_b = nullptr;
  if (args.containsElementNamed("mean_atac")) {
    SEXP ma = args["mean_atac"];
    if (TYPEOF(ma) == REALSXP && Rf_length(ma) == nr_a) pre_mean_a = REAL(ma);
  }
  if (args.containsElementNamed("mean_rna")) {
    SEXP mb = args["mean_rna"];
    if (TYPEOF(mb) == REALSXP && Rf_length(mb) == nr_b) pre_mean_b = REAL(mb);
  }

  const int* ia_p = INTEGER(idx_a);
  const int* ib_p = INTEGER(idx_b);
  const double* mat_a_p = REAL(mat_a_sexp);
  const double* mat_b_p = REAL(mat_b_sexp);

  for (int k = 0; k < n_pairs; ++k) {
    if (ia_p[k] < 1 || ia_p[k] > nr_a) Rcpp::stop("Idx X out of bounds");
    if (ib_p[k] < 1 || ib_p[k] > nr_b) Rcpp::stop("Idx Y out of bounds");
  }

  // Check if pairs are chromosome-contiguous (optional chr_blocks) so we can reuse L3-resident U buffers.
  bool use_chr_blocks = false;
  std::vector<int> blk_a_lo, blk_a_hi, blk_b_lo, blk_b_hi;
  std::vector<int> blk_p_lo, blk_p_hi;
  if (args.containsElementNamed("chr_a_lo") && !Rf_isNull(args["chr_a_lo"])) {
    Rcpp::IntegerVector ca_lo = Rcpp::as<Rcpp::IntegerVector>(args["chr_a_lo"]);
    Rcpp::IntegerVector ca_hi = Rcpp::as<Rcpp::IntegerVector>(args["chr_a_hi"]);
    Rcpp::IntegerVector cb_lo = Rcpp::as<Rcpp::IntegerVector>(args["chr_b_lo"]);
    Rcpp::IntegerVector cb_hi = Rcpp::as<Rcpp::IntegerVector>(args["chr_b_hi"]);
    const int nb = static_cast<int>(ca_lo.size());
    if (nb > 0 && cb_lo.size() == nb && ca_hi.size() == nb && cb_hi.size() == nb) {
      blk_a_lo.assign(ca_lo.begin(), ca_lo.end());
      blk_a_hi.assign(ca_hi.begin(), ca_hi.end());
      blk_b_lo.assign(cb_lo.begin(), cb_lo.end());
      blk_b_hi.assign(cb_hi.begin(), cb_hi.end());
      // Map each pair to its block and verify contiguity of pair ranges
      blk_p_lo.assign(static_cast<size_t>(nb), 0);
      blk_p_hi.assign(static_cast<size_t>(nb), 0);
      std::vector<int> b_to_blk(static_cast<size_t>(nr_b), -1);
      for (int bi = 0; bi < nb; ++bi) {
        for (int r = blk_b_lo[static_cast<size_t>(bi)]; r < blk_b_hi[static_cast<size_t>(bi)]; ++r) {
          b_to_blk[static_cast<size_t>(r)] = bi;
        }
      }
      // Verify pairs fall cleanly into monotonically ordered blocks with A in [a_lo, a_hi)
      bool ok_blocks = true;
      int cur_blk = -1;
      std::vector<uint8_t> seen_blk(static_cast<size_t>(nb), 0);
      for (int k = 0; k < n_pairs; ++k) {
        const int b = ib_p[k] - 1;
        const int a = ia_p[k] - 1;
        const int bi = b_to_blk[static_cast<size_t>(b)];
        if (bi < 0 || a < blk_a_lo[static_cast<size_t>(bi)] || a >= blk_a_hi[static_cast<size_t>(bi)]) {
          ok_blocks = false;
          break;
        }
        if (bi != cur_blk) {
          if (seen_blk[static_cast<size_t>(bi)]) {
            ok_blocks = false;
            break;
          }
          seen_blk[static_cast<size_t>(bi)] = 1;
          blk_p_lo[static_cast<size_t>(bi)] = k;
          cur_blk = bi;
        }
        blk_p_hi[static_cast<size_t>(bi)] = k + 1;
      }
      use_chr_blocks = ok_blocks;
    }
  }

  const int nc_pad = (nc + 3) & ~3;
  std::vector<double> var_a(static_cast<size_t>(nr_a), 0.0);
  std::vector<double> var_b(static_cast<size_t>(nr_b), 0.0);

  bool use_avx2 = false;
#if defined(__GNUC__) && defined(__x86_64__)
  use_avx2 = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
#endif

  // Compute correlations & pvals into C++ vectors first (zero R allocations inside heavy loop)
  std::vector<double> cor_vec(static_cast<size_t>(n_pairs));
  std::vector<double> pval_vec(static_cast<size_t>(n_pairs));
  std::vector<double> tstat_vec;
  if (need_extra) tstat_vec.resize(static_cast<size_t>(n_pairs));

  const double df = static_cast<double>(nc - 2);
  const double inv_df = (df > 0.0) ? (1.0 / df) : std::numeric_limits<double>::quiet_NaN();
  const double qnan = std::numeric_limits<double>::quiet_NaN();

  double t_prep = 0.0;
  double t_dot = 0.0;

  auto run_block_dots = [&](int k_lo, int k_hi,
                            int a_base, int b_base,
                            const int* a_to_local, const int* b_to_local,
                            const double* ua_p, const double* ub_p,
                            const uint8_t* bad_a, const uint8_t* bad_b) {
    if (k_lo >= k_hi) return;
    // Build gene runs within [k_lo, k_hi) for 1x4 register-blocked AVX2+FMA dots
    std::vector<int> run_starts;
    run_starts.reserve(static_cast<size_t>((k_hi - k_lo) / 8 + 16));
    run_starts.push_back(k_lo);
    for (int k = k_lo + 1; k < k_hi; ++k) {
      if (ib_p[k] != ib_p[k - 1]) run_starts.push_back(k);
    }
    run_starts.push_back(k_hi);
    const int n_runs = static_cast<int>(run_starts.size()) - 1;

    #pragma omp parallel for schedule(dynamic, 16) num_threads(nth) if(nth > 1 && (k_hi - k_lo) >= 2048)
    for (int ri = 0; ri < n_runs; ++ri) {
      const int rs = run_starts[static_cast<size_t>(ri)];
      const int re = run_starts[static_cast<size_t>(ri) + 1];
      const int b = ib_p[rs] - 1;
      const int bb = b_to_local[b - b_base];
      if (bad_b[bb]) {
        for (int k = rs; k < re; ++k) {
          cor_vec[static_cast<size_t>(k)] = qnan;
          pval_vec[static_cast<size_t>(k)] = qnan;
          if (need_extra) tstat_vec[static_cast<size_t>(k)] = qnan;
        }
        continue;
      }
      const double* pb = ub_p + static_cast<size_t>(bb) * static_cast<size_t>(nc_pad);
      int k = rs;
#if defined(__GNUC__) && defined(__x86_64__)
      if (use_avx2) {
        for (; k + 4 <= re; k += 4) {
          const int aa0 = a_to_local[(ia_p[k] - 1) - a_base];
          const int aa1 = a_to_local[(ia_p[k + 1] - 1) - a_base];
          const int aa2 = a_to_local[(ia_p[k + 2] - 1) - a_base];
          const int aa3 = a_to_local[(ia_p[k + 3] - 1) - a_base];
          if (bad_a[aa0] || bad_a[aa1] || bad_a[aa2] || bad_a[aa3]) {
            for (int m = 0; m < 4; ++m) {
              const int kk = k + m;
              const int aam = a_to_local[(ia_p[kk] - 1) - a_base];
              if (bad_a[aam]) {
                cor_vec[static_cast<size_t>(kk)] = qnan;
                pval_vec[static_cast<size_t>(kk)] = qnan;
                if (need_extra) tstat_vec[static_cast<size_t>(kk)] = qnan;
              } else {
                const double r = dot_avx2_fma(ua_p + static_cast<size_t>(aam) * static_cast<size_t>(nc_pad), pb, nc_pad);
                cor_vec[static_cast<size_t>(kk)] = r;
                if (!std::isfinite(r) || !(df > 0.0)) {
                  pval_vec[static_cast<size_t>(kk)] = qnan;
                  if (need_extra) tstat_vec[static_cast<size_t>(kk)] = qnan;
                } else {
                  const double ts = r / std::sqrt(std::max(1.0 - r * r, 1e-17) * inv_df);
                  if (need_extra) tstat_vec[static_cast<size_t>(kk)] = ts;
                  pval_vec[static_cast<size_t>(kk)] = 2.0 * Rf_pt(-std::fabs(ts), df, 1, 0);
                }
              }
            }
          } else {
            double r0, r1, r2, r3;
            dot4_avx2_fma(
              pb,
              ua_p + static_cast<size_t>(aa0) * static_cast<size_t>(nc_pad),
              ua_p + static_cast<size_t>(aa1) * static_cast<size_t>(nc_pad),
              ua_p + static_cast<size_t>(aa2) * static_cast<size_t>(nc_pad),
              ua_p + static_cast<size_t>(aa3) * static_cast<size_t>(nc_pad),
              nc_pad, r0, r1, r2, r3
            );
            const double rs4[4] = {r0, r1, r2, r3};
            for (int m = 0; m < 4; ++m) {
              const int kk = k + m;
              const double r = rs4[m];
              cor_vec[static_cast<size_t>(kk)] = r;
              if (!std::isfinite(r) || !(df > 0.0)) {
                pval_vec[static_cast<size_t>(kk)] = qnan;
                if (need_extra) tstat_vec[static_cast<size_t>(kk)] = qnan;
              } else {
                const double ts = r / std::sqrt(std::max(1.0 - r * r, 1e-17) * inv_df);
                if (need_extra) tstat_vec[static_cast<size_t>(kk)] = ts;
                pval_vec[static_cast<size_t>(kk)] = 2.0 * Rf_pt(-std::fabs(ts), df, 1, 0);
              }
            }
          }
        }
      }
#endif
      for (; k < re; ++k) {
        const int aa = a_to_local[(ia_p[k] - 1) - a_base];
        if (bad_a[aa]) {
          cor_vec[static_cast<size_t>(k)] = qnan;
          pval_vec[static_cast<size_t>(k)] = qnan;
          if (need_extra) tstat_vec[static_cast<size_t>(k)] = qnan;
          continue;
        }
        const double* pa = ua_p + static_cast<size_t>(aa) * static_cast<size_t>(nc_pad);
        double r;
#if defined(__GNUC__) && defined(__x86_64__)
        r = use_avx2 ? dot_avx2_fma(pa, pb, nc_pad) : dot_scalar(pa, pb, nc_pad);
#else
        r = dot_scalar(pa, pb, nc_pad);
#endif
        cor_vec[static_cast<size_t>(k)] = r;
        if (!std::isfinite(r) || !(df > 0.0)) {
          pval_vec[static_cast<size_t>(k)] = qnan;
          if (need_extra) tstat_vec[static_cast<size_t>(k)] = qnan;
        } else {
          const double ts = r / std::sqrt(std::max(1.0 - r * r, 1e-17) * inv_df);
          if (need_extra) tstat_vec[static_cast<size_t>(k)] = ts;
          pval_vec[static_cast<size_t>(k)] = 2.0 * Rf_pt(-std::fabs(ts), df, 1, 0);
        }
      }
    }
  };

  if (use_chr_blocks) {
    const int nb = static_cast<int>(blk_a_lo.size());
    std::vector<uint8_t> covered_a(static_cast<size_t>(nr_a), 0);
    std::vector<uint8_t> covered_b(static_cast<size_t>(nr_b), 0);
    std::vector<int> a_to_local;
    std::vector<int> b_to_local;
    std::vector<double> U_a_blk;
    std::vector<double> U_b_blk;
    std::vector<uint8_t> bad_a_blk;
    std::vector<uint8_t> bad_b_blk;

    for (int bi = 0; bi < nb; ++bi) {
      const int alo = blk_a_lo[static_cast<size_t>(bi)];
      const int ahi = blk_a_hi[static_cast<size_t>(bi)];
      const int blo = blk_b_lo[static_cast<size_t>(bi)];
      const int bhi = blk_b_hi[static_cast<size_t>(bi)];
      const int plo = blk_p_lo[static_cast<size_t>(bi)];
      const int phi = blk_p_hi[static_cast<size_t>(bi)];

      for (int r = alo; r < ahi; ++r) covered_a[static_cast<size_t>(r)] = 1;
      for (int r = blo; r < bhi; ++r) covered_b[static_cast<size_t>(r)] = 1;

      auto tp0 = clk_now();
      if (plo >= phi) {
        // No pairs on this chr: still compute exact rowVars
        prep_range_rows(mat_a_p, nr_a, nc, nc_pad, alo, ahi, pre_mean_a, nullptr, var_a.data(), nullptr, nullptr, nth);
        prep_range_rows(mat_b_p, nr_b, nc, nc_pad, blo, bhi, pre_mean_b, nullptr, var_b.data(), nullptr, nullptr, nth);
        if (prof_on) t_prep += std::chrono::duration<double>(clk_now() - tp0).count();
        continue;
      }

      a_to_local.assign(static_cast<size_t>(ahi - alo), -1);
      b_to_local.assign(static_cast<size_t>(bhi - blo), -1);
      int n_act_a = 0, n_act_b = 0;
      for (int k = plo; k < phi; ++k) {
        const int la = (ia_p[k] - 1) - alo;
        const int lb = (ib_p[k] - 1) - blo;
        if (a_to_local[static_cast<size_t>(la)] < 0) a_to_local[static_cast<size_t>(la)] = n_act_a++;
        if (b_to_local[static_cast<size_t>(lb)] < 0) b_to_local[static_cast<size_t>(lb)] = n_act_b++;
      }

      const size_t need_ua = static_cast<size_t>(n_act_a) * static_cast<size_t>(nc_pad);
      const size_t need_ub = static_cast<size_t>(n_act_b) * static_cast<size_t>(nc_pad);
      if (U_a_blk.size() < need_ua) U_a_blk.resize(need_ua);
      if (U_b_blk.size() < need_ub) U_b_blk.resize(need_ub);
      if (bad_a_blk.size() < static_cast<size_t>(n_act_a)) bad_a_blk.resize(static_cast<size_t>(n_act_a));
      if (bad_b_blk.size() < static_cast<size_t>(n_act_b)) bad_b_blk.resize(static_cast<size_t>(n_act_b));

      prep_range_rows(mat_a_p, nr_a, nc, nc_pad, alo, ahi, pre_mean_a, a_to_local.data(),
                      var_a.data(), U_a_blk.data(), bad_a_blk.data(), nth);
      prep_range_rows(mat_b_p, nr_b, nc, nc_pad, blo, bhi, pre_mean_b, b_to_local.data(),
                      var_b.data(), U_b_blk.data(), bad_b_blk.data(), nth);
      auto tp1 = clk_now();
      if (prof_on) t_prep += std::chrono::duration<double>(tp1 - tp0).count();

      run_block_dots(plo, phi, alo, blo, a_to_local.data(), b_to_local.data(),
                     U_a_blk.data(), U_b_blk.data(), bad_a_blk.data(), bad_b_blk.data());
      if (prof_on) t_dot += std::chrono::duration<double>(clk_now() - tp1).count();
    }

    // Compute rowVars for any uncovered rows (chromosomes present in only one modality)
    auto cover_missing = [&](const double* M, int nr, const double* pm,
                             const std::vector<uint8_t>& cov, double* rv) {
      int r = 0;
      while (r < nr) {
        if (cov[static_cast<size_t>(r)]) {
          ++r;
          continue;
        }
        int r1 = r + 1;
        while (r1 < nr && !cov[static_cast<size_t>(r1)]) ++r1;
        prep_range_rows(M, nr, nc, nc_pad, r, r1, pm, nullptr, rv, nullptr, nullptr, nth);
        r = r1;
      }
    };
    cover_missing(mat_a_p, nr_a, pre_mean_a, covered_a, var_a.data());
    cover_missing(mat_b_p, nr_b, pre_mean_b, covered_b, var_b.data());
  } else {
    // General fallback for non-contiguous chromosome ordering
    auto tp0 = clk_now();
    std::vector<int> row_to_act_a(static_cast<size_t>(nr_a), -1);
    std::vector<int> row_to_act_b(static_cast<size_t>(nr_b), -1);
    int n_act_a = 0, n_act_b = 0;
    for (int k = 0; k < n_pairs; ++k) {
      const int a = ia_p[k] - 1;
      const int b = ib_p[k] - 1;
      if (row_to_act_a[static_cast<size_t>(a)] < 0) row_to_act_a[static_cast<size_t>(a)] = n_act_a++;
      if (row_to_act_b[static_cast<size_t>(b)] < 0) row_to_act_b[static_cast<size_t>(b)] = n_act_b++;
    }
    std::vector<double> U_a(static_cast<size_t>(n_act_a) * static_cast<size_t>(nc_pad));
    std::vector<double> U_b(static_cast<size_t>(n_act_b) * static_cast<size_t>(nc_pad));
    std::vector<uint8_t> bad_a(static_cast<size_t>(n_act_a), 0);
    std::vector<uint8_t> bad_b(static_cast<size_t>(n_act_b), 0);
    prep_range_rows(mat_a_p, nr_a, nc, nc_pad, 0, nr_a, pre_mean_a, row_to_act_a.data(),
                    var_a.data(), U_a.data(), bad_a.data(), nth);
    prep_range_rows(mat_b_p, nr_b, nc, nc_pad, 0, nr_b, pre_mean_b, row_to_act_b.data(),
                    var_b.data(), U_b.data(), bad_b.data(), nth);
    auto tp1 = clk_now();
    if (prof_on) t_prep += std::chrono::duration<double>(tp1 - tp0).count();
    run_block_dots(0, n_pairs, 0, 0, row_to_act_a.data(), row_to_act_b.data(),
                   U_a.data(), U_b.data(), bad_a.data(), bad_b.data());
    if (prof_on) t_dot += std::chrono::duration<double>(clk_now() - tp1).count();
  }

  auto tv0 = clk_now();
  std::vector<double> varq_a, varq_b;
  compute_var_quantiles(var_a, varq_a);
  compute_var_quantiles(var_b, varq_b);
  auto tv1 = clk_now();

  // Exact Benjamini-Hochberg FDR matching stats::p.adjust(pval, method = "fdr")
  std::vector<double> fdr_vec(static_cast<size_t>(n_pairs));
  struct PIdx {
    double p;
    int idx;
  };
  std::vector<PIdx> finite_p;
  finite_p.reserve(static_cast<size_t>(n_pairs));
  for (int k = 0; k < n_pairs; ++k) {
    const double pv = pval_vec[static_cast<size_t>(k)];
    if (std::isnan(pv)) {
      fdr_vec[static_cast<size_t>(k)] = pv;
    } else {
      finite_p.push_back({pv, k});
    }
  }
  const int n_valid = static_cast<int>(finite_p.size());
  if (n_valid > 0) {
    std::sort(finite_p.begin(), finite_p.end(), [](const PIdx& x, const PIdx& y) {
      if (x.p != y.p) return x.p > y.p;
      return x.idx < y.idx;
    });
    const double dn = static_cast<double>(n_valid);
    double run_min = 1.0;
    for (int i = 0; i < n_valid; ++i) {
      const double rank_top = static_cast<double>(n_valid - i);
      const double adj = (dn / rank_top) * finite_p[static_cast<size_t>(i)].p;
      if (adj < run_min) run_min = adj;
      fdr_vec[static_cast<size_t>(finite_p[static_cast<size_t>(i)].idx)] = run_min;
    }
  }
  auto tv2 = clk_now();

  // Allocate final R return vectors at the very end
  Rcpp::NumericVector out_cor(n_pairs);
  Rcpp::NumericVector out_fdr(n_pairs);
  Rcpp::NumericVector out_vqa(n_pairs);
  Rcpp::NumericVector out_vqb(n_pairs);
  if (n_pairs > 0) {
    std::memcpy(REAL(out_cor), cor_vec.data(), static_cast<size_t>(n_pairs) * sizeof(double));
    std::memcpy(REAL(out_fdr), fdr_vec.data(), static_cast<size_t>(n_pairs) * sizeof(double));
    double* vqa_p = REAL(out_vqa);
    double* vqb_p = REAL(out_vqb);
    for (int k = 0; k < n_pairs; ++k) {
      vqa_p[k] = varq_a[static_cast<size_t>(ia_p[k] - 1)];
      vqb_p[k] = varq_b[static_cast<size_t>(ib_p[k] - 1)];
    }
  }

  if (prof_on) {
    auto tv3 = clk_now();
    REprintf("[subprofile]   cor_prep=%.4fs dot+pt=%.4fs varq=%.4fs fdr=%.4fs r_alloc=%.4fs (chr_blk=%d)\n",
             t_prep, t_dot,
             std::chrono::duration<double>(tv1 - tv0).count(),
             std::chrono::duration<double>(tv2 - tv1).count(),
             std::chrono::duration<double>(tv3 - tv2).count(),
             use_chr_blocks ? 1 : 0);
  }

  if (need_extra) {
    Rcpp::NumericVector out_tstat(n_pairs);
    Rcpp::NumericVector out_pval(n_pairs);
    if (n_pairs > 0) {
      std::memcpy(REAL(out_tstat), tstat_vec.data(), static_cast<size_t>(n_pairs) * sizeof(double));
      std::memcpy(REAL(out_pval), pval_vec.data(), static_cast<size_t>(n_pairs) * sizeof(double));
    }
    return Rcpp::List::create(
      Rcpp::Named("Correlation") = out_cor,
      Rcpp::Named("TStat") = out_tstat,
      Rcpp::Named("Pval") = out_pval,
      Rcpp::Named("FDR") = out_fdr,
      Rcpp::Named("VarQATAC") = out_vqa,
      Rcpp::Named("VarQRNA") = out_vqb
    );
  }

  return Rcpp::List::create(
    Rcpp::Named("Correlation") = out_cor,
    Rcpp::Named("FDR") = out_fdr,
    Rcpp::Named("VarQATAC") = out_vqa,
    Rcpp::Named("VarQRNA") = out_vqb
  );
}

// Fast C++ helper: allocate zero-initialized n_feat x n_groups ALTREP external-memory
// double matrix with rownames "f1".."fN" and optional colnames (zero R GC triggers!).
SEXP az_archr_alloc_group_mat(const Rcpp::List& args) {
  const int n_feat = Rcpp::as<int>(args["n_feat"]);
  const int n_groups = Rcpp::as<int>(args["n_groups"]);
  SEXP col_names = args["col_names"];

  SEXP mat = PROTECT(az_make_ext_real_matrix(n_feat, n_groups, true));

  SEXP rn = PROTECT(Rf_allocVector(STRSXP, n_feat));
  char buf[32];
  buf[0] = 'f';
  for (int i = 0; i < n_feat; ++i) {
    int v = i + 1;
    char tmp[16];
    int len = 0;
    while (v > 0) {
      tmp[len++] = static_cast<char>('0' + (v % 10));
      v /= 10;
    }
    for (int j = 0; j < len; ++j) {
      buf[1 + j] = tmp[len - 1 - j];
    }
    SET_STRING_ELT(rn, i, Rf_mkCharLen(buf, 1 + len));
  }

  SEXP dn = PROTECT(Rf_allocVector(VECSXP, 2));
  SET_VECTOR_ELT(dn, 0, rn);
  SET_VECTOR_ELT(dn, 1, Rf_isNull(col_names) ? R_NilValue : Rf_duplicate(col_names));
  Rf_setAttrib(mat, R_DimNamesSymbol, dn);

  UNPROTECT(3);
  return mat;
}

#ifndef _WIN32
// Fast SSE2 4-byte and 8-byte HDF5 unshuffle kernels (exact byte-plane transpose).
static inline void unshuffle_4byte(const uint8_t* __restrict__ src,
                                   uint8_t* __restrict__ dst,
                                   size_t n_elem) {
  const uint8_t* p0 = src;
  const uint8_t* p1 = src + n_elem;
  const uint8_t* p2 = src + 2 * n_elem;
  const uint8_t* p3 = src + 3 * n_elem;
  size_t i = 0;
#if defined(__SSE2__) || defined(__x86_64__)
  for (; i + 16 <= n_elem; i += 16) {
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
    const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
    const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
    const __m128i t01_lo = _mm_unpacklo_epi8(b0, b1);
    const __m128i t01_hi = _mm_unpackhi_epi8(b0, b1);
    const __m128i t23_lo = _mm_unpacklo_epi8(b2, b3);
    const __m128i t23_hi = _mm_unpackhi_epi8(b2, b3);
    uint8_t* d = dst + 4 * i;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 0), _mm_unpacklo_epi16(t01_lo, t23_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), _mm_unpackhi_epi16(t01_lo, t23_lo));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), _mm_unpacklo_epi16(t01_hi, t23_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 48), _mm_unpackhi_epi16(t01_hi, t23_hi));
  }
#endif
  for (; i < n_elem; ++i) {
    dst[4 * i + 0] = p0[i];
    dst[4 * i + 1] = p1[i];
    dst[4 * i + 2] = p2[i];
    dst[4 * i + 3] = p3[i];
  }
}

static inline void unshuffle_8byte(const uint8_t* __restrict__ src,
                                   uint8_t* __restrict__ dst,
                                   size_t n_elem) {
  const uint8_t* p0 = src;
  const uint8_t* p1 = src + n_elem;
  const uint8_t* p2 = src + 2 * n_elem;
  const uint8_t* p3 = src + 3 * n_elem;
  const uint8_t* p4 = src + 4 * n_elem;
  const uint8_t* p5 = src + 5 * n_elem;
  const uint8_t* p6 = src + 6 * n_elem;
  const uint8_t* p7 = src + 7 * n_elem;
  size_t i = 0;
#if defined(__SSE2__) || defined(__x86_64__)
  for (; i + 16 <= n_elem; i += 16) {
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
    const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
    const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
    const __m128i b4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p4 + i));
    const __m128i b5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p5 + i));
    const __m128i b6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p6 + i));
    const __m128i b7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p7 + i));

    const __m128i t01_lo = _mm_unpacklo_epi8(b0, b1);
    const __m128i t01_hi = _mm_unpackhi_epi8(b0, b1);
    const __m128i t23_lo = _mm_unpacklo_epi8(b2, b3);
    const __m128i t23_hi = _mm_unpackhi_epi8(b2, b3);
    const __m128i t45_lo = _mm_unpacklo_epi8(b4, b5);
    const __m128i t45_hi = _mm_unpackhi_epi8(b4, b5);
    const __m128i t67_lo = _mm_unpacklo_epi8(b6, b7);
    const __m128i t67_hi = _mm_unpackhi_epi8(b6, b7);

    const __m128i q0_03 = _mm_unpacklo_epi16(t01_lo, t23_lo);
    const __m128i q0_47 = _mm_unpackhi_epi16(t01_lo, t23_lo);
    const __m128i q1_03 = _mm_unpacklo_epi16(t45_lo, t67_lo);
    const __m128i q1_47 = _mm_unpackhi_epi16(t45_lo, t67_lo);

    const __m128i q0_8B = _mm_unpacklo_epi16(t01_hi, t23_hi);
    const __m128i q0_CF = _mm_unpackhi_epi16(t01_hi, t23_hi);
    const __m128i q1_8B = _mm_unpacklo_epi16(t45_hi, t67_hi);
    const __m128i q1_CF = _mm_unpackhi_epi16(t45_hi, t67_hi);

    uint8_t* d = dst + 8 * i;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 0), _mm_unpacklo_epi32(q0_03, q1_03));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), _mm_unpackhi_epi32(q0_03, q1_03));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), _mm_unpacklo_epi32(q0_47, q1_47));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 48), _mm_unpackhi_epi32(q0_47, q1_47));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 64), _mm_unpacklo_epi32(q0_8B, q1_8B));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 80), _mm_unpackhi_epi32(q0_8B, q1_8B));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 96), _mm_unpacklo_epi32(q0_CF, q1_CF));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 112), _mm_unpackhi_epi32(q0_CF, q1_CF));
  }
#endif
  for (; i < n_elem; ++i) {
    dst[8 * i + 0] = p0[i];
    dst[8 * i + 1] = p1[i];
    dst[8 * i + 2] = p2[i];
    dst[8 * i + 3] = p3[i];
    dst[8 * i + 4] = p4[i];
    dst[8 * i + 5] = p5[i];
    dst[8 * i + 6] = p6[i];
    dst[8 * i + 7] = p7[i];
  }
}

static bool pread_all(int fd, void* buf, size_t n, uint64_t offset) {
  uint8_t* p = static_cast<uint8_t*>(buf);
  size_t rem = n;
  off_t off = static_cast<off_t>(offset);
  while (rem > 0) {
    ssize_t r = ::pread(fd, p, rem, off);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    p += static_cast<size_t>(r);
    rem -= static_cast<size_t>(r);
    off += r;
  }
  return true;
}

struct H5ChunkDesc {
  uint64_t coord = 0;
  uint64_t addr = 0;
  uint64_t nbytes = 0;
  unsigned filter_mask = 0;
};

struct H5DatasetPlan {
  bool direct_ok = false;
  bool is_contiguous = false;
  bool has_deflate = false;
  bool has_shuffle = false;
  unsigned deflate_bit = 0;
  unsigned shuffle_bit = 0;
  size_t elem_size = 0;
  size_t n_elems = 0;
  size_t chunk_elems = 0;
  uint64_t contig_addr = 0;
  uint64_t total_disk_bytes = 0;
  std::vector<H5ChunkDesc> chunks;
};

// Dynamic libhdf5 + zlib API resolved from already-loaded rhdf5.so / libz.so.1.
struct H5Api {
  using hid_t = int64_t;
  using herr_t = int;
  using htri_t = int;
  using hsize_t = uint64_t;
  using hssize_t = int64_t;

  bool initialized = false;
  bool available = false;
  bool direct_io_available = false;
  hid_t t_native_int = 0;
  hid_t t_native_double = 0;

  herr_t (*H5open_fn)() = nullptr;
  herr_t (*H5get_libversion_fn)(unsigned*, unsigned*, unsigned*) = nullptr;
  hid_t (*H5Fopen_fn)(const char*, unsigned, hid_t) = nullptr;
  herr_t (*H5Fclose_fn)(hid_t) = nullptr;
  htri_t (*H5Lexists_fn)(hid_t, const char*, hid_t) = nullptr;
  hid_t (*H5Dopen2_fn)(hid_t, const char*, hid_t) = nullptr;
  herr_t (*H5Dclose_fn)(hid_t) = nullptr;
  hid_t (*H5Dget_space_fn)(hid_t) = nullptr;
  herr_t (*H5Sclose_fn)(hid_t) = nullptr;
  hssize_t (*H5Sget_simple_extent_npoints_fn)(hid_t) = nullptr;
  int (*H5Sget_simple_extent_ndims_fn)(hid_t) = nullptr;
  herr_t (*H5Dread_fn)(hid_t, hid_t, hid_t, hid_t, hid_t, void*) = nullptr;

  // Optional direct chunk / contiguous I/O symbols
  hid_t (*H5Dget_create_plist_fn)(hid_t) = nullptr;
  herr_t (*H5Pclose_fn)(hid_t) = nullptr;
  int (*H5Pget_layout_fn)(hid_t) = nullptr;
  int (*H5Pget_chunk_fn)(hid_t, int, hsize_t*) = nullptr;
  int (*H5Pget_nfilters_fn)(hid_t) = nullptr;
  int (*H5Pget_filter2_fn)(hid_t, unsigned, unsigned*, size_t*, unsigned*, size_t, char*, unsigned*) = nullptr;
  uint64_t (*H5Dget_offset_fn)(hid_t) = nullptr;
  herr_t (*H5Dget_num_chunks_fn)(hid_t, hid_t, hsize_t*) = nullptr;
  herr_t (*H5Dget_chunk_info_fn)(hid_t, hid_t, hsize_t, hsize_t*, unsigned*, uint64_t*, hsize_t*) = nullptr;
  hid_t (*H5Dget_type_fn)(hid_t) = nullptr;
  herr_t (*H5Tclose_fn)(hid_t) = nullptr;
  htri_t (*H5Tequal_fn)(hid_t, hid_t) = nullptr;
  int (*uncompress_fn)(unsigned char*, unsigned long*, const unsigned char*, unsigned long) = nullptr;

  bool init(const char* rhdf5_so_path) {
    if (initialized) return available;
    initialized = true;
    available = false;
    direct_io_available = false;

    void* handle = nullptr;
    if (rhdf5_so_path && rhdf5_so_path[0] != '\0') {
      handle = dlopen(rhdf5_so_path, RTLD_LAZY | RTLD_NOLOAD);
      if (!handle) {
        handle = dlopen(rhdf5_so_path, RTLD_LAZY);
      }
    }
    if (!handle) {
      handle = RTLD_DEFAULT;
    }

    auto load_sym = [&](const char* name) -> void* {
      void* p = dlsym(handle, name);
      if (!p && handle != RTLD_DEFAULT) {
        p = dlsym(RTLD_DEFAULT, name);
      }
      return p;
    };

    H5open_fn = reinterpret_cast<herr_t (*)()>(load_sym("H5open"));
    H5get_libversion_fn = reinterpret_cast<herr_t (*)(unsigned*, unsigned*, unsigned*)>(load_sym("H5get_libversion"));
    H5Fopen_fn = reinterpret_cast<hid_t (*)(const char*, unsigned, hid_t)>(load_sym("H5Fopen"));
    H5Fclose_fn = reinterpret_cast<herr_t (*)(hid_t)>(load_sym("H5Fclose"));
    H5Lexists_fn = reinterpret_cast<htri_t (*)(hid_t, const char*, hid_t)>(load_sym("H5Lexists"));
    H5Dopen2_fn = reinterpret_cast<hid_t (*)(hid_t, const char*, hid_t)>(load_sym("H5Dopen2"));
    H5Dclose_fn = reinterpret_cast<herr_t (*)(hid_t)>(load_sym("H5Dclose"));
    H5Dget_space_fn = reinterpret_cast<hid_t (*)(hid_t)>(load_sym("H5Dget_space"));
    H5Sclose_fn = reinterpret_cast<herr_t (*)(hid_t)>(load_sym("H5Sclose"));
    H5Sget_simple_extent_npoints_fn = reinterpret_cast<hssize_t (*)(hid_t)>(load_sym("H5Sget_simple_extent_npoints"));
    H5Sget_simple_extent_ndims_fn = reinterpret_cast<int (*)(hid_t)>(load_sym("H5Sget_simple_extent_ndims"));
    H5Dread_fn = reinterpret_cast<herr_t (*)(hid_t, hid_t, hid_t, hid_t, hid_t, void*)>(load_sym("H5Dread"));
    auto* p_int = reinterpret_cast<const hid_t*>(load_sym("H5T_NATIVE_INT_g"));
    auto* p_dbl = reinterpret_cast<const hid_t*>(load_sym("H5T_NATIVE_DOUBLE_g"));

    if (!H5open_fn || !H5get_libversion_fn || !H5Fopen_fn || !H5Fclose_fn ||
        !H5Lexists_fn || !H5Dopen2_fn || !H5Dclose_fn || !H5Dget_space_fn ||
        !H5Sclose_fn || !H5Sget_simple_extent_npoints_fn || !H5Dread_fn ||
        !p_int || !p_dbl) {
      return false;
    }

    unsigned maj = 0, min = 0, rel = 0;
    if (H5get_libversion_fn(&maj, &min, &rel) < 0) return false;
    if (maj == 1 && min < 10) return false;

    H5open_fn();
    t_native_int = *p_int;
    t_native_double = *p_dbl;
    if (t_native_int <= 0 || t_native_double <= 0) return false;

    // Resolve optional direct chunk I/O + zlib symbols
    H5Dget_create_plist_fn = reinterpret_cast<hid_t (*)(hid_t)>(load_sym("H5Dget_create_plist"));
    H5Pclose_fn = reinterpret_cast<herr_t (*)(hid_t)>(load_sym("H5Pclose"));
    H5Pget_layout_fn = reinterpret_cast<int (*)(hid_t)>(load_sym("H5Pget_layout"));
    H5Pget_chunk_fn = reinterpret_cast<int (*)(hid_t, int, hsize_t*)>(load_sym("H5Pget_chunk"));
    H5Pget_nfilters_fn = reinterpret_cast<int (*)(hid_t)>(load_sym("H5Pget_nfilters"));
    H5Pget_filter2_fn = reinterpret_cast<int (*)(hid_t, unsigned, unsigned*, size_t*, unsigned*, size_t, char*, unsigned*)>(load_sym("H5Pget_filter2"));
    H5Dget_offset_fn = reinterpret_cast<uint64_t (*)(hid_t)>(load_sym("H5Dget_offset"));
    H5Dget_num_chunks_fn = reinterpret_cast<herr_t (*)(hid_t, hid_t, hsize_t*)>(load_sym("H5Dget_num_chunks"));
    H5Dget_chunk_info_fn = reinterpret_cast<herr_t (*)(hid_t, hid_t, hsize_t, hsize_t*, unsigned*, uint64_t*, hsize_t*)>(load_sym("H5Dget_chunk_info"));
    H5Dget_type_fn = reinterpret_cast<hid_t (*)(hid_t)>(load_sym("H5Dget_type"));
    H5Tclose_fn = reinterpret_cast<herr_t (*)(hid_t)>(load_sym("H5Tclose"));
    H5Tequal_fn = reinterpret_cast<htri_t (*)(hid_t, hid_t)>(load_sym("H5Tequal"));

    uncompress_fn = reinterpret_cast<int (*)(unsigned char*, unsigned long*, const unsigned char*, unsigned long)>(load_sym("uncompress"));
    if (!uncompress_fn) {
      void* zh = dlopen("libz.so.1", RTLD_LAZY | RTLD_NOLOAD);
      if (!zh) zh = dlopen("libz.so.1", RTLD_LAZY);
      if (!zh) zh = dlopen("libz.so", RTLD_LAZY);
      if (zh) {
        uncompress_fn = reinterpret_cast<int (*)(unsigned char*, unsigned long*, const unsigned char*, unsigned long)>(dlsym(zh, "uncompress"));
      }
    }

    direct_io_available = (
      H5Sget_simple_extent_ndims_fn && H5Dget_create_plist_fn && H5Pclose_fn &&
      H5Pget_layout_fn && H5Pget_chunk_fn && H5Pget_nfilters_fn && H5Pget_filter2_fn &&
      H5Dget_offset_fn && H5Dget_num_chunks_fn && H5Dget_chunk_info_fn &&
      H5Dget_type_fn && H5Tclose_fn && H5Tequal_fn && uncompress_fn
    );

    available = true;
    return true;
  }

  H5DatasetPlan inspect_dataset(hid_t fid, const std::string& path, hid_t expected_type, size_t elem_size) const {
    H5DatasetPlan plan;
    plan.elem_size = elem_size;
    if (!direct_io_available) return plan;

    hid_t did = H5Dopen2_fn(fid, path.c_str(), 0);
    if (did < 0) return plan;

    hid_t tid = H5Dget_type_fn(did);
    bool type_ok = (tid >= 0 && H5Tequal_fn(tid, expected_type) > 0);
    if (tid >= 0) H5Tclose_fn(tid);
    if (!type_ok) {
      H5Dclose_fn(did);
      return plan;
    }

    hid_t sid = H5Dget_space_fn(did);
    if (sid < 0) {
      H5Dclose_fn(did);
      return plan;
    }
    const int ndims = H5Sget_simple_extent_ndims_fn(sid);
    const hssize_t npts = H5Sget_simple_extent_npoints_fn(sid);
    if (ndims != 1 || npts < 0) {
      H5Sclose_fn(sid);
      H5Dclose_fn(did);
      return plan;
    }
    plan.n_elems = static_cast<size_t>(npts);

    hid_t dcpl = H5Dget_create_plist_fn(did);
    if (dcpl < 0) {
      H5Sclose_fn(sid);
      H5Dclose_fn(did);
      return plan;
    }

    const int layout = H5Pget_layout_fn(dcpl);
    if (layout == 1 /* H5D_CONTIGUOUS */) {
      const uint64_t addr = H5Dget_offset_fn(did);
      if (plan.n_elems == 0 || addr != ~static_cast<uint64_t>(0)) {
        plan.is_contiguous = true;
        plan.contig_addr = addr;
        plan.total_disk_bytes = plan.n_elems * elem_size;
        plan.direct_ok = true;
      }
    } else if (layout == 2 /* H5D_CHUNKED */) {
      hsize_t cdim = 0;
      if (H5Pget_chunk_fn(dcpl, 1, &cdim) == 1 && cdim > 0) {
        plan.chunk_elems = static_cast<size_t>(cdim);
        const int nf = H5Pget_nfilters_fn(dcpl);
        bool filters_ok = (nf >= 0 && nf <= 2);
        int shuf_idx = -1;
        int defl_idx = -1;
        for (int fi = 0; fi < nf && filters_ok; ++fi) {
          unsigned flags = 0;
          size_t cd_n = 0;
          int fid_flt = H5Pget_filter2_fn(dcpl, static_cast<unsigned>(fi), &flags, &cd_n, nullptr, 0, nullptr, nullptr);
          if (fid_flt == 1 /* H5Z_FILTER_DEFLATE */) {
            if (defl_idx >= 0) filters_ok = false;
            defl_idx = fi;
            plan.has_deflate = true;
            plan.deflate_bit = (1u << static_cast<unsigned>(fi));
          } else if (fid_flt == 2 /* H5Z_FILTER_SHUFFLE */) {
            if (shuf_idx >= 0) filters_ok = false;
            shuf_idx = fi;
            plan.has_shuffle = true;
            plan.shuffle_bit = (1u << static_cast<unsigned>(fi));
          } else {
            filters_ok = false;
          }
        }
        // Only allow standard order: shuffle before deflate (so on read: deflate then unshuffle)
        if (filters_ok && shuf_idx >= 0 && defl_idx >= 0 && shuf_idx > defl_idx) {
          filters_ok = false;
        }
        if (filters_ok) {
          hsize_t nchunks = 0;
          if (H5Dget_num_chunks_fn(did, sid, &nchunks) >= 0) {
            plan.chunks.resize(static_cast<size_t>(nchunks));
            bool chunks_ok = true;
            for (hsize_t ci = 0; ci < nchunks; ++ci) {
              hsize_t coord = 0;
              unsigned fmask = 0;
              uint64_t addr = 0;
              hsize_t sz = 0;
              if (H5Dget_chunk_info_fn(did, sid, ci, &coord, &fmask, &addr, &sz) < 0 ||
                  addr == ~static_cast<uint64_t>(0)) {
                chunks_ok = false;
                break;
              }
              plan.chunks[static_cast<size_t>(ci)] = {coord, addr, sz, fmask};
              plan.total_disk_bytes += sz;
            }
            if (chunks_ok) {
              plan.direct_ok = true;
            }
          }
        }
      }
    }

    H5Pclose_fn(dcpl);
    H5Sclose_fn(sid);
    H5Dclose_fn(did);
    return plan;
  }

  // Thread-safe POSIX pread + zlib uncompress + SSE2 unshuffle!
  bool execute_plan(int fd, const H5DatasetPlan& plan, void* out_ptr,
                    std::vector<uint8_t>& comp_buf,
                    std::vector<uint8_t>& raw_buf) const {
    if (!plan.direct_ok) return false;
    if (plan.n_elems == 0) return true;
    const size_t total_bytes = plan.n_elems * plan.elem_size;
    if (plan.is_contiguous) {
      return pread_all(fd, out_ptr, total_bytes, plan.contig_addr);
    }

    // Zero-init output if sparse unallocated chunks could exist
    const size_t expected_chunks = (plan.n_elems + plan.chunk_elems - 1) / plan.chunk_elems;
    if (plan.chunks.size() < expected_chunks) {
      std::memset(out_ptr, 0, total_bytes);
    }

    const size_t chunk_full_bytes = plan.chunk_elems * plan.elem_size;
    uint8_t* out_u8 = static_cast<uint8_t*>(out_ptr);

    for (const auto& ch : plan.chunks) {
      if (ch.coord >= plan.n_elems) continue;
      const size_t copy_elems = std::min(plan.chunk_elems, plan.n_elems - static_cast<size_t>(ch.coord));
      const size_t copy_bytes = copy_elems * plan.elem_size;
      const bool do_deflate = plan.has_deflate && ((ch.filter_mask & plan.deflate_bit) == 0);
      const bool do_shuffle = plan.has_shuffle && ((ch.filter_mask & plan.shuffle_bit) == 0);
      uint8_t* dst = out_u8 + static_cast<size_t>(ch.coord) * plan.elem_size;

      if (!do_deflate && !do_shuffle) {
        if (copy_bytes == ch.nbytes) {
          if (!pread_all(fd, dst, copy_bytes, ch.addr)) return false;
        } else {
          if (raw_buf.size() < ch.nbytes) raw_buf.resize(static_cast<size_t>(ch.nbytes));
          if (!pread_all(fd, raw_buf.data(), static_cast<size_t>(ch.nbytes), ch.addr)) return false;
          std::memcpy(dst, raw_buf.data(), copy_bytes);
        }
        continue;
      }

      if (comp_buf.size() < ch.nbytes) comp_buf.resize(static_cast<size_t>(ch.nbytes));
      if (!pread_all(fd, comp_buf.data(), static_cast<size_t>(ch.nbytes), ch.addr)) return false;

      const uint8_t* inflated_ptr = comp_buf.data();
      size_t inflated_bytes = static_cast<size_t>(ch.nbytes);

      if (do_deflate) {
        if (!do_shuffle && copy_bytes == chunk_full_bytes) {
          unsigned long dlen = static_cast<unsigned long>(chunk_full_bytes);
          if (uncompress_fn(dst, &dlen, comp_buf.data(), static_cast<unsigned long>(ch.nbytes)) != 0) {
            return false;
          }
          continue;
        }
        if (raw_buf.size() < chunk_full_bytes) raw_buf.resize(chunk_full_bytes);
        unsigned long dlen = static_cast<unsigned long>(chunk_full_bytes);
        if (uncompress_fn(raw_buf.data(), &dlen, comp_buf.data(), static_cast<unsigned long>(ch.nbytes)) != 0) {
          return false;
        }
        inflated_ptr = raw_buf.data();
        inflated_bytes = static_cast<size_t>(dlen);
      }

      if (do_shuffle) {
        const size_t n_shuf = inflated_bytes / plan.elem_size;
        if (n_shuf == copy_elems) {
          if (plan.elem_size == 4) {
            unshuffle_4byte(inflated_ptr, dst, n_shuf);
          } else if (plan.elem_size == 8) {
            unshuffle_8byte(inflated_ptr, dst, n_shuf);
          } else {
            return false;
          }
        } else {
          if (comp_buf.size() < inflated_bytes) comp_buf.resize(inflated_bytes);
          if (plan.elem_size == 4) {
            unshuffle_4byte(inflated_ptr, comp_buf.data(), n_shuf);
          } else if (plan.elem_size == 8) {
            unshuffle_8byte(inflated_ptr, comp_buf.data(), n_shuf);
          } else {
            return false;
          }
          std::memcpy(dst, comp_buf.data(), copy_bytes);
        }
      } else {
        std::memcpy(dst, inflated_ptr, copy_bytes);
      }
    }
    return true;
  }

  bool read_int_vec(hid_t fid, const std::string& path, std::vector<int32_t>& out) const {
    hid_t did = H5Dopen2_fn(fid, path.c_str(), 0);
    if (did < 0) return false;
    hid_t sid = H5Dget_space_fn(did);
    if (sid < 0) {
      H5Dclose_fn(did);
      return false;
    }
    hssize_t npts = H5Sget_simple_extent_npoints_fn(sid);
    H5Sclose_fn(sid);
    if (npts < 0) {
      H5Dclose_fn(did);
      return false;
    }
    out.resize(static_cast<size_t>(npts));
    herr_t st = 0;
    if (npts > 0) {
      st = H5Dread_fn(did, t_native_int, 0, 0, 0, out.data());
    }
    H5Dclose_fn(did);
    return (st >= 0);
  }

  bool read_double_vec(hid_t fid, const std::string& path, std::vector<double>& out) const {
    hid_t did = H5Dopen2_fn(fid, path.c_str(), 0);
    if (did < 0) return false;
    hid_t sid = H5Dget_space_fn(did);
    if (sid < 0) {
      H5Dclose_fn(did);
      return false;
    }
    hssize_t npts = H5Sget_simple_extent_npoints_fn(sid);
    H5Sclose_fn(sid);
    if (npts < 0) {
      H5Dclose_fn(did);
      return false;
    }
    out.resize(static_cast<size_t>(npts));
    herr_t st = 0;
    if (npts > 0) {
      st = H5Dread_fn(did, t_native_double, 0, 0, 0, out.data());
    }
    H5Dclose_fn(did);
    return (st >= 0);
  }
};

static H5Api g_h5api;
#endif

// Core C++ v2 accumulator operating on raw C++ buffers (no R allocations).
static void accum_v2_buffers(double* __restrict__ mat_p,
                             int n_feat, int n_groups,
                             const int* out_r, const int* idx_rows, int n_r,
                             const int32_t* indptr, const int32_t* indices,
                             const double* data_d, bool binarize,
                             bool is_first_arrow, int n_h5_rows,
                             const int* g_ptr, const int* g_cells,
                             int nth) {
  if (n_r == 0 || n_groups == 0) return;

  bool is_contig_identity = true;
  const int out_base = out_r[0] - 1;
  for (int k = 0; k < n_r; ++k) {
    if (out_r[k] - 1 != out_base + k || idx_rows[k] != k + 1) {
      is_contig_identity = false;
      break;
    }
  }

  const unsigned u_nr = static_cast<unsigned>(n_r);
  const size_t stride = static_cast<size_t>(n_feat);

  if (is_contig_identity && is_first_arrow) {
    // Fast packed 4-byte (row<<8)|val + L1-resident int32 accumulator for integer data (0..255).
    // Cuts memory footprint of sparse CSC from 12 B/nnz -> 4 B/nnz (3x less bandwidth) and
    // cuts per-group accumulator from 8 B/row -> 4 B/row (2x smaller L1/L2 footprint).
    bool used_packed = false;
    if (!binarize && n_groups >= 16 && n_r < (1 << 24)) {
      int max_grp_len = 0;
      int total_mem = 0;
      int max_cell = -1;
      for (int g = 0; g < n_groups; ++g) {
        const int gl = g_ptr[g + 1] - g_ptr[g];
        if (gl > max_grp_len) max_grp_len = gl;
        total_mem += gl;
      }
      if (total_mem > 0 && static_cast<int64_t>(max_grp_len) * 255LL < 2000000000LL) {
        for (int gi = 0; gi < total_mem; ++gi) {
          if (g_cells[gi] > max_cell) max_cell = g_cells[gi];
        }
        const int n_c = max_cell + 1;
        std::vector<uint8_t> cell_used(static_cast<size_t>(n_c), 0);
        int n_act_cells = 0;
        for (int gi = 0; gi < total_mem; ++gi) {
          const int c = g_cells[gi];
          if (!cell_used[static_cast<size_t>(c)]) {
            cell_used[static_cast<size_t>(c)] = 1;
            ++n_act_cells;
          }
        }
        // Only pack when average cell reuse >= 2.0 (otherwise direct scan is already 1-pass)
        if (n_act_cells > 0 && total_mem >= 2 * n_act_cells) {
          std::vector<int> act_start(static_cast<size_t>(n_c) + 1, 0);
          size_t tot_act_nnz = 0;
          bool all_u8 = true;
          for (int c = 0; c < n_c; ++c) {
            act_start[static_cast<size_t>(c)] = static_cast<int>(tot_act_nnz);
            if (!cell_used[static_cast<size_t>(c)]) continue;
            for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
              const unsigned r = static_cast<unsigned>(indices[p]);
              if (r >= u_nr) continue;
              const double v = data_d[p];
              const int vi = static_cast<int>(v);
              if (v < 0.0 || v > 255.0 || static_cast<double>(vi) != v) {
                all_u8 = false;
                break;
              }
              ++tot_act_nnz;
            }
            if (!all_u8) break;
          }
          act_start[static_cast<size_t>(n_c)] = static_cast<int>(tot_act_nnz);

          if (all_u8) {
            std::vector<uint32_t> packed(tot_act_nnz);
            size_t wp = 0;
            for (int c = 0; c < n_c; ++c) {
              if (!cell_used[static_cast<size_t>(c)]) continue;
              for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
                const unsigned r = static_cast<unsigned>(indices[p]);
                if (r < u_nr) {
                  packed[wp++] = (static_cast<uint32_t>(r) << 8) | static_cast<uint32_t>(static_cast<int>(data_d[p]));
                }
              }
            }
            const uint32_t* pk_base = packed.data();
            const int* as_p = act_start.data();
            #pragma omp parallel num_threads(nth) if(nth > 1 && n_groups >= 4)
            {
              std::vector<int32_t> acc_i32(static_cast<size_t>(n_r));
              int32_t* __restrict__ acc = acc_i32.data();
              #pragma omp for schedule(static)
              for (int g = 0; g < n_groups; ++g) {
                const int gs = g_ptr[g];
                const int ge = g_ptr[g + 1];
                if (gs >= ge) continue;
                std::memset(acc, 0, static_cast<size_t>(n_r) * sizeof(int32_t));
                for (int gi = gs; gi < ge; ++gi) {
                  const int c = g_cells[gi];
                  const uint32_t* __restrict__ pk = pk_base + as_p[c];
                  const uint32_t* __restrict__ pk_end = pk_base + as_p[c + 1];
                  for (; pk < pk_end; ++pk) {
                    const uint32_t w = *pk;
                    acc[w >> 8] += static_cast<int32_t>(w & 0xFFu);
                  }
                }
                double* __restrict__ dst = mat_p + static_cast<size_t>(g) * stride + static_cast<size_t>(out_base);
                for (int r = 0; r < n_r; ++r) {
                  dst[r] = static_cast<double>(acc[r]);
                }
              }
            }
            used_packed = true;
          }
        }
      }
    }
    if (used_packed) return;

    #pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1 && n_groups >= 4)
    for (int g = 0; g < n_groups; ++g) {
      const int gs = g_ptr[g];
      const int ge = g_ptr[g + 1];
      if (gs >= ge) continue;
      double* __restrict__ dst = mat_p + static_cast<size_t>(g) * stride + static_cast<size_t>(out_base);
      if (binarize) {
        for (int gi = gs; gi < ge; ++gi) {
          const int c = g_cells[gi];
          for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
            const unsigned r = static_cast<unsigned>(indices[p]);
            if (r < u_nr) dst[r] += 1.0;
          }
        }
      } else {
        for (int gi = gs; gi < ge; ++gi) {
          const int c = g_cells[gi];
          for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
            const unsigned r = static_cast<unsigned>(indices[p]);
            if (r < u_nr) dst[r] += data_d[p];
          }
        }
      }
    }
    return;
  }

  if (is_contig_identity) {
    #pragma omp parallel num_threads(nth) if(nth > 1 && n_groups >= 4)
    {
      std::vector<double> buf(static_cast<size_t>(n_r), 0.0);
      #pragma omp for schedule(static)
      for (int g = 0; g < n_groups; ++g) {
        const int gs = g_ptr[g];
        const int ge = g_ptr[g + 1];
        if (gs >= ge) continue;
        std::fill(buf.begin(), buf.end(), 0.0);
        if (binarize) {
          for (int gi = gs; gi < ge; ++gi) {
            const int c = g_cells[gi];
            for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
              const unsigned r = static_cast<unsigned>(indices[p]);
              if (r < u_nr) buf[r] += 1.0;
            }
          }
        } else {
          for (int gi = gs; gi < ge; ++gi) {
            const int c = g_cells[gi];
            for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
              const unsigned r = static_cast<unsigned>(indices[p]);
              if (r < u_nr) buf[r] += data_d[p];
            }
          }
        }
        double* __restrict__ dst = mat_p + static_cast<size_t>(g) * stride + static_cast<size_t>(out_base);
        for (int k = 0; k < n_r; ++k) {
          dst[k] += buf[static_cast<size_t>(k)];
        }
      }
    }
    return;
  }

  // General row-remapped path
  int max_h5 = n_h5_rows;
  for (int k = 0; k < n_r; ++k) {
    if (idx_rows[k] > max_h5) max_h5 = idx_rows[k];
  }
  std::vector<int> h5_to_out(static_cast<size_t>(max_h5), -1);
  bool has_dup_idx = false;
  for (int k = 0; k < n_r; ++k) {
    const int hr = idx_rows[k] - 1;
    if (hr >= 0 && hr < max_h5) {
      if (h5_to_out[static_cast<size_t>(hr)] != -1) {
        has_dup_idx = true;
      } else {
        h5_to_out[static_cast<size_t>(hr)] = out_r[k] - 1;
      }
    }
  }
  const unsigned u_h5_map_sz = static_cast<unsigned>(h5_to_out.size());
  if (!has_dup_idx && is_first_arrow) {
    const int* h5_map = h5_to_out.data();
    #pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1 && n_groups >= 4)
    for (int g = 0; g < n_groups; ++g) {
      const int gs = g_ptr[g];
      const int ge = g_ptr[g + 1];
      if (gs >= ge) continue;
      double* dst_col = mat_p + static_cast<size_t>(g) * stride;
      for (int gi = gs; gi < ge; ++gi) {
        const int c = g_cells[gi];
        for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
          const unsigned r = static_cast<unsigned>(indices[p]);
          if (r < u_h5_map_sz) {
            const int orow = h5_map[r];
            if (orow >= 0) {
              dst_col[orow] += binarize ? 1.0 : data_d[p];
            }
          }
        }
      }
    }
  } else {
    std::vector<int> counts(static_cast<size_t>(max_h5), 0);
    for (int k = 0; k < n_r; ++k) {
      const int hr = idx_rows[k] - 1;
      if (hr >= 0 && hr < max_h5) ++counts[static_cast<size_t>(hr)];
    }
    std::vector<int> dup_ptr(static_cast<size_t>(max_h5) + 1, 0);
    for (int hr = 0; hr < max_h5; ++hr) {
      dup_ptr[static_cast<size_t>(hr) + 1] = dup_ptr[static_cast<size_t>(hr)] + counts[static_cast<size_t>(hr)];
    }
    std::vector<int> dup_out(static_cast<size_t>(dup_ptr[static_cast<size_t>(max_h5)]));
    std::fill(counts.begin(), counts.end(), 0);
    for (int k = 0; k < n_r; ++k) {
      const int hr = idx_rows[k] - 1;
      if (hr >= 0 && hr < max_h5) {
        const int pos = dup_ptr[static_cast<size_t>(hr)] + counts[static_cast<size_t>(hr)]++;
        dup_out[static_cast<size_t>(pos)] = out_r[k] - 1;
      }
    }
    #pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1 && n_groups >= 4)
    for (int g = 0; g < n_groups; ++g) {
      const int gs = g_ptr[g];
      const int ge = g_ptr[g + 1];
      if (gs >= ge) continue;
      double* dst_col = mat_p + static_cast<size_t>(g) * stride;
      for (int gi = gs; gi < ge; ++gi) {
        const int c = g_cells[gi];
        for (int p = indptr[c], p1 = indptr[c + 1]; p < p1; ++p) {
          const unsigned r = static_cast<unsigned>(indices[p]);
          if (r < u_h5_map_sz) {
            const int ds = dup_ptr[r];
            const int de = dup_ptr[r + 1];
            const double v = binarize ? 1.0 : data_d[p];
            for (int di = ds; di < de; ++di) {
              dst_col[dup_out[static_cast<size_t>(di)]] += v;
            }
          }
        }
      }
    }
  }
}

// Op 6: Direct C++ HDF5 chunk-inspected parallel pread + zlib + SSE2 unshuffle
// + fused LPT chromosome-parallel accumulator across all chromosomes of ArrowFile v2.
// Falls back seamlessly to serial libhdf5 H5Dread for any exotic filter/datatype.
SEXP az_archr_read_accum_h5_v2(const Rcpp::List& args) {
#ifdef _WIN32
  return Rcpp::wrap(false);
#else
  const std::string rhdf5_so = Rcpp::as<std::string>(args["rhdf5_so"]);
  if (!g_h5api.init(rhdf5_so.c_str())) {
    return Rcpp::wrap(false);
  }

  SEXP mat_sexp = args["mat"];
  if (TYPEOF(mat_sexp) != REALSXP || !Rf_isMatrix(mat_sexp)) {
    Rcpp::stop("mat must be a double matrix");
  }
  const int n_feat = Rf_nrows(mat_sexp);
  const int n_groups = Rf_ncols(mat_sexp);
  double* mat_p = REAL(mat_sexp);

  const std::string arrow_file = Rcpp::as<std::string>(args["arrow_file"]);
  const std::string use_matrix = Rcpp::as<std::string>(args["use_matrix"]);
  Rcpp::CharacterVector chr_order = Rcpp::as<Rcpp::CharacterVector>(args["chr_order"]);
  Rcpp::List chr_rows_list = Rcpp::as<Rcpp::List>(args["chr_rows"]);
  Rcpp::IntegerVector feat_idx = Rcpp::as<Rcpp::IntegerVector>(args["feat_idx"]);
  const int n_arrow_cells = Rcpp::as<int>(args["n_arrow_cells"]);
  const bool binarize = Rcpp::as<bool>(args["binarize"]);
  const bool is_first_arrow = Rcpp::as<bool>(args["is_first_arrow"]);
  Rcpp::IntegerVector g_ptr = Rcpp::as<Rcpp::IntegerVector>(args["g_ptr"]);
  Rcpp::IntegerVector g_cells = Rcpp::as<Rcpp::IntegerVector>(args["g_cells"]);
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const bool prof_on = Rcpp::as<bool>(args["prof_on"]);
  const int nth = archr_safe_threads(req_threads);

  const int* feat_idx_p = INTEGER(feat_idx);
  const int* g_ptr_p = INTEGER(g_ptr);
  const int* g_cells_p = INTEGER(g_cells);

  H5Api::hid_t fid = g_h5api.H5Fopen_fn(arrow_file.c_str(), 0u, 0);
  if (fid < 0) {
    return Rcpp::wrap(false);
  }

  auto clk_now = [&]() {
    return prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  };
  auto t_all0 = clk_now();

  const int n_chr = static_cast<int>(chr_order.size());

  struct ChrTask {
    std::string base_p;
    const int* out_r_p = nullptr;
    int n_r = 0;
    std::vector<int> idx_rows;
    int n_h5_rows = 0;
    bool direct_ok = false;
    bool empty = false;
    uint64_t est_bytes = 0;
    H5DatasetPlan p_indptr;
    H5DatasetPlan p_indices;
    H5DatasetPlan p_data;
  };

  std::vector<ChrTask> tasks;
  tasks.reserve(static_cast<size_t>(n_chr));
  std::vector<int32_t> shape_buf;

  // Phase 1 (main thread, <2ms): inspect HDF5 metadata + extract R pointers
  for (int ci = 0; ci < n_chr; ++ci) {
    const std::string ch = Rcpp::as<std::string>(chr_order[ci]);
    const std::string base_p = use_matrix + "/" + ch;
    if (g_h5api.H5Lexists_fn(fid, base_p.c_str(), 0) <= 0) continue;
    const std::string p_indptr = base_p + "/indptr";
    if (g_h5api.H5Lexists_fn(fid, p_indptr.c_str(), 0) <= 0) continue;

    SEXP out_r_sexp = VECTOR_ELT(chr_rows_list, ci);
    if (TYPEOF(out_r_sexp) != INTSXP) continue;
    const int n_r = Rf_length(out_r_sexp);
    if (n_r <= 0) continue;
    const int* out_r_p = INTEGER(out_r_sexp);

    ChrTask task;
    task.base_p = base_p;
    task.out_r_p = out_r_p;
    task.n_r = n_r;
    task.idx_rows.resize(static_cast<size_t>(n_r));
    int max_ir = 0;
    for (int k = 0; k < n_r; ++k) {
      const int ir = feat_idx_p[out_r_p[k] - 1];
      task.idx_rows[static_cast<size_t>(k)] = ir;
      if (ir > max_ir) max_ir = ir;
    }

    const std::string p_shape = base_p + "/shape";
    if (g_h5api.H5Lexists_fn(fid, p_shape.c_str(), 0) > 0 &&
        g_h5api.read_int_vec(fid, p_shape, shape_buf) && !shape_buf.empty()) {
      task.n_h5_rows = shape_buf[0];
    } else {
      task.n_h5_rows = max_ir;
    }

    if (g_h5api.direct_io_available) {
      task.p_indptr = g_h5api.inspect_dataset(fid, p_indptr, g_h5api.t_native_int, 4);
      if (task.p_indptr.direct_ok && task.p_indptr.n_elems == static_cast<size_t>(n_arrow_cells + 1)) {
        task.p_indices = g_h5api.inspect_dataset(fid, base_p + "/indices", g_h5api.t_native_int, 4);
        if (task.p_indices.direct_ok) {
          if (task.p_indices.n_elems == 0) {
            task.empty = true;
            task.direct_ok = true;
          } else if (binarize) {
            task.direct_ok = true;
            task.est_bytes = task.p_indptr.total_disk_bytes + task.p_indices.total_disk_bytes;
          } else {
            task.p_data = g_h5api.inspect_dataset(fid, base_p + "/data", g_h5api.t_native_double, 8);
            if (task.p_data.direct_ok && task.p_data.n_elems == task.p_indices.n_elems) {
              task.direct_ok = true;
              task.est_bytes = task.p_indptr.total_disk_bytes + task.p_indices.total_disk_bytes + task.p_data.total_disk_bytes;
            }
          }
        }
      }
    }

    tasks.push_back(std::move(task));
  }

  auto t_meta = clk_now();

  std::vector<int> direct_order;
  std::vector<int> fallback_idx;
  direct_order.reserve(tasks.size());
  for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
    if (tasks[static_cast<size_t>(ti)].empty) continue;
    if (tasks[static_cast<size_t>(ti)].direct_ok) {
      direct_order.push_back(ti);
    } else {
      fallback_idx.push_back(ti);
    }
  }

  // LPT scheduling: largest chromosomes first for near-ideal load balance across 4T/8T.
  std::sort(direct_order.begin(), direct_order.end(), [&](int a, int b) {
    return tasks[static_cast<size_t>(a)].est_bytes > tasks[static_cast<size_t>(b)].est_bytes;
  });

  double t_h5 = 0.0;
  double t_acc = 0.0;

  if (!direct_order.empty()) {
    int fd = ::open(arrow_file.c_str(), O_RDONLY);
    if (fd < 0) {
      for (int ti : direct_order) fallback_idx.push_back(ti);
    } else {
      const int n_dir = static_cast<int>(direct_order.size());
      const bool par_chr = (nth > 1 && n_dir >= 2);
      const int accum_nth = par_chr ? 1 : nth;
      std::vector<uint8_t> failed_dir(static_cast<size_t>(n_dir), 0);

      #pragma omp parallel num_threads(nth) if(par_chr)
      {
        std::vector<uint8_t> comp_buf;
        std::vector<uint8_t> raw_buf;
        std::vector<int32_t> indptr_buf;
        std::vector<int32_t> indices_buf;
        std::vector<double> data_buf;
        double local_h5 = 0.0;
        double local_acc = 0.0;

        #pragma omp for schedule(dynamic, 1)
        for (int di = 0; di < n_dir; ++di) {
          const ChrTask& t = tasks[static_cast<size_t>(direct_order[static_cast<size_t>(di)])];
          auto t0 = clk_now();

          indptr_buf.resize(t.p_indptr.n_elems);
          bool ok_d = g_h5api.execute_plan(fd, t.p_indptr, indptr_buf.data(), comp_buf, raw_buf);
          if (ok_d) {
            const int nnz = indptr_buf[static_cast<size_t>(n_arrow_cells)];
            if (nnz <= 0) {
              auto t1 = clk_now();
              if (prof_on) local_h5 += std::chrono::duration<double>(t1 - t0).count();
              continue;
            }
            indices_buf.resize(t.p_indices.n_elems);
            ok_d = g_h5api.execute_plan(fd, t.p_indices, indices_buf.data(), comp_buf, raw_buf);
            if (ok_d && !binarize) {
              data_buf.resize(t.p_data.n_elems);
              ok_d = g_h5api.execute_plan(fd, t.p_data, data_buf.data(), comp_buf, raw_buf);
            }
          }
          auto t1 = clk_now();
          if (prof_on) local_h5 += std::chrono::duration<double>(t1 - t0).count();

          if (!ok_d) {
            failed_dir[static_cast<size_t>(di)] = 1;
            continue;
          }

          accum_v2_buffers(
            mat_p, n_feat, n_groups,
            t.out_r_p, t.idx_rows.data(), t.n_r,
            indptr_buf.data(), indices_buf.data(),
            binarize ? nullptr : data_buf.data(),
            binarize, is_first_arrow, t.n_h5_rows,
            g_ptr_p, g_cells_p, accum_nth
          );
          auto t2 = clk_now();
          if (prof_on) local_acc += std::chrono::duration<double>(t2 - t1).count();
        }

        if (prof_on) {
          #pragma omp critical
          {
            t_h5 += local_h5;
            t_acc += local_acc;
          }
        }
      }

      ::close(fd);
      for (int di = 0; di < n_dir; ++di) {
        if (failed_dir[static_cast<size_t>(di)]) {
          fallback_idx.push_back(direct_order[static_cast<size_t>(di)]);
        }
      }
    }
  }

  // Serial libhdf5 H5Dread fallback for any chromosomes that couldn't use direct I/O
  bool ok = true;
  if (!fallback_idx.empty()) {
    std::vector<int32_t> indptr_buf;
    std::vector<int32_t> indices_buf;
    std::vector<double> data_buf;
    for (int ti : fallback_idx) {
      const ChrTask& t = tasks[static_cast<size_t>(ti)];
      auto t0 = clk_now();
      if (!g_h5api.read_int_vec(fid, t.base_p + "/indptr", indptr_buf)) {
        ok = false;
        break;
      }
      if (static_cast<int>(indptr_buf.size()) != n_arrow_cells + 1) continue;
      if (indptr_buf[static_cast<size_t>(n_arrow_cells)] <= 0) continue;
      if (!g_h5api.read_int_vec(fid, t.base_p + "/indices", indices_buf)) {
        ok = false;
        break;
      }
      if (!binarize && !g_h5api.read_double_vec(fid, t.base_p + "/data", data_buf)) {
        ok = false;
        break;
      }
      auto t1 = clk_now();
      if (prof_on) t_h5 += std::chrono::duration<double>(t1 - t0).count();

      accum_v2_buffers(
        mat_p, n_feat, n_groups,
        t.out_r_p, t.idx_rows.data(), t.n_r,
        indptr_buf.data(), indices_buf.data(),
        binarize ? nullptr : data_buf.data(),
        binarize, is_first_arrow, t.n_h5_rows,
        g_ptr_p, g_cells_p, nth
      );
      auto t2 = clk_now();
      if (prof_on) t_acc += std::chrono::duration<double>(t2 - t1).count();
    }
  }

  g_h5api.H5Fclose_fn(fid);
  if (prof_on && ok) {
    const double wall_tot = std::chrono::duration<double>(clk_now() - t_all0).count();
    const double t_m = std::chrono::duration<double>(t_meta - t_all0).count();
    REprintf("[subprofile]   %s_h5_wall=%.4fs (meta=%.4fs, sum_h5=%.4fs, sum_acc=%.4fs, direct=%d/%d)\n",
             use_matrix.c_str(), wall_tot, t_m, t_h5, t_acc,
             static_cast<int>(direct_order.size()), static_cast<int>(tasks.size()));
  }
  return Rcpp::wrap(ok);
#endif
}

// Op 10: Fused dual-modality (RNA + ATAC) 48-chromosome LPT parallel HDF5 pread+zlib+SSE2
// unshuffle + accumulator from ONE single H5Fopen per ArrowFile (eliminates inter-modality
// OpenMP barrier and fills ATAC chr1 tail with RNA tasks on 4T/8T).
SEXP az_archr_read_accum_h5_dual(const Rcpp::List& args) {
#ifdef _WIN32
  return Rcpp::wrap(false);
#else
  const std::string rhdf5_so = Rcpp::as<std::string>(args["rhdf5_so"]);
  if (!g_h5api.init(rhdf5_so.c_str())) {
    return Rcpp::wrap(false);
  }

  const std::string arrow_file = Rcpp::as<std::string>(args["arrow_file"]);
  const bool is_first_arrow = Rcpp::as<bool>(args["is_first_arrow"]);
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const bool prof_on = Rcpp::as<bool>(args["prof_on"]);
  const int nth = archr_safe_threads(req_threads);

  Rcpp::List mods = Rcpp::as<Rcpp::List>(args["modalities"]);
  const int n_mods = static_cast<int>(mods.size());
  if (n_mods <= 0) return Rcpp::wrap(true);

  H5Api::hid_t fid = g_h5api.H5Fopen_fn(arrow_file.c_str(), 0u, 0);
  if (fid < 0) {
    return Rcpp::wrap(false);
  }

  auto clk_now = [&]() {
    return prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  };
  auto t_all0 = clk_now();

  struct ModCtx {
    double* mat_p = nullptr;
    int n_feat = 0;
    int n_groups = 0;
    int n_arrow_cells = 0;
    bool binarize = false;
    const int* g_ptr_p = nullptr;
    const int* g_cells_p = nullptr;
  };
  std::vector<ModCtx> mctxs(static_cast<size_t>(n_mods));

  struct DualChrTask {
    int mod_id = 0;
    std::string base_p;
    const int* out_r_p = nullptr;
    int n_r = 0;
    std::vector<int> idx_rows;
    int n_h5_rows = 0;
    bool direct_ok = false;
    bool empty = false;
    uint64_t est_bytes = 0;
    H5DatasetPlan p_indptr;
    H5DatasetPlan p_indices;
    H5DatasetPlan p_data;
  };

  std::vector<DualChrTask> tasks;
  tasks.reserve(64);
  std::vector<int32_t> shape_buf;

  for (int mi = 0; mi < n_mods; ++mi) {
    Rcpp::List m = Rcpp::as<Rcpp::List>(mods[mi]);
    SEXP mat_sexp = m["mat"];
    if (TYPEOF(mat_sexp) != REALSXP || !Rf_isMatrix(mat_sexp)) {
      g_h5api.H5Fclose_fn(fid);
      Rcpp::stop("mat must be a double matrix");
    }
    ModCtx& mc = mctxs[static_cast<size_t>(mi)];
    mc.mat_p = REAL(mat_sexp);
    mc.n_feat = Rf_nrows(mat_sexp);
    mc.n_groups = Rf_ncols(mat_sexp);
    mc.n_arrow_cells = Rcpp::as<int>(m["n_arrow_cells"]);
    mc.binarize = Rcpp::as<bool>(m["binarize"]);
    mc.g_ptr_p = INTEGER(Rcpp::as<Rcpp::IntegerVector>(m["g_ptr"]));
    mc.g_cells_p = INTEGER(Rcpp::as<Rcpp::IntegerVector>(m["g_cells"]));

    const std::string use_matrix = Rcpp::as<std::string>(m["use_matrix"]);
    Rcpp::CharacterVector chr_order = Rcpp::as<Rcpp::CharacterVector>(m["chr_order"]);
    Rcpp::List chr_rows_list = Rcpp::as<Rcpp::List>(m["chr_rows"]);
    const int* feat_idx_p = INTEGER(Rcpp::as<Rcpp::IntegerVector>(m["feat_idx"]));
    const int n_chr = static_cast<int>(chr_order.size());

    for (int ci = 0; ci < n_chr; ++ci) {
      const std::string ch = Rcpp::as<std::string>(chr_order[ci]);
      const std::string base_p = use_matrix + "/" + ch;
      if (g_h5api.H5Lexists_fn(fid, base_p.c_str(), 0) <= 0) continue;
      const std::string p_indptr = base_p + "/indptr";
      if (g_h5api.H5Lexists_fn(fid, p_indptr.c_str(), 0) <= 0) continue;

      SEXP out_r_sexp = VECTOR_ELT(chr_rows_list, ci);
      if (TYPEOF(out_r_sexp) != INTSXP) continue;
      const int n_r = Rf_length(out_r_sexp);
      if (n_r <= 0) continue;
      const int* out_r_p = INTEGER(out_r_sexp);

      DualChrTask task;
      task.mod_id = mi;
      task.base_p = base_p;
      task.out_r_p = out_r_p;
      task.n_r = n_r;
      task.idx_rows.resize(static_cast<size_t>(n_r));
      int max_ir = 0;
      for (int k = 0; k < n_r; ++k) {
        const int ir = feat_idx_p[out_r_p[k] - 1];
        task.idx_rows[static_cast<size_t>(k)] = ir;
        if (ir > max_ir) max_ir = ir;
      }

      const std::string p_shape = base_p + "/shape";
      if (g_h5api.H5Lexists_fn(fid, p_shape.c_str(), 0) > 0 &&
          g_h5api.read_int_vec(fid, p_shape, shape_buf) && !shape_buf.empty()) {
        task.n_h5_rows = shape_buf[0];
      } else {
        task.n_h5_rows = max_ir;
      }

      if (g_h5api.direct_io_available) {
        task.p_indptr = g_h5api.inspect_dataset(fid, p_indptr, g_h5api.t_native_int, 4);
        if (task.p_indptr.direct_ok && task.p_indptr.n_elems == static_cast<size_t>(mc.n_arrow_cells + 1)) {
          task.p_indices = g_h5api.inspect_dataset(fid, base_p + "/indices", g_h5api.t_native_int, 4);
          if (task.p_indices.direct_ok) {
            if (task.p_indices.n_elems == 0) {
              task.empty = true;
              task.direct_ok = true;
            } else if (mc.binarize) {
              task.direct_ok = true;
              task.est_bytes = task.p_indptr.total_disk_bytes + task.p_indices.total_disk_bytes;
            } else {
              task.p_data = g_h5api.inspect_dataset(fid, base_p + "/data", g_h5api.t_native_double, 8);
              if (task.p_data.direct_ok && task.p_data.n_elems == task.p_indices.n_elems) {
                task.direct_ok = true;
                task.est_bytes = task.p_indptr.total_disk_bytes + task.p_indices.total_disk_bytes + task.p_data.total_disk_bytes;
              }
            }
          }
        }
      }
      tasks.push_back(std::move(task));
    }
  }

  std::vector<int> direct_order;
  std::vector<int> fallback_idx;
  direct_order.reserve(tasks.size());
  for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
    if (tasks[static_cast<size_t>(ti)].empty) continue;
    if (tasks[static_cast<size_t>(ti)].direct_ok) {
      direct_order.push_back(ti);
    } else {
      fallback_idx.push_back(ti);
    }
  }

  std::sort(direct_order.begin(), direct_order.end(), [&](int a, int b) {
    return tasks[static_cast<size_t>(a)].est_bytes > tasks[static_cast<size_t>(b)].est_bytes;
  });

  if (!direct_order.empty()) {
    int fd = ::open(arrow_file.c_str(), O_RDONLY);
    if (fd < 0) {
      for (int ti : direct_order) fallback_idx.push_back(ti);
    } else {
      const int n_dir = static_cast<int>(direct_order.size());
      const bool par_chr = (nth > 1 && n_dir >= 2);
      const int accum_nth = par_chr ? 1 : nth;
      std::vector<uint8_t> failed_dir(static_cast<size_t>(n_dir), 0);

      #pragma omp parallel num_threads(nth) if(par_chr)
      {
        std::vector<uint8_t> comp_buf;
        std::vector<uint8_t> raw_buf;
        std::vector<int32_t> indptr_buf;
        std::vector<int32_t> indices_buf;
        std::vector<double> data_buf;

        #pragma omp for schedule(dynamic, 1)
        for (int di = 0; di < n_dir; ++di) {
          const DualChrTask& t = tasks[static_cast<size_t>(direct_order[static_cast<size_t>(di)])];
          const ModCtx& mc = mctxs[static_cast<size_t>(t.mod_id)];

          indptr_buf.resize(t.p_indptr.n_elems);
          bool ok_d = g_h5api.execute_plan(fd, t.p_indptr, indptr_buf.data(), comp_buf, raw_buf);
          if (ok_d) {
            if (indptr_buf[static_cast<size_t>(mc.n_arrow_cells)] <= 0) continue;
            indices_buf.resize(t.p_indices.n_elems);
            ok_d = g_h5api.execute_plan(fd, t.p_indices, indices_buf.data(), comp_buf, raw_buf);
            if (ok_d && !mc.binarize) {
              data_buf.resize(t.p_data.n_elems);
              ok_d = g_h5api.execute_plan(fd, t.p_data, data_buf.data(), comp_buf, raw_buf);
            }
          }
          if (!ok_d) {
            failed_dir[static_cast<size_t>(di)] = 1;
            continue;
          }

          accum_v2_buffers(
            mc.mat_p, mc.n_feat, mc.n_groups,
            t.out_r_p, t.idx_rows.data(), t.n_r,
            indptr_buf.data(), indices_buf.data(),
            mc.binarize ? nullptr : data_buf.data(),
            mc.binarize, is_first_arrow, t.n_h5_rows,
            mc.g_ptr_p, mc.g_cells_p, accum_nth
          );
        }
      }
      ::close(fd);
      for (int di = 0; di < n_dir; ++di) {
        if (failed_dir[static_cast<size_t>(di)]) {
          fallback_idx.push_back(direct_order[static_cast<size_t>(di)]);
        }
      }
    }
  }

  bool ok = true;
  if (!fallback_idx.empty()) {
    std::vector<int32_t> indptr_buf;
    std::vector<int32_t> indices_buf;
    std::vector<double> data_buf;
    for (int ti : fallback_idx) {
      const DualChrTask& t = tasks[static_cast<size_t>(ti)];
      const ModCtx& mc = mctxs[static_cast<size_t>(t.mod_id)];
      if (!g_h5api.read_int_vec(fid, t.base_p + "/indptr", indptr_buf)) { ok = false; break; }
      if (static_cast<int>(indptr_buf.size()) != mc.n_arrow_cells + 1) continue;
      if (indptr_buf[static_cast<size_t>(mc.n_arrow_cells)] <= 0) continue;
      if (!g_h5api.read_int_vec(fid, t.base_p + "/indices", indices_buf)) { ok = false; break; }
      if (!mc.binarize && !g_h5api.read_double_vec(fid, t.base_p + "/data", data_buf)) { ok = false; break; }
      accum_v2_buffers(
        mc.mat_p, mc.n_feat, mc.n_groups,
        t.out_r_p, t.idx_rows.data(), t.n_r,
        indptr_buf.data(), indices_buf.data(),
        mc.binarize ? nullptr : data_buf.data(),
        mc.binarize, is_first_arrow, t.n_h5_rows,
        mc.g_ptr_p, mc.g_cells_p, nth
      );
    }
  }

  g_h5api.H5Fclose_fn(fid);
  if (prof_on && ok) {
    const double wall_tot = std::chrono::duration<double>(clk_now() - t_all0).count();
    REprintf("[subprofile]   dual_h5_wall=%.4fs (tasks=%d, direct=%d)\n",
             wall_tot, static_cast<int>(tasks.size()), static_cast<int>(direct_order.size()));
  }
  return Rcpp::wrap(ok);
#endif
}

// Op 7: Fast zero-copy buffered native-binary RDS v3 writer (`R_pstream_binary_format`).
// Produces standard R RDS v3 ("B\n") readable by base::readRDS(), bypassing
// scalar XDR big-endian byte-swapping on 600+ MB of double matrices and R's 8 KB stdio buffer.
#ifndef _WIN32
struct FastRdsSink {
  int fd = -1;
  static constexpr size_t BUF_CAP = 4 * 1024 * 1024;
  std::vector<char> buf;
  size_t pos = 0;
  bool err = false;

  explicit FastRdsSink(int fd_in) : fd(fd_in), buf(BUF_CAP), pos(0), err(false) {}

  void write_all(const void* data, size_t n) {
    const char* p = static_cast<const char*>(data);
    while (n > 0 && !err) {
      ssize_t w = ::write(fd, p, n);
      if (w < 0) {
        if (errno == EINTR) continue;
        err = true;
        return;
      }
      p += static_cast<size_t>(w);
      n -= static_cast<size_t>(w);
    }
  }

  void flush() {
    if (pos > 0 && !err) {
      write_all(buf.data(), pos);
      pos = 0;
    }
  }

  void put_bytes(const void* data, size_t n) {
    if (err || n == 0) return;
    if (n >= BUF_CAP) {
      flush();
      write_all(data, n);
      return;
    }
    if (pos + n > BUF_CAP) {
      flush();
    }
    std::memcpy(buf.data() + pos, data, n);
    pos += n;
  }
};

static void fast_rds_out_char(R_outpstream_t stream, int c) {
  auto* sink = static_cast<FastRdsSink*>(stream->data);
  const char ch = static_cast<char>(c);
  sink->put_bytes(&ch, 1);
}

static void fast_rds_out_bytes(R_outpstream_t stream, void* buf, int length) {
  if (length <= 0) return;
  auto* sink = static_cast<FastRdsSink*>(stream->data);
  sink->put_bytes(buf, static_cast<size_t>(length));
}
#endif

SEXP az_archr_save_rds_fast(const Rcpp::List& args) {
#ifdef _WIN32
  return Rcpp::wrap(false);
#else
  SEXP obj = args["object"];
  const std::string path = Rcpp::as<std::string>(args["file"]);
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
  if (fd < 0) {
    return Rcpp::wrap(false);
  }
  FastRdsSink sink(fd);
  R_outpstream_st out;
  R_InitOutPStream(
    &out,
    &sink,
    R_pstream_binary_format,
    3,
    fast_rds_out_char,
    fast_rds_out_bytes,
    nullptr,
    R_NilValue
  );
  R_Serialize(obj, &out);
  sink.flush();
  int rc = ::close(fd);
  return Rcpp::wrap(!sink.err && rc == 0);
#endif
}

// Op 8: Exact BLAS-3 dgemm + exact-Euclidean-refinement OpenMP kNN.
// Replaces nabor::knn(data = rD, query = rD[idx, ], k = k)$nn.idx with 100% exact
// squared-Euclidean neighbor sets and order.
SEXP az_archr_compute_knn(const Rcpp::List& args) {
  SEXP data_sexp = args["data"];
  Rcpp::IntegerVector q_idx = Rcpp::as<Rcpp::IntegerVector>(args["query_idx"]);
  const int k = Rcpp::as<int>(args["k"]);
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const int nth = archr_safe_threads(req_threads);

  if (TYPEOF(data_sexp) != REALSXP || !Rf_isMatrix(data_sexp)) {
    return R_NilValue;
  }
  const int n = Rf_nrows(data_sexp);
  const int d = Rf_ncols(data_sexp);
  const int q = static_cast<int>(q_idx.size());
  if (n <= 0 || d <= 0 || q <= 0 || k <= 0 || k > n) {
    return R_NilValue;
  }

  const double* dp = REAL(data_sexp);
  const int* qp = INTEGER(q_idx);

  // Transpose X (n x d) -> X_T (d x n) and gather Q_T (d x q), plus squared norms.
  // Also validate finiteness; fall back to nabor::knn if any NA/NaN/Inf exists.
  std::vector<double> X_T(static_cast<size_t>(d) * static_cast<size_t>(n));
  std::vector<double> norm_x(static_cast<size_t>(n), 0.0);
  for (int c = 0; c < d; ++c) {
    const double* col = dp + static_cast<size_t>(c) * static_cast<size_t>(n);
    for (int i = 0; i < n; ++i) {
      const double v = col[i];
      if (!std::isfinite(v)) return R_NilValue;
      X_T[static_cast<size_t>(i) * static_cast<size_t>(d) + static_cast<size_t>(c)] = v;
      norm_x[static_cast<size_t>(i)] += v * v;
    }
  }

  std::vector<double> Q_T(static_cast<size_t>(d) * static_cast<size_t>(q));
  std::vector<double> norm_q(static_cast<size_t>(q), 0.0);
  for (int qi = 0; qi < q; ++qi) {
    const int row = qp[qi] - 1;
    if (row < 0 || row >= n) return R_NilValue;
    const double* src = X_T.data() + static_cast<size_t>(row) * static_cast<size_t>(d);
    double* dst = Q_T.data() + static_cast<size_t>(qi) * static_cast<size_t>(d);
    std::memcpy(dst, src, static_cast<size_t>(d) * sizeof(double));
    norm_q[static_cast<size_t>(qi)] = norm_x[static_cast<size_t>(row)];
  }

  // Compute C (n x q) = -2.0 * X_T^T * Q_T via BLAS dgemm
  std::vector<double> C(static_cast<size_t>(n) * static_cast<size_t>(q));
  const char transa = 'T';
  const char transb = 'N';
  const double alpha = -2.0;
  const double beta = 0.0;
  F77_CALL(dgemm)(&transa, &transb, &n, &q, &d, &alpha,
                  X_T.data(), &d, Q_T.data(), &d, &beta, C.data(), &n FCONE FCONE);

  Rcpp::IntegerMatrix out(q, k);
  int* out_p = INTEGER(out);
  const int m_cand = std::min(n, k + 32);

  struct DistIdx {
    double dist;
    int idx;
  };

  #pragma omp parallel num_threads(nth) if(nth > 1 && q >= 8)
  {
    std::vector<DistIdx> heap;
    heap.reserve(static_cast<size_t>(m_cand) + 16);
    std::vector<DistIdx> exact_cands;
    exact_cands.reserve(static_cast<size_t>(m_cand) + 64);

    auto heap_cmp = [](const DistIdx& a, const DistIdx& b) {
      return a.dist < b.dist;  // max-heap by dist
    };

    #pragma omp for schedule(static)
    for (int qi = 0; qi < q; ++qi) {
      const double* col_c = C.data() + static_cast<size_t>(qi) * static_cast<size_t>(n);
      const double* qvec = Q_T.data() + static_cast<size_t>(qi) * static_cast<size_t>(d);
      const double nq = norm_q[static_cast<size_t>(qi)];

      heap.clear();
      for (int i = 0; i < m_cand; ++i) {
        heap.push_back({col_c[i] + norm_x[static_cast<size_t>(i)], i});
      }
      std::make_heap(heap.begin(), heap.end(), heap_cmp);
      double thresh = heap.front().dist;

      for (int i = m_cand; i < n; ++i) {
        const double v = col_c[i] + norm_x[static_cast<size_t>(i)];
        if (v < thresh) {
          std::pop_heap(heap.begin(), heap.end(), heap_cmp);
          heap.back() = {v, i};
          std::push_heap(heap.begin(), heap.end(), heap_cmp);
          thresh = heap.front().dist;
        }
      }

      // Compute exact squared Euclidean distance for all candidates within rounding margin of thresh.
      const double guard = thresh + 1e-6 * (nq + std::fabs(thresh) + 1.0);
      exact_cands.clear();
      if (m_cand == n) {
        for (int i = 0; i < n; ++i) {
          const double* xvec = X_T.data() + static_cast<size_t>(i) * static_cast<size_t>(d);
          double s = 0.0;
          for (int c = 0; c < d; ++c) {
            const double diff = xvec[c] - qvec[c];
            s += diff * diff;
          }
          exact_cands.push_back({s, i});
        }
      } else {
        for (int i = 0; i < n; ++i) {
          if (col_c[i] + norm_x[static_cast<size_t>(i)] <= guard) {
            const double* xvec = X_T.data() + static_cast<size_t>(i) * static_cast<size_t>(d);
            double s = 0.0;
            for (int c = 0; c < d; ++c) {
              const double diff = xvec[c] - qvec[c];
              s += diff * diff;
            }
            exact_cands.push_back({s, i});
          }
        }
      }

      if (static_cast<int>(exact_cands.size()) > k) {
        std::nth_element(exact_cands.begin(), exact_cands.begin() + k, exact_cands.end(),
                         [](const DistIdx& a, const DistIdx& b) {
                           if (a.dist != b.dist) return a.dist < b.dist;
                           return a.idx < b.idx;
                         });
        exact_cands.resize(static_cast<size_t>(k));
      }
      std::sort(exact_cands.begin(), exact_cands.end(),
                [](const DistIdx& a, const DistIdx& b) {
                  if (a.dist != b.dist) return a.dist < b.dist;
                  return a.idx < b.idx;
                });

      for (int j = 0; j < k; ++j) {
        out_p[static_cast<size_t>(j) * static_cast<size_t>(q) + static_cast<size_t>(qi)] =
            exact_cands[static_cast<size_t>(j)].idx + 1;
      }
    }
  }

  return out;
}

// Op 9: Exact C++ chromosome-partitioned sorted sweep-line replacing
// GenomicRanges::findOverlaps(resize(seRNA, 2*maxDist+1, "center"),
//                             resize(rowRanges(seATAC), 1, "center"),
//                             ignore.strand = TRUE).
// Produces exact (queryHits ASC, subjectHits ASC) ordering.
SEXP az_archr_find_overlaps(const Rcpp::List& args) {
  Rcpp::IntegerVector g_chr_vals = Rcpp::as<Rcpp::IntegerVector>(args["g_chr_vals"]);
  Rcpp::IntegerVector g_chr_lens = Rcpp::as<Rcpp::IntegerVector>(args["g_chr_lens"]);
  Rcpp::IntegerVector g_start = Rcpp::as<Rcpp::IntegerVector>(args["g_start"]);
  Rcpp::IntegerVector g_width = Rcpp::as<Rcpp::IntegerVector>(args["g_width"]);
  Rcpp::IntegerVector p_chr_vals = Rcpp::as<Rcpp::IntegerVector>(args["p_chr_vals"]);
  Rcpp::IntegerVector p_chr_lens = Rcpp::as<Rcpp::IntegerVector>(args["p_chr_lens"]);
  Rcpp::IntegerVector p_start = Rcpp::as<Rcpp::IntegerVector>(args["p_start"]);
  Rcpp::IntegerVector p_width = Rcpp::as<Rcpp::IntegerVector>(args["p_width"]);
  Rcpp::IntegerVector p_strand_vals = Rcpp::as<Rcpp::IntegerVector>(args["p_strand_vals"]);
  Rcpp::IntegerVector p_strand_lens = Rcpp::as<Rcpp::IntegerVector>(args["p_strand_lens"]);
  Rcpp::IntegerVector glev_to_plev = Rcpp::as<Rcpp::IntegerVector>(args["glev_to_plev"]);
  const int n_plev = Rcpp::as<int>(args["n_plev"]);
  const int64_t max_dist = static_cast<int64_t>(Rcpp::as<double>(args["max_dist"]));

  const int n_genes = static_cast<int>(g_start.size());
  const int n_peaks = static_cast<int>(p_start.size());

  // Expand Rle vectors into compact flat arrays
  std::vector<int> p_chr(static_cast<size_t>(n_peaks));
  {
    const int* pv = INTEGER(p_chr_vals);
    const int* pl = INTEGER(p_chr_lens);
    const int nrun = static_cast<int>(p_chr_vals.size());
    int pos = 0;
    for (int r = 0; r < nrun; ++r) {
      const int v = pv[r];
      const int len = pl[r];
      for (int k = 0; k < len; ++k) p_chr[static_cast<size_t>(pos++)] = v;
    }
  }
  std::vector<uint8_t> p_is_minus(static_cast<size_t>(n_peaks), 0);
  {
    const int* sv = INTEGER(p_strand_vals);
    const int* sl = INTEGER(p_strand_lens);
    const int nrun = static_cast<int>(p_strand_vals.size());
    int pos = 0;
    for (int r = 0; r < nrun; ++r) {
      const uint8_t is_m = (sv[r] == 2) ? 1u : 0u;  // strand factor levels: 1="+", 2="-", 3="*"
      const int len = sl[r];
      for (int k = 0; k < len; ++k) p_is_minus[static_cast<size_t>(pos++)] = is_m;
    }
  }

  struct PeakMid {
    int64_t pos;
    int idx1;
  };
  std::vector<std::vector<PeakMid>> chr_peaks(static_cast<size_t>(n_plev) + 1);
  const int* ps_p = INTEGER(p_start);
  const int* pw_p = INTEGER(p_width);
  for (int i = 0; i < n_peaks; ++i) {
    const int plv = p_chr[static_cast<size_t>(i)];
    if (plv < 1 || plv > n_plev) continue;
    const int64_t st = static_cast<int64_t>(ps_p[i]);
    const int64_t w = static_cast<int64_t>(pw_p[i]);
    // Exact Bioconductor GenomicRanges::resize(x, width = 1, fix = "center") for all strands (+, -, *)
    const int64_t mid = st + ((w - 1) / 2);
    chr_peaks[static_cast<size_t>(plv)].push_back({mid, i + 1});
  }
  for (int plv = 1; plv <= n_plev; ++plv) {
    auto& vec = chr_peaks[static_cast<size_t>(plv)];
    if (vec.size() > 1) {
      std::sort(vec.begin(), vec.end(), [](const PeakMid& a, const PeakMid& b) {
        if (a.pos != b.pos) return a.pos < b.pos;
        return a.idx1 < b.idx1;
      });
    }
  }

  std::vector<int> g_chr(static_cast<size_t>(n_genes));
  {
    const int* gv = INTEGER(g_chr_vals);
    const int* gl = INTEGER(g_chr_lens);
    const int nrun = static_cast<int>(g_chr_vals.size());
    int pos = 0;
    for (int r = 0; r < nrun; ++r) {
      const int v = gv[r];
      const int len = gl[r];
      for (int k = 0; k < len; ++k) g_chr[static_cast<size_t>(pos++)] = v;
    }
  }

  const int* gs_p = INTEGER(g_start);
  const int* gw_p = INTEGER(g_width);
  const int* map_p = INTEGER(glev_to_plev);
  const int map_sz = static_cast<int>(glev_to_plev.size());

  std::vector<int> out_b;
  std::vector<int> out_a;
  out_b.reserve(static_cast<size_t>(n_genes) * 20);
  out_a.reserve(static_cast<size_t>(n_genes) * 20);
  std::vector<int> q_hits;
  q_hits.reserve(256);

  for (int qi = 0; qi < n_genes; ++qi) {
    const int glv = g_chr[static_cast<size_t>(qi)];
    if (glv < 1 || glv > map_sz) continue;
    const int plv = map_p[glv - 1];
    if (plv < 1 || plv > n_plev) continue;
    const auto& vec = chr_peaks[static_cast<size_t>(plv)];
    if (vec.empty()) continue;

    // Exact Bioconductor resize(seRNA, 2 * maxDist + 1, "center") for width = 1 (general width supported)
    const int64_t gw = static_cast<int64_t>(gw_p[qi]);
    const int64_t new_w = 2 * max_dist + 1;
    const int64_t diff = gw - new_w;
    // Floor division by 2 matching R `%/% 2L` for negative numbers
    const int64_t shift = (diff >= 0) ? (diff / 2) : -((-diff + 1) / 2);
    const int64_t q_lo = static_cast<int64_t>(gs_p[qi]) + shift;
    const int64_t q_hi = q_lo + new_w - 1;

    auto it = std::lower_bound(vec.begin(), vec.end(), q_lo,
                               [](const PeakMid& a, int64_t val) { return a.pos < val; });
    q_hits.clear();
    for (; it != vec.end() && it->pos <= q_hi; ++it) {
      q_hits.push_back(it->idx1);
    }
    if (q_hits.size() > 1) {
      std::sort(q_hits.begin(), q_hits.end());
    }
    const int q1 = qi + 1;
    for (int sh : q_hits) {
      out_b.push_back(q1);
      out_a.push_back(sh);
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("B") = Rcpp::wrap(out_b),
    Rcpp::Named("A") = Rcpp::wrap(out_a)
  );
}

}  // namespace

// [[Rcpp::export]]
SEXP az_archr_exec(int op, Rcpp::List args) {
  switch (op) {
    case 1: return az_archr_determine_overlap(args);
    case 2: return az_archr_accum_v2(args);
    case 3: return az_archr_normalize_group_mat(args);
    case 4: return az_archr_cor_and_stats(args);
    case 5: return az_archr_alloc_group_mat(args);
    case 6: return az_archr_read_accum_h5_v2(args);
    case 7: return az_archr_save_rds_fast(args);
    case 8: return az_archr_compute_knn(args);
    case 9: return az_archr_find_overlaps(args);
    case 10: return az_archr_read_accum_h5_dual(args);
    default: Rcpp::stop("az_archr_exec: unknown op %d", op);
  }
  return R_NilValue;
}
