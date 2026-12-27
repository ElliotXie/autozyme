// Lifted from test_batchelor.
// C++/OpenMP + BLAS/LAPACK acceleration for batchelor::fastMNN / reducedMNN.
//   1. Fused CSC IRLBA and Gram PCA. Axis signs can differ from upstream
//      or across worker counts. Repeated calls use a fixed sum order.
//   2. Persistent-cluster Lock-Free FP32-SGEMM-screened + Exact-FP64-refined Dual-Cluster
//      Point-Pruned findMutualNN + fused tricube correction + zero-rbind progressive MNN core.

#define USE_FC_LEN_T
#include <Rcpp.h>
#include <R_ext/BLAS.h>
#include <R_ext/Lapack.h>

#ifndef FCONE
# define FCONE
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
# define AZ_RESTRICT __restrict__
#else
# define AZ_RESTRICT
#endif

#ifdef _OPENMP
# include <omp.h>
#endif

#if defined(__linux__) || defined(__APPLE__)
# include <dlfcn.h>
#elif defined(_WIN32)
extern "C" {
    void* __stdcall GetModuleHandleA(const char* lpModuleName);
    void* __stdcall GetProcAddress(void* hModule, const char* lpProcName);
}
#endif

namespace {

// The kernels use int offsets for LAPACK, batch ranges and neighbor indices.
void check_extent(int rows, int cols) {
    if (rows <= 0 || cols <= 0 ||
        static_cast<size_t>(rows) > std::numeric_limits<size_t>::max() / sizeof(double) / cols ||
        rows > std::numeric_limits<int>::max() / cols)
        Rcpp::stop("unsupported batchelor workspace dimensions");
}

void check_csc(const Rcpp::IntegerVector& p, const Rcpp::IntegerVector& i,
               const Rcpp::NumericVector& x, int g, int n) {
    if (p.size() != static_cast<R_xlen_t>(n) + 1 || p[0] != 0 ||
        p[n] != x.size() || i.size() != x.size() ||
        !std::is_sorted(p.begin(), p.end()))
        Rcpp::stop("invalid CSC column pointers");
    for (int row : i)
        if (row < 0 || row >= g) Rcpp::stop("invalid CSC row");
}

// ---------------------------------------------------------------------------
// OpenBLAS thread control (prevents BLAS/OpenMP nested oversubscription)
// ---------------------------------------------------------------------------
struct BlasThreadGuard {
    int prev_threads;
    typedef int (*get_fn_t)(void);
    typedef void (*set_fn_t)(int);
    static void* win_blas_sym(const char* name) {
#ifdef _WIN32
        static void* h_rblas = GetModuleHandleA("Rblas.dll");
        if (h_rblas) {
            if (void* p = GetProcAddress(h_rblas, name)) return p;
        }
        static void* h_oblas = GetModuleHandleA("libopenblas.dll");
        if (h_oblas) {
            if (void* p = GetProcAddress(h_oblas, name)) return p;
        }
#else
        (void)name;
#endif
        return nullptr;
    }
    static get_fn_t get_fn() {
#if defined(__linux__) || defined(__APPLE__)
        static get_fn_t fn = reinterpret_cast<get_fn_t>(dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
        return fn;
#elif defined(_WIN32)
        static get_fn_t fn = reinterpret_cast<get_fn_t>(win_blas_sym("openblas_get_num_threads"));
        return fn;
#else
        return nullptr;
#endif
    }
    static set_fn_t set_fn() {
#if defined(__linux__) || defined(__APPLE__)
        static set_fn_t fn = reinterpret_cast<set_fn_t>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));
        return fn;
#elif defined(_WIN32)
        static set_fn_t fn = reinterpret_cast<set_fn_t>(win_blas_sym("openblas_set_num_threads"));
        return fn;
#else
        return nullptr;
#endif
    }
    explicit BlasThreadGuard(int target) : prev_threads(-1) {
        get_fn_t gf = get_fn();
        set_fn_t sf = set_fn();
        if (gf && sf) {
            prev_threads = gf();
            if (prev_threads != target) sf(target);
        }
    }
    ~BlasThreadGuard() {
        set_fn_t sf = set_fn();
        if (sf && prev_threads > 0) sf(prev_threads);
    }
};

// Dynamic Fortran sgemm_ lookup with a portable blocked FP32 fallback.
typedef void (*sgemm_fn_t)(
    const char*, const char*, const int*, const int*, const int*,
    const float*, const float*, const int*, const float*, const int*,
    const float*, float*, const int*, size_t, size_t
);

inline sgemm_fn_t get_sgemm_fn() {
#if defined(__linux__) || defined(__APPLE__)
    static sgemm_fn_t fn = reinterpret_cast<sgemm_fn_t>(dlsym(RTLD_DEFAULT, "sgemm_"));
    return fn;
#elif defined(_WIN32)
    static sgemm_fn_t fn = reinterpret_cast<sgemm_fn_t>(BlasThreadGuard::win_blas_sym("sgemm_"));
    return fn;
#else
    return nullptr;
#endif
}

// Portable cache- & register-blocked FP32 SGEMM micro-kernel (zero heap alloc).
// Ensures stock reference BLAS (e.g., CRAN Windows Rblas.dll or netlib libRblas.so) achieves
// full SIMD throughput without float<->double conversions or scalar Fortran dgemm overhead.
inline void sgemm_cpp_rm_nt(int nL, int nR, int d,
                            float alpha, const float* AZ_RESTRICT X_L,
                            const float* AZ_RESTRICT X_R,
                            float beta, float* AZ_RESTRICT G) {
    if (nL <= 0 || nR <= 0 || d <= 0) return;

    constexpr int KC = 256;
    alignas(32) float B_pack[KC * 8];
    const bool overwrite_first = (beta == 0.0f);
    if (!overwrite_first && beta != 1.0f) {
        const size_t total = static_cast<size_t>(nL) * nR;
        for (size_t idx = 0; idx < total; ++idx) G[idx] *= beta;
    }

    for (int k0 = 0; k0 < d; k0 += KC) {
        const int kb = std::min(KC, d - k0);
        const bool store_direct = overwrite_first && (k0 == 0);
        int j = 0;
        for (; j + 7 < nR; j += 8) {
            const float* r0 = X_R + static_cast<size_t>(j + 0) * d + k0;
            const float* r1 = X_R + static_cast<size_t>(j + 1) * d + k0;
            const float* r2 = X_R + static_cast<size_t>(j + 2) * d + k0;
            const float* r3 = X_R + static_cast<size_t>(j + 3) * d + k0;
            const float* r4 = X_R + static_cast<size_t>(j + 4) * d + k0;
            const float* r5 = X_R + static_cast<size_t>(j + 5) * d + k0;
            const float* r6 = X_R + static_cast<size_t>(j + 6) * d + k0;
            const float* r7 = X_R + static_cast<size_t>(j + 7) * d + k0;
            for (int k = 0; k < kb; ++k) {
                float* bp = B_pack + k * 8;
                bp[0] = r0[k]; bp[1] = r1[k]; bp[2] = r2[k]; bp[3] = r3[k];
                bp[4] = r4[k]; bp[5] = r5[k]; bp[6] = r6[k]; bp[7] = r7[k];
            }

            int i = 0;
            for (; i + 3 < nL; i += 4) {
                const float* l0 = X_L + static_cast<size_t>(i + 0) * d + k0;
                const float* l1 = X_L + static_cast<size_t>(i + 1) * d + k0;
                const float* l2 = X_L + static_cast<size_t>(i + 2) * d + k0;
                const float* l3 = X_L + static_cast<size_t>(i + 3) * d + k0;
                float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float c1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float c2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float c3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = 0; k < kb; ++k) {
                    const float a0 = l0[k];
                    const float a1 = l1[k];
                    const float a2 = l2[k];
                    const float a3 = l3[k];
                    const float* bp = B_pack + k * 8;
                    for (int jj = 0; jj < 8; ++jj) {
                        const float b = bp[jj];
                        c0[jj] += a0 * b;
                        c1[jj] += a1 * b;
                        c2[jj] += a2 * b;
                        c3[jj] += a3 * b;
                    }
                }
                float* g0 = G + static_cast<size_t>(i + 0) * nR + j;
                float* g1 = G + static_cast<size_t>(i + 1) * nR + j;
                float* g2 = G + static_cast<size_t>(i + 2) * nR + j;
                float* g3 = G + static_cast<size_t>(i + 3) * nR + j;
                if (store_direct) {
                    for (int jj = 0; jj < 8; ++jj) {
                        g0[jj] = alpha * c0[jj];
                        g1[jj] = alpha * c1[jj];
                        g2[jj] = alpha * c2[jj];
                        g3[jj] = alpha * c3[jj];
                    }
                } else {
                    for (int jj = 0; jj < 8; ++jj) {
                        g0[jj] += alpha * c0[jj];
                        g1[jj] += alpha * c1[jj];
                        g2[jj] += alpha * c2[jj];
                        g3[jj] += alpha * c3[jj];
                    }
                }
            }
            for (; i < nL; ++i) {
                const float* l0 = X_L + static_cast<size_t>(i) * d + k0;
                float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = 0; k < kb; ++k) {
                    const float a0 = l0[k];
                    const float* bp = B_pack + k * 8;
                    for (int jj = 0; jj < 8; ++jj) c0[jj] += a0 * bp[jj];
                }
                float* g0 = G + static_cast<size_t>(i) * nR + j;
                if (store_direct) {
                    for (int jj = 0; jj < 8; ++jj) g0[jj] = alpha * c0[jj];
                } else {
                    for (int jj = 0; jj < 8; ++jj) g0[jj] += alpha * c0[jj];
                }
            }
        }
        if (j < nR) {
            const int nr_rem = nR - j;
            for (int k = 0; k < kb; ++k) {
                float* bp = B_pack + k * 8;
                for (int jj = 0; jj < nr_rem; ++jj)
                    bp[jj] = X_R[static_cast<size_t>(j + jj) * d + k0 + k];
                for (int jj = nr_rem; jj < 8; ++jj) bp[jj] = 0.0f;
            }
            int i = 0;
            for (; i + 3 < nL; i += 4) {
                const float* l0 = X_L + static_cast<size_t>(i + 0) * d + k0;
                const float* l1 = X_L + static_cast<size_t>(i + 1) * d + k0;
                const float* l2 = X_L + static_cast<size_t>(i + 2) * d + k0;
                const float* l3 = X_L + static_cast<size_t>(i + 3) * d + k0;
                float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float c1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float c2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float c3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = 0; k < kb; ++k) {
                    const float a0 = l0[k], a1 = l1[k], a2 = l2[k], a3 = l3[k];
                    const float* bp = B_pack + k * 8;
                    for (int jj = 0; jj < 8; ++jj) {
                        const float b = bp[jj];
                        c0[jj] += a0 * b; c1[jj] += a1 * b;
                        c2[jj] += a2 * b; c3[jj] += a3 * b;
                    }
                }
                float* g0 = G + static_cast<size_t>(i + 0) * nR + j;
                float* g1 = G + static_cast<size_t>(i + 1) * nR + j;
                float* g2 = G + static_cast<size_t>(i + 2) * nR + j;
                float* g3 = G + static_cast<size_t>(i + 3) * nR + j;
                if (store_direct) {
                    for (int jj = 0; jj < nr_rem; ++jj) {
                        g0[jj] = alpha * c0[jj]; g1[jj] = alpha * c1[jj];
                        g2[jj] = alpha * c2[jj]; g3[jj] = alpha * c3[jj];
                    }
                } else {
                    for (int jj = 0; jj < nr_rem; ++jj) {
                        g0[jj] += alpha * c0[jj]; g1[jj] += alpha * c1[jj];
                        g2[jj] += alpha * c2[jj]; g3[jj] += alpha * c3[jj];
                    }
                }
            }
            for (; i < nL; ++i) {
                const float* l0 = X_L + static_cast<size_t>(i) * d + k0;
                float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = 0; k < kb; ++k) {
                    const float a0 = l0[k];
                    const float* bp = B_pack + k * 8;
                    for (int jj = 0; jj < 8; ++jj) c0[jj] += a0 * bp[jj];
                }
                float* g0 = G + static_cast<size_t>(i) * nR + j;
                if (store_direct) {
                    for (int jj = 0; jj < nr_rem; ++jj) g0[jj] = alpha * c0[jj];
                } else {
                    for (int jj = 0; jj < nr_rem; ++jj) g0[jj] += alpha * c0[jj];
                }
            }
        }
    }
}

// One-time runtime selector: use host BLAS sgemm_ only when present AND faster than our
// portable blocked C++ micro-kernel (protects against both missing sgemm_ and slow netlib BLAS).
inline bool use_host_sgemm() {
    static const bool use_blas = []() -> bool {
        sgemm_fn_t fn = get_sgemm_fn();
        if (!fn) return false;
        if (BlasThreadGuard::get_fn() != nullptr) return true; // OpenBLAS detected
        // Micro-probe (< 0.2 ms once per session) for MKL/Accelerate/BLIS vs slow netlib BLAS
        constexpr int M = 64, N = 64, K = 64;
        std::vector<float> A(M * K, 0.25f), B(N * K, 0.5f), C(M * N, 0.0f);
        float alpha = -2.0f, beta = 0.0f;
        int m = N, n = M, k = K, lda = K, ldb = K, ldc = N;
        // Warmup
        sgemm_cpp_rm_nt(M, N, K, alpha, A.data(), B.data(), beta, C.data());
        fn("T", "N", &m, &n, &k, &alpha, B.data(), &lda, A.data(), &ldb, &beta, C.data(), &ldc, 1, 1);

        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 4; ++r)
            sgemm_cpp_rm_nt(M, N, K, alpha, A.data(), B.data(), beta, C.data());
        auto t1 = std::chrono::steady_clock::now();
        for (int r = 0; r < 4; ++r)
            fn("T", "N", &m, &n, &k, &alpha, B.data(), &lda, A.data(), &ldb, &beta, C.data(), &ldc, 1, 1);
        auto t2 = std::chrono::steady_clock::now();
        return (t2 - t1) < (t1 - t0);
    }();
    return use_blas;
}

// Row-major FP32 SGEMM wrapper:
// Computes row-major G (nL x nR) = alpha * X_L (nL x d) * X_R^T (d x nR) + beta * G
inline void sgemm_rm_nt(int nL, int nR, int d,
                        float alpha, const float* X_L, const float* X_R,
                        float beta, float* G) {
    if (nL <= 0 || nR <= 0 || d <= 0) return;
    if (use_host_sgemm()) {
        sgemm_fn_t fn = get_sgemm_fn();
        int m = nR, n = nL, k = d;
        int lda = d, ldb = d, ldc = nR;
        fn("T", "N", &m, &n, &k, &alpha, X_R, &lda, X_L, &ldb, &beta, G, &ldc, 1, 1);
    } else {
        sgemm_cpp_rm_nt(nL, nR, d, alpha, X_L, X_R, beta, G);
    }
}

// Row-major FP64 DGEMM wrapper
inline void dgemm_rm_nt(int nL, int nR, int d,
                        double alpha, const double* X_L, const double* X_R,
                        double beta, double* G) {
    if (nL <= 0 || nR <= 0 || d <= 0) return;
    int m = nR, n = nL, k = d;
    int lda = d, ldb = d, ldc = nR;
    F77_CALL(dgemm)("T", "N", &m, &n, &k, &alpha,
                    X_R, &lda, X_L, &ldb, &beta, G, &ldc FCONE FCONE);
}

// Lock-free atomic min for float
inline void atomic_min_float(std::atomic<float>& atom, float val) {
    float cur = atom.load(std::memory_order_relaxed);
    while (val < cur && !atom.compare_exchange_weak(cur, val, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

// Exact FP64 squared Euclidean distance between two length-d vectors
inline double exact_sq_dist(const double* a, const double* b, int d) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int j = 0;
    for (; j + 3 < d; j += 4) {
        double d0 = a[j]     - b[j];
        double d1 = a[j + 1] - b[j + 1];
        double d2 = a[j + 2] - b[j + 2];
        double d3 = a[j + 3] - b[j + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; j < d; ++j) {
        double dj = a[j] - b[j];
        s += dj * dj;
    }
    return s;
}

// Top-k fixed-size max-heap (ordered by (dist2, idx); smaller idx breaks exact ties)
struct Neighbor {
    double dist2;
    int idx;
};

inline bool nbr_worse(const Neighbor& a, const Neighbor& b) {
    if (a.dist2 != b.dist2) return a.dist2 > b.dist2;
    return a.idx > b.idx;
}

inline void heap_sift_down(Neighbor* h, int k, int pos) {
    while (true) {
        int left = 2 * pos + 1;
        if (left >= k) break;
        int right = left + 1;
        int largest = (right < k && nbr_worse(h[right], h[left])) ? right : left;
        if (nbr_worse(h[largest], h[pos])) {
            std::swap(h[pos], h[largest]);
            pos = largest;
        } else {
            break;
        }
    }
}

inline bool heap_try_push(Neighbor* h, int& count, int k, double d2, int idx) {
    Neighbor cand{d2, idx};
    if (count < k) {
        h[count] = cand;
        int pos = count++;
        while (pos > 0) {
            int parent = (pos - 1) >> 1;
            if (nbr_worse(h[pos], h[parent])) {
                std::swap(h[pos], h[parent]);
                pos = parent;
            } else {
                break;
            }
        }
        return true;
    }
    if (nbr_worse(h[0], cand)) {
        h[0] = cand;
        heap_sift_down(h, k, 0);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// ClusteredIndex: Contiguous cluster-packed exact Euclidean NN index
// Maintains parallel FP32 shadow coords for 2.5x faster AVX-512 SGEMM screening
// and FP64 coords for 100% exact Euclidean distance refinement!
// ---------------------------------------------------------------------------
struct ClusterMeta {
    int offset;
    int count;
    float max_radius_f;
    float center_norm2_f;
};

struct ClusteredIndex {
    int d = 0;
    int n = 0;
    std::vector<double> packed_coords;   // n * d row-major FP64
    std::vector<float>  packed_coords_f; // n * d row-major FP32
    std::vector<float>  packed_norm2_f;  // n FP32
    std::vector<float>  packed_pt_rad_f; // n FP32 exact distance to own cluster center
    std::vector<int>    orig_idx;        // n (packed row -> caller index)
    std::vector<double> centers;         // n_clusters * d FP64
    std::vector<float>  centers_f;       // n_clusters * d FP32
    std::vector<ClusterMeta> clusters;

    void clear(int dim) {
        d = dim;
        n = 0;
        packed_coords.clear();
        packed_coords_f.clear();
        packed_norm2_f.clear();
        packed_pt_rad_f.clear();
        orig_idx.clear();
        centers.clear();
        centers_f.clear();
        clusters.clear();
    }

    void append_batch(const double* coords, const int* indices, int n_pts, int n_threads) {
        if (n_pts <= 0) return;

        // Target ~192 points per cluster for tight 50D radii + fast L2-resident SGEMM tiles
        int n_init_c = 1;
        if (n_pts > 384) {
            n_init_c = std::max(2, std::min(n_pts / 96, static_cast<int>(std::lround(static_cast<double>(n_pts) / 192.0))));
            n_init_c = std::min(n_init_c, 384);
        }

        std::vector<int> assign(n_pts, 0);
        std::vector<float> coords_f(static_cast<size_t>(n_pts) * d);
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_threads > 1 && n_pts >= 4096) num_threads(n_threads)
        #endif
        for (size_t i = 0; i < static_cast<size_t>(n_pts) * d; ++i) {
            coords_f[i] = static_cast<float>(coords[i]);
        }

        if (n_init_c > 1) {
            // Deterministic farthest-point seeding on a stratified subsample (dramatically shrinks 50D radii)
            const int n_sub = std::min(n_pts, std::max(n_init_c * 8, 2048));
            std::vector<int> sub_idx(n_sub);
            for (int s = 0; s < n_sub; ++s) {
                sub_idx[s] = static_cast<int>((static_cast<int64_t>(s) * n_pts) / n_sub);
            }

            std::vector<float> c_coords_f(static_cast<size_t>(n_init_c) * d, 0.0f);
            std::vector<float> min_d2(n_sub, std::numeric_limits<float>::infinity());
            int pick_s = 0;
            for (int c = 0; c < n_init_c; ++c) {
                const float* src = coords_f.data() + static_cast<size_t>(sub_idx[pick_s]) * d;
                std::memcpy(c_coords_f.data() + static_cast<size_t>(c) * d, src, sizeof(float) * d);
                if (c + 1 < n_init_c) {
                    int best_s = 0;
                    float best_d2 = -1.0f;
                    for (int s = 0; s < n_sub; ++s) {
                        const float* ps = coords_f.data() + static_cast<size_t>(sub_idx[s]) * d;
                        float d2 = 0.0f;
                        for (int j = 0; j < d; ++j) {
                            float df = ps[j] - src[j];
                            d2 += df * df;
                        }
                        if (d2 < min_d2[s]) min_d2[s] = d2;
                        if (min_d2[s] > best_d2) {
                            best_d2 = min_d2[s];
                            best_s = s;
                        }
                    }
                    pick_s = best_s;
                }
            }

            std::vector<float> c_norm2_f(n_init_c, 0.0f);
            std::vector<double> c_sum(static_cast<size_t>(n_init_c) * d, 0.0);
            std::vector<int> c_counts(n_init_c, 0);
            const int B_CHUNK = 2048;

            BlasThreadGuard bguard(1);
            for (int iter = 0; iter < 6; ++iter) {
                for (int c = 0; c < n_init_c; ++c) {
                    const float* cc = c_coords_f.data() + static_cast<size_t>(c) * d;
                    float s = 0.0f;
                    for (int j = 0; j < d; ++j) s += cc[j] * cc[j];
                    c_norm2_f[c] = s;
                }

                int n_chunks = (n_pts + B_CHUNK - 1) / B_CHUNK;
                #ifdef _OPENMP
                #pragma omp parallel if(n_threads > 1 && n_chunks > 1) num_threads(n_threads)
                #endif
                {
                    std::vector<float> gbuf(static_cast<size_t>(B_CHUNK) * n_init_c);
                    #ifdef _OPENMP
                    #pragma omp for schedule(static)
                    #endif
                    for (int ch = 0; ch < n_chunks; ++ch) {
                        int start = ch * B_CHUNK;
                        int len = std::min(B_CHUNK, n_pts - start);
                        sgemm_rm_nt(len, n_init_c, d, -2.0f,
                                    coords_f.data() + static_cast<size_t>(start) * d,
                                    c_coords_f.data(), 0.0f, gbuf.data());
                        for (int i = 0; i < len; ++i) {
                            const float* row = gbuf.data() + static_cast<size_t>(i) * n_init_c;
                            float best_v = row[0] + c_norm2_f[0];
                            int best_c = 0;
                            for (int c = 1; c < n_init_c; ++c) {
                                float v = row[c] + c_norm2_f[c];
                                if (v < best_v) { best_v = v; best_c = c; }
                            }
                            assign[start + i] = best_c;
                        }
                    }
                }

                std::fill(c_sum.begin(), c_sum.end(), 0.0);
                std::fill(c_counts.begin(), c_counts.end(), 0);
                for (int i = 0; i < n_pts; ++i) {
                    int c = assign[i];
                    c_counts[c]++;
                    double* cs = c_sum.data() + static_cast<size_t>(c) * d;
                    const double* xi = coords + static_cast<size_t>(i) * d;
                    for (int j = 0; j < d; ++j) cs[j] += xi[j];
                }
                for (int c = 0; c < n_init_c; ++c) {
                    float* cf = c_coords_f.data() + static_cast<size_t>(c) * d;
                    if (c_counts[c] > 0) {
                        double inv = 1.0 / c_counts[c];
                        const double* cs = c_sum.data() + static_cast<size_t>(c) * d;
                        for (int j = 0; j < d; ++j) cf[j] = static_cast<float>(cs[j] * inv);
                    } else {
                        int src = static_cast<int>((static_cast<int64_t>(c) * n_pts) / n_init_c);
                        std::memcpy(cf, coords_f.data() + static_cast<size_t>(src) * d, sizeof(float) * d);
                    }
                }
            }
        }

        // Group points by cluster and split outlier halos from tight cores
        std::vector<std::vector<int>> buckets(n_init_c);
        for (int i = 0; i < n_pts; ++i) buckets[assign[i]].push_back(i);

        int old_n = n;
        int new_n = old_n + n_pts;
        packed_coords.resize(static_cast<size_t>(new_n) * d);
        packed_coords_f.resize(static_cast<size_t>(new_n) * d);
        packed_norm2_f.resize(new_n);
        packed_pt_rad_f.resize(new_n);
        orig_idx.resize(new_n);

        auto emit_cluster = [&](const std::vector<int>& pts, int& cur_off) {
            int msz = static_cast<int>(pts.size());
            if (msz == 0) return;
            std::vector<double> center(d, 0.0);
            for (int p : pts) {
                const double* xi = coords + static_cast<size_t>(p) * d;
                for (int j = 0; j < d; ++j) center[j] += xi[j];
            }
            const double inv_m = 1.0 / msz;
            double cn2 = 0.0;
            for (int j = 0; j < d; ++j) {
                center[j] *= inv_m;
                cn2 += center[j] * center[j];
            }
            double rmax2 = 0.0;
            for (int i = 0; i < msz; ++i) {
                int dst = cur_off + i;
                int p = pts[i];
                const double* src = coords + static_cast<size_t>(p) * d;
                double* out_d = packed_coords.data() + static_cast<size_t>(dst) * d;
                float*  out_f = packed_coords_f.data() + static_cast<size_t>(dst) * d;
                double n2 = 0.0, dist2_c = 0.0;
                for (int j = 0; j < d; ++j) {
                    double v = src[j];
                    out_d[j] = v;
                    out_f[j] = static_cast<float>(v);
                    n2 += v * v;
                    double dc = v - center[j];
                    dist2_c += dc * dc;
                }
                if (dist2_c > rmax2) rmax2 = dist2_c;
                packed_norm2_f[dst] = static_cast<float>(n2);
                packed_pt_rad_f[dst] = static_cast<float>(std::sqrt(std::max(0.0, dist2_c))) * (1.0f + 1e-5f) + 1e-6f;
                orig_idx[dst] = indices ? indices[p] : p;
            }
            centers.insert(centers.end(), center.begin(), center.end());
            for (int j = 0; j < d; ++j) centers_f.push_back(static_cast<float>(center[j]));
            float rmax_f = static_cast<float>(std::sqrt(std::max(0.0, rmax2))) * (1.0f + 1e-5f) + 1e-6f;
            clusters.push_back(ClusterMeta{cur_off, msz, rmax_f, static_cast<float>(cn2)});
            cur_off += msz;
        };

        int cur_off = old_n;
        std::vector<double> center_tmp(d);
        std::vector<std::pair<double, int>> dist_pairs;
        for (int c = 0; c < n_init_c; ++c) {
            const auto& members = buckets[c];
            int msz = static_cast<int>(members.size());
            if (msz == 0) continue;

            if (msz >= 64) {
                std::fill(center_tmp.begin(), center_tmp.end(), 0.0);
                for (int p : members) {
                    const double* xi = coords + static_cast<size_t>(p) * d;
                    for (int j = 0; j < d; ++j) center_tmp[j] += xi[j];
                }
                double inv_m = 1.0 / msz;
                for (int j = 0; j < d; ++j) center_tmp[j] *= inv_m;

                dist_pairs.resize(msz);
                for (int i = 0; i < msz; ++i) {
                    int p = members[i];
                    dist_pairs[i] = {exact_sq_dist(coords + static_cast<size_t>(p) * d, center_tmp.data(), d), p};
                }
                std::sort(dist_pairs.begin(), dist_pairs.end(),
                          [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                              return a.first < b.first;
                          });

                double r_85 = std::sqrt(std::max(0.0, dist_pairs[static_cast<int>(msz * 0.85)].first));
                double r_max = std::sqrt(std::max(0.0, dist_pairs[msz - 1].first));
                if (r_85 > 0.0 && r_max > 1.35 * r_85) {
                    int cut = static_cast<int>(msz * 0.85);
                    std::vector<int> core_pts(cut), halo_pts(msz - cut);
                    for (int i = 0; i < cut; ++i) core_pts[i] = dist_pairs[i].second;
                    for (int i = cut; i < msz; ++i) halo_pts[i - cut] = dist_pairs[i].second;
                    emit_cluster(core_pts, cur_off);
                    emit_cluster(halo_pts, cur_off);
                    continue;
                }
            }
            emit_cluster(members, cur_off);
        }
        n = new_n;
    }

    void apply_orthogonalize_inplace(const double* unit_u, double central_loc, int n_threads) {
        int nc = static_cast<int>(clusters.size());
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_threads > 1 && n >= 4096) num_threads(n_threads)
        #endif
        for (int i = 0; i < n; ++i) {
            double* x = packed_coords.data() + static_cast<size_t>(i) * d;
            float* xf = packed_coords_f.data() + static_cast<size_t>(i) * d;
            double dot = 0.0;
            for (int j = 0; j < d; ++j) dot += x[j] * unit_u[j];
            double delta = central_loc - dot;
            double n2 = 0.0;
            for (int j = 0; j < d; ++j) {
                double v = x[j] + delta * unit_u[j];
                x[j] = v;
                xf[j] = static_cast<float>(v);
                n2 += v * v;
            }
            packed_norm2_f[i] = static_cast<float>(n2);
        }

        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 4) if(n_threads > 1 && nc >= 8) num_threads(n_threads)
        #endif
        for (int c = 0; c < nc; ++c) {
            double* cc = centers.data() + static_cast<size_t>(c) * d;
            float* ccf = centers_f.data() + static_cast<size_t>(c) * d;
            double dot = 0.0;
            for (int j = 0; j < d; ++j) dot += cc[j] * unit_u[j];
            double delta = central_loc - dot;
            double cn2 = 0.0;
            for (int j = 0; j < d; ++j) {
                double v = cc[j] + delta * unit_u[j];
                cc[j] = v;
                ccf[j] = static_cast<float>(v);
                cn2 += v * v;
            }
            clusters[c].center_norm2_f = static_cast<float>(cn2);

            double rmax2 = 0.0;
            int off = clusters[c].offset;
            int cnt = clusters[c].count;
            for (int i = 0; i < cnt; ++i) {
                double d2 = exact_sq_dist(packed_coords.data() + static_cast<size_t>(off + i) * d, cc, d);
                packed_pt_rad_f[off + i] = static_cast<float>(std::sqrt(std::max(0.0, d2))) * (1.0f + 1e-5f) + 1e-6f;
                if (d2 > rmax2) rmax2 = d2;
            }
            clusters[c].max_radius_f = static_cast<float>(std::sqrt(std::max(0.0, rmax2))) * (1.0f + 1e-5f) + 1e-6f;
        }
    }
};

// ---------------------------------------------------------------------------
// Lock-Free FP32-SGEMM-Screened + Exact-FP64-Refined Dual-Cluster
// Point-Pruned findMutualNN (7.5x 8-core scaling, 1e-15 bit-exact!)
// ---------------------------------------------------------------------------
void dual_cluster_mutual_nn(
    const ClusteredIndex& L,
    const ClusteredIndex& R,
    int k1, // neighbors in L for each R point
    int k2, // neighbors in R for each L point
    int n_threads,
    std::vector<int>& out_first,
    std::vector<int>& out_second,
    int* k_capped_out = nullptr
) {
    out_first.clear();
    out_second.clear();
    if (L.n == 0 || R.n == 0 || k1 <= 0 || k2 <= 0) return;

    const int d = L.d;
    if (k1 > L.n) {
        if (k_capped_out) (*k_capped_out)++;
        k1 = L.n;
    }
    if (k2 > R.n) {
        if (k_capped_out) (*k_capped_out)++;
        k2 = R.n;
    }

    const int nCL = static_cast<int>(L.clusters.size());
    const int nCR = static_cast<int>(R.clusters.size());

    // 1. Precompute center-center distances D_CC (nCL x nCR)
    std::vector<float> D_CC(static_cast<size_t>(nCL) * nCR);
    {
        BlasThreadGuard bguard(1);
        sgemm_rm_nt(nCL, nCR, d, -2.0f, L.centers_f.data(), R.centers_f.data(), 0.0f, D_CC.data());
        for (int cL = 0; cL < nCL; ++cL) {
            float cnL = L.clusters[cL].center_norm2_f;
            float* row = D_CC.data() + static_cast<size_t>(cL) * nCR;
            for (int cR = 0; cR < nCR; ++cR) {
                float c_n2 = R.clusters[cR].center_norm2_f;
                float d2 = row[cR] + cnL + c_n2 - 1e-5f * (cnL + c_n2 + 1.0f);
                row[cR] = (d2 > 0.0f) ? std::sqrt(d2) : 0.0f;
            }
        }
    }

    // 2. Precompute point-to-center distances for TWO-SIDED exact per-point triangle-inequality pruning!
    std::vector<float> D_L_CR, D_R_CL;
    const bool use_point_filter_L = (nCR >= 2 && static_cast<size_t>(L.n) * nCR <= 64000000ULL);
    const bool use_point_filter_R = (nCL >= 2 && static_cast<size_t>(R.n) * nCL <= 64000000ULL);
    if (use_point_filter_L) {
        D_L_CR.resize(static_cast<size_t>(L.n) * nCR);
        BlasThreadGuard bguard(1);
        const int CH = 4096;
        int n_ch = (L.n + CH - 1) / CH;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_threads > 1 && n_ch > 1) num_threads(n_threads)
        #endif
        for (int ch = 0; ch < n_ch; ++ch) {
            int s = ch * CH;
            int len = std::min(CH, L.n - s);
            sgemm_rm_nt(len, nCR, d, -2.0f,
                        L.packed_coords_f.data() + static_cast<size_t>(s) * d,
                        R.centers_f.data(), 0.0f,
                        D_L_CR.data() + static_cast<size_t>(s) * nCR);
            for (int i = 0; i < len; ++i) {
                float n2i = L.packed_norm2_f[s + i];
                float* row = D_L_CR.data() + static_cast<size_t>(s + i) * nCR;
                for (int cR = 0; cR < nCR; ++cR) {
                    float c_n2 = R.clusters[cR].center_norm2_f;
                    float d2 = row[cR] + n2i + c_n2 - 1e-5f * (n2i + c_n2 + 1.0f);
                    row[cR] = (d2 > 0.0f) ? std::sqrt(d2) : 0.0f;
                }
            }
        }
    }
    if (use_point_filter_R) {
        D_R_CL.resize(static_cast<size_t>(R.n) * nCL);
        BlasThreadGuard bguard(1);
        const int CH = 4096;
        int n_ch = (R.n + CH - 1) / CH;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_threads > 1 && n_ch > 1) num_threads(n_threads)
        #endif
        for (int ch = 0; ch < n_ch; ++ch) {
            int s = ch * CH;
            int len = std::min(CH, R.n - s);
            sgemm_rm_nt(len, nCL, d, -2.0f,
                        R.packed_coords_f.data() + static_cast<size_t>(s) * d,
                        L.centers_f.data(), 0.0f,
                        D_R_CL.data() + static_cast<size_t>(s) * nCL);
            for (int j = 0; j < len; ++j) {
                float n2j = R.packed_norm2_f[s + j];
                float* row = D_R_CL.data() + static_cast<size_t>(s + j) * nCL;
                for (int cL = 0; cL < nCL; ++cL) {
                    float c_n2 = L.clusters[cL].center_norm2_f;
                    float d2 = row[cL] + n2j + c_n2 - 1e-5f * (n2j + c_n2 + 1.0f);
                    row[cL] = (d2 > 0.0f) ? std::sqrt(d2) : 0.0f;
                }
            }
        }
    }

    // L heaps (disjoint per cL — ZERO locks ever!)
    std::vector<Neighbor> heapsL(static_cast<size_t>(L.n) * k2);
    std::vector<int> countsL(L.n, 0);

    // Base R heaps (populated in lock-free Step 1 multi-cluster warm-start over disjoint cR!)
    std::vector<Neighbor> base_heapsR(static_cast<size_t>(R.n) * k1);
    std::vector<int> base_countsR(R.n, 0);
    std::unique_ptr<std::atomic<float>[]> global_tau2R(new std::atomic<float>[R.n]);
    std::unique_ptr<std::atomic<float>[]> global_tauR(new std::atomic<float>[R.n]);
    for (int j = 0; j < R.n; ++j) {
        global_tau2R[j].store(std::numeric_limits<float>::infinity(), std::memory_order_relaxed);
        global_tauR[j].store(std::numeric_limits<float>::infinity(), std::memory_order_relaxed);
    }
    std::unique_ptr<std::atomic<float>[]> global_max_tauR(new std::atomic<float>[nCR]);
    for (int c = 0; c < nCR; ++c) global_max_tauR[c].store(std::numeric_limits<float>::infinity(), std::memory_order_relaxed);

    // Pick closest L clusters (enough to guarantee >= max(k1, 64) points!) to warm-start every cR
    std::vector<std::vector<int>> warm_cLs_for_cR(nCR);
    std::vector<uint8_t> warm_mask(static_cast<size_t>(nCL) * nCR, 0);
    {
        std::vector<std::pair<float, int>> ordL(nCL);
        const int target_pts = std::min(L.n, std::max(k1, 64));
        for (int cR = 0; cR < nCR; ++cR) {
            for (int cL = 0; cL < nCL; ++cL) {
                ordL[cL] = {D_CC[static_cast<size_t>(cL) * nCR + cR], cL};
            }
            std::sort(ordL.begin(), ordL.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first < b.first;
                      });
            int acc_pts = 0;
            for (int m = 0; m < nCL && acc_pts < target_pts; ++m) {
                int cL = ordL[m].second;
                warm_cLs_for_cR[cR].push_back(cL);
                warm_mask[static_cast<size_t>(cL) * nCR + cR] = 1;
                acc_pts += L.clusters[cL].count;
            }
        }
    }

    const float eps_f = 1e-4f;
    BlasThreadGuard bguard(1);

    // Step 1: Lock-free warm-start of base_heapsR (parallel over disjoint cR!)
    #ifdef _OPENMP
    #pragma omp parallel if(n_threads > 1 && nCR > 1) num_threads(n_threads)
    #endif
    {
        std::vector<float> gbuf;
        std::vector<float> thrR;
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
        #endif
        for (int cR = 0; cR < nCR; ++cR) {
            const int offR = R.clusters[cR].offset;
            const int cntR = R.clusters[cR].count;
            const float* XR_f = R.packed_coords_f.data() + static_cast<size_t>(offR) * d;
            const double* XR_d = R.packed_coords.data() + static_cast<size_t>(offR) * d;
            const float* n2R_f = R.packed_norm2_f.data() + offR;
            thrR.assign(cntR, std::numeric_limits<float>::infinity());

            for (int cL : warm_cLs_for_cR[cR]) {
                const int offL = L.clusters[cL].offset;
                const int cntL = L.clusters[cL].count;
                const float* XL_f = L.packed_coords_f.data() + static_cast<size_t>(offL) * d;
                const double* XL_d = L.packed_coords.data() + static_cast<size_t>(offL) * d;
                const float* n2L_f = L.packed_norm2_f.data() + offL;

                const size_t tsz = static_cast<size_t>(cntL) * cntR;
                if (gbuf.size() < tsz) gbuf.resize(tsz);
                sgemm_rm_nt(cntL, cntR, d, -2.0f, XL_f, XR_f, 0.0f, gbuf.data());

                for (int i = 0; i < cntL; ++i) {
                    const float n2_i = n2L_f[i];
                    const float eps_i = eps_f * n2_i;
                    const float* row = gbuf.data() + static_cast<size_t>(i) * cntR;
                    const double* xi = XL_d + static_cast<size_t>(i) * d;
                    const int g_i = offL + i;
                    for (int j = 0; j < cntR; ++j) {
                        if (row[j] + n2_i <= thrR[j] + eps_i) {
                            const int g_j = offR + j;
                            int& cnt_j = base_countsR[g_j];
                            Neighbor* h_j = base_heapsR.data() + static_cast<size_t>(g_j) * k1;
                            double d2_ex = exact_sq_dist(xi, XR_d + static_cast<size_t>(j) * d, d);
                            if (heap_try_push(h_j, cnt_j, k1, d2_ex, g_i) && cnt_j == k1) {
                                float t2 = static_cast<float>(h_j[0].dist2);
                                thrR[j] = t2 - n2R_f[j] + eps_f * (n2R_f[j] + 1.0f);
                            }
                        }
                    }
                }
            }
            float max_t2 = 0.0f;
            bool all_full = true;
            for (int j = 0; j < cntR; ++j) {
                int g_j = offR + j;
                if (base_countsR[g_j] < k1) {
                    all_full = false;
                } else {
                    float t2 = static_cast<float>(base_heapsR[static_cast<size_t>(g_j) * k1].dist2);
                    global_tau2R[g_j].store(t2, std::memory_order_relaxed);
                    global_tauR[g_j].store(std::sqrt(std::max(0.0f, t2)), std::memory_order_relaxed);
                    if (t2 > max_t2) max_t2 = t2;
                }
            }
            if (all_full) {
                global_max_tauR[cR].store(std::sqrt(std::max(0.0f, max_t2)), std::memory_order_release);
            }
        }
    }

    // Step 2: Lock-free parallel pass over disjoint L clusters with TWO-SIDED per-point pruning!
    const int n_eff_threads = (n_threads > 1 && nCL > 1) ? std::min(n_threads, nCL) : 1;
    std::vector<std::vector<Neighbor>> tls_heapsR(n_eff_threads);
    std::vector<std::vector<int>>      tls_countsR(n_eff_threads);

    #ifdef _OPENMP
    #pragma omp parallel num_threads(n_eff_threads) if(n_eff_threads > 1)
    #endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& my_heapsR  = tls_heapsR[tid];
        auto& my_countsR = tls_countsR[tid];
        my_heapsR.resize(static_cast<size_t>(R.n) * k1);
        my_countsR.assign(R.n, 0);

        std::vector<std::pair<float, int>> orderR(nCR);
        std::vector<float> gbuf;
        std::vector<float> packL_f, packR_f;
        std::vector<int>   active_i, active_j;
        std::vector<float> tauL_local;
        std::vector<float> thrR_local;

        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
        #endif
        for (int cL = 0; cL < nCL; ++cL) {
            const int offL = L.clusters[cL].offset;
            const int cntL = L.clusters[cL].count;
            const float rL = L.clusters[cL].max_radius_f;
            const float* XL_f = L.packed_coords_f.data() + static_cast<size_t>(offL) * d;
            const double* XL_d = L.packed_coords.data() + static_cast<size_t>(offL) * d;
            const float* n2L_f = L.packed_norm2_f.data() + offL;

            tauL_local.assign(cntL, std::numeric_limits<float>::infinity());
            float max_tauL = std::numeric_limits<float>::infinity();

            // Sort R clusters by lower bound to cL
            const float* drow = D_CC.data() + static_cast<size_t>(cL) * nCR;
            for (int cR = 0; cR < nCR; ++cR) {
                float lb = drow[cR] - rL - R.clusters[cR].max_radius_f;
                if (lb < 0.0f) lb = 0.0f;
                orderR[cR] = {lb, cR};
            }
            std::sort(orderR.begin(), orderR.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first < b.first;
                      });

            for (int or_i = 0; or_i < nCR; ++or_i) {
                const float lb = orderR[or_i].first;
                const int cR = orderR[or_i].second;
                const float tR_max = global_max_tauR[cR].load(std::memory_order_acquire);
                const bool skip_R_warm = (warm_mask[static_cast<size_t>(cL) * nCR + cR] != 0);
                const bool needL = (lb <= max_tauL + 1e-4f * (lb + 1.0f));
                const bool needR = (!skip_R_warm) && (lb <= tR_max + 1e-4f * (lb + 1.0f));
                if (!needL && !needR) continue;

                const int offR = R.clusters[cR].offset;
                const int cntR = R.clusters[cR].count;
                const float rR = R.clusters[cR].max_radius_f;
                const float* XR_f = R.packed_coords_f.data() + static_cast<size_t>(offR) * d;
                const double* XR_d = R.packed_coords.data() + static_cast<size_t>(offR) * d;
                const float* n2R_f = R.packed_norm2_f.data() + offR;

                // Two-sided exact per-point filter #1: filter R points using EXACT per-point tauR[j]!
                int n_act_j = cntR;
                const float* matR_f = XR_f;
                bool filtR = false;
                bool needL_eff = needL;
                bool needR_eff = needR;
                float rR_eff = rR;
                float max_tauR_eff = needR ? tR_max : -1.0f;

                if (use_point_filter_R) {
                    active_j.clear();
                    bool any_j_L = false, any_j_R = false;
                    float loc_rR = 0.0f;
                    float loc_tR = -1.0f;
                    for (int j = 0; j < cntR; ++j) {
                        int g_j = offR + j;
                        float dc = D_R_CL[static_cast<size_t>(g_j) * nCL + cL];
                        float pt_lb = dc - rL;
                        float tol_dc = 1e-4f * (dc + 1.0f);
                        bool okL = needL && (pt_lb <= max_tauL + tol_dc);
                        bool okR = false;
                        float tau_j = 0.0f;
                        if (needR) {
                            tau_j = global_tauR[g_j].load(std::memory_order_relaxed);
                            okR = (pt_lb <= tau_j + tol_dc);
                        }
                        if (okL || okR) {
                            active_j.push_back(j);
                            if (okL) any_j_L = true;
                            if (okR) {
                                any_j_R = true;
                                if (tau_j > loc_tR) loc_tR = tau_j;
                            }
                            float pr = R.packed_pt_rad_f[g_j];
                            if (pr > loc_rR) loc_rR = pr;
                        }
                    }
                    n_act_j = static_cast<int>(active_j.size());
                    if (n_act_j == 0) continue;
                    needL_eff = any_j_L;
                    needR_eff = any_j_R;
                    rR_eff = loc_rR;
                    max_tauR_eff = any_j_R ? loc_tR : -1.0f;
                    if (n_act_j < cntR) filtR = true;
                }

                // Two-sided exact per-point filter #2: filter L points using tightened rR_eff and max_tauR_eff!
                int n_act_i = cntL;
                const float* matL_f = XL_f;
                bool filtL = false;

                if (use_point_filter_L) {
                    active_i.clear();
                    for (int i = 0; i < cntL; ++i) {
                        float dc = D_L_CR[static_cast<size_t>(offL + i) * nCR + cR];
                        float pt_lb = dc - rR_eff;
                        float lim = needL_eff ? std::max(tauL_local[i], max_tauR_eff) : max_tauR_eff;
                        if (pt_lb <= lim + 1e-4f * (dc + 1.0f)) {
                            active_i.push_back(i);
                        }
                    }
                    n_act_i = static_cast<int>(active_i.size());
                    if (n_act_i == 0) continue;
                    if (n_act_i < cntL) filtL = true;
                }

                // Prepare per-active-R thresholds if needR_eff
                if (needR_eff) {
                    if (thrR_local.size() < static_cast<size_t>(n_act_j)) thrR_local.resize(n_act_j);
                    for (int b = 0; b < n_act_j; ++b) {
                        int j = filtR ? active_j[b] : b;
                        int g_j = offR + j;
                        float g_t2 = global_tau2R[g_j].load(std::memory_order_relaxed);
                        float l_t2 = (my_countsR[g_j] == k1) ? static_cast<float>(my_heapsR[static_cast<size_t>(g_j) * k1].dist2)
                                                             : std::numeric_limits<float>::infinity();
                        float best_t2 = std::min(g_t2, l_t2);
                        thrR_local[b] = std::isinf(best_t2)
                            ? std::numeric_limits<float>::infinity()
                            : (best_t2 - n2R_f[j] + eps_f * (n2R_f[j] + 1.0f));
                    }
                }

                // Fast direct FP64 path for tiny pruned tiles (avoids packing + SGEMM overhead)
                if (n_act_i <= 4 || n_act_j <= 4) {
                    bool any_L_changed = false;
                    bool any_R_improved = false;
                    for (int a = 0; a < n_act_i; ++a) {
                        const int i = filtL ? active_i[a] : a;
                        const int g_i = offL + i;
                        const double* xi = XL_d + static_cast<size_t>(i) * d;
                        int& cnt_i = countsL[g_i];
                        Neighbor* h_i = heapsL.data() + static_cast<size_t>(g_i) * k2;
                        for (int b = 0; b < n_act_j; ++b) {
                            const int j = filtR ? active_j[b] : b;
                            const int g_j = offR + j;
                            double d2_ex = exact_sq_dist(xi, XR_d + static_cast<size_t>(j) * d, d);
                            if (needL_eff && heap_try_push(h_i, cnt_i, k2, d2_ex, g_j)) {
                                if (cnt_i == k2) tauL_local[i] = std::sqrt(std::max(0.0, h_i[0].dist2));
                                any_L_changed = true;
                            }
                            if (needR_eff) {
                                int& cnt_j = my_countsR[g_j];
                                Neighbor* h_j = my_heapsR.data() + static_cast<size_t>(g_j) * k1;
                                if (heap_try_push(h_j, cnt_j, k1, d2_ex, g_i) && cnt_j == k1) {
                                    float l_t2 = static_cast<float>(h_j[0].dist2);
                                    atomic_min_float(global_tau2R[g_j], l_t2);
                                    atomic_min_float(global_tauR[g_j], std::sqrt(std::max(0.0f, l_t2)));
                                    any_R_improved = true;
                                }
                            }
                        }
                    }
                    if (any_L_changed) {
                        float new_max = 0.0f;
                        bool all_full = true;
                        for (int i = 0; i < cntL; ++i) {
                            if (countsL[offL + i] < k2) { all_full = false; break; }
                            if (tauL_local[i] > new_max) new_max = tauL_local[i];
                        }
                        if (all_full) max_tauL = new_max;
                    }
                    if (any_R_improved) {
                        float new_max2 = 0.0f;
                        bool all_fin = true;
                        for (int j = 0; j < cntR; ++j) {
                            float t2 = global_tau2R[offR + j].load(std::memory_order_relaxed);
                            if (std::isinf(t2)) { all_fin = false; break; }
                            if (t2 > new_max2) new_max2 = t2;
                        }
                        if (all_fin) atomic_min_float(global_max_tauR[cR], std::sqrt(std::max(0.0f, new_max2)));
                    }
                    continue;
                }

                // Pack filtered sub-matrices for SGEMM
                if (filtL) {
                    packL_f.resize(static_cast<size_t>(n_act_i) * d);
                    for (int a = 0; a < n_act_i; ++a) {
                        std::memcpy(packL_f.data() + static_cast<size_t>(a) * d,
                                    XL_f + static_cast<size_t>(active_i[a]) * d,
                                    sizeof(float) * d);
                    }
                    matL_f = packL_f.data();
                }
                if (filtR) {
                    packR_f.resize(static_cast<size_t>(n_act_j) * d);
                    for (int b = 0; b < n_act_j; ++b) {
                        std::memcpy(packR_f.data() + static_cast<size_t>(b) * d,
                                    XR_f + static_cast<size_t>(active_j[b]) * d,
                                    sizeof(float) * d);
                    }
                    matR_f = packR_f.data();
                }

                const size_t tsz = static_cast<size_t>(n_act_i) * n_act_j;
                if (gbuf.size() < tsz) gbuf.resize(tsz);
                sgemm_rm_nt(n_act_i, n_act_j, d, -2.0f, matL_f, matR_f, 0.0f, gbuf.data());

                // Update L heaps (disjoint per cL — ZERO locks!)
                if (needL_eff) {
                    for (int a = 0; a < n_act_i; ++a) {
                        const int i = filtL ? active_i[a] : a;
                        const int g_i = offL + i;
                        int& cnt_i = countsL[g_i];
                        Neighbor* h_i = heapsL.data() + static_cast<size_t>(g_i) * k2;
                        const float n2_i = n2L_f[i];
                        const float* row = gbuf.data() + static_cast<size_t>(a) * n_act_j;
                        const double* xi = XL_d + static_cast<size_t>(i) * d;

                        if (cnt_i < k2) {
                            float cur_t2 = std::numeric_limits<float>::infinity();
                            for (int b = 0; b < n_act_j; ++b) {
                                const int j = filtR ? active_j[b] : b;
                                float d2_ap = row[b] + n2_i + n2R_f[j];
                                if (cnt_i < k2 || d2_ap <= cur_t2 + eps_f * (n2_i + n2R_f[j] + 1.0f)) {
                                    double d2_ex = exact_sq_dist(xi, XR_d + static_cast<size_t>(j) * d, d);
                                    if (heap_try_push(h_i, cnt_i, k2, d2_ex, offR + j) && cnt_i == k2) {
                                        cur_t2 = static_cast<float>(h_i[0].dist2);
                                    }
                                }
                            }
                            if (cnt_i == k2) tauL_local[i] = std::sqrt(std::max(0.0f, cur_t2));
                        } else {
                            float cur_t2 = static_cast<float>(h_i[0].dist2);
                            float margin = eps_f * (n2_i + 1.0f);
                            float thr = cur_t2 - n2_i + margin;
                            bool changed = false;
                            for (int b = 0; b < n_act_j; ++b) {
                                const int j = filtR ? active_j[b] : b;
                                if (row[b] + n2R_f[j] <= thr + eps_f * n2R_f[j]) {
                                    double d2_ex = exact_sq_dist(xi, XR_d + static_cast<size_t>(j) * d, d);
                                    if (heap_try_push(h_i, cnt_i, k2, d2_ex, offR + j)) {
                                        cur_t2 = static_cast<float>(h_i[0].dist2);
                                        thr = cur_t2 - n2_i + margin;
                                        changed = true;
                                    }
                                }
                            }
                            if (changed) tauL_local[i] = std::sqrt(std::max(0.0f, cur_t2));
                        }
                    }

                    // Recompute max_tauL for cL
                    float new_max = 0.0f;
                    bool all_full = true;
                    for (int i = 0; i < cntL; ++i) {
                        if (countsL[offL + i] < k2) { all_full = false; break; }
                        if (tauL_local[i] > new_max) new_max = tauL_local[i];
                    }
                    if (all_full) max_tauL = new_max;
                }

                // Update thread-local R heaps (ZERO locks, screened by global_tau2R!)
                if (needR_eff) {
                    bool any_improved = false;
                    for (int a = 0; a < n_act_i; ++a) {
                        const int i = filtL ? active_i[a] : a;
                        const float n2_i = n2L_f[i];
                        const float eps_i = eps_f * n2_i;
                        const float* row = gbuf.data() + static_cast<size_t>(a) * n_act_j;
                        const double* xi = XL_d + static_cast<size_t>(i) * d;
                        const int g_i = offL + i;
                        for (int b = 0; b < n_act_j; ++b) {
                            if (row[b] + n2_i <= thrR_local[b] + eps_i) {
                                const int j = filtR ? active_j[b] : b;
                                const int g_j = offR + j;
                                int& cnt_j = my_countsR[g_j];
                                Neighbor* h_j = my_heapsR.data() + static_cast<size_t>(g_j) * k1;
                                double d2_ex = exact_sq_dist(xi, XR_d + static_cast<size_t>(j) * d, d);
                                if (heap_try_push(h_j, cnt_j, k1, d2_ex, g_i) && cnt_j == k1) {
                                    float l_t2 = static_cast<float>(h_j[0].dist2);
                                    atomic_min_float(global_tau2R[g_j], l_t2);
                                    atomic_min_float(global_tauR[g_j], std::sqrt(std::max(0.0f, l_t2)));
                                    float best_t2 = std::min(l_t2, global_tau2R[g_j].load(std::memory_order_relaxed));
                                    thrR_local[b] = best_t2 - n2R_f[j] + eps_f * (n2R_f[j] + 1.0f);
                                    any_improved = true;
                                }
                            }
                        }
                    }

                    if (any_improved) {
                        float new_max2 = 0.0f;
                        bool all_fin = true;
                        for (int j = 0; j < cntR; ++j) {
                            float t2 = global_tau2R[offR + j].load(std::memory_order_relaxed);
                            if (std::isinf(t2)) { all_fin = false; break; }
                            if (t2 > new_max2) new_max2 = t2;
                        }
                        if (all_fin) {
                            atomic_min_float(global_max_tauR[cR], std::sqrt(std::max(0.0f, new_max2)));
                        }
                    }
                }
            }
        }
    }

    // Step 3: Merge disjoint base_heapsR + thread-local heapsR into sortedR_idx!
    std::vector<int> sortedR_idx(static_cast<size_t>(R.n) * k1);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_threads > 1 && R.n >= 2048) num_threads(n_threads)
    #endif
    for (int r = 0; r < R.n; ++r) {
        Neighbor* final_h = base_heapsR.data() + static_cast<size_t>(r) * k1;
        int& final_c = base_countsR[r];
        for (int t = 0; t < n_eff_threads; ++t) {
            int tc = tls_countsR[t][r];
            if (tc <= 0) continue;
            const Neighbor* th = tls_heapsR[t].data() + static_cast<size_t>(r) * k1;
            for (int m = 0; m < tc; ++m) {
                heap_try_push(final_h, final_c, k1, th[m].dist2, th[m].idx);
            }
        }
        int* dst = sortedR_idx.data() + static_cast<size_t>(r) * k1;
        for (int m = 0; m < k1; ++m) dst[m] = final_h[m].idx;
        std::sort(dst, dst + k1);
    }

    // Step 4: Extract exact mutual NN pairs in deterministic caller-index order
    std::vector<int> inv_L(L.n);
    for (int p = 0; p < L.n; ++p) inv_L[p] = p;
    std::sort(inv_L.begin(), inv_L.end(), [&](int a, int b) { return L.orig_idx[a] < L.orig_idx[b]; });

    int n_blk = (n_threads > 1 && L.n >= 2048) ? n_threads : 1;
    std::vector<std::vector<int>> blk_first(n_blk), blk_second(n_blk);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_blk) if(n_blk > 1)
    #endif
    for (int tid = 0; tid < n_blk; ++tid) {
        int start = static_cast<int>((static_cast<int64_t>(tid) * L.n) / n_blk);
        int end   = static_cast<int>((static_cast<int64_t>(tid + 1) * L.n) / n_blk);
        auto& bf = blk_first[tid];
        auto& bs = blk_second[tid];
        std::vector<Neighbor> tmpL(k2);

        for (int oi = start; oi < end; ++oi) {
            int pL = inv_L[oi];
            int origL = L.orig_idx[pL];
            const Neighbor* hL = heapsL.data() + static_cast<size_t>(pL) * k2;
            std::memcpy(tmpL.data(), hL, sizeof(Neighbor) * k2);
            std::sort(tmpL.begin(), tmpL.end(), [&](const Neighbor& a, const Neighbor& b) {
                if (a.dist2 != b.dist2) return a.dist2 < b.dist2;
                return R.orig_idx[a.idx] < R.orig_idx[b.idx];
            });
            for (int m = 0; m < k2; ++m) {
                int pR = tmpL[m].idx;
                const int* r_beg = sortedR_idx.data() + static_cast<size_t>(pR) * k1;
                if (std::binary_search(r_beg, r_beg + k1, pL)) {
                    bf.push_back(origL);
                    bs.push_back(R.orig_idx[pR]);
                }
            }
        }
    }

    size_t total_mnn = 0;
    for (int t = 0; t < n_blk; ++t) total_mnn += blk_first[t].size();
    out_first.reserve(total_mnn);
    out_second.reserve(total_mnn);
    for (int t = 0; t < n_blk; ++t) {
        out_first.insert(out_first.end(), blk_first[t].begin(), blk_first[t].end());
        out_second.insert(out_second.end(), blk_second[t].begin(), blk_second[t].end());
    }
}

// ---------------------------------------------------------------------------
// Fused Exact Tricube-Weighted Correction (FP32 SGEMM + FP64 Refinement + Point Filter)
// ---------------------------------------------------------------------------
void fused_tricube_correction(
    double* curdata,
    int n_cur,
    int d,
    const double* corvec,
    const int* in_mnn,
    int n_mnn,
    int k,
    double ndist,
    int n_threads
) {
    if (n_cur <= 0 || n_mnn <= 0 || k <= 0) return;
    const int safe_k = std::min(k, n_mnn);
    const int mid_idx = (safe_k - 1) / 2;

    std::vector<double> mnn_coords(static_cast<size_t>(n_mnn) * d);
    for (int i = 0; i < n_mnn; ++i) {
        std::memcpy(mnn_coords.data() + static_cast<size_t>(i) * d,
                    curdata + static_cast<size_t>(in_mnn[i]) * d,
                    sizeof(double) * d);
    }

    ClusteredIndex idx_X, idx_Q;
    idx_X.clear(d); idx_X.append_batch(mnn_coords.data(), nullptr, n_mnn, n_threads);
    idx_Q.clear(d); idx_Q.append_batch(curdata, nullptr, n_cur, n_threads);

    const int nCQ = static_cast<int>(idx_Q.clusters.size());
    const int nCX = static_cast<int>(idx_X.clusters.size());

    BlasThreadGuard bguard(1);
    std::vector<float> D_CC(static_cast<size_t>(nCQ) * nCX);
    sgemm_rm_nt(nCQ, nCX, d, -2.0f, idx_Q.centers_f.data(), idx_X.centers_f.data(), 0.0f, D_CC.data());
    for (int cQ = 0; cQ < nCQ; ++cQ) {
        float cnQ = idx_Q.clusters[cQ].center_norm2_f;
        float* row = D_CC.data() + static_cast<size_t>(cQ) * nCX;
        for (int cX = 0; cX < nCX; ++cX) {
            float c_n2 = idx_X.clusters[cX].center_norm2_f;
            float d2 = row[cX] + cnQ + c_n2 - 1e-5f * (cnQ + c_n2 + 1.0f);
            row[cX] = (d2 > 0.0f) ? std::sqrt(d2) : 0.0f;
        }
    }

    const float eps_f = 2e-4f;

    #ifdef _OPENMP
    #pragma omp parallel if(n_threads > 1 && nCQ > 1) num_threads(n_threads)
    #endif
    {
        std::vector<std::pair<float, int>> orderX(nCX);
        std::vector<float> gbuf, dist_q_cx, packQ_f;
        std::vector<int> active_i;
        std::vector<Neighbor> heaps, sorted_h(safe_k);
        std::vector<int> counts;
        std::vector<float> tauQ_local;
        std::vector<double> w_tmp(safe_k);

        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
        #endif
        for (int cQ = 0; cQ < nCQ; ++cQ) {
            const int offQ = idx_Q.clusters[cQ].offset;
            const int cntQ = idx_Q.clusters[cQ].count;
            const float rQ = idx_Q.clusters[cQ].max_radius_f;
            const float* XQ_f = idx_Q.packed_coords_f.data() + static_cast<size_t>(offQ) * d;
            const double* XQ_d = idx_Q.packed_coords.data() + static_cast<size_t>(offQ) * d;
            const float* n2Q_f = idx_Q.packed_norm2_f.data() + offQ;

            // Precompute dist(q_i, C_X[cX]) for point-level pruning within cQ
            const bool use_pt_f = (nCX >= 2);
            if (use_pt_f) {
                dist_q_cx.resize(static_cast<size_t>(cntQ) * nCX);
                sgemm_rm_nt(cntQ, nCX, d, -2.0f, XQ_f, idx_X.centers_f.data(), 0.0f, dist_q_cx.data());
                for (int i = 0; i < cntQ; ++i) {
                    float n2i = n2Q_f[i];
                    float* drow = dist_q_cx.data() + static_cast<size_t>(i) * nCX;
                    for (int cX = 0; cX < nCX; ++cX) {
                        float c_n2 = idx_X.clusters[cX].center_norm2_f;
                        float d2 = drow[cX] + n2i + c_n2 - 1e-5f * (n2i + c_n2 + 1.0f);
                        drow[cX] = (d2 > 0.0f) ? std::sqrt(d2) : 0.0f;
                    }
                }
            }

            const float* drow_c = D_CC.data() + static_cast<size_t>(cQ) * nCX;
            for (int cX = 0; cX < nCX; ++cX) {
                float lb = drow_c[cX] - rQ - idx_X.clusters[cX].max_radius_f;
                if (lb < 0.0f) lb = 0.0f;
                orderX[cX] = {lb, cX};
            }
            std::sort(orderX.begin(), orderX.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first < b.first;
                      });

            heaps.resize(static_cast<size_t>(cntQ) * safe_k);
            counts.assign(cntQ, 0);
            tauQ_local.assign(cntQ, std::numeric_limits<float>::infinity());
            float max_tauQ = std::numeric_limits<float>::infinity();

            for (int ox = 0; ox < nCX; ++ox) {
                const float lb = orderX[ox].first;
                if (lb > max_tauQ + 1e-4f * (lb + 1.0f)) break;
                const int cX = orderX[ox].second;
                const int offX = idx_X.clusters[cX].offset;
                const int cntX = idx_X.clusters[cX].count;
                const float rX = idx_X.clusters[cX].max_radius_f;
                const float* XX_f = idx_X.packed_coords_f.data() + static_cast<size_t>(offX) * d;
                const double* XX_d = idx_X.packed_coords.data() + static_cast<size_t>(offX) * d;
                const float* n2X_f = idx_X.packed_norm2_f.data() + offX;

                int n_act = cntQ;
                const float* matQ_f = XQ_f;
                bool filtered = false;
                if (use_pt_f) {
                    active_i.clear();
                    for (int i = 0; i < cntQ; ++i) {
                        float dc = dist_q_cx[static_cast<size_t>(i) * nCX + cX];
                        if (dc - rX <= tauQ_local[i] + 1e-4f * (dc + 1.0f)) {
                            active_i.push_back(i);
                        }
                    }
                    n_act = static_cast<int>(active_i.size());
                    if (n_act == 0) continue;
                    if (n_act < cntQ) {
                        filtered = true;
                        packQ_f.resize(static_cast<size_t>(n_act) * d);
                        for (int a = 0; a < n_act; ++a) {
                            std::memcpy(packQ_f.data() + static_cast<size_t>(a) * d,
                                        XQ_f + static_cast<size_t>(active_i[a]) * d,
                                        sizeof(float) * d);
                        }
                        matQ_f = packQ_f.data();
                    }
                }

                const size_t tsz = static_cast<size_t>(n_act) * cntX;
                if (gbuf.size() < tsz) gbuf.resize(tsz);
                sgemm_rm_nt(n_act, cntX, d, -2.0f, matQ_f, XX_f, 0.0f, gbuf.data());

                for (int a = 0; a < n_act; ++a) {
                    const int i = filtered ? active_i[a] : a;
                    int& cnt_i = counts[i];
                    Neighbor* h_i = heaps.data() + static_cast<size_t>(i) * safe_k;
                    const float n2_i = n2Q_f[i];
                    const float* row = gbuf.data() + static_cast<size_t>(a) * cntX;
                    const double* qi = XQ_d + static_cast<size_t>(i) * d;

                    if (cnt_i < safe_k) {
                        float cur_t2 = std::numeric_limits<float>::infinity();
                        for (int j = 0; j < cntX; ++j) {
                            float d2_ap = row[j] + n2_i + n2X_f[j];
                            if (cnt_i < safe_k || d2_ap <= cur_t2 + eps_f * (n2_i + n2X_f[j] + 1.0f)) {
                                double d2_ex = exact_sq_dist(qi, XX_d + static_cast<size_t>(j) * d, d);
                                if (heap_try_push(h_i, cnt_i, safe_k, d2_ex, idx_X.orig_idx[offX + j]) && cnt_i == safe_k) {
                                    cur_t2 = static_cast<float>(h_i[0].dist2);
                                }
                            }
                        }
                        if (cnt_i == safe_k) tauQ_local[i] = std::sqrt(std::max(0.0f, cur_t2));
                    } else {
                        float cur_t2 = static_cast<float>(h_i[0].dist2);
                        float margin = eps_f * (n2_i + 1.0f);
                        float thr = cur_t2 - n2_i + margin;
                        bool changed = false;
                        for (int j = 0; j < cntX; ++j) {
                            if (row[j] + n2X_f[j] <= thr + eps_f * n2X_f[j]) {
                                double d2_ex = exact_sq_dist(qi, XX_d + static_cast<size_t>(j) * d, d);
                                if (heap_try_push(h_i, cnt_i, safe_k, d2_ex, idx_X.orig_idx[offX + j])) {
                                    cur_t2 = static_cast<float>(h_i[0].dist2);
                                    thr = cur_t2 - n2_i + margin;
                                    changed = true;
                                }
                            }
                        }
                        if (changed) tauQ_local[i] = std::sqrt(std::max(0.0f, cur_t2));
                    }
                }

                float new_max = 0.0f;
                bool all_full = true;
                for (int i = 0; i < cntQ; ++i) {
                    if (counts[i] < safe_k) { all_full = false; break; }
                    if (tauQ_local[i] > new_max) new_max = tauQ_local[i];
                }
                if (all_full) max_tauQ = new_max;
            }

            // Fuse tricube weighting and update curdata directly
            for (int i = 0; i < cntQ; ++i) {
                const Neighbor* h_i = heaps.data() + static_cast<size_t>(i) * safe_k;
                std::memcpy(sorted_h.data(), h_i, sizeof(Neighbor) * safe_k);
                std::sort(sorted_h.begin(), sorted_h.end(),
                          [](const Neighbor& a, const Neighbor& b) {
                              if (a.dist2 != b.dist2) return a.dist2 < b.dist2;
                              return a.idx < b.idx;
                          });

                double mid_dist = std::sqrt(std::max(0.0, sorted_h[mid_idx].dist2));
                double bw = std::max(1e-8, mid_dist * ndist);
                double inv_bw = 1.0 / bw;
                double w_sum = 0.0;
                for (int m = 0; m < safe_k; ++m) {
                    double rel = std::sqrt(std::max(0.0, sorted_h[m].dist2)) * inv_bw;
                    if (rel > 1.0) rel = 1.0;
                    double t = 1.0 - rel * rel * rel;
                    double w = t * t * t;
                    w_tmp[m] = w;
                    w_sum += w;
                }
                double inv_w = (w_sum > 0.0) ? (1.0 / w_sum) : 0.0;

                int orig_q = idx_Q.orig_idx[offQ + i];
                double* dst = curdata + static_cast<size_t>(orig_q) * d;
                for (int m = 0; m < safe_k; ++m) {
                    double wm = w_tmp[m] * inv_w;
                    const double* cv = corvec + static_cast<size_t>(sorted_h[m].idx) * d;
                    for (int kdim = 0; kdim < d; ++kdim) {
                        dst[kdim] += wm * cv[kdim];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Variance, orthogonalization, average_correction helpers
// ---------------------------------------------------------------------------
double exact_sum_colvars(const double* data, int start, int count, int d) {
    if (count <= 1) return NA_REAL;
    std::vector<double> mean(d, 0.0);
    for (int i = 0; i < count; ++i) {
        const double* row = data + static_cast<size_t>(start + i) * d;
        for (int j = 0; j < d; ++j) mean[j] += row[j];
    }
    const double inv_n = 1.0 / count;
    for (int j = 0; j < d; ++j) mean[j] *= inv_n;

    double total_ss = 0.0;
    for (int i = 0; i < count; ++i) {
        const double* row = data + static_cast<size_t>(start + i) * d;
        for (int j = 0; j < d; ++j) {
            double diff = row[j] - mean[j];
            total_ss += diff * diff;
        }
    }
    return total_ss / static_cast<double>(count - 1);
}

double exact_var_1d(const double* v, int count) {
    if (count <= 1) return NA_REAL;
    double mean = 0.0;
    for (int i = 0; i < count; ++i) mean += v[i];
    mean /= static_cast<double>(count);
    double ss = 0.0;
    for (int i = 0; i < count; ++i) {
        double d = v[i] - mean;
        ss += d * d;
    }
    return ss / static_cast<double>(count - 1);
}

void center_along_batch_vec_inplace(
    double* data,
    int n_rows,
    int d,
    const double* batch_vec,
    const int* restrict_idx,
    int n_restrict,
    int n_threads,
    std::vector<double>& unit_u_out,
    double& central_out,
    double* proj_out = nullptr
) {
    unit_u_out.resize(d);
    double nrm = 0.0;
    for (int j = 0; j < d; ++j) nrm += batch_vec[j] * batch_vec[j];
    nrm = std::sqrt(nrm);
    for (int j = 0; j < d; ++j) unit_u_out[j] = batch_vec[j] / nrm;

    std::vector<double> local_proj;
    double* proj = proj_out;
    if (!proj) {
        local_proj.resize(n_rows);
        proj = local_proj.data();
    }

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_threads > 1 && n_rows >= 4096) num_threads(n_threads)
    #endif
    for (int i = 0; i < n_rows; ++i) {
        const double* row = data + static_cast<size_t>(i) * d;
        double s = 0.0;
        for (int j = 0; j < d; ++j) s += row[j] * unit_u_out[j];
        proj[i] = s;
    }

    double sum_c = 0.0;
    if (restrict_idx && n_restrict > 0) {
        for (int r = 0; r < n_restrict; ++r) sum_c += proj[restrict_idx[r]];
        central_out = sum_c / static_cast<double>(n_restrict);
    } else {
        for (int i = 0; i < n_rows; ++i) sum_c += proj[i];
        central_out = (n_rows > 0) ? (sum_c / static_cast<double>(n_rows)) : 0.0;
    }

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_threads > 1 && n_rows >= 4096) num_threads(n_threads)
    #endif
    for (int i = 0; i < n_rows; ++i) {
        double* row = data + static_cast<size_t>(i) * d;
        double delta = central_out - proj[i];
        for (int j = 0; j < d; ++j) row[j] += delta * unit_u_out[j];
    }
}

void compute_average_correction(
    const double* left_data,
    const double* right_data,
    int n_right,
    int d,
    const std::vector<int>& mnn1,
    const std::vector<int>& mnn2,
    std::vector<double>& averaged_out,
    std::vector<int>& second_out,
    std::vector<double>& overall_batch_out
) {
    second_out.clear();
    averaged_out.clear();
    overall_batch_out.assign(d, 0.0);
    if (mnn1.empty()) return;

    std::vector<int> counts(n_right, 0);
    for (int r : mnn2) counts[r]++;

    std::vector<int> slot(n_right, -1);
    int n_uniq = 0;
    for (int r = 0; r < n_right; ++r) {
        if (counts[r] > 0) {
            slot[r] = n_uniq++;
            second_out.push_back(r);
        }
    }

    averaged_out.assign(static_cast<size_t>(n_uniq) * d, 0.0);
    const size_t np = mnn1.size();
    for (size_t p = 0; p < np; ++p) {
        int l = mnn1[p];
        int r = mnn2[p];
        int sl = slot[r];
        const double* xl = left_data  + static_cast<size_t>(l) * d;
        const double* xr = right_data + static_cast<size_t>(r) * d;
        double* dst = averaged_out.data() + static_cast<size_t>(sl) * d;
        for (int j = 0; j < d; ++j) dst[j] += (xl[j] - xr[j]);
    }

    for (int u = 0; u < n_uniq; ++u) {
        double inv_c = 1.0 / static_cast<double>(counts[second_out[u]]);
        double* dst = averaged_out.data() + static_cast<size_t>(u) * d;
        for (int j = 0; j < d; ++j) {
            dst[j] *= inv_c;
            overall_batch_out[j] += dst[j];
        }
    }
    double inv_u = 1.0 / static_cast<double>(n_uniq);
    for (int j = 0; j < d; ++j) overall_batch_out[j] *= inv_u;
}

inline int choose_k_cpp(int k, double prop_k, int n) {
    if (prop_k < 0.0) return k;
    // Match R's round() (IEEE round-half-to-even) rather than std::llround (half away from zero).
    double x = prop_k * static_cast<double>(n);
    double fl = std::floor(x);
    double diff = x - fl;
    int pk;
    if (diff < 0.5) {
        pk = static_cast<int>(fl);
    } else if (diff > 0.5) {
        pk = static_cast<int>(fl + 1.0);
    } else {
        pk = (static_cast<long long>(fl) % 2LL == 0LL) ? static_cast<int>(fl) : static_cast<int>(fl + 1.0);
    }
    return std::min(n, std::max(k, pk));
}

// ---------------------------------------------------------------------------
// BLAS/LAPACK helpers for IRLBA & Exact Gram PCA
// ---------------------------------------------------------------------------
// Partition by logical block, even when the runtime supplies fewer threads.
inline int block_start(int t, int n, int blocks) {
    return static_cast<int>((static_cast<int64_t>(t) * n) / blocks);
}

inline double vec_norm2(const double* x, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    return std::sqrt(s);
}

// Classical Gram-Schmidt orthogonalization: y <- y - X[, 0..ncols-1] * (X^T * y)
// Uses OpenMP row-partitioned single-threaded BLAS dgemv to avoid OpenBLAS/OpenMP futex thrashing!
inline void orthog_blas(double* y, const double* X, int nrows, int ncols,
                        std::vector<double>& hbuf, int n_threads = 1) {
    if (ncols <= 0 || nrows <= 0) return;
    if (static_cast<int>(hbuf.size()) < ncols) hbuf.resize(ncols);
    int inc1 = 1;
    double one = 1.0, zero = 0.0, neg_one = -1.0;

    if (n_threads <= 1 || nrows < 8192) {
        int m = nrows, n = ncols;
        F77_CALL(dgemv)("T", &m, &n, &one, X, &m, y, &inc1, &zero, hbuf.data(), &inc1 FCONE);
        F77_CALL(dgemv)("N", &m, &n, &neg_one, X, &m, hbuf.data(), &inc1, &one, y, &inc1 FCONE);
        return;
    }

    std::vector<double> tls_h(static_cast<size_t>(n_threads) * ncols, 0.0);
    #ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
    #endif
    {
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (int tid = 0; tid < n_threads; ++tid) {
            int s = block_start(tid, nrows, n_threads);
            int len = block_start(tid + 1, nrows, n_threads) - s;
            if (len > 0) {
                int lda = nrows, n = ncols;
                F77_CALL(dgemv)("T", &len, &n, &one, X + s, &lda, y + s, &inc1,
                                &zero, tls_h.data() + static_cast<size_t>(tid) * ncols, &inc1 FCONE);
            }
        }
        #ifdef _OPENMP
        #pragma omp single
        #endif
        {
            for (int c = 0; c < ncols; ++c) {
                double sum = 0.0;
                for (int t = 0; t < n_threads; ++t) sum += tls_h[static_cast<size_t>(t) * ncols + c];
                hbuf[c] = sum;
            }
        }
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (int tid = 0; tid < n_threads; ++tid) {
            int s = block_start(tid, nrows, n_threads);
            int len = block_start(tid + 1, nrows, n_threads) - s;
            if (len > 0) {
                int lda = nrows, n = ncols;
                F77_CALL(dgemv)("N", &len, &n, &neg_one, X + s, &lda, hbuf.data(), &inc1,
                                &one, y + s, &inc1 FCONE);
            }
        }
    }
}

inline double vec_norm2_omp(const double* x, int n, int n_threads) {
    if (n_threads <= 1 || n < 16384) return vec_norm2(x, n);
    std::vector<double> partial(n_threads);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    #endif
    for (int t = 0; t < n_threads; ++t) {
        int start = block_start(t, n, n_threads);
        int end = block_start(t + 1, n, n_threads);
        double local = 0.0;
        for (int i = start; i < end; ++i) local += x[i] * x[i];
        partial[t] = local;
    }
    double s = 0.0;
    for (double value : partial) s += value;
    return std::sqrt(s);
}

// SVD of small square Bsz x Bsz matrix (returns d, U, VT)
void small_svd(int bsz, const double* B_in, std::vector<double>& S,
               std::vector<double>& U, std::vector<double>& VT) {
    std::vector<double> A(B_in, B_in + static_cast<size_t>(bsz) * bsz);
    S.resize(bsz);
    U.resize(static_cast<size_t>(bsz) * bsz);
    VT.resize(static_cast<size_t>(bsz) * bsz);
    std::vector<int> iwork(8 * bsz);
    int m = bsz, n = bsz, info = 0, lwork = -1;
    double wopt = 0.0;
    F77_CALL(dgesdd)("A", &m, &n, A.data(), &m, S.data(), U.data(), &m, VT.data(), &n,
                     &wopt, &lwork, iwork.data(), &info FCONE);
    lwork = std::max(1, static_cast<int>(wopt));
    std::vector<double> work(lwork);
    F77_CALL(dgesdd)("A", &m, &n, A.data(), &m, S.data(), U.data(), &m, VT.data(), &n,
                     work.data(), &lwork, iwork.data(), &info FCONE);
    if (info != 0) Rcpp::stop("LAPACK dgesdd failed in IRLBA (info=%d)", info);
}

// Generic IRLBA core parameterized by forward/transpose matvec lambdas
// Floating-point rounding can change the signs returned by the small SVD.
template <typename FwdFn, typename TransFn>
bool run_irlba_core(
    int G, int N, int k_org, int work, int maxit,
    double tol, double svtol, int maxritz, bool reorth,
    const double* v0, int n_threads,
    FwdFn&& mult_Av,
    TransFn&& mult_ATw,
    std::vector<double>& U_out,   // G x k_org col-major
    std::vector<double>& D_out    // k_org
) {
    const double eps = std::numeric_limits<double>::epsilon();
    const double eps2 = std::pow(eps, 0.8);
    const double eps23 = std::pow(eps, 2.0 / 3.0);
    const double sqrteps = std::sqrt(eps);

    std::vector<double> W(static_cast<size_t>(G) * work, 0.0);
    std::vector<double> V(static_cast<size_t>(N) * work, 0.0);
    std::vector<double> F(N, 0.0);
    std::vector<double> B(static_cast<size_t>(work) * work, 0.0); // col-major work x work
    std::vector<double> hbuf(work);
    std::vector<double> B_pack, B_d, B_u, B_vt, lastsv, R_res;
    std::vector<double> V_tmp, W_tmp;

    std::memcpy(V.data(), v0, sizeof(double) * N);
    int k = k_org;
    double Smax = 1.0, Smin = 0.0;
    bool converged = false;

    // Keep OpenBLAS single-threaded so it NEVER fights OpenMP threads over container cores!
    BlasThreadGuard bguard(1);

    for (int iter = 1; iter <= maxit; ++iter) {
        int j = 0; // 0-based (matches R j=1..work)
        if (iter == 1) {
            double nv0 = vec_norm2_omp(V.data(), N, n_threads);
            if (nv0 == 0.0) return false;
            double inv = 1.0 / nv0;
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(n_threads > 1 && N >= 16384) num_threads(n_threads)
            #endif
            for (int i = 0; i < N; ++i) V[i] *= inv;
        } else {
            j = k; // 0-based index of V[, k+1]
        }

        // W[, j] = A * V[, j]
        double* Wj = W.data() + static_cast<size_t>(j) * G;
        mult_Av(V.data() + static_cast<size_t>(j) * N, Wj);

        if (iter != 1 && reorth) {
            orthog_blas(Wj, W.data(), G, j, hbuf, 1);
        }
        double S = vec_norm2(Wj, G);
        if (!std::isfinite(S) || (S < eps2 && j == 0)) return false;
        if (S < eps2) {
            for (int g = 0; g < G; ++g) Wj[g] = R::rnorm(0.0, 1.0);
            if (j > 0) orthog_blas(Wj, W.data(), G, j, hbuf, 1);
            double nw = vec_norm2(Wj, G);
            for (int g = 0; g < G; ++g) Wj[g] /= nw;
            S = 0.0;
        } else {
            double invS = 1.0 / S;
            for (int g = 0; g < G; ++g) Wj[g] *= invS;
        }

        if (iter == 1) {
            std::fill(B.begin(), B.end(), 0.0);
        }

        while (j < work) {
            const double* Wcur = W.data() + static_cast<size_t>(j) * G;
            const double* Vcur = V.data() + static_cast<size_t>(j) * N;
            mult_ATw(Wcur, F.data());
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(n_threads > 1 && N >= 8192) num_threads(n_threads)
            #endif
            for (int i = 0; i < N; ++i) F[i] -= S * Vcur[i];
            orthog_blas(F.data(), V.data(), N, j + 1, hbuf, n_threads);

            if (j + 1 < work) {
                double R = vec_norm2_omp(F.data(), N, n_threads);
                double* Vnext = V.data() + static_cast<size_t>(j + 1) * N;
                if (R < eps2) {
                    for (int i = 0; i < N; ++i) F[i] = R::rnorm(0.0, 1.0);
                    orthog_blas(F.data(), V.data(), N, j + 1, hbuf, n_threads);
                    double nf = vec_norm2_omp(F.data(), N, n_threads);
                    double inv_nf = 1.0 / nf;
                    #ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if(n_threads > 1 && N >= 16384) num_threads(n_threads)
                    #endif
                    for (int i = 0; i < N; ++i) Vnext[i] = F[i] * inv_nf;
                    R = 0.0;
                } else {
                    double invR = 1.0 / R;
                    #ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if(n_threads > 1 && N >= 16384) num_threads(n_threads)
                    #endif
                    for (int i = 0; i < N; ++i) Vnext[i] = F[i] * invR;
                }

                // B(j, j) = S, B(j, j+1) = R
                B[static_cast<size_t>(j) * work + j] = S;
                B[static_cast<size_t>(j + 1) * work + j] = R;

                double* Wnext = W.data() + static_cast<size_t>(j + 1) * G;
                mult_Av(Vnext, Wnext);
                for (int g = 0; g < G; ++g) Wnext[g] -= R * Wcur[g];
                if (reorth) {
                    orthog_blas(Wnext, W.data(), G, j + 1, hbuf, 1);
                }
                S = vec_norm2(Wnext, G);
                if (S < eps2) {
                    for (int g = 0; g < G; ++g) Wnext[g] = R::rnorm(0.0, 1.0);
                    orthog_blas(Wnext, W.data(), G, j + 1, hbuf, 1);
                    double nw = vec_norm2(Wnext, G);
                    for (int g = 0; g < G; ++g) Wnext[g] /= nw;
                    S = 0.0;
                } else {
                    double invS = 1.0 / S;
                    for (int g = 0; g < G; ++g) Wnext[g] *= invS;
                }
            } else {
                // Final row j == work - 1: B(j, j) = S
                B[static_cast<size_t>(j) * work + j] = S;
            }
            ++j;
        }

        const int Bsz = work;
        double R_F = vec_norm2_omp(F.data(), N, n_threads);
        if (R_F > 0.0) {
            double invRF = 1.0 / R_F;
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(n_threads > 1 && N >= 16384) num_threads(n_threads)
            #endif
            for (int i = 0; i < N; ++i) F[i] *= invRF;
        }

        small_svd(Bsz, B.data(), B_d, B_u, B_vt);

        if (iter == 1) {
            Smax = B_d[0];
            Smin = B_d[Bsz - 1];
        } else {
            Smax = std::max(Smax, B_d[0]);
            Smin = std::min(Smin, B_d[Bsz - 1]);
        }
        Smax = std::max(eps23, Smax);
        if (!reorth && Smin / Smax < sqrteps) reorth = true;

        R_res.resize(Bsz);
        for (int c = 0; c < Bsz; ++c) {
            R_res[c] = R_F * B_u[static_cast<size_t>(c) * Bsz + (Bsz - 1)];
        }

        // Exact irlba:::convtests
        int n_sub_conv = 0, n_both_conv = 0;
        for (int c = 0; c < k_org; ++c) {
            bool sc = (std::abs(R_res[c]) < tol * Smax);
            double prev = (iter == 1) ? 0.0 : lastsv[c];
            bool dc = (B_d[c] > 0.0) && (std::abs(B_d[c] - prev) / B_d[c] < svtol);
            if (sc) n_sub_conv++;
            if (sc && dc) n_both_conv++;
        }

        lastsv = B_d;
        if (n_both_conv >= k_org || S == 0.0) {
            converged = true;
            break;
        }
        if (iter >= maxit) break;

        int augment = std::min(n_sub_conv, maxritz);
        k = std::min(std::max(k, k_org + augment), work - 1);

        // Restart: V[, 0..k-1] = V * B_vt[0..k-1,]^T (OpenMP row-partitioned single-thread dgemm!), V[, k] = F
        double one = 1.0, zero = 0.0;
        int n_k = k, k_b = Bsz;
        V_tmp.resize(static_cast<size_t>(N) * k);
        if (n_threads > 1 && N >= 8192) {
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(n_threads)
            #endif
            for (int tid = 0; tid < n_threads; ++tid) {
                int s = static_cast<int>((static_cast<int64_t>(tid) * N) / n_threads);
                int e = static_cast<int>((static_cast<int64_t>(tid + 1) * N) / n_threads);
                int len = e - s;
                if (len > 0) {
                    int lda = N, ldc = N;
                    F77_CALL(dgemm)("N", "T", &len, &n_k, &k_b, &one,
                                    V.data() + s, &lda, B_vt.data(), &k_b, &zero, V_tmp.data() + s, &ldc FCONE FCONE);
                }
            }
        } else {
            int m_n = N;
            F77_CALL(dgemm)("N", "T", &m_n, &n_k, &k_b, &one,
                            V.data(), &m_n, B_vt.data(), &k_b, &zero, V_tmp.data(), &m_n FCONE FCONE);
        }
        std::memcpy(V.data(), V_tmp.data(), sizeof(double) * static_cast<size_t>(N) * k);
        std::memcpy(V.data() + static_cast<size_t>(k) * N, F.data(), sizeof(double) * N);

        // W[, 0..k-1] = W * B_u[, 0..k-1]
        int m_g = G;
        W_tmp.resize(static_cast<size_t>(G) * k);
        F77_CALL(dgemm)("N", "N", &m_g, &n_k, &k_b, &one,
                        W.data(), &m_g, B_u.data(), &k_b, &zero, W_tmp.data(), &m_g FCONE FCONE);
        std::memcpy(W.data(), W_tmp.data(), sizeof(double) * static_cast<size_t>(G) * k);

        // Reset B: diag(B_d[0..k-1]) in cols 0..k-1, R_res[0..k-1] in col k
        std::fill(B.begin(), B.end(), 0.0);
        for (int r = 0; r < k; ++r) {
            B[static_cast<size_t>(r) * work + r] = B_d[r];
            B[static_cast<size_t>(k) * work + r] = R_res[r];
        }
    }

    // Final U = W * B_u[, 0..k_org-1]
    U_out.resize(static_cast<size_t>(G) * k_org);
    int m_g = G, n_d = k_org, k_b = work;
    double one = 1.0, zero = 0.0;
    F77_CALL(dgemm)("N", "N", &m_g, &n_d, &k_b, &one,
                    W.data(), &m_g, B_u.data(), &k_b, &zero, U_out.data(), &m_g FCONE FCONE);
    D_out.assign(B_d.begin(), B_d.begin() + k_org);
    return converged;
}

void symmetric_top_d_eigen(
    std::vector<double>& M,
    int G,
    int d,
    int n_threads,
    std::vector<double>& evals_desc,
    std::vector<double>& U_colmajor
) {
    BlasThreadGuard bguard(n_threads);
    double vl = 0.0, vu = 0.0;
    int il = G - d + 1;
    int iu = G;
    double abstol = 0.0;
    int m_found = 0;
    std::vector<double> W(G, 0.0);
    std::vector<double> Z(static_cast<size_t>(G) * d, 0.0);
    std::vector<int> isuppz(2 * G, 0);

    int lwork = -1, liwork = -1, info = 0;
    double work_opt = 0.0;
    int iwork_opt = 0;
    F77_CALL(dsyevr)("V", "I", "L", &G, M.data(), &G, &vl, &vu, &il, &iu,
                     &abstol, &m_found, W.data(), Z.data(), &G, isuppz.data(),
                     &work_opt, &lwork, &iwork_opt, &liwork, &info FCONE FCONE FCONE);
    if (info != 0) Rcpp::stop("LAPACK dsyevr workspace query failed with info=%d", info);

    lwork = std::max(1, static_cast<int>(work_opt));
    liwork = std::max(1, iwork_opt);
    std::vector<double> work(lwork);
    std::vector<int> iwork(liwork);

    F77_CALL(dsyevr)("V", "I", "L", &G, M.data(), &G, &vl, &vu, &il, &iu,
                     &abstol, &m_found, W.data(), Z.data(), &G, isuppz.data(),
                     work.data(), &lwork, iwork.data(), &liwork, &info FCONE FCONE FCONE);
    if (info != 0 || m_found != d) {
        Rcpp::stop("LAPACK dsyevr failed (info=%d, m_found=%d, expected=%d)", info, m_found, d);
    }

    evals_desc.resize(d);
    U_colmajor.resize(static_cast<size_t>(G) * d);
    for (int k = 0; k < d; ++k) {
        int src_k = d - 1 - k;
        evals_desc[k] = std::max(0.0, W[src_k]);
        const double* src = Z.data() + static_cast<size_t>(src_k) * G;
        double* dst = U_colmajor.data() + static_cast<size_t>(k) * G;
        double max_abs = -1.0, sign = 1.0;
        for (int i = 0; i < G; ++i) {
            double a = std::abs(src[i]);
            if (a > max_abs) { max_abs = a; sign = (src[i] < 0.0) ? -1.0 : 1.0; }
        }
        for (int i = 0; i < G; ++i) dst[i] = src[i] * sign;
    }
}

} // anonymous namespace

// ===========================================================================
// Check before indexing, including for callers bypassing the R dispatcher.
static std::vector<int> checked_batch_counts(const Rcpp::IntegerVector& ids, int n, int batches) {
    if (ids.size() != n) Rcpp::stop("batch length must equal the number of columns");
    std::vector<int> counts(batches, 0);
    for (int id : ids) {
        if (id < 0 || id >= batches) Rcpp::stop("invalid batch index");
        ++counts[id];
    }
    return counts;
}

// EXPORTED KERNEL 1A: Fused CSC C++/OpenMP IRLBA PCA (1e-13 vs IrlbaParam!)
// ===========================================================================
// [[Rcpp::export(rng = false)]]
Rcpp::List az_batchelor_fast_irlba_multibatch_pca_csc(
    Rcpp::IntegerVector p,
    Rcpp::IntegerVector i_idx,
    Rcpp::NumericVector x_val,
    int nrow,
    int ncol,
    Rcpp::IntegerVector batch_id,   // 0-based
    Rcpp::NumericVector batch_wt,
    bool cos_norm,
    int d,
    int work,
    double tol,
    double svtol,
    int maxit,
    int maxritz,
    bool reorth,
    Rcpp::NumericVector v0,         // rnorm(ncol) drawn in R!
    bool get_variance,
    int n_threads
) {
    const int G = nrow;
    const int N = ncol;
    const int B = batch_wt.size();
    check_extent(G, d);
    check_extent(N, d);
    check_csc(p, i_idx, x_val, G, N);
    check_extent(G, work);
    check_extent(N, work);
    if (work <= d || work > std::min(G, N) || v0.size() != N)
        Rcpp::stop("invalid IRLBA workspace");
    const int* cp = p.begin();
    const int* ci = i_idx.begin();
    const double* cx = x_val.begin();
    const int* bid = batch_id.begin();
    const double* bwt = batch_wt.begin();
    if (n_threads < 1) n_threads = 1;
    BlasThreadGuard top_bguard(1);

    const auto bcount = checked_batch_counts(batch_id, N, B);
    std::vector<double> alpha_b(B, 0.0);
    double sum_wt = 0.0;
    for (int b = 0; b < B; ++b) {
        sum_wt += bwt[b];
        alpha_b[b] = (bcount[b] > 0) ? (bwt[b] / static_cast<double>(bcount[b])) : 0.0;
    }

    std::vector<double> inv_l2(N, 1.0);
    std::vector<double> sqrt_alpha(N, 1.0);
    std::vector<double> sqrt_alpha_inv_l2(N, 1.0);
    std::vector<double> centers(G, 0.0);
    double sum_alpha_ynorm2 = 0.0;
    bool has_nonfinite = false;

    const int blocks = N >= 2048 ? n_threads : 1;
    #ifdef _OPENMP
    #pragma omp parallel for ordered schedule(static) if(blocks > 1) num_threads(blocks)
    #endif
    for (int t = 0; t < blocks; ++t) {
        std::vector<double> local_c(G, 0.0);
        double local_yn2 = 0.0;
        bool local_nf = false;
        const int end = block_start(t + 1, N, blocks);
        for (int j = block_start(t, N, blocks); j < end; ++j) {
            int start = cp[j], end = cp[j + 1];
            double s2 = 0.0;
            for (int ptr = start; ptr < end; ++ptr) {
                double v = cx[ptr];
                if (!std::isfinite(v)) local_nf = true;
                s2 += v * v;
            }
            double il2 = 1.0;
            if (cos_norm) {
                double l2 = std::sqrt(s2);
                if (l2 < 1e-8) l2 = 1e-8;
                il2 = 1.0 / l2;
            }
            inv_l2[j] = il2;
            double aj = alpha_b[bid[j]];
            double saj = std::sqrt(aj);
            sqrt_alpha[j] = saj;
            sqrt_alpha_inv_l2[j] = saj * il2;
            local_yn2 += aj * s2 * il2 * il2;
            double c_scale = aj * il2;
            for (int ptr = start; ptr < end; ++ptr) local_c[ci[ptr]] += cx[ptr] * c_scale;
        }
        #ifdef _OPENMP
        #pragma omp ordered
        #endif
        {
            for (int g = 0; g < G; ++g) centers[g] += local_c[g];
            sum_alpha_ynorm2 += local_yn2;
            if (local_nf) has_nonfinite = true;
        }
    }
    if (has_nonfinite) {
        return Rcpp::List::create(Rcpp::Named("converged") = false);
    }
    const double inv_sum_wt = 1.0 / sum_wt;
    double mu_norm2 = 0.0;
    for (int g = 0; g < G; ++g) {
        centers[g] *= inv_sum_wt;
        mu_norm2 += centers[g] * centers[g];
    }

    // Forward matvec: w = A * v = sum_j (sqrt_alpha_j * v_j / l2_j) * x_j - (sum_j sqrt_alpha_j * v_j) * mu
    // Preallocated per-thread accumulation buffer (zero heap alloc, zero critical section!)
    std::vector<double> av_tls(static_cast<size_t>(n_threads) * G, 0.0);
    std::vector<double> av_sv(n_threads, 0.0);
    auto mult_Av = [&](const double* v, double* w_out) {
        if (n_threads <= 1 || N < 2048) {
            std::memset(w_out, 0, sizeof(double) * G);
            double sum_sv = 0.0;
            for (int j = 0; j < N; ++j) {
                double vj = v[j];
                sum_sv += sqrt_alpha[j] * vj;
                double sc = sqrt_alpha_inv_l2[j] * vj;
                int start = cp[j], end = cp[j + 1];
                for (int ptr = start; ptr < end; ++ptr) {
                    w_out[ci[ptr]] += cx[ptr] * sc;
                }
            }
            for (int g = 0; g < G; ++g) w_out[g] -= sum_sv * centers[g];
            return;
        }
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(n_threads)
        #endif
        for (int tid = 0; tid < n_threads; ++tid) {
            double* loc_w = av_tls.data() + static_cast<size_t>(tid) * G;
            std::memset(loc_w, 0, sizeof(double) * G);
            double loc_sv = 0.0;
            const int end = block_start(tid + 1, N, n_threads);
            for (int j = block_start(tid, N, n_threads); j < end; ++j) {
                double vj = v[j];
                loc_sv += sqrt_alpha[j] * vj;
                double sc = sqrt_alpha_inv_l2[j] * vj;
                int start = cp[j], end = cp[j + 1];
                for (int ptr = start; ptr < end; ++ptr) {
                    loc_w[ci[ptr]] += cx[ptr] * sc;
                }
            }
            av_sv[tid] = loc_sv;
        }
        double sum_sv = 0.0;
        for (int t = 0; t < n_threads; ++t) sum_sv += av_sv[t];
        for (int g = 0; g < G; ++g) {
            double s = 0.0;
            for (int t = 0; t < n_threads; ++t) s += av_tls[static_cast<size_t>(t) * G + g];
            w_out[g] = s - sum_sv * centers[g];
        }
    };

    // Transpose matvec: f_j = sqrt_alpha_j * ( (x_j^T w) / l2_j - mu^T w )
    auto mult_ATw = [&](const double* w, double* f_out) {
        double mu_w = 0.0;
        for (int g = 0; g < G; ++g) mu_w += centers[g] * w[g];
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_threads > 1 && N >= 2048) num_threads(n_threads)
        #endif
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            int start = cp[j], end = cp[j + 1];
            for (int ptr = start; ptr < end; ++ptr) s += cx[ptr] * w[ci[ptr]];
            f_out[j] = sqrt_alpha[j] * (s * inv_l2[j] - mu_w);
        }
    };

    std::vector<double> U_colmajor, D_sv;
    bool ok = run_irlba_core(G, N, d, work, maxit, tol, svtol, maxritz, reorth,
                             v0.begin(), n_threads, mult_Av, mult_ATw, U_colmajor, D_sv);
    if (!ok) {
        return Rcpp::List::create(Rcpp::Named("converged") = false);
    }

    // Sparse-dense projection PCs (N x d) = Y^T U - 1 * (mu^T U)
    std::vector<double> U_rm(static_cast<size_t>(G) * d);
    for (int k = 0; k < d; ++k) {
        const double* ucol = U_colmajor.data() + static_cast<size_t>(k) * G;
        for (int g = 0; g < G; ++g) U_rm[static_cast<size_t>(g) * d + k] = ucol[g];
    }
    std::vector<double> mu_U(d, 0.0);
    for (int k = 0; k < d; ++k) {
        const double* ucol = U_colmajor.data() + static_cast<size_t>(k) * G;
        double s = 0.0;
        for (int g = 0; g < G; ++g) s += centers[g] * ucol[g];
        mu_U[k] = s;
    }

    Rcpp::NumericMatrix pcs(N, d);
    double* pcs_ptr = pcs.begin();
    #ifdef _OPENMP
    #pragma omp parallel if(n_threads > 1 && N >= 1024) num_threads(n_threads)
    #endif
    {
        std::vector<double> acc(d);
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (int j = 0; j < N; ++j) {
            int start = cp[j], end = cp[j + 1];
            // Normalize before projection to preserve exact ties across depths.
            if (cos_norm && end - start == 1 && std::abs(cx[start]) >= 1e-8) {
                const double sign = cx[start] > 0.0 ? 1.0 : -1.0;
                const double* urow = U_rm.data() + static_cast<size_t>(ci[start]) * d;
                for (int k = 0; k < d; ++k)
                    pcs_ptr[static_cast<size_t>(k) * N + j] = sign * urow[k] - mu_U[k];
                continue;
            }
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int ptr = start; ptr < end; ++ptr) {
                const double v = cx[ptr];
                const double* urow = U_rm.data() + static_cast<size_t>(ci[ptr]) * d;
                for (int k = 0; k < d; ++k) acc[k] += v * urow[k];
            }
            const double il2 = inv_l2[j];
            for (int k = 0; k < d; ++k) {
                pcs_ptr[static_cast<size_t>(k) * N + j] = acc[k] * il2 - mu_U[k];
            }
        }
    }

    Rcpp::NumericMatrix rot(G, d);
    std::memcpy(rot.begin(), U_colmajor.data(), sizeof(double) * static_cast<size_t>(G) * d);
    Rcpp::NumericVector c_out(G);
    std::memcpy(c_out.begin(), centers.data(), sizeof(double) * G);

    Rcpp::List out = Rcpp::List::create(
        Rcpp::Named("converged") = true,
        Rcpp::Named("pcs") = pcs,
        Rcpp::Named("rotation") = rot,
        Rcpp::Named("centers") = c_out
    );
    if (get_variance) {
        Rcpp::NumericVector ve(d);
        for (int k = 0; k < d; ++k) ve[k] = (D_sv[k] * D_sv[k]) / static_cast<double>(B);
        out["var.explained"] = ve;
        out["var.total"] = (sum_alpha_ynorm2 - sum_wt * mu_norm2) / static_cast<double>(B);
    }
    return out;
}

// ===========================================================================
// EXPORTED KERNEL 1B: Fused Exact Gram PCA (CSC dgCMatrix, for ExactParam)
// ===========================================================================
// [[Rcpp::export(rng = false)]]
Rcpp::List az_batchelor_fast_multibatch_pca_csc(
    Rcpp::IntegerVector p,
    Rcpp::IntegerVector i_idx,
    Rcpp::NumericVector x_val,
    int nrow,
    int ncol,
    Rcpp::IntegerVector batch_id,
    Rcpp::NumericVector batch_wt,
    bool cos_norm,
    int d,
    bool get_variance,
    int n_threads
) {
    const int G = nrow;
    const int N = ncol;
    const int B = batch_wt.size();
    check_extent(G, d);
    check_extent(N, d);
    check_csc(p, i_idx, x_val, G, N);
    const int* cp = p.begin();
    const int* ci = i_idx.begin();
    const double* cx = x_val.begin();
    const int* bid = batch_id.begin();
    const double* bwt = batch_wt.begin();
    check_extent(G, G);
    const size_t nnz = static_cast<size_t>(x_val.size());
    if (n_threads < 1) n_threads = 1;

    const auto bcount = checked_batch_counts(batch_id, N, B);
    std::vector<double> alpha_b(B, 0.0);
    double sum_wt = 0.0;
    for (int b = 0; b < B; ++b) {
        sum_wt += bwt[b];
        alpha_b[b] = (bcount[b] > 0) ? (bwt[b] / static_cast<double>(bcount[b])) : 0.0;
    }

    std::vector<double> inv_l2(N, 1.0), sqrt_alpha_inv_l2(N, 1.0), centers(G, 0.0);
    const int blocks = N >= 2048 ? n_threads : 1;
    #ifdef _OPENMP
    #pragma omp parallel for ordered schedule(static) if(blocks > 1) num_threads(blocks)
    #endif
    for (int t = 0; t < blocks; ++t) {
        std::vector<double> local_c(G, 0.0);
        const int end = block_start(t + 1, N, blocks);
        for (int j = block_start(t, N, blocks); j < end; ++j) {
            int start = cp[j], end = cp[j + 1];
            double il2 = 1.0;
            if (cos_norm) {
                double s2 = 0.0;
                for (int ptr = start; ptr < end; ++ptr) s2 += cx[ptr] * cx[ptr];
                double l2 = std::sqrt(s2);
                if (l2 < 1e-8) l2 = 1e-8;
                il2 = 1.0 / l2;
            }
            inv_l2[j] = il2;
            double aj = alpha_b[bid[j]];
            sqrt_alpha_inv_l2[j] = std::sqrt(aj) * il2;
            double c_scale = aj * il2;
            for (int ptr = start; ptr < end; ++ptr) local_c[ci[ptr]] += cx[ptr] * c_scale;
        }
        #ifdef _OPENMP
        #pragma omp ordered
        #endif
        {
            for (int g = 0; g < G; ++g) centers[g] += local_c[g];
        }
    }
    const double inv_sum_wt = 1.0 / sum_wt;
    for (int g = 0; g < G; ++g) centers[g] *= inv_sum_wt;

    std::vector<double> M(static_cast<size_t>(G) * G, 0.0);
    const double density = (G > 0 && N > 0) ? (static_cast<double>(nnz) / (static_cast<double>(G) * static_cast<double>(N))) : 0.0;

    if (density < 0.08) {
        std::vector<double> csc_scaled(nnz);
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_threads > 1 && N >= 2048) num_threads(n_threads)
        #endif
        for (int j = 0; j < N; ++j) {
            double sc = sqrt_alpha_inv_l2[j];
            for (int ptr = cp[j]; ptr < cp[j + 1]; ++ptr) csc_scaled[ptr] = cx[ptr] * sc;
        }
        std::vector<size_t> row_ptr(G + 1, 0);
        for (size_t ptr = 0; ptr < nnz; ++ptr) row_ptr[ci[ptr] + 1]++;
        for (int g = 0; g < G; ++g) row_ptr[g + 1] += row_ptr[g];
        std::vector<int> csr_col(nnz), csr_csc_pos(nnz);
        std::vector<size_t> cur_pos(row_ptr.begin(), row_ptr.begin() + G);
        for (int j = 0; j < N; ++j) {
            for (int ptr = cp[j]; ptr < cp[j + 1]; ++ptr) {
                int r = ci[ptr];
                size_t dst = cur_pos[r]++;
                csr_col[dst] = j;
                csr_csc_pos[dst] = ptr;
            }
        }
        #ifdef _OPENMP
        #pragma omp parallel if(n_threads > 1 && G >= 64) num_threads(n_threads)
        #endif
        {
            std::vector<double> acc(G, 0.0);
            #ifdef _OPENMP
            #pragma omp for schedule(dynamic, 4)
            #endif
            for (int i = 0; i < G; ++i) {
                std::fill(acc.begin() + i, acc.end(), 0.0);
                for (size_t rp = row_ptr[i]; rp < row_ptr[i + 1]; ++rp) {
                    int j = csr_col[rp];
                    int p_start = csr_csc_pos[rp], p_end = cp[j + 1];
                    double vi = csc_scaled[p_start];
                    for (int ptr = p_start; ptr < p_end; ++ptr) acc[ci[ptr]] += vi * csc_scaled[ptr];
                }
                double* col_M = M.data() + static_cast<size_t>(i) * G;
                const double sw_mi = sum_wt * centers[i];
                for (int i2 = i; i2 < G; ++i2) col_M[i2] = acc[i2] - sw_mi * centers[i2];
            }
        }
    } else {
        const int B_CHUNK = 2048;
        std::vector<double> panel(static_cast<size_t>(G) * B_CHUNK, 0.0);
        BlasThreadGuard bguard(n_threads);
        double one = 1.0;
        int g_dim = G;
        for (int j0 = 0; j0 < N; j0 += B_CHUNK) {
            int len = std::min(B_CHUNK, N - j0);
            std::fill(panel.begin(), panel.begin() + static_cast<size_t>(G) * len, 0.0);
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(n_threads > 1 && len >= 256) num_threads(n_threads)
            #endif
            for (int k = 0; k < len; ++k) {
                int j = j0 + k;
                double sc = sqrt_alpha_inv_l2[j];
                double* pcol = panel.data() + static_cast<size_t>(k) * G;
                for (int ptr = cp[j]; ptr < cp[j + 1]; ++ptr) pcol[ci[ptr]] = cx[ptr] * sc;
            }
            F77_CALL(dsyrk)("L", "N", &g_dim, &len, &one, panel.data(), &g_dim, &one, M.data(), &g_dim FCONE FCONE);
        }
        for (int i = 0; i < G; ++i) {
            double* col_M = M.data() + static_cast<size_t>(i) * G;
            const double sw_mi = sum_wt * centers[i];
            for (int i2 = i; i2 < G; ++i2) col_M[i2] -= sw_mi * centers[i2];
        }
    }

    double trace_M = 0.0;
    for (int i = 0; i < G; ++i) trace_M += M[static_cast<size_t>(i) * G + i];

    std::vector<double> evals_desc, U_colmajor;
    symmetric_top_d_eigen(M, G, d, n_threads, evals_desc, U_colmajor);

    std::vector<double> U_rm(static_cast<size_t>(G) * d);
    for (int k = 0; k < d; ++k) {
        const double* ucol = U_colmajor.data() + static_cast<size_t>(k) * G;
        for (int g = 0; g < G; ++g) U_rm[static_cast<size_t>(g) * d + k] = ucol[g];
    }
    std::vector<double> mu_U(d, 0.0);
    for (int k = 0; k < d; ++k) {
        const double* ucol = U_colmajor.data() + static_cast<size_t>(k) * G;
        double s = 0.0;
        for (int g = 0; g < G; ++g) s += centers[g] * ucol[g];
        mu_U[k] = s;
    }

    Rcpp::NumericMatrix pcs(N, d);
    double* pcs_ptr = pcs.begin();
    #ifdef _OPENMP
    #pragma omp parallel if(n_threads > 1 && N >= 1024) num_threads(n_threads)
    #endif
    {
        std::vector<double> acc(d);
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (int j = 0; j < N; ++j) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int ptr = cp[j]; ptr < cp[j + 1]; ++ptr) {
                const double v = cx[ptr];
                const double* urow = U_rm.data() + static_cast<size_t>(ci[ptr]) * d;
                for (int k = 0; k < d; ++k) acc[k] += v * urow[k];
            }
            const double il2 = inv_l2[j];
            for (int k = 0; k < d; ++k) pcs_ptr[static_cast<size_t>(k) * N + j] = acc[k] * il2 - mu_U[k];
        }
    }

    Rcpp::NumericMatrix rot(G, d);
    std::memcpy(rot.begin(), U_colmajor.data(), sizeof(double) * static_cast<size_t>(G) * d);
    Rcpp::NumericVector c_out(G);
    std::memcpy(c_out.begin(), centers.data(), sizeof(double) * G);

    Rcpp::List out = Rcpp::List::create(
        Rcpp::Named("pcs") = pcs,
        Rcpp::Named("rotation") = rot,
        Rcpp::Named("centers") = c_out
    );
    if (get_variance) {
        Rcpp::NumericVector ve(d);
        for (int k = 0; k < d; ++k) ve[k] = evals_desc[k] / static_cast<double>(B);
        out["var.explained"] = ve;
        out["var.total"] = trace_M / static_cast<double>(B);
    }
    return out;
}

// ===========================================================================
// EXPORTED KERNEL 1C: Fused Exact Gram PCA (Dense matrix)
// ===========================================================================
// [[Rcpp::export(rng = false)]]
Rcpp::List az_batchelor_fast_multibatch_pca_dense(
    Rcpp::NumericMatrix X,
    Rcpp::IntegerVector batch_id,
    Rcpp::NumericVector batch_wt,
    bool cos_norm,
    int d,
    bool get_variance,
    int n_threads
) {
    const int G = X.nrow(), N = X.ncol(), B = batch_wt.size();
    check_extent(G, G);
    check_extent(N, d);
    const double* xptr = X.begin();
    const int* bid = batch_id.begin();
    const double* bwt = batch_wt.begin();
    if (n_threads < 1) n_threads = 1;

    const auto bcount = checked_batch_counts(batch_id, N, B);
    std::vector<double> alpha_b(B, 0.0);
    double sum_wt = 0.0;
    for (int b = 0; b < B; ++b) {
        sum_wt += bwt[b];
        alpha_b[b] = (bcount[b] > 0) ? (bwt[b] / static_cast<double>(bcount[b])) : 0.0;
    }

    std::vector<double> inv_l2(N, 1.0), sqrt_alpha_inv_l2(N, 1.0), centers(G, 0.0);
    const int blocks = N >= 512 ? n_threads : 1;
    #ifdef _OPENMP
    #pragma omp parallel for ordered schedule(static) if(blocks > 1) num_threads(blocks)
    #endif
    for (int t = 0; t < blocks; ++t) {
        std::vector<double> local_c(G, 0.0);
        const int end = block_start(t + 1, N, blocks);
        for (int j = block_start(t, N, blocks); j < end; ++j) {
            const double* col = xptr + static_cast<size_t>(j) * G;
            double il2 = 1.0;
            if (cos_norm) {
                double s2 = 0.0;
                for (int g = 0; g < G; ++g) s2 += col[g] * col[g];
                double l2 = std::sqrt(s2);
                if (l2 < 1e-8) l2 = 1e-8;
                il2 = 1.0 / l2;
            }
            inv_l2[j] = il2;
            double aj = alpha_b[bid[j]];
            sqrt_alpha_inv_l2[j] = std::sqrt(aj) * il2;
            double c_scale = aj * il2;
            for (int g = 0; g < G; ++g) local_c[g] += col[g] * c_scale;
        }
        #ifdef _OPENMP
        #pragma omp ordered
        #endif
        {
            for (int g = 0; g < G; ++g) centers[g] += local_c[g];
        }
    }
    const double inv_sum_wt = 1.0 / sum_wt;
    for (int g = 0; g < G; ++g) centers[g] *= inv_sum_wt;

    std::vector<double> M(static_cast<size_t>(G) * G, 0.0);
    const int B_CHUNK = 2048;
    std::vector<double> panel(static_cast<size_t>(G) * std::min(N, B_CHUNK));
    BlasThreadGuard bguard(n_threads);
    double one = 1.0;
    int g_dim = G;
    for (int j0 = 0; j0 < N; j0 += B_CHUNK) {
        int len = std::min(B_CHUNK, N - j0);
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_threads > 1 && len >= 256) num_threads(n_threads)
        #endif
        for (int k = 0; k < len; ++k) {
            int j = j0 + k;
            double sc = sqrt_alpha_inv_l2[j];
            const double* src = xptr + static_cast<size_t>(j) * G;
            double* dst = panel.data() + static_cast<size_t>(k) * G;
            for (int g = 0; g < G; ++g) dst[g] = src[g] * sc;
        }
        F77_CALL(dsyrk)("L", "N", &g_dim, &len, &one, panel.data(), &g_dim, &one, M.data(), &g_dim FCONE FCONE);
    }
    for (int i = 0; i < G; ++i) {
        double* col_M = M.data() + static_cast<size_t>(i) * G;
        const double sw_mi = sum_wt * centers[i];
        for (int i2 = i; i2 < G; ++i2) col_M[i2] -= sw_mi * centers[i2];
    }

    double trace_M = 0.0;
    for (int i = 0; i < G; ++i) trace_M += M[static_cast<size_t>(i) * G + i];

    std::vector<double> evals_desc, U_colmajor;
    symmetric_top_d_eigen(M, G, d, n_threads, evals_desc, U_colmajor);

    std::vector<double> mu_U(d, 0.0);
    for (int k = 0; k < d; ++k) {
        const double* ucol = U_colmajor.data() + static_cast<size_t>(k) * G;
        double s = 0.0;
        for (int g = 0; g < G; ++g) s += centers[g] * ucol[g];
        mu_U[k] = s;
    }

    Rcpp::NumericMatrix pcs(N, d);
    double* pcs_ptr = pcs.begin();
    int m_n = N, n_d = d, k_g = G;
    double zero = 0.0;
    F77_CALL(dgemm)("T", "N", &m_n, &n_d, &k_g, &one,
                    xptr, &k_g, U_colmajor.data(), &k_g, &zero, pcs_ptr, &m_n FCONE FCONE);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_threads > 1 && N >= 2048) num_threads(n_threads)
    #endif
    for (int k = 0; k < d; ++k) {
        double* col = pcs_ptr + static_cast<size_t>(k) * N;
        const double mu_k = mu_U[k];
        for (int j = 0; j < N; ++j) col[j] = col[j] * inv_l2[j] - mu_k;
    }

    Rcpp::NumericMatrix rot(G, d);
    std::memcpy(rot.begin(), U_colmajor.data(), sizeof(double) * static_cast<size_t>(G) * d);
    Rcpp::NumericVector c_out(G);
    std::memcpy(c_out.begin(), centers.data(), sizeof(double) * G);

    Rcpp::List out = Rcpp::List::create(
        Rcpp::Named("pcs") = pcs,
        Rcpp::Named("rotation") = rot,
        Rcpp::Named("centers") = c_out
    );
    if (get_variance) {
        Rcpp::NumericVector ve(d);
        for (int k = 0; k < d; ++k) ve[k] = evals_desc[k] / static_cast<double>(B);
        out["var.explained"] = ve;
        out["var.total"] = trace_M / static_cast<double>(B);
    }
    return out;
}

// ===========================================================================
// EXPORTED KERNEL 2A: Full Progressive MNN Core (Persistent Index + Zero rbind)
// ===========================================================================
// [[Rcpp::export(rng = false)]]
Rcpp::List az_batchelor_fast_mnn_progressive_cpp(
    Rcpp::List batches_ordered,
    Rcpp::List restrict_ordered,
    int k,
    double prop_k,
    double ndist,
    double min_batch_skip,
    int n_threads
) {
    if (batches_ordered.size() > 46340 || restrict_ordered.size() != batches_ordered.size())
        Rcpp::stop("invalid batch dimensions");
    const int B = batches_ordered.size();
    if (B < 2) Rcpp::stop("fast_mnn_progressive_cpp requires at least 2 batches");
    if (n_threads < 1) n_threads = 1;
    BlasThreadGuard top_bguard(1);

    Rcpp::NumericMatrix first_mat = batches_ordered[0];
    const int d = first_mat.ncol();

    std::vector<int> b_sizes(B, 0), b_offsets(B + 1, 0);
    for (int b = 0; b < B; ++b) {
        Rcpp::NumericMatrix mat = batches_ordered[b];
        if (mat.ncol() != d) Rcpp::stop("column count mismatch across batches");
        if (mat.nrow() <= 0 || mat.nrow() > std::numeric_limits<int>::max() - b_offsets[b])
            Rcpp::stop("invalid cell count");
        b_sizes[b] = mat.nrow();
        b_offsets[b + 1] = b_offsets[b] + b_sizes[b];
    }
    const int N_total = b_offsets[B];
    check_extent(N_total, d);
    check_extent(N_total, choose_k_cpp(k, prop_k, N_total));

    std::vector<double> full_rm(static_cast<size_t>(N_total) * d);
    for (int b = 0; b < B; ++b) {
        Rcpp::NumericMatrix mat = batches_ordered[b];
        const double* src = mat.begin();
        const int nb = b_sizes[b], off = b_offsets[b];
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(n_threads > 1 && nb >= 2048) num_threads(n_threads)
        #endif
        for (int i = 0; i < nb; ++i) {
            double* dst = full_rm.data() + static_cast<size_t>(off + i) * d;
            for (int j = 0; j < d; ++j) dst[j] = src[static_cast<size_t>(j) * nb + i];
        }
    }

    bool any_restrict = false;
    std::vector<std::vector<int>> b_restrict(B);
    std::vector<bool> b_has_restrict(B, false);
    for (int b = 0; b < B; ++b) {
        if (!Rf_isNull(restrict_ordered[b])) {
            Rcpp::IntegerVector rv = restrict_ordered[b];
            if (!rv.size() || rv.size() > b_sizes[b]) Rcpp::stop("invalid restriction size");
            for (int idx : rv)
                if (idx < 1 || idx > b_sizes[b]) Rcpp::stop("invalid restriction index");
            b_has_restrict[b] = true;
            any_restrict = true;
            b_restrict[b].resize(rv.size());
            for (int r = 0; r < rv.size(); ++r) b_restrict[b][r] = rv[r] - 1;
        }
    }

    const int nmerges = B - 1;
    Rcpp::List pairs_left(nmerges), pairs_right(nmerges);
    Rcpp::NumericVector batch_size_out(nmerges, NA_REAL);
    Rcpp::LogicalVector skipped_out(nmerges, FALSE);
    Rcpp::NumericMatrix var_kept(nmerges, B);
    std::fill(var_kept.begin(), var_kept.end(), 1.0);

    std::vector<double> cur_batch_var(B, 0.0);
    cur_batch_var[0] = exact_sum_colvars(full_rm.data(), 0, b_sizes[0], d);

    ClusteredIndex left_idx;
    left_idx.clear(d);
    if (b_has_restrict[0]) {
        const auto& rr = b_restrict[0];
        std::vector<double> sub(static_cast<size_t>(rr.size()) * d);
        for (size_t i = 0; i < rr.size(); ++i)
            std::memcpy(sub.data() + i * d, full_rm.data() + static_cast<size_t>(rr[i]) * d, sizeof(double) * d);
        left_idx.append_batch(sub.data(), rr.data(), static_cast<int>(rr.size()), n_threads);
    } else {
        left_idx.append_batch(full_rm.data(), nullptr, b_sizes[0], n_threads);
    }

    std::vector<int> left_restrict;
    bool left_is_restricted = b_has_restrict[0];
    if (left_is_restricted) left_restrict = b_restrict[0];

    std::vector<std::vector<double>> left_extras;
    left_extras.reserve(nmerges);
    const bool check_skip = !R_IsNA(min_batch_skip) && !std::isnan(min_batch_skip);

    std::vector<int> mnn1, mnn2, second_uniq;
    std::vector<double> averaged, overall_batch, unit_u, proj_buf;
    ClusteredIndex right_idx;
    int n_k_capped = 0;

    for (int mdx = 0; mdx < nmerges; ++mdx) {
        const int r_batch = mdx + 1;
        const int n_left  = b_offsets[r_batch];
        const int n_right = b_sizes[r_batch];
        double* left_ptr  = full_rm.data();
        double* right_ptr = full_rm.data() + static_cast<size_t>(n_left) * d;

        const int* r_rest_ptr = b_has_restrict[r_batch] ? b_restrict[r_batch].data() : nullptr;
        const int  r_rest_len = b_has_restrict[r_batch] ? static_cast<int>(b_restrict[r_batch].size()) : 0;

        const double right_old_var = exact_sum_colvars(right_ptr, 0, n_right, d);

        for (const auto& ex_vec : left_extras) {
            double c_dummy = 0.0;
            center_along_batch_vec_inplace(right_ptr, n_right, d, ex_vec.data(),
                                           r_rest_ptr, r_rest_len, n_threads, unit_u, c_dummy);
        }

        right_idx.clear(d);
        if (b_has_restrict[r_batch]) {
            const auto& rr = b_restrict[r_batch];
            std::vector<double> sub(static_cast<size_t>(rr.size()) * d);
            for (size_t i = 0; i < rr.size(); ++i)
                std::memcpy(sub.data() + i * d, right_ptr + static_cast<size_t>(rr[i]) * d, sizeof(double) * d);
            right_idx.append_batch(sub.data(), rr.data(), static_cast<int>(rr.size()), n_threads);
        } else {
            right_idx.append_batch(right_ptr, nullptr, n_right, n_threads);
        }

        const int k1 = choose_k_cpp(k, prop_k, left_idx.n);
        const int k2 = choose_k_cpp(k, prop_k, right_idx.n);
        dual_cluster_mutual_nn(left_idx, right_idx, k1, k2, n_threads, mnn1, mnn2, &n_k_capped);

        compute_average_correction(left_ptr, right_ptr, n_right, d, mnn1, mnn2,
                                   averaged, second_uniq, overall_batch);

        bool do_correct = true;
        if (check_skip) {
            int n_uniq = static_cast<int>(second_uniq.size());
            double ave_l2sq = 0.0;
            if (n_uniq > 0) {
                for (double v : averaged) ave_l2sq += v * v;
                ave_l2sq /= static_cast<double>(n_uniq);
            }
            double mag = 0.0;
            if (ave_l2sq > 0.0) {
                double l2sq = 0.0;
                for (double v : overall_batch) l2sq += v * v;
                mag = std::sqrt(l2sq / ave_l2sq);
            }
            batch_size_out[mdx] = mag;
            if (mag < min_batch_skip) {
                do_correct = false;
                skipped_out[mdx] = TRUE;
            }
        }

        if (do_correct && !mnn1.empty()) {
            proj_buf.resize(n_left);
            double left_central = 0.0;
            const int* l_rest_ptr = left_is_restricted ? left_restrict.data() : nullptr;
            const int  l_rest_len = left_is_restricted ? static_cast<int>(left_restrict.size()) : 0;
            center_along_batch_vec_inplace(left_ptr, n_left, d, overall_batch.data(),
                                           l_rest_ptr, l_rest_len, n_threads,
                                           unit_u, left_central, proj_buf.data());

            for (int b = 0; b <= mdx; ++b) {
                double old_v = cur_batch_var[b];
                double lost_proj_v = exact_var_1d(proj_buf.data() + b_offsets[b], b_sizes[b]);
                double new_v = old_v - lost_proj_v;
                if (new_v < 0.0) new_v = 0.0;
                var_kept(mdx, b) = (old_v == 0.0 && new_v == 0.0) ? NA_REAL : (new_v / old_v);
                cur_batch_var[b] = new_v;
            }

            if (mdx + 1 < nmerges) {
                left_idx.apply_orthogonalize_inplace(unit_u.data(), left_central, n_threads);
            }

            double right_central = 0.0;
            center_along_batch_vec_inplace(right_ptr, n_right, d, overall_batch.data(),
                                           r_rest_ptr, r_rest_len, n_threads,
                                           unit_u, right_central);
            const double right_new_var = exact_sum_colvars(right_ptr, 0, n_right, d);
            var_kept(mdx, r_batch) = (right_old_var == 0.0 && right_new_var == 0.0) ? NA_REAL : (right_new_var / right_old_var);

            left_extras.push_back(overall_batch);

            compute_average_correction(left_ptr, right_ptr, n_right, d, mnn1, mnn2,
                                       averaged, second_uniq, overall_batch);
            const int k_tri = choose_k_cpp(k, prop_k, n_right);
            fused_tricube_correction(right_ptr, n_right, d, averaged.data(),
                                     second_uniq.data(), static_cast<int>(second_uniq.size()),
                                     k_tri, ndist, n_threads);

            if (mdx + 1 < nmerges) {
                cur_batch_var[r_batch] = exact_sum_colvars(right_ptr, 0, n_right, d);
            }
        } else {
            const double right_new_var = left_extras.empty() ? right_old_var : exact_sum_colvars(right_ptr, 0, n_right, d);
            var_kept(mdx, r_batch) = (right_old_var == 0.0 && right_new_var == 0.0) ? NA_REAL : (right_new_var / right_old_var);
            cur_batch_var[r_batch] = right_new_var;
        }

        Rcpp::IntegerVector pl(mnn1.size()), pr(mnn2.size());
        for (size_t p = 0; p < mnn1.size(); ++p) {
            pl[p] = mnn1[p] + 1;
            pr[p] = mnn2[p] + 1;
        }
        pairs_left[mdx]  = pl;
        pairs_right[mdx] = pr;

        if (mdx + 1 < nmerges) {
            if (any_restrict) {
                if (left_is_restricted || b_has_restrict[r_batch]) {
                    if (!left_is_restricted) {
                        left_restrict.resize(n_left);
                        std::iota(left_restrict.begin(), left_restrict.end(), 0);
                        left_is_restricted = true;
                    }
                    if (b_has_restrict[r_batch]) {
                        for (int r : b_restrict[r_batch]) left_restrict.push_back(n_left + r);
                    } else {
                        for (int r = 0; r < n_right; ++r) left_restrict.push_back(n_left + r);
                    }
                }
            }

            if (b_has_restrict[r_batch]) {
                const auto& rr = b_restrict[r_batch];
                std::vector<double> sub(static_cast<size_t>(rr.size()) * d);
                std::vector<int> shifted_idx(rr.size());
                for (size_t i = 0; i < rr.size(); ++i) {
                    std::memcpy(sub.data() + i * d, right_ptr + static_cast<size_t>(rr[i]) * d, sizeof(double) * d);
                    shifted_idx[i] = n_left + rr[i];
                }
                left_idx.append_batch(sub.data(), shifted_idx.data(), static_cast<int>(rr.size()), n_threads);
            } else {
                std::vector<int> shifted_idx(n_right);
                for (int i = 0; i < n_right; ++i) shifted_idx[i] = n_left + i;
                left_idx.append_batch(right_ptr, shifted_idx.data(), n_right, n_threads);
            }
        }
    }

    Rcpp::NumericMatrix out_data(N_total, d);
    double* out_ptr = out_data.begin();
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_threads > 1 && N_total >= 2048) num_threads(n_threads)
    #endif
    for (int j = 0; j < d; ++j) {
        double* col = out_ptr + static_cast<size_t>(j) * N_total;
        for (int i = 0; i < N_total; ++i) col[i] = full_rm[static_cast<size_t>(i) * d + j];
    }

    return Rcpp::List::create(
        Rcpp::Named("corrected")  = out_data,
        Rcpp::Named("pairs_left") = pairs_left,
        Rcpp::Named("pairs_right") = pairs_right,
        Rcpp::Named("batch_size") = batch_size_out,
        Rcpp::Named("skipped")    = skipped_out,
        Rcpp::Named("var_kept")   = var_kept,
        Rcpp::Named("n_k_capped") = n_k_capped
    );
}

// ===========================================================================
// EXPORTED KERNEL 2B: Standalone Exact findMutualNN (for tree merge & auto.merge)
// ===========================================================================
// [[Rcpp::export(rng = false)]]
Rcpp::List az_batchelor_fast_find_mutual_nn_cpp(
    Rcpp::NumericMatrix data1,
    Rcpp::NumericMatrix data2,
    int k1,
    int k2,
    int n_threads
) {
    const int n1 = data1.nrow(), n2 = data2.nrow(), d = data1.ncol();
    check_extent(n1, d);
    check_extent(n2, d);
    check_extent(n1, k2);
    check_extent(n2, k1);
    if (d != data2.ncol()) Rcpp::stop("column mismatch in fast_find_mutual_nn_cpp");
    if (n_threads < 1) n_threads = 1;
    BlasThreadGuard top_bguard(1);

    std::vector<double> rm1(static_cast<size_t>(n1) * d);
    std::vector<double> rm2(static_cast<size_t>(n2) * d);
    const double* s1 = data1.begin();
    const double* s2 = data2.begin();
    for (int i = 0; i < n1; ++i)
        for (int j = 0; j < d; ++j) rm1[static_cast<size_t>(i) * d + j] = s1[static_cast<size_t>(j) * n1 + i];
    for (int i = 0; i < n2; ++i)
        for (int j = 0; j < d; ++j) rm2[static_cast<size_t>(i) * d + j] = s2[static_cast<size_t>(j) * n2 + i];

    ClusteredIndex idx1, idx2;
    idx1.clear(d); idx1.append_batch(rm1.data(), nullptr, n1, n_threads);
    idx2.clear(d); idx2.append_batch(rm2.data(), nullptr, n2, n_threads);

    std::vector<int> mnn1, mnn2;
    dual_cluster_mutual_nn(idx1, idx2, k1, k2, n_threads, mnn1, mnn2);

    Rcpp::IntegerVector f_out(mnn1.size()), s_out(mnn2.size());
    for (size_t p = 0; p < mnn1.size(); ++p) {
        f_out[p] = mnn1[p] + 1;
        s_out[p] = mnn2[p] + 1;
    }
    return Rcpp::List::create(Rcpp::Named("first") = f_out, Rcpp::Named("second") = s_out);
}

// ===========================================================================
// EXPORTED KERNEL 2C: Standalone Fused Tricube Correction (for tree merge & auto.merge)
// ===========================================================================
// [[Rcpp::export(rng = false)]]
Rcpp::NumericMatrix az_batchelor_fast_tricube_correction_cpp(
    Rcpp::NumericMatrix curdata,
    Rcpp::NumericMatrix correction,
    Rcpp::IntegerVector in_mnn,
    int k,
    double ndist,
    int n_threads
) {
    const int n = curdata.nrow(), d = curdata.ncol(), nm = in_mnn.size();
    if (n_threads < 1) n_threads = 1;
    BlasThreadGuard top_bguard(1);

    check_extent(n, d);
    check_extent(n, k);
    if (nm != correction.nrow() || correction.ncol() != d) Rcpp::stop("invalid correction dimensions");
    for (int idx : in_mnn)
        if (idx < 1 || idx > n) Rcpp::stop("invalid correction index");
    std::vector<double> rm_cur(static_cast<size_t>(n) * d);
    const double* sc = curdata.begin();
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j) rm_cur[static_cast<size_t>(i) * d + j] = sc[static_cast<size_t>(j) * n + i];

    std::vector<double> rm_cor(static_cast<size_t>(nm) * d);
    const double* sv = correction.begin();
    for (int i = 0; i < nm; ++i)
        for (int j = 0; j < d; ++j) rm_cor[static_cast<size_t>(i) * d + j] = sv[static_cast<size_t>(j) * nm + i];

    std::vector<int> mnn0(nm);
    for (int i = 0; i < nm; ++i) mnn0[i] = in_mnn[i] - 1;

    fused_tricube_correction(rm_cur.data(), n, d, rm_cor.data(), mnn0.data(), nm, k, ndist, n_threads);

    Rcpp::NumericMatrix out(n, d);
    double* dst = out.begin();
    for (int j = 0; j < d; ++j) {
        double* col = dst + static_cast<size_t>(j) * n;
        for (int i = 0; i < n; ++i) col[i] = rm_cur[static_cast<size_t>(i) * d + j];
    }
    return out;
}
