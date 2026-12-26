// _harmony_fast.cpp — Round 3 Lossless SIMD-accelerated C++17 backend for harmonypy.run_harmony
// Zero external dependencies (no Armadillo, no BLAS/LAPACK, no Python.h).
// Runtime CPUID dispatch: AVX-512 (F+DQ+VL) -> AVX2+FMA -> portable scalar fallback.
// Deterministic task-order reductions: bit-identical output across ncores=1,4,8,...

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define HARMONY_X86_64 1
#else
#define HARMONY_X86_64 0
#endif

namespace {

constexpr unsigned kCellsPerTask = 1024;
constexpr size_t kMinParallelWork = size_t(1) << 16;
constexpr unsigned char kBadNormalizer = 1;

enum class SimdLevel : int { Scalar = 0, Avx2 = 1, Avx512 = 2 };

SimdLevel detect_simd_level() {
    if (const char* env = std::getenv("HARMONY_FORCE_SIMD")) {
        if (std::strcmp(env, "scalar") == 0) return SimdLevel::Scalar;
        if (std::strcmp(env, "avx2") == 0) return SimdLevel::Avx2;
        if (std::strcmp(env, "avx512") == 0) return SimdLevel::Avx512;
    }
#if HARMONY_X86_64 && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vl")) {
        return SimdLevel::Avx512;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return SimdLevel::Avx2;
    }
#endif
    return SimdLevel::Scalar;
}

inline size_t n_chunks(size_t n) { return (n + kCellsPerTask - 1) / kCellsPerTask; }
inline unsigned pad16(unsigned x) { return (x + 15u) & ~15u; }
inline unsigned pad8(unsigned x) { return (x + 7u) & ~7u; }

inline void* aligned_alloc64(size_t bytes) {
    if (bytes == 0) bytes = 64;
    bytes = ((bytes + 63) / 64) * 64;
#ifdef _WIN32
    return _aligned_malloc(bytes, 64);
#else
    return std::aligned_alloc(64, bytes);
#endif
}
inline void aligned_free64(void* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

template <class T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t cap = 0;
    size_t sz = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) { resize(n); }
    ~AlignedBuf() { aligned_free64(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), cap(o.cap), sz(o.sz) {
        o.ptr = nullptr; o.cap = 0; o.sz = 0;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            aligned_free64(ptr);
            ptr = o.ptr; cap = o.cap; sz = o.sz;
            o.ptr = nullptr; o.cap = 0; o.sz = 0;
        }
        return *this;
    }
    void resize(size_t n) {
        if (n > cap) {
            aligned_free64(ptr);
            size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
            if (bytes == 0) bytes = 64;
            ptr = static_cast<T*>(aligned_alloc64(bytes));
            if (!ptr) throw std::bad_alloc();
            cap = bytes / sizeof(T);
        }
        sz = n;
    }
    void zeros(size_t n) {
        resize(n);
        if (n > 0) std::memset(ptr, 0, n * sizeof(T));
    }
    void swap(AlignedBuf& o) noexcept {
        std::swap(ptr, o.ptr); std::swap(cap, o.cap); std::swap(sz, o.sz);
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    size_t size() const { return sz; }
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
};

template <class T>
class ThreadScratch {
public:
    ThreadScratch(unsigned n_threads, size_t n)
        : stride_(((n * sizeof(T) + 127) / 128) * (128 / sizeof(T))),
          buf_(stride_ * std::max(1u, n_threads)) {}
    T* get(unsigned tid) { return buf_.data() + stride_ * tid; }
private:
    size_t stride_;
    AlignedBuf<T> buf_;
};

class BackgroundJob {
public:
    BackgroundJob() = default;
    ~BackgroundJob() { wait(); }
    template <class F>
    bool try_start(F&& job) {
        wait();
        try { thread_ = std::thread(std::forward<F>(job)); return true; }
        catch (...) { return false; }
    }
    void wait() { if (thread_.joinable()) thread_.join(); }
private:
    std::thread thread_;
};

struct CellRun { unsigned group; unsigned begin; unsigned end; };
struct CellGroups { std::vector<unsigned> cells, offsets; std::vector<CellRun> runs; };
struct CovariatePair { std::vector<unsigned> batch_a, batch_b; CellGroups groups; };

void append_runs(std::vector<CellRun>& runs, unsigned group, unsigned begin, unsigned end) {
    for (unsigned start = begin; start < end; start += kCellsPerTask)
        runs.push_back({group, start, std::min(end, start + kCellsPerTask)});
}

void group_by_key(CellGroups& groups, const unsigned* key, unsigned n_cells, unsigned n_keys) {
    groups.offsets.assign(n_keys + 1, 0);
    for (unsigned j = 0; j < n_cells; ++j) groups.offsets[key[j] + 1]++;
    std::partial_sum(groups.offsets.begin(), groups.offsets.end(), groups.offsets.begin());
    groups.cells.resize(n_cells);
    std::vector<unsigned> next(groups.offsets.begin(), groups.offsets.end() - 1);
    for (unsigned j = 0; j < n_cells; ++j) groups.cells[next[key[j]]++] = j;
    groups.runs.clear();
    for (unsigned g = 0; g < n_keys; ++g)
        append_runs(groups.runs, g, groups.offsets[g], groups.offsets[g + 1]);
}

inline void scale_to_unit_length(float* x, unsigned n) {
    double sum = 0.0;
    for (unsigned i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
    if (sum == 0.0) return;
    const float norm = static_cast<float>(std::sqrt(sum));
    for (unsigned i = 0; i < n; ++i) x[i] = x[i] / norm;
}

inline float accumulate_f(const float* x, unsigned n) {
    float acc1 = 0.0f, acc2 = 0.0f;
    unsigned j;
    for (j = 1; j < n; j += 2) { acc1 += x[j - 1]; acc2 += x[j]; }
    if (j - 1 < n) acc1 += x[j - 1];
    return acc1 + acc2;
}

inline float dot_scalar(const float* a, const float* b, unsigned n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    unsigned i = 0;
    for (; i + 8 <= n; i += 8)
        for (unsigned l = 0; l < 8; ++l) acc[l] += a[i + l] * b[i + l];
    for (unsigned l = 0; i < n; ++i, ++l) acc[l] += a[i] * b[i];
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

inline bool objective_converged(float obj_old, float obj_new, float epsilon) {
    if (!std::isfinite(obj_old) || !std::isfinite(obj_new) || !std::isfinite(epsilon)) return false;
    if (obj_old == 0.0f) return obj_new == 0.0f;
    float delta = (obj_old - obj_new) / std::abs(obj_old);
    return delta >= 0.0f && delta < epsilon;
}

// Fast accurate (< 1 ULP) inline scalar logf for positive total in softmax entropy
inline float fast_logf_pos(float u) {
    uint32_t bits;
    std::memcpy(&bits, &u, sizeof(bits));
    int ei = int((bits & 0x7f800000u) >> 23) - 126;
    uint32_t mbits = (bits & 0x007fffffu) | 0x3f000000u;
    float m;
    std::memcpy(&m, &mbits, sizeof(m));
    if (m < 0.707106781186547524f) { m += m; ei -= 1; }
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float p = ((((1.0f / 9.0f) * y2 + (1.0f / 7.0f)) * y2 + (1.0f / 5.0f)) * y2 + (1.0f / 3.0f)) * y2 + 1.0f;
    return float(ei) * 0.693147180559945309f + 2.0f * y * p;
}

// =========================================================================
// Exact (<1 ULP) SIMD Math & Prefetch Helpers
// =========================================================================

#if HARMONY_X86_64

static inline void prefetch_vec_f32(const float* p, unsigned n) {
    const char* cp = reinterpret_cast<const char*>(p);
    const unsigned bytes = n * sizeof(float);
    for (unsigned off = 0; off < bytes; off += 64) {
        _mm_prefetch(cp + off, _MM_HINT_T0);
    }
}

// 8-entry table of 2^(i/8) in IEEE-754 double (fits in 1 ZMM for vpermpd!)
alignas(64) static const double kExp2Tab8[8] = {
    1.00000000000000000000, 1.09050773266525765921, 1.18920711500272106672, 1.29683955465100966593,
    1.41421356237309504880, 1.54221082540794082361, 1.68179283050742908606, 1.83400808640934246349
};

// Exact (<0.500001 ULP, 100% bit-identical to (float)exp((double)x)) 8-wide FP64 expf helper
__attribute__((target("avx512f,avx512dq,avx512vl")))
static inline __m256 expf8_neg_f64_avx512(__m256 x_f) {
    __m512d x = _mm512_cvtps_pd(x_f);
    const __m512d lo = _mm512_set1_pd(-104.0);
    const __m512d inv_ln2_8 = _mm512_set1_pd(8.0 * 1.44269504088896340736);
    const __m512d ln2_8 = _mm512_set1_pd(0.69314718055994530942 / 8.0);
    const __m512d tab = _mm512_load_pd(kExp2Tab8);
    const __m512d c6 = _mm512_set1_pd(1.0 / 720.0);
    const __m512d c5 = _mm512_set1_pd(1.0 / 120.0);
    const __m512d c4 = _mm512_set1_pd(1.0 / 24.0);
    const __m512d c3 = _mm512_set1_pd(1.0 / 6.0);
    const __m512d c2 = _mm512_set1_pd(0.5);
    const __m512d one = _mm512_set1_pd(1.0);

    __mmask8 under = _mm512_cmp_pd_mask(x, lo, _CMP_LT_OQ);
    __m512d xc = _mm512_max_pd(lo, x);
    __m512d nd = _mm512_roundscale_pd(_mm512_mul_pd(xc, inv_ln2_8), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(nd, ln2_8, xc);
    __m512i ni64 = _mm512_cvtepi32_epi64(_mm512_cvtpd_epi32(nd));
    __m512i idx = _mm512_and_si512(ni64, _mm512_set1_epi64(7));
    __m512i ki64 = _mm512_srai_epi64(ni64, 3);
    __m512d t = _mm512_permutexvar_pd(idx, tab);
    // Since t in [1, 2), its IEEE-754 double exponent is 1023; adding (k << 52) scales t by 2^k in 1 op!
    __m512d t_scaled = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(t), _mm512_slli_epi64(ki64, 52)));

    __m512d p = _mm512_fmadd_pd(c6, r, c5);
    p = _mm512_fmadd_pd(p, r, c4);
    p = _mm512_fmadd_pd(p, r, c3);
    p = _mm512_fmadd_pd(p, r, c2);
    p = _mm512_fmadd_pd(p, r, one);
    p = _mm512_fmadd_pd(p, r, one);

    __m512d res = _mm512_mul_pd(p, t_scaled);
    res = _mm512_mask_mov_pd(res, under, _mm512_setzero_pd());
    return _mm512_cvtpd_ps(res);
}

// Fast exact FP64-multiply replacement for float32 division by a scalar: (float)(double(v) * inv_d)
// Bit-identical to v / s for float32 with zero vdivps instructions!
__attribute__((target("avx512f,avx512dq,avx512vl")))
static inline __m512 mul_f64_scalar_avx512(__m512 v, __m512d scale_d) {
    __m256 lo = _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(v)), scale_d));
    __m256 hi = _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1)), scale_d));
    return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
}

__attribute__((target("avx512f,avx512dq,avx512vl")))
static inline __m512 expf_neg_avx512(__m512 x) {
    __m256 lo = expf8_neg_f64_avx512(_mm512_castps512_ps256(x));
    __m256 hi = expf8_neg_f64_avx512(_mm512_extractf32x8_ps(x, 1));
    return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
}

__attribute__((target("avx512f,avx512dq,avx512vl")))
static inline __m512 neg_logf_avx512(__m512 u) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7f800000);
    const __m512i mant_mask = _mm512_set1_epi32(0x007fffff);
    const __m512i half_bits = _mm512_set1_epi32(0x3f000000);
    const __m512 sqrt05 = _mm512_set1_ps(0.707106781186547524f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

    __mmask16 is_zero = _mm512_cmp_ps_mask(u, _mm512_setzero_ps(), _CMP_LE_OQ);
    __m512 safe_u = _mm512_mask_mov_ps(u, is_zero, one);
    __m512i bits = _mm512_castps_si512(safe_u);
    __m512i ei = _mm512_sub_epi32(_mm512_srli_epi32(_mm512_and_si512(bits, exp_mask), 23), _mm512_set1_epi32(126));
    __m512 m = _mm512_castsi512_ps(_mm512_or_si512(_mm512_and_si512(bits, mant_mask), half_bits));

    __mmask16 lt_s = _mm512_cmp_ps_mask(m, sqrt05, _CMP_LT_OQ);
    m = _mm512_mask_add_ps(m, lt_s, m, m);
    ei = _mm512_mask_sub_epi32(ei, lt_s, ei, _mm512_set1_epi32(1));

    __m512 y = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one));
    __m512 y2 = _mm512_mul_ps(y, y);
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.0f / 11.0f), y2, _mm512_set1_ps(1.0f / 9.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(1.0f / 7.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(1.0f / 5.0f));
    p = _mm512_fmadd_ps(p, y2, _mm512_set1_ps(1.0f / 3.0f));
    p = _mm512_fmadd_ps(p, y2, one);
    __m512 log_m = _mm512_mul_ps(_mm512_mul_ps(two, y), p);
    __m512 ef = _mm512_cvtepi32_ps(ei);
    __m512 log_u = _mm512_fmadd_ps(ef, ln2_hi, _mm512_fmadd_ps(ef, ln2_lo, log_m));
    __m512 neg_log = _mm512_sub_ps(_mm512_setzero_ps(), log_u);
    return _mm512_mask_mov_ps(neg_log, is_zero, _mm512_set1_ps(std::numeric_limits<float>::infinity()));
}

__attribute__((target("avx2,fma")))
static inline __m128 expf4_neg_f64_avx2(__m128 x_f) {
    __m256d x = _mm256_cvtps_pd(x_f);
    const __m256d lo = _mm256_set1_pd(-104.0);
    const __m256d inv_ln2_8 = _mm256_set1_pd(8.0 * 1.44269504088896340736);
    const __m256d ln2_8 = _mm256_set1_pd(0.69314718055994530942 / 8.0);
    const __m256d c6 = _mm256_set1_pd(1.0 / 720.0);
    const __m256d c5 = _mm256_set1_pd(1.0 / 120.0);
    const __m256d c4 = _mm256_set1_pd(1.0 / 24.0);
    const __m256d c3 = _mm256_set1_pd(1.0 / 6.0);
    const __m256d c2 = _mm256_set1_pd(0.5);
    const __m256d one = _mm256_set1_pd(1.0);

    __m256d under = _mm256_cmp_pd(x, lo, _CMP_LT_OQ);
    __m256d xc = _mm256_max_pd(lo, x);
    __m256d nd = _mm256_round_pd(_mm256_mul_pd(xc, inv_ln2_8), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(nd, ln2_8, xc);

    __m128i ni32 = _mm256_cvtpd_epi32(nd);
    __m128i idx32 = _mm_and_si128(ni32, _mm_set1_epi32(7));
    __m128i ki32 = _mm_srai_epi32(ni32, 3);
    __m256d t = _mm256_i32gather_pd(kExp2Tab8, idx32, 8);
    __m256i ki64 = _mm256_cvtepi32_epi64(ki32);
    __m256d t_scaled = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(t), _mm256_slli_epi64(ki64, 52)));

    __m256d p = _mm256_fmadd_pd(c6, r, c5);
    p = _mm256_fmadd_pd(p, r, c4);
    p = _mm256_fmadd_pd(p, r, c3);
    p = _mm256_fmadd_pd(p, r, c2);
    p = _mm256_fmadd_pd(p, r, one);
    p = _mm256_fmadd_pd(p, r, one);

    __m256d res = _mm256_andnot_pd(under, _mm256_mul_pd(p, t_scaled));
    return _mm256_cvtpd_ps(res);
}

__attribute__((target("avx2,fma")))
static inline __m256 mul_f64_scalar_avx2(__m256 v, __m256d scale_d) {
    __m128 lo = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), scale_d));
    __m128 hi = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)), scale_d));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

__attribute__((target("avx2,fma")))
static inline __m256 expf_neg_avx2(__m256 x) {
    __m128 lo = expf4_neg_f64_avx2(_mm256_castps256_ps128(x));
    __m128 hi = expf4_neg_f64_avx2(_mm256_extractf128_ps(x, 1));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

__attribute__((target("avx2,fma")))
static inline __m256 neg_logf_avx2(__m256 u) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    const __m256i mant_mask = _mm256_set1_epi32(0x007fffff);
    const __m256i half_bits = _mm256_set1_epi32(0x3f000000);
    const __m256 sqrt05 = _mm256_set1_ps(0.707106781186547524f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 is_zero = _mm256_cmp_ps(u, _mm256_setzero_ps(), _CMP_LE_OQ);
    __m256 safe_u = _mm256_blendv_ps(u, one, is_zero);
    __m256i bits = _mm256_castps_si256(safe_u);
    __m256i ei = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_and_si256(bits, exp_mask), 23), _mm256_set1_epi32(126));
    __m256 m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(bits, mant_mask), half_bits));

    __m256 lt_s = _mm256_cmp_ps(m, sqrt05, _CMP_LT_OQ);
    m = _mm256_blendv_ps(m, _mm256_add_ps(m, m), lt_s);
    ei = _mm256_add_epi32(ei, _mm256_castps_si256(lt_s));

    __m256 y = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    __m256 y2 = _mm256_mul_ps(y, y);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.0f / 11.0f), y2, _mm256_set1_ps(1.0f / 9.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(1.0f / 7.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(1.0f / 5.0f));
    p = _mm256_fmadd_ps(p, y2, _mm256_set1_ps(1.0f / 3.0f));
    p = _mm256_fmadd_ps(p, y2, one);
    __m256 log_m = _mm256_mul_ps(_mm256_mul_ps(two, y), p);
    __m256 ef = _mm256_cvtepi32_ps(ei);
    __m256 log_u = _mm256_fmadd_ps(ef, ln2_hi, _mm256_fmadd_ps(ef, ln2_lo, log_m));
    __m256 neg_log = _mm256_sub_ps(_mm256_setzero_ps(), log_u);
    return _mm256_blendv_ps(neg_log, _mm256_set1_ps(std::numeric_limits<float>::infinity()), is_zero);
}

__attribute__((target("avx2,fma")))
static inline float hmax_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

__attribute__((target("avx2,fma")))
static inline float hsum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// =========================================================================
// AVX-512 Kernels (Round 3)
// =========================================================================

__attribute__((target("avx512f,avx512dq,avx512vl")))
static inline unsigned reduce_argmin_avx512(__m512 bd, __m512i bg) {
    alignas(64) float bd_arr[16];
    alignas(64) int bg_arr[16];
    _mm512_store_ps(bd_arr, bd);
    _mm512_store_si512(bg_arr, bg);
    float best_d = std::numeric_limits<float>::infinity();
    unsigned best_g = 0;
    for (unsigned l = 0; l < 16; ++l) {
        const float dl = bd_arr[l];
        const unsigned gl = static_cast<unsigned>(bg_arr[l]);
        if (dl < best_d || (dl == best_d && gl < best_g)) { best_d = dl; best_g = gl; }
    }
    return best_g;
}

// Exact non-FMA (x - m)^2 matching upstream arma::kmeans bit-for-bit!
__attribute__((target("avx512f,avx512dq,avx512vl")))
static void kmeans_assign_chunk_avx512(
    const float* __restrict__ X, unsigned d,
    const float* __restrict__ means_t_pad,
    unsigned K, unsigned K_pad, unsigned j0, unsigned j1,
    unsigned* __restrict__ assignment
) {
    const __m512 inf_v = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    const __m512i lane_idx = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const unsigned tail = K & 15u;
    const __mmask16 tail_mask = tail ? static_cast<__mmask16>((1u << tail) - 1u) : 0xFFFFu;

    unsigned j = j0;
    for (; j + 4 <= j1; j += 4) {
        const float* x0 = X + size_t(j + 0) * d;
        const float* x1 = X + size_t(j + 1) * d;
        const float* x2 = X + size_t(j + 2) * d;
        const float* x3 = X + size_t(j + 3) * d;
        __m512 bd0 = inf_v, bd1 = inf_v, bd2 = inf_v, bd3 = inf_v;
        __m512i bg0 = _mm512_setzero_si512(), bg1 = _mm512_setzero_si512();
        __m512i bg2 = _mm512_setzero_si512(), bg3 = _mm512_setzero_si512();

        for (unsigned g0 = 0; g0 < K; g0 += 16) {
            const __mmask16 km = (g0 + 16 <= K) ? 0xFFFFu : tail_mask;
            __m512 a1_0 = _mm512_setzero_ps(), a2_0 = _mm512_setzero_ps();
            __m512 a1_1 = _mm512_setzero_ps(), a2_1 = _mm512_setzero_ps();
            __m512 a1_2 = _mm512_setzero_ps(), a2_2 = _mm512_setzero_ps();
            __m512 a1_3 = _mm512_setzero_ps(), a2_3 = _mm512_setzero_ps();

            unsigned a = 0;
            for (; a + 1 < d; a += 2) {
                __m512 ma = _mm512_load_ps(means_t_pad + size_t(a) * K_pad + g0);
                __m512 mb = _mm512_load_ps(means_t_pad + size_t(a + 1) * K_pad + g0);
                __m512 t0a = _mm512_sub_ps(_mm512_set1_ps(x0[a]), ma);
                __m512 t0b = _mm512_sub_ps(_mm512_set1_ps(x0[a + 1]), mb);
                a1_0 = _mm512_add_ps(a1_0, _mm512_mul_ps(t0a, t0a));
                a2_0 = _mm512_add_ps(a2_0, _mm512_mul_ps(t0b, t0b));

                __m512 t1a = _mm512_sub_ps(_mm512_set1_ps(x1[a]), ma);
                __m512 t1b = _mm512_sub_ps(_mm512_set1_ps(x1[a + 1]), mb);
                a1_1 = _mm512_add_ps(a1_1, _mm512_mul_ps(t1a, t1a));
                a2_1 = _mm512_add_ps(a2_1, _mm512_mul_ps(t1b, t1b));

                __m512 t2a = _mm512_sub_ps(_mm512_set1_ps(x2[a]), ma);
                __m512 t2b = _mm512_sub_ps(_mm512_set1_ps(x2[a + 1]), mb);
                a1_2 = _mm512_add_ps(a1_2, _mm512_mul_ps(t2a, t2a));
                a2_2 = _mm512_add_ps(a2_2, _mm512_mul_ps(t2b, t2b));

                __m512 t3a = _mm512_sub_ps(_mm512_set1_ps(x3[a]), ma);
                __m512 t3b = _mm512_sub_ps(_mm512_set1_ps(x3[a + 1]), mb);
                a1_3 = _mm512_add_ps(a1_3, _mm512_mul_ps(t3a, t3a));
                a2_3 = _mm512_add_ps(a2_3, _mm512_mul_ps(t3b, t3b));
            }
            if (a < d) {
                __m512 ma = _mm512_load_ps(means_t_pad + size_t(a) * K_pad + g0);
                __m512 t0 = _mm512_sub_ps(_mm512_set1_ps(x0[a]), ma); a1_0 = _mm512_add_ps(a1_0, _mm512_mul_ps(t0, t0));
                __m512 t1 = _mm512_sub_ps(_mm512_set1_ps(x1[a]), ma); a1_1 = _mm512_add_ps(a1_1, _mm512_mul_ps(t1, t1));
                __m512 t2 = _mm512_sub_ps(_mm512_set1_ps(x2[a]), ma); a1_2 = _mm512_add_ps(a1_2, _mm512_mul_ps(t2, t2));
                __m512 t3 = _mm512_sub_ps(_mm512_set1_ps(x3[a]), ma); a1_3 = _mm512_add_ps(a1_3, _mm512_mul_ps(t3, t3));
            }
            __m512i vg = _mm512_add_epi32(_mm512_set1_epi32(int(g0)), lane_idx);
            __m512 d0 = _mm512_add_ps(a1_0, a2_0);
            __mmask16 m0 = _mm512_mask_cmp_ps_mask(km, d0, bd0, _CMP_LT_OQ);
            bd0 = _mm512_mask_mov_ps(bd0, m0, d0); bg0 = _mm512_mask_mov_epi32(bg0, m0, vg);

            __m512 d1 = _mm512_add_ps(a1_1, a2_1);
            __mmask16 m1 = _mm512_mask_cmp_ps_mask(km, d1, bd1, _CMP_LT_OQ);
            bd1 = _mm512_mask_mov_ps(bd1, m1, d1); bg1 = _mm512_mask_mov_epi32(bg1, m1, vg);

            __m512 d2 = _mm512_add_ps(a1_2, a2_2);
            __mmask16 m2 = _mm512_mask_cmp_ps_mask(km, d2, bd2, _CMP_LT_OQ);
            bd2 = _mm512_mask_mov_ps(bd2, m2, d2); bg2 = _mm512_mask_mov_epi32(bg2, m2, vg);

            __m512 d3 = _mm512_add_ps(a1_3, a2_3);
            __mmask16 m3 = _mm512_mask_cmp_ps_mask(km, d3, bd3, _CMP_LT_OQ);
            bd3 = _mm512_mask_mov_ps(bd3, m3, d3); bg3 = _mm512_mask_mov_epi32(bg3, m3, vg);
        }
        assignment[j + 0] = reduce_argmin_avx512(bd0, bg0);
        assignment[j + 1] = reduce_argmin_avx512(bd1, bg1);
        assignment[j + 2] = reduce_argmin_avx512(bd2, bg2);
        assignment[j + 3] = reduce_argmin_avx512(bd3, bg3);
    }
    for (; j < j1; ++j) {
        const float* x0 = X + size_t(j) * d;
        __m512 bd0 = inf_v;
        __m512i bg0 = _mm512_setzero_si512();
        for (unsigned g0 = 0; g0 < K; g0 += 16) {
            const __mmask16 km = (g0 + 16 <= K) ? 0xFFFFu : tail_mask;
            __m512 a1_0 = _mm512_setzero_ps(), a2_0 = _mm512_setzero_ps();
            unsigned a = 0;
            for (; a + 1 < d; a += 2) {
                __m512 t0a = _mm512_sub_ps(_mm512_set1_ps(x0[a]), _mm512_load_ps(means_t_pad + size_t(a) * K_pad + g0));
                __m512 t0b = _mm512_sub_ps(_mm512_set1_ps(x0[a + 1]), _mm512_load_ps(means_t_pad + size_t(a + 1) * K_pad + g0));
                a1_0 = _mm512_add_ps(a1_0, _mm512_mul_ps(t0a, t0a));
                a2_0 = _mm512_add_ps(a2_0, _mm512_mul_ps(t0b, t0b));
            }
            if (a < d) {
                __m512 t0 = _mm512_sub_ps(_mm512_set1_ps(x0[a]), _mm512_load_ps(means_t_pad + size_t(a) * K_pad + g0));
                a1_0 = _mm512_add_ps(a1_0, _mm512_mul_ps(t0, t0));
            }
            __m512i vg = _mm512_add_epi32(_mm512_set1_epi32(int(g0)), lane_idx);
            __m512 d0 = _mm512_add_ps(a1_0, a2_0);
            __mmask16 m0 = _mm512_mask_cmp_ps_mask(km, d0, bd0, _CMP_LT_OQ);
            bd0 = _mm512_mask_mov_ps(bd0, m0, d0); bg0 = _mm512_mask_mov_epi32(bg0, m0, vg);
        }
        assignment[j] = reduce_argmin_avx512(bd0, bg0);
    }
}

// Exact 8-way non-FMA dot product inside batched kmeans_init (matches upstream dot() bit-for-bit!)
__attribute__((target("avx512f,avx512dq,avx512vl")))
static void kmeans_init_batch_chunk_avx512(
    const float* __restrict__ X, unsigned d, unsigned N,
    const float* __restrict__ Y_batch_t, unsigned m,
    const float* __restrict__ u_batch,
    const uint8_t* __restrict__ is_chosen,
    unsigned j0, unsigned j1,
    float* __restrict__ out_best_prob,
    unsigned* __restrict__ out_best_idx
) {
    alignas(64) float u_trans[16];
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 eps = _mm512_set1_ps(1e-10f);
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
    __m512 best_p = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    __m512i best_i = _mm512_setzero_si512();
    for (unsigned c = m; c < 16; ++c) u_trans[c] = 1.0f;

    for (unsigned j = j0; j < j1; ++j) {
        if (is_chosen[j]) continue;
        const float* x0 = X + size_t(j) * d;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
        unsigned a = 0;
        for (; a + 8 <= d; a += 8) {
            acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(_mm512_set1_ps(x0[a + 0]), _mm512_load_ps(Y_batch_t + size_t(a + 0) * 16)));
            acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(_mm512_set1_ps(x0[a + 1]), _mm512_load_ps(Y_batch_t + size_t(a + 1) * 16)));
            acc2 = _mm512_add_ps(acc2, _mm512_mul_ps(_mm512_set1_ps(x0[a + 2]), _mm512_load_ps(Y_batch_t + size_t(a + 2) * 16)));
            acc3 = _mm512_add_ps(acc3, _mm512_mul_ps(_mm512_set1_ps(x0[a + 3]), _mm512_load_ps(Y_batch_t + size_t(a + 3) * 16)));
            acc4 = _mm512_add_ps(acc4, _mm512_mul_ps(_mm512_set1_ps(x0[a + 4]), _mm512_load_ps(Y_batch_t + size_t(a + 4) * 16)));
            acc5 = _mm512_add_ps(acc5, _mm512_mul_ps(_mm512_set1_ps(x0[a + 5]), _mm512_load_ps(Y_batch_t + size_t(a + 5) * 16)));
            acc6 = _mm512_add_ps(acc6, _mm512_mul_ps(_mm512_set1_ps(x0[a + 6]), _mm512_load_ps(Y_batch_t + size_t(a + 6) * 16)));
            acc7 = _mm512_add_ps(acc7, _mm512_mul_ps(_mm512_set1_ps(x0[a + 7]), _mm512_load_ps(Y_batch_t + size_t(a + 7) * 16)));
        }
        __m512* accs[8] = {&acc0, &acc1, &acc2, &acc3, &acc4, &acc5, &acc6, &acc7};
        for (unsigned l = 0; a < d; ++a, ++l) {
            *accs[l] = _mm512_add_ps(*accs[l], _mm512_mul_ps(_mm512_set1_ps(x0[a]), _mm512_load_ps(Y_batch_t + size_t(a) * 16)));
        }
        __m512 dotv = _mm512_add_ps(
            _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)),
            _mm512_add_ps(_mm512_add_ps(acc4, acc5), _mm512_add_ps(acc6, acc7))
        );
        for (unsigned c = 0; c < m; ++c) u_trans[c] = u_batch[size_t(c) * N + j];
        __m512 nlog = neg_logf_avx512(_mm512_load_ps(u_trans));
        __m512 dist = _mm512_and_ps(_mm512_mul_ps(_mm512_sub_ps(one, dotv), two), abs_mask);
        __m512 prob = _mm512_div_ps(nlog, _mm512_add_ps(dist, eps));
        __mmask16 lt = _mm512_cmp_ps_mask(prob, best_p, _CMP_LT_OQ);
        best_p = _mm512_mask_mov_ps(best_p, lt, prob);
        best_i = _mm512_mask_mov_epi32(best_i, lt, _mm512_set1_epi32(int(j)));
    }
    alignas(64) float bp_arr[16];
    alignas(64) int bi_arr[16];
    _mm512_store_ps(bp_arr, best_p);
    _mm512_store_si512(bi_arr, best_i);
    for (unsigned c = 0; c < m; ++c) {
        out_best_prob[c] = bp_arr[c];
        out_best_idx[c] = static_cast<unsigned>(bi_arr[c]);
    }
}

__attribute__((target("avx512f,avx512dq,avx512vl")))
static unsigned char assign_no_div_chunk_avx512(
    const float* __restrict__ Z_corr, unsigned d,
    const float* __restrict__ Y_t_pad, const float* __restrict__ sigma_pad,
    unsigned K, unsigned K_pad, unsigned j0, unsigned j1,
    float* __restrict__ dist_mat, float* __restrict__ R
) {
    unsigned char found = 0;
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 neg_zero = _mm512_set1_ps(-0.0f);
    const __m512 neg_inf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    const unsigned tail = K & 15u;
    const __mmask16 tail_mask = tail ? static_cast<__mmask16>((1u << tail) - 1u) : 0xFFFFu;

    std::vector<float> buf_storage(K_pad * 8 + 64);
    float* buf_base = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(buf_storage.data()) + 63) & ~uintptr_t(63));

    unsigned j = j0;
    for (; j + 8 <= j1; j += 8) {
        const float* x[8];
        for (unsigned c = 0; c < 8; ++c) x[c] = Z_corr + size_t(j + c) * d;
        __m512 maxv[8];
        for (unsigned c = 0; c < 8; ++c) maxv[c] = neg_inf;

        for (unsigned k0 = 0; k0 < K; k0 += 16) {
            const __mmask16 km = (k0 + 16 <= K) ? 0xFFFFu : tail_mask;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
            for (unsigned a = 0; a < d; ++a) {
                __m512 yv = _mm512_load_ps(Y_t_pad + size_t(a) * K_pad + k0);
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(_mm512_set1_ps(x[0][a]), yv));
                a1 = _mm512_add_ps(a1, _mm512_mul_ps(_mm512_set1_ps(x[1][a]), yv));
                a2 = _mm512_add_ps(a2, _mm512_mul_ps(_mm512_set1_ps(x[2][a]), yv));
                a3 = _mm512_add_ps(a3, _mm512_mul_ps(_mm512_set1_ps(x[3][a]), yv));
                a4 = _mm512_add_ps(a4, _mm512_mul_ps(_mm512_set1_ps(x[4][a]), yv));
                a5 = _mm512_add_ps(a5, _mm512_mul_ps(_mm512_set1_ps(x[5][a]), yv));
                a6 = _mm512_add_ps(a6, _mm512_mul_ps(_mm512_set1_ps(x[6][a]), yv));
                a7 = _mm512_add_ps(a7, _mm512_mul_ps(_mm512_set1_ps(x[7][a]), yv));
            }
            __m512 accs[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
            __m512 sig = _mm512_mask_mov_ps(one, km, _mm512_load_ps(sigma_pad + k0));
            for (unsigned c = 0; c < 8; ++c) {
                __m512 dist = _mm512_mul_ps(two, _mm512_sub_ps(one, accs[c]));
                _mm512_mask_storeu_ps(dist_mat + size_t(j + c) * K + k0, km, dist);
                __m512 neg_d = _mm512_xor_ps(dist, neg_zero);
                __m512 logit = _mm512_mask_mov_ps(neg_inf, km, _mm512_div_ps(neg_d, sig));
                _mm512_store_ps(buf_base + size_t(c) * K_pad + k0, logit);
                maxv[c] = _mm512_max_ps(maxv[c], logit);
            }
        }
        for (unsigned c = 0; c < 8; ++c) {
            float* buf = buf_base + size_t(c) * K_pad;
            __m512 v_max = _mm512_set1_ps(_mm512_reduce_max_ps(maxv[c]));
            for (unsigned k0 = 0; k0 < K; k0 += 16) {
                const __mmask16 km = (k0 + 16 <= K) ? 0xFFFFu : tail_mask;
                __m512 e = _mm512_maskz_mov_ps(km, expf_neg_avx512(_mm512_sub_ps(_mm512_load_ps(buf + k0), v_max)));
                _mm512_store_ps(buf + k0, e);
            }
            float total = accumulate_f(buf, K);
            if (!(std::isfinite(total) && total > 0.0f)) { found |= kBadNormalizer; continue; }
            __m512d inv_t_d = _mm512_set1_pd(1.0 / static_cast<double>(total));
            float* r_out = R + size_t(j + c) * K;
            for (unsigned k0 = 0; k0 < K; k0 += 16) {
                const __mmask16 km = (k0 + 16 <= K) ? 0xFFFFu : tail_mask;
                _mm512_mask_storeu_ps(r_out + k0, km, mul_f64_scalar_avx512(_mm512_load_ps(buf + k0), inv_t_d));
            }
        }
    }
    for (; j < j1; ++j) {
        const float* x0 = Z_corr + size_t(j) * d;
        float* buf = buf_base;
        __m512 maxv = neg_inf;
        for (unsigned k0 = 0; k0 < K; k0 += 16) {
            const __mmask16 km = (k0 + 16 <= K) ? 0xFFFFu : tail_mask;
            __m512 a0 = _mm512_setzero_ps();
            for (unsigned a = 0; a < d; ++a)
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(_mm512_set1_ps(x0[a]), _mm512_load_ps(Y_t_pad + size_t(a) * K_pad + k0)));
            __m512 dist = _mm512_mul_ps(two, _mm512_sub_ps(one, a0));
            _mm512_mask_storeu_ps(dist_mat + size_t(j) * K + k0, km, dist);
            __m512 sig = _mm512_mask_mov_ps(one, km, _mm512_load_ps(sigma_pad + k0));
            __m512 neg_d = _mm512_xor_ps(dist, neg_zero);
            __m512 logit = _mm512_mask_mov_ps(neg_inf, km, _mm512_div_ps(neg_d, sig));
            _mm512_store_ps(buf + k0, logit);
            maxv = _mm512_max_ps(maxv, logit);
        }
        __m512 v_max = _mm512_set1_ps(_mm512_reduce_max_ps(maxv));
        for (unsigned k0 = 0; k0 < K; k0 += 16) {
            const __mmask16 km = (k0 + 16 <= K) ? 0xFFFFu : tail_mask;
            __m512 e = _mm512_maskz_mov_ps(km, expf_neg_avx512(_mm512_sub_ps(_mm512_load_ps(buf + k0), v_max)));
            _mm512_store_ps(buf + k0, e);
        }
        float total = accumulate_f(buf, K);
        if (!(std::isfinite(total) && total > 0.0f)) { found |= kBadNormalizer; continue; }
        __m512d inv_t_d = _mm512_set1_pd(1.0 / static_cast<double>(total));
        float* r_out = R + size_t(j) * K;
        for (unsigned k0 = 0; k0 < K; k0 += 16) {
            const __mmask16 km = (k0 + 16 <= K) ? 0xFFFFu : tail_mask;
            _mm512_mask_storeu_ps(r_out + k0, km, mul_f64_scalar_avx512(_mm512_load_ps(buf + k0), inv_t_d));
        }
    }
    return found;
}

// Register-resident AVX-512 reassign_run for K <= 112 (7 ZMMs!), uniform sigma, 1 covariate!
// Holds lead_div[0..nv-1], sums[0..nv-1], and cell logits/exp b[0..nv-1] ENTIRELY IN ZMM REGISTERS!
// Uses exact IEEE (-dist) / sigma + lead_div and e / total to match upstream float32 rounding.
template <unsigned NV>
__attribute__((target("avx512f,avx512dq,avx512vl")))
static void reassign_run_avx512_reg(
    const unsigned* __restrict__ block_cells, unsigned begin, unsigned end,
    const float* __restrict__ dist_mat, float* __restrict__ R,
    float s0_val,
    const float* __restrict__ lead_div, unsigned K,
    float* __restrict__ run_sums_out, double* __restrict__ out_error,
    double* __restrict__ out_entropy, unsigned char* __restrict__ out_flags
) {
    const __m512 neg_inf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    const __m512 sh_floor = _mm512_set1_ps(-100.0f);
    const __m512d neg_inv_sig_d = _mm512_set1_pd(-1.0 / static_cast<double>(s0_val));
    const unsigned tail = K & 15u;
    const __mmask16 tail_mask = tail ? static_cast<__mmask16>((1u << tail) - 1u) : 0xFFFFu;

    __m512 ld[NV], sm[NV];
    for (unsigned v = 0; v < NV; ++v) {
        ld[v] = _mm512_load_ps(lead_div + v * 16);
        sm[v] = _mm512_setzero_ps();
    }

    double error = 0.0, entropy = 0.0;
    unsigned char found = 0;

    for (unsigned i = begin; i < end; ++i) {
        if (i + 4 < end) {
            const unsigned jp = block_cells[i + 4];
            prefetch_vec_f32(dist_mat + size_t(jp) * K, K);
            prefetch_vec_f32(R + size_t(jp) * K, K);
        }
        const unsigned j = block_cells[i];
        const float* dist = dist_mat + size_t(j) * K;
        float* r_out = R + size_t(j) * K;

        __m512 d_reg[NV], b[NV];
        __m512 v_max = neg_inf;
        for (unsigned v = 0; v < NV; ++v) {
            const __mmask16 km = (v + 1 < NV) ? 0xFFFFu : tail_mask;
            d_reg[v] = _mm512_maskz_loadu_ps(km, dist + v * 16);
            __m512 scaled = mul_f64_scalar_avx512(d_reg[v], neg_inv_sig_d);
            b[v] = _mm512_mask_mov_ps(neg_inf, km, _mm512_add_ps(scaled, ld[v]));
            v_max = _mm512_max_ps(v_max, b[v]);
        }
        const __m512 vmax_b = _mm512_set1_ps(_mm512_reduce_max_ps(v_max));

        alignas(64) float eb[NV * 16];
        __m512 v_es = _mm512_setzero_ps();
        __m512 v_ed = _mm512_setzero_ps();
        for (unsigned v = 0; v < NV; ++v) {
            const __mmask16 km = (v + 1 < NV) ? 0xFFFFu : tail_mask;
            __m512 shifted = _mm512_maskz_mov_ps(km, _mm512_sub_ps(b[v], vmax_b));
            __m512 e = _mm512_maskz_mov_ps(km, expf_neg_avx512(shifted));
            b[v] = e;
            _mm512_store_ps(eb + v * 16, e);
            v_es = _mm512_fmadd_ps(e, _mm512_max_ps(sh_floor, shifted), v_es);
            v_ed = _mm512_fmadd_ps(e, d_reg[v], v_ed);
        }
        const float total = accumulate_f(eb, K);
        if (!(std::isfinite(total) && total > 0.0f)) { found |= kBadNormalizer; continue; }
        const __m512d inv_t_d = _mm512_set1_pd(1.0 / static_cast<double>(total));

        for (unsigned v = 0; v < NV; ++v) {
            const __mmask16 km = (v + 1 < NV) ? 0xFFFFu : tail_mask;
            __m512 p = mul_f64_scalar_avx512(b[v], inv_t_d);
            _mm512_mask_storeu_ps(r_out + v * 16, km, p);
            sm[v] = _mm512_add_ps(sm[v], p);
        }
        error += static_cast<double>(_mm512_reduce_add_ps(v_ed)) / double(total);
        entropy += static_cast<double>(s0_val) * (static_cast<double>(_mm512_reduce_add_ps(v_es)) / double(total) - double(fast_logf_pos(total)));
    }
    for (unsigned v = 0; v < NV; ++v) {
        const __mmask16 km = (v + 1 < NV) ? 0xFFFFu : tail_mask;
        _mm512_mask_storeu_ps(run_sums_out + v * 16, km, sm[v]);
    }
    *out_error = error;
    *out_entropy = entropy;
    *out_flags = found;
}

__attribute__((target("avx512f,avx512dq,avx512vl")))
static void reassign_run_avx512(
    const unsigned* __restrict__ block_cells, unsigned begin, unsigned end,
    const float* __restrict__ dist_mat, float* __restrict__ R,
    const float* __restrict__ sigma_pad,
    bool uniform_sigma,
    const float* __restrict__ log_div, unsigned K, unsigned K_pad,
    unsigned lead_group, unsigned n_cov, const unsigned* __restrict__ cell_batches,
    float* __restrict__ run_sums_out, double* __restrict__ out_error,
    double* __restrict__ out_entropy, unsigned char* __restrict__ out_flags,
    float* __restrict__ scratch_buf
) {
    const float* lead_div = log_div + size_t(lead_group) * K_pad;
    if (uniform_sigma && n_cov == 1) {
        const unsigned nv = K_pad / 16;
        if (nv == 7) { reassign_run_avx512_reg<7>(block_cells, begin, end, dist_mat, R, sigma_pad[0], lead_div, K, run_sums_out, out_error, out_entropy, out_flags); return; }
        if (nv == 6) { reassign_run_avx512_reg<6>(block_cells, begin, end, dist_mat, R, sigma_pad[0], lead_div, K, run_sums_out, out_error, out_entropy, out_flags); return; }
        if (nv == 4) { reassign_run_avx512_reg<4>(block_cells, begin, end, dist_mat, R, sigma_pad[0], lead_div, K, run_sums_out, out_error, out_entropy, out_flags); return; }
        if (nv == 2) { reassign_run_avx512_reg<2>(block_cells, begin, end, dist_mat, R, sigma_pad[0], lead_div, K, run_sums_out, out_error, out_entropy, out_flags); return; }
        if (nv == 1) { reassign_run_avx512_reg<1>(block_cells, begin, end, dist_mat, R, sigma_pad[0], lead_div, K, run_sums_out, out_error, out_entropy, out_flags); return; }
        if (nv == 3) { reassign_run_avx512_reg<3>(block_cells, begin, end, dist_mat, R, sigma_pad[0], lead_div, K, run_sums_out, out_error, out_entropy, out_flags); return; }
        if (nv == 5) { reassign_run_avx512_reg<5>(block_cells, begin, end, dist_mat, R, sigma_pad[0], lead_div, K, run_sums_out, out_error, out_entropy, out_flags); return; }
    }

    float* sums = scratch_buf;
    float* buf = scratch_buf + K_pad;
    std::memset(sums, 0, K_pad * sizeof(float));
    const __m512 neg_inf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    const __m512 sh_floor = _mm512_set1_ps(-100.0f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 neg_zero = _mm512_set1_ps(-0.0f);
    const unsigned tail = K & 15u;
    const __mmask16 tail_mask = tail ? static_cast<__mmask16>((1u << tail) - 1u) : 0xFFFFu;
    double error = 0.0, entropy = 0.0;
    unsigned char found = 0;

    for (unsigned i = begin; i < end; ++i) {
        if (i + 4 < end) {
            const unsigned jp = block_cells[i + 4];
            prefetch_vec_f32(dist_mat + size_t(jp) * K, K);
            prefetch_vec_f32(R + size_t(jp) * K, K);
        }
        const unsigned j = block_cells[i];
        const float* dist = dist_mat + size_t(j) * K;
        float* r_out = R + size_t(j) * K;

        __m512 v_max = neg_inf;
        for (unsigned k0 = 0; k0 < K; k0 += 16) {
            const __mmask16 km = (k0 + 16 <= K) ? 0xFFFFu : tail_mask;
            __m512 dv = _mm512_maskz_loadu_ps(km, dist + k0);
            __m512 sig = _mm512_mask_mov_ps(one, km, _mm512_load_ps(sigma_pad + k0));
            __m512 scaled = _mm512_div_ps(_mm512_xor_ps(dv, neg_zero), sig);
            __m512 logit = _mm512_add_ps(scaled, _mm512_load_ps(lead_div + k0));
            for (unsigned c = 1; c < n_cov; ++c) {
                const float* div = log_div + size_t(cell_batches[size_t(j) * n_cov + c]) * K_pad;
                logit = _mm512_add_ps(logit, _mm512_load_ps(div + k0));
            }
            logit = _mm512_mask_mov_ps(neg_inf, km, logit);
            _mm512_store_ps(buf + k0, logit);
            v_max = _mm512_max_ps(v_max, logit);
        }
        const __m512 vmax_b = _mm512_set1_ps(_mm512_reduce_max_ps(v_max));

        __m512 v_w = _mm512_setzero_ps(), v_ws = _mm512_setzero_ps(), v_ed = _mm512_setzero_ps();
        for (unsigned k0 = 0; k0 < K; k0 += 16) {
            const __mmask16 km = (k0 + 16 <= K) ? 0xFFFFu : tail_mask;
            __m512 shifted = _mm512_maskz_mov_ps(km, _mm512_sub_ps(_mm512_load_ps(buf + k0), vmax_b));
            __m512 e = _mm512_maskz_mov_ps(km, expf_neg_avx512(shifted));
            _mm512_store_ps(buf + k0, e);
            __m512 w = _mm512_mul_ps(_mm512_load_ps(sigma_pad + k0), e);
            v_w = _mm512_add_ps(v_w, w);
            v_ws = _mm512_fmadd_ps(w, _mm512_max_ps(sh_floor, shifted), v_ws);
            v_ed = _mm512_fmadd_ps(e, _mm512_maskz_loadu_ps(km, dist + k0), v_ed);
        }
        const float total = accumulate_f(buf, K);
        if (!(std::isfinite(total) && total > 0.0f)) { found |= kBadNormalizer; continue; }
        const __m512d inv_t_d = _mm512_set1_pd(1.0 / static_cast<double>(total));
        for (unsigned k0 = 0; k0 < K; k0 += 16) {
            const __mmask16 km = (k0 + 16 <= K) ? 0xFFFFu : tail_mask;
            __m512 p = mul_f64_scalar_avx512(_mm512_load_ps(buf + k0), inv_t_d);
            _mm512_mask_storeu_ps(r_out + k0, km, p);
            _mm512_store_ps(sums + k0, _mm512_add_ps(_mm512_load_ps(sums + k0), p));
        }
        error += static_cast<double>(_mm512_reduce_add_ps(v_ed)) / double(total);
        const double weighted = static_cast<double>(_mm512_reduce_add_ps(v_w));
        const double weighted_shifted = static_cast<double>(_mm512_reduce_add_ps(v_ws));
        entropy += (weighted_shifted - double(fast_logf_pos(total)) * weighted) / double(total);
    }
    std::memcpy(run_sums_out, sums, K * sizeof(float));
    *out_error = error; *out_entropy = entropy; *out_flags = found;
}

// Register-resident AVX-512 sum_runs (holds acc[0..6] in ZMM registers when n_rows <= 112!)
__attribute__((target("avx512f,avx512dq,avx512vl")))
static void sum_run_f32_avx512(
    const float* __restrict__ X, unsigned n_rows,
    const unsigned* __restrict__ cells, unsigned begin, unsigned end,
    float* __restrict__ out
) {
    const unsigned tail = n_rows & 15u;
    const __mmask16 tail_mask = tail ? static_cast<__mmask16>((1u << tail) - 1u) : 0xFFFFu;
    const unsigned n_pad = pad16(n_rows);
    if (n_pad <= 112) {
        const unsigned nv = n_pad / 16;
        __m512 acc[7];
        for (unsigned v = 0; v < nv; ++v) acc[v] = _mm512_setzero_ps();
        for (unsigned i = begin; i < end; ++i) {
            if (i + 6 < end) prefetch_vec_f32(X + size_t(cells[i + 6]) * n_rows, n_rows);
            const float* x = X + size_t(cells[i]) * n_rows;
            for (unsigned v = 0; v < nv; ++v) {
                const __mmask16 km = (v + 1 < nv) ? 0xFFFFu : tail_mask;
                acc[v] = _mm512_add_ps(acc[v], _mm512_maskz_loadu_ps(km, x + v * 16));
            }
        }
        for (unsigned v = 0; v < nv; ++v) {
            const __mmask16 km = (v + 1 < nv) ? 0xFFFFu : tail_mask;
            _mm512_mask_storeu_ps(out + v * 16, km, acc[v]);
        }
        return;
    }
    std::vector<float> acc_heap(n_pad + 16);
    float* acc = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(acc_heap.data()) + 63) & ~uintptr_t(63));
    std::memset(acc, 0, n_pad * sizeof(float));
    for (unsigned i = begin; i < end; ++i) {
        if (i + 4 < end) prefetch_vec_f32(X + size_t(cells[i + 4]) * n_rows, n_rows);
        const float* x = X + size_t(cells[i]) * n_rows;
        for (unsigned k0 = 0; k0 < n_rows; k0 += 16) {
            const __mmask16 km = (k0 + 16 <= n_rows) ? 0xFFFFu : tail_mask;
            _mm512_store_ps(acc + k0, _mm512_add_ps(_mm512_load_ps(acc + k0), _mm512_maskz_loadu_ps(km, x + k0)));
        }
    }
    std::memcpy(out, acc, n_rows * sizeof(float));
}

__attribute__((target("avx512f,avx512dq,avx512vl")))
static void compute_obj_chunk_avx512(
    const float* __restrict__ R, const float* __restrict__ dist_mat,
    const float* __restrict__ sigma_pad, unsigned K, unsigned j0, unsigned j1,
    double* out_err, double* out_ent
) {
    const unsigned tail = K & 15u;
    const __mmask16 tail_mask = tail ? static_cast<__mmask16>((1u << tail) - 1u) : 0xFFFFu;
    const __m512 zero = _mm512_setzero_ps();
    double err = 0.0, ent = 0.0;
    for (unsigned j = j0; j < j1; ++j) {
        const float* r = R + size_t(j) * K;
        const float* dm = dist_mat + size_t(j) * K;
        __m512 ve = zero, vh = zero;
        for (unsigned k0 = 0; k0 < K; k0 += 16) {
            const __mmask16 km = (k0 + 16 <= K) ? 0xFFFFu : tail_mask;
            __m512 rv = _mm512_maskz_loadu_ps(km, r + k0);
            __m512 dv = _mm512_maskz_loadu_ps(km, dm + k0);
            ve = _mm512_fmadd_ps(rv, dv, ve);
            __mmask16 pos = _mm512_mask_cmp_ps_mask(km, rv, zero, _CMP_GT_OQ);
            __m512 nlog = neg_logf_avx512(rv);
            __m512 term = _mm512_maskz_mul_ps(pos, _mm512_mul_ps(_mm512_load_ps(sigma_pad + k0), rv), nlog);
            vh = _mm512_sub_ps(vh, term);
        }
        err += static_cast<double>(_mm512_reduce_add_ps(ve));
        ent += static_cast<double>(_mm512_reduce_add_ps(vh));
    }
    *out_err = err; *out_ent = ent;
}

// 8-cell FP64 AVX-512 outer product (halves acc loads/stores vs 4-cell!)
__attribute__((target("avx512f,avx512dq,avx512vl")))
static inline void add_outer_products8_avx512(
    double* __restrict__ sums, unsigned K_pad, unsigned d,
    const double* __restrict__ r, const float* const* z
) {
    const double* r0 = r + 0 * size_t(K_pad);
    const double* r1 = r + 1 * size_t(K_pad);
    const double* r2 = r + 2 * size_t(K_pad);
    const double* r3 = r + 3 * size_t(K_pad);
    const double* r4 = r + 4 * size_t(K_pad);
    const double* r5 = r + 5 * size_t(K_pad);
    const double* r6 = r + 6 * size_t(K_pad);
    const double* r7 = r + 7 * size_t(K_pad);
    for (unsigned i = 0; i < d; ++i) {
        __m512d z0 = _mm512_set1_pd(double(z[0][i])), z1 = _mm512_set1_pd(double(z[1][i]));
        __m512d z2 = _mm512_set1_pd(double(z[2][i])), z3 = _mm512_set1_pd(double(z[3][i]));
        __m512d z4 = _mm512_set1_pd(double(z[4][i])), z5 = _mm512_set1_pd(double(z[5][i]));
        __m512d z6 = _mm512_set1_pd(double(z[6][i])), z7 = _mm512_set1_pd(double(z[7][i]));
        double* __restrict__ row = sums + size_t(i) * K_pad;
        for (unsigned k = 0; k < K_pad; k += 8) {
            __m512d a0 = _mm512_load_pd(row + k);
            __m512d a1 = _mm512_mul_pd(z4, _mm512_load_pd(r4 + k));
            a0 = _mm512_fmadd_pd(z0, _mm512_load_pd(r0 + k), a0);
            a1 = _mm512_fmadd_pd(z5, _mm512_load_pd(r5 + k), a1);
            a0 = _mm512_fmadd_pd(z1, _mm512_load_pd(r1 + k), a0);
            a1 = _mm512_fmadd_pd(z6, _mm512_load_pd(r6 + k), a1);
            a0 = _mm512_fmadd_pd(z2, _mm512_load_pd(r2 + k), a0);
            a1 = _mm512_fmadd_pd(z7, _mm512_load_pd(r7 + k), a1);
            a0 = _mm512_fmadd_pd(z3, _mm512_load_pd(r3 + k), a0);
            _mm512_store_pd(row + k, _mm512_add_pd(a0, a1));
        }
    }
}

__attribute__((target("avx512f,avx512dq,avx512vl")))
static inline void add_outer_products_avx512(
    double* __restrict__ sums, unsigned K_pad, unsigned d,
    const double* __restrict__ r, const float* const* z
) {
    const double* r0 = r;
    const double* r1 = r + K_pad;
    const double* r2 = r + 2 * size_t(K_pad);
    const double* r3 = r + 3 * size_t(K_pad);
    for (unsigned i = 0; i < d; ++i) {
        __m512d z0 = _mm512_set1_pd(double(z[0][i])), z1 = _mm512_set1_pd(double(z[1][i]));
        __m512d z2 = _mm512_set1_pd(double(z[2][i])), z3 = _mm512_set1_pd(double(z[3][i]));
        double* __restrict__ row = sums + size_t(i) * K_pad;
        for (unsigned k = 0; k < K_pad; k += 8) {
            __m512d acc = _mm512_load_pd(row + k);
            acc = _mm512_fmadd_pd(z0, _mm512_load_pd(r0 + k), acc);
            acc = _mm512_fmadd_pd(z1, _mm512_load_pd(r1 + k), acc);
            acc = _mm512_fmadd_pd(z2, _mm512_load_pd(r2 + k), acc);
            acc = _mm512_fmadd_pd(z3, _mm512_load_pd(r3 + k), acc);
            _mm512_store_pd(row + k, acc);
        }
    }
}

// Zero-spill 4-cell AVX-512 apply_corrections with prefetching
__attribute__((target("avx512f,avx512dq,avx512vl")))
static void apply_corr_run_avx512(
    const unsigned* __restrict__ cells, unsigned begin, unsigned end,
    const float* __restrict__ combined, unsigned K, unsigned d, unsigned d_pad,
    const float* __restrict__ R, const float* __restrict__ Z_orig, float* __restrict__ Z_corr
) {
    unsigned i = begin;
    if (d_pad <= 64) {
        const unsigned n_vecs = d_pad / 16;
        const unsigned tail = d & 15u;
        const __mmask16 tail_mask = tail ? static_cast<__mmask16>((1u << tail) - 1u) : 0xFFFFu;
        for (; i + 4 <= end; i += 4) {
            if (i + 8 < end) {
                for (unsigned p = 4; p < 8; ++p) {
                    const unsigned jp = cells[i + p];
                    prefetch_vec_f32(R + size_t(jp) * K, K);
                    prefetch_vec_f32(Z_orig + size_t(jp) * d, d);
                }
            }
            const unsigned js[4] = {cells[i], cells[i+1], cells[i+2], cells[i+3]};
            const float* r0 = R + size_t(js[0]) * K;
            const float* r1 = R + size_t(js[1]) * K;
            const float* r2 = R + size_t(js[2]) * K;
            const float* r3 = R + size_t(js[3]) * K;
            __m512 s0[4], s1[4], s2[4], s3[4];
            for (unsigned v = 0; v < n_vecs; ++v) {
                s0[v] = _mm512_setzero_ps(); s1[v] = _mm512_setzero_ps();
                s2[v] = _mm512_setzero_ps(); s3[v] = _mm512_setzero_ps();
            }
            for (unsigned k = 0; k < K; ++k) {
                const float* dir = combined + size_t(k) * d_pad;
                __m512 rk0 = _mm512_set1_ps(r0[k]), rk1 = _mm512_set1_ps(r1[k]);
                __m512 rk2 = _mm512_set1_ps(r2[k]), rk3 = _mm512_set1_ps(r3[k]);
                for (unsigned v = 0; v < n_vecs; ++v) {
                    __m512 dv = _mm512_load_ps(dir + v * 16);
                    s0[v] = _mm512_add_ps(s0[v], _mm512_mul_ps(dv, rk0));
                    s1[v] = _mm512_add_ps(s1[v], _mm512_mul_ps(dv, rk1));
                    s2[v] = _mm512_add_ps(s2[v], _mm512_mul_ps(dv, rk2));
                    s3[v] = _mm512_add_ps(s3[v], _mm512_mul_ps(dv, rk3));
                }
            }
            __m512* ss[4] = {s0, s1, s2, s3};
            for (unsigned c = 0; c < 4; ++c) {
                const float* zo = Z_orig + size_t(js[c]) * d;
                float* zc = Z_corr + size_t(js[c]) * d;
                for (unsigned v = 0; v < n_vecs; ++v) {
                    const __mmask16 km = (v + 1 < n_vecs) ? 0xFFFFu : tail_mask;
                    __m512 zv = _mm512_maskz_loadu_ps(km, zo + v * 16);
                    _mm512_mask_storeu_ps(zc + v * 16, km, _mm512_sub_ps(zv, ss[c][v]));
                }
            }
        }
    }
    std::vector<float> tmp_s(d_pad + 16);
    float* sum = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(tmp_s.data()) + 63) & ~uintptr_t(63));
    for (; i < end; ++i) {
        const unsigned j = cells[i];
        const float* r = R + size_t(j) * K;
        std::memset(sum, 0, d_pad * sizeof(float));
        for (unsigned k = 0; k < K; ++k) {
            __m512 rk = _mm512_set1_ps(r[k]);
            const float* dir = combined + size_t(k) * d_pad;
            for (unsigned a = 0; a < d_pad; a += 16)
                _mm512_store_ps(sum + a, _mm512_add_ps(_mm512_load_ps(sum + a), _mm512_mul_ps(_mm512_load_ps(dir + a), rk)));
        }
        const float* zo = Z_orig + size_t(j) * d;
        float* zc = Z_corr + size_t(j) * d;
        for (unsigned a = 0; a < d; ++a) zc[a] = zo[a] - sum[a];
    }
}

// =========================================================================
// AVX2+FMA Kernels
// =========================================================================

__attribute__((target("avx2,fma")))
static void kmeans_assign_chunk_avx2(
    const float* __restrict__ X, unsigned d,
    const float* __restrict__ means_t_pad,
    unsigned K, unsigned K_pad, unsigned j0, unsigned j1,
    unsigned* __restrict__ assignment
) {
    alignas(32) float scores[4][8];
    unsigned j = j0;
    for (; j + 4 <= j1; j += 4) {
        const float* x0 = X + size_t(j + 0) * d;
        const float* x1 = X + size_t(j + 1) * d;
        const float* x2 = X + size_t(j + 2) * d;
        const float* x3 = X + size_t(j + 3) * d;
        float best_d[4] = {
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()
        };
        unsigned best_g[4] = {0, 0, 0, 0};
        for (unsigned g0 = 0; g0 < K; g0 += 8) {
            const unsigned n_pass = std::min(8u, K - g0);
            __m256 a1_0 = _mm256_setzero_ps(), a2_0 = _mm256_setzero_ps();
            __m256 a1_1 = _mm256_setzero_ps(), a2_1 = _mm256_setzero_ps();
            __m256 a1_2 = _mm256_setzero_ps(), a2_2 = _mm256_setzero_ps();
            __m256 a1_3 = _mm256_setzero_ps(), a2_3 = _mm256_setzero_ps();
            unsigned a = 0;
            for (; a + 1 < d; a += 2) {
                __m256 ma = _mm256_load_ps(means_t_pad + size_t(a) * K_pad + g0);
                __m256 mb = _mm256_load_ps(means_t_pad + size_t(a + 1) * K_pad + g0);
                __m256 t0a = _mm256_sub_ps(_mm256_set1_ps(x0[a]), ma), t0b = _mm256_sub_ps(_mm256_set1_ps(x0[a+1]), mb);
                a1_0 = _mm256_add_ps(a1_0, _mm256_mul_ps(t0a, t0a)); a2_0 = _mm256_add_ps(a2_0, _mm256_mul_ps(t0b, t0b));
                __m256 t1a = _mm256_sub_ps(_mm256_set1_ps(x1[a]), ma), t1b = _mm256_sub_ps(_mm256_set1_ps(x1[a+1]), mb);
                a1_1 = _mm256_add_ps(a1_1, _mm256_mul_ps(t1a, t1a)); a2_1 = _mm256_add_ps(a2_1, _mm256_mul_ps(t1b, t1b));
                __m256 t2a = _mm256_sub_ps(_mm256_set1_ps(x2[a]), ma), t2b = _mm256_sub_ps(_mm256_set1_ps(x2[a+1]), mb);
                a1_2 = _mm256_add_ps(a1_2, _mm256_mul_ps(t2a, t2a)); a2_2 = _mm256_add_ps(a2_2, _mm256_mul_ps(t2b, t2b));
                __m256 t3a = _mm256_sub_ps(_mm256_set1_ps(x3[a]), ma), t3b = _mm256_sub_ps(_mm256_set1_ps(x3[a+1]), mb);
                a1_3 = _mm256_add_ps(a1_3, _mm256_mul_ps(t3a, t3a)); a2_3 = _mm256_add_ps(a2_3, _mm256_mul_ps(t3b, t3b));
            }
            if (a < d) {
                __m256 ma = _mm256_load_ps(means_t_pad + size_t(a) * K_pad + g0);
                __m256 t0 = _mm256_sub_ps(_mm256_set1_ps(x0[a]), ma); a1_0 = _mm256_add_ps(a1_0, _mm256_mul_ps(t0, t0));
                __m256 t1 = _mm256_sub_ps(_mm256_set1_ps(x1[a]), ma); a1_1 = _mm256_add_ps(a1_1, _mm256_mul_ps(t1, t1));
                __m256 t2 = _mm256_sub_ps(_mm256_set1_ps(x2[a]), ma); a1_2 = _mm256_add_ps(a1_2, _mm256_mul_ps(t2, t2));
                __m256 t3 = _mm256_sub_ps(_mm256_set1_ps(x3[a]), ma); a1_3 = _mm256_add_ps(a1_3, _mm256_mul_ps(t3, t3));
            }
            _mm256_store_ps(scores[0], _mm256_add_ps(a1_0, a2_0));
            _mm256_store_ps(scores[1], _mm256_add_ps(a1_1, a2_1));
            _mm256_store_ps(scores[2], _mm256_add_ps(a1_2, a2_2));
            _mm256_store_ps(scores[3], _mm256_add_ps(a1_3, a2_3));
            for (unsigned c = 0; c < 4; ++c)
                for (unsigned g = 0; g < n_pass; ++g)
                    if (scores[c][g] < best_d[c]) { best_d[c] = scores[c][g]; best_g[c] = g0 + g; }
        }
        for (unsigned c = 0; c < 4; ++c) assignment[j + c] = best_g[c];
    }
    for (; j < j1; ++j) {
        const float* x0 = X + size_t(j) * d;
        float best_d = std::numeric_limits<float>::infinity();
        unsigned best_g = 0;
        for (unsigned g0 = 0; g0 < K; g0 += 8) {
            const unsigned n_pass = std::min(8u, K - g0);
            __m256 a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
            unsigned a = 0;
            for (; a + 1 < d; a += 2) {
                __m256 ta = _mm256_sub_ps(_mm256_set1_ps(x0[a]), _mm256_load_ps(means_t_pad + size_t(a) * K_pad + g0));
                __m256 tb = _mm256_sub_ps(_mm256_set1_ps(x0[a+1]), _mm256_load_ps(means_t_pad + size_t(a+1) * K_pad + g0));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(ta, ta)); a2 = _mm256_add_ps(a2, _mm256_mul_ps(tb, tb));
            }
            if (a < d) {
                __m256 ta = _mm256_sub_ps(_mm256_set1_ps(x0[a]), _mm256_load_ps(means_t_pad + size_t(a) * K_pad + g0));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(ta, ta));
            }
            _mm256_store_ps(scores[0], _mm256_add_ps(a1, a2));
            for (unsigned g = 0; g < n_pass; ++g)
                if (scores[0][g] < best_d) { best_d = scores[0][g]; best_g = g0 + g; }
        }
        assignment[j] = best_g;
    }
}

__attribute__((target("avx2,fma")))
static void kmeans_init_batch_chunk_avx2(
    const float* __restrict__ X, unsigned d, unsigned N,
    const float* __restrict__ Y_batch_t, unsigned m,
    const float* __restrict__ u_batch,
    const uint8_t* __restrict__ is_chosen,
    unsigned j0, unsigned j1,
    float* __restrict__ out_best_prob,
    unsigned* __restrict__ out_best_idx
) {
    alignas(32) float u_trans[16], p_vec[16];
    const __m256 one = _mm256_set1_ps(1.0f), two = _mm256_set1_ps(2.0f), eps = _mm256_set1_ps(1e-10f);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (unsigned c = 0; c < m; ++c) { out_best_prob[c] = std::numeric_limits<float>::infinity(); out_best_idx[c] = 0; }
    for (unsigned c = m; c < 16; ++c) u_trans[c] = 1.0f;
    for (unsigned j = j0; j < j1; ++j) {
        if (is_chosen[j]) continue;
        const float* x0 = X + size_t(j) * d;
        __m256 lo[8], hi[8];
        for (unsigned l = 0; l < 8; ++l) { lo[l] = _mm256_setzero_ps(); hi[l] = _mm256_setzero_ps(); }
        unsigned a = 0;
        for (; a + 8 <= d; a += 8) {
            for (unsigned l = 0; l < 8; ++l) {
                __m256 xa = _mm256_set1_ps(x0[a + l]);
                lo[l] = _mm256_add_ps(lo[l], _mm256_mul_ps(xa, _mm256_load_ps(Y_batch_t + size_t(a + l) * 16 + 0)));
                if (m > 8) hi[l] = _mm256_add_ps(hi[l], _mm256_mul_ps(xa, _mm256_load_ps(Y_batch_t + size_t(a + l) * 16 + 8)));
            }
        }
        for (unsigned l = 0; a < d; ++a, ++l) {
            __m256 xa = _mm256_set1_ps(x0[a]);
            lo[l] = _mm256_add_ps(lo[l], _mm256_mul_ps(xa, _mm256_load_ps(Y_batch_t + size_t(a) * 16 + 0)));
            if (m > 8) hi[l] = _mm256_add_ps(hi[l], _mm256_mul_ps(xa, _mm256_load_ps(Y_batch_t + size_t(a) * 16 + 8)));
        }
        __m256 d_lo = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(lo[0], lo[1]), _mm256_add_ps(lo[2], lo[3])),
            _mm256_add_ps(_mm256_add_ps(lo[4], lo[5]), _mm256_add_ps(lo[6], lo[7]))
        );
        for (unsigned c = 0; c < m; ++c) u_trans[c] = u_batch[size_t(c) * N + j];
        __m256 nlog0 = neg_logf_avx2(_mm256_load_ps(u_trans + 0));
        __m256 dist0 = _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(one, d_lo), two), abs_mask);
        _mm256_store_ps(p_vec + 0, _mm256_div_ps(nlog0, _mm256_add_ps(dist0, eps)));
        if (m > 8) {
            __m256 d_hi = _mm256_add_ps(
                _mm256_add_ps(_mm256_add_ps(hi[0], hi[1]), _mm256_add_ps(hi[2], hi[3])),
                _mm256_add_ps(_mm256_add_ps(hi[4], hi[5]), _mm256_add_ps(hi[6], hi[7]))
            );
            __m256 nlog1 = neg_logf_avx2(_mm256_load_ps(u_trans + 8));
            __m256 dist1 = _mm256_and_ps(_mm256_mul_ps(_mm256_sub_ps(one, d_hi), two), abs_mask);
            _mm256_store_ps(p_vec + 8, _mm256_div_ps(nlog1, _mm256_add_ps(dist1, eps)));
        }
        for (unsigned c = 0; c < m; ++c)
            if (p_vec[c] < out_best_prob[c]) { out_best_prob[c] = p_vec[c]; out_best_idx[c] = j; }
    }
}

__attribute__((target("avx2,fma")))
static unsigned char assign_no_div_chunk_avx2(
    const float* __restrict__ Z_corr, unsigned d,
    const float* __restrict__ Y_t_pad, const float* __restrict__ sigma_pad,
    unsigned K, unsigned K_pad, unsigned j0, unsigned j1,
    float* __restrict__ dist_mat, float* __restrict__ R
) {
    unsigned char found = 0;
    const __m256 one = _mm256_set1_ps(1.0f), two = _mm256_set1_ps(2.0f), neg_zero = _mm256_set1_ps(-0.0f);
    std::vector<float> buf_s(K_pad + 16);
    float* buf = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(buf_s.data()) + 31) & ~uintptr_t(31));
    for (unsigned j = j0; j < j1; ++j) {
        const float* x0 = Z_corr + size_t(j) * d;
        float* dist = dist_mat + size_t(j) * K;
        float* r_out = R + size_t(j) * K;
        float max_l = -std::numeric_limits<float>::infinity();
        for (unsigned k0 = 0; k0 < K; k0 += 8) {
            __m256 a0 = _mm256_setzero_ps();
            for (unsigned a = 0; a < d; ++a)
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(x0[a]), _mm256_load_ps(Y_t_pad + size_t(a) * K_pad + k0)));
            __m256 dv = _mm256_mul_ps(two, _mm256_sub_ps(one, a0));
            __m256 sig = _mm256_load_ps(sigma_pad + k0);
            __m256 lv = _mm256_div_ps(_mm256_xor_ps(dv, neg_zero), sig);
            alignas(32) float dtmp[8], ltmp[8];
            _mm256_store_ps(dtmp, dv); _mm256_store_ps(ltmp, lv);
            const unsigned lim = std::min(8u, K - k0);
            for (unsigned t = 0; t < lim; ++t) { dist[k0 + t] = dtmp[t]; buf[k0 + t] = ltmp[t]; if (ltmp[t] > max_l) max_l = ltmp[t]; }
            for (unsigned t = lim; t < 8; ++t) buf[k0 + t] = -1e30f;
        }
        __m256 vmax = _mm256_set1_ps(max_l);
        for (unsigned k0 = 0; k0 < K; k0 += 8) {
            __m256 e = expf_neg_avx2(_mm256_sub_ps(_mm256_load_ps(buf + k0), vmax));
            _mm256_store_ps(buf + k0, e);
        }
        float total = accumulate_f(buf, K);
        if (!(std::isfinite(total) && total > 0.0f)) { found |= kBadNormalizer; continue; }
        for (unsigned k = 0; k < K; ++k) r_out[k] = buf[k] / total;
    }
    return found;
}

__attribute__((target("avx2,fma")))
static void reassign_run_avx2(
    const unsigned* __restrict__ block_cells, unsigned begin, unsigned end,
    const float* __restrict__ dist_mat, float* __restrict__ R,
    const float* __restrict__ sigma_pad,
    const float* __restrict__ log_div, unsigned K, unsigned K_pad,
    unsigned lead_group, unsigned n_cov, const unsigned* __restrict__ cell_batches,
    float* __restrict__ run_sums_out, double* __restrict__ out_error,
    double* __restrict__ out_entropy, unsigned char* __restrict__ out_flags,
    float* __restrict__ scratch_buf
) {
    const float* lead_div = log_div + size_t(lead_group) * K_pad;
    float* sums = scratch_buf;
    float* buf = scratch_buf + K_pad;
    std::memset(sums, 0, K_pad * sizeof(float));
    double error = 0.0, entropy = 0.0;
    unsigned char found = 0;
    const unsigned k_full = K & ~7u;
    const __m256 sh_floor = _mm256_set1_ps(-100.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);

    for (unsigned i = begin; i < end; ++i) {
        if (i + 4 < end) {
            const unsigned jp = block_cells[i + 4];
            prefetch_vec_f32(dist_mat + size_t(jp) * K, K);
            prefetch_vec_f32(R + size_t(jp) * K, K);
        }
        const unsigned j = block_cells[i];
        const float* dist = dist_mat + size_t(j) * K;
        float* r_out = R + size_t(j) * K;
        __m256 vmax = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
        for (unsigned k0 = 0; k0 < k_full; k0 += 8) {
            __m256 dv = _mm256_loadu_ps(dist + k0);
            __m256 scaled = _mm256_div_ps(_mm256_xor_ps(dv, neg_zero), _mm256_load_ps(sigma_pad + k0));
            __m256 lv = _mm256_add_ps(scaled, _mm256_load_ps(lead_div + k0));
            for (unsigned c = 1; c < n_cov; ++c)
                lv = _mm256_add_ps(lv, _mm256_load_ps(log_div + size_t(cell_batches[size_t(j) * n_cov + c]) * K_pad + k0));
            _mm256_store_ps(buf + k0, lv);
            vmax = _mm256_max_ps(vmax, lv);
        }
        float max_logit = hmax_avx2(vmax);
        for (unsigned k = k_full; k < K; ++k) {
            float l = ((-dist[k]) / sigma_pad[k]) + lead_div[k];
            for (unsigned c = 1; c < n_cov; ++c)
                l += log_div[size_t(cell_batches[size_t(j) * n_cov + c]) * K_pad + k];
            buf[k] = l;
            if (l > max_logit) max_logit = l;
        }
        __m256 vmax_b = _mm256_set1_ps(max_logit);
        __m256 vw = _mm256_setzero_ps(), vws = _mm256_setzero_ps(), ved = _mm256_setzero_ps();
        for (unsigned k0 = 0; k0 < k_full; k0 += 8) {
            __m256 sh = _mm256_sub_ps(_mm256_load_ps(buf + k0), vmax_b);
            __m256 e = expf_neg_avx2(sh);
            _mm256_store_ps(buf + k0, e);
            __m256 w = _mm256_mul_ps(_mm256_load_ps(sigma_pad + k0), e);
            vw = _mm256_add_ps(vw, w);
            vws = _mm256_fmadd_ps(w, _mm256_max_ps(sh_floor, sh), vws);
            ved = _mm256_fmadd_ps(e, _mm256_loadu_ps(dist + k0), ved);
        }
        double weighted = double(hsum_avx2(vw)), weighted_shifted = double(hsum_avx2(vws)), ed = double(hsum_avx2(ved));
        for (unsigned k = k_full; k < K; ++k) {
            float sh = buf[k] - max_logit;
            float e = static_cast<float>(std::exp(static_cast<double>(sh)));
            buf[k] = e;
            double w = double(sigma_pad[k]) * e;
            weighted += w; weighted_shifted += w * std::max(sh, -100.0f); ed += double(e) * dist[k];
        }
        float total = accumulate_f(buf, K);
        if (!(std::isfinite(total) && total > 0.0f)) { found |= kBadNormalizer; continue; }
        const __m256d inv_t_d = _mm256_set1_pd(1.0 / static_cast<double>(total));
        for (unsigned k0 = 0; k0 < k_full; k0 += 8) {
            __m256 p = mul_f64_scalar_avx2(_mm256_load_ps(buf + k0), inv_t_d);
            _mm256_storeu_ps(r_out + k0, p);
            _mm256_store_ps(sums + k0, _mm256_add_ps(_mm256_load_ps(sums + k0), p));
        }
        for (unsigned k = k_full; k < K; ++k) { float p = buf[k] / total; r_out[k] = p; sums[k] += p; }
        error += ed / double(total);
        entropy += (weighted_shifted - double(fast_logf_pos(total)) * weighted) / double(total);
    }
    std::memcpy(run_sums_out, sums, K * sizeof(float));
    *out_error = error; *out_entropy = entropy; *out_flags = found;
}

__attribute__((target("avx2,fma")))
static inline void add_outer_products_avx2(
    double* __restrict__ sums, unsigned K_pad, unsigned d,
    const double* __restrict__ r, const float* const* z
) {
    const double* r0 = r;
    const double* r1 = r + K_pad;
    const double* r2 = r + 2 * size_t(K_pad);
    const double* r3 = r + 3 * size_t(K_pad);
    for (unsigned i = 0; i < d; ++i) {
        __m256d z0 = _mm256_set1_pd(double(z[0][i])), z1 = _mm256_set1_pd(double(z[1][i]));
        __m256d z2 = _mm256_set1_pd(double(z[2][i])), z3 = _mm256_set1_pd(double(z[3][i]));
        double* __restrict__ row = sums + size_t(i) * K_pad;
        for (unsigned k = 0; k < K_pad; k += 4) {
            __m256d acc = _mm256_load_pd(row + k);
            acc = _mm256_fmadd_pd(z0, _mm256_load_pd(r0 + k), acc);
            acc = _mm256_fmadd_pd(z1, _mm256_load_pd(r1 + k), acc);
            acc = _mm256_fmadd_pd(z2, _mm256_load_pd(r2 + k), acc);
            acc = _mm256_fmadd_pd(z3, _mm256_load_pd(r3 + k), acc);
            _mm256_store_pd(row + k, acc);
        }
    }
}

__attribute__((target("avx2,fma")))
static void apply_corr_run_avx2(
    const unsigned* __restrict__ cells, unsigned begin, unsigned end,
    const float* __restrict__ combined, unsigned K, unsigned d, unsigned d_pad,
    const float* __restrict__ R, const float* __restrict__ Z_orig, float* __restrict__ Z_corr
) {
    std::vector<float> tmp_s(d_pad * 4 + 32);
    float* sum = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(tmp_s.data()) + 31) & ~uintptr_t(31));
    unsigned i = begin;
    for (; i + 2 <= end; i += 2) {
        const unsigned j0 = cells[i], j1 = cells[i + 1];
        const float* r0 = R + size_t(j0) * K; const float* r1 = R + size_t(j1) * K;
        float* s0 = sum; float* s1 = sum + d_pad;
        std::memset(s0, 0, d_pad * 2 * sizeof(float));
        for (unsigned k = 0; k < K; ++k) {
            __m256 rk0 = _mm256_set1_ps(r0[k]), rk1 = _mm256_set1_ps(r1[k]);
            const float* dir = combined + size_t(k) * d_pad;
            for (unsigned a = 0; a < d_pad; a += 8) {
                __m256 dv = _mm256_load_ps(dir + a);
                _mm256_store_ps(s0 + a, _mm256_add_ps(_mm256_load_ps(s0 + a), _mm256_mul_ps(dv, rk0)));
                _mm256_store_ps(s1 + a, _mm256_add_ps(_mm256_load_ps(s1 + a), _mm256_mul_ps(dv, rk1)));
            }
        }
        const float* zo0 = Z_orig + size_t(j0) * d; float* zc0 = Z_corr + size_t(j0) * d;
        const float* zo1 = Z_orig + size_t(j1) * d; float* zc1 = Z_corr + size_t(j1) * d;
        for (unsigned a = 0; a < d; ++a) { zc0[a] = zo0[a] - s0[a]; zc1[a] = zo1[a] - s1[a]; }
    }
    for (; i < end; ++i) {
        const unsigned j = cells[i];
        const float* r = R + size_t(j) * K;
        std::memset(sum, 0, d_pad * sizeof(float));
        for (unsigned k = 0; k < K; ++k) {
            __m256 rk = _mm256_set1_ps(r[k]);
            const float* dir = combined + size_t(k) * d_pad;
            for (unsigned a = 0; a < d_pad; a += 8)
                _mm256_store_ps(sum + a, _mm256_add_ps(_mm256_load_ps(sum + a), _mm256_mul_ps(_mm256_load_ps(dir + a), rk)));
        }
        const float* zo = Z_orig + size_t(j) * d; float* zc = Z_corr + size_t(j) * d;
        for (unsigned a = 0; a < d; ++a) zc[a] = zo[a] - sum[a];
    }
}

#endif // HARMONY_X86_64

// =========================================================================
// Portable Scalar Kernels
// =========================================================================

static void kmeans_assign_chunk_scalar(
    const float* __restrict__ X, unsigned d,
    const float* __restrict__ means_t_pad,
    unsigned K, unsigned K_pad, unsigned j0, unsigned j1,
    unsigned* __restrict__ assignment
) {
    for (unsigned j = j0; j < j1; ++j) {
        const float* x0 = X + size_t(j) * d;
        float best_d = std::numeric_limits<float>::infinity();
        unsigned best_g = 0;
        for (unsigned g = 0; g < K; ++g) {
            float a1 = 0.0f, a2 = 0.0f;
            unsigned a = 0;
            for (; a + 1 < d; a += 2) {
                float ta = x0[a] - means_t_pad[size_t(a) * K_pad + g];
                float tb = x0[a + 1] - means_t_pad[size_t(a + 1) * K_pad + g];
                a1 += ta * ta; a2 += tb * tb;
            }
            if (a < d) { float ta = x0[a] - means_t_pad[size_t(a) * K_pad + g]; a1 += ta * ta; }
            float dist = a1 + a2;
            if (dist < best_d) { best_d = dist; best_g = g; }
        }
        assignment[j] = best_g;
    }
}

static void kmeans_init_batch_chunk_scalar(
    const float* __restrict__ X, unsigned d, unsigned N,
    const float* __restrict__ Y_batch_t, unsigned m,
    const float* __restrict__ u_batch,
    const uint8_t* __restrict__ is_chosen,
    unsigned j0, unsigned j1,
    float* __restrict__ out_best_prob,
    unsigned* __restrict__ out_best_idx
) {
    for (unsigned c = 0; c < m; ++c) { out_best_prob[c] = std::numeric_limits<float>::infinity(); out_best_idx[c] = 0; }
    for (unsigned j = j0; j < j1; ++j) {
        if (is_chosen[j]) continue;
        const float* x0 = X + size_t(j) * d;
        float acc[8][16] = {{0}};
        unsigned a = 0;
        for (; a + 8 <= d; a += 8) {
            for (unsigned l = 0; l < 8; ++l) {
                const float xa = x0[a + l];
                const float* ya = Y_batch_t + size_t(a + l) * 16;
                for (unsigned c = 0; c < m; ++c) acc[l][c] += xa * ya[c];
            }
        }
        for (unsigned l = 0; a < d; ++a, ++l) {
            const float xa = x0[a];
            const float* ya = Y_batch_t + size_t(a) * 16;
            for (unsigned c = 0; c < m; ++c) acc[l][c] += xa * ya[c];
        }
        for (unsigned c = 0; c < m; ++c) {
            float dotv = ((acc[0][c] + acc[1][c]) + (acc[2][c] + acc[3][c])) +
                         ((acc[4][c] + acc[5][c]) + (acc[6][c] + acc[7][c]));
            float dist = std::abs((1.0f - dotv) * 2.0f);
            float prob = (-std::log(u_batch[size_t(c) * N + j])) / (dist + 1e-10f);
            if (prob < out_best_prob[c]) { out_best_prob[c] = prob; out_best_idx[c] = j; }
        }
    }
}

static unsigned char assign_no_div_chunk_scalar(
    const float* __restrict__ Z_corr, unsigned d,
    const float* __restrict__ Y_t_pad, const float* __restrict__ sigma_pad,
    unsigned K, unsigned K_pad, unsigned j0, unsigned j1,
    float* __restrict__ dist_mat, float* __restrict__ R
) {
    unsigned char found = 0;
    for (unsigned j = j0; j < j1; ++j) {
        const float* x = Z_corr + size_t(j) * d;
        float* dist = dist_mat + size_t(j) * K;
        float* r_out = R + size_t(j) * K;
        std::fill(dist, dist + K, 0.0f);
        for (unsigned a = 0; a < d; ++a) {
            const float xa = x[a]; const float* ya = Y_t_pad + size_t(a) * K_pad;
            for (unsigned k = 0; k < K; ++k) dist[k] += xa * ya[k];
        }
        float max_l = -std::numeric_limits<float>::infinity();
        for (unsigned k = 0; k < K; ++k) {
            dist[k] = 2.0f * (1.0f - dist[k]);
            r_out[k] = (-dist[k]) / sigma_pad[k];
            if (r_out[k] > max_l) max_l = r_out[k];
        }
        for (unsigned k = 0; k < K; ++k) r_out[k] = std::exp(r_out[k] - max_l);
        float total = accumulate_f(r_out, K);
        if (!(std::isfinite(total) && total > 0.0f)) { found |= kBadNormalizer; continue; }
        for (unsigned k = 0; k < K; ++k) r_out[k] = r_out[k] / total;
    }
    return found;
}

static void reassign_run_scalar(
    const unsigned* __restrict__ block_cells, unsigned begin, unsigned end,
    const float* __restrict__ dist_mat, float* __restrict__ R,
    const float* __restrict__ sigma_pad,
    const float* __restrict__ log_div, unsigned K, unsigned K_pad,
    unsigned lead_group, unsigned n_cov, const unsigned* __restrict__ cell_batches,
    float* __restrict__ run_sums_out, double* __restrict__ out_error,
    double* __restrict__ out_entropy, unsigned char* __restrict__ out_flags,
    float* __restrict__ scratch_buf
) {
    const float* lead_div = log_div + size_t(lead_group) * K_pad;
    float* sums = scratch_buf;
    std::memset(sums, 0, K * sizeof(float));
    double error = 0.0, entropy = 0.0;
    unsigned char found = 0;
    for (unsigned i = begin; i < end; ++i) {
        const unsigned j = block_cells[i];
        const float* dist = dist_mat + size_t(j) * K;
        float* logits = R + size_t(j) * K;
        float max_l = -std::numeric_limits<float>::infinity();
        for (unsigned k = 0; k < K; ++k) {
            float l = ((-dist[k]) / sigma_pad[k]) + lead_div[k];
            for (unsigned c = 1; c < n_cov; ++c)
                l += log_div[size_t(cell_batches[size_t(j) * n_cov + c]) * K_pad + k];
            logits[k] = l;
            if (l > max_l) max_l = l;
        }
        double weighted = 0.0, weighted_shifted = 0.0;
        for (unsigned k = 0; k < K; ++k) {
            float sh = logits[k] - max_l;
            float e = std::exp(sh);
            logits[k] = e;
            double w = double(sigma_pad[k]) * e;
            weighted += w; weighted_shifted += w * std::max(sh, -100.0f);
        }
        float total = accumulate_f(logits, K);
        if (!(std::isfinite(total) && total > 0.0f)) { found |= kBadNormalizer; continue; }
        double cell_err = 0.0;
        for (unsigned k = 0; k < K; ++k) {
            float p = logits[k] / total; logits[k] = p; sums[k] += p; cell_err += double(p) * dist[k];
        }
        error += cell_err;
        entropy += (weighted_shifted - std::log(double(total)) * weighted) / double(total);
    }
    std::memcpy(run_sums_out, sums, K * sizeof(float));
    *out_error = error; *out_entropy = entropy; *out_flags = found;
}

static inline void add_outer_products_scalar(
    double* __restrict__ sums, unsigned K_pad, unsigned d,
    const double* __restrict__ r, const float* const* z
) {
    const double* r0 = r;
    const double* r1 = r + K_pad;
    const double* r2 = r + 2 * size_t(K_pad);
    const double* r3 = r + 3 * size_t(K_pad);
    for (unsigned i = 0; i < d; ++i) {
        double z0 = z[0][i], z1 = z[1][i], z2 = z[2][i], z3 = z[3][i];
        double* __restrict__ row = sums + size_t(i) * K_pad;
        for (unsigned k = 0; k < K_pad; ++k) row[k] += z0 * r0[k] + z1 * r1[k] + z2 * r2[k] + z3 * r3[k];
    }
}

static void apply_corr_run_scalar(
    const unsigned* __restrict__ cells, unsigned begin, unsigned end,
    const float* __restrict__ combined, unsigned K, unsigned d, unsigned d_pad,
    const float* __restrict__ R, const float* __restrict__ Z_orig, float* __restrict__ Z_corr
) {
    std::vector<float> sum(d_pad);
    for (unsigned i = begin; i < end; ++i) {
        const unsigned j = cells[i];
        const float* r = R + size_t(j) * K;
        std::fill(sum.begin(), sum.end(), 0.0f);
        for (unsigned k = 0; k < K; ++k) {
            float rk = r[k]; const float* dir = combined + size_t(k) * d_pad;
            for (unsigned a = 0; a < d_pad; ++a) sum[a] += dir[a] * rk;
        }
        const float* zo = Z_orig + size_t(j) * d; float* zc = Z_corr + size_t(j) * d;
        for (unsigned a = 0; a < d; ++a) zc[a] = zo[a] - sum[a];
    }
}

// =========================================================================
// Ridge Workspace & Main Engine
// =========================================================================

struct RidgeWorkspace {
    static constexpr size_t kPad = 32;
    RidgeWorkspace(unsigned max_dense, unsigned max_diag, unsigned d, unsigned n_batches)
        : values_(2 * kPad + size_t(max_dense) * (max_dense + max_diag + d) + size_t(max_diag) * (d + 1) + d),
          slots_(2 * kPad + 2 * size_t(n_batches), -1) {
        double* next = values_.data() + kPad;
        auto take = [&next](size_t n) { double* p = next; next += n; return p; };
        S = take(size_t(max_dense) * max_dense);
        C = take(size_t(max_dense) * max_diag);
        rhs_dense = take(size_t(d) * max_dense);
        D = take(max_diag);
        rhs_diag = take(size_t(d) * max_diag);
        column = take(d);
        dense_slot = slots_.data() + kPad;
        diag_slot = dense_slot + n_batches;
    }
    double *S, *C, *rhs_dense, *D, *rhs_diag, *column;
    int *dense_slot, *diag_slot;
private:
    std::vector<double> values_;
    std::vector<int> slots_;
};

class FastHarmony {
public:
    unsigned N, d, K, K_pad, B, n_covariates;
    int max_iter_harmony, max_iter_kmeans, window_size;
    float epsilon_kmeans, epsilon_harmony, block_size, alpha, batch_proportion_cutoff;
    bool lambda_estimation, uniform_sigma;
    unsigned n_threads;
    SimdLevel simd;
    bool profile_enabled;

    AlignedBuf<float> Z_orig, Z_corr, Y, R, dist_mat, O, E, log_div;
    AlignedBuf<float> sigma_pad, neg_inv_sigma_pad;
    std::vector<float> Pr_b, batch_sizes, theta, lambda;
    std::vector<int> B_vec;
    std::vector<unsigned> covariate_bounds, cell_batches, batch_covariate, cells_by_combination;
    CellGroups batch_groups;
    std::vector<CovariatePair> covariate_pairs;
    std::vector<CellRun> ridge_runs;
    std::vector<int> ridge_partial;
    unsigned n_ridge_partials = 0;

    std::vector<unsigned> block_cells, block_batches, block_counts;
    std::vector<CellRun> block_runs;
    AlignedBuf<float> run_sums;
    std::vector<double> run_error, run_entropy;
    std::vector<unsigned char> run_flags;

    double update_error = 0.0, update_entropy = 0.0;
    unsigned char update_flags = 0;

    std::vector<float> objective_harmony, objective_kmeans;
    std::vector<int> kmeans_rounds;
    std::mt19937 rng;

    std::vector<unsigned> next_order;
    bool next_order_pending = false;
    BackgroundJob next_shuffle;

    // Non-convoying std::thread fork-join pool (no OpenMP, no busy-wait under CPU
    // contention, and destroyed before run() returns so POSIX fork() never hangs).
    class ThreadPool {
    public:
        explicit ThreadPool(unsigned n_threads) {
            const unsigned wanted = n_threads < 1 ? 1 : n_threads;
            workers_.reserve(wanted - 1);
            try {
                for (unsigned i = 1; i < wanted; ++i)
                    workers_.emplace_back([this, i] { worker_loop(i); });
            } catch (...) {}
        }
        ~ThreadPool() {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stop_ = true;
            }
            start_cv_.notify_all();
            for (auto& w : workers_) w.join();
        }
        ThreadPool(const ThreadPool&) = delete;
        ThreadPool& operator=(const ThreadPool&) = delete;

        unsigned size() const { return static_cast<unsigned>(workers_.size()) + 1; }

        void parallel_for(size_t n_tasks, const std::function<void(size_t, unsigned)>& fn) {
            if (n_tasks == 0) return;
            const unsigned helpers = static_cast<unsigned>(std::min<size_t>(workers_.size(), n_tasks - 1));
            if (helpers == 0) {
                for (size_t i = 0; i < n_tasks; ++i) fn(i, 0u);
                return;
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                fn_ = &fn;
                n_tasks_ = n_tasks;
                next_.store(0, std::memory_order_relaxed);
                error_ = nullptr;
                open_slots_ = helpers;
                ++generation_;
            }
            for (unsigned i = 0; i < helpers; ++i) start_cv_.notify_one();
            run_tasks(0u);
            std::exception_ptr error;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                open_slots_ = 0;
                done_cv_.wait(lock, [this] { return active_ == 0; });
                fn_ = nullptr;
                error = error_;
            }
            if (error) std::rethrow_exception(error);
        }

    private:
        void run_tasks(unsigned tid) {
            for (;;) {
                const size_t i = next_.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_tasks_) return;
                try {
                    (*fn_)(i, tid);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (!error_) error_ = std::current_exception();
                    next_.store(n_tasks_, std::memory_order_relaxed);
                }
            }
        }
        void worker_loop(unsigned tid) {
            unsigned long long seen = 0;
            std::unique_lock<std::mutex> lock(mutex_);
            for (;;) {
                start_cv_.wait(lock, [&] { return stop_ || (generation_ != seen && open_slots_ > 0); });
                if (stop_) return;
                seen = generation_;
                --open_slots_;
                ++active_;
                lock.unlock();
                run_tasks(tid);
                lock.lock();
                if (--active_ == 0) done_cv_.notify_one();
            }
        }
        std::vector<std::thread> workers_;
        std::mutex mutex_;
        std::condition_variable start_cv_;
        std::condition_variable done_cv_;
        const std::function<void(size_t, unsigned)>* fn_ = nullptr;
        size_t n_tasks_ = 0;
        std::atomic<size_t> next_{0};
        std::exception_ptr error_;
        unsigned open_slots_ = 0;
        unsigned active_ = 0;
        unsigned long long generation_ = 0;
        bool stop_ = false;
    };

    mutable std::unique_ptr<ThreadPool> pool;

    double t_init_norm = 0, t_km_sample = 0, t_km_lloyd = 0, t_assign = 0, t_obj = 0, t_oe = 0;
    double t_upd_group = 0, t_upd_sum = 0, t_upd_reassign = 0;
    double t_ridge_sums = 0, t_ridge_solve = 0, t_ridge_apply = 0;

    static double now_s() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    template <class F>
    void parallel_tasks(size_t n_tasks, size_t work, F&& fn) const {
        if (!pool || n_threads <= 1 || n_tasks <= 1 || work < kMinParallelWork) {
            for (size_t t = 0; t < n_tasks; ++t) fn(t, 0u);
            return;
        }
        pool->parallel_for(n_tasks, std::function<void(size_t, unsigned)>(std::ref(fn)));
    }

    void normalise_columns(float* X, unsigned n_rows, unsigned n_cols) const {
        const size_t nt = n_chunks(n_cols);
        parallel_tasks(nt, size_t(n_rows) * n_cols, [&](size_t t, unsigned) {
            const unsigned j0 = unsigned(t) * kCellsPerTask;
            const unsigned j1 = std::min(n_cols, j0 + kCellsPerTask);
            for (unsigned j = j0; j < j1; ++j) scale_to_unit_length(X + size_t(j) * n_rows, n_rows);
        });
    }

    void sum_runs_f32(const float* X, unsigned n_rows, const std::vector<unsigned>& cells,
                      const std::vector<CellRun>& runs, size_t first, size_t last, AlignedBuf<float>& sums) const {
        if (sums.size() < size_t(n_rows) * runs.size()) sums.resize(size_t(n_rows) * runs.size());
        size_t work = 0;
        for (size_t r = first; r < last; ++r) work += runs[r].end - runs[r].begin;
        ThreadScratch<float> scratch(n_threads, n_rows);
        parallel_tasks(last - first, work * n_rows, [&](size_t t, unsigned tid) {
            const CellRun& run = runs[first + t];
            float* out = sums.data() + (first + t) * size_t(n_rows);
#if HARMONY_X86_64
            if (simd == SimdLevel::Avx512) {
                sum_run_f32_avx512(X, n_rows, cells.data(), run.begin, run.end, out);
                return;
            }
#endif
            float* acc = scratch.get(tid);
            std::memset(acc, 0, n_rows * sizeof(float));
            for (unsigned i = run.begin; i < run.end; ++i) {
                const float* x = X + size_t(cells[i]) * n_rows;
                for (unsigned k = 0; k < n_rows; ++k) acc[k] += x[k];
            }
            std::memcpy(out, acc, n_rows * sizeof(float));
        });
    }

    void sum_runs_f64(const float* X, unsigned n_rows, const std::vector<unsigned>& cells,
                      const std::vector<CellRun>& runs, size_t first, size_t last, AlignedBuf<double>& sums) const {
        if (sums.size() < size_t(n_rows) * runs.size()) sums.resize(size_t(n_rows) * runs.size());
        size_t work = 0;
        for (size_t r = first; r < last; ++r) work += runs[r].end - runs[r].begin;
        ThreadScratch<double> scratch(n_threads, n_rows);
        parallel_tasks(last - first, work * n_rows, [&](size_t t, unsigned tid) {
            const CellRun& run = runs[first + t];
            double* acc = scratch.get(tid);
            std::memset(acc, 0, n_rows * sizeof(double));
            for (unsigned i = run.begin; i < run.end; ++i) {
                const float* x = X + size_t(cells[i]) * n_rows;
                for (unsigned k = 0; k < n_rows; ++k) acc[k] += static_cast<double>(x[k]);
            }
            std::memcpy(sums.data() + (first + t) * size_t(n_rows), acc, n_rows * sizeof(double));
        });
    }

    void build_batch_structures(const int64_t* batch_of_cell) {
        cell_batches.resize(size_t(N) * n_covariates);
        for (unsigned j = 0; j < N; ++j) {
            for (unsigned c = 0; c < n_covariates; ++c) {
                const int64_t first = c == 0 ? 0 : covariate_bounds[c - 1];
                const int64_t b = batch_of_cell[size_t(c) * N + j];
                if (b < first || b >= static_cast<int64_t>(covariate_bounds[c]))
                    throw std::invalid_argument("batch index out of range for its covariate");
                cell_batches[size_t(j) * n_covariates + c] = static_cast<unsigned>(b);
            }
        }
        batch_groups.offsets.assign(B + 1, 0);
        for (unsigned b : cell_batches) batch_groups.offsets[b + 1]++;
        std::partial_sum(batch_groups.offsets.begin(), batch_groups.offsets.end(), batch_groups.offsets.begin());
        batch_groups.cells.resize(cell_batches.size());
        std::vector<unsigned> next(batch_groups.offsets.begin(), batch_groups.offsets.end() - 1);
        for (unsigned j = 0; j < N; ++j)
            for (unsigned c = 0; c < n_covariates; ++c)
                batch_groups.cells[next[cell_batches[size_t(j) * n_covariates + c]]++] = j;
        batch_groups.runs.clear();
        for (unsigned b = 0; b < B; ++b)
            append_runs(batch_groups.runs, b, batch_groups.offsets[b], batch_groups.offsets[b + 1]);

        const unsigned run_size = std::max<unsigned>(kCellsPerTask, unsigned((batch_groups.cells.size() + 1023) / 1024));
        ridge_runs.clear(); ridge_partial.clear(); n_ridge_partials = 0;
        for (unsigned b = 0; b < B; ++b) {
            const unsigned begin = batch_groups.offsets[b], end = batch_groups.offsets[b + 1];
            const bool split = end - begin > run_size;
            for (unsigned start = begin; start < end; start += run_size) {
                ridge_runs.push_back({b, start, std::min(end, start + run_size)});
                ridge_partial.push_back(split ? int(n_ridge_partials++) : -1);
            }
        }
        batch_covariate.resize(B);
        for (unsigned c = 0; c < n_covariates; ++c)
            for (unsigned b = (c == 0 ? 0 : covariate_bounds[c - 1]); b < covariate_bounds[c]; ++b)
                batch_covariate[b] = c;
        batch_sizes.resize(B);
        for (unsigned b = 0; b < B; ++b)
            batch_sizes[b] = float(batch_groups.offsets[b + 1] - batch_groups.offsets[b]);

        if (n_covariates == 1) {
            cells_by_combination = batch_groups.cells;
        } else {
            cells_by_combination.resize(N);
            std::iota(cells_by_combination.begin(), cells_by_combination.end(), 0);
            std::stable_sort(cells_by_combination.begin(), cells_by_combination.end(), [&](unsigned a, unsigned b) {
                const unsigned* ba = &cell_batches[size_t(a) * n_covariates];
                const unsigned* bb = &cell_batches[size_t(b) * n_covariates];
                return std::lexicographical_compare(ba, ba + n_covariates, bb, bb + n_covariates);
            });
            covariate_pairs.clear();
            std::vector<unsigned> pair_of_cell(N);
            for (unsigned a = 0; a < n_covariates; ++a) {
                for (unsigned b = a + 1; b < n_covariates; ++b) {
                    CovariatePair pair;
                    std::unordered_map<uint64_t, unsigned> pair_index;
                    for (unsigned j = 0; j < N; ++j) {
                        const unsigned ba = cell_batches[size_t(j) * n_covariates + a];
                        const unsigned bb = cell_batches[size_t(j) * n_covariates + b];
                        const uint64_t key = (uint64_t(ba) << 32) | bb;
                        auto ins = pair_index.emplace(key, unsigned(pair.batch_a.size()));
                        if (ins.second) { pair.batch_a.push_back(ba); pair.batch_b.push_back(bb); }
                        pair_of_cell[j] = ins.first->second;
                    }
                    group_by_key(pair.groups, pair_of_cell.data(), N, unsigned(pair.batch_a.size()));
                    covariate_pairs.push_back(std::move(pair));
                }
            }
        }
    }

    void kmeans_init() {
        double ts = profile_enabled ? now_s() : 0.0;
        std::uniform_real_distribution<float> uniform01(0.0f, 1.0f);
        Y.zeros(size_t(d) * K);
        for (unsigned i = 0; i < K; ++i) {
            int idx = static_cast<int>(std::round(uniform01(rng) * N));
            if (idx >= int(N)) idx = int(N) - 1;
            if (idx < 0) idx = 0;
            std::memcpy(Y.data() + size_t(i) * d, Z_corr.data() + size_t(idx) * d, d * sizeof(float));
        }

        std::vector<uint8_t> is_chosen(N, 0);
        constexpr unsigned BK = 16;
        AlignedBuf<float> Y_batch_t(size_t(d) * 16);
        AlignedBuf<float> u_now(size_t(BK) * N), u_next(size_t(BK) * N);
        const size_t nt = n_chunks(N);
        std::vector<float> task_best_prob(nt * 16);
        std::vector<unsigned> task_best_idx(nt * 16);

        std::mt19937 gen = rng;
        auto draw_batch = [&](AlignedBuf<float>& buf, unsigned m) {
            for (unsigned c = 0; c < m; ++c) {
                float* uc = buf.data() + size_t(c) * N;
                for (unsigned j = 0; j < N; ++j) uc[j] = uniform01(gen);
            }
        };
        BackgroundJob next_draws;
        draw_batch(u_now, std::min(BK, K));

        for (unsigned i0 = 0; i0 < K; i0 += BK) {
            const unsigned m = std::min(BK, K - i0);
            const bool has_next = (i0 + BK < K);
            const unsigned m_next = has_next ? std::min(BK, K - (i0 + BK)) : 0;
            const bool drawing_ahead = has_next && n_threads > 1 && N >= 65536 && next_draws.try_start([&] { draw_batch(u_next, m_next); });

            std::memset(Y_batch_t.data(), 0, size_t(d) * 16 * sizeof(float));
            for (unsigned c = 0; c < m; ++c) {
                const float* yc = Y.data() + size_t(i0 + c) * d;
                for (unsigned a = 0; a < d; ++a) Y_batch_t[size_t(a) * 16 + c] = yc[a];
            }

            parallel_tasks(nt, size_t(N) * m * (d + 16), [&](size_t t, unsigned) {
                const unsigned j0 = unsigned(t) * kCellsPerTask;
                const unsigned j1 = std::min(N, j0 + kCellsPerTask);
                float* bp = task_best_prob.data() + t * 16;
                unsigned* bi = task_best_idx.data() + t * 16;
#if HARMONY_X86_64
                if (simd == SimdLevel::Avx512) {
                    kmeans_init_batch_chunk_avx512(Z_corr.data(), d, N, Y_batch_t.data(), m,
                                                   u_now.data(), is_chosen.data(), j0, j1, bp, bi);
                } else if (simd == SimdLevel::Avx2) {
                    kmeans_init_batch_chunk_avx2(Z_corr.data(), d, N, Y_batch_t.data(), m,
                                                 u_now.data(), is_chosen.data(), j0, j1, bp, bi);
                } else
#endif
                {
                    kmeans_init_batch_chunk_scalar(Z_corr.data(), d, N, Y_batch_t.data(), m,
                                                   u_now.data(), is_chosen.data(), j0, j1, bp, bi);
                }
            });

            for (unsigned c = 0; c < m; ++c) {
                float best_p = std::numeric_limits<float>::infinity();
                unsigned best = 0;
                for (size_t t = 0; t < nt; ++t) {
                    if (task_best_prob[t * 16 + c] < best_p) {
                        best_p = task_best_prob[t * 16 + c];
                        best = task_best_idx[t * 16 + c];
                    }
                }
                if (is_chosen[best]) {
                    const float* yc = Y.data() + size_t(i0 + c) * d;
                    const float* uc = u_now.data() + size_t(c) * N;
                    best_p = std::numeric_limits<float>::infinity();
                    best = 0;
                    for (unsigned j = 0; j < N; ++j) {
                        if (is_chosen[j]) continue;
                        float dist = std::abs((1.0f - dot_scalar(yc, Z_corr.data() + size_t(j) * d, d)) * 2.0f);
                        float p = (-std::log(uc[j])) / (dist + 1e-10f);
                        if (p < best_p) { best_p = p; best = j; }
                    }
                }
                is_chosen[best] = 1;
                std::memcpy(Y.data() + size_t(i0 + c) * d, Z_corr.data() + size_t(best) * d, d * sizeof(float));
            }
            if (has_next) {
                if (drawing_ahead) next_draws.wait();
                else draw_batch(u_next, m_next);
                u_now.swap(u_next);
            }
        }
        rng = gen;
        if (profile_enabled) t_km_sample += now_s() - ts;

        // 10 Lloyd steps (exact non-FMA (x-m)^2 + exact cell-order float32 mean update matching upstream!)
        double tl = profile_enabled ? now_s() : 0.0;
        std::vector<unsigned> assignment(N);
        CellGroups members;
        AlignedBuf<float> means_t_pad(size_t(d) * K_pad);
        AlignedBuf<float> sums(size_t(d) * K);
        AlignedBuf<float> new_means(size_t(d) * K);
        std::vector<unsigned> counts(K), last_cell(K);

        for (int iter = 0; iter < 10; ++iter) {
            std::memset(means_t_pad.data(), 0, size_t(d) * K_pad * sizeof(float));
            for (unsigned g = 0; g < K; ++g) {
                const float* mg = Y.data() + size_t(g) * d;
                for (unsigned a = 0; a < d; ++a) means_t_pad[size_t(a) * K_pad + g] = mg[a];
            }

            parallel_tasks(nt, size_t(N) * K * d, [&](size_t t, unsigned) {
                const unsigned j0 = unsigned(t) * kCellsPerTask;
                const unsigned j1 = std::min(N, j0 + kCellsPerTask);
#if HARMONY_X86_64
                if (simd == SimdLevel::Avx512) {
                    kmeans_assign_chunk_avx512(Z_corr.data(), d, means_t_pad.data(), K, K_pad, j0, j1, assignment.data());
                } else if (simd == SimdLevel::Avx2) {
                    kmeans_assign_chunk_avx2(Z_corr.data(), d, means_t_pad.data(), K, K_pad, j0, j1, assignment.data());
                } else
#endif
                {
                    kmeans_assign_chunk_scalar(Z_corr.data(), d, means_t_pad.data(), K, K_pad, j0, j1, assignment.data());
                }
            });

            group_by_key(members, assignment.data(), N, K);
            ThreadScratch<float> scratch(n_threads, d);
            parallel_tasks(K, size_t(N) * d, [&](size_t g, unsigned tid) {
                float* out = sums.data() + g * size_t(d);
#if HARMONY_X86_64
                if (simd == SimdLevel::Avx512) {
                    sum_run_f32_avx512(Z_corr.data(), d, members.cells.data(), members.offsets[g], members.offsets[g + 1], out);
                    return;
                }
#endif
                float* sum = scratch.get(tid);
                std::memset(sum, 0, d * sizeof(float));
                for (unsigned i = members.offsets[g]; i < members.offsets[g + 1]; ++i) {
                    const float* x = Z_corr.data() + size_t(members.cells[i]) * d;
                    for (unsigned a = 0; a < d; ++a) sum[a] += x[a];
                }
                std::memcpy(out, sum, d * sizeof(float));
            });

            std::vector<unsigned> dead, live;
            for (unsigned g = 0; g < K; ++g) {
                counts[g] = members.offsets[g + 1] - members.offsets[g];
                float* nm = new_means.data() + size_t(g) * d;
                if (counts[g] > 0) {
                    last_cell[g] = members.cells[members.offsets[g + 1] - 1];
                    const float* sm = sums.data() + size_t(g) * d;
                    const float cf = float(counts[g]);
                    for (unsigned a = 0; a < d; ++a) nm[a] = sm[a] / cf;
                } else {
                    std::memset(nm, 0, d * sizeof(float));
                    dead.push_back(g);
                }
            }
            if (!dead.empty()) {
                for (unsigned g = K; g-- > 0;) if (counts[g] >= 2) live.push_back(g);
                size_t used_live = 0;
                for (unsigned dg : dead) {
                    unsigned prop = (used_live < live.size()) ? last_cell[live[used_live++]] : unsigned(rng() % N);
                    std::memcpy(new_means.data() + size_t(dg) * d, Z_corr.data() + size_t(prop) * d, d * sizeof(float));
                }
            }
            std::memcpy(Y.data(), new_means.data(), size_t(d) * K * sizeof(float));
        }
        if (profile_enabled) t_km_lloyd += now_s() - tl;
    }

    void assign_without_diversity(const char* stage) {
        double ts = profile_enabled ? now_s() : 0.0;
        AlignedBuf<float> Y_t_pad;
        Y_t_pad.zeros(size_t(d) * K_pad);
        for (unsigned k = 0; k < K; ++k) {
            const float* yk = Y.data() + size_t(k) * d;
            for (unsigned a = 0; a < d; ++a) Y_t_pad[size_t(a) * K_pad + k] = yk[a];
        }
        const size_t nt = n_chunks(N);
        std::vector<unsigned char> flags(nt, 0);
        parallel_tasks(nt, size_t(N) * K * (d + 8), [&](size_t t, unsigned) {
            const unsigned j0 = unsigned(t) * kCellsPerTask;
            const unsigned j1 = std::min(N, j0 + kCellsPerTask);
#if HARMONY_X86_64
            if (simd == SimdLevel::Avx512) {
                flags[t] = assign_no_div_chunk_avx512(Z_corr.data(), d, Y_t_pad.data(), sigma_pad.data(),
                                                      K, K_pad, j0, j1, dist_mat.data(), R.data());
            } else if (simd == SimdLevel::Avx2) {
                flags[t] = assign_no_div_chunk_avx2(Z_corr.data(), d, Y_t_pad.data(), sigma_pad.data(),
                                                    K, K_pad, j0, j1, dist_mat.data(), R.data());
            } else
#endif
            {
                flags[t] = assign_no_div_chunk_scalar(Z_corr.data(), d, Y_t_pad.data(), sigma_pad.data(),
                                                      K, K_pad, j0, j1, dist_mat.data(), R.data());
            }
        });
        for (unsigned char f : flags)
            if (f & kBadNormalizer) numerical_error(stage, "assignment normalizers must be finite and positive");
        if (profile_enabled) t_assign += now_s() - ts;
    }

    [[noreturn]] void numerical_error(const char* stage, const char* invariant) const {
        std::ostringstream oss;
        oss << "Harmony numerical error during " << stage << ": " << invariant << " (sigma=[";
        for (unsigned i = 0; i < K; ++i) { if (i > 0) oss << ", "; oss << sigma_pad[i]; }
        oss << "], theta=[";
        for (unsigned i = 0; i < B; ++i) { if (i > 0) oss << ", "; oss << theta[i]; }
        oss << "], block_size=" << block_size << ", K=" << K << ", N=" << N << ")";
        throw std::runtime_error(oss.str());
    }

    void rebuild_O_E() {
        double ts = profile_enabled ? now_s() : 0.0;
        const size_t nt = n_chunks(N);
        AlignedBuf<float> task_sums(size_t(K) * nt);
        ThreadScratch<float> scratch(n_threads, K);
        parallel_tasks(nt, size_t(N) * K, [&](size_t t, unsigned tid) {
            const unsigned j0 = unsigned(t) * kCellsPerTask;
            const unsigned j1 = std::min(N, j0 + kCellsPerTask);
            float* acc = scratch.get(tid);
            std::memset(acc, 0, K * sizeof(float));
            for (unsigned j = j0; j < j1; ++j) {
                const float* r = R.data() + size_t(j) * K;
                for (unsigned k = 0; k < K; ++k) acc[k] += r[k];
            }
            std::memcpy(task_sums.data() + t * size_t(K), acc, K * sizeof(float));
        });
        std::vector<float> totals(K, 0.0f);
        for (size_t t = 0; t < nt; ++t) {
            const float* tptr = task_sums.data() + t * size_t(K);
            for (unsigned k = 0; k < K; ++k) totals[k] += tptr[k];
        }
        for (unsigned b = 0; b < B; ++b) {
            float* eb = E.data() + size_t(b) * K;
            const float pb = Pr_b[b];
            for (unsigned k = 0; k < K; ++k) eb[k] = totals[k] * pb;
        }
        AlignedBuf<float> sums;
        sum_runs_f32(R.data(), K, batch_groups.cells, batch_groups.runs, 0, batch_groups.runs.size(), sums);
        std::memset(O.data(), 0, size_t(K) * B * sizeof(float));
        for (size_t r = 0; r < batch_groups.runs.size(); ++r) {
            float* ob = O.data() + size_t(batch_groups.runs[r].group) * K;
            const float* sr = sums.data() + r * size_t(K);
            for (unsigned k = 0; k < K; ++k) ob[k] += sr[k];
        }
        if (profile_enabled) t_oe += now_s() - ts;
    }

    void record_objective(double kmeans_error, double entropy) {
        const float norm_const = 2000.0f / static_cast<float>(N);
        double cross_entropy = 0.0;
        for (unsigned b = 0; b < B; ++b) {
            const float* eb = E.data() + size_t(b) * K;
            const float* ob = O.data() + size_t(b) * K;
            const float tb = theta[b];
            for (unsigned k = 0; k < K; ++k) {
                const float e = eb[k], o = ob[k];
                float term = std::log((o + e + 1.0f) / (2.0f * e + 1.0f)) * tb * sigma_pad[k] * o;
                cross_entropy += term;
            }
        }
        float total_obj = (float(kmeans_error) + float(entropy) + float(cross_entropy)) * norm_const;
        if (!std::isfinite(total_obj)) throw std::runtime_error("Harmony numerical error: nonfinite objective");
        objective_kmeans.push_back(total_obj);
    }

    void compute_objective() {
        double ts = profile_enabled ? now_s() : 0.0;
        const size_t nt = n_chunks(N);
        std::vector<double> errors(nt), entropies(nt);
        parallel_tasks(nt, size_t(N) * K * 8, [&](size_t t, unsigned) {
            const unsigned j0 = unsigned(t) * kCellsPerTask;
            const unsigned j1 = std::min(N, j0 + kCellsPerTask);
#if HARMONY_X86_64
            if (simd == SimdLevel::Avx512) {
                compute_obj_chunk_avx512(R.data(), dist_mat.data(), sigma_pad.data(), K, j0, j1, &errors[t], &entropies[t]);
                return;
            }
#endif
            double err = 0.0, ent = 0.0;
            for (unsigned j = j0; j < j1; ++j) {
                const float* r = R.data() + size_t(j) * K;
                const float* dm = dist_mat.data() + size_t(j) * K;
                for (unsigned k = 0; k < K; ++k) {
                    err += double(r[k]) * dm[k];
                    if (r[k] > 0.0f) ent += double(sigma_pad[k]) * (r[k] * std::log(r[k]));
                }
            }
            errors[t] = err; entropies[t] = ent;
        });
        double ke = 0.0, ent = 0.0;
        for (size_t t = 0; t < nt; ++t) { ke += errors[t]; ent += entropies[t]; }
        record_objective(ke, ent);
        if (profile_enabled) t_obj += now_s() - ts;
    }

    size_t group_block(const unsigned* cells, unsigned n_cells) {
        const unsigned n_cov = n_covariates;
        block_cells.resize(size_t(n_cells) * n_cov);
        block_batches.resize(size_t(n_cells) * n_cov);
        if (n_cov == 1) {
            for (unsigned i = 0; i < n_cells; ++i) block_batches[i] = cell_batches[cells[i]];
        } else {
            for (unsigned i = 0; i < n_cells; ++i) {
                const unsigned* ba = &cell_batches[size_t(cells[i]) * n_cov];
                for (unsigned c = 0; c < n_cov; ++c) block_batches[size_t(c) * n_cells + i] = ba[c];
            }
        }
        block_runs.clear();
        block_counts.assign(B, 0);
        size_t n_lead_runs = 0;
        for (unsigned c = 0; c < n_cov; ++c) {
            const unsigned first = (c == 0 ? 0 : covariate_bounds[c - 1]);
            const unsigned last = covariate_bounds[c];
            const unsigned* ba = &block_batches[size_t(c) * n_cells];
            for (unsigned i = 0; i < n_cells; ++i) block_counts[ba[i]]++;
            unsigned pos = c * n_cells;
            for (unsigned b = first; b < last; ++b) {
                const unsigned cnt = block_counts[b];
                block_counts[b] = pos;
                append_runs(block_runs, b, pos, pos + cnt);
                pos += cnt;
            }
            for (unsigned i = 0; i < n_cells; ++i) block_cells[block_counts[ba[i]]++] = cells[i];
            if (c == 0) n_lead_runs = block_runs.size();
        }
        return n_lead_runs;
    }

    void compute_log_diversity() {
        parallel_tasks(B, size_t(K) * B * 16, [&](size_t b, unsigned) {
            const float* eb = E.data() + b * size_t(K);
            const float* ob = O.data() + b * size_t(K);
            float* out = log_div.data() + b * size_t(K_pad);
            const float w = theta[b];
            for (unsigned k = 0; k < K; ++k)
                out[k] = (std::log(2.0f * eb[k] + 1.0f) - std::log(ob[k] + eb[k] + 1.0f)) * w;
            for (unsigned k = K; k < K_pad; ++k) out[k] = 0.0f;
        });
    }

    void update_R() {
        std::vector<unsigned> indices;
        if (next_order_pending) {
            next_shuffle.wait();
            indices.swap(next_order);
            next_order_pending = false;
        } else {
            indices.resize(N);
            std::iota(indices.begin(), indices.end(), 0);
            std::shuffle(indices.begin(), indices.end(), rng);
        }
        if (n_threads > 1 && N >= 65536) {
            next_order.resize(N);
            next_order_pending = next_shuffle.try_start([this] {
                std::iota(next_order.begin(), next_order.end(), 0);
                std::shuffle(next_order.begin(), next_order.end(), rng);
            });
        }

        unsigned n_blocks = static_cast<unsigned>(std::ceil(1.0 / block_size));
        unsigned cells_per_block = std::max(1u, static_cast<unsigned>(N * block_size));
        update_error = 0.0; update_entropy = 0.0; update_flags = 0;
        std::vector<float> totals(K);
        ThreadScratch<float> reassign_scratch(n_threads, 2 * K_pad);

        for (unsigned bi = 0; bi < n_blocks; ++bi) {
            unsigned idx_min = bi * cells_per_block;
            unsigned idx_max = ((bi + 1) * cells_per_block) - 1;
            if (bi == n_blocks - 1) idx_max = N - 1;
            if (idx_min >= N) break;

            double tg = profile_enabled ? now_s() : 0.0;
            const size_t n_lead_runs = group_block(indices.data() + idx_min, idx_max - idx_min + 1);
            const size_t n_runs = block_runs.size();
            if (run_sums.size() < size_t(K) * n_runs) run_sums.resize(size_t(K) * n_runs);
            run_error.resize(n_lead_runs);
            run_entropy.resize(n_lead_runs);
            run_flags.resize(n_lead_runs);
            if (profile_enabled) t_upd_group += now_s() - tg;

            double tsm = profile_enabled ? now_s() : 0.0;
            sum_runs_f32(R.data(), K, block_cells, block_runs, 0, n_runs, run_sums);
            std::fill(totals.begin(), totals.end(), 0.0f);
            for (size_t r = 0; r < n_runs; ++r) {
                const float* sr = run_sums.data() + r * size_t(K);
                float* ob = O.data() + size_t(block_runs[r].group) * K;
                for (unsigned k = 0; k < K; ++k) ob[k] -= sr[k];
                if (r < n_lead_runs) for (unsigned k = 0; k < K; ++k) totals[k] += sr[k];
            }
            for (unsigned b = 0; b < B; ++b) {
                float* eb = E.data() + size_t(b) * K;
                const float pb = Pr_b[b];
                for (unsigned k = 0; k < K; ++k) eb[k] -= totals[k] * pb;
            }
            if (profile_enabled) t_upd_sum += now_s() - tsm;

            double tr = profile_enabled ? now_s() : 0.0;
            compute_log_diversity();
            size_t block_n_cells = idx_max - idx_min + 1;
            parallel_tasks(n_lead_runs, block_n_cells * K * 8, [&](size_t r, unsigned tid) {
                const CellRun& run = block_runs[r];
                float* sc = reassign_scratch.get(tid);
#if HARMONY_X86_64
                if (simd == SimdLevel::Avx512) {
                    reassign_run_avx512(block_cells.data(), run.begin, run.end,
                                        dist_mat.data(), R.data(), sigma_pad.data(),
                                        uniform_sigma, log_div.data(), K, K_pad, run.group, n_covariates,
                                        cell_batches.data(), run_sums.data() + r * size_t(K),
                                        &run_error[r], &run_entropy[r], &run_flags[r], sc);
                } else if (simd == SimdLevel::Avx2) {
                    reassign_run_avx2(block_cells.data(), run.begin, run.end,
                                      dist_mat.data(), R.data(), sigma_pad.data(),
                                      log_div.data(), K, K_pad, run.group, n_covariates, cell_batches.data(),
                                      run_sums.data() + r * size_t(K), &run_error[r], &run_entropy[r], &run_flags[r], sc);
                } else
#endif
                {
                    reassign_run_scalar(block_cells.data(), run.begin, run.end,
                                        dist_mat.data(), R.data(), sigma_pad.data(),
                                        log_div.data(), K, K_pad, run.group, n_covariates, cell_batches.data(),
                                        run_sums.data() + r * size_t(K), &run_error[r], &run_entropy[r], &run_flags[r], sc);
                }
            });
            for (size_t r = 0; r < n_lead_runs; ++r)
                if (run_flags[r] & kBadNormalizer)
                    numerical_error("assignment update", "assignment normalizers must be finite and positive");
            if (profile_enabled) t_upd_reassign += now_s() - tr;

            double tsm2 = profile_enabled ? now_s() : 0.0;
            if (n_lead_runs < n_runs)
                sum_runs_f32(R.data(), K, block_cells, block_runs, n_lead_runs, n_runs, run_sums);
            std::fill(totals.begin(), totals.end(), 0.0f);
            for (size_t r = 0; r < n_runs; ++r) {
                const float* sr = run_sums.data() + r * size_t(K);
                float* ob = O.data() + size_t(block_runs[r].group) * K;
                for (unsigned k = 0; k < K; ++k) ob[k] += sr[k];
                if (r < n_lead_runs) for (unsigned k = 0; k < K; ++k) totals[k] += sr[k];
            }
            for (unsigned b = 0; b < B; ++b) {
                float* eb = E.data() + size_t(b) * K;
                const float pb = Pr_b[b];
                for (unsigned k = 0; k < K; ++k) eb[k] += totals[k] * pb;
            }
            for (size_t r = 0; r < n_lead_runs; ++r) {
                update_error += run_error[r];
                update_entropy += run_entropy[r];
                update_flags |= run_flags[r];
            }
            if (profile_enabled) t_upd_sum += now_s() - tsm2;
        }
    }

    bool check_convergence(int i_type) const {
        if (i_type == 0) {
            if (objective_kmeans.size() <= size_t(window_size + 1)) return false;
            float obj_old = 0.0f, obj_new = 0.0f;
            size_t n = objective_kmeans.size();
            for (int i = 0; i < window_size; ++i) {
                obj_old += objective_kmeans[n - 2 - i];
                obj_new += objective_kmeans[n - 1 - i];
            }
            return std::abs(obj_old - obj_new) / std::abs(obj_old) < epsilon_kmeans;
        }
        if (objective_harmony.size() < 2) return false;
        return objective_converged(objective_harmony[objective_harmony.size() - 2],
                                   objective_harmony[objective_harmony.size() - 1], epsilon_harmony);
    }

    void batch_coordinate_sums(std::vector<AlignedBuf<double>>& RZ, const std::vector<char>& used) const {
        const unsigned K_pad_d = pad8(K);
        const size_t sum_size = size_t(K_pad_d) * (d + 1);
        AlignedBuf<double> partials(sum_size * n_ridge_partials);
        for (unsigned b = 0; b < B; ++b) if (used[b]) RZ[b].resize(sum_size);
        ThreadScratch<double> scratch(n_threads, sum_size + 8 * size_t(K_pad_d));
        parallel_tasks(ridge_runs.size(), size_t(N) * n_covariates * sum_size, [&](size_t r, unsigned tid) {
            const CellRun& run = ridge_runs[r];
            if (!used[run.group]) return;
            double* acc = scratch.get(tid);
            double* totals = acc + size_t(K_pad_d) * d;
            double* r_cells = acc + sum_size;
            std::memset(acc, 0, sum_size * sizeof(double));
            const float* z[8];
            unsigned t = run.begin;
#if HARMONY_X86_64
            if (simd == SimdLevel::Avx512) {
                for (; t + 8 <= run.end; t += 8) {
                    if (t + 16 <= run.end) {
                        for (unsigned p = 8; p < 12; ++p) {
                            const unsigned jp = batch_groups.cells[t + p];
                            prefetch_vec_f32(R.data() + size_t(jp) * K, K);
                            prefetch_vec_f32(Z_orig.data() + size_t(jp) * d, d);
                        }
                    }
                    for (unsigned c = 0; c < 8; ++c) {
                        double* rc = r_cells + size_t(c) * K_pad_d;
                        const unsigned j = batch_groups.cells[t + c];
                        const float* rj = R.data() + size_t(j) * K;
                        z[c] = Z_orig.data() + size_t(j) * d;
                        for (unsigned k = 0; k < K; ++k) {
                            double v = static_cast<double>(rj[k]);
                            rc[k] = v; totals[k] += v;
                        }
                        for (unsigned k = K; k < K_pad_d; ++k) rc[k] = 0.0;
                    }
                    add_outer_products8_avx512(acc, K_pad_d, d, r_cells, z);
                }
            }
#endif
            for (; t < run.end; t += 4) {
                for (unsigned c = 0; c < 4; ++c) {
                    double* rc = r_cells + size_t(c) * K_pad_d;
                    if (t + c >= run.end) {
                        z[c] = z[0];
                        std::memset(rc, 0, K_pad_d * sizeof(double));
                        continue;
                    }
                    const unsigned j = batch_groups.cells[t + c];
                    const float* rj = R.data() + size_t(j) * K;
                    z[c] = Z_orig.data() + size_t(j) * d;
                    for (unsigned k = 0; k < K; ++k) {
                        double v = static_cast<double>(rj[k]);
                        rc[k] = v; totals[k] += v;
                    }
                    for (unsigned k = K; k < K_pad_d; ++k) rc[k] = 0.0;
                }
#if HARMONY_X86_64
                if (simd == SimdLevel::Avx512) add_outer_products_avx512(acc, K_pad_d, d, r_cells, z);
                else if (simd == SimdLevel::Avx2) add_outer_products_avx2(acc, K_pad_d, d, r_cells, z);
                else
#endif
                    add_outer_products_scalar(acc, K_pad_d, d, r_cells, z);
            }
            double* out = (ridge_partial[r] < 0) ? RZ[run.group].data() : (partials.data() + size_t(ridge_partial[r]) * sum_size);
            std::memcpy(out, acc, sum_size * sizeof(double));
        });
        std::vector<char> started(B, 0);
        for (size_t r = 0; r < ridge_runs.size(); ++r) {
            const unsigned b = ridge_runs[r].group;
            if (ridge_partial[r] < 0 || !used[b]) continue;
            const double* part = partials.data() + size_t(ridge_partial[r]) * sum_size;
            double* sum = RZ[b].data();
            if (!started[b]) std::memcpy(sum, part, sum_size * sizeof(double));
            else for (size_t i = 0; i < sum_size; ++i) sum[i] += part[i];
            started[b] = 1;
        }
    }

    void multi_covariate_totals(const std::vector<unsigned char>& kept, AlignedBuf<double>& z_all, std::vector<double>& cov_sum) const {
        const unsigned K_pad_d = pad8(K);
        const size_t sum_size = size_t(K_pad_d) * d;
        const unsigned task_cells = std::max<unsigned>(kCellsPerTask, (N + 1023u) / 1024u);
        const size_t nt = (size_t(N) + task_cells - 1) / task_cells;
        AlignedBuf<double> partials((sum_size + K_pad_d) * nt);
        ThreadScratch<double> scratch(n_threads, sum_size + 5 * size_t(K_pad_d));
        parallel_tasks(nt, size_t(N) * K * (d + n_covariates), [&](size_t t, unsigned tid) {
            const unsigned j0 = unsigned(t) * task_cells;
            const unsigned j1 = std::min(N, j0 + task_cells);
            double* acc = scratch.get(tid);
            double* totals = acc + sum_size;
            double* masked = totals + K_pad_d;
            std::memset(acc, 0, (sum_size + K_pad_d) * sizeof(double));
            const float* z[4];
            for (unsigned j = j0; j < j1; j += 4) {
                for (unsigned c = 0; c < 4; ++c) {
                    double* mc = masked + size_t(c) * K_pad_d;
                    z[c] = Z_orig.data() + size_t(j) * d;
                    if (j + c >= j1) { std::memset(mc, 0, K_pad_d * sizeof(double)); continue; }
                    const unsigned* ba = &cell_batches[size_t(j + c) * n_covariates];
                    const float* rj = R.data() + size_t(j + c) * K;
                    z[c] = Z_orig.data() + size_t(j + c) * d;
                    for (unsigned k = 0; k < K; ++k) {
                        unsigned char any = 0;
                        for (unsigned cv = 0; cv < n_covariates; ++cv) any |= kept[size_t(ba[cv]) * K + k];
                        mc[k] = any ? static_cast<double>(rj[k]) : 0.0;
                        totals[k] += mc[k];
                    }
                    for (unsigned k = K; k < K_pad_d; ++k) mc[k] = 0.0;
                }
#if HARMONY_X86_64
                if (simd == SimdLevel::Avx512) add_outer_products_avx512(acc, K_pad_d, d, masked, z);
                else if (simd == SimdLevel::Avx2) add_outer_products_avx2(acc, K_pad_d, d, masked, z);
                else
#endif
                    add_outer_products_scalar(acc, K_pad_d, d, masked, z);
            }
            std::memcpy(partials.data() + t * (sum_size + K_pad_d), acc, (sum_size + K_pad_d) * sizeof(double));
        });
        z_all.zeros(sum_size);
        cov_sum.assign(K, 0.0);
        for (size_t t = 0; t < nt; ++t) {
            const double* part = partials.data() + t * (sum_size + K_pad_d);
            for (size_t i = 0; i < sum_size; ++i) z_all[i] += part[i];
            for (unsigned k = 0; k < K; ++k) cov_sum[k] += part[sum_size + k];
        }
    }

    void solve_ridge_cluster(unsigned k, unsigned diag_cov, const std::vector<unsigned>& keep,
                             const std::vector<AlignedBuf<double>>& RZ, const AlignedBuf<double>& z_all,
                             const std::vector<double>& cov_sum, const std::vector<AlignedBuf<double>>& pair_sums,
                             RidgeWorkspace& ws, std::vector<AlignedBuf<float>>& M) {
        const unsigned K_pad_d = pad8(K);
        const unsigned n_keep = unsigned(keep.size());
        auto penalty = [&](unsigned b) -> double {
            return static_cast<double>(lambda_estimation ? alpha * E[size_t(b) * K + k] : lambda[b + 1]);
        };
        const double intercept_penalty = (!lambda_estimation && n_keep == B) ? double(lambda[0]) : 0.0;
        unsigned n = 1, m = 0;
        for (unsigned b : keep) {
            if (batch_covariate[b] == diag_cov) ws.diag_slot[b] = int(m++);
            else ws.dense_slot[b] = int(n++);
        }
        double *S = ws.S, *C = ws.C, *D = ws.D, *rhs_dense = ws.rhs_dense, *rhs_diag = ws.rhs_diag;
        std::memset(S, 0, size_t(n) * n * sizeof(double));
        std::memset(C, 0, size_t(n) * m * sizeof(double));
        std::memset(rhs_dense, 0, d * sizeof(double));

        double total = 0.0;
        for (unsigned b : keep) {
            const double* rzb = RZ[b].data();
            const double o = rzb[size_t(d) * K_pad_d + k];
            total += o;
            double* rhs;
            if (ws.diag_slot[b] >= 0) {
                const unsigned j = unsigned(ws.diag_slot[b]);
                C[size_t(j) * n] = o; D[j] = o + penalty(b);
                rhs = rhs_diag + size_t(j) * d;
            } else {
                const unsigned x = unsigned(ws.dense_slot[b]);
                S[x] = o; S[size_t(x) * n] = o; S[size_t(x) * n + x] = o + penalty(b);
                rhs = rhs_dense + size_t(x) * d;
            }
            for (unsigned i = 0; i < d; ++i) rhs[i] = rzb[size_t(i) * K_pad_d + k];
        }
        if (n_covariates > 1) {
            S[0] = cov_sum[k];
            for (unsigned i = 0; i < d; ++i) rhs_dense[i] = z_all[size_t(i) * K_pad_d + k];
            for (size_t p = 0; p < covariate_pairs.size(); ++p) {
                const CovariatePair& pair = covariate_pairs[p];
                for (size_t q = 0; q < pair.batch_a.size(); ++q) {
                    const unsigned a = pair.batch_a[q], b = pair.batch_b[q];
                    const bool ad = ws.dense_slot[a] > 0, bd = ws.dense_slot[b] > 0;
                    if (!(ad || ws.diag_slot[a] >= 0) || !(bd || ws.diag_slot[b] >= 0)) continue;
                    const double ov = pair_sums[p][q * size_t(K) + k];
                    if (ad && bd) {
                        S[size_t(ws.dense_slot[a]) * n + ws.dense_slot[b]] += ov;
                        S[size_t(ws.dense_slot[b]) * n + ws.dense_slot[a]] += ov;
                    } else if (ad) C[size_t(ws.diag_slot[b]) * n + ws.dense_slot[a]] += ov;
                    else if (bd) C[size_t(ws.diag_slot[a]) * n + ws.dense_slot[b]] += ov;
                }
            }
        } else {
            S[0] = total;
            for (unsigned b : keep) {
                const double* rzb = RZ[b].data();
                for (unsigned i = 0; i < d; ++i) rhs_dense[i] += rzb[size_t(i) * K_pad_d + k];
            }
        }
        S[0] += intercept_penalty;
        double largest_diag = 0.0;
        for (unsigned x = 0; x < n; ++x) largest_diag = std::max(largest_diag, S[size_t(x) * n + x]);

        for (unsigned j = 0; j < m; ++j) {
            const double* c = C + size_t(j) * n;
            const double* rj = rhs_diag + size_t(j) * d;
            for (unsigned x = 0; x < n; ++x) {
                if (c[x] == 0.0) continue;
                const double sc = c[x] / D[j];
                double* sx = S + size_t(x) * n;
                for (unsigned y = x; y < n; ++y) sx[y] -= sc * c[y];
                double* rx = rhs_dense + size_t(x) * d;
                for (unsigned i = 0; i < d; ++i) rx[i] -= sc * rj[i];
            }
        }
        const double min_pivot = 1e-10 * largest_diag;
        for (unsigned c = 0; c < n; ++c) {
            double* col = S + size_t(c) * n;
            if (!(col[c] > min_pivot))
                throw std::runtime_error("Harmony numerical error during ridge correction: ridge system is singular; lamb (or alpha) is zero or too small");
            col[c] = std::sqrt(col[c]);
            for (unsigned r = c + 1; r < n; ++r) col[r] /= col[c];
            for (unsigned c2 = c + 1; c2 < n; ++c2) {
                const double f = col[c2];
                if (f == 0.0) continue;
                double* col2 = S + size_t(c2) * n;
                for (unsigned r = c2; r < n; ++r) col2[r] -= f * col[r];
            }
        }
        for (unsigned c = 0; c < n; ++c) {
            const double* col = S + size_t(c) * n;
            double* bc = rhs_dense + size_t(c) * d;
            for (unsigned i = 0; i < d; ++i) bc[i] /= col[c];
            for (unsigned r = c + 1; r < n; ++r) {
                if (col[r] == 0.0) continue;
                double* br = rhs_dense + size_t(r) * d;
                for (unsigned i = 0; i < d; ++i) br[i] -= col[r] * bc[i];
            }
        }
        for (unsigned c = n; c-- > 0;) {
            const double* col = S + size_t(c) * n;
            double* bc = rhs_dense + size_t(c) * d;
            for (unsigned r = c + 1; r < n; ++r) {
                if (col[r] == 0.0) continue;
                const double* wr = rhs_dense + size_t(r) * d;
                for (unsigned i = 0; i < d; ++i) bc[i] -= col[r] * wr[i];
            }
            for (unsigned i = 0; i < d; ++i) bc[i] /= col[c];
        }
        float* centroid = Y.data() + size_t(k) * d;
        for (unsigned i = 0; i < d; ++i) centroid[i] = static_cast<float>(rhs_dense[i]);
        double* w = ws.column;
        for (unsigned b : keep) {
            float* out = M[b].data() + size_t(k) * d;
            if (ws.diag_slot[b] >= 0) {
                const unsigned j = unsigned(ws.diag_slot[b]);
                const double* c = C + size_t(j) * n;
                const double* rj = rhs_diag + size_t(j) * d;
                for (unsigned i = 0; i < d; ++i) w[i] = rj[i];
                for (unsigned x = 0; x < n; ++x) {
                    if (c[x] == 0.0) continue;
                    const double* wx = rhs_dense + size_t(x) * d;
                    for (unsigned i = 0; i < d; ++i) w[i] -= c[x] * wx[i];
                }
                for (unsigned i = 0; i < d; ++i) out[i] = static_cast<float>(w[i] / D[j]);
            } else {
                const double* wx = rhs_dense + size_t(ws.dense_slot[b]) * d;
                for (unsigned i = 0; i < d; ++i) out[i] = static_cast<float>(wx[i]);
            }
            ws.dense_slot[b] = -1;
            ws.diag_slot[b] = -1;
        }
    }

    void apply_corrections(const std::vector<AlignedBuf<float>>& M) {
        const unsigned d_pad = pad16(d);
        const size_t combined_size = size_t(d_pad) * K;
        ThreadScratch<float> scratch(n_threads, combined_size);
        parallel_tasks(n_chunks(N), size_t(N) * K * d, [&](size_t t, unsigned tid) {
            const unsigned i0 = unsigned(t) * kCellsPerTask;
            const unsigned i1 = std::min(N, i0 + kCellsPerTask);
            float* combined = scratch.get(tid);
            unsigned i = i0;
            while (i < i1) {
                const unsigned j_first = cells_by_combination[i];
                const unsigned* comb = &cell_batches[size_t(j_first) * n_covariates];
                unsigned i_end = i + 1;
                while (i_end < i1) {
                    const unsigned* bn = &cell_batches[size_t(cells_by_combination[i_end]) * n_covariates];
                    if (!std::equal(comb, comb + n_covariates, bn)) break;
                    ++i_end;
                }
                bool corrected = false;
                std::memset(combined, 0, combined_size * sizeof(float));
                for (unsigned c = 0; c < n_covariates; ++c) {
                    const auto& mb = M[comb[c]];
                    if (mb.size() == 0) continue;
                    corrected = true;
                    for (unsigned k = 0; k < K; ++k) {
                        const float* from = mb.data() + size_t(k) * d;
                        float* to = combined + size_t(k) * d_pad;
                        for (unsigned a = 0; a < d; ++a) to[a] += from[a];
                    }
                }
                if (!corrected) {
                    for (unsigned u = i; u < i_end; ++u) {
                        const unsigned j = cells_by_combination[u];
                        std::memcpy(Z_corr.data() + size_t(j) * d, Z_orig.data() + size_t(j) * d, d * sizeof(float));
                    }
                } else {
#if HARMONY_X86_64
                    if (simd == SimdLevel::Avx512)
                        apply_corr_run_avx512(cells_by_combination.data(), i, i_end, combined, K, d, d_pad, R.data(), Z_orig.data(), Z_corr.data());
                    else if (simd == SimdLevel::Avx2)
                        apply_corr_run_avx2(cells_by_combination.data(), i, i_end, combined, K, d, d_pad, R.data(), Z_orig.data(), Z_corr.data());
                    else
#endif
                        apply_corr_run_scalar(cells_by_combination.data(), i, i_end, combined, K, d, d_pad, R.data(), Z_orig.data(), Z_corr.data());
                }
                i = i_end;
            }
        });
    }

    void moe_correct_ridge() {
        double ts = profile_enabled ? now_s() : 0.0;
        std::vector<std::vector<unsigned>> keeps(K);
        std::vector<char> active(K, 0);
        for (unsigned k = 0; k < K; ++k) {
            std::vector<unsigned> cov_levels(B_vec.size(), 0);
            for (unsigned b = 0, cc = 0; b < B; ++b) {
                if (cc < covariate_bounds.size() && !(b < covariate_bounds[cc])) cc++;
                if (O[size_t(b) * K + k] / batch_sizes[b] > batch_proportion_cutoff) cov_levels[cc]++;
            }
            unsigned act_cov = 0;
            for (auto l : cov_levels) if (l > 1) act_cov++;
            for (unsigned b = 0, cc = 0; b < B; ++b) {
                if (cc < covariate_bounds.size() && !(b < covariate_bounds[cc])) cc++;
                if (O[size_t(b) * K + k] / batch_sizes[b] > batch_proportion_cutoff && cov_levels[cc] > 1)
                    keeps[k].push_back(b);
            }
            active[k] = act_cov > 0;
        }
        std::vector<char> used(B, 0);
        for (unsigned k = 0; k < K; ++k) if (active[k]) for (unsigned b : keeps[k]) used[b] = 1;
        std::vector<AlignedBuf<double>> RZ(B);
        batch_coordinate_sums(RZ, used);

        AlignedBuf<double> z_all;
        std::vector<double> cov_sum;
        std::vector<AlignedBuf<double>> pair_sums(covariate_pairs.size());
        if (n_covariates > 1) {
            std::vector<unsigned char> kept(size_t(K) * B, 0);
            for (unsigned k = 0; k < K; ++k) if (active[k]) for (unsigned b : keeps[k]) kept[size_t(b) * K + k] = 1;
            multi_covariate_totals(kept, z_all, cov_sum);
            AlignedBuf<double> sums;
            for (size_t p = 0; p < covariate_pairs.size(); ++p) {
                const CellGroups& grp = covariate_pairs[p].groups;
                sum_runs_f64(R.data(), K, grp.cells, grp.runs, 0, grp.runs.size(), sums);
                pair_sums[p].zeros(size_t(K) * covariate_pairs[p].batch_a.size());
                for (size_t r = 0; r < grp.runs.size(); ++r) {
                    double* dst = pair_sums[p].data() + size_t(grp.runs[r].group) * K;
                    const double* src = sums.data() + r * size_t(K);
                    for (unsigned k = 0; k < K; ++k) dst[k] += src[k];
                }
            }
        }
        if (profile_enabled) t_ridge_sums += now_s() - ts;

        double tsv = profile_enabled ? now_s() : 0.0;
        std::vector<unsigned> diag_cov(K, 0);
        unsigned max_dense = 1, max_diag = 0;
        size_t work = 0;
        for (unsigned k = 0; k < K; ++k) {
            if (!active[k]) continue;
            std::vector<unsigned> kpc(n_covariates, 0);
            for (unsigned b : keeps[k]) kpc[batch_covariate[b]]++;
            unsigned c = unsigned(std::max_element(kpc.begin(), kpc.end()) - kpc.begin());
            size_t nd = kpc[c], n_dn = 1 + keeps[k].size() - nd;
            diag_cov[k] = c;
            max_dense = std::max<unsigned>(max_dense, unsigned(n_dn));
            max_diag = std::max<unsigned>(max_diag, unsigned(nd));
            work += n_dn * (n_dn + nd + d) * (n_dn + d) + nd * d;
        }
        std::vector<AlignedBuf<float>> M(B);
        for (unsigned b = 0; b < B; ++b) if (used[b]) M[b].zeros(size_t(d) * K);

        std::vector<RidgeWorkspace> workspaces;
        workspaces.reserve(n_threads);
        for (unsigned t = 0; t < n_threads; ++t) workspaces.emplace_back(max_dense, max_diag, d, B);

        std::string err_msg;
        std::mutex err_mtx;
        parallel_tasks(K, work, [&](size_t k, unsigned tid) {
            if (!active[k]) return;
            try {
                solve_ridge_cluster(unsigned(k), diag_cov[k], keeps[k], RZ, z_all, cov_sum, pair_sums, workspaces[tid], M);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (err_msg.empty()) err_msg = e.what();
            }
        });
        if (!err_msg.empty()) throw std::runtime_error(err_msg);
        if (profile_enabled) t_ridge_solve += now_s() - tsv;

        double ta = profile_enabled ? now_s() : 0.0;
        apply_corrections(M);
        normalise_columns(Y.data(), d, K);
        if (profile_enabled) t_ridge_apply += now_s() - ta;
    }

    void run(
        const void* Z_in, int is_f32, unsigned N_in, unsigned d_in,
        const int64_t* batch_of_cell, unsigned n_cov_in,
        const double* Pr_b_in, const double* sigma_in, const double* theta_in,
        const double* lambda_in, int lambda_len, double alpha_in,
        int max_ih, int max_ik, double eps_k, double eps_h,
        unsigned K_in, double bsize, const int* B_vec_in,
        double bpc, int verbose, int (*log_cb)(const char*), int seed, int ncores_in
    ) {
        N = N_in; d = d_in; K = K_in; K_pad = pad16(K); n_covariates = n_cov_in;
        max_iter_harmony = max_ih; max_iter_kmeans = max_ik; window_size = 3;
        epsilon_kmeans = float(eps_k); epsilon_harmony = float(eps_h);
        block_size = float(bsize); alpha = float(alpha_in); batch_proportion_cutoff = float(bpc);
        n_threads = ncores_in > 0 ? unsigned(ncores_in) : 1u;
        simd = detect_simd_level();
        profile_enabled = (std::getenv("HARMONY_PROFILE") != nullptr && std::getenv("HARMONY_PROFILE")[0] == '1');
        rng.seed(seed);

        // Create pool for the duration of run() only; RAII guard joins all workers and
        // background shuffle thread on every exit path (including exceptions) so fork() is safe.
        pool = (n_threads > 1) ? std::make_unique<ThreadPool>(n_threads) : nullptr;
        if (pool) n_threads = pool->size();
        struct ThreadCleanupGuard {
            FastHarmony* self;
            ~ThreadCleanupGuard() {
                self->next_shuffle.wait();
                self->pool.reset();
            }
        } thread_cleanup_guard{this};

        B_vec.assign(B_vec_in, B_vec_in + n_covariates);
        B = 0; for (int v : B_vec) B += unsigned(v);
        if (K < 1) throw std::invalid_argument("nclust must be at least 1");

        double t0 = profile_enabled ? now_s() : 0.0;
        Z_orig.resize(size_t(N) * d);
        Z_corr.resize(size_t(N) * d);
        std::atomic<bool> nonfinite{false};
        const size_t nt = n_chunks(N);
        if (is_f32) {
            const float* src = static_cast<const float*>(Z_in);
            parallel_tasks(nt, size_t(N) * d, [&](size_t t, unsigned) {
                const unsigned j0 = unsigned(t) * kCellsPerTask, j1 = std::min(N, j0 + kCellsPerTask);
                const size_t off = size_t(j0) * d, cnt = size_t(j1 - j0) * d;
                const float* s = src + off;
                float *zo = Z_orig.data() + off, *zc = Z_corr.data() + off;
                bool bad = false;
                for (size_t i = 0; i < cnt; ++i) { float v = s[i]; if (!std::isfinite(v)) bad = true; zo[i] = v; zc[i] = v; }
                if (bad) nonfinite.store(true, std::memory_order_relaxed);
            });
        } else {
            const double* src = static_cast<const double*>(Z_in);
            parallel_tasks(nt, size_t(N) * d, [&](size_t t, unsigned) {
                const unsigned j0 = unsigned(t) * kCellsPerTask, j1 = std::min(N, j0 + kCellsPerTask);
                const size_t off = size_t(j0) * d, cnt = size_t(j1 - j0) * d;
                const double* s = src + off;
                float *zo = Z_orig.data() + off, *zc = Z_corr.data() + off;
                bool bad = false;
                for (size_t i = 0; i < cnt; ++i) { double v = s[i]; if (!std::isfinite(v)) bad = true; float vf = float(v); zo[i] = vf; zc[i] = vf; }
                if (bad) nonfinite.store(true, std::memory_order_relaxed);
            });
        }
        if (nonfinite.load(std::memory_order_relaxed)) throw std::invalid_argument("data_mat must not contain NaN or infinite values");
        normalise_columns(Z_corr.data(), d, N);

        Pr_b.resize(B); theta.resize(B);
        for (unsigned b = 0; b < B; ++b) { Pr_b[b] = float(Pr_b_in[b]); theta[b] = float(theta_in[b]); }
        sigma_pad.zeros(K_pad); neg_inv_sigma_pad.zeros(K_pad);
        uniform_sigma = true;
        for (unsigned k = 0; k < K; ++k) {
            sigma_pad[k] = float(sigma_in[k]);
            neg_inv_sigma_pad[k] = -1.0f / float(sigma_in[k]);
            if (sigma_pad[k] != sigma_pad[0]) uniform_sigma = false;
        }
        for (unsigned k = K; k < K_pad; ++k) sigma_pad[k] = 1.0f;
        if (lambda_len <= 0) throw std::invalid_argument("lamb must not be empty");
        if (lambda_in[0] < 0.0) {
            lambda_estimation = true;
            lambda.assign(B + 1, 0.0f);
            if (!(std::isfinite(alpha_in) && alpha_in >= 0.0))
                throw std::invalid_argument("alpha must be finite and not negative");
        } else {
            if (unsigned(lambda_len) != B + 1) throw std::invalid_argument("lamb must have one value per batch");
            lambda_estimation = false;
            lambda.resize(B + 1);
            for (unsigned i = 0; i < B + 1; ++i) {
                if (!std::isfinite(lambda_in[i]) || lambda_in[i] < 0.0)
                    throw std::invalid_argument("lamb must be finite and not negative");
                lambda[i] = float(lambda_in[i]);
            }
        }
        covariate_bounds.resize(n_covariates);
        unsigned acc = 0;
        for (unsigned c = 0; c < n_covariates; ++c) { acc += unsigned(B_vec[c]); covariate_bounds[c] = acc; }
        build_batch_structures(batch_of_cell);

        dist_mat.resize(size_t(K) * N);
        R.resize(size_t(K) * N);
        O.zeros(size_t(K) * B);
        E.zeros(size_t(K) * B);
        log_div.zeros(size_t(K_pad) * B);
        if (profile_enabled) t_init_norm += now_s() - t0;

        auto emit_log = [&](const char* msg) {
            if (verbose && log_cb) {
                if (log_cb(msg) != 0) throw std::runtime_error("__HARMONY_PY_CANCEL__");
            }
        };

        emit_log("Computing initial centroids...");
        kmeans_init();
        normalise_columns(Y.data(), d, K);
        assign_without_diversity("initialization");
        rebuild_O_E();
        compute_objective();
        objective_harmony.push_back(objective_kmeans.back());
        emit_log("Initialization complete.");

        bool converged = false;
        for (int iter = 1; iter <= max_iter_harmony; ++iter) {
            if (verbose && log_cb) {
                char msg[96];
                std::snprintf(msg, sizeof(msg), "Iteration %d of %d", iter, max_iter_harmony);
                emit_log(msg);
            }
            if (objective_harmony.size() > 1) {
                normalise_columns(Z_corr.data(), d, N);
                assign_without_diversity("cluster initialization");
                rebuild_O_E();
            }
            int rounds = 0;
            for (int r = 0; r < max_iter_kmeans; ++r) {
                update_R();
                record_objective(update_error, update_entropy);
                if (r > window_size && check_convergence(0)) { rounds = r + 1; break; }
                rounds = r + 1;
            }
            kmeans_rounds.push_back(rounds);
            objective_harmony.push_back(objective_kmeans.back());

            moe_correct_ridge();
            converged = check_convergence(1);
            if (converged) {
                if (verbose && log_cb) {
                    char msg[96];
                    std::snprintf(msg, sizeof(msg), "Converged after %d iteration%s", iter, iter > 1 ? "s" : "");
                    emit_log(msg);
                }
                break;
            }
        }
        if (!converged) emit_log("Stopped before convergence");
        next_shuffle.wait();

        if (profile_enabled) {
            const char* sname = (simd == SimdLevel::Avx512 ? "AVX512" : (simd == SimdLevel::Avx2 ? "AVX2" : "SCALAR"));
            std::fprintf(stderr,
                "[harmony_fast r3] simd=%s threads=%u N=%u d=%u K=%u B=%u iters=%zu\n"
                "  init_norm=%.4fs km_sample=%.4fs km_lloyd=%.4fs assign=%.4fs oe=%.4fs obj=%.4fs\n"
                "  upd_group=%.4fs upd_sum=%.4fs upd_reassign=%.4fs\n"
                "  ridge_sums=%.4fs ridge_solve=%.4fs ridge_apply=%.4fs\n",
                sname, n_threads, N, d, K, B, kmeans_rounds.size(),
                t_init_norm, t_km_sample, t_km_lloyd, t_assign, t_oe, t_obj,
                t_upd_group, t_upd_sum, t_upd_reassign,
                t_ridge_sums, t_ridge_solve, t_ridge_apply);
        }
    }
};

} // namespace

extern "C" {

struct HarmonyResultHandle { FastHarmony eng; };

HarmonyResultHandle* harmony_fast_run(
    const void* Z_in, int is_f32, int N, int d,
    const int64_t* batch_of_cell, int n_cov,
    const double* Pr_b, const double* sigma, const double* theta,
    const double* lambda, int lambda_len, double alpha,
    int max_iter_harmony, int max_iter_kmeans,
    double epsilon_kmeans, double epsilon_harmony,
    int K, double block_size, const int* B_vec,
    double batch_prop_cutoff, int verbose, int (*log_cb)(const char*),
    int random_state, int ncores,
    char* err_buf, int err_buf_len
) {
    try {
        auto h = std::make_unique<HarmonyResultHandle>();
        h->eng.run(Z_in, is_f32, unsigned(N), unsigned(d),
                   batch_of_cell, unsigned(n_cov),
                   Pr_b, sigma, theta, lambda, lambda_len, alpha,
                   max_iter_harmony, max_iter_kmeans, epsilon_kmeans, epsilon_harmony,
                   unsigned(K), block_size, B_vec, batch_prop_cutoff,
                   verbose, log_cb, random_state, ncores);
        return h.release();
    } catch (const std::exception& e) {
        if (err_buf && err_buf_len > 0) std::snprintf(err_buf, size_t(err_buf_len), "%s", e.what());
        return nullptr;
    }
}

void harmony_fast_free(HarmonyResultHandle* h) { delete h; }

int harmony_fast_get_Z_corr(const HarmonyResultHandle* h, double* out) {
    if (!h || !out) return -1;
    const size_t n = size_t(h->eng.N) * h->eng.d;
    const float* src = h->eng.Z_corr.data();
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<double>(src[i]);
    return 0;
}

int harmony_fast_get_Z_orig(const HarmonyResultHandle* h, double* out) {
    if (!h || !out) return -1;
    const size_t n = size_t(h->eng.N) * h->eng.d;
    const float* src = h->eng.Z_orig.data();
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<double>(src[i]);
    return 0;
}

int harmony_fast_get_Z_cos(const HarmonyResultHandle* h, double* out) {
    if (!h || !out) return -1;
    const unsigned N = h->eng.N, d = h->eng.d;
    const float* src = h->eng.Z_corr.data();
    for (unsigned j = 0; j < N; ++j) {
        const float* x = src + size_t(j) * d;
        double* dst = out + size_t(j) * d;
        double sum = 0.0;
        for (unsigned i = 0; i < d; ++i) sum += double(x[i]) * x[i];
        if (sum == 0.0) { for (unsigned i = 0; i < d; ++i) dst[i] = double(x[i]); }
        else { const float norm = float(std::sqrt(sum)); for (unsigned i = 0; i < d; ++i) dst[i] = double(x[i] / norm); }
    }
    return 0;
}

int harmony_fast_get_R(const HarmonyResultHandle* h, double* out) {
    if (!h || !out) return -1;
    const size_t n = size_t(h->eng.N) * h->eng.K;
    const float* src = h->eng.R.data();
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<double>(src[i]);
    return 0;
}

int harmony_fast_get_Y(const HarmonyResultHandle* h, double* out) {
    if (!h || !out) return -1;
    const unsigned d = h->eng.d, K = h->eng.K;
    const float* src = h->eng.Y.data();
    for (unsigned i = 0; i < d; ++i)
        for (unsigned k = 0; k < K; ++k)
            out[size_t(i) * K + k] = static_cast<double>(src[size_t(k) * d + i]);
    return 0;
}

int harmony_fast_get_counts(const HarmonyResultHandle* h, int* out_n_oh, int* out_n_ok, int* out_n_kr) {
    if (!h) return -1;
    *out_n_oh = int(h->eng.objective_harmony.size());
    *out_n_ok = int(h->eng.objective_kmeans.size());
    *out_n_kr = int(h->eng.kmeans_rounds.size());
    return 0;
}

int harmony_fast_get_history(const HarmonyResultHandle* h, double* oh, double* ok, int* kr) {
    if (!h) return -1;
    for (size_t i = 0; i < h->eng.objective_harmony.size(); ++i) oh[i] = double(h->eng.objective_harmony[i]);
    for (size_t i = 0; i < h->eng.objective_kmeans.size(); ++i) ok[i] = double(h->eng.objective_kmeans[i]);
    for (size_t i = 0; i < h->eng.kmeans_rounds.size(); ++i) kr[i] = h->eng.kmeans_rounds[i];
    return 0;
}

int harmony_fast_simd_level() {
    return static_cast<int>(detect_simd_level());
}

} // extern "C"
