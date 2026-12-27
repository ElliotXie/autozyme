#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3,fp-contract=off")
#endif
#pragma STDC FP_CONTRACT OFF
#include <Rcpp.h>
#include <R_ext/Utils.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace az_bp {

struct Tables {
    double inv_k[512];
    double log_recip[64];
    double log_val[64];
    Tables() {
        inv_k[0] = 0.0;
        for (int i = 1; i < 512; ++i) inv_k[i] = 1.0 / static_cast<double>(i);
        for (int i = 0; i < 64; ++i) {
            const double center = 1.0 + (static_cast<double>(i) + 0.5) / 64.0;
            log_recip[i] = 1.0 / center;
            log_val[i] = std::log(center);
        }
    }
};
static const Tables TBL;

// Division-free 64-entry table-based log(x) for x > 0 (max abs err < 1e-13).
static inline double fast_log_tbl(double x) {
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const int e = static_cast<int>(bits >> 52) - 1023;
    const uint64_t idx = (bits >> 46) & 63ULL;
    const uint64_t m_bits = (bits & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
    double m;
    std::memcpy(&m, &m_bits, sizeof(m));
    const double r = m * TBL.log_recip[idx] - 1.0;
    const double r2 = r * r;
    const double lm = TBL.log_val[idx] + (r - 0.5 * r2) +
                      r2 * r * (((1.0 / 3.0) - 0.25 * r) + r2 * (0.2 - (1.0 / 6.0) * r));
    return static_cast<double>(e) * 0.693147180559945309417 + lm;
}

// Exact R_pow_di(x, n) for finite x and n >= 0 (matches R src/nmath/mlutils.c).
static inline double pow_di_pos(double x, int n) {
    double xn = 1.0;
    for (;;) {
        if (n & 1) xn *= x;
        if (n >>= 1) x *= x; else break;
    }
    return xn;
}

// Fast accurate exp(x) for x in [-40, 0] (max rel err < 1e-11) via Estrin's scheme.
// Uses cvttsd2si to avoid libm nearbyint PLT call under default SSE2.
static inline double fast_exp_neg(double x) {
    const int k = static_cast<int>(x * 1.44269504088896340736 - 0.5);
    const double kf = static_cast<double>(k);
    const double r = x - kf * 0.693147180559945309417;
    const double r2 = r * r;
    const double r4 = r2 * r2;
    const double r8 = r4 * r4;
    const double p01 = 1.0 + r;
    const double p23 = 0.5 + r * (1.0 / 6.0);
    const double p45 = (1.0 / 24.0) + r * (1.0 / 120.0);
    const double p67 = (1.0 / 720.0) + r * (1.0 / 5040.0);
    const double p89 = (1.0 / 40320.0) + r * (1.0 / 362880.0);
    const double lo = p01 + r2 * p23;
    const double hi = p45 + r2 * p67;
    const double poly = (lo + r4 * hi) + r8 * p89;
    const uint64_t scale_bits = static_cast<uint64_t>(k + 1023) << 52;
    double scale;
    std::memcpy(&scale, &scale_bits, sizeof(scale));
    return poly * scale;
}

struct RUnifRng {
    inline double unif_rand() { return ::unif_rand(); }
};

// Exact 0-ULP port of R's Mersenne-Twister (src/main/RNG.c: MT_genrand + fixup).
// twist() is out-of-line so unif_rand() stays tiny in the hot sampler loop.
struct FastMT {
    uint32_t mt[624];
    int mti;

    static constexpr double i2_32m1 = 2.328306437080797e-10;
    static constexpr double INV_2_32 = 2.3283064365386963e-10;

    static inline double fixup(double x) {
        if (__builtin_expect(x <= 0.0, 0)) return 0.5 * i2_32m1;
        if (__builtin_expect((1.0 - x) <= 0.0, 0)) return 1.0 - 0.5 * i2_32m1;
        return x;
    }

    __attribute__((noinline)) void twist() {
        static constexpr uint32_t mag01[2] = {0x0u, 0x9908b0dfu};
        uint32_t y;
        int kk;
        for (kk = 0; kk < 624 - 397; ++kk) {
            y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
            mt[kk] = mt[kk + 397] ^ (y >> 1) ^ mag01[y & 0x1u];
        }
        for (; kk < 623; ++kk) {
            y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu);
            mt[kk] = mt[kk + (397 - 624)] ^ (y >> 1) ^ mag01[y & 0x1u];
        }
        y = (mt[623] & 0x80000000u) | (mt[0] & 0x7fffffffu);
        mt[623] = mt[396] ^ (y >> 1) ^ mag01[y & 0x1u];
        mti = 0;
    }

    inline double unif_rand() {
        if (__builtin_expect(mti >= 624, 0)) twist();
        uint32_t y = mt[mti++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return fixup(static_cast<double>(y) * INV_2_32);
    }

    inline void load_from_sexp(SEXP s_seed) {
        const int* sptr = INTEGER(s_seed);
        mti = sptr[1];
        std::memcpy(mt, sptr + 2, 624u * sizeof(uint32_t));
    }

    inline SEXP store_to_global(SEXP s_sym, SEXP s_seed) {
        if (TYPEOF(s_seed) == INTSXP && Rf_length(s_seed) == 626 && !MAYBE_SHARED(s_seed)) {
            int* dptr = INTEGER(s_seed);
            dptr[1] = mti;
            std::memcpy(dptr + 2, mt, 624u * sizeof(uint32_t));
            return s_seed;
        }
        const int kind_word = INTEGER(s_seed)[0];
        SEXP fresh = PROTECT(Rf_allocVector(INTSXP, 626));
        int* dptr = INTEGER(fresh);
        dptr[0] = kind_word;
        dptr[1] = mti;
        std::memcpy(dptr + 2, mt, 624u * sizeof(uint32_t));
        Rf_defineVar(s_sym, fresh, R_GlobalEnv);
        UNPROTECT(1);
        return fresh;
    }
};

// Cold exact replay for L_np_small boundary sliver (<1e-8 probability).
template <typename Rng>
__attribute__((noinline))
static int l_np_small_exact_replay(int n, double q, double r, double g, double u, Rng& rng) {
    const double qn = pow_di_pos(q, n);
    for (;;) {
        int ix = 0;
        double f = qn;
        for (;;) {
            if (u < f) return ix;
            if (ix > 110) break;
            u -= f;
            ix++;
            f *= (g / static_cast<double>(ix) - r);
        }
        u = rng.unif_rand();
    }
}

// Fast 0-ULP squeeze-guarded L_np_small: Estrin exp(n*log(1-p)) + division-free 4-wide pairwise recurrence.
template <typename Rng>
static inline int l_np_small_fast(int n, double p, double q, Rng& rng) {
    const double u0 = rng.unif_rand();
    double qn;
    if (n >= 8 && p < 0.05) {
        const double p2 = p * p;
        const double p4 = p2 * p2;
        const double lq = -p * (((1.0 + p * 0.5) + p2 * ((1.0 / 3.0) + p * 0.25)) +
                                p4 * ((0.2 + p * (1.0 / 6.0)) + p2 * ((1.0 / 7.0) + p * 0.125)));
        qn = fast_exp_neg(static_cast<double>(n) * lq);
    } else if (n >= 8) {
        qn = fast_exp_neg(static_cast<double>(n) * fast_log_tbl(q));
    } else {
        qn = pow_di_pos(q, n);
    }

    constexpr double EPS_GUARD = 1e-8;
    if (u0 < qn - EPS_GUARD) return 0;

    const double r = p / q;
    const double g = r * static_cast<double>(n + 1);
    double u = u0;
    double f = qn;
    if (__builtin_expect(u < f + EPS_GUARD, 0)) {
        return l_np_small_exact_replay(n, q, r, g, u0, rng);
    }
    u -= f;

    f *= (g - r);
    if (u < f + EPS_GUARD) {
        if (__builtin_expect(u < f - EPS_GUARD, 1)) return 1;
        return l_np_small_exact_replay(n, q, r, g, u0, rng);
    }
    u -= f;
    f *= (g * 0.5 - r);
    if (u < f + EPS_GUARD) {
        if (__builtin_expect(u < f - EPS_GUARD, 1)) return 2;
        return l_np_small_exact_replay(n, q, r, g, u0, rng);
    }
    u -= f;

    int ix = 3;
    while (ix <= 107) {
        const double t0 = g * TBL.inv_k[ix] - r;
        const double t1 = g * TBL.inv_k[ix + 1] - r;
        const double t2 = g * TBL.inv_k[ix + 2] - r;
        const double t3 = g * TBL.inv_k[ix + 3] - r;
        const double p01 = t0 * t1;
        const double p23 = t2 * t3;
        const double f1 = f * t0;
        const double f2 = f * p01;
        const double f3 = f2 * t2;
        const double f4 = f2 * p23;
        const double s4 = (f1 + f2) + (f3 + f4);
        if (u < s4 + EPS_GUARD) {
            if (u < f1 + EPS_GUARD) {
                if (__builtin_expect(u < f1 - EPS_GUARD, 1)) return ix;
                return l_np_small_exact_replay(n, q, r, g, u0, rng);
            }
            u -= f1;
            if (u < f2 + EPS_GUARD) {
                if (__builtin_expect(u < f2 - EPS_GUARD, 1)) return ix + 1;
                return l_np_small_exact_replay(n, q, r, g, u0, rng);
            }
            u -= f2;
            if (u < f3 + EPS_GUARD) {
                if (__builtin_expect(u < f3 - EPS_GUARD, 1)) return ix + 2;
                return l_np_small_exact_replay(n, q, r, g, u0, rng);
            }
            u -= f3;
            if (__builtin_expect(u < f4 - EPS_GUARD, 1)) return ix + 3;
            return l_np_small_exact_replay(n, q, r, g, u0, rng);
        }
        u -= s4;
        f = f4;
        ix += 4;
    }
    return l_np_small_exact_replay(n, q, r, g, u0, rng);
}

// Exact 0-ULP port of R's src/nmath/rbinom.c (L_np_small fast + BTPE) for n >= 0, 0 <= pp <= 1.
template <typename Rng>
static inline int rbinom_exact(int n, double pp, Rng& rng) {
    if (n <= 0 || pp <= 0.0) return 0;
    if (pp >= 1.0) return n;

    const double p = (pp <= 0.5) ? pp : (1.0 - pp);
    const double q = 1.0 - p;
    const double np = static_cast<double>(n) * p;

    int ix;
    if (np < 30.0) {
        ix = l_np_small_fast(n, p, q, rng);
    } else {
        const double ffm = np + p;
        const int m = static_cast<int>(ffm);
        const double fm = static_cast<double>(m);
        const double npq = np * q;
        const double p1 = static_cast<double>(static_cast<int>(2.195 * std::sqrt(npq) - 4.6 * q)) + 0.5;
        const double xm = fm + 0.5;
        const double xl = xm - p1;
        const double xr = xm + p1;
        const double c = 0.134 + 20.5 / (15.3 + fm);
        double al = (ffm - xl) / (ffm - xl * p);
        const double xll = al * (1.0 + 0.5 * al);
        al = (xr - ffm) / (xr * q);
        const double xlr = al * (1.0 + 0.5 * al);
        const double p2 = p1 * (1.0 + c + c);
        const double p3 = p2 + c / xll;
        const double p4 = p3 + c / xlr;
        bool have_rg = false;
        double r = 0.0, g = 0.0;

        for (;;) {
            double u = rng.unif_rand() * p4;
            double v = rng.unif_rand();
            if (u <= p1) {
                ix = static_cast<int>(xm - p1 * v + u);
                goto finis;
            }
            if (u <= p2) {
                const double x = xl + (u - p1) / c;
                v = v * c + 1.0 - std::fabs(xm - x) / p1;
                if (v > 1.0 || v <= 0.0) continue;
                ix = static_cast<int>(x);
            } else {
                if (u > p3) {
                    const double xe = xr - fast_log_tbl(v) / xlr;
                    const int ixc = static_cast<int>(xe);
                    const double fr = std::fabs(xe - static_cast<double>(ixc));
                    ix = __builtin_expect(xe >= 0.0 && fr > 1e-8 && fr < 1.0 - 1e-8, 1)
                        ? ixc
                        : static_cast<int>(xr - std::log(v) / xlr);
                    if (ix > n) continue;
                    v = v * (u - p3) * xlr;
                } else {
                    const double xe = xl + fast_log_tbl(v) / xll;
                    const int ixc = static_cast<int>(xe);
                    const double fr = std::fabs(xe - static_cast<double>(ixc));
                    ix = __builtin_expect(xe >= 0.0 && fr > 1e-8 && fr < 1.0 - 1e-8, 1)
                        ? ixc
                        : static_cast<int>(xl + std::log(v) / xll);
                    if (ix < 0) continue;
                    v = v * (u - p2) * xll;
                }
            }
            const int k = std::abs(ix - m);
            if (k <= 20 || k >= npq / 2.0 - 1.0) {
                if (!have_rg) {
                    r = p / q;
                    g = r * static_cast<double>(n + 1);
                    have_rg = true;
                }
                if (m < ix) {
                    if (ix < 512) {
                        double f = 1.0;
                        for (int i = m + 1; i <= ix; ++i) f *= (g * TBL.inv_k[i] - r);
                        if (__builtin_expect(v < f - 1e-9, 1)) goto finis;
                        if (__builtin_expect(v > f + 1e-9, 1)) continue;
                    }
                    double f = 1.0;
                    for (int i = m + 1; i <= ix; ++i)
                        f *= (g / static_cast<double>(i) - r);
                    if (v <= f) goto finis;
                } else if (m != ix) {
                    // Replace serial f /= (g/i - r) with 0-ULP proven product squeeze guard.
                    double prod = 1.0;
                    if (m < 512) {
                        for (int i = ix + 1; i <= m; ++i) prod *= (g * TBL.inv_k[i] - r);
                    } else {
                        for (int i = ix + 1; i <= m; ++i) prod *= (g / static_cast<double>(i) - r);
                    }
                    const double vp = v * prod;
                    if (__builtin_expect(vp < 1.0 - 1e-9, 1)) goto finis;
                    if (__builtin_expect(vp > 1.0 + 1e-9, 1)) continue;
                    double f = 1.0;
                    for (int i = ix + 1; i <= m; ++i)
                        f /= (g / static_cast<double>(i) - r);
                    if (v <= f) goto finis;
                } else {
                    if (v <= 1.0) goto finis;
                }
            } else {
                const double amaxp = (k / npq) * ((k * (k / 3.0 + 0.625) + 0.1666666666666) / npq + 0.5);
                const double ynorm = -k * k / (2.0 * npq);
                const double alv_e = fast_log_tbl(v);
                if (alv_e < ynorm - amaxp - 1e-9) goto finis;
                if (alv_e > ynorm + amaxp + 1e-9) continue;
                const double alv = std::log(v);
                if (alv < ynorm - amaxp) goto finis;
                if (alv <= ynorm + amaxp) {
                    const double x1 = static_cast<double>(ix) + 1.0;
                    const double f1 = fm + 1.0;
                    const double z = static_cast<double>(n) + 1.0 - fm;
                    const double w = static_cast<double>(n - ix) + 1.0;
                    const double z2 = z * z;
                    const double x2 = x1 * x1;
                    const double f2 = f1 * f1;
                    const double w2 = w * w;
                    if (alv <= xm * std::log(f1 / x1) + (static_cast<double>(n) - fm + 0.5) * std::log(z / w)
                        + static_cast<double>(ix - m) * std::log(w * p / (x1 * q))
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / f2) / f2) / f2) / f2) / f1 / 166320.0
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / z2) / z2) / z2) / z2) / z / 166320.0
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2) / x1 / 166320.0
                        + (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / w2) / w2) / w2) / w2) / w / 166320.0) {
                        goto finis;
                    }
                }
            }
        }
    }
finis:
    if (pp > 0.5) ix = n - ix;
    return ix;
}

template <typename Rng>
static void run_chain_loop(int k,
                           int n_active,
                           int max_iter,
                           double alpha,
                           bool joint,
                           const double* active_phi_ptr,
                           const int* active_cnt_ptr,
                           const uint8_t* keep_mask,
                           double* w_ptr,
                           double* prob_ptr,
                           double* tot_ptr,
                           double* gam_ptr,
                           double* first_ptr,
                           double* second_ptr,
                           double* z_t_ptr,
                           Rng& rng,
                           bool sync_mt,
                           SEXP s_sym,
                           SEXP& s_seed) {
    for (int iter = 1; iter <= max_iter; ++iter) {
        if ((iter & 15) == 0) R_CheckUserInterrupt();
        const bool keep = keep_mask[static_cast<size_t>(iter)] != 0u;
        const bool acc_z = joint && keep;

        for (int j = 0; j < k; ++j) tot_ptr[j] = 0.0;

        for (int idx_a = 0; idx_a < n_active; ++idx_a) {
            const int cnt = active_cnt_ptr[idx_a];
            const double* col = active_phi_ptr + static_cast<R_xlen_t>(idx_a) * k;
            double sum = 0.0;
            for (int j = 0; j < k; ++j) {
                const double p = col[j] * w_ptr[j];
                if (!(p >= 0.0)) Rcpp::stop("Invalid Gibbs probability");
                prob_ptr[j] = p;
                sum += p;
            }
            if (!(sum > 0.0) || !R_FINITE(sum))
                Rcpp::stop("Invalid multinomial parameters");

            long double p_tot = 0.0L;
            for (int j = 0; j < k; ++j) {
                const double pj = prob_ptr[j] / sum;
                prob_ptr[j] = pj;
                p_tot += static_cast<long double>(pj);
            }

            int n_rem = cnt;
            if (acc_z) {
                double* z_row = z_t_ptr + static_cast<size_t>(idx_a) * static_cast<size_t>(k);
                for (int j = 0; j < k - 1; ++j) {
                    const double pk = prob_ptr[j];
                    if (pk != 0.0) {
                        const double pp = static_cast<double>(static_cast<long double>(pk) / p_tot);
                        const int dn = (pp < 1.0)
                            ? rbinom_exact(n_rem, pp, rng)
                            : n_rem;
                        if (dn > 0) {
                            const double d = static_cast<double>(dn);
                            tot_ptr[j] += d;
                            z_row[j] += d;
                            n_rem -= dn;
                            if (n_rem <= 0) break;
                        }
                        p_tot -= static_cast<long double>(pk);
                    }
                }
                if (n_rem > 0) {
                    const double d = static_cast<double>(n_rem);
                    tot_ptr[k - 1] += d;
                    z_row[k - 1] += d;
                }
            } else {
                for (int j = 0; j < k - 1; ++j) {
                    const double pk = prob_ptr[j];
                    if (pk != 0.0) {
                        const double pp = static_cast<double>(static_cast<long double>(pk) / p_tot);
                        const int dn = (pp < 1.0)
                            ? rbinom_exact(n_rem, pp, rng)
                            : n_rem;
                        if (dn > 0) {
                            tot_ptr[j] += static_cast<double>(dn);
                            n_rem -= dn;
                            if (n_rem <= 0) break;
                        }
                        p_tot -= static_cast<long double>(pk);
                    }
                }
                if (n_rem > 0) {
                    tot_ptr[k - 1] += static_cast<double>(n_rem);
                }
            }
        }

        if constexpr (std::is_same<Rng, FastMT>::value) {
            if (sync_mt) {
                s_seed = rng.store_to_global(s_sym, s_seed);
                GetRNGstate();
            }
        }

        long double gsum_ld = 0.0L;
        for (int j = 0; j < k; ++j) {
            const double gv = R::rgamma(tot_ptr[j] + alpha, 1.0);
            gam_ptr[j] = gv;
            gsum_ld += static_cast<long double>(gv);
        }
        const double gsum = static_cast<double>(gsum_ld);
        for (int j = 0; j < k; ++j) {
            w_ptr[j] = gam_ptr[j] / gsum;
        }

        if constexpr (std::is_same<Rng, FastMT>::value) {
            if (sync_mt) {
                PutRNGstate();
                s_seed = Rf_findVarInFrame(R_GlobalEnv, s_sym);
                rng.load_from_sexp(s_seed);
            }
        }

        if (keep) {
            for (int j = 0; j < k; ++j) {
                const double w = w_ptr[j];
                first_ptr[j] += w;
                second_ptr[j] += w * w;
            }
        }
    }
}

} // namespace az_bp

// One Gibbs transition. Retained for standalone compatibility and unit checks.
// [[Rcpp::export]]
Rcpp::List az_bayesprism_step(Rcpp::NumericMatrix phi, Rcpp::IntegerVector counts,
                              Rcpp::NumericVector theta, bool keep) {
    const int k = phi.nrow(), genes = phi.ncol();
    if (!k || !genes || counts.size() != genes || theta.size() != k)
        Rcpp::stop("Inconsistent Gibbs dimensions");
    Rcpp::NumericVector prob(k), totals(k);
    Rcpp::IntegerVector draw(k);
    Rcpp::IntegerMatrix z(keep ? genes : 0, k);
    for (int g = 0; g < genes; ++g) {
        if ((g & 1023) == 0) R_CheckUserInterrupt();
        const double* column = phi.begin() + static_cast<R_xlen_t>(g) * k;
        double sum = 0.0;
        for (int j = 0; j < k; ++j) {
            prob[j] = column[j] * theta[j];
            if (!(prob[j] >= 0.0)) Rcpp::stop("Invalid Gibbs probability");
            sum += prob[j];
        }
        if (!(sum > 0.0) || !R_FINITE(sum) || counts[g] < 0)
            Rcpp::stop("Invalid multinomial parameters");
        for (int j = 0; j < k; ++j) prob[j] /= sum;
        R::rmultinom(counts[g], prob.begin(), k, draw.begin());
        for (int j = 0; j < k; ++j) {
            totals[j] += draw[j];
            if (keep) z(g, j) = draw[j];
        }
    }
    return Rcpp::List::create(totals, z);
}

// Full zero-allocation Gibbs chain (both sample.Z.theta_n and sample.theta_n).
// Preserves exact upstream RNG draw order and 0-ULP floating-point semantics.
// [[Rcpp::export]]
Rcpp::List az_bayesprism_chain(Rcpp::NumericMatrix phi,
                               Rcpp::IntegerVector counts,
                               double alpha,
                               Rcpp::IntegerVector idx,
                               bool joint) {
    const int k = phi.nrow();
    const int genes = phi.ncol();
    const int n_idx = idx.size();
    if (k <= 0 || genes <= 0 || counts.size() != genes || n_idx <= 0)
        Rcpp::stop("Inconsistent Gibbs dimensions");

    int max_iter = 0;
    for (int m = 0; m < n_idx; ++m) {
        const int v = idx[m];
        if (v < 1) Rcpp::stop("Invalid gibbs.idx");
        if (v > max_iter) max_iter = v;
    }

    std::vector<uint8_t> keep_mask(static_cast<size_t>(max_iter) + 1u, 0u);
    for (int m = 0; m < n_idx; ++m) {
        keep_mask[static_cast<size_t>(idx[m])] = 1u;
    }

    const double* phi_ptr = phi.begin();
    const int* cnt_ptr = counts.begin();

    // Pre-validate counts once and compact active genes for contiguous phi streaming.
    std::vector<int> active_genes;
    std::vector<int> active_counts;
    active_genes.reserve(static_cast<size_t>(genes));
    active_counts.reserve(static_cast<size_t>(genes));
    for (int g = 0; g < genes; ++g) {
        const int cnt = cnt_ptr[g];
        if (cnt < 0) Rcpp::stop("Invalid multinomial parameters");
        if (cnt > 0) {
            active_genes.push_back(g);
            active_counts.push_back(cnt);
        }
    }
    const int n_active = static_cast<int>(active_genes.size());
    const bool all_active = (n_active == genes);
    std::vector<double> phi_packed;
    const double* active_phi_ptr = phi_ptr;
    const int* active_cnt_ptr = all_active ? cnt_ptr : active_counts.data();
    if (!all_active && n_active > 0) {
        phi_packed.resize(static_cast<size_t>(n_active) * static_cast<size_t>(k));
        for (int a = 0; a < n_active; ++a) {
            std::memcpy(phi_packed.data() + static_cast<size_t>(a) * static_cast<size_t>(k),
                        phi_ptr + static_cast<R_xlen_t>(active_genes[static_cast<size_t>(a)]) * k,
                        static_cast<size_t>(k) * sizeof(double));
        }
        active_phi_ptr = phi_packed.data();
    }
    const int* active_ptr = active_genes.data();

    std::vector<double> weights(static_cast<size_t>(k), 1.0 / static_cast<double>(k));
    std::vector<double> prob(static_cast<size_t>(k));
    std::vector<double> totals(static_cast<size_t>(k));
    std::vector<double> gamma_buf(static_cast<size_t>(k));
    std::vector<double> first(static_cast<size_t>(k), 0.0);
    std::vector<double> second(static_cast<size_t>(k), 0.0);
    std::vector<double> z_t;
    if (joint) {
        z_t.assign(static_cast<size_t>(n_active) * static_cast<size_t>(k), 0.0);
    }

    double* const w_ptr = weights.data();
    double* const prob_ptr = prob.data();
    double* const tot_ptr = totals.data();
    double* const gam_ptr = gamma_buf.data();
    double* const z_t_ptr = joint ? z_t.data() : nullptr;

    PutRNGstate();
    SEXP s_sym = Rf_install(".Random.seed");
    SEXP s_seed = Rf_findVarInFrame(R_GlobalEnv, s_sym);
    const bool use_fast_mt = (TYPEOF(s_seed) == INTSXP && Rf_length(s_seed) == 626 &&
                              (INTEGER(s_seed)[0] % 100) == 3);
    if (use_fast_mt) {
        az_bp::FastMT mt_rng;
        mt_rng.load_from_sexp(s_seed);
        az_bp::run_chain_loop(k, n_active, max_iter, alpha, joint,
                              active_phi_ptr, active_cnt_ptr, keep_mask.data(),
                              w_ptr, prob_ptr, tot_ptr, gam_ptr,
                              first.data(), second.data(), z_t_ptr,
                              mt_rng, true, s_sym, s_seed);
        GetRNGstate();
    } else {
        GetRNGstate();
        az_bp::RUnifRng r_rng;
        az_bp::run_chain_loop(k, n_active, max_iter, alpha, joint,
                              active_phi_ptr, active_cnt_ptr, keep_mask.data(),
                              w_ptr, prob_ptr, tot_ptr, gam_ptr,
                              first.data(), second.data(), z_t_ptr,
                              r_rng, false, s_sym, s_seed);
    }

    const double inv_n_div = static_cast<double>(n_idx);
    Rcpp::NumericVector theta_n(k);
    Rcpp::NumericVector theta_cv_n(k);
    for (int j = 0; j < k; ++j) {
        const double mn = first[j] / inv_n_div;
        theta_n[j] = mn;
        const double var_term = second[j] / inv_n_div - mn * mn;
#ifdef _WIN32
        // R's Windows sqrt can differ from std::sqrt by one ULP.
        theta_cv_n[j] = var_term;
#else
        theta_cv_n[j] = std::sqrt(var_term) / mn;
#endif
    }
#ifdef _WIN32
    Rcpp::Function r_sqrt = Rcpp::Environment::base_env()["sqrt"];
    Rcpp::NumericVector sd = r_sqrt(theta_cv_n);
    theta_cv_n = sd / theta_n;
#endif

    if (joint) {
        Rcpp::NumericMatrix Z_n(genes, k);
        double* z_out = Z_n.begin();
        if (all_active) {
            for (int j = 0; j < k; ++j) {
                double* dst = z_out + static_cast<R_xlen_t>(j) * genes;
                for (int g = 0; g < genes; ++g) {
                    dst[g] = z_t[static_cast<size_t>(g) * static_cast<size_t>(k) + static_cast<size_t>(j)] / inv_n_div;
                }
            }
        } else {
            for (int j = 0; j < k; ++j) {
                double* dst = z_out + static_cast<R_xlen_t>(j) * genes;
                for (int a = 0; a < n_active; ++a) {
                    dst[active_ptr[a]] = z_t[static_cast<size_t>(a) * static_cast<size_t>(k) + static_cast<size_t>(j)] / inv_n_div;
                }
            }
        }
        return Rcpp::List::create(
            Rcpp::Named("Z_n") = Z_n,
            Rcpp::Named("theta_n") = theta_n,
            Rcpp::Named("theta.cv_n") = theta_cv_n,
            Rcpp::Named("gibbs.constant") = 0.0
        );
    }

    return Rcpp::List::create(
        Rcpp::Named("theta_n") = theta_n,
        Rcpp::Named("theta.cv_n") = theta_cv_n
    );
}

namespace az_bp_cg {

#if defined(_OPENMP) && !defined(_WIN32)
static pid_t g_omp_used_pid = 0;
static inline bool omp_fork_safe() {
    const pid_t cur = getpid();
    if (g_omp_used_pid != 0 && g_omp_used_pid != cur) return false;
    return true;
}
static inline void mark_omp_used() {
    if (g_omp_used_pid == 0) g_omp_used_pid = getpid();
}
#else
static inline bool omp_fork_safe() { return true; }
static inline void mark_omp_used() {}
#endif

static inline double eval_fn(const double* gamma_t,
                             const double* phi_t_log,
                             const double* z_gt_t,
                             double prior_num,
                             int G,
                             double* x_buf) {
    double max_x = -std::numeric_limits<double>::infinity();
    for (int g = 0; g < G; ++g) {
        const double xg = phi_t_log[g] + gamma_t[g];
        x_buf[g] = xg;
        if (xg > max_x) max_x = xg;
    }
    long double exp_sum = 0.0L;
    for (int g = 0; g < G; ++g) {
        exp_sum += static_cast<long double>(std::exp(x_buf[g] - max_x));
    }
    const double lse = max_x + std::log(static_cast<double>(exp_sum));
    long double ll = 0.0L;
    long double lp = 0.0L;
    for (int g = 0; g < G; ++g) {
        const double term = z_gt_t[g] * (x_buf[g] - lse);
        if (!std::isnan(term)) ll += static_cast<long double>(term);
        const double gg = gamma_t[g];
        lp += static_cast<long double>(prior_num * (gg * gg));
    }
    return -(static_cast<double>(ll) + static_cast<double>(lp));
}

static inline void eval_gr(const double* gamma_t,
                           const double* phi_t,
                           const double* z_gt_t,
                           double z_t_t,
                           double prior_num,
                           int G,
                           double* psi_buf,
                           double* grad_out) {
    double stab = gamma_t[0];
    for (int g = 1; g < G; ++g) {
        if (gamma_t[g] > stab) stab = gamma_t[g];
    }
    long double ps_sum = 0.0L;
    for (int g = 0; g < G; ++g) {
        const double v = phi_t[g] * std::exp(gamma_t[g] - stab);
        psi_buf[g] = v;
        ps_sum += static_cast<long double>(v);
    }
    const double denom = static_cast<double>(ps_sum);
    const double two_prior = 2.0 * prior_num;
    for (int g = 0; g < G; ++g) {
        const double psi_g = psi_buf[g] / denom;
        const double llg = z_gt_t[g] - (z_t_t * psi_g);
        const double lpg = two_prior * gamma_t[g];
        grad_out[g] = -(llg + lpg);
    }
}

static inline bool vec_changed(const double* bvec, const double* par, double reltest, int n) {
    for (int g = 0; g < n; ++g) {
        const double a = bvec[g] + reltest;
        const double b = par[g] + reltest;
        if (a != b && !(std::isnan(a) && std::isnan(b))) return true;
    }
    return false;
}

static double rcgminu_one(const double* phi_t,
                          const double* z_gt_t,
                          double z_t_t,
                          double prior_num,
                          int n,
                          int maxit,
                          double ctrl_tol,
                          int maxNA,
                          bool check_interrupt,
                          double* par_out) {
    std::vector<double> phi_t_log(static_cast<size_t>(n));
    for (int g = 0; g < n; ++g) phi_t_log[g] = std::log(phi_t[g]);

    std::vector<double> bvec(static_cast<size_t>(n), 0.0);
    std::vector<double> par(static_cast<size_t>(n), 0.0);
    std::vector<double> t_vec(static_cast<size_t>(n), 0.0);
    std::vector<double> c_vec(static_cast<size_t>(n), 0.0);
    std::vector<double> g_vec(static_cast<size_t>(n), 0.0);
    std::vector<double> tmp_buf(static_cast<size_t>(n), 0.0);

    const double tol = (ctrl_tol == 0.0)
        ? (static_cast<double>(n) * (static_cast<double>(n) * std::numeric_limits<double>::epsilon()))
        : ctrl_tol;
    const double maxfeval = std::nearbyint(std::sqrt(static_cast<double>(n + 1)) * static_cast<double>(maxit));
    int ig = 0;
    int ifn = 1;
    const double stepredn = 0.15;
    const double acctol = 1e-4;
    const double reltest = 100.0;
    const double cyclimit = std::min(2.5 * static_cast<double>(n), 10.0 + std::sqrt(static_cast<double>(n)));

    double f = eval_fn(bvec.data(), phi_t_log.data(), z_gt_t, prior_num, n, tmp_buf.data());
    double fmin = f;
    bool keepgoing = true;
    double oldstep = 0.8;
    double fdiff = std::numeric_limits<double>::quiet_NaN();
    int cycle = 0;
    int naD_num = 0;

    while (keepgoing && (naD_num < maxNA)) {
        std::fill(t_vec.begin(), t_vec.end(), 0.0);
        std::fill(c_vec.begin(), c_vec.end(), 0.0);

        while (keepgoing && (static_cast<double>(cycle) < cyclimit) && (naD_num < maxNA)) {
            if (check_interrupt && (ig & 255) == 0) R_CheckUserInterrupt();
            cycle += 1;
            const double fdiff_old = fdiff;
            if (static_cast<double>(ifn) > maxfeval) {
                std::memcpy(par_out, par.data(), static_cast<size_t>(n) * sizeof(double));
                return fmin;
            }
            std::memcpy(par.data(), bvec.data(), static_cast<size_t>(n) * sizeof(double));
            ig += 1;
            if (ig > maxit) {
                std::memcpy(par_out, par.data(), static_cast<size_t>(n) * sizeof(double));
                return fmin;
            }

            eval_gr(bvec.data(), phi_t, z_gt_t, z_t_t, prior_num, n, tmp_buf.data(), g_vec.data());

            long double g1_ld = 0.0L, g2_ld = 0.0L, gradsqr_ld = 0.0L;
            for (int i = 0; i < n; ++i) {
                const double gi = g_vec[i];
                const double diff = gi - c_vec[i];
                g1_ld += static_cast<long double>(gi * diff);
                g2_ld += static_cast<long double>(t_vec[i] * diff);
                gradsqr_ld += static_cast<long double>(gi * gi);
            }
            const double g1 = static_cast<double>(g1_ld);
            const double g2 = static_cast<double>(g2_ld);
            const double gradsqr = static_cast<double>(gradsqr_ld);

            std::memcpy(c_vec.data(), g_vec.data(), static_cast<size_t>(n) * sizeof(double));
            double g3 = 1.0;
            if (gradsqr > tol * (std::fabs(fmin) + reltest)) {
                if (g2 > 0.0) {
                    const double betaDY = gradsqr / g2;
                    const double betaHS = g1 / g2;
                    const double mn = (betaHS < betaDY) ? betaHS : betaDY;
                    g3 = (mn > 0.0) ? mn : 0.0;
                }
            } else {
                keepgoing = false;
                break;
            }

            if (g3 == 0.0 || static_cast<double>(cycle) >= cyclimit) {
                fdiff = std::numeric_limits<double>::quiet_NaN();
                cycle = 0;
                break;
            } else {
                long double gp_ld = 0.0L;
                for (int i = 0; i < n; ++i) {
                    const double ti = t_vec[i] * g3 - g_vec[i];
                    t_vec[i] = ti;
                    gp_ld += static_cast<long double>(ti * g_vec[i]);
                }
                const double gradproj = static_cast<double>(gp_ld);

                double steplength = oldstep * 1.5;
                f = fmin;
                double f1 = fmin;
                bool changed = true;
                while ((f >= fmin) && changed) {
                    for (int i = 0; i < n; ++i) bvec[i] = par[i] + steplength * t_vec[i];
                    changed = vec_changed(bvec.data(), par.data(), reltest, n);
                    if (changed) {
                        f = eval_fn(bvec.data(), phi_t_log.data(), z_gt_t, prior_num, n, tmp_buf.data());
                        ifn += 1;
                        if (std::isnan(f) || !std::isfinite(f)) {
                            f = std::numeric_limits<double>::max();
                        }
                        if (f < fmin) {
                            f1 = f;
                        } else {
                            const double savestep = steplength;
                            steplength = steplength * stepredn;
                            if (steplength >= savestep) changed = false;
                        }
                    }
                }
                const bool changed1 = changed;
                if (changed1) {
                    double newstep = 2.0 * (f - fmin - gradproj * steplength);
                    if (newstep > 0.0) {
                        newstep = -(gradproj * steplength * steplength / newstep);
                    }
                    for (int i = 0; i < n; ++i) bvec[i] = par[i] + newstep * t_vec[i];
                    changed = vec_changed(bvec.data(), par.data(), reltest, n);
                    if (changed) {
                        f = eval_fn(bvec.data(), phi_t_log.data(), z_gt_t, prior_num, n, tmp_buf.data());
                        ifn += 1;
                    }
                    bool accpoint = false;
                    const double min_ff1 = (fmin < f1) ? fmin : f1;
                    if (!std::isnan(f) && (f < min_ff1)) {
                        accpoint = (f <= fmin + gradproj * newstep * acctol);
                        fdiff = fmin - f;
                        fmin = f;
                        oldstep = newstep;
                    } else {
                        if (f1 < fmin) {
                            for (int i = 0; i < n; ++i) bvec[i] = par[i] + steplength * t_vec[i];
                            accpoint = (f1 <= fmin + gradproj * steplength * acctol);
                            fdiff = fmin - f1;
                            fmin = f1;
                            oldstep = steplength;
                        } else {
                            fdiff = std::numeric_limits<double>::quiet_NaN();
                            accpoint = false;
                        }
                    }
                    if (!accpoint) {
                        keepgoing = false;
                        break;
                    }
                } else {
                    if (cycle == 1) {
                        break;
                    }
                }
            }

            if (std::isnan(fdiff) && std::isnan(fdiff_old)) naD_num += 1;
            else naD_num = 0;
        }
        if (oldstep < acctol) oldstep = acctol;
        if (oldstep > 1.0) oldstep = 1.0;
    }

    std::memcpy(par_out, par.data(), static_cast<size_t>(n) * sizeof(double));
    return fmin;
}

} // namespace az_bp_cg

// 0-ULP exact port of BayesPrism:::optimize.psi (Rcgminu + MAP objective/grad + transform.phi).
// [[Rcpp::export]]
Rcpp::List az_bayesprism_optimize_psi(Rcpp::NumericMatrix phi,
                                      Rcpp::NumericMatrix Z_gt,
                                      double prior_num,
                                      int maxit,
                                      double tol,
                                      int maxNA,
                                      int n_cores) {
    const int T = phi.nrow();
    const int G = phi.ncol();
    if (T <= 0 || G <= 0 || Z_gt.nrow() != G || Z_gt.ncol() != T)
        Rcpp::stop("Inconsistent optimize.psi dimensions");

    // Extract contiguous row-major phi (T x G) and Z_t column sums once.
    std::vector<double> phi_rm(static_cast<size_t>(T) * static_cast<size_t>(G));
    std::vector<double> z_t_vec(static_cast<size_t>(T));
    const double* phi_src = phi.begin();
    const double* z_src = Z_gt.begin();
    for (int t = 0; t < T; ++t) {
        double* dst_row = phi_rm.data() + static_cast<size_t>(t) * static_cast<size_t>(G);
        for (int g = 0; g < G; ++g) {
            dst_row[g] = phi_src[static_cast<R_xlen_t>(g) * T + t];
        }
        const double* z_col = z_src + static_cast<R_xlen_t>(t) * G;
        long double zt_ld = 0.0L;
        for (int g = 0; g < G; ++g) zt_ld += static_cast<long double>(z_col[g]);
        z_t_vec[static_cast<size_t>(t)] = static_cast<double>(zt_ld);
    }

    std::vector<double> psi_rm(static_cast<size_t>(T) * static_cast<size_t>(G));
    std::vector<double> vals(static_cast<size_t>(T), 0.0);

    int use_threads = (n_cores > 1) ? n_cores : 1;
    if (use_threads > T) use_threads = T;
    if (!az_bp_cg::omp_fork_safe()) use_threads = 1;

    auto solve_one = [&](int t, bool check_intr) {
        const double* phi_row = phi_rm.data() + static_cast<size_t>(t) * static_cast<size_t>(G);
        const double* z_col = z_src + static_cast<R_xlen_t>(t) * G;
        std::vector<double> gamma_row(static_cast<size_t>(G));
        vals[static_cast<size_t>(t)] = az_bp_cg::rcgminu_one(
            phi_row, z_col, z_t_vec[static_cast<size_t>(t)], prior_num, G,
            maxit, tol, maxNA, check_intr, gamma_row.data());

        double max_abs = 0.0;
        for (int g = 0; g < G; ++g) {
            const double a = std::fabs(gamma_row[g]);
            if (a > max_abs) max_abs = a;
        }
        if (max_abs > 20.0) {
            std::fill(gamma_row.begin(), gamma_row.end(), 0.0);
        }
        double stab = gamma_row[0];
        for (int g = 1; g < G; ++g) if (gamma_row[g] > stab) stab = gamma_row[g];
        double* psi_row = psi_rm.data() + static_cast<size_t>(t) * static_cast<size_t>(G);
        long double ps_sum = 0.0L;
        for (int g = 0; g < G; ++g) {
            const double v = phi_row[g] * std::exp(gamma_row[g] - stab);
            psi_row[g] = v;
            ps_sum += static_cast<long double>(v);
        }
        const double denom = static_cast<double>(ps_sum);
        for (int g = 0; g < G; ++g) psi_row[g] /= denom;
    };

#if defined(_OPENMP)
    if (use_threads > 1) {
        az_bp_cg::mark_omp_used();
        #pragma omp parallel for schedule(dynamic) num_threads(use_threads)
        for (int t = 0; t < T; ++t) {
            solve_one(t, false);
        }
    } else
#endif
    {
        for (int t = 0; t < T; ++t) {
            R_CheckUserInterrupt();
            solve_one(t, true);
        }
    }

    Rcpp::NumericMatrix psi(T, G);
    double* psi_out = psi.begin();
    long double val_sum_ld = 0.0L;
    for (int t = 0; t < T; ++t) {
        val_sum_ld += static_cast<long double>(vals[static_cast<size_t>(t)]);
        const double* src_row = psi_rm.data() + static_cast<size_t>(t) * static_cast<size_t>(G);
        for (int g = 0; g < G; ++g) {
            psi_out[static_cast<R_xlen_t>(g) * T + t] = src_row[g];
        }
    }

    return Rcpp::List::create(
        Rcpp::Named("psi") = psi,
        Rcpp::Named("value") = static_cast<double>(val_sum_ld)
    );
}
