#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3")
#endif
#include <Rcpp.h>
#include <cmath>
#include <R_ext/BLAS.h>
#ifndef _WIN32
#include <unistd.h>
#endif
// [[Rcpp::plugins(openmp)]]

// A forked child inherits libgomp state without the parent's worker threads.
static inline int safe_omp_workers(int workers) {
    if (workers <= 1) return 1;
#ifndef _WIN32
    const pid_t pid = getpid();
    static const pid_t az_zinb_omp_pid = pid;
    if (pid != az_zinb_omp_pid) return 1;
#endif
    return workers;
}

// Match zinbwave's four log1pexp regions, including its high-tail rounding.
static inline double softplus(double x) {
    if (x > 33.3) return x;
    const double e = std::exp(x);
    return x > 18 ? x + 1/e : (x > -37 ? std::log1p(e) : e);
}

// 0-ULP inline NB(0; t, m) log-density matching R's Rf_dnbinom_mu(0, t, m, 1).
static inline double dnbinom_mu_zero(double t, double m) {
    if (!std::isfinite(m) || m < 0.0 || !std::isfinite(t) || t <= 0.0)
        return Rf_dnbinom_mu(0.0, t, m, 1);
    if (m == 0.0) return 0.0;
    if (t < m) return t * std::log(t / (t + m));
    const double r = m / (t + m);
    return t * (r < 5e-17 ? -r : std::log1p(-r));
}

// Inline R nmath stirlerr(n) for n >= 1 matching R's src/nmath/stirlerr.c.
static inline double r_stirlerr(double n) {
    static const double S0 = 0.083333333333333333333;
    static const double S1 = 0.00277777777777777777778;
    static const double S2 = 0.00079365079365079365079365;
    static const double S3 = 0.000595238095238095238095238;
    static const double S4 = 0.0008417508417508417508417508;
    static const double S5 = 0.0019175269175269175269175262;
    static const double S6 = 0.0064102564102564102564102561;
    static const double S7 = 0.029550653594771241830065352;
    static const double S8 = 0.17964437236883057316493850;
    static const double S9 = 1.3924322169059011164274315;
    static const double S10 = 13.402864044168391994478957;
    static const double S11 = 156.84828462600201730636509;
    static const double S12 = 2193.1033333333333333333333;
    static const double S13 = 36108.771253724989357173269;
    static const double S14 = 691472.26885131306710839498;
    static const double S15 = 15238221.539407416192283370;
    static const double S16 = 382900751.39141414141414141;
    static const double sferr_halves[31] = {
        0.0,
        0.1534264097200273452913848, 0.0810614667953272582196702,
        0.0548141210519176538961390, 0.0413406959554092940938221,
        0.03316287351993628748511048, 0.02767792568499833914878929,
        0.02374616365629749597132920, 0.02079067210376509311152277,
        0.01848845053267318523077934, 0.01664469118982119216319487,
        0.01513497322191737887351255, 0.01387612882307074799874573,
        0.01281046524292022692424986, 0.01189670994589177009505572,
        0.01110455975820691732662991, 0.010411265261972096497478567,
        0.009799416126158803298389475, 0.009255462182712732917728637,
        0.008768700134139385462952823, 0.008330563433362871256469318,
        0.007934114564314020547248100, 0.007573675487951840794972024,
        0.007244554301320383179543912, 0.006942840107209529865664152,
        0.006665247032707682442354394, 0.006408994188004207068439631,
        0.006171712263039457647532867, 0.005951370112758847735624416,
        0.005746216513010115682023589, 0.005554733551962801371038690
    };
    double nn;
    if (n <= 23.5) {
        nn = n + n;
        if (n <= 15.0 && (nn == (int)nn)) return sferr_halves[(int)nn];
        if (n <= 5.25) {
            double l_n = std::log(n);
            return std::lgamma(n) + n * (1.0 - l_n) + std::ldexp(l_n - M_LN_2PI, -1);
        }
        nn = n * n;
        if (n > 12.8) return (S0-(S1-(S2-(S3-(S4-(S5 -S6/nn)/nn)/nn)/nn)/nn)/nn)/n;
        if (n > 12.3) return (S0-(S1-(S2-(S3-(S4-(S5-(S6 -S7/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
        if (n >  8.9) return (S0-(S1-(S2-(S3-(S4-(S5-(S6-(S7 -S8/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
        if (n >  7.3) return (S0-(S1-(S2-(S3-(S4-(S5-(S6-(S7-(S8-(S9-S10/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
        if (n >  6.6) return (S0-(S1-(S2-(S3-(S4-(S5-(S6-(S7-(S8-(S9-(S10-(S11-S12/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
        if (n >  6.1) return (S0-(S1-(S2-(S3-(S4-(S5-(S6-(S7-(S8-(S9-(S10-(S11-(S12-(S13-S14/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
        return (S0-(S1-(S2-(S3-(S4-(S5-(S6-(S7-(S8-(S9-(S10-(S11-(S12-(S13-(S14-(S15-S16/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/nn)/n;
    } else {
        nn = n * n;
        if (n > 15.7e6) return S0 / n;
        if (n > 6180.0) return (S0 - S1 / nn) / n;
        if (n > 205.0)  return (S0 - (S1 - S2 / nn) / nn) / n;
        if (n > 86.0)   return (S0 - (S1 - (S2 - S3 / nn) / nn) / nn) / n;
        if (n > 27.0)   return (S0 - (S1 - (S2 - (S3 - S4 / nn) / nn) / nn) / nn) / n;
        return (S0 - (S1 - (S2 - (S3 - (S4 - S5 / nn) / nn) / nn) / nn) / nn) / n;
    }
}

// Inline R nmath bd0(x, np) deviance term matching R's src/nmath/bd0.c.
static inline double r_bd0(double x, double np) {
    if (std::fabs(x - np) < 0.1 * (x + np)) {
        double v = (x - np) / (x + np);
        double s = (x - np) * v;
        if (std::fabs(s) < DBL_MIN) return s;
        double ej = 2.0 * x * v;
        v *= v;
        for (int j = 1; j < 1000; ++j) {
            ej *= v;
            const double s_ = s;
            s += ej / ((j << 1) + 1);
            if (s == s_) return s;
        }
        return s;
    }
    return x * std::log(x / np) + np - x;
}

// Per-observation hoisted constants for y > 0 NB log-density (computed once per regression).
// kind: 0 = y==0, 1 = 0 < y < 1e-10*t (0-ULP R Poisson branch), 2 = 0-ULP hoisted dbinom_raw, 3 = fallback.
struct NBConst {
    double c1, c2, c3, n_yt, nx;
    unsigned char kind;
};

static inline NBConst make_nb_const_lg(double y, double t, double neg_lg_y1) {
    if (y == 0.0) return {0.0, 0.0, 0.0, 0.0, 0.0, 0};
    if (!std::isfinite(t) || t <= 0.0) return {0.0, 0.0, 0.0, 0.0, 0.0, 3};
    if (y < 1e-10 * t) {
        return {neg_lg_y1, std::log1p(y * (y - 1.0) / (2.0 * t)), 0.0, 0.0, 0.0, 1};
    }
    if (t < 1.0) return {0.0, 0.0, 0.0, 0.0, 0.0, 3};
    const double n_yt = y + t;
    const double nx = n_yt - t;
    if (!(nx >= 1.0) || !std::isfinite(n_yt)) return {0.0, 0.0, 0.0, 0.0, 0.0, 3};
    const double c_stirl = r_stirlerr(n_yt) - r_stirlerr(t) - r_stirlerr(nx);
    const double half_lf = 0.5 * (M_LN_2PI + std::log(t) + std::log1p(-t / n_yt));
    const double c_p = (y < t ? std::log1p(-y / (t + y)) : std::log(t / (t + y)));
    if (std::isfinite(c_stirl) && std::isfinite(half_lf) && std::isfinite(c_p))
        return {c_stirl, half_lf, c_p, n_yt, nx, 2};
    return {0.0, 0.0, 0.0, 0.0, 0.0, 3};
}

static inline NBConst make_nb_const(double y, double t) {
    if (y == 0.0) return {0.0, 0.0, 0.0, 0.0, 0.0, 0};
    if (!std::isfinite(t) || t <= 0.0) return {0.0, 0.0, 0.0, 0.0, 0.0, 3};
    if (y < 1e-10 * t) {
        return {-Rf_lgammafn(y + 1.0), std::log1p(y * (y - 1.0) / (2.0 * t)), 0.0, 0.0, 0.0, 1};
    }
    return make_nb_const_lg(y, t, 0.0);
}

static inline double eval_nb_hoisted(const NBConst& nb, double y, double t, double m) {
    if (!std::isfinite(m) || m < 0.0) return Rf_dnbinom_mu(y, t, m, 1);
    if (nb.kind == 0) {
        if (m == 0.0) return 0.0;
        if (t < m) return t * std::log(t / (t + m));
        const double r = m / (t + m);
        return t * (r < 5e-17 ? -r : std::log1p(-r));
    }
    if (nb.kind == 1) {
        if (m == 0.0) return -INFINITY;
        const double p = (t < m) ? std::log(t / (1.0 + t / m)) : std::log(m / (1.0 + m / t));
        return ((y * p - m) + nb.c1) + nb.c2;
    }
    if (nb.kind == 2) {
        if (m == 0.0) return -INFINITY;
        const double tm = t + m;
        const double p = t / tm;
        const double q = m / tm;
        if (p == 0.0 || q == 0.0) return Rf_dnbinom_mu(y, t, m, 1);
        const double lc = nb.c1 - r_bd0(t, nb.n_yt * p) - r_bd0(nb.nx, nb.n_yt * q);
        return nb.c3 + (lc - nb.c2);
    }
    return Rf_dnbinom_mu(y, t, m, 1);
}

namespace {
using Rcpp::NumericMatrix;
using Rcpp::NumericVector;
using Rcpp::List;
using Vec = std::vector<double>;

struct MinWorkspace {
    Vec h, g, step, old, delta, product;
    void resize(int n) {
        h.resize(size_t(n)*n);
        g.resize(n);
        step.resize(n);
        old.resize(n);
        delta.resize(n);
        product.resize(n);
    }
};

// Unconstrained minimization with stats::optim's BFGS defaults. Preserve
// vmmin's rounding, including the final trial point on a stalled step.
template<class Objective>
bool minimize(Vec& x, Objective& model, MinWorkspace& ws) {
    const int n=x.size();
    const double tol=std::sqrt(DBL_EPSILON);
    ws.resize(n);
    Vec &h=ws.h, &g=ws.g, &step=ws.step, &old=ws.old, &delta=ws.delta, &product=ws.product;
    double trial=model.value(x), best=trial;
    if (!std::isfinite(best)) return false;
    model.gradient(x,g);
    int age=0;
    for (int iter=1; iter<100;) {
        if (!age) {
            std::fill(h.begin(),h.end(),0.);
            for (int i=0;i<n;++i) h[i*n+i]=1.;
        }
        double slope=0;
        for (int i=0;i<n;++i) {
            if (!std::isfinite(g[i])) return false;
            double d=0;
            for (int j=0;j<n;++j) d-=h[i*n+j]*g[j];
            step[i]=d;
            slope+=d*g[i];
        }
        bool progress=false;
        double scale=1;
        if (slope<0) {
            old=x;
            for (;;) {
                bool changed=false;
                for (int i=0;i<n;++i) {
                    x[i]=old[i]+scale*step[i];
                    if (!std::isfinite(x[i])) return false;
                    changed |= (10.+old[i]!=10.+x[i]);
                }
                if (!changed) break;
                trial=model.value(x);
                if (std::isfinite(trial) && trial<=best+slope*scale*1e-4) {
                    progress=true;
                    break;
                }
                scale*=.2;
            }
            if (!(std::abs(trial-best)>tol*(std::abs(best)+tol))) {
                best=trial;
                progress=false;
            }
        }
        if (!progress) {
            if (!age) break;
            age=0;
            continue;
        }
        best=trial;
        delta=g;
        model.gradient(x,g);
        ++iter;
        double curvature=0;
        for (int i=0;i<n;++i) {
            step[i]*=scale;
            delta[i]=g[i]-delta[i];
            curvature+=step[i]*delta[i];
        }
        if (!(curvature>0) || ++age>2*n) {
            age=0;
            continue;
        }
        double quadratic=0;
        for (int i=0;i<n;++i) {
            double v=0;
            for (int j=0;j<n;++j) v+=h[i*n+j]*delta[j];
            product[i]=v;
            quadratic+=v*delta[i];
        }
        const double factor=1.+quadratic/curvature;
        for (int i=0;i<n;++i) {
            const double fs_i = factor*step[i], p_i = product[i], s_i = step[i];
            double *hi = h.data() + size_t(i)*n;
            for (int j=0;j<=i;++j) {
                const double val = hi[j] + (fs_i*step[j] - p_i*step[j] - s_i*product[j])/curvature;
                hi[j] = val;
                h[size_t(j)*n+i] = val;
            }
        }
    }
    return true;
}
}

namespace {
// Brent minimization on zinbwave's fixed interval with optimize()'s tolerance.
template<class F>
double commonMinimum(F loss) {
    const double golden=(3-std::sqrt(5.))*.5;
    double lo=-100, hi=100, last=0, span=0;
    struct Point { double x,f; };
    double start=lo+golden*(hi-lo);
    Point best{start,loss(start)}, second=best, third=best;
    for (;;) {
        const double x=best.x, mid=(lo+hi)*.5;
        const double tol=std::sqrt(DBL_EPSILON)*std::abs(x)+std::sqrt(std::sqrt(DBL_EPSILON))/3;
        if (std::abs(x-mid)<=2*tol-(hi-lo)*.5) return x;
        bool interpolate=false;
        if (std::abs(span)>tol) {
            double a=(x-second.x)*(best.f-third.f);
            double b=(x-third.x)*(best.f-second.f);
            double num=(x-third.x)*b-(x-second.x)*a;
            double den=2*(b-a);
            if (den>0) num=-num;
            den=std::abs(den);
            interpolate=std::abs(num)<std::abs(.5*den*span) &&
                        num>den*(lo-x) && num<den*(hi-x);
            if (interpolate) {
                span=last;
                last=num/den;
                if ((x+last)-lo<2*tol || hi-(x+last)<2*tol)
                    last=x>=mid ? -tol:tol;
            }
        }
        if (!interpolate) {
            span=(x<mid?hi:lo)-x;
            last=golden*span;
        }
        double u=x+(std::abs(last)>=tol ? last:(last>0?tol:-tol));
        Point candidate{u,loss(u)};
        if (candidate.f<=best.f) {
            (u<x?hi:lo)=x;
            third=second;
            second=best;
            best=candidate;
        } else {
            (u<x?lo:hi)=u;
            if (candidate.f<=second.f || second.x==x) {
                third=second;
                second=candidate;
            } else if (candidate.f<=third.f || third.x==x || third.x==second.x)
                third=candidate;
        }
    }
}

struct Dispersion {
    const double *y,*mu,*eta;
    int n,genes,workers;
    double epsilon;
    Vec logp,terms;
    const Rcpp::Function *var_fn;
    const Rcpp::Function *mean_fn;

    double score(size_t begin,size_t end) const {
        long double pos=0,zero=0,norm=0;
        for (size_t i=begin;i<end;++i) {
            if (!eta || y[i]>0) pos+=logp[i];
            else zero+=logp[i]+softplus(eta[i]-logp[i]);
            if (eta) norm-=softplus(eta[i]);
        }
        return double(pos)+double(zero)+double(norm);
    }
    double common() {
        workers = safe_omp_workers(workers);
        // The normalization depends only on the fixed logit matrix.
        long double norm=0;
        const size_t total=size_t(n)*genes;
        if (eta) for (size_t i=0;i<total;++i) norm-=softplus(eta[i]);
        const int MAX_TAB=8192;
        std::vector<unsigned char> used(MAX_TAB+1,0);
        std::vector<int> y_code(total);
        Vec log_mu(total, 0.0);
        int max_small=0;
        bool mu_valid=true;
        for (size_t i=0;i<total;++i) {
            const double mi=mu[i];
            if (!std::isfinite(mi) || mi<0.0) mu_valid=false;
            const double yi=y[i];
            if (yi==0.0) {
                y_code[i]=0;
            } else {
                if (mi>0.0 && std::isfinite(mi)) log_mu[i]=std::log(mi);
                if (yi>0.0 && yi<=MAX_TAB) {
                    const int ky=static_cast<int>(yi);
                    if (double(ky)==yi) {
                        y_code[i]=ky;
                        used[ky]=1;
                        if (ky>max_small) max_small=ky;
                    } else {
                        y_code[i]=-1;
                    }
                } else {
                    y_code[i]=-1;
                }
            }
        }
        std::vector<int> used_ks;
        used_ks.reserve(max_small);
        Vec neg_lg(max_small+1, 0.0);
        for (int k=1;k<=max_small;++k) {
            if (used[k]) {
                used_ks.push_back(k);
                neg_lg[k]=-Rf_lgammafn(double(k)+1.0);
            }
        }
        std::vector<NBConst> c_tab(max_small+1);
        const int *yc=y_code.data();
        const double *lm=log_mu.data();
        auto eval_one = [&](size_t i, double t, bool t_ok, const NBConst *ct) -> double {
            const int code=yc[i];
            const double mi=mu[i];
            if (code==0) {
                double lp;
                if (mu_valid && t_ok) {
                    if (mi==0.0) lp=0.0;
                    else if (t<mi) lp=t*std::log(t/(t+mi));
                    else {
                        const double r=mi/(t+mi);
                        lp=t*(r<5e-17?-r:std::log1p(-r));
                    }
                } else {
                    lp=dnbinom_mu_zero(t,mi);
                }
                return eta ? lp+softplus(eta[i]-lp) : lp;
            }
            if (code>0) {
                const NBConst& nb=ct[code];
                if (nb.kind==1 && mu_valid && mi>0.0) {
                    double p;
                    if (t<mi) p=std::log(t/(1.0+t/mi));
                    else {
                        const double u=1.0+mi/t;
                        p=(u==1.0)?lm[i]:std::log(mi/u);
                    }
                    return ((y[i]*p-mi)+nb.c1)+nb.c2;
                }
                return eval_nb_hoisted(nb,y[i],t,mi);
            }
            return Rf_dnbinom_mu(y[i],t,mi,1);
        };
        return commonMinimum([&](double z) {
            const double t=std::exp(z);
            const bool t_ok=std::isfinite(t) && t>0.0;
            for (int k : used_ks) c_tab[k]=make_nb_const_lg(double(k),t,neg_lg[k]);
            const NBConst *ct=c_tab.data();
            long double pos=0,zero=0;
            if (workers<=1) {
                for (size_t i=0;i<total;++i) {
                    const double v=eval_one(i,t,t_ok,ct);
                    if (!eta || yc[i]) pos+=v;
                    else zero+=v;
                }
            } else {
                #ifdef _OPENMP
                #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
                #endif
                for (int j=0;j<genes;++j)
                    for (size_t i=size_t(j)*n;i<size_t(j+1)*n;++i)
                        logp[i]=eval_one(i,t,t_ok,ct);
                for (size_t i=0;i<total;++i) {
                    if (!eta || yc[i]) pos+=logp[i];
                    else zero+=logp[i];
                }
            }
            double f=-(double(pos)+double(zero)+double(norm));
            return std::isfinite(f)?f:DBL_MAX;
        });
    }
    // The variance penalty couples all genes. Use R's two-pass statistics
    // on the main thread, preserving the exact variance and mean rounding.
    double value(const Vec& z) {
        #ifdef _OPENMP
        workers = safe_omp_workers(workers);
        #pragma omp parallel for if(workers > 1) num_threads(workers)
        #endif
        for (int j=0;j<genes;++j) {
            const double t=std::exp(z[j]);
            const size_t start=size_t(j)*n;
            for (size_t i=start;i<start+n;++i)
                logp[i]=y[i]==0.?dnbinom_mu_zero(t,mu[i]):Rf_dnbinom_mu(y[i],t,mu[i],1);
            terms[j]=score(start,start+n);
        }
        long double total=0;
        for (double term:terms) total+=term;
        if (genes==1) return -double(total);
        return -(double(total)-epsilon*Rcpp::as<double>((*var_fn)(z))/2);
    }
    void gradient(const Vec& z,Vec& g) {
        const double center=Rcpp::as<double>((*mean_fn)(z));
        #ifdef _OPENMP
        workers = safe_omp_workers(workers);
        #pragma omp parallel for if(workers > 1) num_threads(workers)
        #endif
        for (int j=0;j<genes;++j) {
            const double t=std::exp(z[j]), psi=Rf_digamma(t);
            long double positive=0,zero=0;
            for (size_t i=size_t(j)*n;i<size_t(j+1)*n;++i) {
                const double m=mu[i]+t;
                if (!eta || y[i]>0)
                    positive+=t*(Rf_digamma(y[i]+t)-psi+z[j]-std::log(m)+1-(y[i]+t)/m);
                else
                    zero+=t*(z[j]-std::log(m)+1-t/m)/(1+std::exp(eta[i]-logp[i]));
            }
            g[j]=-(double(positive)+double(zero)-
                   (genes>1 ? epsilon*(z[j]-center)/(genes-1):0.));
        }
    }
};

Vec dispersion(List spec,int workers) {
    NumericMatrix y=spec["y"],mu=spec["mu"];
    NumericVector eta=spec["eta"];
    int n=y.nrow(), genes=y.ncol();
    const bool is_common = Rcpp::as<bool>(spec["common"]);
    if (!n || !genes || mu.nrow()!=n || mu.ncol()!=genes ||
        (eta.size() && eta.size()!=y.size()) || (genes>46340 && !is_common))
        Rcpp::stop("Inconsistent dispersion dimensions");
    const size_t lp_sz = (is_common && workers <= 1) ? 0 : size_t(y.size());
    Dispersion obj{y.begin(),mu.begin(),eta.size()?eta.begin():nullptr,n,genes,workers,
                   Rcpp::as<double>(spec["epsilon"]),Vec(lp_sz),Vec(is_common ? 0 : genes),
                   nullptr,nullptr};
    Vec z(genes,obj.common());
    if (!is_common) {
        Rcpp::Function var_fn = Rcpp::Environment::namespace_env("stats")["var"];
        Rcpp::Function mean_fn = Rcpp::Environment::base_env()["mean"];
        obj.var_fn = &var_fn;
        obj.mean_fn = &mean_fn;
        MinWorkspace ws;
        if (!minimize(z,obj,ws))
            Rcpp::stop("Invalid dispersion step");
    }
    return z;
}
}


namespace {
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
static inline void add_one_col(const double *data, int rows, double x0, double *out) {
    for (int i = 0; i < rows; ++i) {
        const double t = data[i] * x0;
        out[i] += t;
    }
}

// All pointers are materialized by the calling R thread. Match %*% on a
// column vector using the same BLAS as the host R.
struct Design {
    const double *data;
    int rows, cols;
    explicit Design(Rcpp::NumericMatrix x): data(x.begin()),rows(x.nrow()),cols(x.ncol()) {}
    void add(const double *x, Vec& out, Vec& tmp) const {
        if (!cols) return;
        if (cols == 1) {
            add_one_col(data, rows, x[0], out.data());
            return;
        }
        const double one=1, zero=0;
        const int inc=1;
        F77_CALL(dgemv)("N",&rows,&cols,&one,data,&rows,x,&inc,&zero,tmp.data(),&inc FCONE);
        for (int i=0;i<rows;++i) out[i]+=tmp[i];
    }
    double project(const Vec& u,int j) const {
        long double sum=0;
        for (int i=0;i<rows;++i) sum+=data[j*rows+i]*u[i];
        return double(sum);
    }
};

struct Regression {
    Design a,p,b,q;
    const double *y,*offset,*logit,*penalty;
    const double *z;
    int stride;
    bool zinb;
    Vec mu,eta,tmp,u,v,zeroLog;
    const double *theta, *logTheta;
    std::vector<int> zeroIdx, posIdx;
    std::vector<NBConst> posConst;
    void prepare() {
        const int n=a.rows;
        tmp.resize(n);
        zeroLog.resize(n);
        u.resize(n);
        v.resize(n);
        zeroIdx.clear();
        posIdx.clear();
        posConst.clear();
        zeroIdx.reserve(n);
        posIdx.reserve(n);
        posConst.reserve(n);
        for (int i=0;i<n;++i) {
            if (y[i]==0.0) zeroIdx.push_back(i);
            else {
                posIdx.push_back(i);
                posConst.push_back(make_nb_const(y[i],theta[i*stride]));
            }
        }
    }
    double value(const Vec& x) {
        const int n=a.rows;
        mu.assign(offset,offset+n);
        if (zinb) eta.assign(logit,logit+n);
        a.add(x.data(),mu,tmp);
        if (zinb) p.add(x.data()+a.cols,eta,tmp);
        const double *shared=x.data()+a.cols+p.cols;
        b.add(shared,mu,tmp);
        if (zinb) q.add(shared,eta,tmp);
        for (int i=0;i<n;++i) mu[i]=std::exp(mu[i]);
        long double pos=0,zero=0,norm=0,cost=0;
        const size_t npos=posIdx.size();
        for (size_t k=0;k<npos;++k) {
            const int i=posIdx[k];
            pos+=eval_nb_hoisted(posConst[k],y[i],theta[i*stride],mu[i]);
        }
        const size_t nzero=zeroIdx.size();
        if (zinb) {
            for (size_t k=0;k<nzero;++k) {
                const int i=zeroIdx[k];
                const double lp=dnbinom_mu_zero(theta[i*stride],mu[i]);
                zeroLog[i]=lp;
                zero+=lp+softplus(eta[i]-lp);
            }
            for (int i=0;i<n;++i) norm-=softplus(eta[i]);
        } else {
            for (size_t k=0;k<nzero;++k) {
                const int i=zeroIdx[k];
                pos+=dnbinom_mu_zero(theta[i*stride],mu[i]);
            }
        }
        for (size_t j=0;j<x.size();++j) cost+=penalty[j]*(x[j]*x[j]);
        return -(double(pos)+double(zero)+double(norm)-double(cost)/2);
    }
    void gradient(const Vec& x,Vec& g) {
        const size_t npos=posIdx.size(), nzero=zeroIdx.size();
        if (!zinb) {
            for (int i=0;i<a.rows;++i) {
                const double m=mu[i], t=theta[i*stride];
                u[i]=y[i]-m*(y[i]+t)/(m+t);
            }
        } else {
            for (size_t k=0;k<npos;++k) {
                const int i=posIdx[k];
                const double m=mu[i], t=theta[i*stride];
                u[i]=y[i]-m*(y[i]+t)/(m+t);
                const double ne=-eta[i];
                v[i]=(ne<-37.0)?-1.0:(ne>709.782712893384?-0.0:-1.0/(1.0+std::exp(ne)));
            }
            for (size_t k=0;k<nzero;++k) {
                const int i=zeroIdx[k];
                const double m=mu[i], t=theta[i*stride];
                const double neg_e=-eta[i];
                const double em=std::exp(neg_e);
                const double qv=1.0/(1.0+em);
                const double sp_neg=(neg_e>33.3)?neg_e:(neg_e>18.0?neg_e+1.0/em:(neg_e>-37.0?std::log1p(em):em));
                const double lp=zeroLog[i];
                const double ln=neg_e-sp_neg;
                const double lnlp=ln+lp;
                const double e_lnlp=(lnlp<-745.1332191019412)?0.0:std::exp(lnlp);
                const double d=qv+e_lnlp;
                const double mt=m+t;
                const double log_mt=(mt==t)?logTheta[i*stride]:std::log(mt);
                const double u_arg=-std::log(d)+ln+lp+z[i*stride]-log_mt+std::log(m);
                u[i]=(u_arg<-745.1332191019412)?-0.0:-std::exp(u_arg);
                const double e_lp=(lp<-745.1332191019412)?0.0:std::exp(lp);
                v[i]=(1.0-e_lp)*qv*(1.0-qv)/d;
            }
        }
        int k=0;
        for (int j=0;j<a.cols;++j) g[k++]=a.project(u,j);
        for (int j=0;j<p.cols;++j) g[k++]=p.project(v,j);
        for (int j=0;j<b.cols;++j) g[k++]=b.project(u,j)+(zinb?q.project(v,j):0.);
        for (size_t j=0;j<x.size();++j) g[j]=-(g[j]-penalty[j]*x[j]);
    }
};
}

namespace {


NumericMatrix batch(List spec,int workers) {
    NumericMatrix y=spec["y"], initial=spec["initial"], offset=spec["offset"],
                  logit=spec["logit"], a=spec["a"],p=spec["p"],b=spec["b"],q=spec["q"];
    NumericVector z=spec["z"],penalty=spec["eps"];
    const bool left=spec["left"], zinb=spec["zinb"];
    const int n=y.nrow(), count=y.ncol(), d=initial.nrow();
    if (!n || !count || !d || d>46340 || initial.ncol()!=count ||
        penalty.size()!=d || z.size()!=(left?n:count) ||
        a.nrow()!=n || p.nrow()!=n || b.nrow()!=n || q.nrow()!=n ||
        (zinb && b.ncol()!=q.ncol()) || d!=a.ncol()+p.ncol()+b.ncol() ||
        offset.nrow()!=n || offset.ncol()!=count ||
        logit.nrow()!=n || logit.ncol()!=count)
        Rcpp::stop("Inconsistent regression dimensions");
    NumericMatrix result(d,count);
    const Design A(a),P(p),B(b),Q(q);
    const double *Y=y.begin(), *C=offset.begin(), *D=logit.begin(),
                 *Z=z.begin(), *E=penalty.begin(), *start=initial.begin();
    double *out=result.begin();
    Vec theta(z.size()), logTheta(z.size());
    for (size_t i=0;i<size_t(z.size());++i) {
        theta[i]=std::exp(Z[i]);
        logTheta[i]=std::log(theta[i]);
    }
    int failed=0;
    #ifdef _OPENMP
    workers = safe_omp_workers(workers);
    #pragma omp parallel if(workers > 1) num_threads(workers) reduction(|:failed)
    #endif
    {
        Regression model{A,P,B,Q,nullptr,nullptr,nullptr,E,nullptr,int(left),zinb};
        MinWorkspace ws;
        Vec x(d);
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic,1)
        #endif
        for (int j=0;j<count;++j) {
            try {
                const size_t i=size_t(j)*n, k=size_t(j)*d;
                model.y=Y+i;
                model.offset=C+i;
                model.logit=D+i;
                model.z=Z+(left?0:j);
                model.theta=theta.data()+(left?0:j);
                model.logTheta=logTheta.data()+(left?0:j);
                model.prepare();
                std::copy(start+k,start+k+d,x.begin());
                if (!minimize(x,model,ws)) failed=1;
                std::copy(x.begin(),x.end(),out+k);
            } catch (...) { failed=1; }
        }
    }
    if (failed) Rcpp::stop("Non-finite or unavailable regression step");
    return result;
}

struct RidgeModel {
    const double *X, *Xt, *y, *off, *eps;
    int m, d;
    bool binom;
    Vec eta, w;
    double value(const Vec& b) {
        if (d == 1) {
            const double b0 = b[0];
            if (off) {
                for (int i = 0; i < m; ++i) eta[i] = (X[i] * b0) + off[i];
            } else {
                for (int i = 0; i < m; ++i) eta[i] = X[i] * b0;
            }
        } else {
            const double one = 1.0, zero = 0.0;
            const int inc = 1;
            F77_CALL(dgemv)("N", &m, &d, &one, X, &m, b.data(), &inc, &zero, eta.data(), &inc FCONE);
            if (off) for (int i = 0; i < m; ++i) eta[i] += off[i];
        }
        long double l = 0, pen = 0;
        if (!binom) {
            for (int i = 0; i < m; ++i) {
                const double r = y[i] - eta[i];
                l += r * r;
            }
            for (int j = 0; j < d; ++j) pen += eps[j] * (b[j] * b[j]);
            return double(l) / 2.0 + double(pen) / 2.0;
        } else {
            for (int i = 0; i < m; ++i) l += (-y[i] * eta[i]) + softplus(eta[i]);
            for (int j = 0; j < d; ++j) pen += eps[j] * (b[j] * b[j]);
            return double(l) + double(pen) / 2.0;
        }
    }
    void gradient(const Vec& b, Vec& g) {
        if (!binom) {
            for (int i = 0; i < m; ++i) w[i] = -y[i] + eta[i];
        } else {
            for (int i = 0; i < m; ++i) w[i] = -y[i] + 1.0 / (1.0 + std::exp(-eta[i]));
        }
        const double one = 1.0, zero = 0.0;
        const int inc = 1;
        F77_CALL(dgemv)("N", &d, &m, &one, Xt, &d, w.data(), &inc, &zero, g.data(), &inc FCONE);
        for (int j = 0; j < d; ++j) g[j] += eps[j] * b[j];
    }
};

NumericMatrix ridge_batch(List spec, int workers) {
    NumericMatrix Xmat = spec["x"], Ymat = spec["y"], initial = spec["initial"],
                  Offmat = spec["offset"];
    NumericVector eps = spec["eps"];
    const bool binom = spec["binom"], masked = spec["masked"];
    const int m_full = Xmat.nrow(), d = Xmat.ncol(), count = Ymat.ncol();
    const bool has_off = Offmat.size() > 0;
    if (!m_full || !count || !d || d > 46340 || Ymat.nrow() != m_full ||
        initial.nrow() != d || initial.ncol() != count || eps.size() != d ||
        (has_off && (Offmat.nrow() != m_full || Offmat.ncol() != count)))
        Rcpp::stop("Inconsistent ridge dimensions");
    NumericMatrix result(d, count);
    const double *X = Xmat.begin(), *Y = Ymat.begin(), *start = initial.begin(),
                 *Off = has_off ? Offmat.begin() : nullptr, *E = eps.begin();
    double *out = result.begin();
    Vec Xt_full;
    if (!masked) {
        Xt_full.resize(size_t(d) * m_full);
        for (int k = 0; k < d; ++k)
            for (int i = 0; i < m_full; ++i)
                Xt_full[size_t(i) * d + k] = X[size_t(k) * m_full + i];
    }
    int failed = 0;
    #ifdef _OPENMP
    workers = safe_omp_workers(workers);
    #pragma omp parallel if(workers > 1) num_threads(workers) reduction(|:failed)
    #endif
    {
        MinWorkspace ws;
        Vec b(d);
        RidgeModel model{nullptr, nullptr, nullptr, nullptr, E, 0, d, binom, Vec(m_full), Vec(m_full)};
        Vec Xsub, Xtsub, ysub, offsub;
        if (masked) {
            Xsub.resize(size_t(m_full) * d);
            Xtsub.resize(size_t(m_full) * d);
            ysub.resize(m_full);
            if (has_off) offsub.resize(m_full);
        }
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
        #endif
        for (int j = 0; j < count; ++j) {
            try {
                const double *ycol = Y + size_t(j) * m_full;
                const double *ocol = has_off ? Off + size_t(j) * m_full : nullptr;
                if (!masked) {
                    model.X = X;
                    model.Xt = Xt_full.data();
                    model.y = ycol;
                    model.off = ocol;
                    model.m = m_full;
                } else {
                    int m = 0;
                    for (int i = 0; i < m_full; ++i) {
                        if (std::isfinite(ycol[i])) {
                            ysub[m] = ycol[i];
                            if (has_off) offsub[m] = ocol[i];
                            for (int k = 0; k < d; ++k)
                                Xtsub[size_t(m) * d + k] = X[size_t(k) * m_full + i];
                            ++m;
                        }
                    }
                    if (!m) { failed = 1; continue; }
                    for (int k = 0; k < d; ++k)
                        for (int r = 0; r < m; ++r)
                            Xsub[size_t(k) * m + r] = Xtsub[size_t(r) * d + k];
                    model.X = Xsub.data();
                    model.Xt = Xtsub.data();
                    model.y = ysub.data();
                    model.off = has_off ? offsub.data() : nullptr;
                    model.m = m;
                }
                const size_t k0 = size_t(j) * d;
                std::copy(start + k0, start + k0 + d, b.begin());
                if (!minimize(b, model, ws)) failed = 1;
                std::copy(b.begin(), b.end(), out + k0);
            } catch (...) { failed = 1; }
        }
    }
    if (failed) Rcpp::stop("Non-finite or unavailable ridge step");
    return result;
}
}

// R owns the model slots, matrix products, and trace-norm SVD. Only these
// coarse operations cross the boundary, always outside parallel regions.
// [[Rcpp::export(rng = false)]]
Rcpp::NumericVector az_zinb_optimize(Rcpp::List spec, int workers) {
    if (workers<1) Rcpp::stop("Invalid worker count");
    if (spec.containsElementNamed("ridge"))
        return ridge_batch(spec,workers);
    if (!spec.containsElementNamed("prepare"))
        return Rcpp::wrap(dispersion(spec,workers));
    Rcpp::Function prepare=spec["prepare"],right=spec["right"],
                   left=spec["left"],finish=spec["finish"];
    const int iterations=spec["iterations"];
    const double tolerance=spec["tolerance"];
    double previous=0;
    Vec z;
    Vec ll_logp;
    for (int iter=0;iter<iterations;++iter) {
        Rcpp::checkUserInterrupt();
        List state=prepare();
        NumericMatrix y=state["y"],mu=state["mu"];
        NumericVector eta=state["eta"],theta=state["theta"];
        if (mu.size()!=y.size() || theta.size()!=y.ncol() ||
            (eta.size() && eta.size()!=y.size())) Rcpp::stop("Invalid model shape");
        const double *Y=y.begin(),*M=mu.begin(),*T=theta.begin();
        const int genes=y.ncol(),n=y.nrow();
        const size_t total=size_t(y.size());
        ll_logp.resize(total);
        const double *EP=eta.size()?eta.begin():nullptr;
        bool same_t = (genes > 0);
        for (int j=1;j<genes && same_t;++j) if (T[j]!=T[0]) same_t=false;
        if (same_t) {
            const double t0=T[0];
            const int MAX_TAB=8192;
            std::vector<NBConst> c_tab;
            std::vector<unsigned char> built;
            int max_k=0;
            for (size_t i=0;i<total;++i) {
                const double yi=Y[i];
                if (yi>0.0 && yi<=MAX_TAB) {
                    const int ky=static_cast<int>(yi);
                    if (double(ky)==yi && ky>max_k) max_k=ky;
                }
            }
            c_tab.resize(max_k+1);
            built.assign(max_k+1,0);
            for (size_t i=0;i<total;++i) {
                const double yi=Y[i];
                if (yi>0.0 && yi<=max_k) {
                    const int ky=static_cast<int>(yi);
                    if (double(ky)==yi && !built[ky]) {
                        c_tab[ky]=make_nb_const(yi,t0);
                        built[ky]=1;
                    }
                }
            }
            const NBConst *ct=c_tab.data();
            const unsigned char *bt=built.data();
            #ifdef _OPENMP
            workers = safe_omp_workers(workers);
            #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
            #endif
            for (int j=0;j<genes;++j)
                for (size_t i=size_t(j)*n;i<size_t(j+1)*n;++i) {
                    const double yi=Y[i];
                    if (yi==0.0) ll_logp[i]=dnbinom_mu_zero(t0,M[i]);
                    else if (yi<=max_k && double(static_cast<int>(yi))==yi && bt[static_cast<int>(yi)])
                        ll_logp[i]=eval_nb_hoisted(ct[static_cast<int>(yi)],yi,t0,M[i]);
                    else ll_logp[i]=Rf_dnbinom_mu(yi,t0,M[i],1);
                }
        } else {
            #ifdef _OPENMP
            workers = safe_omp_workers(workers);
            #pragma omp parallel for if(workers > 1) num_threads(workers)
            #endif
            for (int j=0;j<genes;++j)
                for (size_t i=size_t(j)*n;i<size_t(j+1)*n;++i)
                    ll_logp[i]=Y[i]==0.?dnbinom_mu_zero(T[j],M[i]):Rf_dnbinom_mu(Y[i],T[j],M[i],1);
        }
        long double pos=0,zero=0,norm=0;
        for (size_t i=0;i<total;++i) {
            if (!EP || Y[i]>0) pos+=ll_logp[i];
            else zero+=ll_logp[i]+softplus(EP[i]-ll_logp[i]);
            if (EP) norm-=softplus(EP[i]);
        }
        const double current=(double(pos)+double(zero)+double(norm))-Rcpp::as<double>(state["penalty"]);
        if (!std::isfinite(current)) Rcpp::stop("Non-finite likelihood");
        if (iter && std::abs((current-previous)/previous)<tolerance) break;
        previous=current;
        z=dispersion(state,workers);
        List genespec=right(z);
        NumericMatrix coefficients=batch(genespec,workers);
        List cellspec=left(coefficients);
        NumericMatrix cleft=batch(cellspec,workers);
        finish(cleft);
    }
    return Rcpp::wrap(z);
}
