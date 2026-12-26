#include <Rcpp.h>
#include <R_ext/Utils.h>

// One Gibbs transition. Use R's multinomial RNG in the original gene order.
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
        double sum = 0;
        for (int j = 0; j < k; ++j) {
            prob[j] = column[j] * theta[j];
            if (!(prob[j] >= 0)) Rcpp::stop("Invalid Gibbs probability");
            sum += prob[j];
        }
        if (!(sum > 0) || !R_FINITE(sum) || counts[g] < 0)
            Rcpp::stop("Invalid multinomial parameters");
        for (int j = 0; j < k; ++j) prob[j] /= sum;
        R::rmultinom(counts[g], prob.begin(), k, draw.begin());
        for (int j = 0; j < k; ++j) {
            totals[j] += draw[j];
            if (keep) z(g,j) = draw[j];
        }
    }
    return Rcpp::List::create(totals, z);
}
