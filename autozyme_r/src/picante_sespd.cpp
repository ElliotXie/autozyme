// [[Rcpp::depends(Rcpp)]]
// [[Rcpp::plugins(openmp)]]
//
// Kernels for the picante_sespd patch (inst/patches/picante_sespd/patch.R).
// Lifted from converged, audit-hardened task `test_picante_sespd`.
//
// Algorithms:
//   - az_picante_build_tree_paths_cpp: precomputes CSR root-to-tip edge paths
//     once per tree topology, replacing per-community ape::drop.tip + node.age.
//   - az_picante_pd_only_cpp: evaluates Faith's PD (include.root = TRUE) for
//     all communities with 64-bit size_t indexing, bounded <= 8 MB community-
//     blocked scratch, and Neumaier compensated edge-length summation.
//   - az_picante_summarize_ses_cpp: two-pass mean/sd and 16*DBL_EPSILON
//     tie-tolerant rank/p-value for non-default include.root = TRUE null models.
//   - az_picante_pd_taxa_labels_cpp: draws all runs x n_tips shuffles serially
//     via R_unif_index() (exact R >= 3.6 sample() rejection parity and exact
//     post-call .Random.seed), then evaluates PD replicates across OpenMP
//     threads (serial fallback when n_threads == 1 or built without OpenMP).
//
// Portability: OpenMP pragmas and <omp.h> are guarded by #ifdef _OPENMP;
// portable standard C++17 flags only; checked std::malloc with atomic failure flag
// inside the OpenMP region so OOM produces a clean R error instead of abort.

#include <Rcpp.h>
#include <R_ext/Random.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace Rcpp;

namespace {

// Choose community block size so per-thread edge_covered scratch stays <= 8 MB
// even on huge (thousands of communities x >100k-tip) phylogenies, while
// remaining a single pass (blk == n_comm) for all ordinary inputs.
inline int az_picante_choose_comm_block(int n_comm, int n_edges) {
  if (n_comm <= 1 || n_edges <= 0) return n_comm > 0 ? n_comm : 1;
  size_t cap_bytes = (size_t)8 * 1024 * 1024;
  size_t max_blk = cap_bytes / (size_t)n_edges;
  if (max_blk < 1) max_blk = 1;
  if (max_blk > 128 && (size_t)n_comm * (size_t)n_edges > cap_bytes) max_blk = 128;
  return (int)((size_t)n_comm < max_blk ? (size_t)n_comm : max_blk);
}

// Reusable inner kernel: given a 0-based tip permutation vector perm[0..n_tips-1],
// compute Faith's PD per community in bounded-memory chunks of c_blk communities
// into pd_out[0..n_comm-1].
inline void az_picante_pd_one_rep(const int* perm,
                                  const int n_tips, const int n_comm, const int n_edges,
                                  const int* tip_to_species_orig,
                                  const int* path_idx, const int* path_offsets,
                                  const double* edge_length, const int* presence_pa,
                                  const int presence_lda,
                                  const int* empty_mask, double* pd_out,
                                  unsigned char* edge_covered, int c_blk) {
  for (int c0 = 0; c0 < n_comm; c0 += c_blk) {
    int blk = (c0 + c_blk <= n_comm) ? c_blk : (n_comm - c0);
    std::memset(edge_covered, 0, (size_t)blk * (size_t)n_edges);
    for (int t = 0; t < n_tips; ++t) {
      int orig_idx = perm[t];
      int s = tip_to_species_orig[orig_idx];
      if (s == NA_INTEGER) continue;
      s -= 1;
      int e_start = path_offsets[t];
      int e_end   = path_offsets[t + 1];
      const int* pres_col = presence_pa + (size_t)s * (size_t)presence_lda + c0;
      for (int bc = 0; bc < blk; ++bc) {
        if (pres_col[bc] > 0) {
          size_t base = (size_t)bc * (size_t)n_edges;
          for (int k = e_start; k < e_end; ++k) {
            edge_covered[base + (size_t)(path_idx[k] - 1)] = 1;
          }
        }
      }
    }
    for (int bc = 0; bc < blk; ++bc) {
      int c = c0 + bc;
      if (empty_mask[c]) {
        pd_out[c] = 0.0;
        continue;
      }
      double pd = 0.0;
      double comp = 0.0;
      size_t base = (size_t)bc * (size_t)n_edges;
      for (int e = 0; e < n_edges; ++e) {
        if (edge_covered[base + (size_t)e]) {
          double x = edge_length[e];
          double t = pd + x;
          comp += (std::fabs(pd) >= std::fabs(x)) ? ((pd - t) + x) : ((x - t) + pd);
          pd = t;
        }
      }
      pd_out[c] = pd + comp;
    }
  }
}

} // namespace

// [[Rcpp::export(rng = false)]]
List az_picante_build_tree_paths_cpp(IntegerMatrix tree_edge, int n_tips) {
  int n_edges = tree_edge.nrow();
  int n_nodes = 0;
  for (int e = 0; e < n_edges; ++e) {
    int p = tree_edge(e, 0), c = tree_edge(e, 1);
    if (p > n_nodes) n_nodes = p;
    if (c > n_nodes) n_nodes = c;
  }
  std::vector<int> parent_of(n_nodes + 1, 0);
  std::vector<int> edge_to_child(n_nodes + 1, 0);
  for (int e = 0; e < n_edges; ++e) {
    int child = tree_edge(e, 1);
    parent_of[child]     = tree_edge(e, 0);
    edge_to_child[child] = e + 1;  // 1-based edge index
  }
  IntegerVector path_offsets(n_tips + 1);
  path_offsets[0] = 0;
  size_t total_len = 0;
  for (int t = 1; t <= n_tips; ++t) {
    int node = t;
    while (parent_of[node] > 0) {
      ++total_len;
      node = parent_of[node];
    }
    // An empty list signals that the CSR offsets cannot fit in R integers.
    if (total_len > static_cast<size_t>(INT_MAX)) return List::create();
    path_offsets[t] = static_cast<int>(total_len);
  }
  IntegerVector path_idx(static_cast<int>(total_len));
  int pos = 0;
  for (int t = 1; t <= n_tips; ++t) {
    int node = t;
    while (parent_of[node] > 0) {
      path_idx[pos++] = edge_to_child[node];
      node = parent_of[node];
    }
  }
  return List::create(Named("path_idx") = path_idx,
                      Named("path_offsets") = path_offsets);
}

// [[Rcpp::export(rng = false)]]
NumericVector az_picante_pd_only_cpp(IntegerMatrix presence_pa,
                                     IntegerVector tip_to_species_orig,
                                     IntegerVector path_idx,
                                     IntegerVector path_offsets,
                                     NumericVector edge_length,
                                     LogicalVector empty_mask) {
  int n_tips  = tip_to_species_orig.size();
  int n_comm  = presence_pa.nrow();
  int n_edges = edge_length.size();
  NumericVector pd_out(n_comm);
  std::vector<int> perm(n_tips);
  for (int t = 0; t < n_tips; ++t) perm[t] = t;
  int c_blk = az_picante_choose_comm_block(n_comm, n_edges);
  size_t scratch_bytes = (size_t)c_blk * (size_t)(n_edges > 0 ? n_edges : 1);
  unsigned char* edge_covered = (unsigned char*)std::malloc(scratch_bytes);
  if (!edge_covered) {
    stop("az_picante_pd_only_cpp: out of memory allocating edge_covered scratch");
  }
  az_picante_pd_one_rep(perm.data(), n_tips, n_comm, n_edges,
                        tip_to_species_orig.begin(), path_idx.begin(), path_offsets.begin(),
                        edge_length.begin(), presence_pa.begin(), n_comm,
                        empty_mask.begin(), pd_out.begin(), edge_covered, c_blk);
  std::free(edge_covered);
  return pd_out;
}

// [[Rcpp::export(rng = false)]]
List az_picante_summarize_ses_cpp(NumericVector pd_obs, NumericMatrix pd_rand) {
  int runs   = pd_rand.nrow();
  int n_comm = pd_rand.ncol();
  NumericVector pd_rand_mean(n_comm);
  NumericVector pd_rand_sd(n_comm);
  NumericVector pd_obs_rank(n_comm);
  NumericVector pd_obs_z(n_comm);
  NumericVector pd_obs_p(n_comm);
  const double inv_runs_p1 = 1.0 / (runs + 1.0);
  for (int c = 0; c < n_comm; ++c) {
    double sum = 0.0;
    int n_valid = 0;
    for (int r = 0; r < runs; ++r) {
      double v = pd_rand(r, c);
      if (!Rcpp::NumericVector::is_na(v)) {
        sum += v;
        ++n_valid;
      }
    }
    if (n_valid == 0) {
      pd_rand_mean[c] = R_NaN;
      pd_rand_sd[c]   = NA_REAL;
      pd_obs_rank[c]  = NA_REAL;
      pd_obs_z[c]     = NA_REAL;
      pd_obs_p[c]     = NA_REAL;
      continue;
    }
    double mean = sum / (double)n_valid;
    double corr = 0.0;
    for (int r = 0; r < runs; ++r) {
      double v = pd_rand(r, c);
      if (!Rcpp::NumericVector::is_na(v)) corr += (v - mean);
    }
    mean += corr / (double)n_valid;
    double sd = NA_REAL;
    if (n_valid >= 2) {
      double sum_dev2 = 0.0;
      for (int r = 0; r < runs; ++r) {
        double v = pd_rand(r, c);
        if (!Rcpp::NumericVector::is_na(v)) {
          double d = v - mean;
          sum_dev2 += d * d;
        }
      }
      sd = std::sqrt(sum_dev2 / (double)(n_valid - 1));
    }
    double obs = pd_obs[c];
    if (Rcpp::NumericVector::is_na(obs)) {
      double rk = (double)(n_valid + 1);
      pd_rand_mean[c] = mean;
      pd_rand_sd[c]   = sd;
      pd_obs_rank[c]  = rk;
      pd_obs_z[c]     = NA_REAL;
      pd_obs_p[c]     = rk * inv_runs_p1;
    } else {
      double tie_tol = 16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(obs));
      int n_lt = 0, n_eq = 0;
      for (int r = 0; r < runs; ++r) {
        double v = pd_rand(r, c);
        if (Rcpp::NumericVector::is_na(v)) continue;
        double diff = v - obs;
        if (std::fabs(diff) <= tie_tol) ++n_eq;
        else if (diff < 0.0) ++n_lt;
      }
      double rk = 1.0 + n_lt + 0.5 * n_eq;
      pd_rand_mean[c] = mean;
      pd_rand_sd[c]   = sd;
      pd_obs_rank[c]  = rk;
      pd_obs_z[c]     = Rcpp::NumericVector::is_na(sd) ? NA_REAL : ((obs - mean) / sd);
      pd_obs_p[c]     = rk * inv_runs_p1;
    }
  }
  return List::create(Named("pd_rand_mean") = pd_rand_mean,
                      Named("pd_rand_sd")   = pd_rand_sd,
                      Named("pd_obs_rank")  = pd_obs_rank,
                      Named("pd_obs_z")     = pd_obs_z,
                      Named("pd_obs_p")     = pd_obs_p);
}

// [[Rcpp::export(rng = false)]]
List az_picante_pd_taxa_labels_cpp(IntegerMatrix presence_pa,
                                   IntegerVector tip_to_species_orig,
                                   IntegerVector path_idx,
                                   IntegerVector path_offsets,
                                   NumericVector edge_length,
                                   LogicalVector empty_mask,
                                   int runs,
                                   int n_threads) {
  int n_tips  = tip_to_species_orig.size();
  int n_comm  = presence_pa.nrow();
  int n_edges = edge_length.size();
  int presence_lda = presence_pa.nrow();

  NumericVector pd_obs(n_comm);
  std::vector<double> pd_rand_internal((size_t)runs * (size_t)n_comm);
  std::vector<int> perm(n_tips);
  int c_blk = az_picante_choose_comm_block(n_comm, n_edges);
  size_t scratch_bytes = (size_t)c_blk * (size_t)(n_edges > 0 ? n_edges : 1);

  const int* presence_ptr  = presence_pa.begin();
  const int* tip_to_s      = tip_to_species_orig.begin();
  const int* p_idx_ptr     = path_idx.begin();
  const int* p_off_ptr     = path_offsets.begin();
  const double* el_ptr     = edge_length.begin();
  const int* empty_ptr     = empty_mask.begin();

  // Observed PD (identity permutation) — serial, bounded scratch freed before OMP.
  {
    unsigned char* obs_cov = (unsigned char*)std::malloc(scratch_bytes);
    if (!obs_cov) {
      stop("az_picante_pd_taxa_labels_cpp: out of memory allocating observed scratch");
    }
    for (int t = 0; t < n_tips; ++t) perm[t] = t;
    az_picante_pd_one_rep(perm.data(), n_tips, n_comm, n_edges, tip_to_s, p_idx_ptr,
                          p_off_ptr, el_ptr, presence_ptr, presence_lda, empty_ptr,
                          pd_obs.begin(), obs_cov, c_blk);
    std::free(obs_cov);
  }

  // Null replicates: draw all runs x n_tips shuffles serially via R_unif_index()
  // in exact upstream R >= 3.6 sample() rejection order so null permutations
  // and post-call .Random.seed match upstream bit-for-bit.
  std::vector<int> perms((size_t)runs * (size_t)n_tips);
  {
    std::vector<int> x(n_tips);
    GetRNGstate();
    for (int r = 0; r < runs; ++r) {
      int* pr = perms.data() + (size_t)r * (size_t)n_tips;
      for (int i = 0; i < n_tips; ++i) x[i] = i;
      int dn = n_tips;
      for (int i = 0; i < n_tips; ++i) {
        int j = (int) R_unif_index((double) dn);
        pr[i] = x[j];
        x[j] = x[--dn];
      }
    }
    PutRNGstate();
  }

  if (n_threads < 1) n_threads = 1;
#ifdef _OPENMP
  int max_t = omp_get_max_threads();
  if (n_threads > max_t) n_threads = max_t;
#else
  n_threads = 1;
#endif

  if (n_threads <= 1) {
    unsigned char* edge_covered_tl = (unsigned char*)std::malloc(scratch_bytes);
    if (!edge_covered_tl) {
      stop("az_picante_pd_taxa_labels_cpp: out of memory allocating scratch");
    }
    for (int r = 0; r < runs; ++r) {
      az_picante_pd_one_rep(perms.data() + (size_t)r * (size_t)n_tips, n_tips, n_comm, n_edges,
                            tip_to_s, p_idx_ptr, p_off_ptr, el_ptr, presence_ptr,
                            presence_lda, empty_ptr,
                            pd_rand_internal.data() + (size_t)r * (size_t)n_comm,
                            edge_covered_tl, c_blk);
    }
    std::free(edge_covered_tl);
  } else {
    // Use checked malloc + atomic failure flag inside the OpenMP region so OOM
    // can never throw std::bad_alloc across the parallel boundary.
    int alloc_failed = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
#endif
    {
      unsigned char* edge_covered_tl = (unsigned char*)std::malloc(scratch_bytes);
      if (!edge_covered_tl) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
        alloc_failed = 1;
      }
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static)
#endif
      for (int r = 0; r < runs; ++r) {
        if (alloc_failed) continue;
        az_picante_pd_one_rep(perms.data() + (size_t)r * (size_t)n_tips, n_tips, n_comm, n_edges,
                              tip_to_s, p_idx_ptr, p_off_ptr, el_ptr, presence_ptr,
                              presence_lda, empty_ptr,
                              pd_rand_internal.data() + (size_t)r * (size_t)n_comm,
                              edge_covered_tl, c_blk);
      }
      std::free(edge_covered_tl);
    }
    if (alloc_failed) {
      stop("az_picante_pd_taxa_labels_cpp: out of memory allocating per-thread scratch");
    }
  }

  // Per-community reductions: two-pass mean/sd + 16*eps tie-tolerant rank.
  NumericVector pd_rand_mean(n_comm);
  NumericVector pd_rand_sd(n_comm);
  NumericVector pd_obs_rank(n_comm);
  NumericVector pd_obs_z(n_comm);
  NumericVector pd_obs_p(n_comm);
  const double inv_runs    = 1.0 / runs;
  const double inv_runs_m1 = 1.0 / (runs - 1);
  const double inv_runs_p1 = 1.0 / (runs + 1.0);
  for (int c = 0; c < n_comm; ++c) {
    double sum = 0.0;
    for (int r = 0; r < runs; ++r) sum += pd_rand_internal[(size_t)r * n_comm + c];
    double mean = sum * inv_runs;
    double corr = 0.0;
    for (int r = 0; r < runs; ++r) corr += (pd_rand_internal[(size_t)r * n_comm + c] - mean);
    mean += corr * inv_runs;
    double sd = NA_REAL;
    if (runs >= 2) {
      double sum_dev2 = 0.0;
      for (int r = 0; r < runs; ++r) {
        double d = pd_rand_internal[(size_t)r * n_comm + c] - mean;
        sum_dev2 += d * d;
      }
      sd = std::sqrt(sum_dev2 * inv_runs_m1);
    }
    double obs = pd_obs[c];
    double tie_tol = 16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(obs));
    int n_lt = 0, n_eq = 0;
    for (int r = 0; r < runs; ++r) {
      double v = pd_rand_internal[(size_t)r * n_comm + c];
      double diff = v - obs;
      if (std::fabs(diff) <= tie_tol) ++n_eq;
      else if (diff < 0.0) ++n_lt;
    }
    double rk = 1.0 + n_lt + 0.5 * n_eq;
    pd_rand_mean[c] = mean;
    pd_rand_sd[c]   = sd;
    pd_obs_rank[c]  = rk;
    pd_obs_z[c]     = (runs >= 2) ? ((obs - mean) / sd) : NA_REAL;
    pd_obs_p[c]     = rk * inv_runs_p1;
  }

  return List::create(Named("pd_obs")       = pd_obs,
                      Named("pd_rand_mean") = pd_rand_mean,
                      Named("pd_rand_sd")   = pd_rand_sd,
                      Named("pd_obs_rank")  = pd_obs_rank,
                      Named("pd_obs_z")     = pd_obs_z,
                      Named("pd_obs_p")     = pd_obs_p);
}
