#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3")
#endif
#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

// [[Rcpp::plugins(openmp)]]

static inline int az_cpa_safe_threads(int workers) {
  if (workers <= 1) return 1;
#ifndef _WIN32
  const pid_t pid = getpid();
  static const pid_t init_pid = pid;
  if (pid != init_pid) return 1;
#endif
  return workers;
}

static inline int32_t uf_find(std::vector<int32_t>& parent, int32_t x) {
  int32_t root = x;
  while (parent[root] != root) root = parent[root];
  while (parent[x] != root) {
    int32_t nxt = parent[x];
    parent[x] = root;
    x = nxt;
  }
  return root;
}

static inline bool az_is_valid_first_char(unsigned char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
static inline bool az_is_valid_body_char(unsigned char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
         (c >= '0' && c <= '9') || c == '.' || c == '_';
}
static inline bool az_is_syntactic_prefix(const char* s, size_t len) {
  if (len == 0) return false;
  if (len == 2 && s[0] == 'N' && s[1] == 'A') return false;
  unsigned char c0 = static_cast<unsigned char>(s[0]);
  if (!az_is_valid_first_char(c0)) {
    if (c0 != '.') return false;
    if (len > 1 && (s[1] >= '0' && s[1] <= '9')) return false;
  }
  for (size_t i = 0; i < len; ++i) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (!az_is_valid_body_char(c) || c == '_') return false;
  }
  return true;
}
static inline bool az_is_syntactic_suffix(const char* s, size_t len) {
  if (len == 0) return false;
  for (size_t i = 0; i < len; ++i) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (!az_is_valid_body_char(c) || c == '_') return false;
  }
  return true;
}

static inline int fast_u32_to_str(uint32_t v, char* buf) {
  char tmp[16];
  int len = 0;
  do {
    tmp[len++] = static_cast<char>('0' + (v % 10u));
    v /= 10u;
  } while (v > 0u);
  for (int i = 0; i < len; ++i) buf[i] = tmp[len - 1 - i];
  return len;
}

static inline void expand_rle_int(const Rcpp::IntegerVector& vals,
                                  const Rcpp::IntegerVector& lens,
                                  std::vector<int32_t>& out,
                                  int32_t total_n) {
  out.resize(static_cast<size_t>(total_n));
  const int32_t* v = INTEGER(vals);
  const int32_t* l = INTEGER(lens);
  const R_xlen_t nr = lens.size();
  int32_t pos = 0;
  for (R_xlen_t r = 0; r < nr; ++r) {
    std::fill_n(out.data() + pos, l[r], v[r]);
    pos += l[r];
  }
}

static bool check_dup_ranges_1set(const int32_t* sv, const int32_t* sl, R_xlen_t n_sruns,
                                  const int32_t* st, const int32_t* wd, int32_t n,
                                  const int32_t* trv, const int32_t* trl, bool ignore_strand) {
  if (n <= 1) return false;
  size_t cap = 64;
  const size_t min_cap = static_cast<size_t>(n) * 2u;
  while (cap < min_cap) cap <<= 1;
  const size_t mask = cap - 1u;

  struct Key { int32_t seq, start, width, strand; };
  std::vector<Key> table(cap, Key{-1, 0, 0, 0});

  int32_t s_run = 0, s_rem = (n_sruns > 0) ? sl[0] : 0, cur_seq = (n_sruns > 0) ? sv[0] : 0;
  int32_t t_run = 0, t_rem = (!ignore_strand && trl != nullptr) ? trl[0] : n;
  int32_t cur_str = (!ignore_strand && trv != nullptr) ? trv[0] : 0;

  for (int32_t i = 0; i < n; ++i) {
    if (s_rem == 0) {
      ++s_run;
      cur_seq = sv[s_run];
      s_rem = sl[s_run];
    }
    --s_rem;

    int32_t str_code = 0;
    if (!ignore_strand) {
      if (t_rem == 0) {
        ++t_run;
        cur_str = trv[t_run];
        t_rem = trl[t_run];
      }
      --t_rem;
      str_code = cur_str;
    }

    const int32_t a = st[i];
    const int32_t b = wd[i];
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(cur_seq)) << 32) ^
                 static_cast<uint64_t>(static_cast<uint32_t>(a));
    h ^= (static_cast<uint64_t>(static_cast<uint32_t>(b)) << 17) ^
         (static_cast<uint64_t>(static_cast<uint32_t>(str_code)) * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;

    size_t slot = static_cast<size_t>(h) & mask;
    while (true) {
      Key& k = table[slot];
      if (k.seq == -1) {
        k.seq = cur_seq; k.start = a; k.width = b; k.strand = str_code;
        break;
      }
      if (k.seq == cur_seq && k.start == a && k.width == b && k.strand == str_code) {
        return true;
      }
      slot = (slot + 1u) & mask;
    }
  }
  return false;
}

// op = 1: Fallback exact Union-Find connected components + Venn counts (for fractional minoverlap / 0-width).
static SEXP az_cpa_cc_venn(const Rcpp::List& args) {
  const int n_peaks = Rcpp::as<int>(args["n_peaks"]);
  const int n_sets = Rcpp::as<int>(args["n_sets"]);
  const Rcpp::IntegerVector peak_src = args["peak_src"];
  const Rcpp::IntegerVector qh = args["qh"];
  const Rcpp::IntegerVector sh = args["sh"];
  const int connected_mode = Rcpp::as<int>(args["connected_mode"]);

  const int32_t* src_ptr = INTEGER(peak_src);
  const int32_t* q_ptr = INTEGER(qh);
  const int32_t* s_ptr = INTEGER(sh);
  const R_xlen_t n_edges = qh.size();

  std::vector<int32_t> node_id(n_peaks, -1);
  std::vector<int32_t> node_to_peak;
  node_to_peak.reserve(static_cast<size_t>(n_peaks));

  std::vector<int32_t> filt_u, filt_v;
  filt_u.reserve(static_cast<size_t>(n_edges));
  filt_v.reserve(static_cast<size_t>(n_edges));

  for (R_xlen_t e = 0; e < n_edges; ++e) {
    const int32_t u = q_ptr[e] - 1;
    const int32_t v = s_ptr[e] - 1;
    if (src_ptr[u] != src_ptr[v]) {
      filt_u.push_back(u);
      filt_v.push_back(v);
      if (node_id[u] == -1) {
        node_id[u] = static_cast<int32_t>(node_to_peak.size());
        node_to_peak.push_back(u);
      }
    }
  }
  const size_t n_filt = filt_u.size();
  for (size_t e = 0; e < n_filt; ++e) {
    const int32_t v = filt_v[e];
    if (node_id[v] == -1) {
      node_id[v] = static_cast<int32_t>(node_to_peak.size());
      node_to_peak.push_back(v);
    }
  }

  const int32_t V = static_cast<int32_t>(node_to_peak.size());
  std::vector<int32_t> parent(V);
  for (int32_t i = 0; i < V; ++i) parent[i] = i;

  for (size_t e = 0; e < n_filt; ++e) {
    int32_t ru = uf_find(parent, node_id[filt_u[e]]);
    int32_t rv = uf_find(parent, node_id[filt_v[e]]);
    if (ru != rv) {
      if (ru < rv) parent[rv] = ru;
      else parent[ru] = rv;
    }
  }

  std::vector<int32_t> root_to_cid(V, -1);
  std::vector<int32_t> v_cid(V);
  std::vector<int32_t> comp_size;
  comp_size.reserve(static_cast<size_t>(V));
  int32_t n_merged = 0;
  for (int32_t v = 0; v < V; ++v) {
    const int32_t r = uf_find(parent, v);
    int32_t cid = root_to_cid[r];
    if (cid == -1) {
      cid = n_merged++;
      root_to_cid[r] = cid;
      comp_size.push_back(0);
    }
    v_cid[v] = cid;
    comp_size[cid]++;
  }

  std::vector<int32_t> comp_off(n_merged + 1, 0);
  for (int32_t c = 0; c < n_merged; ++c) comp_off[c + 1] = comp_off[c] + comp_size[c];
  std::vector<int32_t> comp_cursor = comp_off;

  Rcpp::IntegerVector all_idx = Rcpp::no_init(n_peaks);
  Rcpp::IntegerVector peak_code = Rcpp::no_init(n_peaks);
  int32_t* all_idx_ptr = INTEGER(all_idx);
  int32_t* peak_code_ptr = INTEGER(peak_code);

  for (int32_t v = 0; v < V; ++v) {
    all_idx_ptr[comp_cursor[v_cid[v]]++] = node_to_peak[v] + 1;
  }

  const int n_outcomes = 1 << n_sets;
  Rcpp::NumericVector counts(n_outcomes, 0.0);
  double* counts_ptr = REAL(counts);
  Rcpp::NumericMatrix all_count;
  double* all_count_ptr = nullptr;
  if (connected_mode == 0) {
    all_count = Rcpp::NumericMatrix(n_outcomes, n_sets);
    all_count_ptr = REAL(all_count);
    std::fill(all_count_ptr, all_count_ptr + static_cast<size_t>(n_outcomes) * n_sets, 0.0);
  }

  int32_t cnt[8];
  for (int32_t c = 0; c < n_merged; ++c) {
    for (int j = 0; j < n_sets; ++j) cnt[j] = 0;
    const int32_t st = comp_off[c];
    const int32_t en = comp_off[c + 1];
    for (int32_t pos = st; pos < en; ++pos) cnt[src_ptr[all_idx_ptr[pos] - 1] - 1]++;
    int code = 0;
    int32_t min_pos = 2147483647;
    for (int j = 0; j < n_sets; ++j) {
      if (cnt[j] > 0) {
        code = (code << 1) | 1;
        if (cnt[j] < min_pos) min_pos = cnt[j];
      } else {
        code = (code << 1);
      }
    }
    counts_ptr[code] += (connected_mode == 2) ? 1.0 : static_cast<double>(min_pos);
    if (connected_mode == 0) {
      for (int j = 0; j < n_sets; ++j) {
        if (cnt[j] > 0) all_count_ptr[code + j * n_outcomes] += static_cast<double>(cnt[j]);
      }
    }
    for (int32_t pos = st; pos < en; ++pos) peak_code_ptr[pos] = code;
  }

  int32_t out_pos = V;
  for (int32_t p = 0; p < n_peaks; ++p) {
    if (node_id[p] == -1) {
      const int j = src_ptr[p] - 1;
      const int code = 1 << (n_sets - 1 - j);
      all_idx_ptr[out_pos] = p + 1;
      peak_code_ptr[out_pos] = code;
      out_pos++;
      counts_ptr[code] += 1.0;
      if (connected_mode == 0) all_count_ptr[code + j * n_outcomes] += 1.0;
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("all_idx") = all_idx,
    Rcpp::Named("peak_code") = peak_code,
    Rcpp::Named("counts") = counts,
    Rcpp::Named("all_count") = (connected_mode == 0) ? Rcpp::RObject(all_count) : Rcpp::RObject(R_NilValue)
  );
}

// op = 2: OpenMP-parallel duplicate-range hash check + fast native-encoding CHARSXP name-uniqueness check across all K peak sets.
static SEXP az_cpa_check_dup_all(const Rcpp::List& args) {
  const Rcpp::List seq_vals_list = args["seq_vals_list"];
  const Rcpp::List seq_lens_list = args["seq_lens_list"];
  const Rcpp::List starts_list   = args["starts_list"];
  const Rcpp::List widths_list   = args["widths_list"];
  const Rcpp::List names_list    = args["names_list"];
  const bool ignore_strand = Rcpp::as<bool>(args["ignore_strand"]);
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const int workers = az_cpa_safe_threads(req_threads);
  const int K = static_cast<int>(starts_list.size());

  std::vector<const int32_t*> sv(K), sl(K), st(K), wd(K), trv(K, nullptr), trl(K, nullptr);
  std::vector<R_xlen_t> n_sruns(K);
  std::vector<int32_t> ns(K);
  for (int k = 0; k < K; ++k) {
    Rcpp::IntegerVector v1 = seq_vals_list[k];
    Rcpp::IntegerVector l1 = seq_lens_list[k];
    Rcpp::IntegerVector s1 = starts_list[k];
    Rcpp::IntegerVector w1 = widths_list[k];
    sv[k] = INTEGER(v1); sl[k] = INTEGER(l1); n_sruns[k] = l1.size();
    st[k] = INTEGER(s1); wd[k] = INTEGER(w1); ns[k] = static_cast<int32_t>(s1.size());
  }
  if (!ignore_strand) {
    const Rcpp::List str_vals_list = args["str_vals_list"];
    const Rcpp::List str_lens_list = args["str_lens_list"];
    for (int k = 0; k < K; ++k) {
      Rcpp::IntegerVector tv = str_vals_list[k];
      Rcpp::IntegerVector tl = str_lens_list[k];
      trv[k] = INTEGER(tv); trl[k] = INTEGER(tl);
    }
  }

  std::vector<uint8_t> has_dup(K, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers) if(workers > 1 && K > 1)
#endif
  for (int k = 0; k < K; ++k) {
    if (check_dup_ranges_1set(sv[k], sl[k], n_sruns[k], st[k], wd[k], ns[k], trv[k], trl[k], ignore_strand)) {
      has_dup[k] = 1;
    }
  }
  for (int k = 0; k < K; ++k) {
    if (has_dup[k]) {
      return Rcpp::List::create(Rcpp::Named("has_dup") = true);
    }
  }

  // Fast CHARSXP pointer-hash check for NA / duplicated names (0=clean, 1=rename, 2=check in R).
  Rcpp::IntegerVector name_status(K, 0);
  for (int k = 0; k < K; ++k) {
    SEXP nm = (k < names_list.size()) ? static_cast<SEXP>(names_list[k]) : R_NilValue;
    if (Rf_isNull(nm) || TYPEOF(nm) != STRSXP) {
      name_status[k] = 1;
      continue;
    }
    const int32_t n = ns[k];
    if (n <= 0) { name_status[k] = 0; continue; }
    size_t cap = 64;
    const size_t min_cap = static_cast<size_t>(n) * 2u;
    while (cap < min_cap) cap <<= 1;
    const size_t mask = cap - 1u;
    std::vector<uintptr_t> seen(cap, 0u);
    int st_flag = 0;
    for (int32_t i = 0; i < n; ++i) {
      SEXP el = STRING_ELT(nm, i);
      if (el == NA_STRING) { st_flag = 1; break; }
      if (Rf_getCharCE(el) != CE_NATIVE) { st_flag = 2; break; }
      const uintptr_t ptr = reinterpret_cast<uintptr_t>(el);
      uint64_t h = static_cast<uint64_t>(ptr);
      h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
      size_t slot = static_cast<size_t>(h) & mask;
      while (true) {
        if (seen[slot] == 0u) { seen[slot] = ptr; break; }
        if (seen[slot] == ptr) { st_flag = 1; break; }
        slot = (slot + 1u) & mask;
      }
      if (st_flag != 0) break;
    }
    name_status[k] = st_flag;
  }

  return Rcpp::List::create(
    Rcpp::Named("has_dup") = false,
    Rcpp::Named("name_status") = name_status
  );
}

// op = 3: Fallback strand collapse across revmap groups.
static SEXP az_cpa_collapse_strands(const Rcpp::List& args) {
  const Rcpp::IntegerVector strand_vals = args["strand_vals"];
  const Rcpp::IntegerVector strand_lens = args["strand_lens"];
  const Rcpp::IntegerVector rev_idx = args["rev_idx"];
  const Rcpp::IntegerVector part_end = args["part_end"];
  const int32_t n_info = Rcpp::as<int32_t>(args["n_info"]);

  const int32_t m = static_cast<int32_t>(part_end.size());
  if (m == 0) {
    return Rcpp::List::create(
      Rcpp::Named("values") = Rcpp::IntegerVector(0),
      Rcpp::Named("lengths") = Rcpp::IntegerVector(0)
    );
  }

  std::vector<uint8_t> st_arr(static_cast<size_t>(n_info));
  const int32_t* sv = INTEGER(strand_vals);
  const int32_t* sl = INTEGER(strand_lens);
  int32_t pos = 0;
  for (R_xlen_t r = 0; r < strand_lens.size(); ++r) {
    std::fill_n(st_arr.data() + pos, sl[r], static_cast<uint8_t>(sv[r]));
    pos += sl[r];
  }

  const int32_t* ri = INTEGER(rev_idx);
  const int32_t* pe = INTEGER(part_end);
  std::vector<int32_t> out_vals, out_lens;
  out_vals.reserve(64);
  out_lens.reserve(64);

  int32_t prev_end = 0;
  for (int32_t g = 0; g < m; ++g) {
    const int32_t cur_end = pe[g];
    uint8_t first = st_arr[ri[prev_end] - 1];
    int32_t res = static_cast<int32_t>(first);
    for (int32_t k = prev_end + 1; k < cur_end; ++k) {
      if (st_arr[ri[k] - 1] != first) { res = 3; break; }
    }
    prev_end = cur_end;
    if (!out_vals.empty() && out_vals.back() == res) out_lens.back()++;
    else { out_vals.push_back(res); out_lens.push_back(1); }
  }

  return Rcpp::List::create(
    Rcpp::Named("values") = Rcpp::wrap(out_vals),
    Rcpp::Named("lengths") = Rcpp::wrap(out_lens)
  );
}

// op = 4: Fallback single-pair getRelationship + filter + table columns.
static SEXP az_cpa_pair_table(const Rcpp::List& args) {
  const Rcpp::IntegerVector q_seq_vals = args["q_seq_vals"];
  const Rcpp::IntegerVector q_seq_lens = args["q_seq_lens"];
  const Rcpp::IntegerVector q_starts = args["q_starts"];
  const Rcpp::IntegerVector q_widths = args["q_widths"];
  const Rcpp::IntegerVector q_str_vals = args["q_str_vals"];
  const Rcpp::IntegerVector q_str_lens = args["q_str_lens"];
  const SEXP q_names = args["q_names"];

  const Rcpp::IntegerVector s_seq_vals = args["s_seq_vals"];
  const Rcpp::IntegerVector s_seq_lens = args["s_seq_lens"];
  const Rcpp::IntegerVector s_starts = args["s_starts"];
  const Rcpp::IntegerVector s_widths = args["s_widths"];
  const Rcpp::IntegerVector s_str_vals = args["s_str_vals"];
  const Rcpp::IntegerVector s_str_lens = args["s_str_lens"];
  const SEXP s_names = args["s_names"];

  const Rcpp::IntegerVector qh = args["qh"];
  const Rcpp::IntegerVector sh = args["sh"];
  const double maxgap = Rcpp::as<double>(args["maxgap"]);

  const int32_t nq = static_cast<int32_t>(q_starts.size());
  const int32_t ns = static_cast<int32_t>(s_starts.size());
  const R_xlen_t H = qh.size();

  std::vector<int32_t> q_seq, q_str, s_seq, s_str;
  expand_rle_int(q_seq_vals, q_seq_lens, q_seq, nq);
  expand_rle_int(q_str_vals, q_str_lens, q_str, nq);
  expand_rle_int(s_seq_vals, s_seq_lens, s_seq, ns);
  expand_rle_int(s_str_vals, s_str_lens, s_str, ns);

  const int32_t* qst = INTEGER(q_starts);
  const int32_t* qwd = INTEGER(q_widths);
  const int32_t* sst = INTEGER(s_starts);
  const int32_t* swd = INTEGER(s_widths);
  const int32_t* qhp = INTEGER(qh);
  const int32_t* shp = INTEGER(sh);

  std::vector<int32_t> keep_q, keep_s;
  std::vector<uint8_t> feat_v;
  std::vector<double> dist_v;
  keep_q.reserve(static_cast<size_t>(H));
  keep_s.reserve(static_cast<size_t>(H));
  feat_v.reserve(static_cast<size_t>(H));
  dist_v.reserve(static_cast<size_t>(H));

  for (R_xlen_t h = 0; h < H; ++h) {
    const int32_t qi = qhp[h] - 1;
    const int32_t si = shp[h] - 1;
    const bool neg = (s_str[si] == 2);
    const double qs = static_cast<double>(qst[qi]);
    const double qe = static_cast<double>(qst[qi] + qwd[qi] - 1);
    const double fs0 = static_cast<double>(sst[si]);
    const double fe0 = static_cast<double>(sst[si] + swd[si] - 1);

    const double FeatureStart = neg ? fe0 : fs0;
    const double FeatureEnd   = neg ? fs0 : fe0;
    const double PeakStart    = neg ? qe  : qs;
    const double PeakEnd      = neg ? qs  : qe;

    const double ss = PeakStart - FeatureStart;
    const double ee = PeakEnd   - FeatureEnd;
    const double se = PeakStart - FeatureEnd;
    const double es = PeakEnd   - FeatureStart;

    uint8_t feat = 0;
    if (neg) {
      if (ss >= 0.0 && ee <= 0.0) feat = 1;
      if (ss <= 0.0 && ee >= 0.0) feat = 2;
      if (ss == 0.0 && ee == 0.0) feat = 3;
      if (ss < 0.0 && se >= 0.0 && ee <= 0.0) feat = 4;
      if (se < 0.0) feat = 5;
      if (ss > 0.0 && es <= 0.0 && ee >= 0.0) feat = 6;
      if (es > 0.0) feat = 7;
    } else {
      if (ss <= 0.0 && ee >= 0.0) feat = 1;
      if (ss >= 0.0 && ee <= 0.0) feat = 2;
      if (ss == 0.0 && ee == 0.0) feat = 3;
      if (ss > 0.0 && se <= 0.0 && ee >= 0.0) feat = 4;
      if (se > 0.0) feat = 5;
      if (ss < 0.0 && es >= 0.0 && ee <= 0.0) feat = 6;
      if (es < 0.0) feat = 7;
    }

    const double a1 = std::fabs(ss), a2 = std::fabs(ee), a3 = std::fabs(se), a4 = std::fabs(es);
    const double sdist = std::min(std::min(a1, a2), std::min(a3, a4));
    if (sdist < maxgap || feat == 1 || feat == 2 || feat == 3 || feat == 4 || feat == 6) {
      keep_q.push_back(qi); keep_s.push_back(si); feat_v.push_back(feat); dist_v.push_back(sdist);
    }
  }

  const R_xlen_t M = static_cast<R_xlen_t>(keep_q.size());
  bool clean_names = true;
  for (int32_t i = 0; i < nq && clean_names; ++i) {
    SEXP el = STRING_ELT(q_names, i);
    if (el == NA_STRING || !az_is_syntactic_prefix(CHAR(el), static_cast<size_t>(Rf_length(el)))) clean_names = false;
  }
  for (int32_t i = 0; i < ns && clean_names; ++i) {
    SEXP el = STRING_ELT(s_names, i);
    if (el == NA_STRING || !az_is_syntactic_suffix(CHAR(el), static_cast<size_t>(Rf_length(el)))) clean_names = false;
  }

  Rcpp::CharacterVector peaks1(M), peaks2(M), ov_feat(M), rn(M);
  Rcpp::IntegerVector seq1 = Rcpp::no_init(M), start1 = Rcpp::no_init(M), end1 = Rcpp::no_init(M), width1 = Rcpp::no_init(M), strand1 = Rcpp::no_init(M);
  Rcpp::IntegerVector seq2 = Rcpp::no_init(M), start2 = Rcpp::no_init(M), end2 = Rcpp::no_init(M), width2 = Rcpp::no_init(M), strand2 = Rcpp::no_init(M);
  Rcpp::NumericVector s_dist = Rcpp::no_init(M);
  Rcpp::IntegerVector kq_out = Rcpp::no_init(M), ks_out = Rcpp::no_init(M);

  int32_t *seq1p = INTEGER(seq1), *st1p = INTEGER(start1), *en1p = INTEGER(end1), *wd1p = INTEGER(width1), *sr1p = INTEGER(strand1);
  int32_t *seq2p = INTEGER(seq2), *st2p = INTEGER(start2), *en2p = INTEGER(end2), *wd2p = INTEGER(width2), *sr2p = INTEGER(strand2);
  double* distp = REAL(s_dist);
  int32_t *kqp = INTEGER(kq_out), *ksp = INTEGER(ks_out);

  SEXP feat_chars[8] = {
    NA_STRING, Rf_mkChar("includeFeature"), Rf_mkChar("inside"), Rf_mkChar("overlap"),
    Rf_mkChar("overlapEnd"), Rf_mkChar("downstream"), Rf_mkChar("overlapStart"), Rf_mkChar("upstream")
  };
  char stack_buf[512];
  std::string heap_buf;

  for (R_xlen_t i = 0; i < M; ++i) {
    const int32_t qi = keep_q[i], si = keep_s[i];
    kqp[i] = qi + 1; ksp[i] = si + 1;
    SEXP qn = STRING_ELT(q_names, qi), sn = STRING_ELT(s_names, si);
    SET_STRING_ELT(peaks1, i, qn); SET_STRING_ELT(peaks2, i, sn);
    seq1p[i] = q_seq[qi]; st1p[i] = qst[qi]; wd1p[i] = qwd[qi]; en1p[i] = qst[qi] + qwd[qi] - 1; sr1p[i] = q_str[qi];
    seq2p[i] = s_seq[si]; st2p[i] = sst[si]; wd2p[i] = swd[si]; en2p[i] = sst[si] + swd[si] - 1; sr2p[i] = s_str[si];
    SET_STRING_ELT(ov_feat, i, feat_chars[feat_v[i]]);
    distp[i] = dist_v[i];

    const char* qc = (qn == NA_STRING) ? "NA" : CHAR(qn);
    const size_t ql = (qn == NA_STRING) ? 2 : static_cast<size_t>(Rf_length(qn));
    const char* sc = (sn == NA_STRING) ? "NA" : CHAR(sn);
    const size_t sl = (sn == NA_STRING) ? 2 : static_cast<size_t>(Rf_length(sn));
    const size_t tot = ql + 1 + sl;
    if (tot <= sizeof(stack_buf)) {
      std::memcpy(stack_buf, qc, ql); stack_buf[ql] = '_'; std::memcpy(stack_buf + ql + 1, sc, sl);
      SET_STRING_ELT(rn, i, Rf_mkCharLen(stack_buf, static_cast<int>(tot)));
    } else {
      heap_buf.resize(tot);
      std::memcpy(&heap_buf[0], qc, ql); heap_buf[ql] = '_'; std::memcpy(&heap_buf[0] + ql + 1, sc, sl);
      SET_STRING_ELT(rn, i, Rf_mkCharLen(heap_buf.data(), static_cast<int>(tot)));
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("peaks1") = peaks1, Rcpp::Named("seq1") = seq1,
    Rcpp::Named("start1") = start1, Rcpp::Named("end1") = end1,
    Rcpp::Named("width1") = width1, Rcpp::Named("strand1") = strand1,
    Rcpp::Named("peaks2") = peaks2, Rcpp::Named("seq2") = seq2,
    Rcpp::Named("start2") = start2, Rcpp::Named("end2") = end2,
    Rcpp::Named("width2") = width2, Rcpp::Named("strand2") = strand2,
    Rcpp::Named("overlapFeature") = ov_feat, Rcpp::Named("shortestDistance") = s_dist,
    Rcpp::Named("row_names") = rn, Rcpp::Named("clean_names") = clean_names,
    Rcpp::Named("keep_q") = kq_out, Rcpp::Named("keep_s") = ks_out
  );
}

static Rcpp::List az_cpa_gather_subset(
    const std::vector<int32_t>& idx_vec,
    const std::vector<int32_t>& g_seq,
    const std::vector<int32_t>& g_start,
    const std::vector<int32_t>& g_width,
    const std::vector<uint8_t>& g_strand,
    const std::vector<uint8_t>& g_src,
    const std::vector<int32_t>& src_off,
    const std::vector<SEXP>& pnames_sexp,
    const Rcpp::List& mcols_lists) {

  const size_t M = idx_vec.size();
  Rcpp::IntegerVector starts = Rcpp::no_init(static_cast<R_xlen_t>(M));
  Rcpp::IntegerVector widths = Rcpp::no_init(static_cast<R_xlen_t>(M));
  Rcpp::CharacterVector names(static_cast<R_xlen_t>(M));
  int32_t* stp = INTEGER(starts);
  int32_t* wdp = INTEGER(widths);

  std::vector<int32_t> seq_vals, seq_lens, str_vals, str_lens;
  seq_vals.reserve(64); seq_lens.reserve(64);
  str_vals.reserve(16); str_lens.reserve(16);

  for (size_t i = 0; i < M; ++i) {
    const int32_t p = idx_vec[i] - 1;
    stp[i] = g_start[p];
    wdp[i] = g_width[p];
    const int s = g_src[p];
    SET_STRING_ELT(names, static_cast<R_xlen_t>(i), STRING_ELT(pnames_sexp[s], p - src_off[s]));

    const int32_t sq = g_seq[p];
    if (!seq_vals.empty() && seq_vals.back() == sq) seq_lens.back()++;
    else { seq_vals.push_back(sq); seq_lens.push_back(1); }
    const int32_t sr = static_cast<int32_t>(g_strand[p]);
    if (!str_vals.empty() && str_vals.back() == sr) str_lens.back()++;
    else { str_vals.push_back(sr); str_lens.push_back(1); }
  }

  const int n_cols = static_cast<int>(mcols_lists.size());
  Rcpp::List out_mcols(n_cols);
  for (int c = 0; c < n_cols; ++c) {
    Rcpp::List col_k = mcols_lists[c];
    const int K = static_cast<int>(col_k.size());
    std::vector<SEXP> ptrs(K);
    int sexptype = TYPEOF(col_k[0]);
    bool fast_ok = (sexptype == INTSXP || sexptype == REALSXP || sexptype == LGLSXP || sexptype == STRSXP);
    for (int k = 0; k < K && fast_ok; ++k) {
      ptrs[k] = col_k[k];
      if (TYPEOF(ptrs[k]) != sexptype || Rf_isObject(ptrs[k])) fast_ok = false;
    }
    if (!fast_ok) { out_mcols[c] = R_NilValue; continue; }
    if (sexptype == INTSXP) {
      std::vector<const int32_t*> cp(K);
      for (int k = 0; k < K; ++k) cp[k] = INTEGER(ptrs[k]);
      Rcpp::IntegerVector v = Rcpp::no_init(static_cast<R_xlen_t>(M));
      int32_t* vp = INTEGER(v);
      for (size_t i = 0; i < M; ++i) {
        const int32_t p = idx_vec[i] - 1;
        vp[i] = cp[g_src[p]][p - src_off[g_src[p]]];
      }
      out_mcols[c] = v;
    } else if (sexptype == REALSXP) {
      std::vector<const double*> cp(K);
      for (int k = 0; k < K; ++k) cp[k] = REAL(ptrs[k]);
      Rcpp::NumericVector v = Rcpp::no_init(static_cast<R_xlen_t>(M));
      double* vp = REAL(v);
      for (size_t i = 0; i < M; ++i) {
        const int32_t p = idx_vec[i] - 1;
        vp[i] = cp[g_src[p]][p - src_off[g_src[p]]];
      }
      out_mcols[c] = v;
    } else if (sexptype == LGLSXP) {
      std::vector<const int*> cp(K);
      for (int k = 0; k < K; ++k) cp[k] = LOGICAL(ptrs[k]);
      Rcpp::LogicalVector v = Rcpp::no_init(static_cast<R_xlen_t>(M));
      int* vp = LOGICAL(v);
      for (size_t i = 0; i < M; ++i) {
        const int32_t p = idx_vec[i] - 1;
        vp[i] = cp[g_src[p]][p - src_off[g_src[p]]];
      }
      out_mcols[c] = v;
    } else {
      Rcpp::CharacterVector v(static_cast<R_xlen_t>(M));
      for (size_t i = 0; i < M; ++i) {
        const int32_t p = idx_vec[i] - 1;
        SET_STRING_ELT(v, static_cast<R_xlen_t>(i), STRING_ELT(ptrs[g_src[p]], p - src_off[g_src[p]]));
      }
      out_mcols[c] = v;
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("seq_vals") = Rcpp::wrap(seq_vals),
    Rcpp::Named("seq_lens") = Rcpp::wrap(seq_lens),
    Rcpp::Named("starts") = starts,
    Rcpp::Named("widths") = widths,
    Rcpp::Named("str_vals") = Rcpp::wrap(str_vals),
    Rcpp::Named("str_lens") = Rcpp::wrap(str_lens),
    Rcpp::Named("names") = names,
    Rcpp::Named("mcols") = out_mcols
  );
}

// op = 10: Single-shot zero-intermediate full C++ OpenMP pipeline:
//   (1) single Rle expansion -> (2) chromosome sweep-line + UF + Venn + exact NCList pairs
//   -> (3) per-group reduce + strand collapse -> (4) all-pairs getRelationship + filter
//   -> (5) sequential R SEXP materialization with immediate C++ buffer release.
static SEXP az_cpa_full_pipeline(const Rcpp::List& args) {
  const Rcpp::List seq_vals_list = args["seq_vals_list"];
  const Rcpp::List seq_lens_list = args["seq_lens_list"];
  const Rcpp::List seq_map_list  = args["seq_map_list"];
  const Rcpp::List starts_list   = args["starts_list"];
  const Rcpp::List widths_list   = args["widths_list"];
  const Rcpp::List str_vals_list = args["str_vals_list"];
  const Rcpp::List str_lens_list = args["str_lens_list"];
  const Rcpp::List raw_names_list = args["raw_names_list"];
  const Rcpp::CharacterVector set_names = args["set_names"];
  const Rcpp::List mcols_lists   = args["mcols_lists"];
  const Rcpp::List mcols_per_set = args["mcols_per_set"];
  const Rcpp::IntegerVector pair_a = args["pair_a"];
  const Rcpp::IntegerVector pair_b = args["pair_b"];
  const int n_chr = Rcpp::as<int>(args["n_chr"]);
  const int maxgap = Rcpp::as<int>(args["maxgap"]);
  const int minoverlap = Rcpp::as<int>(args["minoverlap"]);
  const bool ignore_strand = Rcpp::as<bool>(args["ignore_strand"]);
  const int connected_mode = Rcpp::as<int>(args["connected_mode"]);
  const bool same_seqlevels = Rcpp::as<bool>(args["same_seqlevels"]);
  const int req_threads = Rcpp::as<int>(args["n_threads"]);
  const int workers = az_cpa_safe_threads(req_threads);

  const int K = static_cast<int>(starts_list.size());
  const int n_outcomes = 1 << K;
  const int n_pairs = static_cast<int>(pair_a.size());
  const int32_t* pap = INTEGER(pair_a);
  const int32_t* pbp = INTEGER(pair_b);

  int pair_map[6][6];
  for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) pair_map[i][j] = -1;
  for (int pid = 0; pid < n_pairs; ++pid) {
    pair_map[pap[pid] - 1][pbp[pid] - 1] = pid;
  }

  std::vector<int32_t> src_off(K + 1, 0);
  for (int k = 0; k < K; ++k) {
    Rcpp::IntegerVector st = starts_list[k];
    src_off[k + 1] = src_off[k] + static_cast<int32_t>(st.size());
  }
  const int32_t N = src_off[K];
  if (N == 0 || n_chr == 0) return R_NilValue;

  // Stage A: Single-pass Rle expansion into flat global arrays + chromosome bucket counts.
  std::vector<int32_t> g_seq(static_cast<size_t>(N));
  std::vector<int32_t> g_local_seq;
  if (!same_seqlevels) g_local_seq.resize(static_cast<size_t>(N));
  std::vector<int32_t> g_start(static_cast<size_t>(N));
  std::vector<int32_t> g_width(static_cast<size_t>(N));
  std::vector<uint8_t> g_strand(static_cast<size_t>(N));
  std::vector<uint8_t> g_src(static_cast<size_t>(N));
  std::vector<int32_t> chr_count(n_chr, 0);

  for (int k = 0; k < K; ++k) {
    Rcpp::IntegerVector sv = seq_vals_list[k];
    Rcpp::IntegerVector sl = seq_lens_list[k];
    Rcpp::IntegerVector sm = seq_map_list[k];
    Rcpp::IntegerVector st = starts_list[k];
    Rcpp::IntegerVector wd = widths_list[k];
    Rcpp::IntegerVector trv = str_vals_list[k];
    Rcpp::IntegerVector trl = str_lens_list[k];

    const int32_t* svp = INTEGER(sv);
    const int32_t* slp = INTEGER(sl);
    const int32_t* smp = INTEGER(sm);
    const int32_t* stp = INTEGER(st);
    const int32_t* wdp = INTEGER(wd);
    const int32_t* trvp = INTEGER(trv);
    const int32_t* trlp = INTEGER(trl);

    const int32_t base = src_off[k];
    const int32_t nk = src_off[k + 1] - base;
    for (int32_t i = 0; i < nk; ++i) {
      if (wdp[i] <= 0) return R_NilValue; // degenerate 0-width -> safe fallback
    }
    std::memcpy(g_start.data() + base, stp, static_cast<size_t>(nk) * sizeof(int32_t));
    std::memcpy(g_width.data() + base, wdp, static_cast<size_t>(nk) * sizeof(int32_t));
    std::fill_n(g_src.data() + base, nk, static_cast<uint8_t>(k));

    int32_t pos = base;
    for (R_xlen_t r = 0; r < sl.size(); ++r) {
      const int32_t loc_c = svp[r];
      const int32_t uni_c = smp[loc_c - 1];
      const int32_t len = slp[r];
      chr_count[uni_c - 1] += len;
      std::fill_n(g_seq.data() + pos, len, uni_c);
      if (!same_seqlevels) std::fill_n(g_local_seq.data() + pos, len, loc_c);
      pos += len;
    }
    pos = base;
    for (R_xlen_t r = 0; r < trl.size(); ++r) {
      std::fill_n(g_strand.data() + pos, trlp[r], static_cast<uint8_t>(trvp[r]));
      pos += trlp[r];
    }
  }

  std::vector<int32_t> chr_off(n_chr + 1, 0);
  for (int c = 0; c < n_chr; ++c) chr_off[c + 1] = chr_off[c] + chr_count[c];
  std::vector<int32_t> chr_cur = chr_off;

  struct Interval { int32_t start, end, g_idx; uint8_t src, strand; };
  struct EdgeKey  { uint32_t u, v_rank, v; };
  struct PairHit  { uint32_t loc_a, key_b, loc_b; };

  std::vector<Interval> ivs(static_cast<size_t>(N));
  for (int32_t p = 0; p < N; ++p) {
    const int32_t s0 = g_start[p];
    const int32_t cid = g_seq[p] - 1;
    ivs[chr_cur[cid]++] = Interval{s0, s0 + g_width[p] - 1, p, g_src[p], g_strand[p]};
  }

  const int64_t gap_adj = (minoverlap >= 1) ? (1 - static_cast<int64_t>(minoverlap))
                        : (maxgap >= 0 ? (static_cast<int64_t>(maxgap) + 1) : 0);

  // Stage B: OpenMP per-chromosome sweep-line + Union-Find + Venn + exact NCList pairwise hits.
  std::vector<int32_t> node_id(static_cast<size_t>(N), -1);
  std::vector<std::vector<int32_t>> chr_all_idx(n_chr);
  std::vector<std::vector<int32_t>> chr_peak_code(n_chr);
  std::vector<double> chr_counts(static_cast<size_t>(n_chr) * n_outcomes, 0.0);
  std::vector<double> chr_all_count(
    (connected_mode == 0) ? static_cast<size_t>(n_chr) * n_outcomes * K : 0, 0.0
  );
  std::vector<std::vector<std::vector<PairHit>>> chr_pair_edges(
    n_chr, std::vector<std::vector<PairHit>>(n_pairs)
  );

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers) if(workers > 1 && n_chr > 1)
#endif
  for (int c = 0; c < n_chr; ++c) {
    const int32_t c_st = chr_off[c], c_en = chr_off[c + 1], m = c_en - c_st;
    if (m <= 1) continue;

    std::sort(ivs.begin() + c_st, ivs.begin() + c_en,
              [](const Interval& a, const Interval& b) {
                if (a.start != b.start) return a.start < b.start;
                if (a.end != b.end) return a.end > b.end;
                return a.g_idx < b.g_idx;
              });

    int32_t src_cnt[6] = {0, 0, 0, 0, 0, 0};
    for (int32_t idx = c_st; idx < c_en; ++idx) src_cnt[ivs[idx].src]++;

    std::vector<int32_t> active;
    active.reserve(64);
    std::vector<EdgeKey> edges;
    edges.reserve(static_cast<size_t>(m) * 2);

    for (int32_t idx = c_st; idx < c_en; ++idx) {
      const Interval& cur = ivs[idx];
      if (minoverlap >= 1 && (cur.end - cur.start + 1) < minoverlap) continue;
      const int64_t cur_s = static_cast<int64_t>(cur.start);
      const uint32_t cur_rank = ignore_strand
        ? static_cast<uint32_t>(idx - c_st)
        : ((static_cast<uint32_t>(cur.strand) << 29) | static_cast<uint32_t>(idx - c_st));

      size_t write_pos = 0;
      const size_t act_sz = active.size();
      for (size_t ai = 0; ai < act_sz; ++ai) {
        const int32_t j = active[ai];
        const Interval& prev = ivs[j];
        if (static_cast<int64_t>(prev.end) + gap_adj < cur_s) continue;
        active[write_pos++] = j;
        if (prev.src == cur.src) continue;
        if (!ignore_strand && prev.strand != cur.strand && prev.strand != 3 && cur.strand != 3) continue;
        if (minoverlap >= 1) {
          const int32_t ov_end = (prev.end < cur.end) ? prev.end : cur.end;
          if (static_cast<int64_t>(ov_end) - cur_s + 1 < minoverlap) continue;
        }
        if (prev.g_idx < cur.g_idx) {
          edges.push_back(EdgeKey{static_cast<uint32_t>(prev.g_idx), cur_rank, static_cast<uint32_t>(cur.g_idx)});
        } else {
          const uint32_t prev_rank = ignore_strand
            ? static_cast<uint32_t>(j - c_st)
            : ((static_cast<uint32_t>(prev.strand) << 29) | static_cast<uint32_t>(j - c_st));
          edges.push_back(EdgeKey{static_cast<uint32_t>(cur.g_idx), prev_rank, static_cast<uint32_t>(prev.g_idx)});
        }
      }
      active.resize(write_pos);
      active.push_back(idx);
    }

    if (edges.empty()) continue;

    std::sort(edges.begin(), edges.end(), [](const EdgeKey& a, const EdgeKey& b) {
      if (a.u != b.u) return a.u < b.u;
      return a.v_rank < b.v_rank;
    });
    const size_t n_e = edges.size();

    std::vector<int32_t> node_to_peak;
    node_to_peak.reserve(static_cast<size_t>(m));
    auto& local_pairs = chr_pair_edges[c];

    for (size_t e = 0; e < n_e; ++e) {
      const int32_t u = static_cast<int32_t>(edges[e].u);
      const int32_t v = static_cast<int32_t>(edges[e].v);
      if (node_id[u] == -1) {
        node_id[u] = static_cast<int32_t>(node_to_peak.size());
        node_to_peak.push_back(u);
      }
      const int sa = g_src[u], sb = g_src[v];
      const uint32_t la = static_cast<uint32_t>(u - src_off[sa]);
      const uint32_t lb = static_cast<uint32_t>(v - src_off[sb]);
      const uint32_t kb = (src_cnt[sa] >= src_cnt[sb]) ? edges[e].v_rank : lb;
      local_pairs[pair_map[sa][sb]].push_back(PairHit{la, kb, lb});
    }
    for (size_t e = 0; e < n_e; ++e) {
      const int32_t v = static_cast<int32_t>(edges[e].v);
      if (node_id[v] == -1) {
        node_id[v] = static_cast<int32_t>(node_to_peak.size());
        node_to_peak.push_back(v);
      }
    }

    const int32_t Vc = static_cast<int32_t>(node_to_peak.size());
    std::vector<int32_t> parent(Vc);
    for (int32_t i = 0; i < Vc; ++i) parent[i] = i;

    for (size_t e = 0; e < n_e; ++e) {
      int32_t ru = uf_find(parent, node_id[edges[e].u]);
      int32_t rv = uf_find(parent, node_id[edges[e].v]);
      if (ru != rv) {
        if (ru < rv) parent[rv] = ru;
        else parent[ru] = rv;
      }
    }

    std::vector<int32_t> root_to_cid(Vc, -1), v_cid(Vc), comp_size;
    comp_size.reserve(static_cast<size_t>(Vc));
    int32_t n_mc = 0;
    for (int32_t v = 0; v < Vc; ++v) {
      const int32_t r = uf_find(parent, v);
      int32_t cid = root_to_cid[r];
      if (cid == -1) { cid = n_mc++; root_to_cid[r] = cid; comp_size.push_back(0); }
      v_cid[v] = cid;
      comp_size[cid]++;
    }

    std::vector<int32_t> comp_off(n_mc + 1, 0);
    for (int32_t i = 0; i < n_mc; ++i) comp_off[i + 1] = comp_off[i] + comp_size[i];
    std::vector<int32_t> comp_cur = comp_off;

    auto& out_idx = chr_all_idx[c];
    auto& out_code = chr_peak_code[c];
    out_idx.resize(Vc);
    out_code.resize(Vc);
    for (int32_t v = 0; v < Vc; ++v) out_idx[comp_cur[v_cid[v]]++] = node_to_peak[v];

    double* lc = chr_counts.data() + static_cast<size_t>(c) * n_outcomes;
    double* lac = (connected_mode == 0)
                  ? (chr_all_count.data() + static_cast<size_t>(c) * n_outcomes * K) : nullptr;
    int32_t cnt[8];
    for (int32_t i = 0; i < n_mc; ++i) {
      for (int j = 0; j < K; ++j) cnt[j] = 0;
      const int32_t st_i = comp_off[i], en_i = comp_off[i + 1];
      for (int32_t pos = st_i; pos < en_i; ++pos) cnt[g_src[out_idx[pos]]]++;
      int code = 0;
      int32_t min_pos = 2147483647;
      for (int j = 0; j < K; ++j) {
        if (cnt[j] > 0) { code = (code << 1) | 1; if (cnt[j] < min_pos) min_pos = cnt[j]; }
        else { code = (code << 1); }
      }
      lc[code] += (connected_mode == 2) ? 1.0 : static_cast<double>(min_pos);
      if (connected_mode == 0) {
        for (int j = 0; j < K; ++j) if (cnt[j] > 0) lac[code + j * n_outcomes] += static_cast<double>(cnt[j]);
      }
      for (int32_t pos = st_i; pos < en_i; ++pos) out_code[pos] = code;
    }
  }
  std::vector<Interval>().swap(ivs);
  Rcpp::checkUserInterrupt();

  // Stage C: Bucket into peak_code groups directly in C++ (ZERO R all_idx/peak_code vectors!) + accumulate Venn counts.
  std::vector<double> counts_v(n_outcomes, 0.0);
  std::vector<double> all_count_v((connected_mode == 0) ? static_cast<size_t>(n_outcomes) * K : 0, 0.0);
  std::vector<int32_t> code_cnt(n_outcomes, 0);

  for (int c = 0; c < n_chr; ++c) {
    for (int32_t code : chr_peak_code[c]) code_cnt[code]++;
    const double* lc = chr_counts.data() + static_cast<size_t>(c) * n_outcomes;
    for (int r = 0; r < n_outcomes; ++r) counts_v[r] += lc[r];
    if (connected_mode == 0) {
      const double* lac = chr_all_count.data() + static_cast<size_t>(c) * n_outcomes * K;
      for (int idx = 0; idx < n_outcomes * K; ++idx) all_count_v[idx] += lac[idx];
    }
  }
  for (int32_t p = 0; p < N; ++p) {
    if (node_id[p] == -1) {
      const int j = g_src[p];
      const int code = 1 << (K - 1 - j);
      code_cnt[code]++;
      counts_v[code] += 1.0;
      if (connected_mode == 0) all_count_v[code + j * n_outcomes] += 1.0;
    }
  }

  std::vector<int> active_codes;
  active_codes.reserve(n_outcomes);
  std::vector<int> code_to_grp(n_outcomes, -1);
  for (int c = 1; c < n_outcomes; ++c) {
    if (code_cnt[c] > 0) {
      code_to_grp[c] = static_cast<int>(active_codes.size());
      active_codes.push_back(c);
    }
  }
  const int n_grp = static_cast<int>(active_codes.size());

  struct RedItem {
    int32_t seq, start, width, orig_pos, g_idx;
    uint8_t skey, strand;
  };
  std::vector<std::vector<RedItem>> grp_items(n_grp);
  for (int g = 0; g < n_grp; ++g) grp_items[g].reserve(static_cast<size_t>(code_cnt[active_codes[g]]));

  for (int c = 0; c < n_chr; ++c) {
    const auto& idx_c = chr_all_idx[c];
    const auto& code_c = chr_peak_code[c];
    for (size_t i = 0; i < idx_c.size(); ++i) {
      const int gi = code_to_grp[code_c[i]];
      const int32_t p = idx_c[i];
      const uint8_t st = g_strand[p];
      grp_items[gi].push_back(RedItem{
        g_seq[p], g_start[p], g_width[p], static_cast<int32_t>(grp_items[gi].size()), p,
        ignore_strand ? static_cast<uint8_t>(0) : st, st
      });
    }
    std::vector<int32_t>().swap(chr_all_idx[c]);
    std::vector<int32_t>().swap(chr_peak_code[c]);
  }
  for (int32_t p = 0; p < N; ++p) {
    if (node_id[p] == -1) {
      const int code = 1 << (K - 1 - g_src[p]);
      const int gi = code_to_grp[code];
      const uint8_t st = g_strand[p];
      grp_items[gi].push_back(RedItem{
        g_seq[p], g_start[p], g_width[p], static_cast<int32_t>(grp_items[gi].size()), p,
        ignore_strand ? static_cast<uint8_t>(0) : st, st
      });
    }
  }
  std::vector<int32_t>().swap(node_id);

  // Stage D: OpenMP per-group reduce + strand collapse.
  struct GrpOut {
    std::vector<int32_t> seq_vals, seq_lens, starts, widths, str_vals, str_lens, part_end, rev_global;
  };
  std::vector<GrpOut> outs(n_grp);
  const int64_t mgw = static_cast<int64_t>(maxgap) + 1;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers) if(workers > 1 && n_grp > 1)
#endif
  for (int g = 0; g < n_grp; ++g) {
    auto& items = grp_items[g];
    const size_t sz = items.size();
    std::sort(items.begin(), items.end(), [](const RedItem& a, const RedItem& b) {
      if (a.seq != b.seq) return a.seq < b.seq;
      if (a.skey != b.skey) return a.skey < b.skey;
      if (a.start != b.start) return a.start < b.start;
      if (a.width != b.width) return a.width < b.width;
      return a.orig_pos < b.orig_pos;
    });

    auto& o = outs[g];
    o.starts.reserve(sz); o.widths.reserve(sz); o.part_end.reserve(sz);
    o.rev_global.resize(sz);
    o.seq_vals.reserve(32); o.seq_lens.reserve(32);
    o.str_vals.reserve(32); o.str_lens.reserve(32);

    int32_t cur_seq = items[0].seq, cur_start = items[0].start;
    int32_t cur_end = items[0].start + items[0].width - 1;
    uint8_t cur_skey = items[0].skey, cur_str = items[0].strand;
    o.rev_global[0] = items[0].g_idx + 1;

    auto flush_range = [&](int32_t r_seq, int32_t r_st, int32_t r_en, uint8_t r_str, int32_t end_cnt) {
      o.starts.push_back(r_st);
      o.widths.push_back(r_en - r_st + 1);
      o.part_end.push_back(end_cnt);
      if (!o.seq_vals.empty() && o.seq_vals.back() == r_seq) o.seq_lens.back()++;
      else { o.seq_vals.push_back(r_seq); o.seq_lens.push_back(1); }
      const int32_t sv_i = static_cast<int32_t>(r_str);
      if (!o.str_vals.empty() && o.str_vals.back() == sv_i) o.str_lens.back()++;
      else { o.str_vals.push_back(sv_i); o.str_lens.push_back(1); }
    };

    for (size_t i = 1; i < sz; ++i) {
      const RedItem& it = items[i];
      o.rev_global[i] = it.g_idx + 1;
      const int32_t it_end = it.start + it.width - 1;
      if (it.seq == cur_seq && it.skey == cur_skey &&
          static_cast<int64_t>(it.start) <= static_cast<int64_t>(cur_end) + mgw) {
        if (it_end > cur_end) cur_end = it_end;
        if (ignore_strand && cur_str != it.strand) cur_str = 3;
      } else {
        flush_range(cur_seq, cur_start, cur_end, cur_str, static_cast<int32_t>(i));
        cur_seq = it.seq; cur_skey = it.skey; cur_start = it.start; cur_end = it_end; cur_str = it.strand;
      }
    }
    flush_range(cur_seq, cur_start, cur_end, cur_str, static_cast<int32_t>(sz));
    std::vector<RedItem>().swap(items);
  }
  std::vector<std::vector<RedItem>>().swap(grp_items);
  Rcpp::checkUserInterrupt();

  // Stage E: OpenMP all-pairs sort + getRelationship + filter (ZERO R pair_qh/pair_sh vectors!).
  struct PairWork {
    std::vector<int32_t> keep_q, keep_s;
    std::vector<uint8_t> feat;
    std::vector<double> dist;
    bool had_hits = false;
  };
  std::vector<PairWork> pwork(n_pairs);
  const double maxgap_d = static_cast<double>(maxgap);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers) if(workers > 1 && n_pairs > 1)
#endif
  for (int pid = 0; pid < n_pairs; ++pid) {
    size_t tot = 0;
    for (int c = 0; c < n_chr; ++c) tot += chr_pair_edges[c][pid].size();
    if (tot == 0) continue;

    std::vector<PairHit> pe;
    pe.reserve(tot);
    for (int c = 0; c < n_chr; ++c) {
      auto& v = chr_pair_edges[c][pid];
      if (!v.empty()) {
        pe.insert(pe.end(), v.begin(), v.end());
        std::vector<PairHit>().swap(v);
      }
    }
    std::sort(pe.begin(), pe.end(), [](const PairHit& a, const PairHit& b) {
      if (a.loc_a != b.loc_a) return a.loc_a < b.loc_a;
      return a.key_b < b.key_b;
    });

    const int ka = pap[pid] - 1, kb = pbp[pid] - 1;
    const int32_t ba = src_off[ka], bb = src_off[kb];
    const int32_t* qst = g_start.data() + ba;
    const int32_t* qwd = g_width.data() + ba;
    const int32_t* sst = g_start.data() + bb;
    const int32_t* swd = g_width.data() + bb;
    const uint8_t* sstr = g_strand.data() + bb;

    auto& w = pwork[pid];
    w.had_hits = true;
    w.keep_q.reserve(tot); w.keep_s.reserve(tot); w.feat.reserve(tot); w.dist.reserve(tot);

    for (size_t h = 0; h < tot; ++h) {
      const int32_t qi = static_cast<int32_t>(pe[h].loc_a);
      const int32_t si = static_cast<int32_t>(pe[h].loc_b);
      const bool neg = (sstr[si] == 2);
      const double qs = static_cast<double>(qst[qi]);
      const double qe = static_cast<double>(qst[qi] + qwd[qi] - 1);
      const double fs0 = static_cast<double>(sst[si]);
      const double fe0 = static_cast<double>(sst[si] + swd[si] - 1);

      const double FeatureStart = neg ? fe0 : fs0;
      const double FeatureEnd   = neg ? fs0 : fe0;
      const double PeakStart    = neg ? qe  : qs;
      const double PeakEnd      = neg ? qs  : qe;

      const double ss = PeakStart - FeatureStart;
      const double ee = PeakEnd   - FeatureEnd;
      const double se = PeakStart - FeatureEnd;
      const double es = PeakEnd   - FeatureStart;

      uint8_t feat = 0;
      if (neg) {
        if (ss >= 0.0 && ee <= 0.0) feat = 1;
        if (ss <= 0.0 && ee >= 0.0) feat = 2;
        if (ss == 0.0 && ee == 0.0) feat = 3;
        if (ss < 0.0 && se >= 0.0 && ee <= 0.0) feat = 4;
        if (se < 0.0) feat = 5;
        if (ss > 0.0 && es <= 0.0 && ee >= 0.0) feat = 6;
        if (es > 0.0) feat = 7;
      } else {
        if (ss <= 0.0 && ee >= 0.0) feat = 1;
        if (ss >= 0.0 && ee <= 0.0) feat = 2;
        if (ss == 0.0 && ee == 0.0) feat = 3;
        if (ss > 0.0 && se <= 0.0 && ee >= 0.0) feat = 4;
        if (se > 0.0) feat = 5;
        if (ss < 0.0 && es >= 0.0 && ee <= 0.0) feat = 6;
        if (es < 0.0) feat = 7;
      }

      const double a1 = std::fabs(ss), a2 = std::fabs(ee), a3 = std::fabs(se), a4 = std::fabs(es);
      const double sdist = std::min(std::min(a1, a2), std::min(a3, a4));
      if (sdist < maxgap_d || feat == 1 || feat == 2 || feat == 3 || feat == 4 || feat == 6) {
        w.keep_q.push_back(qi); w.keep_s.push_back(si); w.feat.push_back(feat); w.dist.push_back(sdist);
      }
    }
  }
  std::vector<std::vector<std::vector<PairHit>>>().swap(chr_pair_edges);
  Rcpp::checkUserInterrupt();

  // Stage F (main thread): Materialize R objects cleanly in one sequential pass.
  // 1. Venn counts
  Rcpp::NumericVector counts_r = Rcpp::no_init(n_outcomes);
  std::memcpy(REAL(counts_r), counts_v.data(), static_cast<size_t>(n_outcomes) * sizeof(double));
  Rcpp::RObject all_count_r = R_NilValue;
  if (connected_mode == 0) {
    Rcpp::NumericMatrix acm = Rcpp::no_init(n_outcomes, K);
    std::memcpy(REAL(acm), all_count_v.data(), static_cast<size_t>(n_outcomes) * K * sizeof(double));
    all_count_r = acm;
  }

  // 2. Prefixed names + syntactic name check (done in ONE pass over raw_names_list!)
  Rcpp::List prefixed_names_list(K);
  std::vector<SEXP> pnames_sexp(K), raw_names_sexp(K);
  std::vector<bool> set_clean_pref(K, true), set_clean_suff(K, true);
  char pbuf[512];
  std::string heap_pbuf;

  for (int k = 0; k < K; ++k) {
    SEXP raw_nm = raw_names_list[k];
    raw_names_sexp[k] = raw_nm;
    const R_xlen_t nk = Rf_xlength(raw_nm);
    SEXP sn = STRING_ELT(set_names, k);
    const char* snc = CHAR(sn);
    const size_t snl = static_cast<size_t>(Rf_length(sn));

    Rcpp::CharacterVector pref(nk);
    for (R_xlen_t i = 0; i < nk; ++i) {
      SEXP el = STRING_ELT(raw_nm, i);
      if (el == NA_STRING) {
        set_clean_pref[k] = false; set_clean_suff[k] = false;
      }
      const char* ec = (el == NA_STRING) ? "NA" : CHAR(el);
      const size_t elen = (el == NA_STRING) ? 2 : static_cast<size_t>(Rf_length(el));
      if (set_clean_pref[k] && !az_is_syntactic_prefix(ec, elen)) set_clean_pref[k] = false;
      if (set_clean_suff[k] && !az_is_syntactic_suffix(ec, elen)) set_clean_suff[k] = false;

      const size_t tot = snl + 2 + elen;
      if (tot <= sizeof(pbuf)) {
        std::memcpy(pbuf, snc, snl); pbuf[snl] = '_'; pbuf[snl + 1] = '_';
        std::memcpy(pbuf + snl + 2, ec, elen);
        SET_STRING_ELT(pref, i, Rf_mkCharLen(pbuf, static_cast<int>(tot)));
      } else {
        heap_pbuf.resize(tot);
        std::memcpy(&heap_pbuf[0], snc, snl); heap_pbuf[snl] = '_'; heap_pbuf[snl + 1] = '_';
        std::memcpy(&heap_pbuf[0] + snl + 2, ec, elen);
        SET_STRING_ELT(pref, i, Rf_mkCharLen(heap_pbuf.data(), static_cast<int>(tot)));
      }
    }
    prefixed_names_list[k] = pref;
    pnames_sexp[k] = pref;
  }

  // 3. Shared "1"..max_m CHARSXP table + peaklist groups
  size_t max_m = 0;
  for (int g = 0; g < n_grp; ++g) if (outs[g].starts.size() > max_m) max_m = outs[g].starts.size();
  Rcpp::CharacterVector num_chars(static_cast<R_xlen_t>(max_m));
  char num_buf[16];
  for (size_t i = 0; i < max_m; ++i) {
    const int len = fast_u32_to_str(static_cast<uint32_t>(i + 1), num_buf);
    SET_STRING_ELT(num_chars, static_cast<R_xlen_t>(i), Rf_mkCharLen(num_buf, len));
  }

  Rcpp::List res_groups(n_grp);
  Rcpp::IntegerVector res_codes = Rcpp::no_init(n_grp);
  size_t n_uniq = 0, tot_m_rng = 0, tot_m_rev = 0;
  int n_uniq_grp = 0, n_merged_grp = 0;

  for (int g = 0; g < n_grp; ++g) {
    const int code = active_codes[g];
    res_codes[g] = code;
    const auto& o = outs[g];
    const size_t n_rev = o.rev_global.size(), n_rng = o.starts.size();
    if ((code & (code - 1)) == 0) { n_uniq_grp++; n_uniq += n_rev; }
    else { n_merged_grp++; tot_m_rng += n_rng; tot_m_rev += n_rev; }

    Rcpp::CharacterVector pk_names(static_cast<R_xlen_t>(n_rev));
    for (size_t i = 0; i < n_rev; ++i) {
      const int32_t p = o.rev_global[i] - 1;
      const int s = g_src[p];
      SET_STRING_ELT(pk_names, static_cast<R_xlen_t>(i), STRING_ELT(pnames_sexp[s], p - src_off[s]));
    }
    Rcpp::CharacterVector part_names(static_cast<R_xlen_t>(n_rng));
    for (size_t i = 0; i < n_rng; ++i) {
      SET_STRING_ELT(part_names, static_cast<R_xlen_t>(i), STRING_ELT(num_chars, static_cast<R_xlen_t>(i)));
    }
    res_groups[g] = Rcpp::List::create(
      Rcpp::Named("seq_vals") = Rcpp::wrap(o.seq_vals),
      Rcpp::Named("seq_lens") = Rcpp::wrap(o.seq_lens),
      Rcpp::Named("starts") = Rcpp::wrap(o.starts),
      Rcpp::Named("widths") = Rcpp::wrap(o.widths),
      Rcpp::Named("str_vals") = Rcpp::wrap(o.str_vals),
      Rcpp::Named("str_lens") = Rcpp::wrap(o.str_lens),
      Rcpp::Named("part_end") = Rcpp::wrap(o.part_end),
      Rcpp::Named("part_names") = part_names,
      Rcpp::Named("peak_names") = pk_names
    );
  }

  // 4. uniquePeaks / mergedPeaks / peaksInMergedPeaks
  Rcpp::RObject um_obj = R_NilValue;
  if (same_seqlevels && n_uniq_grp > 0 && n_merged_grp > 0) {
    std::vector<int32_t> uniq_idx, merged_rev_idx;
    uniq_idx.reserve(n_uniq);
    merged_rev_idx.reserve(tot_m_rev);

    Rcpp::IntegerVector m_starts = Rcpp::no_init(static_cast<R_xlen_t>(tot_m_rng));
    Rcpp::IntegerVector m_widths = Rcpp::no_init(static_cast<R_xlen_t>(tot_m_rng));
    Rcpp::IntegerVector m_part_end = Rcpp::no_init(static_cast<R_xlen_t>(tot_m_rng));
    Rcpp::CharacterVector m_part_names(static_cast<R_xlen_t>(tot_m_rng));
    Rcpp::CharacterVector m_peak_names(static_cast<R_xlen_t>(tot_m_rev));
    std::vector<int32_t> m_seq_vals, m_seq_lens, m_str_vals, m_str_lens;

    int32_t *mstp = INTEGER(m_starts), *mwdp = INTEGER(m_widths), *mpep = INTEGER(m_part_end);
    size_t rng_pos = 0, rev_pos = 0;

    for (int g = 0; g < n_grp; ++g) {
      const int code = active_codes[g];
      auto& o = outs[g];
      if ((code & (code - 1)) == 0) {
        uniq_idx.insert(uniq_idx.end(), o.rev_global.begin(), o.rev_global.end());
      } else {
        const size_t nr = o.starts.size(), nv = o.rev_global.size();
        std::memcpy(mstp + rng_pos, o.starts.data(), nr * sizeof(int32_t));
        std::memcpy(mwdp + rng_pos, o.widths.data(), nr * sizeof(int32_t));
        const int32_t rev_off = static_cast<int32_t>(rev_pos);
        for (size_t j = 0; j < nr; ++j) {
          mpep[rng_pos + j] = o.part_end[j] + rev_off;
          SET_STRING_ELT(m_part_names, static_cast<R_xlen_t>(rng_pos + j),
                         STRING_ELT(num_chars, static_cast<R_xlen_t>(j)));
        }
        for (size_t j = 0; j < nv; ++j) {
          const int32_t p = o.rev_global[j] - 1;
          const int s = g_src[p];
          SET_STRING_ELT(m_peak_names, static_cast<R_xlen_t>(rev_pos + j),
                         STRING_ELT(pnames_sexp[s], p - src_off[s]));
        }
        merged_rev_idx.insert(merged_rev_idx.end(), o.rev_global.begin(), o.rev_global.end());
        for (size_t r = 0; r < o.seq_vals.size(); ++r) {
          if (!m_seq_vals.empty() && m_seq_vals.back() == o.seq_vals[r]) m_seq_lens.back() += o.seq_lens[r];
          else { m_seq_vals.push_back(o.seq_vals[r]); m_seq_lens.push_back(o.seq_lens[r]); }
        }
        for (size_t r = 0; r < o.str_vals.size(); ++r) {
          if (!m_str_vals.empty() && m_str_vals.back() == o.str_vals[r]) m_str_lens.back() += o.str_lens[r];
          else { m_str_vals.push_back(o.str_vals[r]); m_str_lens.push_back(o.str_lens[r]); }
        }
        rng_pos += nr;
        rev_pos += nv;
      }
      o = GrpOut{};
    }

    Rcpp::List uniq_res = az_cpa_gather_subset(
      uniq_idx, g_seq, g_start, g_width, g_strand, g_src, src_off, pnames_sexp, mcols_lists
    );
    Rcpp::List in_merged_res = az_cpa_gather_subset(
      merged_rev_idx, g_seq, g_start, g_width, g_strand, g_src, src_off, pnames_sexp, mcols_lists
    );
    Rcpp::List merged_res = Rcpp::List::create(
      Rcpp::Named("seq_vals") = Rcpp::wrap(m_seq_vals), Rcpp::Named("seq_lens") = Rcpp::wrap(m_seq_lens),
      Rcpp::Named("starts") = m_starts, Rcpp::Named("widths") = m_widths,
      Rcpp::Named("str_vals") = Rcpp::wrap(m_str_vals), Rcpp::Named("str_lens") = Rcpp::wrap(m_str_lens),
      Rcpp::Named("part_end") = m_part_end, Rcpp::Named("part_names") = m_part_names,
      Rcpp::Named("peak_names") = m_peak_names
    );
    bool any_null_mc = false;
    Rcpp::List umc = uniq_res["mcols"];
    for (R_xlen_t ci = 0; ci < umc.size(); ++ci) if (Rf_isNull(umc[ci])) { any_null_mc = true; break; }
    um_obj = Rcpp::List::create(
      Rcpp::Named("unique") = uniq_res, Rcpp::Named("merged") = merged_res,
      Rcpp::Named("in_merged") = in_merged_res,
      Rcpp::Named("uniq_idx") = any_null_mc ? Rcpp::RObject(Rcpp::wrap(uniq_idx)) : Rcpp::RObject(R_NilValue),
      Rcpp::Named("merged_rev_idx") = any_null_mc ? Rcpp::RObject(Rcpp::wrap(merged_rev_idx)) : Rcpp::RObject(R_NilValue)
    );
  }
  std::vector<GrpOut>().swap(outs);

  // 5. Pairwise overlappingPeaks tables
  SEXP feat_chars[8] = {
    NA_STRING, Rf_mkChar("includeFeature"), Rf_mkChar("inside"), Rf_mkChar("overlap"),
    Rf_mkChar("overlapEnd"), Rf_mkChar("downstream"), Rf_mkChar("overlapStart"), Rf_mkChar("upstream")
  };

  auto gather_mcols_1set = [](const Rcpp::List& mc_set, const std::vector<int32_t>& idx, bool& all_ok) -> Rcpp::List {
    const int nc = static_cast<int>(mc_set.size());
    Rcpp::List out(nc);
    const R_xlen_t M = static_cast<R_xlen_t>(idx.size());
    for (int c = 0; c < nc; ++c) {
      SEXP col = mc_set[c];
      const int tp = TYPEOF(col);
      if (Rf_isObject(col) || (tp != INTSXP && tp != REALSXP && tp != LGLSXP && tp != STRSXP)) {
        out[c] = R_NilValue; all_ok = false; continue;
      }
      if (tp == INTSXP) {
        const int32_t* src = INTEGER(col);
        Rcpp::IntegerVector v = Rcpp::no_init(M);
        int32_t* dst = INTEGER(v);
        for (R_xlen_t i = 0; i < M; ++i) dst[i] = src[idx[i]];
        out[c] = v;
      } else if (tp == REALSXP) {
        const double* src = REAL(col);
        Rcpp::NumericVector v = Rcpp::no_init(M);
        double* dst = REAL(v);
        for (R_xlen_t i = 0; i < M; ++i) dst[i] = src[idx[i]];
        out[c] = v;
      } else if (tp == LGLSXP) {
        const int* src = LOGICAL(col);
        Rcpp::LogicalVector v = Rcpp::no_init(M);
        int* dst = LOGICAL(v);
        for (R_xlen_t i = 0; i < M; ++i) dst[i] = src[idx[i]];
        out[c] = v;
      } else {
        Rcpp::CharacterVector v(M);
        for (R_xlen_t i = 0; i < M; ++i) SET_STRING_ELT(v, i, STRING_ELT(col, idx[i]));
        out[c] = v;
      }
    }
    return out;
  };

  const int32_t* pair_seq_base = same_seqlevels ? g_seq.data() : g_local_seq.data();
  Rcpp::List pair_results(n_pairs);

  for (int pid = 0; pid < n_pairs; ++pid) {
    auto& w = pwork[pid];
    if (!w.had_hits) { pair_results[pid] = R_NilValue; continue; }
    const int ka = pap[pid] - 1, kb = pbp[pid] - 1;
    const int32_t ba = src_off[ka], bb = src_off[kb];
    const R_xlen_t M = static_cast<R_xlen_t>(w.keep_q.size());

    SEXP q_names = raw_names_sexp[ka], s_names = raw_names_sexp[kb];
    const int32_t* qseq = pair_seq_base + ba;
    const int32_t* qst = g_start.data() + ba;
    const int32_t* qwd = g_width.data() + ba;
    const uint8_t* qstr = g_strand.data() + ba;
    const int32_t* sseq = pair_seq_base + bb;
    const int32_t* sst = g_start.data() + bb;
    const int32_t* swd = g_width.data() + bb;
    const uint8_t* sstr = g_strand.data() + bb;

    Rcpp::CharacterVector peaks1(M), peaks2(M), ov_feat(M), rn(M);
    Rcpp::IntegerVector seq1 = Rcpp::no_init(M), start1 = Rcpp::no_init(M), end1 = Rcpp::no_init(M), width1 = Rcpp::no_init(M), strand1 = Rcpp::no_init(M);
    Rcpp::IntegerVector seq2 = Rcpp::no_init(M), start2 = Rcpp::no_init(M), end2 = Rcpp::no_init(M), width2 = Rcpp::no_init(M), strand2 = Rcpp::no_init(M);
    Rcpp::NumericVector s_dist = Rcpp::no_init(M);

    int32_t *seq1p = INTEGER(seq1), *st1p = INTEGER(start1), *en1p = INTEGER(end1), *wd1p = INTEGER(width1), *sr1p = INTEGER(strand1);
    int32_t *seq2p = INTEGER(seq2), *st2p = INTEGER(start2), *en2p = INTEGER(end2), *wd2p = INTEGER(width2), *sr2p = INTEGER(strand2);
    double* distp = REAL(s_dist);

    for (R_xlen_t i = 0; i < M; ++i) {
      const int32_t qi = w.keep_q[i], si = w.keep_s[i];
      SEXP qn = STRING_ELT(q_names, qi), sn = STRING_ELT(s_names, si);
      SET_STRING_ELT(peaks1, i, qn); SET_STRING_ELT(peaks2, i, sn);

      seq1p[i] = qseq[qi]; st1p[i] = qst[qi]; wd1p[i] = qwd[qi]; en1p[i] = qst[qi] + qwd[qi] - 1; sr1p[i] = static_cast<int32_t>(qstr[qi]);
      seq2p[i] = sseq[si]; st2p[i] = sst[si]; wd2p[i] = swd[si]; en2p[i] = sst[si] + swd[si] - 1; sr2p[i] = static_cast<int32_t>(sstr[si]);

      SET_STRING_ELT(ov_feat, i, feat_chars[w.feat[i]]);
      distp[i] = w.dist[i];

      const char* qc = (qn == NA_STRING) ? "NA" : CHAR(qn);
      const size_t ql = (qn == NA_STRING) ? 2 : static_cast<size_t>(Rf_length(qn));
      const char* sc = (sn == NA_STRING) ? "NA" : CHAR(sn);
      const size_t sl = (sn == NA_STRING) ? 2 : static_cast<size_t>(Rf_length(sn));
      const size_t tot = ql + 1 + sl;
      if (tot <= sizeof(pbuf)) {
        std::memcpy(pbuf, qc, ql); pbuf[ql] = '_'; std::memcpy(pbuf + ql + 1, sc, sl);
        SET_STRING_ELT(rn, i, Rf_mkCharLen(pbuf, static_cast<int>(tot)));
      } else {
        heap_pbuf.resize(tot);
        std::memcpy(&heap_pbuf[0], qc, ql); heap_pbuf[ql] = '_'; std::memcpy(&heap_pbuf[0] + ql + 1, sc, sl);
        SET_STRING_ELT(rn, i, Rf_mkCharLen(heap_pbuf.data(), static_cast<int>(tot)));
      }
    }

    bool mc1_ok = true, mc2_ok = true;
    Rcpp::List mc1_out = gather_mcols_1set(mcols_per_set[ka], w.keep_q, mc1_ok);
    Rcpp::List mc2_out = gather_mcols_1set(mcols_per_set[kb], w.keep_s, mc2_ok);

    Rcpp::RObject kq_obj = R_NilValue, ks_obj = R_NilValue;
    if (!mc1_ok) {
      Rcpp::IntegerVector kqv = Rcpp::no_init(M);
      int32_t* p1 = INTEGER(kqv);
      for (R_xlen_t i = 0; i < M; ++i) p1[i] = w.keep_q[i] + 1;
      kq_obj = kqv;
    }
    if (!mc2_ok) {
      Rcpp::IntegerVector ksv = Rcpp::no_init(M);
      int32_t* p2 = INTEGER(ksv);
      for (R_xlen_t i = 0; i < M; ++i) p2[i] = w.keep_s[i] + 1;
      ks_obj = ksv;
    }

    pair_results[pid] = Rcpp::List::create(
      Rcpp::Named("peaks1") = peaks1, Rcpp::Named("seq1") = seq1,
      Rcpp::Named("start1") = start1, Rcpp::Named("end1") = end1,
      Rcpp::Named("width1") = width1, Rcpp::Named("strand1") = strand1,
      Rcpp::Named("mc1") = mc1_out,
      Rcpp::Named("peaks2") = peaks2, Rcpp::Named("seq2") = seq2,
      Rcpp::Named("start2") = start2, Rcpp::Named("end2") = end2,
      Rcpp::Named("width2") = width2, Rcpp::Named("strand2") = strand2,
      Rcpp::Named("mc2") = mc2_out,
      Rcpp::Named("overlapFeature") = ov_feat,
      Rcpp::Named("shortestDistance") = s_dist,
      Rcpp::Named("row_names") = rn,
      Rcpp::Named("clean_names") = (set_clean_pref[ka] && set_clean_suff[kb]),
      Rcpp::Named("keep_q") = kq_obj,
      Rcpp::Named("keep_s") = ks_obj
    );
    std::vector<int32_t>().swap(w.keep_q);
    std::vector<int32_t>().swap(w.keep_s);
    std::vector<uint8_t>().swap(w.feat);
    std::vector<double>().swap(w.dist);
  }

  return Rcpp::List::create(
    Rcpp::Named("counts") = counts_r,
    Rcpp::Named("all_count") = all_count_r,
    Rcpp::Named("codes") = res_codes,
    Rcpp::Named("groups") = res_groups,
    Rcpp::Named("prefixed_names") = prefixed_names_list,
    Rcpp::Named("um") = um_obj,
    Rcpp::Named("pairs") = pair_results
  );
}

// [[Rcpp::export]]
SEXP az_chippeakanno_exec(int op, Rcpp::List args) {
  switch (op) {
    case 1: return az_cpa_cc_venn(args);
    case 2: return az_cpa_check_dup_all(args);
    case 3: return az_cpa_collapse_strands(args);
    case 4: return az_cpa_pair_table(args);
    case 10: return az_cpa_full_pipeline(args);
    default: Rcpp::stop("az_chippeakanno_exec: unknown op %d", op);
  }
  return R_NilValue;
}
