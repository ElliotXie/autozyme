/*
 * _of_fast_c.c — Portable self-contained C99 acceleration kernels for OrthoFinder v3.2 `-fgt`.
 *
 * Zero Python.h dependency (loaded via ctypes.CDLL, releasing GIL automatically).
 * Optional OpenMP multi-threading (#ifdef _OPENMP) when n_threads > 1.
 *
 * Kernels:
 *   1. of_stride_batch        — exact bitmask STRIDE across all gene trees
 *   2. of_prune_trees_batch   — exact branch-length-preserving subtree pruning (update_trees)
 *   3. of_analyse_trees_batch — exact Pass 1 & Pass 2 rooting, resolve_tree, orthologs,
 *                               duplications, xenologs, HOGs, and resolved tree writing
 */

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define OF_EXPORT __declspec(dllexport)
#else
#define OF_EXPORT __attribute__((visibility("default")))
#endif

OF_EXPORT int of_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

OF_EXPORT void of_free(void *p) {
    free(p);
}

OF_EXPORT void of_free_ptr_array(void **arr, int n) {
    if (!arr) return;
    for (int i = 0; i < n; i++) {
        free(arr[i]);
        arr[i] = NULL;
    }
}

/* =========================================================================
 * 1. Bitset, StrBuf, FileSlurp, and Thread-Safe Slice Sort Utilities
 * ========================================================================= */

static inline void bs_zero(uint64_t *a, int W) {
    for (int w = 0; w < W; w++) a[w] = 0;
}
static inline void bs_copy(uint64_t *dst, const uint64_t *src, int W) {
    for (int w = 0; w < W; w++) dst[w] = src[w];
}
static inline void bs_set(uint64_t *a, int bit) {
    a[bit >> 6] |= (uint64_t)1 << (bit & 63);
}
static inline int bs_test(const uint64_t *a, int bit) {
    return (int)((a[bit >> 6] >> (bit & 63)) & 1);
}
static inline void bs_or_eq(uint64_t *dst, const uint64_t *src, int W) {
    for (int w = 0; w < W; w++) dst[w] |= src[w];
}
static inline void bs_or3(uint64_t *dst, const uint64_t *a, const uint64_t *b, int W) {
    for (int w = 0; w < W; w++) dst[w] = a[w] | b[w];
}
static inline void bs_and3(uint64_t *dst, const uint64_t *a, const uint64_t *b, int W) {
    for (int w = 0; w < W; w++) dst[w] = a[w] & b[w];
}
static inline void bs_andnot_eq(uint64_t *dst, const uint64_t *b, int W) {
    for (int w = 0; w < W; w++) dst[w] &= ~b[w];
}
static inline int bs_is_zero(const uint64_t *a, int W) {
    uint64_t acc = 0;
    for (int w = 0; w < W; w++) acc |= a[w];
    return acc == 0;
}
static inline int bs_eq(const uint64_t *a, const uint64_t *b, int W) {
    uint64_t diff = 0;
    for (int w = 0; w < W; w++) diff |= (a[w] ^ b[w]);
    return diff == 0;
}
static inline int bs_intersects(const uint64_t *a, const uint64_t *b, int W) {
    uint64_t acc = 0;
    for (int w = 0; w < W; w++) acc |= (a[w] & b[w]);
    return acc != 0;
}
static inline int bs_is_subset(const uint64_t *sub, const uint64_t *sup, int W) {
    uint64_t bad = 0;
    for (int w = 0; w < W; w++) bad |= (sub[w] & ~sup[w]);
    return bad == 0;
}
static inline int bs_popcount(const uint64_t *a, int W) {
    int c = 0;
    for (int w = 0; w < W; w++) c += __builtin_popcountll(a[w]);
    return c;
}
static inline int bs_and_popcount(const uint64_t *a, const uint64_t *b, int W) {
    int c = 0;
    for (int w = 0; w < W; w++) c += __builtin_popcountll(a[w] & b[w]);
    return c;
}
static inline int bs_ctz(const uint64_t *a, int W) {
    for (int w = 0; w < W; w++) {
        if (a[w]) return (w << 6) + __builtin_ctzll(a[w]);
    }
    return -1;
}
static inline int bs_msb(const uint64_t *a, int W) {
    for (int w = W - 1; w >= 0; w--) {
        if (a[w]) return (w << 6) + (63 - __builtin_clzll(a[w]));
    }
    return -1;
}

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} StrBuf;

static inline void sb_init(StrBuf *sb) {
    sb->data = NULL;
    sb->len = 0;
    sb->cap = 0;
}
static inline void sb_free(StrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = 0;
    sb->cap = 0;
}
static inline void sb_clear(StrBuf *sb) {
    sb->len = 0;
}
static void sb_reserve(StrBuf *sb, size_t extra) {
    size_t need = sb->len + extra + 1;
    if (need <= sb->cap) return;
    size_t ncap = sb->cap ? sb->cap : 256;
    while (ncap < need) ncap <<= 1;
    char *nd = (char *)realloc(sb->data, ncap);
    if (!nd) return;
    sb->data = nd;
    sb->cap = ncap;
}
static inline void sb_append(StrBuf *sb, const char *s, size_t n) {
    if (n == 0) return;
    if (sb->len + n + 1 > sb->cap) sb_reserve(sb, n);
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
}
static inline void sb_putc(StrBuf *sb, char c) {
    if (sb->len + 2 > sb->cap) sb_reserve(sb, 1);
    sb->data[sb->len++] = c;
}
static inline void sb_append_cstr(StrBuf *sb, const char *s) {
    sb_append(sb, s, strlen(s));
}
static inline void sb_append_int(StrBuf *sb, int64_t v) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)v);
    if (n > 0) sb_append(sb, tmp, (size_t)n);
}
static inline void sb_append_g(StrBuf *sb, double v) {
    char tmp[64];
    int n = snprintf(tmp, sizeof(tmp), "%g", v);
    if (n > 0) sb_append(sb, tmp, (size_t)n);
}

/* Negative errno is fatal, distinct from the positive parser fallback codes.
 * Buffered writes can appear complete until fclose flushes the stream. */
static int write_output(const char *path, const StrBuf *sb) {
    FILE *out = fopen(path, "wb");
    if (!out) return -(errno ? errno : EIO);
    errno = 0;
    int err = 0;
    if ((sb->len && fwrite(sb->data, 1, sb->len, out) != sb->len) || ferror(out))
        err = errno ? errno : EIO;
    if (fclose(out) != 0 && !err) err = errno ? errno : EIO;
    if (err) {
        /* A restart skips existing FASTAs. Avoid leaving a truncated regular
         * output, but never unlink a device such as /dev/full. */
        struct stat st;
        if (stat(path, &st) == 0 && S_ISREG(st.st_mode)) remove(path);
    }
    return -err;
}

static char *slurp_file(const char *path, size_t *out_len) {
    *out_len = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    long sz = -1;
    char *buf = NULL;
    int err = 0;
    if (fseek(f, 0, SEEK_END) || (sz = ftell(f)) < 0 || fseek(f, 0, SEEK_SET)) {
        err = errno ? errno : EIO;
    } else if (!(buf = (char *)malloc((size_t)sz + 1))) {
        err = ENOMEM;
    } else {
        errno = 0;
        size_t nr = fread(buf, 1, (size_t)sz, f);
        if (nr != (size_t)sz || ferror(f)) err = errno ? errno : EIO;
    }
    if (fclose(f) && !err) err = errno ? errno : EIO;
    if (err) {
        free(buf);
        errno = err;
        return NULL;
    }
    buf[sz] = 0;
    *out_len = (size_t)sz;
    return buf;
}

typedef struct {
    const char *ptr;
    int32_t len;
} Slice;

static int cmp_slice(const void *a, const void *b) {
    const Slice *sa = (const Slice *)a;
    const Slice *sb = (const Slice *)b;
    int32_t m = sa->len < sb->len ? sa->len : sb->len;
    int r = m > 0 ? memcmp(sa->ptr, sb->ptr, (size_t)m) : 0;
    if (r != 0) return r;
    return (sa->len > sb->len) - (sa->len < sb->len);
}

/* Parse canonical non-negative integer without leading zeros (or "0") */
static inline int parse_canon_int(const char *s, int len, int *out_val) {
    if (len <= 0) return 0;
    if (len > 1 && s[0] == '0') return 0;
    int v = 0;
    for (int i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < '0' || c > '9') return 0;
        v = v * 10 + (c - '0');
    }
    *out_val = v;
    return 1;
}

static inline int parse_sp_seq(const char *s, int len, int *out_sp, int *out_seq) {
    int u = -1;
    for (int i = 0; i < len; i++) {
        if (s[i] == '_') { u = i; break; }
    }
    if (u <= 0 || u >= len - 1) return 0;
    return parse_canon_int(s, u, out_sp) && parse_canon_int(s + u + 1, len - u - 1, out_seq);
}

/* Match upstream _FLOAT_RE before strtod. Its exponent requires a sign.
 * Leave flexible prefix handling of unusual tokens to the Python reader. */
static inline int parse_float_span(const char *s, int len, double *out_val) {
    if (len <= 0 || len >= 60) return 0;
    int i = (s[0] == '+' || s[0] == '-');
    if (i == len || s[i] < '0' || s[i] > '9') return 0;
    while (i < len && s[i] >= '0' && s[i] <= '9') i++;
    if (i < len && s[i] == '.') {
        i++;
        while (i < len && s[i] >= '0' && s[i] <= '9') i++;
    }
    if (i < len && (s[i] == 'e' || s[i] == 'E')) {
        if (++i == len || (s[i] != '+' && s[i] != '-')) return 0;
        if (++i == len) return 0;
        while (i < len && s[i] >= '0' && s[i] <= '9') i++;
    }
    if (i != len) return 0;
    char tmp[64], *endp;
    memcpy(tmp, s, (size_t)len);
    tmp[len] = 0;
    *out_val = strtod(tmp, &endp);
    return endp == tmp + len;
}

/* Flexible Newick format 0 consumes the first number and stops at '/'.
 * The distance after the second support therefore keeps its default. */
static int parse_dual_support(const char *s, int len, double *value) {
    const char *sep = memchr(s, '/', (size_t)len);
    double second;
    return sep && parse_float_span(s, (int)(sep - s), value)
               && parse_float_span(sep + 1, len - (int)(sep - s) - 1, &second);
}

/* =========================================================================
 * 2. Flat C Tree Structure (`CTree`) + Doubly-Linked Children + Newick I/O
 * ========================================================================= */

typedef struct {
    int32_t n;
    int32_t cap;
    int32_t root;
    int32_t *parent;
    int32_t *first_child;
    int32_t *last_child;
    int32_t *next_sib;
    int32_t *prev_sib;
    int32_t *n_children;
    double  *dist;
    double  *support;
    int32_t *name_off;
    int32_t *name_len;
    int32_t *gt_num;     /* -1 or 0,1,2... for n0, n1, ... */
    int32_t *leaf_sp;    /* mapped species index (dfs_idx or stride bit), -1 for internal */
    int32_t *leaf_seq;   /* parsed seq_id, -1 if not canonical */
    int32_t *leaf_orig_sp; /* original integer species ID */
    uint8_t *deleted;
    char    *nw_buf;     /* owned Newick buffer */
    size_t   nw_len;
} CTree;

static void ctree_init(CTree *t) {
    memset(t, 0, sizeof(*t));
    t->root = -1;
}

static void ctree_free(CTree *t) {
    free(t->parent);
    free(t->first_child);
    free(t->last_child);
    free(t->next_sib);
    free(t->prev_sib);
    free(t->n_children);
    free(t->dist);
    free(t->support);
    free(t->name_off);
    free(t->name_len);
    free(t->gt_num);
    free(t->leaf_sp);
    free(t->leaf_seq);
    free(t->leaf_orig_sp);
    free(t->deleted);
    free(t->nw_buf);
    memset(t, 0, sizeof(*t));
    t->root = -1;
}

static void ctree_grow(CTree *t, int32_t min_cap) {
    if (min_cap <= t->cap) return;
    int32_t ncap = t->cap ? t->cap : 64;
    while (ncap < min_cap) ncap <<= 1;
    t->parent       = (int32_t *)realloc(t->parent,       (size_t)ncap * sizeof(int32_t));
    t->first_child  = (int32_t *)realloc(t->first_child,  (size_t)ncap * sizeof(int32_t));
    t->last_child   = (int32_t *)realloc(t->last_child,   (size_t)ncap * sizeof(int32_t));
    t->next_sib     = (int32_t *)realloc(t->next_sib,     (size_t)ncap * sizeof(int32_t));
    t->prev_sib     = (int32_t *)realloc(t->prev_sib,     (size_t)ncap * sizeof(int32_t));
    t->n_children   = (int32_t *)realloc(t->n_children,   (size_t)ncap * sizeof(int32_t));
    t->dist         = (double  *)realloc(t->dist,         (size_t)ncap * sizeof(double));
    t->support      = (double  *)realloc(t->support,      (size_t)ncap * sizeof(double));
    t->name_off     = (int32_t *)realloc(t->name_off,     (size_t)ncap * sizeof(int32_t));
    t->name_len     = (int32_t *)realloc(t->name_len,     (size_t)ncap * sizeof(int32_t));
    t->gt_num       = (int32_t *)realloc(t->gt_num,       (size_t)ncap * sizeof(int32_t));
    t->leaf_sp      = (int32_t *)realloc(t->leaf_sp,      (size_t)ncap * sizeof(int32_t));
    t->leaf_seq     = (int32_t *)realloc(t->leaf_seq,     (size_t)ncap * sizeof(int32_t));
    t->leaf_orig_sp = (int32_t *)realloc(t->leaf_orig_sp, (size_t)ncap * sizeof(int32_t));
    t->deleted      = (uint8_t *)realloc(t->deleted,      (size_t)ncap * sizeof(uint8_t));
    t->cap = ncap;
}

static inline int32_t ctree_new_node(CTree *t) {
    if (t->n >= t->cap) ctree_grow(t, t->n + 1);
    int32_t id = t->n++;
    t->parent[id] = -1;
    t->first_child[id] = -1;
    t->last_child[id] = -1;
    t->next_sib[id] = -1;
    t->prev_sib[id] = -1;
    t->n_children[id] = 0;
    t->dist[id] = 1.0;
    t->support[id] = 1.0;
    t->name_off[id] = 0;
    t->name_len[id] = 0;
    t->gt_num[id] = -1;
    t->leaf_sp[id] = -1;
    t->leaf_seq[id] = -1;
    t->leaf_orig_sp[id] = -1;
    t->deleted[id] = 0;
    return id;
}

static inline void ctree_append_child(CTree *t, int32_t p, int32_t c) {
    t->parent[c] = p;
    t->next_sib[c] = -1;
    int32_t last = t->last_child[p];
    t->prev_sib[c] = last;
    if (last >= 0) {
        t->next_sib[last] = c;
    } else {
        t->first_child[p] = c;
    }
    t->last_child[p] = c;
    t->n_children[p]++;
}

static inline void ctree_remove_child(CTree *t, int32_t p, int32_t c) {
    int32_t prev = t->prev_sib[c];
    int32_t next = t->next_sib[c];
    if (prev >= 0) t->next_sib[prev] = next;
    else t->first_child[p] = next;
    if (next >= 0) t->prev_sib[next] = prev;
    else t->last_child[p] = prev;
    t->prev_sib[c] = -1;
    t->next_sib[c] = -1;
    t->parent[c] = -1;
    t->n_children[p]--;
}

/* Exact mirror of phylo/tree.py TreeNode.delete(prevent_nondicotomic, preserve_branch_length=False) */
static void ctree_delete_node(CTree *t, int32_t u, int prevent_nondicotomic) {
    int32_t p = t->parent[u];
    if (p >= 0) {
        /* Transfer children of u to end of p's child list (matches parent.add_child(ch)) */
        int32_t ch = t->first_child[u];
        while (ch >= 0) {
            int32_t nxt = t->next_sib[ch];
            t->prev_sib[ch] = -1;
            t->next_sib[ch] = -1;
            ctree_append_child(t, p, ch);
            ch = nxt;
        }
        t->first_child[u] = -1;
        t->last_child[u] = -1;
        t->n_children[u] = 0;
        ctree_remove_child(t, p, u);
        t->deleted[u] = 1;
    }
    if (prevent_nondicotomic && p >= 0 && t->n_children[p] < 2) {
        ctree_delete_node(t, p, 0);
    }
}

/* Exact mirror of phylo/tree.py TreeNode.set_outgroup(self, outgroup) */
static void ctree_set_outgroup(CTree *t, int32_t outgroup) {
    int32_t self = t->root;
    if (outgroup == self) return;
    int32_t parent_outgroup = t->parent[outgroup];

    /* Collect path from parent_outgroup up to child of self (empty if parent_outgroup == self) */
    int32_t n = outgroup;
    int path_len = 0;
    while (t->parent[n] != self) {
        n = t->parent[n];
        path_len++;
    }

    int32_t path_small[128];
    double dist_small[128], sup_small[128];
    int32_t *path = (path_len <= 128) ? path_small : (int32_t *)malloc((size_t)path_len * sizeof(int32_t));
    double  *orig_d = (path_len <= 128) ? dist_small : (double *)malloc((size_t)path_len * sizeof(double));
    double  *orig_s = (path_len <= 128) ? sup_small  : (double *)malloc((size_t)path_len * sizeof(double));

    if (path_len > 0) {
        int32_t cur = parent_outgroup;
        for (int i = 0; i < path_len; i++) {
            path[i] = cur;
            orig_d[i] = t->dist[cur];
            orig_s[i] = t->support[cur];
            cur = t->parent[cur];
        }
    }

    /* Detach n from self, and build down_branch_connector from remaining children of self */
    ctree_remove_child(t, self, n);
    int32_t down_branch_connector;
    if (t->n_children[self] != 1) {
        down_branch_connector = ctree_new_node(t);
        t->dist[down_branch_connector] = 0.0;
        t->support[down_branch_connector] = t->support[n];
        int32_t ch = t->first_child[self];
        while (ch >= 0) {
            int32_t nxt = t->next_sib[ch];
            ctree_remove_child(t, self, ch);
            ctree_append_child(t, down_branch_connector, ch);
            ch = nxt;
        }
    } else {
        down_branch_connector = t->first_child[self];
        ctree_remove_child(t, self, down_branch_connector);
    }

    int32_t outgroup2;
    if (path_len > 0) {
        /* Detach outgroup from parent_outgroup, and detach every edge along path BEFORE re-attaching */
        ctree_remove_child(t, parent_outgroup, outgroup);
        for (int i = 0; i < path_len - 1; i++) {
            ctree_remove_child(t, path[i + 1], path[i]);
        }
        /* Re-attach in reversed direction: path[0] -> path[1] -> ... -> path[path_len-1] -> down_branch_connector */
        for (int i = 0; i < path_len - 1; i++) {
            ctree_append_child(t, path[i], path[i + 1]);
            t->dist[path[i + 1]] = orig_d[i];
            t->support[path[i + 1]] = orig_s[i];
        }
        ctree_append_child(t, path[path_len - 1], down_branch_connector);
        t->dist[down_branch_connector] += orig_d[path_len - 1];
        outgroup2 = parent_outgroup;
        t->dist[outgroup2] = 0.0;
    } else {
        outgroup2 = down_branch_connector;
    }

    if (path_len > 128) {
        free(path); free(orig_d); free(orig_s);
    }

    /* Reset self children to [outgroup, outgroup2] */
    t->first_child[self] = -1;
    t->last_child[self] = -1;
    t->n_children[self] = 0;
    ctree_append_child(t, self, outgroup);
    ctree_append_child(t, self, outgroup2);
    double middist = (t->dist[outgroup2] + t->dist[outgroup]) * 0.5;
    t->dist[outgroup] = middist;
    t->dist[outgroup2] = middist;
    t->support[outgroup2] = t->support[outgroup];
}

/* Parse Newick from file into CTree.
 * mode = 0: auto-detect support vs internal names (matches check_and_root_tree: try format 2, else 0, else 3)
 * mode = 1: format 1 (flexible internal node names, used by STRIDE & update_trees)
 * Returns: 0 = OK, 1 = EMPTY, 2 = FALLBACK_TO_PY
 */
static int ctree_parse_file(CTree *t, const char *path, int mode, int *out_has_support) {
    ctree_init(t);
    if (out_has_support) *out_has_support = 0;
    size_t raw_len = 0;
    char *raw = slurp_file(path, &raw_len);
    if (!raw) return errno == ENOENT ? 1 : 2; /* Python reports unreadable trees. */
    if (raw_len == 0) {
        free(raw);
        return 1;
    }
    /* Trim whitespace and strip \r \n \t in-place */
    char *nw = (char *)malloc(raw_len + 1);
    if (!nw) { free(raw); return 2; }
    size_t nlen = 0;
    int has_bracket = 0;
    int n_open = 0, n_close = 0;
    for (size_t i = 0; i < raw_len; i++) {
        char c = raw[i];
        if (c == '\r' || c == '\n' || c == '\t') continue;
        if (c == '[') { has_bracket = 1; break; }
        if (c == '(') n_open++;
        else if (c == ')') n_close++;
        nw[nlen++] = c;
    }
    free(raw);
    while (nlen > 0 && nw[nlen - 1] == ' ') nlen--;
    size_t start0 = 0;
    while (start0 < nlen && nw[start0] == ' ') start0++;
    if (start0 > 0) {
        memmove(nw, nw + start0, nlen - start0);
        nlen -= start0;
    }
    nw[nlen] = '\0';

    if (has_bracket || nlen < 3 || nw[0] != '(' || nw[nlen - 1] != ';' || n_open != n_close) {
        free(nw);
        return 2;
    }

    t->nw_buf = nw;
    t->nw_len = nlen;
    ctree_grow(t, n_open * 2 + 8);

    int cur = -1;
    int all_strict_support = (mode == 0);
    int saw_internal = 0;
    size_t pos = 0;

    while (pos < nlen) {
        char ch = nw[pos];
        if (ch == '(') {
            int32_t nd = ctree_new_node(t);
            if (cur < 0) {
                t->root = nd;
            } else {
                ctree_append_child(t, cur, nd);
            }
            cur = nd;
            pos++;
        } else if (ch == ',' || ch == ' ') {
            pos++;
        } else if (ch == ')') {
            /* Resolution assumes at least two children. Reject before rerooting. */
            if (cur < 0 || t->n_children[cur] < 2) { ctree_free(t); return 2; }
            pos++;
            size_t st = pos;
            while (pos < nlen && nw[pos] != ',' && nw[pos] != ')' && nw[pos] != ';') pos++;
            int tlen = (int)(pos - st);
            int colon = -1;
            for (int i = 0; i < tlen; i++) {
                if (nw[st + i] == ':') { colon = i; break; }
            }
            const char *p1 = nw + st;
            int p1len = colon >= 0 ? colon : tlen;
            const char *p2 = colon >= 0 ? (nw + st + colon + 1) : NULL;
            int p2len = colon >= 0 ? (tlen - colon - 1) : 0;
            while (p1len > 0 && *p1 == ' ') { p1++; p1len--; }
            while (p1len > 0 && p1[p1len - 1] == ' ') p1len--;

            int is_root_close = (pos < nlen && nw[pos] == ';');
            if (is_root_close) {
                if (p1len > 0) {
                    if (mode == 1) {
                        t->name_off[cur] = (int32_t)(p1 - nw);
                        t->name_len[cur] = p1len;
                    } else {
                        double sv;
                        if (parse_float_span(p1, p1len, &sv)) {
                            t->support[cur] = sv;
                        } else if (parse_dual_support(p1, p1len, &sv)) {
                            t->support[cur] = sv;
                            p2len = 0;
                            all_strict_support = 0;
                        } else if (p1[0] == 'n' && p1len > 1 && p1[1] >= '0' && p1[1] <= '9') {
                            /* Resolved node names are ignored in flexible format 0. */
                            p2len = 0;
                            all_strict_support = 0;
                        } else { ctree_free(t); return 2; }
                    }
                }
                if (p2len > 0) {
                    double dv;
                    if (!parse_float_span(p2, p2len, &dv)) { ctree_free(t); return 2; }
                    t->dist[cur] = dv;
                }
                break;
            } else {
                saw_internal = 1;
                if (mode == 1) {
                    if (p1len > 0) {
                        t->name_off[cur] = (int32_t)(p1 - nw);
                        t->name_len[cur] = p1len;
                    }
                } else {
                    if (p1len > 0) {
                        double sv;
                        if (parse_float_span(p1, p1len, &sv)) {
                            t->support[cur] = sv;
                        } else if (parse_dual_support(p1, p1len, &sv)) {
                            t->support[cur] = sv;
                            p2len = 0;
                            all_strict_support = 0;
                        } else if (p1[0] == 'n' && p1len > 1 && p1[1] >= '0' && p1[1] <= '9') {
                            /* Resolved node names are ignored in flexible format 0. */
                            p2len = 0;
                            all_strict_support = 0;
                        } else { ctree_free(t); return 2; }
                    } else {
                        all_strict_support = 0;
                    }
                }
                if (p2len > 0) {
                    double dv;
                    if (!parse_float_span(p2, p2len, &dv)) { ctree_free(t); return 2; }
                    t->dist[cur] = dv;
                } else {
                    all_strict_support = 0;
                }
                cur = t->parent[cur];
                if (cur < 0 && pos < nlen && nw[pos] != ';') {
                    ctree_free(t);
                    return 2;
                }
            }
        } else if (ch == ';') {
            break;
        } else {
            size_t st = pos;
            while (pos < nlen && nw[pos] != ',' && nw[pos] != ')' && nw[pos] != ';') pos++;
            int tlen = (int)(pos - st);
            int colon = -1;
            for (int i = 0; i < tlen; i++) {
                if (nw[st + i] == ':') { colon = i; break; }
            }
            const char *p1 = nw + st;
            int p1len = colon >= 0 ? colon : tlen;
            const char *p2 = colon >= 0 ? (nw + st + colon + 1) : NULL;
            int p2len = colon >= 0 ? (tlen - colon - 1) : 0;
            while (p1len > 0 && *p1 == ' ') { p1++; p1len--; }
            while (p1len > 0 && p1[p1len - 1] == ' ') p1len--;

            if (cur < 0) { ctree_free(t); return 2; }
            int32_t leaf = ctree_new_node(t);
            t->name_off[leaf] = (int32_t)(p1 - nw);
            t->name_len[leaf] = p1len;
            if (p2len > 0) {
                double dv;
                if (!parse_float_span(p2, p2len, &dv)) { ctree_free(t); return 2; }
                t->dist[leaf] = dv;
            } else {
                all_strict_support = 0;
            }
            if (p1len == 0) all_strict_support = 0;
            ctree_append_child(t, cur, leaf);
        }
    }

    if (out_has_support) *out_has_support = (mode == 0 && all_strict_support && saw_internal);
    return 0;
}

/* =========================================================================
 * 3. Kernel 1: `of_stride_batch` — Exact Bitmask STRIDE
 * ========================================================================= */

static inline int stride_smallest_containing(
    const uint64_t *m, int sz_m, int W, int n_sp,
    int n_clades, const uint64_t *clade_masks, const int32_t *clade_sizes,
    const int32_t *size_start, int32_t *out_idx
) {
    int start = (sz_m <= n_sp) ? size_start[sz_m] : n_clades;
    int cnt = 0;
    int size_found = -1;
    for (int k = start; k < n_clades; k++) {
        int sk = clade_sizes[k];
        if (size_found >= 0 && sk > size_found) break;
        if (bs_is_subset(m, clade_masks + (size_t)k * W, W)) {
            size_found = sk;
            out_idx[cnt++] = k;
        }
    }
    return cnt;
}

/* Grandchild clades structure for one direction (up to 2 children, each up to 2 grandchildren) */
typedef struct {
    int n_ch;         /* 1 or 2, or -1 if invalid (non-binary) */
    int n_gc[2];      /* 1 or 2 */
    const uint64_t *gc[2][2]; /* pointers into sp_down/sp_up arrays */
} StrideDirClades;

static int stride_fill_down_clades(
    const CTree *t, int32_t c, const uint64_t *sp_down, int W, StrideDirClades *out
) {
    if (t->n_children[c] == 0) {
        out->n_ch = 1;
        out->n_gc[0] = 1;
        out->gc[0][0] = sp_down + (size_t)c * W;
        return 1;
    }
    if (t->n_children[c] > 2) return 0;
    out->n_ch = 0;
    for (int32_t ch = t->first_child[c]; ch >= 0; ch = t->next_sib[ch]) {
        int idx = out->n_ch++;
        if (t->n_children[ch] == 0) {
            out->n_gc[idx] = 1;
            out->gc[idx][0] = sp_down + (size_t)ch * W;
        } else if (t->n_children[ch] <= 2) {
            int g = 0;
            for (int32_t gc = t->first_child[ch]; gc >= 0; gc = t->next_sib[gc]) {
                out->gc[idx][g++] = sp_down + (size_t)gc * W;
            }
            out->n_gc[idx] = g;
        } else {
            return 0;
        }
    }
    return 1;
}

static int stride_fill_up_clades(
    const CTree *t, int32_t u, const uint64_t *sp_down, const uint64_t *sp_up, int W, StrideDirClades *out
) {
    int32_t c = t->parent[u];
    if (c < 0) return 0;
    if (c == t->root && t->n_children[c] == 3) {
        /* 2 sibling children of root */
        out->n_ch = 0;
        for (int32_t sib = t->first_child[c]; sib >= 0; sib = t->next_sib[sib]) {
            if (sib == u) continue;
            int idx = out->n_ch++;
            if (t->n_children[sib] == 0) {
                out->n_gc[idx] = 1;
                out->gc[idx][0] = sp_down + (size_t)sib * W;
            } else if (t->n_children[sib] <= 2) {
                int g = 0;
                for (int32_t gc = t->first_child[sib]; gc >= 0; gc = t->next_sib[gc]) {
                    out->gc[idx][g++] = sp_down + (size_t)gc * W;
                }
                out->n_gc[idx] = g;
            } else {
                return 0;
            }
        }
        return out->n_ch == 2;
    } else if (t->n_children[c] == 2) {
        int32_t c1 = (t->first_child[c] == u) ? t->last_child[c] : t->first_child[c];
        out->n_ch = 2;
        if (t->n_children[c1] == 0) {
            out->n_gc[0] = 1;
            out->gc[0][0] = sp_down + (size_t)c1 * W;
        } else if (t->n_children[c1] <= 2) {
            int g = 0;
            for (int32_t gc = t->first_child[c1]; gc >= 0; gc = t->next_sib[gc]) {
                out->gc[0][g++] = sp_down + (size_t)gc * W;
            }
            out->n_gc[0] = g;
        } else {
            return 0;
        }
        int32_t c2 = t->parent[c];
        if (c2 < 0) return 0;
        if (c2 == t->root && t->n_children[c2] == 3) {
            int g = 0;
            for (int32_t sib = t->first_child[c2]; sib >= 0; sib = t->next_sib[sib]) {
                if (sib == c) continue;
                out->gc[1][g++] = sp_down + (size_t)sib * W;
            }
            out->n_gc[1] = g;
            return g == 2;
        } else if (c2 != t->root && t->n_children[c2] == 2) {
            int32_t c21 = (t->first_child[c2] == c) ? t->last_child[c2] : t->first_child[c2];
            out->n_gc[1] = 2;
            out->gc[1][0] = sp_down + (size_t)c21 * W;
            out->gc[1][1] = sp_up + (size_t)c2 * W;
            return 1;
        } else {
            return 0;
        }
    }
    return 0;
}

static int stride_local_check(
    const StrideDirClades *d1, const StrideDirClades *d2,
    int nx, int ny,
    const uint64_t *x0, const uint64_t *x1,
    const uint64_t *y0, const uint64_t *y1,
    const uint64_t *X, const uint64_t *Y, int W
) {
    if (nx > 2 || ny > 2) return 0;
    const StrideDirClades *dirs[2] = { d1, d2 };
    for (int dd = 0; dd < 2; dd++) {
        const StrideDirClades *act = dirs[dd];
        int i_used = -1;
        for (int ci = 0; ci < act->n_ch; ci++) {
            if (act->n_gc[ci] == 1) {
                const uint64_t *c = act->gc[ci][0];
                if (i_used != 0 && bs_is_subset(c, X, W)) { i_used = 0; continue; }
                else if (i_used != 1 && bs_is_subset(c, Y, W)) { i_used = 1; continue; }
                else return 0;
            } else if (act->n_gc[ci] == 2) {
                const uint64_t *c0 = act->gc[ci][0];
                const uint64_t *c1 = act->gc[ci][1];
                if (i_used != 0 && nx == 2 &&
                    ((bs_is_subset(c0, x0, W) && bs_is_subset(c1, x1, W)) ||
                     (bs_is_subset(c0, x1, W) && bs_is_subset(c1, x0, W)))) {
                    i_used = 0; continue;
                } else if (i_used != 0 && bs_is_subset(c0, X, W) && bs_is_subset(c1, X, W)) {
                    i_used = 0; continue;
                } else if (i_used != 1 && ny == 2 &&
                    ((bs_is_subset(c0, y0, W) && bs_is_subset(c1, y1, W)) ||
                     (bs_is_subset(c0, y1, W) && bs_is_subset(c1, y0, W)))) {
                    i_used = 1; continue;
                } else if (i_used != 1 && bs_is_subset(c0, Y, W) && bs_is_subset(c1, Y, W)) {
                    i_used = 1; continue;
                } else return 0;
            } else {
                return 0;
            }
        }
    }
    return 1;
}

static void stride_collect_dir_leaves(
    const CTree *t, int32_t node, int dir, int32_t *leaf_cnt,
    int32_t *stack, StrBuf *out_buf
) {
    /* dir: 0 or 1 -> child[dir]; 2 -> child[2] if root else complement of node */
    const int n_max = 2000;
    if (node == t->root) {
        int32_t ch = t->first_child[node];
        for (int k = 0; k < dir; k++) ch = t->next_sib[ch];
        if (leaf_cnt[ch] > n_max) {
            sb_append_cstr(out_buf, "Too many genes\n");
            return;
        }
        int sp = 0;
        stack[sp++] = ch;
        while (sp > 0) {
            int32_t v = stack[--sp];
            if (t->n_children[v] == 0) {
                sb_append(out_buf, t->nw_buf + t->name_off[v], (size_t)t->name_len[v]);
                sb_putc(out_buf, '\n');
            } else {
                for (int32_t c = t->last_child[v]; c >= 0; c = t->prev_sib[c]) stack[sp++] = c;
            }
        }
    } else if (dir <= 1) {
        int32_t ch = (dir == 0) ? t->first_child[node] : t->last_child[node];
        /* Note upstream uses `< n_max` for non-root children, `> n_max` for root/up */
        if (leaf_cnt[ch] >= n_max) {
            sb_append_cstr(out_buf, "Too many genes\n");
            return;
        }
        int sp = 0;
        stack[sp++] = ch;
        while (sp > 0) {
            int32_t v = stack[--sp];
            if (t->n_children[v] == 0) {
                sb_append(out_buf, t->nw_buf + t->name_off[v], (size_t)t->name_len[v]);
                sb_putc(out_buf, '\n');
            } else {
                for (int32_t c = t->last_child[v]; c >= 0; c = t->prev_sib[c]) stack[sp++] = c;
            }
        }
    } else {
        int32_t n_up = leaf_cnt[t->root] - leaf_cnt[node];
        if (n_up > n_max) {
            sb_append_cstr(out_buf, "Too many genes\n");
            return;
        }
        int sp = 0;
        stack[sp++] = t->root;
        while (sp > 0) {
            int32_t v = stack[--sp];
            if (v == node) continue;
            if (t->n_children[v] == 0) {
                sb_append(out_buf, t->nw_buf + t->name_off[v], (size_t)t->name_len[v]);
                sb_putc(out_buf, '\n');
            } else {
                for (int32_t c = t->last_child[v]; c >= 0; c = t->prev_sib[c]) stack[sp++] = c;
            }
        }
    }
}

OF_EXPORT int of_stride_batch(
    int n_trees,
    const char **tree_paths,
    int n_sp,
    int W,
    int sp_id_max,
    const int32_t *sp_id_to_bit,
    int n_clades,
    const uint64_t *clade_masks,
    const int32_t *clade_sizes,
    const int32_t *size_start,
    const int32_t *exp_nx,
    const int32_t *exp_ny,
    const uint64_t *exp_x0,
    const uint64_t *exp_x1,
    const uint64_t *exp_y0,
    const uint64_t *exp_y1,
    const uint64_t *exp_X,
    const uint64_t *exp_Y,
    const int32_t *clade_is_all_sp,
    int n_threads,
    int64_t *out_clade_counts,
    int64_t *out_term_counts,
    int32_t *out_fallback,
    void **out_hits_buf,
    size_t *out_hits_len
) {
    memset(out_clade_counts, 0, (size_t)n_clades * sizeof(int64_t));
    memset(out_term_counts, 0, (size_t)n_sp * sizeof(int64_t));
    memset(out_fallback, 0, (size_t)n_trees * sizeof(int32_t));
    *out_hits_buf = NULL;
    *out_hits_len = 0;

    int nt = n_threads < 1 ? 1 : n_threads;
#ifndef _OPENMP
    nt = 1;
#endif
    int64_t *t_clade = (int64_t *)calloc((size_t)nt * (size_t)n_clades, sizeof(int64_t));
    int64_t *t_term  = (int64_t *)calloc((size_t)nt * (size_t)n_sp, sizeof(int64_t));
    StrBuf *t_hits   = (StrBuf *)calloc((size_t)nt, sizeof(StrBuf));
    for (int i = 0; i < nt; i++) sb_init(&t_hits[i]);

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if(nt > 1)
#endif
    {
#ifdef _OPENMP
        int tid = (nt > 1) ? omp_get_thread_num() : 0;
#else
        int tid = 0;
#endif
        int64_t *my_clade = t_clade + (size_t)tid * (size_t)n_clades;
        int64_t *my_term  = t_term  + (size_t)tid * (size_t)n_sp;
        StrBuf *my_hits   = &t_hits[tid];

        int32_t *edges1 = (int32_t *)malloc((size_t)(n_clades + 1) * sizeof(int32_t));
        int32_t *edges2 = (int32_t *)malloc((size_t)(n_clades + 1) * sizeof(int32_t));
        uint64_t *tree_sp = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
        uint64_t *tmp_mask = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
#endif
        for (int ti = 0; ti < n_trees; ti++) {
            CTree tree;
            int rc = ctree_parse_file(&tree, tree_paths[ti], 1, NULL);
            if (rc == 1) continue;
            if (rc != 0 || tree.root < 0) {
                out_fallback[ti] = 1;
                continue;
            }
            int N = tree.n;
            /* Iterative preorder */
            int32_t *order = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *stk   = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *leaf_cnt = (int32_t *)calloc((size_t)N, sizeof(int32_t));
            int sp_top = 0, ord_len = 0;
            stk[sp_top++] = tree.root;
            while (sp_top > 0) {
                int32_t v = stk[--sp_top];
                order[ord_len++] = v;
                for (int32_t c = tree.last_child[v]; c >= 0; c = tree.prev_sib[c]) {
                    stk[sp_top++] = c;
                }
            }

            bs_zero(tree_sp, W);
            int bad = 0;
            for (int oi = ord_len - 1; oi >= 0; oi--) {
                int32_t v = order[oi];
                if (tree.n_children[v] == 0) {
                    const char *nm = tree.nw_buf + tree.name_off[v];
                    int nmlen = tree.name_len[v];
                    int u = -1;
                    for (int k = 0; k < nmlen; k++) { if (nm[k] == '_') { u = k; break; } }
                    int sp_id = -1;
                    if (u <= 0 || !parse_canon_int(nm, u, &sp_id) || sp_id < 0 || sp_id > sp_id_max || sp_id_to_bit[sp_id] < 0) {
                        bad = 1;
                        break;
                    }
                    int b = sp_id_to_bit[sp_id];
                    tree.leaf_sp[v] = b;
                    bs_set(tree_sp, b);
                    leaf_cnt[v] = 1;
                } else {
                    /* Let STRIDE decide whether a non-binary neighbourhood is
                     * fatal before accumulating any counts for this tree. */
                    if (tree.n_children[v] != (v == tree.root ? 3 : 2)) {
                        bad = 1;
                        break;
                    }
                    int lc = 0;
                    for (int32_t c = tree.first_child[v]; c >= 0; c = tree.next_sib[c]) lc += leaf_cnt[c];
                    leaf_cnt[v] = lc;
                }
            }
            if (bad) {
                out_fallback[ti] = 1;
                free(order); free(stk); free(leaf_cnt); ctree_free(&tree);
                continue;
            }
            if (bs_popcount(tree_sp, W) < 3) {
                free(order); free(stk); free(leaf_cnt); ctree_free(&tree);
                continue;
            }

            uint64_t *sp_down = (uint64_t *)calloc((size_t)N * (size_t)W, sizeof(uint64_t));
            uint64_t *sp_up   = (uint64_t *)calloc((size_t)N * (size_t)W, sizeof(uint64_t));

            for (int oi = ord_len - 1; oi >= 0; oi--) {
                int32_t v = order[oi];
                uint64_t *dv = sp_down + (size_t)v * W;
                if (tree.n_children[v] == 0) {
                    bs_set(dv, tree.leaf_sp[v]);
                } else if (v != tree.root) {
                    for (int32_t c = tree.first_child[v]; c >= 0; c = tree.next_sib[c]) {
                        bs_or_eq(dv, sp_down + (size_t)c * W, W);
                    }
                }
            }
            for (int oi = 0; oi < ord_len; oi++) {
                int32_t v = order[oi];
                int nch = tree.n_children[v];
                if (nch == 0) continue;
                const uint64_t *pu = (v == tree.root) ? NULL : (sp_up + (size_t)v * W);
                if (nch == 2) {
                    int32_t c0 = tree.first_child[v];
                    int32_t c1 = tree.last_child[v];
                    uint64_t *u0 = sp_up + (size_t)c0 * W;
                    uint64_t *u1 = sp_up + (size_t)c1 * W;
                    if (pu) {
                        bs_or3(u0, pu, sp_down + (size_t)c1 * W, W);
                        bs_or3(u1, pu, sp_down + (size_t)c0 * W, W);
                    } else {
                        bs_copy(u0, sp_down + (size_t)c1 * W, W);
                        bs_copy(u1, sp_down + (size_t)c0 * W, W);
                    }
                } else {
                    for (int32_t c = tree.first_child[v]; c >= 0; c = tree.next_sib[c]) {
                        uint64_t *uc = sp_up + (size_t)c * W;
                        if (pu) bs_copy(uc, pu, W);
                        else bs_zero(uc, W);
                        for (int32_t o = tree.first_child[v]; o >= 0; o = tree.next_sib[o]) {
                            if (o != c) bs_or_eq(uc, sp_down + (size_t)o * W, W);
                        }
                    }
                }
            }

            /* Scan internal nodes */
            static const int pair_i[3] = {0, 0, 1};
            static const int pair_j[3] = {1, 2, 2};
            for (int oi = 0; oi < ord_len; oi++) {
                int32_t v = order[oi];
                int nch = tree.n_children[v];
                if (nch == 0) continue;
                const uint64_t *dirs[3];
                if (v == tree.root) {
                    if (nch != 3) continue;
                    int32_t c0 = tree.first_child[v];
                    int32_t c1 = tree.next_sib[c0];
                    int32_t c2 = tree.last_child[v];
                    dirs[0] = sp_down + (size_t)c0 * W;
                    dirs[1] = sp_down + (size_t)c1 * W;
                    dirs[2] = sp_down + (size_t)c2 * W;
                } else {
                    if (nch != 2) continue;
                    dirs[0] = sp_down + (size_t)tree.first_child[v] * W;
                    dirs[1] = sp_down + (size_t)tree.last_child[v] * W;
                    dirs[2] = sp_up + (size_t)v * W;
                }

                int clades_computed = 0;
                int clades_valid = 0;
                StrideDirClades dcl[3];

                for (int pi = 0; pi < 3; pi++) {
                    int ii = pair_i[pi], jj = pair_j[pi];
                    const uint64_t *s1 = dirs[ii];
                    const uint64_t *s2 = dirs[jj];
                    int sz1 = bs_popcount(s1, W);
                    int sz2 = bs_popcount(s2, W);
                    if (sz1 == 1 && sz2 == 1 && bs_eq(s1, s2, W)) {
                        my_term[bs_ctz(s1, W)]++;
                    }
                    if (sz1 < 2 || sz2 < 2) continue;

                    int ne1 = stride_smallest_containing(s1, sz1, W, n_sp, n_clades, clade_masks, clade_sizes, size_start, edges1);
                    if (ne1 == 0) continue;
                    int ne2 = stride_smallest_containing(s2, sz2, W, n_sp, n_clades, clade_masks, clade_sizes, size_start, edges2);
                    if (ne2 == 0) continue;

                    for (int a = 0; a < ne1; a++) {
                        int k1 = edges1[a];
                        int match = 0;
                        for (int b = 0; b < ne2; b++) {
                            if (edges2[b] == k1) { match = 1; break; }
                        }
                        if (!match) continue;
                        if (clade_sizes[k1] == 1) break;
                        if (clade_is_all_sp[k1]) break;

                        /* Quick 2-level intersection filter */
                        int nx = exp_nx[k1], ny = exp_ny[k1];
                        const uint64_t *x0 = exp_x0 + (size_t)k1 * W;
                        const uint64_t *x1 = exp_x1 + (size_t)k1 * W;
                        const uint64_t *y0 = exp_y0 + (size_t)k1 * W;
                        const uint64_t *y1 = exp_y1 + (size_t)k1 * W;
                        if (!bs_intersects(x0, s1, W) || !bs_intersects(x0, s2, W)) continue;
                        if (nx >= 2 && (!bs_intersects(x1, s1, W) || !bs_intersects(x1, s2, W))) continue;
                        if (!bs_intersects(y0, s1, W) || !bs_intersects(y0, s2, W)) continue;
                        if (ny >= 2 && (!bs_intersects(y1, s1, W) || !bs_intersects(y1, s2, W))) continue;

                        if (!clades_computed) {
                            clades_computed = 1;
                            if (v == tree.root) {
                                int32_t c0 = tree.first_child[v];
                                int32_t c1 = tree.next_sib[c0];
                                int32_t c2 = tree.last_child[v];
                                clades_valid =
                                    stride_fill_down_clades(&tree, c0, sp_down, W, &dcl[0]) &&
                                    stride_fill_down_clades(&tree, c1, sp_down, W, &dcl[1]) &&
                                    stride_fill_down_clades(&tree, c2, sp_down, W, &dcl[2]);
                            } else {
                                clades_valid =
                                    stride_fill_down_clades(&tree, tree.first_child[v], sp_down, W, &dcl[0]) &&
                                    stride_fill_down_clades(&tree, tree.last_child[v], sp_down, W, &dcl[1]) &&
                                    stride_fill_up_clades(&tree, v, sp_down, sp_up, W, &dcl[2]);
                            }
                        }
                        if (!clades_valid) break;

                        if (!stride_local_check(
                                &dcl[ii], &dcl[jj], nx, ny, x0, x1, y0, y1,
                                exp_X + (size_t)k1 * W, exp_Y + (size_t)k1 * W, W)) {
                            continue;
                        }
                        my_clade[k1]++;
                        stride_collect_dir_leaves(&tree, v, ii, leaf_cnt, stk, my_hits);
                        stride_collect_dir_leaves(&tree, v, jj, leaf_cnt, stk, my_hits);
                        sb_putc(my_hits, '\0');
                    }
                }
            }

            free(sp_down); free(sp_up); free(order); free(stk); free(leaf_cnt);
            ctree_free(&tree);
        }

        free(edges1); free(edges2); free(tree_sp); free(tmp_mask);
    }

    size_t total_hits = 0;
    for (int t_i = 0; t_i < nt; t_i++) {
        for (int k = 0; k < n_clades; k++) out_clade_counts[k] += t_clade[(size_t)t_i * n_clades + k];
        for (int s = 0; s < n_sp; s++) out_term_counts[s] += t_term[(size_t)t_i * n_sp + s];
        total_hits += t_hits[t_i].len;
    }
    if (total_hits > 0) {
        char *all_h = (char *)malloc(total_hits);
        size_t pos = 0;
        for (int t_i = 0; t_i < nt; t_i++) {
            if (t_hits[t_i].len > 0) {
                memcpy(all_h + pos, t_hits[t_i].data, t_hits[t_i].len);
                pos += t_hits[t_i].len;
            }
            sb_free(&t_hits[t_i]);
        }
        *out_hits_buf = all_h;
        *out_hits_len = total_hits;
    } else {
        for (int t_i = 0; t_i < nt; t_i++) sb_free(&t_hits[t_i]);
    }
    free(t_clade); free(t_term); free(t_hits);
    return 0;
}

/* =========================================================================
 * 4. Kernel 2: `of_prune_trees_batch` — Exact `ete4.Tree.prune(..., preserve_branch_length=True)`
 * ========================================================================= */

static inline uint64_t fnv1a(const char *s, int len) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < len; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int prune_is_kept(
    const CTree *t, int32_t v, const int32_t *keep_cnt, int32_t sub_root, int total_kept
) {
    if (v == sub_root) return 1;
    if (t->n_children[v] == 0) return keep_cnt[v] > 0;
    if (keep_cnt[v] <= 1 || keep_cnt[v] == total_kept) return 0;
    int kept_ch = 0;
    for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) {
        if (keep_cnt[c] > 0 && ++kept_ch >= 2) return 1;
    }
    return 0;
}

static void write_pruned_node(
    const CTree *t, int32_t v, const int32_t *keep_cnt, int32_t sub_root, int total_kept,
    double distance, StrBuf *sb
);

static void emit_pruned_eff_children(
    const CTree *t, int32_t v, const int32_t *keep_cnt, int32_t sub_root, int total_kept,
    int32_t retained_parent, int *first, StrBuf *sb
) {
    /* Exact ete4.Tree.prune postorder child ordering:
     *   [ch for ch in v.children if ch in to_keep]
     * + [x for ch in v.children if ch not in to_keep for x in ch.children]
     */
    for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) {
        if (keep_cnt[c] > 0 && prune_is_kept(t, c, keep_cnt, sub_root, total_kept)) {
            if (!*first) sb_putc(sb, ',');
            *first = 0;
            /* ete4 deletes unary nodes in postorder. Start at the child so
             * uncollapsed -0 survives and additions round in the same order. */
            double distance = t->dist[c];
            for (int32_t p = v; p != retained_parent && keep_cnt[p] < total_kept; p = t->parent[p])
                distance += t->dist[p];
            write_pruned_node(t, c, keep_cnt, sub_root, total_kept, distance, sb);
        }
    }
    for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) {
        if (keep_cnt[c] > 0 && !prune_is_kept(t, c, keep_cnt, sub_root, total_kept)) {
            emit_pruned_eff_children(t, c, keep_cnt, sub_root, total_kept, retained_parent, first, sb);
        }
    }
}

static void write_pruned_node(
    const CTree *t, int32_t v, const int32_t *keep_cnt, int32_t sub_root, int total_kept,
    double distance, StrBuf *sb
) {
    if (t->n_children[v] == 0) {
        sb_append(sb, t->nw_buf + t->name_off[v], (size_t)t->name_len[v]);
        sb_putc(sb, ':');
        sb_append_g(sb, distance);
        return;
    }
    sb_putc(sb, '(');
    int first = 1;
    emit_pruned_eff_children(t, v, keep_cnt, sub_root, total_kept, v, &first, sb);
    sb_putc(sb, ')');
    if (v != sub_root) {
        sb_putc(sb, ':');
        sb_append_g(sb, distance);
    }
}

OF_EXPORT int of_prune_trees_batch(
    int n_unique_ogs,
    const char **in_paths,
    const int32_t *req_off,
    const char **out_paths,
    const char **parent_names,
    const char **kept_leaves_blob,
    const int32_t *kept_leaves_len,
    int n_threads,
    int32_t *out_status
) {
    int nt = n_threads < 1 ? 1 : n_threads;
#ifndef _OPENMP
    nt = 1;
#endif
    int n_reqs = req_off[n_unique_ogs];
    memset(out_status, 0, (size_t)n_reqs * sizeof(int32_t));

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if(nt > 1)
#endif
    {
        StrBuf out_sb;
        sb_init(&out_sb);

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
#endif
        for (int u = 0; u < n_unique_ogs; u++) {
            int r0 = req_off[u], r1 = req_off[u + 1];
            if (r0 >= r1) continue;

            CTree tree;
            int rc = ctree_parse_file(&tree, in_paths[u], 1, NULL);
            if (rc != 0 || tree.root < 0) {
                for (int r = r0; r < r1; r++) out_status[r] = 2;
                continue;
            }
            int N = tree.n;
            /* Preorder traversal */
            int32_t *order = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *stk   = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *keep_cnt = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int sp_top = 0, ord_len = 0;
            stk[sp_top++] = tree.root;
            while (sp_top > 0) {
                int32_t v = stk[--sp_top];
                order[ord_len++] = v;
                for (int32_t c = tree.last_child[v]; c >= 0; c = tree.prev_sib[c]) stk[sp_top++] = c;
            }

            /* Hash table of node name -> first node in levelorder (matching nodes_by_name.setdefault) */
            int32_t *lvl = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int qh = 0, qt = 0;
            lvl[qt++] = tree.root;
            while (qh < qt) {
                int32_t v = lvl[qh++];
                for (int32_t c = tree.first_child[v]; c >= 0; c = tree.next_sib[c]) lvl[qt++] = c;
            }

            int hcap = 16;
            while (hcap < N * 2) hcap <<= 1;
            int32_t *ht_node = (int32_t *)malloc((size_t)hcap * sizeof(int32_t));
            for (int i = 0; i < hcap; i++) ht_node[i] = -1;
            int hmask = hcap - 1;
            for (int i = 0; i < qt; i++) {
                int32_t v = lvl[i];
                int nlen = tree.name_len[v];
                if (nlen <= 0) continue;
                const char *nm = tree.nw_buf + tree.name_off[v];
                uint64_t h = fnv1a(nm, nlen);
                int slot = (int)(h & (uint64_t)hmask);
                while (ht_node[slot] >= 0) {
                    int32_t ex = ht_node[slot];
                    if (tree.name_len[ex] == nlen && memcmp(tree.nw_buf + tree.name_off[ex], nm, (size_t)nlen) == 0) {
                        goto already_in;
                    }
                    slot = (slot + 1) & hmask;
                }
                ht_node[slot] = v;
            already_in:;
            }

            for (int r = r0; r < r1; r++) {
                const char *pname = parent_names[r];
                int plen = (int)strlen(pname);
                int32_t sub_root = -1;
                if (plen == 2 && pname[0] == 'n' && pname[1] == '0') {
                    sub_root = tree.root;
                } else {
                    uint64_t h = fnv1a(pname, plen);
                    int slot = (int)(h & (uint64_t)hmask);
                    while (ht_node[slot] >= 0) {
                        int32_t ex = ht_node[slot];
                        if (tree.name_len[ex] == plen && memcmp(tree.nw_buf + tree.name_off[ex], pname, (size_t)plen) == 0) {
                            sub_root = ex;
                            break;
                        }
                        slot = (slot + 1) & hmask;
                    }
                }
                if (sub_root < 0) {
                    out_status[r] = 1;
                    continue;
                }

                /* Build hash set of kept leaf names from kept_leaves_blob[r] */
                const char *blob = kept_leaves_blob[r];
                int blen = kept_leaves_len[r];
                int n_exp = 0;
                for (int i = 0; i < blen; i++) if (blob[i] == '\n') n_exp++;
                if (n_exp < 2) {
                    out_status[r] = 1;
                    continue;
                }
                int kcap = 16;
                while (kcap < n_exp * 2) kcap <<= 1;
                const char **kptr = (const char **)calloc((size_t)kcap, sizeof(const char *));
                int32_t *klen = (int32_t *)malloc((size_t)kcap * sizeof(int32_t));
                int kmask = kcap - 1;
                int p = 0;
                while (p < blen) {
                    int s = p;
                    while (p < blen && blob[p] != '\n') p++;
                    int ll = p - s;
                    if (ll > 0) {
                        uint64_t h = fnv1a(blob + s, ll);
                        int sl = (int)(h & (uint64_t)kmask);
                        while (kptr[sl] != NULL) {
                            if (klen[sl] == ll && memcmp(kptr[sl], blob + s, (size_t)ll) == 0) break;
                            sl = (sl + 1) & kmask;
                        }
                        kptr[sl] = blob + s;
                        klen[sl] = ll;
                    }
                    p++;
                }

                /* Preorder of subtree sub_root */
                sp_top = 0;
                int sub_len = 0;
                stk[sp_top++] = sub_root;
                while (sp_top > 0) {
                    int32_t v = stk[--sp_top];
                    order[sub_len++] = v;
                    for (int32_t c = tree.last_child[v]; c >= 0; c = tree.prev_sib[c]) stk[sp_top++] = c;
                }
                for (int i = sub_len - 1; i >= 0; i--) {
                    int32_t v = order[i];
                    if (tree.n_children[v] == 0) {
                        int nlen = tree.name_len[v];
                        const char *nm = tree.nw_buf + tree.name_off[v];
                        int found = 0;
                        if (nlen > 0) {
                            uint64_t h = fnv1a(nm, nlen);
                            int sl = (int)(h & (uint64_t)kmask);
                            while (kptr[sl] != NULL) {
                                if (klen[sl] == nlen && memcmp(kptr[sl], nm, (size_t)nlen) == 0) {
                                    found = 1; break;
                                }
                                sl = (sl + 1) & kmask;
                            }
                        }
                        keep_cnt[v] = found;
                    } else {
                        int kc = 0;
                        for (int32_t c = tree.first_child[v]; c >= 0; c = tree.next_sib[c]) kc += keep_cnt[c];
                        keep_cnt[v] = kc;
                    }
                }
                free(kptr); free(klen);

                if (keep_cnt[sub_root] < 2) {
                    out_status[r] = 1;
                    continue;
                }

                sb_clear(&out_sb);
                write_pruned_node(&tree, sub_root, keep_cnt, sub_root, keep_cnt[sub_root], 0.0, &out_sb);
                sb_putc(&out_sb, ';');
                out_status[r] = write_output(out_paths[r], &out_sb);
            }

            free(ht_node); free(lvl); free(order); free(stk); free(keep_cnt);
            ctree_free(&tree);
        }
        sb_free(&out_sb);
    }
    return 0;
}

/* =========================================================================
 * 5. Kernel 3: `of_analyse_trees_batch` — Full Pass 1 & Pass 2 Engine
 * ========================================================================= */

typedef struct {
    int n_sp;
    int W;
    int n_sp_nodes;
    int n_sp_int;
    int W_int;
    int sp_id_max;
    const int32_t *sp_id_to_dfs;
    const int32_t *sp_dfs_to_id;
    const int32_t *sp_dfs_to_olog_idx;
    const int32_t *sp_dfs_to_hog_col;
    int sp_root_node;
    const int32_t *lca_table;
    const int32_t *sp_node_size;
    const int32_t *sp_node_is_leaf;
    const int32_t *sp_node_int_idx;
    const int32_t *sp_child_off;
    const int32_t *sp_child_nodes;
    const uint64_t *sp_node_masks;
    const int32_t *sp_neighbours;
    const char **sp_node_names;
    const int32_t *sp_tin;
    const int32_t *sp_tout;
    const uint64_t *sp_above_mask;
    const uint64_t *sp_subtree_int_mask;
    const int32_t *sp_int_child_off;
    const int32_t *sp_int_children;
    const uint64_t *sp_writable_mask;
    int n0_int_idx;
    int write_n0_ids;
    const uint8_t *sp_write_named;
    const int32_t *sp_below_col_off;
    const int32_t *sp_below_cols;
    const char **sp_int_names;
    const char **olog_sp_label_tab;
    const int32_t *olog_sp_label_len;
    const char *const *seq_bufs;
    const int64_t *const *seq_offs;
    const int32_t *seq_counts;
    const char **tree_prefixes;
    const int32_t *tree_prefix_lens;
    const char **other_prefixes;
    const int32_t *other_prefix_lens;
} OfCtx;

static inline int ctx_get_seq_name(const OfCtx *ctx, int dfs, int seq, const char **out_ptr, int32_t *out_len) {
    if (dfs < 0 || dfs >= ctx->n_sp || seq < 0 || seq >= ctx->seq_counts[dfs]) return 0;
    const int64_t *off = ctx->seq_offs[dfs];
    int64_t s = off[seq], e = off[seq + 1];
    *out_ptr = ctx->seq_bufs[dfs] + s;
    *out_len = (int32_t)(e - s);
    return 1;
}

/* Exact left-to-right postorder matching ETE2 tree.traverse("postorder") */
static int build_lr_postorder(const CTree *t, int32_t *post, int32_t *stk) {
    int sp = 0, n = 0;
    stk[sp++] = t->root;
    while (sp > 0) {
        int32_t v = stk[--sp];
        post[n++] = v;
        for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) {
            stk[sp++] = c;
        }
    }
    for (int i = 0, j = n - 1; i < j; i++, j--) {
        int32_t tmp = post[i]; post[i] = post[j]; post[j] = tmp;
    }
    return n;
}

/* Exact bitmask get_roots + get_root */
static int32_t c_get_root(CTree *t, const OfCtx *ctx, int *out_fallback) {
    int N = t->n, W = ctx->W;
    int32_t *post = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *stk  = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int n_post = build_lr_postorder(t, post, stk);

    uint64_t *sp_down = (uint64_t *)calloc((size_t)N * (size_t)W, sizeof(uint64_t));
    uint64_t *sp_up   = (uint64_t *)calloc((size_t)N * (size_t)W, sizeof(uint64_t));
    int32_t first_leaf = -1;

    for (int i = 0; i < n_post; i++) {
        int32_t v = post[i];
        uint64_t *dv = sp_down + (size_t)v * W;
        if (t->n_children[v] == 0) {
            if (first_leaf < 0) first_leaf = v;
            int sp_id = -1, seq_id = -1;
            const char *nm = t->nw_buf + t->name_off[v];
            int nmlen = t->name_len[v];
            if (!parse_sp_seq(nm, nmlen, &sp_id, &seq_id) ||
                sp_id < 0 || sp_id > ctx->sp_id_max || ctx->sp_id_to_dfs[sp_id] < 0) {
                *out_fallback = 1;
                free(post); free(stk); free(sp_down); free(sp_up);
                return -1;
            }
            int dfs = ctx->sp_id_to_dfs[sp_id];
            if (seq_id < 0 || seq_id >= ctx->seq_counts[dfs]) {
                *out_fallback = 1;
                free(post); free(stk); free(sp_down); free(sp_up);
                return -1;
            }
            t->leaf_sp[v] = dfs;
            t->leaf_seq[v] = seq_id;
            t->leaf_orig_sp[v] = sp_id;
            bs_set(dv, dfs);
        } else {
            for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) {
                bs_or_eq(dv, sp_down + (size_t)c * W, W);
            }
        }
    }

    const uint64_t *all_sp = sp_down + (size_t)t->root * W;
    if (bs_popcount(all_sp, W) == 1) {
        free(post); free(stk); free(sp_down); free(sp_up);
        return first_leaf;
    }

    /* Walk down species_tree_rooted */
    int st_node = ctx->sp_root_node;
    while (1) {
        int c0 = ctx->sp_child_off[st_node];
        int c1 = ctx->sp_child_off[st_node + 1];
        int have_node = -1, have_cnt = 0;
        for (int ci = c0; ci < c1; ci++) {
            int cn = ctx->sp_child_nodes[ci];
            if (bs_intersects(ctx->sp_node_masks + (size_t)cn * W, all_sp, W)) {
                have_node = cn;
                have_cnt++;
            }
        }
        if (have_cnt >= 2 || have_node < 0) break;
        st_node = have_node;
    }

    /* Preorder sp_up */
    for (int i = n_post - 1; i >= 0; i--) {
        int32_t v = post[i];
        int nch = t->n_children[v];
        if (nch == 0) continue;
        const uint64_t *pu = sp_up + (size_t)v * W;
        if (nch == 2) {
            int32_t c0 = t->first_child[v], c1 = t->last_child[v];
            bs_or3(sp_up + (size_t)c0 * W, pu, sp_down + (size_t)c1 * W, W);
            bs_or3(sp_up + (size_t)c1 * W, pu, sp_down + (size_t)c0 * W, W);
        } else {
            for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) {
                uint64_t *uc = sp_up + (size_t)c * W;
                bs_copy(uc, pu, W);
                for (int32_t o = t->first_child[v]; o >= 0; o = t->next_sib[o]) {
                    if (o != c) bs_or_eq(uc, sp_down + (size_t)o * W, W);
                }
            }
        }
    }

    int ch_s = ctx->sp_child_off[st_node];
    int ch_e = ctx->sp_child_off[st_node + 1];
    uint64_t *total_st = (uint64_t *)calloc((size_t)W, sizeof(uint64_t));
    uint64_t *m_t2 = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    for (int ci = ch_s; ci < ch_e; ci++) {
        bs_or_eq(total_st, ctx->sp_node_masks + (size_t)ctx->sp_child_nodes[ci] * W, W);
    }

    int32_t best_root = -1;
    double best_score = -1.0;
    int have_cand = 0;

    for (int ci = ch_s; ci < ch_e; ci++) {
        int cn = ctx->sp_child_nodes[ci];
        const uint64_t *m_t1 = ctx->sp_node_masks + (size_t)cn * W;
        for (int w = 0; w < W; w++) m_t2[w] = total_st[w] ^ m_t1[w];
        double nt1 = (double)ctx->sp_node_size[cn];
        double nt2 = (double)bs_popcount(m_t2, W);
        double n_recip = 1.0 / (nt1 * nt1 * nt2 * nt2);

        for (int pi = 0; pi < n_post; pi++) {
            int32_t m = post[pi];
            const uint64_t *md = sp_down + (size_t)m * W;
            const uint64_t *mu = sp_up + (size_t)m * W;
            int d_code = (bs_intersects(md, m_t1, W) ? 1 : 0) | (bs_intersects(md, m_t2, W) ? 2 : 0);
            int u_code = (bs_intersects(mu, m_t1, W) ? 1 : 0) | (bs_intersects(mu, m_t2, W) ? 2 : 0);

            if (t->n_children[m] == 0) {
                if ((u_code == 1 || u_code == 2) && u_code != d_code) {
                    free(total_st); free(m_t2); free(post); free(stk); free(sp_down); free(sp_up);
                    return m;
                }
            } else {
                if ((u_code == 1 || u_code == 2) && (d_code == 1 || d_code == 2) && u_code != d_code) {
                    free(total_st); free(m_t2); free(post); free(stk); free(sp_down); free(sp_up);
                    return m;
                }
                int deg = t->n_children[m] + (m == t->root ? 0 : 1);
                if (deg == 3) {
                    int32_t nodes[3];
                    int clades[3];
                    int idx = 0;
                    if (m != t->root) {
                        nodes[0] = m;
                        clades[0] = u_code;
                        idx = 1;
                    }
                    for (int32_t c = t->first_child[m]; c >= 0; c = t->next_sib[c]) {
                        const uint64_t *cd = sp_down + (size_t)c * W;
                        nodes[idx] = c;
                        clades[idx] = (bs_intersects(cd, m_t1, W) ? 1 : 0) | (bs_intersects(cd, m_t2, W) ? 2 : 0);
                        idx++;
                    }
                    int c0 = clades[0], c1 = clades[1], c2 = clades[2];
                    int has_t = (c0 == 1 || c1 == 1 || c2 == 1);
                    int has_f = (c0 == 2 || c1 == 2 || c2 == 2);
                    if ((c0 == 1 || c0 == 2) && (c1 == 1 || c1 == 2) && (c2 == 1 || c2 == 2) && has_t && has_f) {
                        int t_cnt = (c0 == 1) + (c1 == 1) + (c2 == 1);
                        int target = (t_cnt == 1) ? 1 : 2;
                        int32_t ans = (c0 == target) ? nodes[0] : ((c1 == target) ? nodes[1] : nodes[2]);
                        free(total_st); free(m_t2); free(post); free(stk); free(sp_down); free(sp_up);
                        return ans;
                    } else if (has_t && has_f) {
                        int idx_ab = (c0 == 3) ? 0 : ((c1 == 3) ? 1 : 2);
                        int32_t cand = nodes[idx_ab];
                        const uint64_t *sd = sp_down + (size_t)cand * W;
                        const uint64_t *su = sp_up + (size_t)cand * W;
                        double u1 = (double)bs_and_popcount(su, m_t1, W);
                        double u2 = (double)bs_and_popcount(su, m_t2, W);
                        double d1 = (double)bs_and_popcount(sd, m_t1, W);
                        double d2 = (double)bs_and_popcount(sd, m_t2, W);
                        double f_dup = u1 * u2 * d1 * d2 * n_recip;
                        double f_a = u1 * (nt2 - u2) * (nt1 - d1) * d2 * n_recip;
                        double f_b = (nt1 - u1) * u2 * d1 * (nt2 - d2) * n_recip;
                        double sc = f_dup;
                        if (f_a > sc) sc = f_a;
                        if (f_b > sc) sc = f_b;
                        if (!have_cand || sc > best_score) {
                            have_cand = 1; best_score = sc; best_root = cand;
                        }
                    } else if (((c0 == 3) + (c1 == 3) + (c2 == 3)) >= 2) {
                        int32_t cand = nodes[0];
                        const uint64_t *sd = sp_down + (size_t)cand * W;
                        const uint64_t *su = sp_up + (size_t)cand * W;
                        double u1 = (double)bs_and_popcount(su, m_t1, W);
                        double u2 = (double)bs_and_popcount(su, m_t2, W);
                        double d1 = (double)bs_and_popcount(sd, m_t1, W);
                        double d2 = (double)bs_and_popcount(sd, m_t2, W);
                        double f_dup = u1 * u2 * d1 * d2 * n_recip;
                        double f_a = u1 * (nt2 - u2) * (nt1 - d1) * d2 * n_recip;
                        double f_b = (nt1 - u1) * u2 * d1 * (nt2 - d2) * n_recip;
                        double sc = f_dup;
                        if (f_a > sc) sc = f_a;
                        if (f_b > sc) sc = f_b;
                        if (!have_cand || sc > best_score) {
                            have_cand = 1; best_score = sc; best_root = cand;
                        }
                    }
                } else {
                    int has_t = (m != t->root && u_code == 1);
                    int has_f = (m != t->root && u_code == 2);
                    for (int32_t c = t->first_child[m]; c >= 0; c = t->next_sib[c]) {
                        const uint64_t *cd = sp_down + (size_t)c * W;
                        int cc = (bs_intersects(cd, m_t1, W) ? 1 : 0) | (bs_intersects(cd, m_t2, W) ? 2 : 0);
                        if (cc == 1) has_t = 1;
                        else if (cc == 2) has_f = 1;
                    }
                    if (has_t && has_f) {
                        if (!have_cand || 0.0 > best_score) {
                            have_cand = 1; best_score = 0.0; best_root = m;
                        }
                    }
                }
            }
        }
    }

    free(total_st); free(m_t2); free(post); free(stk); free(sp_down); free(sp_up);
    return have_cand ? best_root : -1;
}

/* ---- Exact Bitmask `resolve_tree` in C ---- */

typedef struct {
    int32_t *items;
    int32_t len;
} IntList;

typedef struct {
    int has_recon;
    IntList r_sis0;
    IntList r_sis1;
    int has_recon2;
    IntList r2_dest;
    IntList r2_target;
    IntList *r2_move;
    int32_t r2_n_move;
} ReconInfo;

typedef struct {
    CTree *t;
    int W;
    uint64_t *masks;      /* cap * W */
    ReconInfo *recons;    /* cap */
    int32_t cap;
    /* Scratch for monophyly/LCA checks */
    int32_t *stamp;
    int32_t cur_stamp;
} ResolveCtx;

static void rctx_ensure(ResolveCtx *rc, int32_t min_cap) {
    if (min_cap <= rc->cap) return;
    int32_t old_cap = rc->cap;
    int32_t ncap = old_cap ? old_cap : 64;
    while (ncap < min_cap) ncap <<= 1;
    rc->masks  = (uint64_t *)realloc(rc->masks,  (size_t)ncap * (size_t)rc->W * sizeof(uint64_t));
    rc->recons = (ReconInfo *)realloc(rc->recons, (size_t)ncap * sizeof(ReconInfo));
    rc->stamp  = (int32_t *)realloc(rc->stamp,  (size_t)ncap * sizeof(int32_t));
    memset(rc->masks + (size_t)old_cap * rc->W, 0, (size_t)(ncap - old_cap) * (size_t)rc->W * sizeof(uint64_t));
    memset(rc->recons + old_cap, 0, (size_t)(ncap - old_cap) * sizeof(ReconInfo));
    memset(rc->stamp + old_cap, 0, (size_t)(ncap - old_cap) * sizeof(int32_t));
    rc->cap = ncap;
}

static void rctx_clear_recon(ReconInfo *ri) {
    free(ri->r_sis0.items); ri->r_sis0.items = NULL; ri->r_sis0.len = 0;
    free(ri->r_sis1.items); ri->r_sis1.items = NULL; ri->r_sis1.len = 0;
    ri->has_recon = 0;
}
static void rctx_clear_recon2(ReconInfo *ri) {
    free(ri->r2_dest.items); ri->r2_dest.items = NULL; ri->r2_dest.len = 0;
    free(ri->r2_target.items); ri->r2_target.items = NULL; ri->r2_target.len = 0;
    for (int i = 0; i < ri->r2_n_move; i++) free(ri->r2_move[i].items);
    free(ri->r2_move); ri->r2_move = NULL; ri->r2_n_move = 0;
    ri->has_recon2 = 0;
}

static IntList collect_subtree_leaf_ids(const CTree *t, int32_t root) {
    int cap = 16, n = 0;
    int32_t *out = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int scap = 64, sp = 0;
    int32_t *stk = (int32_t *)malloc((size_t)scap * sizeof(int32_t));
    stk[sp++] = root;
    while (sp > 0) {
        int32_t v = stk[--sp];
        if (t->n_children[v] == 0) {
            if (n >= cap) { cap <<= 1; out = (int32_t *)realloc(out, (size_t)cap * sizeof(int32_t)); }
            out[n++] = v;
        } else {
            for (int32_t c = t->last_child[v]; c >= 0; c = t->prev_sib[c]) {
                if (sp >= scap) { scap <<= 1; stk = (int32_t *)realloc(stk, (size_t)scap * sizeof(int32_t)); }
                stk[sp++] = c;
            }
        }
    }
    free(stk);
    IntList il = { out, n };
    return il;
}

/* Check if leaf list `targets` is monophyletic under `sub`, and if so return its LCA node (>=0), else -1 */
static int32_t check_mono_and_lca(ResolveCtx *rc, int32_t sub, const IntList *targets) {
    CTree *t = rc->t;
    rctx_ensure(rc, t->n + 4);
    int32_t st = ++rc->cur_stamp;
    int n_t = targets->len;
    if (n_t == 0) return -1;
    for (int i = 0; i < n_t; i++) rc->stamp[targets->items[i]] = st;

    int cap = 64, ord_len = 0, sp = 0;
    int32_t *ord = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int32_t *stk = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    stk[sp++] = sub;
    while (sp > 0) {
        int32_t v = stk[--sp];
        if (ord_len >= cap) {
            cap <<= 1;
            ord = (int32_t *)realloc(ord, (size_t)cap * sizeof(int32_t));
            stk = (int32_t *)realloc(stk, (size_t)cap * sizeof(int32_t));
        }
        ord[ord_len++] = v;
        for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) {
            if (sp >= cap) {
                cap <<= 1;
                ord = (int32_t *)realloc(ord, (size_t)cap * sizeof(int32_t));
                stk = (int32_t *)realloc(stk, (size_t)cap * sizeof(int32_t));
            }
            stk[sp++] = c;
        }
    }
    int32_t *tot_l = (int32_t *)calloc((size_t)t->n, sizeof(int32_t));
    int32_t *hit_l = (int32_t *)calloc((size_t)t->n, sizeof(int32_t));
    int32_t found_lca = -1;
    for (int i = ord_len - 1; i >= 0; i--) {
        int32_t v = ord[i];
        if (t->n_children[v] == 0) {
            tot_l[v] = 1;
            hit_l[v] = (rc->stamp[v] == st) ? 1 : 0;
        } else {
            int tl = 0, hl = 0;
            for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) {
                tl += tot_l[c];
                hl += hit_l[c];
            }
            tot_l[v] = tl;
            hit_l[v] = hl;
        }
        if (found_lca < 0 && hit_l[v] == n_t) {
            found_lca = (tot_l[v] == n_t) ? v : -2;
        }
    }
    free(ord); free(stk); free(tot_l); free(hit_l);
    return found_lca >= 0 ? found_lca : -1;
}

static int32_t find_lca_two_lists(ResolveCtx *rc, int32_t sub, const IntList *a, const IntList *b) {
    CTree *t = rc->t;
    rctx_ensure(rc, t->n + 4);
    int32_t st = ++rc->cur_stamp;
    int n_t = 0;
    for (int i = 0; i < a->len; i++) {
        if (rc->stamp[a->items[i]] != st) { rc->stamp[a->items[i]] = st; n_t++; }
    }
    for (int i = 0; i < b->len; i++) {
        if (rc->stamp[b->items[i]] != st) { rc->stamp[b->items[i]] = st; n_t++; }
    }
    int cap = 64, ord_len = 0, sp = 0;
    int32_t *ord = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    int32_t *stk = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    stk[sp++] = sub;
    while (sp > 0) {
        int32_t v = stk[--sp];
        if (ord_len >= cap) {
            cap <<= 1;
            ord = (int32_t *)realloc(ord, (size_t)cap * sizeof(int32_t));
            stk = (int32_t *)realloc(stk, (size_t)cap * sizeof(int32_t));
        }
        ord[ord_len++] = v;
        for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) {
            if (sp >= cap) {
                cap <<= 1;
                ord = (int32_t *)realloc(ord, (size_t)cap * sizeof(int32_t));
                stk = (int32_t *)realloc(stk, (size_t)cap * sizeof(int32_t));
            }
            stk[sp++] = c;
        }
    }
    int32_t *hit_l = (int32_t *)calloc((size_t)t->n, sizeof(int32_t));
    int32_t lca = -1;
    for (int i = ord_len - 1; i >= 0; i--) {
        int32_t v = ord[i];
        if (t->n_children[v] == 0) {
            hit_l[v] = (rc->stamp[v] == st) ? 1 : 0;
        } else {
            int hl = 0;
            for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) hl += hit_l[c];
            hit_l[v] = hl;
        }
        if (lca < 0 && hit_l[v] == n_t) {
            lca = v;
            break;
        }
    }
    free(ord); free(stk); free(hit_l);
    return lca;
}

static void rctx_detach_and_cleanup(ResolveCtx *rc, int32_t *top, int32_t n, int32_t *out_n_up) {
    CTree *t = rc->t;
    int32_t n_up = t->parent[n];
    ctree_remove_child(t, n_up, n);
    if (t->n_children[n_up] == 1) {
        if (t->parent[n_up] < 0) {
            int32_t c0 = t->first_child[n_up];
            int32_t ch = t->first_child[c0];
            while (ch >= 0) {
                int32_t nxt = t->next_sib[ch];
                ctree_remove_child(t, c0, ch);
                ctree_append_child(t, n_up, ch);
                ch = nxt;
            }
            ctree_remove_child(t, n_up, c0);
            t->deleted[c0] = 1;
            *out_n_up = n_up;
            return;
        } else {
            if (*top == n_up) *top = t->parent[n_up];
            int32_t n_up_new = t->parent[n_up];
            ctree_delete_node(t, n_up, 1);
            *out_n_up = n_up_new;
            return;
        }
    }
    *out_n_up = n_up;
}

static int32_t rctx_graft_and_update(ResolveCtx *rc, int32_t top, int32_t n, int32_t s) {
    CTree *t = rc->t;
    int W = rc->W;
    int32_t n_up = -1;
    rctx_detach_and_cleanup(rc, &top, n, &n_up);
    int32_t parent = t->parent[s];
    int32_t nw = ctree_new_node(t);
    rctx_ensure(rc, t->n + 2);
    if (parent < 0) {
        parent = nw;
        top = nw;
        ctree_append_child(t, nw, n);
        ctree_append_child(t, nw, s);
        t->root = nw;
    } else {
        ctree_append_child(t, parent, nw);
        ctree_append_child(t, nw, n);
        ctree_remove_child(t, parent, s);
        ctree_append_child(t, nw, s);
    }
    t->dist[nw] = 0.1 * t->dist[s];
    t->dist[s]  = 0.9 * t->dist[s];

    bs_or3(rc->masks + (size_t)nw * W, rc->masks + (size_t)s * W, rc->masks + (size_t)n * W, W);
    bs_or_eq(rc->masks + (size_t)parent * W, rc->masks + (size_t)n * W, W);

    if (parent != top) {
        int32_t r = t->parent[parent];
        while (r >= 0 && r != top) {
            uint64_t *mr = rc->masks + (size_t)r * W;
            bs_zero(mr, W);
            for (int32_t c = t->first_child[r]; c >= 0; c = t->next_sib[c]) {
                bs_or_eq(mr, rc->masks + (size_t)c * W, W);
            }
            r = t->parent[r];
        }
    }
    int32_t r = n_up;
    if (r >= 0) {
        while (r >= 0 && r != top) {
            uint64_t *mr = rc->masks + (size_t)r * W;
            bs_zero(mr, W);
            for (int32_t c = t->first_child[r]; c >= 0; c = t->next_sib[c]) {
                bs_or_eq(mr, rc->masks + (size_t)c * W, W);
            }
            r = t->parent[r];
        }
    }
    int32_t root = nw;
    while (t->parent[root] >= 0) root = t->parent[root];
    t->root = root;
    return root;
}

static void contains_monophyletic_c(
    const ResolveCtx *rc, int32_t e, const uint64_t *O, int i, int I,
    int *out_ok, int32_t *out_node, int *out_depth
) {
    const CTree *t = rc->t;
    int W = rc->W;
    if (bs_eq(rc->masks + (size_t)e * W, O, W)) {
        *out_ok = 1; *out_node = e; *out_depth = i;
        return;
    }
    i++;
    if (i == I || t->n_children[e] == 0) {
        *out_ok = 0; *out_node = e; *out_depth = i - 1;
        return;
    }
    int32_t found = -1;
    for (int32_t c = t->first_child[e]; c >= 0; c = t->next_sib[c]) {
        if (bs_intersects(O, rc->masks + (size_t)c * W, W)) {
            if (found >= 0) {
                *out_ok = 0; *out_node = e; *out_depth = i - 1;
                return;
            }
            found = c;
        }
    }
    if (found < 0) {
        *out_ok = 0; *out_node = e; *out_depth = i - 1;
        return;
    }
    contains_monophyletic_c(rc, found, O, i, I, out_ok, out_node, out_depth);
}

static void c_resolve_node(ResolveCtx *rc, int32_t n, uint64_t *scratch) {
    CTree *t = rc->t;
    int W = rc->W;
    uint64_t *O = scratch;
    uint64_t *U = scratch + W;
    uint64_t *W_m = scratch + 2 * W;
    uint64_t *V = scratch + 3 * W;
    uint64_t *Ym = scratch + 4 * W;

    if (rc->recons[n].has_recon) {
        IntList s0_l = rc->recons[n].r_sis0;
        IntList s1_l = rc->recons[n].r_sis1;
        rc->recons[n].r_sis0.items = NULL; rc->recons[n].r_sis0.len = 0;
        rc->recons[n].r_sis1.items = NULL; rc->recons[n].r_sis1.len = 0;
        rc->recons[n].has_recon = 0;
        int32_t s0 = check_mono_and_lca(rc, n, &s0_l);
        int32_t s1 = (s0 >= 0) ? check_mono_and_lca(rc, n, &s1_l) : -1;
        free(s0_l.items); free(s1_l.items);
        if (s0 >= 0 && s1 >= 0) {
            rctx_graft_and_update(rc, n, s0, s1);
            return;
        }
    } else if (rc->recons[n].has_recon2) {
        IntList dest = rc->recons[n].r2_dest;
        IntList target = rc->recons[n].r2_target;
        IntList *move_out = rc->recons[n].r2_move;
        int n_move = rc->recons[n].r2_n_move;
        rc->recons[n].r2_dest.items = NULL; rc->recons[n].r2_dest.len = 0;
        rc->recons[n].r2_target.items = NULL; rc->recons[n].r2_target.len = 0;
        rc->recons[n].r2_move = NULL; rc->recons[n].r2_n_move = 0;
        rc->recons[n].has_recon2 = 0;

        int32_t s0 = check_mono_and_lca(rc, n, &dest);
        int32_t s1 = (s0 >= 0) ? check_mono_and_lca(rc, n, &target) : -1;
        int32_t *m_lcas = (int32_t *)malloc((size_t)(n_move + 1) * sizeof(int32_t));
        int ok = (s0 >= 0 && s1 >= 0);
        for (int mi = 0; ok && mi < n_move; mi++) {
            m_lcas[mi] = check_mono_and_lca(rc, n, &move_out[mi]);
            if (m_lcas[mi] < 0) ok = 0;
        }
        if (ok) {
            int32_t sm_new;
            if (n_move == 1) {
                sm_new = m_lcas[0];
            } else {
                int32_t sm0 = m_lcas[0];
                int32_t sm_up = t->parent[sm0];
                sm_new = ctree_new_node(t);
                rctx_ensure(rc, t->n + 2);
                ctree_append_child(t, sm_up, sm_new);
                t->dist[sm_new] = t->dist[sm_up];
                uint64_t *sm_m = rc->masks + (size_t)sm_new * W;
                bs_zero(sm_m, W);
                for (int mi = 0; mi < n_move; mi++) {
                    int32_t sm = m_lcas[mi];
                    bs_or_eq(sm_m, rc->masks + (size_t)sm * W, W);
                    ctree_remove_child(t, t->parent[sm], sm);
                    ctree_append_child(t, sm_new, sm);
                }
            }
            /* Re-resolve s0, s1 if tree changed (pointers remain valid since nodes not deleted) */
            int32_t s1_up = t->parent[s1];
            int32_t sis_s1 = (t->first_child[s1_up] == s1) ? t->next_sib[s1] : t->first_child[s1_up];
            double d = t->dist[sis_s1];
            int32_t t_root = rctx_graft_and_update(rc, n, s1, s0);
            t->dist[t_root] = d;
            int32_t s3 = find_lca_two_lists(rc, t_root, &dest, &target);
            int32_t sister = t->parent[t->parent[s3]];
            int32_t top = (t->parent[sister] >= 0) ? t->parent[sister] : sister;
            rctx_graft_and_update(rc, top, sm_new, sister);
            free(m_lcas);
            free(dest.items); free(target.items);
            for (int mi = 0; mi < n_move; mi++) free(move_out[mi].items);
            free(move_out);
            return;
        }
        free(m_lcas);
        free(dest.items); free(target.items);
        for (int mi = 0; mi < n_move; mi++) free(move_out[mi].items);
        free(move_out);
    }

    if (t->n_children[n] != 2) return;
    int32_t ch0 = t->first_child[n], ch1 = t->last_child[n];
    const uint64_t *X = rc->masks + (size_t)ch0 * W;
    const uint64_t *Y = rc->masks + (size_t)ch1 * W;
    bs_and3(O, X, Y, W);
    if (bs_is_zero(O, W) || bs_eq(X, Y, W)) return;

    int32_t up = t->parent[n];
    int32_t s = -1;
    const uint64_t *S = NULL;
    if (up >= 0 && t->n_children[up] == 2) {
        s = (t->first_child[up] == n) ? t->last_child[up] : t->first_child[up];
        S = rc->masks + (size_t)s * W;
    }

    int ok_a, d_a, ok_b, d_b;
    int32_t n_a, n_b;
    contains_monophyletic_c(rc, ch0, O, 0, 3, &ok_a, &n_a, &d_a);
    contains_monophyletic_c(rc, ch1, O, 0, 3, &ok_b, &n_b, &d_b);
    if (d_a + d_b > 2) {
        if (d_a == 2) contains_monophyletic_c(rc, ch0, O, 0, 2, &ok_a, &n_a, &d_a);
        if (d_b == 2) contains_monophyletic_c(rc, ch1, O, 0, 2, &ok_b, &n_b, &d_b);
    }

    if ((d_a == 0 && d_b == 1) || (d_a == 1 && d_b == 0)) {
        int32_t a, b, v;
        if (d_a == 1) { a = ch0; b = ch1; v = n_a; }
        else          { b = ch0; a = ch1; v = n_b; }
        bs_zero(U, W);
        for (int32_t c = t->first_child[a]; c >= 0; c = t->next_sib[c]) {
            if (c != v) bs_or_eq(U, rc->masks + (size_t)c * W, W);
        }
        int so = (S != NULL) && bs_intersects(S, O, W);
        int su = (S != NULL) && bs_intersects(S, U, W);
        /* c10_a = {(f,f),(t,f),(t,t)}, c10_b = {(f,t)} */
        if (!so && su) {
            rctx_clear_recon(&rc->recons[up]);
            rc->recons[up].has_recon = 1;
            rc->recons[up].r_sis0 = collect_subtree_leaf_ids(t, b);
            rc->recons[up].r_sis1 = collect_subtree_leaf_ids(t, s);
        } else {
            rctx_graft_and_update(rc, n, b, v);
        }
    } else if (d_a == 1 && d_b == 1) {
        int32_t v = n_a, x = n_b;
        bs_zero(U, W);
        for (int32_t c = t->first_child[ch0]; c >= 0; c = t->next_sib[c]) {
            if (c != v) bs_or_eq(U, rc->masks + (size_t)c * W, W);
        }
        bs_zero(W_m, W);
        for (int32_t c = t->first_child[ch1]; c >= 0; c = t->next_sib[c]) {
            if (c != x) bs_or_eq(W_m, rc->masks + (size_t)c * W, W);
        }
        int so = (S != NULL) && bs_intersects(S, O, W);
        int sw = (S != NULL) && bs_intersects(S, W_m, W);
        int su = (S != NULL) && bs_intersects(S, U, W);
        /* c11_a = {(f,f,f),(t,t,t),(t,t,f),(t,f,t)}; (t,f,f) is NO-OP! */
        if ((!so && !sw && !su) || (so && (sw || su))) {
            rctx_graft_and_update(rc, n, x, v);
        } else if (!so && (sw != su)) {
            /* c11_b = {(f,t,f), (f,f,t)} */
            rctx_clear_recon2(&rc->recons[up]);
            rc->recons[up].has_recon2 = 1;
            int32_t parent_ws, skip_c, dest_node;
            if (sw) {
                parent_ws = ch0; skip_c = v; dest_node = v;
            } else {
                parent_ws = ch1; skip_c = x; dest_node = x;
            }
            int nm = t->n_children[parent_ws] - 1;
            IntList *ml = (IntList *)malloc((size_t)(nm > 0 ? nm : 1) * sizeof(IntList));
            int mi = 0;
            for (int32_t c = t->first_child[parent_ws]; c >= 0; c = t->next_sib[c]) {
                if (c != skip_c) ml[mi++] = collect_subtree_leaf_ids(t, c);
            }
            rc->recons[up].r2_dest = collect_subtree_leaf_ids(t, dest_node);
            rc->recons[up].r2_target = collect_subtree_leaf_ids(t, s);
            rc->recons[up].r2_move = ml;
            rc->recons[up].r2_n_move = mi;
        } else if (!so && sw && su) {
            /* c11_c = {(f,t,t)} */
            rctx_clear_recon(&rc->recons[up]);
            rc->recons[up].has_recon = 1;
            rc->recons[up].r_sis0 = collect_subtree_leaf_ids(t, s);
            /* Concatenate leaves of all children of ch1 except x */
            int tot = 0;
            IntList tmp_l[16];
            int nt = 0;
            IntList *dyn = NULL;
            int n_ws = t->n_children[ch1] - 1;
            IntList *arr = (n_ws <= 16) ? tmp_l : (dyn = (IntList *)malloc((size_t)n_ws * sizeof(IntList)));
            for (int32_t c = t->first_child[ch1]; c >= 0; c = t->next_sib[c]) {
                if (c != x) {
                    arr[nt] = collect_subtree_leaf_ids(t, c);
                    tot += arr[nt].len;
                    nt++;
                }
            }
            int32_t *comb = (int32_t *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int32_t));
            int p = 0;
            for (int k = 0; k < nt; k++) {
                memcpy(comb + p, arr[k].items, (size_t)arr[k].len * sizeof(int32_t));
                p += arr[k].len;
                free(arr[k].items);
            }
            free(dyn);
            rc->recons[up].r_sis1.items = comb;
            rc->recons[up].r_sis1.len = tot;
        }
    } else if ((d_a == 2 && d_b == 0) || (d_a == 0 && d_b == 2)) {
        int32_t a, b;
        if (d_a == 2) { a = ch0; b = ch1; }
        else          { b = ch0; a = ch1; }
        int32_t u = -1;
        bs_zero(V, W);
        int32_t vs_small[16];
        int32_t *vs = vs_small;
        int32_t *vs_dyn = NULL;
        int n_vs = 0;
        if (t->n_children[a] > 16) {
            vs_dyn = (int32_t *)malloc((size_t)t->n_children[a] * sizeof(int32_t));
            vs = vs_dyn;
        }
        for (int32_t c = t->first_child[a]; c >= 0; c = t->next_sib[c]) {
            if (u < 0 && bs_intersects(rc->masks + (size_t)c * W, O, W)) {
                u = c;
            } else {
                vs[n_vs++] = c;
                bs_or_eq(V, rc->masks + (size_t)c * W, W);
            }
        }
        int32_t z = -1;
        bs_zero(Ym, W);
        for (int32_t c = t->first_child[u]; c >= 0; c = t->next_sib[c]) {
            if (z < 0 && bs_intersects(rc->masks + (size_t)c * W, O, W)) {
                z = c;
            } else {
                bs_or_eq(Ym, rc->masks + (size_t)c * W, W);
            }
        }
        int sv = (S != NULL) && bs_intersects(S, V, W);
        int sy = (S != NULL) && bs_intersects(S, Ym, W);
        int so = (S != NULL) && bs_intersects(S, O, W);
        int vy = bs_intersects(V, Ym, W);
        /*
         * c20_a = {(f,f,f,f), (f,f,t,f)}
         * c20_b = {(f,f,f,t), (f,f,t,t), (f,t,f,t), (f,t,t,t), (t,f,t,t), (t,t,f,f), (t,t,f,t), (t,t,t,t)}
         * c20_c = {(f,t,f,f), (f,t,t,f), (t,f,f,f), (t,f,f,t), (t,f,t,f)}
         * Note (t,t,t,f) is in NONE!
         */
        int code = (sv << 3) | (sy << 2) | (so << 1) | vy;
        if (code == 0 || code == 2) {
            rctx_graft_and_update(rc, n, b, z);
        } else if (code == 1 || code == 3 || code == 5 || code == 7 || code == 11 || code == 12 || code == 13 || code == 15) {
            int32_t vs_new;
            if (n_vs == 1) {
                vs_new = vs[0];
            } else {
                int32_t vs_up = t->parent[vs[0]];
                vs_new = ctree_new_node(t);
                rctx_ensure(rc, t->n + 2);
                ctree_append_child(t, vs_up, vs_new);
                t->dist[vs_new] = t->dist[vs_up];
                uint64_t *vm = rc->masks + (size_t)vs_new * W;
                bs_zero(vm, W);
                for (int vi = 0; vi < n_vs; vi++) {
                    int32_t vn = vs[vi];
                    bs_or_eq(vm, rc->masks + (size_t)vn * W, W);
                    ctree_remove_child(t, t->parent[vn], vn);
                    ctree_append_child(t, vs_new, vn);
                }
            }
            rctx_graft_and_update(rc, n, vs_new, b);
        } else if (code == 4 || code == 6 || code == 8 || code == 9 || code == 10) {
            rctx_clear_recon(&rc->recons[up]);
            rc->recons[up].has_recon = 1;
            rc->recons[up].r_sis0 = collect_subtree_leaf_ids(t, b);
            rc->recons[up].r_sis1 = collect_subtree_leaf_ids(t, s);
        }
        free(vs_dyn);
    }
}

static void c_resolve_tree(CTree *t, int W) {
    int N = t->n;
    int32_t *post = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *stk  = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int n_post = build_lr_postorder(t, post, stk);
    free(stk);

    ResolveCtx rc;
    memset(&rc, 0, sizeof(rc));
    rc.t = t;
    rc.W = W;
    rctx_ensure(&rc, N * 2 + 16);

    for (int i = 0; i < n_post; i++) {
        int32_t v = post[i];
        uint64_t *mv = rc.masks + (size_t)v * W;
        if (t->n_children[v] == 0) {
            bs_set(mv, t->leaf_sp[v]);
        } else {
            for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) {
                bs_or_eq(mv, rc.masks + (size_t)c * W, W);
            }
        }
    }

    uint64_t *scratch = (uint64_t *)malloc((size_t)(5 * W) * sizeof(uint64_t));
    for (int i = 0; i < n_post; i++) {
        int32_t v = post[i];
        if (t->deleted[v] || t->n_children[v] == 0) continue;
        if (t->parent[v] < 0 && v != t->root) continue;
        c_resolve_node(&rc, v, scratch);
    }
    free(scratch);
    for (int i = 0; i < rc.cap; i++) {
        if (rc.recons[i].has_recon) rctx_clear_recon(&rc.recons[i]);
        if (rc.recons[i].has_recon2) rctx_clear_recon2(&rc.recons[i]);
    }
    free(rc.masks); free(rc.recons); free(rc.stamp); free(post);
}

/* ---- Write resolved tree (exact mirror of _fast_rename_tree_taxa for t.name == "n0") ---- */
static int c_write_resolved_tree(
    const CTree *t, const OfCtx *ctx, const char *out_path, int write_hog_tree, StrBuf *sb,
    int compensated_sum
) {
    int N = t->n;
    /* Levelorder traversal to match tree_length & negative-dist check */
    int32_t *lvl = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int qh = 0, qt = 0;
    lvl[qt++] = t->root;
    double tree_length = 0.0, correction = 0.0;
    int has_neg = (t->dist[t->root] < 0.0);
    while (qh < qt) {
        int32_t v = lvl[qh++];
        if (v != t->root) {
            double d = t->dist[v];
            /* Match Python sum() when fixing negative branch lengths. */
            double next = tree_length + d;
            if (compensated_sum)
                correction += fabs(tree_length) >= fabs(d) ?
                    (tree_length - next) + d : (d - next) + tree_length;
            tree_length = next;
            if (d < 0.0) has_neg = 1;
        }
        for (int32_t c = t->first_child[v]; c >= 0; c = t->next_sib[c]) lvl[qt++] = c;
    }
    if (correction != 0.0 && isfinite(correction)) tree_length += correction;
    double sliver = tree_length * 1e-6;
    free(lvl);

    /* Prepostorder stack for format=3, format_root_node=False + "n0;" */
    typedef struct { int32_t v; uint8_t post; uint8_t first; } Frame;
    int scap = qt * 2 + 8, sp = 0;
    Frame *stk = (Frame *)malloc((size_t)scap * sizeof(Frame));
    stk[sp++] = (Frame){ t->root, 0, 1 };

    sb_clear(sb);
    while (sp > 0) {
        Frame f = stk[--sp];
        int32_t v = f.v;
        if (f.post) {
            sb_putc(sb, ')');
            if (v != t->root) {
                if (t->gt_num[v] >= 0) {
                    sb_putc(sb, 'n');
                    sb_append_int(sb, t->gt_num[v]);
                } else {
                    sb_append_cstr(sb, "NoName");
                }
                sb_putc(sb, ':');
                double d = t->dist[v];
                if (has_neg && d < 0.0) d = sliver;
                sb_append_g(sb, d);
            }
        } else {
            if (!f.first) sb_putc(sb, ',');
            if (t->n_children[v] == 0) {
                if (write_hog_tree) {
                    sb_append(sb, t->nw_buf + t->name_off[v], (size_t)t->name_len[v]);
                } else {
                    int dfs = t->leaf_sp[v];
                    int seq = t->leaf_seq[v];
                    const char *gp = NULL; int32_t gl = 0;
                    ctx_get_seq_name(ctx, dfs, seq, &gp, &gl);
                    if (ctx->tree_prefix_lens[dfs] > 0) {
                        sb_append(sb, ctx->tree_prefixes[dfs], (size_t)ctx->tree_prefix_lens[dfs]);
                    }
                    sb_append(sb, gp, (size_t)gl);
                }
                sb_putc(sb, ':');
                double d = t->dist[v];
                if (has_neg && d < 0.0) d = sliver;
                sb_append_g(sb, d);
            } else {
                sb_putc(sb, '(');
                if (sp + t->n_children[v] + 2 >= scap) {
                    scap = (sp + t->n_children[v] + 2) * 2;
                    stk = (Frame *)realloc(stk, (size_t)scap * sizeof(Frame));
                }
                stk[sp++] = (Frame){ v, 1, 1 };
                for (int32_t c = t->last_child[v]; c >= 0; c = t->prev_sib[c]) {
                    stk[sp++] = (Frame){ c, 0, (uint8_t)(c == t->first_child[v]) };
                }
            }
        }
    }
    sb_append_cstr(sb, "n0;");
    free(stk);

    return write_output(out_path, sb);
}

/* Per-OG result container (owned per OG index, merged in exact OG order after parallel loop) */
typedef struct {
    StrBuf *olog_sp;    /* length n_sp if need_orthologs else NULL */
    StrBuf *xeno_sp;    /* length n_sp if any xenologs else NULL */
    StrBuf dups;        /* raw duplication records for this OG */
    StrBuf suspects;    /* suspect gene IDs (sp_id, seq_id) for this OG */
    /* HOG rows for this OG: stored as (h_idx, row_bytes) where h_idx == n_sp_int means "N0.ids" */
    int32_t *hog_level;
    int32_t *hog_off;
    int32_t *hog_len;
    int32_t  hog_n;
    int32_t  hog_cap;
    StrBuf   hog_blob;
} OgResult;

static void ogres_add_hog(OgResult *r, int32_t h_idx, const char *data, int32_t len) {
    if (r->hog_n >= r->hog_cap) {
        int32_t nc = r->hog_cap ? r->hog_cap * 2 : 16;
        r->hog_level = (int32_t *)realloc(r->hog_level, (size_t)nc * sizeof(int32_t));
        r->hog_off   = (int32_t *)realloc(r->hog_off,   (size_t)nc * sizeof(int32_t));
        r->hog_len   = (int32_t *)realloc(r->hog_len,   (size_t)nc * sizeof(int32_t));
        r->hog_cap   = nc;
    }
    int32_t off = (int32_t)r->hog_blob.len;
    sb_append(&r->hog_blob, data, (size_t)len);
    r->hog_level[r->hog_n] = h_idx;
    r->hog_off[r->hog_n]   = off;
    r->hog_len[r->hog_n]   = len;
    r->hog_n++;
}

static void ogres_free(OgResult *r, int n_sp) {
    if (r->olog_sp) {
        for (int i = 0; i < n_sp; i++) sb_free(&r->olog_sp[i]);
        free(r->olog_sp);
    }
    if (r->xeno_sp) {
        for (int i = 0; i < n_sp; i++) sb_free(&r->xeno_sp[i]);
        free(r->xeno_sp);
    }
    sb_free(&r->dups);
    sb_free(&r->suspects);
    free(r->hog_level); free(r->hog_off); free(r->hog_len);
    sb_free(&r->hog_blob);
}

/* Sort newline-terminated lines inside a StrBuf in-place */
static void sort_lines_inplace(StrBuf *sb) {
    if (sb->len == 0) return;
    int n_lines = 0;
    for (size_t i = 0; i < sb->len; i++) if (sb->data[i] == '\n') n_lines++;
    if (n_lines <= 1) return;
    Slice *lines = (Slice *)malloc((size_t)n_lines * sizeof(Slice));
    int li = 0;
    size_t st = 0;
    for (size_t i = 0; i < sb->len; i++) {
        if (sb->data[i] == '\n') {
            lines[li].ptr = sb->data + st;
            lines[li].len = (int32_t)(i - st + 1);
            li++;
            st = i + 1;
        }
    }
    qsort(lines, (size_t)n_lines, sizeof(Slice), cmp_slice);
    char *nd = (char *)malloc(sb->len + 1);
    size_t pos = 0;
    for (int i = 0; i < n_lines; i++) {
        memcpy(nd + pos, lines[i].ptr, (size_t)lines[i].len);
        pos += (size_t)lines[i].len;
    }
    free(lines);
    free(sb->data);
    sb->data = nd;
    sb->len = pos;
    sb->cap = pos + 1;
}

/* Format sorted gene names for a bucket of leaves of one species into dst (returns slice in dst) */
static void format_sorted_gene_names(
    const OfCtx *ctx, const CTree *t, const int32_t *leaves, int n_leaves,
    int use_other_prefix, StrBuf *dst, int32_t *out_off, int32_t *out_len, Slice **sl_buf, int *sl_cap
) {
    *out_off = (int32_t)dst->len;
    if (n_leaves == 1) {
        int32_t v = leaves[0];
        int dfs = t->leaf_sp[v];
        const char *gp = NULL; int32_t gl = 0;
        ctx_get_seq_name(ctx, dfs, t->leaf_seq[v], &gp, &gl);
        if (use_other_prefix && ctx->other_prefix_lens[dfs] > 0) {
            sb_append(dst, ctx->other_prefixes[dfs], (size_t)ctx->other_prefix_lens[dfs]);
        }
        sb_append(dst, gp, (size_t)gl);
        *out_len = (int32_t)dst->len - *out_off;
        return;
    }
    if (n_leaves > *sl_cap) {
        *sl_cap = n_leaves * 2;
        *sl_buf = (Slice *)realloc(*sl_buf, (size_t)(*sl_cap) * sizeof(Slice));
    }
    Slice *sl = *sl_buf;
    int dfs0 = t->leaf_sp[leaves[0]];
    int plen = use_other_prefix ? ctx->other_prefix_lens[dfs0] : 0;
    const char *pref = use_other_prefix ? ctx->other_prefixes[dfs0] : NULL;
    for (int i = 0; i < n_leaves; i++) {
        int32_t v = leaves[i];
        ctx_get_seq_name(ctx, t->leaf_sp[v], t->leaf_seq[v], &sl[i].ptr, &sl[i].len);
    }
    /* Note: all leaves belong to the same species, so prefix is identical and doesn't affect sort order! */
    qsort(sl, (size_t)n_leaves, sizeof(Slice), cmp_slice);
    for (int i = 0; i < n_leaves; i++) {
        if (i > 0) sb_append(dst, ", ", 2);
        if (plen > 0) sb_append(dst, pref, (size_t)plen);
        sb_append(dst, sl[i].ptr, (size_t)sl[i].len);
    }
    *out_len = (int32_t)dst->len - *out_off;
}

static inline void n_ortho_add(uint64_t *no, int n_sp, int il, int ir, uint64_t nl, uint64_t nr) {
    size_t stride = (size_t)n_sp * (size_t)n_sp;
    size_t lr = (size_t)il * (size_t)n_sp + (size_t)ir;
    size_t rl = (size_t)ir * (size_t)n_sp + (size_t)il;
    no[lr] += nl;
    no[rl] += nr;
    if (nl == 1 && nr == 1) {
        no[stride + lr] += 1;
        no[stride + rl] += 1;
    } else if (nl == 1) {
        no[2 * stride + lr] += 1;
        no[3 * stride + rl] += nr;
    } else if (nr == 1) {
        no[3 * stride + lr] += nl;
        no[2 * stride + rl] += 1;
    } else {
        no[4 * stride + lr] += nl;
        no[4 * stride + rl] += nr;
    }
}

/* Exact _resolve_overlap in C */
static int c_resolve_overlap(
    const OfCtx *ctx, const CTree *t,
    const uint64_t *ov_mask, const uint64_t *m0, const uint64_t *m1,
    int32_t c0, int32_t c1,
    const uint64_t *node_masks,
    const int32_t *euler_leaves, const int32_t *lstart, const int32_t *lend,
    int32_t *out_misplaced, int *out_n_misplaced
) {
    int W = ctx->W, n_sp = ctx->n_sp;
    int o_size = bs_popcount(ov_mask, W);
    int lsp0 = bs_popcount(m0, W);
    int lsp1 = bs_popcount(m1, W);
    if ((o_size == lsp0 || o_size == lsp1) || (4 * o_size >= lsp0 && 4 * o_size >= lsp1)) {
        *out_n_misplaced = 0;
        return 0;
    }

    int n_rem = 0;
    int s0 = lstart[c0], e0 = lend[c0];
    int s1 = lstart[c1], e1 = lend[c1];

    for (int w = 0; w < W; w++) {
        uint64_t word = ov_mask[w];
        while (word) {
            int bit = __builtin_ctzll(word);
            word &= word - 1;
            int sp = (w << 6) + bit;
            const int32_t *neigh = ctx->sp_neighbours + (size_t)sp * n_sp;

            int min_a = 1000000000, max_a = -1;
            int min_b = 1000000000, max_b = -1;
            int cnt_a = 0, cnt_b = 0;

            for (int side = 0; side < 2; side++) {
                int ls = (side == 0) ? s0 : s1;
                int le = (side == 0) ? e0 : e1;
                for (int i = ls; i < le; i++) {
                    int32_t lf = euler_leaves[i];
                    if (t->leaf_sp[lf] != sp) continue;
                    int32_t r = t->parent[lf];
                    while (r >= 0) {
                        const uint64_t *rm = node_masks + (size_t)r * W;
                        if (bs_popcount(rm, W) > 1) break;
                        r = t->parent[r];
                    }
                    const uint64_t *rm = node_masks + (size_t)r * W;
                    int mn = 1000000000, mx = -1;
                    for (int ww = 0; ww < W; ww++) {
                        uint64_t rem = rm[ww];
                        if (ww == w) rem &= ~((uint64_t)1 << bit);
                        while (rem) {
                            int b2 = __builtin_ctzll(rem);
                            rem &= rem - 1;
                            int sp2 = (ww << 6) + b2;
                            int d = neigh[sp2];
                            if (d < mn) mn = d;
                            if (d > mx) mx = d;
                        }
                    }
                    int lv = mn + mx;
                    if (side == 0) {
                        cnt_a++;
                        if (lv < min_a) min_a = lv;
                        if (lv > max_a) max_a = lv;
                    } else {
                        cnt_b++;
                        if (lv < min_b) min_b = lv;
                        if (lv > max_b) max_b = lv;
                    }
                }
            }
            if (cnt_a == 0 || cnt_b == 0) { *out_n_misplaced = 0; return 0; }
            int q_rem_a = (max_b + 2 < min_a);
            int q_rem_b = (max_a + 2 < min_b);
            if (q_rem_a && 4 * o_size < lsp0) {
                for (int i = s0; i < e0; i++) {
                    if (t->leaf_sp[euler_leaves[i]] == sp) out_misplaced[n_rem++] = euler_leaves[i];
                }
            } else if (q_rem_b && 4 * o_size < lsp1) {
                for (int i = s1; i < e1; i++) {
                    if (t->leaf_sp[euler_leaves[i]] == sp) out_misplaced[n_rem++] = euler_leaves[i];
                }
            } else {
                *out_n_misplaced = 0;
                return 0;
            }
        }
    }
    *out_n_misplaced = n_rem;
    return 1;
}

/* Exact get_evidenced_dup_level using sp_tin / sp_tout (node IDs 0..n_sp_nodes-1) */
static int32_t c_evidenced_dup_level(const OfCtx *ctx, const CTree *tree,
                                     int32_t first, const int32_t *node_spn) {
    /* In DFS order only the earliest attested node can contain all the
     * others. Its subtree interval need only contain the latest entry.
     * Stream every sibling pair without storing or deduplicating candidates. */
    int32_t top = -1, last = -1;
    for (int32_t i = first; i >= 0; i = tree->next_sib[i]) {
        int32_t a = node_spn[i];
        for (int32_t j = tree->next_sib[i]; j >= 0; j = tree->next_sib[j]) {
            int32_t b = node_spn[j], cand;
            if (a == b) cand = a;
            else if (ctx->sp_tin[a] < ctx->sp_tin[b] && ctx->sp_tin[b] < ctx->sp_tout[a]) cand = b;
            else if (ctx->sp_tin[b] < ctx->sp_tin[a] && ctx->sp_tin[a] < ctx->sp_tout[b]) cand = a;
            else continue;
            int32_t entry = ctx->sp_tin[cand];
            if (top < 0 || entry < ctx->sp_tin[top]) top = cand;
            if (entry > last) last = entry;
        }
    }
    return top >= 0 && last < ctx->sp_tout[top] ? top : -1;
}

/* Emit ortholog & xenolog rows for a speciation pair (c0, c1) */
static void emit_speciation_pair(
    const OfCtx *ctx, const CTree *t,
    const char *og_name, int og_len,
    int32_t c0, int32_t c1,
    const int32_t *euler_leaves, const int32_t *lstart, const int32_t *lend,
    const uint8_t *is_suspect, const uint8_t *is_misplaced, int any_suspect_tree,
    OgResult *res, uint64_t *my_n_ortho,
    /* Reusable per-thread scratch arrays */
    int32_t *head0, int32_t *head1, int32_t *shead0, int32_t *shead1,
    int32_t *next_lf, int32_t *tmp_leaves,
    StrBuf *fmt_buf, Slice **sl_buf, int *sl_cap
) {
    int n_sp = ctx->n_sp;
    /* Bucket leaves of c0 and c1 by olog_idx (0..n_sp-1) */
    int32_t sp_l_list[256], sp_r_list[256];
    int32_t *sp_l = (n_sp <= 256) ? sp_l_list : (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
    int32_t *sp_r = (n_sp <= 256) ? sp_r_list : (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
    int n_sp_l = 0, n_sp_r = 0;
    int has_sus0 = 0, has_sus1 = 0;

    int s0 = lstart[c0], e0 = lend[c0];
    for (int i = e0 - 1; i >= s0; i--) {
        int32_t lf = euler_leaves[i];
        if (is_misplaced[lf]) continue;
        int oi = ctx->sp_dfs_to_olog_idx[t->leaf_sp[lf]];
        if (is_suspect[lf]) {
            has_sus0 = 1;
            next_lf[i] = shead0[oi];
            shead0[oi] = i;
        } else {
            if (head0[oi] < 0) sp_l[n_sp_l++] = oi;
            next_lf[i] = head0[oi];
            head0[oi] = i;
        }
    }
    int s1 = lstart[c1], e1 = lend[c1];
    for (int i = e1 - 1; i >= s1; i--) {
        int32_t lf = euler_leaves[i];
        if (is_misplaced[lf]) continue;
        int oi = ctx->sp_dfs_to_olog_idx[t->leaf_sp[lf]];
        if (is_suspect[lf]) {
            has_sus1 = 1;
            next_lf[i] = shead1[oi];
            shead1[oi] = i;
        } else {
            if (head1[oi] < 0) sp_r[n_sp_r++] = oi;
            next_lf[i] = head1[oi];
            head1[oi] = i;
        }
    }

    if (n_sp_l > 0 && n_sp_r > 0) {
        sb_clear(fmt_buf);
        int32_t *off_l = (int32_t *)malloc((size_t)n_sp_l * sizeof(int32_t));
        int32_t *len_l = (int32_t *)malloc((size_t)n_sp_l * sizeof(int32_t));
        int32_t *cnt_l = (int32_t *)malloc((size_t)n_sp_l * sizeof(int32_t));
        for (int a = 0; a < n_sp_l; a++) {
            int oi = sp_l[a];
            int cnt = 0;
            for (int p = head0[oi]; p >= 0; p = next_lf[p]) tmp_leaves[cnt++] = euler_leaves[p];
            cnt_l[a] = cnt;
            format_sorted_gene_names(ctx, t, tmp_leaves, cnt, 0, fmt_buf, &off_l[a], &len_l[a], sl_buf, sl_cap);
        }
        int32_t *off_r = (int32_t *)malloc((size_t)n_sp_r * sizeof(int32_t));
        int32_t *len_r = (int32_t *)malloc((size_t)n_sp_r * sizeof(int32_t));
        int32_t *cnt_r = (int32_t *)malloc((size_t)n_sp_r * sizeof(int32_t));
        for (int b = 0; b < n_sp_r; b++) {
            int oi = sp_r[b];
            int cnt = 0;
            for (int p = head1[oi]; p >= 0; p = next_lf[p]) tmp_leaves[cnt++] = euler_leaves[p];
            cnt_r[b] = cnt;
            format_sorted_gene_names(ctx, t, tmp_leaves, cnt, 0, fmt_buf, &off_r[b], &len_r[b], sl_buf, sl_cap);
        }

        const char *fbase = fmt_buf->data;
        for (int a = 0; a < n_sp_l; a++) {
            int il = sp_l[a];
            StrBuf *sbl = &res->olog_sp[il];
            const char *lbl_l = ctx->olog_sp_label_tab[il];
            int lbl_l_len = ctx->olog_sp_label_len[il];
            const char *tl = fbase + off_l[a];
            int32_t ll = len_l[a];
            uint64_t nl = (uint64_t)cnt_l[a];
            for (int b = 0; b < n_sp_r; b++) {
                int ir = sp_r[b];
                if (il == ir) continue;
                const char *tr = fbase + off_r[b];
                int32_t lr = len_r[b];
                uint64_t nr = (uint64_t)cnt_r[b];

                /* il row: OG\t<sp_r>\t<tl>\t<tr>\n */
                sb_append(sbl, og_name, (size_t)og_len);
                sb_putc(sbl, '\t');
                sb_append(sbl, ctx->olog_sp_label_tab[ir], (size_t)ctx->olog_sp_label_len[ir]);
                sb_append(sbl, tl, (size_t)ll);
                sb_putc(sbl, '\t');
                sb_append(sbl, tr, (size_t)lr);
                sb_putc(sbl, '\n');

                /* ir row: OG\t<sp_l>\t<tr>\t<tl>\n */
                StrBuf *sbr = &res->olog_sp[ir];
                sb_append(sbr, og_name, (size_t)og_len);
                sb_putc(sbr, '\t');
                sb_append(sbr, lbl_l, (size_t)lbl_l_len);
                sb_append(sbr, tr, (size_t)lr);
                sb_putc(sbr, '\t');
                sb_append(sbr, tl, (size_t)ll);
                sb_putc(sbr, '\n');

                n_ortho_add(my_n_ortho, n_sp, il, ir, nl, nr);
            }
        }
        free(off_l); free(len_l); free(cnt_l);
        free(off_r); free(len_r); free(cnt_r);
    }

    /* Rare path: xenologs (when any suspect gene in this tree) */
    if (any_suspect_tree && (has_sus0 || has_sus1)) {
        if (!res->xeno_sp) {
            res->xeno_sp = (StrBuf *)calloc((size_t)n_sp, sizeof(StrBuf));
            for (int i = 0; i < n_sp; i++) sb_init(&res->xeno_sp[i]);
        }
        for (int ip = 0; ip < 2; ip++) {
            int32_t *sh0 = (ip == 0) ? shead0 : shead1;
            int32_t *sh1 = (ip == 0) ? shead1 : shead0;
            int32_t *nh1 = (ip == 0) ? head1  : head0;
            for (int il = 0; il < n_sp; il++) {
                if (sh0[il] < 0) continue;
                int cnt0 = 0;
                for (int p = sh0[il]; p >= 0; p = next_lf[p]) tmp_leaves[cnt0++] = euler_leaves[p];
                sb_clear(fmt_buf);
                int32_t off_tl, len_tl, off_ol, len_ol;
                format_sorted_gene_names(ctx, t, tmp_leaves, cnt0, 0, fmt_buf, &off_tl, &len_tl, sl_buf, sl_cap);
                format_sorted_gene_names(ctx, t, tmp_leaves, cnt0, 1, fmt_buf, &off_ol, &len_ol, sl_buf, sl_cap);
                for (int ir = 0; ir < n_sp; ir++) {
                    if (il == ir) continue;
                    if (nh1[ir] < 0 && sh1[ir] < 0) continue;
                    int cnt1 = 0;
                    for (int p = nh1[ir]; p >= 0; p = next_lf[p]) tmp_leaves[cnt1++] = euler_leaves[p];
                    for (int p = sh1[ir]; p >= 0; p = next_lf[p]) tmp_leaves[cnt1++] = euler_leaves[p];
                    int32_t off_tr, len_tr, off_or, len_or;
                    format_sorted_gene_names(ctx, t, tmp_leaves, cnt1, 0, fmt_buf, &off_tr, &len_tr, sl_buf, sl_cap);
                    format_sorted_gene_names(ctx, t, tmp_leaves, cnt1, 1, fmt_buf, &off_or, &len_or, sl_buf, sl_cap);
                    const char *fb = fmt_buf->data;
                    StrBuf *xl = &res->xeno_sp[il];
                    sb_append(xl, og_name, (size_t)og_len); sb_putc(xl, '\t');
                    sb_append(xl, fb + off_tl, (size_t)len_tl); sb_putc(xl, '\t');
                    sb_append(xl, fb + off_or, (size_t)len_or); sb_putc(xl, '\n');

                    StrBuf *xr = &res->xeno_sp[ir];
                    sb_append(xr, og_name, (size_t)og_len); sb_putc(xr, '\t');
                    sb_append(xr, fb + off_tr, (size_t)len_tr); sb_putc(xr, '\t');
                    sb_append(xr, fb + off_ol, (size_t)len_ol); sb_putc(xr, '\n');
                    fmt_buf->len = (size_t)(off_ol + len_ol);
                }
            }
        }
    }

    /* Reset only touched heads! */
    for (int a = 0; a < n_sp_l; a++) head0[sp_l[a]] = -1;
    for (int b = 0; b < n_sp_r; b++) head1[sp_r[b]] = -1;
    if (has_sus0) { for (int i = s0; i < e0; i++) shead0[ctx->sp_dfs_to_olog_idx[t->leaf_sp[euler_leaves[i]]]] = -1; }
    if (has_sus1) { for (int i = s1; i < e1; i++) shead1[ctx->sp_dfs_to_olog_idx[t->leaf_sp[euler_leaves[i]]]] = -1; }
    if (n_sp > 256) { free(sp_l); free(sp_r); }
}

OF_EXPORT int of_analyse_trees_batch_v2(
    int n_ogs,
    int compensated_sum,
    const int32_t *iogs,
    const char **tree_paths,
    const char *out_recon_dir,
    int write_hog_tree,
    int q_no_recon,
    int q_split_para,
    int n_threads,
    int n_sp,
    int W,
    int n_sp_nodes,
    int n_sp_int,
    int W_int,
    int sp_id_max,
    const int32_t *sp_id_to_dfs,
    const int32_t *sp_dfs_to_id,
    const int32_t *sp_dfs_to_olog_idx,
    const int32_t *sp_dfs_to_hog_col,
    int sp_root_node,
    const int32_t *lca_table,
    const int32_t *sp_node_size,
    const int32_t *sp_node_is_leaf,
    const int32_t *sp_node_int_idx,
    const int32_t *sp_child_off,
    const int32_t *sp_child_nodes,
    const uint64_t *sp_node_masks,
    const int32_t *sp_neighbours,
    const char **sp_node_names,
    const int32_t *sp_tin,
    const int32_t *sp_tout,
    const uint64_t *sp_above_mask,
    const uint64_t *sp_subtree_int_mask,
    const int32_t *sp_int_child_off,
    const int32_t *sp_int_children,
    const uint64_t *sp_writable_mask,
    int n0_int_idx,
    int write_n0_ids,
    const uint8_t *sp_write_named,
    const int32_t *sp_below_col_off,
    const int32_t *sp_below_cols,
    const char **sp_int_names,
    int64_t *hog_start_idx,
    const char **olog_sp_label_tab,
    const int32_t *olog_sp_label_len,
    void **seq_bufs_v,
    const int64_t **seq_offs,
    const int32_t *seq_counts,
    const char **tree_prefixes,
    const int32_t *tree_prefix_lens,
    const char **other_prefixes,
    const int32_t *other_prefix_lens,
    int32_t *out_status,
    uint64_t *out_n_ortho,
    void **out_olog_bufs,
    size_t *out_olog_lens,
    void **out_xeno_bufs,
    size_t *out_xeno_lens,
    void **out_hog_bufs,
    size_t *out_hog_lens,
    void **out_dups_buf,
    size_t *out_dups_len,
    void **out_suspect_buf,
    size_t *out_suspect_len
) {
    OfCtx ctx;
    ctx.n_sp = n_sp;
    ctx.W = W;
    ctx.n_sp_nodes = n_sp_nodes;
    ctx.n_sp_int = n_sp_int;
    ctx.W_int = W_int;
    ctx.sp_id_max = sp_id_max;
    ctx.sp_id_to_dfs = sp_id_to_dfs;
    ctx.sp_dfs_to_id = sp_dfs_to_id;
    ctx.sp_dfs_to_olog_idx = sp_dfs_to_olog_idx;
    ctx.sp_dfs_to_hog_col = sp_dfs_to_hog_col;
    ctx.sp_root_node = sp_root_node;
    ctx.lca_table = lca_table;
    ctx.sp_node_size = sp_node_size;
    ctx.sp_node_is_leaf = sp_node_is_leaf;
    ctx.sp_node_int_idx = sp_node_int_idx;
    ctx.sp_child_off = sp_child_off;
    ctx.sp_child_nodes = sp_child_nodes;
    ctx.sp_node_masks = sp_node_masks;
    ctx.sp_neighbours = sp_neighbours;
    ctx.sp_node_names = sp_node_names;
    ctx.sp_tin = sp_tin;
    ctx.sp_tout = sp_tout;
    ctx.sp_above_mask = sp_above_mask;
    ctx.sp_subtree_int_mask = sp_subtree_int_mask;
    ctx.sp_int_child_off = sp_int_child_off;
    ctx.sp_int_children = sp_int_children;
    ctx.sp_writable_mask = sp_writable_mask;
    ctx.n0_int_idx = n0_int_idx;
    ctx.write_n0_ids = write_n0_ids;
    ctx.sp_write_named = sp_write_named;
    ctx.sp_below_col_off = sp_below_col_off;
    ctx.sp_below_cols = sp_below_cols;
    ctx.sp_int_names = sp_int_names;
    ctx.olog_sp_label_tab = olog_sp_label_tab;
    ctx.olog_sp_label_len = olog_sp_label_len;
    ctx.seq_bufs = (const char *const *)seq_bufs_v;
    ctx.seq_offs = seq_offs;
    ctx.seq_counts = seq_counts;
    ctx.tree_prefixes = tree_prefixes;
    ctx.tree_prefix_lens = tree_prefix_lens;
    ctx.other_prefixes = other_prefixes;
    ctx.other_prefix_lens = other_prefix_lens;

    int need_orthologs = !write_hog_tree;
    int nt = n_threads < 1 ? 1 : n_threads;
#ifndef _OPENMP
    nt = 1;
#endif

    memset(out_status, 0, (size_t)n_ogs * sizeof(int32_t));
    for (int i = 0; i < n_sp; i++) {
        out_olog_bufs[i] = NULL; out_olog_lens[i] = 0;
        out_xeno_bufs[i] = NULL; out_xeno_lens[i] = 0;
    }
    for (int h = 0; h <= n_sp_int; h++) {
        out_hog_bufs[h] = NULL; out_hog_lens[h] = 0;
    }
    *out_dups_buf = NULL; *out_dups_len = 0;
    *out_suspect_buf = NULL; *out_suspect_len = 0;

    OgResult *results = (OgResult *)calloc((size_t)n_ogs, sizeof(OgResult));
    size_t no_size = (size_t)5 * (size_t)n_sp * (size_t)n_sp;
    uint64_t *t_n_ortho = need_orthologs ? (uint64_t *)calloc((size_t)nt * no_size, sizeof(uint64_t)) : NULL;
    size_t recon_dir_len = strlen(out_recon_dir);

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if(nt > 1)
#endif
    {
#ifdef _OPENMP
        int tid = (nt > 1) ? omp_get_thread_num() : 0;
#else
        int tid = 0;
#endif
        uint64_t *my_no = need_orthologs ? (t_n_ortho + (size_t)tid * no_size) : NULL;

        /* Reusable per-thread buffers */
        int32_t *head0  = (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
        int32_t *head1  = (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
        int32_t *shead0 = (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
        int32_t *shead1 = (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
        int32_t *hog_head = (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
        for (int i = 0; i < n_sp; i++) {
            head0[i] = head1[i] = shead0[i] = shead1[i] = hog_head[i] = -1;
        }
        int sl_cap = 64;
        Slice *sl_buf = (Slice *)malloc((size_t)sl_cap * sizeof(Slice));
        StrBuf fmt_buf, nw_sb, row_sb, hog_id_buf, hog_nm_buf;
        sb_init(&fmt_buf); sb_init(&nw_sb); sb_init(&row_sb);
        sb_init(&hog_id_buf); sb_init(&hog_nm_buf);
        char *recon_path = (char *)malloc(recon_dir_len + 64);

        uint64_t *ov_mask = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
        uint64_t *sp_pres = (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
        uint64_t *hm_buf  = (uint64_t *)malloc((size_t)W_int * sizeof(uint64_t));
        uint64_t *em_buf  = (uint64_t *)malloc((size_t)W_int * sizeof(uint64_t));
        int32_t  *h_stk   = (int32_t *)malloc((size_t)(n_sp_int + 4) * sizeof(int32_t));

        int32_t *hog_id_off = (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
        int32_t *hog_id_len = (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
        int32_t *hog_nm_off = (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
        int32_t *hog_nm_len = (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
        uint8_t *hog_col_has = (uint8_t *)calloc((size_t)n_sp, sizeof(uint8_t));

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
#endif
        for (int idx = 0; idx < n_ogs; idx++) {
            int32_t iog = iogs[idx];
            char og_name[24];
            int og_len = snprintf(og_name, sizeof(og_name), "OG%07d", iog);

            CTree tree;
            int has_sup = 0;
            int rc = ctree_parse_file(&tree, tree_paths[idx], 0, &has_sup);
            if (rc == 1) {
                out_status[idx] = 1; /* skip */
                continue;
            }
            if (rc != 0 || tree.root < 0 || tree.n_children[tree.root] == 0) {
                out_status[idx] = (rc == 2) ? 2 : 1;
                ctree_free(&tree);
                continue;
            }

            /* 1. Root tree */
            int fb = 0;
            int32_t root_cand = c_get_root(&tree, &ctx, &fb);
            if (fb) {
                out_status[idx] = 2;
                ctree_free(&tree);
                continue;
            }
            if (root_cand < 0) {
                out_status[idx] = 1;
                ctree_free(&tree);
                continue;
            }
            if (root_cand != tree.root) {
                ctree_set_outgroup(&tree, root_cand);
            }

            /* 2. Resolve tree */
            if (!q_no_recon) {
                c_resolve_tree(&tree, W);
            }
            if (tree.n_children[tree.root] == 0) {
                out_status[idx] = 1;
                ctree_free(&tree);
                continue;
            }

            /* 3. Preorder + Euler flat leaf array [lstart[v], lend[v]) */
            int N = tree.n;
            int32_t *preorder = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *stk      = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *euler_lf = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *lstart   = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *lend     = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *next_lf  = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *tmp_lf   = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            int32_t *misplaced_arr = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            uint8_t *is_X     = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
            uint8_t *is_susp  = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
            uint8_t *is_misp  = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
            uint8_t *node_dup = (uint8_t *)calloc((size_t)N, sizeof(uint8_t));
            int32_t *node_spn = (int32_t *)malloc((size_t)N * sizeof(int32_t));
            uint64_t *node_masks = (uint64_t *)calloc((size_t)N * (size_t)W, sizeof(uint64_t));

            int sp_top = 0, pre_len = 0, n_leaves = 0;
            stk[sp_top++] = tree.root;
            while (sp_top > 0) {
                int32_t v = stk[--sp_top];
                preorder[pre_len++] = v;
                if (tree.n_children[v] == 0) {
                    lstart[v] = n_leaves;
                    euler_lf[n_leaves++] = v;
                    lend[v] = n_leaves;
                } else {
                    for (int32_t c = tree.last_child[v]; c >= 0; c = tree.prev_sib[c]) {
                        stk[sp_top++] = c;
                    }
                }
            }
            for (int i = pre_len - 1; i >= 0; i--) {
                int32_t v = preorder[i];
                uint64_t *mv = node_masks + (size_t)v * W;
                if (tree.n_children[v] == 0) {
                    bs_set(mv, tree.leaf_sp[v]);
                    node_spn[v] = ctx.lca_table[(size_t)tree.leaf_sp[v] * n_sp + tree.leaf_sp[v]];
                } else {
                    int32_t fc = tree.first_child[v], lc = tree.last_child[v];
                    lstart[v] = lstart[fc];
                    lend[v]   = lend[lc];
                    for (int32_t c = fc; c >= 0; c = tree.next_sib[c]) {
                        bs_or_eq(mv, node_masks + (size_t)c * W, W);
                    }
                }
            }

            OgResult *res = &results[idx];
            if (need_orthologs) {
                res->olog_sp = (StrBuf *)calloc((size_t)n_sp, sizeof(StrBuf));
                for (int s = 0; s < n_sp; s++) sb_init(&res->olog_sp[s]);
            }

            /* 4. Reconcile & extract orthologs / duplications / suspect genes */
            int i_node = 1;
            int any_suspect = 0;
            tree.gt_num[tree.root] = 0;

            for (int pi = 0; pi < pre_len; pi++) {
                int32_t v = preorder[pi];
                int nch = tree.n_children[v];
                if (nch == 0) continue;
                if (v != tree.root) tree.gt_num[v] = i_node++;

                if (nch == 2) {
                    int32_t c0 = tree.first_child[v], c1 = tree.last_child[v];
                    const uint64_t *m0 = node_masks + (size_t)c0 * W;
                    const uint64_t *m1 = node_masks + (size_t)c1 * W;
                    bs_and3(ov_mask, m0, m1, W);
                    bs_or3(sp_pres, m0, m1, W);
                    int lo = bs_ctz(sp_pres, W), hi = bs_msb(sp_pres, W);
                    int32_t stn = ctx.lca_table[(size_t)lo * n_sp + hi];
                    node_spn[v] = stn;

                    int has_ov = !bs_is_zero(ov_mask, W);
                    int q_res = 0, n_misp = 0;
                    if (has_ov) {
                        q_res = c_resolve_overlap(
                            &ctx, &tree, ov_mask, m0, m1, c0, c1,
                            node_masks, euler_lf, lstart, lend,
                            misplaced_arr, &n_misp
                        );
                        if (q_res && n_misp > 0) {
                            for (int k = 0; k < n_misp; k++) {
                                is_X[misplaced_arr[k]] = 1;
                                is_misp[misplaced_arr[k]] = 1;
                            }
                        }
                    }
                    int dup = has_ov && !q_res;
                    node_dup[v] = (uint8_t)dup;
                    if (dup) {
                        if (need_orthologs) {
                            /* Serialize dup record: iog \t st_node_name \t nK \t frac \t genes0(,) \t genes1(,) \n */
                            double frac = (double)bs_popcount(ov_mask, W) / (double)ctx.sp_node_size[stn];
                            sb_append_int(&res->dups, iog); sb_putc(&res->dups, '\t');
                            sb_append_cstr(&res->dups, ctx.sp_node_names[stn]); sb_putc(&res->dups, '\t');
                            sb_putc(&res->dups, 'n'); sb_append_int(&res->dups, tree.gt_num[v]); sb_putc(&res->dups, '\t');
                            char fbuf[48];
                            int fn = snprintf(fbuf, sizeof(fbuf), "%.17g", frac);
                            sb_append(&res->dups, fbuf, (size_t)fn); sb_putc(&res->dups, '\t');
                            for (int i = lstart[c0]; i < lend[c0]; i++) {
                                if (i > lstart[c0]) sb_putc(&res->dups, ',');
                                int32_t lf = euler_lf[i];
                                sb_append(&res->dups, tree.nw_buf + tree.name_off[lf], (size_t)tree.name_len[lf]);
                            }
                            sb_putc(&res->dups, '\t');
                            for (int i = lstart[c1]; i < lend[c1]; i++) {
                                if (i > lstart[c1]) sb_putc(&res->dups, ',');
                                int32_t lf = euler_lf[i];
                                sb_append(&res->dups, tree.nw_buf + tree.name_off[lf], (size_t)tree.name_len[lf]);
                            }
                            sb_putc(&res->dups, '\n');
                        }
                    } else {
                        if (need_orthologs) {
                            emit_speciation_pair(
                                &ctx, &tree, og_name, og_len, c0, c1,
                                euler_lf, lstart, lend, is_susp, is_misp, any_suspect,
                                res, my_no, head0, head1, shead0, shead1,
                                next_lf, tmp_lf, &fmt_buf, &sl_buf, &sl_cap
                            );
                        }
                        if (n_misp > 0) {
                            any_suspect = 1;
                            for (int k = 0; k < n_misp; k++) {
                                int32_t lf = misplaced_arr[k];
                                is_misp[lf] = 0;
                                if (!is_susp[lf]) {
                                    is_susp[lf] = 1;
                                    if (need_orthologs) {
                                        sb_append(&res->suspects, tree.nw_buf + tree.name_off[lf], (size_t)tree.name_len[lf]);
                                        sb_putc(&res->suspects, '\n');
                                    }
                                }
                            }
                        }
                    }
                } else {
                    const uint64_t *all_m = node_masks + (size_t)v * W;
                    int lo = bs_ctz(all_m, W), hi = bs_msb(all_m, W);
                    int32_t stn = ctx.lca_table[(size_t)lo * n_sp + hi];
                    node_spn[v] = stn;
                    if (bs_popcount(all_m, W) == 1) {
                        node_dup[v] = 1;
                        if (need_orthologs) {
                            sb_append_int(&res->dups, iog); sb_putc(&res->dups, '\t');
                            sb_append_cstr(&res->dups, ctx.sp_node_names[stn]); sb_putc(&res->dups, '\t');
                            sb_putc(&res->dups, 'n'); sb_append_int(&res->dups, tree.gt_num[v]); sb_putc(&res->dups, '\t');
                            sb_append_cstr(&res->dups, "1.0\t");
                            for (int i = lstart[v]; i < lend[v]; i++) {
                                if (i > lstart[v]) sb_putc(&res->dups, ',');
                                int32_t lf = euler_lf[i];
                                sb_append(&res->dups, tree.nw_buf + tree.name_off[lf], (size_t)tree.name_len[lf]);
                            }
                            sb_append_cstr(&res->dups, "\t\n");
                        }
                    } else {
                        int all_dup = 1;
                        for (int32_t ca = tree.first_child[v]; ca >= 0; ca = tree.next_sib[ca]) {
                            const uint64_t *ma = node_masks + (size_t)ca * W;
                            for (int32_t cb = tree.next_sib[ca]; cb >= 0; cb = tree.next_sib[cb]) {
                                const uint64_t *mb = node_masks + (size_t)cb * W;
                                if (!bs_intersects(ma, mb, W)) {
                                    all_dup = 0;
                                    if (need_orthologs) {
                                        emit_speciation_pair(
                                            &ctx, &tree, og_name, og_len, ca, cb,
                                            euler_lf, lstart, lend, is_susp, is_misp, any_suspect,
                                            res, my_no, head0, head1, shead0, shead1,
                                            next_lf, tmp_lf, &fmt_buf, &sl_buf, &sl_cap
                                        );
                                    }
                                }
                            }
                        }
                        node_dup[v] = (uint8_t)all_dup;
                        if (all_dup && need_orthologs) {
                            sb_append_int(&res->dups, iog); sb_putc(&res->dups, '\t');
                            sb_append_cstr(&res->dups, ctx.sp_node_names[stn]); sb_putc(&res->dups, '\t');
                            sb_putc(&res->dups, 'n'); sb_append_int(&res->dups, tree.gt_num[v]); sb_putc(&res->dups, '\t');
                            sb_append_cstr(&res->dups, "1.0\t");
                            for (int i = lstart[v]; i < lend[v]; i++) {
                                if (i > lstart[v]) sb_putc(&res->dups, ',');
                                int32_t lf = euler_lf[i];
                                sb_append(&res->dups, tree.nw_buf + tree.name_off[lf], (size_t)tree.name_len[lf]);
                            }
                            sb_append_cstr(&res->dups, "\t\n");
                        }
                    }
                }
            }

            /* Sort each species' ortholog & xenolog lines for this OG! */
            if (need_orthologs) {
                for (int s = 0; s < n_sp; s++) sort_lines_inplace(&res->olog_sp[s]);
                if (res->xeno_sp) {
                    for (int s = 0; s < n_sp; s++) sort_lines_inplace(&res->xeno_sp[s]);
                }
            }

            /* 5. HOG extraction (mark_dups_below + write_clade_v2) */
            uint64_t *dups_below = (uint64_t *)calloc((size_t)N * (size_t)W_int, sizeof(uint64_t));
            uint64_t *done_mask  = (uint64_t *)calloc((size_t)N * (size_t)W_int, sizeof(uint64_t));

            for (int pi = pre_len - 1; pi >= 0; pi--) {
                int32_t v = preorder[pi];
                int nch = tree.n_children[v];
                if (nch == 0) continue;
                int32_t dup_lvl = -1;
                int q_evid = 0;
                if (node_dup[v]) {
                    int32_t first = tree.first_child[v];
                    int32_t first_m = node_spn[first];
                    int32_t c = tree.next_sib[first];
                    while (c >= 0 && node_spn[c] == first_m) c = tree.next_sib[c];
                    if (c < 0 && nch > 1) {
                        dup_lvl = first_m;
                        q_evid = 1;
                    } else {
                        dup_lvl = c_evidenced_dup_level(&ctx, &tree, first, node_spn);
                        if (dup_lvl < 0) node_dup[v] = 0;
                        else q_evid = 1;
                    }
                }
                uint64_t *dm = dups_below + (size_t)v * W_int;
                for (int32_t c = tree.first_child[v]; c >= 0; c = tree.next_sib[c]) {
                    if (tree.n_children[c] > 0) bs_or_eq(dm, dups_below + (size_t)c * W_int, W_int);
                }
                if (node_dup[v] && q_evid && dup_lvl >= 0) {
                    int dl_idx = ctx.sp_node_int_idx[dup_lvl];
                    if (dl_idx >= 0) bs_set(dm, dl_idx);
                }
            }

            for (int pi = 0; pi < pre_len; pi++) {
                int32_t v = preorder[pi];
                int nch = tree.n_children[v];
                if (nch == 0) continue;

                int32_t spn = node_spn[v];
                int sp_int = ctx.sp_node_int_idx[spn];

                if (q_split_para && node_dup[v] && nch == 2 &&
                    node_spn[tree.first_child[v]] == node_spn[tree.last_child[v]]) {
                    if (sp_int >= 0) bs_zero(hm_buf, W_int);
                    else bs_copy(hm_buf, ctx.sp_above_mask + (size_t)spn * W_int, W_int);
                } else {
                    bs_copy(hm_buf, ctx.sp_above_mask + (size_t)spn * W_int, W_int);
                }

                const uint64_t *dm = dups_below + (size_t)v * W_int;
                if (sp_int >= 0 && !bs_test(dm, sp_int)) {
                    const uint64_t *subm = ctx.sp_subtree_int_mask + (size_t)sp_int * W_int;
                    if (!bs_intersects(dm, subm, W_int)) {
                        bs_or_eq(hm_buf, subm, W_int);
                    } else {
                        int hs = 0;
                        h_stk[hs++] = sp_int;
                        while (hs > 0) {
                            int u = h_stk[--hs];
                            bs_set(hm_buf, u);
                            int c0 = ctx.sp_int_child_off[u], c1 = ctx.sp_int_child_off[u + 1];
                            for (int ci = c0; ci < c1; ci++) {
                                int ch_u = ctx.sp_int_children[ci];
                                if (!bs_test(dm, ch_u)) h_stk[hs++] = ch_u;
                            }
                        }
                    }
                }

                uint64_t *dn = done_mask + (size_t)v * W_int;
                if (v != tree.root) {
                    const uint64_t *pd = done_mask + (size_t)tree.parent[v] * W_int;
                    bs_andnot_eq(hm_buf, pd, W_int);
                    bs_or3(dn, pd, hm_buf, W_int);
                } else {
                    bs_copy(dn, hm_buf, W_int);
                }

                bs_and3(em_buf, hm_buf, ctx.sp_writable_mask, W_int);
                if (bs_is_zero(em_buf, W_int)) continue;

                /* Group non-X descendant leaves by HOG column (0..n_sp-1) */
                int ls = lstart[v], le = lend[v];
                int n_cols_hit = 0;
                int32_t hit_cols_small[256];
                int32_t *hit_cols = (n_sp <= 256) ? hit_cols_small : (int32_t *)malloc((size_t)n_sp * sizeof(int32_t));
                for (int i = le - 1; i >= ls; i--) {
                    int32_t lf = euler_lf[i];
                    if (is_X[lf]) continue;
                    int col = ctx.sp_dfs_to_hog_col[tree.leaf_sp[lf]];
                    if (!hog_col_has[col]) {
                        hog_col_has[col] = 1;
                        hit_cols[n_cols_hit++] = col;
                    }
                    next_lf[i] = hog_head[col];
                    hog_head[col] = i;
                }
                if (n_cols_hit == 0) {
                    if (n_sp > 256) free(hit_cols);
                    continue;
                }

                /* Pre-format ID cells & lazily format name cells */
                sb_clear(&hog_id_buf);
                sb_clear(&hog_nm_buf);
                int names_ready = 0;
                for (int k = 0; k < n_cols_hit; k++) {
                    int col = hit_cols[k];
                    hog_id_off[col] = (int32_t)hog_id_buf.len;
                    int first = 1;
                    for (int p = hog_head[col]; p >= 0; p = next_lf[p]) {
                        if (!first) sb_append(&hog_id_buf, ", ", 2);
                        first = 0;
                        int32_t lf = euler_lf[p];
                        sb_append(&hog_id_buf, tree.nw_buf + tree.name_off[lf], (size_t)tree.name_len[lf]);
                    }
                    hog_id_len[col] = (int32_t)hog_id_buf.len - hog_id_off[col];
                }

                /* Iterate set bits in em_buf */
                for (int wi = 0; wi < W_int; wi++) {
                    uint64_t word = em_buf[wi];
                    while (word) {
                        int b = __builtin_ctzll(word);
                        word &= word - 1;
                        int h_idx = (wi << 6) + b;
                        int q_names = ctx.sp_write_named[h_idx];
                        int q_ids   = (h_idx == ctx.n0_int_idx && ctx.write_n0_ids);
                        if (!q_names && !q_ids) continue;

                        int bc0 = ctx.sp_below_col_off[h_idx];
                        int bc1 = ctx.sp_below_col_off[h_idx + 1];
                        int any_col = 0;
                        for (int ci = bc0; ci < bc1; ci++) {
                            if (hog_col_has[ctx.sp_below_cols[ci]]) { any_col = 1; break; }
                        }
                        if (!any_col) continue;

                        if (q_names && !names_ready) {
                            names_ready = 1;
                            for (int k = 0; k < n_cols_hit; k++) {
                                int col = hit_cols[k];
                                int cnt = 0;
                                for (int p = hog_head[col]; p >= 0; p = next_lf[p]) tmp_lf[cnt++] = euler_lf[p];
                                format_sorted_gene_names(&ctx, &tree, tmp_lf, cnt, 0, &hog_nm_buf, &hog_nm_off[col], &hog_nm_len[col], &sl_buf, &sl_cap);
                            }
                        }

                        if (q_names) {
                            sb_clear(&row_sb);
                            sb_append(&row_sb, og_name, (size_t)og_len);
                            sb_putc(&row_sb, '\t');
                            sb_putc(&row_sb, 'n');
                            sb_append_int(&row_sb, tree.gt_num[v]);
                            /* Mark which columns are below h_idx and present */
                            int bc_p = bc0;
                            for (int col = 0; col < n_sp; col++) {
                                sb_putc(&row_sb, '\t');
                                while (bc_p < bc1 && ctx.sp_below_cols[bc_p] < col) bc_p++;
                                if (bc_p < bc1 && ctx.sp_below_cols[bc_p] == col && hog_col_has[col]) {
                                    sb_append(&row_sb, hog_nm_buf.data + hog_nm_off[col], (size_t)hog_nm_len[col]);
                                }
                            }
                            sb_putc(&row_sb, '\n');
                            ogres_add_hog(res, h_idx, row_sb.data, (int32_t)row_sb.len);
                        }
                        if (q_ids) {
                            sb_clear(&row_sb);
                            sb_append(&row_sb, og_name, (size_t)og_len);
                            sb_putc(&row_sb, '\t');
                            sb_putc(&row_sb, 'n');
                            sb_append_int(&row_sb, tree.gt_num[v]);
                            int bc_p = bc0;
                            for (int col = 0; col < n_sp; col++) {
                                sb_putc(&row_sb, '\t');
                                while (bc_p < bc1 && ctx.sp_below_cols[bc_p] < col) bc_p++;
                                if (bc_p < bc1 && ctx.sp_below_cols[bc_p] == col && hog_col_has[col]) {
                                    sb_append(&row_sb, hog_id_buf.data + hog_id_off[col], (size_t)hog_id_len[col]);
                                }
                            }
                            sb_putc(&row_sb, '\n');
                            ogres_add_hog(res, n_sp_int, row_sb.data, (int32_t)row_sb.len);
                        }
                    }
                }

                for (int k = 0; k < n_cols_hit; k++) {
                    int col = hit_cols[k];
                    hog_col_has[col] = 0;
                    hog_head[col] = -1;
                }
                if (n_sp > 256) free(hit_cols);
            }

            /* 6. Write resolved gene tree directly to disk */
            snprintf(recon_path, recon_dir_len + 64, "%sOG%07d.txt", out_recon_dir, iog);
            out_status[idx] = c_write_resolved_tree(&tree, &ctx, recon_path, write_hog_tree, &nw_sb, compensated_sum);

            free(dups_below); free(done_mask);
            free(preorder); free(stk); free(euler_lf); free(lstart); free(lend);
            free(next_lf); free(tmp_lf); free(misplaced_arr);
            free(is_X); free(is_susp); free(is_misp); free(node_dup); free(node_spn);
            free(node_masks);
            ctree_free(&tree);
        }

        free(head0); free(head1); free(shead0); free(shead1); free(hog_head);
        free(sl_buf); sb_free(&fmt_buf); sb_free(&nw_sb); sb_free(&row_sb);
        sb_free(&hog_id_buf); sb_free(&hog_nm_buf); free(recon_path);
        free(ov_mask); free(sp_pres); free(hm_buf); free(em_buf); free(h_stk);
        free(hog_id_off); free(hog_id_len); free(hog_nm_off); free(hog_nm_len);
        free(hog_col_has);
    }

    /* Reduce thread-local NOrthoSp into out_n_ortho */
    if (need_orthologs) {
        for (int t_i = 0; t_i < nt; t_i++) {
            const uint64_t *src = t_n_ortho + (size_t)t_i * no_size;
            for (size_t k = 0; k < no_size; k++) out_n_ortho[k] += src[k];
        }
        free(t_n_ortho);
    }

    /* Merge per-OG outputs in EXACT deterministic OG order 0..n_ogs-1 */
    /* If ANY OG fell back, we still pack only non-fallback OGs (caller handles fallback cleanly) */
    if (need_orthologs) {
        /* 1. Orthologs per species */
        for (int s = 0; s < n_sp; s++) {
            size_t tot = 0;
            for (int idx = 0; idx < n_ogs; idx++) {
                if (out_status[idx] == 0 && results[idx].olog_sp) tot += results[idx].olog_sp[s].len;
            }
            if (tot > 0) {
                char *buf = (char *)malloc(tot);
                size_t pos = 0;
                for (int idx = 0; idx < n_ogs; idx++) {
                    if (out_status[idx] == 0 && results[idx].olog_sp && results[idx].olog_sp[s].len > 0) {
                        memcpy(buf + pos, results[idx].olog_sp[s].data, results[idx].olog_sp[s].len);
                        pos += results[idx].olog_sp[s].len;
                        sb_free(&results[idx].olog_sp[s]);
                    }
                }
                out_olog_bufs[s] = buf;
                out_olog_lens[s] = tot;
            }
        }
        /* 2. Xenologs per species */
        for (int s = 0; s < n_sp; s++) {
            size_t tot = 0;
            for (int idx = 0; idx < n_ogs; idx++) {
                if (out_status[idx] == 0 && results[idx].xeno_sp) tot += results[idx].xeno_sp[s].len;
            }
            if (tot > 0) {
                char *buf = (char *)malloc(tot);
                size_t pos = 0;
                for (int idx = 0; idx < n_ogs; idx++) {
                    if (out_status[idx] == 0 && results[idx].xeno_sp && results[idx].xeno_sp[s].len > 0) {
                        memcpy(buf + pos, results[idx].xeno_sp[s].data, results[idx].xeno_sp[s].len);
                        pos += results[idx].xeno_sp[s].len;
                        sb_free(&results[idx].xeno_sp[s]);
                    }
                }
                out_xeno_bufs[s] = buf;
                out_xeno_lens[s] = tot;
            }
        }
        /* 3. Duplications & suspect genes */
        size_t tot_d = 0, tot_s = 0;
        for (int idx = 0; idx < n_ogs; idx++) {
            if (out_status[idx] == 0) {
                tot_d += results[idx].dups.len;
                tot_s += results[idx].suspects.len;
            }
        }
        if (tot_d > 0) {
            char *db = (char *)malloc(tot_d);
            size_t pos = 0;
            for (int idx = 0; idx < n_ogs; idx++) {
                if (out_status[idx] == 0 && results[idx].dups.len > 0) {
                    memcpy(db + pos, results[idx].dups.data, results[idx].dups.len);
                    pos += results[idx].dups.len;
                    sb_free(&results[idx].dups);
                }
            }
            *out_dups_buf = db; *out_dups_len = tot_d;
        }
        if (tot_s > 0) {
            char *sb_s = (char *)malloc(tot_s);
            size_t pos = 0;
            for (int idx = 0; idx < n_ogs; idx++) {
                if (out_status[idx] == 0 && results[idx].suspects.len > 0) {
                    memcpy(sb_s + pos, results[idx].suspects.data, results[idx].suspects.len);
                    pos += results[idx].suspects.len;
                }
            }
            *out_suspect_buf = sb_s; *out_suspect_len = tot_s;
        }
    }

    /* 4. HOGs per level (0..n_sp_int-1 = named levels, n_sp_int = N0.ids) */
    int n_levels = n_sp_int + 1;
    StrBuf *hog_out = (StrBuf *)calloc((size_t)n_levels, sizeof(StrBuf));
    for (int h = 0; h < n_levels; h++) sb_init(&hog_out[h]);

    char id_prefix[48];
    for (int idx = 0; idx < n_ogs; idx++) {
        if (out_status[idx] != 0) continue;
        OgResult *r = &results[idx];
        if (r->hog_n == 0) continue;
        /* Count N0 rows in this OG so N0.ids matches N0 numbering if both exist */
        int64_t n0_base = hog_start_idx[n0_int_idx];
        int n0_named_cnt = 0;
        for (int k = 0; k < r->hog_n; k++) {
            int h = r->hog_level[k];
            if (h == n_sp_int) continue; /* handle N0.ids right after */
            int64_t hid = hog_start_idx[h]++;
            if (h == n0_int_idx) n0_named_cnt++;
            int plen = snprintf(id_prefix, sizeof(id_prefix), "%s.HOG%07lld\t", sp_int_names[h], (long long)hid);
            sb_append(&hog_out[h], id_prefix, (size_t)plen);
            sb_append(&hog_out[h], r->hog_blob.data + r->hog_off[k], (size_t)r->hog_len[k]);
        }
        int n0_ids_seen = 0;
        for (int k = 0; k < r->hog_n; k++) {
            int h = r->hog_level[k];
            if (h != n_sp_int) continue;
            int64_t hid = (n0_named_cnt > 0) ? (n0_base + n0_ids_seen) : (hog_start_idx[n0_int_idx]++);
            n0_ids_seen++;
            int plen = snprintf(id_prefix, sizeof(id_prefix), "N0.HOG%07lld\t", (long long)hid);
            sb_append(&hog_out[n_sp_int], id_prefix, (size_t)plen);
            sb_append(&hog_out[n_sp_int], r->hog_blob.data + r->hog_off[k], (size_t)r->hog_len[k]);
        }
    }
    for (int h = 0; h < n_levels; h++) {
        if (hog_out[h].len > 0) {
            out_hog_bufs[h] = hog_out[h].data;
            out_hog_lens[h] = hog_out[h].len;
        } else {
            sb_free(&hog_out[h]);
        }
    }
    free(hog_out);

    for (int idx = 0; idx < n_ogs; idx++) ogres_free(&results[idx], n_sp);
    free(results);
    return 0;
}

/* =========================================================================
 * 6. Kernel 4: `of_write_og_fastas_batch` — C99 + OpenMP Orthogroup FASTA Writer
 * ========================================================================= */

OF_EXPORT int of_write_og_fastas_batch(
    int n_files,
    const char **sp_fa_paths,
    const int32_t *file_sp_ids,
    int sp_id_max,
    const int32_t *sp_id_to_slot,
    int has_names,
    void **seq_bufs_v,
    const int64_t **seq_offs,
    const int32_t *seq_counts,
    const char **prefixes,
    const int32_t *prefix_lens,
    int n_ogs,
    const char **og_out_paths,
    const int32_t *og_gene_off,
    const int32_t *og_gene_sp,
    const int32_t *og_gene_seq,
    int n_threads
) {
    const char *const *seq_bufs = (const char *const *)seq_bufs_v;
    int nt = n_threads < 1 ? 1 : n_threads;
#ifndef _OPENMP
    nt = 1;
#endif

    /* Compute max seq index per slot so we can index FASTA bodies in O(1) */
    int32_t *slot_max_seq = (int32_t *)calloc((size_t)n_files, sizeof(int32_t));
    int total_genes = og_gene_off[n_ogs];
    for (int i = 0; i < total_genes; i++) {
        int sp = og_gene_sp[i];
        int sq = og_gene_seq[i];
        if (sp >= 0 && sp <= sp_id_max) {
            int sl = sp_id_to_slot[sp];
            if (sl >= 0 && sq + 1 > slot_max_seq[sl]) slot_max_seq[sl] = sq + 1;
        }
    }

    char **fa_bufs = (char **)calloc((size_t)n_files, sizeof(char *));
    size_t *fa_lens = (size_t *)calloc((size_t)n_files, sizeof(size_t));
    size_t **body_off = (size_t **)calloc((size_t)n_files, sizeof(size_t *));
    int32_t **body_len = (int32_t **)calloc((size_t)n_files, sizeof(int32_t *));

    /* Complete every input before opening any output. */
    int any_err = 0;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1) if(nt > 1) reduction(min:any_err)
#endif
    for (int sl = 0; sl < n_files; sl++) {
        int mseq = slot_max_seq[sl];

        size_t flen = 0;
        char *raw = slurp_file(sp_fa_paths[sl], &flen);
        if (!raw) {
            int rc = -(errno ? errno : EIO);
            if (rc < any_err) any_err = rc;
            continue;
        }
        if (!flen || mseq <= 0) {
            free(raw);
            continue;
        }
        /* Strip \r if present (CRLF -> LF) */
        size_t wpos = 0;
        int has_cr = 0;
        for (size_t i = 0; i < flen; i++) {
            if (raw[i] == '\r') { has_cr = 1; break; }
        }
        if (has_cr) {
            for (size_t i = 0; i < flen; i++) {
                if (raw[i] != '\r') raw[wpos++] = raw[i];
            }
            flen = wpos;
        }
        fa_bufs[sl] = raw;
        fa_lens[sl] = flen;
        size_t *boff = (size_t *)calloc((size_t)mseq, sizeof(size_t));
        int32_t *blen = (int32_t *)malloc((size_t)mseq * sizeof(int32_t));
        for (int k = 0; k < mseq; k++) blen[k] = -1;
        body_off[sl] = boff;
        body_len[sl] = blen;

        int expected_sp = file_sp_ids[sl];
        size_t pos = 0;
        /* Advance to first '>' */
        while (pos < flen && raw[pos] != '>') {
            while (pos < flen && raw[pos] != '\n') pos++;
            if (pos < flen) pos++;
        }
        while (pos < flen) {
            /* raw[pos] == '>' */
            size_t h_start = pos + 1;
            size_t p = h_start;
            while (p < flen && raw[p] != '\n') p++;
            size_t h_end = p;
            while (h_end > h_start && (raw[h_end - 1] == ' ' || raw[h_end - 1] == '\t')) h_end--;
            size_t b_start = (p < flen) ? (p + 1) : flen;

            /* Find next "\n>" or EOF */
            size_t b_end = b_start;
            while (b_end < flen) {
                if (raw[b_end] == '>' && (b_end == 0 || raw[b_end - 1] == '\n')) break;
                const char *nl = (const char *)memchr(raw + b_end, '\n', flen - b_end);
                if (!nl) { b_end = flen; break; }
                b_end = (size_t)(nl - raw) + 1;
            }
            int sp_v = -1, sq_v = -1;
            if (parse_sp_seq(raw + h_start, (int)(h_end - h_start), &sp_v, &sq_v)) {
                if (sp_v == expected_sp && sq_v >= 0 && sq_v < mseq) {
                    boff[sq_v] = b_start;
                    blen[sq_v] = (int32_t)(b_end - b_start);
                }
            }
            pos = b_end;
        }
    }

    if (any_err) goto cleanup_fastas;
    /* Step 2: Write all OG FASTA files in parallel */
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if(nt > 1) reduction(min:any_err)
#endif
    {
        StrBuf sb;
        sb_init(&sb);
        char id_tmp[32];

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 64)
#endif
        for (int k = 0; k < n_ogs; k++) {
            sb_clear(&sb);
            int g0 = og_gene_off[k], g1 = og_gene_off[k + 1];
            for (int gi = g0; gi < g1; gi++) {
                int sp = og_gene_sp[gi];
                int sq = og_gene_seq[gi];
                if (sp < 0 || sp > sp_id_max) continue;
                int sl = sp_id_to_slot[sp];
                if (sl < 0 || !body_len[sl] || sq < 0 || sq >= slot_max_seq[sl]) continue;
                int32_t bl = body_len[sl][sq];
                if (bl < 0) continue;
                sb_putc(&sb, '>');
                if (has_names && seq_bufs && seq_offs && sq < seq_counts[sl]) {
                    if (prefix_lens && prefix_lens[sl] > 0) {
                        sb_append(&sb, prefixes[sl], (size_t)prefix_lens[sl]);
                    }
                    int64_t s0 = seq_offs[sl][sq], s1 = seq_offs[sl][sq + 1];
                    sb_append(&sb, seq_bufs[sl] + s0, (size_t)(s1 - s0));
                } else {
                    int n = snprintf(id_tmp, sizeof(id_tmp), "%d_%d", sp, sq);
                    sb_append(&sb, id_tmp, (size_t)n);
                }
                sb_putc(&sb, '\n');
                if (bl > 0) sb_append(&sb, fa_bufs[sl] + body_off[sl][sq], (size_t)bl);
            }
            int rc = write_output(og_out_paths[k], &sb);
            if (rc < any_err) any_err = rc;
        }
        sb_free(&sb);
    }

cleanup_fastas:
    for (int sl = 0; sl < n_files; sl++) {
        free(fa_bufs[sl]);
        free(body_off[sl]);
        free(body_len[sl]);
    }
    free(fa_bufs); free(fa_lens); free(body_off); free(body_len); free(slot_max_seq);
    return any_err;
}
