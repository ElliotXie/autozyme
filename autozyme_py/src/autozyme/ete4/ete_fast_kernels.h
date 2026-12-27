/*
 * ete_fast_kernels.h — Header-only C99 bitset & tree-distance kernels for ETE 4:
 *   1. `ete_fast_distance_matrix_core`: O(M^2) postorder L1-resident C distance
 *      matrix preserving exact IEEE-754 floating-point addition order (0-ULP)
 *      with `sub_up` + `sub_down`, topological `PyLong` LUT, and symmetric cell sharing.
 *   2. `ete_fast_rf_compare_core`: O(N * ceil(K/64)) postorder bitset clade &
 *      unrooted bipartition engine computing `(rf_raw, max_parts)` in pure C
 *      integer arithmetic before materializing only the needed unique interned
 *      Python tuples (eliminating all O(N^2) Python `tuplehash` set `^`/`-`/`&` passes).
 *   3. `ete_fast_topology_id_core`: O(N * ceil(N/64)) postorder bitset `qsort` +
 *      `FULL_CSV` run-length bitset slicer + zero-copy `memoryview` MD5 streamer.
 */

#ifndef ETE_FAST_KERNELS_H
#define ETE_FAST_KERNELS_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#include <intrin.h>
static inline int ete_ctz64(uint64_t x) {
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (int)idx;
}
static inline int ete_popcnt64(uint64_t x) {
    return (int)__popcnt64(x);
}
#else
static inline int ete_ctz64(uint64_t x) {
    return __builtin_ctzll(x);
}
static inline int ete_popcnt64(uint64_t x) {
    return __builtin_popcountll(x);
}
#endif

static inline int ete_bits_popcnt(const uint64_t *b, int n_words) {
    int c = 0;
    for (int w = 0; w < n_words; w++) {
        if (b[w]) c += ete_popcnt64(b[w]);
    }
    return c;
}

static inline int ete_bits_all_zero(const uint64_t *b, int n_words) {
    for (int w = 0; w < n_words; w++) {
        if (b[w] != 0ULL) return 0;
    }
    return 1;
}

static inline uint64_t ete_hash_words(const uint64_t *w, int n_words) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n_words; i++) {
        uint64_t k = w[i];
        k ^= k >> 30;
        k *= 0xbf58476d1ce4e5b9ULL;
        k ^= k >> 27;
        k *= 0x94d049bb133111ebULL;
        k ^= k >> 31;
        h ^= k;
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static PyObject *ete_tuple_from_bits(
    const uint64_t *bits,
    int n_words,
    int cnt,
    PyObject *sorted_common
) {
    PyObject *tup = PyTuple_New((Py_ssize_t)cnt);
    if (!tup) return NULL;
    Py_ssize_t pos = 0;
    for (int w = 0; w < n_words; w++) {
        uint64_t word = bits[w];
        int base = w << 6;
        while (word) {
            int bit = ete_ctz64(word);
            PyObject *item = PyList_GET_ITEM(sorted_common, base + bit);
            Py_INCREF(item);
            PyTuple_SET_ITEM(tup, pos++, item);
            word &= (word - 1ULL);
        }
    }
    return tup;
}

#define ETE_FL_E1 1u
#define ETE_FL_D1 2u
#define ETE_FL_E2 4u
#define ETE_FL_D2 8u

typedef struct {
    int cap;
    int mask;
    int n_words;
    uint64_t *hashes;   /* [cap], 0 = empty */
    uint64_t *keys;     /* [cap * n_words] (canonical first_b or bu) */
    uint8_t *flags;     /* [cap], bitmask of ETE_FL_* */
    int32_t *pops;      /* [cap], popcnt of keys[slot] */
    PyObject **vals;    /* [cap], lazily materialized owned PyTuple* */
} ete_bmap_t;

static int ete_bmap_init(ete_bmap_t *m, int expected_items, int n_words) {
    int cap = 64;
    while (cap < expected_items * 4) cap <<= 1;
    m->cap = cap;
    m->mask = cap - 1;
    m->n_words = n_words;
    m->hashes = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
    m->keys = (uint64_t *)calloc((size_t)cap * (size_t)n_words, sizeof(uint64_t));
    m->flags = (uint8_t *)calloc((size_t)cap, sizeof(uint8_t));
    m->pops = (int32_t *)calloc((size_t)cap, sizeof(int32_t));
    m->vals = (PyObject **)calloc((size_t)cap, sizeof(PyObject *));
    if (!m->hashes || !m->keys || !m->flags || !m->pops || !m->vals) {
        free(m->hashes); free(m->keys); free(m->flags); free(m->pops); free(m->vals);
        memset(m, 0, sizeof(*m));
        PyErr_NoMemory();
        return -1;
    }
    return 0;
}

static void ete_bmap_free(ete_bmap_t *m) {
    if (m->vals) {
        for (int i = 0; i < m->cap; i++) {
            Py_XDECREF(m->vals[i]);
        }
    }
    free(m->hashes);
    free(m->keys);
    free(m->flags);
    free(m->pops);
    free(m->vals);
    memset(m, 0, sizeof(*m));
}

static int ete_bmap_find_or_insert_slot(ete_bmap_t *m, const uint64_t *bits) {
    const int nw = m->n_words;
    uint64_t h = ete_hash_words(bits, nw);
    int slot = (int)(h & (uint64_t)m->mask);
    const size_t nbytes = (size_t)nw * sizeof(uint64_t);
    for (;;) {
        uint64_t sh = m->hashes[slot];
        if (sh == 0ULL) {
            m->hashes[slot] = h;
            memcpy(m->keys + (size_t)slot * (size_t)nw, bits, nbytes);
            m->pops[slot] = ete_bits_popcnt(bits, nw);
            return slot;
        }
        if (sh == h && memcmp(m->keys + (size_t)slot * (size_t)nw, bits, nbytes) == 0) {
            return slot;
        }
        slot = (slot + 1) & m->mask;
    }
}

static PyObject *ete_bmap_get_or_make_1tuple(
    ete_bmap_t *m,
    const uint64_t *bits,
    PyObject *sorted_common
) {
    int slot = ete_bmap_find_or_insert_slot(m, bits);
    if (!m->vals[slot]) {
        m->vals[slot] = ete_tuple_from_bits(bits, m->n_words, m->pops[slot], sorted_common);
    }
    return m->vals[slot];
}

typedef struct {
    int cap;
    int mask;
    int n_words;
    uint64_t *hashes;
    uint64_t *keys;
    uint8_t *is_none;
    double *sup;
} ete_smap_t;

static int ete_smap_init(ete_smap_t *m, int expected_items, int n_words) {
    int cap = 64;
    while (cap < expected_items * 4) cap <<= 1;
    m->cap = cap;
    m->mask = cap - 1;
    m->n_words = n_words;
    m->hashes = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
    m->keys = (uint64_t *)calloc((size_t)cap * (size_t)n_words, sizeof(uint64_t));
    m->is_none = (uint8_t *)calloc((size_t)cap, sizeof(uint8_t));
    m->sup = (double *)calloc((size_t)cap, sizeof(double));
    if (!m->hashes || !m->keys || !m->is_none || !m->sup) {
        free(m->hashes); free(m->keys); free(m->is_none); free(m->sup);
        memset(m, 0, sizeof(*m));
        PyErr_NoMemory();
        return -1;
    }
    return 0;
}

static void ete_smap_free(ete_smap_t *m) {
    free(m->hashes);
    free(m->keys);
    free(m->is_none);
    free(m->sup);
    memset(m, 0, sizeof(*m));
}

static void ete_smap_put(ete_smap_t *m, const uint64_t *bits, uint8_t is_none, double sup) {
    const int nw = m->n_words;
    uint64_t h = ete_hash_words(bits, nw);
    int slot = (int)(h & (uint64_t)m->mask);
    const size_t nbytes = (size_t)nw * sizeof(uint64_t);
    for (;;) {
        uint64_t sh = m->hashes[slot];
        if (sh == 0ULL) {
            m->hashes[slot] = h;
            memcpy(m->keys + (size_t)slot * (size_t)nw, bits, nbytes);
            m->is_none[slot] = is_none;
            m->sup[slot] = sup;
            return;
        }
        if (sh == h && memcmp(m->keys + (size_t)slot * (size_t)nw, bits, nbytes) == 0) {
            m->is_none[slot] = is_none;
            m->sup[slot] = sup;
            return;
        }
        slot = (slot + 1) & m->mask;
    }
}

static int ete_smap_get(const ete_smap_t *m, const uint64_t *bits, uint8_t *out_none, double *out_sup) {
    const int nw = m->n_words;
    uint64_t h = ete_hash_words(bits, nw);
    int slot = (int)(h & (uint64_t)m->mask);
    const size_t nbytes = (size_t)nw * sizeof(uint64_t);
    for (;;) {
        uint64_t sh = m->hashes[slot];
        if (sh == 0ULL) return 0;
        if (sh == h && memcmp(m->keys + (size_t)slot * (size_t)nw, bits, nbytes) == 0) {
            *out_none = m->is_none[slot];
            *out_sup = m->sup[slot];
            return 1;
        }
        slot = (slot + 1) & m->mask;
    }
}

static PyObject *ete_fast_distance_matrix_core(
    int V,
    int M,
    const int32_t *child_off,
    const int32_t *child_idx,
    const int32_t *leaf_slot,
    const double *edge_d,
    int topological,
    int squared
) {
    if (M == 0) {
        return PyList_New(0);
    }

    int32_t *start = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    int32_t *end = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    if (!start || !end) {
        free(start); free(end);
        return PyErr_NoMemory();
    }

    for (int u = 0; u < V; u++) {
        int ls = leaf_slot[u];
        if (ls >= 0) {
            start[u] = ls;
            end[u] = ls + 1;
        } else {
            int s_min = M, e_max = 0;
            int cb = child_off[u], ce = child_off[u + 1];
            for (int k = cb; k < ce; k++) {
                int c = child_idx[k];
                if (end[c] > start[c]) {
                    if (start[c] < s_min) s_min = start[c];
                    if (end[c] > e_max) e_max = end[c];
                }
            }
            if (s_min < e_max) {
                start[u] = s_min;
                end[u] = e_max;
            } else {
                start[u] = 0;
                end[u] = 0;
            }
        }
    }

    size_t m2 = (size_t)M * (size_t)M;
    PyObject *mat = NULL;

    if (topological) {
        int64_t *D = (int64_t *)calloc(m2, sizeof(int64_t));
        int64_t *sub_d = (int64_t *)calloc((size_t)M, sizeof(int64_t));
        if (!D || !sub_d) {
            free(start); free(end); free(D); free(sub_d);
            return PyErr_NoMemory();
        }
        int64_t max_d = 0;
        for (int u = 0; u < V; u++) {
            int cb = child_off[u], ce = child_off[u + 1];
            if (ce - cb >= 2) {
                for (int a = cb; a < ce; a++) {
                    int ca = child_idx[a];
                    int sa = start[ca], ea = end[ca];
                    if (sa >= ea) continue;
                    for (int b = a + 1; b < ce; b++) {
                        int cb_node = child_idx[b];
                        int sb = start[cb_node], eb = end[cb_node];
                        if (sb >= eb) continue;
                        for (int i = sa; i < ea; i++) {
                            int64_t d_ch = sub_d[i] + 2;
                            int64_t *row_i = D + (size_t)i * (size_t)M;
                            for (int j = sb; j < eb; j++) {
                                int64_t val = d_ch + sub_d[j];
                                row_i[j] = val;
                                if (val > max_d) max_d = val;
                            }
                        }
                    }
                }
            }
            for (int a = cb; a < ce; a++) {
                int ca = child_idx[a];
                int sa = start[ca], ea = end[ca];
                for (int i = sa; i < ea; i++) {
                    sub_d[i] += 1;
                }
            }
        }
        free(sub_d);
        free(start);
        free(end);

        int lut_cap = (max_d < 65536) ? (int)(max_d + 1) : 0;
        PyObject **int_lut = NULL;
        if (lut_cap > 0) {
            int_lut = (PyObject **)calloc((size_t)lut_cap, sizeof(PyObject *));
            if (int_lut) {
                for (int k = 0; k < lut_cap; k++) {
                    int_lut[k] = PyLong_FromLong((long)k);
                    if (!int_lut[k]) {
                        for (int j = 0; j < k; j++) Py_DECREF(int_lut[j]);
                        free(int_lut);
                        free(D);
                        return NULL;
                    }
                }
            }
        }

        mat = PyList_New(M);
        if (!mat) {
            if (int_lut) { for (int k = 0; k < lut_cap; k++) Py_DECREF(int_lut[k]); free(int_lut); }
            free(D);
            return NULL;
        }
        if (!squared) {
            for (int i = 0; i < M; i++) {
                int rlen = M - 1 - i;
                PyObject *row = PyList_New(rlen);
                if (!row) {
                    if (int_lut) { for (int k = 0; k < lut_cap; k++) Py_DECREF(int_lut[k]); free(int_lut); }
                    free(D); Py_DECREF(mat); return NULL;
                }
                const int64_t *row_i = D + (size_t)i * (size_t)M;
                for (int j = i + 1; j < M; j++) {
                    int64_t dv = row_i[j];
                    PyObject *v;
                    if (int_lut && dv >= 0 && dv < lut_cap) {
                        v = int_lut[dv];
                        Py_INCREF(v);
                    } else {
                        v = PyLong_FromLongLong((long long)dv);
                        if (!v) {
                            if (int_lut) { for (int k = 0; k < lut_cap; k++) Py_DECREF(int_lut[k]); free(int_lut); }
                            free(D); Py_DECREF(row); Py_DECREF(mat); return NULL;
                        }
                    }
                    PyList_SET_ITEM(row, j - i - 1, v);
                }
                PyList_SET_ITEM(mat, i, row);
            }
        } else {
            for (int i = 0; i < M; i++) {
                PyObject *row = PyList_New(M);
                if (!row) {
                    if (int_lut) { for (int k = 0; k < lut_cap; k++) Py_DECREF(int_lut[k]); free(int_lut); }
                    free(D); Py_DECREF(mat); return NULL;
                }
                PyList_SET_ITEM(mat, i, row);
            }
            PyObject *zero_obj = int_lut ? int_lut[0] : PyLong_FromLong(0);
            if (!zero_obj) { free(D); Py_DECREF(mat); return NULL; }
            if (int_lut) Py_INCREF(zero_obj);
            for (int i = 0; i < M; i++) {
                PyObject *row_i_obj = PyList_GET_ITEM(mat, i);
                Py_INCREF(zero_obj);
                PyList_SET_ITEM(row_i_obj, i, zero_obj);
                const int64_t *row_i = D + (size_t)i * (size_t)M;
                for (int j = i + 1; j < M; j++) {
                    int64_t dv = row_i[j];
                    PyObject *v;
                    if (int_lut && dv >= 0 && dv < lut_cap) {
                        v = int_lut[dv];
                        Py_INCREF(v);
                    } else {
                        v = PyLong_FromLongLong((long long)dv);
                        if (!v) {
                            Py_DECREF(zero_obj);
                            if (int_lut) { for (int k = 0; k < lut_cap; k++) Py_DECREF(int_lut[k]); free(int_lut); }
                            free(D); Py_DECREF(mat); return NULL;
                        }
                    }
                    Py_INCREF(v);
                    PyList_SET_ITEM(row_i_obj, j, v);
                    PyList_SET_ITEM(PyList_GET_ITEM(mat, j), i, v);
                }
            }
            Py_DECREF(zero_obj);
        }
        if (int_lut) {
            for (int k = 0; k < lut_cap; k++) Py_DECREF(int_lut[k]);
            free(int_lut);
        }
        free(D);
        return mat;
    } else {
        double *D = (double *)calloc(m2, sizeof(double));
        double *sub_up = (double *)calloc((size_t)M, sizeof(double));
        double *sub_down = (double *)calloc((size_t)M, sizeof(double));
        if (!D || !sub_up || !sub_down) {
            free(start); free(end); free(D); free(sub_up); free(sub_down);
            return PyErr_NoMemory();
        }
        for (int u = 0; u < V; u++) {
            int cb = child_off[u], ce = child_off[u + 1];
            if (ce - cb >= 2) {
                for (int a = cb; a < ce; a++) {
                    int ca = child_idx[a];
                    int sa = start[ca], ea = end[ca];
                    if (sa >= ea) continue;
                    double da = edge_d[ca];
                    for (int b = a + 1; b < ce; b++) {
                        int cb_node = child_idx[b];
                        int sb = start[cb_node], eb = end[cb_node];
                        if (sb >= eb) continue;
                        double db = edge_d[cb_node];
                        for (int i = sa; i < ea; i++) {
                            double d_leaf = sub_up[i] + da;
                            double d_ch = d_leaf + db;
                            double *row_i = D + (size_t)i * (size_t)M;
                            for (int j = sb; j < eb; j++) {
                                row_i[j] = d_ch + sub_down[j];
                            }
                        }
                    }
                }
            }
            for (int a = cb; a < ce; a++) {
                int ca = child_idx[a];
                int sa = start[ca], ea = end[ca];
                double da = edge_d[ca];
                for (int i = sa; i < ea; i++) {
                    sub_up[i] = sub_up[i] + da;
                    sub_down[i] = da + sub_down[i];
                }
            }
        }
        free(sub_up);
        free(sub_down);
        free(start);
        free(end);

        mat = PyList_New(M);
        if (!mat) { free(D); return NULL; }
        if (!squared) {
            for (int i = 0; i < M; i++) {
                int rlen = M - 1 - i;
                PyObject *row = PyList_New(rlen);
                if (!row) { free(D); Py_DECREF(mat); return NULL; }
                const double *row_i = D + (size_t)i * (size_t)M;
                for (int j = i + 1; j < M; j++) {
                    PyObject *v = PyFloat_FromDouble(row_i[j]);
                    if (!v) { free(D); Py_DECREF(row); Py_DECREF(mat); return NULL; }
                    PyList_SET_ITEM(row, j - i - 1, v);
                }
                PyList_SET_ITEM(mat, i, row);
            }
        } else {
            for (int i = 0; i < M; i++) {
                PyObject *row = PyList_New(M);
                if (!row) { free(D); Py_DECREF(mat); return NULL; }
                PyList_SET_ITEM(mat, i, row);
            }
            PyObject *zero_obj = PyLong_FromLong(0);
            if (!zero_obj) { free(D); Py_DECREF(mat); return NULL; }
            for (int i = 0; i < M; i++) {
                PyObject *row_i_obj = PyList_GET_ITEM(mat, i);
                Py_INCREF(zero_obj);
                PyList_SET_ITEM(row_i_obj, i, zero_obj);
                const double *row_i = D + (size_t)i * (size_t)M;
                for (int j = i + 1; j < M; j++) {
                    PyObject *v = PyFloat_FromDouble(row_i[j]);
                    if (!v) { Py_DECREF(zero_obj); free(D); Py_DECREF(mat); return NULL; }
                    Py_INCREF(v);
                    PyList_SET_ITEM(row_i_obj, j, v);
                    PyList_SET_ITEM(PyList_GET_ITEM(mat, j), i, v);
                }
            }
            Py_DECREF(zero_obj);
        }
        free(D);
        return mat;
    }
}

static uint64_t *ete_compute_tree_bitsets(
    int V,
    int n_words,
    const int32_t *child_off,
    const int32_t *child_idx,
    const int32_t *leaf_rank
) {
    uint64_t *bits = (uint64_t *)calloc((size_t)V * (size_t)n_words, sizeof(uint64_t));
    if (!bits) {
        PyErr_NoMemory();
        return NULL;
    }
    for (int u = 0; u < V; u++) {
        uint64_t *bu = bits + (size_t)u * (size_t)n_words;
        int rk = leaf_rank[u];
        if (rk >= 0) {
            bu[rk >> 6] |= (1ULL << (rk & 63));
        }
        int cb = child_off[u], ce = child_off[u + 1];
        for (int k = cb; k < ce; k++) {
            const uint64_t *bc = bits + (size_t)child_idx[k] * (size_t)n_words;
            for (int w = 0; w < n_words; w++) {
                bu[w] |= bc[w];
            }
        }
    }
    return bits;
}

/* Record bitsets and support-discard flags into `edge_map` with zero Python allocations */
static int ete_record_tree_edge_flags(
    int V,
    int n_words,
    uint64_t last_mask,
    const uint64_t *bits,
    const int32_t *pre_to_post,
    const uint8_t *sup_none,
    const double *sup_val,
    int has_min_sup,
    double min_sup,
    int unrooted,
    uint8_t edge_flag,
    uint8_t disc_flag,
    ete_bmap_t *edge_map
) {
    uint64_t *comp = (uint64_t *)malloc((size_t)n_words * sizeof(uint64_t));
    if (!comp) {
        PyErr_NoMemory();
        return -1;
    }

    ete_smap_t smap;
    memset(&smap, 0, sizeof(smap));
    if (has_min_sup) {
        if (ete_smap_init(&smap, V + 4, n_words) < 0) {
            free(comp);
            return -1;
        }
        for (int p = 0; p < V; p++) {
            int u = pre_to_post[p];
            const uint64_t *bu = bits + (size_t)u * (size_t)n_words;
            ete_smap_put(&smap, bu, sup_none[u], sup_val[u]);
        }
    }

    for (int u = 0; u < V; u++) {
        const uint64_t *bu = bits + (size_t)u * (size_t)n_words;
        if (!unrooted) {
            if (ete_bits_all_zero(bu, n_words)) continue;
            int slot = ete_bmap_find_or_insert_slot(edge_map, bu);
            if ((edge_map->flags[slot] & edge_flag) == 0) {
                edge_map->flags[slot] |= edge_flag;
                if (has_min_sup) {
                    uint8_t is_n = 1;
                    double sv = 0.0;
                    if (ete_smap_get(&smap, bu, &is_n, &sv) && !is_n && sv < min_sup) {
                        edge_map->flags[slot] |= disc_flag;
                    }
                }
            }
        } else {
            for (int w = 0; w < n_words - 1; w++) comp[w] = ~bu[w];
            comp[n_words - 1] = (~bu[n_words - 1]) & last_mask;

            int bu_zero = ete_bits_all_zero(bu, n_words);
            int comp_zero = ete_bits_all_zero(comp, n_words);
            if (bu_zero && comp_zero) continue;

            const uint64_t *first_b = NULL;
            const uint64_t *second_b = NULL;
            if (bu_zero) {
                first_b = bu; second_b = comp;
            } else if (comp_zero) {
                first_b = comp; second_b = bu;
            } else if (bu[0] & 1ULL) {
                first_b = bu; second_b = comp;
            } else {
                first_b = comp; second_b = bu;
            }

            int slot = ete_bmap_find_or_insert_slot(edge_map, first_b);
            if ((edge_map->flags[slot] & edge_flag) == 0) {
                edge_map->flags[slot] |= edge_flag;
                if (has_min_sup) {
                    uint8_t is_n = 1;
                    double sv = 0.0;
                    int found = ete_smap_get(&smap, first_b, &is_n, &sv);
                    if (!found) {
                        uint8_t is_n2 = 1;
                        double sv2 = 0.0;
                        if (ete_smap_get(&smap, second_b, &is_n2, &sv2)) {
                            is_n = is_n2;
                            sv = sv2;
                        }
                    }
                    if (!is_n && sv < min_sup) {
                        edge_map->flags[slot] |= disc_flag;
                    }
                }
            }
        }
    }

    if (has_min_sup) ete_smap_free(&smap);
    free(comp);
    return 0;
}

/*
 * Materialize either:
 *   - `compare_mode == 0` (`robinson_foulds`): `(rf_raw, max_parts, edges1, edges2, disc1, disc2)`
 *   - `compare_mode == 1` (`Tree.compare`):    `(rf_raw, max_parts, valid_e1, valid_e2, common_edges)`
 */
static PyObject *ete_materialize_rf_or_compare(
    int K,
    int n_words,
    uint64_t last_mask,
    int unrooted,
    int compare_mode,
    PyObject *sorted_common,
    ete_bmap_t *edge_map
) {
    ete_bmap_t side_cache;
    memset(&side_cache, 0, sizeof(side_cache));
    if (unrooted) {
        if (ete_bmap_init(&side_cache, edge_map->cap / 2 + 8, n_words) < 0) {
            return NULL;
        }
    }

    uint64_t *comp = unrooted ? (uint64_t *)malloc((size_t)n_words * sizeof(uint64_t)) : NULL;
    if (unrooted && !comp) {
        ete_bmap_free(&side_cache);
        return PyErr_NoMemory();
    }

    int rf_raw = 0;
    int mp1 = 0, mp2 = 0;
    int any_e1 = 0, any_e2 = 0;
    for (int s = 0; s < edge_map->cap; s++) {
        if (edge_map->hashes[s] == 0ULL) continue;
        uint8_t fl = edge_map->flags[s];
        int in1 = (fl & ETE_FL_E1) != 0;
        int d1  = (fl & ETE_FL_D1) != 0;
        int in2 = (fl & ETE_FL_E2) != 0;
        int d2  = (fl & ETE_FL_D2) != 0;
        any_e1 |= in1;
        any_e2 |= in2;
        if ((in1 != in2) && !d1 && !d2) rf_raw++;
        int p1 = edge_map->pops[s];
        int p2 = K - p1;
        int mp_ok = unrooted ? (p1 > 1 && p2 > 1) : (p1 > 1);
        if (mp_ok) {
            if (in1 && !d1) mp1++;
            if (in2 && !d2) mp2++;
        }
    }
    int max_parts = unrooted ? (mp1 + mp2) : ((mp1 + mp2) - 2);

    if (!compare_mode) {
        PyObject *e1 = PySet_New(NULL), *e2 = PySet_New(NULL);
        PyObject *disc1 = PySet_New(NULL), *disc2 = PySet_New(NULL);
        if (!e1 || !e2 || !disc1 || !disc2) {
            Py_XDECREF(e1); Py_XDECREF(e2); Py_XDECREF(disc1); Py_XDECREF(disc2);
            free(comp);
            if (unrooted) ete_bmap_free(&side_cache);
            return NULL;
        }
        for (int s = 0; s < edge_map->cap; s++) {
            if (edge_map->hashes[s] == 0ULL) continue;
            uint8_t fl = edge_map->flags[s];
            if (!fl) continue;
            const uint64_t *fb = edge_map->keys + (size_t)s * (size_t)n_words;
            PyObject *item_tup = NULL;
            if (!unrooted) {
                item_tup = ete_tuple_from_bits(fb, n_words, edge_map->pops[s], sorted_common);
                if (!item_tup) goto fail_rf;
                edge_map->vals[s] = item_tup;
            } else {
                for (int w = 0; w < n_words - 1; w++) comp[w] = ~fb[w];
                comp[n_words - 1] = (~fb[n_words - 1]) & last_mask;
                PyObject *t1 = ete_bmap_get_or_make_1tuple(&side_cache, fb, sorted_common);
                if (!t1) goto fail_rf;
                PyObject *t2 = ete_bmap_get_or_make_1tuple(&side_cache, comp, sorted_common);
                if (!t2) goto fail_rf;
                item_tup = PyTuple_New(2);
                if (!item_tup) goto fail_rf;
                Py_INCREF(t1);
                Py_INCREF(t2);
                PyTuple_SET_ITEM(item_tup, 0, t1);
                PyTuple_SET_ITEM(item_tup, 1, t2);
                edge_map->vals[s] = item_tup;
            }
            if ((fl & ETE_FL_E1) && PySet_Add(e1, item_tup) < 0) goto fail_rf;
            if ((fl & ETE_FL_D1) && PySet_Add(disc1, item_tup) < 0) goto fail_rf;
            if ((fl & ETE_FL_E2) && PySet_Add(e2, item_tup) < 0) goto fail_rf;
            if ((fl & ETE_FL_D2) && PySet_Add(disc2, item_tup) < 0) goto fail_rf;
        }
        free(comp);
        if (unrooted) ete_bmap_free(&side_cache);
        return Py_BuildValue("(iiNNNN)", rf_raw, max_parts, e1, e2, disc1, disc2);

    fail_rf:
        Py_DECREF(e1); Py_DECREF(e2); Py_DECREF(disc1); Py_DECREF(disc2);
        free(comp);
        if (unrooted) ete_bmap_free(&side_cache);
        return NULL;
    } else {
        PyObject *v_e1 = PySet_New(NULL), *v_e2 = PySet_New(NULL), *c_e = PySet_New(NULL);
        if (!v_e1 || !v_e2 || !c_e) {
            Py_XDECREF(v_e1); Py_XDECREF(v_e2); Py_XDECREF(c_e);
            free(comp);
            if (unrooted) ete_bmap_free(&side_cache);
            return NULL;
        }
        if (K > 0 && any_e1 && any_e2) {
            for (int s = 0; s < edge_map->cap; s++) {
                if (edge_map->hashes[s] == 0ULL) continue;
                uint8_t fl = edge_map->flags[s];
                int p1 = edge_map->pops[s];
                int p2 = K - p1;
                int cmp_ok = unrooted ? (p1 > 1 && p2 > 0) : (p1 > 1);
                if (!cmp_ok) continue;
                int v1 = ((fl & ETE_FL_E1) != 0) && ((fl & ETE_FL_D1) == 0);
                int v2 = ((fl & ETE_FL_E2) != 0) && ((fl & ETE_FL_D2) == 0);
                if (!v1 && !v2) continue;

                const uint64_t *fb = edge_map->keys + (size_t)s * (size_t)n_words;
                PyObject *item_tup = NULL;
                if (!unrooted) {
                    item_tup = ete_tuple_from_bits(fb, n_words, p1, sorted_common);
                    if (!item_tup) goto fail_cmp;
                    edge_map->vals[s] = item_tup;
                } else {
                    for (int w = 0; w < n_words - 1; w++) comp[w] = ~fb[w];
                    comp[n_words - 1] = (~fb[n_words - 1]) & last_mask;
                    PyObject *t1 = ete_bmap_get_or_make_1tuple(&side_cache, fb, sorted_common);
                    if (!t1) goto fail_cmp;
                    PyObject *t2 = ete_bmap_get_or_make_1tuple(&side_cache, comp, sorted_common);
                    if (!t2) goto fail_cmp;
                    item_tup = PyTuple_New(2);
                    if (!item_tup) goto fail_cmp;
                    Py_INCREF(t1);
                    Py_INCREF(t2);
                    PyTuple_SET_ITEM(item_tup, 0, t1);
                    PyTuple_SET_ITEM(item_tup, 1, t2);
                    edge_map->vals[s] = item_tup;
                }
                if (v1 && PySet_Add(v_e1, item_tup) < 0) goto fail_cmp;
                if (v2 && PySet_Add(v_e2, item_tup) < 0) goto fail_cmp;
                if (v1 && v2 && PySet_Add(c_e, item_tup) < 0) goto fail_cmp;
            }
        }
        free(comp);
        if (unrooted) ete_bmap_free(&side_cache);
        return Py_BuildValue("(iiNNN)", rf_raw, max_parts, v_e1, v_e2, c_e);

    fail_cmp:
        Py_DECREF(v_e1); Py_DECREF(v_e2); Py_DECREF(c_e);
        free(comp);
        if (unrooted) ete_bmap_free(&side_cache);
        return NULL;
    }
}

/* Lexicographic comparator for `get_topology_id` canonical first-side bitsets */
typedef struct {
    const uint64_t *first_b;
    const uint64_t *second_b;
    int first_empty;
} ete_topo_edge_t;

static int g_topo_cmp_nwords = 0;

static int ete_topo_edge_cmp(const void *pa, const void *pb) {
    const ete_topo_edge_t *a = (const ete_topo_edge_t *)pa;
    const ete_topo_edge_t *b = (const ete_topo_edge_t *)pb;
    if (a->first_empty != b->first_empty) {
        return a->first_empty ? -1 : 1;
    }
    if (a->first_empty) return 0;

    const int nw = g_topo_cmp_nwords;
    const uint64_t *ba = a->first_b;
    const uint64_t *bb = b->first_b;
    for (int w = 0; w < nw; w++) {
        uint64_t diff = ba[w] ^ bb[w];
        if (diff != 0ULL) {
            int bit = ete_ctz64(diff);
            uint64_t mask_ge = ~((1ULL << bit) - 1ULL);
            int a_has_ge = ((ba[w] & mask_ge) != 0ULL);
            int b_has_ge = ((bb[w] & mask_ge) != 0ULL);
            if (!a_has_ge) {
                for (int w2 = w + 1; w2 < nw; w2++) {
                    if (ba[w2] != 0ULL) { a_has_ge = 1; break; }
                }
            }
            if (!b_has_ge) {
                for (int w2 = w + 1; w2 < nw; w2++) {
                    if (bb[w2] != 0ULL) { b_has_ge = 1; break; }
                }
            }
            if (!a_has_ge) return -1;
            if (!b_has_ge) return 1;
            return ((ba[w] >> bit) & 1ULL) ? -1 : 1;
        }
    }
    return 0;
}

typedef struct {
    char *buf;
    size_t cap;
    size_t pos;
    PyObject *update_fn;
} ete_md5_stream_t;

static int ete_stream_flush(ete_md5_stream_t *st) {
    if (st->pos > 0) {
        PyObject *mv = PyMemoryView_FromMemory(st->buf, (Py_ssize_t)st->pos, PyBUF_READ);
        if (!mv) return -1;
        PyObject *r = PyObject_CallOneArg(st->update_fn, mv);
        Py_DECREF(mv);
        if (!r) return -1;
        Py_DECREF(r);
        st->pos = 0;
    }
    return 0;
}

static inline int ete_stream_write(ete_md5_stream_t *st, const char *data, size_t len) {
    if (st->pos + len > st->cap) {
        if (ete_stream_flush(st) < 0) return -1;
        if (len > st->cap) {
            PyObject *mv = PyMemoryView_FromMemory((char *)data, (Py_ssize_t)len, PyBUF_READ);
            if (!mv) return -1;
            PyObject *r = PyObject_CallOneArg(st->update_fn, mv);
            Py_DECREF(mv);
            if (!r) return -1;
            Py_DECREF(r);
            return 0;
        }
    }
    memcpy(st->buf + st->pos, data, len);
    st->pos += len;
    return 0;
}

/* Stream `[repr[i0], repr[i1], ...]` by slicing contiguous bit-runs from `full_csv` */
static int ete_stream_side_runs(
    ete_md5_stream_t *st,
    const uint64_t *bits,
    int is_empty,
    int n_words,
    const char *full_csv,
    const size_t *item_off,
    const size_t *item_end
) {
    if (is_empty) {
        return ete_stream_write(st, "[]", 2);
    }
    if (ete_stream_write(st, "[", 1) < 0) return -1;

    int first_run = 1;
    int w = 0;
    uint64_t word = bits[0];
    while (w < n_words) {
        if (word == 0ULL) {
            w++;
            if (w < n_words) word = bits[w];
            continue;
        }
        int bit_lo = ete_ctz64(word);
        int lo = (w << 6) + bit_lo;
        uint64_t shifted = word >> bit_lo;
        int hi;
        if (shifted == (~0ULL >> bit_lo)) {
            hi = (w << 6) + 63;
            w++;
            while (w < n_words && bits[w] == ~0ULL) {
                hi += 64;
                w++;
            }
            if (w < n_words) {
                uint64_t nw = bits[w];
                if (nw & 1ULL) {
                    int extra = ete_ctz64(~nw);
                    hi += extra;
                    word = nw & (~0ULL << extra);
                } else {
                    word = nw;
                }
            }
        } else {
            int run_len = ete_ctz64(~shifted);
            hi = lo + run_len - 1;
            int next_bit = bit_lo + run_len;
            word &= (~0ULL << next_bit);
        }

        if (!first_run) {
            if (ete_stream_write(st, ", ", 2) < 0) return -1;
        }
        first_run = 0;
        size_t s_off = item_off[lo];
        size_t s_len = item_end[hi] - s_off;
        if (ete_stream_write(st, full_csv + s_off, s_len) < 0) return -1;
    }

    return ete_stream_write(st, "]", 1);
}

static int ete_fast_topology_id_core(
    PyObject *repr_list,
    PyObject *update_fn,
    int V,
    const int32_t *child_off,
    const int32_t *child_idx,
    const int32_t *leaf_rank
) {
    int N = (int)PyList_GET_SIZE(repr_list);
    int n_words = (N + 63) >> 6;
    uint64_t last_mask = (N & 63) ? ((1ULL << (N & 63)) - 1ULL) : ~0ULL;

    size_t *item_off = (size_t *)malloc((size_t)N * sizeof(size_t));
    size_t *item_end = (size_t *)malloc((size_t)N * sizeof(size_t));
    if (!item_off || !item_end) {
        free(item_off); free(item_end);
        PyErr_NoMemory();
        return -1;
    }

    size_t csv_len = 0;
    for (int i = 0; i < N; i++) {
        PyObject *b = PyList_GET_ITEM(repr_list, i);
        size_t rl = (size_t)PyBytes_GET_SIZE(b);
        item_off[i] = csv_len;
        csv_len += rl;
        item_end[i] = csv_len;
        if (i + 1 < N) csv_len += 2;
    }

    char *full_csv = (char *)malloc(csv_len + 1);
    uint64_t *bits = ete_compute_tree_bitsets(V, n_words, child_off, child_idx, leaf_rank);
    uint64_t *comps = (uint64_t *)calloc((size_t)V * (size_t)n_words, sizeof(uint64_t));
    ete_topo_edge_t *items = (ete_topo_edge_t *)malloc((size_t)V * sizeof(ete_topo_edge_t));
    const size_t sbuf_cap = 2097152;
    char *sbuf = (char *)malloc(sbuf_cap);

    if (!full_csv || !bits || !comps || !items || !sbuf) {
        free(item_off); free(item_end); free(full_csv); free(bits); free(comps); free(items); free(sbuf);
        PyErr_NoMemory();
        return -1;
    }

    for (int i = 0; i < N; i++) {
        PyObject *b = PyList_GET_ITEM(repr_list, i);
        const char *rp = PyBytes_AS_STRING(b);
        size_t rl = item_end[i] - item_off[i];
        memcpy(full_csv + item_off[i], rp, rl);
        if (i + 1 < N) {
            full_csv[item_end[i]] = ',';
            full_csv[item_end[i] + 1] = ' ';
        }
    }

    for (int u = 0; u < V; u++) {
        const uint64_t *bu = bits + (size_t)u * (size_t)n_words;
        uint64_t *cu = comps + (size_t)u * (size_t)n_words;
        for (int w = 0; w < n_words - 1; w++) cu[w] = ~bu[w];
        cu[n_words - 1] = (~bu[n_words - 1]) & last_mask;

        int bu_zero = ete_bits_all_zero(bu, n_words);
        int cu_zero = ete_bits_all_zero(cu, n_words);
        if (bu_zero) {
            items[u].first_b = bu; items[u].second_b = cu; items[u].first_empty = 1;
        } else if (cu_zero) {
            items[u].first_b = cu; items[u].second_b = bu; items[u].first_empty = 1;
        } else if (bu[0] & 1ULL) {
            items[u].first_b = bu; items[u].second_b = cu; items[u].first_empty = 0;
        } else {
            items[u].first_b = cu; items[u].second_b = bu; items[u].first_empty = 0;
        }
    }

    g_topo_cmp_nwords = n_words;
    qsort(items, (size_t)V, sizeof(ete_topo_edge_t), ete_topo_edge_cmp);

    ete_md5_stream_t st = {sbuf, sbuf_cap, 0, update_fn};
    int ok = 0;
    if (ete_stream_write(&st, "[", 1) < 0) ok = -1;
    for (int idx = 0; ok == 0 && idx < V; idx++) {
        if (idx > 0 && ete_stream_write(&st, ", ", 2) < 0) { ok = -1; break; }
        if (ete_stream_write(&st, "[", 1) < 0) { ok = -1; break; }
        if (ete_stream_side_runs(&st, items[idx].first_b, items[idx].first_empty, n_words, full_csv, item_off, item_end) < 0) { ok = -1; break; }
        if (ete_stream_write(&st, ", ", 2) < 0) { ok = -1; break; }
        int sec_empty = ete_bits_all_zero(items[idx].second_b, n_words);
        if (ete_stream_side_runs(&st, items[idx].second_b, sec_empty, n_words, full_csv, item_off, item_end) < 0) { ok = -1; break; }
        if (ete_stream_write(&st, "]", 1) < 0) { ok = -1; break; }
    }
    if (ok == 0 && ete_stream_write(&st, "]", 1) < 0) ok = -1;
    if (ok == 0 && ete_stream_flush(&st) < 0) ok = -1;

    free(item_off);
    free(item_end);
    free(full_csv);
    free(bits);
    free(comps);
    free(items);
    free(sbuf);
    return ok;
}

#endif /* ETE_FAST_KERNELS_H */
