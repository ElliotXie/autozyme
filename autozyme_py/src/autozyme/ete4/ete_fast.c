#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "ete_fast_kernels.h"

static PyObject *py_fast_distance_matrix(PyObject *self, PyObject *args) {
    (void)self;
    int V = 0, M = 0, topological = 0, squared = 0;
    Py_buffer b_coff, b_cidx, b_lslot, b_edist;

    if (!PyArg_ParseTuple(args, "iiy*y*y*y*pp",
                          &V, &M, &b_coff, &b_cidx, &b_lslot, &b_edist,
                          &topological, &squared)) {
        return NULL;
    }

    PyObject *res = ete_fast_distance_matrix_core(
        V, M,
        (const int32_t *)b_coff.buf,
        (const int32_t *)b_cidx.buf,
        (const int32_t *)b_lslot.buf,
        (const double *)b_edist.buf,
        topological,
        squared
    );

    PyBuffer_Release(&b_coff);
    PyBuffer_Release(&b_cidx);
    PyBuffer_Release(&b_lslot);
    PyBuffer_Release(&b_edist);
    return res;
}

static PyObject *py_fast_rf_or_compare_pair(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *sorted_common = NULL;
    int V1 = 0, has_sup1 = 0, V2 = 0, has_sup2 = 0, unrooted = 0, compare_mode = 0;
    double min_sup1 = 0.0, min_sup2 = 0.0;
    Py_buffer b_off1, b_idx1, b_rk1, b_p2p1, b_sn1, b_sv1;
    Py_buffer b_off2, b_idx2, b_rk2, b_p2p2, b_sn2, b_sv2;

    if (!PyArg_ParseTuple(
            args, "O!iy*y*y*y*y*y*pdiy*y*y*y*y*y*pdpp",
            &PyList_Type, &sorted_common,
            &V1, &b_off1, &b_idx1, &b_rk1, &b_p2p1, &b_sn1, &b_sv1, &has_sup1, &min_sup1,
            &V2, &b_off2, &b_idx2, &b_rk2, &b_p2p2, &b_sn2, &b_sv2, &has_sup2, &min_sup2,
            &unrooted, &compare_mode)) {
        return NULL;
    }

    int K = (int)PyList_GET_SIZE(sorted_common);
    PyObject *ret = NULL;

    if (K == 0) {
        int max_p = unrooted ? 0 : -2;
        if (!compare_mode) {
            PyObject *e1 = PySet_New(NULL), *e2 = PySet_New(NULL);
            PyObject *d1 = PySet_New(NULL), *d2 = PySet_New(NULL);
            if (e1 && e2 && d1 && d2) {
                ret = Py_BuildValue("(iiNNNN)", 0, max_p, e1, e2, d1, d2);
            } else {
                Py_XDECREF(e1); Py_XDECREF(e2); Py_XDECREF(d1); Py_XDECREF(d2);
            }
        } else {
            PyObject *v1 = PySet_New(NULL), *v2 = PySet_New(NULL), *ce = PySet_New(NULL);
            if (v1 && v2 && ce) {
                ret = Py_BuildValue("(iiNNN)", 0, max_p, v1, v2, ce);
            } else {
                Py_XDECREF(v1); Py_XDECREF(v2); Py_XDECREF(ce);
            }
        }
        goto cleanup_bufs;
    }

    {
        int n_words = (K + 63) >> 6;
        uint64_t last_mask = (K & 63) ? ((1ULL << (K & 63)) - 1ULL) : ~0ULL;

        uint64_t *bits1 = ete_compute_tree_bitsets(
            V1, n_words,
            (const int32_t *)b_off1.buf,
            (const int32_t *)b_idx1.buf,
            (const int32_t *)b_rk1.buf
        );
        if (!bits1) goto cleanup_bufs;

        uint64_t *bits2 = ete_compute_tree_bitsets(
            V2, n_words,
            (const int32_t *)b_off2.buf,
            (const int32_t *)b_idx2.buf,
            (const int32_t *)b_rk2.buf
        );
        if (!bits2) { free(bits1); goto cleanup_bufs; }

        ete_bmap_t edge_map;
        memset(&edge_map, 0, sizeof(edge_map));
        if (ete_bmap_init(&edge_map, V1 + V2 + 8, n_words) < 0) {
            free(bits1); free(bits2); goto cleanup_bufs;
        }

        if (ete_record_tree_edge_flags(
                V1, n_words, last_mask, bits1,
                (const int32_t *)b_p2p1.buf,
                (const uint8_t *)b_sn1.buf,
                (const double *)b_sv1.buf,
                has_sup1, min_sup1, unrooted,
                ETE_FL_E1, ETE_FL_D1, &edge_map) == 0 &&
            ete_record_tree_edge_flags(
                V2, n_words, last_mask, bits2,
                (const int32_t *)b_p2p2.buf,
                (const uint8_t *)b_sn2.buf,
                (const double *)b_sv2.buf,
                has_sup2, min_sup2, unrooted,
                ETE_FL_E2, ETE_FL_D2, &edge_map) == 0) {
            ret = ete_materialize_rf_or_compare(
                K, n_words, last_mask, unrooted, compare_mode,
                sorted_common, &edge_map
            );
        }

        ete_bmap_free(&edge_map);
        free(bits1);
        free(bits2);
    }

cleanup_bufs:
    PyBuffer_Release(&b_off1); PyBuffer_Release(&b_idx1); PyBuffer_Release(&b_rk1);
    PyBuffer_Release(&b_p2p1); PyBuffer_Release(&b_sn1);  PyBuffer_Release(&b_sv1);
    PyBuffer_Release(&b_off2); PyBuffer_Release(&b_idx2); PyBuffer_Release(&b_rk2);
    PyBuffer_Release(&b_p2p2); PyBuffer_Release(&b_sn2);  PyBuffer_Release(&b_sv2);
    return ret;
}

static PyObject *py_fast_topology_id_stream(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *repr_list = NULL;
    PyObject *update_fn = NULL;
    int V = 0;
    Py_buffer b_off, b_idx, b_rk;

    if (!PyArg_ParseTuple(args, "O!Oiy*y*y*",
                          &PyList_Type, &repr_list,
                          &update_fn,
                          &V, &b_off, &b_idx, &b_rk)) {
        return NULL;
    }

    int ok = ete_fast_topology_id_core(
        repr_list,
        update_fn,
        V,
        (const int32_t *)b_off.buf,
        (const int32_t *)b_idx.buf,
        (const int32_t *)b_rk.buf
    );

    PyBuffer_Release(&b_off);
    PyBuffer_Release(&b_idx);
    PyBuffer_Release(&b_rk);

    if (ok < 0) return NULL;
    Py_RETURN_NONE;
}

static PyMethodDef EteFastMethods[] = {
    {"fast_distance_matrix", py_fast_distance_matrix, METH_VARARGS, "Exact 0-ULP C99 distance_matrix"},
    {"fast_rf_or_compare_pair", py_fast_rf_or_compare_pair, METH_VARARGS, "Exact C99 bitset RF & compare engine"},
    {"fast_topology_id_stream", py_fast_topology_id_stream, METH_VARARGS, "Exact C99 bitset get_topology_id MD5 streamer"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef EteFastModule = {
    PyModuleDef_HEAD_INIT,
    "_ete_fast_c",
    "AutoZyme C99 bitset & distance kernels for ETE 4",
    -1,
    EteFastMethods
};

PyMODINIT_FUNC PyInit__ete_fast_c(void) {
    return PyModule_Create(&EteFastModule);
}
