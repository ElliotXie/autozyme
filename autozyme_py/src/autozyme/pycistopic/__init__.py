"""AutoZyme Direct-to-Patch module for `pycistopic` (https://github.com/aertslab/pycisTopic).
Lifted from autozyme task test_pycistopic

Performance scope
-----------------
The one-thread headline covers topics 5–12 on peak-sampled inputs with
0.45–1.75 million accessible pairs. The fastest AVX-512 layout packs eight
models into five vectors. Groups with more than 16 topics in any model
use other kernels. The pre-fix audit measured sampler-only speedups of
22.0x for 5–12, 3.8x for [2, 5, 10, 15, 20, 25] and 4.2x through 50.
These historical measurements exclude Ray startup.

AVX-512 sampling requires 50,000 <= accessible pairs < 8,000,000.
Four of the five original full matrices exceed the upper limit. At 8M
pairs the sampler switches to float64. On 760 brain cells with all peaks
(8.43M pairs), the Windows audit measured a median 2.5x speedup (2.2–2.7x).
Even below the cutoff, wider matrices can see smaller gains. With all
49,702 PBMC peaks (7.41M pairs), the median was 13.1x, compared with
24.3x on the sampled small tier (3,100 peaks). These one-thread results
compare sampler sweeps for topics 5–12 with upstream lda. They exclude
Ray startup and scoring and do not predict whole-call speedups.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import chain
import numbers
import os
from pathlib import Path
import pickle
import sys
import threading
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from autozyme._core import register_patch

_ORIG_TARGET: Any = None
_KERNELS_READY: bool = False
_INIT_LOCK = threading.Lock()
_BLAS_LIMIT_LOCK = threading.Lock()
_SAVE_DIR_LOCK = threading.Lock()
_TP_CONTROLLER: Any = None

# Ray kwargs that indicate connecting to a non-local / custom Ray cluster
_RAY_CLUSTER_KWARGS = frozenset({
    "address",
    "runtime_env",
    "namespace",
    "object_store_memory",
    "_redis_password",
    "_node_ip_address",
})


def _native_disabled() -> bool:
    return os.environ.get("AUTOZYME_DISABLE_NATIVE", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


@contextmanager
def _verified_single_thread_blas():
    """Serialize BLAS single-thread limiting inside outer ThreadPoolExecutor."""
    global _TP_CONTROLLER
    with _BLAS_LIMIT_LOCK:
        ctx = None
        verified = False
        try:
            controller = _TP_CONTROLLER
            if controller is None:
                from threadpoolctl import ThreadpoolController

                controller = ThreadpoolController()
                _TP_CONTROLLER = controller
            ctx = controller.limit(limits=1, user_api="blas")
            ctx.__enter__()
            blas_libs = [
                info
                for info in controller.info()
                if info.get("user_api") == "blas"
            ]
            verified = (not blas_libs) or all(
                int(info.get("num_threads", 0)) <= 1 for info in blas_libs
            )
        except Exception as exc:
            warnings.warn(
                f"autozyme: unable to verify BLAS single-thread limit ({type(exc).__name__}: {exc}); "
                "falling back to 1 outer worker to prevent BLAS thread oversubscription.",
                RuntimeWarning,
                stacklevel=2,
            )
            verified = False
        try:
            yield verified
        finally:
            if ctx is not None:
                try:
                    ctx.__exit__(None, None, None)
                except Exception:
                    pass


def _ensure_kernels() -> bool:
    global _KERNELS_READY
    if _KERNELS_READY:
        return True
    with _INIT_LOCK:
        if _KERNELS_READY:
            return True
        try:
            from autozyme.pycistopic import _kernels

            _KERNELS_READY = bool(_kernels.warmup_kernels())
        except Exception as exc:
            warnings.warn(
                f"autozyme.pycistopic: Numba kernel warmup failed ({type(exc).__name__}: {exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            _KERNELS_READY = False
        return _KERNELS_READY


def _prepare() -> bool:
    """Capture upstream target and load/warm serial nogil Numba kernels."""
    global _ORIG_TARGET, _TP_CONTROLLER
    from pycisTopic.lda_models import run_cgs_models as orig_run_cgs_models

    if _ORIG_TARGET is None and orig_run_cgs_models is not _fast_run_cgs_models:
        _ORIG_TARGET = orig_run_cgs_models
    if _TP_CONTROLLER is None:
        try:
            from threadpoolctl import ThreadpoolController

            _TP_CONTROLLER = ThreadpoolController()
        except Exception:
            pass
    if not _native_disabled():
        if not _ensure_kernels():
            return False
    return True


def _csr_to_ws_indptr(binary_matrix: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract bit-exact (WS, indptr) matching `lda.utils.matrix_to_lists`."""
    bm = binary_matrix
    if not np.issubdtype(bm.dtype, np.integer):
        return None
    if bm.has_canonical_format:
        if bm.nnz > 0 and int(bm.data.min()) <= 0:
            bm = bm.copy()
            bm.eliminate_zeros()
            if bm.nnz > 0 and int(bm.data.min()) < 0:
                return None
    else:
        bm = bm.copy()
        bm.sum_duplicates()
        bm.eliminate_zeros()
        bm.sort_indices()
        if bm.nnz > 0 and int(bm.data.min()) < 0:
            return None

    n_docs = bm.shape[0]
    if bm.nnz == 0:
        return np.empty(0, dtype=np.int32), np.zeros(n_docs + 1, dtype=np.int32)

    data = bm.data
    if bool(np.all(data == 1)):
        ws = np.ascontiguousarray(bm.indices, dtype=np.int32)
        indptr = np.ascontiguousarray(bm.indptr, dtype=np.int32)
        return ws, indptr

    ws = np.repeat(bm.indices, data).astype(np.int32, copy=False)
    row_nnz = np.diff(bm.indptr)
    if np.any(row_nnz == 0):
        row_totals = np.asarray(bm.sum(axis=1)).ravel()
    else:
        row_totals = np.add.reduceat(data, bm.indptr[:-1])
    indptr = np.empty(n_docs + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(row_totals, out=indptr[1:])
    return np.ascontiguousarray(ws, dtype=np.int32), indptr


def _exact_eta_sum(lda_eta: float, vocab_size: int) -> float:
    """Exact upstream `_lda.pyx` loop sum of `eta[0..vocab_size-1]`."""
    s = 0.0
    for _ in range(vocab_size):
        s += lda_eta
    return s


def _assemble_model(
    nzw_t: np.ndarray,
    ndz: np.ndarray,
    nz: np.ndarray,
    n_topics: int,
    n_iter: int,
    random_state: int,
    alpha: float,
    alpha_by_topic: bool,
    eta: float,
    eta_by_topic: bool,
    top_topics_coh: int,
    end_time: float,
    orig_binary_matrix: Any,
    ws: np.ndarray,
    indptr: np.ndarray,
    doc_lengths_f: np.ndarray,
    doc_lengths_col: np.ndarray,
    cell_names: list[str],
    region_names: list[str],
    save_path: str | None,
    precomputed_mimno: np.ndarray | None = None,
    precomputed_topic_word: np.ndarray | None = None,
) -> Any:
    import tmtoolkit.topicmod.evaluate as tme
    import tmtoolkit.topicmod.model_stats as tms
    from pycisTopic.lda_models import CistopicLDAModel
    from autozyme.pycistopic import _kernels

    lda_alpha = alpha / n_topics if alpha_by_topic else alpha
    lda_eta = eta / n_topics if eta_by_topic else eta

    nzw_c = np.ascontiguousarray(nzw_t, dtype=np.int32)
    ndz_c = np.ascontiguousarray(ndz, dtype=np.int32)
    nz_c = np.ascontiguousarray(nz, dtype=np.int32)

    if precomputed_topic_word is not None:
        topic_word = precomputed_topic_word
    else:
        nzw = np.ascontiguousarray(nzw_c.T)
        topic_word = (nzw + lda_eta).astype(np.float64)
        topic_word /= np.sum(topic_word, axis=1)[:, np.newaxis]

    doc_topic = (ndz_c + lda_alpha).astype(np.float64)
    doc_topic /= np.sum(doc_topic, axis=1)[:, np.newaxis]

    cm2_raw = doc_lengths_f.ravel() @ doc_topic
    if n_topics < topic_word.shape[1] and n_topics >= 2:
        ev = np.linalg.eigvalsh(topic_word @ topic_word.T)
        cm1 = np.sqrt(np.maximum(ev[::-1], 0.0))
        cm1 /= np.sum(cm1)
        cm2 = -np.sort(-cm2_raw)
        cm2 /= np.sum(cm2)
        arun_2010 = float(np.sum(cm1 * np.log(cm1 / cm2)) + np.sum(cm2 * np.log(cm2 / cm1)))
        tw_norms = np.linalg.norm(topic_word, axis=1, keepdims=True)
        tw_n = topic_word / tw_norms
        gram = tw_n @ tw_n.T
        cao_juan_2009 = float((np.sum(gram) - np.trace(gram)) / (n_topics * (n_topics - 1)))
    else:
        arun_2010 = tme.metric_arun_2010(topic_word, doc_topic, doc_lengths_f)
        cao_juan_2009 = tme.metric_cao_juan_2009(topic_word)
    n_docs = indptr.shape[0] - 1
    if precomputed_mimno is not None:
        mimno_2011 = precomputed_mimno
    elif (
        _kernels.mimno_coherence_csr_bitset is not None
        and topic_word.shape[1] >= 20
        and n_docs <= 2_000_000
        and ws.shape[0] > 0
    ):
        n_w = topic_word.shape[1]
        if n_w > 20:
            part = np.argpartition(topic_word, n_w - 21, axis=1)
            k21 = part[:, -21:]
            rows = np.arange(n_topics)[:, None]
            vals21 = topic_word[rows, k21]
            ord21 = np.argsort(vals21, axis=1)[:, ::-1]
            s_vals = vals21[rows, ord21]
            if bool(np.all(np.diff(s_vals, axis=1) < 0)):
                top_w = k21[rows, ord21[:, :20]].astype(np.int32, copy=False)
            else:
                top_w = np.argsort(topic_word, axis=1)[:, -20:][:, ::-1].astype(np.int32, copy=False)
        else:
            top_w = np.argsort(topic_word, axis=1)[:, -20:][:, ::-1].astype(np.int32, copy=False)
        mimno_2011 = _kernels.mimno_coherence_csr_bitset(
            np.ascontiguousarray(top_w),
            ws,
            indptr,
            int(n_w),
            1e-12,
        )
    else:
        tr_fallback = orig_binary_matrix.transpose()
        binary_csc = tr_fallback if sparse.isspmatrix_csc(tr_fallback) else sparse.csc_matrix(tr_fallback)
        mimno_2011 = tme.metric_coherence_mimno_2011(
            topic_word,
            dtm=binary_csc,
            top_n=20,
            eps=1e-12,
            normalize=True,
            return_mean=False,
        )
    ll = _kernels.pycistopic_loglikelihood(nzw_c, ndz_c, float(alpha), float(eta))

    if len(mimno_2011) <= top_topics_coh:
        coh_summary = np.mean(mimno_2011)
    else:
        coh_summary = np.mean(
            mimno_2011[np.argpartition(mimno_2011, -top_topics_coh)[-top_topics_coh:]]
        )

    metrics = pd.DataFrame(
        [arun_2010, cao_juan_2009, coh_summary, ll],
        index=["Arun_2010", "Cao_Juan_2009", "Mimno_2011", "loglikelihood"],
        columns=["Metric"],
    ).transpose()
    coherence = pd.DataFrame(
        [range(1, n_topics + 1), mimno_2011], index=["Topic", "Mimno_2011"]
    ).transpose()
    cm2_sum = float(np.sum(cm2_raw))
    if cm2_sum > 0.0:
        marg_vals = (cm2_raw / cm2_sum).tolist()
    else:
        marg_vals = list(
            chain.from_iterable(
                tms.marginal_topic_distrib(doc_topic, doc_lengths_col).tolist()
            )
        )
    marg_topic = pd.DataFrame(
        [range(1, n_topics + 1), marg_vals],
        index=["Topic", "Marg_Topic"],
    ).transpose()
    topic_ass = pd.DataFrame.from_records(
        [range(1, n_topics + 1), nz_c], index=["Topic", "Assignments"]
    ).transpose()

    topic_labels = [f"Topic{i}" for i in range(1, n_topics + 1)]
    cell_topic = pd.DataFrame(
        np.ascontiguousarray(doc_topic.T),
        index=topic_labels,
        columns=cell_names,
    )
    topic_region = pd.DataFrame(
        np.ascontiguousarray(topic_word.T),
        index=region_names,
        columns=topic_labels,
    )
    parameters = pd.DataFrame(
        [
            "lda",
            n_topics,
            n_iter,
            random_state,
            alpha,
            alpha_by_topic,
            eta,
            eta_by_topic,
            top_topics_coh,
            end_time,
        ],
        index=[
            "package",
            "n_topics",
            "n_iter",
            "random_state",
            "alpha",
            "alpha_by_topic",
            "eta",
            "eta_by_topic",
            "top_topics_coh",
            "time",
        ],
        columns=["Parameter"],
    )

    model = CistopicLDAModel(
        metrics, coherence, marg_topic, topic_ass, cell_topic, topic_region, parameters
    )
    if isinstance(save_path, str):
        with _SAVE_DIR_LOCK:
            os.makedirs(save_path, exist_ok=True)
        with open(os.path.join(save_path, f"Topic{n_topics}.pkl"), "wb") as fh:
            pickle.dump(model, fh)
    return model


def _alloc_aligned_f32(n: int, align: int = 64) -> np.ndarray:
    """Allocate a zero-initialized 64B cache-line aligned float32 array for ZMM loads/stores."""
    raw = np.zeros(n + (align // 4), dtype=np.float32)
    off = (-raw.ctypes.data) % align
    return raw[off // 4 : off // 4 + n]


def _init_zmm_model(
    ws: np.ndarray,
    indptr: np.ndarray,
    n_docs: int,
    vocab_size: int,
    k: int,
    stride: int,
    lda_eta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass bitmask-zs + pre_eta 64B-aligned float32 `nzw` init (stride=8 or 16)."""
    from autozyme.pycistopic import _kernels

    n_tokens = ws.shape[0]
    nzw_flat = _alloc_aligned_f32(vocab_size * stride)
    ndz = np.zeros((n_docs, k), dtype=np.int32)
    nz = np.zeros(k, dtype=np.int32)
    if stride == 8:
        zs_m = np.empty(n_tokens, dtype=np.uint8)
        _kernels.init_zmm_assignments_u8(ws, indptr, k, lda_eta, zs_m, nzw_flat, ndz, nz)
    else:
        zs_m = np.empty(n_tokens, dtype=np.uint16)
        _kernels.init_zmm_assignments_u16(ws, indptr, k, lda_eta, zs_m, nzw_flat, ndz, nz)
    return zs_m, nzw_flat, ndz, nz


def _init_reg_model(
    ws: np.ndarray,
    indptr: np.ndarray,
    n_docs: int,
    vocab_size: int,
    k: int,
    stride: int,
    lda_eta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from autozyme.pycistopic import _kernels

    n_tokens = ws.shape[0]
    zs_tmp = np.empty(n_tokens, dtype=np.int32)
    nzw_t = np.zeros((vocab_size, k), dtype=np.int32)
    ndz = np.zeros((n_docs, k), dtype=np.int32)
    nz = np.zeros(k, dtype=np.int32)
    _kernels.init_assignments(ws, indptr, k, zs_tmp, nzw_t, ndz, nz)
    E2d = np.zeros((vocab_size, stride), dtype=np.float64)
    E2d[:, :k] = nzw_t + lda_eta
    return zs_tmp.astype(np.uint8), E2d.ravel(), ndz, nz


def _init_group_state(
    ws: np.ndarray,
    indptr: np.ndarray,
    n_docs: int,
    vocab_size: int,
    group_indices: list[int],
    topics_list: list[int],
    alpha: float,
    alpha_by_topic: bool,
    eta: float,
    eta_by_topic: bool,
) -> dict[str, Any]:
    """Initialize register-unrolled or packed state for a 1-, 2-, or 4-model group."""
    from autozyme.pycistopic import _kernels

    ks = [topics_list[i] for i in group_indices]
    m = len(ks)
    n_tokens = ws.shape[0]
    lda_alphas = [alpha / k if alpha_by_topic else alpha for k in ks]
    lda_etas = [eta / k if eta_by_topic else eta for k in ks]
    eta_sums = [_exact_eta_sum(e, vocab_size) for e in lda_etas]

    can_fast = (
        m in (1, 2, 4, 8)
        and max(ks) <= 255
        and min(lda_etas) >= 1e-4
        and vocab_size > 0
        and n_tokens > 0
    )

    if not can_fast:
        k = ks[0]
        zs = np.empty(n_tokens, dtype=np.int32)
        nzw_t = np.zeros((vocab_size, k), dtype=np.int32)
        ndz = np.zeros((n_docs, k), dtype=np.int32)
        nz = np.zeros(k, dtype=np.int32)
        if n_tokens > 0:
            _kernels.init_assignments(ws, indptr, k, zs, nzw_t, ndz, nz)
        return {
            "kind": "exact",
            "indices": group_indices,
            "ks": ks,
            "alphas": lda_alphas,
            "etas": lda_etas,
            "eta_sums": eta_sums,
            "zs": zs,
            "nzw_t": nzw_t,
            "ndz": ndz,
            "nz": nz,
        }

    # All-in-register LLVM vector doc-loop fast path (exact float32 integer counts + float64 fallback).
    # Safety gates: exact int32->float32 (< 2^23 tokens), nz+eta_sum large enough that linear inv step
    # error is << tol_scale (4e-5), k <= 16, positive bounded alpha/eta.
    can_zmm = (
        _kernels.HAS_ZMM_SIMD
        and _kernels.sample_single_zmm8 is not None
        and max(ks) <= 16
        and min(lda_etas) >= 1e-3
        and 50_000 <= n_tokens < 8_000_000
        and max(lda_alphas) < 1e4
        and min(lda_alphas) > 0.0
        and (n_tokens / max(ks)) + min(eta_sums) >= 2000.0
    )

    if can_zmm:
        if (
            m == 8
            and _kernels.sample_octa5_zmm is not None
            and ks[0] + ks[1] <= 16
            and ks[2] + ks[3] <= 16
            and ks[4] + ks[5] <= 16
            and ks[6] <= 8
            and ks[7] <= 12
            and len(set(lda_etas)) == 1
            and lda_etas[0] >= 1e-3
        ):
            k0, k1, k2, k3, k4, k5, k6, k7 = ks
            lane_offs = np.array([0, k0, 16, 16 + k2, 32, 32 + k4, 48, 64], dtype=np.int32)
            s_kA = np.array([k0, k2, k4, 0, 0], dtype=np.int32)
            tot = 80
            zs_all = np.empty(n_tokens * 5, dtype=np.uint16)
            nzw_all = _alloc_aligned_f32(vocab_size * tot)
            ndz_all = np.zeros(n_docs * tot, dtype=np.int32)
            nz_all = np.zeros(tot, dtype=np.int32)
            _kernels.init_octa5_assignments(
                ws, indptr,
                k0, k1, k2, k3, k4, k5, k6, k7,
                zs_all, nzw_all, ndz_all, nz_all,
            )
            nzw_all += np.float32(lda_etas[0])
            vm16 = np.array(
                [
                    ((1 << (k0 - 1)) - 1) | (((1 << (k1 - 1)) - 1) << k0),
                    ((1 << (k2 - 1)) - 1) | (((1 << (k3 - 1)) - 1) << k2),
                    ((1 << (k4 - 1)) - 1) | (((1 << (k5 - 1)) - 1) << k4),
                    (1 << (k6 - 1)) - 1,
                    (1 << (k7 - 1)) - 1,
                ],
                dtype=np.uint16,
            )
            addc = np.array(
                [1 | (1 << k0), 1 | (1 << k2), 1 | (1 << k4), 1, 1],
                dtype=np.uint16,
            )
            bidx = np.full((5, 16), 16, dtype=np.int32)
            eidx = np.zeros((5, 16), dtype=np.int32)
            for s_i, (kA, kB) in enumerate(((k0, k1), (k2, k3), (k4, k5))):
                bidx[s_i, kA : kA + kB] = kA - 1
                eidx[s_i, :kA] = kA - 1
                eidx[s_i, kA : kA + kB] = kA + kB - 1
            return {
                "kind": "octa5_zmm",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "ks_arr": np.array(ks, dtype=np.int32),
                "lane_offs": lane_offs,
                "s_kA": s_kA,
                "vm16": vm16,
                "addc": addc,
                "bidx": bidx.ravel(),
                "eidx": eidx.ravel(),
                "alphas": lda_alphas,
                "alphas_arr": np.array(lda_alphas, dtype=np.float64),
                "etas": lda_etas,
                "etas_arr": np.array(lda_etas, dtype=np.float64),
                "eta_sums": eta_sums,
                "esums_arr": np.array(eta_sums, dtype=np.float64),
                "eta_shared": float(lda_etas[0]),
                "zs_all": zs_all,
                "nzw_all": nzw_all,
                "ndz_all": ndz_all,
                "nz_all": nz_all,
                "vocab_size": vocab_size,
                "n_docs": n_docs,
            }
        if (
            m == 8
            and _kernels.sample_octa6_zmm is not None
            and max(ks[:4]) <= 8
            and max(ks[4:]) <= 12
            and len(set(lda_etas)) == 1
            and lda_etas[0] >= 1e-3
        ):
            lane_offs = np.array([0, 8, 16, 24, 32, 48, 64, 80], dtype=np.int32)
            s_is_p8 = np.array([1, 1, 0, 0, 0, 0], dtype=np.int32)
            tot = 96
            zs_all = np.empty(n_tokens * 6, dtype=np.uint16)
            nzw_all = _alloc_aligned_f32(vocab_size * tot)
            ndz_all = np.zeros(n_docs * tot, dtype=np.int32)
            nz_all = np.zeros(tot, dtype=np.int32)
            _kernels.init_octa6_assignments(
                ws, indptr,
                ks[0], ks[1], ks[2], ks[3], ks[4], ks[5], ks[6], ks[7],
                zs_all, nzw_all, ndz_all, nz_all,
            )
            nzw_all += np.float32(lda_etas[0])
            vm16 = np.array(
                [
                    ((1 << (ks[0] - 1)) - 1) | (((1 << (ks[1] - 1)) - 1) << 8),
                    ((1 << (ks[2] - 1)) - 1) | (((1 << (ks[3] - 1)) - 1) << 8),
                    (1 << (ks[4] - 1)) - 1,
                    (1 << (ks[5] - 1)) - 1,
                    (1 << (ks[6] - 1)) - 1,
                    (1 << (ks[7] - 1)) - 1,
                ],
                dtype=np.uint16,
            )
            return {
                "kind": "octa6_zmm",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "ks_arr": np.array(ks, dtype=np.int32),
                "lane_offs": lane_offs,
                "s_is_p8": s_is_p8,
                "vm16": vm16,
                "alphas": lda_alphas,
                "alphas_arr": np.array(lda_alphas, dtype=np.float64),
                "etas": lda_etas,
                "etas_arr": np.array(lda_etas, dtype=np.float64),
                "eta_sums": eta_sums,
                "esums_arr": np.array(eta_sums, dtype=np.float64),
                "eta_shared": float(lda_etas[0]),
                "zs_all": zs_all,
                "nzw_all": nzw_all,
                "ndz_all": ndz_all,
                "nz_all": nz_all,
                "vocab_size": vocab_size,
                "n_docs": n_docs,
            }
        if (
            m == 4
            and _kernels.sample_trio3_zmm is not None
            and ks[0] <= 8
            and ks[1] <= 8
            and ks[2] <= 12
            and ks[3] <= 12
            and len(set(lda_etas)) == 1
            and lda_etas[0] >= 1e-3
        ):
            lane_offs = np.array([0, 8, 16, 32], dtype=np.int32)
            s_is_p8 = np.array([1, 0, 0], dtype=np.int32)
            tot = 48
            zs_all = np.empty(n_tokens * 3, dtype=np.uint16)
            nzw_all = _alloc_aligned_f32(vocab_size * tot)
            ndz_all = np.zeros(n_docs * tot, dtype=np.int32)
            nz_all = np.zeros(tot, dtype=np.int32)
            _kernels.init_trio3_assignments(
                ws, indptr, ks[0], ks[1], ks[2], ks[3],
                zs_all, nzw_all, ndz_all, nz_all,
            )
            nzw_all += np.float32(lda_etas[0])
            vm16 = np.array(
                [
                    ((1 << (ks[0] - 1)) - 1) | (((1 << (ks[1] - 1)) - 1) << 8),
                    (1 << (ks[2] - 1)) - 1,
                    (1 << (ks[3] - 1)) - 1,
                ],
                dtype=np.uint16,
            )
            return {
                "kind": "trio3_zmm",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "ks_arr": np.array(ks, dtype=np.int32),
                "lane_offs": lane_offs,
                "s_is_p8": s_is_p8,
                "vm16": vm16,
                "alphas": lda_alphas,
                "alphas_arr": np.array(lda_alphas, dtype=np.float64),
                "etas": lda_etas,
                "etas_arr": np.array(lda_etas, dtype=np.float64),
                "eta_sums": eta_sums,
                "esums_arr": np.array(eta_sums, dtype=np.float64),
                "eta_shared": float(lda_etas[0]),
                "zs_all": zs_all,
                "nzw_all": nzw_all,
                "ndz_all": ndz_all,
                "nz_all": nz_all,
                "vocab_size": vocab_size,
                "n_docs": n_docs,
            }
        if m == 4 and max(ks) <= 8:
            slots = [
                _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[s], 8, lda_etas[s])
                for s in range(4)
            ]
            return {
                "kind": "quad_zmm8",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "strides": [8, 8, 8, 8],
                "alphas": lda_alphas,
                "etas": lda_etas,
                "eta_sums": eta_sums,
                "slots": slots,
                "vocab_size": vocab_size,
            }
        if m == 4 and max(ks) <= 16:
            slots = [
                _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[s], 16, lda_etas[s])
                for s in range(4)
            ]
            return {
                "kind": "quad_zmm16",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "strides": [16, 16, 16, 16],
                "alphas": lda_alphas,
                "etas": lda_etas,
                "eta_sums": eta_sums,
                "slots": slots,
                "vocab_size": vocab_size,
            }
        if m == 2 and max(ks) <= 8:
            slots = [
                _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[s], 8, lda_etas[s])
                for s in range(2)
            ]
            return {
                "kind": "pair_zmm8",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "strides": [8, 8],
                "alphas": lda_alphas,
                "etas": lda_etas,
                "eta_sums": eta_sums,
                "slots": slots,
                "vocab_size": vocab_size,
            }
        if m == 2 and ks[0] <= 8 and ks[1] <= 12:
            slots = [
                _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[0], 8, lda_etas[0]),
                _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[1], 16, lda_etas[1]),
            ]
            return {
                "kind": "pair_zmm_8_12",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "strides": [8, 16],
                "alphas": lda_alphas,
                "etas": lda_etas,
                "eta_sums": eta_sums,
                "slots": slots,
                "vocab_size": vocab_size,
            }
        if m == 2 and ks[0] <= 8 and ks[1] <= 16:
            slots = [
                _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[0], 8, lda_etas[0]),
                _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[1], 16, lda_etas[1]),
            ]
            return {
                "kind": "pair_zmm_8_16",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "strides": [8, 16],
                "alphas": lda_alphas,
                "etas": lda_etas,
                "eta_sums": eta_sums,
                "slots": slots,
                "vocab_size": vocab_size,
            }
        if m == 2 and max(ks) <= 16:
            slots = [
                _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[s], 16, lda_etas[s])
                for s in range(2)
            ]
            return {
                "kind": "pair_zmm16",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "strides": [16, 16],
                "alphas": lda_alphas,
                "etas": lda_etas,
                "eta_sums": eta_sums,
                "slots": slots,
                "vocab_size": vocab_size,
            }
        if m == 1 and ks[0] <= 8:
            slot = _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[0], 8, lda_etas[0])
            return {
                "kind": "single_zmm8",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "strides": [8],
                "alphas": lda_alphas,
                "etas": lda_etas,
                "eta_sums": eta_sums,
                "slots": [slot],
                "vocab_size": vocab_size,
            }
        if m == 1 and ks[0] <= 12:
            slot = _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[0], 16, lda_etas[0])
            return {
                "kind": "single_zmm12",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "strides": [16],
                "alphas": lda_alphas,
                "etas": lda_etas,
                "eta_sums": eta_sums,
                "slots": [slot],
                "vocab_size": vocab_size,
            }
        if m == 1 and ks[0] <= 16:
            slot = _init_zmm_model(ws, indptr, n_docs, vocab_size, ks[0], 16, lda_etas[0])
            return {
                "kind": "single_zmm16",
                "is_zmm": True,
                "pre_eta": True,
                "indices": group_indices,
                "ks": ks,
                "strides": [16],
                "alphas": lda_alphas,
                "etas": lda_etas,
                "eta_sums": eta_sums,
                "slots": [slot],
                "vocab_size": vocab_size,
            }

    # Register-unrolled fast paths for common small topic counts (k <= 8, k <= 12)
    if m == 4 and max(ks) <= 8:
        slots = [
            _init_reg_model(ws, indptr, n_docs, vocab_size, ks[s], 8, lda_etas[s])
            for s in range(4)
        ]
        return {
            "kind": "quad_reg8",
            "indices": group_indices,
            "ks": ks,
            "strides": [8, 8, 8, 8],
            "alphas": lda_alphas,
            "etas": lda_etas,
            "eta_sums": eta_sums,
            "slots": slots,
            "vocab_size": vocab_size,
        }

    if m == 4 and max(ks) <= 12:
        slots = [
            _init_reg_model(ws, indptr, n_docs, vocab_size, ks[s], 12, lda_etas[s])
            for s in range(4)
        ]
        return {
            "kind": "quad_reg12",
            "indices": group_indices,
            "ks": ks,
            "strides": [12, 12, 12, 12],
            "alphas": lda_alphas,
            "etas": lda_etas,
            "eta_sums": eta_sums,
            "slots": slots,
            "vocab_size": vocab_size,
        }

    if m == 2 and ks[0] <= 8 and ks[1] <= 12:
        slots = [
            _init_reg_model(ws, indptr, n_docs, vocab_size, ks[0], 8, lda_etas[0]),
            _init_reg_model(ws, indptr, n_docs, vocab_size, ks[1], 12, lda_etas[1]),
        ]
        return {
            "kind": "pair_reg_8_12",
            "indices": group_indices,
            "ks": ks,
            "strides": [8, 12],
            "alphas": lda_alphas,
            "etas": lda_etas,
            "eta_sums": eta_sums,
            "slots": slots,
            "vocab_size": vocab_size,
        }

    if m == 1 and ks[0] <= 8:
        slot = _init_reg_model(ws, indptr, n_docs, vocab_size, ks[0], 8, lda_etas[0])
        return {
            "kind": "single_reg8",
            "indices": group_indices,
            "ks": ks,
            "strides": [8],
            "alphas": lda_alphas,
            "etas": lda_etas,
            "eta_sums": eta_sums,
            "slots": [slot],
            "vocab_size": vocab_size,
        }

    if m == 1 and ks[0] <= 12:
        slot = _init_reg_model(ws, indptr, n_docs, vocab_size, ks[0], 12, lda_etas[0])
        return {
            "kind": "single_reg12",
            "indices": group_indices,
            "ks": ks,
            "strides": [12],
            "alphas": lda_alphas,
            "etas": lda_etas,
            "eta_sums": eta_sums,
            "slots": [slot],
            "vocab_size": vocab_size,
        }

    # General packed fast path for arbitrary K in (12..255]
    tot_k = sum(ks)
    E2d = np.empty((vocab_size, tot_k), dtype=np.float64)
    ndz2d = np.empty((n_docs, tot_k), dtype=np.int32)
    nz_pack = np.empty(tot_k, dtype=np.int32)
    if m == 1:
        zs_pack = np.empty(n_tokens, dtype=np.uint8)
    elif m == 2:
        zs_pack = np.zeros(n_tokens, dtype=np.uint16)
    else:
        zs_pack = np.zeros(n_tokens, dtype=np.uint32)

    zs_tmp = np.empty(n_tokens, dtype=np.int32)
    off = 0
    for slot, k in enumerate(ks):
        nzw_t = np.zeros((vocab_size, k), dtype=np.int32)
        ndz = np.zeros((n_docs, k), dtype=np.int32)
        nz = np.zeros(k, dtype=np.int32)
        _kernels.init_assignments(ws, indptr, k, zs_tmp, nzw_t, ndz, nz)
        if m == 1:
            zs_pack[:] = zs_tmp
        elif m == 2:
            zs_pack |= zs_tmp.astype(np.uint16) << np.uint16(8 * slot)
        else:
            zs_pack |= zs_tmp.astype(np.uint32) << np.uint32(8 * slot)
        E2d[:, off : off + k] = nzw_t + lda_etas[slot]
        ndz2d[:, off : off + k] = ndz
        nz_pack[off : off + k] = nz
        off += k

    return {
        "kind": f"packed_{m}",
        "indices": group_indices,
        "ks": ks,
        "alphas": lda_alphas,
        "etas": lda_etas,
        "eta_sums": eta_sums,
        "zs_pack": zs_pack,
        "E": E2d.ravel(),
        "ndz_pack": ndz2d.ravel(),
        "nz_pack": nz_pack,
        "tot_k": tot_k,
        "vocab_size": vocab_size,
        "n_docs": n_docs,
    }


def _step_group(
    state: dict[str, Any],
    ws: np.ndarray,
    indptr: np.ndarray,
    rands: np.ndarray,
    rands32: np.ndarray | None = None,
) -> None:
    from autozyme.pycistopic import _kernels

    kind = state["kind"]
    ks = state["ks"]
    als = state["alphas"]
    ets = state["etas"]
    ess = state["eta_sums"]

    if kind == "octa5_zmm":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        _kernels.sample_octa5_zmm(
            ws, indptr,
            state["zs_all"], state["nzw_all"], state["ndz_all"], state["nz_all"],
            state["ks_arr"], state["lane_offs"], state["s_kA"], state["vm16"],
            state["addc"], state["bidx"], state["eidx"],
            state["alphas_arr"], state["etas_arr"], state["esums_arr"],
            rands, r32,
        )
    elif kind == "octa6_zmm":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        _kernels.sample_octa6_zmm(
            ws, indptr,
            state["zs_all"], state["nzw_all"], state["ndz_all"], state["nz_all"],
            state["ks_arr"], state["lane_offs"], state["s_is_p8"], state["vm16"],
            state["alphas_arr"], state["etas_arr"], state["esums_arr"],
            state["eta_shared"], rands, r32,
        )
    elif kind == "trio3_zmm":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        _kernels.sample_trio3_zmm(
            ws, indptr,
            state["zs_all"], state["nzw_all"], state["ndz_all"], state["nz_all"],
            state["ks_arr"], state["lane_offs"], state["s_is_p8"], state["vm16"],
            state["alphas_arr"], state["etas_arr"], state["esums_arr"],
            state["eta_shared"], rands, r32,
        )
    elif kind == "quad_zmm8":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        s0, s1, s2, s3 = state["slots"]
        _kernels.sample_quad_zmm8(
            ws, indptr,
            s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0],
            s1[0], s1[1], s1[2], s1[3], ks[1], als[1], ets[1], ess[1],
            s2[0], s2[1], s2[2], s2[3], ks[2], als[2], ets[2], ess[2],
            s3[0], s3[1], s3[2], s3[3], ks[3], als[3], ets[3], ess[3],
            rands, r32,
        )
    elif kind == "quad_zmm16":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        s0, s1, s2, s3 = state["slots"]
        _kernels.sample_quad_zmm16(
            ws, indptr,
            s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0],
            s1[0], s1[1], s1[2], s1[3], ks[1], als[1], ets[1], ess[1],
            s2[0], s2[1], s2[2], s2[3], ks[2], als[2], ets[2], ess[2],
            s3[0], s3[1], s3[2], s3[3], ks[3], als[3], ets[3], ess[3],
            rands, r32,
        )
    elif kind == "pair_zmm8":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        s0, s1 = state["slots"]
        _kernels.sample_pair_zmm8(
            ws, indptr,
            s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0],
            s1[0], s1[1], s1[2], s1[3], ks[1], als[1], ets[1], ess[1],
            rands, r32,
        )
    elif kind == "pair_zmm_8_12":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        s0, s1 = state["slots"]
        _kernels.sample_pair_zmm_8_12(
            ws, indptr,
            s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0],
            s1[0], s1[1], s1[2], s1[3], ks[1], als[1], ets[1], ess[1],
            rands, r32,
        )
    elif kind == "pair_zmm_8_16":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        s0, s1 = state["slots"]
        _kernels.sample_pair_zmm_8_16(
            ws, indptr,
            s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0],
            s1[0], s1[1], s1[2], s1[3], ks[1], als[1], ets[1], ess[1],
            rands, r32,
        )
    elif kind == "pair_zmm16":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        s0, s1 = state["slots"]
        _kernels.sample_pair_zmm16(
            ws, indptr,
            s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0],
            s1[0], s1[1], s1[2], s1[3], ks[1], als[1], ets[1], ess[1],
            rands, r32,
        )
    elif kind == "single_zmm8":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        s0 = state["slots"][0]
        _kernels.sample_single_zmm8(
            ws, indptr, s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0], rands, r32,
        )
    elif kind == "single_zmm12":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        s0 = state["slots"][0]
        _kernels.sample_single_zmm12(
            ws, indptr, s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0], rands, r32,
        )
    elif kind == "single_zmm16":
        r32 = rands32 if rands32 is not None else rands.astype(np.float32)
        s0 = state["slots"][0]
        _kernels.sample_single_zmm16(
            ws, indptr, s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0], rands, r32,
        )
    elif kind == "quad_reg8":
        s0, s1, s2, s3 = state["slots"]
        _kernels.sample_quad_reg8(
            ws, indptr,
            s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0],
            s1[0], s1[1], s1[2], s1[3], ks[1], als[1], ets[1], ess[1],
            s2[0], s2[1], s2[2], s2[3], ks[2], als[2], ets[2], ess[2],
            s3[0], s3[1], s3[2], s3[3], ks[3], als[3], ets[3], ess[3],
            rands,
        )
    elif kind == "quad_reg12":
        s0, s1, s2, s3 = state["slots"]
        _kernels.sample_quad_reg12(
            ws, indptr,
            s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0],
            s1[0], s1[1], s1[2], s1[3], ks[1], als[1], ets[1], ess[1],
            s2[0], s2[1], s2[2], s2[3], ks[2], als[2], ets[2], ess[2],
            s3[0], s3[1], s3[2], s3[3], ks[3], als[3], ets[3], ess[3],
            rands,
        )
    elif kind == "pair_reg_8_12":
        s0, s1 = state["slots"]
        _kernels.sample_pair_reg_8_12(
            ws, indptr,
            s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0],
            s1[0], s1[1], s1[2], s1[3], ks[1], als[1], ets[1], ess[1],
            rands,
        )
    elif kind == "single_reg8":
        s0 = state["slots"][0]
        _kernels.sample_single_reg8(
            ws, indptr, s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0], rands,
        )
    elif kind == "single_reg12":
        s0 = state["slots"][0]
        _kernels.sample_single_reg12(
            ws, indptr, s0[0], s0[1], s0[2], s0[3], ks[0], als[0], ets[0], ess[0], rands,
        )
    elif kind == "packed_4":
        _kernels.sample_quad_packed(
            ws, indptr, state["zs_pack"], state["E"], state["ndz_pack"], state["nz_pack"],
            ks[0], ks[1], ks[2], ks[3],
            als[0], als[1], als[2], als[3],
            ets[0], ets[1], ets[2], ets[3],
            ess[0], ess[1], ess[2], ess[3],
            rands,
        )
    elif kind == "packed_2":
        _kernels.sample_pair_packed(
            ws, indptr, state["zs_pack"], state["E"], state["ndz_pack"], state["nz_pack"],
            ks[0], ks[1],
            als[0], als[1],
            ets[0], ets[1],
            ess[0], ess[1],
            rands,
        )
    elif kind == "packed_1":
        _kernels.sample_single_fast(
            ws, indptr, state["zs_pack"], state["E"], state["ndz_pack"], state["nz_pack"],
            ks[0], als[0], ets[0], ess[0], rands,
        )
    else:
        if ws.shape[0] > 0:
            _kernels.sample_topics_exact(
                ws, indptr, state["zs"], state["nzw_t"], state["ndz"], state["nz"],
                als[0], ets[0], ess[0], rands,
            )


def _snap_group_pre_eta(state: dict[str, Any]) -> None:
    """Snap pre_eta float32 `nzw` back to exact `int + eta` (every 5 iters)."""
    if not state.get("pre_eta"):
        return
    from autozyme.pycistopic import _kernels

    if "nzw_all" in state:
        _kernels.snap_nzw_pre_eta(state["nzw_all"], state["eta_shared"])
    elif "slots" in state:
        for slot_data, et in zip(state["slots"], state["etas"]):
            _kernels.snap_nzw_pre_eta(slot_data[1], et)


def _refresh_group_E(state: dict[str, Any]) -> None:
    """Periodically snap float64 E back to exact integer + eta for very long runs."""
    if state.get("is_zmm"):
        return
    kind = state["kind"]
    if "slots" in state:
        W = state["vocab_size"]
        for slot_data, k, stride, et in zip(
            state["slots"], state["ks"], state["strides"], state["etas"]
        ):
            E2d = slot_data[1].reshape(W, stride)
            E2d[:, :k] = np.rint(E2d[:, :k] - et) + et
    elif kind.startswith("packed_"):
        E2d = state["E"].reshape(state["vocab_size"], state["tot_k"])
        off = 0
        for slot, k in enumerate(state["ks"]):
            et = state["etas"][slot]
            E2d[:, off : off + k] = np.rint(E2d[:, off : off + k] - et) + et
            off += k


def _extract_group_counts(state: dict[str, Any]) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    if state["kind"] == "exact":
        return [(state["indices"][0], state["nzw_t"], state["ndz"], state["nz"])]
    if state["kind"] in ("octa5_zmm", "octa6_zmm", "trio3_zmm"):
        W = state["vocab_size"]
        D = state["n_docs"]
        tot = 80 if state["kind"] == "octa5_zmm" else (96 if state["kind"] == "octa6_zmm" else 48)
        nzw_2d = state["nzw_all"].reshape(W, tot)
        ndz_2d = state["ndz_all"].reshape(D, tot)
        nz_all = state["nz_all"]
        lane_offs = state["lane_offs"]
        eta_sub = state["eta_shared"] if state.get("pre_eta") else 0.0
        out = []
        for slot, (idx, k) in enumerate(zip(state["indices"], state["ks"])):
            lo = int(lane_offs[slot])
            nzw_t = np.rint(nzw_2d[:, lo : lo + k] - eta_sub).astype(np.int32)
            ndz = np.ascontiguousarray(ndz_2d[:, lo : lo + k])
            nz = np.ascontiguousarray(nz_all[lo : lo + k])
            out.append((idx, nzw_t, ndz, nz))
        return out
    if "slots" in state:
        W = state["vocab_size"]
        is_zmm = bool(state.get("is_zmm"))
        has_pre_eta = bool(state.get("pre_eta"))
        out = []
        for idx, slot_data, k, stride, et in zip(
            state["indices"], state["slots"], state["ks"], state["strides"], state["etas"]
        ):
            E2d = slot_data[1].reshape(W, stride)
            if is_zmm and not has_pre_eta:
                nzw_t = np.rint(E2d[:, :k]).astype(np.int32)
            else:
                nzw_t = np.rint(E2d[:, :k] - et).astype(np.int32)
            out.append((idx, nzw_t, slot_data[2], slot_data[3]))
        return out
    E2d = state["E"].reshape(state["vocab_size"], state["tot_k"])
    ndz2d = state["ndz_pack"].reshape(state["n_docs"], state["tot_k"])
    nz_pack = state["nz_pack"]
    out = []
    off = 0
    for slot, (idx, k) in enumerate(zip(state["indices"], state["ks"])):
        et = state["etas"][slot]
        nzw_t = np.rint(E2d[:, off : off + k] - et).astype(np.int32)
        ndz = ndz2d[:, off : off + k]
        nz = nz_pack[off : off + k]
        out.append((idx, nzw_t, ndz, nz))
        off += k
    return out


def _build_groups(
    topics_list: list[int],
    n_workers: int,
    min_eta: float,
    can_super: bool = False,
) -> list[list[int]]:
    """Partition model indices into ILP-fused groups (sizes 8, 4, 2, or 1) for `n_workers`."""
    large_idxs = [i for i, k in enumerate(topics_list) if k > 255 or min_eta < 1e-4]
    pack_idxs = [i for i, k in enumerate(topics_list) if k <= 255 and min_eta >= 1e-4]
    groups: list[list[int]] = [[i] for i in large_idxs]
    if not pack_idxs:
        return groups

    pack_sorted = sorted(pack_idxs, key=lambda i: topics_list[i])

    if n_workers <= 1:
        if can_super:
            # First greedily match arbitrary-split PACKED16 pairs (kA + kB <= 16) for 5-ZMM octa5
            rem = list(pack_sorted)
            pk_pairs: list[tuple[int, int]] = []
            unpaired: list[int] = []
            lo_p, hi_p = 0, len(rem) - 1
            while lo_p <= hi_p:
                if lo_p < hi_p and topics_list[rem[lo_p]] + topics_list[rem[hi_p]] <= 16:
                    pk_pairs.append((rem[lo_p], rem[hi_p]))
                    lo_p += 1
                    hi_p -= 1
                else:
                    unpaired.append(rem[hi_p])
                    hi_p -= 1
            unp_le8 = [i for i in unpaired if topics_list[i] <= 8]
            unp_9_12 = [i for i in unpaired if 8 < topics_list[i] <= 12]
            unp_gt12 = [i for i in unpaired if topics_list[i] > 12]
            while len(pk_pairs) >= 3 and len(unp_le8) >= 1 and len(unp_9_12) >= 1:
                p0, p1, p2 = pk_pairs[0], pk_pairs[1], pk_pairs[2]
                groups.append([p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], unp_le8[0], unp_9_12[0]])
                pk_pairs = pk_pairs[3:]
                unp_le8 = unp_le8[1:]
                unp_9_12 = unp_9_12[1:]
            leftover = sorted(
                [idx for pair in pk_pairs for idx in pair] + unp_le8 + unp_9_12 + unp_gt12,
                key=lambda i: topics_list[i],
            )
            le8 = [i for i in leftover if topics_list[i] <= 8]
            m9_12 = [i for i in leftover if 8 < topics_list[i] <= 12]
            rest = [i for i in leftover if topics_list[i] > 12]
            while len(le8) >= 4 and len(m9_12) >= 4:
                groups.append(le8[:4] + m9_12[:4])
                le8 = le8[4:]
                m9_12 = m9_12[4:]
            while len(le8) >= 2 and len(m9_12) >= 2:
                groups.append(le8[:2] + m9_12[:2])
                le8 = le8[2:]
                m9_12 = m9_12[2:]
            pack_sorted = le8 + m9_12 + rest
        m = len(pack_sorted)
        pos = 0
        while m - pos >= 4:
            groups.append(pack_sorted[pos : pos + 4])
            pos += 4
        while m - pos >= 2:
            groups.append(pack_sorted[pos : pos + 2])
            pos += 2
        if pos < m:
            groups.append([pack_sorted[pos]])
        return groups

    m = len(pack_sorted)

    if m >= 4 * n_workers:
        pos = 0
        while m - pos >= 4:
            groups.append(pack_sorted[pos : pos + 4])
            pos += 4
        while m - pos >= 2:
            groups.append(pack_sorted[pos : pos + 2])
            pos += 2
        if pos < m:
            groups.append([pack_sorted[pos]])
    elif m >= 2 * n_workers:
        lo, hi = 0, m - 1
        while lo < hi:
            groups.append([pack_sorted[lo], pack_sorted[hi]])
            lo += 1
            hi -= 1
        if lo == hi:
            groups.append([pack_sorted[lo]])
    else:
        for i in reversed(pack_sorted):
            groups.append([i])

    groups.sort(key=lambda g: sum(topics_list[i] for i in g), reverse=True)
    return groups


def _fast_run_cgs_models(
    cistopic_obj: Any,
    n_topics: list[int],
    n_cpu: int = 1,
    n_iter: int = 150,
    random_state: int = 555,
    alpha: float = 50,
    alpha_by_topic: bool = True,
    eta: float = 0.1,
    eta_by_topic: bool = False,
    top_topics_coh: int = 5,
    save_path: str | None = None,
    **kwargs,
):
    """Accelerated in-process replacement for `pycisTopic.lda_models.run_cgs_models`."""
    if (
        _native_disabled()
        or not _ensure_kernels()
        or bool(_RAY_CLUSTER_KWARGS.intersection(kwargs))
        or not isinstance(random_state, (numbers.Integral, np.integer))
        or alpha <= 0
        or eta <= 0
        or n_iter < 0
    ):
        return _ORIG_TARGET(
            cistopic_obj,
            n_topics,
            n_cpu=n_cpu,
            n_iter=n_iter,
            random_state=random_state,
            alpha=alpha,
            alpha_by_topic=alpha_by_topic,
            eta=eta,
            eta_by_topic=eta_by_topic,
            top_topics_coh=top_topics_coh,
            save_path=save_path,
            **kwargs,
        )

    topics_list = [int(k) for k in n_topics]
    if not topics_list or any(k <= 0 for k in topics_list):
        return _ORIG_TARGET(
            cistopic_obj,
            n_topics,
            n_cpu=n_cpu,
            n_iter=n_iter,
            random_state=random_state,
            alpha=alpha,
            alpha_by_topic=alpha_by_topic,
            eta=eta,
            eta_by_topic=eta_by_topic,
            top_topics_coh=top_topics_coh,
            save_path=save_path,
            **kwargs,
        )

    from autozyme.pycistopic import _kernels as _K

    orig_bm = cistopic_obj.binary_matrix
    fast_csr_ok = False
    if (
        _K.csr_t_to_ws_indptr_ones is not None
        and sparse.isspmatrix_csr(orig_bm)
        and orig_bm.has_canonical_format
        and orig_bm.nnz > 0
        and np.issubdtype(orig_bm.dtype, np.integer)
        and orig_bm.indptr.dtype == np.int32
        and orig_bm.indices.dtype == np.int32
    ):
        ws_f, ind_f, dl_f_i32, ok_ones = _K.csr_t_to_ws_indptr_ones(
            orig_bm.indptr, orig_bm.indices, orig_bm.data,
            orig_bm.shape[0], orig_bm.shape[1],
        )
        if ok_ones:
            ws = ws_f
            indptr = ind_f
            vocab_size, n_docs = orig_bm.shape
            doc_lengths_col = np.asmatrix(dl_f_i32.reshape(n_docs, 1))
            doc_lengths_f = dl_f_i32.astype(np.float64).reshape(n_docs, 1)
            fast_csr_ok = True

    if not fast_csr_ok:
        transposed = orig_bm.transpose()
        binary_csr = transposed if sparse.isspmatrix_csr(transposed) else sparse.csr_matrix(transposed)
        extracted = _csr_to_ws_indptr(binary_csr)
        if extracted is None:
            return _ORIG_TARGET(
                cistopic_obj,
                n_topics,
                n_cpu=n_cpu,
                n_iter=n_iter,
                random_state=random_state,
                alpha=alpha,
                alpha_by_topic=alpha_by_topic,
                eta=eta,
                eta_by_topic=eta_by_topic,
                top_topics_coh=top_topics_coh,
                save_path=save_path,
                **kwargs,
            )
        ws, indptr = extracted
        n_docs, vocab_size = binary_csr.shape
        doc_lengths_col = np.asmatrix(binary_csr.sum(axis=1))
        del binary_csr, transposed
        doc_lengths_f = np.asarray(doc_lengths_col, dtype=np.float64)

    region_names = cistopic_obj.region_names
    cell_names = cistopic_obj.cell_names
    seed_int = int(random_state)
    n_iter_int = int(n_iter)
    n_workers = max(1, min(int(n_cpu), len(topics_list)))
    min_eta = min(eta / k if eta_by_topic else eta for k in topics_list)
    n_rand = 1024 * 1024 // 8

    results: list[Any] = [None] * len(topics_list)

    def _run_serial_blocked() -> list[Any]:
        from autozyme.pycistopic import _kernels

        n_tok = ws.shape[0]
        can_super = (
            _kernels.HAS_ZMM_SIMD
            and _kernels.sample_octa6_zmm is not None
            and not eta_by_topic
            and eta >= 1e-3
            and 50_000 <= n_tok < 8_000_000
            and max(alpha / k if alpha_by_topic else alpha for k in topics_list) < 1e4
            and (n_tok / 12.0) + _exact_eta_sum(eta, vocab_size) >= 2000.0
        )
        groups = _build_groups(topics_list, 1, min_eta, can_super=can_super)
        t0 = time.time()
        states = [
            _init_group_state(
                ws, indptr, n_docs, vocab_size, g, topics_list,
                alpha, alpha_by_topic, eta, eta_by_topic,
            )
            for g in groups
        ]
        rands = np.random.RandomState(seed_int).rand(n_rand)
        need_r32 = any(st.get("is_zmm") for st in states)
        rands32 = np.empty(n_rand, dtype=np.float32) if need_r32 else None
        shuffle_rng = np.random.RandomState(seed_int)
        use_nb_shuf = (
            _kernels.mt19937_shuffle_f64_f32 is not None
            and shuffle_rng.get_state()[0] == "MT19937"
        )
        if use_nb_shuf:
            st_rng = shuffle_rng.get_state()
            mt_state = np.ascontiguousarray(st_rng[1], dtype=np.uint32).copy()
            mt_out = np.empty(624, dtype=np.uint32)
            _kernels.mt19937_temper_only(mt_state, mt_out)
            mt_pos = int(st_rng[2])
        if len(states) <= 2:
            for it in range(n_iter_int):
                if use_nb_shuf:
                    if rands32 is not None:
                        mt_pos = _kernels.mt19937_shuffle_f64_f32(rands, rands32, mt_state, mt_out, mt_pos)
                    else:
                        mt_pos = _kernels.mt19937_shuffle_f64(rands, mt_state, mt_out, mt_pos)
                else:
                    shuffle_rng.shuffle(rands)
                    if rands32 is not None:
                        rands32[:] = rands
                for st in states:
                    _step_group(st, ws, indptr, rands, rands32)
                    if st.get("pre_eta") and (it + 1) % 10 == 0:
                        _snap_group_pre_eta(st)
                    elif (it + 1) % 200 == 0:
                        _refresh_group_E(st)
        else:
            block = min(4, max(1, n_iter_int))
            ring = [np.empty(n_rand, dtype=np.float64) for _ in range(block)]
            ring32 = [np.empty(n_rand, dtype=np.float32) for _ in range(block)] if need_r32 else None
            it = 0
            while it < n_iter_int:
                b_len = min(block, n_iter_int - it)
                for j in range(b_len):
                    if use_nb_shuf:
                        if ring32 is not None:
                            mt_pos = _kernels.mt19937_shuffle_copy_f64_f32(rands, ring[j], ring32[j], mt_state, mt_out, mt_pos)
                        else:
                            mt_pos = _kernels.mt19937_shuffle_copy_f64(rands, ring[j], mt_state, mt_out, mt_pos)
                    else:
                        shuffle_rng.shuffle(rands)
                        np.copyto(ring[j], rands)
                        if ring32 is not None:
                            ring32[j][:] = rands
                for st in states:
                    for j in range(b_len):
                        _step_group(st, ws, indptr, ring[j], ring32[j] if ring32 is not None else None)
                        if st.get("pre_eta") and (it + j + 1) % 10 == 0:
                            _snap_group_pre_eta(st)
                        elif (it + j + 1) % 200 == 0:
                            _refresh_group_E(st)
                it += b_len
        elapsed_fit = time.time() - t0
        extracted_all = []
        for st in states:
            extracted_all.extend(_extract_group_counts(st))
        # Single-pass batched CSR-bitset Mimno coherence + reused topic_word across all models on 1T
        pre_mimnos: dict[int, np.ndarray] = {}
        pre_tws: dict[int, np.ndarray] = {}
        if (
            _kernels.mimno_coherence_csr_bitset is not None
            and vocab_size >= 20
            and n_docs <= 2_000_000
            and ws.shape[0] > 0
            and len(extracted_all) > 1
        ):
            top_blocks = []
            slices = []
            off = 0
            for idx, nzw_t, _, _ in extracted_all:
                k_m = topics_list[idx]
                lda_et = eta / k_m if eta_by_topic else eta
                tw = (np.ascontiguousarray(nzw_t, dtype=np.int32).T + lda_et).astype(np.float64)
                tw /= np.sum(tw, axis=1)[:, np.newaxis]
                pre_tws[idx] = tw
                if vocab_size > 20:
                    part = np.argpartition(tw, vocab_size - 21, axis=1)
                    k21 = part[:, -21:]
                    rows = np.arange(k_m)[:, None]
                    vals21 = tw[rows, k21]
                    ord21 = np.argsort(vals21, axis=1)[:, ::-1]
                    s_vals = vals21[rows, ord21]
                    if bool(np.all(np.diff(s_vals, axis=1) < 0)):
                        tw_top = k21[rows, ord21[:, :20]].astype(np.int32, copy=False)
                    else:
                        tw_top = np.argsort(tw, axis=1)[:, -20:][:, ::-1].astype(np.int32, copy=False)
                else:
                    tw_top = np.argsort(tw, axis=1)[:, -20:][:, ::-1].astype(np.int32, copy=False)
                top_blocks.append(tw_top)
                slices.append((idx, off, off + k_m))
                off += k_m
            all_top = np.ascontiguousarray(np.vstack(top_blocks), dtype=np.int32)
            all_coh = _kernels.mimno_coherence_csr_bitset(all_top, ws, indptr, int(vocab_size), 1e-12)
            for idx, s0, s1 in slices:
                pre_mimnos[idx] = all_coh[s0:s1]
        for idx, nzw_t, ndz, nz in extracted_all:
            results[idx] = _assemble_model(
                nzw_t, ndz, nz, topics_list[idx], n_iter_int, seed_int,
                alpha, alpha_by_topic, eta, eta_by_topic, top_topics_coh,
                elapsed_fit, orig_bm, ws, indptr, doc_lengths_f, doc_lengths_col,
                cell_names, region_names, save_path,
                precomputed_mimno=pre_mimnos.get(idx),
                precomputed_topic_word=pre_tws.get(idx),
            )
        return results

    if n_workers == 1:
        return _run_serial_blocked()

    with _verified_single_thread_blas() as blas_ok:
        eff_workers = n_workers if blas_ok else 1
        if eff_workers == 1:
            return _run_serial_blocked()

        groups = _build_groups(topics_list, eff_workers, min_eta)
        n_groups = len(groups)

        # Shared 16-slot ring buffer filled asynchronously by ONE producer thread whenever
        # all groups execute concurrently (n_groups <= eff_workers), avoiding GIL contention
        # across worker shuffles and eliminating any queued-worker ring deadlock.
        if n_groups > eff_workers:
            base_rands = np.random.RandomState(seed_int).rand(n_rand)

            def _run_group_queued(g: list[int]) -> list[tuple[int, Any]]:
                from autozyme.pycistopic import _kernels

                t0 = time.time()
                st = _init_group_state(
                    ws, indptr, n_docs, vocab_size, g, topics_list,
                    alpha, alpha_by_topic, eta, eta_by_topic,
                )
                rands_local = base_rands.copy()
                rands32_local = np.empty(n_rand, dtype=np.float32) if st.get("is_zmm") else None
                shuf_local = np.random.RandomState(seed_int)
                use_nb_q = (
                    _kernels.mt19937_shuffle_f64_f32 is not None
                    and shuf_local.get_state()[0] == "MT19937"
                )
                if use_nb_q:
                    st_q = shuf_local.get_state()
                    mt_q = np.ascontiguousarray(st_q[1], dtype=np.uint32).copy()
                    mo_q = np.empty(624, dtype=np.uint32)
                    _kernels.mt19937_temper_only(mt_q, mo_q)
                    mp_q = int(st_q[2])
                for it in range(n_iter_int):
                    if use_nb_q:
                        if rands32_local is not None:
                            mp_q = _kernels.mt19937_shuffle_f64_f32(rands_local, rands32_local, mt_q, mo_q, mp_q)
                        else:
                            mp_q = _kernels.mt19937_shuffle_f64(rands_local, mt_q, mo_q, mp_q)
                    else:
                        shuf_local.shuffle(rands_local)
                        if rands32_local is not None:
                            rands32_local[:] = rands_local
                    _step_group(st, ws, indptr, rands_local, rands32_local)
                    if st.get("pre_eta") and (it + 1) % 10 == 0:
                        _snap_group_pre_eta(st)
                    elif (it + 1) % 200 == 0:
                        _refresh_group_E(st)
                elapsed_fit = time.time() - t0
                return [
                    (
                        idx,
                        _assemble_model(
                            nzw_t, ndz, nz, topics_list[idx], n_iter_int, seed_int,
                            alpha, alpha_by_topic, eta, eta_by_topic, top_topics_coh,
                            elapsed_fit, orig_bm, ws, indptr, doc_lengths_f, doc_lengths_col,
                            cell_names, region_names, save_path,
                        ),
                    )
                    for idx, nzw_t, ndz, nz in _extract_group_counts(st)
                ]

            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                for fut in [pool.submit(_run_group_queued, g) for g in groups]:
                    for idx, m_obj in fut.result():
                        results[idx] = m_obj
            return results

        ring_size = min(8, max(1, n_iter_int))
        ring = [np.empty(n_rand, dtype=np.float64) for _ in range(ring_size)]
        ring32 = [np.empty(n_rand, dtype=np.float32) for _ in range(ring_size)]
        prod_cond = threading.Condition()
        work_cond = threading.Condition()
        produced = [0]
        worker_done = [0] * n_groups
        workers_waiting = [0]
        prod_need = [0]
        abort_flag = [False]
        prod_err: list[BaseException | None] = [None]

        def _producer() -> None:
            try:
                from autozyme.pycistopic import _kernels

                rands_cur = np.random.RandomState(seed_int).rand(n_rand)
                shuf_rng = np.random.RandomState(seed_int)
                use_nb = (
                    _kernels.mt19937_shuffle_copy_f64_f32 is not None
                    and shuf_rng.get_state()[0] == "MT19937"
                )
                if use_nb:
                    st_rng = shuf_rng.get_state()
                    mt_state = np.ascontiguousarray(st_rng[1], dtype=np.uint32).copy()
                    mt_out = np.empty(624, dtype=np.uint32)
                    _kernels.mt19937_temper_only(mt_state, mt_out)
                    mt_pos = int(st_rng[2])
                for it in range(n_iter_int):
                    slot = it % ring_size
                    if it >= ring_size:
                        need = it - ring_size + 1
                        if min(worker_done) < need:
                            with prod_cond:
                                prod_need[0] = need
                                while not abort_flag[0] and min(worker_done) < need:
                                    prod_cond.wait()
                                prod_need[0] = 0
                                if abort_flag[0]:
                                    return
                    if use_nb:
                        mt_pos = _kernels.mt19937_shuffle_copy_f64_f32(
                            rands_cur, ring[slot], ring32[slot], mt_state, mt_out, mt_pos
                        )
                    else:
                        shuf_rng.shuffle(rands_cur)
                        np.copyto(ring[slot], rands_cur)
                        ring32[slot][:] = rands_cur
                    produced[0] = it + 1
                    if workers_waiting[0] > 0:
                        with work_cond:
                            work_cond.notify_all()
            except BaseException as exc:
                prod_err[0] = exc
                abort_flag[0] = True
                with work_cond:
                    work_cond.notify_all()

        prod_thread = threading.Thread(target=_producer, daemon=True)
        prod_thread.start()

        def _run_group_worker(g_id: int, g: list[int]) -> list[tuple[int, Any]]:
            try:
                from autozyme.pycistopic import _kernels

                t0 = time.time()
                st = _init_group_state(
                    ws, indptr, n_docs, vocab_size, g, topics_list,
                    alpha, alpha_by_topic, eta, eta_by_topic,
                )
                for it in range(n_iter_int):
                    if produced[0] <= it:
                        with work_cond:
                            workers_waiting[0] += 1
                            try:
                                while not abort_flag[0] and produced[0] <= it:
                                    work_cond.wait()
                            finally:
                                workers_waiting[0] -= 1
                            if abort_flag[0]:
                                raise RuntimeError("rands producer aborted")
                    elif abort_flag[0]:
                        raise RuntimeError("rands producer aborted")
                    slot_i = it % ring_size
                    _step_group(st, ws, indptr, ring[slot_i], ring32[slot_i])
                    worker_done[g_id] = it + 1
                    need_now = prod_need[0]
                    if need_now > 0 and min(worker_done) >= need_now:
                        with prod_cond:
                            prod_cond.notify()
                    if st.get("pre_eta") and (it + 1) % 10 == 0:
                        _snap_group_pre_eta(st)
                    elif (it + 1) % 200 == 0:
                        _refresh_group_E(st)
                elapsed_fit = time.time() - t0
                extracted_g = _extract_group_counts(st)
                pre_mimnos_g: dict[int, np.ndarray] = {}
                pre_tws_g: dict[int, np.ndarray] = {}
                if (
                    _kernels.mimno_coherence_csr_bitset is not None
                    and vocab_size >= 20
                    and n_docs <= 2_000_000
                    and ws.shape[0] > 0
                    and len(extracted_g) > 1
                ):
                    top_blocks_g = []
                    slices_g = []
                    off_g = 0
                    for idx, nzw_t, _, _ in extracted_g:
                        k_m = topics_list[idx]
                        lda_et = eta / k_m if eta_by_topic else eta
                        tw = (np.ascontiguousarray(nzw_t, dtype=np.int32).T + lda_et).astype(np.float64)
                        tw /= np.sum(tw, axis=1)[:, np.newaxis]
                        pre_tws_g[idx] = tw
                        if vocab_size > 20:
                            part = np.argpartition(tw, vocab_size - 21, axis=1)
                            k21 = part[:, -21:]
                            rows = np.arange(k_m)[:, None]
                            vals21 = tw[rows, k21]
                            ord21 = np.argsort(vals21, axis=1)[:, ::-1]
                            s_vals = vals21[rows, ord21]
                            if bool(np.all(np.diff(s_vals, axis=1) < 0)):
                                tw_top = k21[rows, ord21[:, :20]].astype(np.int32, copy=False)
                            else:
                                tw_top = np.argsort(tw, axis=1)[:, -20:][:, ::-1].astype(np.int32, copy=False)
                        else:
                            tw_top = np.argsort(tw, axis=1)[:, -20:][:, ::-1].astype(np.int32, copy=False)
                        top_blocks_g.append(tw_top)
                        slices_g.append((idx, off_g, off_g + k_m))
                        off_g += k_m
                    all_top_g = np.ascontiguousarray(np.vstack(top_blocks_g), dtype=np.int32)
                    all_coh_g = _kernels.mimno_coherence_csr_bitset(all_top_g, ws, indptr, int(vocab_size), 1e-12)
                    for idx, s0, s1 in slices_g:
                        pre_mimnos_g[idx] = all_coh_g[s0:s1]
                assembled = []
                for idx, nzw_t, ndz, nz in extracted_g:
                    m_obj = _assemble_model(
                        nzw_t, ndz, nz, topics_list[idx], n_iter_int, seed_int,
                        alpha, alpha_by_topic, eta, eta_by_topic, top_topics_coh,
                        elapsed_fit, orig_bm, ws, indptr, doc_lengths_f, doc_lengths_col,
                        cell_names, region_names, save_path,
                        precomputed_mimno=pre_mimnos_g.get(idx),
                        precomputed_topic_word=pre_tws_g.get(idx),
                    )
                    assembled.append((idx, m_obj))
                return assembled
            except BaseException:
                abort_flag[0] = True
                with prod_cond:
                    prod_cond.notify_all()
                with work_cond:
                    work_cond.notify_all()
                raise

        try:
            with ThreadPoolExecutor(max_workers=min(eff_workers, n_groups)) as pool:
                futs = [pool.submit(_run_group_worker, gid, g) for gid, g in enumerate(groups)]
                for fut in futs:
                    for idx, m_obj in fut.result():
                        results[idx] = m_obj
        finally:
            abort_flag[0] = True
            with prod_cond:
                prod_cond.notify_all()
            with work_cond:
                work_cond.notify_all()
            prod_thread.join(timeout=5.0)
        if prod_err[0] is not None:
            raise prod_err[0]
    return results


def _smoke_load(task_dir: str, tier: str = "small", threads: int = 1) -> dict[str, Any]:
    """Load tier input identically for baseline and patched (no precomputation)."""
    root = Path(task_dir)
    if str(root / "attest") not in sys.path:
        sys.path.insert(0, str(root / "attest"))
    os.environ["ZYME_THREADS"] = str(threads)
    import smoke as _smoke_mod

    return {"obj": _smoke_mod.load(root, tier=tier), "threads": int(threads), "smoke": _smoke_mod}


def _smoke_call(ctx: dict[str, Any]) -> Any:
    """Execute the canonical upstream API call under the active patch."""
    from pycisTopic.lda_models import run_cgs_models

    return run_cgs_models(
        ctx["obj"],
        list(range(5, 13)),
        n_cpu=int(ctx["threads"]),
        random_state=int(os.getenv("ZYME_RANDOM_SEED", "42")),
    )


def _smoke_save(result: Any, out_dir: str, *, tier: str = "small") -> None:
    """Persist outputs matching reference.py for evaluate.py."""
    import smoke as _smoke_mod

    _smoke_mod.save(result, out_dir, tier=tier)


register_patch(
    name="pycistopic",
    targets=[
        ("pycisTopic.lda_models", "run_cgs_models", _fast_run_cgs_models),
    ],
    prepare=_prepare,
    tested_against="pycisTopic 2.0a (787ce422)",
    smoke={"load": _smoke_load, "call": _smoke_call, "save": _smoke_save},
)
