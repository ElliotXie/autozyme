# Lifted from autozyme task `test_pertpy`.
"""Opt-in Pertpy distance acceleration."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading
import functools
import json
import os
from pathlib import Path

from autozyme._core import register_patch


def _load_input(path):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits

    with np.load(path, allow_pickle=False) as ds:
        counts = ds["counts"].astype(np.float64)
        labels = ds["labels"]
    counts *= 1e4 / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    np.log1p(counts, out=counts)
    with threadpool_limits(limits=1):
        pcs = PCA(n_components=50, svd_solver="covariance_eigh").fit_transform(counts)
    obs = pd.DataFrame({"perturbation": pd.Categorical(labels)}, index=np.arange(len(labels)).astype(str))
    return ad.AnnData(obs=obs, obsm={"X_pca": pcs})


def _smoke_load(task_dir, tier="small", threads=None):
    import pertpy as pt
    import yaml
    import numba

    budget = threads or os.environ.get("ZYME_THREADS")
    if budget:
        numba.set_num_threads(int(budget))

    root = Path(task_dir)
    entries = yaml.safe_load((root / "task.yaml").read_text(encoding="utf-8"))["datasets"]
    entry = next(d for d in entries if d["tier"] == tier)
    overlay = json.loads(os.environ.get("ZYME_REMOTE_DATA_PATHS_JSON") or "{}")
    path = overlay.get(tier) or root / entry["path"]
    return pt.tl.Distance("edistance"), _load_input(path)


def _smoke_call(ctx):
    distance, adata = ctx
    return distance.pairwise(adata, groupby="perturbation", show_progressbar=False)


def _smoke_save(result, out_dir, **kwargs):
    import numpy as np

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "distances.npz", distances=result.to_numpy(),
             rows=np.asarray(result.index, dtype=str), cols=np.asarray(result.columns, dtype=str),
             metadata=np.asarray([type(result).__name__, result.name, result.index.name,
                                  result.columns.name, str(result.index.dtype), str(result.columns.dtype)]))


def _native_disabled():
    return os.environ.get("AUTOZYME_DISABLE_NATIVE", "").strip().lower() in ("1", "true", "on", "yes")


_POOL_CACHE: dict[tuple[int, int], ThreadPoolExecutor] = {}


def _get_pool(n_threads: int) -> ThreadPoolExecutor:
    pid = os.getpid()
    key = (pid, n_threads)
    pool = _POOL_CACHE.get(key)
    if pool is None:
        for k in list(_POOL_CACHE.keys()):
            if k[0] != pid:
                _POOL_CACHE.pop(k, None)
        pool = ThreadPoolExecutor(max_workers=n_threads)
        _POOL_CACHE[key] = pool
    return pool


@functools.lru_cache(maxsize=1)
def _blas():
    from threadpoolctl import ThreadpoolController
    return ThreadpoolController().select(user_api="blas")


_blas_lock = threading.Lock()
_blas_depth = 0
_blas_ctx = None


@contextmanager
def _single_blas():
    global _blas_depth, _blas_ctx
    with _blas_lock:
        if _blas_depth == 0:
            _blas_ctx = _blas().limit(limits=1)
            _blas_ctx.__enter__()
        _blas_depth += 1
    try:
        yield
    finally:
        with _blas_lock:
            _blas_depth -= 1
            if _blas_depth == 0:
                try:
                    _blas_ctx.__exit__(None, None, None)
                finally:
                    _blas_ctx = None


@contextmanager
def _weighted_blas(workers):
    # Keep an overlapping single-thread region's limit intact. Otherwise
    # exclude limit transitions for the duration of the weighted products.
    with _blas_lock:
        if _blas_depth == 0:
            with _blas().limit(limits=workers):
                yield
            return
    with _single_blas():
        yield


@functools.lru_cache(maxsize=1)
def _kernels_mod():
    from . import _kernels
    return _kernels


@functools.lru_cache(maxsize=1)
def _blocked_kernel():
    k = _kernels_mod()
    return k.compute_worker_avx512 if k.HAS_AVX512F else k.compute_worker_portable


@functools.lru_cache(maxsize=1)
def _kernels_f32_mod():
    from . import _kernels_f32
    return _kernels_f32


@functools.lru_cache(maxsize=1)
def _blocked_kernel_f32():
    k = _kernels_f32_mod()
    return k.compute_worker_f32_avx512 if k.HAS_AVX512F else k.compute_worker_f32_portable


@functools.lru_cache(maxsize=1)
def _kernels_aux_mod():
    from . import _kernels_aux
    return _kernels_aux


@functools.lru_cache(maxsize=1)
def _direct_small_kernel():
    k = _kernels_aux_mod()
    return k.direct_small_avx512 if k.HAS_AVX512F else k.direct_small_portable


@functools.lru_cache(maxsize=1)
def _onesided_kernel():
    k = _kernels_aux_mod()
    return k.onesided_worker_avx512 if k.HAS_AVX512F else k.onesided_worker_portable


@functools.lru_cache(maxsize=1)
def _pair_kernel():
    return _kernels_mod().pair_kernel


@functools.lru_cache(maxsize=1)
def _direct_kernel():
    return _kernels_mod().direct_kernel


def _build_block_spans(starts, width):
    import numpy as np

    n_total = int(starts[-1])
    n_groups = len(starts) - 1
    n_blocks = (n_total + width - 1) // width
    blk_s0 = np.empty(n_blocks, dtype=np.int32)
    blk_s1 = np.empty(n_blocks, dtype=np.int32)
    span_grp = []
    span_lo = []
    span_hi = []
    g = 0
    for b in range(n_blocks):
        b0 = b * width
        b1 = min(b0 + width, n_total)
        blk_s0[b] = len(span_grp)
        while g < n_groups and starts[g + 1] <= b0:
            g += 1
        gg = g
        while gg < n_groups and starts[gg] < b1:
            lo = max(int(starts[gg]), b0) - b0
            hi = min(int(starts[gg + 1]), b1) - b0
            if hi > lo:
                span_grp.append(gg)
                span_lo.append(lo)
                span_hi.append(hi)
            gg += 1
        blk_s1[b] = len(span_grp)
    return (
        n_blocks,
        blk_s0,
        blk_s1,
        np.asarray(span_grp, dtype=np.int32),
        np.asarray(span_lo, dtype=np.int32),
        np.asarray(span_hi, dtype=np.int32),
    )


def _portable_means(x, norms, starts, left, right, cutoff):
    # With NUMBA_DISABLE_JIT, upstream's nested scalar loops run in Python.
    # Use bounded NumPy products, including a direct correction near zero.
    import numpy as np

    result = np.empty(len(left))
    width = 384
    for p, (u, v) in enumerate(zip(left, right)):
        total = 0.0
        for i in range(starts[u], starts[u + 1], width):
            a = x[i:min(i + width, starts[u + 1])]
            for j in range(i if u == v else starts[v], starts[v + 1], width):
                b = x[j:min(j + width, starts[v + 1])]
                d = a @ b.T
                d *= -2
                d += norms[i:i + len(a), None]
                d += norms[None, j:j + len(b)]
                if i == j:
                    np.fill_diagonal(d, np.inf)
                if d.min() <= cutoff:
                    rows, cols = np.nonzero(d <= cutoff)
                    for first in range(0, len(rows), width):
                        r = rows[first:first + width]
                        c = cols[first:first + width]
                        delta = a[r] - b[c]
                        d[r, c] = np.einsum("ij,ij->i", delta, delta)
                if i == j:
                    np.fill_diagonal(d, 0)
                total += np.sqrt(d, out=d).sum() * (2 if u == v and i != j else 1)
        result[p] = total / ((starts[u + 1] - starts[u]) * (starts[v + 1] - starts[v]))
    return result


def _pairwise_global_means(x, norms, sizes, starts, cutoff, show_progressbar=False):
    import numpy as np
    from numba import get_num_threads

    n_groups = len(sizes)
    workers = max(1, int(get_num_threads()))
    n_total = len(x)
    width = 256
    while width > 64:
        nb = (n_total + width - 1) // width
        if nb * (nb + 1) // 2 >= 2 * workers:
            break
        width //= 2

    n_blocks, blk_s0, blk_s1, span_grp, span_lo, span_hi = _build_block_spans(starts, width)
    n_tiles = n_blocks * (n_blocks + 1) // 2
    eff_workers = 1 if n_total <= 512 else min(workers, max(1, n_tiles // 2 if n_total <= 2048 else n_tiles))
    kernel = _blocked_kernel()
    dgemm_addr = np.int64(_kernels_mod().get_blas_addr("dgemm"))

    bi_ranges = [(0, n_blocks)]
    if show_progressbar and n_blocks > 8:
        step = max(1, n_blocks // 32)
        bi_ranges = [(b, min(b + step, n_blocks)) for b in range(0, n_blocks, step)]
        from pertpy.tools._distances._distances import track
        bi_ranges = track(bi_ranges)

    with _single_blas():
        if eff_workers == 1:
            sums = np.zeros((n_groups, n_groups), dtype=np.float64)
            for b0, b1 in bi_ranges:
                kernel(x, norms, width, cutoff, dgemm_addr, n_blocks, blk_s0, blk_s1,
                       span_grp, span_lo, span_hi, 0, 1, b0, b1, sums)
        else:
            locals_list = [np.zeros((n_groups, n_groups), dtype=np.float64) for _ in range(eff_workers)]
            # Ensure single-threaded compilation / disk-cache load before parallel launch.
            if not kernel.signatures:
                kernel(x, norms, width, cutoff, dgemm_addr, n_blocks, blk_s0, blk_s1,
                       span_grp, span_lo, span_hi, 0, eff_workers, 0, 0, locals_list[0])
            pool = _get_pool(eff_workers)
            for b0, b1 in bi_ranges:
                futs = [
                    pool.submit(
                        kernel, x, norms, width, cutoff, dgemm_addr, n_blocks, blk_s0, blk_s1,
                        span_grp, span_lo, span_hi, tid, eff_workers, b0, b1, locals_list[tid],
                    )
                    for tid in range(eff_workers)
                ]
                for f in futs:
                    f.result()
            sums = locals_list[0]
            for extra in locals_list[1:]:
                sums += extra
    return sums


def _pairwise_global_means_f32(x, norms, sizes, starts, cutoff, show_progressbar=False):
    import numpy as np
    from numba import get_num_threads

    n_groups = len(sizes)
    workers = max(1, int(get_num_threads()))
    n_total = len(x)
    width = 384
    while width > 64:
        nb = (n_total + width - 1) // width
        if nb * (nb + 1) // 2 >= 2 * workers:
            break
        width //= 2

    n_blocks, blk_s0, blk_s1, span_grp, span_lo, span_hi = _build_block_spans(starts, width)
    n_tiles = n_blocks * (n_blocks + 1) // 2
    eff_workers = min(workers, max(1, n_tiles))
    kernel = _blocked_kernel_f32()
    sgemm_addr = np.int64(_kernels_f32_mod().get_blas_addr("sgemm"))

    bi_ranges = [(0, n_blocks)]
    if show_progressbar and n_blocks > 8:
        step = max(1, n_blocks // 32)
        bi_ranges = [(b, min(b + step, n_blocks)) for b in range(0, n_blocks, step)]
        from pertpy.tools._distances._distances import track
        bi_ranges = track(bi_ranges)

    with _single_blas():
        if eff_workers == 1:
            sums = np.zeros((n_groups, n_groups), dtype=np.float64)
            for b0, b1 in bi_ranges:
                kernel(x, norms, width, cutoff, sgemm_addr, n_blocks, blk_s0, blk_s1,
                       span_grp, span_lo, span_hi, 0, 1, b0, b1, sums)
        else:
            locals_list = [np.zeros((n_groups, n_groups), dtype=np.float64) for _ in range(eff_workers)]
            if not kernel.signatures:
                kernel(x, norms, width, cutoff, sgemm_addr, n_blocks, blk_s0, blk_s1,
                       span_grp, span_lo, span_hi, 0, eff_workers, 0, 0, locals_list[0])
            pool = _get_pool(eff_workers)
            for b0, b1 in bi_ranges:
                futs = [
                    pool.submit(
                        kernel, x, norms, width, cutoff, sgemm_addr, n_blocks, blk_s0, blk_s1,
                        span_grp, span_lo, span_hi, tid, eff_workers, b0, b1, locals_list[tid],
                    )
                    for tid in range(eff_workers)
                ]
                for f in futs:
                    f.result()
            sums = locals_list[0]
            for extra in locals_list[1:]:
                sums += extra
    return sums


def _try_dedup_pairwise_means(x, norms, sizes, cutoff, show_progressbar=False):
    import numpy as np
    from numba import get_num_threads

    n_total = len(x)
    n_groups = len(sizes)
    if n_total < 1024:
        return None
    # O(1) strided norm pre-filter (< 0.2 ms): skip full dedup when no duplicates exist.
    step = max(1, n_total // 4096)
    sample = norms[::step]
    if len(np.unique(sample)) > 0.985 * len(sample):
        return None

    view = x.view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).ravel()
    _, uniq_idx, inv, counts = np.unique(view, return_index=True, return_inverse=True, return_counts=True)
    if len(uniq_idx) > 0.96 * n_total:
        return None

    is_s_u = counts > 1
    n_s = int(is_s_u.sum())
    if n_s == 0 or n_s * n_groups > 16_000_000:
        return None

    is_p_cell = counts[inv] == 1
    p_cells = np.flatnonzero(is_p_cell)
    cell_grp = np.repeat(np.arange(n_groups, dtype=np.int32), sizes)
    p_sizes = np.bincount(cell_grp[p_cells], minlength=n_groups).astype(np.int64)

    s_u_ids = np.flatnonzero(is_s_u)
    xs = np.ascontiguousarray(x[uniq_idx[s_u_ids]])
    norms_s = np.ascontiguousarray(norms[uniq_idx[s_u_ids]])
    s_map = np.full(len(counts), -1, dtype=np.int32)
    s_map[s_u_ids] = np.arange(n_s, dtype=np.int32)
    s_cells = np.flatnonzero(~is_p_cell)
    w_mat = np.zeros((n_s, n_groups), dtype=np.float64)
    np.add.at(w_mat, (s_map[inv[s_cells]], cell_grp[s_cells]), 1.0)

    sums = np.zeros((n_groups, n_groups), dtype=np.float64)
    km = _kernels_mod()
    dgemm_addr = np.int64(km.get_blas_addr("dgemm"))
    workers = max(1, int(get_num_threads()))
    width = 256

    # Term 1 (P x P) and Term 2 (S x P)
    if len(p_cells) > 0:
        xp = np.ascontiguousarray(x[p_cells])
        norms_p = np.ascontiguousarray(norms[p_cells])
        p_starts = np.r_[0, p_sizes.cumsum()]
        sums += _pairwise_global_means(xp, norms_p, p_sizes, p_starts, cutoff, show_progressbar)

        n_blocks_p, blk_s0, blk_s1, span_grp, span_lo, span_hi = _build_block_spans(p_starts, width)
        n_blocks_s = (n_s + width - 1) // width
        eff_workers = min(workers, max(1, n_blocks_s))
        sp_kernel = km.compute_sp_worker_avx512 if km.HAS_AVX512F else km.compute_sp_worker_portable
        out_a = np.zeros((n_s, n_groups), dtype=np.float64)
        with _single_blas():
            if eff_workers == 1:
                sp_kernel(xs, norms_s, xp, norms_p, width, cutoff, dgemm_addr,
                          n_blocks_p, blk_s0, blk_s1, span_grp, span_lo, span_hi, 0, 1, out_a)
            else:
                if not sp_kernel.signatures:
                    sp_kernel(xs[:0], norms_s[:0], xp, norms_p, width, cutoff, dgemm_addr,
                              n_blocks_p, blk_s0, blk_s1, span_grp, span_lo, span_hi, 0, eff_workers, out_a)
                pool = _get_pool(eff_workers)
                futs = [
                    pool.submit(
                        sp_kernel, xs, norms_s, xp, norms_p, width, cutoff, dgemm_addr,
                        n_blocks_p, blk_s0, blk_s1, span_grp, span_lo, span_hi, tid, eff_workers, out_a,
                    )
                    for tid in range(eff_workers)
                ]
                for f in futs:
                    f.result()
        with _weighted_blas(workers):
            sp_sums = w_mat.T @ out_a
        sums += sp_sums + sp_sums.T

    # Term 3 (S x S): tiled W^T D_SS W in pure NumPy/BLAS (zero extra JIT, O(N_S*G) RAM)
    dw = np.zeros((n_s, n_groups), dtype=np.float64)
    n_blocks_s = (n_s + width - 1) // width
    with _weighted_blas(workers):
        for bi in range(n_blocks_s):
            i0 = bi * width
            i1 = min(i0 + width, n_s)
            a_s = xs[i0:i1]
            na_s = norms_s[i0:i1, None]
            for bj in range(bi, n_blocks_s):
                j0 = bj * width
                j1 = min(j0 + width, n_s)
                b_s = xs[j0:j1]
                d = a_s @ b_s.T
                d *= -2.0
                d += na_s
                d += norms_s[None, j0:j1]
                if bi == bj:
                    np.fill_diagonal(d, np.inf)
                if d.min() <= cutoff:
                    rows, cols = np.nonzero(d <= cutoff)
                    for first in range(0, len(rows), width):
                        rr = rows[first:first + width]
                        cc = cols[first:first + width]
                        delta = a_s[rr] - b_s[cc]
                        d[rr, cc] = np.einsum("ij,ij->i", delta, delta)
                if bi == bj:
                    np.fill_diagonal(d, 0.0)
                np.sqrt(d, out=d)
                dw[i0:i1] += d @ w_mat[j0:j1]
                if bi < bj:
                    dw[j0:j1] += d.T @ w_mat[i0:i1]
        sums += w_mat.T @ dw
    return sums


def _onesided_global_means(x, norms, sizes, starts, cutoff):
    import numpy as np
    from numba import get_num_threads

    n_groups = len(sizes) - 1
    workers = max(1, int(get_num_threads()))
    sel0 = int(starts[n_groups])
    n_sel = int(starts[n_groups + 1]) - sel0

    width = 256
    while width > 64:
        nb_all = (sel0 + width - 1) // width
        nb_sel = (n_sel + width - 1) // width
        n_tasks = nb_all * nb_sel + int((((sizes + width - 1) // width) * (((sizes + width - 1) // width) + 1) // 2).sum())
        if n_tasks >= 2 * workers:
            break
        width //= 2

    n_blocks_all, blk_s0, blk_s1, span_grp, span_lo, span_hi = _build_block_spans(starts[:n_groups + 1], width)
    nb_sel = (n_sel + width - 1) // width
    n_tasks = n_blocks_all * nb_sel + int((((sizes + width - 1) // width) * (((sizes + width - 1) // width) + 1) // 2).sum())
    eff_workers = 1 if len(x) <= 512 else min(workers, max(1, n_tasks))

    kernel = _onesided_kernel()
    dgemm_addr = np.int64(_kernels_aux_mod().get_blas_addr("dgemm"))

    with _single_blas():
        if eff_workers == 1:
            within = np.zeros(n_groups + 1, dtype=np.float64)
            between = np.zeros(n_groups, dtype=np.float64)
            kernel(x, norms, starts, n_groups, width, cutoff, dgemm_addr,
                   n_blocks_all, blk_s0, blk_s1, span_grp, span_lo, span_hi,
                   0, 1, within, between)
        else:
            w_list = [np.zeros(n_groups + 1, dtype=np.float64) for _ in range(eff_workers)]
            b_list = [np.zeros(n_groups, dtype=np.float64) for _ in range(eff_workers)]
            if not kernel.signatures:
                kernel(x, norms, starts, n_groups, width, cutoff, dgemm_addr,
                       0, blk_s0, blk_s1, span_grp, span_lo, span_hi,
                       eff_workers, eff_workers, w_list[0], b_list[0])
            pool = _get_pool(eff_workers)
            futs = [
                pool.submit(
                    kernel, x, norms, starts, n_groups, width, cutoff, dgemm_addr,
                    n_blocks_all, blk_s0, blk_s1, span_grp, span_lo, span_hi,
                    tid, eff_workers, w_list[tid], b_list[tid],
                )
                for tid in range(eff_workers)
            ]
            for f in futs:
                f.result()
            within = w_list[0]
            between = b_list[0]
            for tid in range(1, eff_workers):
                within += w_list[tid]
                between += b_list[tid]
    sizes_f = sizes.astype(np.float64)
    within_means = within / (sizes_f * sizes_f)
    between_means = between / (sizes_f[:n_groups] * sizes_f[n_groups])
    return within_means, between_means


def _means(x, sizes, left, right, show_progressbar=False):
    import numpy as np
    from numba import get_num_threads

    if not np.isfinite(x).all():
        return None
    x -= x[0].copy()
    norms = np.einsum("ij,ij->i", x, x)
    scale = norms.max()
    if not np.isfinite(scale) or scale > np.finfo(float).max / 8:
        return None
    cutoff = scale * np.finfo(float).eps * (x.shape[1] + 2) * 256
    starts = np.r_[0, sizes.cumsum()]
    from numba import config
    if config.DISABLE_JIT:
        with _single_blas():
            return _portable_means(x, norms, starts, left, right, cutoff)
    width = 160
    while True:
        blocks = (sizes + width - 1) // width
        ends = (blocks[left] * blocks[right]).cumsum()
        if ends[-1] >= 2 * get_num_threads() or width <= 32:
            break
        width //= 2
    batch = 4096 if show_progressbar else 65536
    batches = range(0, len(left), batch)
    if show_progressbar:
        from pertpy.tools._distances._distances import track
        batches = track(batches)
    sums = np.empty(len(left))
    with _single_blas():
        for first in batches:
            sl = slice(first, first + batch)
            stop = ends[sl] - (ends[first - 1] if first else 0)
            totals = _pair_kernel()(x, norms, starts, left[sl], right[sl], stop, width, cutoff)
            sums[sl] = np.add.reduceat(totals, np.r_[0, stop[:-1]])
    return sums / (sizes[left] * sizes[right])


def _eligible(x):
    import numpy as np
    return (type(x) is np.ndarray and x.ndim == 2 and x.size
            and x.dtype in (np.float32, np.float64))


def _screen(self, adata, groupby, groups=None, *, onesided=False, selected_group=None,
            bootstrap=False, n_bootstrap=100, random_state=0, show_progressbar=True,
            n_jobs=-1, **kwargs):
    import numpy as np
    import pandas as pd
    from pertpy.tools._distances import _distances as mod

    from numba import config, get_num_threads
    if (bootstrap or kwargs or (_native_disabled() and not config.DISABLE_JIT)
            or self.metric != "edistance"
            or type(self.metric_fct) is not mod.Edistance
            or self.metric_fct.cell_wise_metric != "euclidean"):
        return None
    data = adata.layers[self.layer_key] if self.layer_key else adata.obsm[self.obsm_key]
    if not _eligible(data):
        return None
    labels = adata.obs[groupby]
    groups = labels.unique() if groups is None else groups
    n = len(groups)
    if not n or (onesided and selected_group is None):
        return None
    keys = [*groups, selected_group] if onesided else groups
    indices = mod._group_indices(labels, keys)
    sizes = np.array([len(idx) for idx in indices])
    if not sizes.all():
        return None
    concat_idx = np.concatenate(indices)
    workers = max(1, int(get_num_threads()))

    # Native float32 SGEMM + float64 norms + unbiased AVX-512 vsqrtps fast path for float32 embeddings.
    if (data.dtype == np.float32 and not onesided and not config.DISABLE_JIT
            and n * n * workers <= 16_000_000 and len(concat_idx) >= 512):
        x32 = np.ascontiguousarray(data[concat_idx], dtype=np.float32)
        norms64 = np.einsum("ij,ij->i", x32, x32, dtype=np.float64)
        if not np.isfinite(norms64).all():
            return None
        scale64 = float(norms64.max())
        # Only center when mean magnitude is large relative to spread (e.g. shifted data);
        # PCA embeddings are already zero-centered and shifting in float32 adds rounding error.
        mean64 = x32.mean(axis=0, dtype=np.float64)
        mean_sq = float(np.dot(mean64, mean64))
        if mean_sq > 0.25 * scale64 and scale64 > 0.0:
            x32 = np.ascontiguousarray(x32 - mean64.astype(np.float32), dtype=np.float32)
            norms64 = np.einsum("ij,ij->i", x32, x32, dtype=np.float64)
            if not np.isfinite(norms64).all():
                return None
            scale64 = float(norms64.max())
        if scale64 == 0.0:
            result = pd.DataFrame(np.zeros((n, n)), index=groups, columns=groups)
            result.columns.name = groupby
            result.name = "pairwise edistance"
            result.index.name = groupby
            return result
        if np.isfinite(scale64) and 1e-12 < scale64 < 1e12:
            cutoff64 = scale64 * float(np.finfo(np.float32).eps) * (x32.shape[1] + 2) * 64.0
            starts = np.r_[0, sizes.cumsum()]
            sums = _pairwise_global_means_f32(x32, norms64, sizes, starts, cutoff64, show_progressbar)
            sizes_f = sizes.astype(np.float64)
            within = np.diag(sums) / (sizes_f * sizes_f)
            i, j = np.triu_indices(n, 1)
            between = sums[i, j] / (sizes_f[i] * sizes_f[j])
            matrix = np.zeros((n, n))
            matrix[i, j] = 2 * between - within[i] - within[j]
            matrix[j, i] = 2 * between - within[j] - within[i]
            result = pd.DataFrame(matrix, index=groups, columns=groups)
            result.columns.name = groupby
            result.name = "pairwise edistance"
            result.index.name = groupby
            return result

    x = np.ascontiguousarray(data[concat_idx], dtype=np.float64)

    # Fast global AVX-512 path for one-sided screens.
    if onesided and not config.DISABLE_JIT and not show_progressbar:
        origin = x[0].copy()
        if not np.isfinite(origin).all():
            return None
        x -= origin
        norms = np.einsum("ij,ij->i", x, x)
        if not np.isfinite(norms).all():
            return None
        scale = norms.max()
        if scale > np.finfo(float).max / 8:
            return None
        if scale == 0.0:
            result = pd.Series(np.zeros(n), index=groups, name=f"edistance to {selected_group}")
            result.index.name = groupby
            return result
        cutoff = scale * np.finfo(float).eps * (x.shape[1] + 2) * 256
        starts = np.r_[0, sizes.cumsum()]
        within, between = _onesided_global_means(x, norms, sizes, starts, cutoff)
        values = 2 * between - within[:n] - within[n]
        values[np.asarray(groups) == selected_group] = 0
        result = pd.Series(values, index=groups, name=f"edistance to {selected_group}")
        result.index.name = groupby
        return result

    # Fast global uniform-block path for full pairwise screens.
    if (not onesided and not config.DISABLE_JIT
            and n * n * workers <= 16_000_000):
        origin = x[0].copy()
        if not np.isfinite(origin).all():
            return None
        x -= origin
        norms = np.einsum("ij,ij->i", x, x)
        if not np.isfinite(norms).all():
            return None
        scale = norms.max()
        if scale > np.finfo(float).max / 8:
            return None
        if scale == 0.0:
            result = pd.DataFrame(np.zeros((n, n)), index=groups, columns=groups)
            result.columns.name = groupby
            result.name = "pairwise edistance"
            result.index.name = groupby
            return result
        cutoff = scale * np.finfo(float).eps * (x.shape[1] + 2) * 256
        sums = _try_dedup_pairwise_means(x, norms, sizes, cutoff, show_progressbar)
        if sums is None:
            starts = np.r_[0, sizes.cumsum()]
            sums = _pairwise_global_means(x, norms, sizes, starts, cutoff, show_progressbar)
        sizes_f = sizes.astype(np.float64)
        within = np.diag(sums) / (sizes_f * sizes_f)
        i, j = np.triu_indices(n, 1)
        between = sums[i, j] / (sizes_f[i] * sizes_f[j])
        matrix = np.zeros((n, n))
        matrix[i, j] = 2 * between - within[i] - within[j]
        matrix[j, i] = 2 * between - within[j] - within[i]
        result = pd.DataFrame(matrix, index=groups, columns=groups)
        result.columns.name = groupby
        result.name = "pairwise edistance"
        result.index.name = groupby
        return result

    diag = np.arange(len(keys))
    if onesided:
        i, j = np.arange(n), np.full(n, n)
    else:
        i, j = np.triu_indices(n, 1)
    means = _means(x, sizes, np.r_[diag, i], np.r_[diag, j], show_progressbar)
    if means is None:
        return None
    within, between = means[:len(keys)], means[len(keys):]
    values = 2 * between - within[i] - within[j]
    if onesided:
        values[np.asarray(groups) == selected_group] = 0
        result = pd.Series(values, index=groups, name=f"edistance to {selected_group}")
    else:
        matrix = np.zeros((n, n))
        matrix[i, j] = values
        matrix[j, i] = 2 * between - within[j] - within[i]
        result = pd.DataFrame(matrix, index=groups, columns=groups)
        result.columns.name = groupby
        result.name = "pairwise edistance"
    result.index.name = groupby
    return result


def _pairwise(self, adata, *, groupby, **kwargs):
    result = _screen(self, adata, groupby, **kwargs)
    if result is None:
        return _original_pairwise(self, adata, groupby=groupby, **kwargs)
    return result


def _onesided(self, adata, *, groupby, **kwargs):
    result = _screen(self, adata, groupby, onesided=True, **kwargs)
    if result is None:
        return _original_onesided(self, adata, groupby=groupby, **kwargs)
    return result


_DIRECT_SMALL_CACHE = None


def _get_direct_small():
    global _DIRECT_SMALL_CACHE
    if _DIRECT_SMALL_CACHE is None:
        import numpy as np
        km = _kernels_aux_mod()
        fn = km.direct_small_avx512 if km.HAS_AVX512F else km.direct_small_portable
        _DIRECT_SMALL_CACHE = (fn, np.int64(km.get_blas_addr("dgemm")))
    return _DIRECT_SMALL_CACHE


def _direct(self, X, Y, **kwargs):
    import numpy as np
    from numba import config, get_num_threads
    if (not kwargs and self.cell_wise_metric == "euclidean" and not _native_disabled()
            and not config.DISABLE_JIT
            and _eligible(X) and _eligible(Y) and X.shape[1] == Y.shape[1]):
        size = max(len(X), len(Y))
        if size <= 1024:
            workers = 1 if size <= 64 else get_num_threads()
            kernel, dgemm_addr = _get_direct_small()
            if workers > 1 and size <= 128:
                val = float(_kernels_aux_mod().direct_rows(X, Y))
            elif workers > 1 and not _kernels_aux_mod().HAS_AVX512F:
                return _original_direct(self, X, Y, **kwargs)
            elif workers > 1:
                with _single_blas():
                    val = float(kernel(X, Y, dgemm_addr, workers))
            elif size <= 128:
                val = float(kernel(X, Y, dgemm_addr))
            else:
                with _single_blas():
                    val = float(kernel(X, Y, dgemm_addr))
            if np.isfinite(val):
                return val
            return _original_direct(self, X, Y, **kwargs)
        x = np.ascontiguousarray(np.concatenate((X, Y), dtype=np.float64))
        if not np.isfinite(x).all():
            return _original_direct(self, X, Y, **kwargs)
        x -= x[0].copy()
        norms = np.einsum("ij,ij->i", x, x)
        scale = norms.max()
        if not np.isfinite(scale) or scale > np.finfo(float).max / 8:
            return _original_direct(self, X, Y, **kwargs)
        if scale == 0.0:
            return 0.0
        cutoff = scale * np.finfo(float).eps * (x.shape[1] + 2) * 256
        sizes = np.array([len(X), len(Y)], dtype=np.int64)
        starts = np.array([0, len(X), len(X) + len(Y)], dtype=np.int64)
        sums = _pairwise_global_means(x, norms, sizes, starts, cutoff, show_progressbar=False)
        w0 = sums[0, 0] / (len(X) * len(X))
        w1 = sums[1, 1] / (len(Y) * len(Y))
        bt = sums[0, 1] / (len(X) * len(Y))
        return float(2.0 * bt - w0 - w1)
    return _original_direct(self, X, Y, **kwargs)


def _prepare():
    global _original_pairwise, _original_onesided, _original_direct
    from pertpy.tools._distances import _distances
    _original_pairwise = _distances.Distance.pairwise
    _original_onesided = _distances.Distance.onesided_distances
    _original_direct = _distances.Edistance.__call__
    return True


register_patch(
    name="pertpy",
    targets=[("pertpy.tools._distances._distances.Edistance", "__call__", _direct),
             ("pertpy.tools._distances._distances.Distance", "onesided_distances", _onesided),
             ("pertpy.tools._distances._distances.Distance", "pairwise", _pairwise)],
    prepare=_prepare,
    tested_against="pertpy 1.4.0",
    tested_upstream_versions={"pertpy": ["1.4.0"]},
    smoke={"load": _smoke_load, "call": _smoke_call, "save": _smoke_save},
)
