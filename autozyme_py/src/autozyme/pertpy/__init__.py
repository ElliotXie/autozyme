# Lifted from autozyme task `test_pertpy`.
"""Opt-in Pertpy distance acceleration."""
from __future__ import annotations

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


@functools.lru_cache(maxsize=1)
def _blocked_kernel():
    import numpy as np
    from numba import njit, prange

    @njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
    def compute(x, norms, starts, left, right, ends, width, cutoff):
        # Flatten all group pairs into one parallel region. Each worker owns
        # its Gram tile and writes one scalar, so reduction order is stable.
        totals = np.empty(ends[-1])
        for tile in prange(len(totals)):
            idx = np.int64(tile)
            pair = np.searchsorted(ends, idx, side="right")
            offset = idx - (ends[pair-1] if pair else 0)
            u, v = left[pair], right[pair]
            ny = (starts[v+1] - starts[v] + width - 1) // width
            i = starts[u] + offset // ny * width
            j = starts[v] + offset % ny * width
            if u == v and j < i:
                totals[idx] = 0.0
                continue
            a = x[i:min(i+width, starts[u+1])]
            b = x[j:min(j+width, starts[v+1])]
            gram = a @ b.T
            subtotal = 0.0
            for r in range(len(a)):
                norm = norms[i+r]
                row = 0.0
                near = 0
                for c in range(len(b)):
                    sq = norm + norms[j+c] - 2.0 * gram[r, c]
                    near += int(sq <= cutoff)
                    row += np.sqrt(sq if sq > cutoff else 0.0)
                if near:
                    for c in range(len(b)):
                        if norm + norms[j+c] - 2.0 * gram[r, c] <= cutoff:
                            direct = 0.0
                            for k in range(x.shape[1]):
                                delta = a[r,k] - b[c,k]
                                direct += delta * delta
                            row += np.sqrt(direct)
                subtotal += row
            totals[idx] = subtotal * (2 if u == v and i != j else 1)
        return totals

    return compute


@functools.lru_cache(maxsize=1)
def _blas():
    from threadpoolctl import ThreadpoolController
    return ThreadpoolController().select(user_api="blas")


def _portable_means(x, norms, starts, left, right, cutoff):
    # With NUMBA_DISABLE_JIT, upstream's nested scalar loops run in Python.
    # Use bounded NumPy products, including a direct correction near zero.
    import numpy as np

    result = np.empty(len(left))
    width = 384
    for p, (u, v) in enumerate(zip(left, right)):
        total = 0.0
        for i in range(starts[u], starts[u+1], width):
            a = x[i:min(i+width, starts[u+1])]
            for j in range(i if u == v else starts[v], starts[v+1], width):
                b = x[j:min(j+width, starts[v+1])]
                d = a @ b.T
                d *= -2
                d += norms[i:i+len(a), None]
                d += norms[None, j:j+len(b)]
                if i == j:
                    np.fill_diagonal(d, np.inf)
                if d.min() <= cutoff:
                    rows, cols = np.nonzero(d <= cutoff)
                    for first in range(0, len(rows), width):
                        r = rows[first:first+width]
                        c = cols[first:first+width]
                        delta = a[r] - b[c]
                        d[r, c] = np.einsum("ij,ij->i", delta, delta)
                if i == j:
                    np.fill_diagonal(d, 0)
                total += np.sqrt(d, out=d).sum() * (2 if u == v and i != j else 1)
        result[p] = total / ((starts[u+1]-starts[u]) * (starts[v+1]-starts[v]))
    return result


def _means(x, sizes, left, right, show_progressbar=False):
    import numpy as np
    from numba import get_num_threads

    # x is a private packed copy. Translate before forming any dot product.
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
        with _blas().limit(limits=1):
            return _portable_means(x, norms, starts, left, right, cutoff)
    width = 160
    while True:
        blocks = (sizes + width - 1) // width
        ends = (blocks[left] * blocks[right]).cumsum()
        if ends[-1] >= 2 * get_num_threads() or width <= 32:
            break
        width //= 2
    # Bound partial sums for large screens and preserve progress reporting.
    batch = 4096 if show_progressbar else 65536
    batches = range(0, len(left), batch)
    if show_progressbar:
        from pertpy.tools._distances._distances import track
        batches = track(batches)
    sums = np.empty(len(left))
    with _blas().limit(limits=1):
        for first in batches:
            sl = slice(first, first + batch)
            stop = ends[sl] - (ends[first-1] if first else 0)
            totals = _blocked_kernel()(x, norms, starts, left[sl], right[sl], stop, width, cutoff)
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

    from numba import config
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
    x = np.ascontiguousarray(data[np.concatenate(indices)], dtype=np.float64)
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


@functools.lru_cache(maxsize=1)
def _direct_kernel():
    import numpy as np
    from numba import njit, prange

    @njit(cache=True, parallel=True, fastmath={"reassoc", "contract"})
    def compute(x, y, workers):
        # All three products share one launch. Give each worker a stripe
        # of each group and exclude the within-group diagonals.
        m, n = len(x), len(y)
        xx = np.empty(m)
        yy = np.empty(n)
        peak = 0.0
        for i in range(m+n):
            sqnorm = 0.0
            arow = x[i] if i < m else y[i-m]
            for k in range(len(arow)):
                sqnorm += arow[k] * arow[k]
            if i < m:
                xx[i] = sqnorm
            else:
                yy[i-m] = sqnorm
            peak = max(peak, sqnorm)
        cutoff = peak * (x.shape[1]+2) * 6e-14
        totals = np.empty(workers)
        for task in prange(workers):
            t = np.int64(task)
            value = 0.0
            for part in range(3):
                a = x if part != 2 else y
                b = y if part != 1 else x
                aa = xx if part != 2 else yy
                bb = yy if part != 1 else xx
                first = len(a) * t // workers
                end = len(a) * (t+1) // workers
                if end == first:
                    continue
                gram = a[first:end] @ b.T
                subtotal = 0.0
                for i in range(first, end):
                    row = 0.0
                    start = 0 if part == 0 else i+1
                    near = 0
                    for j in range(start, len(b)):
                        sq = aa[i] + bb[j] - 2 * gram[i-first, j]
                        near += int(sq <= cutoff)
                        row += np.sqrt(sq if sq > cutoff else 0.0)
                    if near:
                        for j in range(start, len(b)):
                            if aa[i] + bb[j] - 2 * gram[i-first, j] <= cutoff:
                                direct = 0.0
                                for k in range(a.shape[1]):
                                    d = a[i,k] - b[j,k]
                                    direct += d*d
                                row += np.sqrt(direct)
                    subtotal += row
                value += (subtotal if part == 0 else -subtotal) / (len(a)*len(b))
            totals[t] = value
        total = 0.0
        for item in totals:
            total += item
        return 2 * total

    return compute


def _direct(self, X, Y, **kwargs):
    import numpy as np
    from numba import config
    if (not kwargs and self.cell_wise_metric == "euclidean" and not _native_disabled()
            and not config.DISABLE_JIT
            and _eligible(X) and _eligible(Y) and X.shape[1] == Y.shape[1]):
        if (max(len(X), len(Y)) <= 384 and X.shape[1] <= 128
                and np.isfinite(X).all() and np.isfinite(Y).all()):
            origin = X[0].astype(np.float64)
            from numba import get_num_threads
            a, b = np.ascontiguousarray(X - origin), np.ascontiguousarray(Y - origin)
            workers = get_num_threads()
            if max(len(a), len(b)) <= 128:
                return _direct_kernel()(a, b, workers)
            with _blas().limit(limits=1):
                return _direct_kernel()(a, b, workers)
        x = np.ascontiguousarray(np.concatenate((X, Y), dtype=np.float64))
        means = _means(x, np.array([len(X), len(Y)]), np.array([0, 1, 0]), np.array([0, 1, 1]))
        if means is not None:
            return float(2 * means[2] - means[0] - means[1])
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
