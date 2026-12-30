"""Fast scale: numba-accelerated fused scale + clip.

Vendored from scanpy-turbo/_turbo/scale.py. ``zyme=False`` looks up the
upstream original via the autozyme dispatcher's ``__autozyme_original__``
attribute (set on ``sc.pp.scale`` after register_patch).
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

try:
    import numba
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


def _orig_scale():
    """Fetch upstream sc.pp.scale via the autozyme dispatcher attribute."""
    import scanpy as sc
    return getattr(sc.pp.scale, "__autozyme_original__", sc.pp.scale)


if HAS_NUMBA:
    @numba.njit(parallel=True, cache=True)
    def _csr_col_stats(indptr, indices, data, n_vars):
        # Fixed blocks, so the sums do not depend on the thread count.
        n_obs = indptr.shape[0] - 1
        n_blocks = min(64, max(1, n_obs))
        sums = np.zeros((n_blocks, n_vars), dtype=np.float64)
        sumsq = np.zeros((n_blocks, n_vars), dtype=np.float64)
        for b in numba.prange(n_blocks):
            for j in range(indptr[b * n_obs // n_blocks], indptr[(b + 1) * n_obs // n_blocks]):
                col = indices[j]
                value = np.float64(data[j])
                sums[b, col] += value
                sumsq[b, col] += value * value
        return sums.sum(axis=0), sumsq.sum(axis=0)

    @numba.njit(parallel=True, cache=True)
    def _scale_csr_to_dense(indptr, indices, data, mean, std, background, max_value, out):
        # Same single pass as scanpy >= 1.13.1 (scverse/scanpy#4602, contributed
        # from this patch): fill each row with the scaled zero, then its entries.
        for i in numba.prange(out.shape[0]):
            out[i, :] = background
            for j in range(indptr[i], indptr[i + 1]):
                col = indices[j]
                value = (data[j] - mean[col]) / std[col]
                if value > max_value:
                    value = max_value
                elif value < -max_value:
                    value = -max_value
                out[i, col] = value

    # Warmup JIT
    _w_i = np.zeros(2, dtype=np.int32)
    _w_f = np.ones(1, dtype=np.float32)
    _w_d = np.ones(1, dtype=np.float64)
    _csr_col_stats(_w_i, _w_i[:0], _w_f[:0], 1)
    _scale_csr_to_dense(_w_i, _w_i[:0], _w_f[:0], _w_d, _w_d, _w_f, 10.0, np.zeros((1, 1), dtype=np.float32))
    del _w_i, _w_f, _w_d


def fast_scale(
    data,
    *,
    zero_center=True,
    max_value=None,
    copy=False,
    layer=None,
    obsm=None,
    mask_obs=None,
    zyme=True,
):
    if not zyme:
        return _orig_scale()(
            data, zero_center=zero_center, max_value=max_value, copy=copy,
            layer=layer, obsm=obsm, mask_obs=mask_obs,
        )

    from anndata import AnnData

    if (
        not HAS_NUMBA
        or not isinstance(data, AnnData)
        or not zero_center
        or layer is not None
        or obsm is not None
        or mask_obs is not None
    ):
        return _orig_scale()(
            data, zero_center=zero_center, max_value=max_value, copy=copy,
            layer=layer, obsm=obsm, mask_obs=mask_obs,
        )

    adata = data.copy() if copy else data
    x = adata.X
    if not sparse.isspmatrix_csr(x):
        return _orig_scale()(
            data, zero_center=zero_center, max_value=max_value, copy=copy,
            layer=layer, obsm=obsm, mask_obs=mask_obs,
        )

    n_obs = x.shape[0]
    if not x.has_canonical_format:
        x = x.copy()
        x.sum_duplicates()
    sums, sumsq = _csr_col_stats(x.indptr, x.indices, x.data, x.shape[1])
    mean = sums / n_obs
    var = sumsq / n_obs - mean * mean
    if n_obs > 1:
        var *= n_obs / (n_obs - 1)
    std = np.sqrt(var, dtype=np.float64)
    std[std == 0] = 1.0

    limit = float(max_value) if max_value is not None else np.inf
    background = np.clip(-mean / std, -limit, limit).astype(np.float32)
    scaled = np.empty(x.shape, dtype=np.float32)
    _scale_csr_to_dense(x.indptr, x.indices, x.data, mean, std, background, limit, scaled)

    adata.X = scaled
    adata.var["mean"] = mean
    adata.var["var"] = var
    adata.var["std"] = std
    return adata if copy else None
