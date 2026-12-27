"""Call-local operations for the five default LIANA methods."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from types import FunctionType
import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, isspmatrix_csr
from scipy.special import betainc
from scipy.stats import rankdata
from liana.method.sc import _liana_pipe as pipe
from liana._core._pipe_utils import _pre as pre
from liana._core._pipe_utils import _get_mean_perms as perm
from liana._core._pipe_utils._aggregate import _assign_min_or_max
from liana.method.sc._cellphonedb import _cellphonedb_score


class _ResourceArrays:
    """Use hashed gene membership in LIANA's coverage and complex filters."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def isin(values, names):
        return pd.Index(values).isin(names)


class _UnsupportedInput(Exception):
    pass


class _FastBundle:
    """Pre-resolved, P.primary-sorted arrays ready for zero-sort aggregation."""

    def __init__(self, cols, string_cols, n_rows, workers, double_sort=True):
        self.cols = cols
        self.string_cols = string_cols
        self.n_rows = n_rows
        self.workers = workers
        self.double_sort = double_sort


def _matrix_for_mean(adata):
    return _ordered(pipe.get_x(adata))


def _ordered(x):
    if x.format != "csr" or x.has_sorted_indices or x.nnz < 20 * x.shape[0]:
        return x
    ordered = x.copy()
    step = max(1, (1 << 18) * x.shape[0] // x.nnz)
    for start in range(0, x.shape[0], step):
        stop = min(start + step, x.shape[0])
        slab = x[start:stop].tocsc().tocsr()
        if not slab.has_canonical_format:
            return x
        part = slice(x.indptr[start], x.indptr[stop])
        ordered.data[part] = slab.data
        ordered.indices[part] = slab.indices
    ordered.has_sorted_indices = True
    return ordered


def _bind(fn, **ops):
    """Give a single invocation private helper bindings, leaving siblings untouched."""
    bound = FunctionType(
        fn.__code__,
        dict(fn.__globals__, **ops),
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound


def _resolve(lr_res, _key_cols, complex_cols, expr_prop, return_all_lrs=False):
    f = lr_res.reset_index(drop=True)
    ids = f.groupby(_key_cols, sort=False).ngroup().to_numpy()
    rows = np.arange(len(f))
    for col in complex_cols:
        low = np.full(len(f), np.inf)
        vals = f[col].to_numpy()[rows]
        np.minimum.at(low, ids[rows], vals)
        rows = rows[vals == low[ids[rows]]]
    rows = rows[~pd.Index(ids[rows]).duplicated()]
    return f.iloc[rows].reset_index(drop=True)


def _load_resource_fast(interactions, resource, resource_name, verbose):
    """Load built-in resource reading only the 3 needed CSV columns; delegate custom inputs."""
    if interactions is None and resource is None and resource_name is not None:
        pre._logg(f"Using resource `{resource_name}`.", verbose=verbose)
        rname = resource_name.lower()
        sel_fn = pipe._handle_resource.__globals__.get("select_resource")
        if sel_fn is not None and "__file__" in sel_fn.__globals__:
            rpath = Path(sel_fn.__globals__["__file__"]).parent / "omni_resource.csv"
            if rpath.is_file():
                rdf = pd.read_csv(
                    rpath,
                    usecols=["resource", "source_genesymbol", "target_genesymbol"],
                )
                mask = rdf["resource"] == rname
                if not bool(mask.any()):
                    raise ValueError(
                        f"Resource {rname} not found. Please choose from {rdf['resource'].unique()}"
                    )
                out = rdf.loc[mask, ["source_genesymbol", "target_genesymbol"]].rename(
                    columns={"source_genesymbol": "ligand", "target_genesymbol": "receptor"}
                )
                if out.empty:
                    raise ValueError(
                        "The resource is empty. Check that the `resource_name` passed yields "
                        "at least one 'ligand'-'receptor' pair."
                    )
                return out
    return pipe._handle_resource(
        interactions=interactions,
        resource=resource,
        resource_name=resource_name,
        verbose=verbose,
    )


def _fast_explode_and_filter(resource, valid_var_set):
    """Explode complexes and filter to genes present in valid_var_set without pandas explode."""
    lig_col = resource["ligand"].tolist()
    rec_col = resource["receptor"].tolist()
    kept_lc = []
    kept_rc = []
    all_entities = set()
    seen_pairs = set()
    has_dup = False
    for lc, rc in zip(lig_col, rec_col):
        if "_" in lc:
            ls = lc.split("_")
            all_entities.update(ls)
            l_ok = all(g in valid_var_set for g in ls)
        else:
            all_entities.add(lc)
            l_ok = lc in valid_var_set
        if "_" in rc:
            rs = rc.split("_")
            all_entities.update(rs)
            r_ok = all(g in valid_var_set for g in rs)
        else:
            all_entities.add(rc)
            r_ok = rc in valid_var_set
        if l_ok and r_ok:
            pair = (lc, rc)
            if pair in seen_pairs:
                has_dup = True
            else:
                seen_pairs.add(pair)
                kept_lc.append(lc)
                kept_rc.append(rc)
    return kept_lc, kept_rc, all_entities, has_dup


def _exact_mat_mean_parallel(x_raw, d32, kept_rows, alpha_rank, n_vars, n_valid_vars, has_zero, workers):
    """Exact 0-ULP mat_mean in alphabetical column order without copying full CSR (0 ms JIT)."""
    n_obs = x_raw.shape[0]
    n_kept = n_obs if kept_rows is None else len(kept_rows)
    inv_denom = 1.0 / (n_kept * n_valid_vars)
    if x_raw.nnz == 0 or n_kept == 0:
        return np.float32(0.0)

    if alpha_rank is None:
        if kept_rows is None:
            arr = d32[d32 != 0.0] if has_zero else d32
            return np.float32((arr * inv_denom).sum(dtype=np.float32))
        sub = x_raw[kept_rows]
        sub_d = sub.data if sub.dtype == np.float32 else sub.data.astype(np.float32)
        arr = sub_d[sub_d != 0.0] if has_zero else sub_d
        return np.float32((arr * inv_denom).sum(dtype=np.float32))

    indptr = x_raw.indptr
    indices = x_raw.indices
    step = max(1, (1 << 18) * n_obs // max(1, x_raw.nnz))
    slabs = [(s, min(s + step, n_kept)) for s in range(0, n_kept, step)]

    def sort_slab(start, stop):
        if kept_rows is None:
            p0, p1 = int(indptr[start]), int(indptr[stop])
            if p0 == p1:
                return np.empty(0, dtype=np.float32)
            s_data = d32[p0:p1]
            s_idx = alpha_rank[indices[p0:p1]]
            s_ptr = indptr[start : stop + 1] - p0
            n_r = stop - start
        else:
            rows = kept_rows[start:stop]
            n_r = len(rows)
            # Fast contiguous range check (common even when a few cells are dropped)
            r0 = int(rows[0])
            r1 = int(rows[-1]) + 1
            if r1 - r0 == n_r:
                p0, p1 = int(indptr[r0]), int(indptr[r1])
                if p0 == p1:
                    return np.empty(0, dtype=np.float32)
                s_data = d32[p0:p1]
                s_idx = alpha_rank[indices[p0:p1]]
                s_ptr = indptr[r0 : r1 + 1] - p0
            else:
                sub = x_raw[rows]
                if sub.nnz == 0:
                    return np.empty(0, dtype=np.float32)
                s_data = sub.data if sub.dtype == np.float32 else sub.data.astype(np.float32)
                s_idx = alpha_rank[sub.indices]
                s_ptr = sub.indptr
        if has_zero:
            if not bool((s_data != 0.0).all()):
                s_mat = csr_matrix((s_data, s_idx, s_ptr), shape=(n_r, n_vars))
                s_mat.eliminate_zeros()
                out_slab = s_mat.tocsc().tocsr()
                if not out_slab.has_canonical_format:
                    raise _UnsupportedInput
                return out_slab.data
        s_mat = csr_matrix((s_data, s_idx, s_ptr), shape=(n_r, n_vars), copy=False)
        out_slab = s_mat.tocsc().tocsr()
        if not out_slab.has_canonical_format:
            raise _UnsupportedInput
        return out_slab.data

    if workers <= 1 or len(slabs) <= 1:
        parts = [sort_slab(s, e) for s, e in slabs]
    else:
        with ThreadPoolExecutor(min(workers, len(slabs))) as pool:
            parts = list(pool.map(lambda se: sort_slab(se[0], se[1]), slabs))
    flat = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return np.float32((flat * inv_denom).sum(dtype=np.float32))


def _mean_var_fast(x):
    """Pure-SciPy column mean/var matching fast_array_utils (0 ms JIT, saves ~1.6s cold start)."""
    n = x.shape[0]
    d64 = x.data.astype(np.float64)
    x64 = csr_matrix((d64, x.indices, x.indptr), shape=x.shape, copy=False)
    sums = np.asarray(x64.sum(axis=0, dtype=np.float64)).ravel()
    # Match fast_array_utils sparse_mean_var_minor_axis: square in x.dtype before float64 sum
    sq64 = (x.data * x.data).astype(np.float64)
    x_sq64 = csr_matrix((sq64, x.indices, x.indptr), shape=x.shape, copy=False)
    sq_sums = np.asarray(x_sq64.sum(axis=0, dtype=np.float64)).ravel()
    mean = sums / n
    var = sq_sums / n - mean * mean
    if n != 1:
        var *= n / (n - 1)
    return mean, var


def _compute_stats(x, labels, base, workers):
    """Exact 0-ULP group statistics in pure SciPy/NumPy (0 ms JIT, zero CSR slicing)."""
    groups = labels.cat.categories
    n_groups = len(groups)
    n_obs, n_genes = x.shape
    codes = labels.cat.codes.to_numpy(dtype=np.int32)
    counts = np.bincount(codes, minlength=n_groups)
    if (counts == 0).any() or (counts == n_obs).any():
        raise _UnsupportedInput

    order = np.argsort(codes, kind="mergesort").astype(np.int32)
    s_indptr = np.empty(n_groups + 1, dtype=np.int32)
    s_indptr[0] = 0
    np.cumsum(counts, out=s_indptr[1:])

    inv_c_f64 = 1.0 / counts.astype(np.float64)
    inv_c_f32 = inv_c_f64.astype(np.float32)

    S_inv_f32 = csr_matrix((np.repeat(inv_c_f32, counts), order, s_indptr), shape=(n_groups, n_obs))
    S_inv_f64 = csr_matrix((np.repeat(inv_c_f64, counts), order, s_indptr), shape=(n_groups, n_obs))
    S_ones_f64 = csr_matrix((np.ones(n_obs, dtype=np.float64), order, s_indptr), shape=(n_groups, n_obs))

    # 1. Exact 0-ULP float32 means
    means = (S_inv_f32 @ x).toarray()

    # 2. Exact 0-ULP float64 props
    x_bin = csr_matrix((np.ones(x.nnz, dtype=np.float64), x.indices, x.indptr), shape=x.shape, copy=False)
    props = (S_ones_f64 @ x_bin).toarray() / counts[:, None]

    # 3. Exact 0-ULP Connectome z-scores in pure NumPy (no scanpy.preprocessing lazy import!)
    mean_g, var_g = _mean_var_fast(x)
    std_g = np.sqrt(var_g)
    std_g[std_g == 0] = 1
    zscores = np.empty((n_groups, n_genes), dtype=np.float64)
    max_g_elems = int(counts.max()) * n_genes
    if max_g_elems <= 8_000_000:
        def z_group(g):
            rows_g = order[s_indptr[g] : s_indptr[g + 1]]
            sub = x[rows_g].toarray().astype(np.float64)
            sub -= mean_g
            sub /= std_g
            zscores[g] = sub.mean(axis=0)

        w_z = min(workers, n_groups, max(1, 16_000_000 // max(1, max_g_elems)))
        if w_z <= 1:
            for g in range(n_groups):
                z_group(g)
        else:
            with ThreadPoolExecutor(w_z) as pool:
                list(pool.map(z_group, range(n_groups)))
    else:
        x_csc = x.tocsc()
        col_step = max(1, 4_000_000 // max(1, int(counts.max())))
        col_slabs = [(c, min(c + col_step, n_genes)) for c in range(0, n_genes, col_step)]

        def z_col_slab(c0, c1):
            m_c = mean_g[c0:c1]
            s_c = std_g[c0:c1]
            sub_csc = x_csc[:, c0:c1].tocsr()
            for g in range(n_groups):
                rows_g = order[s_indptr[g] : s_indptr[g + 1]]
                arr = sub_csc[rows_g].toarray().astype(np.float64)
                arr -= m_c
                arr /= s_c
                zscores[g, c0:c1] = arr.mean(axis=0)

        if workers <= 1 or len(col_slabs) <= 1:
            for c0, c1 in col_slabs:
                z_col_slab(c0, c1)
        else:
            with ThreadPoolExecutor(min(workers, len(col_slabs))) as pool:
                list(pool.map(lambda cc: z_col_slab(cc[0], cc[1]), col_slabs))

    # 4. Exact 0-ULP log2FC via zero-copy sparse matmul
    expm1_data = pipe._expm1_base(x.data, base)
    norm = csr_matrix((expm1_data, x.indices, x.indptr), shape=x.shape, copy=False)
    norm_t = norm.T.tocsr()
    if expm1_data.dtype == np.float64:
        subj_mean = (S_inv_f64 @ norm).toarray()
        inv_rest = 1.0 / (n_obs - counts).astype(np.float64)
        g_step = max(1, 8_000_000 // max(1, n_obs))
        rest_mean = np.empty((n_groups, n_genes), dtype=np.float64)
        for g0 in range(0, n_groups, g_step):
            g1 = min(g0 + g_step, n_groups)
            d_comp = np.broadcast_to(inv_rest[None, g0:g1], (n_obs, g1 - g0)).copy()
            for g in range(g0, g1):
                d_comp[order[s_indptr[g] : s_indptr[g + 1]], g - g0] = 0.0
            rest_mean[g0:g1] = (norm_t @ d_comp).T
    else:
        subj_mean = (S_inv_f32 @ norm).toarray()
        inv_rest = (1.0 / (n_obs - counts)).astype(np.float32)
        g_step = max(1, 16_000_000 // max(1, n_obs))
        rest_mean = np.empty((n_groups, n_genes), dtype=np.float32)
        for g0 in range(0, n_groups, g_step):
            g1 = min(g0 + g_step, n_groups)
            d_comp = np.broadcast_to(inv_rest[None, g0:g1], (n_obs, g1 - g0)).copy()
            for g in range(g0, g1):
                d_comp[order[s_indptr[g] : s_indptr[g + 1]], g - g0] = np.float32(0.0)
            rest_mean[g0:g1] = (norm_t @ d_comp).T
    logfc = np.log2(subj_mean + 1) - np.log2(rest_mean + 1)

    return means, props, zscores, logfc


def _rra(rmat, workers=1):
    r = np.sort(rmat / np.max(rmat, axis=0), axis=1)
    k = r.shape[1]
    if workers > 1 and r.shape[0] >= 20000 and k > 1:
        with ThreadPoolExecutor(min(workers, k)) as pool:
            cols = list(pool.map(lambda j: betainc(np.int64(j + 1), np.int64(k - j), r[:, j]), range(k)))
        p = np.minimum.reduce(cols)
        return np.clip(p * k, 0.0, 1.0)
    a = np.arange(1, k + 1)
    return np.clip(betainc(a, k + 1 - a, r).min(axis=1) * k, 0.0, 1.0)


def _rank_arrays(cols_dict, specs, aggregate_method, verbose, workers):
    """Rank-aggregate directly on 1D NumPy arrays with parallel rankdata and exact betainc RRA."""
    if aggregate_method not in ("rra", "mean"):
        raise ValueError(f"`aggregate_method` must be 'rra' or 'mean', got {aggregate_method!r}.")

    all_cols = sorted({spec[0] for spec in specs.values()})
    specs = {m: spec for m, spec in specs.items() if spec[0] in cols_dict}
    columns = {}
    for col, asc in specs.values():
        if columns.setdefault(col, asc) != asc:
            raise ValueError(f"Column `{col}` is ranked in opposite directions by different methods.")
    if not columns:
        raise ValueError(
            f"No score column is available to aggregate: none of {all_cols} is in the results. "
            "With `n_perms=None` methods whose specificity is a permutation p-value have no "
            "specificity score; pass `consensus_opts=['Magnitude']` or set `n_perms`."
        )
    if len(columns) < 2:
        pre._logg(f"Aggregating over {len(columns)} score(s) only: {sorted(columns)}.", level="warn", verbose=verbose)

    items = list(columns.items())

    def rank_one(item):
        col, asc = item
        arr = cols_dict[col]
        missing = np.isnan(arr)
        count = np.count_nonzero(missing)
        if count:
            fill = _assign_min_or_max(pd.Series(arr, name=col), asc)
            arr = np.where(missing, fill, arr)
        return rankdata(arr * (1 if asc else -1), method="average"), count

    n_rows = len(next(iter(cols_dict.values())))
    if workers > 1 and n_rows >= 20000 and len(items) > 1:
        with ThreadPoolExecutor(min(workers, len(items))) as pool:
            ranked = list(pool.map(rank_one, items))
    else:
        ranked = [rank_one(it) for it in items]

    ranks, counts = zip(*ranked)
    if verbose is not None and any(counts):
        missing = {col: int(n) for col, n in zip(columns, counts) if n}
        pre._logg(
            f"Missing scores were ranked as the worst observed value in: {missing}",
            level="warn", verbose=verbose,
        )
    rmat = np.column_stack(ranks)
    if aggregate_method == "rra":
        return _rra(rmat, workers=workers)
    return np.asarray(np.mean(rmat, axis=1) / rmat.shape[0], dtype=np.float64)


def _aggregate(lrs, **kwargs):
    if isinstance(lrs, _FastBundle):
        consensus = kwargs["consensus"]
        aggregate_method = kwargs.get("aggregate_method", "rra")
        consensus_opts = kwargs.get("_consensus_opts")
        verbose = kwargs.get("verbose", False)
        if consensus_opts is None:
            consensus_opts = ["Magnitude", "Specificity"]

        cols = lrs.cols
        order_col = ""
        if "Specificity" in consensus_opts:
            if consensus.specificity is None:
                raise ValueError("Cannot aggregate specificity ranks: `consensus.specificity` is unset.")
            cols[consensus.specificity] = _rank_arrays(
                cols, consensus.specificity_specs, aggregate_method, verbose, lrs.workers
            )
            order_col = consensus.specificity
        if "Magnitude" in consensus_opts:
            if consensus.magnitude is None:
                raise ValueError("Cannot aggregate magnitude ranks: `consensus.magnitude` is unset.")
            cols[consensus.magnitude] = _rank_arrays(
                cols, consensus.magnitude_specs, aggregate_method, verbose, lrs.workers
            )
            order_col = consensus.magnitude

        sort_vals = cols[order_col]
        s_ser = pd.Series(sort_vals).sort_values(ascending=True)
        final_col, final_asc = (
            (consensus.magnitude, bool(consensus.magnitude_ascending))
            if consensus.magnitude is not None
            else (consensus.specificity, bool(consensus.specificity_ascending))
        )
        if lrs.double_sort:
            if final_col == order_col and final_asc:
                s_ser = s_ser.sort_values(ascending=True)
            else:
                s_ser = pd.Series(cols[final_col][s_ser.index.to_numpy()], index=s_ser.index).sort_values(
                    ascending=final_asc
                )
        s_order = s_ser.index.to_numpy()

        data = {}
        for name, (idx_obj, arr_idx) in lrs.string_cols.items():
            data[name] = idx_obj.take(arr_idx[s_order])
        for name, arr in cols.items():
            data[name] = arr[s_order]
        return pd.DataFrame(data, index=s_ser.index)

    first, *rest = lrs.values()
    joint = first.copy()
    for other in rest:
        for name in other:
            if name not in joint:
                joint[name] = other[name].to_numpy()
    joint = joint.sort_values(pipe.P.primary).reset_index(drop=True)
    rank = _bind(
        pipe._aggregate.__globals__["_rank_aggregate"], _robust_rank_aggregate=_rra
    )
    return _bind(pipe._aggregate, _rank_aggregate=rank)({"joint": joint}, **kwargs)


def _pvalues_core(observed, x, labels, n_perms, seed, n_jobs, lig, rec, src, tgt):
    """Fast CSC-batched SIMD + pipelined permutation p-values (only 1 JIT kernel on standard sizes)."""
    n_groups = len(labels.cat.categories)
    code_dtype = np.uint8 if n_groups <= 256 else (np.uint16 if n_groups <= 65536 else np.int32)
    codes = labels.cat.codes.to_numpy(dtype=code_dtype)
    counts = np.bincount(codes, minlength=n_groups)
    n = n_perms
    if n <= 0:
        raise _UnsupportedInput

    genes, inv = np.unique(np.r_[lig, rec], return_inverse=True)
    x = x[:, genes]
    if not x.has_sorted_indices:
        x = _ordered(x)
    lig, rec = np.split(inv, 2)
    obs_f64 = np.asarray(observed, dtype=np.float64)
    tolerance = perm._TIE_RTOL * np.abs(obs_f64)

    lo = x.data.min(initial=np.inf)
    hi = x.data.max(initial=0.)
    sequential = bool(
        x.dtype == np.float32 and x.has_canonical_format and lo > 0
        and float(hi) * int(counts.max()) <= float(np.spacing(lo)) * 2**53
    )
    cells, width = x.shape
    rng = np.random.default_rng(seed)
    with perm._numba_threads(n_jobs):
        workers = min(n, perm.nb.get_num_threads())

    if sequential and cells < (1 << 31) and width * n_groups < (1 << 31) and x.nnz < (1 << 31):
        from ._kernel import csc_batch_count, gen_perms_pcg64_u32

        x_csc = x.tocsc()
        csc_data = np.asarray(x_csc.data, dtype=np.float32)
        csc_indices = np.asarray(x_csc.indices, dtype=np.int32)
        csc_indptr = np.asarray(x_csc.indptr, dtype=np.int32)
        counts_f64 = counts.astype(np.float64)

        left = (lig * n_groups + src).astype(np.int32)
        right = (rec * n_groups + tgt).astype(np.int32)
        pair_order = np.argsort(left, kind="mergesort")
        left_s = np.ascontiguousarray(left[pair_order])
        right_s = np.ascontiguousarray(right[pair_order])
        obs_s = np.ascontiguousarray(obs_f64[pair_order])
        tol_s = np.ascontiguousarray(tolerance[pair_order])

        use_pcg64 = isinstance(rng.bit_generator, np.random.PCG64)
        if use_pcg64:
            st = rng.bit_generator.state
            s_val = st["state"]["state"]
            inc_val = st["state"]["inc"]
            rng_state = np.array(
                [
                    (s_val >> 64) & 0xFFFFFFFFFFFFFFFF,
                    s_val & 0xFFFFFFFFFFFFFFFF,
                    (inc_val >> 64) & 0xFFFFFFFFFFFFFFFF,
                    inc_val & 0xFFFFFFFFFFFFFFFF,
                    int(st["has_uint32"]),
                    int(st["uinteger"]),
                ],
                dtype=np.uint64,
            )
        else:
            positions = np.arange(cells, dtype=np.int32)

        max_b_mem = max(1, (1 << 23) // max(1, cells * (1 if code_dtype == np.uint8 else 2)))
        target_b = 64 if (workers == 1 and n_groups <= 16) else 32
        B = min(target_b, max_b_mem, max(1, (n + workers - 1) // workers))

        if workers <= 1:
            hits_s = np.zeros(len(left_s), dtype=np.int64)
            L_T = np.empty((cells, B), dtype=code_dtype)
            for start in range(0, n, B):
                blen = min(B, n - start)
                buf = L_T if blen == B else np.empty((cells, blen), dtype=code_dtype)
                if use_pcg64:
                    gen_perms_pcg64_u32(rng_state, codes, buf)
                else:
                    for p in range(blen):
                        buf[rng.permutation(positions), p] = codes
                csc_batch_count(
                    csc_data, csc_indices, csc_indptr, buf, counts_f64,
                    n_groups, width, left_s, right_s, obs_s, tol_s, hits_s,
                )
            total_hits = hits_s
        else:
            if not csc_batch_count.signatures:
                csc_batch_count(
                    csc_data[:0], csc_indices[:0], np.zeros(1, dtype=np.int32),
                    np.empty((0, 1), dtype=code_dtype), counts_f64[:0],
                    0, 0, left_s[:0], right_s[:0], obs_s[:0], tol_s[:0],
                    np.zeros(0, dtype=np.int64),
                )
            hits_w = np.zeros((workers, len(left_s)), dtype=np.int64)
            slot_q = SimpleQueue()
            for w in range(workers):
                slot_q.put(w)

            def run_batch(buf):
                w = slot_q.get()
                try:
                    csc_batch_count(
                        csc_data, csc_indices, csc_indptr, buf, counts_f64,
                        n_groups, width, left_s, right_s, obs_s, tol_s, hits_w[w],
                    )
                finally:
                    slot_q.put(w)

            in_flight = []
            max_in_flight = workers + 2
            with ThreadPoolExecutor(workers) as pool:
                for start in range(0, n, B):
                    if len(in_flight) >= max_in_flight:
                        in_flight.pop(0).result()
                    blen = min(B, n - start)
                    buf = np.empty((cells, blen), dtype=code_dtype)
                    if use_pcg64:
                        gen_perms_pcg64_u32(rng_state, codes, buf)
                    else:
                        for p in range(blen):
                            buf[rng.permutation(positions), p] = codes
                    in_flight.append(pool.submit(run_batch, buf))
                for fut in in_flight:
                    fut.result()
            total_hits = hits_w.sum(axis=0)

        out = np.empty(len(left_s), dtype=np.float64)
        out[pair_order] = total_hits / n
        return out

    from ._kernel import count
    args = (x.data, x.indices, x.indptr, codes, counts, width,
            src * width + lig, tgt * width + rec, obs_f64, tolerance, sequential)
    size = workers * max(1, (1 << 24) // (cells * workers))
    hits = np.zeros((workers, len(lig)), dtype=np.int64)
    positions = np.arange(cells, dtype=np.int32 if cells < 2**31 else np.int64)
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, n, size):
            block = np.empty((min(n - start, size), cells), positions.dtype)
            for row in block:
                row[:] = rng.permutation(positions)
            futures = [
                pool.submit(count, part, *args, hits[i])
                for i, part in enumerate(np.array_split(block, workers)) if len(part)
            ]
            for job in futures:
                job.result()
    return hits.sum(axis=0) / n


def _pvalues(observed, params, lig, rec, src, tgt, score):
    x = params.get("matrix")
    if x is None:
        x = pipe.get_x(params["adata"])
    return _pvalues_core(
        observed, x, params["adata"].obs["@label"],
        params["n_perms"], params["seed"], params["n_jobs"],
        lig, rec, src, tgt,
    )


def _run_fast_consensus(kwargs):
    """End-to-end zero-pandas pipeline for default five-method rank_aggregate."""
    adata = kwargs["adata"]
    groupby = kwargs["groupby"]
    resource_name = kwargs["resource_name"]
    resource = kwargs["resource"]
    interactions = kwargs["interactions"]
    expr_prop = kwargs["expr_prop"]
    min_cells = kwargs["min_cells"]
    base = kwargs["base"]
    n_perms = kwargs["n_perms"]
    seed = kwargs["seed"]
    verbose = kwargs["verbose"]
    use_raw = kwargs["use_raw"]
    n_jobs = kwargs["n_jobs"]
    layer = kwargs["layer"]
    consensus = kwargs["consensus"]
    consensus_opts = kwargs.get("consensus_opts")
    aggregate_method = kwargs.get("aggregate_method", "rra")
    return_all_lrs = kwargs.get("return_all_lrs", False)
    spatial_key = kwargs.get("spatial_key")

    if not isinstance(adata, ad.AnnData) or spatial_key is not None or groupby is None:
        raise _UnsupportedInput
    if any(m.permute for m in consensus.methods):
        n_perms = pipe._check_n_perms(n_perms)

    expected_names = ("CellPhoneDB", "Connectome", "log2FC", "NATMI", "SingleCellSignalR")
    if tuple(m.method_name for m in consensus.methods) != expected_names:
        raise _UnsupportedInput

    res_df = _load_resource_fast(interactions, resource, resource_name, verbose)
    if res_df.empty:
        raise _UnsupportedInput
    # NATMI sums exploded rows, so repeated subunits invalidate per-gene sums.
    # Only custom resources can contain repeats in LIANA 2.1.2.
    if resource is not None or interactions is not None:
        for column in ("ligand", "receptor"):
            for name in res_df[column].unique():
                if "_" in name:
                    parts = name.split("_")
                    if len(parts) != len(set(parts)):
                        raise _UnsupportedInput

    X_raw = pre._choose_mtx_rep(adata=adata, use_raw=use_raw, layer=layer, verbose=verbose)
    if not isspmatrix_csr(X_raw):
        raise _UnsupportedInput
    n_obs, n_vars = X_raw.shape
    if n_obs == 0 or n_vars == 0:
        raise _UnsupportedInput

    if use_raw and layer is None:
        if adata.raw is None:
            raise ValueError("`.raw` is not initialized!")
        var_names = adata.raw.var_names
    else:
        var_names = adata.var_names
    if not var_names.is_unique:
        from anndata.utils import make_index_unique
        var_names = make_index_unique(var_names)

    obs = pipe.get_obs(adata)
    if groupby not in obs.columns:
        raise KeyError(f"`{groupby}` not found in `adata.obs.columns`.")
    col_series = obs[groupby]
    if col_series.dtype.name != "category":
        pre._logg(f"Converting `{groupby}` to categorical!", level="warn", verbose=verbose)
        col_series = col_series.astype("category")
    if (n_unlabelled := int(col_series.isna().sum())) > 0:
        raise ValueError(
            f"{n_unlabelled} of {n_obs} cells carry no `{groupby}` label -- the column holds "
            f"NaN for them. Drop or label those cells first, e.g. "
            f"`adata = adata[adata.obs[{groupby!r}].notna()].copy()`."
        )
    if min_cells is None:
        raise ValueError(
            f"`min_cells` must be an integer when `groupby` is given, got None. "
            f"Pass `min_cells=0` to keep every group of `{groupby}`."
        )

    # Single-pass min/max validation (checks NaN, +-inf, negative, zero with zero temp arrays!)
    d32 = X_raw.data if X_raw.dtype == np.float32 else X_raw.data.astype(np.float32)
    if d32.size:
        min_v = float(d32.min())
        max_v = float(d32.max())
        if not (np.isfinite(min_v) and np.isfinite(max_v)):
            raise ValueError("mat contains non finite values (nan or inf), please set them to 0 or remove them.")
        if min_v < 0.0:
            raise ValueError(
                f"mat contains negative values (minimum: {min_v:.4g}), but this method requires "
                "non-negative expression -- scaled or centred data is meaningless here. Pass "
                "non-negative (log-normalised) expression via `use_raw=True`, `layer=...`, or place "
                "it in `.X`."
            )
        has_zero = min_v == 0.0
    else:
        min_v = max_v = 0.0
        has_zero = False

    # Write-only L1-resident bool mask for empty features (5x faster than np.bincount!)
    col_seen = np.zeros(n_vars, dtype=np.bool_)
    if has_zero:
        nz_mask = d32 != 0.0
        col_seen[X_raw.indices[nz_mask]] = True
    else:
        nz_mask = None
        col_seen[X_raw.indices] = True

    n_valid_vars = int(col_seen.sum())
    n_empty_f = n_vars - n_valid_vars
    if n_empty_f > 0:
        pre._logg(f"{n_empty_f} features of mat are empty, they will be removed.", level="warn", verbose=verbose)
        valid_var_names = var_names[col_seen]
    else:
        valid_var_names = var_names

    if verbose is not None:
        if has_zero:
            # Empty trailing rows start one past the last stored entry.
            starts = X_raw.indptr[:-1][np.diff(X_raw.indptr) > 0]
            n_empty_s = n_obs - np.count_nonzero(np.logical_or.reduceat(nz_mask, starts))
        else:
            n_empty_s = n_obs - np.count_nonzero(np.diff(X_raw.indptr))
        if n_empty_s > 0:
            pre._logg(
                f"{n_empty_s} cells of mat have no expressed features; they will be scored as zero.",
                level="warn", verbose=verbose,
            )
        if d32.size and max_v > 0.0:
            nz_d = d32[nz_mask] if has_zero else d32
            if nz_d.size:
                sample = nz_d[:: max(1, nz_d.size // 2000)]
                integral = max_v > 1 and bool(np.allclose(sample, np.round(sample)))
                if integral or max_v > pre._LOG1P_CEILING:
                    reason = "its values are all integers" if integral else f"its maximum is {max_v:.6g}"
                    pre._logg(
                        f"mat does not look log1p-normalised -- {reason}. Pass log-normalised counts via "
                        "`use_raw=True`, `layer=...`, or place them in `.X`.",
                        level="warn", verbose=verbose,
                    )

    cats = col_series.cat.categories
    raw_codes = col_series.cat.codes.to_numpy(dtype=np.int32)
    cat_counts = np.bincount(raw_codes, minlength=len(cats))
    keep_cat_mask = cat_counts >= min_cells
    all_kept = bool(keep_cat_mask.all())
    if not all_kept:
        excluded = [str(c) for c, k in zip(cats, keep_cat_mask) if not k]
        kept_rows = np.flatnonzero(keep_cat_mask[raw_codes]).astype(np.int32)
        kept_labels = col_series.iloc[kept_rows]
        if hasattr(kept_labels.cat, "remove_unused_categories"):
            kept_labels = kept_labels.cat.remove_unused_categories()
        pre._logg(
            "The following cell identities were excluded: {}".format(", ".join(excluded)),
            level="warn", verbose=verbose,
        )
    else:
        kept_rows = None
        kept_labels = col_series

    if verbose is not None:
        pre.check_vars(valid_var_names, complex_sep="_", verbose=verbose)

    groups = kept_labels.cat.categories
    n_groups = len(groups)
    if n_groups < 2 or not all(isinstance(name, str) for name in groups):
        raise _UnsupportedInput

    # Fast complex explode + set-based coverage check (0.2ms instead of 116ms!)
    var_list = var_names.tolist()
    valid_var_set = set(valid_var_names.tolist()) if n_empty_f > 0 else set(var_list)
    kept_lc, kept_rc, raw_entities_set, has_dup = _fast_explode_and_filter(res_df, valid_var_set)
    if has_dup:
        raise _UnsupportedInput

    if not raw_entities_set:
        prop_missing = 1.0
        x_missing = "values in interactions argument"
    else:
        missing_ents = [g for g in sorted(raw_entities_set) if g not in valid_var_set]
        prop_missing = len(missing_ents) / len(raw_entities_set)
        x_missing = ", ".join(missing_ents)
    if prop_missing > 0.98:
        raise ValueError(
            f"Please check if appropriate organism/ID type was provided! "
            f"Allowed proportion (0.98) of missing resource elements exceeded ({prop_missing:.2f}). "
            f"Too few features from the resource were found in the data. [{x_missing}] missing from var_names"
        )
    pre._logg(
        f"{prop_missing:.2f} of entities in the resource are missing from the data.",
        verbose=bool(verbose) & (prop_missing > 0),
    )
    if not kept_lc:
        raise _UnsupportedInput

    # Collect final genes in alphabetical order + O(1) dict lookup to original col indices
    final_gene_set = set()
    for lc in kept_lc:
        if "_" in lc:
            final_gene_set.update(lc.split("_"))
        else:
            final_gene_set.add(lc)
    for rc in kept_rc:
        if "_" in rc:
            final_gene_set.update(rc.split("_"))
        else:
            final_gene_set.add(rc)
    final_genes = sorted(final_gene_set)
    n_genes = len(final_genes)
    var_to_orig = {name: i for i, name in enumerate(var_list)}
    orig_cols = np.array([var_to_orig[g] for g in final_genes], dtype=np.int32)
    final_genes_idx = pd.Index(final_genes)

    with perm._numba_threads(n_jobs):
        workers = max(1, perm.nb.get_num_threads())

    # Exact 0-ULP mat_mean (no full-matrix row copy when kept_rows is not None!)
    var_arr = var_names.to_numpy()
    alpha_order = np.argsort(var_arr)
    if X_raw.has_canonical_format and np.array_equal(alpha_order, np.arange(n_vars)):
        alpha_rank = None
    else:
        alpha_rank = np.empty(n_vars, dtype=np.int32)
        alpha_rank[alpha_order] = np.arange(n_vars, dtype=np.int32)
    mat_mean = _exact_mat_mean_parallel(
        X_raw, d32, kept_rows, alpha_rank, n_vars, n_valid_vars, has_zero, workers
    )

    # Direct C++ SciPy column slice on resource genes only (slice cols BEFORE rows to avoid copying all genes!)
    x_res = X_raw[:, orig_cols]
    if not all_kept:
        x_res = x_res[kept_rows]
    if x_res.dtype != np.float32:
        x_res = x_res.astype(np.float32)
    if has_zero:
        x_res.eliminate_zeros()
    if not x_res.has_canonical_format:
        x_res.sum_duplicates()
    elif not x_res.has_sorted_indices:
        x_res.sort_indices()
    x_res.has_canonical_format = True

    if verbose:
        print(f"Generating ligand-receptor stats for {x_res.shape[0]} samples and {n_genes} features")
        # Upstream rebuilds AnnData without the caller's uns metadata.
        print("Assuming that counts were `natural` log-normalized!")

    # Compute exact 0-ULP group stats
    means, props, zscores, logfc = _compute_stats(x_res, kept_labels, base, workers)

    # Exact pandas-compensated NATMI gene sums over all n_groups (~0.5 ms!)
    gene_means_sum = (
        pd.Series(means.ravel())
        .groupby(np.tile(np.arange(n_genes, dtype=np.int32), n_groups), sort=False)
        .sum()
        .to_numpy()
    )

    # Separable complex filtering & minimum-subunit resolution in pure NumPy!
    gene_to_id = {g: i for i, g in enumerate(final_genes)}
    pair_order_res = sorted(range(len(kept_lc)), key=lambda i: (kept_lc[i], kept_rc[i]))
    sorted_lc = [kept_lc[i] for i in pair_order_res]
    sorted_rc = [kept_rc[i] for i in pair_order_res]

    uniq_lc = list(dict.fromkeys(sorted_lc))
    uniq_rc = list(dict.fromkeys(sorted_rc))
    lc_to_id = {s: i for i, s in enumerate(uniq_lc)}
    rc_to_id = {s: i for i, s in enumerate(uniq_rc)}
    pair_lc = np.array([lc_to_id[s] for s in sorted_lc], dtype=np.int32)
    pair_rc = np.array([rc_to_id[s] for s in sorted_rc], dtype=np.int32)
    n_pairs = len(pair_lc)

    def resolve_side(uniq_list):
        n_u = len(uniq_list)
        ok = np.empty((n_groups, n_u), dtype=bool)
        best = np.empty((n_groups, n_u), dtype=np.int32)
        single_pos = []
        single_gid = []
        for u_id, name in enumerate(uniq_list):
            if "_" not in name:
                single_pos.append(u_id)
                single_gid.append(gene_to_id[name])
            else:
                sub_gs = np.array([gene_to_id[g] for g in name.split("_")], dtype=np.int32)
                ok[:, u_id] = np.all(props[:, sub_gs] >= expr_prop, axis=1)
                best[:, u_id] = sub_gs[np.argmin(means[:, sub_gs], axis=1)]
        if single_pos:
            sp = np.asarray(single_pos, dtype=np.int32)
            sg = np.asarray(single_gid, dtype=np.int32)
            ok[:, sp] = props[:, sg] >= expr_prop
            best[:, sp] = sg[None, :]
        return ok, best

    ok_l, best_l = resolve_side(uniq_lc)
    ok_r, best_r = resolve_side(uniq_rc)

    # Enumerate surviving pairs in lexicographically sorted (source, target, lc, rc) order!
    group_names = list(groups)
    g_order = sorted(range(n_groups), key=lambda i: group_names[i])
    src_chunks = []
    tgt_chunks = []
    pair_chunks = []
    flag_chunks = []
    all_pair_idx = np.arange(n_pairs, dtype=np.int32) if return_all_lrs else None

    for s in g_order:
        ol = ok_l[s, pair_lc]
        for t in g_order:
            valid = ol & ok_r[t, pair_rc]
            if return_all_lrs:
                src_chunks.append(np.full(n_pairs, s, dtype=np.int32))
                tgt_chunks.append(np.full(n_pairs, t, dtype=np.int32))
                pair_chunks.append(all_pair_idx)
                flag_chunks.append(valid)
            else:
                idx = np.flatnonzero(valid).astype(np.int32)
                if len(idx):
                    src_chunks.append(np.full(len(idx), s, dtype=np.int32))
                    tgt_chunks.append(np.full(len(idx), t, dtype=np.int32))
                    pair_chunks.append(idx)

    if not src_chunks:
        raise _UnsupportedInput

    src_g = np.concatenate(src_chunks)
    tgt_g = np.concatenate(tgt_chunks)
    p_idx = np.concatenate(pair_chunks)
    n_rows = len(p_idx)
    lc_ids = pair_lc[p_idx]
    rc_ids = pair_rc[p_idx]
    lig_g = best_l[src_g, lc_ids]
    rec_g = best_r[tgt_g, rc_ids]

    l_m = means[src_g, lig_g]
    r_m = means[tgt_g, rec_g]
    l_p = props[src_g, lig_g]
    r_p = props[tgt_g, rec_g]

    if return_all_lrs:
        keep_mask = np.concatenate(flag_chunks)
        if not bool(keep_mask.any()):
            raise _UnsupportedInput
        all_pass = bool(keep_mask.all())
    else:
        keep_mask = None
        all_pass = True

    def score_masked(fn, ascending):
        if all_pass:
            return fn(None)
        km = keep_mask
        sub_val = fn(km)
        out = np.empty(n_rows, dtype=sub_val.dtype)
        out[km] = sub_val
        fill = _assign_min_or_max(pd.Series(sub_val), ascending)
        out[~km] = fill
        return out

    if verbose:
        print("Running CellPhoneDB")
    if all_pass:
        lr_means = l_m + r_m
        lr_means /= 2
        lr_means[(l_m == 0) | (r_m == 0)] = 0
        if n_perms is not None:
            cellphone_pvals = _pvalues_core(
                lr_means, x_res, kept_labels, n_perms, seed, n_jobs, lig_g, rec_g, src_g, tgt_g
            )
        else:
            cellphone_pvals = None
    else:
        km = keep_mask
        lm_k, rm_k = l_m[km], r_m[km]
        lr_m_k = lm_k + rm_k
        lr_m_k /= 2
        lr_m_k[(lm_k == 0) | (rm_k == 0)] = 0
        lr_means = np.empty(n_rows, dtype=lr_m_k.dtype)
        lr_means[km] = lr_m_k
        lr_means[~km] = _assign_min_or_max(pd.Series(lr_m_k), False)
        if n_perms is not None:
            pv_k = _pvalues_core(
                lr_m_k, x_res, kept_labels, n_perms, seed, n_jobs,
                lig_g[km], rec_g[km], src_g[km], tgt_g[km],
            )
            cellphone_pvals = np.empty(n_rows, dtype=np.float64)
            cellphone_pvals[km] = pv_k
            cellphone_pvals[~km] = _assign_min_or_max(pd.Series(pv_k), True)
        else:
            cellphone_pvals = None

    if verbose:
        print("Running Connectome")
    expr_prod = score_masked(
        lambda m: (l_m * r_m) if m is None else (l_m[m] * r_m[m]), False
    )
    scaled_weight = score_masked(
        lambda m: ((zscores[src_g, lig_g] + zscores[tgt_g, rec_g]) / 2)
        if m is None
        else ((zscores[src_g[m], lig_g[m]] + zscores[tgt_g[m], rec_g[m]]) / 2),
        False,
    )

    if verbose:
        print("Running log2FC")
    lr_logfc = score_masked(
        lambda m: ((logfc[src_g, lig_g] + logfc[tgt_g, rec_g]) / 2)
        if m is None
        else ((logfc[src_g[m], lig_g[m]] + logfc[tgt_g[m], rec_g[m]]) / 2),
        False,
    )

    if verbose:
        print("Running NATMI")
    l_sum = gene_means_sum[lig_g]
    r_sum = gene_means_sum[rec_g]
    spec_weight = score_masked(
        lambda m: ((l_m / l_sum) * (r_m / r_sum))
        if m is None
        else ((l_m[m] / l_sum[m]) * (r_m[m] / r_sum[m])),
        False,
    )

    if verbose:
        print("Running SingleCellSignalR")
    def _sca(m):
        lm = l_m if m is None else l_m[m]
        rm = r_m if m is None else r_m[m]
        lr_sqrt = np.sqrt(lm) * np.sqrt(rm)
        return lr_sqrt / (lr_sqrt + mat_mean)

    lrscore = score_masked(_sca, False)

    cols = {
        "ligand_means": l_m,
        "receptor_means": r_m,
        "ligand_props": l_p,
        "receptor_props": r_p,
        "lr_means": lr_means,
    }
    if cellphone_pvals is not None:
        cols["cellphone_pvals"] = cellphone_pvals
    cols["expr_prod"] = expr_prod
    cols["scaled_weight"] = scaled_weight
    cols["lr_logfc"] = lr_logfc
    cols["spec_weight"] = spec_weight
    cols["lrscore"] = lrscore

    groups_idx = pd.Index(group_names)
    lc_idx_obj = pd.Index(uniq_lc)
    rc_idx_obj = pd.Index(uniq_rc)
    string_cols = {
        "source": (groups_idx, src_g),
        "target": (groups_idx, tgt_g),
        "ligand_complex": (lc_idx_obj, lc_ids),
        "receptor_complex": (rc_idx_obj, rc_ids),
        "ligand": (final_genes_idx, lig_g),
        "receptor": (final_genes_idx, rec_g),
    }

    bundle = _FastBundle(cols, string_cols, n_rows, workers, double_sort=True)
    return _aggregate(
        bundle,
        consensus=consensus,
        aggregate_method=aggregate_method,
        _consensus_opts=consensus_opts,
        verbose=verbose,
    )


def accelerate(original, kwargs):
    methods = kwargs["consensus"].methods
    if (
        kwargs.get("consensus_opts") is False
        or len(methods) != 5
        or methods[0].fun is not _cellphonedb_score
        or any(m.complex_cols != ["ligand_means", "receptor_means"] for m in methods)
        or any(m.permute for m in methods[1:])
    ):
        return original(**kwargs)

    general = kwargs.get("groupby_pairs") is not None or bool(kwargs.get("supp_columns"))
    if not general:
        try:
            return _run_fast_consensus(kwargs)
        except _UnsupportedInput:
            return original(**kwargs)

    resolved = None
    buffers = {}

    def shared(**kw):
        nonlocal resolved
        if resolved is None:
            resolved = pipe._filter_reassemble_complexes(**kw)
        return resolved.copy(deep=False)

    arrays = _ResourceArrays()
    prepare = _bind(
        pipe._prepare_lr_stats,
        get_x=_matrix_for_mean,
        assert_covered=_bind(pipe.assert_covered, np=arrays),
        filter_resource=_bind(pipe.filter_resource, np=arrays),
    )
    method = _bind(
        pipe._run_method,
        _filter_reassemble_complexes=shared,
        _get_means_perms=lambda **kw: {**kw, **buffers},
        _perm_pvals=_pvalues,
    )
    try:
        return _bind(
            original,
            _prepare_lr_stats=prepare,
            _run_method=method,
            _aggregate=_aggregate,
        )(**kwargs)
    except _UnsupportedInput:
        return original(**kwargs)
