"""ctypes marshaling bridge between OrthoFinder v3.2 Python objects and `_of_fast_c.c`.

Provides three batch accelerators:
  1. `run_stride_native`      — full STRIDE tree scan in C99 (+ OpenMP)
  2. `run_prune_trees_native` — full update_trees subtree pruning in C99 (+ OpenMP)
  3. `run_reconcile_native`   — full Pass 1 / Pass 2 rooting, resolve, orthologs,
                                duplications, xenologs, HOGs, and resolved tree write
"""
from __future__ import annotations

from collections import defaultdict
import ctypes
import os
from typing import Any

import numpy as np

from .native_loader import load_native_lib

_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_INT64_P = ctypes.POINTER(ctypes.c_int64)
_C_UINT64_P = ctypes.POINTER(ctypes.c_uint64)
_C_UINT8_P = ctypes.POINTER(ctypes.c_uint8)
_C_VOID_P = ctypes.c_void_p
_C_CHAR_P = ctypes.c_char_p


def _as_i32_p(arr: np.ndarray):
    return arr.ctypes.data_as(_C_INT32_P)


def _as_i64_p(arr: np.ndarray):
    return arr.ctypes.data_as(_C_INT64_P)


def _as_u64_p(arr: np.ndarray):
    return arr.ctypes.data_as(_C_UINT64_P)


def _as_u8_p(arr: np.ndarray):
    return arr.ctypes.data_as(_C_UINT8_P)


def _cstr_array(items: list[bytes]):
    arr = (_C_CHAR_P * len(items))()
    for i, b in enumerate(items):
        arr[i] = b
    return arr


# ---------------------------------------------------------------------------
# 1. Native STRIDE Batch
# ---------------------------------------------------------------------------

def run_stride_native(
    tree_files: list[str],
    n_processors: int,
    gene_to_species_map,
    species,
    dict_clades: dict,
    clade_names: dict,
    q_write_dup_trees: bool = False,
):
    """Run STRIDE tree scanning in C99 (+ OpenMP). Returns None if unsupported."""
    if q_write_dup_trees:
        return None
    if getattr(gene_to_species_map, "__name__", "") != "gene_to_species_dash":
        return None
    lib = load_native_lib()
    if lib is None:
        return None

    # Build species bit mapping (requires canonical non-negative integer species IDs)
    sp_list: list[str] = []
    sp_to_bit: dict[str, int] = {}
    sp_int_ids: list[int] = []
    for sp in sorted(species):
        if not sp.isdigit() or (len(sp) > 1 and sp[0] == "0"):
            return None
        sid = int(sp)
        if sid < 0 or sid > 100000:
            return None
        sp_to_bit[sp] = len(sp_list)
        sp_list.append(sp)
        sp_int_ids.append(sid)

    n_sp = len(sp_list)
    if n_sp == 0:
        return defaultdict(int), set()
    W = (n_sp + 63) // 64
    sp_id_max = max(sp_int_ids)
    sp_id_to_bit = np.full(sp_id_max + 1, -1, dtype=np.int32)
    for b, sid in enumerate(sp_int_ids):
        sp_id_to_bit[sid] = b

    # Sort clades by size ascending (matches CladeIndex)
    clade_keys = sorted(dict_clades.keys(), key=len)
    n_clades = len(clade_keys)
    clade_masks = np.zeros((n_clades, W), dtype=np.uint64)
    clade_sizes = np.zeros(n_clades, dtype=np.int32)
    exp_nx = np.zeros(n_clades, dtype=np.int32)
    exp_ny = np.zeros(n_clades, dtype=np.int32)
    exp_x0 = np.zeros((n_clades, W), dtype=np.uint64)
    exp_x1 = np.zeros((n_clades, W), dtype=np.uint64)
    exp_y0 = np.zeros((n_clades, W), dtype=np.uint64)
    exp_y1 = np.zeros((n_clades, W), dtype=np.uint64)
    exp_X = np.zeros((n_clades, W), dtype=np.uint64)
    exp_Y = np.zeros((n_clades, W), dtype=np.uint64)
    clade_is_all_sp = np.zeros(n_clades, dtype=np.int32)

    def _fill_mask(row, sset):
        for s in sset:
            b = sp_to_bit.get(s)
            if b is None:
                return False
            row[b >> 6] |= np.uint64(1) << np.uint64(b & 63)
        return True

    for k, ck in enumerate(clade_keys):
        clade_sizes[k] = len(ck)
        if not _fill_mask(clade_masks[k], ck):
            return None
        if ck == species:
            clade_is_all_sp[k] = 1
        ec = dict_clades[ck]
        if len(ec) != 2:
            exp_nx[k] = 99
            exp_ny[k] = 99
            continue
        ec0, ec1 = ec[0], ec[1]
        exp_nx[k] = len(ec0)
        exp_ny[k] = len(ec1)
        if len(ec0) >= 1:
            if not _fill_mask(exp_x0[k], ec0[0]):
                return None
            exp_X[k] |= exp_x0[k]
        if len(ec0) >= 2:
            if not _fill_mask(exp_x1[k], ec0[1]):
                return None
            exp_X[k] |= exp_x1[k]
        if len(ec1) >= 1:
            if not _fill_mask(exp_y0[k], ec1[0]):
                return None
            exp_Y[k] |= exp_y0[k]
        if len(ec1) >= 2:
            if not _fill_mask(exp_y1[k], ec1[1]):
                return None
            exp_Y[k] |= exp_y1[k]

    # Prefix table: first index with clade_sizes[k] >= s
    size_start = np.full(n_sp + 2, n_clades, dtype=np.int32)
    cur = 0
    for s in range(n_sp + 2):
        while cur < n_clades and clade_sizes[cur] < s:
            cur += 1
        size_start[s] = cur

    n_trees = len(tree_files)
    if n_trees == 0:
        return defaultdict(int), set()

    path_bytes = [os.fsencode(fn) for fn in tree_files]
    c_paths = _cstr_array(path_bytes)
    out_clade_counts = np.zeros(n_clades, dtype=np.int64)
    out_term_counts = np.zeros(n_sp, dtype=np.int64)
    out_fallback = np.zeros(n_trees, dtype=np.int32)
    out_hits_buf = _C_VOID_P(0)
    out_hits_len = ctypes.c_size_t(0)

    lib.of_stride_batch(
        n_trees,
        c_paths,
        n_sp,
        W,
        sp_id_max,
        _as_i32_p(sp_id_to_bit),
        n_clades,
        _as_u64_p(clade_masks),
        _as_i32_p(clade_sizes),
        _as_i32_p(size_start),
        _as_i32_p(exp_nx),
        _as_i32_p(exp_ny),
        _as_u64_p(exp_x0),
        _as_u64_p(exp_x1),
        _as_u64_p(exp_y0),
        _as_u64_p(exp_y1),
        _as_u64_p(exp_X),
        _as_u64_p(exp_Y),
        _as_i32_p(clade_is_all_sp),
        max(1, int(n_processors)),
        _as_i64_p(out_clade_counts),
        _as_i64_p(out_term_counts),
        _as_i32_p(out_fallback),
        ctypes.byref(out_hits_buf),
        ctypes.byref(out_hits_len),
    )

    agg_supported = defaultdict(int)
    agg_genes_post_dup: set[frozenset[str]] = set()
    try:
        for k in range(n_clades):
            c = int(out_clade_counts[k])
            if c > 0:
                agg_supported[frozenset(clade_keys[k])] += c
        for b in range(n_sp):
            c = int(out_term_counts[b])
            if c > 0:
                agg_supported[frozenset((sp_list[b],))] += c
        if out_hits_buf.value and out_hits_len.value > 0:
            raw = ctypes.string_at(out_hits_buf.value, out_hits_len.value)
            for chunk in raw.split(b"\x00"):
                if not chunk:
                    continue
                genes = chunk.decode("utf-8").splitlines()
                if genes:
                    agg_genes_post_dup.add(frozenset(genes))
    finally:
        if out_hits_buf.value:
            lib.of_free(out_hits_buf)

    # Handle any rare fallback trees via Python STRIDE worker
    fb_idxs = np.flatnonzero(out_fallback)
    if fb_idxs.size > 0:
        from orthofinder.species_tree import stride as stride_mod
        stride_mod._init_worker(gene_to_species_map, species, dict_clades, clade_names, q_write_dup_trees)
        for ti in fb_idxs.tolist():
            res = stride_mod._worker_tree(tree_files[ti])
            if res is None:
                continue
            sup, gpd = res
            for k, v in sup.items():
                agg_supported[k] += v
            agg_genes_post_dup |= gpd

    return agg_supported, agg_genes_post_dup


# ---------------------------------------------------------------------------
# 2. Native Prune Trees Batch (`update_trees.post_ogs_processing`)
# ---------------------------------------------------------------------------

def run_prune_trees_native(
    unique_ogs: list[str],
    resolved_trees_id_dir: str,
    hog_index: dict,
    name_dict: dict,
    species_names: list[str],
    nprocess: int,
    tree_file_index: dict,
    *,
    return_successes: bool = False,
) -> list[tuple[str, dict]] | tuple[list[tuple[str, dict]], list[tuple[str, str, str]]] | None:
    """Prune all N0 HOG trees in C99 (+ OpenMP).

    Returns list of any fallback `(unique_og, row)` pairs, or `None` if native unavailable.
    """
    lib = load_native_lib()
    if lib is None:
        return None

    os.makedirs(resolved_trees_id_dir, exist_ok=True)
    species_set = set(species_names)

    in_path_list: list[bytes] = []
    req_off_list: list[int] = [0]
    out_path_list: list[bytes] = []
    parent_name_list: list[bytes] = []
    blob_list: list[bytes] = []
    blob_len_list: list[int] = []
    req_meta: list[tuple[str, dict, str, str]] = []

    for unique_og in unique_ogs:
        tfn = tree_file_index.get(unique_og)
        if tfn is None:
            continue
        hog_entries = hog_index.get(unique_og, [])
        if not hog_entries:
            continue
        if len(hog_entries) > 1:
            hog_entries = sorted(hog_entries, key=lambda r: str(r.get("HOG", "")))

        in_path_list.append(os.fsencode(tfn))
        for row in hog_entries:
            hog_name = name_dict.get(row.get("HOG"), row.get("HOG"))
            parent_node = row.get("Gene Tree Parent Clade")
            if not parent_node:
                continue
            genes: list[str] = []
            for col, v in row.items():
                if not v or col not in species_set:
                    continue
                for x in str(v).split(","):
                    x = x.strip()
                    if x:
                        genes.append(x)
            if len(genes) < 2:
                continue
            blob = ("\n".join(genes) + "\n").encode("utf-8")
            out_path = os.path.join(resolved_trees_id_dir, f"{hog_name}.txt")
            out_path_list.append(os.fsencode(out_path))
            parent_name_list.append(str(parent_node).encode("utf-8"))
            blob_list.append(blob)
            blob_len_list.append(len(blob))
            req_meta.append((unique_og, row, str(hog_name), out_path))
        req_off_list.append(len(out_path_list))

    n_unique = len(in_path_list)
    n_reqs = len(out_path_list)
    if n_unique == 0 or n_reqs == 0:
        return ([], []) if return_successes else []

    req_off = np.array(req_off_list, dtype=np.int32)
    kept_lens = np.array(blob_len_list, dtype=np.int32)
    out_status = np.zeros(n_reqs, dtype=np.int32)

    c_in = _cstr_array(in_path_list)
    c_out = _cstr_array(out_path_list)
    c_par = _cstr_array(parent_name_list)
    c_blob = _cstr_array(blob_list)

    lib.of_prune_trees_batch(
        n_unique,
        c_in,
        _as_i32_p(req_off),
        c_out,
        c_par,
        c_blob,
        _as_i32_p(kept_lens),
        max(1, int(nprocess)),
        _as_i32_p(out_status),
    )

    failures = np.flatnonzero(out_status < 0)
    if failures.size:
        r = failures[0]
        err = -int(out_status[r])
        raise OSError(err, "Failed to write tree: " + os.strerror(err), req_meta[r][3])
    fallbacks: list[tuple[str, dict]] = []
    for r in np.flatnonzero(out_status == 2).tolist():
        unique_og, row, _, _ = req_meta[r]
        fallbacks.append((unique_og, row))
    if not return_successes:
        return fallbacks
    successes = [
        (req_meta[r][0], req_meta[r][2], req_meta[r][3])
        for r in np.flatnonzero(out_status == 0).tolist()
    ]
    return fallbacks, successes


# ---------------------------------------------------------------------------
# 3. Native Reconciliation + Orthologs + HOGs + Resolved Trees Batch
# ---------------------------------------------------------------------------

_GNT_I64_CACHE: dict[int, dict[int, np.ndarray]] = {}


def _get_gene_name_table_c_arrays(sequence_dict, sp_dfs_to_id: list[int]):
    """Extract raw UTF-8 buffer pointers & int64 offset arrays from GeneNameTable.

    Returns `(bufs_keepalive, offs_keepalive, c_bufs, c_offs, counts)` or `None` if incompatible.
    """
    import weakref
    from orthofinder.utils import gene_ids

    if not isinstance(sequence_dict, gene_ids.GeneNameTable):
        return None
    if sequence_dict._extra or sequence_dict._present:
        return None

    # Cache int64 offset arrays keyed by id(table) with GC finalizer (GeneNameTable uses __slots__)
    tid = id(sequence_dict)
    i64_cache = _GNT_I64_CACHE.get(tid)
    if i64_cache is None:
        i64_cache = {}
        _GNT_I64_CACHE[tid] = i64_cache
        weakref.finalize(sequence_dict, _GNT_I64_CACHE.pop, tid, None)

    n_sp = len(sp_dfs_to_id)
    bufs_keep = []
    offs_keep = []
    c_bufs = (_C_VOID_P * n_sp)()
    c_offs = (_C_INT64_P * n_sp)()
    counts = np.zeros(n_sp, dtype=np.int32)

    for dfs, sid in enumerate(sp_dfs_to_id):
        buf = sequence_dict._buffers.get(sid)
        off = sequence_dict._offsets.get(sid)
        if buf is None or off is None:
            return None
        off64 = i64_cache.get(sid)
        if off64 is None:
            off64 = np.ascontiguousarray(off, dtype=np.int64)
            i64_cache[sid] = off64
        bufs_keep.append(buf)
        offs_keep.append(off64)
        c_bufs[dfs] = ctypes.cast(ctypes.c_char_p(buf), _C_VOID_P)
        c_offs[dfs] = _as_i64_p(off64)
        counts[dfs] = len(off64) - 1

    return bufs_keep, offs_keep, c_bufs, c_offs, counts


def run_reconcile_native(
    og_set,
    species_tree_rooted_labelled,
    GeneToSpecies,
    stride_dups,
    q_no_recon: bool,
    hog_writer,
    q_split_paralogous_clades: bool,
    n_parallel: int,
    save_space: bool,
    write_hog_tree: bool,
    last_ortholog_lines,
    output_writer,
    neighbours: dict,
    iogs4: list[int],
    recon_trees_renamed_dir: str,
    other_names,
    st_idx,
    exist_msa: bool = True,
):
    """Run entire Pass 1 or Pass 2 reconciliation in C99 (+ OpenMP).

    Returns `NOrthoSp` on success, or `None` if inputs are not eligible for C99 fast path
    (caller seamlessly runs the Python path).
    """
    if getattr(GeneToSpecies, "__name__", "") != "gene_to_species_dash":
        return None
    lib = load_native_lib()
    if lib is None:
        return None

    from orthofinder.orthology import stats as stats_mod
    from orthofinder.utils import file_handler, gene_ids

    species_to_use = list(og_set.species_to_use)
    n_sp = len(species_to_use)
    if n_sp == 0 or st_idx.n_species != n_sp:
        return None

    sequence_dict = og_set.sequence_dict()
    species_dict = og_set.species_dict()
    spec_seq_dict = og_set.spec_seq_dict()

    # Validate canonical integer species IDs in species tree
    sp_dfs_to_id_list: list[int] = []
    for lf in st_idx.leaf_order:
        nm = str(lf.name)
        if not nm.isdigit() or (len(nm) > 1 and nm[0] == "0"):
            return None
        sid = int(nm)
        if sid < 0 or sid > 100000:
            return None
        sp_dfs_to_id_list.append(sid)

    sp_id_max = max(sp_dfs_to_id_list)
    sp_id_to_dfs = np.full(sp_id_max + 1, -1, dtype=np.int32)
    for dfs, sid in enumerate(sp_dfs_to_id_list):
        sp_id_to_dfs[sid] = dfs

    # Map dfs_idx -> olog_idx (index in species_to_use) and hog_col (index in hog_writer.i_sps)
    sp_to_olog = {int(sp): i for i, sp in enumerate(species_to_use)}
    sp_dfs_to_olog_idx = np.zeros(n_sp, dtype=np.int32)
    sp_dfs_to_hog_col = np.zeros(n_sp, dtype=np.int32)
    for dfs, sid in enumerate(sp_dfs_to_id_list):
        if sid not in sp_to_olog or sid not in hog_writer.i_sp_to_index:
            return None
        sp_dfs_to_olog_idx[dfs] = sp_to_olog[sid]
        sp_dfs_to_hog_col[dfs] = hog_writer.i_sp_to_index[sid]

    # Raw GeneNameTable buffers
    gnt = _get_gene_name_table_c_arrays(sequence_dict, sp_dfs_to_id_list)
    if gnt is None:
        return None
    bufs_keep, offs_keep, c_seq_bufs, c_seq_offs, seq_counts = gnt

    # Tree prefixes (spec_seq_dict) and xenolog other_prefixes
    # Note: convert.py calls spec_seq_dict.update(species_dict) which puts species IDs ("0", "1", ...)
    # and TreeAnalyser puts ">N genes" into _extra; neither overrides any gene key "<sp>_<seq>"!
    tree_pref_map = None
    if isinstance(spec_seq_dict, gene_ids.SpeciesNames):
        if spec_seq_dict._extra:
            extra_gene_keys = [k for k in spec_seq_dict._extra if "_" in str(k)]
            if extra_gene_keys:
                return None
        tree_pref_map = spec_seq_dict._prefixes
    else:
        return None

    other_pref_map = None
    if other_names is not None:
        if isinstance(other_names, gene_ids.SpeciesNames):
            other_pref_map = other_names._prefixes
        else:
            return None

    tree_pref_bytes: list[bytes] = []
    other_pref_bytes: list[bytes] = []
    for dfs, sid in enumerate(sp_dfs_to_id_list):
        s_str = str(sid)
        tp = tree_pref_map[s_str].encode("utf-8") if (tree_pref_map and s_str in tree_pref_map) else b""
        op = other_pref_map[s_str].encode("utf-8") if (other_pref_map and s_str in other_pref_map) else b""
        tree_pref_bytes.append(tp)
        other_pref_bytes.append(op)
    tree_pref_lens = np.array([len(b) for b in tree_pref_bytes], dtype=np.int32)
    other_pref_lens = np.array([len(b) for b in other_pref_bytes], dtype=np.int32)

    # Index all species-tree nodes in preorder
    W = (n_sp + 63) // 64
    sp_nodes = list(species_tree_rooted_labelled.traverse("preorder"))
    n_sp_nodes = len(sp_nodes)
    sp_node_to_id = {id(n): idx for idx, n in enumerate(sp_nodes)}
    sp_root_node = sp_node_to_id[id(species_tree_rooted_labelled)]

    int_names = hog_writer._az_int_names
    int_to_idx = hog_writer._az_int_to_idx
    n_sp_int = len(int_names)
    W_int = (n_sp_int + 63) // 64
    n0_int_idx = int_to_idx.get("N0", 0)

    sp_node_size = np.zeros(n_sp_nodes, dtype=np.int32)
    sp_node_is_leaf = np.zeros(n_sp_nodes, dtype=np.int32)
    sp_node_int_idx = np.full(n_sp_nodes, -1, dtype=np.int32)
    sp_node_masks = np.zeros((n_sp_nodes, W), dtype=np.uint64)
    sp_tin = np.zeros(n_sp_nodes, dtype=np.int32)
    sp_tout = np.zeros(n_sp_nodes, dtype=np.int32)
    sp_above_mask = np.zeros((n_sp_nodes, W_int), dtype=np.uint64)
    sp_node_names_b: list[bytes] = []

    child_off_list = [0]
    child_nodes_list: list[int] = []

    for idx, n in enumerate(sp_nodes):
        nm = str(n.name)
        sp_node_names_b.append(nm.encode("utf-8"))
        sp_node_size[idx] = st_idx.node_size[id(n)]
        sp_node_is_leaf[idx] = 0 if n._children else 1
        sp_node_int_idx[idx] = int_to_idx.get(nm, -1)
        m = st_idx.node_mask[id(n)]
        for w in range(W):
            sp_node_masks[idx, w] = (m >> (64 * w)) & 0xFFFFFFFFFFFFFFFF
        sp_tin[idx] = hog_writer.tin[nm]
        sp_tout[idx] = hog_writer.tout[nm]
        am = hog_writer._az_above_mask[nm]
        for wi in range(W_int):
            sp_above_mask[idx, wi] = (am >> (64 * wi)) & 0xFFFFFFFFFFFFFFFF
        for c in n._children:
            child_nodes_list.append(sp_node_to_id[id(c)])
        child_off_list.append(len(child_nodes_list))

    sp_child_off = np.array(child_off_list, dtype=np.int32)
    sp_child_nodes = np.array(child_nodes_list, dtype=np.int32) if child_nodes_list else np.zeros(1, dtype=np.int32)

    # LCA table (n_sp x n_sp) storing species-tree node index
    lca_table = np.zeros((n_sp, n_sp), dtype=np.int32)
    for i in range(n_sp):
        row = st_idx.lca_table[i]
        for j in range(n_sp):
            lca_table[i, j] = sp_node_to_id[id(row[j])]

    # Species neighbours matrix (n_sp x n_sp) indexed by dfs_idx
    sp_neighbours = np.zeros((n_sp, n_sp), dtype=np.int32)
    for i in range(n_sp):
        ni = neighbours[str(sp_dfs_to_id_list[i])]
        for j in range(n_sp):
            if i != j:
                sp_neighbours[i, j] = ni[str(sp_dfs_to_id_list[j])]

    # HOG species-tree internal arrays
    sp_subtree_int_mask = np.zeros((n_sp_int, W_int), dtype=np.uint64)
    int_child_off_list = [0]
    int_children_list: list[int] = []
    sp_write_named = np.zeros(n_sp_int, dtype=np.uint8)
    below_col_off_list = [0]
    below_cols_list: list[int] = []
    sp_int_names_b: list[bytes] = []
    hog_start_idx = np.zeros(n_sp_int + 1, dtype=np.int64)

    for h_idx, h_name in enumerate(int_names):
        sp_int_names_b.append(h_name.encode("utf-8"))
        sm = hog_writer._az_subtree_int_mask[h_idx]
        for wi in range(W_int):
            sp_subtree_int_mask[h_idx, wi] = (sm >> (64 * wi)) & 0xFFFFFFFFFFFFFFFF
        for ci in hog_writer._az_int_children[h_idx]:
            int_children_list.append(ci)
        int_child_off_list.append(len(int_children_list))

        q_names = (not hog_writer.write_output) or (h_name in hog_writer.hog_paths)
        sp_write_named[h_idx] = 1 if q_names else 0

        # IMPORTANT: sort columns ascending for O(n_sp) merge in C!
        cols = sorted(hog_writer.i_sp_to_index[isp] for isp in hog_writer._az_sp_below_isps[h_idx])
        below_cols_list.extend(cols)
        below_col_off_list.append(len(below_cols_list))
        hog_start_idx[h_idx] = int(hog_writer.i_hog[h_name])

    write_n0_ids = 1 if ((not hog_writer.write_output) or ("N0.ids" in hog_writer.hog_paths)) else 0
    sp_writable_mask = np.zeros(W_int, dtype=np.uint64)
    wm = hog_writer._az_writable_mask
    for wi in range(W_int):
        sp_writable_mask[wi] = (wm >> (64 * wi)) & 0xFFFFFFFFFFFFFFFF

    sp_int_child_off = np.array(int_child_off_list, dtype=np.int32)
    sp_int_children = np.array(int_children_list, dtype=np.int32) if int_children_list else np.zeros(1, dtype=np.int32)
    sp_below_col_off = np.array(below_col_off_list, dtype=np.int32)
    sp_below_cols = np.array(below_cols_list, dtype=np.int32) if below_cols_list else np.zeros(1, dtype=np.int32)

    # Ortholog species labels indexed by olog_idx (0..n_sp-1)
    olog_lbl_b = [(species_dict[str(sp)] + "\t").encode("utf-8") for sp in species_to_use]
    olog_lbl_lens = np.array([len(b) for b in olog_lbl_b], dtype=np.int32)

    # Build tree paths for iogs4
    n_ogs = len(iogs4)
    if n_ogs == 0:
        output_writer.write_last()
        output_writer.close()
        return stats_mod.NOrthoSp(n_sp)

    iogs_arr = np.array(iogs4, dtype=np.int32)
    if write_hog_tree:
        tree_path_b = [os.fsencode(file_handler.handler.get_ogs_tree_fn(iog)) for iog in iogs4]
    else:
        rdir = file_handler.handler.get_resolved_tree_id_dir()
        tree_path_b = [os.fsencode(rdir + "OG%07d.txt" % iog) for iog in iogs4]

    recon_dir_norm = recon_trees_renamed_dir
    if not recon_dir_norm.endswith(("/", "\\")):
        recon_dir_norm = recon_dir_norm + os.sep
    os.makedirs(recon_dir_norm, exist_ok=True)
    recon_dir_b = os.fsencode(recon_dir_norm)

    sp_dfs_to_id = np.array(sp_dfs_to_id_list, dtype=np.int32)
    c_sp_node_names = _cstr_array(sp_node_names_b)
    c_sp_int_names = _cstr_array(sp_int_names_b)
    c_olog_lbl = _cstr_array(olog_lbl_b)
    c_tree_prefs = _cstr_array(tree_pref_bytes)
    c_other_prefs = _cstr_array(other_pref_bytes)

    out_n_ortho = np.zeros((5, n_sp, n_sp), dtype=np.uint64)
    # Process in bounded chunks of 512 OGs so C per-OG buffers stay small & GzipBuffers
    # streams incrementally to disk (cuts peak RSS by ~3-4x on 50+ species datasets!).
    chunk_size = 512
    py_analyser = None

    for c_start in range(0, n_ogs, chunk_size):
        c_end = min(n_ogs, c_start + chunk_size)
        c_n = c_end - c_start
        c_iogs = np.ascontiguousarray(iogs_arr[c_start:c_end], dtype=np.int32)
        c_tree_paths = _cstr_array(tree_path_b[c_start:c_end])

        saved_hog_start_idx = hog_start_idx.copy()
        saved_out_n_ortho = out_n_ortho.copy()

        out_status = np.zeros(c_n, dtype=np.int32)
        out_olog_bufs = (_C_VOID_P * n_sp)()
        out_olog_lens = (ctypes.c_size_t * n_sp)()
        out_xeno_bufs = (_C_VOID_P * n_sp)()
        out_xeno_lens = (ctypes.c_size_t * n_sp)()
        out_hog_bufs = (_C_VOID_P * (n_sp_int + 1))()
        out_hog_lens = (ctypes.c_size_t * (n_sp_int + 1))()
        out_dups_buf = _C_VOID_P(0)
        out_dups_len = ctypes.c_size_t(0)
        out_suspect_buf = _C_VOID_P(0)
        out_suspect_len = ctypes.c_size_t(0)

        try:
            lib.of_analyse_trees_batch_v2(
                c_n,
                int(sum([1e16, 1., -1e16]) == 1.),
                _as_i32_p(c_iogs),
                c_tree_paths,
                recon_dir_b,
                1 if write_hog_tree else 0,
                1 if q_no_recon else 0,
                1 if q_split_paralogous_clades else 0,
                max(1, int(n_parallel)),
                n_sp,
                W,
                n_sp_nodes,
                n_sp_int,
                W_int,
                sp_id_max,
                _as_i32_p(sp_id_to_dfs),
                _as_i32_p(sp_dfs_to_id),
                _as_i32_p(sp_dfs_to_olog_idx),
                _as_i32_p(sp_dfs_to_hog_col),
                sp_root_node,
                _as_i32_p(lca_table),
                _as_i32_p(sp_node_size),
                _as_i32_p(sp_node_is_leaf),
                _as_i32_p(sp_node_int_idx),
                _as_i32_p(sp_child_off),
                _as_i32_p(sp_child_nodes),
                _as_u64_p(sp_node_masks),
                _as_i32_p(sp_neighbours),
                c_sp_node_names,
                _as_i32_p(sp_tin),
                _as_i32_p(sp_tout),
                _as_u64_p(sp_above_mask),
                _as_u64_p(sp_subtree_int_mask),
                _as_i32_p(sp_int_child_off),
                _as_i32_p(sp_int_children),
                _as_u64_p(sp_writable_mask),
                n0_int_idx,
                write_n0_ids,
                _as_u8_p(sp_write_named),
                _as_i32_p(sp_below_col_off),
                _as_i32_p(sp_below_cols),
                c_sp_int_names,
                _as_i64_p(hog_start_idx),
                c_olog_lbl,
                _as_i32_p(olog_lbl_lens),
                c_seq_bufs,
                c_seq_offs,
                _as_i32_p(seq_counts),
                c_tree_prefs,
                _as_i32_p(tree_pref_lens),
                c_other_prefs,
                _as_i32_p(other_pref_lens),
                _as_i32_p(out_status),
                _as_u64_p(out_n_ortho),
                out_olog_bufs,
                out_olog_lens,
                out_xeno_bufs,
                out_xeno_lens,
                out_hog_bufs,
                out_hog_lens,
                ctypes.byref(out_dups_buf),
                ctypes.byref(out_dups_len),
                ctypes.byref(out_suspect_buf),
                ctypes.byref(out_suspect_len),
            )

            # If ANY tree in this chunk needed Python fallback (e.g. NHX tags, truncated/corrupt
            # Newick, or unknown species/gene ID), discard this chunk's C buffers, restore
            # pre-chunk counters, synchronize hog_writer.i_hog BEFORE writing, and replay the
            # chunk in exact OG order via upstream-compatible TreeAnalyser. All other chunks
            # continue running on the C99+OpenMP fast path with exact HOG ID & row-order parity!
            failures = np.flatnonzero(out_status < 0)
            if failures.size:
                from orthofinder.utils.parallel_task_manager import WorkerError
                r = failures[0]
                path = os.path.join(recon_dir_norm, f"OG{c_iogs[r]:07d}.txt")
                err = -int(out_status[r])
                raise WorkerError(f"Cannot write the resolved gene tree {path}: {os.strerror(err)}")
            if np.any(out_status == 2):
                out_n_ortho[:] = saved_out_n_ortho
                hog_start_idx[:] = saved_hog_start_idx
                for h_idx, h_name in enumerate(int_names):
                    hog_writer.i_hog[h_name] = int(hog_start_idx[h_idx])
                if py_analyser is None:
                    from orthofinder.orthology import tree_analyser as ta_mod
                    py_analyser = ta_mod.TreeAnalyser(
                        n_ogs,
                        output_writer.d_results_orthologs,
                        recon_dir_norm,
                        species_tree_rooted_labelled,
                        species_to_use,
                        GeneToSpecies,
                        sequence_dict,
                        species_dict,
                        spec_seq_dict,
                        neighbours,
                        q_no_recon,
                        None,
                        stride_dups,
                        None,
                        None,
                        hog_writer,
                        q_split_paralogous_clades,
                        exist_msa=exist_msa,
                        write_hog_tree=write_hog_tree,
                        other_names=other_names,
                    )
                chunk_no = stats_mod.NOrthoSp(n_sp) if not write_hog_tree else None
                for local_i in range(c_n):
                    res_py = py_analyser.analyse_tree(int(c_iogs[local_i]), n_ortho_acc=chunk_no)
                    if res_py is not None:
                        output_writer.write_result(res_py)
                if chunk_no is not None:
                    out_n_ortho[0] += chunk_no.n
                    out_n_ortho[1] += chunk_no.n_121
                    out_n_ortho[2] += chunk_no.n_12m
                    out_n_ortho[3] += chunk_no.n_m21
                    out_n_ortho[4] += chunk_no.n_m2m
                for h_idx, h_name in enumerate(int_names):
                    hog_start_idx[h_idx] = int(hog_writer.i_hog[h_name])
                continue

            # 1. Commit HOG buffers & updated hog_writer.i_hog counters (free C buffers incrementally!)
            if hog_writer.write_output:
                for h_idx, h_name in enumerate(int_names):
                    hog_writer.i_hog[h_name] = int(hog_start_idx[h_idx])
                    if out_hog_bufs[h_idx] and out_hog_lens[h_idx] > 0:
                        path = hog_writer.hog_paths.get(h_name)
                        if path is not None:
                            text = ctypes.string_at(out_hog_bufs[h_idx], out_hog_lens[h_idx]).decode("utf-8")
                            lib.of_free(out_hog_bufs[h_idx])
                            out_hog_bufs[h_idx] = 0
                            hog_writer.file_cache.write(path, text)
                        else:
                            lib.of_free(out_hog_bufs[h_idx])
                            out_hog_bufs[h_idx] = 0
                if out_hog_bufs[n_sp_int] and out_hog_lens[n_sp_int] > 0:
                    path = hog_writer.hog_paths.get("N0.ids")
                    if path is not None:
                        text = ctypes.string_at(out_hog_bufs[n_sp_int], out_hog_lens[n_sp_int]).decode("utf-8")
                        lib.of_free(out_hog_bufs[n_sp_int])
                        out_hog_bufs[n_sp_int] = 0
                        hog_writer.file_cache.write(path, text)
                    else:
                        lib.of_free(out_hog_bufs[n_sp_int])
                        out_hog_bufs[n_sp_int] = 0
            else:
                for h_idx, h_name in enumerate(int_names):
                    hog_writer.i_hog[h_name] = int(hog_start_idx[h_idx])

            # 2. Commit Orthologs, Xenologs, Duplications, Suspect Genes (Pass 2)
            if not write_hog_tree:
                for s in range(n_sp):
                    if out_olog_bufs[s] and out_olog_lens[s] > 0:
                        text = ctypes.string_at(out_olog_bufs[s], out_olog_lens[s]).decode("utf-8")
                        lib.of_free(out_olog_bufs[s])
                        out_olog_bufs[s] = 0
                        output_writer.cache.write(output_writer.ortholog_path(s), text, gz=save_space)
                    if out_xeno_bufs[s] and out_xeno_lens[s] > 0:
                        text = ctypes.string_at(out_xeno_bufs[s], out_xeno_lens[s]).decode("utf-8")
                        lib.of_free(out_xeno_bufs[s])
                        out_xeno_bufs[s] = 0
                        output_writer.cache.write(output_writer.xenolog_path(s), text)

                # Duplications (grouped by iog, formatted & sorted per OG via exact upstream logic)
                if out_dups_buf.value and out_dups_len.value > 0:
                    raw_dups = ctypes.string_at(out_dups_buf.value, out_dups_len.value).decode("utf-8")
                    lib.of_free(out_dups_buf)
                    out_dups_buf = _C_VOID_P(0)
                    cur_iog = None
                    cur_list = []
                    for line in raw_dups.splitlines():
                        if not line:
                            continue
                        parts = line.split("\t")
                        iog_v = int(parts[0])
                        st_name = parts[1]
                        gt_name = parts[2]
                        frac = float(parts[3])
                        g0 = parts[4].split(",") if parts[4] else []
                        g1 = parts[5].split(",") if len(parts) > 5 and parts[5] else []
                        if cur_iog is not None and iog_v != cur_iog:
                            output_writer.write_duplications(cur_iog, cur_list)
                            cur_list = []
                        cur_iog = iog_v
                        cur_list.append((st_name, gt_name, frac, g0, g1))
                    if cur_iog is not None and cur_list:
                        output_writer.write_duplications(cur_iog, cur_list)

                # Suspect genes
                if out_suspect_buf.value and out_suspect_len.value > 0:
                    raw_sus = ctypes.string_at(out_suspect_buf.value, out_suspect_len.value).decode("utf-8")
                    lib.of_free(out_suspect_buf)
                    out_suspect_buf = _C_VOID_P(0)
                    sus_set = set(ln for ln in raw_sus.splitlines() if ln)
                    if sus_set:
                        output_writer.write_suspect_genes(sus_set)
        finally:
            lib.of_free_ptr_array(out_olog_bufs, n_sp)
            lib.of_free_ptr_array(out_xeno_bufs, n_sp)
            lib.of_free_ptr_array(out_hog_bufs, n_sp_int + 1)
            if out_dups_buf.value:
                lib.of_free(out_dups_buf)
            if out_suspect_buf.value:
                lib.of_free(out_suspect_buf)

    n_ortho = stats_mod.NOrthoSp(n_sp)
    if not write_hog_tree:
        n_ortho.n[:] = out_n_ortho[0]
        n_ortho.n_121[:] = out_n_ortho[1]
        n_ortho.n_12m[:] = out_n_ortho[2]
        n_ortho.n_m21[:] = out_n_ortho[3]
        n_ortho.n_m2m[:] = out_n_ortho[4]

    output_writer.write_last()
    output_writer.close()
    return n_ortho


# ---------------------------------------------------------------------------
# 4. Native Orthogroup FASTA Writer Batch (`msa_trees.write_orthogroup_fasta_files`)
# ---------------------------------------------------------------------------

def run_write_og_fastas_native(
    files: list[str],
    todo: list[int],
    ogs,
    filename_of,
    names,
    n_processes: int,
) -> bool:
    """Write all missing orthogroup FASTA files in C99 (+ OpenMP). Returns True if handled."""
    lib = load_native_lib()
    if lib is None or not files or not todo:
        return False

    from orthofinder.utils import gene_ids

    # Guard memory: only use in-memory C99 writer if total species FASTA bytes <= 512 MB
    total_bytes = sum(os.path.getsize(fn) for fn in files)
    if total_bytes > 512 * 1024 * 1024:
        return False

    # Parse file species IDs from Species<N>.fa
    file_sp_ids_list: list[int] = []
    for fn in files:
        base = os.path.basename(fn)
        if not (base.startswith("Species") and base.endswith(".fa")):
            return False
        s_num = base[len("Species"):-len(".fa")]
        if not s_num.isdigit():
            return False
        file_sp_ids_list.append(int(s_num))

    n_files = len(files)
    sp_id_max = max(file_sp_ids_list)
    if sp_id_max > 100000:
        return False
    sp_id_to_slot = np.full(sp_id_max + 1, -1, dtype=np.int32)
    for sl, sid in enumerate(file_sp_ids_list):
        sp_id_to_slot[sid] = sl

    # Unwrap names (None, GeneNameTable, or SpeciesNames)
    has_names = 0
    bufs_keep = []
    offs_keep = []
    c_seq_bufs = (_C_VOID_P * n_files)()
    c_seq_offs = (_C_INT64_P * n_files)()
    seq_counts = np.zeros(n_files, dtype=np.int32)
    pref_bytes = [b""] * n_files

    if names is not None:
        pref_map = None
        table = names
        if isinstance(names, gene_ids.SpeciesNames):
            if names._extra and any("_" in str(k) for k in names._extra):
                return False
            pref_map = names._prefixes
            table = names._table
        if not isinstance(table, gene_ids.GeneNameTable):
            return False
        if table._extra or table._present:
            return False
        gnt = _get_gene_name_table_c_arrays(table, file_sp_ids_list)
        if gnt is None:
            return False
        bufs_keep, offs_keep, c_seq_bufs, c_seq_offs, seq_counts = gnt
        if pref_map:
            for sl, sid in enumerate(file_sp_ids_list):
                p = pref_map.get(str(sid))
                if p:
                    pref_bytes[sl] = p.encode("utf-8")
        has_names = 1

    pref_lens = np.array([len(b) for b in pref_bytes], dtype=np.int32)
    c_prefs = _cstr_array(pref_bytes)

    # Flatten OG gene lists (sorted by (sp, seq) per OG)
    og_out_bytes: list[bytes] = []
    og_gene_off_list: list[int] = [0]
    gene_sps: list[int] = []
    gene_seqs: list[int] = []

    for i in todo:
        og = ogs[i]
        og_out_bytes.append(os.fsencode(filename_of(i)))
        if og:
            if not isinstance(og[0], str):
                pairs = sorted((g.i_sp, g.i_seq) for g in og)
            else:
                pairs = sorted((int(g.partition("_")[0]), int(g.partition("_")[2])) for g in og)
            for sp, sq in pairs:
                gene_sps.append(sp)
                gene_seqs.append(sq)
        og_gene_off_list.append(len(gene_sps))

    n_ogs = len(todo)
    og_gene_off = np.array(og_gene_off_list, dtype=np.int32)
    og_gene_sp = np.array(gene_sps, dtype=np.int32) if gene_sps else np.zeros(1, dtype=np.int32)
    og_gene_seq = np.array(gene_seqs, dtype=np.int32) if gene_seqs else np.zeros(1, dtype=np.int32)
    file_sp_ids = np.array(file_sp_ids_list, dtype=np.int32)
    c_fa_paths = _cstr_array([os.fsencode(fn) for fn in files])
    c_out_paths = _cstr_array(og_out_bytes)

    rc = lib.of_write_og_fastas_batch(
        n_files,
        c_fa_paths,
        _as_i32_p(file_sp_ids),
        sp_id_max,
        _as_i32_p(sp_id_to_slot),
        has_names,
        c_seq_bufs,
        c_seq_offs,
        _as_i32_p(seq_counts),
        c_prefs,
        _as_i32_p(pref_lens),
        n_ogs,
        c_out_paths,
        _as_i32_p(og_gene_off),
        _as_i32_p(og_gene_sp),
        _as_i32_p(og_gene_seq),
        max(1, int(n_processes or 1)),
    )
    if rc < 0:
        raise OSError(-rc, "Orthogroup FASTA I/O failed: " + os.strerror(-rc))
    return rc == 0
