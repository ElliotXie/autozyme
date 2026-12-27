"""Single-threaded ETE 4 tree metrics for named leaves.

Lifted from autozyme task ``test_ete`` against etetoolkit/ete at f8e67930.
Both builds report 4.4.0. Initialization probes topology ID and RF separately.
PyPI reads raw names and raises on support-filtered rooted and unrooted
comparisons, so those calls delegate. The attested commit uses get_prop and
supports filtering. None thresholds in compare always delegate.

Tree, PhyloTree and homogeneous Tree subclasses can use the kernels if they
inherit all four methods, traversal, property access and object semantics
listed in _TREE_API. Custom properties (including species), selectors and
advanced polytomy or duplication modes use ETE. Rooted RF and compare below
30 combined nodes and matrices below 16 nodes also use ETE.

Historical f8e67930 Windows audit at 454–2,692 tips: default rooted RF
1.96–3.37×, compare 2.06–3.14×, default distance_matrix 1.06–1.50×,
topological 1.18–1.82×. Unrooted RF, unrooted compare and get_topology_id
dominate the 8.416–15.672× Linux composite. On the 454-tip Windows v5 check
these three calls measured 21.11×, 20.51× and 6.03× respectively for Tree
and 18.69×, 16.48× and 6.43× for PhyloTree (no support filtering).

First activation needs a C compiler (gcc, cc or clang) and Python headers.
Build failure or AUTOZYME_DISABLE_NATIVE=1 emits RuntimeWarning and leaves
upstream bindings intact. autozyme.deactivate("ete4") restores them.
"""
from array import array
import hashlib
from hashlib import md5
import importlib.util
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import sysconfig
import tempfile
import warnings

import numpy as np
from ete4 import Tree
from ete4.core import operations as ete_ops
from ete4.core.tree import TreeError

from autozyme._core import register_patch

_ORIG_ROBINSON_FOULDS = Tree.robinson_foulds
_ORIG_COMPARE = Tree.compare
_ORIG_GET_TOPOLOGY_ID = Tree.get_topology_id
_ORIG_OPS_DISTANCE_MATRIX = ete_ops.distance_matrix

c_mod = None


def _probe_upstream():
    # Mixed int/str names sort only when get_prop converts the int to str.
    tree = Tree("(a:1,b:1);")
    tree.children[0].props["name"] = 7
    try:
        _ORIG_GET_TOPOLOGY_ID(tree)
        raw_names = False
    except TypeError:
        raw_names = True
    tree.children[0].props["name"] = "a"
    try:
        _ORIG_ROBINSON_FOULDS(tree, tree, min_support_t1=0.5)
    except (TypeError, KeyError):
        return raw_names, False
    return raw_names, True


_RAW_NAMES, _SUPPORT_OK = _probe_upstream()

_TREE_API = frozenset("""
    __getattribute__ __getattr__ __iter__ __len__ __eq__ __hash__ __bool__
    children up props name dist support is_leaf is_root get_prop leaves
    descendants traverse iter_prepostorder get_cached_content edges
    robinson_foulds compare get_topology_id distance_matrix
""".split())


def _compatible(cls):
    # Inspect each class before Tree, including mixins. Recheck on each call
    # so later monkey patches also force delegation.
    if cls is Tree:
        return True
    for base in cls.__mro__:
        if base is Tree:
            return True
        if not _TREE_API.isdisjoint(vars(base)):
            return False
    return False


def _nodes(root):
    """Collect postorder once. Reject mixed trees before reading leaf values."""
    cls = type(root)
    nodes = list(ete_ops.traverse(root, order=1))
    if set(map(type, nodes)) != {cls}:
        return None
    return nodes


def _load_ete_fast_c():
    src_dir = Path(__file__).parent
    c_file = src_dir / "ete_fast.c"
    h_file = src_dir / "ete_fast_kernels.h"
    digest = hashlib.sha256(c_file.read_bytes() + h_file.read_bytes() +
                            sys.version.encode() + b"static-libgcc-v1").hexdigest()
    cache_dir = Path.home() / ".autozyme-ete4"
    cache_dir.mkdir(mode=0o700, exist_ok=True)
    if cache_dir.is_symlink():
        raise PermissionError("symlinked ETE cache")
    if os.name == "posix":
        info = cache_dir.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("ETE cache must be private and owned by the current user")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = cache_dir / f"_ete_fast_c_{digest}{ext_suffix}"
    if not so_path.exists():
        import shlex
        import shutil
        cc_cmd = None
        cfg_cc = sysconfig.get_config_var("CC")
        if cfg_cc:
            parts = shlex.split(cfg_cc)
            if parts and (shutil.which(parts[0]) or os.path.isfile(parts[0])):
                cc_cmd = parts
        if not cc_cmd:
            for cand in ("x86_64-conda-linux-gnu-gcc", "x86_64-conda-linux-gnu-cc", "gcc", "cc", "clang"):
                found = shutil.which(cand)
                if found:
                    cc_cmd = [found]
                    break
        if not cc_cmd:
            raise RuntimeError("No C compiler found for _ete_fast_c")
        inc = sysconfig.get_path("include")
        plat_inc = sysconfig.get_path("platinclude")
        cmd = [
            *cc_cmd, "-O3", "-shared", "-fPIC",
            f"-I{src_dir}",
            f"-I{inc}",
        ]
        if plat_inc and plat_inc != inc:
            cmd.append(f"-I{plat_inc}")
        if sys.platform == "darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
        cmd.append(str(c_file))
        if sys.platform == "win32":
            cmd.extend(["-static-libgcc", f"-L{Path(sys.base_prefix) / 'libs'}",
                        f"-lpython{sys.version_info.major}{sys.version_info.minor}"])
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            output = Path(tmp) / so_path.name
            subprocess.run(cmd + ["-o", str(output)], check=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            os.replace(output, so_path)

    spec = importlib.util.spec_from_file_location("_ete_fast_c", so_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prepare():
    global c_mod
    if os.environ.get("AUTOZYME_DISABLE_NATIVE") == "1":
        warnings.warn("AUTOZYME_DISABLE_NATIVE=1, keeping upstream ETE",
                      RuntimeWarning, stacklevel=2)
        return False
    try:
        if c_mod is None:
            c_mod = _load_ete_fast_c()
    except Exception as exc:
        warnings.warn(f"ETE native kernel unavailable ({exc}), keeping upstream ETE",
                      RuntimeWarning, stacklevel=2)
        return False
    return True


def _set_cdef_method(cls, name: str, fn) -> None:
    import ctypes
    import gc

    try:
        setattr(cls, name, fn)
    except TypeError:
        if cls is not Tree or sys.implementation.name != "cpython":
            raise
        tp_dict = next(r for r in gc.get_referents(cls.__dict__) if isinstance(r, dict))
        tp_dict[name] = fn
        ctypes.pythonapi.PyType_Modified(ctypes.py_object(cls))


def _serialize_tree_for_rf(post_nodes, val_to_rank, need_support):
    idx_map = {node: i for i, node in enumerate(post_nodes)}
    # Only the support map needs preorder to resolve duplicate splits.
    pre_to_post = (array("i", (idx_map[n] for n in ete_ops.traverse(post_nodes[-1])))
                   if need_support else b"")
    V = len(post_nodes)
    child_off = array("i", [0])
    child_idx_list = []
    leaf_rank = array("i", [-1] * V)
    sup_none = array("B", [1] * V)
    sup_val = array("d", [0.0] * V)

    for u, node in enumerate(post_nodes):
        ch = node.children
        if not ch:
            leaf_rank[u] = val_to_rank.get(node.name, -1)
        else:
            for c in ch:
                child_idx_list.append(idx_map[c])
        child_off.append(len(child_idx_list))
        if need_support:
            props = node.props
            if "support" in props and props["support"] is not None:
                sup_none[u] = 0
                sup_val[u] = float(props["support"])

    child_idx = array("i", child_idx_list if child_idx_list else [0])
    return V, child_off, child_idx, leaf_rank, pre_to_post, sup_none, sup_val


def fast_robinson_foulds(
    self,
    t2,
    prop_t1="name",
    prop_t2="name",
    unrooted_trees=False,
    expand_polytomies=False,
    polytomy_size_limit=5,
    skip_large_polytomies=False,
    correct_by_polytomy_size=False,
    min_support_t1=0.0,
    min_support_t2=0.0,
):
    if (not _compatible(type(self)) or not _compatible(type(t2))
            or (not _SUPPORT_OK and (min_support_t1 or min_support_t2))
            or prop_t1 != "name"
            or prop_t2 != "name" or expand_polytomies or correct_by_polytomy_size
            or skip_large_polytomies or polytomy_size_limit != 5
            or not (left := _nodes(self)) or not (right := _nodes(t2))
            or (not unrooted_trees and len(left) + len(right) < 30)):
        return _ORIG_ROBINSON_FOULDS(
            self, t2, prop_t1=prop_t1, prop_t2=prop_t2,
            unrooted_trees=unrooted_trees, expand_polytomies=expand_polytomies,
            polytomy_size_limit=polytomy_size_limit,
            skip_large_polytomies=skip_large_polytomies,
            correct_by_polytomy_size=correct_by_polytomy_size,
            min_support_t1=min_support_t1, min_support_t2=min_support_t2,
        )
    origin_t = self
    target_t = t2

    if not unrooted_trees and (len(origin_t.children) > 2 or len(target_t.children) > 2):
        raise TreeError("Unrooted tree found! You may want to set unrooted_trees=True.")

    vals1 = [n.name for n in left if not n.children]
    vals2 = [n.name for n in right if not n.children]
    common = set(vals1) & set(vals2)

    size1 = sum(1 for v in vals1 if v in common)
    # Check leaves lacking prop_t1 too in case get_prop(prop_t1) returned None and None in common
    if None in common:
        size1 = sum(1 for n in origin_t if n.get_prop(prop_t1) in common)
        size2 = sum(1 for n in target_t if n.get_prop(prop_t2) in common)
    else:
        size2 = sum(1 for v in vals2 if v in common)

    if size1 > len(common):
        raise TreeError("Duplicated items found in reference tree.")
    if size2 > len(common):
        raise TreeError("Duplicated items found in target tree.")

    try:
        sorted_common = sorted(common)
    except TypeError:
        return _ORIG_ROBINSON_FOULDS(
            self, t2, prop_t1=prop_t1, prop_t2=prop_t2,
            unrooted_trees=unrooted_trees, expand_polytomies=expand_polytomies,
            polytomy_size_limit=polytomy_size_limit,
            skip_large_polytomies=skip_large_polytomies,
            correct_by_polytomy_size=correct_by_polytomy_size,
            min_support_t1=min_support_t1, min_support_t2=min_support_t2,
        )

    val_to_rank = {v: idx for idx, v in enumerate(sorted_common)}
    has_sup1 = bool(min_support_t1)
    has_sup2 = bool(min_support_t2)
    f_sup1 = float(min_support_t1) if has_sup1 else 0.0
    f_sup2 = float(min_support_t2) if has_sup2 else 0.0

    s1 = _serialize_tree_for_rf(left, val_to_rank, has_sup1)
    s2 = _serialize_tree_for_rf(right, val_to_rank, has_sup2)
    rf_raw, max_parts, edges1, edges2, discard_t1, discard_t2 = c_mod.fast_rf_or_compare_pair(
        sorted_common,
        s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6], has_sup1, f_sup1,
        s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6], has_sup2, f_sup2,
        bool(unrooted_trees), False,
    )
    return [rf_raw, max_parts, common, edges1, edges2, discard_t1, discard_t2]


def fast_compare(
    self,
    ref_tree,
    use_collateral=False,
    min_support_source=0.0,
    min_support_ref=0.0,
    has_duplications=False,
    expand_polytomies=False,
    unrooted=False,
    max_treeko_splits_to_be_artifact=1000,
    ref_tree_attr="name",
    source_tree_attr="name",
):
    if (not _compatible(type(self)) or not _compatible(type(ref_tree))
            or min_support_ref is None or min_support_source is None
            or (not _SUPPORT_OK and (min_support_ref or min_support_source))
            or has_duplications
            or expand_polytomies or use_collateral or ref_tree_attr != "name"
            or source_tree_attr != "name" or max_treeko_splits_to_be_artifact != 1000
            or not (left := _nodes(ref_tree)) or not (right := _nodes(self))
            or (not unrooted and len(left) + len(right) < 30)):
        return _ORIG_COMPARE(
            self,
            ref_tree,
            use_collateral=use_collateral,
            min_support_source=min_support_source,
            min_support_ref=min_support_ref,
            has_duplications=has_duplications,
            expand_polytomies=expand_polytomies,
            unrooted=unrooted,
            max_treeko_splits_to_be_artifact=max_treeko_splits_to_be_artifact,
            ref_tree_attr=ref_tree_attr,
            source_tree_attr=source_tree_attr,
        )

    source_tree = self
    if not unrooted and (len(ref_tree.children) > 2 or len(source_tree.children) > 2):
        raise TreeError("Unrooted tree found! You may want to set unrooted_trees=True.")

    vals_ref = [n.name for n in left if not n.children]
    vals_src = [n.name for n in right if not n.children]
    common = set(vals_ref) & set(vals_src)
    if None in common:
        size_ref = sum(1 for n in ref_tree if n.get_prop(ref_tree_attr) in common)
        size_src = sum(1 for n in source_tree if n.get_prop(source_tree_attr) in common)
    else:
        size_ref = sum(1 for v in vals_ref if v in common)
        size_src = sum(1 for v in vals_src if v in common)

    if size_ref > len(common):
        raise TreeError("Duplicated items found in reference tree.")
    if size_src > len(common):
        raise TreeError("Duplicated items found in target tree.")

    try:
        sorted_common = sorted(common)
    except TypeError:
        return _ORIG_COMPARE(
            self, ref_tree, use_collateral=use_collateral,
            min_support_source=min_support_source, min_support_ref=min_support_ref,
            has_duplications=has_duplications, expand_polytomies=expand_polytomies,
            unrooted=unrooted, max_treeko_splits_to_be_artifact=max_treeko_splits_to_be_artifact,
            ref_tree_attr=ref_tree_attr, source_tree_attr=source_tree_attr,
        )

    val_to_rank = {v: idx for idx, v in enumerate(sorted_common)}
    has_sup_ref = bool(min_support_ref)
    has_sup_src = bool(min_support_source)
    f_sup_ref = float(min_support_ref) if has_sup_ref else 0.0
    f_sup_src = float(min_support_source) if has_sup_src else 0.0

    s_ref = _serialize_tree_for_rf(left, val_to_rank, has_sup_ref)
    s_src = _serialize_tree_for_rf(right, val_to_rank, has_sup_src)

    total_rf, max_rf, valid_ref_edges, valid_src_edges, common_edges = c_mod.fast_rf_or_compare_pair(
        sorted_common,
        s_ref[0], s_ref[1], s_ref[2], s_ref[3], s_ref[4], s_ref[5], s_ref[6], has_sup_ref, f_sup_ref,
        s_src[0], s_src[1], s_src[2], s_src[3], s_src[4], s_src[5], s_src[6], has_sup_src, f_sup_src,
        bool(unrooted), True,
    )
    ncommon = len(common)

    result = {}
    result["rf"] = float(total_rf) if max_rf else "NA"
    result["max_rf"] = float(max_rf)
    if unrooted:
        result["ref_edges_in_source"] = len(common_edges) / float(len(valid_ref_edges)) if valid_ref_edges else "NA"
        result["source_edges_in_ref"] = len(common_edges) / float(len(valid_src_edges)) if valid_src_edges else "NA"
    else:
        result["ref_edges_in_source"] = (len(common_edges) - 1) / float(len(valid_ref_edges) - 1) if len(valid_ref_edges) > 1 else "NA"
        result["source_edges_in_ref"] = (len(common_edges) - 1) / float(len(valid_src_edges) - 1) if len(valid_src_edges) > 1 else "NA"
    result["effective_tree_size"] = ncommon
    result["norm_rf"] = total_rf / float(max_rf) if max_rf else "NA"
    result["treeko_dist"] = "NA"
    result["source_subtrees"] = 1
    result["common_edges"] = common_edges
    result["source_edges"] = valid_src_edges
    result["ref_edges"] = valid_ref_edges
    return result


def fast_get_topology_id(self, prop="name"):
    if not _compatible(type(self)) or prop != "name" or not (post_nodes := _nodes(self)):
        return _ORIG_GET_TOPOLOGY_ID(self, prop=prop)
    idx_map = {node: i for i, node in enumerate(post_nodes)}
    leaf_vals = []
    for node in post_nodes:
        if not node.children:
            leaf_vals.append(node.props.get(prop, node.name) if _RAW_NAMES else node.get_prop(prop))

    N = len(leaf_vals)
    if N <= 1:
        return _ORIG_GET_TOPOLOGY_ID(self, prop=prop)

    try:
        sorted_vals = sorted(leaf_vals)
        val_to_rank = {v: i for i, v in enumerate(sorted_vals)}
    except TypeError:
        return _ORIG_GET_TOPOLOGY_ID(self, prop=prop)

    if len(val_to_rank) != N:
        # Duplicate leaf property values exist -> exact fallback
        return _ORIG_GET_TOPOLOGY_ID(self, prop=prop)

    repr_bytes = [repr(v).encode("utf-8") for v in sorted_vals]
    V = len(post_nodes)

    child_off = array("i", [0])
    child_idx_list = []
    leaf_rank = array("i", [-1] * V)
    values = iter(leaf_vals)
    for u, node in enumerate(post_nodes):
        ch = node.children
        if not ch:
            leaf_rank[u] = val_to_rank[next(values)]
        else:
            for c in ch:
                child_idx_list.append(idx_map[c])
        child_off.append(len(child_idx_list))
    child_idx = array("i", child_idx_list if child_idx_list else [0])
    h = md5()
    c_mod.fast_topology_id_stream(repr_bytes, h.update, V, child_off, child_idx, leaf_rank)
    return h.hexdigest()


def fast_distance_matrix(tree, selector=None, topological=False, squared=False):
    if (selector is not None or not _compatible(type(tree))
            or not (post_nodes := _nodes(tree)) or len(post_nodes) < 16):
        return _ORIG_OPS_DISTANCE_MATRIX(tree, selector=selector, topological=topological, squared=squared)
    V = len(post_nodes)
    idx_map = {}
    child_off = array("i", [0])
    child_idx = array("i")
    leaf_slot = array("i", [-1]) * V
    # Topological distances count edges directly in the kernel.
    topological = bool(topological)
    edge_d = b"" if topological else array("d", [0.0]) * V
    m_cnt = 0

    for u, node in enumerate(post_nodes):
        idx_map[node] = u
        if not topological and node is not tree:
            d_val = node.dist
            assert d_val is not None, "node without distance: %r" % node
            edge_d[u] = d_val
        ch = node.children
        if not ch:
            leaf_slot[u] = m_cnt
            m_cnt += 1
        else:
            for c in ch:
                child_idx.append(idx_map[c])
        child_off.append(len(child_idx))

    return c_mod.fast_distance_matrix(
        V, m_cnt, child_off, child_idx, leaf_slot, edge_d,
        topological, bool(squared)
    )


def _tree_dm(self, selector=None, topological=False, squared=False):
    return fast_distance_matrix(self, selector, topological, squared)


def _hash_edge_set(edge_set: set) -> str:
    h = hashlib.sha256()
    for item in sorted(edge_set):
        h.update(repr(item).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def pack_workload_result(res: dict) -> dict:
    rf_r = res["rf_rooted"]
    rf_u = res["rf_unrooted"]
    cmp_r = res["cmp_rooted"]
    cmp_u = res["cmp_unrooted_sup"]
    dm_sq = res["dm_patristic_sq"]
    dm_ut = res["dm_topo_ut"]

    n = len(dm_sq)
    diag_types_int = all(type(dm_sq[i][i]) is int and dm_sq[i][i] == 0 for i in range(n))
    offdiag_types_float = all(
        type(dm_sq[i][j]) is float
        for i in range(n)
        for j in range(n)
        if i != j
    )
    topo_types_int = all(type(v) is int for row in dm_ut for v in row)

    # Full-matrix exact 0-ULP SHA-256 digests (every entry + row shapes) + sampled rows/sums for numeric diagnostics
    dm_sq_row_lens = [len(r) for r in dm_sq]
    dm_sq_sha256 = hashlib.sha256(np.asarray(dm_sq, dtype="<f8").tobytes()).hexdigest()
    dm_ut_row_lens = [len(r) for r in dm_ut]
    dm_ut_sha256 = hashlib.sha256(array("q", (int(v) for r in dm_ut for v in r)).tobytes()).hexdigest()

    row_sums_sq = [float(sum(r)) for r in dm_sq]
    row_sums_ut = [int(sum(r)) for r in dm_ut]
    stride = max(1, n // 32)
    sampled_sq = [dm_sq[i] for i in range(0, n, stride)]
    sampled_ut = [dm_ut[i] for i in range(0, n, stride)]

    return {
        "rf_rooted_scalars": [int(rf_r[0]), int(rf_r[1]), len(rf_r[2]), len(rf_r[3]), len(rf_r[4]), len(rf_r[5]), len(rf_r[6])],
        "rf_rooted_common_sha256": _hash_edge_set(rf_r[2]),
        "rf_rooted_hashes": [_hash_edge_set(rf_r[3]), _hash_edge_set(rf_r[4]), _hash_edge_set(rf_r[5]), _hash_edge_set(rf_r[6])],
        "rf_unrooted_scalars": [int(rf_u[0]), int(rf_u[1]), len(rf_u[2]), len(rf_u[3]), len(rf_u[4]), len(rf_u[5]), len(rf_u[6])],
        "rf_unrooted_common_sha256": _hash_edge_set(rf_u[2]),
        "rf_unrooted_hashes": [_hash_edge_set(rf_u[3]), _hash_edge_set(rf_u[4]), _hash_edge_set(rf_u[5]), _hash_edge_set(rf_u[6])],
        "cmp_rooted_meta": {k: cmp_r[k] for k in ("rf", "max_rf", "ref_edges_in_source", "source_edges_in_ref", "effective_tree_size", "norm_rf", "treeko_dist", "source_subtrees")},
        "cmp_rooted_hashes": [_hash_edge_set(cmp_r["common_edges"]), _hash_edge_set(cmp_r["source_edges"]), _hash_edge_set(cmp_r["ref_edges"])],
        "cmp_unrooted_meta": {k: cmp_u[k] for k in ("rf", "max_rf", "ref_edges_in_source", "source_edges_in_ref", "effective_tree_size", "norm_rf", "treeko_dist", "source_subtrees")},
        "cmp_unrooted_hashes": [_hash_edge_set(cmp_u["common_edges"]), _hash_edge_set(cmp_u["source_edges"]), _hash_edge_set(cmp_u["ref_edges"])],
        "topo_id_1": res["topo_id_1"],
        "topo_id_2": res["topo_id_2"],
        "dm_sq_row_lens": dm_sq_row_lens,
        "dm_sq_sha256": dm_sq_sha256,
        "dm_ut_row_lens": dm_ut_row_lens,
        "dm_ut_sha256": dm_ut_sha256,
        "row_sums_sq": row_sums_sq,
        "row_sums_ut": row_sums_ut,
        "sampled_sq": sampled_sq,
        "sampled_ut": sampled_ut,
        "diag_types_int": diag_types_int,
        "offdiag_types_float": offdiag_types_float,
        "topo_types_int": topo_types_int,
        "n_leaves": n,
    }


def _smoke_load(task_dir, tier):
    doc = json.loads((Path(task_dir) / "data" / f"{tier}.json").read_text(encoding="utf-8"))
    return Tree(doc["nwk1"]), Tree(doc["nwk2"])


def _smoke_call(inputs):
    t1, t2 = inputs
    rf_r = t1.robinson_foulds(t2, unrooted_trees=False)
    rf_u = t1.robinson_foulds(t2, unrooted_trees=True, min_support_t1=0.5, min_support_t2=0.5)
    cmp_r = t1.compare(t2, unrooted=False, min_support_source=0.4, min_support_ref=0.4)
    cmp_u = t1.compare(t2, unrooted=True, min_support_source=0.6, min_support_ref=0.6)
    tid1 = t1.get_topology_id()
    tid2 = t2.get_topology_id()
    dm_sq = t1.distance_matrix(topological=False, squared=True)
    dm_ut = t1.distance_matrix(topological=True, squared=False)
    return {
        "rf_rooted": rf_r,
        "rf_unrooted": rf_u,
        "cmp_rooted": cmp_r,
        "cmp_unrooted_sup": cmp_u,
        "topo_id_1": tid1,
        "topo_id_2": tid2,
        "dm_patristic_sq": dm_sq,
        "dm_topo_ut": dm_ut,
    }


def _smoke_save(result, dir, **kwargs):
    with (Path(dir) / "ete_eval.pkl").open("wb") as f:
        pickle.dump(pack_workload_result(result), f, protocol=pickle.HIGHEST_PROTOCOL)


register_patch(
    name="ete4",
    targets=[
        ("ete4.core.tree.Tree", "robinson_foulds", fast_robinson_foulds),
        ("ete4.core.tree.Tree", "compare", fast_compare),
        ("ete4.core.tree.Tree", "get_topology_id", fast_get_topology_id),
        ("ete4.core.tree.Tree", "distance_matrix", _tree_dm),
        ("ete4.core.operations", "distance_matrix", fast_distance_matrix),
    ],
    prepare=_prepare,
    bind=_set_cdef_method,
    smoke={"load": _smoke_load, "call": _smoke_call, "save": _smoke_save},
    tested_against="ete4 4.4.0+f8e67930",
    tested_upstream_versions={"ete4": ["4.4.0"]},
)
