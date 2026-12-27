"""fast_ofv3.py — Bit-exact algorithmic & bitmask acceleration for OrthoFinder v3.2 `-fgt`.

All optimizations preserve 100% exact outputs (`ortholog_pairs`, `duplications`,
`hog_n0`, `hog_all`, `species_tree_rooted`) across both single-thread (`-a 1`)
and multi-process (`-a N`) runs.
"""
from __future__ import annotations

from collections import defaultdict, deque
import itertools
import operator
import os
import re
from typing import Any


# Track active thread budget for parallel gzip compression
_ACTIVE_GZIP_THREADS = 1


class _PreSortedStr(str):
    """str subclass marking text whose lines are already sorted per OG."""
    __slots__ = ()


def _patch_gene_ids(bind) -> None:
    """Fast O(1) lookup accelerator for GeneNameTable and SpeciesNames."""
    from orthofinder.utils import gene_ids

    GeneNameTable = gene_ids.GeneNameTable
    SpeciesNames = gene_ids.SpeciesNames
    _orig_gnt_getitem = GeneNameTable.__getitem__
    _orig_gnt_setitem = GeneNameTable.__setitem__
    _orig_gnt_update = GeneNameTable.update
    _orig_sn_getitem = SpeciesNames.__getitem__
    _orig_sn_setitem = SpeciesNames.__setitem__
    _orig_sn_update = SpeciesNames.update

    # GeneNameTable & SpeciesNames use __slots__ and __hash__=None; key caches by id() + weakref.finalize
    import weakref
    _gnt_flat_cache: dict[int, Any] = {}
    _sn_flat_cache: dict[int, Any] = {}

    def _get_gnt_flat(table):
        tid = id(table)
        flat = _gnt_flat_cache.get(tid)
        if flat is None:
            flat = _build_gnt_flat(table)
            val = flat if flat is not None else False
            _gnt_flat_cache[tid] = val
            weakref.finalize(table, _gnt_flat_cache.pop, tid, None)
            return val
        return flat

    def _build_gnt_flat(table) -> dict[str, str] | None:
        if table._n > 600000 or table._present:
            return None
        flat: dict[str, str] = {}
        buffers = table._buffers
        for sp, offsets in table._offsets.items():
            buf = buffers[sp]
            offs = offsets.tolist()
            n_seq = len(offs) - 1
            prefix = f"{sp}_"
            if len(buf) == 0:
                continue
            try:
                text = buf.decode("ascii")
                for seq in range(n_seq):
                    flat[f"{prefix}{seq}"] = text[offs[seq]:offs[seq + 1]]
            except UnicodeDecodeError:
                for seq in range(n_seq):
                    flat[f"{prefix}{seq}"] = buf[offs[seq]:offs[seq + 1]].decode("utf-8")
        if table._extra:
            flat.update(table._extra)
        return flat

    def _fast_gnt_getitem(self, key):
        flat = _get_gnt_flat(self)
        if flat:
            val = flat.get(key)
            if val is not None:
                return val
            raise KeyError(key)
        return _orig_gnt_getitem(self, key)

    def _fast_gnt_setitem(self, key, name):
        _orig_gnt_setitem(self, key, name)
        flat = _gnt_flat_cache.get(id(self))
        if flat:
            flat[key] = name

    def _fast_gnt_update(self, other=(), **kwargs):
        _orig_gnt_update(self, other, **kwargs)
        flat = _gnt_flat_cache.get(id(self))
        if flat:
            flat.update(other, **kwargs)

    def _fast_sn_getitem(self, key):
        extra = self._extra
        if extra:
            val = extra.get(key, self)
            if val is not self:
                return val
        sid = id(self)
        cached = _sn_flat_cache.get(sid)
        if cached is None:
            flat = _get_gnt_flat(self._table)
            if flat:
                cached = (flat, self._prefixes)
            else:
                cached = False
            _sn_flat_cache[sid] = cached
            try:
                weakref.finalize(self, _sn_flat_cache.pop, sid, None)
            except TypeError:
                # SpeciesNames has no __weakref__ slot — don't store in global dict to avoid ABA leak!
                _sn_flat_cache.pop(sid, None)
        if cached:
            flat, prefs = cached
            sp = key.partition("_")[0]
            if sp not in self._species:
                raise KeyError(key)
            name = flat.get(key)
            if name is None:
                raise KeyError(key)
            return name if prefs is None else prefs[sp] + name
        return _orig_sn_getitem(self, key)

    def _fast_sn_setitem(self, key, name):
        _orig_sn_setitem(self, key, name)

    def _fast_sn_update(self, other=(), **kwargs):
        _orig_sn_update(self, other, **kwargs)

    bind(GeneNameTable, "__getitem__", _fast_gnt_getitem)
    bind(GeneNameTable, "__setitem__", _fast_gnt_setitem)
    bind(GeneNameTable, "update", _fast_gnt_update)
    bind(SpeciesNames, "__getitem__", _fast_sn_getitem)
    bind(SpeciesNames, "__setitem__", _fast_sn_setitem)
    bind(SpeciesNames, "update", _fast_sn_update)
    # Export helper for native_bridge / convert
    bind(gene_ids, "_az_gnt_flat_cache", _gnt_flat_cache)


# ---------------------------------------------------------------------------
# 1. Static Species-Tree DFS-Order Bitmask Index (O(1) MRCA for ANY subset!)
# ---------------------------------------------------------------------------

class SpeciesTreeIndex:
    """Precomputed O(1) MRCA & split index over a static rooted species tree."""

    __slots__ = (
        "tree",
        "sp_to_bit",
        "bit_to_leaf",
        "leaf_order",
        "n_species",
        "lca_table",
        "node_mask",
        "node_size",
        "child_masks",
    )

    def __init__(self, sp_tree: Any) -> None:
        self.tree = sp_tree
        self.sp_to_bit: dict[str, int] = {}
        self.bit_to_leaf: dict[int, Any] = {}
        self.leaf_order: list[Any] = []
        self.node_mask: dict[int, int] = {}
        self.node_size: dict[int, int] = {}

        # Iterative preorder to assign leaf bits in DFS-in order:
        # Theorem: in any rooted tree, MRCA(S) == LCA(min_tin(S), max_tin(S)).
        stack = [sp_tree]
        postorder: list[Any] = []
        parent_map: dict[int, Any] = {id(sp_tree): None}
        depth_map: dict[int, int] = {id(sp_tree): 0}
        while stack:
            n = stack.pop()
            postorder.append(n)
            ch = n._children
            if not ch:
                idx = len(self.leaf_order)
                bit = 1 << idx
                self.sp_to_bit[n.name] = bit
                self.bit_to_leaf[bit] = n
                self.leaf_order.append(n)
            else:
                d1 = depth_map[id(n)] + 1
                for c in reversed(ch):
                    parent_map[id(c)] = n
                    depth_map[id(c)] = d1
                    stack.append(c)

        self.n_species = len(self.leaf_order)
        for n in reversed(postorder):
            ch = n._children
            if not ch:
                self.node_mask[id(n)] = self.sp_to_bit[n.name]
                self.node_size[id(n)] = 1
            else:
                m = 0
                sz = 0
                for c in ch:
                    m |= self.node_mask[id(c)]
                    sz += self.node_size[id(c)]
                self.node_mask[id(n)] = m
                self.node_size[id(n)] = sz

        # Build exact S x S LCA table using depths & parent pointers
        n_sp = self.n_species
        lca_table: list[list[Any]] = [[None] * n_sp for _ in range(n_sp)]
        for i in range(n_sp):
            li = self.leaf_order[i]
            lca_table[i][i] = li
            for j in range(i + 1, n_sp):
                a = li
                b = self.leaf_order[j]
                da = depth_map[id(a)]
                db = depth_map[id(b)]
                while da > db:
                    a = parent_map[id(a)]
                    da -= 1
                while db > da:
                    b = parent_map[id(b)]
                    db -= 1
                while a is not b:
                    a = parent_map[id(a)]
                    b = parent_map[id(b)]
                lca_table[i][j] = a
                lca_table[j][i] = a
        self.lca_table = lca_table

        # Precompute child masks for every internal species-tree node (for rooting.get_roots)
        self.child_masks: dict[int, tuple[tuple[Any, int, int], ...]] = {}
        for n in postorder:
            ch = n._children
            if ch:
                self.child_masks[id(n)] = tuple(
                    (c, self.node_mask[id(c)], self.node_size[id(c)]) for c in ch
                )

    def mrca_from_mask(self, mask: int) -> Any:
        lo = (mask & -mask).bit_length() - 1
        hi = mask.bit_length() - 1
        return self.lca_table[lo][hi]

    def mrca_from_taxa(self, taxa) -> Any:
        sp_to_bit = self.sp_to_bit
        mask = 0
        for t in taxa:
            b = sp_to_bit.get(t)
            if b is None:
                return None
            mask |= b
        if not mask:
            return None
        return self.mrca_from_mask(mask)


def get_species_tree_index(sp_tree: Any) -> SpeciesTreeIndex:
    idx = getattr(sp_tree, "_az_st_idx", None)
    if idx is None:
        idx = SpeciesTreeIndex(sp_tree)
        sp_tree._az_st_idx = idx
    return idx


# ---------------------------------------------------------------------------
# 2. Fast Zero-Regex Newick Parser / Writer + Iterative TreeNode Methods
# ---------------------------------------------------------------------------

def _fast_parse_float(s: str) -> float:
    return float(s)


def _patch_newick_and_tree(bind) -> None:
    from orthofinder.phylo import newick as nw_mod
    from orthofinder.phylo import taxa as taxa_mod
    from orthofinder.phylo import tree as tree_mod
    from orthofinder.utils import file_io

    TreeNode = tree_mod.TreeNode
    NewickError = nw_mod.NewickError
    _orig_read_newick = nw_mod.read_newick
    _orig_write_newick = nw_mod.write_newick
    _illegal_re = nw_mod._ILEGAL_NEWICK_RE

    # Fast iterative methods directly accessing _children / _up
    def _fast_is_leaf(self):
        return not self._children

    def _fast_get_children(self):
        return self._children.copy()

    def _fast_is_root(self):
        return self._up is None

    def _fast_get_tree_root(self):
        root = self
        up = root._up
        while up is not None:
            root = up
            up = root._up
        return root

    def _fast_get_leaves(self, is_leaf_fn=None):
        if is_leaf_fn is None:
            out = []
            stack = [self]
            while stack:
                n = stack.pop()
                ch = n._children
                if not ch:
                    out.append(n)
                else:
                    stack.extend(reversed(ch))
            return out
        return [n for n in self.traverse("preorder", is_leaf_fn=is_leaf_fn) if is_leaf_fn(n)]

    def _fast_get_leaf_names(self, is_leaf_fn=None):
        if is_leaf_fn is None:
            out = []
            stack = [self]
            while stack:
                n = stack.pop()
                ch = n._children
                if not ch:
                    out.append(n.name)
                else:
                    stack.extend(reversed(ch))
            return out
        return [n.name for n in self.traverse("preorder", is_leaf_fn=is_leaf_fn) if is_leaf_fn(n)]

    def _fast_len(self):
        cnt = 0
        stack = [self]
        while stack:
            n = stack.pop()
            ch = n._children
            if not ch:
                cnt += 1
            else:
                stack.extend(ch)
        return cnt

    def _fast_iter_preorder(self, is_leaf_fn=None):
        if is_leaf_fn is None:
            stack = [self]
            while stack:
                n = stack.pop()
                yield n
                ch = n._children
                if ch:
                    stack.extend(reversed(ch))
        else:
            stack = [self]
            while stack:
                n = stack.pop()
                yield n
                if not is_leaf_fn(n):
                    ch = n._children
                    if ch:
                        stack.extend(reversed(ch))

    def _fast_iter_postorder(self, is_leaf_fn=None):
        if is_leaf_fn is None:
            stack = [self]
            visited: set[int] = set()
            while stack:
                n = stack[-1]
                ch = n._children
                nid = id(n)
                if not ch or nid in visited:
                    stack.pop()
                    yield n
                else:
                    visited.add(nid)
                    stack.extend(reversed(ch))
        else:
            stack = [self]
            visited = set()
            while stack:
                n = stack[-1]
                nid = id(n)
                if is_leaf_fn(n) or not n._children or nid in visited:
                    stack.pop()
                    yield n
                else:
                    visited.add(nid)
                    stack.extend(reversed(n._children))

    def _fast_iter_levelorder(self, is_leaf_fn=None):
        q = deque([self])
        if is_leaf_fn is None:
            while q:
                n = q.popleft()
                yield n
                ch = n._children
                if ch:
                    q.extend(ch)
        else:
            while q:
                n = q.popleft()
                yield n
                if not is_leaf_fn(n):
                    ch = n._children
                    if ch:
                        q.extend(ch)

    def _fast_traverse(self, strategy="levelorder", is_leaf_fn=None):
        if strategy == "preorder":
            return _fast_iter_preorder(self, is_leaf_fn=is_leaf_fn)
        elif strategy == "levelorder":
            return _fast_iter_levelorder(self, is_leaf_fn=is_leaf_fn)
        elif strategy == "postorder":
            return _fast_iter_postorder(self, is_leaf_fn=is_leaf_fn)
        raise ValueError(f"Unknown traversal strategy: {strategy}")

    def _fast_add_feature(self, pr_name, pr_value):
        setattr(self, pr_name, pr_value)
        self.features.add(pr_name)

    def _fast_add_child(self, child=None, name=None, dist=None, support=None):
        if child is None:
            child = self.__class__()
        if name is not None:
            child.name = name
        if dist is not None:
            child._dist = float(dist)
        if support is not None:
            child._support = float(support)
        self._children.append(child)
        child._up = self
        return child

    bind(TreeNode, "is_leaf", _fast_is_leaf)
    bind(TreeNode, "get_children", _fast_get_children)
    bind(TreeNode, "is_root", _fast_is_root)
    bind(TreeNode, "get_tree_root", _fast_get_tree_root)
    bind(TreeNode, "get_leaves", _fast_get_leaves)
    bind(TreeNode, "get_leaf_names", _fast_get_leaf_names)
    bind(TreeNode, "__len__", _fast_len)
    bind(TreeNode, "_iter_descendants_preorder", _fast_iter_preorder)
    bind(TreeNode, "_iter_descendants_postorder", _fast_iter_postorder)
    bind(TreeNode, "_iter_descendants_levelorder", _fast_iter_levelorder)
    bind(TreeNode, "traverse", _fast_traverse)
    bind(TreeNode, "add_feature", _fast_add_feature)
    bind(TreeNode, "add_child", _fast_add_child)

    # Fast Newick parser for standard formats 0, 1, 2, 3, 5 without NHX tags
    _new_node = object.__new__
    _default_features = frozenset(("dist", "name", "support"))
    _flex_float_re = re.compile(nw_mod._FLOAT_RE)
    # Delegate before mutating root_node. Upstream may consume only a prefix,
    # or retry a different format for mixed support labels.
    _unusual_number = re.compile(
        rf":(?!{nw_mod._FLOAT_RE}(?=[,);]))|"
        rf"\)(?!(?:{nw_mod._FLOAT_RE}|n[0-9]+)?(?=[:,);]))"
    )

    def _parse_flexible_internal(token: str) -> tuple[float | None, float | None]:
        """Match upstream format-0's deliberately non-anchored regex.

        In particular, ``95.0/87:0.1`` is read as support 95 and the
        unrecognised suffix prevents the distance from being consumed, leaving
        its upstream default of 1.0.  This odd behaviour is part of the output
        contract for externally generated two-part IQ-TREE labels.
        """
        text = token.lstrip()
        support = None
        match = _flex_float_re.match(text)
        if match is not None:
            support = float(match.group(0))
            text = text[match.end():].lstrip()
        if not text.startswith(":"):
            return support, None
        text = text[1:].lstrip()
        match = _flex_float_re.match(text)
        return support, (float(match.group(0)) if match is not None else None)

    def _make_node(cls):
        n = _new_node(cls)
        n._children = []
        n._up = None
        n._dist = 1.0
        n._support = 1.0
        n._img_style = None
        n.name = "NoName"
        n.features = set(_default_features)
        return n

    def _fast_read_newick(newick, root_node=None, format=0):
        if not isinstance(newick, str) or format not in (0, 1, 2, 3, 5):
            return _orig_read_newick(newick, root_node=root_node, format=format)
        if root_node is None:
            root_node = _make_node(TreeNode)
        if os.path.exists(newick):
            with open(newick, "r", encoding="utf-8", errors="replace") as fh:
                nw = fh.read()
        else:
            nw = newick
        nw = nw.strip()
        if "[&&NHX" in nw or "[" in nw or not nw.startswith("(") or not nw.endswith(";"):
            return _orig_read_newick(newick, root_node=root_node, format=format)

        if "\n" in nw or "\r" in nw or "\t" in nw:
            nw = nw.replace("\n", "").replace("\r", "").replace("\t", "")

        if _unusual_number.search(nw):
            return _orig_read_newick(nw, root_node=root_node, format=format)

        # Verify balanced parentheses
        n_open = nw.count("(")
        if n_open != nw.count(")"):
            raise NewickError("Parentheses do not match. Broken tree structure")

        cls = root_node.__class__
        # Format rules:
        # 0: leaf=(name?, dist?), internal=(support?, dist?)
        # 1: leaf=(name?, dist?), internal=(name?, dist?)
        # 2: leaf=(name!, dist!), internal=(support!, dist!)
        # 3: leaf=(name!, dist!), internal=(name!, dist!)
        # 5: leaf=(name!, dist!), internal=(None, dist!)
        strict = format in (2, 3, 5)
        internal_is_support = format in (0, 2)
        internal_has_first = format != 5

        nlen = len(nw)
        pos = 0
        cur = None
        # Direct linear scan over Newick string (zero regex, zero split lists!)
        while pos < nlen:
            ch = nw[pos]
            if ch == "(":
                if cur is None:
                    cur = root_node
                else:
                    child = _make_node(cls)
                    cur._children.append(child)
                    child._up = cur
                    cur = child
                pos += 1
            elif ch == ",":
                pos += 1
            elif ch == ")":
                pos += 1
                # Parse internal node label/support and :dist up to , ) ;
                start = pos
                while pos < nlen and nw[pos] not in ",);":
                    pos += 1
                token = nw[start:pos]
                if pos < nlen and nw[pos] == ";":
                    # Root closing token
                    if token:
                        if internal_is_support and not strict:
                            support, dist = _parse_flexible_internal(token)
                            if support is not None:
                                cur._support = support
                            if dist is not None:
                                cur._dist = dist
                            break
                        colon = token.find(":")
                        if colon >= 0:
                            p1 = token[:colon].strip()
                            p2 = token[colon + 1:].strip()
                        else:
                            p1 = token.strip()
                            p2 = ""
                        if p1 and internal_has_first:
                            if internal_is_support:
                                try:
                                    cur._support = float(p1)
                                except ValueError:
                                    if strict:
                                        raise NewickError(f"Unexpected root support: {token[:50]}")
                            else:
                                cur.name = p1
                        if p2:
                            try:
                                cur._dist = float(p2)
                            except ValueError:
                                raise NewickError(f"Unexpected root dist: {token[:50]}")
                    break
                # Non-root internal node
                if internal_is_support and not strict:
                    support, dist = _parse_flexible_internal(token)
                    if support is not None:
                        cur._support = support
                    if dist is not None:
                        cur._dist = dist
                    cur = cur._up
                    if cur is None and pos < nlen and nw[pos] != ";":
                        raise NewickError("Broken tree structure")
                    continue
                colon = token.find(":")
                if colon >= 0:
                    p1 = token[:colon].strip()
                    p2 = token[colon + 1:].strip()
                else:
                    p1 = token.strip()
                    p2 = ""
                if internal_has_first:
                    if p1:
                        if internal_is_support:
                            try:
                                cur._support = float(p1)
                            except ValueError:
                                raise NewickError(f"Unexpected internal support: {token[:50]}")
                        else:
                            cur.name = p1
                    elif strict:
                        raise NewickError(f"Missing internal label for format {format}: {token[:50]}")
                if p2:
                    try:
                        cur._dist = float(p2)
                    except ValueError:
                        raise NewickError(f"Unexpected internal dist: {token[:50]}")
                elif strict:
                    raise NewickError(f"Missing internal dist for format {format}: {token[:50]}")
                cur = cur._up
                if cur is None and pos < nlen and nw[pos] != ";":
                    raise NewickError("Broken tree structure")
            elif ch == ";":
                break
            elif ch == " ":
                pos += 1
            else:
                # Leaf token up to , ) ;
                start = pos
                while pos < nlen and nw[pos] not in ",);":
                    pos += 1
                token = nw[start:pos]
                colon = token.find(":")
                if colon >= 0:
                    p1 = token[:colon].strip()
                    p2 = token[colon + 1:].strip()
                else:
                    p1 = token.strip()
                    p2 = ""
                if strict and (not p1 or not p2):
                    raise NewickError(f"Missing leaf field for format {format}: {token[:50]}")
                leaf = _make_node(cls)
                if p1:
                    leaf.name = p1
                if p2:
                    try:
                        leaf._dist = float(p2)
                    except ValueError:
                        raise NewickError(f"Unexpected leaf dist: {token[:50]}")
                cur._children.append(leaf)
                leaf._up = cur

        return root_node

    def _fast_write_newick(rootnode, features=None, format=1, format_root_node=True, is_leaf_fn=None):
        if features is not None or is_leaf_fn is not None or format not in (0, 1, 2, 3, 5):
            return _orig_write_newick(
                rootnode, features=features, format=format,
                format_root_node=format_root_node, is_leaf_fn=is_leaf_fn,
            )
        out: list[str] = []
        # Prepostorder iterative stack: (node, is_post, is_first_child)
        stack: list[tuple[Any, bool, bool]] = [(rootnode, False, True)]
        int_is_support = format in (0, 2)
        int_has_name = format in (1, 3)
        while stack:
            node, is_post, is_first = stack.pop()
            if is_post:
                out.append(")")
                if node._up is not None or format_root_node:
                    if int_is_support:
                        out.append(f"{node._support:g}:{node._dist:g}")
                    elif int_has_name:
                        nm = str(node.name)
                        if _illegal_re.search(nm):
                            nm = _illegal_re.sub("_", nm)
                        out.append(f"{nm}:{node._dist:g}")
                    else:  # format == 5
                        out.append(f":{node._dist:g}")
            else:
                if not is_first:
                    out.append(",")
                ch = node._children
                if not ch:
                    nm = str(node.name)
                    if _illegal_re.search(nm):
                        nm = _illegal_re.sub("_", nm)
                    out.append(f"{nm}:{node._dist:g}")
                else:
                    out.append("(")
                    stack.append((node, True, True))
                    for idx in range(len(ch) - 1, -1, -1):
                        stack.append((ch[idx], False, idx == 0))
        out.append(";")
        return "".join(out)

    bind(nw_mod, "read_newick", _fast_read_newick)
    bind(nw_mod, "write_newick", _fast_write_newick)
    bind(tree_mod, "read_newick", _fast_read_newick)
    bind(tree_mod, "write_newick", _fast_write_newick)

    # Fast rename_tree_taxa (single traversal + direct write)
    def _fast_rename_tree_taxa(
        tree_fn_or_tree,
        new_tree_filename,
        ids_map,
        q_support,
        q_fix_negatives=False,
        in_format=None,
        label=None,
        q_via_copy=False,
    ):
        if label is not None:
            q_support = False
        q_have_support = False
        if type(tree_fn_or_tree) is TreeNode:
            if q_via_copy:
                t = tree_fn_or_tree.copy("newick")
            else:
                t = tree_fn_or_tree
        else:
            if in_format is None:
                try:
                    t = tree_mod.Tree(tree_fn_or_tree, format=2)
                    q_have_support = True
                except Exception:
                    t = tree_mod.Tree(tree_fn_or_tree)
            else:
                t = tree_mod.Tree(tree_fn_or_tree, format=in_format)

        # Single iterative levelorder traversal (matches t.traverse() default = levelorder for i_node!)
        nodes: list[Any] = []
        q = deque([t])
        has_neg = False
        while q:
            n = q.popleft()
            nodes.append(n)
            if n is not t:
                d = n._dist
                if d < 0.0:
                    has_neg = True
            ch = n._children
            if not ch:
                n.name = ids_map[n.name]
            else:
                q.extend(ch)

        if q_fix_negatives and (has_neg or t._dist < 0.0):
            sliver = sum(n._dist for n in nodes if n is not t) * 1e-6
            for n in nodes:
                if n._dist < 0.0:
                    n._dist = sliver

        if label is not None:
            i_node = 1
            for n in nodes:
                if n._children and n._up is not None:
                    n.name = f"{label}{i_node}"
                    i_node += 1
            nw_str = _fast_write_newick(t, format=3, format_root_node=False)[:-1] + label + "0;"
        elif t.name == "N0" or t.name == "n0":
            nw_str = _fast_write_newick(t, format=3, format_root_node=False)[:-1] + t.name + ";"
        else:
            fmt = 2 if (q_support or q_have_support) else 5
            nw_str = _fast_write_newick(t, format=fmt, format_root_node=False)

        with open(new_tree_filename, "w", encoding="utf-8", newline="\n") as outfile:
            outfile.write(nw_str)

    bind(taxa_mod, "rename_tree_taxa", _fast_rename_tree_taxa)


# ---------------------------------------------------------------------------
# 3. Single-Pass Bitmask Rooting (`rooting.py`)
# ---------------------------------------------------------------------------

def _patch_rooting(bind) -> None:
    from orthofinder.orthology import rooting as root_mod
    from orthofinder.phylo import tree as tree_mod

    _orig_get_roots = root_mod.get_roots

    def _fast_get_roots(tree, species_tree_rooted, GeneToSpecies):
        st_idx = get_species_tree_index(species_tree_rooted)
        sp_to_bit = st_idx.sp_to_bit
        is_dash = GeneToSpecies.__name__ == "gene_to_species_dash"

        # Single iterative LEFT-TO-RIGHT postorder pass: push children in forward order, then reverse!
        stack = [tree]
        postorder: list[Any] = []
        while stack:
            n = stack.pop()
            postorder.append(n)
            ch = n._children
            if len(ch) == 1:
                return _orig_get_roots(tree, species_tree_rooted, GeneToSpecies)
            if ch:
                stack.extend(ch)
        postorder.reverse()

        sp_down: dict[int, int] = {}
        first_leaf = None
        for n in postorder:
            ch = n._children
            if not ch:
                if first_leaf is None:
                    first_leaf = n
                nm = n.name
                sp = nm[:nm.find("_")] if is_dash else GeneToSpecies(nm)
                b = sp_to_bit.get(sp)
                if b is None:
                    return _orig_get_roots(tree, species_tree_rooted, GeneToSpecies)
                sp_down[id(n)] = b
            else:
                m = 0
                for c in ch:
                    m |= sp_down[id(c)]
                sp_down[id(n)] = m

        all_sp_mask = sp_down[id(tree)]
        if all_sp_mask.bit_count() == 1:
            return [first_leaf]

        # Walk down species_tree_rooted using precomputed child bitmasks
        st_node = species_tree_rooted
        child_info = st_idx.child_masks[id(st_node)]
        while True:
            have_idx = -1
            have_cnt = 0
            for ci, (_, cmask, _) in enumerate(child_info):
                if cmask & all_sp_mask:
                    have_idx = ci
                    have_cnt += 1
            if have_cnt >= 2:
                break
            st_node = child_info[have_idx][0]
            child_info = st_idx.child_masks[id(st_node)]

        # Preorder pass: compute sp_up bitmasks for all nodes (O(N), zero sets!)
        sp_up: dict[int, int] = {id(tree): 0}
        for n in reversed(postorder):
            ch = n._children
            if not ch:
                continue
            parent_up = sp_up[id(n)]
            if len(ch) == 2:
                c0, c1 = ch[0], ch[1]
                sp_up[id(c0)] = parent_up | sp_down[id(c1)]
                sp_up[id(c1)] = parent_up | sp_down[id(c0)]
            else:
                # General multifurcation: prefix | suffix OR in O(deg)
                deg = len(ch)
                dmasks = [sp_down[id(c)] for c in ch]
                pref = 0
                pref_arr = [0] * deg
                for j in range(deg):
                    pref_arr[j] = pref
                    pref |= dmasks[j]
                suff = 0
                for j in range(deg - 1, -1, -1):
                    sp_up[id(ch[j])] = parent_up | pref_arr[j] | suff
                    suff |= dmasks[j]

        # Evaluate each split i in range(len(child_info)) — exact upstream order!
        total_st_mask = 0
        for _, cmask, _ in child_info:
            total_st_mask |= cmask

        roots_list: list[Any] = []
        scores_list: list[float] = []

        for i in range(len(child_info)):
            _, m_t1, nt1_int = child_info[i]
            m_t2 = total_st_mask ^ m_t1
            nt1 = float(nt1_int)
            nt2 = float(m_t2.bit_count())
            n_recip = 1.0 / (nt1 * nt1 * nt2 * nt2)

            for m in postorder:
                mid = id(m)
                md = sp_down[mid]
                mu = sp_up[mid]
                # inout codes: 1 = {True}, 2 = {False}, 3 = {True, False}, 0 = empty
                d_code = (1 if (md & m_t1) else 0) | (2 if (md & m_t2) else 0)
                u_code = (1 if (mu & m_t1) else 0) | (2 if (mu & m_t2) else 0)

                ch = m._children
                if not ch:
                    if (u_code == 1 or u_code == 2) and u_code != d_code:
                        return [m]
                else:
                    if (u_code == 1 or u_code == 2) and (d_code == 1 or d_code == 2) and u_code != d_code:
                        return [m]
                    if m._up is None:
                        nodes = ch
                        clades = [
                            (1 if (sp_down[id(c)] & m_t1) else 0) | (2 if (sp_down[id(c)] & m_t2) else 0)
                            for c in ch
                        ]
                    else:
                        nodes = [m] + ch
                        clades = [u_code] + [
                            (1 if (sp_down[id(c)] & m_t1) else 0) | (2 if (sp_down[id(c)] & m_t2) else 0)
                            for c in ch
                        ]

                    if len(nodes) == 3:
                        c0, c1, c2 = clades
                        has_t = (c0 == 1 or c1 == 1 or c2 == 1)
                        has_f = (c0 == 2 or c1 == 2 or c2 == 2)
                        if (c0 in (1, 2) and c1 in (1, 2) and c2 in (1, 2)) and has_t and has_f:
                            t_cnt = (c0 == 1) + (c1 == 1) + (c2 == 1)
                            target = 1 if t_cnt == 1 else 2
                            if c0 == target:
                                return [nodes[0]]
                            elif c1 == target:
                                return [nodes[1]]
                            else:
                                return [nodes[2]]
                        elif has_t and has_f:
                            idx_ab = 0 if c0 == 3 else (1 if c1 == 3 else 2)
                            cand = nodes[idx_ab]
                            cid = id(cand)
                            sd = sp_down[cid]
                            su = sp_up[cid]
                            u1 = (su & m_t1).bit_count()
                            u2 = (su & m_t2).bit_count()
                            d1 = (sd & m_t1).bit_count()
                            d2 = (sd & m_t2).bit_count()
                            f_dup = u1 * u2 * d1 * d2 * n_recip
                            f_a = u1 * (nt2 - u2) * (nt1 - d1) * d2 * n_recip
                            f_b = (nt1 - u1) * u2 * d1 * (nt2 - d2) * n_recip
                            roots_list.append(cand)
                            scores_list.append(max(f_dup, f_a, f_b))
                        elif ((c0 == 3) + (c1 == 3) + (c2 == 3)) >= 2:
                            cand = nodes[0]
                            cid = id(cand)
                            sd = sp_down[cid]
                            su = sp_up[cid]
                            u1 = (su & m_t1).bit_count()
                            u2 = (su & m_t2).bit_count()
                            d1 = (sd & m_t1).bit_count()
                            d2 = (sd & m_t2).bit_count()
                            f_dup = u1 * u2 * d1 * d2 * n_recip
                            f_a = u1 * (nt2 - u2) * (nt1 - d1) * d2 * n_recip
                            f_b = (nt1 - u1) * u2 * d1 * (nt2 - d2) * n_recip
                            roots_list.append(cand)
                            scores_list.append(max(f_dup, f_a, f_b))
                    elif (1 in clades) and (2 in clades):
                        roots_list.append(m)
                        scores_list.append(0.0)

        if not roots_list:
            return []
        best_i = 0
        best_s = scores_list[0]
        for idx in range(1, len(scores_list)):
            s = scores_list[idx]
            if s > best_s:
                best_s = s
                best_i = idx
        return [roots_list[best_i]]

    def _fast_get_root(tree, species_tree_rooted, GeneToSpecies):
        roots = _fast_get_roots(tree, species_tree_rooted, GeneToSpecies)
        if not roots:
            return None
        if len(roots) == 1:
            return roots[0]
        root_dists = [r.get_closest_leaf()[1] for r in roots]
        i, _ = max(enumerate(root_dists), key=operator.itemgetter(1))
        return roots[i]

    def _fast_check_and_root_tree(tree_fn, species_tree_rooted, GeneToSpecies):
        if (not os.path.exists(tree_fn)) or os.stat(tree_fn).st_size == 0:
            return None, False
        with open(tree_fn, "r", encoding="utf-8", errors="replace") as fh:
            nw = fh.read().strip()
        if not nw:
            return None, False
        q_have_support = False
        # Fast sniff: check first closing paren to avoid doomed format=2 exception parse!
        p_close = nw.find(")")
        maybe_support = False
        if p_close >= 0 and p_close + 1 < len(nw):
            nxt = nw[p_close + 1]
            if nxt != ":" and nxt != ";" and nxt != "," and nxt != ")":
                maybe_support = True
        if maybe_support:
            try:
                t = tree_mod.Tree(nw, format=2)
                q_have_support = True
            except Exception:
                try:
                    t = tree_mod.Tree(nw)
                except Exception:
                    t = tree_mod.Tree(nw, format=3)
        else:
            try:
                t = tree_mod.Tree(nw)
            except Exception:
                t = tree_mod.Tree(nw, format=3)
        if not t._children:
            return None, False
        root = _fast_get_root(t, species_tree_rooted, GeneToSpecies)
        if root is None:
            return None, False
        if root is not t:
            t.set_outgroup(root)
        return t, q_have_support

    bind(root_mod, "get_roots", _fast_get_roots)
    bind(root_mod, "get_root", _fast_get_root)
    bind(root_mod, "check_and_root_tree", _fast_check_and_root_tree)


# ---------------------------------------------------------------------------
# 4. Bitmask `resolve_tree` (`resolve.py`)
# ---------------------------------------------------------------------------

def _patch_resolve(bind) -> None:
    from orthofinder.orthology import resolve as res_mod
    from orthofinder.phylo import tree as tree_mod

    c10_a = res_mod.c10_a
    c10_b = res_mod.c10_b
    c11_a = res_mod.c11_a
    c11_b = res_mod.c11_b
    c11_c = res_mod.c11_c
    c20_a = res_mod.c20_a
    c20_b = res_mod.c20_b
    c20_c = res_mod.c20_c
    check_monophyly = res_mod.check_monophyly

    def _detach_and_cleanup_bm(top, n):
        n_up = n._up
        n_up._children.remove(n)
        n._up = None
        ch = n_up._children
        if len(ch) == 1:
            if n_up._up is None:
                c0 = ch[0]
                for c in list(c0._children):
                    c0._children.remove(c)
                    n_up._children.append(c)
                    c._up = n_up
                n_up._children.remove(c0)
                c0._up = None
                return n, n_up, top
            else:
                if top is n_up:
                    top = n_up._up
                n_up_new = n_up._up
                n_up.delete()
                return n, n_up_new, top
        return n, n_up, top

    def _graft_and_update_bm(top, n, s):
        n, n_up, top = _detach_and_cleanup_bm(top, n)
        parent = s._up
        if parent is None:
            new = tree_mod.TreeNode()
            parent = new
            top = new
            new._children.append(n)
            n._up = new
            s._up = None
            new._children.append(s)
            s._up = new
        else:
            new = parent.add_child()
            new._children.append(n)
            n._up = new
            s._up._children.remove(s)
            new._children.append(s)
            s._up = new

        new._dist = 0.1 * s._dist
        s._dist = 0.9 * s._dist

        new._sp_mask = s._sp_mask | n._sp_mask
        parent._sp_mask |= n._sp_mask
        if parent is not top:
            r = parent._up
            while r is not None and r is not top:
                m = 0
                for c in r._children:
                    m |= c._sp_mask
                r._sp_mask = m
                r = r._up
        r = n_up
        if r is not None:
            while r is not None and r is not top:
                m = 0
                for c in r._children:
                    m |= c._sp_mask
                r._sp_mask = m
                r = r._up
        root = new
        while root._up is not None:
            root = root._up
        return root

    def _contains_monophyletic_bm(e, O, i, I):
        E = e._sp_mask
        if E == O:
            return True, e, i
        i += 1
        ch = e._children
        if i == I or not ch:
            return False, e, i - 1
        found = None
        for c in ch:
            if O & c._sp_mask:
                if found is not None:
                    return False, e, i - 1
                found = c
        if found is None:
            return False, e, i - 1
        return _contains_monophyletic_bm(found, O, i, I)

    def _resolve_bm(n):
        feats = n.features
        if "recon" in feats:
            sis = n.recon
            n.del_feature("recon")
            if check_monophyly(n, sis[0]) and check_monophyly(n, sis[1]):
                s0 = n.get_common_ancestor(sis[0]) if len(sis[0]) > 1 else (n & sis[0][0])
                s1 = n.get_common_ancestor(sis[1]) if len(sis[1]) > 1 else (n & sis[1][0])
                return _graft_and_update_bm(n, s0, s1)
        elif "recon_2" in feats:
            moves = n.recon_2
            n.del_feature("recon_2")
            dest, target, move_out = moves
            if check_monophyly(n, dest) and check_monophyly(n, target) and all(check_monophyly(n, m) for m in move_out):
                if len(move_out) == 1:
                    sm_new = n.get_common_ancestor(move_out[0]) if len(move_out[0]) > 1 else (n & move_out[0][0])
                else:
                    sm0 = n.get_common_ancestor(move_out[0]) if len(move_out[0]) > 1 else (n & move_out[0][0])
                    sm_new = sm0._up.add_child()
                    sm_new._dist = sm0._up._dist
                    sm_mask = 0
                    for m in move_out:
                        sm = n.get_common_ancestor(m) if len(m) > 1 else (n & m[0])
                        sm_mask |= sm._sp_mask
                        sm._up._children.remove(sm)
                        sm_new._children.append(sm)
                        sm._up = sm_new
                    sm_new._sp_mask = sm_mask
                s0 = n.get_common_ancestor(dest) if len(dest) > 1 else (n & dest[0])
                s1 = n.get_common_ancestor(target) if len(target) > 1 else (n & target[0])
                sis_s1 = [c for c in s1._up._children if c is not s1]
                d = sis_s1[0]._dist
                t_root = _graft_and_update_bm(n, s1, s0)
                t_root._dist = d
                s3 = t_root.get_common_ancestor(dest + target)
                sister = s3._up._up
                top = sister._up if sister._up is not None else sister
                return _graft_and_update_bm(top, sm_new, sister)

        ch = n._children
        if len(ch) != 2:
            return None
        X = ch[0]._sp_mask
        Y = ch[1]._sp_mask
        O = X & Y
        if not O or X == Y:
            return None

        up = n._up
        if up is None:
            s = None
            S = 0
        else:
            up_ch = up._children
            if len(up_ch) == 2:
                s = up_ch[1] if up_ch[0] is n else up_ch[0]
                S = s._sp_mask
            else:
                s = None
                S = 0

        success_a, n_a, d_a = _contains_monophyletic_bm(ch[0], O, 0, 3)
        success_b, n_b, d_b = _contains_monophyletic_bm(ch[1], O, 0, 3)
        if d_a + d_b > 2:
            if d_a == 2:
                success_a, n_a, d_a = _contains_monophyletic_bm(ch[0], O, 0, 2)
            if d_b == 2:
                success_b, n_b, d_b = _contains_monophyletic_bm(ch[1], O, 0, 2)

        if (d_a == 0 and d_b == 1) or (d_a == 1 and d_b == 0):
            if d_a == 1:
                a, b = ch[0], ch[1]
                v = n_a
            else:
                b, a = ch[0], ch[1]
                v = n_b
            U = 0
            for c in a._children:
                if c is not v:
                    U |= c._sp_mask
            case = (bool(S & O), bool(S & U))
            if case in c10_a:
                return _graft_and_update_bm(n, b, v)
            elif case in c10_b:
                up.add_feature("recon", (b.get_leaf_names(), s.get_leaf_names()))
                return None
            return None

        elif d_a == 1 and d_b == 1:
            v = n_a
            x = n_b
            cha = ch[0]._children
            chb = ch[1]._children
            U = 0
            for c in cha:
                if c is not v:
                    U |= c._sp_mask
            W = 0
            for c in chb:
                if c is not x:
                    W |= c._sp_mask
            case = (bool(S & O), bool(S & W), bool(S & U))
            if case in c11_a:
                return _graft_and_update_bm(n, x, v)
            elif case in c11_b:
                if W & S:
                    ws = [c for c in cha if c is not v]
                    w_leaves = [c.get_leaf_names() for c in ws]
                    x = v
                else:
                    ws = [c for c in chb if c is not x]
                    w_leaves = [c.get_leaf_names() for c in ws]
                up.add_feature("recon_2", (x.get_leaf_names(), s.get_leaf_names(), w_leaves))
                return None
            elif case in c11_c:
                ws = [c for c in chb if c is not x]
                w_leaves = [g for c in ws for g in c.get_leaf_names()]
                up.add_feature("recon", (s.get_leaf_names(), w_leaves))
                return None
            return None

        elif (d_a == 2 and d_b == 0) or (d_a == 0 and d_b == 2):
            if d_a == 2:
                a, b = ch[0], ch[1]
            else:
                b, a = ch[0], ch[1]
            cha = a._children
            u = None
            vs = []
            V = 0
            for c in cha:
                if u is None and (c._sp_mask & O):
                    u = c
                else:
                    vs.append(c)
                    V |= c._sp_mask
            chu = u._children
            z = None
            Y_mask = 0
            for c in chu:
                if z is None and (c._sp_mask & O):
                    z = c
                else:
                    Y_mask |= c._sp_mask
            case = (bool(S & V), bool(S & Y_mask), bool(S & O), bool(V & Y_mask))
            if case in c20_a:
                return _graft_and_update_bm(n, b, z)
            elif case in c20_b:
                if len(vs) == 1:
                    vs_new = vs[0]
                else:
                    vs_up = vs[0]._up
                    vs_new = vs_up.add_child()
                    vs_new._dist = vs_up._dist
                    vs_mask = 0
                    for v_node in vs:
                        vs_mask |= v_node._sp_mask
                        v_node._up._children.remove(v_node)
                        vs_new._children.append(v_node)
                        v_node._up = vs_new
                    vs_new._sp_mask = vs_mask
                return _graft_and_update_bm(n, vs_new, b)
            elif case in c20_c:
                up.add_feature("recon", (b.get_leaf_names(), s.get_leaf_names()))
                return None
            return None

        return None

    def _fast_resolve_tree(tree, GeneToSpecies):
        if tree is None:
            raise ValueError("Resolve got tree=None")
        is_dash = GeneToSpecies.__name__ == "gene_to_species_dash"
        sp_bits: dict[str, int] = {}
        next_bit = 1

        # Build LEFT-TO-RIGHT postorder list (matches upstream tree.traverse("postorder"))
        stack = [tree]
        postorder: list[Any] = []
        while stack:
            n = stack.pop()
            postorder.append(n)
            ch = n._children
            if ch:
                stack.extend(ch)
        postorder.reverse()

        for n in postorder:
            ch = n._children
            if not ch:
                nm = n.name
                sp = nm[:nm.find("_")] if is_dash else GeneToSpecies(nm)
                b = sp_bits.get(sp)
                if b is None:
                    b = next_bit
                    sp_bits[sp] = b
                    next_bit <<= 1
                n._sp_mask = b
            else:
                m = 0
                for c in ch:
                    m |= c._sp_mask
                n._sp_mask = m

        # Mirror upstream `for n in tree.traverse("postorder"):`
        # Note: in postorder, children are processed before parent; mutations below `n`
        # do not invalidate the remaining ancestor nodes in `postorder`.
        # We check `n._up is not None or n is tree` in case a node was deleted by cleanup.
        for n in postorder:
            if not n._children:
                continue
            if n._up is None and n is not tree:
                continue
            new_tree = _resolve_bm(n)
            if new_tree is not None:
                tree = new_tree
        return tree

    bind(res_mod, "resolve_tree", _fast_resolve_tree)


# ---------------------------------------------------------------------------
# 5. Fast `TreeAnalyser`, `get_orthologs_from_tree`, `get_lines_for_ortholog_files`, `mrca_node`
# ---------------------------------------------------------------------------

def _patch_tree_analyser(bind) -> None:
    from orthofinder.orthology import reconciliation as rec_mod
    from orthofinder.orthology import resolve as res_mod
    from orthofinder.orthology import rooting as root_mod
    from orthofinder.orthology import stats as stats_mod
    from orthofinder.orthology import tree_analyser as ta_mod
    from orthofinder.utils import file_handler, file_io, parallel_task_manager

    _orig_mrca = ta_mod.mrca_node

    def _fast_mrca_node(t_rooted, taxa):
        idx = get_species_tree_index(t_rooted)
        res = idx.mrca_from_taxa(taxa)
        if res is not None:
            return res
        return _orig_mrca(t_rooted, taxa)

    bind(ta_mod, "mrca_node", _fast_mrca_node)
    bind(rec_mod, "mrca_node", _fast_mrca_node)

    def _fast_resolve_overlap(overlap_mask, m0, m1, ch, st_idx, neighbours, node_masks, leaves_by_node, leaf_nodes):
        o_size = overlap_mask.bit_count()
        lsp0 = m0.bit_count()
        lsp1 = m1.bit_count()
        if (o_size == lsp0 or o_size == lsp1) or (4 * o_size >= lsp0 and 4 * o_size >= lsp1):
            return False, None

        leaf_order = st_idx.leaf_order
        genes_removed: list[str] = []
        ov = overlap_mask
        while ov:
            low = ov & -ov
            ov ^= low
            sp_idx = low.bit_length() - 1
            sp = leaf_order[sp_idx].name
            neigh = neighbours[sp]

            A = [g for g, gb in leaves_by_node[id(ch[0])] if gb == low]
            B = [g for g, gb in leaves_by_node[id(ch[1])] if gb == low]
            a_levels = []
            b_levels = []
            for X, level in ((A, a_levels), (B, b_levels)):
                for g in X:
                    r = leaf_nodes[g]._up
                    rm = node_masks[id(r)]
                    while rm == low:
                        r = r._up
                        rm = node_masks[id(r)]
                    rem = rm ^ low
                    mn = 10**9
                    mx = -1
                    while rem:
                        lb = rem & -rem
                        rem ^= lb
                        d = neigh[leaf_order[lb.bit_length() - 1].name]
                        if d < mn:
                            mn = d
                        if d > mx:
                            mx = d
                    level.append(mn + mx)

            q_remove_a = max(b_levels) + 2 < min(a_levels)
            q_remove_b = max(a_levels) + 2 < min(b_levels)
            if q_remove_a and 4 * o_size < lsp0:
                genes_removed.extend(A)
            elif q_remove_b and 4 * o_size < lsp1:
                genes_removed.extend(B)
            else:
                return False, None

        return True, set(genes_removed)

    def _fast_get_orthologs_from_tree(
        iog,
        tree,
        species_tree_rooted,
        GeneToSpecies,
        neighbours,
        q_get_dups=False,
        q_no_recon=False,
        need_orthologs=True,
    ):
        orthologs = []
        duplications = []

        if not q_no_recon:
            tree = res_mod.resolve_tree(tree, GeneToSpecies)

        if not tree._children:
            return set(orthologs), tree, set(), duplications

        tree.name = "n0"
        st_idx = get_species_tree_index(species_tree_rooted)
        sp_to_bit = st_idx.sp_to_bit
        lca_table = st_idx.lca_table
        node_size = st_idx.node_size
        is_dash = GeneToSpecies.__name__ == "gene_to_species_dash"

        # Single iterative preorder + reverse postorder pass
        preorder: list[Any] = []
        stack = [tree]
        while stack:
            n = stack.pop()
            preorder.append(n)
            ch = n._children
            if ch:
                stack.extend(reversed(ch))

        node_masks: dict[int, int] = {}
        leaf_nodes: dict[str, Any] = {}
        # leaves_by_node[id(n)] = list of (gene_name, sp_bit) — built once bottom-up!
        leaves_by_node: dict[int, list[tuple[str, int]]] = {}
        # leaf_parsed[gene_name] = (sp_str, seq_str)
        leaf_parsed: dict[str, tuple[str, str]] = {}

        for n in reversed(preorder):
            ch = n._children
            nid = id(n)
            if not ch:
                g = n.name
                if is_dash:
                    u = g.find("_")
                    sp = g[:u]
                    seq = g[u + 1:]
                else:
                    sp = GeneToSpecies(g)
                    seq = g.split("_", 1)[1]
                b = sp_to_bit[sp]
                node_masks[nid] = b
                leaf_nodes.setdefault(g, n)
                leaf_parsed[g] = (sp, seq)
                leaves_by_node[nid] = [(g, b)]
            else:
                m = 0
                if len(ch) == 2:
                    c0_id, c1_id = id(ch[0]), id(ch[1])
                    m = node_masks[c0_id] | node_masks[c1_id]
                    leaves_by_node[nid] = leaves_by_node[c0_id] + leaves_by_node[c1_id]
                else:
                    lst: list[tuple[str, int]] = []
                    for c in ch:
                        cid = id(c)
                        m |= node_masks[cid]
                        lst.extend(leaves_by_node[cid])
                    leaves_by_node[nid] = lst
                node_masks[nid] = m

        i_node = 1
        suspect_genes: set[str] = set()
        empty_set: set[str] = set()

        for n in preorder:
            ch = n._children
            if not ch:
                continue
            if n._up is not None:
                n.name = f"n{i_node}"
                i_node += 1

            n_ch = len(ch)
            if n_ch == 2:
                c0, c1 = ch[0], ch[1]
                # Fast path: suspect_genes is empty (99%+ of nodes!)
                if not suspect_genes:
                    m0 = node_masks[id(c0)]
                    m1 = node_masks[id(c1)]
                else:
                    # Exact upstream semantics: `sp_sets.species(c).difference(suspect_genes)`
                    # Note: upstream `suspect_genes` contains gene names (`sp_seq`), while
                    # `sp_sets.species(c)` contains species IDs (`sp`), so `.difference(suspect_genes)`
                    # never removes a species unless a gene name equals a species ID (impossible for `sp_seq`).
                    m0 = node_masks[id(c0)]
                    m1 = node_masks[id(c1)]

                overlap_mask = m0 & m1
                sp_present = m0 | m1
                st_node = lca_table[(sp_present & -sp_present).bit_length() - 1][sp_present.bit_length() - 1]
                n.sp_node = st_node.name
                n.features.add("sp_node")

                if overlap_mask:
                    q_resolved, misplaced = _fast_resolve_overlap(
                        overlap_mask, m0, m1, ch, st_idx, neighbours,
                        node_masks, leaves_by_node, leaf_nodes,
                    )
                    if misplaced:
                        for g in misplaced:
                            ln = leaf_nodes[g]
                            ln.X = True
                            ln.features.add("X")
                    else:
                        misplaced = empty_set
                else:
                    q_resolved = False
                    misplaced = empty_set

                dup = bool(overlap_mask) and not q_resolved
                n.dup = dup
                n.features.add("dup")

                if dup:
                    n.dup_type = "species_overlap_duplication"
                    n.features.add("dup_type")
                    if q_get_dups:
                        duplications.append((
                            st_node.name,
                            n.name,
                            float(overlap_mask.bit_count()) / node_size[id(st_node)],
                            [g for g, _ in leaves_by_node[id(c0)]],
                            [g for g, _ in leaves_by_node[id(c1)]],
                        ))
                else:
                    n.dup_type = "speciation"
                    n.features.add("dup_type")
                    if need_orthologs:
                        d0: dict[str, list[str]] = defaultdict(list)
                        d1: dict[str, list[str]] = defaultdict(list)
                        ds0: dict[str, list[str]] = defaultdict(list)
                        ds1: dict[str, list[str]] = defaultdict(list)
                        if not suspect_genes and not misplaced:
                            for g, _ in leaves_by_node[id(c0)]:
                                sp, seq = leaf_parsed[g]
                                d0[sp].append(seq)
                            for g, _ in leaves_by_node[id(c1)]:
                                sp, seq = leaf_parsed[g]
                                d1[sp].append(seq)
                        else:
                            for g, _ in leaves_by_node[id(c0)]:
                                if g in misplaced:
                                    continue
                                sp, seq = leaf_parsed[g]
                                (ds0 if g in suspect_genes else d0)[sp].append(seq)
                            for g, _ in leaves_by_node[id(c1)]:
                                if g in misplaced:
                                    continue
                                sp, seq = leaf_parsed[g]
                                (ds1 if g in suspect_genes else d1)[sp].append(seq)
                        orthologs.append((d0, d1, ds0, ds1))
                    if misplaced:
                        suspect_genes.update(misplaced)

            elif n_ch > 2:
                all_m = node_masks[id(n)]
                st_node = lca_table[(all_m & -all_m).bit_length() - 1][all_m.bit_length() - 1]
                n.sp_node = st_node.name
                n.features.add("sp_node")
                if all_m.bit_count() == 1:
                    if q_get_dups:
                        duplications.append((st_node.name, n.name, 1.0, [g for g, _ in leaves_by_node[id(n)]], []))
                    n.dup = True
                    n.features.add("dup")
                else:
                    all_dup = True
                    c_masks = [node_masks[id(c)] for c in ch]
                    for idx0 in range(n_ch):
                        m_a = c_masks[idx0]
                        c_a = ch[idx0]
                        for idx1 in range(idx0 + 1, n_ch):
                            if not (m_a & c_masks[idx1]):
                                all_dup = False
                                if need_orthologs:
                                    d0 = defaultdict(list)
                                    d1 = defaultdict(list)
                                    ds0 = defaultdict(list)
                                    ds1 = defaultdict(list)
                                    for g, _ in leaves_by_node[id(c_a)]:
                                        sp, seq = leaf_parsed[g]
                                        (ds0 if g in suspect_genes else d0)[sp].append(seq)
                                    for g, _ in leaves_by_node[id(ch[idx1])]:
                                        sp, seq = leaf_parsed[g]
                                        (ds1 if g in suspect_genes else d1)[sp].append(seq)
                                    orthologs.append((d0, d1, ds0, ds1))
                    if all_dup and q_get_dups:
                        duplications.append((st_node.name, n.name, 1.0, [g for g, _ in leaves_by_node[id(n)]], []))
                    n.dup = all_dup
                    n.features.add("dup")

        return orthologs, tree, suspect_genes, duplications

    def _fast_get_lines_for_ortholog_files(
        orthologs_alltrees,
        species_dict,
        i_species_to_use,
        sequence_dict,
        q_contains_suspect_orthologs,
        ortholog_lines,
        ortholog_sus_lines,
        pair_counts=None,
        other_names=None,
        _cached_meta=None,
    ):
        nsp = len(i_species_to_use)
        n_ortho = stats_mod.NOrthoSp(nsp) if pair_counts is None else None
        if _cached_meta is not None:
            sp_to_i, sp_label_tab = _cached_meta
        else:
            sp_to_i = {str(sp): i for i, sp in enumerate(i_species_to_use)}
            sp_label_tab = [species_dict[str(sp)] + "\t" for sp in i_species_to_use]

        ortholog_parts: list[list[str]] = [[] for _ in range(nsp)]
        sus_parts: list[list[str]] = [[] for _ in range(nsp)] if q_contains_suspect_orthologs else None
        getrow = file_io.unquoted_line
        seq_dict = sequence_dict

        for iog, orthologs_onetree in orthologs_alltrees:
            og = "OG%07d" % iog
            og_tab = og + "\t"
            for leaves_l, leaves_r, leaves_l_sus, leaves_r_sus in orthologs_onetree:
                if leaves_l and leaves_r:
                    # Pre-format each species ONCE instead of once per partner species! (10x-25x fewer sorts!)
                    fmt_l = []
                    for sp_l, genes_l in leaves_l.items():
                        if not genes_l:
                            continue
                        sp_s = str(sp_l)
                        i_l = sp_to_i[sp_s]
                        if len(genes_l) == 1:
                            txt = seq_dict[f"{sp_s}_{genes_l[0]}"]
                        else:
                            txt = ", ".join(sorted(seq_dict[f"{sp_s}_{g}"] for g in genes_l))
                        fmt_l.append((i_l, len(genes_l), txt))

                    fmt_r = []
                    for sp_r, genes_r in leaves_r.items():
                        if not genes_r:
                            continue
                        sp_s = str(sp_r)
                        i_r = sp_to_i[sp_s]
                        if len(genes_r) == 1:
                            txt = seq_dict[f"{sp_s}_{genes_r[0]}"]
                        else:
                            txt = ", ".join(sorted(seq_dict[f"{sp_s}_{g}"] for g in genes_r))
                        fmt_r.append((i_r, len(genes_r), txt))

                    if len(fmt_l) > 1:
                        fmt_l.sort()
                    if len(fmt_r) > 1:
                        fmt_r.sort()

                    if pair_counts is not None:
                        pc_append = pair_counts.append
                        for i_l, n_l, text_l in fmt_l:
                            pl = ortholog_parts[i_l]
                            lbl_l = sp_label_tab[i_l]
                            pl_append = pl.append
                            for i_r, n_r, text_r in fmt_r:
                                if i_l == i_r:
                                    continue
                                pl_append(f"{og_tab}{sp_label_tab[i_r]}{text_l}\t{text_r}\n")
                                ortholog_parts[i_r].append(f"{og_tab}{lbl_l}{text_r}\t{text_l}\n")
                                pc_append((i_l, i_r, n_l, n_r))
                    else:
                        add_pair = n_ortho.add_pair
                        for i_l, n_l, text_l in fmt_l:
                            pl = ortholog_parts[i_l]
                            lbl_l = sp_label_tab[i_l]
                            pl_append = pl.append
                            for i_r, n_r, text_r in fmt_r:
                                if i_l == i_r:
                                    continue
                                pl_append(f"{og_tab}{sp_label_tab[i_r]}{text_l}\t{text_r}\n")
                                ortholog_parts[i_r].append(f"{og_tab}{lbl_l}{text_r}\t{text_l}\n")
                                add_pair(i_l, i_r, n_l, n_r)

                if not q_contains_suspect_orthologs:
                    continue

                leaves_sus = (leaves_l_sus, leaves_r_sus)
                leaves_norm = (leaves_l, leaves_r)
                for i_pair in range(2):
                    leaves_sus0 = leaves_sus[i_pair]
                    if not leaves_sus0:
                        continue
                    leaves_sus1 = leaves_sus[1 - i_pair]
                    leaves_norm1 = leaves_norm[1 - i_pair]
                    partner_species = dict.fromkeys(list(leaves_norm1.keys()) + list(leaves_sus1.keys()))
                    for sp0 in sorted(leaves_sus0.keys(), key=lambda sp: sp_to_i[str(sp)]):
                        genes0 = leaves_sus0[sp0]
                        if not genes0:
                            continue
                        sp0_s = str(sp0)
                        i_l = sp_to_i[sp0_s]
                        text_l = ", ".join(sorted(seq_dict[f"{sp0_s}_{g}"] for g in genes0))
                        other_l = (
                            text_l if other_names is None
                            else ", ".join(sorted(other_names[f"{sp0_s}_{g}"] for g in genes0))
                        )
                        for sp1 in sorted(partner_species.keys(), key=lambda sp: sp_to_i[str(sp)]):
                            sp1_s = str(sp1)
                            if sp0_s == sp1_s:
                                continue
                            genes1 = list(leaves_norm1.get(sp1, [])) + list(leaves_sus1.get(sp1, []))
                            if not genes1:
                                continue
                            i_r = sp_to_i[sp1_s]
                            text_r = ", ".join(sorted(seq_dict[f"{sp1_s}_{g}"] for g in genes1))
                            other_r = (
                                text_r if other_names is None
                                else ", ".join(sorted(other_names[f"{sp1_s}_{g}"] for g in genes1))
                            )
                            sus_parts[i_l].append(getrow((og, text_l, other_r)))
                            sus_parts[i_r].append(getrow((og, text_r, other_l)))

        for i in range(nsp):
            parts = ortholog_parts[i]
            if parts:
                if len(parts) > 1:
                    parts.sort()
                joined = "".join(parts)
                if not ortholog_lines[i]:
                    ortholog_lines[i] = _PreSortedStr(joined)
                else:
                    ortholog_lines[i] += joined
        if sus_parts is not None:
            for i in range(nsp):
                parts = sus_parts[i]
                if parts:
                    if len(parts) > 1:
                        parts.sort()
                    joined = "".join(parts)
                    if not ortholog_sus_lines[i]:
                        ortholog_sus_lines[i] = _PreSortedStr(joined)
                    else:
                        ortholog_sus_lines[i] += joined

        return n_ortho

    # Patch TreeAnalyser.analyse_tree to skip 100% dead ortholog/duplication formatting in Pass 1
    def _fast_analyse_tree(self, iog, n_ortho_acc=None):
        og_name = "OG%07d" % iog
        n_species = self.nspecies
        need_orthologs = not self.write_hog_tree

        try:
            if self.write_hog_tree:
                tree_file = file_handler.handler.get_ogs_tree_fn(iog)
            else:
                tree_file = file_handler.handler.get_resolved_tree_id_dir() + "OG%07d.txt" % iog

            if not os.path.exists(tree_file):
                return None

            rooted_tree_ids, q_have_support = root_mod.check_and_root_tree(
                tree_file,
                self.species_tree_rooted_labelled,
                self.GeneToSpecies,
            )
            if rooted_tree_ids is None:
                return None

            orthologs, recon_tree, suspect_genes, dups = _fast_get_orthologs_from_tree(
                iog,
                rooted_tree_ids,
                self.species_tree_rooted_labelled,
                self.GeneToSpecies,
                self.neighbours,
                q_get_dups=need_orthologs,
                q_no_recon=self.q_no_recon,
                need_orthologs=need_orthologs,
            )

            ortholog_lines = ["" for _ in range(n_species)]
            ortholog_sus_lines = ["" for _ in range(n_species)]

            if need_orthologs:
                meta = getattr(self, "_az_line_meta", None)
                if meta is None:
                    sp_to_i = {str(sp): i for i, sp in enumerate(self.species_to_use)}
                    sp_label_tab = [self.species_dict[str(sp)] + "\t" for sp in self.species_to_use]
                    meta = (sp_to_i, sp_label_tab)
                    self._az_line_meta = meta
                pair_counts = [] if n_ortho_acc is not None else None
                n_orthologs_sp_pair = _fast_get_lines_for_ortholog_files(
                    [(iog, orthologs)],
                    self.species_dict,
                    self.species_to_use,
                    self.sequence_dict,
                    len(suspect_genes) > 0,
                    ortholog_lines,
                    ortholog_sus_lines,
                    pair_counts=pair_counts,
                    other_names=self.other_names,
                    _cached_meta=meta,
                )
            else:
                pair_counts = None
                n_orthologs_sp_pair = None

            cached_hogs = ta_mod.get_hogs_from_tree(
                iog,
                recon_tree,
                self.hog_writer,
                self.q_split_paralogous_clades,
            )

            self.write_resolved_tree(recon_tree, iog)

            if need_orthologs and n_ortho_acc is not None and pair_counts:
                add_pair = n_ortho_acc.add_pair
                for counts in pair_counts:
                    add_pair(*counts)

            return {
                "iog": iog,
                "n_orthologs": n_orthologs_sp_pair,
                "olog_lines": ortholog_lines,
                "olog_sus_lines": ortholog_sus_lines,
                "duplications": dups,
                "suspect_genes": suspect_genes,
                "cached_hogs": cached_hogs,
            }

        except parallel_task_manager.WorkerError:
            raise
        except Exception as e:
            print(str(e))
            print("WARNING: Unknown error analysing tree %s" % og_name)
            return {
                "iog": iog,
                "n_orthologs": (stats_mod.NOrthoSp(n_species) if n_ortho_acc is None else None),
                "olog_lines": ["" for _ in range(n_species)],
                "olog_sus_lines": ["" for _ in range(n_species)],
                "duplications": [],
                "suspect_genes": set(),
                "cached_hogs": [],
            }

    bind(ta_mod, "get_orthologs_from_tree", _fast_get_orthologs_from_tree)
    bind(ta_mod, "get_lines_for_ortholog_files", _fast_get_lines_for_ortholog_files)
    bind(ta_mod.TreeAnalyser, "analyse_tree", _fast_analyse_tree)
    bind(rec_mod, "get_lines_for_ortholog_files", _fast_get_lines_for_ortholog_files)


# ---------------------------------------------------------------------------
# 6. Bitmask `HogWriter` (`hog_writer.py`)
# ---------------------------------------------------------------------------

def _patch_hog_writer(bind) -> None:
    from orthofinder.orthology import hog_writer as hw_mod
    from orthofinder.orthology import tree_analyser as ta_mod

    HogWriter = hw_mod.HogWriter
    _orig_index = HogWriter._index_species_tree

    def _fast_index_species_tree(self, sp_tree):
        _orig_index(self, sp_tree)
        # Build internal-node bitmask tables for O(1) HOG propagation
        int_names: list[str] = []
        int_name_to_idx: dict[str, int] = {}
        order = list(sp_tree.traverse("preorder"))
        for n in order:
            if n._children:
                idx = len(int_names)
                int_names.append(n.name)
                int_name_to_idx[n.name] = idx

        m_int = len(int_names)
        int_children: list[tuple[int, ...]] = [() for _ in range(m_int)]
        subtree_int_mask: list[int] = [0] * m_int
        for n in reversed(order):
            if n._children:
                idx = int_name_to_idx[n.name]
                ch_idxs = tuple(int_name_to_idx[c.name] for c in n._children if c._children)
                int_children[idx] = ch_idxs
                sm = 1 << idx
                for ci in ch_idxs:
                    sm |= subtree_int_mask[ci]
                subtree_int_mask[idx] = sm

        above_mask: dict[str, int] = {}
        for name, anc_set in self.above_nodes.items():
            am = 0
            for a in anc_set:
                ai = int_name_to_idx.get(a)
                if ai is not None:
                    am |= 1 << ai
            above_mask[name] = am

        # Writable mask: which internal nodes actually produce file output!
        writable_mask = 0
        for idx, name in enumerate(int_names):
            q_names = not self.write_output or name in self.hog_paths
            q_ids = name == "N0" and (not self.write_output or "N0.ids" in self.hog_paths)
            if q_names or q_ids:
                writable_mask |= 1 << idx

        # Species-below bitmask (indexed by column index 0..nsp-1) for each internal node
        sp_to_col = self.i_sp_to_index
        sp_below_cols: list[tuple[int, ...]] = []
        for idx, name in enumerate(int_names):
            lo, hi = self.tin[name], self.tout[name]
            cols = []
            for isp_str in self.i_sps:
                t_val = self.tin.get(isp_str)
                if t_val is not None and lo < t_val < hi:
                    cols.append(int(isp_str))
            sp_below_cols.append(tuple(cols))

        self._az_int_names = int_names
        self._az_int_to_idx = int_name_to_idx
        self._az_int_children = int_children
        self._az_subtree_int_mask = subtree_int_mask
        self._az_above_mask = above_mask
        self._az_writable_mask = writable_mask
        self._az_sp_below_isps = sp_below_cols

    def _fast_get_hogs_from_tree(iog, tree, hog_writer, q_split_paralogous_clades):
        og_name = "OG%07d" % iog
        int_to_idx = hog_writer._az_int_to_idx
        int_names = hog_writer._az_int_names
        int_children = hog_writer._az_int_children
        subtree_int_mask = hog_writer._az_subtree_int_mask
        above_mask = hog_writer._az_above_mask
        writable_mask = hog_writer._az_writable_mask
        sp_below_isps = hog_writer._az_sp_below_isps
        i_sp_to_index = hog_writer.i_sp_to_index
        nsp = len(hog_writer.i_sps)
        write_output = hog_writer.write_output
        hog_paths = hog_writer.hog_paths
        seq_ids = hog_writer.seq_ids
        get_evid = hog_writer.get_evidenced_dup_level

        # Single iterative preorder + reverse postorder
        preorder: list[Any] = []
        stack = [tree]
        while stack:
            n = stack.pop()
            preorder.append(n)
            ch = n._children
            if ch:
                stack.extend(reversed(ch))

        # Pass A (postorder): mark_dups_below using int bitmask!
        dups_below_mask: dict[int, int] = {}
        for n in reversed(preorder):
            ch = n._children
            if not ch:
                nm = n.name
                n.sp_node = nm[:nm.find("_")]
                continue

            q_dup_evidenced = False
            if getattr(n, "dup", False):
                mrcas = [
                    (c.name[:c.name.find("_")] if not c._children else c.sp_node)
                    for c in ch
                ]
                if len(mrcas) == 2 and mrcas[0] == mrcas[1]:
                    n.dup_level = mrcas[0]
                    q_dup_evidenced = True
                elif len(mrcas) > 1 and len(set(mrcas)) == 1:
                    n.dup_level = mrcas[0]
                    q_dup_evidenced = True
                else:
                    lvl = get_evid(mrcas)
                    if lvl is None:
                        n.dup = False
                    else:
                        n.dup_level = lvl
                        q_dup_evidenced = True

            dm = 0
            for c in ch:
                if c._children:
                    dm |= dups_below_mask[id(c)]
            if getattr(n, "dup", False) and q_dup_evidenced:
                dl_idx = int_to_idx.get(n.dup_level)
                if dl_idx is not None:
                    dm |= 1 << dl_idx
            dups_below_mask[id(n)] = dm

        # Pass B (preorder): write_clade_v2 using int bitmasks!
        done_mask_map: dict[int, int] = {}
        cached_hogs: list[tuple[str, list[str]]] = []
        # Lazy bottom-up descendant genes cache only if any node actually writes!
        desc_genes_cache: dict[int, dict[int, list[str]]] | None = None

        def _get_desc_genes(node):
            nonlocal desc_genes_cache
            if desc_genes_cache is None:
                # Build once bottom-up for the whole tree in O(N)!
                desc_genes_cache = {}
                for nd in reversed(preorder):
                    chs = nd._children
                    if not chs:
                        if "X" in nd.features:
                            desc_genes_cache[id(nd)] = {}
                        else:
                            nm = nd.name
                            desc_genes_cache[id(nd)] = {int(nm[:nm.find("_")]): [nm]}
                    else:
                        merged: dict[int, list[str]] = {}
                        for c in chs:
                            cd = desc_genes_cache[id(c)]
                            for sp_i, glist in cd.items():
                                prev = merged.get(sp_i)
                                if prev is None:
                                    merged[sp_i] = list(glist)
                                else:
                                    prev.extend(glist)
                        desc_genes_cache[id(nd)] = merged
            return desc_genes_cache[id(node)]

        for n in preorder:
            ch = n._children
            if not ch:
                continue

            sp_node_name = n.sp_node
            if (
                q_split_paralogous_clades
                and getattr(n, "dup", False)
                and len(ch) == 2
                and ch[0].sp_node == ch[1].sp_node
            ):
                hm = 0 if sp_node_name.startswith("N") else above_mask[sp_node_name]
            else:
                hm = above_mask[sp_node_name]

            dm = dups_below_mask[id(n)]
            sp_idx = int_to_idx.get(sp_node_name)
            if sp_idx is not None and not ((dm >> sp_idx) & 1):
                if (dm & subtree_int_mask[sp_idx]) == 0:
                    hm |= subtree_int_mask[sp_idx]
                else:
                    s_stk = [sp_idx]
                    while s_stk:
                        u = s_stk.pop()
                        hm |= 1 << u
                        for ci in int_children[u]:
                            if not ((dm >> ci) & 1):
                                s_stk.append(ci)

            if n._up is not None:
                p_done = done_mask_map[id(n._up)]
                hm &= ~p_done
                done_mask_map[id(n)] = p_done | hm
            else:
                done_mask_map[id(n)] = hm

            emit_mask = hm & writable_mask
            if not emit_mask:
                continue

            g_per_sp = _get_desc_genes(n)
            if not g_per_sp:
                continue

            # Format each species' gene list once per emitting gene-tree node
            joined_ids = {sp_i: ", ".join(gl) for sp_i, gl in g_per_sp.items()}
            joined_names: dict[int, str] | None = None

            em = emit_mask
            while em:
                low = em & -em
                em ^= low
                h_idx = low.bit_length() - 1
                h = int_names[h_idx]
                q_names = not write_output or h in hog_paths
                q_ids = h == "N0" and (not write_output or "N0.ids" in hog_paths)
                if not (q_names or q_ids):
                    continue

                if q_names and joined_names is None:
                    joined_names = {
                        sp_i: (seq_ids[gl[0]] if len(gl) == 1 else ", ".join(sorted(seq_ids[g] for g in gl)))
                        for sp_i, gl in g_per_sp.items()
                    }

                q_empty = True
                row_ids = [""] * nsp if q_ids else None
                row_names = [""] * nsp if q_names else None
                for isp in sp_below_isps[h_idx]:
                    if isp in joined_ids:
                        col = i_sp_to_index[isp]
                        if q_ids:
                            row_ids[col] = joined_ids[isp]
                        if q_names:
                            row_names[col] = joined_names[isp]
                        q_empty = False
                if not q_empty:
                    if q_names:
                        cached_hogs.append((h, [og_name, n.name] + row_names))
                    if q_ids:
                        cached_hogs.append(("N0.ids", [og_name, n.name] + row_ids))

        return cached_hogs

    bind(HogWriter, "_index_species_tree", _fast_index_species_tree)
    bind(ta_mod, "get_hogs_from_tree", _fast_get_hogs_from_tree)

    # Fast lock-free write_cached_hogs when lock_hogs is None (avoids mp.Lock + BufferedFile per row!)
    def _fast_write_cached_hogs(self, cached_hogs, lock_hogs=None):
        if not self.write_output or not cached_hogs:
            return
        d = defaultdict(list)
        for h, row in cached_hogs:
            d[h].append(row)
        if lock_hogs is not None:
            lock_hogs.acquire()
        try:
            n0_ids = []
            i_hog = self.i_hog
            hog_paths = self.hog_paths
            fc_write = self.file_cache.write
            for h in sorted(d, key=lambda name: name == "N0.ids"):
                hog_rows = d[h]
                path = hog_paths.get(h)
                if path is None and h != "N0":
                    continue
                same_ids = h == "N0.ids" and len(hog_rows) == len(n0_ids)
                level = "N0" if h == "N0.ids" else h
                out_lines: list[str] = []
                cur_idx = i_hog[level]
                for i, r in enumerate(hog_rows):
                    if same_ids:
                        hog_id = n0_ids[i]
                    else:
                        hog_id = "%s.HOG%07d" % (level, cur_idx)
                        cur_idx += 1
                        if h == "N0":
                            n0_ids.append(hog_id)
                    if path is not None:
                        out_lines.append(hog_id + "\t" + "\t".join(r) + "\n")
                if not same_ids:
                    i_hog[level] = cur_idx
                if path is not None and out_lines:
                    fc_write(path, "".join(out_lines))
        finally:
            if lock_hogs is not None:
                lock_hogs.release()

    bind(HogWriter, "write_cached_hogs", _fast_write_cached_hogs)


# ---------------------------------------------------------------------------
# 7. Fast Writers, Convert/FASTA, Pure-Python Pruner & Native C99 Batch Dispatch
# ---------------------------------------------------------------------------

def _prune_write_newick_py(sub_root, keep_cnt: dict[int, int]) -> str:
    """Write format=5 Newick matching ete4.Tree.prune(preserve_branch_length=True) exactly."""
    out: list[str] = []
    total_kept = keep_cnt[id(sub_root)]

    def _is_kept(v) -> bool:
        if v is sub_root:
            return True
        ch = v._children
        if not ch:
            return keep_cnt.get(id(v), 0) > 0
        kc = keep_cnt.get(id(v), 0)
        if kc <= 1 or kc == total_kept:
            return False
        kept_ch = 0
        for c in ch:
            if keep_cnt.get(id(c), 0) > 0:
                kept_ch += 1
                if kept_ch >= 2:
                    return True
        return False

    def _emit_eff_children(v, retained_parent, first_box: list[bool]) -> None:
        ch = v._children
        for c in ch:
            if keep_cnt.get(id(c), 0) > 0 and _is_kept(c):
                if not first_box[0]:
                    out.append(",")
                first_box[0] = False
                distance = c._dist
                p = v
                while p is not retained_parent and keep_cnt[id(p)] < total_kept:
                    distance += p._dist
                    p = p._up
                _emit_node(c, distance)
        for c in ch:
            kc = keep_cnt.get(id(c), 0)
            if kc > 0 and not _is_kept(c):
                _emit_eff_children(c, retained_parent, first_box)

    def _emit_node(v, distance: float) -> None:
        if not v._children:
            out.append(f"{v.name}:{distance:g}")
            return
        out.append("(")
        _emit_eff_children(v, v, [True])
        out.append(")")
        if v is not sub_root:
            out.append(f":{distance:g}")

    _emit_node(sub_root, 0.0)
    out.append(";")
    return "".join(out)


def _patch_writers_and_convert(bind) -> None:
    import gzip
    from concurrent.futures import ThreadPoolExecutor
    from orthofinder.gene_tree import msa_trees as mt_mod
    from orthofinder.hog_orthogroups import convert as conv_mod
    from orthofinder.orthology import ortholog_writers as ow_mod
    from orthofinder.utils import file_handler, file_io, util

    bind(file_io, "GZIP_LEVEL", 1)

    # 1. O(1) sorted_lines bypass for _PreSortedStr
    _orig_sorted_lines = ow_mod.sorted_lines

    def _fast_sorted_lines(text):
        if type(text) is _PreSortedStr:
            return text
        return _orig_sorted_lines(text)

    bind(ow_mod, "sorted_lines", _fast_sorted_lines)

    # 2. Precompute ortholog/xenolog paths on ParentOutputWriter
    ParentOutputWriter = ow_mod.ParentOutputWriter
    _orig_pow_init = ParentOutputWriter.__init__

    def _fast_pow_init(self, *args, **kwargs):
        _orig_pow_init(self, *args, **kwargs)
        self._az_olog_paths = [
            os.path.join(self.d_results_orthologs, "%s.tsv" % self.species_dict[str(sp)])
            if self.d_results_orthologs is not None else None
            for sp in self.species_to_use
        ]
        self._az_xeno_paths = [
            os.path.join(self.putative_xenolog_dir, "%s.tsv" % self.species_dict[str(sp)])
            if self.putative_xenolog_dir is not None else None
            for sp in self.species_to_use
        ]

    def _fast_ortholog_path(self, i):
        return self._az_olog_paths[i]

    def _fast_xenolog_path(self, i):
        return self._az_xeno_paths[i]

    bind(ParentOutputWriter, "__init__", _fast_pow_init)
    bind(ParentOutputWriter, "ortholog_path", _fast_ortholog_path)
    bind(ParentOutputWriter, "xenolog_path", _fast_xenolog_path)

    # 3. Parallel GzipBuffers.close() when multi-threaded (zlib releases GIL!)
    GzipBuffers = ow_mod.GzipBuffers
    _orig_gz_close = GzipBuffers.close

    def _fast_gz_close(self):
        if not self.compress or _ACTIVE_GZIP_THREADS <= 1 or len(self.buffers) < 4:
            return _orig_gz_close(self)
        items = []
        for path in list(self.buffers):
            text = "".join(self.buffers.pop(path))
            self.total -= self.sizes.pop(path)
            first = path not in self.written
            if first and path in self.headers:
                text = self.headers[path] + text
            elif not text:
                continue
            mode = "wb" if first and path in self.headers else "ab"
            items.append((path, mode, text))
            self.written.add(path)
        if not items:
            return
        enc = file_io.ENCODING
        lvl = file_io.GZIP_LEVEL

        def _compress_and_write(item):
            path, mode, text = item
            data = gzip.compress(text.encode(enc), compresslevel=lvl, mtime=0)
            with open(path, mode) as outf:
                outf.write(data)

        n_workers = min(_ACTIVE_GZIP_THREADS, len(items), 8)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for _ in pool.map(_compress_and_write, items):
                pass

    bind(GzipBuffers, "close", _fast_gz_close)

    # 4. Fast HogOrthogroupFiles.create_ogs and create_orthogroup_table (buffered, zero csv.writer/devnull overhead)
    def _fast_create_ogs(predicted_ogs, output_filename, id_dict, prefixes=None):
        get_name = id_dict.get
        lines: list[str] = []
        if prefixes is None:
            for i_og, og in enumerate(predicted_ogs):
                acc = []
                for seq in og:
                    nm = get_name(seq)
                    if nm is not None:
                        acc.append(nm)
                if len(acc) > 1:
                    acc.sort()
                lines.append("OG%07d: %s\n" % (i_og, " ".join(acc)))
        else:
            for i_og, og in enumerate(predicted_ogs):
                acc = []
                for seq in og:
                    nm = get_name(seq)
                    if nm is not None:
                        acc.append(prefixes[seq.partition("_")[0]] + nm)
                if len(acc) > 1:
                    acc.sort()
                lines.append("OG%07d: %s\n" % (i_og, " ".join(acc)))
        with open(output_filename, "w", encoding="utf-8", newline="\n") as output_file:
            output_file.write("".join(lines))

    def _fast_create_orthogroup_table(
        ogs, id_to_name_dict, species_names_dict, species_to_use, results_base_filename, write_ids=True
    ):
        output_filename = results_base_filename + ".tsv"
        output_filename_counts = results_base_filename + ".GeneCount.tsv"
        single_gene_filename = results_base_filename + "_UnassignedGenes.tsv"
        orthogroups_id_fn = file_handler.handler.ogs_id_fn(fixed=True) if write_ids else None

        col_map = {str(sp): i for i, sp in enumerate(species_to_use)}
        n_cols = len(species_to_use)
        header_cols = ["Orthogroup"] + [species_names_dict[sp] for sp in species_to_use]
        header_line = "\t".join(header_cols) + "\n"
        counts_header = "\t".join(header_cols + ["Total"]) + "\n"

        out_lines = [header_line]
        single_lines = [header_line]
        count_lines = [counts_header]
        id_lines = [header_line] if write_ids else None

        # Ensure GeneNameTable flat dict is warmed once
        if ogs:
            for g0 in ogs[0]:
                _ = id_to_name_dict[g0]
                break
        from orthofinder.utils import gene_ids as _gids
        flat_cache = getattr(_gids, "_az_gnt_flat_cache", None)
        fast_map = flat_cache.get(id(id_to_name_dict)) if flat_cache is not None else None
        lookup = fast_map if isinstance(fast_map, dict) else id_to_name_dict

        empty_tabs_prefix = ["\t" * k for k in range(n_cols + 1)]
        zeros_row = ["0"] * n_cols

        for i_og, og in enumerate(ogs):
            og_name = "OG%07d" % i_og
            if len(og) == 1:
                seq = next(iter(og))
                col = col_map[seq.partition("_")[0]]
                nm = lookup[seq]
                single_lines.append(
                    f"{og_name}{empty_tabs_prefix[col + 1]}{nm}{empty_tabs_prefix[n_cols - 1 - col]}\n"
                )
            else:
                names_by_col: dict[int, list[str]] = {}
                ids_by_col: dict[int, list[str]] | None = {} if write_ids else None
                for seq in og:
                    col = col_map[seq.partition("_")[0]]
                    nm = lookup[seq]
                    lst = names_by_col.get(col)
                    if lst is None:
                        names_by_col[col] = [nm]
                        if write_ids:
                            ids_by_col[col] = [seq]
                    else:
                        lst.append(nm)
                        if write_ids:
                            ids_by_col[col].append(seq)
                name_cells = [""] * n_cols
                cnt_cells = zeros_row.copy()
                tot = 0
                if write_ids:
                    id_cells = [""] * n_cols
                    for col, nlist in names_by_col.items():
                        if len(nlist) > 1:
                            nlist.sort()
                            name_cells[col] = ", ".join(nlist)
                        else:
                            name_cells[col] = nlist[0]
                        ilist = ids_by_col[col]
                        if len(ilist) > 1:
                            ilist.sort()
                            id_cells[col] = ", ".join(ilist)
                        else:
                            id_cells[col] = ilist[0]
                        c = len(nlist)
                        cnt_cells[col] = str(c)
                        tot += c
                    id_lines.append(og_name + "\t" + "\t".join(id_cells) + "\n")
                else:
                    for col, nlist in names_by_col.items():
                        if len(nlist) > 1:
                            nlist.sort()
                            name_cells[col] = ", ".join(nlist)
                        else:
                            name_cells[col] = nlist[0]
                        c = len(nlist)
                        cnt_cells[col] = str(c)
                        tot += c
                out_lines.append(og_name + "\t" + "\t".join(name_cells) + "\n")
                count_lines.append(og_name + "\t" + "\t".join(cnt_cells) + "\t" + str(tot) + "\n")

        with open(output_filename, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(out_lines))
        with open(single_gene_filename, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(single_lines))
        with open(output_filename_counts, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(count_lines))
        if write_ids and orthogroups_id_fn is not None:
            with open(orthogroups_id_fn, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("".join(id_lines))

    bind(conv_mod.HogOrthogroupFiles, "create_ogs", staticmethod(_fast_create_ogs))
    bind(conv_mod.HogOrthogroupFiles, "create_orthogroup_table", staticmethod(_fast_create_orthogroup_table))

    # 5. Fast msa_trees._write_orthogroup_files (direct flat dict lookup when available)
    _orig_write_og_files = mt_mod._write_orthogroup_files

    def _fast_write_orthogroup_files(found_by_og, orthogroups, names, q_report_missing):
        if names is None or q_report_missing:
            return _orig_write_og_files(found_by_og, orthogroups, names, q_report_missing)
        # Warm flat cache if GeneNameTable
        from orthofinder.utils import gene_ids as _gids
        flat_cache = getattr(_gids, "_az_gnt_flat_cache", None)
        if isinstance(names, _gids.GeneNameTable) and flat_cache is not None:
            if id(names) not in flat_cache:
                for _, _, genes in orthogroups:
                    if genes:
                        _ = names["%d_%d" % genes[0]]
                        break
            fm = flat_cache.get(id(names))
            lookup = fm if isinstance(fm, dict) else names
        else:
            lookup = names
        for k, filename, genes in orthogroups:
            found = found_by_og.get(k)
            if not found:
                with open(filename, "w", encoding="utf-8", newline="\n") as out_file:
                    pass
                continue
            parts: list[str] = []
            for sp, seq in sorted(genes):
                text = found.get((sp, seq))
                if text is not None:
                    parts.append(f">{lookup[f'{sp}_{seq}']}\n")
                    parts.append(text)
            with open(filename, "w", encoding="utf-8", newline="\n") as out_file:
                out_file.write("".join(parts))
        return []

    bind(mt_mod, "_write_orthogroup_files", _fast_write_orthogroup_files)

    # 6. Fast msa_trees.write_orthogroup_fasta_files -> C99 (+ OpenMP) batch (avoids spawn ProcessPoolExecutor!)
    _orig_write_og_fasta = mt_mod.write_orthogroup_fasta_files

    def _fast_write_orthogroup_fasta_files(
        fasta_file_dir_list, species_to_use, ogs, filename_of, names=None,
        q_report_missing=True, buffer_bytes=None, tmp_dir=None, n_processes=1
    ):
        if not q_report_missing:
            todo = [i for i in range(len(ogs)) if not os.path.exists(filename_of(i))]
            if not todo:
                return
            files = mt_mod._species_fasta_files(fasta_file_dir_list, species_to_use)
            from .native_bridge import run_write_og_fastas_native
            if run_write_og_fastas_native(files, todo, ogs, filename_of, names, n_processes):
                return
        return _orig_write_og_fasta(
            fasta_file_dir_list, species_to_use, ogs, filename_of, names=names,
            q_report_missing=q_report_missing, buffer_bytes=buffer_bytes,
            tmp_dir=tmp_dir, n_processes=n_processes,
        )

    bind(mt_mod, "write_orthogroup_fasta_files", _fast_write_orthogroup_fasta_files)


_LEAF_PATTERN = re.compile(r"(?:^|[(,])([^():,;]+):")


def _write_alignment(name, leaves, sequences, align_dir, min_seq, id_dict):
    from orthofinder.hog_orthogroups import update_trees
    if sequences:
        trimmed = update_trees.trim_gap_columns(
            {g: sequences[g] for g in sorted(set(leaves)) if g in sequences})
        if len(trimmed) >= min_seq and align_dir is not None:
            update_trees.write_fasta(align_dir, name, trimmed, id_dict)


def _align_group(item, fasta_file_index, align_dir, min_seq, id_dict):
    from orthofinder.hog_orthogroups import update_trees
    unique_og, requests = item
    sequences = update_trees.read_fasta_file(unique_og, fasta_file_index)
    for name, path in requests:
        with open(path, encoding="utf-8") as tree:
            leaves = _LEAF_PATTERN.findall(tree.read())
        _write_alignment(name, leaves, sequences, align_dir, min_seq, id_dict)


def _init_alignment_worker(*context):
    # Only child processes retain the indexes. Send them once per worker.
    global _alignment_context
    _alignment_context = context


def _align_in_worker(item):
    _align_group(item, *_alignment_context)


def _patch_io_and_stages(bind) -> None:
    from orthofinder.hog_orthogroups import update_trees as ut_mod
    from orthofinder.orthology import ortholog_writers as ow_mod
    from orthofinder.orthology import reconciliation as rec_mod
    from orthofinder.phylo import tree as tree_mod
    from orthofinder.species_tree import stride as stride_mod
    from orthofinder.utils import file_handler, gene_ids, util

    from .native_bridge import (
        run_prune_trees_native,
        run_reconcile_native,
        run_stride_native,
    )

    # 1. update_trees.post_ogs_processing -> C99 batch (all thread counts) + fast pure-Python pruner
    _orig_post_ogs = ut_mod.post_ogs_processing

    def _prune_one_og_py(unique_og, hog_entries, tree_file_index, resolved_trees_id_dir, name_dict, species_set, on_pruned=None):
        tfn = tree_file_index.get(unique_og)
        if tfn is None or not hog_entries:
            return
        gene_tree = tree_mod.Tree(tfn, format=1)
        if len(hog_entries) > 1:
            hog_entries = sorted(hog_entries, key=lambda r: str(r.get("HOG", "")))

        nodes_by_name = {}
        for node in gene_tree.traverse("levelorder"):
            if node.name and node.name != "NoName":
                nodes_by_name.setdefault(node.name, node)

        for row in hog_entries:
            hog_name = name_dict.get(row.get("HOG"), row.get("HOG"))
            parent_node = row.get("Gene Tree Parent Clade")
            if not parent_node:
                continue
            sub_root = gene_tree if parent_node == "n0" else nodes_by_name.get(parent_node)
            if sub_root is None:
                continue
            expected_leaves = set()
            for col, v in row.items():
                if not v or col not in species_set:
                    continue
                for x in str(v).split(","):
                    x = x.strip()
                    if x:
                        expected_leaves.add(x)
            if len(expected_leaves) < 2:
                continue

            # Bottom-up keep counts without copying the tree!
            stack = [sub_root]
            order = []
            while stack:
                nd = stack.pop()
                order.append(nd)
                ch = nd._children
                if ch:
                    stack.extend(reversed(ch))
            keep_cnt: dict[int, int] = {}
            for nd in reversed(order):
                ch = nd._children
                if not ch:
                    keep_cnt[id(nd)] = 1 if nd.name in expected_leaves else 0
                else:
                    kc = 0
                    for c in ch:
                        kc += keep_cnt[id(c)]
                    keep_cnt[id(nd)] = kc
            if keep_cnt[id(sub_root)] < 2:
                continue
            nw = _prune_write_newick_py(sub_root, keep_cnt)
            with open(os.path.join(resolved_trees_id_dir, f"{hog_name}.txt"), "wb") as out_f:
                out_f.write(nw.encode("utf-8"))
            if on_pruned is not None:
                on_pruned(hog_name, [nd.name for nd in order if not nd._children and keep_cnt[id(nd)]])

    def _fast_post_ogs_processing(
        unique_ogs,
        resolved_trees_id_dir,
        hog_index,
        name_dict,
        id_dict,
        spec_seq_id_dict,
        species_names,
        nprocess,
        tree_file_index,
        fasta_file_index,
        align_dir=None,
        min_seq=4,
        exist_msa=True,
    ):
        if spec_seq_id_dict is not None:
            return _orig_post_ogs(
                unique_ogs, resolved_trees_id_dir, hog_index, name_dict, id_dict,
                spec_seq_id_dict, species_names, nprocess, tree_file_index,
                fasta_file_index, align_dir=align_dir, min_seq=min_seq, exist_msa=exist_msa,
            )

        # Try native C99 (+ OpenMP) batch pruner first (works for nprocess == 1 AND nprocess > 1!)
        native_result = run_prune_trees_native(
            unique_ogs, resolved_trees_id_dir, hog_index, name_dict,
            species_names, nprocess, tree_file_index, return_successes=exist_msa,
        )
        if native_result is not None:
            if exist_msa:
                fb, successes = native_result
            else:
                fb, successes = native_result, []
            if fb:
                if exist_msa:
                    # Unsupported Newick is rare. Re-run the complete upstream
                    # stage so its tree and alignment error/fallback semantics
                    # remain exact; successful native files are overwritten.
                    return _orig_post_ogs(
                        unique_ogs, resolved_trees_id_dir, hog_index, name_dict, id_dict,
                        spec_seq_id_dict, species_names, nprocess, tree_file_index,
                        fasta_file_index, align_dir=align_dir, min_seq=min_seq,
                        exist_msa=exist_msa,
                    )
                species_set = set(species_names)
                by_og: dict[str, list[dict]] = defaultdict(list)
                for uog, row in fb:
                    by_og[uog].append(row)
                for uog, rows in by_og.items():
                    _prune_one_og_py(uog, rows, tree_file_index, resolved_trees_id_dir, name_dict, species_set)
            if exist_msa and align_dir is not None and successes:
                from concurrent.futures import ProcessPoolExecutor
                import multiprocessing as mp
                by_og_success: dict[str, list[tuple[str, str]]] = defaultdict(list)
                for unique_og, hog_name, tree_path in successes:
                    by_og_success[unique_og].append((hog_name, tree_path))
                # Amortize process startup and keep small updates inline.
                workers = max(1, min(int(nprocess or 1), 32, len(by_og_success) // 128))
                context = (fasta_file_index, align_dir, min_seq, id_dict)
                # Spawn reimports the entire scientific stack in every worker.
                # Keep C pruning parallel but avoid that cost for alignment I/O.
                if workers == 1 or mp.current_process().daemon or mp.get_start_method() == "spawn":
                    for item in by_og_success.items():
                        _align_group(item, *context)
                else:
                    with ProcessPoolExecutor(workers, initializer=_init_alignment_worker,
                                             initargs=context) as pool:
                        for _ in pool.map(_align_in_worker, by_og_success.items(), chunksize=8):
                            pass
            return

        # Portable pure-Python fast path (zero ete4 overhead, zero mp.Process fork!)
        os.makedirs(resolved_trees_id_dir, exist_ok=True)
        species_set = set(species_names)
        for unique_og in unique_ogs:
            callback = None
            if exist_msa:
                sequences = ut_mod.read_fasta_file(unique_og, fasta_file_index)
                def callback(name, leaves, seqs=sequences):
                    _write_alignment(name, leaves, seqs, align_dir, min_seq, id_dict)
            _prune_one_og_py(
                unique_og, hog_index.get(unique_og, []), tree_file_index,
                resolved_trees_id_dir, name_dict, species_set, callback,
            )

    bind(ut_mod, "post_ogs_processing", _fast_post_ogs_processing)

    # 2. STRIDE -> C99 (+ OpenMP) batch for ALL n_processors, with pure-Python fallback
    _orig_stride_process = stride_mod.process_trees

    def _fast_stride_process_trees(
        trees_dir,
        n_processors,
        gene_to_species_map,
        species,
        dict_clades,
        clade_names,
        q_write_dup_trees=False,
    ):
        import glob as _glob
        tree_files = list(_glob.iglob(trees_dir + "/*"))
        native_res = run_stride_native(
            tree_files, n_processors, gene_to_species_map, species,
            dict_clades, clade_names, q_write_dup_trees=q_write_dup_trees,
        )
        if native_res is not None:
            return native_res

        if n_processors > 1:
            return _orig_stride_process(
                trees_dir, n_processors, gene_to_species_map, species,
                dict_clades, clade_names, q_write_dup_trees=q_write_dup_trees,
            )
        agg_supported = defaultdict(int)
        agg_genes_post_dup = set()
        stride_mod._init_worker(gene_to_species_map, species, dict_clades, clade_names, q_write_dup_trees)
        for fn in tree_files:
            result = stride_mod._worker_tree(fn)
            if result is None:
                continue
            supported, genes_post_dup = result
            for k, v in supported.items():
                agg_supported[k] += v
            agg_genes_post_dup |= genes_post_dup
        return agg_supported, agg_genes_post_dup

    _orig_stride_sets = stride_mod.store_species_sets

    def _fast_stride_store_species_sets(t, gene_map, all_taxa):
        stack = [t]
        order = []
        while stack:
            n = stack.pop()
            order.append(n)
            ch = n._children
            if len(ch) == 1:
                return _orig_stride_sets(t, gene_map, all_taxa)
            if ch:
                stack.extend(reversed(ch))
        for n in reversed(order):
            ch = n._children
            if not ch:
                n.sp_down = {gene_map(n.name)}
                n.features.add("sp_down")
            elif n._up is not None:
                if len(ch) == 2:
                    n.sp_down = ch[0].sp_down | ch[1].sp_down
                else:
                    n.sp_down = set().union(*(c.sp_down for c in ch))
                n.features.add("sp_down")
        t.sp_up = set()
        t.features.add("sp_up")
        for n in order:
            ch = n._children
            if not ch:
                continue
            if n._up is None:
                if len(ch) == 2:
                    ch[0].sp_up = ch[1].sp_down
                    ch[1].sp_up = ch[0].sp_down
                    ch[0].features.add("sp_up")
                    ch[1].features.add("sp_up")
                elif len(ch) == 3:
                    d0, d1, d2 = ch[0].sp_down, ch[1].sp_down, ch[2].sp_down
                    ch[0].sp_up = d1 | d2
                    ch[1].sp_up = d0 | d2
                    ch[2].sp_up = d0 | d1
                    for c in ch:
                        c.features.add("sp_up")
                else:
                    for c in ch:
                        c.sp_up = set().union(*(o.sp_down for o in ch if o is not c))
                        c.features.add("sp_up")
            else:
                pu = n.sp_up
                if len(ch) == 2:
                    ch[0].sp_up = pu | ch[1].sp_down
                    ch[1].sp_up = pu | ch[0].sp_down
                    ch[0].features.add("sp_up")
                    ch[1].features.add("sp_up")
                else:
                    for c in ch:
                        c.sp_up = pu.union(*(o.sp_down for o in ch if o is not c))
                        c.features.add("sp_up")

    bind(stride_mod, "process_trees", _fast_stride_process_trees)
    bind(stride_mod, "store_species_sets", _fast_stride_store_species_sets)

    # 3. Reconciliation Pass 1 & Pass 2 -> C99 (+ OpenMP) batch for ALL n_parallel, with pure-Python fallback
    _orig_do_orthologs = rec_mod.do_orthologs_for_ortho_finder

    def _fast_do_orthologs(
        og_set,
        species_tree_rooted_labelled,
        GeneToSpecies,
        stride_dups,
        q_no_recon,
        hog_writer,
        q_split_paralogous_clades,
        n_parallel,
        save_space,
        print_info=True,
        exist_msa=True,
        write_hog_tree=True,
        fd_limit=None,
        last_ortholog_lines=None,
    ):
        global _ACTIVE_GZIP_THREADS
        prev_gz_threads = _ACTIVE_GZIP_THREADS
        _ACTIVE_GZIP_THREADS = max(1, int(n_parallel or 1))
        try:
            from .native_loader import load_native_lib
            if load_native_lib() is not None:
                species_dict = og_set.species_dict()
                sequence_dict = og_set.sequence_dict()
                d_results_orthologs = None if write_hog_tree else file_handler.handler.get_orthologs_directory()
                neighbours = rec_mod.get_species_neighbours(species_tree_rooted_labelled)
                iogs4 = list(og_set.get_i_ogs4())
                recon_trees_renamed_dir = file_handler.handler.get_ogs_recon_tree_dir(True)
                spec_seq_dict = og_set.spec_seq_dict()
                other_names = None
                if not write_hog_tree and gene_ids.prefixes_if_shared(
                    sequence_dict, species_dict, og_set.species_to_use, og_set.q_add_species_to_ids
                ):
                    other_names = spec_seq_dict
                output_writer = ow_mod.ParentOutputWriter(
                    d_results_orthologs=d_results_orthologs,
                    species_dict=species_dict,
                    species_to_use=og_set.species_to_use,
                    sequence_dict=sequence_dict,
                    spec_seq_dict=spec_seq_dict,
                    stride_dups=stride_dups,
                    hog_writer=hog_writer,
                    save_space=save_space,
                    write_hog_tree=write_hog_tree,
                    last_ortholog_lines=last_ortholog_lines,
                )
                st_idx = get_species_tree_index(species_tree_rooted_labelled)
                native_no = run_reconcile_native(
                    og_set=og_set,
                    species_tree_rooted_labelled=species_tree_rooted_labelled,
                    GeneToSpecies=GeneToSpecies,
                    stride_dups=stride_dups,
                    q_no_recon=q_no_recon,
                    hog_writer=hog_writer,
                    q_split_paralogous_clades=q_split_paralogous_clades,
                    n_parallel=n_parallel,
                    save_space=save_space,
                    write_hog_tree=write_hog_tree,
                    last_ortholog_lines=last_ortholog_lines,
                    output_writer=output_writer,
                    neighbours=neighbours,
                    iogs4=iogs4,
                    recon_trees_renamed_dir=recon_trees_renamed_dir,
                    other_names=other_names,
                    st_idx=st_idx,
                    exist_msa=exist_msa,
                )
                if native_no is not None:
                    if print_info:
                        util.print_time("Done writing orthologs")
                    return native_no
            return _orig_do_orthologs(
                og_set,
                species_tree_rooted_labelled,
                GeneToSpecies,
                stride_dups,
                q_no_recon,
                hog_writer,
                q_split_paralogous_clades,
                n_parallel,
                save_space,
                print_info=print_info,
                exist_msa=exist_msa,
                write_hog_tree=write_hog_tree,
                fd_limit=fd_limit,
                last_ortholog_lines=last_ortholog_lines,
            )
        finally:
            _ACTIVE_GZIP_THREADS = prev_gz_threads

    bind(rec_mod, "do_orthologs_for_ortho_finder", _fast_do_orthologs)



def install_all_patches(stack):
    """Restore descriptors and temporary attributes even if installation fails."""
    from unittest.mock import patch

    def bind(owner, name, value):
        stack.enter_context(patch.object(owner, name, value, create=name == "_az_gnt_flat_cache"))

    _patch_gene_ids(bind)
    _patch_newick_and_tree(bind)
    _patch_rooting(bind)
    _patch_resolve(bind)
    _patch_tree_analyser(bind)
    _patch_hog_writer(bind)
    _patch_writers_and_convert(bind)
    _patch_io_and_stages(bind)
