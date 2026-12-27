# Lifted from autozyme task `test_treetime`.
"""Pure-Python/NumPy accelerator for TreeTime (`phylo-treetime`) time-tree inference.

Lifted from autozyme task `test_treetime` and tested against
`phylo-treetime 0.12.1` (with `biopython 1.87`). Requires zero C compilers or
native shadow builds; setting `AUTOZYME_DISABLE_NATIVE=1` runs the identical
100% pure-Python/NumPy path.

Accelerated paths:
  - Joint max-plus convolution (`NodeInterpolator.convolve` with
    `max_or_integral='max'` on linear, non-delta `Distribution`s) via
    vectorized 2D `np.interp` knot minimization instead of per-grid-point
    `Distribution` construction.
  - Piecewise-linear `Distribution` (`__init__`, `__call__`, `multiply`,
    `calc_effective_support`, `effective_support`, `x_rescale`, `_adjust_grid`)
    using lightweight `np.interp` evaluators, cached/lazy effective support,
    and vectorized grid pruning.
  - Batched GTR matrix-exponential evaluation (`BranchLenInterpolator.__init__`
    in `joint` mode, `GTR.optimal_t_compressed` via cached eigendecomposition +
    exact SciPy Brent logic with zero-mutation short-circuit, `GTR.state_pair`
    via ASCII lookup tables + `np.bincount`).
  - Joint ancestral sequence reconstruction and GTR inference
    (`TreeAnc._ml_anc_joint`, `TreeAnc.infer_gtr`, `TreeAnc.add_branch_state`,
    `TreeAnc.prepare_tree`, `TreeAnc._prepare_nodes`,
    `TreeAnc.optimize_branch_lengths_joint`) via vectorized leaf DP tables and
    iterative tree traversals.
  - Root-to-tip regression and optimal rerooting (`TreeRegression.__init__`,
    `_calculate_averages`, `_optimal_root_along_branch`, `explained_variance`,
    `regression`, `find_best_root`, `optimal_reroot`) using scalar 6-tuple
    propagation, O(deg) prefix/suffix outgroup sums, and pure-Python bounded
    Brent.
  - Joint time-tree propagation, date constraints, date formatting, polytomy
    resolution, and Bio.Phylo preorder/postorder traversals
    (`ClockTree._ml_t_joint`, `setup_TreeRegression`, `get_clock_model`,
    `init_date_constraints`, `convert_dates`, `TreeTime._poly`,
    `Bio.Phylo.BaseTree.TreeMixin.find_clades`).

Delegated to upstream unchanged:
  - Marginal / FFT convolution (`max_or_integral='integral'`, `time_marginal !=
    'never'`), delta or non-linear (`kind != 'linear'`) `Distribution`s.
  - Site-specific GTR models (`is_site_specific=True`), complex GTR
    eigensystems, `profiles=True` branch optimization, marginal or sparse
    `infer_gtr`, `branch_length_mode='marginal'` / `'input'` BLI construction,
    `debug=True` in `_ml_anc_joint`, fixed-slope branch root search
    (`slope is not None` in `TreeRegression._optimal_root_along_branch`),
    filtered or level-order `Bio.Phylo` `find_clades`, non-ASCII alphabets,
    and large alphabets (`len(alphabet) >= 10`, e.g. `--aa` protein models) in
    `GTR.state_pair`.
  - `autozyme.disabled()`, `AUTOZYME_DISABLED=1`, and
    `autozyme.deactivate("treetime")` restore/delegate every target cleanly.
"""
from __future__ import annotations

from collections.abc import Iterable as _Iterable
import datetime
import functools
import hashlib
import importlib.metadata
import json
import math as _math
import os

import numpy as np
import scipy.optimize as _sciopt
from Bio import Phylo as _BioPhylo

import treetime.branch_len_interpolator as _ttbli
import treetime.clock_tree as _ttct
import treetime.config as _ttconf
import treetime.distribution as _ttdist
import treetime.gtr as _ttgtr
import treetime.node_interpolator as _ttni
import treetime.treeanc as _ttanc
import treetime.treeregression as _ttreg
import treetime.treetime as _tttt
from treetime import GTR, TreeTime
from treetime.seq_utils import prof2seq as _tt_prof2seq
from treetime.utils import (
    DateConversion as _tt_DateConversion,
    datestring_from_numeric as _orig_datestring_from_numeric,
    numeric_date as _tt_numeric_date,
    parse_dates as _tt_parse_dates,
)

from autozyme._core import is_disabled, register_patch
from autozyme._utils import resolve_dataset_path

# Capture exact upstream originals and raw descriptors BEFORE register_patch runs.
_ORIG_NI_CONVOLVE_DESC = _ttni.NodeInterpolator.__dict__["convolve"]
_ORIG_NI_CONVOLVE_FUNC = _ORIG_NI_CONVOLVE_DESC.__func__
_ORIG_BLI_INIT = _ttbli.BranchLenInterpolator.__init__
_ORIG_OPTIMAL_T_COMPRESSED = _ttgtr.GTR.optimal_t_compressed
_ORIG_ML_ANC_JOINT = _ttanc.TreeAnc._ml_anc_joint
_ORIG_STATE_PAIR = _ttgtr.GTR.state_pair
_ORIG_DIST_INIT = _ttdist.Distribution.__init__
_ORIG_DIST_CALL = _ttdist.Distribution.__call__
_ORIG_DIST_CALC_EFF_SUP = _ttdist.Distribution.calc_effective_support
_ORIG_DIST_EFF_SUP_DESC = _ttdist.Distribution.__dict__["effective_support"]
_ORIG_DIST_MULTIPLY_DESC = _ttdist.Distribution.__dict__["multiply"]
_ORIG_DIST_MULTIPLY = _ttdist.Distribution.multiply
_ORIG_TR_OPT_ROOT_BRANCH = _ttreg.TreeRegression._optimal_root_along_branch
_ORIG_INFER_GTR = _ttanc.TreeAnc.infer_gtr
_ORIG_FIND_CLADES = _BioPhylo.BaseTree.TreeMixin.find_clades

_DTYPE_U1 = np.dtype("<U1")
_BIG_NUM = _ttconf.BIG_NUMBER
_TINY_NUM = _ttconf.TINY_NUMBER
_STINY_NUM = _ttconf.SUPERTINY_NUMBER
_MAX_BL = float(_ttconf.MAX_BRANCH_LENGTH)

_LINSPACE_FRACS = [None] + [np.linspace(0.0, 1.0, m + 2)[1:-1] for m in range(1, 21)]
_NI_GRID_TEMPLATES: dict[int, tuple] = {}
_BLI_GRID_TEMPLATES: dict[int, tuple] = {}
_DELTA_CDF_X = np.array([0.0, 1.0], dtype=np.float64)

_MD_NORMAL = tuple(
    (datetime.date(2001, 1, 1) + datetime.timedelta(days=d)).strftime("-%m-%d")
    for d in range(365)
)
_MD_LEAP = tuple(
    (datetime.date(2000, 1, 1) + datetime.timedelta(days=d)).strftime("-%m-%d")
    for d in range(366)
)


def _source_version(pkg: str) -> str | None:
    """Resolve PyPI distribution versions when import name != dist name."""
    dist_map = {"treetime": "phylo-treetime", "Bio": "biopython"}
    dist_name = dist_map.get(pkg)
    if dist_name is None:
        return None
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _bind_treetime(holder, attr: str, value) -> None:
    """Custom binder preserving classmethod, staticmethod, and property descriptors."""
    if holder is _ttni.NodeInterpolator and attr == "convolve":
        if hasattr(value, "__autozyme_fast__"):
            @functools.wraps(_ORIG_NI_CONVOLVE_FUNC)
            def _cm(cls, *args, **kwargs):
                if is_disabled():
                    kwargs.pop("zyme", None)
                    return _ORIG_NI_CONVOLVE_FUNC(cls, *args, **kwargs)
                return value(cls, *args, **kwargs)

            _cm.__autozyme_fast__ = value.__autozyme_fast__
            _cm.__autozyme_original__ = _ORIG_NI_CONVOLVE_DESC
            setattr(holder, attr, classmethod(_cm))
        else:
            setattr(holder, attr, _ORIG_NI_CONVOLVE_DESC)
        return

    if holder is _ttdist.Distribution and attr == "multiply":
        if hasattr(value, "__autozyme_fast__"):
            setattr(holder, attr, staticmethod(value))
        else:
            setattr(holder, attr, _ORIG_DIST_MULTIPLY_DESC)
        return

    if holder is _ttdist.Distribution and attr == "__init__":
        if hasattr(value, "__autozyme_fast__"):
            def _eff_getter(self):
                if is_disabled():
                    if self._effective_support is None:
                        self._effective_support = _ORIG_DIST_CALC_EFF_SUP(self)
                    return _ORIG_DIST_EFF_SUP_DESC.fget(self)
                return _fast_dist_effective_support(self)

            prop = property(
                _eff_getter,
                _ORIG_DIST_EFF_SUP_DESC.fset,
                _ORIG_DIST_EFF_SUP_DESC.fdel,
                _ORIG_DIST_EFF_SUP_DESC.__doc__,
            )
            setattr(holder, "effective_support", prop)
        else:
            setattr(holder, "effective_support", _ORIG_DIST_EFF_SUP_DESC)
        setattr(holder, attr, value)
        return

    setattr(holder, attr, value)


# ============================================================
# Shared helpers
# ============================================================

def _iter_preorder(root):
    out = []
    stack = [root]
    pop = stack.pop
    append = out.append
    extend = stack.extend
    while stack:
        n = pop()
        append(n)
        cl = n.clades
        if cl:
            extend(cl[::-1])
    return out


def _iter_postorder(root):
    out = []
    stack = [root]
    pop = stack.pop
    append = out.append
    extend = stack.extend
    while stack:
        n = pop()
        append(n)
        cl = n.clades
        if cl:
            extend(cl)
    out.reverse()
    return out


def _node_cseq(tt, node):
    """Exact upstream compressed_sequence(node) precedence without property overhead."""
    if not tt.reconstructed_tip_sequences:
        comp_aln = tt.data.compressed_alignment
        if comp_aln is not None and node.name in comp_aln:
            return comp_aln[node.name]
    cseq = getattr(node, "_cseq", None)
    if cseq is not None:
        return cseq
    return node.cseq


def _get_gtr_v_outer(gtr):
    """Return cached (mu_eig, V_outer) for fast batched expQt(grid) evaluation."""
    key = (id(gtr.v), id(gtr.v_inv), id(gtr.eigenvals), gtr.mu)
    cached = getattr(gtr, "_zyme_v_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    if np.iscomplexobj(gtr.v) or np.iscomplexobj(gtr.v_inv) or np.iscomplexobj(gtr.eigenvals):
        gtr._zyme_v_cache = (key, None, None)
        return None, None
    v = np.asarray(gtr.v, dtype=np.float64)
    v_inv = np.asarray(gtr.v_inv, dtype=np.float64)
    k = v.shape[0]
    mu_eig = np.asarray(gtr.eigenvals, dtype=np.float64) * float(gtr.mu)
    v_outer = np.ascontiguousarray(
        (v[:, :, None] * v_inv[None, :, :]).transpose(1, 0, 2).reshape(k, k * k)
    )
    gtr._zyme_v_cache = (key, mu_eig, v_outer)
    gtr._zyme_zero_grid_cache = {}
    gtr._zyme_opt_t_cache = {}
    return mu_eig, v_outer


def _get_gtr_state_luts(gtr):
    """Return cached (K, lut_all, lut_nogap) mapping ASCII code -> state index (or K)."""
    key = (id(gtr.alphabet), gtr.gap_index)
    cached = getattr(gtr, "_zyme_state_lut", None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2], cached[3]
    k = len(gtr.alphabet)
    lut_all = np.full(256, k, dtype=np.int16)
    for ni, nuc in enumerate(gtr.alphabet):
        if not isinstance(nuc, str) or len(nuc) != 1 or ord(nuc) >= 256:
            gtr._zyme_state_lut = (key, k, None, None)
            return k, None, None
        lut_all[ord(nuc)] = ni
    if gtr.gap_index is not None:
        lut_nogap = lut_all.copy()
        lut_nogap[ord(gtr.alphabet[gtr.gap_index])] = k
    else:
        lut_nogap = lut_all
    gtr._zyme_state_lut = (key, k, lut_all, lut_nogap)
    return k, lut_all, lut_nogap


def _get_ni_grid_templates(n_grid_points):
    tpl = _NI_GRID_TEMPLATES.get(n_grid_points)
    if tpl is not None:
        return tpl
    n = n_grid_points // 3
    tpl = (
        n,
        np.linspace(-1.0, 1.0, n),
        np.linspace(0.0, 1.0, n) ** 2.0,
        np.linspace(0.0, 0.01, 11) ** 2,
    )
    _NI_GRID_TEMPLATES[n_grid_points] = tpl
    return tpl


def _get_bli_grid_templates(n_grid_points):
    tpl = _BLI_GRID_TEMPLATES.get(n_grid_points)
    if tpl is not None:
        return tpl
    n3 = n_grid_points // 3
    u_left = 1.0 - np.linspace(1.0, 0.0, n3) ** 2.0
    u_zero = u_left[1] * np.logspace(-20, 0, 6)[:5]
    u_zero2 = u_left[1] * np.linspace(0.0, 1.0, 10)[1:-1]
    u_right = 1.0 + 3.0 * (np.linspace(0.0, 1.0, n3)[1:] ** 2)
    u_near = np.sort(np.concatenate((u_zero, u_zero2, u_left, u_right)))
    u_far = _ttconf.MAX_BRANCH_LENGTH * (np.linspace(0.0, 1.0, n3)[1:] ** 2)
    tpl = (u_near, u_far)
    _BLI_GRID_TEMPLATES[n_grid_points] = tpl
    return tpl


# ============================================================
# 1. NodeInterpolator.convolve (joint max-plus convolution)
# ============================================================

def _fast_max_convolve_grid(t_grid, f, g, inverse_time):
    """Exact max-plus convolution of two linear Distributions on t_grid."""
    T = t_grid.shape[0]
    if T == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    f_x = np.ascontiguousarray(f._func.x, dtype=np.float64)
    f_y = np.ascontiguousarray(f._func.y, dtype=np.float64)
    g_x = np.ascontiguousarray(g._func.x, dtype=np.float64)
    g_y = np.ascontiguousarray(g._func.y, dtype=np.float64)
    peak_sum = f._peak_val + g._peak_val
    tiny = _TINY_NUM
    big = _BIG_NUM

    f_xmin, f_xmax = f._xmin, f._xmax
    g_xmin, g_xmax = g._xmin, g._xmax

    if inverse_time:
        tau_min = np.maximum(t_grid - f_xmax, g_xmin)
        tau_max = np.minimum(t_grid - f_xmin, g_xmax)
    else:
        tau_min = np.maximum(f_xmin - t_grid, g_xmin)
        tau_max = np.minimum(f_xmax - t_grid, g_xmax)

    valid_t = tau_max > tau_min
    res_y = np.full(T, big, dtype=np.float64)
    res_tau = np.zeros(T, dtype=np.float64)
    if not np.any(valid_t):
        return res_y, res_tau

    tv = t_grid[valid_t]
    tmin_v = tau_min[valid_t]
    tmax_v = tau_max[valid_t]
    nv = tv.shape[0]
    ar = np.arange(nv)

    if inverse_time:
        tnode1 = tv[:, None] - g_x[None, :]
    else:
        tnode1 = tv[:, None] + g_x[None, :]
    val1 = np.interp(tnode1.ravel(), f_x, f_y).reshape(nv, -1) + g_y[None, :]
    inv1 = (g_x[None, :] < tmin_v[:, None] - tiny) | (g_x[None, :] > tmax_v[:, None] + tiny)
    val1[inv1] = np.inf
    idx1 = np.argmin(val1, axis=1)
    min1 = val1[ar, idx1]
    tau1 = g_x[idx1]

    if inverse_time:
        f_x_ord = f_x[::-1]
        f_y_ord = f_y[::-1]
        tau2_mat = tv[:, None] - f_x_ord[None, :]
    else:
        f_x_ord = f_x
        f_y_ord = f_y
        tau2_mat = f_x_ord[None, :] - tv[:, None]
    val2 = f_y_ord[None, :] + np.interp(tau2_mat.ravel(), g_x, g_y).reshape(nv, -1)
    inv2 = (tau2_mat < tmin_v[:, None] - tiny) | (tau2_mat > tmax_v[:, None] + tiny)
    val2[inv2] = np.inf
    idx2 = np.argmin(val2, axis=1)
    min2 = val2[ar, idx2]
    tau2 = tau2_mat[ar, idx2]

    use1 = (min1 < min2) | ((min1 == min2) & (tau1 <= tau2))
    best_y = np.where(use1, min1, min2) + peak_sum
    best_tau = np.where(use1, tau1, tau2)
    best_tau = np.minimum(tmax_v, np.maximum(tmin_v, best_tau))

    res_y[valid_t] = best_y
    res_tau[valid_t] = best_tau
    return res_y, res_tau


def _fast_ni_convolve(
    cls,
    node_interp,
    branch_interp,
    max_or_integral="integral",
    n_grid_points=_ttconf.NODE_GRID_SIZE,
    n_integral=_ttconf.N_INTEGRAL,
    inverse_time=True,
    rel_tol=0.05,
    yc=10,
):
    if (
        max_or_integral != "max"
        or node_interp.is_delta
        or branch_interp.is_delta
        or node_interp.kind != "linear"
        or branch_interp.kind != "linear"
    ):
        return _ORIG_NI_CONVOLVE_FUNC(
            cls,
            node_interp,
            branch_interp,
            max_or_integral=max_or_integral,
            n_grid_points=n_grid_points,
            n_integral=n_integral,
            inverse_time=inverse_time,
            rel_tol=rel_tol,
            yc=yc,
        )

    joint_fwhm = node_interp.fwhm + branch_interp.fwhm
    min_fwhm = min(node_interp.fwhm, branch_interp.fwhm)
    if inverse_time:
        new_peak_pos = node_interp.peak_pos + branch_interp.peak_pos
        tmin = node_interp.xmin + branch_interp.xmin
        tmax = node_interp.xmax + branch_interp.xmax
    else:
        new_peak_pos = node_interp.peak_pos - branch_interp.peak_pos
        tmin = node_interp.xmin - branch_interp.xmax
        tmax = node_interp.xmax - branch_interp.xmin

    n, u_center, u_quad, u_zero = _get_ni_grid_templates(n_grid_points)
    center_width = 3.0 * joint_fwhm
    grid_center = new_peak_pos + u_center * center_width

    right_range = tmax - grid_center[-1]
    if right_range > 4.0 * center_width:
        grid_right = grid_center[-1] + right_range * u_quad
    elif right_range > 0.0:
        grid_right = grid_center[-1] + right_range * np.linspace(
            0.0, 1.0, int(min(n, 1 + 0.5 * n * right_range / center_width))
        )
    else:
        grid_right = []

    left_range = grid_center[0] - tmin
    if left_range > 4.0 * center_width:
        grid_left = tmin + left_range * u_quad
    elif left_range > 0.0:
        grid_left = tmin + left_range * np.linspace(
            0.0, 1.0, int(min(n, 1 + 0.5 * n * left_range / center_width))
        )
    else:
        grid_left = []

    if tmin > -1.0:
        grid_zero_left = tmin + (tmax - tmin) * u_zero
    else:
        grid_zero_left = [tmin]
    if tmax < 1.0:
        grid_zero_right = tmax - (tmax - tmin) * u_zero
    else:
        grid_zero_right = [tmax]

    t_grid_0 = np.unique(
        np.concatenate([grid_zero_left, grid_left[:-1], grid_center, grid_right[1:], grid_zero_right])
    )
    t_grid_0 = t_grid_0[(t_grid_0 > tmin - _TINY_NUM) & (t_grid_0 < tmax + _TINY_NUM)]

    res_0, t_0 = _fast_max_convolve_grid(t_grid_0, node_interp, branch_interp, inverse_time)

    interp_error = np.abs(res_0[3:-1] + res_0[1:-3] - 2.0 * res_0[2:-2])
    dy = res_0[2:-2] - res_0.min()
    dx = np.diff(t_grid_0)
    refine_factor = np.minimum(
        np.minimum(
            np.floor(np.sqrt(interp_error / (rel_tol * (1.0 + (dy / yc) ** 4)))).astype(int),
            (100.0 * (dx[1:-2] + dx[2:-1]) / min_fwhm).astype(int),
        ),
        10,
    )

    insert_point_idx = np.zeros(interp_error.shape[0] + 1, dtype=int)
    insert_point_idx[1:] = refine_factor
    insert_point_idx[:-1] += refine_factor
    nz = np.flatnonzero(insert_point_idx)
    if nz.size:
        ms = insert_point_idx[nz]
        total_add = int(ms.sum())
        add_x = np.empty(total_add, dtype=np.float64)
        t1s = t_grid_0[nz + 1].tolist()
        t2s = t_grid_0[nz + 2].tolist()
        pos = 0
        for t1, t2, m in zip(t1s, t2s, ms.tolist()):
            add_x[pos : pos + m] = t1 + (t2 - t1) * _LINSPACE_FRACS[m]
            pos += m
        add_y, add_t = _fast_max_convolve_grid(add_x, node_interp, branch_interp, inverse_time)
        t_grid_0 = np.concatenate((t_grid_0, add_x))
        res_0 = np.concatenate((res_0, add_y))
        t_0 = np.concatenate((t_0, add_t))

    res_y = cls(t_grid_0, res_0, is_log=True, kind="linear")
    res_t = _ttdist.Distribution(
        t_grid_0, t_0, is_log=True, min_width=node_interp.min_width, kind="linear"
    )
    return res_y, res_t


# ============================================================
# 2. BranchLenInterpolator & GTR batched matrix exponentials
# ============================================================

def _fast_bli_init(
    self,
    node,
    gtr,
    one_mutation=None,
    min_width=_ttconf.MIN_INTEGRATION_PEAK,
    branch_length_mode="joint",
    pattern_multiplicity=None,
    n_grid_points=_ttconf.BRANCH_GRID_SIZE,
    ignore_gaps=True,
):
    if branch_length_mode != "joint" or getattr(gtr, "is_site_specific", False):
        return _ORIG_BLI_INIT(
            self,
            node,
            gtr,
            one_mutation=one_mutation,
            min_width=min_width,
            branch_length_mode=branch_length_mode,
            pattern_multiplicity=pattern_multiplicity,
            n_grid_points=n_grid_points,
            ignore_gaps=ignore_gaps,
        )

    self.node = node
    self.gtr = gtr
    if node.up is None:
        raise Exception("Cannot create branch length interpolator for the root node.")
    if not hasattr(node, "branch_state"):
        raise Exception("branch state pairs need to be assigned to nodes")

    self._gamma = 1.0
    if one_mutation is None:
        one_mutation = 1.0 / node.sequence.shape[0]
    self.one_mutation = one_mutation

    seq_pair = node.branch_state["pair"]
    multiplicity = node.branch_state["multiplicity"]
    mu_eig, v_outer = _get_gtr_v_outer(gtr)
    if mu_eig is None or seq_pair.ndim != 2 or seq_pair.shape[0] == 0:
        return _ORIG_BLI_INIT(
            self,
            node,
            gtr,
            one_mutation=one_mutation,
            min_width=min_width,
            branch_length_mode=branch_length_mode,
            pattern_multiplicity=pattern_multiplicity,
            n_grid_points=n_grid_points,
            ignore_gaps=ignore_gaps,
        )

    k_states = mu_eig.shape[0]
    flat_idx = seq_pair[:, 1] * k_states + seq_pair[:, 0]
    mult_f = np.asarray(multiplicity, dtype=np.float64)

    mutation_length = node.mutation_length
    is_zero = mutation_length < min(1e-5, 0.1 * one_mutation)
    if is_zero:
        zkey = (one_mutation, n_grid_points)
        zcache = gtr._zyme_zero_grid_cache
        entry = zcache.get(zkey)
        if entry is None:
            short_range = 10 * one_mutation
            zgrid = np.concatenate(
                [
                    short_range * (np.linspace(0, 1.0, n_grid_points // 2)[:-1]),
                    short_range
                    + (_ttconf.MAX_BRANCH_LENGTH - short_range)
                    * (np.linspace(0, 1.0, n_grid_points // 2 + 1) ** 2),
                ]
            )
            log_val = np.outer(zgrid, mu_eig)
            if np.any(log_val > 10.0):
                raise ValueError(
                    "Error in computing exp(Q * t): Q has positive eigenvalues or the branch length t is too large."
                )
            qs = np.exp(log_val) @ v_outer
            log_qt_flat = np.ascontiguousarray(np.log(np.maximum(qs, _STINY_NUM)), dtype=np.float64)
            entry = (zgrid, log_qt_flat)
            if len(zcache) < 256:
                zcache[zkey] = entry
        grid = entry[0].copy()
        log_prob = -(entry[1][:, flat_idx] @ mult_f)
    else:
        u_near, u_far = _get_bli_grid_templates(n_grid_points)
        n_near = u_near.shape[0]
        grid = np.empty(n_near + u_far.shape[0], dtype=np.float64)
        grid[:n_near] = mutation_length * u_near
        grid[n_near:] = (4.0 * mutation_length) + u_far
        log_val = np.outer(grid, mu_eig)
        if np.any(log_val > 10.0):
            raise ValueError(
                "Error in computing exp(Q * t): Q has positive eigenvalues or the branch length t is too large."
            )
        p_sub = np.exp(log_val) @ v_outer[:, flat_idx]
        log_prob = -(np.log(np.maximum(p_sub, _STINY_NUM)) @ mult_f)

    _ttdist.Distribution.__init__(
        self, grid, log_prob, is_log=True, kind="linear", min_width=min_width, assume_sorted=True
    )


def _fast_optimal_t_compressed(self, seq_pair, multiplicity, profiles=False, tol=1e-10):
    if (
        profiles
        or getattr(self, "is_site_specific", False)
        or seq_pair.ndim != 2
        or seq_pair.shape[0] == 0
    ):
        return _ORIG_OPTIMAL_T_COMPRESSED(self, seq_pair, multiplicity, profiles=profiles, tol=tol)

    mu_eig, v_outer = _get_gtr_v_outer(self)
    if mu_eig is None:
        return _ORIG_OPTIMAL_T_COMPRESSED(self, seq_pair, multiplicity, profiles=profiles, tol=tol)

    opt_cache = self._zyme_opt_t_cache
    ckey = (seq_pair.tobytes(), multiplicity.tobytes(), tol)
    cached_t = opt_cache.get(ckey)
    if cached_t is not None:
        return cached_t

    diff_mask = seq_pair[:, 1] != seq_pair[:, 0]
    mult_f = np.asarray(multiplicity, dtype=np.float64)
    total_mult = float(mult_f.sum())
    if total_mult <= 0.0:
        return _ORIG_OPTIMAL_T_COMPRESSED(self, seq_pair, multiplicity, profiles=profiles, tol=tol)

    diff_mult = float(mult_f[diff_mask].sum())
    if diff_mult == 0.0:
        if len(opt_cache) < 65536:
            opt_cache[ckey] = 0.0
        return 0.0

    hamming = diff_mult / total_mult
    k_states = mu_eig.shape[0]
    flat_idx = seq_pair[:, 1] * k_states + seq_pair[:, 0]
    w0 = v_outer[:, flat_idx]

    stiny = _STINY_NUM
    _exp = _math.exp
    _log = _math.log
    lam_list = mu_eig.tolist()
    mult_list = mult_f.tolist()

    if k_states == 5:
        l0, l1, l2, l3, l4 = lam_list
        w0_t = w0.T.tolist()
        terms = [(m, r[0], r[1], r[2], r[3], r[4]) for m, r in zip(mult_list, w0_t)]

        def _neg_prob(s):
            t = s * s
            e0 = _exp(l0 * t)
            e1 = _exp(l1 * t)
            e2 = _exp(l2 * t)
            e3 = _exp(l3 * t)
            e4 = _exp(l4 * t)
            acc = 0.0
            for m, c0, c1, c2, c3, c4 in terms:
                val = e0 * c0 + e1 * c1 + e2 * c2 + e3 * c3 + e4 * c4
                acc -= m * _log(val if val > stiny else stiny)
            return acc
    else:
        w0_t = w0.T.tolist()
        terms_g = list(zip(mult_list, w0_t))

        def _neg_prob(s):
            t = s * s
            es = [_exp(l * t) for l in lam_list]
            acc = 0.0
            for m, row in terms_g:
                val = 0.0
                for e_k, c_k in zip(es, row):
                    val += e_k * c_k
                acc -= m * _log(val if val > stiny else stiny)
            return acc

    max_bl = _MAX_BL
    sq_max = _math.sqrt(max_bl)
    xa = -sq_max
    xb = _math.sqrt(hamming)
    xc = sq_max
    fa = _neg_prob(xa)
    fb = _neg_prob(xb)
    fc = fa
    if not (fb < fa and fb < fc):
        return _ORIG_OPTIMAL_T_COMPRESSED(self, seq_pair, multiplicity, profiles=profiles, tol=tol)

    # Exact replica of scipy.optimize._optimize.Brent.optimize
    _mintol = 1e-11
    _cg = 0.381966
    x = w = v = xb
    fw = fv = fx = fb
    a = xa
    b = xc
    deltax = 0.0
    rat = 0.0
    it = 0
    while it < 500:
        tol1 = tol * abs(x) + _mintol
        tol2 = 2.0 * tol1
        xmid = 0.5 * (a + b)
        if abs(x - xmid) < (tol2 - 0.5 * (b - a)):
            break
        if abs(deltax) <= tol1:
            deltax = (a - x) if x >= xmid else (b - x)
            rat = _cg * deltax
        else:
            tmp1 = (x - w) * (fx - fv)
            tmp2 = (x - v) * (fx - fw)
            p = (x - v) * tmp2 - (x - w) * tmp1
            tmp2 = 2.0 * (tmp2 - tmp1)
            if tmp2 > 0.0:
                p = -p
            tmp2 = abs(tmp2)
            dx_temp = deltax
            deltax = rat
            if (p > tmp2 * (a - x)) and (p < tmp2 * (b - x)) and (abs(p) < abs(0.5 * tmp2 * dx_temp)):
                rat = p / tmp2
                u = x + rat
                if (u - a) < tol2 or (b - u) < tol2:
                    rat = tol1 if (xmid - x) >= 0.0 else -tol1
            else:
                deltax = (a - x) if x >= xmid else (b - x)
                rat = _cg * deltax

        if abs(rat) < tol1:
            u = x + tol1 if rat >= 0.0 else x - tol1
        else:
            u = x + rat

        fu = _neg_prob(u)
        if fu > fx:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v = w
                w = u
                fv = fw
                fw = fu
            elif fu <= fv or v == x or v == w:
                v = u
                fv = fu
        else:
            if u >= x:
                a = x
            else:
                b = x
            v = w
            w = x
            x = u
            fv = fw
            fw = fx
            fx = fu
        it += 1

    new_len = x * x
    if new_len > 0.9 * max_bl:
        self.logger(
            "WARNING: GTR.optimal_t_compressed -- The branch length seems to be very long!", 4, warn=True
        )
    elif len(opt_cache) < 65536:
        opt_cache[ckey] = new_len
    return new_len


def _fast_state_pair(self, seq_p, seq_ch, pattern_multiplicity=None, ignore_gaps=False):
    if seq_ch.shape != seq_p.shape:
        raise ValueError("GTR.state_pair: Sequence lengths do not match!")
    if (
        len(self.alphabet) >= 10
        or seq_p.ndim != 1
        or seq_p.dtype != _DTYPE_U1
        or seq_ch.dtype != _DTYPE_U1
    ):
        return _ORIG_STATE_PAIR(
            self, seq_p, seq_ch, pattern_multiplicity=pattern_multiplicity, ignore_gaps=ignore_gaps
        )
    if seq_p.size == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)

    k, lut_all, lut_nogap = _get_gtr_state_luts(self)
    if lut_all is None:
        return _ORIG_STATE_PAIR(
            self, seq_p, seq_ch, pattern_multiplicity=pattern_multiplicity, ignore_gaps=ignore_gaps
        )

    lut = lut_nogap if ignore_gaps else lut_all
    u_p = seq_p.view(np.uint32)
    u_ch = seq_ch.view(np.uint32)
    if int(u_p.max()) >= 256 or int(u_ch.max()) >= 256:
        return _ORIG_STATE_PAIR(
            self, seq_p, seq_ch, pattern_multiplicity=pattern_multiplicity, ignore_gaps=ignore_gaps
        )

    s = k + 1
    codes = lut[u_p] * s + lut[u_ch]
    counts = np.bincount(codes, weights=pattern_multiplicity, minlength=s * s)
    mat = counts.reshape(s, s)[:k, :k]
    nz_p, nz_c = np.nonzero(mat)
    if nz_p.size == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    return np.column_stack((nz_p, nz_c)).astype(int), mat[nz_p, nz_c].astype(int)


# ============================================================
# 3. TreeAnc joint ancestral reconstruction, GTR inference & helpers
# ============================================================

def _get_leaf_log_prof_cache(tree_anc):
    """Build and cache (leaf_codes, log_prof_table) for fast _ml_anc_joint leaf DP."""
    data = tree_anc.data
    comp_aln = getattr(data, "compressed_alignment", None)
    if comp_aln is None:
        return None, None
    pmap = tree_anc.gtr.profile_map
    n_states = tree_anc.gtr.alphabet.shape[0]
    key = (id(comp_aln), id(pmap), len(pmap), n_states)
    cached = getattr(data, "_zyme_leaf_prof_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]

    chars = list(pmap.keys())
    lut = np.full(256, -1, dtype=np.int16)
    log_prof_table = np.empty((len(chars), n_states), dtype=np.float64)
    tiny = _TINY_NUM
    big = _BIG_NUM
    for idx, ch in enumerate(chars):
        if not isinstance(ch, str) or len(ch) != 1 or ord(ch) >= 256:
            return None, None
        lut[ord(ch)] = idx
        row = np.log(np.maximum(pmap[ch], tiny))
        row[np.isnan(row) | np.isinf(row)] = -big
        log_prof_table[idx] = row

    leaf_codes = {}
    for name, seq in comp_aln.items():
        if seq.dtype != _DTYPE_U1:
            return None, None
        u = seq.view(np.uint32)
        if u.size > 0 and int(u.max()) >= 256:
            return None, None
        codes = lut[u]
        if codes.size > 0 and int(codes.min()) < 0:
            return None, None
        leaf_codes[name] = codes

    data._zyme_leaf_prof_cache = (key, leaf_codes, log_prof_table)
    return leaf_codes, log_prof_table


def _fast_ml_anc_joint(self, sample_from_profile=False, reconstruct_tip_states=False, debug=False, **kwargs):
    if debug or getattr(self.gtr, "is_site_specific", False):
        return _ORIG_ML_ANC_JOINT(
            self,
            sample_from_profile=sample_from_profile,
            reconstruct_tip_states=reconstruct_tip_states,
            debug=debug,
            **kwargs,
        )

    mu_eig, v_outer = _get_gtr_v_outer(self.gtr)
    leaf_codes, log_prof_table = _get_leaf_log_prof_cache(self)
    if mu_eig is None or leaf_codes is None:
        return _ORIG_ML_ANC_JOINT(
            self,
            sample_from_profile=sample_from_profile,
            reconstruct_tip_states=reconstruct_tip_states,
            debug=debug,
            **kwargs,
        )

    N_diff = 0
    L = self.data.compressed_length
    n_states = self.gtr.alphabet.shape[0]
    alphabet = self.gtr.alphabet
    tiny = _TINY_NUM
    need_tip_cx = bool(reconstruct_tip_states)
    cx_dtype = np.uint8 if n_states <= 256 else np.uint16
    ar_L = np.arange(L)

    self.logger("TreeAnc._ml_anc_joint: type of reconstruction: Joint", 2)
    self.logger("TreeAnc._ml_anc_joint: Walking up the tree, computing likelihoods... ", 3)

    preorder = _iter_preorder(self.tree.root)
    cand = np.empty((n_states, L), dtype=np.float64)
    gt = np.empty((n_states, L), dtype=bool)
    zero_prof_T = None

    for node in reversed(preorder):
        if hasattr(node, "branch_state"):
            del node.branch_state
        if node.up is None:
            node.joint_Cx = None
            continue

        branch_len = self._branch_length_to_gtr(node)
        e = np.exp(mu_eig * branch_len)
        qt = (e @ v_outer).reshape(n_states, n_states)
        log_transitions = np.log(np.maximum(tiny, qt))
        lt_T = np.ascontiguousarray(log_transitions.T)

        if not node.clades:
            codes = leaf_codes.get(node.name)
            if codes is not None and node.mask is None:
                tab_scores = log_prof_table[:, None, :] + lt_T[None, :, :]
                tab_cx = tab_scores.argmax(axis=2)
                tab_lx = np.take_along_axis(tab_scores, tab_cx[:, :, None], axis=2)[:, :, 0]
                node.joint_Lx = np.ascontiguousarray(tab_lx.T)[:, codes]
                if need_tip_cx:
                    node.joint_Cx = np.ascontiguousarray(tab_cx.T)[:, codes].astype(cx_dtype)
                else:
                    node.joint_Cx = None
                continue
            elif codes is not None:
                msg_T = np.ascontiguousarray(log_prof_table.T)[:, codes]
            else:
                if zero_prof_T is None:
                    zero_prof_T = np.zeros((n_states, L), dtype=np.float64)
                msg_T = zero_prof_T
        else:
            clades = node.clades
            msg_T = clades[0].joint_Lx
            for c in clades[1:]:
                msg_T += c.joint_Lx
            for c in clades:
                del c.joint_Lx

        if node.mask is None:
            best_val = msg_T[0] + lt_T[:, 0:1]
            best_idx = np.zeros((n_states, L), dtype=cx_dtype)
            for c_i in range(1, n_states):
                np.add(msg_T[c_i], lt_T[:, c_i : c_i + 1], out=cand)
                np.greater(cand, best_val, out=gt)
                np.maximum(best_val, cand, out=best_val)
                best_idx[gt] = c_i
            node.joint_Lx = best_val
            node.joint_Cx = best_idx
        else:
            mask = node.mask
            best_val = msg_T[0] + lt_T[:, 0:1] * mask
            best_idx = np.zeros((n_states, L), dtype=cx_dtype)
            for c_i in range(1, n_states):
                np.add(msg_T[c_i], lt_T[:, c_i : c_i + 1] * mask, out=cand)
                np.greater(cand, best_val, out=gt)
                np.maximum(best_val, cand, out=best_val)
                best_idx[gt] = c_i
            best_val *= mask
            node.joint_Lx = best_val
            node.joint_Cx = best_idx

    clades_root = self.tree.root.clades
    msg_T = clades_root[0].joint_Lx
    for c in clades_root[1:]:
        msg_T += c.joint_Lx
    for c in clades_root:
        del c.joint_Lx

    root_lx_T = msg_T + np.log(self.gtr.Pi)[:, None]
    self.tree.root.joint_Lx = root_lx_T.T
    normalized_profile = (root_lx_T - root_lx_T.max(axis=0, keepdims=True)).T

    if sample_from_profile == "root":
        root_sample_from_profile = True
    elif isinstance(sample_from_profile, bool):
        root_sample_from_profile = sample_from_profile
    else:
        root_sample_from_profile = False

    seq, anc_lh_vals, idxs = _tt_prof2seq(
        np.exp(normalized_profile),
        self.gtr,
        sample_from_prof=root_sample_from_profile,
        rng=self.rng,
    )

    self.tree.sequence_LH = root_lx_T[idxs, ar_L]
    self.tree.sequence_joint_LH = (self.tree.sequence_LH * self.data.multiplicity()).sum()
    old_root_cseq = getattr(self.tree.root, "_cseq", None)
    if old_root_cseq is None or old_root_cseq.shape != seq.shape or not np.array_equal(old_root_cseq, seq):
        self.tree.root._cseq = seq
    self.tree.root.seq_idx = idxs

    self.logger("TreeAnc._ml_anc_joint: Walking down the tree, computing maximum likelihood sequences...", 3)
    if reconstruct_tip_states:
        nodes_to_reconstruct = preorder
    else:
        nodes_to_reconstruct = [n for n in preorder if n.clades]

    has_prev = bool(self.sequence_reconstruction)
    for node in nodes_to_reconstruct:
        if node.up is None:
            continue
        node.seq_idx = node.joint_Cx[node.up.seq_idx, ar_L]
        tmp_sequence = alphabet[node.seq_idx]
        if has_prev:
            prev_cseq = _node_cseq(self, node)
            diff = int((tmp_sequence != prev_cseq).sum())
            N_diff += diff
            old_cseq = getattr(node, "_cseq", None)
            if diff > 0 or old_cseq is None or old_cseq is not prev_cseq:
                node._cseq = tmp_sequence
        else:
            N_diff += L
            old_cseq = getattr(node, "_cseq", None)
            if old_cseq is None or old_cseq.shape != tmp_sequence.shape or not np.array_equal(old_cseq, tmp_sequence):
                node._cseq = tmp_sequence

    self.logger("TreeAnc._ml_anc_joint: ...done", 3)
    self.reconstructed_tip_sequences = reconstruct_tip_states

    for node in preorder:
        if hasattr(node, "joint_Lx"):
            del node.joint_Lx
        if hasattr(node, "joint_Cx"):
            del node.joint_Cx
        if hasattr(node, "seq_idx"):
            del node.seq_idx

    self.sequence_reconstruction = "joint"
    return N_diff


def _fast_infer_gtr(self, marginal=False, site_specific=False, normalized_rate=True, fixed_pi=None, pc=5.0, **kwargs):
    if site_specific or marginal or self.data.is_sparse:
        return _ORIG_INFER_GTR(
            self,
            marginal=marginal,
            site_specific=site_specific,
            normalized_rate=normalized_rate,
            fixed_pi=fixed_pi,
            pc=pc,
            **kwargs,
        )

    if not self.ok:
        raise _ttanc.MissingDataError("TreeAnc.infer_gtr: ERROR, sequences or tree are missing", 0)

    if not self.sequence_reconstruction:
        self._ml_anc_joint(**kwargs)

    k, lut_all, _ = _get_gtr_state_luts(self.gtr)
    if lut_all is None:
        return _ORIG_INFER_GTR(
            self,
            marginal=marginal,
            site_specific=site_specific,
            normalized_rate=normalized_rate,
            fixed_pi=fixed_pi,
            pc=pc,
            **kwargs,
        )

    s = k + 1
    n_ij = np.zeros((k, k), dtype=np.float64)
    T_i = np.zeros(k, dtype=np.float64)
    base_mult = self.data.multiplicity()

    self.logger("TreeAnc.infer_gtr: counting mutations...", 2)
    stack = [self.tree.root]
    while stack:
        node = stack.pop()
        cl = node.clades
        if not cl:
            continue
        p_cseq = _node_cseq(self, node)
        p_codes_s = lut_all[p_cseq.view(np.uint32)] * s
        for c in cl:
            if c.clades:
                stack.append(c)
            c_cseq = _node_cseq(self, c)
            if c_cseq is None:
                continue
            bl = self._branch_length_to_gtr(c)
            mult = base_mult if c.mask is None else self.data.multiplicity(mask=c.mask)
            c_codes = lut_all[c_cseq.view(np.uint32)]
            pair_counts = np.bincount(p_codes_s + c_codes, weights=mult, minlength=s * s).reshape(s, s)
            mat = pair_counts[:k, :k]
            mut_mat = mat.T.copy()
            np.fill_diagonal(mut_mat, 0.0)
            n_ij += mut_mat
            child_totals = pair_counts[:, :k].sum(axis=0)
            T_i += bl * (child_totals + 0.5 * (mut_mat.sum(axis=0) - mut_mat.sum(axis=1)))

    self.logger("TreeAnc.infer_gtr: counting mutations...done", 3)
    root_cseq = _node_cseq(self, self.tree.root)
    root_mult = base_mult if self.tree.root.mask is None else self.data.multiplicity(mask=self.tree.root.mask)
    root_codes = lut_all[root_cseq.view(np.uint32)]
    root_state = np.bincount(root_codes, weights=root_mult, minlength=s)[:k]

    self._gtr = _ttgtr.GTR.infer(
        n_ij,
        T_i,
        root_state,
        fixed_pi=fixed_pi,
        pc=pc,
        alphabet=self.gtr.alphabet,
        logger=self.logger,
        prof_map=self.gtr.profile_map,
    )
    if normalized_rate:
        self.logger("TreeAnc.infer_gtr: setting overall rate to 1.0...", 2)
        self._gtr.mu = 1.0
    return self._gtr


def _fast_add_branch_state(self, node):
    up = node.up
    seq_p = _node_cseq(self, up)
    seq_ch = _node_cseq(self, node)
    mult = self.data.multiplicity() if node.mask is None else self.data.multiplicity(mask=node.mask)
    gtr = self.gtr
    ig = self.ignore_gaps
    cache = getattr(node, "_zyme_bs_cache", None)
    if (
        cache is not None
        and cache[0] is seq_p
        and cache[1] is seq_ch
        and cache[2] is mult
        and cache[3] == ig
        and cache[4] is gtr.alphabet
        and cache[5] == gtr.gap_index
    ):
        node.branch_state = cache[6]
        return
    seq_pairs, multiplicity = gtr.state_pair(seq_p, seq_ch, pattern_multiplicity=mult, ignore_gaps=ig)
    bs = {"pair": seq_pairs, "multiplicity": multiplicity}
    node._zyme_bs_cache = (seq_p, seq_ch, mult, ig, gtr.alphabet, gtr.gap_index, bs)
    node.branch_state = bs


def _fast_ladderize(root, reverse=False):
    counts = {}
    for n in _iter_postorder(root):
        cl = n.clades
        if not cl:
            counts[id(n)] = 1
        else:
            cl.sort(key=lambda c: counts[id(c)], reverse=reverse)
            total = 0
            for c in cl:
                total += counts[id(c)]
            counts[id(n)] = total


def _fast_prepare_tree(self):
    self.sequence_reconstruction = False
    self.tree.root.branch_length = 0.001
    self.tree.root.mask = None
    self.tree.root.mutation_length = self.tree.root.branch_length
    if not self.keep_node_order:
        _fast_ladderize(self.tree.root)
    self._prepare_nodes()
    self._leaves_lookup = {n.name: n for n in _iter_preorder(self.tree.root) if not n.clades}


def _fast_prepare_nodes(self):
    root = self.tree.root
    root.up = None
    root.tt = self
    if not hasattr(root, "bad_branch"):
        root.bad_branch = False

    preorder = _iter_preorder(root)
    name_set = {n.name for n in preorder if n.name}
    internal_node_count = 0
    for clade in preorder:
        cl = clade.clades
        if not cl:
            continue
        if clade.name is None:
            tmp = "NODE_" + format(internal_node_count, "07d")
            while tmp in name_set:
                internal_node_count += 1
                tmp = "NODE_" + format(internal_node_count, "07d")
            clade.name = tmp
            name_set.add(clade.name)
        internal_node_count += 1
        for c in cl:
            c.up = clade
            c.tt = self

    for clade in reversed(preorder):
        cl = clade.clades
        if not cl:
            if not hasattr(clade, "bad_branch"):
                clade.bad_branch = False
        else:
            clade.bad_branch = all(c.bad_branch for c in cl)
        if not hasattr(clade, "mask"):
            clade.mask = None

    root.dist2root = 0.0
    for clade in preorder:
        cl = clade.clades
        if cl:
            d2r = clade.dist2root
            for c in cl:
                c.dist2root = d2r + c.mutation_length

    self._internal_node_count = max(internal_node_count, self._internal_node_count)


def _fast_optimize_branch_lengths_joint(self, **kwargs):
    self.logger(
        "TreeAnc.optimize_branch_length: running branch length optimization using jointML ancestral sequences", 1
    )
    if (self.tree is None) or (self.data.aln is None):
        raise _ttanc.MissingDataError("TreeAnc.optimize_branch_length: ERROR, alignment or tree are missing.")

    store_old_dist = kwargs.get("store_old", False)
    max_bl = 0.0
    for node in _iter_postorder(self.tree.root):
        if node.up is None:
            continue
        if store_old_dist:
            node._old_length = node.branch_length
        new_len = self.optimal_branch_length(node)
        if new_len < 0.0:
            new_len = 0.0
        node.branch_length = new_len
        node.mutation_length = new_len
        if new_len > max_bl:
            max_bl = new_len

    if max_bl > 0.15:
        self.logger(
            "TreeAnc.optimize_branch_lengths_joint: THIS TREE HAS LONG BRANCHES."
            " \n\t ****TreeTime's JOINT IS NOT DESIGNED TO OPTIMIZE LONG BRANCHES."
            " \n\t ****PLEASE OPTIMIZE BRANCHES USING: "
            " \n\t ****branch_length_mode='input' or 'marginal'",
            0,
            warn=True,
        )

    self.tree.root.up = None
    self.tree.root.dist2root = 0.0
    self._prepare_nodes()
    return _ttconf.SUCCESS


# ============================================================
# 4. TreeTime._poly (polytomy resolution)
# ============================================================

def _fast_tt_poly(self, clade, merge_compressed, resolution_threshold):
    zero_branch_slope = self.gtr.mu * self.data.full_length
    xatol = 1e-4 * self.one_mutation

    def _c_gain(t, n1, n2, parent):
        cg1 = n1.branch_length_interpolator._func(
            parent.time_before_present - n1.time_before_present
        ) - n1.branch_length_interpolator._func(t - n1.time_before_present)
        cg2 = n2.branch_length_interpolator._func(
            parent.time_before_present - n2.time_before_present
        ) - n2.branch_length_interpolator._func(t - n2.time_before_present)
        cg_new = -zero_branch_slope * (parent.time_before_present - t)
        return -(cg2 + cg1 + cg_new)

    def cost_gain(n1, n2, parent):
        try:
            cg = _sciopt.minimize_scalar(
                _c_gain,
                bounds=[max(n1.time_before_present, n2.time_before_present), parent.time_before_present],
                method="bounded",
                args=(n1, n2, parent),
                options={"xatol": xatol},
            )
            return cg["x"], -cg["fun"]
        except Exception:
            self.logger("TreeTime._poly.cost_gain: optimization of gain failed", 3, warn=True)
            return parent.time_before_present, 0.0

    def merge_nodes(source_arr, isall=False):
        n_src = len(source_arr)
        mergers = np.empty((n_src, n_src, 2), dtype=np.float64)
        for i2 in range(n_src):
            n2 = source_arr[i2]
            for i1 in range(n_src):
                if i1 < i2:
                    mergers[i2, i1] = cost_gain(source_arr[i1], n2, clade)
                else:
                    mergers[i2, i1, 0] = 0.0
                    mergers[i2, i1, 1] = -1.0
        LH = 0.0
        while len(source_arr) > 1 + int(isall):
            new_positions = mergers[:, :, 0]
            cost_gains = mergers[:, :, 1]
            np.fill_diagonal(cost_gains, -1e11)
            flat_idx = int(cost_gains.argmax())
            n_cur = cost_gains.shape[0]
            idxs = (flat_idx // n_cur, flat_idx % n_cur)
            max_gain = cost_gains[idxs]
            if (idxs[0] == idxs[1]) or max_gain < resolution_threshold:
                self.logger("TreeTime._poly.merge_nodes: node is not fully resolved " + clade.name, 4)
                return LH

            n1, n2 = source_arr[idxs[0]], source_arr[idxs[1]]
            LH += max_gain
            new_node = _BioPhylo.BaseTree.Clade()

            new_node.time_before_present = new_positions[idxs]
            new_node.branch_length = clade.time_before_present - new_node.time_before_present
            self.logger(f"TreeTime._poly.merge_nodes: merging {n1.name} and {n2.name}", 4)
            new_node.clades = [n1, n2]
            if n1.mask is None or n2.mask is None:
                new_node.mask = None
                new_node.mcc = None
            else:
                new_node.mask = n1.mask * n2.mask
                new_node.mcc = n1.mcc if n1.mcc == n2.mcc else None
                self.logger("TreeTime._poly.merge_nodes: assigning mcc to new node " + new_node.mcc, 4)

            n1.branch_length = new_node.time_before_present - n1.time_before_present
            n2.branch_length = new_node.time_before_present - n2.time_before_present

            new_node.up = clade
            new_node.tt = self
            n1.up = new_node
            n2.up = new_node
            if hasattr(clade, "_cseq"):
                new_node._cseq = clade._cseq
                self.add_branch_state(new_node)

            new_node.mutation_length = 0.0
            if self.branch_length_mode == "marginal":
                new_node.marginal_subtree_LH = clade.marginal_subtree_LH
                new_node.marginal_outgroup_LH = clade.marginal_outgroup_LH
                new_node.profile_pair = self.marginal_branch_profile(new_node)

            new_node.branch_length_interpolator = _ttbli.BranchLenInterpolator(
                new_node,
                self.gtr,
                pattern_multiplicity=self.data.multiplicity(mask=new_node.mask),
                min_width=self.min_width,
                one_mutation=self.one_mutation,
                branch_length_mode=self.branch_length_mode,
                n_grid_points=self.branch_grid_points,
            )

            clade.clades.remove(n1)
            clade.clades.remove(n2)
            clade.clades.append(new_node)
            self.logger("TreeTime._poly.merge_nodes: creating new node as child of " + clade.name, 3)
            self.logger("TreeTime._poly.merge_nodes: Delta-LH = " + str(round(max_gain, 3)), 3)

            if len(source_arr) > 2:
                keep_mask = np.ones(n_cur, dtype=bool)
                keep_mask[idxs[0]] = False
                keep_mask[idxs[1]] = False
                sub = mergers[keep_mask][:, keep_mask]
                source_arr.remove(n1)
                source_arr.remove(n2)
                m_rem = len(source_arr)
                new_m = np.empty((m_rem + 1, m_rem + 1, 2), dtype=np.float64)
                new_m[:m_rem, :m_rem] = sub
                for ii, s_node in enumerate(source_arr):
                    cg_val = cost_gain(s_node, new_node, clade)
                    new_m[m_rem, ii] = cg_val
                    new_m[ii, m_rem] = cg_val
                new_m[m_rem, m_rem, 0] = 0.0
                new_m[m_rem, m_rem, 1] = -1.0
                source_arr.append(new_node)
                mergers = new_m
            else:
                source_arr.remove(n1)
                source_arr.remove(n2)
                source_arr.append(new_node)
                mergers = np.array([[[0.0, -1.0]]], dtype=np.float64)

        return LH

    stretched = [c for c in clade.clades if c.mutation_length < c.clock_length]
    compressed = [c for c in clade.clades if c not in stretched]

    if len(stretched) < 2 and merge_compressed is False:
        return 0.0

    LH = merge_nodes(stretched, isall=len(stretched) == len(clade.clades))
    if merge_compressed and len(compressed) > 1:
        LH += merge_nodes(compressed, isall=len(compressed) == len(clade.clades))

    return LH


# ============================================================
# 5. Distribution (piecewise linear evaluator & ops)
# ============================================================

class _FastLinearInterp:
    __slots__ = ("x", "y", "fill_value")

    def __init__(self, x, y, fill_value=_BIG_NUM):
        self.x = x
        self.y = y
        self.fill_value = fill_value

    def __call__(self, val):
        return np.interp(val, self.x, self.y, left=self.fill_value, right=self.fill_value)


def _fast_dist_init(
    self, x, y, is_log=True, min_width=_ttconf.MIN_INTEGRATION_PEAK, kind="linear", assume_sorted=False
):
    if kind != "linear":
        return _ORIG_DIST_INIT(self, x, y, is_log=is_log, min_width=min_width, kind=kind, assume_sorted=assume_sorted)

    self.min_width = min_width
    tx = type(x)
    if tx is float or tx is int or tx is np.float64:
        self._delta = True
        self._peak_pos = x
        self._fwhm = 0
        self._peak_val = np.inf if y is None else y
        self._xmin = x
        self._xmax = x
        self._support = 0.0
        self._func = lambda v: (v == self.peak_pos) * self.peak_val
        self._effective_support = (x, x)
        return

    if isinstance(x, _Iterable) and isinstance(y, _Iterable):
        self._delta = False
        if assume_sorted:
            xvals = np.asarray(x, dtype=np.float64)
            yvals = np.asarray(y, dtype=np.float64)
        else:
            x_arr = np.asarray(x, dtype=np.float64)
            y_arr = np.asarray(y, dtype=np.float64)
            if x_arr.size <= 1 or np.all(x_arr[:-1] < x_arr[1:]):
                xvals, yvals = x_arr, y_arr
            else:
                order = np.lexsort((y_arr, x_arr))
                xvals, yvals = x_arr[order], y_arr[order]

        if not is_log:
            yvals = -np.log(yvals)
        elif yvals is y:
            yvals = yvals.copy()

        if np.isnan(yvals).any():
            yvals[np.isnan(yvals)] = _BIG_NUM

        self._kind = kind
        self._xmin = float(xvals[0])
        self._xmax = float(xvals[-1])
        self._support = self._xmax - self._xmin
        peak_idx = int(yvals.argmin())
        peak_val = float(yvals[peak_idx])
        self._peak_idx = peak_idx
        self._peak_val = peak_val
        self._peak_pos = float(xvals[peak_idx])
        yvals = yvals - peak_val
        self._ymax = float(yvals.max())
        self._func = _FastLinearInterp(xvals, yvals, _BIG_NUM)

        L = xvals.shape[0]
        if L < 2:
            self._fwhm = min(_TINY_NUM, self._xmax - self._xmin)
        else:
            below = np.flatnonzero(yvals < 0.693147)
            if below.size == 0:
                raise ValueError(
                    "Error in computing the FWHM for the distribution. This is most likely caused by incorrect input data."
                )
            x_l = int(below[0])
            x_u = int(below[-1])
            w = float(xvals[x_u + 1 if x_u + 1 < L else L - 1] - xvals[x_l - 1 if x_l > 0 else 0])
            self._fwhm = w if w > _TINY_NUM else _TINY_NUM

        self._effective_support = None
    elif np.isscalar(x):
        assert np.isscalar(y) or y is None
        self._delta = True
        self._peak_pos = x
        self._fwhm = 0
        self._peak_val = np.inf if y is None else y
        self._xmin, self._xmax = x, x
        self._support = 0.0
        self._func = lambda v: (v == self.peak_pos) * self.peak_val
        self._effective_support = (self._xmin, self._xmax)
    else:
        raise TypeError("Cannot create Distribution: Input arguments should be scalars or iterables!")


def _fast_dist_effective_support(self):
    es = self._effective_support
    if es is None:
        es = self.calc_effective_support()
        self._effective_support = es
    return es


def _fast_dist_calc_effective_support(self, cutoff=1e-15):
    log_cutoff = -_math.log(cutoff)
    if self._delta:
        return (self._xmin, self._xmax)
    x = self._func.x
    vals = log_cutoff - self._func.y
    above = vals > 0
    above_idx = np.flatnonzero(above)
    if above_idx.size == 0:
        return (self._xmin, self._xmax)
    try:
        if above[0]:
            left = self._xmin
        else:
            i0 = int(above_idx[0])
            x1, x2 = x[i0 - 1], x[i0]
            y1, y2 = vals[i0 - 1], vals[i0]
            d = y2 - y1
            left = x1 * y2 / d - x2 * y1 / d
        if above[-1]:
            right = self._xmax
        else:
            i1 = int(above_idx[-1])
            x1, x2 = x[i1], x[i1 + 1]
            y1, y2 = vals[i1], vals[i1 + 1]
            d = y1 - y2
            right = -x1 * y2 / d + x2 * y1 / d
    except Exception:
        raise ArithmeticError("Region of support of the distribution could not be determined!")
    return (left, right)


def _fast_dist_call(self, x):
    tx = type(x)
    if tx is float or tx is int or tx is np.float64:
        if self._delta:
            if x < self._xmin or x > self._xmax:
                return _BIG_NUM + self._peak_val
            return self._peak_val
        if x < self._xmin or x > self._xmax:
            return _BIG_NUM + self._peak_val
        if self._kind == "linear":
            return self._peak_val + float(np.interp(x, self._func.x, self._func.y))
        return self._peak_val + self._func(x)
    if isinstance(x, _Iterable):
        if not self._delta and self._kind == "linear":
            x_arr = np.asarray(x, dtype=np.float64)
            tiny = _TINY_NUM
            res = self._peak_val + np.interp(x_arr, self._func.x, self._func.y)
            oob = (x_arr <= self._xmin - tiny) | (x_arr >= self._xmax + tiny)
            if oob.any():
                res[oob] = _BIG_NUM + self._peak_val
            return res
        return _ORIG_DIST_CALL(self, x)
    elif np.isreal(x):
        if x < self._xmin or x > self._xmax:
            return _BIG_NUM + self._peak_val
        elif self._delta:
            return self._peak_val
        elif self._kind == "linear":
            return self._peak_val + float(np.interp(x, self._func.x, self._func.y))
        else:
            return self._peak_val + self._func(x)
    else:
        raise TypeError("Wrong type: should be float or array")


def _fast_dist_x_rescale(self, factor):
    self._func.x = self._func.x * factor
    self._peak_pos *= factor
    es = self._effective_support
    if factor >= 0:
        self._xmin *= factor
        self._xmax *= factor
        self._fwhm *= factor
        if es is not None:
            self._effective_support = [v * factor for v in es]
    else:
        tmp = self._xmin
        self._xmin = factor * self._xmax
        self._xmax = factor * tmp
        self._func.x = self._func.x[::-1]
        self._func.y = self._func.y[::-1]
        self._fwhm *= -factor
        if es is not None:
            self._effective_support = [v * factor for v in es[::-1]]


def _fast_dist_adjust_grid(self, rel_tol=0.01, yc=10):
    if self._delta:
        return
    fx = self._func.x
    if fx.shape[0] <= 200:
        return
    fy = self._func.y
    n_iter = 0
    while fx.shape[0] > 200 and n_iter < 5:
        interp_err = 2.0 * fy[1:-1] - fy[2:] - fy[:-2]
        prune = interp_err[::2] > rel_tol * (1.0 + (fy[1:-1:2] / yc) ** 4)
        if prune.all():
            break
        ind = np.ones(fy.shape[0], dtype=bool)
        ind[1:-1:2] = prune
        ind[self._peak_idx] = True
        fy = fy[ind]
        fx = fx[ind]
        self._func.y = fy
        self._func.x = fx
        n_iter += 1
        self._peak_idx = int(fy.argmin())
        self._peak_pos = float(fx[self._peak_idx])
        self._peak_val = self._peak_val + float(fy[self._peak_idx])


def _fast_dist_multiply(dists):
    Dist = _ttdist.Distribution
    n_delta = 0
    min_width = 0.0
    for k in dists:
        if not isinstance(k, Dist):
            raise NotImplementedError("Can only multiply Distribution objects")
        if k._delta:
            n_delta += 1
        if k.min_width > min_width:
            min_width = k.min_width

    if n_delta > 0:
        return _ORIG_DIST_MULTIPLY(dists)

    new_xmin = max(k._xmin for k in dists)
    new_xmax = min(k._xmax for k in dists)
    tiny = _TINY_NUM

    x_vals = np.unique(np.concatenate([k._func.x for k in dists]))
    x_vals = x_vals[(x_vals > new_xmin - tiny) & (x_vals < new_xmax + tiny)]
    n_dists = len(dists)
    if x_vals.shape[0] > 100 * n_dists and n_dists > 3:
        n_bins = x_vals.shape[0] // n_dists - 6
        lower_cut_off = n_dists * 3
        upper_cut_off = n_dists * (n_bins + 3)
        x_vals = np.concatenate(
            (
                x_vals[:lower_cut_off],
                x_vals[lower_cut_off:upper_cut_off].reshape((-1, n_dists)).mean(axis=1),
                x_vals[upper_cut_off:],
            )
        )

    y_vals = np.zeros(x_vals.shape[0], dtype=np.float64)
    for k in dists:
        if k._kind == "linear":
            y_vals += k._peak_val + np.interp(x_vals, k._func.x, k._func.y)
        else:
            y_vals += k.__call__(x_vals)

    if y_vals.size == 0:
        raise _ttdist.TreeTimeUnknownError(
            "Error: Unexpected behavior detected in multiply function"
            " when determining peak of function with y-values '" + str(y_vals) + "'."
        )
    peak = float(y_vals.min())
    ind = (y_vals - peak) < (_BIG_NUM / 1000.0)
    n_points = int(ind.sum())
    if n_points == 0:
        raise _ttdist.TreeTimeUnknownError(
            "Error: Unexpected behavior detected in multiply function. "
            "No valid points left after reducing to plausible region."
        )
    elif n_points == 1:
        return Dist.delta_function(x_vals[0])
    elif n_points == x_vals.shape[0]:
        return Dist(x_vals, y_vals, is_log=True, min_width=min_width, kind="linear", assume_sorted=True)
    else:
        return Dist(x_vals[ind], y_vals[ind], is_log=True, min_width=min_width, kind="linear", assume_sorted=True)


# ============================================================
# 6. TreeRegression (scalar 6-tuple propagation & root search)
# ============================================================

def _prop_scalar(is_term, q_src, tv, bv, var, outgroup):
    if is_term and not outgroup:
        if tv is None or _math.isinf(tv) or _math.isnan(tv):
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if var == 0.0:
            inf = float("inf")
            return (inf, inf, inf, inf, inf, inf)
        return (tv / var, bv / var, (tv * tv) / var, (bv * tv) / var, (bv * bv) / var, 1.0 / var)
    q0, q1, q2, q3, q4, q5 = q_src
    if var == 0.0:
        bvs = bv * q5
        return (
            q0,
            q1 + bvs,
            q2,
            q3 + q0 * bv,
            q4 + 2.0 * bv * q1 + bv * bvs,
            q5,
        )
    denom = 1.0 / (1.0 + var * q5)
    d_bvs = q1 + bv * q5
    bv2 = bv * bv
    return (
        q0 * denom,
        d_bvs * denom,
        q2 - var * (q0 * q0) * denom,
        q3 + q0 * bv - var * q0 * d_bvs * denom,
        q4 + 2.0 * bv * q1 + bv2 * q5 - var * (q1 * q1 + 2.0 * bv * q1 * q5 + bv2 * (q5 * q5)) * denom,
        q5 * denom,
    )


def _chisq_scalar(q0, q1, q2, q3, q4, q5):
    if (
        _math.isnan(q0) or _math.isnan(q1) or _math.isnan(q2)
        or _math.isnan(q3) or _math.isnan(q4) or _math.isnan(q5)
        or _math.isinf(q0) or _math.isinf(q1) or _math.isinf(q2)
        or _math.isinf(q3) or _math.isinf(q4) or _math.isinf(q5)
    ):
        raise ValueError("Invalid values in input data!")
    t_var = q2 - (q0 * q0) / q5
    if t_var > 0.0:
        num = q3 - q1 * q0 / q5
        return 0.5 * (q4 - (q1 * q1) / q5 - (num * num) / t_var)
    raise ValueError("No variation in sampling dates! Please specify your clock rate explicitly.")


def _scalar_minimize_bounded(func, a, b, xatol=1e-6, maxfun=500):
    """Exact pure-Python replica of scipy.optimize._minimize_scalar_bounded."""
    sqrt_eps = 1.4832396974191326e-08  # scipy: sqrt(2.2e-16)
    golden_mean = 0.5 * (3.0 - _math.sqrt(5.0))
    fulc = nfc = xf = a + golden_mean * (b - a)
    rat = e = 0.0
    x = xf
    fx = func(x)
    num = 1
    ffulc = fnfc = fx
    xm = 0.5 * (a + b)
    tol1 = sqrt_eps * abs(xf) + xatol / 3.0
    tol2 = 2.0 * tol1
    fu = fx
    flag = 0
    while abs(xf - xm) > (tol2 - 0.5 * (b - a)):
        golden = True
        if abs(e) > tol1:
            golden = False
            r = (xf - nfc) * (fx - ffulc)
            q = (xf - fulc) * (fx - fnfc)
            p = (xf - fulc) * q - (xf - nfc) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            r = e
            e = rat
            if (abs(p) < abs(0.5 * q * r)) and (p > q * (a - xf)) and (p < q * (b - xf)):
                rat = p / q
                x = xf + rat
                if (x - a) < tol2 or (b - x) < tol2:
                    rat = tol1 if (xm - xf) >= 0.0 else -tol1
            else:
                golden = True
        if golden:
            e = (a - xf) if xf >= xm else (b - xf)
            rat = golden_mean * e
        si = 1.0 if rat >= 0.0 else -1.0
        arat = abs(rat)
        x = xf + si * (arat if arat >= tol1 else tol1)
        fu = func(x)
        num += 1
        if fu <= fx:
            if x >= xf:
                a = xf
            else:
                b = xf
            fulc, ffulc = nfc, fnfc
            nfc, fnfc = xf, fx
            xf, fx = x, fu
        else:
            if x < xf:
                a = x
            else:
                b = x
            if fu <= fnfc or nfc == xf:
                fulc, ffulc = nfc, fnfc
                nfc, fnfc = x, fu
            elif fu <= ffulc or fulc == xf or fulc == nfc:
                fulc, ffulc = x, fu
        xm = 0.5 * (a + b)
        tol1 = sqrt_eps * abs(xf) + xatol / 3.0
        tol2 = 2.0 * tol1
        if num >= maxfun:
            flag = 1
            break
    if _math.isnan(xf) or _math.isnan(fx) or _math.isnan(fu):
        flag = 2
    return (xf, fx) if flag == 0 else (np.nan, np.inf)


def _fast_tr_init(self, tree_in, tip_value=None, branch_value=None, branch_variance=None):
    self.tree = tree_in
    root = tree_in.root
    root.up = None
    preorder = _iter_preorder(root)
    n_tips = 0
    total_bl = 0.0
    need_bl = branch_variance is None
    _ii_dtype = np.array([0]).dtype
    span = {}
    for n in preorder:
        cl = n.clades
        if not cl:
            n._ii = np.array([n_tips], dtype=_ii_dtype)
            span[n] = (n_tips, n_tips + 1)
            n_tips += 1
        else:
            for c in cl:
                c.up = n
                if need_bl:
                    total_bl += c.branch_length
    for n in reversed(preorder):
        cl = n.clades
        if cl:
            lo = span[cl[0]][0]
            hi = span[cl[-1]][1]
            span[n] = (lo, hi)
            n._ii = np.arange(lo, hi, dtype=_ii_dtype)
    self.N = n_tips
    self.tip_value = (lambda x: np.mean(x.numdate) if x.is_terminal() else None) if tip_value is None else tip_value
    self.branch_value = (lambda x: x.branch_length) if branch_value is None else branch_value
    if branch_variance is None:
        pad = 0.05 * total_bl / self.N
        self.branch_variance = lambda x: x.branch_length + pad
    else:
        self.branch_variance = branch_variance


def _fast_tr_calculate_averages(self):
    tip_val = self.tip_value
    br_val = self.branch_value
    br_var = self.branch_variance
    root = self.tree.root

    preorder = _iter_preorder(root)
    node_meta = {}
    for n in reversed(preorder):
        cl = n.clades
        if cl:
            s0 = s1 = s2 = s3 = s4 = s5 = 0.0
            for c in cl:
                is_t = not c.clades
                tv = tip_val(c)
                bv = br_val(c)
                var = br_var(c)
                q_src = None if is_t else c._Q_tup
                p = _prop_scalar(is_t, q_src, tv, bv, var, False)
                node_meta[id(c)] = (is_t, tv, bv, var, p)
                s0 += p[0]
                s1 += p[1]
                s2 += p[2]
                s3 += p[3]
                s4 += p[4]
                s5 += p[5]
            qt = (s0, s1, s2, s3, s4, s5)
            n._Q_tup = qt
            n.Q = np.array(qt, dtype=np.float64)

    root.Qtot = root.Q
    root._Qtot_tup = root._Q_tup
    root._O_tup = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    for p_node in preorder:
        cl = p_node.clades
        if not cl:
            continue
        if p_node is root:
            u0 = u1 = u2 = u3 = u4 = u5 = 0.0
        else:
            is_t_p, tv_p, bv_p, var_p, _ = node_meta[id(p_node)]
            u0, u1, u2, u3, u4, u5 = _prop_scalar(is_t_p, p_node._O_tup, tv_p, bv_p, var_p, True)

        m = len(cl)
        if m == 1:
            n = cl[0]
            is_t, tv, bv, var, _ = node_meta[id(n)]
            ot = (u0, u1, u2, u3, u4, u5)
            n._O_tup = ot
            n.O = np.array(ot, dtype=np.float64)
            if not is_t:
                po = _prop_scalar(False, ot, tv, bv, var, True)
                nq = n._Q_tup
                qtot = (
                    nq[0] + po[0],
                    nq[1] + po[1],
                    nq[2] + po[2],
                    nq[3] + po[3],
                    nq[4] + po[4],
                    nq[5] + po[5],
                )
                n._Qtot_tup = qtot
                n.Qtot = np.array(qtot, dtype=np.float64)
        elif m == 2:
            n0, n1 = cl[0], cl[1]
            meta0 = node_meta[id(n0)]
            meta1 = node_meta[id(n1)]
            p0 = meta0[4]
            p1 = meta1[4]
            for n, (is_t, tv, bv, var, _), sib_p in (
                (n0, meta0, p1),
                (n1, meta1, p0),
            ):
                ot = (
                    sib_p[0] + u0,
                    sib_p[1] + u1,
                    sib_p[2] + u2,
                    sib_p[3] + u3,
                    sib_p[4] + u4,
                    sib_p[5] + u5,
                )
                n._O_tup = ot
                n.O = np.array(ot, dtype=np.float64)
                if not is_t:
                    po = _prop_scalar(False, ot, tv, bv, var, True)
                    nq = n._Q_tup
                    qtot = (
                        nq[0] + po[0],
                        nq[1] + po[1],
                        nq[2] + po[2],
                        nq[3] + po[3],
                        nq[4] + po[4],
                        nq[5] + po[5],
                    )
                    n._Qtot_tup = qtot
                    n.Qtot = np.array(qtot, dtype=np.float64)
        else:
            metas = [node_meta[id(n)] for n in cl]
            suf = [None] * m
            s0 = s1 = s2 = s3 = s4 = s5 = 0.0
            suf[m - 1] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            for idx in range(m - 1, 0, -1):
                p = metas[idx][4]
                s0 += p[0]
                s1 += p[1]
                s2 += p[2]
                s3 += p[3]
                s4 += p[4]
                s5 += p[5]
                suf[idx - 1] = (s0, s1, s2, s3, s4, s5)
            a0 = a1 = a2 = a3 = a4 = a5 = 0.0
            for idx, n in enumerate(cl):
                is_t, tv, bv, var, prop_n = metas[idx]
                sf = suf[idx]
                ot = (
                    a0 + sf[0] + u0,
                    a1 + sf[1] + u1,
                    a2 + sf[2] + u2,
                    a3 + sf[3] + u3,
                    a4 + sf[4] + u4,
                    a5 + sf[5] + u5,
                )
                a0 += prop_n[0]
                a1 += prop_n[1]
                a2 += prop_n[2]
                a3 += prop_n[3]
                a4 += prop_n[4]
                a5 += prop_n[5]
                n._O_tup = ot
                n.O = np.array(ot, dtype=np.float64)
                if not is_t:
                    po = _prop_scalar(False, ot, tv, bv, var, True)
                    nq = n._Q_tup
                    qtot = (
                        nq[0] + po[0],
                        nq[1] + po[1],
                        nq[2] + po[2],
                        nq[3] + po[3],
                        nq[4] + po[4],
                        nq[5] + po[5],
                    )
                    n._Qtot_tup = qtot
                    n.Qtot = np.array(qtot, dtype=np.float64)


def _fast_tr_optimal_root_along_branch(self, n, tv, bv, var, slope=None):
    if slope is not None:
        return _ORIG_TR_OPT_ROOT_BRANCH(self, n, tv, bv, var, slope=slope)
    if n.bad_branch or (n is not self.tree.root and n.up.bad_branch):
        return np.nan, np.inf

    is_term = not n.clades
    q_sub = None if is_term else n._Q_tup
    q_out = n._O_tup

    chisq_prox = np.inf if is_term else _chisq_scalar(*n._Qtot_tup)
    chisq_dist = np.inf if n is self.tree.root else _chisq_scalar(*n.up._Qtot_tup)

    def chisq(x):
        p1 = _prop_scalar(is_term, q_sub, tv, bv * x, var * x, False)
        p2 = _prop_scalar(is_term, q_out, tv, bv * (1.0 - x), var * (1.0 - x), True)
        return _chisq_scalar(
            p1[0] + p2[0], p1[1] + p2[1], p1[2] + p2[2],
            p1[3] + p2[3], p1[4] + p2[4], p1[5] + p2[5],
        )

    grid = (0.001, 0.2006, 0.4002, 0.5998, 0.7994, 0.999)
    best_i = 0
    min_chisq = chisq(grid[0])
    for i in range(1, 6):
        c_val = chisq(grid[i])
        if c_val < min_chisq:
            min_chisq = c_val
            best_i = i

    if chisq_prox <= min_chisq:
        return 0.0, chisq_prox
    elif chisq_dist <= min_chisq:
        return 1.0, chisq_dist
    else:
        lo = 0.0 if best_i == 0 else grid[best_i - 1]
        hi = 1.0 if best_i == 5 else grid[best_i + 1]
        return _scalar_minimize_bounded(chisq, lo, hi, xatol=1e-6)


def _fast_tr_explained_variance(self):
    root = self.tree.root
    root._v = 0.0
    bv_fn = self.branch_value
    tv_fn = self.tip_value
    xs = []
    ys = []
    stack = [root]
    while stack:
        n = stack.pop()
        cl = n.clades
        if cl:
            nv = n._v
            for c in reversed(cl):
                c._v = nv + bv_fn(c)
                stack.append(c)
        else:
            tv = tv_fn(n)
            if tv is not None:
                xs.append(float(tv))
                ys.append(float(n._v))
    n_pts = len(xs)
    if n_pts < 2:
        return np.nan
    mx = sum(xs) / n_pts
    my = sum(ys) / n_pts
    sxx = syy = sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    denom = _math.sqrt(sxx * syy)
    return sxy / denom if denom > 0.0 else np.nan


def _fast_tr_regression(self, slope=None):
    self._calculate_averages()
    clock_model = _ttreg.base_regression(self.tree.root.Q, slope=slope)
    clock_model["r_val"] = self.explained_variance()
    return clock_model


def _fast_tr_find_best_root(self, force_positive=True, slope=None):
    self._calculate_averages()
    best_root = {"chisq": np.inf}
    root = self.tree.root
    tv_fn = self.tip_value
    bv_fn = self.branch_value
    var_fn = self.branch_variance
    opt_branch = self._optimal_root_along_branch
    base_reg = _ttreg.base_regression

    for n in _iter_preorder(root):
        if n is root:
            continue
        tv = tv_fn(n)
        bv = bv_fn(n)
        var = var_fn(n)
        x, chisq = opt_branch(n, tv, bv, var, slope=slope)
        if chisq < best_root["chisq"]:
            is_t = not n.clades
            q_sub = None if is_t else n._Q_tup
            p1 = _prop_scalar(is_t, q_sub, tv, bv * x, var * x, False)
            p2 = _prop_scalar(is_t, n._O_tup, tv, bv * (1.0 - x), var * (1.0 - x), True)
            tmpQ = np.array(
                (p1[0] + p2[0], p1[1] + p2[1], p1[2] + p2[2], p1[3] + p2[3], p1[4] + p2[4], p1[5] + p2[5]),
                dtype=np.float64,
            )
            reg = base_reg(tmpQ, slope=slope)
            if reg["slope"] >= 0 or (not force_positive):
                best_root = {"node": n, "split": x}
                best_root.update(reg)

    if "node" not in best_root:
        print(f"TreeRegression.find_best_root: No valid root found! force_positive={force_positive}")
        return None

    if "hessian" in best_root:
        deriv = []
        n = best_root["node"]
        is_t = not n.clades
        q_sub = None if is_t else n._Q_tup
        tv = tv_fn(n)
        bv = bv_fn(n)
        var = var_fn(n)
        for dx in (-0.001, 0.001):
            y = min(0.9999, max(0.0001, best_root["split"] + dx))
            p1 = _prop_scalar(is_t, q_sub, tv, bv * y, var * y, False)
            p2 = _prop_scalar(is_t, n._O_tup, tv, bv * (1.0 - y), var * (1.0 - y), True)
            tmpQ = np.array(
                (p1[0] + p2[0], p1[1] + p2[1], p1[2] + p2[2], p1[3] + p2[3], p1[4] + p2[4], p1[5] + p2[5]),
                dtype=np.float64,
            )
            reg = base_reg(tmpQ, slope=slope)
            deriv.append((y, reg["chisq"], tmpQ[0], tmpQ[1]))
        estimator_hessian = np.zeros((3, 3))
        estimator_hessian[:2, :2] = best_root["hessian"]
        estimator_hessian[2, 2] = (deriv[0][1] + deriv[1][1] - 2.0 * best_root["chisq"]) / (
            deriv[0][0] - deriv[1][0]
        ) ** 2
        estimator_hessian[0, 2] = estimator_hessian[2, 0]
        estimator_hessian[1, 2] = estimator_hessian[2, 1]
        best_root["hessian"] = estimator_hessian
        best_root["cov"] = np.linalg.inv(estimator_hessian)

    return best_root


def _fast_optimal_reroot(self, force_positive=True, slope=None, keep_node_order=False):
    best_root = self.find_best_root(force_positive=force_positive, slope=slope)
    if best_root is None:
        raise ValueError("Rerooting failed!")
    best_node = best_root["node"]

    x = best_root["split"]
    if x < 1e-5:
        new_node = best_node
    elif x > 1.0 - 1e-5:
        new_node = best_node.up
    else:
        new_node = _BioPhylo.BaseTree.Clade()
        new_node.branch_length = best_node.branch_length * (1 - x)
        new_node.up = best_node.up
        new_node.clades = [best_node]
        new_node.up.clades = [k if k != best_node else new_node for k in best_node.up.clades]
        best_node.branch_length *= x
        best_node.up = new_node

    new_node.rtt_regression = best_root
    self.tree.root_with_outgroup(new_node)

    if not keep_node_order:
        _fast_ladderize(self.tree.root)
    for n in _iter_preorder(self.tree.root):
        for c in n.clades:
            c.up = n
    return best_root


# ============================================================
# 7. ClockTree (joint time-tree, date constraints, date formatting)
# ============================================================

class _LazyInverseCDF:
    """Lazy inverse CDF for ClockTree._ml_t_joint; exact on demand, zero cost when unused."""
    __slots__ = ("_sx", "_sy", "_delta_pos", "_built_x", "_built_y")

    def __init__(self, sx, sy=None, delta_pos=None):
        self._sx = sx
        self._sy = sy
        self._delta_pos = delta_pos
        self._built_x = None
        self._built_y = None

    def _build(self):
        if self._delta_pos is not None:
            self._built_x = _DELTA_CDF_X
            self._built_y = np.array([self._delta_pos, self._delta_pos], dtype=np.float64)
        else:
            sx = self._sx
            dt = np.diff(sx)
            y = np.exp(-self._sy)
            int_y = np.empty(sx.shape[0], dtype=np.float64)
            int_y[0] = 0.0
            np.cumsum(dt * (y[1:] + y[:-1]) * 0.5, out=int_y[1:])
            int_y /= int_y[-1]
            self._built_x = int_y
            self._built_y = sx

    @property
    def x(self):
        if self._built_x is None:
            self._build()
        return self._built_x

    @property
    def y(self):
        if self._built_y is None:
            self._build()
        return self._built_y

    def __call__(self, val):
        if self._built_x is None:
            self._build()
        return np.interp(val, self._built_x, self._built_y, left=_BIG_NUM, right=_BIG_NUM)


def _fast_ml_t_joint(self):
    has_merger = bool(hasattr(self, "merger_model") and self.merger_model)
    merger_model = self.merger_model if has_merger else None
    preorder = _iter_preorder(self.tree.root)
    postorder = _iter_postorder(self.tree.root)
    debug = self.debug
    min_width = self.min_width
    Dist = _ttdist.Distribution
    dist_new = object.__new__

    self.logger("ClockTree - Joint reconstruction:  Propagating leaves -> root...", 2)
    for node in postorder:
        if node.bad_branch:
            node.joint_pos_Lx = None
            node.joint_pos_Cx = None
            continue

        dc = node.date_constraint
        if dc is not None and dc.is_delta:
            bli = node.branch_length_interpolator
            shift = dc._peak_pos
            if not has_merger and bli._kind == "linear" and not bli._delta:
                d = dist_new(Dist)
                d.min_width = min_width
                d._delta = False
                d._kind = "linear"
                d._xmin = bli._xmin + shift
                d._xmax = bli._xmax + shift
                d._support = bli._support
                d._peak_idx = bli._peak_idx
                d._peak_val = bli._peak_val
                d._peak_pos = bli._peak_pos + shift
                d._ymax = bli._ymax
                d._fwhm = bli._fwhm
                d._func = _FastLinearInterp(bli._func.x + shift, bli._func.y, _BIG_NUM)
                d._effective_support = None
                node.joint_pos_Lx = d
            else:
                x = bli._func.x + shift
                y = bli._peak_val + bli._func.y
                if has_merger:
                    y = y - merger_model.integral_merger_rate(shift)
                node.joint_pos_Lx = Dist(
                    x, y, min_width=min_width, is_log=True, kind="linear", assume_sorted=True
                )
            if debug:
                node.joint_pos_Cx = Dist(
                    bli._func.x + shift, bli._func.x, min_width=min_width, kind="linear", assume_sorted=True
                )
            else:
                node.joint_pos_Cx = True
            node.joint_inverse_cdf = _LazyInverseCDF(None, None, delta_pos=shift)
        else:
            msgs_to_multiply = [dc] if dc is not None else []
            for child in node.clades:
                if child.joint_pos_Lx is not None:
                    msgs_to_multiply.append(child.joint_pos_Lx)

            if has_merger:
                time_points = np.unique(np.concatenate([msg.x for msg in msgs_to_multiply]))
                if not node.clades:
                    msgs_to_multiply.append(
                        Dist(
                            time_points,
                            -merger_model.integral_merger_rate(time_points),
                            is_log=True,
                            assume_sorted=True,
                        )
                    )
                else:
                    msgs_to_multiply.append(merger_model.node_contribution(node, time_points))

            n_msgs = len(msgs_to_multiply)
            if n_msgs == 0:
                node.joint_pos_Lx = None
                node.joint_pos_Cx = None
                continue
            elif n_msgs > 1:
                subtree_distribution = Dist.multiply(msgs_to_multiply)
            else:
                subtree_distribution = msgs_to_multiply[0]

            if node.up is None:
                if has_merger:
                    subtree_distribution = Dist.multiply(
                        [
                            subtree_distribution,
                            Dist(
                                subtree_distribution.x,
                                merger_model.integral_merger_rate(subtree_distribution.x),
                                is_log=True,
                                assume_sorted=True,
                            ),
                        ]
                    )
                subtree_distribution._adjust_grid(rel_tol=self.rel_tol_prune)
                node.time_before_present = subtree_distribution.peak_pos
                node.joint_pos_Lx = subtree_distribution
                node.joint_pos_Cx = None
                node.clock_length = node.branch_length
            else:
                res, res_t = _ttni.NodeInterpolator.convolve(
                    subtree_distribution,
                    node.branch_length_interpolator,
                    max_or_integral="max",
                    inverse_time=True,
                    n_grid_points=self.node_grid_points,
                    n_integral=self.n_integral,
                    rel_tol=self.rel_tol_refine,
                )
                res._adjust_grid(rel_tol=self.rel_tol_prune)
                node.joint_pos_Lx = res
                node.joint_pos_Cx = res_t

            if isinstance(subtree_distribution, Dist) and not subtree_distribution._delta:
                node.joint_inverse_cdf = _LazyInverseCDF(
                    subtree_distribution._func.x, subtree_distribution._func.y
                )

    self.logger("ClockTree - Joint reconstruction:  Propagating root -> leaves...", 2)
    neg_tol = -2.0 * _TINY_NUM
    for node in preorder:
        if node.up is None:
            continue
        cx = node.joint_pos_Cx
        if cx is None:
            if has_merger:
                bli = node.branch_length_interpolator
                merger_cost = _ttdist.Distribution(
                    bli.x,
                    merger_model.cost(node.time_before_present, bli.x, multiplicity=len(node.up.clades)),
                    is_log=True,
                    assume_sorted=True,
                )
                node.branch_length = _ttdist.Distribution.multiply([merger_cost, bli]).peak_pos
            else:
                node.branch_length = node.branch_length_interpolator.peak_pos
        elif node.date_constraint is not None and node.date_constraint.is_delta:
            node.branch_length = node.up.time_before_present - node.date_constraint.peak_pos
        elif isinstance(cx, _ttdist.Distribution):
            t_up = node.up.time_before_present
            node.branch_length = cx(t_up if t_up >= cx._xmin else cx._xmin)

        if node.branch_length < 0:
            if node.branch_length > neg_tol:
                self.logger(
                    f"ClockTree - Joint reconstruction: correcting rounding error of {node.name} bl={node.branch_length:1.2e}",
                    4,
                )
            else:
                self.logger(
                    f"ClockTree - Joint reconstruction: NEGATIVE BRANCH LENGTH {node.name} bl={node.branch_length:1.2e}",
                    2,
                    warn=True,
                )
            node.branch_length = 0

        node.time_before_present = node.up.time_before_present - node.branch_length
        node.clock_length = node.branch_length

    if not debug:
        for node in preorder:
            del node.joint_pos_Lx
            del node.joint_pos_Cx


def _fast_setup_TreeRegression(self, covariation=True):
    def tip_value(x):
        if x.clades or (x.bad_branch is not False):
            return None
        rdc = x.raw_date_constraint
        t = type(rdc)
        if t is float or t is int:
            return float(rdc)
        return float(np.mean(rdc))

    branch_value = lambda x: x.mutation_length
    if covariation:
        om = self.one_mutation
        slack_term = self.tip_slack ** 2 * om
        branch_variance = lambda x: (
            (
                (max(0.0, x.clock_length) if hasattr(x, "clock_length") else x.mutation_length)
                + (slack_term if not x.clades else 0.0)
            )
            * om
        )
    else:
        branch_variance = lambda x: 1.0 if not x.clades else 0.0

    Treg = _ttreg.TreeRegression(
        self.tree, tip_value=tip_value, branch_value=branch_value, branch_variance=branch_variance
    )
    Treg.valid_confidence = covariation
    return Treg


def _fast_get_clock_model(self, covariation=True, slope=None):
    self.logger(f"ClockTree.get_clock_model: estimating clock model with covariation={covariation}", 3)
    Treg = self.setup_TreeRegression(covariation=covariation)
    self.clock_model = Treg.regression(slope=slope)
    if not np.isfinite(self.clock_model["slope"]):
        raise ValueError(
            "Clock rate estimation failed. If your data lacks temporal signal, please specify the rate explicitly!"
        )
    if not Treg.valid_confidence or (slope is not None):
        if "cov" in self.clock_model:
            self.clock_model.pop("cov")
        self.clock_model["valid_confidence"] = False
    else:
        self.clock_model["valid_confidence"] = True
    self.date2dist = _tt_DateConversion.from_regression(self.clock_model)


def _fast_init_date_constraints(self, clock_rate=None, **kwarks):
    self.logger("ClockTree.init_date_constraints...", 2)
    self.tree.coalescent_joint_LH = 0
    if self.aln and (not self.sequence_reconstruction):
        self.infer_ancestral_sequences(
            "probabilistic", marginal=self.branch_length_mode == "marginal", sample_from_profile="root", **kwarks
        )

    self.logger("ClockTree.init_date_constraints: Initializing branch length interpolation objects...", 2)
    postorder = _iter_postorder(self.tree.root)
    n_with_cl = 0
    n_nonroot = 0
    bl_mode = self.branch_length_mode
    gtr = self.gtr
    min_width = self.min_width
    one_mutation = self.one_mutation
    branch_grid_points = self.branch_grid_points
    base_mult = self.data.multiplicity()

    for node in postorder:
        if node.up is None:
            node.branch_length_interpolator = None
            continue
        n_nonroot += 1
        if hasattr(node, "clock_length"):
            n_with_cl += 1
        prev_bli = getattr(node, "branch_length_interpolator", None)
        gamma = prev_bli.gamma if prev_bli is not None else 1.0

        if bl_mode == "marginal":
            node.profile_pair = self.marginal_branch_profile(node)
        elif bl_mode == "joint" and (not hasattr(node, "branch_state")):
            self.add_branch_state(node)

        mult = base_mult if node.mask is None else self.data.multiplicity(mask=node.mask)
        if bl_mode == "joint" and prev_bli is not None and prev_bli._gamma == 1.0 and gamma == 1.0:
            pkey = getattr(prev_bli, "_zyme_bli_key", None)
            if (
                pkey is not None
                and pkey[0] is node.branch_state
                and pkey[1] == node.mutation_length
                and pkey[2] is gtr
                and pkey[3] is gtr.v
                and pkey[4] == gtr.mu
                and pkey[5] == one_mutation
                and pkey[6] == min_width
                and pkey[7] == branch_grid_points
                and pkey[8] is mult
            ):
                continue

        bli = _ttbli.BranchLenInterpolator(
            node,
            gtr,
            pattern_multiplicity=mult,
            min_width=min_width,
            one_mutation=one_mutation,
            branch_length_mode=bl_mode,
            n_grid_points=branch_grid_points,
        )
        if bl_mode == "joint":
            bli._zyme_bli_key = (
                node.branch_state,
                node.mutation_length,
                gtr,
                gtr.v,
                gtr.mu,
                one_mutation,
                min_width,
                branch_grid_points,
                mult,
            )
        if gamma != 1.0:
            bli.gamma = gamma
        node.branch_length_interpolator = bli

    use_cov = (n_with_cl > n_nonroot * 0.7) and self.use_covariation
    self.get_clock_model(covariation=use_cov, slope=clock_rate)

    self.logger("ClockTree.init_date_constraints: node date constraints objects...", 2)
    is_std_d2d = type(self.date2dist) is _tt_DateConversion
    now = _tt_numeric_date() if is_std_d2d else 0.0
    abs_rate = abs(self.date2dist.clock_rate) if is_std_d2d else 0.0
    for node in postorder:
        rdc = getattr(node, "raw_date_constraint", None)
        if rdc is not None:
            if np.isscalar(rdc):
                tbp = (now - float(rdc)) * abs_rate if is_std_d2d else self.date2dist.get_time_before_present(rdc)
                node.date_constraint = _ttdist.Distribution.delta_function(tbp, weight=1.0, min_width=min_width)
            else:
                rdc_arr = np.asarray(rdc, dtype=np.float64)
                tbp = (now - rdc_arr) * abs_rate if is_std_d2d else self.date2dist.get_time_before_present(rdc_arr)
                node.date_constraint = _ttdist.Distribution(tbp, np.ones_like(tbp), is_log=False, min_width=min_width)
            if getattr(node, "bad_branch", False) is True:
                self.logger(
                    "ClockTree.init_date_constraints -- WARNING: Branch is marked as bad"
                    ", excluding it from the optimization process."
                    " Date constraint will be ignored!",
                    4,
                    warn=True,
                )
        else:
            node.raw_date_constraint = None
            node.date_constraint = None


def _fast_convert_dates(self):
    now = _tt_numeric_date()
    to_years = self.date2dist.to_years
    real_dates = self.real_dates
    md_norm = _MD_NORMAL
    md_leap = _MD_LEAP
    for node in _iter_preorder(self.tree.root):
        years_bp = to_years(node.time_before_present)
        if years_bp < 0 and real_dates:
            if not hasattr(node, "bad_branch") or node.bad_branch is False:
                self.logger(
                    'ClockTree.convert_dates -- WARNING: The node is later than today, but it is not '
                    'marked as "BAD", which indicates the error in the '
                    'likelihood optimization.',
                    4,
                    warn=True,
                )
            else:
                self.logger(
                    'ClockTree.convert_dates -- WARNING: node which is marked as "BAD" optimized '
                    'later than present day',
                    4,
                    warn=True,
                )
        nd = now - years_bp
        node.numdate = nd
        if 1.0 <= nd < 9999.0:
            yr = int(nd)
            leap = (yr % 4 == 0) and (yr % 100 != 0 or yr % 400 == 0)
            diy = 366 if leap else 365
            d = int(((nd % 1.0) + 1e-10) * diy)
            if 0 <= d < diy:
                node.date = f"{yr:04d}{(md_leap if leap else md_norm)[d]}"
                continue
        node.date = _orig_datestring_from_numeric(nd)


# ============================================================
# 8. Bio.Phylo.BaseTree.TreeMixin.find_clades (fast preorder/postorder)
# ============================================================

def _fast_gen_preorder(root, terminal):
    stack = [root]
    pop = stack.pop
    extend = stack.extend
    if terminal is None:
        while stack:
            n = pop()
            yield n
            cl = n.clades
            if cl:
                extend(cl[::-1])
    elif terminal:
        while stack:
            n = pop()
            cl = n.clades
            if cl:
                extend(cl[::-1])
            else:
                yield n
    else:
        while stack:
            n = pop()
            cl = n.clades
            if cl:
                yield n
                extend(cl[::-1])


def _fast_gen_postorder(root, terminal):
    stack = [(root, False)]
    pop = stack.pop
    append = stack.append
    while stack:
        n, visited = pop()
        if visited:
            if terminal is None or ((not n.clades) == terminal):
                yield n
        else:
            cl = n.clades
            if cl:
                append((n, True))
                for c in reversed(cl):
                    append((c, False))
            else:
                if terminal is None or terminal:
                    yield n


def _fast_find_clades(self, target=None, terminal=None, order="preorder", **kwargs):
    if target is None and not kwargs:
        if order == "preorder":
            return _fast_gen_preorder(self.root, terminal)
        elif order == "postorder":
            return _fast_gen_postorder(self.root, terminal)
    return _ORIG_FIND_CLADES(self, target=target, terminal=terminal, order=order, **kwargs)


# ============================================================
# Smoke recipe (matches task.yaml::signature & evaluate.py)
# ============================================================

_SMOKE_RUN_KWARGS = dict(
    root="best",
    infer_gtr=True,
    relaxed_clock=None,
    resolve_polytomies=True,
    stochastic_resolve=False,
    Tc=0.0,
    max_iter=2,
    fixed_clock_rate=None,
    n_iqd=4.0,
    clock_filter_method="residual",
    time_marginal="never",
    vary_rate=False,
    branch_length_mode="auto",
    reconstruct_tip_states=False,
    use_covariation=False,
    method_anc="probabilistic",
)


def _smoke_load(task_dir, tier):
    import yaml

    raw_threads = os.environ.get("ZYME_THREADS")
    n_threads = str(max(1, int(raw_threads))) if raw_threads else "1"
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, n_threads)

    with open(os.path.join(task_dir, "task.yaml"), encoding="utf-8") as f:
        task = yaml.safe_load(f)
    ds = next(d for d in task["datasets"] if d["tier"] == tier)
    data_dir = None
    if os.environ.get("ZYME_REMOTE_WORKER") == "1":
        raw_overlay = os.environ.get("ZYME_REMOTE_DATA_PATHS_JSON", "")
        if raw_overlay:
            overlay = json.loads(raw_overlay)
            candidate = overlay.get(tier) or overlay.get(str(ds.get("name", "")))
            if isinstance(candidate, str) and candidate:
                data_dir = candidate
    if data_dir is None:
        data_dir = resolve_dataset_path(task_dir, ds["path"])

    seed = int(os.environ.get("ZYME_RANDOM_SEED") or "42")
    dates = _tt_parse_dates(os.path.join(data_dir, "dates.csv"))
    gtr = GTR.standard("jc", alphabet="nuc")
    tt = TreeTime(
        dates=dates,
        tree=os.path.join(data_dir, "tree.nwk"),
        aln=os.path.join(data_dir, "aln.fasta"),
        gtr=gtr,
        seq_len=None,
        verbose=1,
        fill_overhangs=True,
        branch_length_mode="auto",
        rng_seed=seed,
    )
    return {"tt": tt}


def _smoke_call(inputs):
    tt = inputs["tt"]
    tt.run(**_SMOKE_RUN_KWARGS)
    return tt


def _smoke_save(result, dir, **kwargs):
    tt = result
    clade_hash, numdate, mutation_length = [], [], []
    for node in tt.tree.get_nonterminals():
        tips = sorted(t.name for t in node.get_terminals())
        clade_hash.append(hashlib.sha1("\n".join(tips).encode()).hexdigest())
        numdate.append(float(node.numdate))
        mutation_length.append(float(node.mutation_length))

    np.savez(
        os.path.join(dir, "nodes.npz"),
        clade_hash=np.array(clade_hash, dtype="<U40"),
        numdate=np.array(numdate, dtype=np.float64),
        mutation_length=np.array(mutation_length, dtype=np.float64),
    )
    summary = {
        "clock_rate": float(tt.clock_model["slope"]),
        "clock_rval": float(tt.clock_model["r_val"]),
        "root_numdate": float(tt.tree.root.numdate),
        "n_tips": int(tt.tree.count_terminals()),
        "n_internal": len(clade_hash),
        "n_bad_branches": int(sum(1 for n in tt.tree.find_clades() if getattr(n, "bad_branch", False))),
        "gtr_mu": float(tt.gtr.mu),
    }
    with open(os.path.join(dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


register_patch(
    name="treetime",
    targets=[
        ("treetime.node_interpolator.NodeInterpolator", "convolve", _fast_ni_convolve),
        ("treetime.branch_len_interpolator.BranchLenInterpolator", "__init__", _fast_bli_init),
        ("treetime.gtr.GTR", "optimal_t_compressed", _fast_optimal_t_compressed),
        ("treetime.gtr.GTR", "state_pair", _fast_state_pair),
        ("treetime.treeanc.TreeAnc", "_ml_anc_joint", _fast_ml_anc_joint),
        ("treetime.treeanc.TreeAnc", "infer_gtr", _fast_infer_gtr),
        ("treetime.treeanc.TreeAnc", "prepare_tree", _fast_prepare_tree),
        ("treetime.treeanc.TreeAnc", "_prepare_nodes", _fast_prepare_nodes),
        ("treetime.treeanc.TreeAnc", "optimize_branch_lengths_joint", _fast_optimize_branch_lengths_joint),
        ("treetime.treeanc.TreeAnc", "add_branch_state", _fast_add_branch_state),
        ("treetime.treetime.TreeTime", "_poly", _fast_tt_poly),
        ("treetime.distribution.Distribution", "__init__", _fast_dist_init),
        ("treetime.distribution.Distribution", "__call__", _fast_dist_call),
        ("treetime.distribution.Distribution", "calc_effective_support", _fast_dist_calc_effective_support),
        ("treetime.distribution.Distribution", "x_rescale", _fast_dist_x_rescale),
        ("treetime.distribution.Distribution", "_adjust_grid", _fast_dist_adjust_grid),
        ("treetime.distribution.Distribution", "multiply", _fast_dist_multiply),
        ("treetime.treeregression.TreeRegression", "__init__", _fast_tr_init),
        ("treetime.treeregression.TreeRegression", "_calculate_averages", _fast_tr_calculate_averages),
        ("treetime.treeregression.TreeRegression", "_optimal_root_along_branch", _fast_tr_optimal_root_along_branch),
        ("treetime.treeregression.TreeRegression", "explained_variance", _fast_tr_explained_variance),
        ("treetime.treeregression.TreeRegression", "regression", _fast_tr_regression),
        ("treetime.treeregression.TreeRegression", "find_best_root", _fast_tr_find_best_root),
        ("treetime.treeregression.TreeRegression", "optimal_reroot", _fast_optimal_reroot),
        ("treetime.clock_tree.ClockTree", "_ml_t_joint", _fast_ml_t_joint),
        ("treetime.clock_tree.ClockTree", "setup_TreeRegression", _fast_setup_TreeRegression),
        ("treetime.clock_tree.ClockTree", "get_clock_model", _fast_get_clock_model),
        ("treetime.clock_tree.ClockTree", "init_date_constraints", _fast_init_date_constraints),
        ("treetime.clock_tree.ClockTree", "convert_dates", _fast_convert_dates),
        ("Bio.Phylo.BaseTree.TreeMixin", "find_clades", _fast_find_clades),
    ],
    bind=_bind_treetime,
    smoke={"load": _smoke_load, "call": _smoke_call, "save": _smoke_save},
    tested_against="phylo-treetime 0.12.1",
    tested_upstream_versions={"treetime": ["0.12.1"]},
    source_version=_source_version,
)
