"""Accelerated cooltools.insulation patch for autozyme."""
from __future__ import annotations

from functools import partial
import logging
import math
import mmap
import os
from pathlib import Path
import re
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd

from autozyme._core import register_patch

_ORIG_INSULATION = None
_ORIG_CALC_INS = None
_ORIG_GET_N_PIXELS = None
_ORIG_FIND_BOUNDARIES = None
_ORIG_FIND_PEAK_PROM = None

_NUMBA_SCAN_CSR = None
_NUMBA_SCAN_CSR_BAL = None
_NUMBA_FIN_DIFF = None
_NUMBA_PROM_STACK = None


def _subprof_enabled() -> bool:
    return os.environ.get("ZYME_PROFILE") == "1"


def _emit_subprof(name: str, dt: float) -> None:
    print(f"[subprofile] {name}: {dt:.4f}s", file=sys.stderr, flush=True)


def _native_disabled() -> bool:
    return os.environ.get("AUTOZYME_DISABLE_NATIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _init_numba_kernels():
    global _NUMBA_SCAN_CSR, _NUMBA_SCAN_CSR_BAL, _NUMBA_FIN_DIFF, _NUMBA_PROM_STACK
    if _native_disabled():
        _NUMBA_SCAN_CSR = None
        _NUMBA_SCAN_CSR_BAL = None
        _NUMBA_FIN_DIFF = None
        _NUMBA_PROM_STACK = None
        return False
    if (
        _NUMBA_SCAN_CSR is not None
        and _NUMBA_SCAN_CSR_BAL is not None
        and _NUMBA_FIN_DIFF is not None
        and _NUMBA_PROM_STACK is not None
    ):
        return True
    try:
        import numba
        from numba import types
    except Exception:
        _NUMBA_SCAN_CSR = None
        _NUMBA_SCAN_CSR_BAL = None
        _NUMBA_FIN_DIFF = None
        _NUMBA_PROM_STACK = None
        return False

    i64_1d_ro = types.Array(types.int64, 1, "C", readonly=True)
    i32_1d_ro = types.Array(types.int32, 1, "C", readonly=True)
    f64_1d_ro = types.Array(types.float64, 1, "C", readonly=True)
    f64_2d_rw = types.Array(types.float64, 2, "C", readonly=False)
    i64_2d_rw = types.Array(types.int64, 2, "C", readonly=False)

    sig_i32 = types.void(
        i64_1d_ro, types.int64, i64_1d_ro, i32_1d_ro, f64_1d_ro,
        types.boolean, types.boolean,
        types.int64, types.int64, types.int64, types.int64, types.int64,
        i64_1d_ro, types.int64, types.int64,
        f64_2d_rw, i64_2d_rw, f64_2d_rw, i64_2d_rw,
    )
    sig_f64 = types.void(
        i64_1d_ro, types.int64, i64_1d_ro, f64_1d_ro, f64_1d_ro,
        types.boolean, types.boolean,
        types.int64, types.int64, types.int64, types.int64, types.int64,
        i64_1d_ro, types.int64, types.int64,
        f64_2d_rw, i64_2d_rw, f64_2d_rw, i64_2d_rw,
    )

    @numba.njit([sig_i32, sig_f64], cache=False, boundscheck=False)
    def _scan_csr_diamond(
        offsets,
        p0,
        b2,
        cnt,
        weights,
        has_weight,
        need_counts,
        c0,
        c1,
        lo_bin_id,
        r_start,
        D,
        win_bins,
        max_diag,
        shift,
        diff_bal,
        diff_nnz_bal,
        diff_cnt,
        diff_nnz_cnt,
    ):
        n_rows = len(offsets) - 1
        n_wins = len(win_bins)
        for r_loc in range(n_rows):
            r_glob = r_start + r_loc
            i = r_glob - lo_bin_id
            if has_weight:
                wi = weights[i]
                row_bad = math.isnan(wi)
                if row_bad and not need_counts:
                    continue
            else:
                wi = 1.0
                row_bad = False

            s_idx = offsets[r_loc] - p0
            e_idx = offsets[r_loc + 1] - p0
            max_b2 = r_glob + max_diag
            if max_b2 >= c1:
                max_b2 = c1 - 1
            min_b2 = r_glob + D
            if min_b2 < c0:
                min_b2 = c0

            for idx in range(s_idx, e_idx):
                b2_val = b2[idx]
                if b2_val < min_b2 or b2_val > max_b2:
                    continue
                j = b2_val - lo_bin_id
                d = b2_val - r_glob
                c_val = float(cnt[idx])

                bal_valid = False
                bal_val = 0.0
                if has_weight and not row_bad:
                    wj = weights[j]
                    if not math.isnan(wj):
                        bal_val = (c_val * wi) * wj
                        if not math.isnan(bal_val):
                            bal_valid = True

                if not bal_valid and not need_counts:
                    continue

                for w_idx in range(n_wins):
                    W = win_bins[w_idx]
                    if d > 2 * (W - 1):
                        continue
                    klo = i if i >= j - (W - 1) else j - (W - 1)
                    khi = j if j <= i + (W - 1) else i + (W - 1)
                    if bal_valid:
                        for k in range(klo, khi + 1):
                            diff_bal[w_idx, k] += bal_val
                    if need_counts:
                        for k in range(klo, khi + 1):
                            diff_cnt[w_idx, k] += c_val

    sig_bal_i32 = types.void(
        i64_1d_ro, types.int64, i64_1d_ro, i32_1d_ro, f64_1d_ro,
        types.int64, types.int64, types.int64, types.int64, types.int64,
        i64_1d_ro, i64_1d_ro, types.int64, types.int64,
        f64_2d_rw, i64_2d_rw,
    )
    sig_bal_f64 = types.void(
        i64_1d_ro, types.int64, i64_1d_ro, f64_1d_ro, f64_1d_ro,
        types.int64, types.int64, types.int64, types.int64, types.int64,
        i64_1d_ro, i64_1d_ro, types.int64, types.int64,
        f64_2d_rw, i64_2d_rw,
    )

    @numba.njit([sig_bal_i32, sig_bal_f64], cache=False, boundscheck=False)
    def _scan_csr_diamond_bal(
        offsets,
        p0,
        b2,
        cnt,
        weights,
        c0,
        c1,
        lo_bin_id,
        r_start,
        D,
        win_m1,
        win_maxd,
        max_diag,
        shift,
        diff_bal,
        diff_nnz_bal,
    ):
        n_rows = len(offsets) - 1
        n_wins = len(win_m1)
        for r_loc in range(n_rows):
            r_glob = r_start + r_loc
            i = r_glob - lo_bin_id
            wi = weights[i]
            if math.isnan(wi):
                continue

            s_idx = offsets[r_loc] - p0
            e_idx = offsets[r_loc + 1] - p0
            max_b2 = r_glob + max_diag
            if max_b2 >= c1:
                max_b2 = c1 - 1
            min_b2 = r_glob + D
            if min_b2 < c0:
                min_b2 = c0

            for idx in range(s_idx, e_idx):
                b2_val = b2[idx]
                if b2_val < min_b2 or b2_val > max_b2:
                    continue
                j = b2_val - lo_bin_id
                wj = weights[j]
                if math.isnan(wj):
                    continue
                bal_val = (float(cnt[idx]) * wi) * wj
                if math.isnan(bal_val):
                    continue
                d = b2_val - r_glob

                for w_idx in range(n_wins):
                    if d > win_maxd[w_idx]:
                        continue
                    wm1 = win_m1[w_idx]
                    klo = i if i >= j - wm1 else j - wm1
                    khi = j if j <= i + wm1 else i + wm1
                    for k in range(klo, khi + 1):
                        diff_bal[w_idx, k] += bal_val

    f64_2d_ro = types.Array(types.float64, 2, "C", readonly=True)
    i64_2d_ro = types.Array(types.int64, 2, "C", readonly=True)
    sig_fin = types.Array(types.float64, 2, "C")(
        f64_2d_ro, i64_2d_ro, types.int64, types.int64, types.int64
    )

    @numba.njit([sig_fin], cache=False, boundscheck=False)
    def _finalize_block_diff_nb(diff_2d, diff_nnz_2d, N, nblocks, B):
        n_wins = diff_2d.shape[0]
        out = np.empty((n_wins, N), dtype=np.float64)
        for w_idx in range(n_wins):
            for k in range(N):
                out[w_idx, k] = diff_2d[w_idx, k]
        return out

    sig_prom = types.Tuple(
        (types.Array(types.int64, 1, "C"), types.Array(types.float64, 1, "C"))
    )(f64_1d_ro)

    @numba.njit([sig_prom], cache=False, boundscheck=False)
    def _prom_monotonic_stack(arr_nonans):
        m = len(arr_nonans)
        n_max = 0
        for k in range(1, m - 1):
            v = arr_nonans[k]
            if v > arr_nonans[k - 1] and v > arr_nonans[k + 1]:
                n_max += 1
        loc_max = np.empty(n_max, dtype=np.int64)
        is_max = np.zeros(m, dtype=np.uint8)
        min_loc_min = math.inf
        has_loc_min = False
        mi = 0
        for k in range(1, m - 1):
            v = arr_nonans[k]
            if v > arr_nonans[k - 1] and v > arr_nonans[k + 1]:
                loc_max[mi] = k
                is_max[k] = 1
                mi += 1
            if v < arr_nonans[k - 1] and v < arr_nonans[k + 1]:
                if v < min_loc_min:
                    min_loc_min = v
                has_loc_min = True

        if n_max == 0:
            return loc_max, np.empty(0, dtype=np.float64)

        left_prom = np.full(n_max, math.nan, dtype=np.float64)
        right_prom = np.full(n_max, math.nan, dtype=np.float64)
        has_left = np.zeros(n_max, dtype=np.uint8)
        has_right = np.zeros(n_max, dtype=np.uint8)

        st_val = np.empty(m, dtype=np.float64)
        st_min = np.empty(m, dtype=np.float64)

        top = -1
        mi = 0
        for k in range(m):
            v = arr_nonans[k]
            cur_min = math.inf
            while top >= 0 and st_val[top] <= v:
                if st_min[top] < cur_min:
                    cur_min = st_min[top]
                if st_val[top] < cur_min:
                    cur_min = st_val[top]
                top -= 1
            if is_max[k] == 1:
                if top >= 0:
                    ml = st_min[top] if st_min[top] < cur_min else cur_min
                    if st_val[top] < ml:
                        ml = st_val[top]
                    left_prom[mi] = v - ml
                    has_left[mi] = 1
                mi += 1
            if top >= 0:
                if cur_min < st_min[top]:
                    st_min[top] = cur_min
                if v < st_min[top]:
                    st_min[top] = v
            top += 1
            st_val[top] = v
            st_min[top] = math.inf

        top = -1
        mi = n_max - 1
        for k in range(m - 1, -1, -1):
            v = arr_nonans[k]
            cur_min = math.inf
            while top >= 0 and st_val[top] <= v:
                if st_min[top] < cur_min:
                    cur_min = st_min[top]
                if st_val[top] < cur_min:
                    cur_min = st_val[top]
                top -= 1
            if is_max[k] == 1:
                if top >= 0:
                    mr = st_min[top] if st_min[top] < cur_min else cur_min
                    if st_val[top] < mr:
                        mr = st_val[top]
                    right_prom[mi] = v - mr
                    has_right[mi] = 1
                mi -= 1
            if top >= 0:
                if cur_min < st_min[top]:
                    st_min[top] = cur_min
                if v < st_min[top]:
                    st_min[top] = v
            top += 1
            st_val[top] = v
            st_min[top] = math.inf

        proms = np.empty(n_max, dtype=np.float64)
        first_global = -1
        for i in range(n_max):
            hl = has_left[i]
            hr = has_right[i]
            if hl and hr:
                lp = left_prom[i]
                rp = right_prom[i]
                proms[i] = lp if lp < rp else rp
            elif hl:
                proms[i] = left_prom[i]
            elif hr:
                proms[i] = right_prom[i]
            else:
                proms[i] = math.nan
                if first_global == -1:
                    first_global = i

        if first_global != -1:
            gval = arr_nonans[loc_max[first_global]]
            if has_loc_min:
                proms[first_global] = gval - min_loc_min
            else:
                mn = arr_nonans[0]
                for k in range(1, m):
                    if arr_nonans[k] < mn:
                        mn = arr_nonans[k]
                proms[first_global] = gval - mn

        return loc_max, proms

    _NUMBA_SCAN_CSR = _scan_csr_diamond
    _NUMBA_SCAN_CSR_BAL = _scan_csr_diamond_bal
    _NUMBA_FIN_DIFF = _finalize_block_diff_nb
    _NUMBA_PROM_STACK = _prom_monotonic_stack
    return True


def _prom_monotonic_stack_py(arr_nonans):
    """Pure-Python O(N) monotonic-stack peak prominence (native fallback)."""
    vals = arr_nonans.tolist()
    m = len(vals)
    loc_max = []
    is_max = bytearray(m)
    min_loc_min = math.inf
    has_loc_min = False
    for k in range(1, m - 1):
        v = vals[k]
        if v > vals[k - 1] and v > vals[k + 1]:
            loc_max.append(k)
            is_max[k] = 1
        if v < vals[k - 1] and v < vals[k + 1]:
            if v < min_loc_min:
                min_loc_min = v
            has_loc_min = True

    n_max = len(loc_max)
    if n_max == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    left_prom = [math.nan] * n_max
    right_prom = [math.nan] * n_max
    has_left = bytearray(n_max)
    has_right = bytearray(n_max)

    st_val = []
    st_min = []
    mi = 0
    for k in range(m):
        v = vals[k]
        cur_min = math.inf
        while st_val and st_val[-1] <= v:
            sm = st_min.pop()
            sv = st_val.pop()
            if sm < cur_min:
                cur_min = sm
            if sv < cur_min:
                cur_min = sv
        if is_max[k]:
            if st_val:
                ml = st_min[-1] if st_min[-1] < cur_min else cur_min
                if st_val[-1] < ml:
                    ml = st_val[-1]
                left_prom[mi] = v - ml
                has_left[mi] = 1
            mi += 1
        if st_val:
            if cur_min < st_min[-1]:
                st_min[-1] = cur_min
            if v < st_min[-1]:
                st_min[-1] = v
        st_val.append(v)
        st_min.append(math.inf)

    st_val.clear()
    st_min.clear()
    mi = n_max - 1
    for k in range(m - 1, -1, -1):
        v = vals[k]
        cur_min = math.inf
        while st_val and st_val[-1] <= v:
            sm = st_min.pop()
            sv = st_val.pop()
            if sm < cur_min:
                cur_min = sm
            if sv < cur_min:
                cur_min = sv
        if is_max[k]:
            if st_val:
                mr = st_min[-1] if st_min[-1] < cur_min else cur_min
                if st_val[-1] < mr:
                    mr = st_val[-1]
                right_prom[mi] = v - mr
                has_right[mi] = 1
            mi -= 1
        if st_val:
            if cur_min < st_min[-1]:
                st_min[-1] = cur_min
            if v < st_min[-1]:
                st_min[-1] = v
        st_val.append(v)
        st_min.append(math.inf)

    proms = np.empty(n_max, dtype=np.float64)
    first_global = -1
    for i in range(n_max):
        if has_left[i] and has_right[i]:
            lp = left_prom[i]
            rp = right_prom[i]
            proms[i] = lp if lp < rp else rp
        elif has_left[i]:
            proms[i] = left_prom[i]
        elif has_right[i]:
            proms[i] = right_prom[i]
        else:
            proms[i] = math.nan
            if first_global == -1:
                first_global = i

    if first_global != -1:
        gval = vals[loc_max[first_global]]
        proms[first_global] = gval - (min_loc_min if has_loc_min else min(vals))

    return np.asarray(loc_max, dtype=np.int64), proms


def _find_peak_prominence_fast(arr, max_dist=None):
    """Exact O(N) monotonic-stack topographic prominence (0-ULP on float64 vs upstream)."""
    arr_np = np.asarray(arr)
    n = len(arr_np)
    if max_dist is not None and int(max_dist) < n:
        return _ORIG_FIND_PEAK_PROM(arr_np, max_dist=max_dist)
    if n < 3:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    arr_f = np.asarray(arr_np, dtype=np.float64)
    valid = ~np.isnan(arr_f)
    arr_nonans = np.ascontiguousarray(arr_f[valid], dtype=np.float64)
    if len(arr_nonans) < 3:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    idx_map = np.flatnonzero(valid)
    if (not _native_disabled()) and (_NUMBA_PROM_STACK is not None):
        lm, proms = _NUMBA_PROM_STACK(arr_nonans)
    else:
        lm, proms = _prom_monotonic_stack_py(arr_nonans)
    return idx_map[lm], proms


def _prepare():
    import cooltools
    import cooltools.api.insulation as ins_mod
    import cooltools.lib.peaks as peaks_mod

    global _ORIG_INSULATION, _ORIG_CALC_INS, _ORIG_GET_N_PIXELS, _ORIG_FIND_BOUNDARIES
    global _ORIG_FIND_PEAK_PROM
    _ORIG_INSULATION = cooltools.insulation
    _ORIG_CALC_INS = ins_mod.calculate_insulation_score
    _ORIG_GET_N_PIXELS = ins_mod.get_n_pixels
    _ORIG_FIND_BOUNDARIES = ins_mod.find_boundaries
    _ORIG_FIND_PEAK_PROM = peaks_mod.find_peak_prominence
    _init_numba_kernels()
    return True


def _get_n_pixels_fast(bad_bin_mask, window=10, ignore_diags=2):
    """Exact O(N) prefix-sum computation of valid pixels per diamond."""
    bad = np.asarray(bad_bin_mask, dtype=bool)
    N = len(bad)
    if N == 0 or window <= 0:
        return np.zeros(N, dtype=np.float64)

    D = max(0, int(ignore_diags))
    W = int(window)
    if D > 2 * (W - 1):
        return np.zeros(N, dtype=np.float64)

    good = (~bad).astype(np.int64)
    cs = np.empty(N + 1, dtype=np.int64)
    cs[0] = 0
    np.cumsum(good, out=cs[1:])

    idx = np.arange(N, dtype=np.int64)
    left = cs[idx + 1] - cs[np.maximum(0, idx - W + 1)]
    right = cs[np.minimum(N, idx + W)] - cs[idx]
    n_pixels = left * right

    lim = min(W, D)
    for i_shift in range(lim):
        j_lim = min(W, D - i_shift)
        for j_shift in range(j_lim):
            hi = N - j_shift
            if hi > i_shift:
                n_pixels[i_shift:hi] -= good[: hi - i_shift] * good[i_shift + j_shift : N]

    return n_pixels.astype(np.float64)


def _accumulate_block_diff_numpy(klo, khi, vals, N, W):
    """Pure-NumPy block-reset difference array accumulator (native fallback)."""
    if len(klo) == 0 or N == 0:
        return np.zeros(N, dtype=np.float64)

    out = np.zeros(N, dtype=np.float64)
    lens = khi - klo + 1
    max_len = int(lens.max())
    for off in range(max_len):
        active = off < lens
        if np.any(active):
            out += np.bincount(klo[active] + off, weights=vals[active], minlength=N)
    return out


def _finalize_block_diff(diff_2d, diff_nnz_2d, N, nblocks, B):
    """Extract direct-accumulated (n_wins, N) sums (zero subtraction residue)."""
    n_wins = diff_2d.shape[0]
    return [diff_2d[w_idx, :N].copy() for w_idx in range(n_wins)]


def _partition_rows(offsets, batch_pix):
    """Split row range [0, len(offsets)-1) into contiguous chunks of <= batch_pix pixels."""
    n_rows = len(offsets) - 1
    if n_rows <= 0:
        return []
    total_pix = int(offsets[-1] - offsets[0])
    if total_pix <= 0:
        return []
    if total_pix <= batch_pix:
        return [(0, n_rows)]
    cuts = []
    oi = 0
    while oi < n_rows:
        target = offsets[oi] + batch_pix
        of = int(np.searchsorted(offsets, target, side="right")) - 1
        if of <= oi:
            of = oi + 1
        if of > n_rows:
            of = n_rows
        cuts.append((oi, of))
        oi = of
    return cuts


def _read_pixel_slice(b2_ds, cnt_ds, p0, p1, io_bufs):
    """Read pixels[p0:p1] into reusable pre-allocated buffers via h5py.read_direct."""
    n_pix = p1 - p0
    src_sel = np.s_[p0:p1]
    dst_sel = np.s_[:n_pix]

    if b2_ds.dtype == np.int64:
        b2_buf = io_bufs.get("b2")
        if b2_buf is None or len(b2_buf) < n_pix:
            b2_buf = np.empty(n_pix, dtype=np.int64)
            io_bufs["b2"] = b2_buf
        b2_ds.read_direct(b2_buf, src_sel, dst_sel)
        b2 = b2_buf[:n_pix]
    else:
        b2 = np.ascontiguousarray(b2_ds[p0:p1], dtype=np.int64)

    c_dt = cnt_ds.dtype
    if c_dt == np.int32:
        cnt_buf = io_bufs.get("cnt_i32")
        if cnt_buf is None or len(cnt_buf) < n_pix:
            cnt_buf = np.empty(n_pix, dtype=np.int32)
            io_bufs["cnt_i32"] = cnt_buf
        cnt_ds.read_direct(cnt_buf, src_sel, dst_sel)
        cnt = cnt_buf[:n_pix]
    elif c_dt == np.float64:
        cnt_buf = io_bufs.get("cnt_f64")
        if cnt_buf is None or len(cnt_buf) < n_pix:
            cnt_buf = np.empty(n_pix, dtype=np.float64)
            io_bufs["cnt_f64"] = cnt_buf
        cnt_ds.read_direct(cnt_buf, src_sel, dst_sel)
        cnt = cnt_buf[:n_pix]
    else:
        cnt = np.ascontiguousarray(cnt_ds[p0:p1], dtype=np.float64)

    return b2, cnt


def _load_chrom_meta(grp):
    """Read chromosome names, lengths, and bin offsets from an open cooler HDF5 group."""
    raw_names = grp["chroms"]["name"][:]
    chromnames = [
        c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c)
        for c in raw_names
    ]
    chrom_lens = np.asarray(grp["chroms"]["length"][:], dtype=np.int64)
    chrom_offsets = np.asarray(grp["indexes"]["chrom_offset"][:], dtype=np.int64)
    chrom_to_idx = {ch: i for i, ch in enumerate(chromnames)}
    return chromnames, chrom_to_idx, chrom_lens, chrom_offsets


def _fetch_region_bins_h5(
    grp,
    clr,
    chrom_meta,
    reg,
    name,
    clr_weight_name,
    is_bad_bin_key,
):
    """Read region bins directly from open HDF5 group, matching cooler.bins().fetch() schema."""
    chrom, start, end = reg
    chromnames, chrom_to_idx, chrom_lens, chrom_offsets = chrom_meta
    idx = chrom_to_idx.get(str(chrom))
    if idx is not None and int(start) == 0 and int(end) == int(chrom_lens[idx]):
        c0 = int(chrom_offsets[idx])
        c1 = int(chrom_offsets[idx + 1])
    else:
        c0, c1 = clr.extent(reg)
        c0, c1 = int(c0), int(c1)

    has_weight = bool(clr_weight_name)
    if c1 <= c0:
        region_bins = clr.bins().fetch(reg)
        ins_region = region_bins[["chrom", "start", "end"]].copy()
        ins_region.loc[:, "region"] = name
        if has_weight:
            weights = np.ascontiguousarray(
                region_bins[clr_weight_name].to_numpy(dtype=np.float64, copy=False)
            )
            bad_mask = np.isnan(weights)
            ins_region[is_bad_bin_key] = region_bins[clr_weight_name].isnull()
        else:
            weights = np.empty(0, dtype=np.float64)
            bad_mask = np.zeros(len(region_bins), dtype=bool)
            ins_region[is_bad_bin_key] = False
        return ins_region, weights, bad_mask, c0, c1, c0, c1

    bins_grp = grp["bins"]
    chrom_raw = bins_grp["chrom"][c0:c1]
    if not np.issubdtype(chrom_raw.dtype, np.integer):
        region_bins = clr.bins().fetch(reg)
        ins_region = region_bins[["chrom", "start", "end"]].copy()
        ins_region.loc[:, "region"] = name
        if has_weight:
            weights = np.ascontiguousarray(
                region_bins[clr_weight_name].to_numpy(dtype=np.float64, copy=False)
            )
            bad_mask = np.isnan(weights)
            ins_region[is_bad_bin_key] = region_bins[clr_weight_name].isnull()
        else:
            weights = np.empty(0, dtype=np.float64)
            bad_mask = np.zeros(len(region_bins), dtype=bool)
            ins_region[is_bad_bin_key] = False
        lo = int(region_bins.index.min())
        hi = int(region_bins.index.max()) + 1
        return ins_region, weights, bad_mask, lo, hi, c0, c1

    chrom_cat = pd.Categorical.from_codes(
        chrom_raw, categories=chromnames, ordered=True
    )
    starts = bins_grp["start"][c0:c1]
    ends = bins_grp["end"][c0:c1]
    ins_region = pd.DataFrame(
        {"chrom": chrom_cat, "start": starts, "end": ends},
        index=pd.RangeIndex(c0, c1),
    )
    ins_region["region"] = name
    if has_weight:
        weights = np.ascontiguousarray(bins_grp[clr_weight_name][c0:c1], dtype=np.float64)
        bad_mask = np.isnan(weights)
        ins_region[is_bad_bin_key] = bad_mask
    else:
        weights = np.empty(0, dtype=np.float64)
        bad_mask = np.zeros(c1 - c0, dtype=bool)
        ins_region[is_bad_bin_key] = False
    return ins_region, weights, bad_mask, c0, c1, c0, c1


def _get_region_insulation_fast(
    clr,
    is_bad_bin_key,
    clr_weight_name,
    chunksize,
    window_bp,
    min_dist_bad_bin,
    ignore_diags,
    append_raw_scores,
    verbose,
    region,
    bin_size=None,
    open_grp=None,
    io_bufs=None,
    chrom_meta=None,
):
    from cooltools.lib import numutils

    if bin_size is None:
        bin_size = clr.info["bin-size"]
    window_bins = np.ascontiguousarray(window_bp // bin_size, dtype=np.int64)

    prof = _subprof_enabled()
    t_bins0 = time.perf_counter() if prof else 0.0
    chrom, start, end, name = region
    reg = [chrom, start, end]
    has_weight = bool(clr_weight_name)

    if open_grp is not None:
        grp_ctx = None
        grp = open_grp
    else:
        grp_ctx = clr.open("r")
        grp = grp_ctx.__enter__()

    try:
        if chrom_meta is None:
            chrom_meta = _load_chrom_meta(grp)
        ins_region, weights, bad_mask, lo_bin_id, hi_bin_id, c0, c1 = _fetch_region_bins_h5(
            grp, clr, chrom_meta, reg, name, clr_weight_name, is_bad_bin_key
        )

        if verbose:
            logging.info(f"Processing region {name}")

        if min_dist_bad_bin:
            ins_region = ins_region.assign(
                dist_bad_bin=numutils.dist_to_mask(ins_region[is_bad_bin_key])
            )
        if prof:
            _emit_subprof(f"region.{name}.bins", time.perf_counter() - t_bins0)

        if len(ins_region) == 0:
            for j, win_bin in enumerate(window_bins):
                empty = np.array([], dtype=np.float64)
                ins_region[f"log2_insulation_score_{window_bp[j]}"] = empty
                ins_region[f"n_valid_pixels_{window_bp[j]}"] = empty
                if append_raw_scores:
                    ins_region[f"sum_counts_{window_bp[j]}"] = empty
                    ins_region[f"sum_balanced_{window_bp[j]}"] = empty
            return ins_region

        N = hi_bin_id - lo_bin_id
        D = max(0, int(ignore_diags))
        n_wins = len(window_bins)
        max_win = int(np.max(window_bins)) if n_wins > 0 else 0
        max_diag = 2 * (max_win - 1)

        need_counts = bool(append_raw_scores or (not has_weight))
        batch_pix = max(1, min(int(chunksize), 4_000_000))
        if io_bufs is None:
            io_bufs = {}

        use_numba = (
            (not _native_disabled())
            and (_NUMBA_SCAN_CSR is not None)
            and (lo_bin_id == c0)
            and (hi_bin_id == c1)
        )

        if max_diag >= D and c1 > c0 and n_wins > 0:
            offsets = np.ascontiguousarray(
                grp["indexes"]["bin1_offset"][c0 : c1 + 1], dtype=np.int64
            )
            b2_ds = grp["pixels"]["bin2_id"]
            cnt_ds = grp["pixels"]["count"]
            row_cuts = _partition_rows(offsets, batch_pix)

            if use_numba:
                shift = 6
                while (1 << shift) < max_win:
                    shift += 1
                B = 1 << shift
                nblocks = (N + B - 1) // B
                P = nblocks * B

                if has_weight:
                    diff_bal = np.zeros((n_wins, P + 1), dtype=np.float64)
                    diff_nnz_bal = np.zeros((n_wins, N + 1), dtype=np.int64)
                else:
                    diff_bal = np.zeros((1, 1), dtype=np.float64)
                    diff_nnz_bal = np.zeros((1, 1), dtype=np.int64)

                if need_counts:
                    diff_cnt = np.zeros((n_wins, P + 1), dtype=np.float64)
                    diff_nnz_cnt = np.zeros((n_wins, N + 1), dtype=np.int64)
                else:
                    diff_cnt = np.zeros((1, 1), dtype=np.float64)
                    diff_nnz_cnt = np.zeros((1, 1), dtype=np.int64)

                use_bal_fast = has_weight and (not need_counts) and (_NUMBA_SCAN_CSR_BAL is not None)
                if use_bal_fast:
                    win_m1 = np.ascontiguousarray(window_bins - 1, dtype=np.int64)
                    win_maxd = np.ascontiguousarray(2 * (window_bins - 1), dtype=np.int64)
                    scan_bal_fn = _NUMBA_SCAN_CSR_BAL
                else:
                    scan_fn = _NUMBA_SCAN_CSR
                t_io = 0.0
                t_kern = 0.0
                for oi, of in row_cuts:
                    p0 = int(offsets[oi])
                    p1 = int(offsets[of])
                    if p1 <= p0:
                        continue
                    t0 = time.perf_counter() if prof else 0.0
                    b2, cnt = _read_pixel_slice(b2_ds, cnt_ds, p0, p1, io_bufs)
                    if prof:
                        t1 = time.perf_counter()
                        t_io += t1 - t0
                    if use_bal_fast:
                        scan_bal_fn(
                            offsets[oi : of + 1],
                            p0,
                            b2,
                            cnt,
                            weights,
                            c0,
                            c1,
                            lo_bin_id,
                            int(c0 + oi),
                            D,
                            win_m1,
                            win_maxd,
                            int(max_diag),
                            int(shift),
                            diff_bal,
                            diff_nnz_bal,
                        )
                    else:
                        scan_fn(
                            offsets[oi : of + 1],
                            p0,
                            b2,
                            cnt,
                            weights,
                            has_weight,
                            need_counts,
                            c0,
                            c1,
                            lo_bin_id,
                            int(c0 + oi),
                            D,
                            window_bins,
                            int(max_diag),
                            int(shift),
                            diff_bal,
                            diff_nnz_bal,
                            diff_cnt,
                            diff_nnz_cnt,
                        )
                    if prof:
                        t_kern += time.perf_counter() - t1

                t_fin0 = time.perf_counter() if prof else 0.0
                sum_balanced_all = (
                    _finalize_block_diff(diff_bal, diff_nnz_bal, N, nblocks, B)
                    if has_weight
                    else [np.zeros(N, dtype=np.float64) for _ in range(n_wins)]
                )
                sum_counts_all = (
                    _finalize_block_diff(diff_cnt, diff_nnz_cnt, N, nblocks, B)
                    if need_counts
                    else None
                )
                if prof:
                    _emit_subprof(f"region.{name}.hdf5_read", t_io)
                    _emit_subprof(f"region.{name}.numba_diamond", t_kern)
                    _emit_subprof(f"region.{name}.finalize_diff", time.perf_counter() - t_fin0)
            else:
                sum_balanced_all = [np.zeros(N, dtype=np.float64) for _ in range(n_wins)]
                sum_counts_all = (
                    [np.zeros(N, dtype=np.float64) for _ in range(n_wins)]
                    if need_counts
                    else None
                )
                for oi, of in row_cuts:
                    p0 = int(offsets[oi])
                    p1 = int(offsets[of])
                    if p1 <= p0:
                        continue
                    b2 = np.asarray(b2_ds[p0:p1], dtype=np.int64)
                    cnt = np.asarray(cnt_ds[p0:p1])
                    row_lens = np.diff(offsets[oi : of + 1])
                    b1 = np.repeat(np.arange(c0 + oi, c0 + of, dtype=np.int64), row_lens)

                    d = b2 - b1
                    band_mask = (b2 >= c0) & (b2 < c1) & (d >= D) & (d <= max_diag)
                    if not np.any(band_mask):
                        continue

                    i = b1[band_mask] - lo_bin_id
                    j = b2[band_mask] - lo_bin_id
                    d_band = d[band_mask]
                    cnt_band = cnt[band_mask]

                    if has_weight:
                        bal_band = cnt_band * weights[i] * weights[j]
                        valid_bal = ~np.isnan(bal_band)
                    else:
                        bal_band = None
                        valid_bal = None

                    for w_idx, win_bin in enumerate(window_bins):
                        W = int(win_bin)
                        w_max_d = 2 * (W - 1)
                        if w_max_d < D:
                            continue
                        if w_max_d == max_diag:
                            iw, jw, cw = i, j, cnt_band
                            bw, vw = bal_band, valid_bal
                        else:
                            mw = d_band <= w_max_d
                            if not np.any(mw):
                                continue
                            iw = i[mw]
                            jw = j[mw]
                            cw = cnt_band[mw] if need_counts else None
                            bw = bal_band[mw] if has_weight else None
                            vw = valid_bal[mw] if has_weight else None

                        klo = np.maximum(iw, jw - (W - 1))
                        khi = np.minimum(jw, iw + (W - 1))

                        if need_counts:
                            sum_counts_all[w_idx] += _accumulate_block_diff_numpy(
                                klo, khi, cw.astype(np.float64, copy=False), N, W
                            )
                        if has_weight:
                            if np.all(vw):
                                sum_balanced_all[w_idx] += _accumulate_block_diff_numpy(
                                    klo, khi, bw, N, W
                                )
                            elif np.any(vw):
                                sum_balanced_all[w_idx] += _accumulate_block_diff_numpy(
                                    klo[vw], khi[vw], bw[vw], N, W
                                )
        else:
            sum_balanced_all = [np.zeros(N, dtype=np.float64) for _ in range(n_wins)]
            sum_counts_all = (
                [np.zeros(N, dtype=np.float64) for _ in range(n_wins)]
                if need_counts
                else None
            )
    finally:
        if grp_ctx is not None:
            grp_ctx.__exit__(None, None, None)

    for j, win_bin in enumerate(window_bins):
        W = int(win_bin)
        n_pixels = _get_n_pixels_fast(bad_mask, window=W, ignore_diags=ignore_diags)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if has_weight:
                score = sum_balanced_all[j] / n_pixels
            else:
                score = sum_counts_all[j] / n_pixels
            score /= np.nanmedian(score)
            score[score == 0] = np.nan
            ins_track = np.log2(score)

        ins_track[~np.isfinite(ins_track)] = np.nan

        ins_region[f"log2_insulation_score_{window_bp[j]}"] = ins_track
        ins_region[f"n_valid_pixels_{window_bp[j]}"] = n_pixels

        if min_dist_bad_bin:
            mask_bad = ins_region.dist_bad_bin.values < min_dist_bad_bin
            ins_region.loc[mask_bad, f"log2_insulation_score_{window_bp[j]}"] = np.nan

        if append_raw_scores:
            ins_region[f"sum_counts_{window_bp[j]}"] = sum_counts_all[j]
            ins_region[f"sum_balanced_{window_bp[j]}"] = sum_balanced_all[j]

    return ins_region


def _accum_block_diff_into_numpy(klo, khi, vals, B, diff_row, nnz_row):
    """Direct addition-only interval sum [klo, khi] into diff_row (NumPy fallback, zero subtraction)."""
    if len(klo) == 0:
        return
    P1 = len(diff_row)
    lens = khi - klo + 1
    max_len = int(lens.max())
    for off in range(max_len):
        active = off < lens
        if np.any(active):
            diff_row += np.bincount(klo[active] + off, weights=vals[active], minlength=P1)


def _scan_shard_into_diffs(
    b2_ds,
    cnt_ds,
    offsets,
    oi_shard,
    of_shard,
    weights,
    has_weight,
    need_counts,
    c0,
    c1,
    lo_bin_id,
    D,
    window_bins,
    win_m1,
    win_maxd,
    max_diag,
    shift,
    batch_pix,
    use_numba,
    io_bufs,
    diff_bal,
    diff_nnz_bal,
    diff_cnt,
    diff_nnz_cnt,
):
    """Scan row shard [oi_shard, of_shard) into block-reset diff arrays."""
    sub_offsets = offsets[oi_shard : of_shard + 1]
    sub_cuts = _partition_rows(sub_offsets, batch_pix)
    if not sub_cuts:
        return

    B = 1 << shift
    use_bal_fast = (
        use_numba
        and has_weight
        and (not need_counts)
        and (_NUMBA_SCAN_CSR_BAL is not None)
    )
    scan_bal_fn = _NUMBA_SCAN_CSR_BAL
    scan_fn = _NUMBA_SCAN_CSR

    for sub_oi, sub_of in sub_cuts:
        oi = oi_shard + sub_oi
        of = oi_shard + sub_of
        p0 = int(offsets[oi])
        p1 = int(offsets[of])
        if p1 <= p0:
            continue
        b2, cnt = _read_pixel_slice(b2_ds, cnt_ds, p0, p1, io_bufs)
        if use_bal_fast:
            scan_bal_fn(
                offsets[oi : of + 1],
                p0,
                b2,
                cnt,
                weights,
                c0,
                c1,
                lo_bin_id,
                int(c0 + oi),
                D,
                win_m1,
                win_maxd,
                int(max_diag),
                int(shift),
                diff_bal,
                diff_nnz_bal,
            )
        elif use_numba:
            scan_fn(
                offsets[oi : of + 1],
                p0,
                b2,
                cnt,
                weights,
                has_weight,
                need_counts,
                c0,
                c1,
                lo_bin_id,
                int(c0 + oi),
                D,
                window_bins,
                int(max_diag),
                int(shift),
                diff_bal,
                diff_nnz_bal,
                diff_cnt,
                diff_nnz_cnt,
            )
        else:
            row_lens = np.diff(offsets[oi : of + 1])
            b1 = np.repeat(np.arange(c0 + oi, c0 + of, dtype=np.int64), row_lens)
            d = b2 - b1
            band_mask = (b2 >= c0) & (b2 < c1) & (d >= D) & (d <= max_diag)
            if not np.any(band_mask):
                continue
            i = b1[band_mask] - lo_bin_id
            j = b2[band_mask] - lo_bin_id
            d_band = d[band_mask]
            cnt_band = cnt[band_mask]
            if has_weight:
                bal_band = cnt_band * weights[i] * weights[j]
                valid_bal = ~np.isnan(bal_band)
            else:
                bal_band = None
                valid_bal = None
            for w_idx, win_bin in enumerate(window_bins):
                W = int(win_bin)
                w_max_d = 2 * (W - 1)
                if w_max_d < D:
                    continue
                if w_max_d == max_diag:
                    iw, jw, cw = i, j, cnt_band
                    bw, vw = bal_band, valid_bal
                else:
                    mw = d_band <= w_max_d
                    if not np.any(mw):
                        continue
                    iw = i[mw]
                    jw = j[mw]
                    cw = cnt_band[mw] if need_counts else None
                    bw = bal_band[mw] if has_weight else None
                    vw = valid_bal[mw] if has_weight else None
                klo = np.maximum(iw, jw - (W - 1))
                khi = np.minimum(jw, iw + (W - 1))
                if need_counts:
                    _accum_block_diff_into_numpy(
                        klo, khi, cw.astype(np.float64, copy=False), B,
                        diff_cnt[w_idx], diff_nnz_cnt[w_idx],
                    )
                if has_weight:
                    if np.all(vw):
                        _accum_block_diff_into_numpy(
                            klo, khi, bw, B, diff_bal[w_idx], diff_nnz_bal[w_idx],
                        )
                    elif np.any(vw):
                        _accum_block_diff_into_numpy(
                            klo[vw], khi[vw], bw[vw], B,
                            diff_bal[w_idx], diff_nnz_bal[w_idx],
                        )


def _build_balanced_worker_shards(reg_offsets, reg_pix, n_workers):
    """Partition rows across all regions into <= n_workers pixel-balanced shard lists."""
    nonempty = [r for r, p in enumerate(reg_pix) if p > 0]
    if not nonempty:
        return []
    n_workers = min(n_workers, sum(len(reg_offsets[r]) - 1 for r in nonempty))
    if n_workers <= 1:
        return [[(r, 0, len(reg_offsets[r]) - 1) for r in nonempty]]

    if len(nonempty) >= n_workers:
        # LPT bin-packing across full regions
        order = sorted(nonempty, key=lambda r: reg_pix[r], reverse=True)
        loads = [0] * n_workers
        buckets = [[] for _ in range(n_workers)]
        for r in order:
            w = min(range(n_workers), key=lambda idx: loads[idx])
            buckets[w].append((r, 0, len(reg_offsets[r]) - 1))
            loads[w] += reg_pix[r]
        return [b for b in buckets if b]

    # Split large regions proportionally across workers so every core stays busy
    k_alloc = {r: 1 for r in nonempty}
    rem = n_workers - len(nonempty)
    while rem > 0:
        best_r = max(
            nonempty,
            key=lambda r: (
                reg_pix[r] / k_alloc[r]
                if k_alloc[r] < (len(reg_offsets[r]) - 1)
                else -1.0
            ),
        )
        if k_alloc[best_r] >= (len(reg_offsets[best_r]) - 1):
            break
        k_alloc[best_r] += 1
        rem -= 1

    worker_shards = []
    for r in nonempty:
        offs = reg_offsets[r]
        n_rows = len(offs) - 1
        k = k_alloc[r]
        if k == 1:
            worker_shards.append([(r, 0, n_rows)])
            continue
        p0, p1 = int(offs[0]), int(offs[-1])
        targets = np.linspace(p0, p1, k + 1, dtype=np.int64)
        cuts = [0]
        for t in targets[1:-1]:
            c = int(np.searchsorted(offs, t, side="left"))
            if c <= cuts[-1]:
                c = cuts[-1] + 1
            if c >= n_rows:
                break
            cuts.append(c)
        cuts.append(n_rows)
        for idx in range(len(cuts) - 1):
            if cuts[idx + 1] > cuts[idx]:
                worker_shards.append([(r, cuts[idx], cuts[idx + 1])])
    return worker_shards


def _calculate_insulation_fork_parallel(
    clr,
    regions,
    is_bad_bin_key,
    clr_weight_name,
    chunksize,
    window_bp,
    bin_size,
    min_dist_bad_bin,
    ignore_diags,
    append_raw_scores,
    verbose,
    n_workers,
):
    """Intra-chromosome parallel HDF5 decompression + Numba diamond via Linux fork + mmap."""
    import h5py
    from cooltools.lib import numutils

    prof = _subprof_enabled()
    t_prep0 = time.perf_counter() if prof else 0.0

    window_bins = np.ascontiguousarray(window_bp // bin_size, dtype=np.int64)
    n_wins = len(window_bins)
    max_win = int(np.max(window_bins)) if n_wins > 0 else 0
    max_diag = 2 * (max_win - 1)
    D = max(0, int(ignore_diags))
    has_weight = bool(clr_weight_name)
    need_counts = bool(append_raw_scores or (not has_weight))

    shift = 6
    while (1 << shift) < max_win:
        shift += 1
    B = 1 << shift
    win_m1 = np.ascontiguousarray(window_bins - 1, dtype=np.int64)
    win_maxd = np.ascontiguousarray(2 * (window_bins - 1), dtype=np.int64)

    # Phase 1: Prepare region metadata & offsets from ONE HDF5 open, then CLOSE before fork()
    reg_infos = []
    reg_offsets = []
    reg_pix = []
    with clr.open("r") as grp:
        chrom_meta = _load_chrom_meta(grp)
        off_ds = grp["indexes"]["bin1_offset"]
        for region in regions:
            chrom, start, end, name = region
            reg = [chrom, start, end]
            ins_region, weights, bad_mask, lo_bin_id, hi_bin_id, c0, c1 = _fetch_region_bins_h5(
                grp, clr, chrom_meta, reg, name, clr_weight_name, is_bad_bin_key
            )
            if verbose:
                logging.info(f"Processing region {name}")
            if min_dist_bad_bin:
                ins_region = ins_region.assign(
                    dist_bad_bin=numutils.dist_to_mask(ins_region[is_bad_bin_key])
                )
            if len(ins_region) == 0:
                reg_infos.append(dict(ins_region=ins_region, empty=True))
                reg_offsets.append(np.zeros(1, dtype=np.int64))
                reg_pix.append(0)
                continue
            N = hi_bin_id - lo_bin_id
            offs = np.ascontiguousarray(off_ds[c0 : c1 + 1], dtype=np.int64)
            nblocks = (N + B - 1) // B
            P = nblocks * B
            reg_infos.append(
                dict(
                    empty=False,
                    ins_region=ins_region,
                    weights=weights,
                    bad_mask=bad_mask,
                    lo_bin_id=lo_bin_id,
                    hi_bin_id=hi_bin_id,
                    N=N,
                    c0=c0,
                    c1=c1,
                    nblocks=nblocks,
                    P=P,
                    use_numba=(
                        (not _native_disabled())
                        and (_NUMBA_SCAN_CSR is not None)
                        and (lo_bin_id == c0)
                        and (hi_bin_id == c1)
                    ),
                )
            )
            reg_offsets.append(offs)
            reg_pix.append(int(offs[-1] - offs[0]))

    total_pix = sum(reg_pix)
    if prof:
        _emit_subprof("parallel.prep_meta", time.perf_counter() - t_prep0)

    # Allocate parent region diff accumulators
    n_regs = len(reg_infos)
    parent_diff_bal = []
    parent_nnz_bal = []
    parent_diff_cnt = []
    parent_nnz_cnt = []
    for info in reg_infos:
        if info["empty"]:
            parent_diff_bal.append(None)
            parent_nnz_bal.append(None)
            parent_diff_cnt.append(None)
            parent_nnz_cnt.append(None)
            continue
        P = info["P"]
        N = info["N"]
        if has_weight:
            parent_diff_bal.append(np.zeros((n_wins, P + 1), dtype=np.float64))
            parent_nnz_bal.append(np.zeros((n_wins, N + 1), dtype=np.int64))
        else:
            parent_diff_bal.append(np.zeros((1, 1), dtype=np.float64))
            parent_nnz_bal.append(np.zeros((1, 1), dtype=np.int64))
        if need_counts:
            parent_diff_cnt.append(np.zeros((n_wins, P + 1), dtype=np.float64))
            parent_nnz_cnt.append(np.zeros((n_wins, N + 1), dtype=np.int64))
        else:
            parent_diff_cnt.append(np.zeros((1, 1), dtype=np.float64))
            parent_nnz_cnt.append(np.zeros((1, 1), dtype=np.int64))

    batch_pix = max(1, min(int(chunksize), 4_000_000))
    clr_filename = clr.filename
    clr_root = clr.root

    if max_diag >= D and n_wins > 0 and total_pix > 0:
        t_par0 = time.perf_counter() if prof else 0.0
        worker_shards = _build_balanced_worker_shards(
            reg_offsets, reg_pix, min(n_workers, max(1, total_pix // 250_000))
        )

        # Build compact mmap layout for children (workers 1..K-1)
        child_layouts = []
        mm_offset = 0
        for w_idx in range(1, len(worker_shards)):
            slots = []
            for r_idx, oi, of in worker_shards[w_idx]:
                info = reg_infos[r_idx]
                N = info["N"]
                P = info["P"]
                bin_lo = (oi >> shift) << shift
                bin_hi = min(P + 1, (((min(N, of + max_win) + B - 1) >> shift) << shift) + 1)
                nnz_lo = oi
                nnz_hi = min(N + 1, of + max_win)
                b_len = bin_hi - bin_lo
                n_len = nnz_hi - nnz_lo
                slot = dict(
                    r_idx=r_idx,
                    oi=oi,
                    of=of,
                    bin_lo=bin_lo,
                    bin_hi=bin_hi,
                    nnz_lo=nnz_lo,
                    nnz_hi=nnz_hi,
                    b_len=b_len,
                    n_len=n_len,
                )
                if has_weight:
                    slot["off_db"] = mm_offset
                    mm_offset += n_wins * b_len * 8
                    slot["off_nb"] = mm_offset
                    mm_offset += n_wins * n_len * 8
                if need_counts:
                    slot["off_dc"] = mm_offset
                    mm_offset += n_wins * b_len * 8
                    slot["off_nc"] = mm_offset
                    mm_offset += n_wins * n_len * 8
                slots.append(slot)
            child_layouts.append(slots)

        n_children = max(0, len(worker_shards) - 1)
        done_off = mm_offset
        mm_offset += n_children
        mm = mmap.mmap(-1, max(mm_offset, 8)) if n_children > 0 else None
        pids = []
        try:
            for w_idx in range(1, len(worker_shards)):
                slots = child_layouts[w_idx - 1]
                pid = os.fork()
                if pid == 0:
                    rc = 0
                    try:
                        io_bufs = {}
                        with h5py.File(clr_filename, "r") as h5f:
                            grp = h5f[clr_root]
                            b2_ds = grp["pixels"]["bin2_id"]
                            cnt_ds = grp["pixels"]["count"]
                            for slot in slots:
                                r_idx = slot["r_idx"]
                                info = reg_infos[r_idx]
                                P = info["P"]
                                N = info["N"]
                                db = (
                                    np.zeros((n_wins, P + 1), dtype=np.float64)
                                    if has_weight
                                    else np.zeros((1, 1), dtype=np.float64)
                                )
                                nb = (
                                    np.zeros((n_wins, N + 1), dtype=np.int64)
                                    if has_weight
                                    else np.zeros((1, 1), dtype=np.int64)
                                )
                                dc = (
                                    np.zeros((n_wins, P + 1), dtype=np.float64)
                                    if need_counts
                                    else np.zeros((1, 1), dtype=np.float64)
                                )
                                nc = (
                                    np.zeros((n_wins, N + 1), dtype=np.int64)
                                    if need_counts
                                    else np.zeros((1, 1), dtype=np.int64)
                                )
                                _scan_shard_into_diffs(
                                    b2_ds,
                                    cnt_ds,
                                    reg_offsets[r_idx],
                                    slot["oi"],
                                    slot["of"],
                                    info["weights"],
                                    has_weight,
                                    need_counts,
                                    info["c0"],
                                    info["c1"],
                                    info["lo_bin_id"],
                                    D,
                                    window_bins,
                                    win_m1,
                                    win_maxd,
                                    max_diag,
                                    shift,
                                    batch_pix,
                                    info["use_numba"],
                                    io_bufs,
                                    db,
                                    nb,
                                    dc,
                                    nc,
                                )
                                bl, bh = slot["bin_lo"], slot["bin_hi"]
                                nl, nh = slot["nnz_lo"], slot["nnz_hi"]
                                if has_weight:
                                    np.frombuffer(
                                        mm,
                                        dtype=np.float64,
                                        count=n_wins * slot["b_len"],
                                        offset=slot["off_db"],
                                    ).reshape(n_wins, slot["b_len"])[:] = db[:, bl:bh]
                                    np.frombuffer(
                                        mm,
                                        dtype=np.int64,
                                        count=n_wins * slot["n_len"],
                                        offset=slot["off_nb"],
                                    ).reshape(n_wins, slot["n_len"])[:] = nb[:, nl:nh]
                                if need_counts:
                                    np.frombuffer(
                                        mm,
                                        dtype=np.float64,
                                        count=n_wins * slot["b_len"],
                                        offset=slot["off_dc"],
                                    ).reshape(n_wins, slot["b_len"])[:] = dc[:, bl:bh]
                                    np.frombuffer(
                                        mm,
                                        dtype=np.int64,
                                        count=n_wins * slot["n_len"],
                                        offset=slot["off_nc"],
                                    ).reshape(n_wins, slot["n_len"])[:] = nc[:, nl:nh]
                        mm[done_off + (w_idx - 1)] = 1
                    except BaseException:
                        traceback.print_exc()
                        rc = 1
                    finally:
                        os._exit(rc)
                pids.append(pid)

            # Parent executes worker 0 shards concurrently with children
            if worker_shards:
                io_bufs = {}
                with h5py.File(clr_filename, "r") as h5f:
                    grp = h5f[clr_root]
                    b2_ds = grp["pixels"]["bin2_id"]
                    cnt_ds = grp["pixels"]["count"]
                    for r_idx, oi, of in worker_shards[0]:
                        info = reg_infos[r_idx]
                        _scan_shard_into_diffs(
                            b2_ds,
                            cnt_ds,
                            reg_offsets[r_idx],
                            oi,
                            of,
                            info["weights"],
                            has_weight,
                            need_counts,
                            info["c0"],
                            info["c1"],
                            info["lo_bin_id"],
                            D,
                            window_bins,
                            win_m1,
                            win_maxd,
                            max_diag,
                            shift,
                            batch_pix,
                            info["use_numba"],
                            io_bufs,
                            parent_diff_bal[r_idx],
                            parent_nnz_bal[r_idx],
                            parent_diff_cnt[r_idx],
                            parent_nnz_cnt[r_idx],
                        )

            # Reap all children and verify clean exit
            bad_status = None
            for pid in pids:
                try:
                    _, st = os.waitpid(pid, 0)
                    if st != 0 and bad_status is None:
                        bad_status = st
                except ChildProcessError:
                    pass
            pids.clear()
            if bad_status is not None:
                raise RuntimeError(
                    f"cooltools parallel worker exited with status {bad_status}"
                )
            if mm is not None:
                for c_idx in range(n_children):
                    if mm[done_off + c_idx] != 1:
                        raise RuntimeError(
                            f"cooltools parallel worker {c_idx + 1} did not complete"
                        )

            # Reduce compact mmap slices into parent region diffs
            for slots in child_layouts:
                for slot in slots:
                    r_idx = slot["r_idx"]
                    bl, bh = slot["bin_lo"], slot["bin_hi"]
                    nl, nh = slot["nnz_lo"], slot["nnz_hi"]
                    if has_weight:
                        parent_diff_bal[r_idx][:, bl:bh] += np.frombuffer(
                            mm,
                            dtype=np.float64,
                            count=n_wins * slot["b_len"],
                            offset=slot["off_db"],
                        ).reshape(n_wins, slot["b_len"])
                        parent_nnz_bal[r_idx][:, nl:nh] += np.frombuffer(
                            mm,
                            dtype=np.int64,
                            count=n_wins * slot["n_len"],
                            offset=slot["off_nb"],
                        ).reshape(n_wins, slot["n_len"])
                    if need_counts:
                        parent_diff_cnt[r_idx][:, bl:bh] += np.frombuffer(
                            mm,
                            dtype=np.float64,
                            count=n_wins * slot["b_len"],
                            offset=slot["off_dc"],
                        ).reshape(n_wins, slot["b_len"])
                        parent_nnz_cnt[r_idx][:, nl:nh] += np.frombuffer(
                            mm,
                            dtype=np.int64,
                            count=n_wins * slot["n_len"],
                            offset=slot["off_nc"],
                        ).reshape(n_wins, slot["n_len"])
        finally:
            for pid in pids:
                try:
                    os.waitpid(pid, 0)
                except OSError:
                    pass
            if mm is not None:
                mm.close()

        if prof:
            _emit_subprof("parallel.scan_and_reduce", time.perf_counter() - t_par0)

    # Phase 3: Finalize scores per region
    t_fin0 = time.perf_counter() if prof else 0.0
    ins_region_tables = []
    for r_idx, info in enumerate(reg_infos):
        ins_region = info["ins_region"]
        if info["empty"]:
            for j in range(n_wins):
                empty = np.array([], dtype=np.float64)
                ins_region[f"log2_insulation_score_{window_bp[j]}"] = empty
                ins_region[f"n_valid_pixels_{window_bp[j]}"] = empty
                if append_raw_scores:
                    ins_region[f"sum_counts_{window_bp[j]}"] = empty
                    ins_region[f"sum_balanced_{window_bp[j]}"] = empty
            ins_region_tables.append(ins_region)
            continue

        N = info["N"]
        nblocks = info["nblocks"]
        bad_mask = info["bad_mask"]
        sum_balanced_all = (
            _finalize_block_diff(parent_diff_bal[r_idx], parent_nnz_bal[r_idx], N, nblocks, B)
            if has_weight
            else [np.zeros(N, dtype=np.float64) for _ in range(n_wins)]
        )
        sum_counts_all = (
            _finalize_block_diff(parent_diff_cnt[r_idx], parent_nnz_cnt[r_idx], N, nblocks, B)
            if need_counts
            else None
        )

        for j, win_bin in enumerate(window_bins):
            W = int(win_bin)
            n_pixels = _get_n_pixels_fast(bad_mask, window=W, ignore_diags=ignore_diags)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if has_weight:
                    score = sum_balanced_all[j] / n_pixels
                else:
                    score = sum_counts_all[j] / n_pixels
                score /= np.nanmedian(score)
                score[score == 0] = np.nan
                ins_track = np.log2(score)
            ins_track[~np.isfinite(ins_track)] = np.nan
            ins_region[f"log2_insulation_score_{window_bp[j]}"] = ins_track
            ins_region[f"n_valid_pixels_{window_bp[j]}"] = n_pixels
            if min_dist_bad_bin:
                mask_bad = ins_region.dist_bad_bin.values < min_dist_bad_bin
                ins_region.loc[mask_bad, f"log2_insulation_score_{window_bp[j]}"] = np.nan
            if append_raw_scores:
                ins_region[f"sum_counts_{window_bp[j]}"] = sum_counts_all[j]
                ins_region[f"sum_balanced_{window_bp[j]}"] = sum_balanced_all[j]
        ins_region_tables.append(ins_region)

    if prof:
        _emit_subprof("parallel.finalize_post", time.perf_counter() - t_fin0)

    return pd.concat(ins_region_tables)


def _find_boundaries_fast(
    ins_table,
    min_frac_valid_pixels=0.66,
    min_dist_bad_bin=0,
    log2_ins_key="log2_insulation_score_{WINDOW}",
    n_valid_pixels_key="n_valid_pixels_{WINDOW}",
    is_bad_bin_key="is_bad_bin",
):
    """Fast boundary prominence caller avoiding pandas groupby/concat/reindex churn."""
    if min_dist_bad_bin or len(ins_table) == 0 or ins_table.index.has_duplicates:
        return _ORIG_FIND_BOUNDARIES(
            ins_table,
            min_frac_valid_pixels=min_frac_valid_pixels,
            min_dist_bad_bin=min_dist_bad_bin,
            log2_ins_key=log2_ins_key,
            n_valid_pixels_key=n_valid_pixels_key,
            is_bad_bin_key=is_bad_bin_key,
        )

    if "{WINDOW}" in log2_ins_key:
        windows = set()
        pattern = log2_ins_key.format(WINDOW=r"(\d+)")
        for col in ins_table.columns:
            m = re.match(pattern, col)
            if m:
                windows.add(int(m.groups()[0]))
    else:
        windows = {None}

    region_ser = ins_table["region"]
    if region_ser.isna().any():
        return _ORIG_FIND_BOUNDARIES(
            ins_table,
            min_frac_valid_pixels=min_frac_valid_pixels,
            min_dist_bad_bin=min_dist_bad_bin,
            log2_ins_key=log2_ins_key,
            n_valid_pixels_key=n_valid_pixels_key,
            is_bad_bin_key=is_bad_bin_key,
        )

    reg_vals = region_ser.to_numpy()
    n_rows = len(reg_vals)
    if n_rows == 1:
        boundaries = [0, 1]
    else:
        change = np.flatnonzero(reg_vals[1:] != reg_vals[:-1]) + 1
        boundaries = [0, *change.tolist(), n_rows]
    run_names = [reg_vals[boundaries[k]] for k in range(len(boundaries) - 1)]
    if len(set(run_names)) != len(run_names):
        return _ORIG_FIND_BOUNDARIES(
            ins_table,
            min_frac_valid_pixels=min_frac_valid_pixels,
            min_dist_bad_bin=min_dist_bad_bin,
            log2_ins_key=log2_ins_key,
            n_valid_pixels_key=n_valid_pixels_key,
            is_bad_bin_key=is_bad_bin_key,
        )

    starts = ins_table["start"].to_numpy(copy=False)
    win_list = list(windows)
    min_valid_pixels = {}
    n_valid_arrs = {}
    log2_arrs = {}
    bs_arrs = {}
    for win in win_list:
        nv_arr = ins_table[n_valid_pixels_key.format(WINDOW=win)].to_numpy(copy=False)
        n_valid_arrs[win] = nv_arr
        min_valid_pixels[win] = float(np.nanmax(nv_arr)) * min_frac_valid_pixels
        log2_arrs[win] = ins_table[log2_ins_key.format(WINDOW=win)].to_numpy(
            dtype=np.float64, copy=False
        )
        bs_arrs[win] = np.full(n_rows, np.nan, dtype=np.float64)

    all_starts_sorted = True
    for r_i in range(len(boundaries) - 1):
        s = boundaries[r_i]
        e = boundaries[r_i + 1]
        if e - s < 3:
            continue
        st_slice = starts[s:e]
        is_sorted = bool(np.all(st_slice[1:] >= st_slice[:-1]))
        if not is_sorted:
            all_starts_sorted = False
        order = None if is_sorted else np.argsort(st_slice, kind="mergesort")

        for win in win_list:
            nv_slice = n_valid_arrs[win][s:e]
            l2_slice = log2_arrs[win][s:e]
            if order is not None:
                nv_slice = nv_slice[order]
                l2_slice = l2_slice[order]

            mask = nv_slice >= min_valid_pixels[win]
            if not np.any(mask):
                continue
            ins_track = l2_slice[mask]
            poss, proms = _find_peak_prominence_fast(-ins_track)
            if len(poss) > 0:
                mask_pos = np.flatnonzero(mask)[poss]
                if order is not None:
                    bs_arrs[win][s + order[mask_pos]] = proms
                else:
                    bs_arrs[win][s + mask_pos] = proms

    try:
        _pd_major = int(str(pd.__version__).split(".", 1)[0])
    except Exception:
        _pd_major = 3
    # pandas >= 3 always has Copy-on-Write enabled (and reading pd.options.mode.copy_on_write
    # emits Pandas4Warning); on pandas 2.x, deep-copy so output never aliases caller memory.
    out = ins_table.copy(deep=(_pd_major < 3))
    # Match upstream groupby("region") -> concat -> set_index("sorting_index").loc[sorting_order, :]
    # Index vs RangeIndex behavior: pandas >= 3 preserves/reconstructs a RangeIndex
    # when region names are lexicographically sorted and starts are sorted within each
    # region; pandas 2.x always returns a concrete Index.
    if _pd_major >= 3:
        try:
            regions_sorted = all(
                run_names[k] <= run_names[k + 1] for k in range(len(run_names) - 1)
            )
        except TypeError:
            regions_sorted = False
    else:
        regions_sorted = False
    is_groupby_sorted = (_pd_major >= 3) and regions_sorted and all_starts_sorted
    idx = out.index
    if is_groupby_sorted:
        if (not isinstance(idx, pd.RangeIndex)) and idx.dtype == np.dtype("int64"):
            idx_arr = idx.to_numpy()
            if len(idx_arr) == 1:
                start_i = int(idx_arr[0])
                out.index = pd.RangeIndex(start_i, start_i + 1, 1, name=idx.name)
            elif len(idx_arr) > 1:
                step = int(idx_arr[1] - idx_arr[0])
                if step == 1 and int(idx_arr[-1] - idx_arr[0]) == len(idx_arr) - 1:
                    if bool(np.all(np.diff(idx_arr) == 1)):
                        start_i = int(idx_arr[0])
                        out.index = pd.RangeIndex(
                            start_i, start_i + len(idx_arr), 1, name=idx.name
                        )
    elif isinstance(idx, pd.RangeIndex):
        out.index = pd.Index(idx.to_numpy(), name=idx.name)
    for win in win_list:
        bs_key = f"boundary_strength_{win}" if win is not None else "boundary_strength"
        out[bs_key] = bs_arrs[win]
    return out


def _fast_cooler_regions(clr):
    """Build region tuples (chrom, 0, length, chrom) directly from clr.chromsizes."""
    cs = clr.chromsizes
    return [(str(ch), 0, int(ln), str(ch)) for ch, ln in cs.items()]


def _calculate_insulation_score(
    clr,
    window_bp,
    view_df=None,
    ignore_diags=None,
    min_dist_bad_bin=0,
    is_bad_bin_key="is_bad_bin",
    append_raw_scores=False,
    chunksize=20000000,
    clr_weight_name="weight",
    verbose=False,
    nproc=1,
    map_functor=None,
    _view_validated=False,
):
    from cooltools.lib.checks import is_compatible_viewframe
    from cooltools.lib import schemas

    prof = _subprof_enabled()
    t_val0 = time.perf_counter() if prof else 0.0

    if view_df is None:
        regions = _fast_cooler_regions(clr)
    else:
        if not _view_validated:
            try:
                _ = is_compatible_viewframe(
                    view_df, clr, check_sorting=True, raise_errors=True
                )
            except Exception as e:
                raise ValueError("view_df is not a valid viewframe or incompatible") from e
        regions = view_df[["chrom", "start", "end", "name"]].values

    # Single HDF5 open for balance check, weight attrs, and bin-size
    with clr.open("r") as grp:
        if clr_weight_name:
            if not isinstance(clr_weight_name, str):
                raise ValueError(
                    f"provided cooler is not balanced or {clr_weight_name} is missing"
                )
            if clr_weight_name in schemas.DIVISIVE_WEIGHTS_4DN:
                raise ValueError(
                    f"provided cooler is not balanced or {clr_weight_name} is missing"
                )
            if clr_weight_name not in grp["bins"]:
                raise ValueError(
                    f"provided cooler is not balanced or {clr_weight_name} is missing"
                )
        bin_size = int(grp.attrs["bin-size"])
        if ignore_diags is None:
            try:
                ignore_diags = int(grp[f"bins/{clr_weight_name}"].attrs["ignore_diags"])
            except Exception:
                raise ValueError(
                    f"ignore_diags not provided, and not found in cooler balancing weights {clr_weight_name}"
                )
        elif isinstance(ignore_diags, int):
            pass
        else:
            raise ValueError(f"ignore_diags must be int or None, got {ignore_diags}")

    if np.isscalar(window_bp):
        window_bp = [window_bp]
    window_bp = np.array(window_bp, dtype=int)

    bad_win_sizes = window_bp % bin_size != 0
    if np.any(bad_win_sizes):
        raise ValueError(
            f"The window sizes {window_bp[bad_win_sizes]} has to be a multiple of the bin size {bin_size}"
        )
    if prof:
        _emit_subprof("calc.validate", time.perf_counter() - t_val0)

    if map_functor is not None:
        job = partial(
            _get_region_insulation_fast,
            clr,
            is_bad_bin_key,
            clr_weight_name,
            chunksize,
            window_bp,
            min_dist_bad_bin,
            ignore_diags,
            append_raw_scores,
            verbose,
            bin_size=bin_size,
        )
        ins_region_tables = map_functor(job, regions)
        return pd.concat(ins_region_tables)

    eff_nproc = max(1, int(nproc)) if nproc is not None else 1
    env_threads = os.environ.get("AUTOZYME_THREADS", "").strip()
    if env_threads:
        try:
            et = int(env_threads)
            if et >= 1 and eff_nproc > et:
                eff_nproc = et
        except ValueError:
            pass
    cpu_cap = os.cpu_count() or eff_nproc
    if eff_nproc > cpu_cap:
        eff_nproc = cpu_cap

    if eff_nproc > 1 and hasattr(os, "fork") and sys.platform == "linux":
        return _calculate_insulation_fork_parallel(
            clr,
            regions,
            is_bad_bin_key,
            clr_weight_name,
            chunksize,
            window_bp,
            bin_size,
            min_dist_bad_bin,
            ignore_diags,
            append_raw_scores,
            verbose,
            eff_nproc,
        )

    # Single-open in-process Numba path: used for eff_nproc <= 1 on all OSes,
    # and for eff_nproc > 1 on non-Linux platforms (Windows/macOS) where
    # multiprocessing.Pool spawn overhead (~3-6 s) and cold worker NumPy
    # fallback would otherwise make nproc > 1 slower than nproc == 1.
    io_bufs = {}
    with clr.open("r") as open_grp:
        chrom_meta = _load_chrom_meta(open_grp)
        ins_region_tables = [
            _get_region_insulation_fast(
                clr,
                is_bad_bin_key,
                clr_weight_name,
                chunksize,
                window_bp,
                min_dist_bad_bin,
                ignore_diags,
                append_raw_scores,
                verbose,
                reg,
                bin_size=bin_size,
                open_grp=open_grp,
                io_bufs=io_bufs,
                chrom_meta=chrom_meta,
            )
            for reg in regions
        ]
    return pd.concat(ins_region_tables)


def _insulation(
    clr,
    window_bp,
    view_df=None,
    ignore_diags=None,
    clr_weight_name="weight",
    min_frac_valid_pixels=0.66,
    min_dist_bad_bin=0,
    threshold="Li",
    append_raw_scores=False,
    chunksize=20000000,
    verbose=False,
    nproc=1,
):
    from cooltools.lib.checks import is_compatible_viewframe
    from skimage.filters import threshold_li, threshold_otsu

    if view_df is not None:
        try:
            _ = is_compatible_viewframe(
                view_df, clr, check_sorting=True, raise_errors=True
            )
        except Exception as e:
            raise ValueError("view_df is not a valid viewframe or incompatible") from e

    if threshold == "Li":
        thresholding_func = lambda x: x >= threshold_li(x)
    elif threshold == "Otsu":
        thresholding_func = lambda x: x >= threshold_otsu(x)
    else:
        try:
            thr = float(threshold)
            thresholding_func = lambda x: x >= thr
        except ValueError:
            raise ValueError(
                "Insulating boundary strength threshold can be Li, Otsu or a float"
            )

    prof = _subprof_enabled()
    t0 = time.perf_counter() if prof else 0.0
    ins_table = _calculate_insulation_score(
        clr,
        view_df=view_df,
        window_bp=window_bp,
        ignore_diags=ignore_diags,
        min_dist_bad_bin=min_dist_bad_bin,
        append_raw_scores=append_raw_scores,
        clr_weight_name=clr_weight_name,
        chunksize=chunksize,
        verbose=verbose,
        nproc=nproc,
        _view_validated=(view_df is not None),
    )
    if prof:
        t1 = time.perf_counter()
        _emit_subprof("calculate_insulation_score", t1 - t0)

    ins_table = _find_boundaries_fast(
        ins_table,
        min_frac_valid_pixels=min_frac_valid_pixels,
        min_dist_bad_bin=min_dist_bad_bin,
    )
    if prof:
        t2 = time.perf_counter()
        _emit_subprof("find_boundaries", t2 - t1)

    win_iter = [int(window_bp)] if np.isscalar(window_bp) else window_bp
    for win in win_iter:
        strong_boundaries = thresholding_func(
            ins_table[f"boundary_strength_{win}"].values
        )
        ins_table[f"is_boundary_{win}"] = strong_boundaries
    if prof:
        _emit_subprof("thresholding", time.perf_counter() - t2)

    return ins_table


def _smoke_load(task_dir, tier="small", threads=1):
    import json
    import cooler
    import yaml

    root = Path(task_dir)
    datasets = yaml.safe_load((root / "task.yaml").read_text(encoding="utf8"))["datasets"]
    row = next(d for d in datasets if d["tier"] == tier)
    paths = json.loads(os.environ.get("ZYME_REMOTE_DATA_PATHS_JSON") or "{}")
    source = paths.get(tier) or paths.get(row["name"]) or root / row["path"]
    eff_threads = int(os.environ.get("AUTOZYME_THREADS") or threads or 1)
    return dict(
        clr=cooler.Cooler(str(source)),
        window_bp=[row["params"][k] for k in ("w1", "w2", "w3")],
        nproc=eff_threads,
    )


def _smoke_call(ctx):
    import cooltools

    return cooltools.insulation(**ctx)


def _smoke_save(result, out_dir, tier=None):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    result.to_pickle(Path(out_dir) / "insulation.pkl")


register_patch(
    name="cooltools",
    targets=[
        ("cooltools", "insulation", _insulation),
        ("cooltools.api.insulation", "insulation", _insulation),
        ("cooltools.api.insulation", "calculate_insulation_score", _calculate_insulation_score),
        ("cooltools.api.insulation", "get_n_pixels", _get_n_pixels_fast),
        ("cooltools.api.insulation", "find_boundaries", _find_boundaries_fast),
        ("cooltools.lib.peaks", "find_peak_prominence", _find_peak_prominence_fast),
    ],
    prepare=_prepare,
    tested_against="cooltools 0.7.1",
    tested_upstream_versions={"cooltools": ["0.7.1"]},
    smoke={"load": _smoke_load, "call": _smoke_call, "save": _smoke_save},
)
