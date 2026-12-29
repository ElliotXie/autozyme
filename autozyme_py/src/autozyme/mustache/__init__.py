"""Accelerated Mustache cis loop caller for autozyme."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import ctypes
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
import warnings
import zlib

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from statsmodels.stats.multitest import multipletests

from autozyme._core import register_patch

_ORIG_REGULATOR = None
_ORIG_READ_MCOOLER = None
_ORIG_READ_COOLER = None
_ORIG_NORMALIZE_SPARSE = None
_ORIG_MUSTACHE = None

_NUMBA_FILTER_CHUNK = None
_NUMBA_UNSHUFFLE_8 = None
_NUMBA_UNSHUFFLE_4 = None
_NUMBA_GROUP_DIAGS = None
_NUMBA_COUNT_DIAGS_RANGE = None
_NUMBA_SCATTER_DIAGS_RANGE = None
_NUMBA_NORM_DIAGS = None
_NUMBA_EXTREMA_DENSE = None
_NUMBA_BUILD_BAND = None
_NUMBA_GAUSS_BAND = None
_NUMBA_EXTREMA_BAND = None
_NUMBA_FILL_S_RECT = None
_NUMBA_OCT_DOG_EXT = None
_NUMBA_INPLACE_DOG_EXT = None
_NUMBA_FILTER_K_COL = None
_NUMBA_FINALIZE_P = None
_NUMBA_COUNT_NZ_WIN = None
_NUMBA_RUN_TILE_DGEMM = None
_NUMBA_READY = False


_BLAS_LIMIT_LOCK = threading.RLock()


def _mapped_openblas():
    """Detect partial discovery, including unlinked Linux wheel libraries."""
    if not sys.platform.startswith("linux") or not os.path.exists("/proc/self/maps"):
        return set()
    with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
        return {os.path.realpath(line.split(None, 5)[5].strip()) for line in maps
                if "openblas" in line.lower() and ".so" in line and "/" in line}


def _limit_openblas(path, stack):
    """Cover wheel symbol prefixes missing from older threadpoolctl releases."""
    lib = ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
    for prefix in ("scipy_openblas", "openblas"):
        for suffix in ("", "64_", "_64_"):
            get = getattr(lib, f"{prefix}_get_num_threads{suffix}", None)
            set_threads = getattr(lib, f"{prefix}_set_num_threads{suffix}", None)
            if get is None or set_threads is None:
                continue
            set_threads.argtypes = [ctypes.c_int]
            set_threads.restype = None
            stack.callback(set_threads, get())
            set_threads(1)
            if get() == 1:
                return
            break
    raise RuntimeError(f"unmanaged OpenBLAS library: {path}")


@contextmanager
def _blas_single_thread_ctx():
    """Permit multiple tile workers only with a verified single-thread BLAS."""
    with _BLAS_LIMIT_LOCK, ExitStack() as stack:
        try:
            mapped = _mapped_openblas()
            try:
                from threadpoolctl import ThreadpoolController
            except ImportError:
                if not mapped:
                    raise
                pools = []
            else:
                controller = ThreadpoolController().select(user_api="blas")
                stack.enter_context(controller.limit(limits=1))
                pools = controller.info()
            controlled = {os.path.realpath(p["filepath"]) for p in pools}
            if (not pools and not mapped) or any(p["num_threads"] != 1 for p in pools):
                raise RuntimeError("could not verify a single thread per BLAS pool")
            for path in mapped - controlled:
                _limit_openblas(path, stack)
        except Exception as exc:
            warnings.warn(f"BLAS limit unavailable ({exc}). Using one tile worker. "
                          "Check threadpoolctl and the loaded BLAS libraries.",
                          RuntimeWarning, stacklevel=2)
            limited = False
        else:
            limited = True
        yield limited


def _native_disabled() -> bool:
    return os.environ.get("AUTOZYME_DISABLE_NATIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _subprof_enabled() -> bool:
    return os.environ.get("ZYME_PROFILE") == "1"


def _emit_subprof(name: str, dt: float) -> None:
    print(f"[subprofile] {name}: {dt:.4f}s", file=sys.stderr, flush=True)


def _init_numba_kernels() -> bool:
    global _NUMBA_FILTER_CHUNK, _NUMBA_UNSHUFFLE_8, _NUMBA_UNSHUFFLE_4
    global _NUMBA_GROUP_DIAGS, _NUMBA_COUNT_DIAGS_RANGE, _NUMBA_SCATTER_DIAGS_RANGE
    global _NUMBA_NORM_DIAGS
    global _NUMBA_EXTREMA_DENSE, _NUMBA_BUILD_BAND, _NUMBA_GAUSS_BAND, _NUMBA_EXTREMA_BAND
    global _NUMBA_FILL_S_RECT, _NUMBA_OCT_DOG_EXT, _NUMBA_INPLACE_DOG_EXT, _NUMBA_FILTER_K_COL
    global _NUMBA_FINALIZE_P, _NUMBA_COUNT_NZ_WIN, _NUMBA_RUN_TILE_DGEMM, _NUMBA_READY
    if _native_disabled():
        _NUMBA_FILTER_CHUNK = None
        _NUMBA_UNSHUFFLE_8 = None
        _NUMBA_UNSHUFFLE_4 = None
        _NUMBA_GROUP_DIAGS = None
        _NUMBA_COUNT_DIAGS_RANGE = None
        _NUMBA_SCATTER_DIAGS_RANGE = None
        _NUMBA_NORM_DIAGS = None
        _NUMBA_EXTREMA_DENSE = None
        _NUMBA_BUILD_BAND = None
        _NUMBA_GAUSS_BAND = None
        _NUMBA_EXTREMA_BAND = None
        _NUMBA_FILL_S_RECT = None
        _NUMBA_OCT_DOG_EXT = None
        _NUMBA_INPLACE_DOG_EXT = None
        _NUMBA_FILTER_K_COL = None
        _NUMBA_FINALIZE_P = None
        _NUMBA_COUNT_NZ_WIN = None
        _NUMBA_RUN_TILE_DGEMM = None
        _NUMBA_READY = False
        return False
    if (
        _NUMBA_READY
        and _NUMBA_FILTER_CHUNK is not None
        and _NUMBA_UNSHUFFLE_8 is not None
        and _NUMBA_UNSHUFFLE_4 is not None
        and _NUMBA_GROUP_DIAGS is not None
        and _NUMBA_COUNT_DIAGS_RANGE is not None
        and _NUMBA_SCATTER_DIAGS_RANGE is not None
        and _NUMBA_NORM_DIAGS is not None
        and _NUMBA_EXTREMA_DENSE is not None
        and _NUMBA_BUILD_BAND is not None
        and _NUMBA_GAUSS_BAND is not None
        and _NUMBA_EXTREMA_BAND is not None
        and _NUMBA_FILL_S_RECT is not None
        and _NUMBA_OCT_DOG_EXT is not None
        and _NUMBA_INPLACE_DOG_EXT is not None
        and _NUMBA_FILTER_K_COL is not None
        and _NUMBA_FINALIZE_P is not None
        and _NUMBA_COUNT_NZ_WIN is not None
    ):
        return True
    try:
        import numba
        from numba import types
    except Exception:
        _NUMBA_FILTER_CHUNK = None
        _NUMBA_UNSHUFFLE_8 = None
        _NUMBA_UNSHUFFLE_4 = None
        _NUMBA_GROUP_DIAGS = None
        _NUMBA_COUNT_DIAGS_RANGE = None
        _NUMBA_SCATTER_DIAGS_RANGE = None
        _NUMBA_NORM_DIAGS = None
        _NUMBA_EXTREMA_DENSE = None
        _NUMBA_BUILD_BAND = None
        _NUMBA_GAUSS_BAND = None
        _NUMBA_EXTREMA_BAND = None
        _NUMBA_FILL_S_RECT = None
        _NUMBA_OCT_DOG_EXT = None
        _NUMBA_INPLACE_DOG_EXT = None
        _NUMBA_FILTER_K_COL = None
        _NUMBA_FINALIZE_P = None
        _NUMBA_COUNT_NZ_WIN = None
        _NUMBA_RUN_TILE_DGEMM = None
        _NUMBA_READY = False
        return False

    i64_ro = types.Array(types.int64, 1, "C", readonly=True)
    i32_ro = types.Array(types.int32, 1, "C", readonly=True)
    i8_ro = types.Array(types.int8, 1, "C", readonly=True)
    i8_rw = types.Array(types.int8, 1, "C", readonly=False)
    f64_ro = types.Array(types.float64, 1, "C", readonly=True)
    f32_ro = types.Array(types.float32, 1, "C", readonly=True)
    f64_2d_ro = types.Array(types.float64, 2, "C", readonly=True)
    f64_2d_rw = types.Array(types.float64, 2, "C", readonly=False)
    f64_3d_ro = types.Array(types.float64, 3, "C", readonly=True)
    f64_3d_rw = types.Array(types.float64, 3, "C", readonly=False)
    u8_2d_ro = types.Array(types.uint8, 2, "C", readonly=True)
    u8_2d_rw = types.Array(types.uint8, 2, "C", readonly=False)
    i32_rw = types.Array(types.int32, 1, "C", readonly=False)
    i64_rw = types.Array(types.int64, 1, "C", readonly=False)
    f64_rw = types.Array(types.float64, 1, "C", readonly=False)

    def _make_sig(cnt_t, b2_t):
        return types.int64(
            i64_ro, types.int64, types.int64, types.int64,
            b2_t, cnt_t, f64_ro,
            types.int64, types.int64, types.int64,
            i32_rw, i32_rw, f64_rw,
        )

    sigs = [
        _make_sig(i32_ro, i64_ro),
        _make_sig(i64_ro, i64_ro),
        _make_sig(f64_ro, i64_ro),
        _make_sig(f32_ro, i64_ro),
        _make_sig(i32_ro, i32_ro),
        _make_sig(f64_ro, i32_ro),
    ]

    @numba.njit(sigs, cache=False, boundscheck=False, nogil=True)
    def _filter_csr_chunk(
        bin1_offset,
        p_chunk_start,
        r_lo,
        r_hi,
        b2_arr,
        cnt_arr,
        weights,
        lo_bin,
        hi_bin,
        max_dist,
        out_x,
        out_y,
        out_v,
    ):
        k = 0
        n_pix = b2_arr.shape[0]
        for r in range(r_lo, r_hi):
            w1 = weights[r]
            if math.isnan(w1):
                continue
            b1_glob = lo_bin + r
            s = bin1_offset[r] - p_chunk_start
            e = bin1_offset[r + 1] - p_chunk_start
            if s < 0:
                s = 0
            if e > n_pix:
                e = n_pix
            if s >= e:
                continue
            max_b2 = b1_glob + max_dist
            if max_b2 >= hi_bin:
                max_b2 = hi_bin - 1
            for p in range(s, e):
                b2_glob = b2_arr[p]
                if b2_glob < b1_glob or b2_glob > max_b2:
                    continue
                c_loc = b2_glob - lo_bin
                w2 = weights[c_loc]
                if math.isnan(w2):
                    continue
                val = (w1 * w2) * float(cnt_arr[p])
                if val > 0.0 and not math.isinf(val):
                    out_x[k] = r
                    out_y[k] = c_loc
                    out_v[k] = val
                    k += 1
        return k

    sig_grp_i64 = types.void(i64_ro, i64_ro, types.int64, i64_rw, i32_rw)
    sig_grp_i32 = types.void(i32_ro, i32_ro, types.int64, i64_rw, i32_rw)

    @numba.njit([sig_grp_i64, sig_grp_i32], cache=False, boundscheck=False, nogil=True)
    def _group_by_diag(x_arr, y_arr, n_diags, offsets, order):
        nnz = x_arr.shape[0]
        for d in range(n_diags + 1):
            offsets[d] = 0
        for i in range(nnz):
            d = y_arr[i] - x_arr[i]
            if d < 0:
                d = -d
            if d < n_diags:
                offsets[d + 1] += 1
        for d in range(1, n_diags + 1):
            offsets[d] += offsets[d - 1]
        cursor = offsets[:-1].copy()
        for i in range(nnz):
            d = y_arr[i] - x_arr[i]
            if d < 0:
                d = -d
            if d < n_diags:
                pos = cursor[d]
                order[pos] = i
                cursor[d] = pos + 1

    sig_cnt_i64 = types.void(i64_ro, i64_ro, types.int64, types.int64, types.int64, i64_rw)
    sig_cnt_i32 = types.void(i32_ro, i32_ro, types.int64, types.int64, types.int64, i64_rw)

    @numba.njit([sig_cnt_i64, sig_cnt_i32], cache=False, boundscheck=False, nogil=True)
    def _count_diags_range(x_arr, y_arr, i_lo, i_hi, n_diags, counts_out):
        for d in range(n_diags):
            counts_out[d] = 0
        for i in range(i_lo, i_hi):
            d = y_arr[i] - x_arr[i]
            if d < 0:
                d = -d
            if d < n_diags:
                counts_out[d] += 1

    sig_scat_i64 = types.void(i64_ro, i64_ro, types.int64, types.int64, types.int64, i64_rw, i32_rw)
    sig_scat_i32 = types.void(i32_ro, i32_ro, types.int64, types.int64, types.int64, i64_rw, i32_rw)

    @numba.njit([sig_scat_i64, sig_scat_i32], cache=False, boundscheck=False, nogil=True)
    def _scatter_diags_range(x_arr, y_arr, i_lo, i_hi, n_diags, cursor, order):
        for i in range(i_lo, i_hi):
            d = y_arr[i] - x_arr[i]
            if d < 0:
                d = -d
            if d < n_diags:
                pos = cursor[d]
                order[pos] = i
                cursor[d] = pos + 1

    sig_norm_i64 = types.void(
        i64_ro, f64_rw, i64_ro, i32_ro, types.int64, types.int64, types.int64, types.int64, f64_rw
    )
    sig_norm_i32 = types.void(
        i32_ro, f64_rw, i64_ro, i32_ro, types.int64, types.int64, types.int64, types.int64, f64_rw
    )

    @numba.njit([sig_norm_i64, sig_norm_i32], cache=False, boundscheck=False, nogil=True)
    def _normalize_diags_sliding(
        x_arr,
        v_arr,
        offsets,
        order,
        n,
        d_start,
        d_end,
        filter_size,
        pval_weights_out,
    ):
        half_left = filter_size // 2
        half_right = (filter_size - 1) // 2
        inv_log30 = 1.0 / math.log(30.0)
        max_m = 0
        for d in range(d_start, d_end):
            m = offsets[d + 1] - offsets[d]
            if m > max_m:
                max_m = m
        xd = np.empty(max_m, dtype=np.int64)
        ud = np.empty(max_m, dtype=np.float64)
        idx_d = np.empty(max_m, dtype=np.int32)

        for d in range(d_start, d_end):
            if n - d <= 0:
                pval_weights_out[d] = math.nan
                continue
            s_off = offsets[d]
            e_off = offsets[d + 1]
            m = e_off - s_off
            if m == 0:
                pval_weights_out[d] = 1.0
                continue

            is_sorted = True
            prev_x = -1
            sum_v = 0.0
            for j in range(m):
                orig_i = order[s_off + j]
                xv = int(x_arr[orig_i])
                vv = v_arr[orig_i]
                if xv < prev_x:
                    is_sorted = False
                prev_x = xv
                xd[j] = xv
                ud[j] = vv + 0.001
                idx_d[j] = orig_i
                sum_v += vv

            mean = sum_v / m
            if math.isnan(mean):
                mean = 0.0
            sum_sq_diff = 0.0
            for j in range(m):
                diff = v_arr[idx_d[j]] - mean
                sum_sq_diff += diff * diff
            std2 = sum_sq_diff / m
            if math.isnan(std2):
                std2 = 1.0

            if not is_sorted:
                perm = np.argsort(xd[:m])
                xd_tmp = np.empty(m, dtype=np.int64)
                ud_tmp = np.empty(m, dtype=np.float64)
                idx_tmp = np.empty(m, dtype=np.int32)
                for j in range(m):
                    p = perm[j]
                    xd_tmp[j] = xd[p]
                    ud_tmp[j] = ud[p]
                    idx_tmp[j] = idx_d[p]
                for j in range(m):
                    xd[j] = xd_tmp[j]
                    ud[j] = ud_tmp[j]
                    idx_d[j] = idx_tmp[j]

            weight = 1.0 + math.log(1.0 + mean) * inv_log30
            pval_weights_out[d] = weight

            has_dup = False
            for j in range(1, m):
                if xd[j] == xd[j - 1]:
                    has_dup = True
                    break

            if not has_dup:
                l_ptr = 0
                r_ptr = 0
                win_s = 0.0
                win_s2 = 0.0
                steps_since_refresh = 0

                for k in range(m):
                    pos = xd[k]
                    lo_pos = pos - half_left
                    hi_pos = pos + half_right

                    while r_ptr < m and xd[r_ptr] <= hi_pos:
                        uval = ud[r_ptr]
                        win_s += uval
                        win_s2 += uval * uval
                        r_ptr += 1
                    while l_ptr < r_ptr and xd[l_ptr] < lo_pos:
                        uval = ud[l_ptr]
                        win_s -= uval
                        win_s2 -= uval * uval
                        l_ptr += 1

                    cnt = r_ptr - l_ptr
                    steps_since_refresh += 1
                    if steps_since_refresh >= 64 or (
                        cnt >= 30 and (win_s2 - (win_s * win_s) / cnt) <= 1e-8 * win_s2
                    ):
                        rs = 0.0
                        rs2 = 0.0
                        for q in range(l_ptr, r_ptr):
                            uval = ud[q]
                            rs += uval
                            rs2 += uval * uval
                        win_s = rs
                        win_s2 = rs2
                        steps_since_refresh = 0

                    if cnt < 30:
                        lm = mean
                        lv = std2
                    else:
                        lm = win_s / cnt
                        lv = (win_s2 - (win_s * win_s) / cnt) / (cnt - 1.0)
                        if math.isnan(lv) or math.isinf(lv):
                            lv = std2
                        if math.isnan(lm) or math.isinf(lm):
                            lm = mean

                    if lv <= 0.0:
                        out_val = 0.0
                    else:
                        val = (ud[k] - lm) / math.sqrt(lv)
                        if math.isnan(val) or math.isinf(val):
                            out_val = 0.0
                        else:
                            out_val = val * weight
                    v_arr[idx_d[k]] = out_val
            else:
                # Duplicate (x, y) pixels on this diagonal (e.g. full-matrix text map):
                # match upstream `vals[x[indices]] = v[indices] + 0.001` (last write wins
                # by highest original index, and each unique pixel counts once in windows).
                ux = np.empty(m, dtype=np.int64)
                uu = np.empty(m, dtype=np.float64)
                umax_i = np.empty(m, dtype=np.int32)
                slot = np.empty(m, dtype=np.int64)
                mu = 0
                for j in range(m):
                    xv = xd[j]
                    oi = idx_d[j]
                    if mu > 0 and ux[mu - 1] == xv:
                        if oi >= umax_i[mu - 1]:
                            uu[mu - 1] = ud[j]
                            umax_i[mu - 1] = oi
                        slot[j] = mu - 1
                    else:
                        ux[mu] = xv
                        uu[mu] = ud[j]
                        umax_i[mu] = oi
                        slot[j] = mu
                        mu += 1

                u_lm = np.empty(mu, dtype=np.float64)
                u_lv = np.empty(mu, dtype=np.float64)
                l_ptr = 0
                r_ptr = 0
                win_s = 0.0
                win_s2 = 0.0
                steps_since_refresh = 0
                for k in range(mu):
                    pos = ux[k]
                    lo_pos = pos - half_left
                    hi_pos = pos + half_right
                    while r_ptr < mu and ux[r_ptr] <= hi_pos:
                        uval = uu[r_ptr]
                        win_s += uval
                        win_s2 += uval * uval
                        r_ptr += 1
                    while l_ptr < r_ptr and ux[l_ptr] < lo_pos:
                        uval = uu[l_ptr]
                        win_s -= uval
                        win_s2 -= uval * uval
                        l_ptr += 1
                    cnt = r_ptr - l_ptr
                    steps_since_refresh += 1
                    if steps_since_refresh >= 64 or (
                        cnt >= 30 and (win_s2 - (win_s * win_s) / cnt) <= 1e-8 * win_s2
                    ):
                        rs = 0.0
                        rs2 = 0.0
                        for q in range(l_ptr, r_ptr):
                            uval = uu[q]
                            rs += uval
                            rs2 += uval * uval
                        win_s = rs
                        win_s2 = rs2
                        steps_since_refresh = 0
                    if cnt < 30:
                        lm = mean
                        lv = std2
                    else:
                        lm = win_s / cnt
                        lv = (win_s2 - (win_s * win_s) / cnt) / (cnt - 1.0)
                        if math.isnan(lv) or math.isinf(lv):
                            lv = std2
                        if math.isnan(lm) or math.isinf(lm):
                            lm = mean
                    u_lm[k] = lm
                    u_lv[k] = lv

                for j in range(m):
                    sk = slot[j]
                    lv = u_lv[sk]
                    if lv <= 0.0:
                        out_val = 0.0
                    else:
                        val = (uu[sk] - u_lm[sk]) / math.sqrt(lv)
                        if math.isnan(val) or math.isinf(val):
                            out_val = 0.0
                        else:
                            out_val = val * weight
                    v_arr[idx_d[j]] = out_val

    sig_ext_dense = types.void(
        f64_2d_ro,
        f64_2d_ro,
        f64_2d_ro,
        i64_ro,
        i64_ro,
        f64_rw,
        f64_rw,
        f64_rw,
        i32_rw,
        types.float64,
    )

    @numba.njit([sig_ext_dense], cache=False, boundscheck=False, nogil=True)
    def _extrema_3x3x3_dense(Lp, Lc, Ln, nz_r, nz_c, vAll, Scales, pAll, upd_buf, cur_scale):
        n_rows = Lc.shape[0]
        n_cols = Lc.shape[1]
        n_nz = nz_r.shape[0]
        if n_nz == 0:
            return
        loc_min = math.inf
        sum_abs = 0.0
        n_upd = 0
        for k in range(n_nz):
            r = nz_r[k]
            col = nz_c[k]
            lc = Lc[r, col]
            abs_lc = -lc if lc < 0.0 else lc
            if abs_lc < loc_min:
                loc_min = abs_lc
            sum_abs += abs_lc
            if lc <= vAll[k]:
                continue

            r0 = r - 1 if r > 0 else 0
            r1 = r + 1 if r + 1 < n_rows else n_rows - 1
            c0 = col - 1 if col > 0 else 0
            c1 = col + 1 if col + 1 < n_cols else n_cols - 1
            on_border = (r == 0) or (r == n_rows - 1) or (col == 0) or (col == n_cols - 1)

            is_c_max = True
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    if Lc[rr, cc] > lc:
                        is_c_max = False
                        break
                if not is_c_max:
                    break
            if not is_c_max:
                continue

            lp_center = Lp[r, col]
            max_p = 0.0 if (on_border and 0.0 > lp_center) else lp_center
            p_ok = True
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    val = Lp[rr, cc]
                    if val >= lc:
                        p_ok = False
                        break
                    if val > max_p:
                        max_p = val
                if not p_ok:
                    break
            if not p_ok:
                continue
            is_p_max = lp_center == max_p

            ln_center = Ln[r, col]
            max_n = 0.0 if (on_border and 0.0 > ln_center) else ln_center
            n_ok = True
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    val = Ln[rr, cc]
                    if val >= lc:
                        n_ok = False
                        break
                    if val > max_n:
                        max_n = val
                if not n_ok:
                    break
            if not n_ok:
                continue
            if not is_p_max and ln_center != max_n:
                continue

            vAll[k] = lc
            Scales[k] = cur_scale
            upd_buf[n_upd] = k
            n_upd += 1

        if n_upd > 0:
            scale = (sum_abs / n_nz) - loc_min
            if scale > 0.0:
                inv_scale = 1.0 / scale
                for j in range(n_upd):
                    idx = upd_buf[j]
                    pAll[idx] = math.exp(-(vAll[idx] - loc_min) * inv_scale)
            else:
                for j in range(n_upd):
                    pAll[upd_buf[j]] = 0.0

    @numba.njit(
        [types.int64(i64_ro, i64_ro, f64_ro, types.int64, types.int64, types.int64, f64_2d_rw, u8_2d_rw, i64_rw, i64_rw)],
        cache=False,
        boundscheck=False,
        nogil=True,
    )
    def _build_tile_band(xc, yc, vc, n, d_max, pad, c_band, nz_mask, nz_r, nz_d):
        w_tot = c_band.shape[1]
        for r in range(n):
            d_hi = d_max
            if d_hi > n - 1 - r:
                d_hi = n - 1 - r
            for col_i in range(0, pad + 5):
                c_band[r, col_i] = 0.0
            if d_hi >= 5:
                for d in range(5, d_hi + 1):
                    c_band[r, pad + d] = -2.0
                for col_i in range(pad + d_hi + 1, w_tot):
                    c_band[r, col_i] = 0.0
            else:
                for col_i in range(pad + 5, w_tot):
                    c_band[r, col_i] = 0.0
            for d in range(4, d_max + 1):
                nz_mask[r, d] = 0

        m = xc.shape[0]
        for i in range(m):
            r = xc[i]
            col = yc[i]
            val = vc[i]
            d = col - r
            if 4 <= d <= d_max:
                nz_mask[r, d] = 1 if val != 0.0 else 0
            if 5 <= d <= d_max:
                c_band[r, pad + d] = val - 2.0

        cnt = 0
        for r in range(n):
            d_hi = d_max
            if d_hi > n - 1 - r:
                d_hi = n - 1 - r
            for d in range(4, d_hi + 1):
                if nz_mask[r, d] != 0:
                    nz_r[cnt] = r
                    nz_d[cnt] = d
                    cnt += 1
        return cnt

    @numba.njit([types.int64(types.int64, types.int64)], cache=False, boundscheck=False, nogil=True)
    def _reflect_idx(idx, n):
        while idx < 0 or idx >= n:
            if idx < 0:
                idx = -idx - 1
            else:
                idx = 2 * n - 1 - idx
        return idx

    sig_gauss_band = types.void(
        f64_2d_ro,
        f64_2d_rw,
        f64_2d_rw,
        f64_2d_rw,
        types.int64,
        types.int64,
        types.int64,
        f64_ro,
        types.int64,
        types.boolean,
    )

    @numba.njit([sig_gauss_band], cache=False, boundscheck=False, nogil=True, fastmath=True)
    def _gauss_band_ring_dog(c_band, h_ring, g_prev, l_out, n, d_max, pad, w_half, rad, do_dog):
        ring_mask = h_ring.shape[0] - 1
        w0 = w_half[0]
        h_lo_glob = 2 - rad
        h_hi_glob = d_max + 2 + rad

        prefill_end = rad + 1 if rad + 1 < n else n
        for hr in range(prefill_end):
            slot = hr & ring_mask
            d_lo = h_lo_glob if h_lo_glob >= -hr else -hr
            d_hi = h_hi_glob if h_hi_glob <= n - 1 - hr else n - 1 - hr
            if d_lo > d_hi:
                continue
            d_int_lo = rad - hr
            if d_int_lo < d_lo:
                d_int_lo = d_lo
            d_int_hi = n - 1 - rad - hr
            if d_int_hi > d_hi:
                d_int_hi = d_hi
            left_end = d_int_lo if d_int_lo <= d_hi + 1 else d_hi + 1
            for d in range(d_lo, left_end):
                col = hr + d
                acc = w0 * (c_band[hr, pad + d] if (5 <= d <= d_max) else 0.0)
                for k in range(1, rad + 1):
                    c1 = _reflect_idx(col - k, n) - hr
                    v1 = c_band[hr, pad + c1] if (5 <= c1 <= d_max) else 0.0
                    c2 = _reflect_idx(col + k, n) - hr
                    v2 = c_band[hr, pad + c2] if (5 <= c2 <= d_max) else 0.0
                    acc += w_half[k] * (v1 + v2)
                h_ring[slot, pad + d] = acc
            if d_int_lo <= d_int_hi:
                for d in range(d_int_lo, d_int_hi + 1):
                    h_ring[slot, pad + d] = w0 * c_band[hr, pad + d]
                k = 1
                while k + 3 <= rad:
                    w1, w2, w3, w4 = w_half[k], w_half[k + 1], w_half[k + 2], w_half[k + 3]
                    k1, k2, k3, k4 = k, k + 1, k + 2, k + 3
                    for d in range(d_int_lo, d_int_hi + 1):
                        p = pad + d
                        h_ring[slot, p] += (
                            w1 * (c_band[hr, p - k1] + c_band[hr, p + k1])
                            + w2 * (c_band[hr, p - k2] + c_band[hr, p + k2])
                            + w3 * (c_band[hr, p - k3] + c_band[hr, p + k3])
                            + w4 * (c_band[hr, p - k4] + c_band[hr, p + k4])
                        )
                    k += 4
                while k <= rad:
                    wk = w_half[k]
                    for d in range(d_int_lo, d_int_hi + 1):
                        p = pad + d
                        h_ring[slot, p] += wk * (c_band[hr, p - k] + c_band[hr, p + k])
                    k += 1
            right_start = d_int_hi + 1 if d_int_hi + 1 >= left_end else left_end
            for d in range(right_start, d_hi + 1):
                col = hr + d
                acc = w0 * (c_band[hr, pad + d] if (5 <= d <= d_max) else 0.0)
                for k in range(1, rad + 1):
                    c1 = _reflect_idx(col - k, n) - hr
                    v1 = c_band[hr, pad + c1] if (5 <= c1 <= d_max) else 0.0
                    c2 = _reflect_idx(col + k, n) - hr
                    v2 = c_band[hr, pad + c2] if (5 <= c2 <= d_max) else 0.0
                    acc += w_half[k] * (v1 + v2)
                h_ring[slot, pad + d] = acc

        g_row = np.empty(d_max + 3, dtype=np.float64)
        for r in range(n):
            hr = r + rad
            if hr < n and hr >= prefill_end:
                slot = hr & ring_mask
                d_lo = h_lo_glob if h_lo_glob >= -hr else -hr
                d_hi = h_hi_glob if h_hi_glob <= n - 1 - hr else n - 1 - hr
                if d_lo <= d_hi:
                    d_int_lo = rad - hr
                    if d_int_lo < d_lo:
                        d_int_lo = d_lo
                    d_int_hi = n - 1 - rad - hr
                    if d_int_hi > d_hi:
                        d_int_hi = d_hi
                    left_end = d_int_lo if d_int_lo <= d_hi + 1 else d_hi + 1
                    for d in range(d_lo, left_end):
                        col = hr + d
                        acc = w0 * (c_band[hr, pad + d] if (5 <= d <= d_max) else 0.0)
                        for k in range(1, rad + 1):
                            c1 = _reflect_idx(col - k, n) - hr
                            v1 = c_band[hr, pad + c1] if (5 <= c1 <= d_max) else 0.0
                            c2 = _reflect_idx(col + k, n) - hr
                            v2 = c_band[hr, pad + c2] if (5 <= c2 <= d_max) else 0.0
                            acc += w_half[k] * (v1 + v2)
                        h_ring[slot, pad + d] = acc
                    if d_int_lo <= d_int_hi:
                        for d in range(d_int_lo, d_int_hi + 1):
                            h_ring[slot, pad + d] = w0 * c_band[hr, pad + d]
                        k = 1
                        while k + 3 <= rad:
                            w1, w2, w3, w4 = w_half[k], w_half[k + 1], w_half[k + 2], w_half[k + 3]
                            k1, k2, k3, k4 = k, k + 1, k + 2, k + 3
                            for d in range(d_int_lo, d_int_hi + 1):
                                p = pad + d
                                h_ring[slot, p] += (
                                    w1 * (c_band[hr, p - k1] + c_band[hr, p + k1])
                                    + w2 * (c_band[hr, p - k2] + c_band[hr, p + k2])
                                    + w3 * (c_band[hr, p - k3] + c_band[hr, p + k3])
                                    + w4 * (c_band[hr, p - k4] + c_band[hr, p + k4])
                                )
                            k += 4
                        while k <= rad:
                            wk = w_half[k]
                            for d in range(d_int_lo, d_int_hi + 1):
                                p = pad + d
                                h_ring[slot, p] += wk * (c_band[hr, p - k] + c_band[hr, p + k])
                            k += 1
                    right_start = d_int_hi + 1 if d_int_hi + 1 >= left_end else left_end
                    for d in range(right_start, d_hi + 1):
                        col = hr + d
                        acc = w0 * (c_band[hr, pad + d] if (5 <= d <= d_max) else 0.0)
                        for k in range(1, rad + 1):
                            c1 = _reflect_idx(col - k, n) - hr
                            v1 = c_band[hr, pad + c1] if (5 <= c1 <= d_max) else 0.0
                            c2 = _reflect_idx(col + k, n) - hr
                            v2 = c_band[hr, pad + c2] if (5 <= c2 <= d_max) else 0.0
                            acc += w_half[k] * (v1 + v2)
                        h_ring[slot, pad + d] = acc

            d_end = d_max + 2
            if d_end > n - 1 - r:
                d_end = n - 1 - r
            if d_end < 2:
                continue

            s_cur = r & ring_mask
            if rad <= r and r < n - rad:
                for d in range(2, d_end + 1):
                    g_row[d] = w0 * h_ring[s_cur, pad + d]
                u = 1
                while u + 3 <= rad:
                    w1, w2, w3, w4 = w_half[u], w_half[u + 1], w_half[u + 2], w_half[u + 3]
                    u1, u2, u3, u4 = u, u + 1, u + 2, u + 3
                    su1, sd1 = (r - u1) & ring_mask, (r + u1) & ring_mask
                    su2, sd2 = (r - u2) & ring_mask, (r + u2) & ring_mask
                    su3, sd3 = (r - u3) & ring_mask, (r + u3) & ring_mask
                    su4, sd4 = (r - u4) & ring_mask, (r + u4) & ring_mask
                    for d in range(2, d_end + 1):
                        p = pad + d
                        g_row[d] += (
                            w1 * (h_ring[su1, p + u1] + h_ring[sd1, p - u1])
                            + w2 * (h_ring[su2, p + u2] + h_ring[sd2, p - u2])
                            + w3 * (h_ring[su3, p + u3] + h_ring[sd3, p - u3])
                            + w4 * (h_ring[su4, p + u4] + h_ring[sd4, p - u4])
                        )
                    u += 4
                while u <= rad:
                    wu = w_half[u]
                    su = (r - u) & ring_mask
                    sd = (r + u) & ring_mask
                    for d in range(2, d_end + 1):
                        p = pad + d
                        g_row[d] += wu * (h_ring[su, p + u] + h_ring[sd, p - u])
                    u += 1
            else:
                for d in range(2, d_end + 1):
                    col = r + d
                    acc = w0 * h_ring[s_cur, pad + d]
                    for u in range(1, rad + 1):
                        r1 = _reflect_idx(r - u, n)
                        d1 = col - r1
                        v1 = h_ring[r1 & ring_mask, pad + d1] if (h_lo_glob <= d1 <= h_hi_glob) else 0.0
                        r2 = _reflect_idx(r + u, n)
                        d2 = col - r2
                        v2 = h_ring[r2 & ring_mask, pad + d2] if (h_lo_glob <= d2 <= h_hi_glob) else 0.0
                        acc += w_half[u] * (v1 + v2)
                    g_row[d] = acc

            if do_dog:
                for d in range(2, d_end + 1):
                    gv = g_row[d]
                    l_out[r, d] = g_prev[r, d] - gv
                    g_prev[r, d] = gv
            else:
                for d in range(2, d_end + 1):
                    g_prev[r, d] = g_row[d]

    sig_ext_band = types.void(
        f64_2d_ro,
        f64_2d_ro,
        f64_2d_ro,
        i64_ro,
        i64_ro,
        types.int64,
        f64_rw,
        f64_rw,
        f64_rw,
        i32_rw,
        types.float64,
    )

    @numba.njit([sig_ext_band], cache=False, boundscheck=False, nogil=True)
    def _extrema_3x3x3_band(Lp, Lc, Ln, nz_r, nz_d, n_rows, vAll, Scales, pAll, upd_buf, cur_scale):
        n_nz = nz_r.shape[0]
        if n_nz == 0:
            return
        loc_min = math.inf
        sum_abs = 0.0
        n_upd = 0
        for k in range(n_nz):
            r = nz_r[k]
            d = nz_d[k]
            col = r + d
            lc = Lc[r, d]
            abs_lc = -lc if lc < 0.0 else lc
            if abs_lc < loc_min:
                loc_min = abs_lc
            sum_abs += abs_lc
            if lc <= vAll[k]:
                continue

            r0 = r - 1 if r > 0 else 0
            r1 = r + 1 if r + 1 < n_rows else n_rows - 1
            c0 = col - 1 if col > 0 else 0
            c1 = col + 1 if col + 1 < n_rows else n_rows - 1
            on_border = (r == 0) or (r == n_rows - 1) or (col == 0) or (col == n_rows - 1)

            is_c_max = True
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    if Lc[rr, cc - rr] > lc:
                        is_c_max = False
                        break
                if not is_c_max:
                    break
            if not is_c_max:
                continue

            lp_center = Lp[r, d]
            max_p = 0.0 if (on_border and 0.0 > lp_center) else lp_center
            p_ok = True
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    val = Lp[rr, cc - rr]
                    if val >= lc:
                        p_ok = False
                        break
                    if val > max_p:
                        max_p = val
                if not p_ok:
                    break
            if not p_ok:
                continue
            is_p_max = lp_center == max_p

            ln_center = Ln[r, d]
            max_n = 0.0 if (on_border and 0.0 > ln_center) else ln_center
            n_ok = True
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    val = Ln[rr, cc - rr]
                    if val >= lc:
                        n_ok = False
                        break
                    if val > max_n:
                        max_n = val
                if not n_ok:
                    break
            if not n_ok:
                continue
            if not is_p_max and ln_center != max_n:
                continue

            vAll[k] = lc
            Scales[k] = cur_scale
            upd_buf[n_upd] = k
            n_upd += 1

        if n_upd > 0:
            scale = (sum_abs / n_nz) - loc_min
            if scale > 0.0:
                inv_scale = 1.0 / scale
                for j in range(n_upd):
                    idx = upd_buf[j]
                    pAll[idx] = math.exp(-(vAll[idx] - loc_min) * inv_scale)
            else:
                for j in range(n_upd):
                    pAll[upd_buf[j]] = 0.0

    sig_fill_s = types.void(
        f64_2d_ro,
        f64_2d_rw,
        types.int64,
        types.int64,
        types.int64,
        types.int64,
        types.int64,
        types.int64,
        types.int64,
        types.int64,
    )

    @numba.njit([sig_fill_s], cache=False, boundscheck=False, nogil=True)
    def _fill_s_rect(c_band, s_mat, r_lo_h, n_rows_h, col_lo, w_out, n, d_max, pad, r_max):
        for ri in range(n_rows_h):
            r = _reflect_idx(r_lo_h + ri, n)
            base_out = ri * w_out
            j_int_lo = r_max - col_lo
            if j_int_lo < 0:
                j_int_lo = 0
            if j_int_lo > w_out:
                j_int_lo = w_out
            j_int_hi = (n - 1 - r_max) - col_lo
            if j_int_hi < -1:
                j_int_hi = -1
            if j_int_hi >= w_out:
                j_int_hi = w_out - 1

            left_end = j_int_lo if j_int_lo <= w_out else w_out
            for j in range(0, left_end):
                col = col_lo + j
                d = col - r
                s_mat[0, base_out + j] = c_band[r, pad + d] if (5 <= d <= d_max) else 0.0
                for k in range(1, r_max + 1):
                    c1 = _reflect_idx(col - k, n) - r
                    v1 = c_band[r, pad + c1] if (5 <= c1 <= d_max) else 0.0
                    c2 = _reflect_idx(col + k, n) - r
                    v2 = c_band[r, pad + c2] if (5 <= c2 <= d_max) else 0.0
                    s_mat[k, base_out + j] = v1 + v2

            if j_int_lo <= j_int_hi:
                j_nz_lo = (r + 5 - r_max) - col_lo
                if j_nz_lo < j_int_lo:
                    j_nz_lo = j_int_lo
                j_nz_hi = (r + d_max + r_max) - col_lo
                if j_nz_hi > j_int_hi:
                    j_nz_hi = j_int_hi
                if j_nz_lo > j_nz_hi:
                    for k in range(r_max + 1):
                        for j in range(j_int_lo, j_int_hi + 1):
                            s_mat[k, base_out + j] = 0.0
                else:
                    for k in range(r_max + 1):
                        for j in range(j_int_lo, j_nz_lo):
                            s_mat[k, base_out + j] = 0.0
                        for j in range(j_nz_hi + 1, j_int_hi + 1):
                            s_mat[k, base_out + j] = 0.0
                    p_base = pad + col_lo - r
                    for j in range(j_nz_lo, j_nz_hi + 1):
                        s_mat[0, base_out + j] = c_band[r, p_base + j]
                    for k in range(1, r_max + 1):
                        for j in range(j_nz_lo, j_nz_hi + 1):
                            p = p_base + j
                            s_mat[k, base_out + j] = c_band[r, p - k] + c_band[r, p + k]

            right_start = j_int_hi + 1 if j_int_hi + 1 >= left_end else left_end
            for j in range(right_start, w_out):
                col = col_lo + j
                d = col - r
                s_mat[0, base_out + j] = c_band[r, pad + d] if (5 <= d <= d_max) else 0.0
                for k in range(1, r_max + 1):
                    c1 = _reflect_idx(col - k, n) - r
                    v1 = c_band[r, pad + c1] if (5 <= c1 <= d_max) else 0.0
                    c2 = _reflect_idx(col + k, n) - r
                    v2 = c_band[r, pad + c2] if (5 <= c2 <= d_max) else 0.0
                    s_mat[k, base_out + j] = v1 + v2

    sig_oct_ext = types.void(
        f64_3d_ro,
        f64_2d_rw,
        f64_2d_rw,
        f64_2d_rw,
        types.int64,
        types.int64,
        types.int64,
        i64_ro,
        i64_ro,
        types.int64,
        types.int64,
        f64_rw,
        f64_rw,
        i8_rw,
        f64_ro,
        types.int64,
        f64_rw,
        f64_rw,
    )

    @numba.njit([sig_oct_ext], cache=False, boundscheck=False, nogil=True)
    def _octave_dog_extrema_strip(
        G_s,
        Lp,
        Lc,
        Ln,
        r_lo_buf,
        col_lo,
        n_size,
        nz_r,
        nz_d,
        k_lo,
        k_hi,
        vAll,
        Scales,
        win_m,
        oct_scales,
        m_base,
        loc_min_arr,
        sum_abs_arr,
    ):
        n_rows_buf = G_s.shape[1]
        w_out = G_s.shape[2]
        n_steps = oct_scales.shape[0]
        for rr in range(n_rows_buf):
            for cc in range(w_out):
                Lp[rr, cc] = G_s[0, rr, cc] - G_s[1, rr, cc]
                Lc[rr, cc] = G_s[1, rr, cc] - G_s[2, rr, cc]

        for step_i in range(n_steps):
            s_prev = step_i + 2
            s_next = step_i + 3
            for rr in range(n_rows_buf):
                for cc in range(w_out):
                    Ln[rr, cc] = G_s[s_prev, rr, cc] - G_s[s_next, rr, cc]

            m_idx = m_base + step_i
            cur_scale = oct_scales[step_i]
            lm = loc_min_arr[m_idx]
            sa = sum_abs_arr[m_idx]

            for k in range(k_lo, k_hi):
                r = nz_r[k]
                col = r + nz_d[k]
                ri = r - r_lo_buf
                ci = col - col_lo
                lc = Lc[ri, ci]
                abs_lc = -lc if lc < 0.0 else lc
                if abs_lc < lm:
                    lm = abs_lc
                sa += abs_lc
                if lc <= vAll[k]:
                    continue

                dr0 = -1 if r > 0 else 0
                dr1 = 1 if r + 1 < n_size else 0
                dc0 = -1 if col > 0 else 0
                dc1 = 1 if col + 1 < n_size else 0
                on_border = (r == 0) or (r == n_size - 1) or (col == 0) or (col == n_size - 1)

                is_c_max = True
                for dr in range(dr0, dr1 + 1):
                    for dc in range(dc0, dc1 + 1):
                        if Lc[ri + dr, ci + dc] > lc:
                            is_c_max = False
                            break
                    if not is_c_max:
                        break
                if not is_c_max:
                    continue

                lp_c = Lp[ri, ci]
                max_p = 0.0 if (on_border and 0.0 > lp_c) else lp_c
                p_ok = True
                for dr in range(dr0, dr1 + 1):
                    for dc in range(dc0, dc1 + 1):
                        val = Lp[ri + dr, ci + dc]
                        if val >= lc:
                            p_ok = False
                            break
                        if val > max_p:
                            max_p = val
                    if not p_ok:
                        break
                if not p_ok:
                    continue
                is_p_max = lp_c == max_p

                ln_c = Ln[ri, ci]
                max_n = 0.0 if (on_border and 0.0 > ln_c) else ln_c
                n_ok = True
                for dr in range(dr0, dr1 + 1):
                    for dc in range(dc0, dc1 + 1):
                        val = Ln[ri + dr, ci + dc]
                        if val >= lc:
                            n_ok = False
                            break
                        if val > max_n:
                            max_n = val
                    if not n_ok:
                        break
                if not n_ok:
                    continue
                if not is_p_max and ln_c != max_n:
                    continue

                vAll[k] = lc
                Scales[k] = cur_scale
                win_m[k] = m_idx

            loc_min_arr[m_idx] = lm
            sum_abs_arr[m_idx] = sa
            Lp, Lc, Ln = Lc, Ln, Lp

    @numba.njit(
        [types.void(f64_ro, i8_ro, f64_ro, f64_ro, f64_rw)],
        cache=False,
        boundscheck=False,
        nogil=True,
    )
    def _finalize_pvals(vAll, win_m, loc_min_arr, sum_abs_arr, pAll):
        n_nz = vAll.shape[0]
        if n_nz == 0:
            return
        n_m = loc_min_arr.shape[0]
        inv_scales = np.empty(n_m, dtype=np.float64)
        for m in range(n_m):
            sc = (sum_abs_arr[m] / n_nz) - loc_min_arr[m]
            inv_scales[m] = (1.0 / sc) if sc > 0.0 else 0.0
        for k in range(n_nz):
            m = int(win_m[k])
            if m >= 0:
                inv_sc = inv_scales[m]
                if inv_sc > 0.0:
                    pAll[k] = math.exp(-(vAll[k] - loc_min_arr[m]) * inv_sc)
                else:
                    pAll[k] = 0.0

    @numba.njit(
        [types.int64(u8_2d_ro, types.int64, types.int64, types.int64, types.int64, types.int64)],
        cache=False,
        boundscheck=False,
        nogil=True,
    )
    def _count_nz_window_numba(nz_mask, xi, yi, rad, n_size, d_max):
        if xi < rad or yi < rad:
            return 0
        r_end = xi + rad + 1
        if r_end > n_size:
            r_end = n_size
        c_end = yi + rad + 1
        if c_end > n_size:
            c_end = n_size
        c_lo = yi - rad
        total = 0
        for rr in range(xi - rad, r_end):
            d_lo = c_lo - rr
            if d_lo < 4:
                d_lo = 4
            d_hi = (c_end - 1) - rr
            if d_hi > d_max:
                d_hi = d_max
            for d in range(d_lo, d_hi + 1):
                total += nz_mask[rr, d]
        return total

    @numba.njit(
        [types.int64(i64_ro, i64_ro, types.int64, types.int64, types.int64, types.int64, i32_rw)],
        cache=False,
        boundscheck=False,
        nogil=True,
    )
    def _filter_k_col_range(nz_r, nz_d, k_lo, k_hi, c_own_lo, c_own_hi, out_k):
        cnt = 0
        for k in range(k_lo, k_hi):
            col = nz_r[k] + nz_d[k]
            if c_own_lo <= col < c_own_hi:
                out_k[cnt] = k
                cnt += 1
        return cnt

    sig_inplace_ext = types.void(
        f64_3d_rw,
        types.int64,
        types.int64,
        types.int64,
        i64_ro,
        i64_ro,
        i32_ro,
        types.int64,
        f64_rw,
        f64_rw,
        i8_rw,
        i64_ro,
        f64_ro,
        types.int64,
        types.int64,
        f64_rw,
        f64_rw,
    )

    @numba.njit([sig_inplace_ext], cache=False, boundscheck=False, nogil=True)
    def _inplace_dog_extrema_unified(
        G_s,
        sr_lo,
        col_lo,
        n_size,
        nz_r,
        nz_d,
        k_idx_buf,
        n_kt,
        vAll,
        Scales,
        win_m,
        s_start_arr,
        oct_scales_flat,
        n_oct,
        n_steps_per_oct,
        loc_min_arr,
        sum_abs_arr,
    ):
        n_sig = G_s.shape[0]
        sr_n = G_s.shape[1]
        w_sub = G_s.shape[2]
        for si in range(n_sig - 1):
            for rr in range(sr_n):
                for cc in range(w_sub):
                    G_s[si, rr, cc] = G_s[si, rr, cc] - G_s[si + 1, rr, cc]

        for j in range(n_kt):
            k = k_idx_buf[j]
            r = nz_r[k]
            col = r + nz_d[k]
            ri = r - sr_lo
            ci = col - col_lo
            v_cur = vAll[k]
            sc_cur = Scales[k]
            wm_cur = win_m[k]
            updated = False
            on_border = (r == 0) or (r == n_size - 1) or (col == 0) or (col == n_size - 1)

            if not on_border:
                for o_i in range(n_oct):
                    base = s_start_arr[o_i]
                    m_base = o_i * n_steps_per_oct
                    for step_i in range(n_steps_per_oct):
                        m_idx = m_base + step_i
                        s_c = base + step_i + 1
                        lc = G_s[s_c, ri, ci]
                        abs_lc = -lc if lc < 0.0 else lc
                        if abs_lc < loc_min_arr[m_idx]:
                            loc_min_arr[m_idx] = abs_lc
                        sum_abs_arr[m_idx] += abs_lc
                        if lc <= v_cur:
                            continue
                        if (
                            G_s[s_c, ri - 1, ci - 1] > lc
                            or G_s[s_c, ri - 1, ci] > lc
                            or G_s[s_c, ri - 1, ci + 1] > lc
                            or G_s[s_c, ri, ci - 1] > lc
                            or G_s[s_c, ri, ci + 1] > lc
                            or G_s[s_c, ri + 1, ci - 1] > lc
                            or G_s[s_c, ri + 1, ci] > lc
                            or G_s[s_c, ri + 1, ci + 1] > lc
                        ):
                            continue
                        s_p = base + step_i
                        p0 = G_s[s_p, ri - 1, ci - 1]
                        p1 = G_s[s_p, ri - 1, ci]
                        p2 = G_s[s_p, ri - 1, ci + 1]
                        p3 = G_s[s_p, ri, ci - 1]
                        p4 = G_s[s_p, ri, ci]
                        p5 = G_s[s_p, ri, ci + 1]
                        p6 = G_s[s_p, ri + 1, ci - 1]
                        p7 = G_s[s_p, ri + 1, ci]
                        p8 = G_s[s_p, ri + 1, ci + 1]
                        mp = p0
                        if p1 > mp:
                            mp = p1
                        if p2 > mp:
                            mp = p2
                        if p3 > mp:
                            mp = p3
                        if p4 > mp:
                            mp = p4
                        if p5 > mp:
                            mp = p5
                        if p6 > mp:
                            mp = p6
                        if p7 > mp:
                            mp = p7
                        if p8 > mp:
                            mp = p8
                        if mp >= lc:
                            continue
                        is_p_max = p4 == mp

                        s_n = base + step_i + 2
                        n0 = G_s[s_n, ri - 1, ci - 1]
                        n1 = G_s[s_n, ri - 1, ci]
                        n2 = G_s[s_n, ri - 1, ci + 1]
                        n3 = G_s[s_n, ri, ci - 1]
                        n4 = G_s[s_n, ri, ci]
                        n5 = G_s[s_n, ri, ci + 1]
                        n6 = G_s[s_n, ri + 1, ci - 1]
                        n7 = G_s[s_n, ri + 1, ci]
                        n8 = G_s[s_n, ri + 1, ci + 1]
                        mn = n0
                        if n1 > mn:
                            mn = n1
                        if n2 > mn:
                            mn = n2
                        if n3 > mn:
                            mn = n3
                        if n4 > mn:
                            mn = n4
                        if n5 > mn:
                            mn = n5
                        if n6 > mn:
                            mn = n6
                        if n7 > mn:
                            mn = n7
                        if n8 > mn:
                            mn = n8
                        if mn >= lc:
                            continue
                        if not is_p_max and n4 != mn:
                            continue
                        v_cur = lc
                        sc_cur = oct_scales_flat[m_idx]
                        wm_cur = m_idx
                        updated = True
            else:
                dr0 = -1 if r > 0 else 0
                dr1 = 1 if r + 1 < n_size else 0
                dc0 = -1 if col > 0 else 0
                dc1 = 1 if col + 1 < n_size else 0
                for o_i in range(n_oct):
                    base = s_start_arr[o_i]
                    m_base = o_i * n_steps_per_oct
                    for step_i in range(n_steps_per_oct):
                        m_idx = m_base + step_i
                        s_c = base + step_i + 1
                        lc = G_s[s_c, ri, ci]
                        abs_lc = -lc if lc < 0.0 else lc
                        if abs_lc < loc_min_arr[m_idx]:
                            loc_min_arr[m_idx] = abs_lc
                        sum_abs_arr[m_idx] += abs_lc
                        if lc <= v_cur:
                            continue
                        is_c_max = True
                        for dr in range(dr0, dr1 + 1):
                            for dc in range(dc0, dc1 + 1):
                                if G_s[s_c, ri + dr, ci + dc] > lc:
                                    is_c_max = False
                                    break
                            if not is_c_max:
                                break
                        if not is_c_max:
                            continue
                        s_p = base + step_i
                        lp_c = G_s[s_p, ri, ci]
                        max_p = 0.0 if 0.0 > lp_c else lp_c
                        p_ok = True
                        for dr in range(dr0, dr1 + 1):
                            for dc in range(dc0, dc1 + 1):
                                val = G_s[s_p, ri + dr, ci + dc]
                                if val >= lc:
                                    p_ok = False
                                    break
                                if val > max_p:
                                    max_p = val
                            if not p_ok:
                                break
                        if not p_ok:
                            continue
                        is_p_max = lp_c == max_p
                        s_n = base + step_i + 2
                        ln_c = G_s[s_n, ri, ci]
                        max_n = 0.0 if 0.0 > ln_c else ln_c
                        n_ok = True
                        for dr in range(dr0, dr1 + 1):
                            for dc in range(dc0, dc1 + 1):
                                val = G_s[s_n, ri + dr, ci + dc]
                                if val >= lc:
                                    n_ok = False
                                    break
                                if val > max_n:
                                    max_n = val
                            if not n_ok:
                                break
                        if not n_ok:
                            continue
                        if not is_p_max and ln_c != max_n:
                            continue
                        v_cur = lc
                        sc_cur = oct_scales_flat[m_idx]
                        wm_cur = m_idx
                        updated = True

            if updated:
                vAll[k] = v_cur
                Scales[k] = sc_cur
                win_m[k] = wm_cur

    run_tile_dgemm_fn = None
    try:
        from numba.extending import get_cython_function_address
        import scipy.linalg.cython_blas  # noqa: F401

        _dgemm_addr = get_cython_function_address("scipy.linalg.cython_blas", "dgemm")
        _dgemm_c = ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(_dgemm_addr)

        sig_run_tile = types.void(
            f64_2d_ro,   # c_band
            i64_ro,      # nz_r
            i64_ro,      # nz_d
            i64_ro,      # nz_row_ptr
            types.int64, # chunk_size
            types.int64, # distance_in_px
            types.int64, # pad
            types.int64, # n_sig
            types.int64, # r_max
            types.int64, # s_blk
            types.int64, # b_sub
            types.int64, # w_tile
            f64_ro,      # w_flat
            i64_ro,      # w_off
            i64_ro,      # w_g0
            i64_ro,      # w_g1
            i64_ro,      # w_rm
            f64_ro,      # t_flat
            i64_ro,      # t_off
            i64_ro,      # t_ld
            i64_ro,      # rads_arr
            i64_ro,      # s_start_arr
            f64_ro,      # oct_scales_flat
            types.int64, # n_oct
            types.int64, # n_steps_per_oct
            f64_rw,      # s_buf
            f64_rw,      # h_buf
            f64_rw,      # g_buf
            i32_rw,      # k_tile_buf
            i32_rw,      # dgemm_i32 (len 6, caller-owned per-thread)
            f64_ro,      # dgemm_f64 (len 2: [1.0, 0.0], caller-owned)
            types.Array(types.uint8, 1, "C", readonly=True),  # dgemm_trans ([78], caller-owned)
            f64_rw,      # vAll
            f64_rw,      # Scales
            i8_rw,       # win_m
            f64_rw,      # loc_min_arr
            f64_rw,      # sum_abs_arr
        )

        @numba.njit([sig_run_tile], cache=False, boundscheck=False, nogil=True)
        def _run_tile_nogil_dgemm(
            c_band,
            nz_r,
            nz_d,
            nz_row_ptr,
            chunk_size,
            distance_in_px,
            pad,
            n_sig,
            r_max,
            s_blk,
            b_sub,
            w_tile,
            w_flat,
            w_off,
            w_g0,
            w_g1,
            w_rm,
            t_flat,
            t_off,
            t_ld,
            rads_arr,
            s_start_arr,
            oct_scales_flat,
            n_oct,
            n_steps_per_oct,
            s_buf,
            h_buf,
            g_buf,
            k_tile_buf,
            dgemm_i32,
            dgemm_f64,
            dgemm_trans,
            vAll,
            Scales,
            win_m,
            loc_min_arr,
            sum_abs_arr,
        ):
            p_trans = dgemm_trans.ctypes.data
            p_i32 = dgemm_i32.ctypes.data
            p_m = p_i32
            p_n = p_i32 + 4
            p_k = p_i32 + 8
            p_lda = p_i32 + 12
            p_ldb = p_i32 + 16
            p_ldc = p_i32 + 20
            p_f64 = dgemm_f64.ctypes.data
            p_alpha = p_f64
            p_beta = p_f64 + 8

            p_s = s_buf.ctypes.data
            p_h = h_buf.ctypes.data
            p_g = g_buf.ctypes.data
            p_w = w_flat.ctypes.data
            p_t = t_flat.ctypes.data

            n_grp = w_g0.shape[0]
            c_step = w_tile - 2

            for R0 in range(0, chunk_size, s_blk):
                R1 = R0 + s_blk
                if R1 > chunk_size:
                    R1 = chunk_size
                k_blk_lo = nz_row_ptr[R0]
                k_blk_hi = nz_row_ptr[R1]
                if k_blk_lo == k_blk_hi:
                    continue
                r_lo_blk = R0 - 1 if R0 > 0 else 0
                r_hi_blk = R1 + 1 if R1 < chunk_size else chunk_size
                n_rows_blk = r_hi_blk - r_lo_blk
                n_rows_h = n_rows_blk + 2 * r_max

                col_own_start = R0 + 4
                col_own_end = R1 - 1 + distance_in_px + 1
                if col_own_end > chunk_size:
                    col_own_end = chunk_size
                if col_own_start >= col_own_end:
                    continue

                for c_own_lo in range(col_own_start, col_own_end, c_step):
                    c_own_hi = c_own_lo + c_step
                    if c_own_hi > col_own_end:
                        c_own_hi = col_own_end
                    c_buf_lo = c_own_lo - 1
                    c_buf_hi = c_own_hi + 1
                    if c_buf_hi > chunk_size:
                        c_buf_hi = chunk_size
                    w_out = c_buf_hi - c_buf_lo
                    if w_out <= 0:
                        continue

                    # Quick check whether any pixel in [R0, R1) falls in [c_own_lo, c_own_hi)
                    any_hit = False
                    for k in range(k_blk_lo, k_blk_hi):
                        col = nz_r[k] + nz_d[k]
                        if c_own_lo <= col < c_own_hi:
                            any_hit = True
                            break
                    if not any_hit:
                        continue

                    hw = n_rows_h * w_out
                    sm = s_buf[: (r_max + 1) * hw].reshape((r_max + 1, hw))
                    _fill_s_rect(
                        c_band,
                        sm,
                        r_lo_blk - r_max,
                        n_rows_h,
                        c_buf_lo,
                        w_out,
                        chunk_size,
                        distance_in_px,
                        pad,
                        r_max,
                    )

                    # Horizontal BLAS-3 dgemm per group, trimming outer unused rows with stride hw
                    for g in range(n_grp):
                        g0 = w_g0[g]
                        g1 = w_g1[g]
                        g_rm = w_rm[g]
                        trim = r_max - g_rm
                        hw_g = (n_rows_h - 2 * trim) * w_out
                        n_g = g1 - g0
                        k_g = g_rm + 1
                        off_col = trim * w_out

                        dgemm_i32[0] = hw_g
                        dgemm_i32[1] = n_g
                        dgemm_i32[2] = k_g
                        dgemm_i32[3] = hw
                        dgemm_i32[4] = k_g
                        dgemm_i32[5] = hw
                        _dgemm_c(
                            p_trans,
                            p_trans,
                            p_m,
                            p_n,
                            p_k,
                            p_alpha,
                            p_s + np.int64(off_col) * 8,
                            p_lda,
                            p_w + np.int64(w_off[g]) * 8,
                            p_ldb,
                            p_beta,
                            p_h + np.int64(g0 * hw + off_col) * 8,
                            p_ldc,
                        )

                    for sub_r0 in range(R0, R1, b_sub):
                        sub_r1 = sub_r0 + b_sub
                        if sub_r1 > R1:
                            sub_r1 = R1
                        k_lo = nz_row_ptr[sub_r0]
                        k_hi = nz_row_ptr[sub_r1]
                        if k_lo == k_hi:
                            continue
                        if c_own_hi <= sub_r0 + 4 or c_own_lo >= sub_r1 + distance_in_px:
                            continue

                        n_kt = 0
                        min_col = c_own_hi
                        max_col = c_own_lo - 1
                        for k in range(k_lo, k_hi):
                            col = nz_r[k] + nz_d[k]
                            if c_own_lo <= col < c_own_hi:
                                k_tile_buf[n_kt] = k
                                n_kt += 1
                                if col < min_col:
                                    min_col = col
                                if col > max_col:
                                    max_col = col
                        if n_kt == 0:
                            continue

                        sub_c0 = min_col - 1
                        if sub_c0 < c_buf_lo:
                            sub_c0 = c_buf_lo
                        sub_c1 = max_col + 2
                        if sub_c1 > c_buf_hi:
                            sub_c1 = c_buf_hi
                        c_rel0 = sub_c0 - c_buf_lo
                        w_sub = sub_c1 - sub_c0

                        sr_lo = sub_r0 - 1 if sub_r0 > 0 else 0
                        sr_hi = sub_r1 + 1 if sub_r1 < chunk_size else chunk_size
                        sr_n = sr_hi - sr_lo
                        h_rel = (sr_lo - r_lo_blk) + r_max

                        dgemm_i32[0] = w_sub
                        dgemm_i32[1] = sr_n
                        dgemm_i32[3] = w_out
                        dgemm_i32[5] = w_sub
                        g_stride = sr_n * w_sub

                        for si in range(n_sig):
                            rad = rads_arr[si]
                            dgemm_i32[2] = sr_n + 2 * rad
                            dgemm_i32[4] = t_ld[si]
                            h_elem = si * hw + (h_rel - rad) * w_out + c_rel0
                            _dgemm_c(
                                p_trans,
                                p_trans,
                                p_m,
                                p_n,
                                p_k,
                                p_alpha,
                                p_h + np.int64(h_elem) * 8,
                                p_lda,
                                p_t + np.int64(t_off[si]) * 8,
                                p_ldb,
                                p_beta,
                                p_g + np.int64(si * g_stride) * 8,
                                p_ldc,
                            )

                        G_s = g_buf[: n_sig * g_stride].reshape((n_sig, sr_n, w_sub))
                        _inplace_dog_extrema_unified(
                            G_s,
                            sr_lo,
                            sub_c0,
                            chunk_size,
                            nz_r,
                            nz_d,
                            k_tile_buf,
                            n_kt,
                            vAll,
                            Scales,
                            win_m,
                            s_start_arr,
                            oct_scales_flat,
                            n_oct,
                            n_steps_per_oct,
                            loc_min_arr,
                            sum_abs_arr,
                        )

        run_tile_dgemm_fn = _run_tile_nogil_dgemm
    except Exception:
        run_tile_dgemm_fn = None

    u8_ro = types.Array(types.uint8, 1, "C", readonly=True)
    u8_rw = types.Array(types.uint8, 1, "C", readonly=False)
    sig_unshuf = types.void(u8_ro, types.int64, types.int64, types.int64, u8_rw, types.int64)

    @numba.njit([sig_unshuf], cache=False, boundscheck=False, nogil=True)
    def _unshuffle_copy_8(src, n_elem, sl_lo, sl_hi, dst, dst_elem_off):
        n2 = n_elem * 2
        n3 = n_elem * 3
        n4 = n_elem * 4
        n5 = n_elem * 5
        n6 = n_elem * 6
        n7 = n_elem * 7
        for i in range(sl_lo, sl_hi):
            o = (dst_elem_off + (i - sl_lo)) * 8
            dst[o] = src[i]
            dst[o + 1] = src[n_elem + i]
            dst[o + 2] = src[n2 + i]
            dst[o + 3] = src[n3 + i]
            dst[o + 4] = src[n4 + i]
            dst[o + 5] = src[n5 + i]
            dst[o + 6] = src[n6 + i]
            dst[o + 7] = src[n7 + i]

    @numba.njit([sig_unshuf], cache=False, boundscheck=False, nogil=True)
    def _unshuffle_copy_4(src, n_elem, sl_lo, sl_hi, dst, dst_elem_off):
        n2 = n_elem * 2
        n3 = n_elem * 3
        for i in range(sl_lo, sl_hi):
            o = (dst_elem_off + (i - sl_lo)) * 4
            dst[o] = src[i]
            dst[o + 1] = src[n_elem + i]
            dst[o + 2] = src[n2 + i]
            dst[o + 3] = src[n3 + i]

    _NUMBA_FILTER_CHUNK = _filter_csr_chunk
    _NUMBA_UNSHUFFLE_8 = _unshuffle_copy_8
    _NUMBA_UNSHUFFLE_4 = _unshuffle_copy_4
    _NUMBA_GROUP_DIAGS = _group_by_diag
    _NUMBA_COUNT_DIAGS_RANGE = _count_diags_range
    _NUMBA_SCATTER_DIAGS_RANGE = _scatter_diags_range
    _NUMBA_NORM_DIAGS = _normalize_diags_sliding
    _NUMBA_EXTREMA_DENSE = _extrema_3x3x3_dense
    _NUMBA_BUILD_BAND = _build_tile_band
    _NUMBA_GAUSS_BAND = _gauss_band_ring_dog
    _NUMBA_EXTREMA_BAND = _extrema_3x3x3_band
    _NUMBA_FILL_S_RECT = _fill_s_rect
    _NUMBA_OCT_DOG_EXT = _octave_dog_extrema_strip
    _NUMBA_INPLACE_DOG_EXT = _inplace_dog_extrema_unified
    _NUMBA_FILTER_K_COL = _filter_k_col_range
    _NUMBA_FINALIZE_P = _finalize_pvals
    _NUMBA_COUNT_NZ_WIN = _count_nz_window_numba
    _NUMBA_RUN_TILE_DGEMM = run_tile_dgemm_fn
    _NUMBA_READY = True
    return True


def _prepare():
    global _ORIG_REGULATOR, _ORIG_READ_MCOOLER, _ORIG_READ_COOLER, _ORIG_NORMALIZE_SPARSE, _ORIG_MUSTACHE
    from mustache import mustache

    _ORIG_REGULATOR = mustache.regulator
    _ORIG_READ_MCOOLER = mustache.read_mcooler
    _ORIG_READ_COOLER = mustache.read_cooler
    _ORIG_NORMALIZE_SPARSE = mustache.normalize_sparse
    _ORIG_MUSTACHE = mustache.mustache
    _init_numba_kernels()
    return True


def _collect_hdf5_gzip_chunks(ds, p_start, p_end):
    """Collect raw file (chunk_off, byte_offset, size) tuples for a 1D gzip HDF5 dataset."""
    if sys.byteorder != "little" or not hasattr(ds.id, "chunk_iter"):
        return None
    if ds.chunks is None or len(ds.chunks) != 1:
        return None
    if ds.compression != "gzip" or ds.fletcher32:
        return None
    if ds.dtype.byteorder not in ("=", "<", "|") or ds.dtype.itemsize not in (4, 8):
        return None
    csize = int(ds.chunks[0])
    if csize <= 0:
        return None
    c_lo = (p_start // csize) * csize
    c_hi = ((p_end - 1) // csize) * csize
    n_expected = (c_hi - c_lo) // csize + 1
    chunks = []
    ok = [True]

    def _cb(info):
        off = info.chunk_offset[0]
        if c_lo <= off <= c_hi:
            if info.filter_mask != 0 or info.size <= 0 or info.byte_offset == 0xFFFFFFFFFFFFFFFF:
                ok[0] = False
                return 1
            chunks.append((int(off), int(info.byte_offset), int(info.size)))
        return None

    ds.id.chunk_iter(_cb)
    if not ok[0] or len(chunks) != n_expected:
        return None
    chunks.sort(key=lambda item: item[0])
    return chunks, csize, c_lo, bool(ds.shuffle), int(ds.dtype.itemsize)


def _decompress_chunk_batch(fd, filepath, batch, p0, p1, b2_u8, cnt_u8, b2_meta, cnt_meta):
    """Worker: read, gzip-decompress, and byte-unshuffle a batch of HDF5 chunks."""
    b2_csize, b2_shuf, b2_item = b2_meta
    cnt_csize, cnt_shuf, cnt_item = cnt_meta
    unshuf8 = _NUMBA_UNSHUFFLE_8
    unshuf4 = _NUMBA_UNSHUFFLE_4
    use_pread = fd >= 0
    fh = None
    if not use_pread:
        fh = open(filepath, "rb")
    try:
        for is_b2, chunk_off, byte_offset, size in batch:
            if use_pread:
                raw = os.pread(fd, size, byte_offset)
            else:
                fh.seek(byte_offset)
                raw = fh.read(size)
            dec = zlib.decompress(raw)
            src_u8 = np.frombuffer(dec, dtype=np.uint8)
            if is_b2:
                csize, shuf, itemsize, dst_u8 = b2_csize, b2_shuf, b2_item, b2_u8
            else:
                csize, shuf, itemsize, dst_u8 = cnt_csize, cnt_shuf, cnt_item, cnt_u8
            sl_lo = p0 - chunk_off if p0 > chunk_off else 0
            sl_hi = p1 - chunk_off if p1 < chunk_off + csize else csize
            dst_off = (chunk_off + sl_lo) - p0
            if shuf:
                n_elem = src_u8.size // itemsize
                if itemsize == 8:
                    unshuf8(src_u8, n_elem, sl_lo, sl_hi, dst_u8, dst_off)
                else:
                    unshuf4(src_u8, n_elem, sl_lo, sl_hi, dst_u8, dst_off)
            else:
                dst_u8[dst_off * itemsize : (dst_off + (sl_hi - sl_lo)) * itemsize] = src_u8[
                    sl_lo * itemsize : sl_hi * itemsize
                ]
    finally:
        if fh is not None:
            fh.close()


def _read_cooler_group_cis(
    h5_group, distance_in_bp, chr1, cooler_balance, filepath=None, n_workers=1
):
    """Single-pass direct HDF5 CSR reader for symmetric-upper cis cooler contacts."""
    storage_mode = h5_group.attrs.get("storage-mode", "symmetric-upper")
    if isinstance(storage_mode, bytes):
        storage_mode = storage_mode.decode("utf-8", errors="ignore")
    if storage_mode != "symmetric-upper":
        return None

    bins_grp = h5_group["bins"]
    weight_col = cooler_balance if isinstance(cooler_balance, str) and cooler_balance else "weight"
    if weight_col not in bins_grp:
        return None

    chrom_names_raw = h5_group["chroms/name"][:]
    chrom_names = [
        c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c)
        for c in chrom_names_raw
    ]
    if chr1 not in chrom_names:
        raise NameError("wrong chromosome name!")
    chrom_idx = chrom_names.index(chr1)

    res = int(h5_group.attrs.get("bin-size", 0))
    if res <= 0:
        return None

    chrom_offset = h5_group["indexes/chrom_offset"][:]
    lo_bin = int(chrom_offset[chrom_idx])
    hi_bin = int(chrom_offset[chrom_idx + 1])
    n_bins = hi_bin - lo_bin
    if n_bins <= 0:
        return [], [], [], res

    bin1_offset = np.asarray(h5_group["indexes/bin1_offset"][lo_bin : hi_bin + 1], dtype=np.int64)
    p_start = int(bin1_offset[0])
    p_end = int(bin1_offset[-1])
    if p_end <= p_start:
        return [], [], [], res

    w_ds = bins_grp[weight_col]
    weights = np.asarray(w_ds[lo_bin:hi_bin], dtype=np.float64)
    # Cooler.matrix(balance=...) infers the convention from the column name.
    if weight_col in {"KR", "VC", "VC_SQRT"}:
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = 1.0 / weights

    max_dist = int(math.floor(distance_in_bp / res))
    if max_dist < 0:
        return [], [], [], res

    b2_ds = h5_group["pixels/bin2_id"]
    cnt_ds = h5_group["pixels/count"]

    use_numba = (
        not _native_disabled()
        and _NUMBA_FILTER_CHUNK is not None
        and b2_ds.dtype in (np.int64, np.int32)
        and cnt_ds.dtype in (np.int32, np.int64, np.float64, np.float32)
    )

    n_thr = max(1, int(n_workers))
    par_gzip = None
    if (
        use_numba
        and n_thr > 1
        and (p_end - p_start) >= 200_000
        and _NUMBA_UNSHUFFLE_8 is not None
        and _NUMBA_UNSHUFFLE_4 is not None
        and filepath is not None
        and os.path.isfile(filepath)
    ):
        b2_info = _collect_hdf5_gzip_chunks(b2_ds, p_start, p_end)
        cnt_info = _collect_hdf5_gzip_chunks(cnt_ds, p_start, p_end) if b2_info is not None else None
        if b2_info is not None and cnt_info is not None:
            par_gzip = (b2_info, cnt_info)

    chunk_pix = 12_000_000 if par_gzip is not None else 4_000_000
    xs = []
    ys = []
    vs = []

    if use_numba and par_gzip is not None:
        (b2_chunks, b2_csize, b2_c_lo, b2_shuf, b2_item), (
            cnt_chunks,
            cnt_csize,
            cnt_c_lo,
            cnt_shuf,
            cnt_item,
        ) = par_gzip
        b2_meta = (b2_csize, b2_shuf, b2_item)
        cnt_meta = (cnt_csize, cnt_shuf, cnt_item)
        alloc_n = min(chunk_pix, p_end - p_start)
        buf_x = np.empty(alloc_n, dtype=np.int32)
        buf_y = np.empty(alloc_n, dtype=np.int32)
        buf_v = np.empty(alloc_n, dtype=np.float64)
        buf_b2 = np.empty(alloc_n, dtype=b2_ds.dtype)
        buf_cnt = np.empty(alloc_n, dtype=cnt_ds.dtype)

        fd = os.open(filepath, os.O_RDONLY) if hasattr(os, "pread") else -1
        try:
            with ThreadPoolExecutor(max_workers=n_thr) as pool:
                r_cur = 0
                while r_cur < n_bins:
                    p0 = int(bin1_offset[r_cur])
                    if p0 >= p_end:
                        break
                    target_p = min(p0 + chunk_pix, p_end)
                    r_next = int(np.searchsorted(bin1_offset, target_p, side="right")) - 1
                    if r_next <= r_cur:
                        r_next = r_cur + 1
                    p1 = int(bin1_offset[r_next])
                    n_read = p1 - p0
                    if n_read <= 0:
                        r_cur = r_next
                        continue
                    if n_read > buf_b2.shape[0]:
                        buf_b2 = np.empty(n_read, dtype=b2_ds.dtype)
                        buf_cnt = np.empty(n_read, dtype=cnt_ds.dtype)
                        buf_x = np.empty(n_read, dtype=np.int32)
                        buf_y = np.empty(n_read, dtype=np.int32)
                        buf_v = np.empty(n_read, dtype=np.float64)

                    b2_view = buf_b2[:n_read]
                    cnt_view = buf_cnt[:n_read]
                    b2_u8 = b2_view.view(np.uint8)
                    cnt_u8 = cnt_view.view(np.uint8)

                    i0_b2 = (p0 - b2_c_lo) // b2_csize
                    i1_b2 = (p1 - 1 - b2_c_lo) // b2_csize + 1
                    i0_cnt = (p0 - cnt_c_lo) // cnt_csize
                    i1_cnt = (p1 - 1 - cnt_c_lo) // cnt_csize + 1

                    tasks = [(True, c[0], c[1], c[2]) for c in b2_chunks[i0_b2:i1_b2]]
                    tasks.extend((False, c[0], c[1], c[2]) for c in cnt_chunks[i0_cnt:i1_cnt])
                    tasks.sort(key=lambda item: item[2])
                    n_tasks = len(tasks)
                    n_batches = min(n_thr, n_tasks)
                    futs_io = [
                        pool.submit(
                            _decompress_chunk_batch,
                            fd,
                            filepath,
                            tasks[(n_tasks * t) // n_batches : (n_tasks * (t + 1)) // n_batches],
                            p0,
                            p1,
                            b2_u8,
                            cnt_u8,
                            b2_meta,
                            cnt_meta,
                        )
                        for t in range(n_batches)
                    ]
                    for fut in futs_io:
                        fut.result()

                    # Partition rows [r_cur, r_next) into pixel-balanced bands for parallel CSR filter
                    r_cuts = [r_cur]
                    for t in range(1, n_thr):
                        tp = p0 + (n_read * t) // n_thr
                        rc = int(np.searchsorted(bin1_offset, tp, side="left"))
                        if rc > r_cuts[-1] and rc < r_next:
                            r_cuts.append(rc)
                    r_cuts.append(r_next)

                    futs_flt = []
                    spans = []
                    for idx_b in range(len(r_cuts) - 1):
                        rb0 = r_cuts[idx_b]
                        rb1 = r_cuts[idx_b + 1]
                        off0 = int(bin1_offset[rb0]) - p0
                        off1 = int(bin1_offset[rb1]) - p0
                        if off1 <= off0:
                            continue
                        spans.append((off0, off1))
                        futs_flt.append(
                            pool.submit(
                                _NUMBA_FILTER_CHUNK,
                                bin1_offset,
                                p0,
                                rb0,
                                rb1,
                                b2_view,
                                cnt_view,
                                weights,
                                lo_bin,
                                hi_bin,
                                max_dist,
                                buf_x[off0:off1],
                                buf_y[off0:off1],
                                buf_v[off0:off1],
                            )
                        )
                    for (off0, _), fut in zip(spans, futs_flt):
                        k = int(fut.result())
                        if k > 0:
                            xs.append(buf_x[off0 : off0 + k].copy())
                            ys.append(buf_y[off0 : off0 + k].copy())
                            vs.append(buf_v[off0 : off0 + k].copy())
                    r_cur = r_next
        finally:
            if fd >= 0:
                os.close(fd)
    elif use_numba:
        buf_x = np.empty(chunk_pix, dtype=np.int32)
        buf_y = np.empty(chunk_pix, dtype=np.int32)
        buf_v = np.empty(chunk_pix, dtype=np.float64)
        buf_b2 = np.empty(chunk_pix, dtype=b2_ds.dtype)
        buf_cnt = np.empty(chunk_pix, dtype=cnt_ds.dtype)

        r_cur = 0
        while r_cur < n_bins:
            p0 = int(bin1_offset[r_cur])
            if p0 >= p_end:
                break
            target_p = min(p0 + chunk_pix, p_end)
            r_next = int(np.searchsorted(bin1_offset, target_p, side="right")) - 1
            if r_next <= r_cur:
                r_next = r_cur + 1
            p1 = int(bin1_offset[r_next])
            n_read = p1 - p0
            if n_read <= 0:
                r_cur = r_next
                continue
            if n_read > buf_b2.shape[0]:
                buf_b2 = np.empty(n_read, dtype=b2_ds.dtype)
                buf_cnt = np.empty(n_read, dtype=cnt_ds.dtype)
                buf_x = np.empty(n_read, dtype=np.int32)
                buf_y = np.empty(n_read, dtype=np.int32)
                buf_v = np.empty(n_read, dtype=np.float64)

            b2_view = buf_b2[:n_read]
            cnt_view = buf_cnt[:n_read]
            b2_ds.read_direct(b2_view, np.s_[p0:p1], np.s_[0:n_read])
            cnt_ds.read_direct(cnt_view, np.s_[p0:p1], np.s_[0:n_read])

            k = _NUMBA_FILTER_CHUNK(
                bin1_offset,
                p0,
                r_cur,
                r_next,
                b2_view,
                cnt_view,
                weights,
                lo_bin,
                hi_bin,
                max_dist,
                buf_x,
                buf_y,
                buf_v,
            )
            if k > 0:
                xs.append(buf_x[:k].copy())
                ys.append(buf_y[:k].copy())
                vs.append(buf_v[:k].copy())
            r_cur = r_next
    else:
        r_cur = 0
        while r_cur < n_bins:
            p0 = int(bin1_offset[r_cur])
            if p0 >= p_end:
                break
            target_p = min(p0 + chunk_pix, p_end)
            r_next = int(np.searchsorted(bin1_offset, target_p, side="right")) - 1
            if r_next <= r_cur:
                r_next = r_cur + 1
            p1 = int(bin1_offset[r_next])
            n_read = p1 - p0
            if n_read <= 0:
                r_cur = r_next
                continue
            b2_arr = np.asarray(b2_ds[p0:p1], dtype=np.int64)
            cnt_arr = np.asarray(cnt_ds[p0:p1], dtype=np.float64)
            counts_per_row = np.diff(bin1_offset[r_cur : r_next + 1])
            r_arr = np.repeat(np.arange(r_cur, r_next, dtype=np.int64), counts_per_row)
            c_arr = b2_arr - lo_bin
            mask = (c_arr >= r_arr) & (c_arr < n_bins) & ((c_arr - r_arr) <= max_dist)
            if np.any(mask):
                r_sel = r_arr[mask]
                c_sel = c_arr[mask]
                val = (weights[r_sel] * weights[c_sel]) * cnt_arr[mask]
                keep = (val > 0.0) & np.isfinite(val)
                if np.any(keep):
                    xs.append(r_sel[keep].astype(np.int32, copy=False))
                    ys.append(c_sel[keep].astype(np.int32, copy=False))
                    vs.append(val[keep])
            r_cur = r_next

    if not vs:
        print(f"There is no contact in chrmosome {chr1} to work on.")
        return [], [], [], res

    if len(vs) == 1:
        x_out = xs[0].astype(np.int64, copy=False)
        y_out = ys[0].astype(np.int64, copy=False)
        v_out = vs[0]
    else:
        x_out = np.concatenate(xs).astype(np.int64, copy=False)
        y_out = np.concatenate(ys).astype(np.int64, copy=False)
        v_out = np.concatenate(vs)
    return x_out, y_out, v_out, res


def _read_mcooler_impl(f, distance_in_bp, chr1, chr2, res, cooler_balance, n_workers=1):
    if chr1 != chr2:
        return _ORIG_READ_MCOOLER(f, distance_in_bp, chr1, chr2, res, cooler_balance)
    t0 = time.perf_counter() if _subprof_enabled() else 0.0
    try:
        filepath = os.fspath(f)
        with h5py.File(filepath, "r") as h5:
            grp_key = f"resolutions/{res}"
            if grp_key not in h5:
                return _ORIG_READ_MCOOLER(f, distance_in_bp, chr1, chr2, res, cooler_balance)
            out = _read_cooler_group_cis(
                h5[grp_key],
                distance_in_bp,
                chr1,
                cooler_balance,
                filepath=filepath,
                n_workers=n_workers,
            )
    except NameError:
        raise
    except Exception:
        return _ORIG_READ_MCOOLER(f, distance_in_bp, chr1, chr2, res, cooler_balance)
    if out is None:
        return _ORIG_READ_MCOOLER(f, distance_in_bp, chr1, chr2, res, cooler_balance)
    if _subprof_enabled():
        _emit_subprof("read_mcooler_fast", time.perf_counter() - t0)
    return out[0], out[1], out[2]


def _fast_read_mcooler(f, distance_in_bp, chr1, chr2, res, cooler_balance):
    return _read_mcooler_impl(f, distance_in_bp, chr1, chr2, res, cooler_balance, n_workers=1)


def _read_cooler_impl(f, distance_in_bp, chr1, chr2, cooler_balance, n_workers=1):
    if chr1 != chr2:
        return _ORIG_READ_COOLER(f, distance_in_bp, chr1, chr2, cooler_balance)
    t0 = time.perf_counter() if _subprof_enabled() else 0.0
    try:
        path = f
        grp_path = ""
        if "::" in str(f):
            path, grp_path = str(f).split("::", 1)
            grp_path = grp_path.lstrip("/")
        filepath = os.fspath(path)
        with h5py.File(filepath, "r") as h5:
            grp = h5[grp_path] if grp_path else h5
            out = _read_cooler_group_cis(
                grp,
                distance_in_bp,
                chr1,
                cooler_balance,
                filepath=filepath,
                n_workers=n_workers,
            )
    except NameError:
        raise
    except Exception:
        return _ORIG_READ_COOLER(f, distance_in_bp, chr1, chr2, cooler_balance)
    if out is None:
        return _ORIG_READ_COOLER(f, distance_in_bp, chr1, chr2, cooler_balance)
    if _subprof_enabled():
        _emit_subprof("read_cooler_fast", time.perf_counter() - t0)
    return out[0], out[1], out[2], out[3]


def _fast_read_cooler(f, distance_in_bp, chr1, chr2, cooler_balance):
    return _read_cooler_impl(f, distance_in_bp, chr1, chr2, cooler_balance, n_workers=1)


def _normalize_sparse_impl(x, y, v, resolution, distance_in_px, n_workers=1):
    t0 = time.perf_counter() if _subprof_enabled() else 0.0
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    if x_arr.size == 0 or y_arr.size == 0 or not isinstance(v, np.ndarray) or v.dtype.kind != "f":
        return _ORIG_NORMALIZE_SPARSE(x, y, v, resolution, distance_in_px)
    v_work = v if v.dtype == np.dtype(np.float64) else np.asarray(v, dtype=np.float64)
    v_writeback = v_work is not v
    if x_arr.dtype not in (np.int64, np.int32) or y_arr.dtype != x_arr.dtype:
        x_arr = np.asarray(x_arr, dtype=np.int64)
        y_arr = np.asarray(y_arr, dtype=np.int64)

    n = int(max(int(x_arr.max()), int(y_arr.max()))) + 1
    if (n - distance_in_px) * resolution <= 2000000:
        return _ORIG_NORMALIZE_SPARSE(x, y, v, resolution, distance_in_px)

    filter_size = int(2000000 / resolution)
    n_diags = 2 + int(distance_in_px)
    if filter_size <= 0 or n - (n_diags - 1) < filter_size:
        return _ORIG_NORMALIZE_SPARSE(x, y, v, resolution, distance_in_px)

    use_numba = (
        not _native_disabled()
        and _NUMBA_GROUP_DIAGS is not None
        and _NUMBA_NORM_DIAGS is not None
        and x_arr.size <= 2_147_483_647
    )

    if use_numba:
        offsets = np.empty(n_diags + 1, dtype=np.int64)
        order = np.empty(x_arr.size, dtype=np.int32)
        pw_arr = np.empty(n_diags, dtype=np.float64)
        n_thr = min(max(1, int(n_workers)), n_diags)
        use_parallel = (
            n_thr > 1
            and x_arr.size >= 200_000
            and _NUMBA_COUNT_DIAGS_RANGE is not None
            and _NUMBA_SCATTER_DIAGS_RANGE is not None
        )
        if use_parallel:
            nnz = x_arr.size
            chunk_bounds = [(nnz * t) // n_thr for t in range(n_thr + 1)]
            local_counts = np.empty((n_thr, n_diags), dtype=np.int64)
            with ThreadPoolExecutor(max_workers=n_thr) as pool:
                futs_cnt = [
                    pool.submit(
                        _NUMBA_COUNT_DIAGS_RANGE,
                        x_arr,
                        y_arr,
                        chunk_bounds[t],
                        chunk_bounds[t + 1],
                        n_diags,
                        local_counts[t],
                    )
                    for t in range(n_thr)
                ]
                for fut in futs_cnt:
                    fut.result()

                diag_totals = local_counts.sum(axis=0)
                offsets[0] = 0
                np.cumsum(diag_totals, out=offsets[1:])
                cursors = np.empty((n_thr, n_diags), dtype=np.int64)
                cursors[0] = offsets[:-1]
                for t in range(1, n_thr):
                    cursors[t] = cursors[t - 1] + local_counts[t - 1]

                futs_scat = [
                    pool.submit(
                        _NUMBA_SCATTER_DIAGS_RANGE,
                        x_arr,
                        y_arr,
                        chunk_bounds[t],
                        chunk_bounds[t + 1],
                        n_diags,
                        cursors[t],
                        order,
                    )
                    for t in range(n_thr)
                ]
                for fut in futs_scat:
                    fut.result()

                total_pix = int(offsets[n_diags])
                cuts = [0]
                for t in range(1, n_thr):
                    target = (total_pix * t) // n_thr
                    d_cut = int(np.searchsorted(offsets, target, side="left"))
                    if d_cut > cuts[-1] and d_cut < n_diags:
                        cuts.append(d_cut)
                cuts.append(n_diags)

                futs_norm = [
                    pool.submit(
                        _NUMBA_NORM_DIAGS,
                        x_arr,
                        v_work,
                        offsets,
                        order,
                        n,
                        cuts[i],
                        cuts[i + 1],
                        filter_size,
                        pw_arr,
                    )
                    for i in range(len(cuts) - 1)
                ]
                for fut in futs_norm:
                    fut.result()
        else:
            _NUMBA_GROUP_DIAGS(x_arr, y_arr, n_diags, offsets, order)
            _NUMBA_NORM_DIAGS(x_arr, v_work, offsets, order, n, 0, n_diags, filter_size, pw_arr)
        pval_weights = [float(w) for w in pw_arr if not math.isnan(w)]
    else:
        distances = np.abs(y_arr - x_arr)
        in_range = distances < n_diags
        idx_valid = np.flatnonzero(in_range)
        d_valid = distances[idx_valid]
        counts_d = np.bincount(d_valid, minlength=n_diags)
        perm = np.argsort(d_valid, kind="mergesort")
        idx_sorted = idx_valid[perm]
        offsets = np.empty(n_diags + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts_d, out=offsets[1:])
        half_left = filter_size // 2
        half_right = (filter_size - 1) // 2
        pval_weights = []
        for d in range(n_diags):
            m_len = n - d
            if m_len <= 0:
                continue
            s_off = int(offsets[d])
            e_off = int(offsets[d + 1])
            if s_off == e_off:
                pval_weights.append(1.0)
                continue
            orig_idx = idx_sorted[s_off:e_off]
            xd = x_arr[orig_idx]
            vd = v_work[orig_idx]
            mean = float(np.mean(vd))
            std = float(np.std(vd))
            if math.isnan(mean):
                mean = 0.0
            if math.isnan(std):
                std = 1.0
            std2 = std * std

            vals = np.zeros(m_len, dtype=np.float64)
            vals[xd] = vd + 0.001
            nz_f = (vals != 0.0).astype(np.int64)

            c_ps = np.empty(m_len + 1, dtype=np.int64)
            c_ps[0] = 0
            np.cumsum(nz_f, out=c_ps[1:])
            s_ps = np.empty(m_len + 1, dtype=np.float64)
            s_ps[0] = 0.0
            np.cumsum(vals, out=s_ps[1:])
            s2_ps = np.empty(m_len + 1, dtype=np.float64)
            s2_ps[0] = 0.0
            np.cumsum(vals * vals, out=s2_ps[1:])

            lo = np.maximum(0, xd - half_left)
            hi = np.minimum(m_len, xd + half_right + 1)
            cnt = (c_ps[hi] - c_ps[lo]).astype(np.float64)
            s_w = s_ps[hi] - s_ps[lo]
            s2_w = s2_ps[hi] - s2_ps[lo]

            with np.errstate(divide="ignore", invalid="ignore"):
                local_var = (s2_w - (s_w * s_w) / cnt) / (cnt - 1.0)
                local_mean = s_w / cnt
            np.nan_to_num(local_var, copy=False, neginf=std2, posinf=std2, nan=std2)
            low_cnt = cnt < 30
            local_mean[low_cnt] = mean
            local_var[low_cnt] = std2
            np.nan_to_num(local_mean, copy=False, neginf=mean, posinf=mean, nan=mean)

            with np.errstate(divide="ignore", invalid="ignore"):
                local_std = np.sqrt(local_var)
                out_v = ((vd + 0.001) - local_mean) / local_std
            np.nan_to_num(out_v, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            w_d = 1.0 + math.log(1.0 + mean, 30)
            out_v *= w_d
            pval_weights.append(w_d)
            v_work[orig_idx] = out_v

    if v_writeback:
        v[...] = v_work
    if _subprof_enabled():
        _emit_subprof("normalize_sparse_fast", time.perf_counter() - t0)
    return pval_weights


def _fast_normalize_sparse(x, y, v, resolution, distance_in_px):
    return _normalize_sparse_impl(x, y, v, resolution, distance_in_px, n_workers=1)


def _cluster_significant_pixels(x_sig, y_sig, nz_flat, pAll, Scales, n_cols, start):
    """Exact sparse 3x3-dilated 8-connected component clustering (matches scipy label + argwhere)."""
    if len(x_sig) == 0:
        return []

    # Build the exact union of 3x3 dilations around every surviving pixel
    pt_to_id = {}
    pts = []
    for xi, yi in zip(x_sig.tolist(), y_sig.tolist()):
        for dx in (-1, 0, 1):
            px = xi + dx
            for dy in (-1, 0, 1):
                py = yi + dy
                key = (px, py)
                if key not in pt_to_id:
                    pt_to_id[key] = len(pts)
                    pts.append(key)

    n_pts = len(pts)
    parent = list(range(n_pts))

    def _find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for u, (px, py) in enumerate(pts):
        ru = _find(u)
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            v_id = pt_to_id.get((px + dx, py + dy))
            if v_id is not None:
                rv = _find(v_id)
                if ru != rv:
                    if ru < rv:
                        parent[rv] = ru
                    else:
                        parent[ru] = rv
                        ru = rv

    # Batch-lookup o[px, py] and so[px, py] for all dilated pixels via sorted nz_flat
    px_arr = np.fromiter((p[0] for p in pts), dtype=np.int64, count=n_pts)
    py_arr = np.fromiter((p[1] for p in pts), dtype=np.int64, count=n_pts)
    flat_q = px_arr * n_cols + py_arr
    pos = np.searchsorted(nz_flat, flat_q)
    in_nz = (pos < nz_flat.size) & (nz_flat[np.minimum(pos, nz_flat.size - 1)] == flat_q)
    o_vals = np.ones(n_pts, dtype=np.float64)
    so_vals = np.ones(n_pts, dtype=np.float64)
    if np.any(in_nz):
        idx_nz = pos[in_nz]
        o_vals[in_nz] = pAll[idx_nz]
        so_vals[in_nz] = Scales[idx_nz]

    # Pick minimum o[px, py] per component with exact row-major (px, py) tie-breaking
    best_per_comp = {}
    for u in range(n_pts):
        root = _find(u)
        ov = float(o_vals[u])
        px, py = pts[u]
        cand = (ov, px, py, u)
        prev = best_per_comp.get(root)
        if prev is None or cand < prev:
            best_per_comp[root] = cand

    out = []
    for ov, px, py, u in best_per_comp.values():
        out.append([px + start, py + start, ov, float(so_vals[u])])
    return out


def _fast_mustache(
    c,
    chromosome,
    chromosome2,
    res,
    pval_weights,
    start,
    end,
    mask_size,
    distance_in_px,
    octave_values,
    st,
    pt,
):
    n_rows, n_cols = c.shape
    if pt >= 1.0 or n_rows != n_cols or c.dtype != np.float64:
        return _ORIG_MUSTACHE(
            c, chromosome, chromosome2, res, pval_weights,
            start, end, mask_size, distance_in_px, octave_values, st, pt,
        )
    nz = np.logical_and(c != 0, np.triu(c, 4))
    nz_r, nz_c = np.nonzero(nz)
    nz_r = np.ascontiguousarray(nz_r, dtype=np.int64)
    nz_c = np.ascontiguousarray(nz_c, dtype=np.int64)
    n_nz = nz_r.size
    if n_nz < 50:
        return []

    c[np.tril_indices_from(c, 4)] = 2
    if chromosome == chromosome2:
        c[np.triu_indices_from(c, k=(distance_in_px + 1))] = 2

    pAll = np.full(n_nz, 2.0, dtype=np.float64)
    Scales = np.ones(n_nz, dtype=np.float64)
    vAll = np.zeros(n_nz, dtype=np.float64)
    s = 10

    use_numba_ext = not _native_disabled() and _NUMBA_EXTREMA_DENSE is not None
    if use_numba_ext:
        upd_buf = np.empty(n_nz, dtype=np.int32)
        prev_oct_Gn = None
        prev_oct_Ln = None
        prev_o = None

        for o in octave_values:
            scales_o = {}
            can_reuse = prev_o is not None and math.isclose(
                o, prev_o * 2.0, rel_tol=1e-12, abs_tol=0.0
            )
            if can_reuse and prev_oct_Ln is not None:
                scales_o[1] = o
                scales_o[2] = o * 2 ** (1 / s)
                Gc = prev_oct_Gn
                Lp = prev_oct_Ln
            else:
                sigma = o
                w = 2 * math.ceil(2 * sigma) + 1
                t = (((w - 1) / 2) - 0.5) / sigma
                Gp = gaussian_filter(c, o, truncate=t, order=0)
                scales_o[1] = sigma

                sigma = o * 2 ** (1 / s)
                w = 2 * math.ceil(2 * sigma) + 1
                t = (((w - 1) / 2) - 0.5) / sigma
                Gc = gaussian_filter(c, sigma, truncate=t, order=0)
                scales_o[2] = sigma

                Lp = Gp - Gc
                del Gp

            sigma = o * 2 ** (2 / s)
            w = 2 * math.ceil(2 * sigma) + 1
            t = (((w - 1) / 2) - 0.5) / sigma
            Gn = gaussian_filter(c, sigma, truncate=t, order=0)
            scales_o[3] = sigma

            Lc = Gc - Gn

            for i in range(3, s + 2):
                Gc = Gn
                sigma = o * 2 ** (i / s)
                w = 2 * math.ceil(2 * sigma) + 1
                t = ((w - 1) / 2 - 0.5) / sigma
                Gn = gaussian_filter(c, sigma, truncate=t, order=0)
                scales_o[i + 1] = sigma

                Ln = Gc - Gn
                _NUMBA_EXTREMA_DENSE(
                    Lp, Lc, Ln, nz_r, nz_c, vAll, Scales, pAll, upd_buf, float(scales_o[i])
                )
                Lp = Lc
                Lc = Ln

            prev_oct_Gn = Gn
            prev_oct_Ln = Lc
            prev_o = o
    else:
        footprint = np.ones((3, 3))
        prev_oct_Gn = None
        prev_oct_Ln = None
        prev_oct_locMaxN = None
        prev_o = None

        for o in octave_values:
            scales_o = {}
            can_reuse = prev_o is not None and math.isclose(
                o, prev_o * 2.0, rel_tol=1e-12, abs_tol=0.0
            )
            if can_reuse and prev_oct_Ln is not None:
                scales_o[1] = o
                scales_o[2] = o * 2 ** (1 / s)
                Gc = prev_oct_Gn
                Lp = prev_oct_Ln
                locMaxP = prev_oct_locMaxN
            else:
                sigma = o
                w = 2 * math.ceil(2 * sigma) + 1
                t = (((w - 1) / 2) - 0.5) / sigma
                Gp = gaussian_filter(c, o, truncate=t, order=0)
                scales_o[1] = sigma

                sigma = o * 2 ** (1 / s)
                w = 2 * math.ceil(2 * sigma) + 1
                t = (((w - 1) / 2) - 0.5) / sigma
                Gc = gaussian_filter(c, sigma, truncate=t, order=0)
                scales_o[2] = sigma

                Lp = Gp - Gc
                del Gp
                locMaxP = maximum_filter(Lp, footprint=footprint, mode="constant")

            sigma = o * 2 ** (2 / s)
            w = 2 * math.ceil(2 * sigma) + 1
            t = (((w - 1) / 2) - 0.5) / sigma
            Gn = gaussian_filter(c, sigma, truncate=t, order=0)
            scales_o[3] = sigma

            Lc = Gc - Gn
            locMaxC = maximum_filter(Lc, footprint=footprint, mode="constant")

            lp_nz = Lp[nz_r, nz_c]
            lc_nz = Lc[nz_r, nz_c]
            lmp_nz = locMaxP[nz_r, nz_c]
            lmc_nz = locMaxC[nz_r, nz_c]

            for i in range(3, s + 2):
                Gc = Gn
                sigma = o * 2 ** (i / s)
                w = 2 * math.ceil(2 * sigma) + 1
                t = ((w - 1) / 2 - 0.5) / sigma
                Gn = gaussian_filter(c, sigma, truncate=t, order=0)
                scales_o[i + 1] = sigma

                Ln = Gc - Gn
                locMaxN = maximum_filter(Ln, footprint=footprint, mode="constant")

                ln_nz = Ln[nz_r, nz_c]
                lmn_nz = locMaxN[nz_r, nz_c]

                willUpdate = (
                    (lc_nz > vAll)
                    & (lc_nz == lmc_nz)
                    & ((lp_nz == lmp_nz) | (ln_nz == lmn_nz))
                    & (lc_nz > lmp_nz)
                    & (lc_nz > lmn_nz)
                )
                if np.any(willUpdate):
                    abs_lc = np.abs(lc_nz)
                    loc = float(abs_lc.min())
                    scale = float(abs_lc.mean() - loc)
                    upd_lc = lc_nz[willUpdate]
                    vAll[willUpdate] = upd_lc
                    Scales[willUpdate] = scales_o[i]
                    if scale > 0.0:
                        pAll[willUpdate] = np.exp(-(np.abs(upd_lc) - loc) / scale)
                    else:
                        pAll[willUpdate] = 0.0

                Lp = Lc
                Lc = Ln
                locMaxP = locMaxC
                locMaxC = locMaxN
                lp_nz = lc_nz
                lc_nz = ln_nz
                lmp_nz = lmc_nz
                lmc_nz = lmn_nz

            prev_oct_Gn = Gn
            prev_oct_Ln = Lc
            prev_oct_locMaxN = locMaxC
            prev_o = o

    pFound = pAll != 2
    if n_nz < 10000:
        return []

    if np.any(pFound):
        _, pCorrect, _, _ = multipletests(pAll[pFound], method="fdr_bh")
        pAll[pFound] = pCorrect

    sig_idx = np.flatnonzero(pAll < pt)
    if sig_idx.size == 0:
        return []
    # Sort only significant hits (typically tens to hundreds) instead of all N*N pixels
    sig_order = np.argsort(pAll[sig_idx], kind="mergesort")
    sig_idx = sig_idx[sig_order]
    x_sig = nz_r[sig_idx]
    y_sig = nz_c[sig_idx]
    xyScales = Scales[sig_idx]

    nonsparse = x_sig != 0
    for idx_i in range(xyScales.size):
        if not nonsparse[idx_i]:
            continue
        xi = int(x_sig[idx_i])
        yi = int(y_sig[idx_i])
        rad = math.ceil(float(xyScales[idx_i]))
        if xi < rad or yi < rad:
            nonsparse[idx_i] = False
            continue
        c1 = int(np.sum(nz[xi - rad : xi + rad + 1, yi - rad : yi + rad + 1])) / ((2 * rad + 1) ** 2)
        if c1 < st:
            nonsparse[idx_i] = False
            continue
        rad2 = 2 * rad
        if xi < rad2 or yi < rad2:
            nonsparse[idx_i] = False
            continue
        c2 = int(np.sum(nz[xi - rad2 : xi + rad2 + 1, yi - rad2 : yi + rad2 + 1])) / ((2 * rad2 + 1) ** 2)
        if c2 < 0.6:
            nonsparse[idx_i] = False

    x_sig = x_sig[nonsparse]
    y_sig = y_sig[nonsparse]
    if x_sig.size == 0:
        return []

    if chromosome == chromosome2:
        diag_cache = {}
        means = np.empty(x_sig.size, dtype=np.float64)
        ks = (y_sig - x_sig).tolist()
        for idx_i, k in enumerate(ks):
            mk = diag_cache.get(k)
            if mk is None:
                diag_vals = c.diagonal(k)
                nz_diag = diag_vals[diag_vals != 0]
                mk = float(np.mean(nz_diag)) if nz_diag.size > 0 else float("nan")
                diag_cache[k] = mk
            means[idx_i] = mk
        passing = c[x_sig, y_sig] > 2.0 * means
        if not np.any(passing):
            return []
        x_sig = x_sig[passing]
        y_sig = y_sig[passing]

    nz_flat = nz_r.astype(np.int64) * n_cols + nz_c.astype(np.int64)
    return _cluster_significant_pixels(x_sig, y_sig, nz_flat, pAll, Scales, n_cols, start)


def _gauss_half_weights(sigma: float):
    w_len = 2 * math.ceil(2 * sigma) + 1
    t = (((w_len - 1) / 2) - 0.5) / sigma
    rad = int(t * float(sigma) + 0.5)
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    kw = np.exp(-0.5 / (sigma * sigma) * kx * kx)
    kw /= kw.sum()
    return kw[rad:].copy(), rad


def _build_scale_schedule(octave_values, s=10):
    """Precompute unique (w_half, rad) weights and per-octave step schedule."""
    schedule = []
    prev_o = None
    r_max = 0
    for o in octave_values:
        can_reuse = prev_o is not None and math.isclose(
            o, prev_o * 2.0, rel_tol=1e-12, abs_tol=0.0
        )
        oct_entry = {"o": o, "reuse": can_reuse, "init": [], "steps": []}
        if not can_reuse:
            for k in (0, 1):
                sg = o * (2.0 ** (k / s))
                wh, rad = _gauss_half_weights(sg)
                if rad > r_max:
                    r_max = rad
                oct_entry["init"].append((sg, wh, rad))
        sg2 = o * (2.0 ** (2 / s))
        wh2, rad2 = _gauss_half_weights(sg2)
        if rad2 > r_max:
            r_max = rad2
        oct_entry["sg2"] = (sg2, wh2, rad2)
        for i in range(3, s + 2):
            sg_next = o * (2.0 ** (i / s))
            wh_next, rad_next = _gauss_half_weights(sg_next)
            if rad_next > r_max:
                r_max = rad_next
            cur_scale = o * (2.0 ** ((i - 1) / s))
            oct_entry["steps"].append((cur_scale, wh_next, rad_next))
        schedule.append(oct_entry)
        prev_o = o
    return schedule, r_max


def _alloc_band_scratch(chunk_size, distance_in_px, r_max):
    pad = r_max + 4
    ring_len = 1
    while ring_len < 2 * r_max + 1:
        ring_len <<= 1
    w_band = distance_in_px + 1 + 2 * pad
    return {
        "pad": pad,
        "c_band": np.empty((chunk_size, w_band), dtype=np.float64),
        "h_ring": np.empty((ring_len, w_band), dtype=np.float64),
        "g_prev": np.empty((chunk_size, distance_in_px + 3), dtype=np.float64),
        "Lp": np.empty((chunk_size, distance_in_px + 3), dtype=np.float64),
        "Lc": np.empty((chunk_size, distance_in_px + 3), dtype=np.float64),
        "Ln": np.empty((chunk_size, distance_in_px + 3), dtype=np.float64),
        "nz_mask": np.empty((chunk_size, distance_in_px + 1), dtype=np.uint8),
    }


def _count_nz_window_band(nz_mask, xi, yi, rad, n_size, d_max):
    if xi < rad or yi < rad:
        return 0
    r_end = xi + rad + 1
    if r_end > n_size:
        r_end = n_size
    c_end = yi + rad + 1
    if c_end > n_size:
        c_end = n_size
    c_lo = yi - rad
    total = 0
    for rr in range(xi - rad, r_end):
        d_lo = c_lo - rr
        if d_lo < 4:
            d_lo = 4
        d_hi = (c_end - 1) - rr
        if d_hi > d_max:
            d_hi = d_max
        if d_lo <= d_hi:
            total += int(nz_mask[rr, d_lo : d_hi + 1].sum())
    return total


def _run_cis_block_banded(
    block_i,
    starts,
    ends,
    overlap_size,
    chunk_size,
    x,
    y,
    v,
    x_is_sorted,
    distance_in_px,
    schedule,
    st,
    pt,
    scratch,
):
    s_i = starts[block_i]
    e_i = ends[block_i]
    if x_is_sorted:
        lo = int(np.searchsorted(x, s_i, side="left"))
        hi = int(np.searchsorted(x, e_i, side="left"))
        xs = x[lo:hi]
        ys = y[lo:hi]
        vs = v[lo:hi]
        m = (ys >= s_i) & (ys < e_i)
        xc = np.ascontiguousarray(xs[m] - s_i, dtype=np.int64)
        yc = np.ascontiguousarray(ys[m] - s_i, dtype=np.int64)
        vc = np.ascontiguousarray(vs[m], dtype=np.float64)
    else:
        indx = (x >= s_i) & (x < e_i) & (y >= s_i) & (y < e_i)
        xc = np.ascontiguousarray(x[indx] - s_i, dtype=np.int64)
        yc = np.ascontiguousarray(y[indx] - s_i, dtype=np.int64)
        vc = np.ascontiguousarray(v[indx], dtype=np.float64)

    if xc.size < 50:
        return []

    pad = scratch["pad"]
    c_band = scratch["c_band"]
    h_ring = scratch["h_ring"]
    g_prev = scratch["g_prev"]
    Lp = scratch["Lp"]
    Lc = scratch["Lc"]
    Ln = scratch["Ln"]
    nz_mask = scratch["nz_mask"]

    nz_r_buf = np.empty(xc.size, dtype=np.int64)
    nz_d_buf = np.empty(xc.size, dtype=np.int64)
    n_nz = int(
        _NUMBA_BUILD_BAND(
            xc, yc, vc, chunk_size, distance_in_px, pad, c_band, nz_mask, nz_r_buf, nz_d_buf
        )
    )
    if n_nz < 50:
        return []
    nz_r = nz_r_buf[:n_nz]
    nz_d = nz_d_buf[:n_nz]

    pAll = np.full(n_nz, 2.0, dtype=np.float64)
    Scales = np.ones(n_nz, dtype=np.float64)
    vAll = np.zeros(n_nz, dtype=np.float64)
    upd_buf = np.empty(n_nz, dtype=np.int32)

    for oct_entry in schedule:
        if oct_entry["reuse"]:
            Lp, Lc = Lc, Lp
        else:
            _, wh0, rad0 = oct_entry["init"][0]
            _NUMBA_GAUSS_BAND(
                c_band, h_ring, g_prev, Lp, chunk_size, distance_in_px, pad, wh0, rad0, False
            )
            _, wh1, rad1 = oct_entry["init"][1]
            _NUMBA_GAUSS_BAND(
                c_band, h_ring, g_prev, Lp, chunk_size, distance_in_px, pad, wh1, rad1, True
            )

        _, wh2, rad2 = oct_entry["sg2"]
        _NUMBA_GAUSS_BAND(
            c_band, h_ring, g_prev, Lc, chunk_size, distance_in_px, pad, wh2, rad2, True
        )

        for cur_scale, wh_next, rad_next in oct_entry["steps"]:
            _NUMBA_GAUSS_BAND(
                c_band, h_ring, g_prev, Ln, chunk_size, distance_in_px, pad, wh_next, rad_next, True
            )
            _NUMBA_EXTREMA_BAND(
                Lp, Lc, Ln, nz_r, nz_d, chunk_size, vAll, Scales, pAll, upd_buf, float(cur_scale)
            )
            Lp, Lc, Ln = Lc, Ln, Lp

    # Store potentially rotated buffer references back
    scratch["Lp"] = Lp
    scratch["Lc"] = Lc
    scratch["Ln"] = Ln

    if n_nz < 10000:
        return []

    pFound = pAll != 2.0
    if np.any(pFound):
        _, pCorrect, _, _ = multipletests(pAll[pFound], method="fdr_bh")
        pAll[pFound] = pCorrect

    sig_idx = np.flatnonzero(pAll < pt)
    if sig_idx.size == 0:
        return []
    sig_order = np.argsort(pAll[sig_idx], kind="mergesort")
    sig_idx = sig_idx[sig_order]
    x_sig = nz_r[sig_idx]
    d_sig = nz_d[sig_idx]
    y_sig = x_sig + d_sig
    xyScales = Scales[sig_idx]

    nonsparse = x_sig != 0
    for idx_i in range(xyScales.size):
        if not nonsparse[idx_i]:
            continue
        xi = int(x_sig[idx_i])
        yi = int(y_sig[idx_i])
        rad = math.ceil(float(xyScales[idx_i]))
        c1 = _count_nz_window_band(nz_mask, xi, yi, rad, chunk_size, distance_in_px) / (
            (2 * rad + 1) ** 2
        )
        if c1 < st:
            nonsparse[idx_i] = False
            continue
        rad2 = 2 * rad
        c2 = _count_nz_window_band(nz_mask, xi, yi, rad2, chunk_size, distance_in_px) / (
            (2 * rad2 + 1) ** 2
        )
        if c2 < 0.6:
            nonsparse[idx_i] = False

    x_sig = x_sig[nonsparse]
    y_sig = y_sig[nonsparse]
    d_sig = d_sig[nonsparse]
    if x_sig.size == 0:
        return []

    diag_cache = {}
    passing = np.zeros(x_sig.size, dtype=np.bool_)
    for idx_i in range(x_sig.size):
        k = int(d_sig[idx_i])
        if k <= 4:
            continue
        mk = diag_cache.get(k)
        if mk is None:
            col_vals = c_band[: chunk_size - k, pad + k]
            nz_vals = col_vals[col_vals != -2.0]
            mk = float(np.mean(nz_vals + 2.0)) if nz_vals.size > 0 else float("nan")
            diag_cache[k] = mk
        c_val = float(c_band[int(x_sig[idx_i]), pad + k] + 2.0)
        if c_val > 2.0 * mk:
            passing[idx_i] = True

    if not np.any(passing):
        return []
    x_sig = x_sig[passing]
    y_sig = y_sig[passing]

    nz_flat = nz_r * chunk_size + (nz_r + nz_d)
    loops = _cluster_significant_pixels(x_sig, y_sig, nz_flat, pAll, Scales, chunk_size, s_i)

    if block_i == 0:
        mask_size = -1
    elif block_i == len(starts) - 1:
        mask_size = ends[block_i - 1] - s_i
    else:
        mask_size = overlap_size
    thresh = s_i + mask_size
    return [
        [lp[0], lp[1], lp[2], lp[3]]
        for lp in loops
        if lp[0] >= thresh or lp[1] >= thresh
    ]


def _build_blas3_plan(octave_values, s=10):
    """Precompute unified deduplicated BLAS-3 horizontal W groups and vertical Toeplitz slabs."""
    unique_sigmas = []
    rads = []
    kws = []
    w_groups = []
    s_start_list = []
    oct_scales_list = []
    prev_o = None

    for o in octave_values:
        can_reuse = prev_o is not None and math.isclose(
            o, prev_o * 2.0, rel_tol=1e-12, abs_tol=0.0
        )
        if can_reuse:
            s_start_list.append(len(unique_sigmas) - 2)
            k_start = 2
        else:
            s_start_list.append(len(unique_sigmas))
            k_start = 0

        grp_start = len(unique_sigmas)
        grp_rads = []
        grp_kws = []
        for k in range(k_start, s + 2):
            sg = o * (2.0 ** (k / s))
            w_len = 2 * math.ceil(2 * sg) + 1
            t = (((w_len - 1) / 2) - 0.5) / sg
            rad = int(t * float(sg) + 0.5)
            kx = np.arange(-rad, rad + 1, dtype=np.float64)
            kw = np.exp(-0.5 / (sg * sg) * kx * kx)
            kw /= kw.sum()
            unique_sigmas.append(sg)
            rads.append(rad)
            kws.append(kw)
            grp_rads.append(rad)
            grp_kws.append(kw)

        grp_rm = max(grp_rads)
        W_g = np.zeros((len(grp_rads), grp_rm + 1), dtype=np.float64)
        for idx_g, (rad, kw) in enumerate(zip(grp_rads, grp_kws)):
            W_g[idx_g, : rad + 1] = kw[rad:]
        w_groups.append((grp_start, len(unique_sigmas), grp_rm, W_g))

        for i in range(3, s + 2):
            oct_scales_list.append(o * (2.0 ** ((i - 1) / s)))
        prev_o = o

    r_max = max(rads)
    n_sig = len(unique_sigmas)
    b_sub = 16
    s_blk = 96
    w_tile = 128

    Ts_full = []
    Ts_b1 = []
    for rad, kw in zip(rads, kws):
        T_full = np.zeros((b_sub + 2, b_sub + 2 + 2 * rad), dtype=np.float64)
        for rr in range(b_sub + 2):
            T_full[rr, rr : rr + 2 * rad + 1] = kw
        Ts_full.append(T_full)
        Ts_b1.append(np.ascontiguousarray(T_full[: b_sub + 1, : b_sub + 1 + 2 * rad]))

    w_flat_parts = []
    w_off_list = []
    w_g0_list = []
    w_g1_list = []
    w_rm_list = []
    cur_off = 0
    for g0, g1, g_rm, W_g in w_groups:
        w_off_list.append(cur_off)
        w_g0_list.append(g0)
        w_g1_list.append(g1)
        w_rm_list.append(g_rm)
        w_flat_parts.append(np.ascontiguousarray(W_g, dtype=np.float64).ravel())
        cur_off += W_g.size

    t_flat_parts = []
    t_off_list = []
    t_ld_list = []
    cur_t_off = 0
    for T_full in Ts_full:
        t_off_list.append(cur_t_off)
        t_ld_list.append(T_full.shape[1])
        t_flat_parts.append(np.ascontiguousarray(T_full, dtype=np.float64).ravel())
        cur_t_off += T_full.size

    return {
        "n_sig": n_sig,
        "rads": rads,
        "rads_arr": np.array(rads, dtype=np.int64),
        "r_max": r_max,
        "b_sub": b_sub,
        "s_blk": s_blk,
        "w_tile": w_tile,
        "w_groups": w_groups,
        "w_flat": np.concatenate(w_flat_parts),
        "w_off": np.array(w_off_list, dtype=np.int64),
        "w_g0": np.array(w_g0_list, dtype=np.int64),
        "w_g1": np.array(w_g1_list, dtype=np.int64),
        "w_rm": np.array(w_rm_list, dtype=np.int64),
        "Ts_full": Ts_full,
        "Ts_b1": Ts_b1,
        "t_flat": np.concatenate(t_flat_parts),
        "t_off": np.array(t_off_list, dtype=np.int64),
        "t_ld": np.array(t_ld_list, dtype=np.int64),
        "s_start_arr": np.array(s_start_list, dtype=np.int64),
        "oct_scales_flat": np.array(oct_scales_list, dtype=np.float64),
        "n_oct": len(octave_values),
        "n_steps_per_oct": s - 1,
        "n_m": len(oct_scales_list),
    }


def _alloc_blas3_scratch(chunk_size, distance_in_px, plan):
    r_max = plan["r_max"]
    pad = 2 * r_max + 2
    w_band = distance_in_px + 1 + 2 * pad
    s_blk = plan["s_blk"]
    b_sub = plan["b_sub"]
    w_tile = plan["w_tile"]
    n_sig = plan["n_sig"]
    max_w_out = min(w_tile, distance_in_px + s_blk + 6)
    max_rh = s_blk + 2 + 2 * r_max
    return {
        "pad": pad,
        "c_band": np.empty((chunk_size, w_band), dtype=np.float64),
        "nz_mask": np.empty((chunk_size, distance_in_px + 1), dtype=np.uint8),
        "s_buf": np.empty((r_max + 1) * max_rh * max_w_out, dtype=np.float64),
        "h_buf": np.empty(n_sig * max_rh * max_w_out, dtype=np.float64),
        "g_buf": np.empty(n_sig * (b_sub + 2) * max_w_out, dtype=np.float64),
        "k_tile_buf": np.empty(b_sub * max_w_out, dtype=np.int32),
        "dgemm_i32": np.empty(6, dtype=np.int32),
        "dgemm_f64": np.array([1.0, 0.0], dtype=np.float64),
        "dgemm_trans": np.array([78], dtype=np.uint8),
        "row_idx_grid": np.arange(chunk_size + 1, dtype=np.int64),
    }


def _run_cis_block_blas3(
    block_i,
    starts,
    ends,
    overlap_size,
    chunk_size,
    x,
    y,
    v,
    x_is_sorted,
    distance_in_px,
    plan,
    st,
    pt,
    scratch,
):
    s_i = starts[block_i]
    e_i = ends[block_i]
    if x_is_sorted:
        lo = int(np.searchsorted(x, s_i, side="left"))
        hi = int(np.searchsorted(x, e_i, side="left"))
        xs = x[lo:hi]
        ys = y[lo:hi]
        vs = v[lo:hi]
        m = (ys >= s_i) & (ys < e_i)
        xc = np.ascontiguousarray(xs[m] - s_i, dtype=np.int64)
        yc = np.ascontiguousarray(ys[m] - s_i, dtype=np.int64)
        vc = np.ascontiguousarray(vs[m], dtype=np.float64)
    else:
        indx = (x >= s_i) & (x < e_i) & (y >= s_i) & (y < e_i)
        xc = np.ascontiguousarray(x[indx] - s_i, dtype=np.int64)
        yc = np.ascontiguousarray(y[indx] - s_i, dtype=np.int64)
        vc = np.ascontiguousarray(v[indx], dtype=np.float64)

    if xc.size < 50:
        return []

    pad = scratch["pad"]
    c_band = scratch["c_band"]
    nz_mask = scratch["nz_mask"]
    s_buf = scratch["s_buf"]
    h_buf = scratch["h_buf"]
    g_buf = scratch["g_buf"]
    k_tile_buf = scratch["k_tile_buf"]

    nz_r_buf = np.empty(xc.size, dtype=np.int64)
    nz_d_buf = np.empty(xc.size, dtype=np.int64)
    n_nz = int(
        _NUMBA_BUILD_BAND(
            xc, yc, vc, chunk_size, distance_in_px, pad, c_band, nz_mask, nz_r_buf, nz_d_buf
        )
    )
    if n_nz < 50:
        return []
    nz_r = nz_r_buf[:n_nz]
    nz_d = nz_d_buf[:n_nz]
    nz_row_ptr = np.searchsorted(nz_r, scratch["row_idx_grid"])

    n_sig = plan["n_sig"]
    rads = plan["rads"]
    r_max = plan["r_max"]
    b_sub = plan["b_sub"]
    s_blk = plan["s_blk"]
    w_tile = plan["w_tile"]
    c_step = w_tile - 2
    w_groups = plan["w_groups"]
    Ts_full = plan["Ts_full"]
    Ts_b1 = plan["Ts_b1"]
    s_start_arr = plan["s_start_arr"]
    oct_scales_flat = plan["oct_scales_flat"]
    n_oct = plan["n_oct"]
    n_steps_per_oct = plan["n_steps_per_oct"]
    n_m = plan["n_m"]

    pAll = np.full(n_nz, 2.0, dtype=np.float64)
    Scales = np.ones(n_nz, dtype=np.float64)
    vAll = np.zeros(n_nz, dtype=np.float64)
    win_m = np.full(n_nz, -1, dtype=np.int8)
    loc_min_arr = np.full(n_m, math.inf, dtype=np.float64)
    sum_abs_arr = np.zeros(n_m, dtype=np.float64)

    subprof = _subprof_enabled()
    if _NUMBA_RUN_TILE_DGEMM is not None:
        t0_ng = time.perf_counter() if subprof else 0.0
        _NUMBA_RUN_TILE_DGEMM(
            c_band,
            nz_r,
            nz_d,
            nz_row_ptr,
            chunk_size,
            distance_in_px,
            pad,
            n_sig,
            r_max,
            s_blk,
            b_sub,
            w_tile,
            plan["w_flat"],
            plan["w_off"],
            plan["w_g0"],
            plan["w_g1"],
            plan["w_rm"],
            plan["t_flat"],
            plan["t_off"],
            plan["t_ld"],
            plan["rads_arr"],
            s_start_arr,
            oct_scales_flat,
            n_oct,
            n_steps_per_oct,
            s_buf,
            h_buf,
            g_buf,
            k_tile_buf,
            scratch["dgemm_i32"],
            scratch["dgemm_f64"],
            scratch["dgemm_trans"],
            vAll,
            Scales,
            win_m,
            loc_min_arr,
            sum_abs_arr,
        )
        if subprof and block_i == 0:
            _emit_subprof("tile0_nogil_total", time.perf_counter() - t0_ng)
    else:
        t_fill = t_hgemm = t_vgemm = t_ext = 0.0

        for R0 in range(0, chunk_size, s_blk):
            R1 = R0 + s_blk
            if R1 > chunk_size:
                R1 = chunk_size
            k_blk_lo = int(nz_row_ptr[R0])
            k_blk_hi = int(nz_row_ptr[R1])
            if k_blk_lo == k_blk_hi:
                continue
            r_lo_blk = R0 - 1 if R0 > 0 else 0
            r_hi_blk = R1 + 1 if R1 < chunk_size else chunk_size
            n_rows_blk = r_hi_blk - r_lo_blk
            n_rows_h = n_rows_blk + 2 * r_max

            col_own_start = R0 + 4
            col_own_end = R1 - 1 + distance_in_px + 1
            if col_own_end > chunk_size:
                col_own_end = chunk_size
            if col_own_start >= col_own_end:
                continue

            for c_own_lo in range(col_own_start, col_own_end, c_step):
                c_own_hi = c_own_lo + c_step
                if c_own_hi > col_own_end:
                    c_own_hi = col_own_end
                c_buf_lo = c_own_lo - 1
                c_buf_hi = c_own_hi + 1
                if c_buf_hi > chunk_size:
                    c_buf_hi = chunk_size
                w_out = c_buf_hi - c_buf_lo
                if w_out <= 0:
                    continue

                # Pre-check sub-strips in this (R0..R1, c_own_lo..c_own_hi) tile
                active_subs = []
                for sub_r0 in range(R0, R1, b_sub):
                    sub_r1 = sub_r0 + b_sub
                    if sub_r1 > R1:
                        sub_r1 = R1
                    k_lo = int(nz_row_ptr[sub_r0])
                    k_hi = int(nz_row_ptr[sub_r1])
                    if k_lo == k_hi:
                        continue
                    if c_own_hi <= sub_r0 + 4 or c_own_lo >= sub_r1 + distance_in_px:
                        continue
                    active_subs.append((sub_r0, sub_r1, k_lo, k_hi))
                if not active_subs:
                    continue

                ta = time.perf_counter() if subprof else 0.0
                hw = n_rows_h * w_out
                sm = s_buf[: (r_max + 1) * hw].reshape(r_max + 1, hw)
                _NUMBA_FILL_S_RECT(
                    c_band, sm, r_lo_blk - r_max, n_rows_h, c_buf_lo, w_out, chunk_size, distance_in_px, pad, r_max
                )
                tb = time.perf_counter() if subprof else 0.0
                H_flat = h_buf[: n_sig * hw].reshape(n_sig, hw)
                for g0, g1, g_rm, W_g in w_groups:
                    np.dot(W_g, sm[: g_rm + 1], out=H_flat[g0:g1])
                H_blk = H_flat.reshape(n_sig, n_rows_h, w_out)
                tc = time.perf_counter() if subprof else 0.0
                if subprof:
                    t_fill += tb - ta
                    t_hgemm += tc - tb

                for sub_r0, sub_r1, k_lo, k_hi in active_subs:
                    n_kt = int(
                        _NUMBA_FILTER_K_COL(nz_r, nz_d, k_lo, k_hi, c_own_lo, c_own_hi, k_tile_buf)
                    )
                    if n_kt == 0:
                        continue
                    sr_lo = sub_r0 - 1 if sub_r0 > 0 else 0
                    sr_hi = sub_r1 + 1 if sub_r1 < chunk_size else chunk_size
                    sr_n = sr_hi - sr_lo
                    h_rel = (sr_lo - r_lo_blk) + r_max

                    G_s = g_buf[: n_sig * sr_n * w_out].reshape(n_sig, sr_n, w_out)
                    td = time.perf_counter() if subprof else 0.0
                    if sr_n == b_sub + 2:
                        for si in range(n_sig):
                            rad = rads[si]
                            np.dot(Ts_full[si], H_blk[si, h_rel - rad : h_rel + sr_n + rad], out=G_s[si])
                    elif sr_n == b_sub + 1:
                        for si in range(n_sig):
                            rad = rads[si]
                            np.dot(Ts_b1[si], H_blk[si, h_rel - rad : h_rel + sr_n + rad], out=G_s[si])
                    else:
                        for si in range(n_sig):
                            rad = rads[si]
                            T_sub = np.ascontiguousarray(Ts_full[si][:sr_n, : sr_n + 2 * rad])
                            np.dot(T_sub, H_blk[si, h_rel - rad : h_rel + sr_n + rad], out=G_s[si])
                    te = time.perf_counter() if subprof else 0.0

                    _NUMBA_INPLACE_DOG_EXT(
                        G_s,
                        sr_lo,
                        c_buf_lo,
                        chunk_size,
                        nz_r,
                        nz_d,
                        k_tile_buf,
                        n_kt,
                        vAll,
                        Scales,
                        win_m,
                        s_start_arr,
                        oct_scales_flat,
                        n_oct,
                        n_steps_per_oct,
                        loc_min_arr,
                        sum_abs_arr,
                    )
                    if subprof:
                        tf = time.perf_counter()
                        t_vgemm += te - td
                        t_ext += tf - te

        if subprof and block_i == 0:
            _emit_subprof("tile0_fill", t_fill)
            _emit_subprof("tile0_hgemm", t_hgemm)
            _emit_subprof("tile0_vgemm", t_vgemm)
            _emit_subprof("tile0_ext", t_ext)

    _NUMBA_FINALIZE_P(vAll, win_m, loc_min_arr, sum_abs_arr, pAll)

    if n_nz < 10000:
        return []

    pFound = pAll != 2.0
    if np.any(pFound):
        _, pCorrect, _, _ = multipletests(pAll[pFound], method="fdr_bh")
        pAll[pFound] = pCorrect

    sig_idx = np.flatnonzero(pAll < pt)
    if sig_idx.size == 0:
        return []
    sig_order = np.argsort(pAll[sig_idx], kind="mergesort")
    sig_idx = sig_idx[sig_order]
    x_sig = nz_r[sig_idx]
    d_sig = nz_d[sig_idx]
    y_sig = x_sig + d_sig
    xyScales = Scales[sig_idx]

    nonsparse = x_sig != 0
    for idx_i in range(xyScales.size):
        if not nonsparse[idx_i]:
            continue
        xi = int(x_sig[idx_i])
        yi = int(y_sig[idx_i])
        rad = math.ceil(float(xyScales[idx_i]))
        c1 = int(_NUMBA_COUNT_NZ_WIN(nz_mask, xi, yi, rad, chunk_size, distance_in_px)) / (
            (2 * rad + 1) ** 2
        )
        if c1 < st:
            nonsparse[idx_i] = False
            continue
        rad2 = 2 * rad
        c2 = int(_NUMBA_COUNT_NZ_WIN(nz_mask, xi, yi, rad2, chunk_size, distance_in_px)) / (
            (2 * rad2 + 1) ** 2
        )
        if c2 < 0.6:
            nonsparse[idx_i] = False

    x_sig = x_sig[nonsparse]
    y_sig = y_sig[nonsparse]
    d_sig = d_sig[nonsparse]
    if x_sig.size == 0:
        return []

    diag_cache = {}
    passing = np.zeros(x_sig.size, dtype=np.bool_)
    for idx_i in range(x_sig.size):
        k = int(d_sig[idx_i])
        if k <= 4:
            continue
        mk = diag_cache.get(k)
        if mk is None:
            col_vals = c_band[: chunk_size - k, pad + k]
            nz_vals = col_vals[col_vals != -2.0]
            mk = float(np.mean(nz_vals + 2.0)) if nz_vals.size > 0 else float("nan")
            diag_cache[k] = mk
        c_val = float(c_band[int(x_sig[idx_i]), pad + k] + 2.0)
        if c_val > 2.0 * mk:
            passing[idx_i] = True

    if not np.any(passing):
        return []
    x_sig = x_sig[passing]
    y_sig = y_sig[passing]

    nz_flat = nz_r * chunk_size + (nz_r + nz_d)
    loops = _cluster_significant_pixels(x_sig, y_sig, nz_flat, pAll, Scales, chunk_size, s_i)

    if block_i == 0:
        mask_size = -1
    elif block_i == len(starts) - 1:
        mask_size = ends[block_i - 1] - s_i
    else:
        mask_size = overlap_size
    thresh = s_i + mask_size
    return [
        [lp[0], lp[1], lp[2], lp[3]]
        for lp in loops
        if lp[0] >= thresh or lp[1] >= thresh
    ]


def _run_cis_block(
    block_i,
    starts,
    ends,
    overlap_size,
    chunk_size,
    x,
    y,
    v,
    x_is_sorted,
    chromosome,
    chromosome2,
    res,
    pval_weights,
    distance_in_px,
    octave_values,
    st,
    pt,
    cc_buf=None,
):
    s_i = starts[block_i]
    e_i = ends[block_i]
    if x_is_sorted:
        lo = int(np.searchsorted(x, s_i, side="left"))
        hi = int(np.searchsorted(x, e_i, side="left"))
        xs = x[lo:hi]
        ys = y[lo:hi]
        vs = v[lo:hi]
        m = (ys >= s_i) & (ys < e_i)
        xc = xs[m] - s_i
        yc = ys[m] - s_i
        vc = vs[m]
    else:
        indx = (x >= s_i) & (x < e_i) & (y >= s_i) & (y < e_i)
        xc = x[indx] - s_i
        yc = y[indx] - s_i
        vc = v[indx]

    if cc_buf is None:
        cc = np.zeros((chunk_size, chunk_size), dtype=np.float64)
    else:
        cc = cc_buf
        cc.fill(0.0)
    cc[xc, yc] = vc

    if block_i == 0:
        mask_size = -1
    elif block_i == len(starts) - 1:
        mask_size = ends[block_i - 1] - s_i
    else:
        mask_size = overlap_size

    loops = _fast_mustache(
        cc,
        chromosome,
        chromosome2,
        res,
        pval_weights,
        s_i,
        e_i,
        mask_size,
        distance_in_px,
        octave_values,
        st,
        pt,
    )
    thresh = s_i + mask_size
    return [
        [lp[0], lp[1], lp[2], lp[3]]
        for lp in loops
        if lp[0] >= thresh or lp[1] >= thresh
    ]


def _fast_target(
    f,
    norm_method,
    CHRM_SIZE,
    outdir,
    bed="",
    res=5000,
    sigma0=1.6,
    s=10,
    pt=0.1,
    st=0.88,
    octaves=2,
    verbose=True,
    nprocesses=4,
    distance_filter=2000000,
    bias=False,
    chromosome="n",
    chromosome2=None,
):
    if not chromosome2 or chromosome2 == "n":
        chromosome2 = chromosome
    if chromosome != chromosome2 or not (str(f).endswith(".mcool") or str(f).endswith(".cool")):
        return _ORIG_REGULATOR(
            f,
            norm_method,
            CHRM_SIZE,
            outdir,
            bed=bed,
            res=res,
            sigma0=sigma0,
            s=s,
            pt=pt,
            st=st,
            octaves=octaves,
            verbose=verbose,
            nprocesses=nprocesses,
            distance_filter=distance_filter,
            bias=bias,
            chromosome=chromosome,
            chromosome2=chromosome2,
        )

    octave_values = [sigma0 * (2 ** i) for i in range(octaves)]
    distance_in_bp = distance_filter
    n_workers = max(1, int(nprocesses))

    print("Reading contact map...")
    if str(f).endswith(".cool"):
        x, y, v, res = _read_cooler_impl(
            f, distance_in_bp, chromosome, chromosome2, norm_method, n_workers=n_workers
        )
    else:
        x, y, v = _read_mcooler_impl(
            f, distance_in_bp, chromosome, chromosome2, res, norm_method, n_workers=n_workers
        )

    if len(v) == 0:
        return []

    print("Normalizing contact map...")
    distance_in_px = int(math.ceil(distance_in_bp // res))
    n = int(max(int(x.max()), int(y.max()))) + 1
    pval_weights = _normalize_sparse_impl(x, y, v, res, distance_in_px, n_workers=n_workers)
    chunk_size = max(2 * distance_in_px, 2000)
    overlap_size = distance_in_px

    if n <= chunk_size:
        starts = [0]
        ends = [n]
    else:
        starts = [0]
        ends = [chunk_size]
        while ends[-1] < n:
            starts.append(ends[-1] - overlap_size)
            ends.append(starts[-1] + chunk_size)
        ends[-1] = n
        starts[-1] = ends[-1] - chunk_size

    x_is_sorted = bool(x.size <= 1 or np.all(x[:-1] <= x[1:]))

    print("Loop calling...")
    t_loop = time.perf_counter() if _subprof_enabled() else 0.0
    out = []

    use_blas3 = (
        not _native_disabled()
        and _NUMBA_BUILD_BAND is not None
        and _NUMBA_FILL_S_RECT is not None
        and _NUMBA_INPLACE_DOG_EXT is not None
        and _NUMBA_FILTER_K_COL is not None
        and _NUMBA_FINALIZE_P is not None
        and _NUMBA_COUNT_NZ_WIN is not None
        and pt < 1.0
        and distance_in_px >= 4
        and distance_in_px < chunk_size
    )
    blas3_plan = None
    if use_blas3:
        blas3_plan = _build_blas3_plan(octave_values, s=10)
        if 2 * blas3_plan["r_max"] + 2 >= chunk_size:
            use_blas3 = False

    if use_blas3:
        if n_workers == 1 or len(starts) == 1:
            scratch = _alloc_blas3_scratch(chunk_size, distance_in_px, blas3_plan)
            with _blas_single_thread_ctx():
                for i in range(len(starts)):
                    out.extend(
                        _run_cis_block_blas3(
                            i,
                            starts,
                            ends,
                            overlap_size,
                            chunk_size,
                            x,
                            y,
                            v,
                            x_is_sorted,
                            distance_in_px,
                            blas3_plan,
                            st,
                            pt,
                            scratch,
                        )
                    )
        else:
            tls = threading.local()

            def _worker_blas3(block_idx):
                sc = getattr(tls, "scratch", None)
                if sc is None:
                    sc = _alloc_blas3_scratch(chunk_size, distance_in_px, blas3_plan)
                    tls.scratch = sc
                return _run_cis_block_blas3(
                    block_idx,
                    starts,
                    ends,
                    overlap_size,
                    chunk_size,
                    x,
                    y,
                    v,
                    x_is_sorted,
                    distance_in_px,
                    blas3_plan,
                    st,
                    pt,
                    sc,
                )

            if x_is_sorted:
                s_arr = np.asarray(starts, dtype=np.int64)
                e_arr = np.asarray(ends, dtype=np.int64)
                tile_w = np.searchsorted(x, e_arr, side="left") - np.searchsorted(
                    x, s_arr, side="left"
                )
                order_idx = sorted(range(len(starts)), key=lambda idx: int(tile_w[idx]), reverse=True)
            else:
                order_idx = list(range(len(starts)))

            with _blas_single_thread_ctx() as limited:
                workers = min(n_workers, len(starts)) if limited else 1
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs_by_idx = {}
                    for i in order_idx:
                        futs_by_idx[i] = pool.submit(_worker_blas3, i)
                    for i in range(len(starts)):
                        out.extend(futs_by_idx[i].result())
    elif (
        not _native_disabled()
        and _NUMBA_BUILD_BAND is not None
        and _NUMBA_GAUSS_BAND is not None
        and _NUMBA_EXTREMA_BAND is not None
        and pt < 1.0
        and distance_in_px >= 4
        and distance_in_px < chunk_size
    ):
        schedule, r_max = _build_scale_schedule(octave_values, s=10)
        if r_max + 4 < chunk_size:
            if n_workers == 1 or len(starts) == 1:
                scratch = _alloc_band_scratch(chunk_size, distance_in_px, r_max)
                for i in range(len(starts)):
                    out.extend(
                        _run_cis_block_banded(
                            i,
                            starts,
                            ends,
                            overlap_size,
                            chunk_size,
                            x,
                            y,
                            v,
                            x_is_sorted,
                            distance_in_px,
                            schedule,
                            st,
                            pt,
                            scratch,
                        )
                    )
            else:
                tls = threading.local()

                def _worker_banded(block_idx):
                    sc = getattr(tls, "scratch", None)
                    if sc is None:
                        sc = _alloc_band_scratch(chunk_size, distance_in_px, r_max)
                        tls.scratch = sc
                    return _run_cis_block_banded(
                        block_idx,
                        starts,
                        ends,
                        overlap_size,
                        chunk_size,
                        x,
                        y,
                        v,
                        x_is_sorted,
                        distance_in_px,
                        schedule,
                        st,
                        pt,
                        sc,
                    )

                with ThreadPoolExecutor(max_workers=min(n_workers, len(starts))) as pool:
                    futs = [pool.submit(_worker_banded, i) for i in range(len(starts))]
                    for fut in futs:
                        out.extend(fut.result())
        else:
            cc_buf = np.zeros((chunk_size, chunk_size), dtype=np.float64)
            for i in range(len(starts)):
                out.extend(
                    _run_cis_block(
                        i, starts, ends, overlap_size, chunk_size, x, y, v, x_is_sorted,
                        chromosome, chromosome2, res, pval_weights, distance_in_px,
                        octave_values, st, pt, cc_buf=cc_buf,
                    )
                )
    elif n_workers == 1 or len(starts) == 1:
        cc_buf = np.zeros((chunk_size, chunk_size), dtype=np.float64)
        for i in range(len(starts)):
            out.extend(
                _run_cis_block(
                    i,
                    starts,
                    ends,
                    overlap_size,
                    chunk_size,
                    x,
                    y,
                    v,
                    x_is_sorted,
                    chromosome,
                    chromosome2,
                    res,
                    pval_weights,
                    distance_in_px,
                    octave_values,
                    st,
                    pt,
                    cc_buf=cc_buf,
                )
            )
    else:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(starts))) as pool:
            futs = [
                pool.submit(
                    _run_cis_block,
                    i,
                    starts,
                    ends,
                    overlap_size,
                    chunk_size,
                    x,
                    y,
                    v,
                    x_is_sorted,
                    chromosome,
                    chromosome2,
                    res,
                    pval_weights,
                    distance_in_px,
                    octave_values,
                    st,
                    pt,
                )
                for i in range(len(starts))
            ]
            for fut in futs:
                out.extend(fut.result())

    if _subprof_enabled():
        _emit_subprof("tiles_loop_total", time.perf_counter() - t_loop)
    return out


def _smoke_load(task_dir, tier="small", threads=1):
    import yaml

    root = Path(task_dir)
    rows = yaml.safe_load((root / "task.yaml").read_text(encoding="utf8"))["datasets"]
    row = next(item for item in rows if item["tier"] == tier)
    paths = json.loads(os.environ.get("ZYME_REMOTE_DATA_PATHS_JSON") or "{}")
    path = Path(paths.get(tier) or paths.get(row["name"]) or
                os.environ.get("ZYME_DATA_PATH") or root / row["path"])
    scratch = None
    if path.suffix != ".mcool":
        scratch = TemporaryDirectory()
        link = Path(scratch.name) / "input.mcool"
        link.symlink_to(path.resolve(strict=True))
        path = link
    return dict(path=str(path), scratch=scratch, **row["params"],
                threads=int(os.environ.get("AUTOZYME_THREADS") or threads))


def _smoke_call(ctx):
    from mustache import mustache

    return {chrom: mustache.regulator(ctx["path"], "", False, "",
                                     res=ctx["resolution"], chromosome=chrom,
                                     nprocesses=ctx["threads"])
            for chrom in ctx["chromosomes"].split("+")}


def _smoke_save(result, out_dir, tier=None):
    fields = {}
    for chrom, loops in result.items():
        if not loops:
            raise ValueError(f"Empty loop set on {chrom}")
        for name, values in zip(("bin1", "bin2", "fdr", "scale"), zip(*sorted(loops)), strict=True):
            fields[f"{chrom}_{name}"] = values
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out_dir) / "loops.npz", **fields)


register_patch(
    name="mustache",
    targets=[
        ("mustache.mustache", "regulator", _fast_target),
        ("mustache.mustache", "read_mcooler", _fast_read_mcooler),
        ("mustache.mustache", "read_cooler", _fast_read_cooler),
        ("mustache.mustache", "normalize_sparse", _fast_normalize_sparse),
        ("mustache.mustache", "mustache", _fast_mustache),
    ],
    prepare=_prepare,
    tested_against="mustache_hic 1.3.3",
    smoke={"load": _smoke_load, "call": _smoke_call, "save": _smoke_save},
)
