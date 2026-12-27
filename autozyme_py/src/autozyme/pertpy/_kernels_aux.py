"""Lazy-imported AVX-512 / direct-BLAS kernels for onesided_distances and Edistance.__call__."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._kernels import HAS_AVX512F, _call_dgemm, _reduce_rect_avx512, get_blas_addr


@njit(cache=True, fastmath={"reassoc", "contract"})
def _row_sum(a, b, i, start):
    total = 0.0
    for j in range(start, len(b)):
        sq = 0.0
        for d in range(a.shape[1]):
            delta = np.float64(a[i, d]) - np.float64(b[j, d])
            sq += delta * delta
        total += np.sqrt(sq)
    return total


@njit(cache=True, parallel=True, nogil=True)
def direct_rows(x, y):
    # Fuse all three reductions into one parallel region without touching BLAS.
    m, n = len(x), len(y)
    between = wx = wy = 0.0
    for i in prange(max(m, n)):
        if i < m:
            between += _row_sum(x, y, i, 0)
            wx += _row_sum(x, x, i, i + 1)
        if i < n:
            wy += _row_sum(y, y, n - 1 - i, n - i)
    return 2.0 * (between / (m * n) - wx / (m * m) - wy / (n * n))


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def direct_small_avx512(x_in, y_in, dgemm_addr, workers=1):
    m = x_in.shape[0]
    n = y_in.shape[0]
    k = x_in.shape[1]
    k32 = np.int32(k)
    x = np.empty((m, k), dtype=np.float64)
    y = np.empty((n, k), dtype=np.float64)
    xx = np.empty(m, dtype=np.float64)
    yy = np.empty(n, dtype=np.float64)
    peak = 0.0
    for d in range(k):
        if not np.isfinite(x_in[0, d]):
            return np.nan
    for i in range(m):
        s = 0.0
        for d in range(k):
            v = np.float64(x_in[i, d]) - np.float64(x_in[0, d])
            x[i, d] = v
            s += v * v
        xx[i] = s
        if not np.isfinite(s):
            return np.nan
        if s > peak:
            peak = s
    for j in range(n):
        s = 0.0
        for d in range(k):
            v = np.float64(y_in[j, d]) - np.float64(x_in[0, d])
            y[j, d] = v
            s += v * v
        yy[j] = s
        if not np.isfinite(s):
            return np.nan
        if s > peak:
            peak = s
    if peak > 1e300:
        return np.nan
    if peak == 0.0:
        return 0.0
    cutoff = peak * (k + 2) * 6e-14
    if workers > 1:
        return _parallel_sums(x, y, xx, yy, cutoff, dgemm_addr, workers)

    mx = m if m >= n else n
    c_buf = np.empty(mx * mx, dtype=np.float64)
    c_ptr = c_buf.ctypes.data
    x_ptr = x.ctypes.data
    y_ptr = y.ctypes.data
    xx_ptr = xx.ctypes.data
    yy_ptr = yy.ctypes.data

    # Between: X vs Y
    _call_dgemm(dgemm_addr, np.int32(n), np.int32(m), k32, -2.0, y_ptr, x_ptr, c_ptr)
    between = _reduce_rect_avx512(x, y, xx, yy, c_buf, c_ptr, xx_ptr, yy_ptr, 0, 0, n, 0, m, 0, n, cutoff)

    # Diagonal fill trick: set sq[r,r] = diag_val > cutoff so 1 single _reduce_rect_avx512
    # covers the full symmetric matrix without triggering near-zero direct recomputation.
    diag_val = 1.0 if cutoff < 0.25 else cutoff * 4.0
    diag_sqrt = np.sqrt(diag_val)

    # Within X (full symmetric minus m * diag_sqrt)
    _call_dgemm(dgemm_addr, np.int32(m), np.int32(m), k32, -2.0, x_ptr, x_ptr, c_ptr)
    for r in range(m):
        c_buf[r * m + r] = diag_val - 2.0 * xx[r]
    wx_full = _reduce_rect_avx512(x, x, xx, xx, c_buf, c_ptr, xx_ptr, xx_ptr, 0, 0, m, 0, m, 0, m, cutoff)
    wx_full -= m * diag_sqrt

    # Within Y (full symmetric minus n * diag_sqrt)
    _call_dgemm(dgemm_addr, np.int32(n), np.int32(n), k32, -2.0, y_ptr, y_ptr, c_ptr)
    for r in range(n):
        c_buf[r * n + r] = diag_val - 2.0 * yy[r]
    wy_full = _reduce_rect_avx512(y, y, yy, yy, c_buf, c_ptr, yy_ptr, yy_ptr, 0, 0, n, 0, n, 0, n, cutoff)
    wy_full -= n * diag_sqrt

    return 2.0 * between / (m * n) - wx_full / (m * m) - wy_full / (n * n)


@njit(cache=True, fastmath={"reassoc", "contract"})
def _stripe(a, b, aa, bb, buf, tid, workers, within, cutoff, addr):
    first = len(a) * tid // workers
    rows = len(a) * (tid + 1) // workers - first
    if rows == 0:
        return 0.0
    # Within a group, skip all earlier stripes and count the diagonal block once.
    col = first if within else 0
    cols = len(b) - col
    k = a.shape[1]
    ptr = buf.ctypes.data
    _call_dgemm(addr, np.int32(cols), np.int32(rows), np.int32(k), -2.0,
                b.ctypes.data + col * k * 8, a.ctypes.data + first * k * 8, ptr)
    if within:
        # A positive sentinel avoids recomputing the entire tile for self-pairs.
        diag = max(1.0, cutoff * 4.0)
        for i in range(rows):
            buf[i * cols + i] = diag - 2.0 * aa[first + i]
        block = _reduce_rect_avx512(a, b, aa, bb, buf, ptr, aa.ctypes.data,
                                    bb.ctypes.data, first, col, cols, 0, rows, 0, rows, cutoff)
        total = 0.5 * (block - rows * np.sqrt(diag))
    else:
        total = 0.0
    start = rows if within else 0
    if start < cols:
        total += _reduce_rect_avx512(a, b, aa, bb, buf, ptr, aa.ctypes.data,
                                     bb.ctypes.data, first, col, cols, 0, rows, start, cols, cutoff)
    return total / (len(a) * len(b))


@njit(cache=True, parallel=True)
def _parallel_sums(x, y, xx, yy, cutoff, addr, workers):
    size = max(len(x), len(y))
    total = 0.0
    for task in prange(workers):
        tid = np.int64(task)
        buf = np.empty(size * ((size + workers - 1) // workers))
        between = _stripe(x, y, xx, yy, buf, tid, workers, False, cutoff, addr)
        wx = _stripe(x, x, xx, xx, buf, tid, workers, True, cutoff, addr)
        # Reverse the second triangle to balance work across threads.
        wy = _stripe(y, y, yy, yy, buf, workers - 1 - tid, workers, True, cutoff, addr)
        total += between - wx - wy
    return 2.0 * total


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def direct_small_portable(x_in, y_in, dgemm_addr):
    m = x_in.shape[0]
    n = y_in.shape[0]
    k = x_in.shape[1]
    k32 = np.int32(k)
    x = np.empty((m, k), dtype=np.float64)
    y = np.empty((n, k), dtype=np.float64)
    xx = np.empty(m, dtype=np.float64)
    yy = np.empty(n, dtype=np.float64)
    peak = 0.0
    for d in range(k):
        if not np.isfinite(x_in[0, d]):
            return np.nan
    for i in range(m):
        s = 0.0
        for d in range(k):
            v = np.float64(x_in[i, d]) - np.float64(x_in[0, d])
            x[i, d] = v
            s += v * v
        xx[i] = s
        if not np.isfinite(s):
            return np.nan
        if s > peak:
            peak = s
    for j in range(n):
        s = 0.0
        for d in range(k):
            v = np.float64(y_in[j, d]) - np.float64(x_in[0, d])
            y[j, d] = v
            s += v * v
        yy[j] = s
        if not np.isfinite(s):
            return np.nan
        if s > peak:
            peak = s
    if peak > 1e300:
        return np.nan
    if peak == 0.0:
        return 0.0
    cutoff = peak * (k + 2) * 6e-14

    mx = m if m >= n else n
    c_buf = np.empty(mx * mx, dtype=np.float64)
    c_ptr = c_buf.ctypes.data

    def reduce_part(xa, xb, na_arr, nb_arr, nrows, ncols, upper_only):
        sub = 0.0
        for r in range(nrows):
            na = na_arr[r]
            base = r * ncols
            cs = r + 1 if upper_only else 0
            row = 0.0
            min_sq = 1e300
            for c in range(cs, ncols):
                sq = na + nb_arr[c] + c_buf[base + c]
                if sq < min_sq:
                    min_sq = sq
                row += np.sqrt(sq if sq > 0.0 else 0.0)
            if min_sq <= cutoff:
                row = 0.0
                for c in range(cs, ncols):
                    sq = na + nb_arr[c] + c_buf[base + c]
                    if sq > cutoff:
                        row += np.sqrt(sq)
                    else:
                        direct = 0.0
                        for d in range(k):
                            delta = xa[r, d] - xb[c, d]
                            direct += delta * delta
                        row += np.sqrt(direct)
            sub += row
        return sub

    _call_dgemm(dgemm_addr, np.int32(n), np.int32(m), k32, -2.0, y.ctypes.data, x.ctypes.data, c_ptr)
    between = reduce_part(x, y, xx, yy, m, n, False)
    _call_dgemm(dgemm_addr, np.int32(m), np.int32(m), k32, -2.0, x.ctypes.data, x.ctypes.data, c_ptr)
    wx = reduce_part(x, x, xx, xx, m, m, True)
    _call_dgemm(dgemm_addr, np.int32(n), np.int32(n), k32, -2.0, y.ctypes.data, y.ctypes.data, c_ptr)
    wy = reduce_part(y, y, yy, yy, n, n, True)
    return 2.0 * (between / (m * n) - wx / (m * m) - wy / (n * n))


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def onesided_worker_avx512(
    x, norms, starts, n_groups, width, cutoff, dgemm_addr,
    n_blocks_all, blk_s0, blk_s1, span_grp, span_lo, span_hi,
    tid, n_threads, local_within, local_between,
):
    k = x.shape[1]
    k32 = np.int32(k)
    row_bytes = k * 8
    x_base = x.ctypes.data
    norms_base = norms.ctypes.data
    c_buf = np.empty(width * width, dtype=np.float64)
    c_ptr = c_buf.ctypes.data

    sel0 = starts[n_groups]
    sel1 = starts[n_groups + 1]
    n_sel = sel1 - sel0
    n_blocks_sel = (n_sel + width - 1) // width

    task = 0
    # Task A: between X_all (0..sel0) and X_sel (sel0..sel1)
    for bi in range(n_blocks_all):
        i0 = bi * width
        i1 = i0 + width
        if i1 > sel0:
            i1 = sel0
        m = i1 - i0
        a_ptr = x_base + i0 * row_bytes
        is0 = blk_s0[bi]
        is1 = blk_s1[bi]
        for bj in range(n_blocks_sel):
            if task % n_threads == tid:
                j0 = sel0 + bj * width
                j1 = j0 + width
                if j1 > sel1:
                    j1 = sel1
                n = j1 - j0
                b_ptr = x_base + j0 * row_bytes
                _call_dgemm(dgemm_addr, np.int32(n), np.int32(m), k32, -2.0, b_ptr, a_ptr, c_ptr)
                for si in range(is0, is1):
                    u = span_grp[si]
                    r0 = span_lo[si]
                    r1 = span_hi[si]
                    local_between[u] += _reduce_rect_avx512(
                        x, x, norms, norms, c_buf, c_ptr, norms_base, norms_base,
                        i0, j0, n, r0, r1, 0, n, cutoff,
                    )
            task += 1

    # Task B: within each group 0..n_groups (inclusive of selected_group at n_groups)
    for g in range(n_groups + 1):
        g0 = starts[g]
        g1 = starts[g + 1]
        ng = g1 - g0
        nb_g = (ng + width - 1) // width
        for bi in range(nb_g):
            i0 = g0 + bi * width
            i1 = i0 + width
            if i1 > g1:
                i1 = g1
            m = i1 - i0
            a_ptr = x_base + i0 * row_bytes
            for bj in range(bi, nb_g):
                if task % n_threads == tid:
                    j0 = g0 + bj * width
                    j1 = j0 + width
                    if j1 > g1:
                        j1 = g1
                    n = j1 - j0
                    b_ptr = x_base + j0 * row_bytes
                    _call_dgemm(dgemm_addr, np.int32(n), np.int32(m), k32, -2.0, b_ptr, a_ptr, c_ptr)
                    if bi == bj:
                        sub = 0.0
                        for r in range(m - 1):
                            sub += _reduce_rect_avx512(
                                x, x, norms, norms, c_buf, c_ptr, norms_base, norms_base,
                                i0, j0, n, r, r + 1, r + 1, n, cutoff,
                            )
                        local_within[g] += 2.0 * sub
                    else:
                        sub = _reduce_rect_avx512(
                            x, x, norms, norms, c_buf, c_ptr, norms_base, norms_base,
                            i0, j0, n, 0, m, 0, n, cutoff,
                        )
                        local_within[g] += 2.0 * sub
                task += 1


@njit(nogil=True, cache=True, fastmath={"reassoc", "contract", "nsz", "arcp", "afn"})
def onesided_worker_portable(
    x, norms, starts, n_groups, width, cutoff, dgemm_addr,
    n_blocks_all, blk_s0, blk_s1, span_grp, span_lo, span_hi,
    tid, n_threads, local_within, local_between,
):
    k = x.shape[1]
    k32 = np.int32(k)
    row_bytes = k * 8
    x_base = x.ctypes.data
    c_buf = np.empty(width * width, dtype=np.float64)
    c_ptr = c_buf.ctypes.data

    sel0 = starts[n_groups]
    sel1 = starts[n_groups + 1]
    n_sel = sel1 - sel0
    n_blocks_sel = (n_sel + width - 1) // width

    task = 0
    for bi in range(n_blocks_all):
        i0 = bi * width
        i1 = i0 + width
        if i1 > sel0:
            i1 = sel0
        m = i1 - i0
        a_ptr = x_base + i0 * row_bytes
        is0 = blk_s0[bi]
        is1 = blk_s1[bi]
        for bj in range(n_blocks_sel):
            if task % n_threads == tid:
                j0 = sel0 + bj * width
                j1 = j0 + width
                if j1 > sel1:
                    j1 = sel1
                n = j1 - j0
                b_ptr = x_base + j0 * row_bytes
                _call_dgemm(dgemm_addr, np.int32(n), np.int32(m), k32, -2.0, b_ptr, a_ptr, c_ptr)
                for si in range(is0, is1):
                    u = span_grp[si]
                    r0 = span_lo[si]
                    r1 = span_hi[si]
                    sub = 0.0
                    for r in range(r0, r1):
                        na = norms[i0 + r]
                        base = r * n
                        row = 0.0
                        min_sq = 1e300
                        for c in range(n):
                            sq = na + norms[j0 + c] + c_buf[base + c]
                            if sq < min_sq:
                                min_sq = sq
                            row += np.sqrt(sq if sq > 0.0 else 0.0)
                        if min_sq <= cutoff:
                            row = 0.0
                            for c in range(n):
                                sq = na + norms[j0 + c] + c_buf[base + c]
                                if sq > cutoff:
                                    row += np.sqrt(sq)
                                else:
                                    direct = 0.0
                                    for d in range(k):
                                        delta = x[i0 + r, d] - x[j0 + c, d]
                                        direct += delta * delta
                                    row += np.sqrt(direct)
                        sub += row
                    local_between[u] += sub
            task += 1

    for g in range(n_groups + 1):
        g0 = starts[g]
        g1 = starts[g + 1]
        ng = g1 - g0
        nb_g = (ng + width - 1) // width
        for bi in range(nb_g):
            i0 = g0 + bi * width
            i1 = i0 + width
            if i1 > g1:
                i1 = g1
            m = i1 - i0
            a_ptr = x_base + i0 * row_bytes
            for bj in range(bi, nb_g):
                if task % n_threads == tid:
                    j0 = g0 + bj * width
                    j1 = j0 + width
                    if j1 > g1:
                        j1 = g1
                    n = j1 - j0
                    b_ptr = x_base + j0 * row_bytes
                    _call_dgemm(dgemm_addr, np.int32(n), np.int32(m), k32, -2.0, b_ptr, a_ptr, c_ptr)
                    sub = 0.0
                    for r in range(m):
                        na = norms[i0 + r]
                        base = r * n
                        cs = r + 1 if bi == bj else 0
                        row = 0.0
                        min_sq = 1e300
                        for c in range(cs, n):
                            sq = na + norms[j0 + c] + c_buf[base + c]
                            if sq < min_sq:
                                min_sq = sq
                            row += np.sqrt(sq if sq > 0.0 else 0.0)
                        if min_sq <= cutoff:
                            row = 0.0
                            for c in range(cs, n):
                                sq = na + norms[j0 + c] + c_buf[base + c]
                                if sq > cutoff:
                                    row += np.sqrt(sq)
                                else:
                                    direct = 0.0
                                    for d in range(k):
                                        delta = x[i0 + r, d] - x[j0 + c, d]
                                        direct += delta * delta
                                    row += np.sqrt(direct)
                        sub += row
                    local_within[g] += 2.0 * sub
                task += 1
