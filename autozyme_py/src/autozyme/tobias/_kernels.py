"""Top-level Numba kernels for autozyme.tobias (zero closure cells -> disk cache hits)."""
from __future__ import annotations

import math
import os
import numba
from numba import types
import numpy as np

use_cache = os.environ.get("AUTOZYME_TOBIAS_NO_CACHE", "") != "1"
f64_1d_ro = types.Array(types.float64, 1, "C", readonly=True)
f64_1d_rw = types.Array(types.float64, 1, "C", readonly=False)
sig_ser = types.int32(f64_1d_ro, types.int64, types.int64, types.int64, types.int64, f64_1d_rw)
sig_par = types.int32(f64_1d_ro, types.int64, types.int64, types.int64, types.int64, types.int64, f64_1d_rw)
@numba.njit(cache=use_cache, boundscheck=False, error_model="numpy")
def _vanherk_pref_suff(src, n, w, pref, suff):
    b = 0
    while b < n:
        end = b + w
        if end > n:
            end = n
        m = src[b]
        pref[b] = m
        for k in range(b + 1, end):
            v = src[k]
            if v > m:
                m = v
            pref[k] = m
        m = src[end - 1]
        suff[end - 1] = m
        for k in range(end - 2, b - 1, -1):
            v = src[k]
            if v > m:
                m = v
            suff[k] = m
        b = end

@numba.njit(cache=use_cache, boundscheck=False, error_model="numpy")
def _single_spike_chunk(
    idx_nz, v_nz, M_loc, flank_min, flank_max, fp_min, fp_max,
    i_lo, p_out_lo, p_out_hi, scores,
):
    # Exact O(1)-per-base closed form when p_loc has a single positive spike v_nz at idx_nz.
    v64 = np.float64(v_nz)
    pos_lo_loc = flank_min
    if p_out_lo - i_lo > pos_lo_loc:
        pos_lo_loc = p_out_lo - i_lo
    pos_end = M_loc + flank_max + fp_max - 1
    if p_out_hi - i_lo < pos_end:
        pos_end = p_out_hi - i_lo
    if pos_lo_loc >= pos_end:
        return
    # Right-flank hits: pos_loc < idx_nz
    r_lo = idx_nz - fp_max - flank_max + 1
    if r_lo < pos_lo_loc:
        r_lo = pos_lo_loc
    r_hi = idx_nz if idx_nz < pos_end else pos_end
    for pos_loc in range(r_lo, r_hi):
        for w in range(flank_min, flank_max + 1):
            s_lo = w
            s_hi = M_loc + w - 1
            if pos_loc < s_hi:
                s_hi = pos_loc
            if s_lo > s_hi:
                continue
            e_lo = idx_nz - w + 1
            if pos_loc + 1 > e_lo:
                e_lo = pos_loc + 1
            e_hi = idx_nz
            if e_lo > e_hi:
                continue
            if e_hi - s_lo >= fp_min and e_lo - s_hi <= fp_max:
                val = np.float64(np.float32(v64 / np.float64(2 * w)))
                pos = i_lo + pos_loc
                if val > scores[pos]:
                    scores[pos] = val
                break
    # Left-flank hits: pos_loc > idx_nz
    l_lo = idx_nz + 1
    if l_lo < pos_lo_loc:
        l_lo = pos_lo_loc
    l_hi = idx_nz + fp_max + flank_max
    if l_hi > pos_end:
        l_hi = pos_end
    for pos_loc in range(l_lo, l_hi):
        for w in range(flank_min, flank_max + 1):
            i_min = idx_nz - w + 1
            t2 = pos_loc - w - fp_max + 1
            if t2 > i_min:
                i_min = t2
            if i_min < 0:
                i_min = 0
            i_max = pos_loc - w
            if idx_nz < i_max:
                i_max = idx_nz
            if M_loc - 1 < i_max:
                i_max = M_loc - 1
            if i_min <= i_max:
                val = np.float64(np.float32(v64 / np.float64(2 * w)))
                pos = i_lo + pos_loc
                if val > scores[pos]:
                    scores[pos] = val
                break

@numba.njit(cache=use_cache, boundscheck=False, error_model="numpy")
def _nonneg_chunk_core(
    p_loc, M_loc, L_loc, pos_cnt, first_pos_idx, last_pos_idx,
    flank_min, flank_max, fp_min, fp_max,
    S, S_maxD, buf, pref, suff, scores64,
):
    D = fp_max - fp_min
    pad1 = fp_min - 1
    S_len = L_loc - flank_max

    for k in range(L_loc):
        scores64[k] = 0.0

    # Initialize S[x] = sum_{j=0}^{flank_min-1} p_loc[x + j] in exact float32 order
    if pos_cnt * flank_min < S_len:
        for x in range(S_len):
            S[x] = np.float32(0.0)
        k_end = last_pos_idx + 1
        if k_end > S_len + flank_min - 1:
            k_end = S_len + flank_min - 1
        for k in range(first_pos_idx, k_end):
            v = p_loc[k]
            if v != np.float32(0.0):
                x0 = k - flank_min + 1
                if x0 < 0:
                    x0 = 0
                x1 = k + 1
                if x1 > S_len:
                    x1 = S_len
                for x in range(x0, x1):
                    S[x] = np.float32(S[x] + v)
    else:
        for x in range(S_len):
            acc = np.float32(0.0)
            for j in range(flank_min):
                acc = np.float32(acc + p_loc[x + j])
            S[x] = acc
    if D >= 2:
        for k in range(D - 1):
            S[S_len + k] = np.float32(0.0)

    for w in range(flank_min, flank_max + 1):
        if w > flank_min:
            wm1 = w - 1
            for x in range(S_len):
                S[x] = np.float32(S[x] + p_loc[x + wm1])

        inv_denom = 1.0 / np.float64(2 * w)
        e_base = w + fp_min

        # Single unified Van Herk pass of width D over S feeds Mc, a2_ub, and c2_ub
        if D == 0:
            for u in range(M_loc):
                buf[pad1 + u] = np.float32(S[u] + S[e_base + u])
        elif D == 1:
            for u in range(M_loc):
                s0 = S[e_base + u]
                s1 = S[e_base + u + 1]
                mc = s0 if s0 > s1 else s1
                buf[pad1 + u] = np.float32(S[u] + mc)
        else:
            dm1 = D - 1
            _vanherk_pref_suff(S, S_len + dm1, D, pref, suff)
            for x in range(S_len):
                s1 = suff[x]
                p1 = pref[x + dm1]
                S_maxD[x] = s1 if s1 > p1 else p1
            for u in range(M_loc):
                s0 = S[e_base + u]
                s1 = S_maxD[e_base + u + 1]
                mc = s0 if s0 > s1 else s1
                buf[pad1 + u] = np.float32(S[u] + mc)

        # Region 1 sliding max of width fp_min (float64 mul + deferred float32 round)
        if fp_min == 1:
            for t in range(M_loc):
                sc = np.float64(buf[t]) * inv_denom
                pos = w + t
                if sc > scores64[pos]:
                    scores64[pos] = sc
        else:
            for k in range(pad1):
                buf[k] = np.float32(0.0)
                buf[pad1 + M_loc + k] = np.float32(0.0)
            n_ext1 = M_loc + 2 * pad1
            _vanherk_pref_suff(buf, n_ext1, fp_min, pref, suff)
            out_len1 = M_loc + pad1
            for t in range(out_len1):
                s1 = suff[t]
                p1 = pref[t + pad1]
                r1 = s1 if s1 > p1 else p1
                sc = np.float64(r1) * inv_denom
                pos = w + t
                if sc > scores64[pos]:
                    scores64[pos] = sc

        # Region 2: exact upper-bound prune using S_maxD (no extra Van Herk passes!)
        if D >= 1:
            n_k = M_loc + D - 1
            for k in range(n_k):
                pos = e_base + k
                cur = scores64[pos]

                u_lo = k - D + 1
                if u_lo < 0:
                    u_lo = 0

                if D == 1:
                    a_ub = S[u_lo]
                    c_ub = S[e_base + k + 1]
                else:
                    a_ub = S_maxD[u_lo]
                    c_ub = S_maxD[e_base + k + 1]

                ub_sum = np.float32(a_ub + c_ub)
                if np.float64(ub_sum) * inv_denom <= cur:
                    continue

                u_hi = k
                if u_hi >= M_loc:
                    u_hi = M_loc - 1

                v_end0 = u_lo + D
                c_run = S[e_base + k + 1]
                for v in range(k + 2, v_end0 + 1):
                    cv = S[e_base + v]
                    if cv > c_run:
                        c_run = cv
                best_sum = np.float32(S[u_lo] + c_run)
                for u in range(u_lo + 1, u_hi + 1):
                    cv = S[e_base + u + D]
                    if cv > c_run:
                        c_run = cv
                    sval = np.float32(S[u] + c_run)
                    if sval > best_sum:
                        best_sum = sval
                sc = np.float64(best_sum) * inv_denom
                if sc > cur:
                    scores64[pos] = sc

@numba.njit(cache=use_cache, boundscheck=False, error_model="numpy")
def _signed_chunk_core(
    p_loc, n_loc, M_loc, L_loc, flank_min, flank_max, fp_min, fp_max,
    S_w, inv_2w, F_sum, X, pref, suff, scores32,
):
    for k in range(L_loc):
        scores32[k] = np.float32(0.0)
    n_w = flank_max - flank_min + 1
    S_len = L_loc - flank_max

    # Build exact float32 left-to-right rolling positive sums for every flank_w
    for x in range(S_len):
        acc = np.float32(0.0)
        for j in range(flank_min):
            acc = np.float32(acc + p_loc[x + j])
        S_w[0, x] = acc
        for wi in range(1, n_w):
            acc = np.float32(acc + p_loc[x + flank_min + wi - 1])
            S_w[wi, x] = acc

    for wi in range(n_w):
        inv_2w[wi] = 1.0 / np.float64(2 * (flank_min + wi))

    s_len = M_loc + flank_max - flank_min
    # Initialize exact float32 left-to-right negative interior sum at fp_min
    for idx in range(s_len):
        s = flank_min + idx
        acc = np.float32(0.0)
        for j in range(fp_min):
            acc = np.float32(acc + n_loc[s + j])
        F_sum[idx] = acc

    for fp_w in range(fp_min, fp_max + 1):
        if fp_w > fp_min:
            fm1 = fp_w - 1
            for idx in range(s_len):
                F_sum[idx] = np.float32(F_sum[idx] + n_loc[flank_min + idx + fm1])

        pad = fp_w - 1
        n_ext = s_len + 2 * pad
        for k in range(pad):
            X[k] = np.float32(0.0)
            X[pad + s_len + k] = np.float32(0.0)

        inv_fp = 1.0 / np.float64(fp_w)
        # Fast interior where all flank_w in [flank_min, flank_max] are valid:
        # w_lo = flank_min iff s - M_loc + 1 <= flank_min <=> idx <= M_loc - 1
        # w_hi = flank_max iff s >= flank_max <=> idx >= flank_max - flank_min
        mid_lo = flank_max - flank_min
        if mid_lo > s_len:
            mid_lo = s_len
        mid_hi = M_loc if M_loc < s_len else s_len

        for idx in range(s_len):
            s = flank_min + idx
            e = s + fp_w
            fp_mean = np.float32(np.float64(F_sum[idx]) * inv_fp)
            best_flank = 0.0
            if idx >= mid_lo and idx < mid_hi:
                for wi in range(n_w):
                    w = flank_min + wi
                    flank_mean = np.float64(np.float32(S_w[wi, s - w] + S_w[wi, e])) * inv_2w[wi]
                    if flank_mean > best_flank:
                        best_flank = flank_mean
            else:
                w_lo = flank_min
                if s - M_loc + 1 > w_lo:
                    w_lo = s - M_loc + 1
                w_hi = flank_max
                if s < w_hi:
                    w_hi = s
                for w in range(w_lo, w_hi + 1):
                    wi = w - flank_min
                    flank_mean = np.float64(np.float32(S_w[wi, s - w] + S_w[wi, e])) * inv_2w[wi]
                    if flank_mean > best_flank:
                        best_flank = flank_mean

            X[pad + idx] = np.float32(np.float32(best_flank) - fp_mean)

        _vanherk_pref_suff(X, n_ext, fp_w, pref, suff)
        out_len = s_len + pad
        for t in range(out_len):
            a_val = suff[t]
            b_val = pref[t + pad]
            mval = a_val if a_val > b_val else b_val
            pos = flank_min + t
            if mval > scores32[pos]:
                scores32[pos] = mval

@numba.njit(cache=use_cache, boundscheck=False, error_model="numpy")
def _run_slab(arr, flank_min, flank_max, fp_min, fp_max, p_out_lo, p_out_hi, scores):
    L = arr.shape[0]
    W_tot = 2 * flank_max + fp_max
    M = L - W_tot
    if M <= 0 or flank_min > flank_max or fp_min > fp_max or p_out_lo >= p_out_hi:
        return np.int32(0)

    slab_i_lo = p_out_lo - fp_max + 1 - flank_max
    if slab_i_lo < 0:
        slab_i_lo = 0
    slab_i_end = p_out_hi - flank_min
    if slab_i_end > M:
        slab_i_end = M
    if slab_i_lo >= slab_i_end:
        return np.int32(0)

    CHUNK = 4096
    slab_m = slab_i_end - slab_i_lo
    max_m_loc = CHUNK if CHUNK < slab_m else slab_m
    max_l_loc = max_m_loc + W_tot
    max_s_len = max_m_loc + flank_max - flank_min
    max_buf = max_s_len + 2 * fp_max
    if max_m_loc + 2 * fp_max > max_buf:
        max_buf = max_m_loc + 2 * fp_max
    max_s_ext = max_l_loc - flank_max + (fp_max - fp_min)
    if max_s_ext > max_buf:
        max_buf = max_s_ext

    p_loc = np.empty(max_l_loc, dtype=np.float32)
    S = np.empty(max_s_ext, dtype=np.float32)
    S_maxD = np.empty(max_l_loc, dtype=np.float32)
    buf = np.empty(max_buf, dtype=np.float32)
    pref = np.empty(max_buf, dtype=np.float32)
    suff = np.empty(max_buf, dtype=np.float32)
    scores64 = np.empty(max_l_loc, dtype=np.float64)
    signed_ready = False
    n_loc = np.empty(1, dtype=np.float32)
    S_w = np.empty((1, 1), dtype=np.float32)
    inv_2w = np.empty(1, dtype=np.float64)
    F_sum = np.empty(1, dtype=np.float32)
    scores32 = np.empty(1, dtype=np.float32)

    max_k = slab_i_end - 1 + W_tot
    i_cur = slab_i_lo
    k_scan = slab_i_lo
    while i_cur < slab_i_end:
        if k_scan < i_cur:
            k_scan = i_cur
        while k_scan < max_k:
            v0 = arr[k_scan]
            if v0 != 0.0:
                v32 = np.float32(v0)
                if v32 > np.float32(0.0) or v32 < np.float32(0.0):
                    if math.isinf(v32):
                        return np.int32(1)
                    break
            k_scan += 1
        if k_scan >= max_k:
            break

        i_lo = k_scan - W_tot + 1
        if i_lo < i_cur:
            i_lo = i_cur
        if i_lo >= slab_i_end:
            break

        i_limit = i_lo + CHUNK
        if i_limit > slab_i_end:
            i_limit = slab_i_end

        last_nz = k_scan
        k = k_scan + 1
        k_cap = i_limit - 1 + W_tot
        gap_hit = False
        while k < k_cap:
            v0 = arr[k]
            if v0 != 0.0:
                v32 = np.float32(v0)
                if v32 > np.float32(0.0) or v32 < np.float32(0.0):
                    if math.isinf(v32):
                        return np.int32(1)
                    last_nz = k
            if k - last_nz >= W_tot:
                gap_hit = True
                break
            k += 1

        i_hi = last_nz
        if i_hi >= i_limit:
            i_hi = i_limit - 1

        M_loc = i_hi - i_lo + 1
        L_loc = M_loc + W_tot

        has_neg = False
        pos_cnt = 0
        first_pos_idx = L_loc
        last_pos_idx = 0
        last_pos_val = np.float32(0.0)
        for idx in range(L_loc):
            v = np.float32(arr[i_lo + idx])
            if math.isinf(v):
                return np.int32(1)
            if v > np.float32(0.0):
                p_loc[idx] = v
                if pos_cnt == 0:
                    first_pos_idx = idx
                pos_cnt += 1
                last_pos_idx = idx
                last_pos_val = v
            else:
                p_loc[idx] = np.float32(0.0)
                if v < np.float32(0.0):
                    has_neg = True

        pos_loc_lo = flank_min
        if p_out_lo - i_lo > pos_loc_lo:
            pos_loc_lo = p_out_lo - i_lo
        pos_loc_end = M_loc + flank_max + fp_max - 1
        if p_out_hi - i_lo < pos_loc_end:
            pos_loc_end = p_out_hi - i_lo

        if not has_neg:
            if pos_cnt == 1:
                _single_spike_chunk(
                    last_pos_idx, last_pos_val, M_loc,
                    flank_min, flank_max, fp_min, fp_max,
                    i_lo, p_out_lo, p_out_hi, scores,
                )
            else:
                _nonneg_chunk_core(
                    p_loc, M_loc, L_loc, pos_cnt, first_pos_idx, last_pos_idx,
                    flank_min, flank_max, fp_min, fp_max,
                    S, S_maxD, buf, pref, suff, scores64,
                )
                for pos_loc in range(pos_loc_lo, pos_loc_end):
                    val = np.float64(np.float32(scores64[pos_loc]))
                    pos = i_lo + pos_loc
                    if val > scores[pos]:
                        scores[pos] = val
        else:
            if not signed_ready:
                n_w_alloc = flank_max - flank_min + 1
                n_loc = np.empty(max_l_loc, dtype=np.float32)
                S_w = np.empty((n_w_alloc, max_l_loc - flank_max), dtype=np.float32)
                inv_2w = np.empty(n_w_alloc, dtype=np.float64)
                F_sum = np.empty(max_s_len, dtype=np.float32)
                scores32 = np.empty(max_l_loc, dtype=np.float32)
                signed_ready = True
            for idx in range(L_loc):
                v = np.float32(arr[i_lo + idx])
                n_loc[idx] = v if v < np.float32(0.0) else np.float32(0.0)
            _signed_chunk_core(
                p_loc, n_loc, M_loc, L_loc, flank_min, flank_max, fp_min, fp_max,
                S_w, inv_2w, F_sum, buf, pref, suff, scores32,
            )
            for pos_loc in range(pos_loc_lo, pos_loc_end):
                val = np.float64(scores32[pos_loc])
                pos = i_lo + pos_loc
                if val > scores[pos]:
                    scores[pos] = val

        i_cur = i_hi + 1
        if gap_hit:
            k_scan = k + 1
        else:
            k_scan = i_cur

    return np.int32(0)

@numba.njit(sig_ser, cache=use_cache, boundscheck=False, error_model="numpy")
def _tobias_footprint_kernel(arr, flank_min, flank_max, fp_min, fp_max, scores):
    L = arr.shape[0]
    M = L - 2 * flank_max - fp_max
    if M <= 0 or flank_min > flank_max or fp_min > fp_max:
        return np.int32(0)
    pos_end = M + flank_max + fp_max - 1
    if pos_end > L:
        pos_end = L
    return _run_slab(arr, flank_min, flank_max, fp_min, fp_max, flank_min, pos_end, scores)

@numba.njit(sig_par, cache=use_cache, parallel=True, boundscheck=False, error_model="numpy")
def _tobias_footprint_parallel(arr, flank_min, flank_max, fp_min, fp_max, n_slabs, scores):
    L = arr.shape[0]
    M = L - 2 * flank_max - fp_max
    if M <= 0 or flank_min > flank_max or fp_min > fp_max:
        return np.int32(0)
    pos_begin = flank_min
    pos_end = M + flank_max + fp_max - 1
    if pos_end > L:
        pos_end = L
    total_pos = pos_end - pos_begin
    if total_pos <= 0:
        return np.int32(0)
    err_flags = np.zeros(n_slabs, dtype=np.int32)
    for s_idx in numba.prange(n_slabs):
        p0 = pos_begin + (total_pos * s_idx) // n_slabs
        p1 = pos_begin + (total_pos * (s_idx + 1)) // n_slabs
        if p0 < p1:
            err_flags[s_idx] = _run_slab(
                arr, flank_min, flank_max, fp_min, fp_max, p0, p1, scores
            )
    for s_idx in range(n_slabs):
        if err_flags[s_idx] != 0:
            return np.int32(1)
    return np.int32(0)
