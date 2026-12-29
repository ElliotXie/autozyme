"""Accelerated cooler.balance_cooler (single-pass compact CSR + parallel Numba ICE)."""
from __future__ import annotations

import builtins
from contextlib import contextmanager, nullcontext
import json
import logging
import math
from multiprocessing import Pool
import os
from pathlib import Path
import sys
import threading
import time
import types
import warnings

import numpy as np

from autozyme._core import register_patch

_original = None
_DEFAULT_MAX_INMEM_NNZ = 60_000_000
_PARALLEL_MIN_NNZ = 32_768
_NUMBA_KERNELS = None
_NUMBA_FAILED = False
_NUMBA_FAIL_REASON: str | None = None
_PAR_LOCK = threading.Lock()
_PAR_INIT_PID: int | None = None
_PARENT_HAD_OMP = False
_FORKED_AFTER_OMP = False


def _numba_layer_is_omp() -> bool:
    nb = sys.modules.get("numba")
    if nb is None:
        return False
    try:
        return nb.threading_layer() == "omp"
    except Exception:
        return False


def _linux_proc_threads() -> int | None:
    if sys.platform != "linux":
        return None
    try:
        with open("/proc/self/status", "r", encoding="ascii", errors="ignore") as fh:
            for line in fh:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except Exception:
        return None
    return None


def _is_forked_after_omp(cur_pid: int) -> bool:
    """Return True if entering a Numba parallel=True region risks GNU OpenMP post-fork abort.

    Handles three cases:
    1. Pre-fork hook saw GNU OpenMP active before fork() (autozyme.cooler imported before fork).
    2. This patch itself ran parallel=True in a parent PID under GNU OpenMP.
    3. Late activation inside a forked worker after unrelated parent code started GNU OpenMP
       (detected via multiprocessing parent PID or missing libgomp C worker threads on Linux).
    """
    if _FORKED_AFTER_OMP:
        return True
    if not _numba_layer_is_omp():
        return False
    if _PAR_INIT_PID is not None and _PAR_INIT_PID != cur_pid:
        return True
    if sys.platform == "linux" and _PAR_INIT_PID != cur_pid:
        mp = sys.modules.get("multiprocessing")
        if mp is not None:
            try:
                if getattr(mp.current_process(), "_parent_pid", None) is not None:
                    return True
            except Exception:
                pass
        pt = _linux_proc_threads()
        if pt is not None and pt <= threading.active_count():
            return True
    return False


def _on_before_fork() -> None:
    global _PARENT_HAD_OMP
    if _PARENT_HAD_OMP:
        return
    if _numba_layer_is_omp():
        _PARENT_HAD_OMP = True


def _on_after_fork_child() -> None:
    global _FORKED_AFTER_OMP
    if _PARENT_HAD_OMP:
        _FORKED_AFTER_OMP = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_on_before_fork, after_in_child=_on_after_fork_child)


def _native_disabled() -> bool:
    return os.environ.get("AUTOZYME_DISABLE_NATIVE", "").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )


def _max_inmem_nnz() -> int:
    raw = os.environ.get("AUTOZYME_COOLER_MAX_NNZ", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return _DEFAULT_MAX_INMEM_NNZ


@contextmanager
def _subprofile(name: str):
    if os.environ.get("ZYME_PROFILE", ""):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            print(f"[subprofile] {name}: {dt:.4f}s", flush=True, file=sys.stderr)
    else:
        yield


def _detect_workers(map_fn) -> tuple[bool, int]:
    """Recognize standard serial / pool mappers and extract requested worker count.

    Returns (is_standard_mapper, n_workers). Unknown custom map callables return
    (False, 1) so the caller can safely delegate to upstream.
    """
    if map_fn is builtins.map:
        raw = os.environ.get("AUTOZYME_THREADS", "").strip()
        if raw:
            try:
                return True, max(1, int(raw))
            except ValueError:
                pass
        return True, 1
    if isinstance(map_fn, types.MethodType):
        owner = map_fn.__self__
        name = map_fn.__name__
        if name in ("map", "imap", "imap_unordered"):
            if hasattr(owner, "_processes") and isinstance(owner._processes, int):
                return True, max(1, int(owner._processes))
            if hasattr(owner, "nproc") and isinstance(owner.nproc, int):
                return True, max(1, int(owner.nproc))
            if hasattr(owner, "_max_workers") and isinstance(owner._max_workers, int):
                return True, max(1, int(owner._max_workers))
    return False, 1


def _make_row_splits(indptr: np.ndarray, n_threads: int) -> tuple[np.ndarray, np.ndarray]:
    """Partition CSR rows into n_threads pixel-balanced bands and record bin owners."""
    n_bins = len(indptr) - 1
    nnz = int(indptr[-1])
    splits = np.empty(n_threads + 1, dtype=np.int64)
    splits[0] = 0
    splits[n_threads] = n_bins
    for t in range(1, n_threads):
        target = (nnz * t) // n_threads
        pos = int(np.searchsorted(indptr, target))
        if pos > n_bins:
            pos = n_bins
        if pos < splits[t - 1]:
            pos = int(splits[t - 1])
        splits[t] = pos
    owner = np.empty(n_bins, dtype=np.int32)
    for t in range(n_threads):
        r0 = int(splits[t])
        r1 = int(splits[t + 1])
        if r1 > r0:
            owner[r0:r1] = t
    return splits, owner


def _compile_numba_kernels(use_cache: bool):
    from numba import njit, prange

    @njit(cache=use_cache, fastmath=False, boundscheck=False)
    def _prefilter_marginals_csr(
        bin1_offset,
        bin2,
        count,
        chrom_of_bin,
        mids2,
        cis_only,
        trans_only,
        n_diags,
        two_dist,
        need_nnz,
    ):
        n_bins = bin1_offset.shape[0] - 1
        marg_nnz = np.zeros(n_bins, dtype=np.float64)
        marg_cnt = np.zeros(n_bins, dtype=np.float64)
        kept = 0
        min_c = np.inf
        max_c = -np.inf
        use_dist = two_dist > 0
        use_diags = n_diags > 0

        for i in range(n_bins):
            p0 = bin1_offset[i]
            p1 = bin1_offset[i + 1]
            if p0 == p1:
                continue
            ci = chrom_of_bin[i]
            mi = mids2[i] if use_dist else 0
            r_nnz = 0.0
            r_cnt = 0.0
            for p in range(p0, p1):
                c = float(count[p])
                if c == 0.0:
                    continue
                j = bin2[p]
                same_c = ci == chrom_of_bin[j]
                if cis_only and not same_c:
                    continue
                if trans_only and same_c:
                    continue
                if same_c:
                    if use_diags:
                        diff = j - i
                        if diff < 0:
                            diff = -diff
                        if diff < n_diags:
                            continue
                    if use_dist:
                        dd = mids2[j] - mi
                        if dd < 0:
                            dd = -dd
                        if dd < two_dist:
                            continue
                kept += 1
                if c < min_c:
                    min_c = c
                if c > max_c:
                    max_c = c
                if j != i:
                    if need_nnz:
                        r_nnz += 1.0
                        marg_nnz[j] += 1.0
                    r_cnt += c
                    marg_cnt[j] += c
                else:
                    if need_nnz:
                        marg_nnz[i] += 1.0
                    marg_cnt[i] += c
            if need_nnz:
                marg_nnz[i] += r_nnz
            marg_cnt[i] += r_cnt

        return marg_nnz, marg_cnt, kept, min_c, max_c

    @njit(cache=use_cache, fastmath=False, boundscheck=False)
    def _compact_active_csr(
        bin1_offset,
        bin2,
        count,
        chrom_of_bin,
        mids2,
        bias,
        cis_only,
        trans_only,
        n_diags,
        two_dist,
        col_out,
        cnt_out,
    ):
        n_bins = bin1_offset.shape[0] - 1
        indptr = np.empty(n_bins + 1, dtype=np.int64)
        pos = 0
        use_dist = two_dist > 0
        use_diags = n_diags > 0

        for i in range(n_bins):
            indptr[i] = pos
            if bias[i] == 0.0:
                continue
            p0 = bin1_offset[i]
            p1 = bin1_offset[i + 1]
            if p0 == p1:
                continue
            ci = chrom_of_bin[i]
            mi = mids2[i] if use_dist else 0
            for p in range(p0, p1):
                c = count[p]
                if c == 0:
                    continue
                j = bin2[p]
                if bias[j] == 0.0:
                    continue
                same_c = ci == chrom_of_bin[j]
                if cis_only and not same_c:
                    continue
                if trans_only and same_c:
                    continue
                if same_c:
                    if use_diags:
                        diff = j - i
                        if diff < 0:
                            diff = -diff
                        if diff < n_diags:
                            continue
                    if use_dist:
                        dd = mids2[j] - mi
                        if dd < 0:
                            dd = -dd
                        if dd < two_dist:
                            continue
                col_out[pos] = j
                cnt_out[pos] = c
                pos += 1
        indptr[n_bins] = pos
        return indptr, pos

    @njit(cache=use_cache, fastmath=False, boundscheck=False)
    def _weighted_marginals_csr(indptr, col_idx, counts, bias, has_diag):
        n_bins = bias.shape[0]
        marg = np.zeros(n_bins, dtype=np.float64)
        if has_diag:
            for i in range(n_bins):
                bi = bias[i]
                if bi == 0.0:
                    continue
                rsum = 0.0
                for p in range(indptr[i], indptr[i + 1]):
                    j = int(col_idx[p])
                    w = bi * bias[j] * float(counts[p])
                    if j != i:
                        rsum += w
                        marg[j] += w
                    else:
                        marg[i] += w
                marg[i] += rsum
        else:
            for i in range(n_bins):
                bi = bias[i]
                if bi == 0.0:
                    continue
                rsum = 0.0
                for p in range(indptr[i], indptr[i + 1]):
                    j = int(col_idx[p])
                    w = bi * bias[j] * float(counts[p])
                    rsum += w
                    marg[j] += w
                marg[i] += rsum
        return marg

    @njit(cache=use_cache, fastmath=False, boundscheck=False, error_model="numpy")
    def _ice_csr_serial(
        indptr,
        col_idx,
        counts,
        bias,
        groups,
        n_groups,
        has_diag,
        has_target,
        target,
        tol,
        max_iters,
    ):
        n_bins = bias.shape[0]
        scale = np.full(n_groups, np.nan, dtype=np.float64)
        var = np.full(n_groups, np.nan, dtype=np.float64)
        active = np.ones(n_groups, dtype=np.bool_)
        last_marg = np.full(n_bins, np.nan, dtype=np.float64)
        marg = np.empty(n_bins, dtype=np.float64)
        hit_limit = True

        if n_groups == 1:
            for _it in range(max_iters):
                for k in range(n_bins):
                    marg[k] = 0.0

                if has_diag:
                    for i in range(n_bins):
                        bi = bias[i]
                        if bi == 0.0:
                            continue
                        rsum = 0.0
                        p0 = indptr[i]
                        p1 = indptr[i + 1]
                        for p in range(p0, p1):
                            j = int(col_idx[p])
                            w = bi * bias[j] * float(counts[p])
                            if j != i:
                                rsum += w
                                marg[j] += w
                            else:
                                marg[i] += w
                        marg[i] += rsum
                else:
                    for i in range(n_bins):
                        bi = bias[i]
                        if bi == 0.0:
                            continue
                        rsum = 0.0
                        p0 = indptr[i]
                        p1 = indptr[i + 1]
                        for p in range(p0, p1):
                            j = int(col_idx[p])
                            w = bi * bias[j] * float(counts[p])
                            rsum += w
                            marg[j] += w
                        marg[i] += rsum

                if has_target:
                    for i in range(n_bins):
                        marg[i] /= target[i]

                s = 0.0
                cnt = 0
                for i in range(n_bins):
                    mi = marg[i]
                    last_marg[i] = mi
                    if mi != 0.0:
                        s += mi
                        cnt += 1

                if cnt == 0:
                    active[0] = False
                    hit_limit = False
                    break

                mean0 = s / cnt
                ss = 0.0
                for i in range(n_bins):
                    mi = marg[i]
                    if mi != 0.0:
                        d = mi - mean0
                        ss += d * d
                v0 = ss / cnt
                scale[0] = mean0
                var[0] = v0

                for i in range(n_bins):
                    mi = marg[i]
                    if mi != 0.0:
                        f = mi / mean0
                        if f != 0.0:
                            bias[i] /= f

                if v0 < tol:
                    active[0] = False
                    hit_limit = False
                    break
        else:
            g_cnt = np.empty(n_groups, dtype=np.int64)
            g_sum = np.empty(n_groups, dtype=np.float64)
            g_mean = np.empty(n_groups, dtype=np.float64)
            g_var = np.empty(n_groups, dtype=np.float64)

            for _it in range(max_iters):
                for k in range(n_bins):
                    marg[k] = 0.0

                if has_diag:
                    for i in range(n_bins):
                        bi = bias[i]
                        if bi == 0.0:
                            continue
                        rsum = 0.0
                        p0 = indptr[i]
                        p1 = indptr[i + 1]
                        for p in range(p0, p1):
                            j = int(col_idx[p])
                            w = bi * bias[j] * float(counts[p])
                            if j != i:
                                rsum += w
                                marg[j] += w
                            else:
                                marg[i] += w
                        marg[i] += rsum
                else:
                    for i in range(n_bins):
                        bi = bias[i]
                        if bi == 0.0:
                            continue
                        rsum = 0.0
                        p0 = indptr[i]
                        p1 = indptr[i + 1]
                        for p in range(p0, p1):
                            j = int(col_idx[p])
                            w = bi * bias[j] * float(counts[p])
                            rsum += w
                            marg[j] += w
                        marg[i] += rsum

                if has_target:
                    for i in range(n_bins):
                        marg[i] /= target[i]

                for g in range(n_groups):
                    g_cnt[g] = 0
                    g_sum[g] = 0.0

                for i in range(n_bins):
                    g = groups[i]
                    if active[g]:
                        mi = marg[i]
                        last_marg[i] = mi
                        if mi != 0.0:
                            g_cnt[g] += 1
                            g_sum[g] += mi

                any_active = False
                for g in range(n_groups):
                    if active[g]:
                        if g_cnt[g] > 0:
                            g_mean[g] = g_sum[g] / g_cnt[g]
                            g_var[g] = 0.0
                            any_active = True
                        else:
                            active[g] = False
                            g_mean[g] = np.nan
                            g_var[g] = np.nan

                if not any_active:
                    hit_limit = False
                    break

                for i in range(n_bins):
                    g = groups[i]
                    if active[g]:
                        mi = marg[i]
                        if mi != 0.0:
                            d = mi - g_mean[g]
                            g_var[g] += d * d

                for g in range(n_groups):
                    if active[g]:
                        gv = g_var[g] / g_cnt[g]
                        g_var[g] = gv
                        scale[g] = g_mean[g]
                        var[g] = gv

                for i in range(n_bins):
                    g = groups[i]
                    if active[g]:
                        mi = marg[i]
                        if mi != 0.0:
                            f = mi / g_mean[g]
                            if f != 0.0:
                                bias[i] /= f

                still_active = False
                for g in range(n_groups):
                    if active[g]:
                        if g_var[g] < tol:
                            active[g] = False
                        else:
                            still_active = True
                if not still_active:
                    hit_limit = False
                    break

        for i in range(n_bins):
            if last_marg[i] == 0.0:
                bias[i] = 0.0
            if bias[i] == 0.0:
                bias[i] = np.nan

        return scale, var, active, hit_limit

    @njit(cache=use_cache, parallel=True, fastmath=False, boundscheck=False, error_model="numpy")
    def _ice_csr_parallel(
        indptr,
        col_idx,
        counts,
        bias,
        groups,
        n_groups,
        has_diag,
        has_target,
        target,
        row_splits,
        owner_of_bin,
        n_threads,
        tol,
        max_iters,
    ):
        n_bins = bias.shape[0]
        scale = np.full(n_groups, np.nan, dtype=np.float64)
        var = np.full(n_groups, np.nan, dtype=np.float64)
        active = np.ones(n_groups, dtype=np.bool_)
        last_marg = np.full(n_bins, np.nan, dtype=np.float64)
        marg = np.empty(n_bins, dtype=np.float64)
        hit_limit = True

        # Build strictly off-diagonal CSC once so every bin i pulls its
        # exact ascending-row column sum + ascending-col row sum with zero
        # scatter writes and 0-ULP bit-exact parity across all thread counts.
        csc_indptr = np.zeros(n_bins + 1, dtype=np.int64)
        if has_diag:
            for i in range(n_bins):
                for p in range(indptr[i], indptr[i + 1]):
                    j = int(col_idx[p])
                    if j != i:
                        csc_indptr[j + 1] += 1
        else:
            for p in range(counts.shape[0]):
                csc_indptr[int(col_idx[p]) + 1] += 1
        for j in range(n_bins):
            csc_indptr[j + 1] += csc_indptr[j]
        nnz_csc = csc_indptr[n_bins]
        csc_row_idx = np.empty(nnz_csc, dtype=col_idx.dtype)
        csc_counts = np.empty(nnz_csc, dtype=counts.dtype)
        cursor = csc_indptr[:-1].copy()
        if has_diag:
            for i in range(n_bins):
                for p in range(indptr[i], indptr[i + 1]):
                    j = int(col_idx[p])
                    if j != i:
                        q = cursor[j]
                        csc_row_idx[q] = i
                        csc_counts[q] = counts[p]
                        cursor[j] = q + 1
        else:
            for i in range(n_bins):
                for p in range(indptr[i], indptr[i + 1]):
                    j = int(col_idx[p])
                    q = cursor[j]
                    csc_row_idx[q] = i
                    csc_counts[q] = counts[p]
                    cursor[j] = q + 1

        # Partition bins by total CSR+CSC degree for balanced parallel load.
        bin_splits = np.empty(n_threads + 1, dtype=np.int64)
        bin_splits[0] = 0
        bin_splits[n_threads] = n_bins
        total_work = indptr[n_bins] + nnz_csc + n_bins
        if n_threads > 1 and total_work > 0:
            cum = 0
            cur_t = 1
            next_target = (total_work * cur_t) // n_threads
            for i in range(n_bins):
                cum += (indptr[i + 1] - indptr[i]) + (csc_indptr[i + 1] - csc_indptr[i]) + 1
                while cur_t < n_threads and cum >= next_target:
                    bin_splits[cur_t] = i + 1
                    cur_t += 1
                    next_target = (total_work * cur_t) // n_threads
            while cur_t < n_threads:
                bin_splits[cur_t] = n_bins
                cur_t += 1

        if n_groups == 1:
            for _it in range(max_iters):
                if has_diag:
                    for t in prange(n_threads):
                        r0 = bin_splits[t]
                        r1 = bin_splits[t + 1]
                        for i in range(r0, r1):
                            bi = bias[i]
                            if bi == 0.0:
                                marg[i] = 0.0
                                continue
                            msum = 0.0
                            for q in range(csc_indptr[i], csc_indptr[i + 1]):
                                r = int(csc_row_idx[q])
                                msum += bias[r] * bi * float(csc_counts[q])
                            rsum = 0.0
                            for p in range(indptr[i], indptr[i + 1]):
                                j = int(col_idx[p])
                                w = bi * bias[j] * float(counts[p])
                                if j != i:
                                    rsum += w
                                else:
                                    msum += w
                            marg[i] = msum + rsum
                else:
                    for t in prange(n_threads):
                        r0 = bin_splits[t]
                        r1 = bin_splits[t + 1]
                        for i in range(r0, r1):
                            bi = bias[i]
                            if bi == 0.0:
                                marg[i] = 0.0
                                continue
                            msum = 0.0
                            for q in range(csc_indptr[i], csc_indptr[i + 1]):
                                r = int(csc_row_idx[q])
                                msum += bias[r] * bi * float(csc_counts[q])
                            rsum = 0.0
                            for p in range(indptr[i], indptr[i + 1]):
                                j = int(col_idx[p])
                                rsum += bi * bias[j] * float(counts[p])
                            marg[i] = msum + rsum

                if has_target:
                    for i in range(n_bins):
                        marg[i] /= target[i]

                s = 0.0
                cnt = 0
                for i in range(n_bins):
                    mi = marg[i]
                    last_marg[i] = mi
                    if mi != 0.0:
                        s += mi
                        cnt += 1

                if cnt == 0:
                    active[0] = False
                    hit_limit = False
                    break

                mean0 = s / cnt
                ss = 0.0
                for i in range(n_bins):
                    mi = marg[i]
                    if mi != 0.0:
                        d = mi - mean0
                        ss += d * d
                v0 = ss / cnt
                scale[0] = mean0
                var[0] = v0

                for i in range(n_bins):
                    mi = marg[i]
                    if mi != 0.0:
                        f = mi / mean0
                        if f != 0.0:
                            bias[i] /= f

                if v0 < tol:
                    active[0] = False
                    hit_limit = False
                    break
        else:
            g_cnt = np.empty(n_groups, dtype=np.int64)
            g_sum = np.empty(n_groups, dtype=np.float64)
            g_mean = np.empty(n_groups, dtype=np.float64)
            g_var = np.empty(n_groups, dtype=np.float64)

            for _it in range(max_iters):
                if has_diag:
                    for t in prange(n_threads):
                        r0 = bin_splits[t]
                        r1 = bin_splits[t + 1]
                        for i in range(r0, r1):
                            bi = bias[i]
                            if bi == 0.0:
                                marg[i] = 0.0
                                continue
                            msum = 0.0
                            for q in range(csc_indptr[i], csc_indptr[i + 1]):
                                r = int(csc_row_idx[q])
                                msum += bias[r] * bi * float(csc_counts[q])
                            rsum = 0.0
                            for p in range(indptr[i], indptr[i + 1]):
                                j = int(col_idx[p])
                                w = bi * bias[j] * float(counts[p])
                                if j != i:
                                    rsum += w
                                else:
                                    msum += w
                            marg[i] = msum + rsum
                else:
                    for t in prange(n_threads):
                        r0 = bin_splits[t]
                        r1 = bin_splits[t + 1]
                        for i in range(r0, r1):
                            bi = bias[i]
                            if bi == 0.0:
                                marg[i] = 0.0
                                continue
                            msum = 0.0
                            for q in range(csc_indptr[i], csc_indptr[i + 1]):
                                r = int(csc_row_idx[q])
                                msum += bias[r] * bi * float(csc_counts[q])
                            rsum = 0.0
                            for p in range(indptr[i], indptr[i + 1]):
                                j = int(col_idx[p])
                                rsum += bi * bias[j] * float(counts[p])
                            marg[i] = msum + rsum

                if has_target:
                    for i in range(n_bins):
                        marg[i] /= target[i]

                for g in range(n_groups):
                    g_cnt[g] = 0
                    g_sum[g] = 0.0

                for i in range(n_bins):
                    g = groups[i]
                    if active[g]:
                        mi = marg[i]
                        last_marg[i] = mi
                        if mi != 0.0:
                            g_cnt[g] += 1
                            g_sum[g] += mi

                any_active = False
                for g in range(n_groups):
                    if active[g]:
                        if g_cnt[g] > 0:
                            g_mean[g] = g_sum[g] / g_cnt[g]
                            g_var[g] = 0.0
                            any_active = True
                        else:
                            active[g] = False
                            g_mean[g] = np.nan
                            g_var[g] = np.nan

                if not any_active:
                    hit_limit = False
                    break

                for i in range(n_bins):
                    g = groups[i]
                    if active[g]:
                        mi = marg[i]
                        if mi != 0.0:
                            d = mi - g_mean[g]
                            g_var[g] += d * d

                for g in range(n_groups):
                    if active[g]:
                        gv = g_var[g] / g_cnt[g]
                        g_var[g] = gv
                        scale[g] = g_mean[g]
                        var[g] = gv

                for i in range(n_bins):
                    g = groups[i]
                    if active[g]:
                        mi = marg[i]
                        if mi != 0.0:
                            f = mi / g_mean[g]
                            if f != 0.0:
                                bias[i] /= f

                still_active = False
                for g in range(n_groups):
                    if active[g]:
                        if g_var[g] < tol:
                            active[g] = False
                        else:
                            still_active = True
                if not still_active:
                    hit_limit = False
                    break

        for i in range(n_bins):
            if last_marg[i] == 0.0:
                bias[i] = 0.0
            if bias[i] == 0.0:
                bias[i] = np.nan

        return scale, var, active, hit_limit

    # Warm-compile the common (uint16 col, float32 count) specializations once.
    _ind = np.array([0, 1, 1], dtype=np.int64)
    _b2_i64 = np.array([1], dtype=np.int64)
    _c_i32 = np.array([1], dtype=np.int32)
    _ch = np.array([0, 0], dtype=np.int32)
    _m2 = np.empty(0, dtype=np.int64)
    _b = np.array([1.0, 1.0], dtype=np.float64)
    _g = np.array([0, 0], dtype=np.int64)
    _t = np.array([1.0, 1.0], dtype=np.float64)

    _prefilter_marginals_csr(_ind, _b2_i64, _c_i32, _ch, _m2, False, False, 0, 0, True)
    _col_u16 = np.array([1], dtype=np.uint16)
    _cnt_f32 = np.array([1.0], dtype=np.float32)
    _compact_active_csr(
        _ind, _b2_i64, _c_i32, _ch, _m2, _b, False, False, 0, 0, _col_u16, _cnt_f32
    )
    # Warm ONLY serial kernels at activation; never execute a parallel=True
    # Numba region inside _prepare() so Linux GNU OpenMP is not initialized
    # before a user's fork() / multiprocessing.Pool.
    _ice_csr_serial(_ind, _col_u16, _cnt_f32, _b.copy(), _g, 1, False, False, _t, 1e-5, 1)

    return {
        "prefilter_marginals_csr": _prefilter_marginals_csr,
        "compact_active_csr": _compact_active_csr,
        "weighted_marginals_csr": _weighted_marginals_csr,
        "ice_csr_serial": _ice_csr_serial,
        "ice_csr_parallel": _ice_csr_parallel,
    }


def _get_numba_kernels():
    """Compile (and disk-cache, with in-memory fallback on read-only dirs) Numba kernels."""
    global _NUMBA_KERNELS, _NUMBA_FAILED, _NUMBA_FAIL_REASON
    if _native_disabled():
        return None
    if _NUMBA_KERNELS is not None:
        return _NUMBA_KERNELS
    if _NUMBA_FAILED:
        return None
    last_exc: Exception | None = None
    for use_cache in (True, False):
        try:
            _NUMBA_KERNELS = _compile_numba_kernels(use_cache)
            return _NUMBA_KERNELS
        except Exception as exc:
            last_exc = exc
            if isinstance(exc, ImportError):
                break
    _NUMBA_FAILED = True
    _NUMBA_FAIL_REASON = f"{type(last_exc).__name__}: {last_exc}" if last_exc else None
    return None


def _prepare():
    global _original
    import cooler._balance as _cb

    _original = _cb.balance_cooler
    if not _native_disabled() and _get_numba_kernels() is None:
        detail = f" ({_NUMBA_FAIL_REASON})" if _NUMBA_FAIL_REASON else ""
        warnings.warn(
            f"autozyme.cooler: numba kernels unavailable{detail}; falling back to NumPy ICE path (~10x instead of ~60x).",
            RuntimeWarning,
            stacklevel=2,
        )
    return True


def _load_pixels_once(clr, n_bins: int, nnz: int, use_lock: bool, need_mids: bool):
    """Open the cooler HDF5 group once and read CSR offsets, bin2_id, and count."""
    from cooler.parallel import get_lock

    lock = get_lock() if use_lock else None
    try:
        if lock is not None:
            lock.acquire()
        with clr.open("r") as grp:
            idx_grp = grp["indexes"]
            chrom_offsets = np.asarray(idx_grp["chrom_offset"][:], dtype=np.int64)
            bin1_offset = None
            if "bin1_offset" in idx_grp:
                cand = np.asarray(idx_grp["bin1_offset"][:], dtype=np.int64)
                if (
                    cand.ndim == 1
                    and len(cand) == n_bins + 1
                    and cand[0] == 0
                    and cand[-1] == nnz
                    and bool(np.all(cand[1:] >= cand[:-1]))
                ):
                    bin1_offset = cand
            pix = grp["pixels"]
            bin1 = None if bin1_offset is not None else np.asarray(pix["bin1_id"][:])
            bin2 = np.asarray(pix["bin2_id"][:])
            count = np.asarray(pix["count"][:])
            mids2 = None
            if need_mids:
                mids2 = np.asarray(grp["bins/start"][:], dtype=np.int64) + np.asarray(
                    grp["bins/end"][:], dtype=np.int64
                )
    finally:
        if lock is not None:
            lock.release()
    return chrom_offsets, bin1_offset, bin1, bin2, count, mids2


def _marginalize_numpy(bin1, bin2, data, n_bins: int, has_diag: bool) -> np.ndarray:
    if len(data) == 0:
        return np.zeros(n_bins, dtype=np.float64)
    if has_diag:
        offdiag = bin1 != bin2
        return np.bincount(
            bin1[offdiag], weights=data[offdiag], minlength=n_bins
        ) + np.bincount(bin2, weights=data, minlength=n_bins)
    return np.bincount(bin1, weights=data, minlength=n_bins) + np.bincount(
        bin2, weights=data, minlength=n_bins
    )


def _iterate_numpy(
    bias: np.ndarray,
    groups: np.ndarray,
    bin1: np.ndarray,
    bin2: np.ndarray,
    count_f64: np.ndarray,
    has_diag: bool,
    tol: float,
    max_iters: int,
    rescale_marginals: bool,
    names=None,
    target: np.ndarray | None = None,
):
    """Portable NumPy fallback (bit-exact with upstream)."""
    from cooler._balance import ConvergenceWarning, logger

    n_bins = len(bias)
    n_groups = int(groups.max()) + 1 if n_bins else 0
    scale = np.full(n_groups, np.nan, dtype=np.float64)
    var = np.full(n_groups, np.nan, dtype=np.float64)
    active = np.ones(n_groups, dtype=bool)
    last_marg = np.full(n_bins, np.nan, dtype=np.float64)
    log_info = logger.isEnabledFor(logging.INFO)
    zeros_buf = np.zeros(n_bins, dtype=np.intp) if n_groups == 1 else None

    for i in range(max_iters):
        w = bias[bin1] * bias[bin2] * count_f64
        marg = _marginalize_numpy(bin1, bin2, w, n_bins, has_diag)
        if target is not None:
            marg = marg / target

        if n_groups == 1:
            last_marg[:] = marg
            nz = marg != 0
            n = int(np.count_nonzero(nz))
            if n == 0:
                active[0] = False
                break
            mnz = marg[nz]
            z = zeros_buf[:n]
            mean0 = float(np.bincount(z, weights=mnz, minlength=1)[0]) / n
            v0 = float(np.bincount(z, weights=(mnz - mean0) ** 2, minlength=1)[0]) / n
            scale[0] = mean0
            var[0] = v0
            factor = marg / mean0
            factor[factor == 0] = 1.0
            bias /= factor
            if log_info:
                logger.info(f"Iteration {i + 1}: variance of marginals {v0:.6g}")
            if v0 < tol:
                active[0] = False
                break
        else:
            sel = active[groups]
            last_marg[sel] = marg[sel]
            nz = sel & (marg != 0)
            g = groups[nz]
            n = np.bincount(g, minlength=n_groups)
            active &= n > 0
            if not active.any():
                break
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = np.bincount(g, weights=marg[nz], minlength=n_groups) / n
                dev = (marg[nz] - mean[g]) ** 2
                v = np.bincount(g, weights=dev, minlength=n_groups) / n
            scale[active] = mean[active]
            var[active] = v[active]
            sel = active[groups]
            factor = marg[sel] / mean[groups[sel]]
            factor[factor == 0] = 1.0
            bias[sel] /= factor
            if log_info:
                logger.info(
                    f"Iteration {i + 1}: {np.count_nonzero(v[active] >= tol)} of "
                    f"{n_groups} chromosomes left to converge, "
                    f"maximum variance of marginals {v[active].max():.6g}"
                )
            active &= ~(v < tol)
            if not active.any():
                break
    else:
        if n_groups == 1 or names is None:
            where = ""
        else:
            left = [str(name) for name in np.asarray(names)[active]]
            shown = ", ".join(left[:10]) + (", ..." if len(left) > 10 else "")
            where = f" on {len(left)} of {n_groups} chromosomes ({shown})"
        warnings.warn(
            f"Iteration limit reached without convergence{where}.",
            ConvergenceWarning,
            stacklevel=1,
        )

    bias[last_marg == 0] = 0.0
    bias[bias == 0] = np.nan
    if rescale_marginals:
        s = scale[groups]
        ok = np.isfinite(s)
        bias[ok] /= np.sqrt(s[ok])
    return scale, var


def _iterate_numba(
    kernels,
    bias: np.ndarray,
    groups: np.ndarray,
    indptr: np.ndarray,
    col_idx: np.ndarray,
    counts: np.ndarray,
    has_diag: bool,
    tol: float,
    max_iters: int,
    rescale_marginals: bool,
    n_workers: int = 1,
    names=None,
    target: np.ndarray | None = None,
):
    from cooler._balance import ConvergenceWarning

    n_bins = len(bias)
    n_groups = int(groups.max()) + 1 if n_bins else 0
    has_target = target is not None
    target_arr = (
        np.ascontiguousarray(target, dtype=np.float64)
        if has_target
        else np.empty(0, dtype=np.float64)
    )
    groups_i64 = np.ascontiguousarray(groups, dtype=np.int64)

    global _PAR_INIT_PID
    cur_pid = os.getpid()
    forked_after_omp = _is_forked_after_omp(cur_pid)
    use_par = (
        n_workers > 1
        and len(counts) >= _PARALLEL_MIN_NNZ
        and n_bins > 1
        and not forked_after_omp
    )
    if use_par:
        import numba

        max_nb = int(getattr(numba.config, "NUMBA_NUM_THREADS", n_workers))
        eff_threads = min(n_workers, max_nb, n_bins)
        if eff_threads > 1:
            row_splits, owner = _make_row_splits(indptr, eff_threads)
            with _PAR_LOCK:
                if _PAR_INIT_PID is None:
                    _PAR_INIT_PID = cur_pid
                prev_threads = numba.get_num_threads()
                try:
                    if prev_threads != eff_threads:
                        numba.set_num_threads(eff_threads)
                    scale, var, active, hit_limit = kernels["ice_csr_parallel"](
                        indptr,
                        col_idx,
                        counts,
                        bias,
                        groups_i64,
                        n_groups,
                        has_diag,
                        has_target,
                        target_arr,
                        row_splits,
                        owner,
                        eff_threads,
                        float(tol),
                        int(max_iters),
                    )
                finally:
                    if prev_threads != eff_threads:
                        numba.set_num_threads(prev_threads)
        else:
            use_par = False

    if not use_par:
        scale, var, active, hit_limit = kernels["ice_csr_serial"](
            indptr,
            col_idx,
            counts,
            bias,
            groups_i64,
            n_groups,
            has_diag,
            has_target,
            target_arr,
            float(tol),
            int(max_iters),
        )

    if hit_limit:
        if n_groups == 1 or names is None:
            where = ""
        else:
            left = [str(name) for name in np.asarray(names)[active]]
            shown = ", ".join(left[:10]) + (", ..." if len(left) > 10 else "")
            where = f" on {len(left)} of {n_groups} chromosomes ({shown})"
        warnings.warn(
            f"Iteration limit reached without convergence{where}.",
            ConvergenceWarning,
            stacklevel=1,
        )

    if rescale_marginals:
        s = scale[groups_i64]
        ok = np.isfinite(s)
        bias[ok] /= np.sqrt(s[ok])
    return scale, var


def _apply_bin_filters(bias, marg, marg_nnz, chrom_offsets, min_nnz, min_count, mad_max, blacklist):
    if min_nnz > 0:
        bias[marg_nnz < min_nnz] = 0.0
    if min_count:
        bias[marg < min_count] = 0.0
    if mad_max > 0:
        for lo, hi in zip(chrom_offsets[:-1], chrom_offsets[1:]):
            c_marg = marg[lo:hi]
            pos = c_marg > 0
            if pos.any():
                marg[lo:hi] /= np.median(c_marg[pos])
        pos_all = marg > 0
        if pos_all.any():
            log_nz = np.log(marg[pos_all])
            med = np.median(log_nz)
            dev = np.median(np.abs(log_nz - med))
            cutoff = np.exp(med - mad_max * dev)
            bias[marg < cutoff] = 0.0
    if blacklist is not None:
        bias[blacklist] = 0.0


def _choose_compact_cnt_dtype(orig_dtype, kept: int, min_c: float, max_c: float):
    """Choose lossless compact floating dtype (float32 exact for integers |c| <= 2^24)."""
    if kept == 0 or orig_dtype == np.float32:
        return np.float32
    if np.issubdtype(orig_dtype, np.integer):
        if min_c >= -16777216.0 and max_c <= 16777216.0:
            return np.float32
    return np.float64


def _balance(
    clr,
    *,
    cis_only=False,
    trans_only=False,
    ignore_diags=2,
    ignore_dist=None,
    mad_max=5,
    min_nnz=10,
    min_count=0,
    blacklist=None,
    rescale_marginals=True,
    x0=None,
    tol=1e-5,
    max_iters=200,
    chunksize=10_000_000,
    map=builtins.map,
    use_lock=False,
    store=False,
    store_name="weight",
):
    if clr.storage_mode != "symmetric-upper":
        raise ValueError(
            "Balancing requires a symmetric matrix in symmetric-upper storage, "
            f"but the cooler has '{clr.storage_mode}' storage."
        )

    info = clr.info
    nnz = int(info["nnz"])
    n_bins = int(info["nbins"])

    is_std_map, n_workers = _detect_workers(map)
    ignore_diags_ok = (
        ignore_diags is None
        or isinstance(ignore_diags, (bool, int, np.integer))
    )
    ignore_dist_ok = (
        ignore_dist is None
        or ignore_dist is False
        or (
            isinstance(ignore_dist, (int, float, np.number))
            and math.isfinite(float(ignore_dist))
            and float(2 * ignore_dist) == int(2 * ignore_dist)
        )
    )
    max_nnz = _max_inmem_nnz()
    if not is_std_map:
        warnings.warn(
            "autozyme.cooler: unsupported custom/wrapped `map` callable "
            "(accepted: builtin map or Pool/Executor .map/.imap/.imap_unordered); "
            "delegating to upstream cooler.balance_cooler.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif nnz > max_nnz:
        warnings.warn(
            f"autozyme.cooler: cooler has {nnz:,} pixels (> AUTOZYME_COOLER_MAX_NNZ={max_nnz:,}); "
            "delegating to upstream chunked cooler.balance_cooler.",
            RuntimeWarning,
            stacklevel=2,
        )
    if (
        not is_std_map
        or not ignore_diags_ok
        or not ignore_dist_ok
        or nnz == 0
        or n_bins == 0
        or nnz > max_nnz
    ):
        return _original(
            clr,
            cis_only=cis_only,
            trans_only=trans_only,
            ignore_diags=ignore_diags,
            ignore_dist=ignore_dist,
            mad_max=mad_max,
            min_nnz=min_nnz,
            min_count=min_count,
            blacklist=blacklist,
            rescale_marginals=rescale_marginals,
            x0=x0,
            tol=tol,
            max_iters=max_iters,
            chunksize=chunksize,
            map=map,
            use_lock=use_lock,
            store=store,
            store_name=store_name,
        )

    if x0 is not None:
        bias = np.array(x0, dtype=np.float64)
        if bias.shape != (n_bins,):
            raise ValueError(
                f"x0 has shape {bias.shape}, but the cooler has {n_bins} bins."
            )
        bias[np.isnan(bias)] = 0.0
    else:
        bias = np.ones(n_bins, dtype=np.float64)

    need_mids = bool(ignore_dist)
    with _subprofile("h5_load"):
        chrom_offsets, bin1_offset, bin1, bin2, count, mids2 = _load_pixels_once(
            clr, n_bins=n_bins, nnz=nnz, use_lock=use_lock, need_mids=need_mids
        )

    if count.dtype.kind == "f" and not bool(np.isfinite(count).all()):
        return _original(
            clr,
            cis_only=cis_only,
            trans_only=trans_only,
            ignore_diags=ignore_diags,
            ignore_dist=ignore_dist,
            mad_max=mad_max,
            min_nnz=min_nnz,
            min_count=min_count,
            blacklist=blacklist,
            rescale_marginals=rescale_marginals,
            x0=x0,
            tol=tol,
            max_iters=max_iters,
            chunksize=chunksize,
            map=map,
            use_lock=use_lock,
            store=store,
            store_name=store_name,
        )

    chrom_of_bin = np.repeat(
        np.arange(len(chrom_offsets) - 1, dtype=np.int32),
        np.diff(chrom_offsets),
    )
    n_diags = int(ignore_diags) if ignore_diags else 0
    if n_diags < 0:
        n_diags = 0
    two_dist = int(2 * ignore_dist) if ignore_dist else 0
    if two_dist < 0:
        two_dist = 0
    has_diag = (not trans_only) and (n_diags == 0)

    kernels = _get_numba_kernels()
    native_bo = "<" if sys.byteorder == "little" else ">"
    dtypes_numba_ok = (
        count.dtype.byteorder in ("=", "|", native_bo)
        and bin2.dtype.byteorder in ("=", "|", native_bo)
        and count.dtype.kind in ("i", "u", "f")
        and not (count.dtype.kind == "f" and count.dtype.itemsize < 4)
    )
    use_numba = (
        kernels is not None
        and dtypes_numba_ok
        and n_bins <= 2_147_483_647
        and not _native_disabled()
    )

    if use_numba and bin1_offset is not None:
        with _subprofile("prefilter_and_mask"):
            mids2_arr = (
                np.ascontiguousarray(mids2, dtype=np.int64)
                if mids2 is not None
                else np.empty(0, dtype=np.int64)
            )
            marg_nnz, marg, kept, min_c, max_c = kernels["prefilter_marginals_csr"](
                bin1_offset,
                bin2,
                count,
                chrom_of_bin,
                mids2_arr,
                bool(cis_only),
                bool(trans_only),
                n_diags,
                two_dist,
                bool(min_nnz > 0),
            )
            _apply_bin_filters(
                bias, marg, marg_nnz, chrom_offsets, min_nnz, min_count, mad_max, blacklist
            )
            with _subprofile("compact_csr"):
                col_dtype = np.uint16 if n_bins <= 65535 else np.int32
                cnt_dtype = _choose_compact_cnt_dtype(count.dtype, int(kept), min_c, max_c)
                col_buf = np.empty(int(kept), dtype=col_dtype)
                cnt_buf = np.empty(int(kept), dtype=cnt_dtype)
                indptr, pos = kernels["compact_active_csr"](
                    bin1_offset,
                    bin2,
                    count,
                    chrom_of_bin,
                    mids2_arr,
                    bias,
                    bool(cis_only),
                    bool(trans_only),
                    n_diags,
                    two_dist,
                    col_buf,
                    cnt_buf,
                )
                col_idx = col_buf[:pos]
                counts_act = cnt_buf[:pos]
            bin2 = None
            count = None
    else:
        with _subprofile("prefilter_and_mask"):
            if bin1 is None:
                bin1 = np.repeat(
                    np.arange(n_bins, dtype=np.intp), np.diff(bin1_offset)
                )
            elif bin1.dtype != np.intp:
                bin1 = bin1.astype(np.intp, copy=False)
            if bin2.dtype != np.intp:
                bin2 = bin2.astype(np.intp, copy=False)

            keep = count != 0
            if cis_only:
                keep &= chrom_of_bin[bin1] == chrom_of_bin[bin2]
            if trans_only:
                keep &= chrom_of_bin[bin1] != chrom_of_bin[bin2]
            if n_diags > 0:
                keep &= ~(
                    (np.abs(bin1 - bin2) < n_diags)
                    & (chrom_of_bin[bin1] == chrom_of_bin[bin2])
                )
            if two_dist > 0:
                keep &= ~(
                    (np.abs(mids2[bin2] - mids2[bin1]) < two_dist)
                    & (chrom_of_bin[bin1] == chrom_of_bin[bin2])
                )

            bin1 = bin1[keep]
            bin2 = bin2[keep]
            count = count[keep]

            marg_nnz = None
            if min_nnz > 0:
                ones = np.ones(len(count), dtype=np.float64)
                marg_nnz = _marginalize_numpy(bin1, bin2, ones, n_bins, has_diag)

            count_f64 = count.astype(np.float64, copy=False)
            marg = _marginalize_numpy(bin1, bin2, count_f64, n_bins, has_diag)

            _apply_bin_filters(
                bias, marg, marg_nnz, chrom_offsets, min_nnz, min_count, mad_max, blacklist
            )

            active_pix = (bias[bin1] != 0.0) & (bias[bin2] != 0.0)
            bin1 = bin1[active_pix]
            bin2 = bin2[active_pix]
            counts_act = np.ascontiguousarray(count_f64[active_pix], dtype=np.float64)

            if use_numba:
                row_cnt = np.bincount(bin1, minlength=n_bins)
                indptr = np.empty(n_bins + 1, dtype=np.int64)
                indptr[0] = 0
                np.cumsum(row_cnt, out=indptr[1:])
                col_idx = np.ascontiguousarray(bin2, dtype=np.int32)

    with _subprofile("ice_loop"):
        if cis_only:
            chroms = clr.chroms()["name"][:]
            groups = chrom_of_bin.astype(np.intp)
            if use_numba:
                scales, variances = _iterate_numba(
                    kernels,
                    bias,
                    groups,
                    indptr,
                    col_idx,
                    counts_act,
                    has_diag,
                    tol,
                    max_iters,
                    rescale_marginals,
                    n_workers=n_workers,
                    names=chroms,
                )
            else:
                scales, variances = _iterate_numpy(
                    bias,
                    groups,
                    bin1,
                    bin2,
                    counts_act,
                    has_diag,
                    tol,
                    max_iters,
                    rescale_marginals,
                    names=chroms,
                )
            empty = np.isnan(scales)
            if max_iters > 0 and not empty.all():
                variances[empty] = 0.0
            scale, var = scales, variances
        elif trans_only:
            if use_numba:
                valid = (
                    kernels["weighted_marginals_csr"](
                        indptr, col_idx, counts_act, bias, has_diag
                    )
                    != 0
                )
            else:
                w0 = bias[bin1] * bias[bin2] * counts_act
                valid = _marginalize_numpy(bin1, bin2, w0, n_bins, has_diag) != 0
            n_valid = np.bincount(
                chrom_of_bin[valid], minlength=len(chrom_offsets) - 1
            )
            target = 1.0 - n_valid[chrom_of_bin] / max(int(valid.sum()), 1)
            target[~valid | (target == 0)] = 1.0
            if 0 < np.count_nonzero(n_valid) < 3:
                warnings.warn(
                    "Trans-only balancing with fewer than three chromosomes doesn't "
                    "determine the relative scale of the chromosomes' weights.",
                    stacklevel=3,
                )
            groups = np.zeros(n_bins, dtype=np.intp)
            if use_numba:
                scale_arr, var_arr = _iterate_numba(
                    kernels,
                    bias,
                    groups,
                    indptr,
                    col_idx,
                    counts_act,
                    has_diag,
                    tol,
                    max_iters,
                    rescale_marginals,
                    n_workers=n_workers,
                    target=target,
                )
            else:
                scale_arr, var_arr = _iterate_numpy(
                    bias,
                    groups,
                    bin1,
                    bin2,
                    counts_act,
                    has_diag,
                    tol,
                    max_iters,
                    rescale_marginals,
                    target=target,
                )
            scale, var = scale_arr[0], var_arr[0]
        else:
            groups = np.zeros(n_bins, dtype=np.intp)
            if use_numba:
                scale_arr, var_arr = _iterate_numba(
                    kernels,
                    bias,
                    groups,
                    indptr,
                    col_idx,
                    counts_act,
                    has_diag,
                    tol,
                    max_iters,
                    rescale_marginals,
                    n_workers=n_workers,
                )
            else:
                scale_arr, var_arr = _iterate_numpy(
                    bias,
                    groups,
                    bin1,
                    bin2,
                    counts_act,
                    has_diag,
                    tol,
                    max_iters,
                    rescale_marginals,
                )
            scale, var = scale_arr[0], var_arr[0]

    stats = {
        "tol": tol,
        "min_nnz": min_nnz,
        "min_count": min_count,
        "mad_max": mad_max,
        "cis_only": cis_only,
        "trans_only": trans_only,
        "ignore_diags": ignore_diags,
        "scale": scale,
        "converged": var < tol,
        "var": var,
        "divisive_weights": False,
    }
    if ignore_dist:
        stats["ignore_dist"] = ignore_dist

    if store:
        from cooler.create._writer import _add_columns

        _add_columns(
            clr.uri,
            "bins",
            {store_name: bias},
            attrs={store_name: stats},
            replace=True,
            h5opts={"compression": "gzip", "compression_opts": 6},
        )

    return bias, stats


def _smoke_load(task_dir, tier="small", threads=1):
    import cooler
    import yaml

    root = Path(task_dir)
    entries = yaml.safe_load((root / "task.yaml").read_text(encoding="utf8"))["datasets"]
    row = next(item for item in entries if item["tier"] == tier)
    paths = json.loads(os.environ.get("ZYME_REMOTE_DATA_PATHS_JSON") or "{}")
    source = paths.get(tier) or paths.get(row["name"]) or root / row["path"]
    uri = f"{source}::/resolutions/{row['params']['resolution']}"
    eff_threads = int(os.environ.get("AUTOZYME_THREADS") or threads or 1)
    return {"clr": cooler.Cooler(uri), "threads": eff_threads}


def _smoke_call(ctx):
    import cooler

    threads = ctx["threads"]
    with (Pool(threads) if threads > 1 else nullcontext()) as pool:
        return cooler.balance_cooler(
            ctx["clr"],
            cis_only=False,
            map=pool.map if pool else builtins.map,
            store=False,
        )


def _smoke_save(result, out_dir, tier=None):
    bias, stats = result
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out_dir) / "balance.npz", bias=bias, **stats)


register_patch(
    name="cooler",
    targets=[
        ("cooler", "balance_cooler", _balance),
        ("cooler._balance", "balance_cooler", _balance),
    ],
    prepare=_prepare,
    tested_against="cooler 0.12.1",
    tested_upstream_versions={"cooler": ["0.12.1"]},
    smoke={"load": _smoke_load, "call": _smoke_call, "save": _smoke_save},
)
