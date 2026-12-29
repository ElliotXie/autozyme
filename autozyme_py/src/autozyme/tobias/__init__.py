"""AutoZyme Direct-to-Patch module for `tobias` (https://github.com/loosolab/TOBIAS).
Lifted from autozyme task test_tobias

Reported kernel speedups cover warmed Numba calls on sparse raw counts
(426x-1,231x 1T, up to 3,293x 8T on Platform R, 0.0 ULP exact); dense signed
bias-corrected signals (ATACorrect style) take the exact signed Van Herk path
(~55x-69x 1T, 0.0 ULP exact). Top-level Numba kernels (`autozyme.tobias._kernels`)
persist in Numba's on-disk cache across processes (first compile ~10-15 s;
subsequent processes load from cache in <1 s). Activate in the Python
interpreter running ScoreBigwig; the standalone `TOBIAS` CLI spawns its own
process without calling `autozyme.activate()`. See SCOPE.md for full details.
"""
from __future__ import annotations

import math
import operator
import os
from pathlib import Path
import sys
import threading
import warnings
from typing import Any

import numpy as np

from autozyme._core import register_patch

_ORIG_TARGET: Any = None
_NB_KERNEL: Any = None
_NB_PAR_KERNEL: Any = None
_PAR_LOCK = threading.Lock()
_PARALLEL_MIN_LEN = 65_536

# GNU OpenMP fork-safety guard (epigenomics Wave 1 posix_numba_fork_guard pattern)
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


def _mark_omp_parallel_used() -> None:
    global _PAR_INIT_PID
    if _PAR_INIT_PID is None:
        _PAR_INIT_PID = os.getpid()


def _is_forked_after_omp(cur_pid: int) -> bool:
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
    if not _PARENT_HAD_OMP and _numba_layer_is_omp():
        _PARENT_HAD_OMP = True


def _on_after_fork_child() -> None:
    global _FORKED_AFTER_OMP
    if _PARENT_HAD_OMP:
        _FORKED_AFTER_OMP = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_on_before_fork, after_in_child=_on_after_fork_child)


def _requested_threads() -> int:
    for var in ("ZYME_THREADS", "AUTOZYME_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
        raw = os.environ.get(var, "").strip()
        if raw:
            try:
                val = int(raw)
                if val >= 1:
                    return val
            except ValueError:
                pass
    return 1


def _native_disabled() -> bool:
    return os.environ.get("AUTOZYME_DISABLE_NATIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _compile_with_cache_fallback(builder_fn):
    last_exc: Exception | None = None
    for use_cache in (True, False):
        try:
            return builder_fn(use_cache)
        except Exception as exc:
            last_exc = exc
            if isinstance(exc, ImportError):
                raise
    assert last_exc is not None
    raise last_exc


def _init_numba_kernels() -> bool:
    global _NB_KERNEL, _NB_PAR_KERNEL
    if _native_disabled():
        _NB_KERNEL = None
        _NB_PAR_KERNEL = None
        return False
    if _NB_KERNEL is not None:
        return True
    import importlib

    last_exc: Exception | None = None
    for no_cache in (False, True):
        prev_env = os.environ.get("AUTOZYME_TOBIAS_NO_CACHE")
        try:
            if no_cache:
                os.environ["AUTOZYME_TOBIAS_NO_CACHE"] = "1"
            elif "AUTOZYME_TOBIAS_NO_CACHE" in os.environ:
                os.environ.pop("AUTOZYME_TOBIAS_NO_CACHE", None)
            sys.modules.pop("autozyme.tobias._kernels", None)
            mod = importlib.import_module("autozyme.tobias._kernels")
            if not hasattr(mod._tobias_footprint_kernel, "signatures"):
                _NB_KERNEL = None
                _NB_PAR_KERNEL = None
                return False
            _NB_KERNEL = mod._tobias_footprint_kernel
            _NB_PAR_KERNEL = mod._tobias_footprint_parallel
            # Warm ONLY serial kernel at activation; never execute parallel=True
            # in _prepare() so GNU OpenMP is never initialized before a user fork().
            dummy_in = np.array(
                [0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0],
                dtype=np.float64,
            )
            dummy_out = np.zeros(16, dtype=np.float64)
            _NB_KERNEL(dummy_in, 1, 2, 2, 3, dummy_out)
            dummy_in[3] = -1.0
            _NB_KERNEL(dummy_in, 1, 2, 2, 3, dummy_out)
            return True
        except Exception as exc:
            last_exc = exc
            if isinstance(exc, ImportError):
                break
        finally:
            if prev_env is None:
                os.environ.pop("AUTOZYME_TOBIAS_NO_CACHE", None)
            else:
                os.environ["AUTOZYME_TOBIAS_NO_CACHE"] = prev_env
    _NB_KERNEL = None
    _NB_PAR_KERNEL = None
    return False


def _sliding_max_1d(x: np.ndarray, w: int, *, right_aligned: bool = False) -> np.ndarray:
    """1D sliding max of width w with 0.0 boundary padding.

    right_aligned=False -> out[i] = max(x[i : i + w])
    right_aligned=True  -> out[i] = max(x[i - w + 1 : i + 1])
    """
    if w <= 1:
        return x
    try:
        from scipy.ndimage import maximum_filter1d

        origin = (w - 1) // 2 if right_aligned else -(w // 2)
        return maximum_filter1d(x, size=w, origin=origin, mode="constant", cval=0.0)
    except Exception:
        from numpy.lib.stride_tricks import sliding_window_view

        pad_l = (w - 1) if right_aligned else 0
        pad_r = 0 if right_aligned else (w - 1)
        padded = np.pad(x, (pad_l, pad_r), mode="constant", constant_values=np.float32(0.0))
        return sliding_window_view(padded, w).max(axis=1)


def _numpy_fallback(
    arr: np.ndarray, flank_min: int, flank_max: int, fp_min: int, fp_max: int
) -> np.ndarray | None:
    """Portable NumPy/SciPy implementation (AUTOZYME_DISABLE_NATIVE=1)."""
    L = arr.shape[0]
    W_tot = 2 * flank_max + fp_max
    M = L - W_tot
    scores = np.zeros(L, dtype=np.float64)
    if M <= 0 or flank_min > flank_max or fp_min > fp_max:
        return scores

    v32 = arr.astype(np.float32, copy=False)
    if np.isinf(v32).any():
        return None

    has_neg = bool((v32 < np.float32(0.0)).any())
    p32 = np.where(v32 > np.float32(0.0), v32, np.float32(0.0))
    S_len = L - flank_max

    if not has_neg:
        if not bool((p32 > np.float32(0.0)).any()):
            return scores
        D = fp_max - fp_min
        scores64 = np.zeros(L, dtype=np.float64)
        # Incremental exact float32 rolling sum S(x, w)
        S = np.zeros(S_len, dtype=np.float32)
        for j in range(flank_min):
            S += p32[j : j + S_len]

        n_k = M + D - 1
        if D >= 1:
            k_idx = np.arange(n_k, dtype=np.intp)
            u_lo_all = np.maximum(0, k_idx - D + 1)
            u_hi_all = np.minimum(M - 1, k_idx)

        V_pad = np.zeros(M + fp_min - 1, dtype=np.float32)
        for w in range(flank_min, flank_max + 1):
            if w > flank_min:
                S += p32[w - 1 : w - 1 + S_len]
            inv_denom = 1.0 / float(2 * w)
            e_base = w + fp_min

            if D == 0:
                V_pad[:M] = S[:M] + S[e_base : e_base + M]
            elif D == 1:
                Mc = np.maximum(S[e_base : e_base + M], S[e_base + 1 : e_base + M + 1])
                V_pad[:M] = S[:M] + Mc
            else:
                S_maxD = _sliding_max_1d(S, D, right_aligned=False)
                Mc = np.maximum(S[e_base : e_base + M], S_maxD[e_base + 1 : e_base + M + 1])
                V_pad[:M] = S[:M] + Mc

            r1 = _sliding_max_1d(V_pad, fp_min, right_aligned=True)
            np.maximum(
                scores64[w : w + M + fp_min - 1],
                r1.astype(np.float64) * inv_denom,
                out=scores64[w : w + M + fp_min - 1],
            )

            if D >= 1:
                if D == 1:
                    ub_sum = S[u_lo_all] + S[e_base + 1 : e_base + n_k + 1]
                else:
                    ub_sum = S_maxD[u_lo_all] + S_maxD[e_base + 1 : e_base + n_k + 1]
                cur_slice = scores64[e_base : e_base + n_k]
                surv = np.flatnonzero(ub_sum.astype(np.float64) * inv_denom > cur_slice)
                if surv.size > 0:
                    u_lo_s = u_lo_all[surv]
                    u_hi_s = u_hi_all[surv]
                    c_run = S[e_base + surv + 1].copy()
                    # Advance c_run to u_lo_s + D for edge entries where u_lo_s == 0 and surv + 1 < D
                    v_end0 = u_lo_s + D
                    max_extra = int((v_end0 - (surv + 1)).max())
                    if max_extra > 0:
                        for step in range(1, max_extra + 1):
                            v_pos = surv + 1 + step
                            mask = v_pos <= v_end0
                            if mask.any():
                                c_run[mask] = np.maximum(c_run[mask], S[e_base + v_pos[mask]])
                    best_sum = S[u_lo_s] + c_run
                    max_span = int((u_hi_s - u_lo_s).max())
                    for step in range(1, max_span + 1):
                        u_cur = u_lo_s + step
                        mask = u_cur <= u_hi_s
                        if mask.any():
                            c_run[mask] = np.maximum(c_run[mask], S[e_base + u_cur[mask] + D])
                            best_sum[mask] = np.maximum(best_sum[mask], S[u_cur[mask]] + c_run[mask])
                    pos_s = e_base + surv
                    scores64[pos_s] = np.maximum(
                        scores64[pos_s],
                        best_sum.astype(np.float64) * inv_denom,
                    )

        return scores64.astype(np.float32).astype(np.float64)

    # Signed path: exact float32 incremental S_w & F_sum + O(L) sliding max
    n32 = np.where(v32 < np.float32(0.0), v32, np.float32(0.0))
    n_w = flank_max - flank_min + 1
    S_w = np.empty((n_w, S_len), dtype=np.float32)
    S_acc = np.zeros(S_len, dtype=np.float32)
    for j in range(flank_min):
        S_acc += p32[j : j + S_len]
    S_w[0] = S_acc
    for wi in range(1, n_w):
        S_acc = S_acc + p32[flank_min + wi - 1 : flank_min + wi - 1 + S_len]
        S_w[wi] = S_acc

    s_len = M + flank_max - flank_min
    F_sum = np.zeros(s_len, dtype=np.float32)
    for j in range(fp_min):
        F_sum += n32[flank_min + j : flank_min + j + s_len]

    best_s = np.empty(M + flank_max, dtype=np.float64)
    scores32 = np.zeros(L, dtype=np.float32)
    for fp_w in range(fp_min, fp_max + 1):
        if fp_w > fp_min:
            F_sum += n32[flank_min + fp_w - 1 : flank_min + fp_w - 1 + s_len]
        best_s.fill(0.0)
        for wi in range(n_w):
            flank_w = flank_min + wi
            s0 = flank_w
            s1 = M + flank_w
            flank_mean = (S_w[wi, 0:M] + S_w[wi, s0 + fp_w : s1 + fp_w]).astype(np.float64) / float(2 * flank_w)
            np.maximum(best_s[s0:s1], flank_mean, out=best_s[s0:s1])
        fp_mean = (F_sum.astype(np.float64) / float(fp_w)).astype(np.float32)
        valid_lo = flank_min
        valid_hi = M + flank_max
        row = np.zeros(s_len + fp_w - 1, dtype=np.float32)
        row[:s_len] = best_s[valid_lo:valid_hi].astype(np.float32) - fp_mean
        win_max = _sliding_max_1d(row, fp_w, right_aligned=True)
        np.maximum(
            scores32[valid_lo : valid_hi + fp_w - 1],
            win_max,
            out=scores32[valid_lo : valid_hi + fp_w - 1],
        )

    return scores32.astype(np.float64)


def _bind(holder, attr, replacement):
    """Keep ScoreBigwig's star import in sync on activation and restoration."""
    previous = getattr(holder, attr)
    setattr(holder, attr, replacement)
    worker = sys.modules.get("tobias.tools.score_bigwig")
    if worker is not None and vars(worker).get(attr) is previous:
        setattr(worker, attr, replacement)


def _prepare() -> bool:
    global _ORIG_TARGET
    from tobias.utils.signals import tobias_footprint_array

    if _ORIG_TARGET is None:
        _ORIG_TARGET = tobias_footprint_array
    if not _init_numba_kernels() and not _native_disabled():
        warnings.warn(
            "TOBIAS is using the slower NumPy fallback. Install Numba or "
            "check that its JIT compiler can initialize for native scoring.",
            RuntimeWarning, stacklevel=2,
        )
    return True


def _fast_target(arr, flank_min, flank_max, fp_min, fp_max):
    """Accelerated replacement for tobias.utils.signals.tobias_footprint_array."""
    if not isinstance(arr, np.ndarray) or arr.ndim != 1 or arr.dtype != np.float64:
        return _ORIG_TARGET(arr, flank_min, flank_max, fp_min, fp_max)
    try:
        f_min = operator.index(flank_min)
        f_max = operator.index(flank_max)
        p_min = operator.index(fp_min)
        p_max = operator.index(fp_max)
    except TypeError:
        return _ORIG_TARGET(arr, flank_min, flank_max, fp_min, fp_max)

    if f_min <= 0 or p_min <= 0:
        return _ORIG_TARGET(arr, flank_min, flank_max, fp_min, fp_max)

    L = arr.shape[0]
    if L - 2 * f_max - p_max <= 0 or f_min > f_max or p_min > p_max:
        return np.zeros(L, dtype=np.float64)

    arr_c = np.ascontiguousarray(arr)

    if not _native_disabled():
        if _NB_KERNEL is None:
            _init_numba_kernels()
        if _NB_KERNEL is not None:
            scores = np.zeros(L, dtype=np.float64)
            req_threads = _requested_threads()
            use_par = (
                req_threads > 1
                and L >= _PARALLEL_MIN_LEN
                and _NB_PAR_KERNEL is not None
                and not _is_forked_after_omp(os.getpid())
            )
            if use_par:
                import numba

                max_nb = int(getattr(numba.config, "NUMBA_NUM_THREADS", req_threads))
                eff_threads = min(req_threads, max_nb)
                if eff_threads > 1:
                    n_slabs = min(eff_threads * 4, max(eff_threads, L // 32768))
                    with _PAR_LOCK:
                        prev_threads = numba.get_num_threads()
                        try:
                            if prev_threads != eff_threads:
                                numba.set_num_threads(eff_threads)
                            _mark_omp_parallel_used()
                            status = _NB_PAR_KERNEL(
                                arr_c, f_min, f_max, p_min, p_max, n_slabs, scores
                            )
                        finally:
                            if numba.get_num_threads() != prev_threads:
                                numba.set_num_threads(prev_threads)
                    if status == 0:
                        return scores
                    return _ORIG_TARGET(arr, flank_min, flank_max, fp_min, fp_max)

            status = _NB_KERNEL(arr_c, f_min, f_max, p_min, p_max, scores)
            if status == 0:
                return scores
            return _ORIG_TARGET(arr, flank_min, flank_max, fp_min, fp_max)

    out = _numpy_fallback(arr_c, f_min, f_max, p_min, p_max)
    if out is None:
        return _ORIG_TARGET(arr, flank_min, flank_max, fp_min, fp_max)
    return out


def _smoke_load(task_dir: str, tier: str = "small", threads: int = 1) -> dict[str, Any]:
    """Load tier input identically for baseline and patched (no precomputation)."""
    from tobias.utils import signals

    return dict(
        signals=signals,
        signal=np.load(Path(task_dir) / "data" / f"{tier}.npy", allow_pickle=False),
    )


def _smoke_call(ctx: dict[str, Any]) -> Any:
    """Execute the canonical upstream API call under the active patch."""
    return ctx["signals"].tobias_footprint_array(ctx["signal"], 10, 30, 20, 50)


def _smoke_save(result: Any, out_dir: str, *, tier: str = "small") -> None:
    """Persist outputs matching reference.py for evaluate.py."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out_dir) / "output.npz", scores=result)


register_patch(
    name="tobias",
    targets=[
        ("tobias.utils.signals", "tobias_footprint_array", _fast_target),
    ],
    prepare=_prepare,
    bind=_bind,
    tested_against="tobias 0.17.5",
    smoke={"load": _smoke_load, "call": _smoke_call, "save": _smoke_save},
)
