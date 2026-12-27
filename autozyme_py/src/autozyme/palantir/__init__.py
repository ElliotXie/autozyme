# Lifted from autozyme task `test_palantir`.
"""Palantir 1.4.6 sklearn diffusion maps and waypoint pseudotime on AnnData."""
from __future__ import annotations

import copy
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import tempfile
import time
import warnings

from contextvars import ContextVar
from inspect import signature
from autozyme._core import register_patch
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except Exception:
    _threadpool_limits = None


def _blas_single_thread(n_threads: int = 2):
    if _threadpool_limits is not None and n_threads > 1:
        return _threadpool_limits(limits=1, user_api="blas")
    return nullcontext()


def _all_single_thread():
    if _threadpool_limits is not None:
        return _threadpool_limits(limits=1)
    return nullcontext()

import numpy as np
import pandas as pd
from anndata import AnnData
from joblib import Parallel, delayed, effective_n_jobs
from scipy.sparse import csr_matrix, csgraph, issparse
from scipy.sparse.linalg import LinearOperator, eigs
from scipy.special import softmax
from scipy.stats import entropy, pearsonr
from sklearn import preprocessing
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors

_in_workflow = ContextVar("palantir_workflow", default=False)
_C_SRC = Path(__file__).with_name("_palantir_fast.c")
_LIB_CACHE: dict[str, ctypes.CDLL | None] = {}
_FALLBACK_WARNED = False


def _warn_native_fallback(reason: str) -> None:
    global _FALLBACK_WARNED
    if not _FALLBACK_WARNED:
        _FALLBACK_WARNED = True
        warnings.warn(
            f"Native C99 accelerator (_palantir_fast.c) unavailable ({reason}); "
            "using upstream Palantir.",
            RuntimeWarning,
            stacklevel=3,
        )


def _native_disabled() -> bool:
    return os.environ.get("AUTOZYME_DISABLE_NATIVE", "0").strip().lower() in ("1", "true", "yes")


def _native_mode(lib: ctypes.CDLL | None) -> str:
    if lib is None:
        return "upstream"
    return "C99-serial" if Path(lib._name).stem.endswith("_serial") else "C99+OpenMP"


def _compiler_command():
    raw = os.environ.get("CC", "").strip()
    if raw:
        if shutil.which(raw):
            return [raw]  # Unquoted executable path containing spaces.
        try:
            args = shlex.split(raw, posix=sys.platform != "win32")
            if sys.platform == "win32":
                args = [s[1:-1] if s[:1] in ('"', "'") and s.endswith(s[0]) else s for s in args]
            if args and shutil.which(args[0]):
                return args
            if len(args) > 1 and args[0] in ("ccache", "sccache") and shutil.which(args[1]):
                return args[1:]
        except ValueError:
            pass
        return []  # Respect an explicitly configured but invalid toolchain.
    compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    return [compiler] if compiler else []


def _load_native_lib() -> ctypes.CDLL | None:
    if not _C_SRC.is_file():
        _warn_native_fallback("missing packaged source")
        return None
    if _native_disabled():
        return None
    cc = _compiler_command()
    src_hash = hashlib.sha256(_C_SRC.read_bytes() + b"\0".join(map(os.fsencode, cc))).hexdigest()[:16]
    if src_hash in _LIB_CACHE:
        return _LIB_CACHE[src_hash]

    if not cc:
        _warn_native_fallback("no C compiler found on PATH or in CC")
        _LIB_CACHE[src_hash] = None
        return None

    ext = ".dll" if sys.platform == "win32" else ".so"
    import platform as _plat
    arch_tag = f"{sys.platform}_{_plat.machine()}".replace(" ", "_")
    uid_tag = f"_{os.getuid()}" if hasattr(os, "getuid") else ""
    cache_dir = Path(tempfile.gettempdir()) / f"autozyme_palantir_fast_v3{uid_tag}"
    try:
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if cache_dir.is_symlink() or (hasattr(os, "getuid") and cache_dir.stat().st_uid != os.getuid()):
            raise PermissionError("unsafe cache directory")
        if hasattr(os, "getuid"):
            cache_dir.chmod(0o700)
        stem = f"libpalantir_fast_{src_hash}_{arch_tag}"
        so_path = cache_dir / f"{stem}_omp{ext}"
        if not so_path.is_file():
            # Each builder gets a private directory, including concurrent threads.
            with tempfile.TemporaryDirectory(dir=cache_dir) as build:
                flags = [*cc, "-O3", "-std=c99", "-ffp-contract=off", "-fno-math-errno", "-shared"]
                if sys.platform != "win32":
                    flags.append("-fPIC")
                for extra in (["-fopenmp", "-DPALANTIR_REQUIRE_OPENMP"], []):
                    if not extra:
                        # Retry OpenMP on the next process even after a successful
                        # serial build, e.g. after installing a missing runtime.
                        so_path = cache_dir / f"{stem}_serial{ext}"
                        if so_path.is_file():
                            tmp_so = None
                            break
                    tmp_so = Path(build) / so_path.name
                    cmd = flags + extra + [str(_C_SRC), "-o", str(tmp_so), "-lm"]
                    if subprocess.run(cmd, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode == 0:
                        break
                else:
                    raise OSError(f"compiler {cc!r} failed to build shared library")
                # Publish only complete files. Never overwrite a live Windows DLL.
                if tmp_so is not None:
                    try:
                        if sys.platform == "win32":
                            os.rename(tmp_so, so_path)
                        else:
                            os.link(tmp_so, so_path)
                    except OSError:
                        if not so_path.is_file():
                            raise
        if so_path.is_symlink() or (hasattr(os, "getuid") and so_path.stat().st_uid != os.getuid()):
            raise PermissionError("unsafe cached library")
    except OSError as exc:
        _warn_native_fallback(str(exc))
        _LIB_CACHE[src_hash] = None
        return None

    try:
        if sys.platform == "win32":
            driver = cc[1] if len(cc) > 1 and cc[0] in ("ccache", "sccache") else cc[0]
            cc_dir = os.path.dirname(os.path.abspath(shutil.which(driver) or driver))
            if hasattr(os, "add_dll_directory") and os.path.isdir(cc_dir):
                os.add_dll_directory(cc_dir)
            lib = ctypes.CDLL(str(so_path), winmode=0)
        else:
            lib = ctypes.CDLL(str(so_path))
    except OSError as exc:
        _warn_native_fallback(f"failed to load shared library: {exc}")
        _LIB_CACHE[src_hash] = None
        return None
    if _native_mode(lib) == "C99-serial":
        warnings.warn(
            f"Compiler {cc!r} could not build with OpenMP. Native kernels will "
            "run single-threaded, reducing multi-core speedup. Set CC to an "
            "OpenMP-capable compiler and restart Python.",
            RuntimeWarning, stacklevel=2,
        )
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)
    f64p = ctypes.POINTER(ctypes.c_double)

    lib.palantir_symmetrize_csr.argtypes = [
        ctypes.c_int32, i32p, i32p, f64p, i32p, i32p, f64p, i32p,
    ]
    lib.palantir_symmetrize_csr.restype = ctypes.c_int

    lib.palantir_dijkstra_single.argtypes = [
        ctypes.c_int32, i32p, i32p, f64p, ctypes.c_int32, f64p,
    ]
    lib.palantir_dijkstra_single.restype = ctypes.c_int

    lib.palantir_dijkstra_multi.argtypes = [
        ctypes.c_int32, i32p, i32p, f64p, ctypes.c_int32, i32p, f64p, ctypes.c_int32,
    ]
    lib.palantir_dijkstra_multi.restype = ctypes.c_int

    lib.palantir_compute_sdv.argtypes = [
        ctypes.c_int32, ctypes.c_int32, f64p, f64p, ctypes.c_int32,
    ]
    lib.palantir_compute_sdv.restype = ctypes.c_int

    lib.palantir_softmax_and_refine.argtypes = [
        ctypes.c_int32, ctypes.c_int32, f64p, ctypes.c_double,
        ctypes.c_int32, i32p, i32p, ctypes.c_int32,
        f64p, f64p, f64p, i32p, ctypes.c_int32,
    ]
    lib.palantir_softmax_and_refine.restype = ctypes.c_int

    lib.palantir_max_min_1d.argtypes = [
        ctypes.c_int32, f64p, ctypes.c_int32, ctypes.c_int32, i32p,
    ]
    lib.palantir_max_min_1d.restype = ctypes.c_int

    lib.palantir_project_and_entropy.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        f64p, f64p, f64p, f64p, ctypes.c_int32,
    ]
    lib.palantir_project_and_entropy.restype = ctypes.c_int

    lib.palantir_topk_sym_tile.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        f32p, f32p, ctypes.c_int32,
        f32p, i32p, f32p, i32p, ctypes.c_int32,
    ]
    lib.palantir_topk_sym_tile.restype = ctypes.c_int

    lib.palantir_topk_asym_tile.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        i32p, ctypes.c_int32,
        f32p, f32p, ctypes.c_int32,
        f32p, i32p, f32p, i32p, ctypes.c_int32,
    ]
    lib.palantir_topk_asym_tile.restype = ctypes.c_int

    lib.palantir_exact_knn_finalize.argtypes = [
        ctypes.c_int32, ctypes.c_int32, f32p,
        ctypes.c_int32, i32p, ctypes.c_int32,
        f32p, f32p,
        f64p, i32p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32,
    ]
    lib.palantir_exact_knn_finalize.restype = ctypes.c_int

    lib.palantir_csr_matvec.argtypes = [
        ctypes.c_int32, i32p, i32p, f64p, f64p, f64p, ctypes.c_int32,
    ]
    lib.palantir_csr_matvec.restype = ctypes.c_int

    _LIB_CACHE[src_hash] = lib
    return lib


def _resolve_n_threads(n_jobs: int) -> int:
    if n_jobs is None or n_jobs == 0:
        return 1
    if n_jobs > 0:
        return int(n_jobs)
    return max(1, int(effective_n_jobs(n_jobs)))


def _default_dm_threads() -> int:
    """Resolve thread count for APIs without an explicit n_jobs parameter
    (compute_kernel, diffusion_maps_from_kernel).

    Matches upstream NearestNeighbors(..., n_jobs=-1) by using all available cores
    by default, while honoring ZYME_THREADS (benchmark harness) or an explicit
    OMP_NUM_THREADS setting if present.
    """
    raw = os.environ.get("ZYME_THREADS")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    omp_raw = os.environ.get("OMP_NUM_THREADS")
    if omp_raw:
        try:
            return max(1, int(omp_raw))
        except ValueError:
            pass
    return max(1, int(effective_n_jobs(-1)))


def _exact_self_knn_sym_native(
    X_in: np.ndarray,
    n_neighbors: int,
    lib: ctypes.CDLL,
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return refined neighbors, or None if a cluster exceeds the tile budget."""
    N, D = X_in.shape
    X32 = np.ascontiguousarray(X_in, dtype=np.float32)
    # Center coordinates for better float32 conditioning (Euclidean distances are shift-invariant)
    Xc = np.ascontiguousarray(X32 - X32.mean(axis=0, dtype=np.float64).astype(np.float32), dtype=np.float32)
    norm2 = np.ascontiguousarray(np.einsum("ij,ij->i", Xc, Xc, dtype=np.float32), dtype=np.float32)
    if not (np.isfinite(X32).all() and np.isfinite(norm2).all()):
        nbrs = NearestNeighbors(
            n_neighbors=n_neighbors, metric="euclidean", n_jobs=-1
        ).fit(X32)
        d_fb, i_fb = nbrs.kneighbors(X32)
        return d_fb.astype(np.float64, copy=False), i_fb.astype(np.int32, copy=False)

    k_cand = min(N, n_neighbors + 16)
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f64p = ctypes.POINTER(ctypes.c_double)

    # For large datasets (N >= 65536), probe 2-shell cluster-ball exact triangle-inequality
    # pruning (~0.02s). When it prunes to <35% of N^2 pairs (vs 50% symmetric brute-force),
    # run 100% exact 2-shell pruned SGEMM; otherwise run SIMD symmetric blocked SGEMM.
    use_2shell = False
    if N >= 65536:
        M = 192
        rng = np.random.default_rng(0)
        sub_idx = rng.choice(N, size=min(N, 16384), replace=False)
        sub = Xc[sub_idx]
        C = sub[rng.choice(len(sub), size=M, replace=False)].copy()
        for _ in range(3):
            c2 = np.einsum("ij,ij->i", C, C, dtype=np.float32)
            lbl_sub = np.argmin(c2[None, :] - 2.0 * (sub @ C.T), axis=1).astype(np.int32)
            ord_s = np.argsort(lbl_sub)
            cnt_s = np.bincount(lbl_sub, minlength=M)
            off_s = np.zeros(M + 1, dtype=np.int32)
            np.cumsum(cnt_s, out=off_s[1:])
            nz_m = np.flatnonzero(cnt_s > 0)
            if nz_m.size > 0:
                sums = np.add.reduceat(sub[ord_s].astype(np.float64), off_s[nz_m], axis=0)
                C[nz_m] = (sums / cnt_s[nz_m, None]).astype(np.float32)
        c2 = np.einsum("ij,ij->i", C, C, dtype=np.float32)
        # Compute point-to-centroid distances D_pc in chunked float64 so extreme
        # centroid offsets cannot introduce float32 cancellation into triangle pruning.
        C64 = np.ascontiguousarray(C, dtype=np.float64)
        c2_64 = np.einsum("ij,ij->i", C64, C64)
        D_pc = np.empty((N, M), dtype=np.float32)
        for _c0 in range(0, N, 32768):
            _c1 = min(N, _c0 + 32768)
            _x64 = Xc[_c0:_c1].astype(np.float64)
            _n2_64 = np.einsum("ij,ij->i", _x64, _x64)
            _d2 = _n2_64[:, None] + c2_64[None, :] - 2.0 * (_x64 @ C64.T)
            D_pc[_c0:_c1] = np.sqrt(np.maximum(0.0, _d2)).astype(np.float32)
        lbl = np.argmin(D_pc, axis=1).astype(np.int32)

        # Single O(N log N) sort replaces M full-N scans of `lbl == m`
        ord_lbl = np.argsort(lbl, kind="mergesort")
        cnt_lbl = np.bincount(lbl, minlength=M)
        # Bound both diagonal Gram tiles (64 MiB) and cross-shell tiles
        # (32 MiB). Duplicate profiles can all choose the same centroid.
        if cnt_lbl.max() > 4096:
            return None
        off_lbl = np.zeros(M + 1, dtype=np.int32)
        np.cumsum(cnt_lbl, out=off_lbl[1:])

        # Build 2-shell partition: core (85% closest to centroid) + halo (15% farthest)
        is_halo = np.zeros(N, dtype=np.int32)
        R_core = np.zeros(M, dtype=np.float32)
        R_halo = np.zeros(M, dtype=np.float32)
        sz_core = np.zeros(M, dtype=np.int64)
        sz_halo = np.zeros(M, dtype=np.int64)
        for m in range(M):
            s0, s1 = int(off_lbl[m]), int(off_lbl[m + 1])
            cnt_m = s1 - s0
            if cnt_m == 0:
                continue
            idx_m = ord_lbl[s0:s1]
            diff_m = Xc[idx_m].astype(np.float64) - C[m].astype(np.float64)
            rs64 = np.sqrt(np.einsum("ij,ij->i", diff_m, diff_m))
            if cnt_m >= 16:
                q = float(np.quantile(rs64, 0.85))
                in_c = rs64 <= q
            else:
                in_c = np.ones(cnt_m, dtype=bool)
            sz_c = int(np.sum(in_c))
            sz_h = int(cnt_m - sz_c)
            sz_core[m] = sz_c
            sz_halo[m] = sz_h
            if sz_c > 0:
                R_core[m] = np.float32(rs64[in_c].max())
            if sz_h > 0:
                R_halo[m] = np.float32(rs64[~in_c].max())
                is_halo[idx_m[~in_c]] = 1

        # Quick 512-point exact pruning probe (<0.01s)
        probe_idx = rng.choice(N, size=512, replace=False)
        Xp = Xc[probe_idx]
        dp = np.sqrt(np.maximum(np.float32(0.0), norm2[probe_idx, None] + norm2[None, :] - 2.0 * (Xp @ Xc.T)))
        rk_p = np.partition(dp, k_cand - 1, axis=1)[:, k_cand - 1]
        D_p = D_pc[probe_idx]
        slack_p = np.float32(2e-3) * (rk_p[:, None] + np.sqrt(norm2[probe_idx, None]) + np.float32(1.0))
        work_probe = (
            ((D_p - R_core[None, :]) <= rk_p[:, None] + slack_p) @ sz_core
            + ((D_p - R_halo[None, :]) <= rk_p[:, None] + slack_p) @ sz_halo
        )
        if float(work_probe.mean()) < 0.35 * N:
            use_2shell = True

    if use_2shell:
        # Reorder points contiguously by (cluster m, is_halo)
        shell_id = lbl * 2 + is_halo
        order = np.argsort(shell_id, kind="mergesort").astype(np.int32)
        X_ord = np.ascontiguousarray(Xc[order], dtype=np.float32)
        norm2_ord = np.ascontiguousarray(norm2[order], dtype=np.float32)
        norm1_ord = np.sqrt(np.maximum(np.float32(0.0), norm2_ord))
        # Transpose to (M, N) so each cluster row D_pc_T[m] is 100% cache-contiguous
        D_pc_T = np.ascontiguousarray(D_pc[order].T, dtype=np.float32)
        lbl_ord = lbl[order]

        shell_counts = np.bincount(shell_id, minlength=2 * M)
        shell_off = np.zeros(2 * M + 1, dtype=np.int32)
        np.cumsum(shell_counts, out=shell_off[1:])

        best_d2 = np.full((N, k_cand), np.float32(np.inf), dtype=np.float32)
        best_idx = np.full((N, k_cand), -1, dtype=np.int32)
        worst_d2 = np.full(N, np.float32(np.inf), dtype=np.float32)
        worst_pos = np.zeros(N, dtype=np.int32)

        bd2_p = best_d2.ctypes.data_as(f32p)
        bidx_p = best_idx.ctypes.data_as(i32p)
        wd2_p = worst_d2.ctypes.data_as(f32p)
        wpos_p = worst_pos.ctypes.data_as(i32p)
        n2_ord_p = norm2_ord.ctypes.data_as(f32p)

        # Parallelize across disjoint clusters / query-row slices with 1-thread BLAS +
        # 1-thread C99 SIMD top-k per worker (both NumPy matmul and ctypes.CDLL release
        # the GIL), achieving linear multi-core scaling with zero OpenBLAS/OpenMP contention.
        c1 = np.sqrt(np.maximum(np.float32(0.0), c2))
        sweep_shells = [(m, 0, 2 * m, float(R_core[m])) for m in range(M)] + [
            (m, 1, 2 * m + 1, float(R_halo[m])) for m in range(M)
        ]

        def _diag_cluster(m: int) -> None:
            c_start = int(shell_off[2 * m])
            c_end = int(shell_off[2 * m + 2])
            cnt_m = c_end - c_start
            if cnt_m <= 0:
                return
            Xm = X_ord[c_start:c_end]
            Gm = np.ascontiguousarray(Xm @ Xm.T, dtype=np.float32)
            rc = lib.palantir_topk_sym_tile(
                cnt_m, cnt_m, cnt_m, c_start, c_start, 1,
                Gm.ctypes.data_as(f32p), n2_ord_p, k_cand,
                bd2_p, bidx_p, wd2_p, wpos_p, 1,
            )
            if rc != 0:
                raise RuntimeError(f"palantir_topk_sym_tile cluster diag failed (rc={rc})")

        Q_BLK = 2048

        def _sweep_query_slice(q_lo: int, q_hi: int) -> None:
            if q_lo >= q_hi:
                return
            rk_loc = np.sqrt(np.maximum(np.float32(0.0), worst_d2[q_lo:q_hi]))
            n1_loc = norm1_ord[q_lo:q_hi]
            lbl_loc = lbl_ord[q_lo:q_hi]
            for m, _hflag, sid, R_s in sweep_shells:
                s_start = int(shell_off[sid])
                s_end = int(shell_off[sid + 1])
                s_len = s_end - s_start
                if s_len <= 0:
                    continue
                slack = np.float32(2e-3) * (rk_loc + n1_loc + np.float32(float(c1[m]) + R_s + 1.0))
                mask = (lbl_loc != m) & ((D_pc_T[m, q_lo:q_hi] - np.float32(R_s)) <= (rk_loc + slack))
                act_rel = np.flatnonzero(mask)
                if act_rel.size == 0:
                    continue
                act_abs = (act_rel + q_lo).astype(np.int32)
                Xs = X_ord[s_start:s_end]
                for q0 in range(0, act_abs.size, Q_BLK):
                    q_sub = np.ascontiguousarray(act_abs[q0 : q0 + Q_BLK], dtype=np.int32)
                    Xq = X_ord[q_sub]
                    G_sub = np.ascontiguousarray(Xq @ Xs.T, dtype=np.float32)
                    rc = lib.palantir_topk_asym_tile(
                        int(q_sub.size), s_len, s_len,
                        q_sub.ctypes.data_as(i32p), s_start,
                        G_sub.ctypes.data_as(f32p), n2_ord_p, k_cand,
                        bd2_p, bidx_p, wd2_p, wpos_p, 1,
                    )
                    if rc != 0:
                        raise RuntimeError(f"palantir_topk_asym_tile failed (rc={rc})")
                rk_loc[act_rel] = np.sqrt(np.maximum(np.float32(0.0), worst_d2[act_abs]))

        if n_threads <= 1:
            for m in range(M):
                _diag_cluster(m)
            _sweep_query_slice(0, N)
        else:
            with _blas_single_thread(n_threads), ThreadPoolExecutor(max_workers=n_threads) as pool:
                list(pool.map(_diag_cluster, range(M)))
                # 2*n_threads slices minimize GIL iterations while balancing cluster density
                n_slices = 2 * n_threads
                bounds = np.linspace(0, N, n_slices + 1, dtype=np.int32)
                futs = [
                    pool.submit(_sweep_query_slice, int(bounds[t]), int(bounds[t + 1]))
                    for t in range(n_slices)
                ]
                for f in futs:
                    f.result()

        # Map ordered candidate indices and float32 screening thresholds back to original cell order
        orig_cands = np.full((N, k_cand), -1, dtype=np.int32)
        valid = best_idx >= 0
        mapped = np.where(valid, order[np.maximum(best_idx, 0)], -1).astype(np.int32)
        orig_cands[order] = mapped
        best_idx = orig_cands
        bidx_p = best_idx.ctypes.data_as(i32p)
        orig_worst_d2 = np.empty(N, dtype=np.float32)
        orig_worst_d2[order] = worst_d2
        worst_d2 = orig_worst_d2
    else:
        best_d2 = np.full((N, k_cand), np.float32(np.inf), dtype=np.float32)
        best_idx = np.full((N, k_cand), -1, dtype=np.int32)
        worst_d2 = np.full(N, np.float32(np.inf), dtype=np.float32)
        worst_pos = np.zeros(N, dtype=np.int32)

        B = 1024
        if n_threads > 1 and N >= 4096 and ((N + B - 1) // B) < 2 * n_threads:
            B = 512
        norm2_p = norm2.ctypes.data_as(f32p)
        bd2_p = best_d2.ctypes.data_as(f32p)
        bidx_p = best_idx.ctypes.data_as(i32p)
        wd2_p = worst_d2.ctypes.data_as(f32p)
        wpos_p = worst_pos.ctypes.data_as(i32p)

        n_blocks = (N + B - 1) // B

        def _diag_block(bi: int) -> None:
            i0 = bi * B
            m = min(B, N - i0)
            Xi = Xc[i0 : i0 + m]
            G_blk = np.ascontiguousarray(Xi @ Xi.T, dtype=np.float32)
            rc = lib.palantir_topk_sym_tile(
                m, m, m, i0, i0, 1,
                G_blk.ctypes.data_as(f32p), norm2_p, k_cand,
                bd2_p, bidx_p, wd2_p, wpos_p, 1,
            )
            if rc != 0:
                raise RuntimeError(f"palantir_topk_sym_tile diag failed (rc={rc})")

        def _offdiag_pair(pair: tuple[int, int]) -> None:
            bi, bj = pair
            i0, j0 = bi * B, bj * B
            m = min(B, N - i0)
            n = min(B, N - j0)
            Xi = Xc[i0 : i0 + m]
            Xj = Xc[j0 : j0 + n]
            G_blk = np.ascontiguousarray(Xi @ Xj.T, dtype=np.float32)
            rc = lib.palantir_topk_sym_tile(
                m, n, n, i0, j0, 0,
                G_blk.ctypes.data_as(f32p), norm2_p, k_cand,
                bd2_p, bidx_p, wd2_p, wpos_p, 1,
            )
            if rc != 0:
                raise RuntimeError(f"palantir_topk_sym_tile off-diag failed (rc={rc})")

        if n_threads <= 1:
            G_buf = np.empty((B, B), dtype=np.float32)
            for i0 in range(0, N, B):
                m = min(B, N - i0)
                Xi = Xc[i0 : i0 + m]
                G_view = G_buf[:m, :m]
                np.matmul(Xi, Xi.T, out=G_view)
                rc = lib.palantir_topk_sym_tile(
                    m, m, B, i0, i0, 1,
                    G_buf.ctypes.data_as(f32p), norm2_p, k_cand,
                    bd2_p, bidx_p, wd2_p, wpos_p, 1,
                )
                if rc != 0:
                    raise RuntimeError(f"palantir_topk_sym_tile diag failed (rc={rc})")
            for i0 in range(0, N, B):
                m = min(B, N - i0)
                Xi = Xc[i0 : i0 + m]
                for j0 in range(i0 + B, N, B):
                    n = min(B, N - j0)
                    Xj = Xc[j0 : j0 + n]
                    G_view = G_buf[:m, :n]
                    np.matmul(Xi, Xj.T, out=G_view)
                    rc = lib.palantir_topk_sym_tile(
                        m, n, B, i0, j0, 0,
                        G_buf.ctypes.data_as(f32p), norm2_p, k_cand,
                        bd2_p, bidx_p, wd2_p, wpos_p, 1,
                    )
                    if rc != 0:
                        raise RuntimeError(f"palantir_topk_sym_tile off-diag failed (rc={rc})")
        else:
            # Berger round-robin schedule: every wave consists of completely disjoint
            # (bi, bj) block pairs -> lock-free, race-free, linear multi-core scaling.
            P = n_blocks if (n_blocks % 2 == 0) else (n_blocks + 1)
            ring = list(range(1, P))
            n_workers = min(n_threads, max(1, n_blocks))
            with _blas_single_thread(n_workers), ThreadPoolExecutor(max_workers=n_workers) as pool:
                list(pool.map(_diag_block, range(n_blocks)))
                for _ in range(P - 1):
                    players = [0] + ring
                    wave: list[tuple[int, int]] = []
                    for idx in range(P // 2):
                        a, b = players[idx], players[P - 1 - idx]
                        if a < n_blocks and b < n_blocks:
                            wave.append((a, b) if a < b else (b, a))
                    if wave:
                        list(pool.map(_offdiag_pair, wave))
                    ring = [ring[-1]] + ring[:-1]

    out_dist = np.empty((N, n_neighbors), dtype=np.float64)
    out_idx = np.empty((N, n_neighbors), dtype=np.int32)
    out_tied = np.zeros(N, dtype=np.uint8)
    fin_threads = min(n_threads, max(1, N // 1024))
    with _blas_single_thread(fin_threads):
        rc = lib.palantir_exact_knn_finalize(
            N, D, X32.ctypes.data_as(f32p),
            k_cand, bidx_p, n_neighbors,
            norm2.ctypes.data_as(f32p), worst_d2.ctypes.data_as(f32p),
            out_dist.ctypes.data_as(f64p), out_idx.ctypes.data_as(i32p),
            out_tied.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), fin_threads,
        )
    if rc != 0:
        raise RuntimeError(f"palantir_exact_knn_finalize failed (rc={rc})")

    tied_rows = np.flatnonzero(out_tied)
    if tied_rows.size > 0:
        if tied_rows.size <= max(256, N // 16):
            # Resolve exact boundary ties / duplicate cells with both BLAS and OpenMP
            # limited to 1 thread so sklearn tie-breaking is bit-identical across 1T/4T/8T.
            with _all_single_thread():
                nbrs_tie = NearestNeighbors(
                    n_neighbors=n_neighbors, metric="euclidean", n_jobs=1
                ).fit(X32)
                d_tie, i_tie = nbrs_tie.kneighbors(X32[tied_rows])
        else:
            # Large fraction of rows failed float32 conditioning (e.g. extreme centroid
            # offset); delegate cleanly to exact upstream sklearn NearestNeighbors.
            nbrs_tie = NearestNeighbors(
                n_neighbors=n_neighbors, metric="euclidean", n_jobs=-1
            ).fit(X32)
            d_tie, i_tie = nbrs_tie.kneighbors(X32[tied_rows])
        out_dist[tied_rows] = d_tie
        out_idx[tied_rows] = i_tie.astype(np.int32, copy=False)

    return out_dist, out_idx


# ============================================================
# Stage 1: Adaptive kernel and diffusion eigendecomposition
# ============================================================

def fast_compute_kernel(
    data: pd.DataFrame | AnnData,
    knn: int = 30,
    alpha: float = 0,
    pca_key: str = "X_pca",
    kernel_key: str = "DM_Kernel",
    backend: str | None = None,
) -> csr_matrix:
    """Vectorized adaptive anisotropic diffusion kernel."""
    if isinstance(data, AnnData):
        data_df = data.obsm[pca_key]
        if not isinstance(data_df, pd.DataFrame):
            data_df = pd.DataFrame(data_df, index=data.obs_names)
    else:
        data_df = data

    N = data_df.shape[0]
    data_values = data_df.values if isinstance(data_df, pd.DataFrame) else data_df

    import palantir
    backend = backend or palantir.config.KERNEL_BACKEND
    if backend != "sklearn" or issparse(data_df):
        return palantir.utils.compute_kernel(
            data, knn=knn, alpha=alpha, pca_key=pca_key, kernel_key=kernel_key, backend=backend
        )
    adaptive_k = int(np.floor(knn / 3))
    native_search = False
    warnings.warn(
        "Using 'sklearn' backend for diffusion maps (exact kNN). Results may show "
        "minor numerical drift relative to the scanpy-based implementation, and "
        "performance may vary with dataset size/dimensionality.",
        stacklevel=2,
    )
    n_neighbors = min(knn + 1, N)
    # Native replacement scans k+17 candidates and final sorting is quadratic.
    # Use sklearn's selection for wide neighborhoods before allocating scratch.
    if (
        knn <= 64
        and isinstance(data_values, np.ndarray)
        and data_values.ndim == 2
        and data_values.dtype == np.float32
        and N > n_neighbors + 16
        and data_values.shape[1] >= 16
        and bool(np.isfinite(data_values).all())
        and (lib := _load_native_lib()) is not None
    ):
        neighbors = _exact_self_knn_sym_native(data_values, n_neighbors, lib, _default_dm_threads())
        if neighbors is None:
            return palantir.utils.compute_kernel(data, knn=knn, alpha=alpha, pca_key=pca_key,
                                                kernel_key=kernel_key, backend=backend)
        dist, ind = neighbors
        native_search = True
    else:
        nbrs = NearestNeighbors(
            n_neighbors=n_neighbors, metric="euclidean", n_jobs=-1
        ).fit(data_values)
        dist, ind = nbrs.kneighbors(data_values)
    if dist.shape[1] > 1 and np.all(ind[:, 0] == np.arange(N)):
        dist = dist[:, 1:]
        ind = ind[:, 1:]
    knn_eff = dist.shape[1]
    adaptive_k = max(1, min(adaptive_k, knn_eff))
    adaptive_std = dist[:, adaptive_k - 1]
    # Direct CSR construction matching upstream sorted column order
    w_data = np.exp(-(dist / adaptive_std[:, None]).ravel())
    indptr = np.arange(0, (N + 1) * knn_eff, knn_eff, dtype=np.int32)
    W = csr_matrix((w_data, ind.astype(np.int32, copy=False).ravel(), indptr), shape=(N, N))
    W.sort_indices()

    kernel = (W + W.T).tocsr()
    # The symmetric graph needs only one directed traversal. A repeated
    # unit eigenvalue amplifies float32 distance rounding in multiscale space.
    if native_search and csgraph.breadth_first_order(
        kernel, 0, directed=True, return_predecessors=False
    ).size != N:
        return palantir.utils.compute_kernel(data, knn=knn, alpha=alpha, pca_key=pca_key,
                                            kernel_key=kernel_key, backend=backend)

    if alpha > 0:
        D = np.ravel(kernel.sum(axis=1))
        D[D != 0] = D[D != 0] ** (-alpha)
        mat = csr_matrix((D, (range(N), range(N))), shape=(N, N))
        kernel = mat.dot(kernel).dot(mat)

    if isinstance(data, AnnData):
        data.obsp[kernel_key] = kernel

    return kernel


def fast_diffusion_maps_from_kernel(
    kernel: csr_matrix,
    n_components: int = 10,
    seed=0,
) -> dict[str, csr_matrix | pd.DataFrame | pd.Series]:
    """Strictly lossless diffusion map eigendecomposition matching upstream eigs(T, tol=1e-4) bit-for-bit."""
    kernel_csr = kernel.tocsr() if issparse(kernel) else csr_matrix(kernel)
    N = kernel_csr.shape[0]
    row_sums = np.ravel(kernel_csr.sum(axis=1))
    D_inv = np.zeros_like(row_sums)
    nz = row_sums != 0
    D_inv[nz] = 1 / row_sums[nz]

    # Build T = D^{-1} @ kernel with exact upstream CSR column order & dtype (0-ULP identical)
    T = csr_matrix((D_inv, (range(N), range(N))), shape=(N, N)).dot(kernel_csr)
    if not T.has_sorted_indices:
        T = T.tocsr()
    T_data = np.ascontiguousarray(T.data)

    rng = np.random.default_rng(seed)
    v0 = rng.random(min(T.shape))

    lib = _load_native_lib()
    n_threads = _default_dm_threads()
    spmv_threads = min(n_threads, max(1, N // 2048))
    if (
        lib is not None
        and N >= 4096
        and spmv_threads > 1
        and T_data.dtype == np.float64
        and T.nnz < (1 << 31) - 1
    ):
        T_indptr = np.ascontiguousarray(T.indptr, dtype=np.int32)
        T_indices = np.ascontiguousarray(T.indices, dtype=np.int32)
        i32p = ctypes.POINTER(ctypes.c_int32)
        f64p = ctypes.POINTER(ctypes.c_double)
        p_indptr = T_indptr.ctypes.data_as(i32p)
        p_indices = T_indices.ctypes.data_as(i32p)
        p_data = T_data.ctypes.data_as(f64p)

        def _spmv(x: np.ndarray) -> np.ndarray:
            x64 = np.ascontiguousarray(x, dtype=np.float64)
            y = np.empty(N, dtype=np.float64)
            lib.palantir_csr_matvec(
                N, p_indptr, p_indices, p_data,
                x64.ctypes.data_as(f64p), y.ctypes.data_as(f64p), spmv_threads,
            )
            return y

        T_op = LinearOperator((N, N), matvec=_spmv, dtype=np.float64)
        with _blas_single_thread(spmv_threads):
            D_vals, V = eigs(T_op, n_components, tol=1e-4, maxiter=1000, v0=v0)
    else:
        D_vals, V = eigs(T, n_components, tol=1e-4, maxiter=1000, v0=v0)

    D_vals = np.real(D_vals)
    V = np.real(V)
    inds = np.argsort(D_vals)[::-1]
    D_vals = D_vals[inds]
    V = V[:, inds]

    for i in range(V.shape[1]):
        nrm = np.linalg.norm(V[:, i])
        if nrm > 0:
            V[:, i] = V[:, i] / nrm

    return {"T": T, "EigenVectors": pd.DataFrame(V), "EigenValues": pd.Series(D_vals)}


def fast_run_diffusion_maps(
    data: pd.DataFrame | AnnData,
    n_components: int = 10,
    knn: int = 30,
    alpha: float = 0,
    seed=0,
    kernel_backend: str = "scanpy",
    pca_key: str = "X_pca",
    kernel_key: str = "DM_Kernel",
    sim_key: str = "DM_Similarity",
    eigval_key: str = "DM_EigenValues",
    eigvec_key: str = "DM_EigenVectors",
) -> dict[str, csr_matrix | pd.DataFrame | pd.Series]:
    if isinstance(data, AnnData):
        data_df = pd.DataFrame(data.obsm[pca_key], index=data.obs_names)
    else:
        data_df = data

    if not isinstance(data_df, pd.DataFrame) and not issparse(data_df):
        raise ValueError("'data_df' should be a pd.DataFrame or AnnData")


    if not issparse(data_df):
        kernel = fast_compute_kernel(data_df, knn, alpha, backend=kernel_backend)
    else:
        warnings.warn(
            "'data' is a sparse matrix and will be interpreted as kernel. "
            "To avoid this warning compute diffusion maps from a precompued kernel using "
            "palantir.utils.diffusion_maps_from_kernel()."
        )
        kernel = data_df



    res = fast_diffusion_maps_from_kernel(kernel, n_components, seed)



    res["kernel"] = kernel
    if not issparse(data_df):
        res["EigenVectors"].index = data_df.index

    if isinstance(data, AnnData):
        data.obsp[kernel_key] = res["kernel"]
        data.obsp[sim_key] = res["T"]
        data.obsm[eigvec_key] = res["EigenVectors"].values
        data.uns[eigval_key] = res["EigenValues"].values

    return res


# ============================================================
# Stage 3: Lossless _max_min_sampling, _connect_graph, _compute_pseudotime,
#          _construct_markov_chain, run_palantir
# ============================================================

def fast_max_min_sampling(data: pd.DataFrame, num_waypoints: int, seed=20) -> pd.Index:
    if data.values.dtype != np.float64:
        # Widening float32 before subtraction can change the argmax.
        import palantir
        return palantir.core._max_min_sampling(data, num_waypoints, seed)
    min_waypoints = max(3, data.shape[1])
    if num_waypoints < min_waypoints:
        warnings.warn(
            f"num_waypoints={num_waypoints} is too small for {data.shape[1]} components; "
            f"using {min_waypoints} instead for stable sampling.",
            UserWarning,
        )
        num_waypoints = min_waypoints
    no_iterations = int(num_waypoints / data.shape[1])
    rng = np.random.default_rng(seed)

    N = data.shape[0]
    data_values = np.asarray(data.values, dtype=np.float64)
    lib = _load_native_lib()

    waypoint_set: list[int] = []
    if lib is not None and no_iterations > 0:
        out_wps = np.empty(no_iterations, dtype=np.int32)
        for i in range(data_values.shape[1]):
            vec = np.ascontiguousarray(data_values[:, i], dtype=np.float64)
            current_wp = int(rng.integers(N))
            rc = lib.palantir_max_min_1d(
                N,
                vec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                current_wp,
                no_iterations,
                out_wps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            if rc != 0:
                raise RuntimeError(f"palantir_max_min_1d failed (rc={rc})")
            waypoint_set.extend(out_wps.tolist())
    else:
        for i in range(data_values.shape[1]):
            vec = data_values[:, i]
            current_wp = int(rng.integers(N))
            iter_set = [current_wp]
            min_dists = np.abs(vec - vec[current_wp])
            for _ in range(1, no_iterations):
                new_wp = int(np.argmax(min_dists))
                iter_set.append(new_wp)
                np.minimum(min_dists, np.abs(vec - vec[new_wp]), out=min_dists)
            waypoint_set.extend(iter_set)

    return data.index[waypoint_set].unique()


def _symmetrize_csr_native(adj: csr_matrix, lib: ctypes.CDLL):
    adj_csr = adj.tocsr()
    N = adj_csr.shape[0]
    in_indptr = np.ascontiguousarray(adj_csr.indptr, dtype=np.int32)
    in_indices = np.ascontiguousarray(adj_csr.indices, dtype=np.int32)
    in_data = np.ascontiguousarray(adj_csr.data, dtype=np.float64)
    max_nnz = max(1, 2 * in_data.size)

    out_indptr = np.empty(N + 1, dtype=np.int32)
    out_indices = np.empty(max_nnz, dtype=np.int32)
    out_weights = np.empty(max_nnz, dtype=np.float64)
    out_nnz = ctypes.c_int32(0)

    rc = lib.palantir_symmetrize_csr(
        N,
        in_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        in_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        in_data.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(out_nnz),
    )
    if rc != 0:
        raise RuntimeError(f"palantir_symmetrize_csr failed (rc={rc})")
    nnz = int(out_nnz.value)
    return out_indptr, out_indices[:nnz], out_weights[:nnz]


def _connect_graph_with_sym(adj: csr_matrix, data: pd.DataFrame, start_cell: int):
    """Connect graph if disconnected and return (adj, sym_tuple_or_None) to avoid double symmetrization."""
    lib = _load_native_lib()
    N = data.shape[0]
    last_sym = None

    def _sssp(mat: csr_matrix) -> np.ndarray:
        nonlocal last_sym
        if lib is not None:
            indptr, indices, weights = _symmetrize_csr_native(mat, lib)
            last_sym = (indptr, indices, weights)
            out_d = np.empty(N, dtype=np.float64)
            rc = lib.palantir_dijkstra_single(
                N,
                indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(start_cell),
                out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc == 0:
                return out_d
        last_sym = None
        return np.asarray(csgraph.dijkstra(mat, directed=False, indices=start_cell), dtype=np.float64)

    dist_arr = _sssp(adj)
    finite_mask = np.isfinite(dist_arr)
    if np.all(finite_mask):
        return adj, last_sym

    warnings.warn(
        "Some of the cells were unreachable. Consider increasing the k for \n "
        "            nearest neighbor graph construction."
    )
    dists = pd.Series(dist_arr[finite_mask], index=data.index[finite_mask])
    unreachable_nodes = data.index.difference(dists.index)
    while len(unreachable_nodes) > 0:
        farthest_reachable = np.where(data.index == dists.idxmax())[0][0]
        unreachable_dists = pairwise_distances(
            data.iloc[farthest_reachable, :].values.reshape(1, -1),
            data.loc[unreachable_nodes, :],
        )
        unreachable_dists = pd.Series(np.ravel(unreachable_dists), index=unreachable_nodes)
        add_edge = np.where(data.index == unreachable_dists.idxmin())[0][0]
        adj[farthest_reachable, add_edge] = unreachable_dists.min()

        dist_arr = _sssp(adj)
        finite_mask = np.isfinite(dist_arr)
        dists = pd.Series(dist_arr[finite_mask], index=data.index[finite_mask])
        unreachable_nodes = data.index.difference(dists.index)

    return adj, last_sym


def _compute_pseudotime_core(
    data: pd.DataFrame,
    start_cell: str | list[str],
    knn: int,
    waypoints: pd.Index,
    n_jobs: int,
    max_iterations: int = 25,
    return_W_df: bool = True,
):
    import palantir
    start_cells = list(start_cell) if pd.api.types.is_list_like(start_cell) else [start_cell]
    n_threads = _resolve_n_threads(n_jobs)
    N = data.shape[0]

    print(f"Shortest path distances using {knn}-nearest neighbor graph...")
    t0 = time.time()

    nbrs = NearestNeighbors(n_neighbors=knn, metric="euclidean", n_jobs=n_jobs).fit(data)
    adj = nbrs.kneighbors_graph(data, mode="distance")


    start0_idx = int(data.index.get_loc(start_cells[0]))

    adj, cached_sym = _connect_graph_with_sym(adj, data, start0_idx)


    wp_indices = np.ascontiguousarray(data.index.get_indexer(waypoints), dtype=np.int32)
    n_wp = int(len(wp_indices))
    start_rows = np.ascontiguousarray([waypoints.get_loc(cell) for cell in start_cells], dtype=np.int32)

    lib = _load_native_lib()
    if lib is not None and N > 0 and n_wp > 0:
        with _blas_single_thread(n_threads):

            if cached_sym is not None:
                sym_indptr, sym_indices, sym_weights = cached_sym
            else:
                sym_indptr, sym_indices, sym_weights = _symmetrize_csr_native(adj, lib)

            D_vals = np.empty((n_wp, N), dtype=np.float64)

            rc = lib.palantir_dijkstra_multi(
                N,
                sym_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                sym_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                sym_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n_wp,
                wp_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                D_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n_threads,
            )

            if rc != 0:
                raise RuntimeError(f"palantir_dijkstra_multi failed (rc={rc})")
    else:
        backend = palantir.core._get_joblib_backend()
        n_chunks = min(effective_n_jobs(n_jobs), len(wp_indices))
        if n_chunks > 1 and backend != "threading":
            D_vals = np.empty((len(wp_indices), N), dtype=np.float64)
            row = 0
            for block in Parallel(n_jobs=n_chunks, backend=backend, return_as="generator")(
                delayed(csgraph.dijkstra)(adj, directed=False, indices=chunk)
                for chunk in np.array_split(wp_indices, min(4 * n_chunks, len(wp_indices)))
            ):
                D_vals[row : row + len(block)] = block
                row += len(block)
        else:
            D_vals = np.asarray(csgraph.dijkstra(adj, directed=False, indices=wp_indices), dtype=float)
    print(f"Time for shortest paths: {(time.time() - t0) / 60} minutes")

    # Preserve upstream reduction order after the native shortest paths.
    print("Iteratively refining the pseudotime...")
    sdv = np.std(D_vals.ravel()) * 1.06 * len(D_vals.ravel()) ** (-1 / 5)
    cell_chunk = palantir.core._CELL_CHUNK
    n_c = -(-N // cell_chunk)
    bounds = np.linspace(0, N, n_c + 1).astype(int)
    chunks = [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:])]
    W_vals = np.empty_like(D_vals)
    for c in chunks:
        W_vals[:, c] = softmax(-0.5 * np.power(D_vals[:, c] / sdv, 2), axis=0)

    pseudotime = D_vals[start_rows, :].min(axis=0)
    converged = False
    iteration = 1
    while not converged and iteration < max_iterations:
        t_wp = pseudotime[wp_indices][:, None]
        t_wp[start_rows] = 0.0
        new_traj_vals = np.empty_like(pseudotime)
        for c in chunks:
            signs = np.where(pseudotime[None, c] < t_wp, -1.0, 1.0)
            signs[start_rows, :] = 1.0
            P_vals = D_vals[:, c] * signs + t_wp
            new_traj_vals[c] = np.sum(P_vals * W_vals[:, c], axis=0)

        corr = pearsonr(pseudotime, new_traj_vals)[0]
        print("Correlation at iteration %d: %.4f" % (iteration, corr))
        if corr > 0.9999:
            converged = True
        pseudotime = new_traj_vals
        iteration += 1

    pseudotime -= np.min(pseudotime)
    pseudotime /= np.max(pseudotime)

    pseudotime_series = pd.Series(pseudotime, index=data.index)
    if return_W_df:
        W = pd.DataFrame(W_vals, index=waypoints, columns=data.index, copy=False)
        return pseudotime_series, W
    return pseudotime_series, W_vals


def fast_construct_markov_chain(
    wp_data: pd.DataFrame, knn: int, pseudotime: pd.Series, n_jobs: int
) -> csr_matrix:
    """Single-pass CSR Markov chain construction (eliminates double find() & CSR rebuilds)."""
    print("Markov chain construction...")
    waypoints = wp_data.index
    N = len(waypoints)

    nbrs = NearestNeighbors(n_neighbors=knn, metric="euclidean", n_jobs=n_jobs).fit(wp_data)
    dist, ind = nbrs.kneighbors(wp_data)

    adaptive_k = min(int(np.floor(knn / 3)) - 1, 30)
    adaptive_std = np.ravel(dist[:, adaptive_k])

    pt = pseudotime[waypoints].values
    traj = pt[ind]
    cut = (pt - adaptive_std)[:, None]
    keep = traj >= cut

    row_idx, nbr_idx = np.nonzero(keep)
    cols = ind[row_idx, nbr_idx]
    z = dist[row_idx, nbr_idx]

    # Match upstream find(kNN) which drops explicit zeros from kNN
    nz_mask = z != 0
    row_idx = row_idx[nz_mask]
    cols = cols[nz_mask]
    z = z[nz_mask]

    # Match upstream CSR summation order. Tiny changes to the transition
    # matrix can change automatic terminal selection on weakly linked graphs.
    z2 = z * z
    aff = np.exp(-z2 / (adaptive_std[row_idx] ** 2) * 0.5 - z2 / (adaptive_std[cols] ** 2) * 0.5)
    T = csr_matrix((aff, (row_idx, cols)), shape=(N, N))
    totals = np.ravel(T.sum(axis=1))
    T.eliminate_zeros()
    T.data /= np.repeat(totals, np.diff(T.indptr))
    return T


def fast_run_palantir(
    data: pd.DataFrame | AnnData,
    early_cell: str | list[str],
    terminal_states: list | dict | pd.Series | None = None,
    knn: int = 30,
    num_waypoints: int = 1200,
    n_jobs: int = -1,
    scale_components: bool = True,
    use_early_cell_as_start: bool = False,
    max_iterations: int = 25,
    eigvec_key: str = "DM_EigenVectors_multiscaled",
    pseudo_time_key: str = "palantir_pseudotime",
    entropy_key: str = "palantir_entropy",
    fate_prob_key: str = "palantir_fate_probabilities",
    save_as_df: bool | None = None,
    waypoints_key: str = "palantir_waypoints",
    seed=20,
):
    import palantir
    if save_as_df is None:
        save_as_df = palantir.config.SAVE_AS_DF

    if terminal_states is not None:
        obs_names = data.obs_names if isinstance(data, AnnData) else data.index
        if isinstance(terminal_states, dict):
            terminal_states = pd.Series(terminal_states)
        if isinstance(terminal_states, pd.Series):
            terminal_dict, _, _ = palantir.validation.normalize_cell_identifiers(
                terminal_states, obs_names, context="run_palantir terminal_states"
            )
            terminal_states = pd.Series(terminal_dict)
            terminal_cells = list(terminal_dict.keys())
        else:
            terminal_dict, _, _ = palantir.validation.normalize_cell_identifiers(
                terminal_states, obs_names, context="run_palantir terminal_states"
            )
            terminal_cells = list(terminal_dict.keys())
    else:
        terminal_cells = None

    if isinstance(data, AnnData):
        ms_data = pd.DataFrame(data.obsm[eigvec_key], index=data.obs_names)
    else:
        ms_data = data

    early_cells = palantir.core._normalize_early_cells(
        early_cell, ms_data.index, "run_palantir early_cell", "data.obs_names"
    )

    if scale_components:
        data_df = pd.DataFrame(
            preprocessing.minmax_scale(ms_data),
            index=ms_data.index,
            columns=ms_data.columns,
        )
    else:
        data_df = copy.copy(ms_data)

    dm_boundaries = pd.Index(set(data_df.idxmax()).union(data_df.idxmin()))
    start_cells = palantir.core._start_cells(data_df, early_cells, dm_boundaries, use_early_cell_as_start)

    print("Sampling and flocking waypoints...")
    t_wp0 = time.time()
    if isinstance(num_waypoints, int):
        waypoints = fast_max_min_sampling(data_df, num_waypoints, seed)
    else:
        waypoints = num_waypoints
    waypoints = waypoints.union(dm_boundaries)
    if terminal_cells is not None:
        waypoints = waypoints.union(terminal_cells)
    waypoints = pd.Index(waypoints.difference(start_cells).unique())
    waypoints = start_cells.append(waypoints)
    print(f"Time for determining waypoints: {(time.time() - t_wp0) / 60} minutes")

    print("Determining pseudotime...")
    pseudotime, W_vals = _compute_pseudotime_core(
        data_df, start_cells, knn, waypoints, n_jobs, max_iterations=max_iterations, return_W_df=False
    )

    print("Entropy and branch probabilities...")
    token = _in_workflow.set(True)
    try:
        _, wp_branch_probs = palantir.core._differentiation_entropy(
            data_df.loc[waypoints, :], terminal_cells, knn, n_jobs, pseudotime
        )
    finally:
        _in_workflow.reset(token)

    print("Project results to all cells...")
    bp_wp_aligned = wp_branch_probs.loc[waypoints, :]
    # Match upstream BLAS projection and vectorize independent row entropies.
    bp_proj = np.dot(W_vals.T, bp_wp_aligned)
    ent_vals = entropy(bp_proj, axis=1)

    branch_probs = pd.DataFrame(bp_proj, index=data_df.index, columns=wp_branch_probs.columns)
    ent = pd.Series(ent_vals, index=data_df.index)

    from palantir.presults import PResults
    pr_res = PResults(pseudotime, ent, branch_probs, waypoints)

    if isinstance(data, AnnData):
        data.obs[pseudo_time_key] = pseudotime
        data.obs[entropy_key] = ent
        data.uns[waypoints_key] = waypoints.values
        if isinstance(terminal_states, pd.Series):
            branch_probs.columns = terminal_states[branch_probs.columns]
        if save_as_df:
            data.obsm[fate_prob_key] = branch_probs
        else:
            data.obsm[fate_prob_key] = branch_probs.values
            data.uns[fate_prob_key + "_columns"] = branch_probs.columns.values

    return pr_res



def _dispatch(module, name, fast, args, kwargs):
    import palantir

    original = getattr(module, name).__autozyme_original__
    if _native_disabled() or palantir.__version__ != "1.4.6":
        return original(*args, **kwargs)
    sig = signature(original)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    params = bound.arguments
    data = params["data"]
    diffusion = name == "run_diffusion_maps"
    key = params["pca_key" if diffusion else "eigvec_key"]
    if isinstance(data, AnnData) and isinstance(key, str):
        x, index = data.obsm.get(key), data.obs_names
    elif isinstance(data, pd.DataFrame):
        x, index = data, data.index
    else:
        return original(*args, **kwargs)
    if isinstance(x, pd.DataFrame):
        x = x.to_numpy()

    def integer(value):
        return isinstance(value, (int, np.integer)) and not isinstance(value, bool)

    # Native indices and CSR offsets are signed int32. Keep float64 inputs
    # in their original precision (fast_compute_kernel uses sklearn for them).
    knn = params["knn"]
    seed = params["seed"]
    supported = (
        isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[1] > 0
        and x.dtype in (np.float32, np.float64) and index.is_unique
        and integer(knn) and 0 < knn < len(x)
        and 2 * len(x) * (int(knn) + 1) < 2**31
        and (seed is None or (integer(seed) and seed >= 0)
             or isinstance(seed, (np.random.Generator, np.random.BitGenerator, np.random.SeedSequence)))
        and np.isfinite(x).all()
    )
    if supported and diffusion:
        components = params["n_components"]
        supported = (isinstance(params["kernel_backend"], str)
                     and params["kernel_backend"] == "sklearn"
                     and integer(components) and 0 < components < len(x) - 1)
    elif supported:
        jobs = params["n_jobs"]
        count = params["num_waypoints"]
        iterations = params["max_iterations"]
        supported = (
            integer(jobs) and jobs != 0
            and integer(iterations) and 0 < iterations < 2**31
            and ((type(count) is int and 0 < count < 2**31)
                 or (isinstance(count, pd.Index) and count.isin(index).all()))
        )
    if not supported or _load_native_lib() is None:
        return original(*args, **kwargs)
    return fast(*args, **kwargs)


def _diffusion(*args, **kwargs):
    import palantir
    return _dispatch(palantir.utils, "run_diffusion_maps", fast_run_diffusion_maps, args, kwargs)


def _trajectory(*args, **kwargs):
    import palantir
    return _dispatch(palantir.core, "run_palantir", fast_run_palantir, args, kwargs)


def _markov(*args, **kwargs):
    import palantir
    if _in_workflow.get():
        return fast_construct_markov_chain(*args, **kwargs)
    return palantir.core._construct_markov_chain.__autozyme_original__(*args, **kwargs)


register_patch(
    name="palantir",
    targets=[
        ("palantir.utils", "run_diffusion_maps", _diffusion),
        ("palantir.core", "run_palantir", _trajectory),
        ("palantir.core", "_construct_markov_chain", _markov),
    ],
    tested_against="palantir 1.4.6",
    tested_upstream_versions={"palantir": ["1.4.6"]},
)
