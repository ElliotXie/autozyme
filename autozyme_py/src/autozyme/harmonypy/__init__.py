"""SIMD acceleration for harmonypy 2.1.0 on supported non-Windows hosts.

The first native call builds a cached library with g++ or clang++.
Unavailable compilation or SIMD support leaves calls on upstream Harmony.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np

from autozyme._core import register_patch
from autozyme._utils import resolve_dataset_path

_CPP_SRC = Path(__file__).with_name("_harmony_fast.cpp")
_LIB_CACHE: dict[tuple[str, str], ctypes.CDLL | None] = {}
_LOG_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p)


def _native_disabled() -> bool:
    return os.environ.get("AUTOZYME_DISABLE_NATIVE", "0").strip().lower() in ("1", "true", "yes")


def _load_native_lib() -> ctypes.CDLL | None:
    if _native_disabled() or sys.platform == "win32" or not _CPP_SRC.is_file():
        return None
    src_hash = hashlib.sha256(_CPP_SRC.read_bytes()).hexdigest()[:16]
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or ""
    cache_key = (src_hash, cxx)
    if cache_key in _LIB_CACHE:
        return _LIB_CACHE[cache_key]

    if not cxx:
        warnings.warn(
            "No C++ compiler found for _harmony_fast.cpp; falling back to upstream harmonypy.",
            RuntimeWarning,
            stacklevel=2,
        )
        _LIB_CACHE[cache_key] = None
        return None

    try:
        import platform
        uid_suffix = f"_{os.getuid()}" if hasattr(os, "getuid") else ""
        xdg_cache = os.environ.get("XDG_CACHE_HOME")
        base_cache = None
        if xdg_cache:
            base_cache = Path(xdg_cache)
        else:
            try:
                home_dir = Path.home()
                if home_dir.is_dir():
                    base_cache = home_dir / ".cache"
            except Exception:
                base_cache = None
        if base_cache is None:
            base_cache = Path(tempfile.gettempdir())

        def private_cache(root):
            directory = root / f"autozyme_harmony_fast_v4{uid_suffix}"
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            if directory.is_symlink() or directory.stat().st_uid != os.getuid():
                raise PermissionError(f"Untrusted cache directory {directory}")
            directory.chmod(0o700)
            return directory

        try:
            cache_dir = private_cache(base_cache)
        except OSError:
            cache_dir = private_cache(Path(tempfile.gettempdir()))
        abi_tag = hashlib.sha256(
            f"{cxx}|{sys.platform}|{platform.machine()}".encode("utf-8")
        ).hexdigest()[:10]
        so_path = cache_dir / f"libharmony_fast_{src_hash}_{abi_tag}.so"
        if so_path.is_symlink() or (so_path.is_file() and so_path.stat().st_uid != os.getuid()):
            warnings.warn(
                f"Untrusted cached shared library {so_path}; falling back to upstream harmonypy.",
                RuntimeWarning,
                stacklevel=2,
            )
            _LIB_CACHE[cache_key] = None
            return None
        if not so_path.is_file():
            tmp_so = cache_dir / f".tmp_{src_hash}_{abi_tag}_{os.getpid()}.so"
            cmd = [
                cxx, "-O3", "-std=c++17", "-pthread", "-fno-math-errno",
                "-ffp-contract=off", "-funroll-loops", "-shared", "-fPIC",
                str(_CPP_SRC), "-o", str(tmp_so),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                try:
                    tmp_so.unlink(missing_ok=True)
                except OSError:
                    pass
                err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
                summary = err_tail[-1] if err_tail else f"exit code {proc.returncode}"
                warnings.warn(
                    f"Failed to compile _harmony_fast.cpp with {cxx} ({summary}); "
                    f"falling back to upstream harmonypy.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                _LIB_CACHE[cache_key] = None
                return None
            os.replace(tmp_so, so_path)

        lib = ctypes.CDLL(str(so_path))
        lib.harmony_fast_run.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_int),
            ctypes.c_double, ctypes.c_int, _LOG_CB_TYPE, ctypes.c_int, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_int,
        ]
        lib.harmony_fast_run.restype = ctypes.c_void_p
        lib.harmony_fast_free.argtypes = [ctypes.c_void_p]
        lib.harmony_fast_free.restype = None
        for fn_name in ("harmony_fast_get_Z_corr", "harmony_fast_get_Z_orig",
                        "harmony_fast_get_Z_cos", "harmony_fast_get_R", "harmony_fast_get_Y"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
            fn.restype = ctypes.c_int
        lib.harmony_fast_get_counts.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.harmony_fast_get_counts.restype = ctypes.c_int
        lib.harmony_fast_get_history.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ]
        lib.harmony_fast_get_history.restype = ctypes.c_int
        lib.harmony_fast_simd_level.argtypes = []
        lib.harmony_fast_simd_level.restype = ctypes.c_int
    except Exception as exc:
        warnings.warn(
            f"Failed to build/load _harmony_fast.cpp ({exc}); falling back to upstream harmonypy.",
            RuntimeWarning,
            stacklevel=2,
        )
        _LIB_CACHE[cache_key] = None
        return None

    _LIB_CACHE[cache_key] = lib
    return lib


class FastHarmonyResult:
    """API-compatible mirror of harmonypy.Harmony."""

    def __init__(self, lib: ctypes.CDLL, handle: int, N: int, d: int, K: int):
        self._lib = lib
        self._handle = handle
        self._N = N
        self._d = d
        self._K = K

    # The fitted state is read-only and each getter returns fresh data.
    # Keep one Python owner for the native handle across copies.
    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __del__(self):
        h = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if h and lib:
            try:
                lib.harmony_fast_free(h)
            except Exception:
                pass
            self._handle = None

    @property
    def K(self) -> int:
        return self._K

    @property
    def Z_corr(self) -> np.ndarray:
        out = np.empty((self._N, self._d), dtype=np.float64)
        self._lib.harmony_fast_get_Z_corr(self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return out

    @property
    def Z_orig(self) -> np.ndarray:
        out = np.empty((self._N, self._d), dtype=np.float64)
        self._lib.harmony_fast_get_Z_orig(self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return out

    @property
    def Z_cos(self) -> np.ndarray:
        out = np.empty((self._N, self._d), dtype=np.float64)
        self._lib.harmony_fast_get_Z_cos(self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return out

    @property
    def R(self) -> np.ndarray:
        out = np.empty((self._N, self._K), dtype=np.float64)
        self._lib.harmony_fast_get_R(self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return out

    @property
    def Y(self) -> np.ndarray:
        out = np.empty((self._d, self._K), dtype=np.float64)
        self._lib.harmony_fast_get_Y(self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return out

    def _history(self) -> tuple[list[float], list[float], list[int]]:
        n_oh = ctypes.c_int(0)
        n_ok = ctypes.c_int(0)
        n_kr = ctypes.c_int(0)
        self._lib.harmony_fast_get_counts(self._handle, ctypes.byref(n_oh), ctypes.byref(n_ok), ctypes.byref(n_kr))
        oh = np.empty(n_oh.value, dtype=np.float64)
        ok = np.empty(n_ok.value, dtype=np.float64)
        kr = np.empty(n_kr.value, dtype=np.int32)
        self._lib.harmony_fast_get_history(
            self._handle,
            oh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ok.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            kr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
        return oh.tolist(), ok.tolist(), kr.tolist()

    @property
    def objective_harmony(self) -> list[float]:
        return self._history()[0]

    @property
    def objective_kmeans(self) -> list[float]:
        return self._history()[1]

    @property
    def kmeans_rounds(self) -> list[int]:
        return self._history()[2]

    def result(self) -> np.ndarray:
        return self.Z_corr


_ORIG_RUN_HARMONY = None


def _bind(holder, attr, value):
    global _ORIG_RUN_HARMONY
    if holder.__name__ == "harmonypy" and hasattr(value, "__autozyme_original__"):
        _ORIG_RUN_HARMONY = value.__autozyme_original__
    setattr(holder, attr, value)


def _is_c_int32(val) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        return False
    iv = int(val)
    return -(1 << 31) <= iv < (1 << 31)


def run_harmony_fast(*args, **kwargs):
    import harmonypy
    import inspect
    from collections.abc import Sequence

    original = _ORIG_RUN_HARMONY or harmonypy.run_harmony
    if (_native_disabled() or sys.platform == "win32"
            or getattr(harmonypy, "__version__", None) != "2.1.0"):
        return original(*args, **kwargs)

    bound = inspect.signature(original).bind(*args, **kwargs)
    bound.apply_defaults()
    params = bound.arguments
    if "data_mat" not in params:
        return original(*args, **kwargs)
    data, variables, cores = (params[k] for k in ("data_mat", "vars_use", "ncores"))
    if hasattr(data, "select_dtypes"):
        data = data.select_dtypes(include=[np.number]).values
    if isinstance(variables, str):
        variables = [variables]
    if not (
        isinstance(data, np.ndarray) and data.ndim == 2 and data.dtype.kind in "iuf"
        and isinstance(variables, Sequence) and len(variables)
        and all(isinstance(v, str) for v in variables)
        and isinstance(cores, (int, np.integer)) and not isinstance(cores, bool) and cores >= 0
        and all(_is_c_int32(params[k]) for k in ("max_iter_harmony", "max_iter_kmeans"))
        and all(params[k] is None or _is_c_int32(params[k]) for k in ("random_state", "nclust"))
        and np.isfinite(data).all()
    ):
        return original(*args, **kwargs)
    lib = _load_native_lib()
    if lib is None or lib.harmony_fast_simd_level() == 0:
        return original(*args, **kwargs)
    params["data_mat"] = data
    params["vars_use"] = variables
    return _fit(lib, **params)


def _fit(lib, data_mat, meta_data, vars_use, theta, lamb, sigma, nclust, tau,
         block_size, max_iter_harmony, max_iter_kmeans, epsilon_cluster,
         epsilon_harmony, alpha, batch_prop_cutoff, verbose, random_state, ncores):
    from harmonypy.harmony import (
        _available_cores, _factorize, _numbers, _per_batch, _physical_cores, logger,
    )

    data_arr = np.asarray(data_mat)
    if hasattr(meta_data, "shape"):
        N = int(meta_data.shape[0])
    else:
        first_key = vars_use[0] if isinstance(vars_use, list) else vars_use
        N = len(meta_data[first_key])

    # Match upstream harmony.py:269 orientation precedence (PCs x cells checked first for square inputs)
    if data_arr.shape[1] == N:
        Z_cells = data_arr.T
    elif data_arr.shape[0] == N:
        Z_cells = data_arr
    else:
        raise ValueError(
            f"data_mat has shape {data_arr.shape}, but meta_data has {N} cells. "
            f"One dimension of data_mat must match the number of cells."
        )
    d = int(Z_cells.shape[1])

    if nclust is None:
        nclust = int(min(round(N / 30.0), 100))

    sigma_arr = np.asarray(sigma, dtype=np.float64)
    if sigma_arr.ndim == 0:
        sigma_arr = np.repeat(sigma_arr, nclust)
    sigma_arr = np.ascontiguousarray(sigma_arr, dtype=np.float64)
    if sigma_arr.ndim != 1 or len(sigma_arr) != nclust:
        raise ValueError("sigma must have one value per cluster (nclust)")

    vars_list = [vars_use] if isinstance(vars_use, str) else list(vars_use)
    batch_of_cell = np.empty((len(vars_list), N), dtype=np.int64)
    phi_n = np.empty(len(vars_list), dtype=np.int32)
    offset = 0
    for c, var in enumerate(vars_list):
        codes, n_levels = _factorize(meta_data[var], f"meta_data[{var!r}]")
        batch_of_cell[c] = codes + offset
        phi_n[c] = int(n_levels)
        offset += int(n_levels)

    theta_arr = _per_batch(2.0 if theta is None else theta, phi_n, "theta")

    lamb_num = None if lamb is None else _numbers(lamb, "lamb")
    lambda_estimation = lamb_num is None or (lamb_num.size == 1 and lamb_num.reshape(-1)[0] == -1)
    if lambda_estimation:
        lamb_cpp = np.array([-1.0], dtype=np.float64)
    else:
        if lamb_num.ndim != 1 or len(lamb_num) != int(np.sum(phi_n)) + 1:
            other = f"the intercept's penalty and then one per batch ({int(np.sum(phi_n)) + 1})"
            lamb_num = np.insert(_per_batch(lamb_num, phi_n, "lamb", other), 0, 0)
        if not np.all(np.isfinite(lamb_num)) or np.any(lamb_num < 0):
            raise ValueError("lamb must be finite and not negative")
        lamb_cpp = np.ascontiguousarray(lamb_num, dtype=np.float64)

    B = int(np.sum(phi_n))
    N_b = np.bincount(batch_of_cell.ravel(), minlength=B).astype(np.float32)
    Pr_b = (N_b / N).astype(np.float32)
    if tau > 0:
        theta_arr = theta_arr * (1 - np.exp(-(N_b / (nclust * tau)) ** 2))

    if verbose:
        logger.info("Running Harmony")
        logger.info("  Parameters:")
        logger.info(f"    max_iter_harmony: {max_iter_harmony}")
        logger.info(f"    max_iter_kmeans: {max_iter_kmeans}")
        logger.info(f"    epsilon_cluster: {epsilon_cluster}")
        logger.info(f"    epsilon_harmony: {epsilon_harmony}")
        logger.info(f"    nclust: {nclust}")
        logger.info(f"    block_size: {block_size}")
        if lambda_estimation:
            logger.info(f"    lamb: dynamic (alpha={alpha})")
        else:
            intercept = f" (intercept: {lamb_num[0]})" if lamb_num[0] else ""
            logger.info(f"    lamb: {lamb_num[1:]}{intercept}")
        logger.info(f"    theta: {theta_arr}")
        logger.info(f"    sigma: {sigma_arr[:5]}..." if len(sigma_arr) > 5 else f"    sigma: {sigma_arr}")
        logger.info(f"    verbose: {verbose}")
        logger.info(f"    random_state: {random_state}")
        logger.info(f"  Data: {d} PCs × {N} cells")
        logger.info(f"  Batch variables: {vars_list}")

    if Z_cells.dtype == np.float32:
        Z_c = np.ascontiguousarray(Z_cells, dtype=np.float32)
        is_f32 = 1
    else:
        Z_c = np.ascontiguousarray(Z_cells, dtype=np.float64)
        is_f32 = 0

    batch_c = np.ascontiguousarray(batch_of_cell, dtype=np.int64)
    Pr_b_c = np.ascontiguousarray(Pr_b, dtype=np.float64)
    theta_c = np.ascontiguousarray(theta_arr, dtype=np.float64)
    B_vec_c = np.ascontiguousarray(phi_n, dtype=np.int32)

    cpus = _available_cores()
    n_threads = max(1, min(int(ncores) if ncores > 0 else (_physical_cores() or cpus), cpus))

    cb_exc: list[BaseException] = []
    if verbose:
        def _py_log_cb(msg: bytes) -> int:
            if cb_exc:
                return 1
            try:
                logger.info(msg.decode("utf-8", errors="replace"))
                return 0
            except BaseException as exc:
                cb_exc.append(exc)
                return 1
        log_cb = _LOG_CB_TYPE(_py_log_cb)
    else:
        log_cb = _LOG_CB_TYPE(0)

    err_buf = ctypes.create_string_buffer(512)
    handle = lib.harmony_fast_run(
        ctypes.c_void_p(Z_c.ctypes.data), is_f32, N, d,
        batch_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), len(vars_list),
        Pr_b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sigma_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        theta_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        lamb_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(lamb_cpp),
        float(alpha), int(max_iter_harmony), int(max_iter_kmeans),
        float(epsilon_cluster), float(epsilon_harmony), int(nclust),
        float(block_size), B_vec_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        float(batch_prop_cutoff), int(bool(verbose)), log_cb,
        int(random_state if random_state is not None else 0),
        n_threads, err_buf, len(err_buf),
    )
    if cb_exc:
        if handle:
            lib.harmony_fast_free(handle)
        raise cb_exc[0]
    if not handle:
        msg = err_buf.value.decode("utf-8", errors="replace") or "harmony_fast_run failed"
        if msg.startswith("Harmony numerical error"):
            raise RuntimeError(msg)
        if any(k in msg for k in ("must", "out of range", "NaN", "infinite", "negative")):
            raise ValueError(msg)
        raise RuntimeError(msg)
    return FastHarmonyResult(lib, handle, N, d, int(nclust))


def _smoke_load(task_dir, tier):
    import pandas as pd
    import yaml

    with open(Path(task_dir) / "task.yaml", encoding="utf-8") as f:
        task = yaml.safe_load(f)
    path = next(ds["path"] for ds in task["datasets"] if ds["tier"] == tier)
    if os.getenv("ZYME_REMOTE_WORKER") == "1":
        import json
        overlay = json.loads(os.getenv("ZYME_REMOTE_DATA_PATHS_JSON") or "{}")
        path = overlay.get(tier) or resolve_dataset_path(task_dir, path)
    else:
        path = resolve_dataset_path(task_dir, path)
    with np.load(path, allow_pickle=False) as z:
        data = np.ascontiguousarray(z["X_pca"])
        variables = [str(v) for v in z["default_vars"].tolist()]
        meta = pd.DataFrame({
            key.removeprefix("obs_codes__"): pd.Categorical.from_codes(
                z[key], categories=z[key.replace("obs_codes__", "obs_cats__", 1)]
            ) for key in z.files if key.startswith("obs_codes__")
        })
    import harmonypy
    if getattr(harmonypy.run_harmony, "__autozyme_original__", None) is not None:
        _load_native_lib()
    threads = int(os.environ.get("ZYME_THREADS", task["baseline_threads"][0]))
    return data, meta, variables, int(os.getenv("ZYME_RANDOM_SEED", "0")), threads


def _smoke_call(inputs):
    import harmonypy

    data, meta, variables, seed, threads = inputs
    if harmonypy.__version__ != "2.1.0":
        raise RuntimeError(f"Harmony verification requires harmonypy 2.1.0, found {harmonypy.__version__}")
    ho = harmonypy.run_harmony(data, meta, variables, random_state=seed, ncores=threads)
    return ho, ho.Z_corr


def _smoke_save(result, dir, **kwargs):
    ho, Z_corr = result
    np.savez(
        os.path.join(dir, "harmony_out.npz"),
        Z_corr=np.ascontiguousarray(Z_corr, dtype=np.float64),
        Y=np.ascontiguousarray(ho.Y, dtype=np.float64),
        objective_harmony=np.asarray(ho.objective_harmony, dtype=np.float64),
        objective_kmeans=np.asarray(ho.objective_kmeans, dtype=np.float64),
        kmeans_rounds=np.asarray(ho.kmeans_rounds, dtype=np.int64),
    )


smoke = {"load": _smoke_load, "call": _smoke_call, "save": _smoke_save}
register_patch(
    name="harmonypy",
    targets=[
        ("harmonypy", "run_harmony", run_harmony_fast),
        ("harmonypy.harmony", "run_harmony", run_harmony_fast),
    ],
    bind=_bind,
    smoke=smoke,
    tested_against="harmonypy 2.1.0",
    tested_upstream_versions={"harmonypy": ["2.1.0"]},
)
