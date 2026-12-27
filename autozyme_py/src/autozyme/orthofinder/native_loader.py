"""On-demand portable C99 shared-library loader for fast_ofv3.

Zero dependency on Python.h / python3-dev: compiles `_of_fast_c.c`
into a cached shared library via `gcc`/`cc` (with optional OpenMP) and loads
it via `ctypes.CDLL` (which automatically releases the Python GIL).

Respects `AUTOZYME_DISABLE_NATIVE=1` (and `AUTOZYME_DISABLE_FAST_OFV3=1`) to
disable native acceleration cleanly for portable pure-Python fallback testing.
"""
from __future__ import annotations

import ctypes
import getpass
import hashlib
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import warnings

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_TRIED = False
_HAS_OPENMP = False


def _find_bundled_lib() -> Path | None:
    """Find a wheel-built kernel beside this module, without importing it.

    The upstream package builds the pure C library as an extension artifact
    solely so wheel tooling supplies the correct platform tag.  It is loaded
    with ``ctypes`` (and therefore needs no ``PyInit_*`` entry point).
    """
    from importlib.machinery import EXTENSION_SUFFIXES
    module_dir = Path(__file__).resolve().parent
    for suffix in EXTENSION_SUFFIXES:
        path = module_dir / ("_of_fast_c" + suffix)
        if path.is_file():
            return path
    return None


def _find_compiler() -> str | None:
    cc = os.environ.get("CC")
    if cc and shutil.which(cc):
        return cc
    for cand in ("gcc", "cc", "clang"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _get_safe_cache_dir() -> Path:
    """Return a private per-user cache directory (0o700 on POSIX, ownership-verified).

    Avoids multi-user /tmp collisions and symlink/pre-creation hijacking on shared hosts:
    if the canonical per-user path is not a real directory owned by the current UID, falls
    back to a fresh private `tempfile.mkdtemp()` directory.
    """
    env_dir = os.environ.get("AUTOZYME_NATIVE_CACHE_DIR")
    if env_dir:
        cand = Path(env_dir)
    elif hasattr(os, "getuid"):
        cand = Path(tempfile.gettempdir()) / f"autozyme_ofv3_native_{os.getuid()}"
    else:
        try:
            user = "".join(c if (c.isalnum() or c in "-_") else "_" for c in getpass.getuser()) or "user"
        except Exception:
            user = "user"
        cand = Path(tempfile.gettempdir()) / f"autozyme_ofv3_native_{user}"

    if hasattr(os, "getuid"):
        uid = os.getuid()
        try:
            if not cand.exists() and not cand.is_symlink():
                os.makedirs(cand, mode=0o700, exist_ok=True)
            st = os.lstat(cand)
            if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode) and st.st_uid == uid:
                if (st.st_mode & 0o077) != 0:
                    os.chmod(cand, 0o700)
                return cand
        except OSError:
            pass
        return Path(tempfile.mkdtemp(prefix=f"autozyme_ofv3_native_{uid}_"))

    cand.mkdir(parents=True, exist_ok=True)
    return cand


def _is_safe_cached_binary(path: Path) -> bool:
    """Verify that a cached shared library is a regular file owned by us and not group/world-writable."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
        return False
    if hasattr(os, "getuid"):
        if st.st_uid != os.getuid():
            return False
        if (st.st_mode & 0o022) != 0:
            return False
    return True


def _build_shared_lib(src_path: Path) -> tuple[Path | None, bool, str | None]:
    cc = _find_compiler()
    if cc is None:
        return None, False, "no C compiler (gcc/cc/clang) found on PATH"

    src_bytes = src_path.read_bytes()
    h = hashlib.sha256(src_bytes).hexdigest()[:16]
    ext = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
    mach = platform.machine() or "unknown"
    cache_dir = _get_safe_cache_dir()

    last_err = "compiler invocation failed"
    # Try OpenMP build first, then plain C99 fallback
    for use_omp in (True, False):
        tag = f"of_fast_c_{h}_{sys.platform}_{mach}_{'omp' if use_omp else 'seq'}{ext}"
        out_path = cache_dir / tag
        if _is_safe_cached_binary(out_path):
            return out_path, use_omp, None

        tmp_path = cache_dir / f".{tag}.{os.getpid()}.tmp{ext}"
        cmd = [cc, "-O3", "-std=c99", "-shared"]
        if os.name != "nt":
            cmd.append("-fPIC")
        if use_omp:
            cmd.append("-fopenmp")
        cmd.extend([str(src_path), "-o", str(tmp_path), "-lm"])
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode == 0 and tmp_path.is_file():
                if hasattr(os, "chmod") and os.name != "nt":
                    try:
                        os.chmod(tmp_path, 0o700)
                    except OSError:
                        pass
                try:
                    os.replace(tmp_path, out_path)
                except OSError:
                    # Another process may have placed it concurrently
                    if _is_safe_cached_binary(out_path):
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
                    else:
                        return tmp_path, use_omp, None
                return out_path, use_omp, None
            err_tail = (proc.stderr or "").strip().splitlines()
            last_err = f"{cc} rc={proc.returncode}" + (f": {err_tail[-1]}" if err_tail else "")
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        finally:
            if tmp_path.is_file():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return None, False, last_err


def _configure_prototypes(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int = ctypes.c_int
    c_int32_p = ctypes.POINTER(ctypes.c_int32)
    c_int64_p = ctypes.POINTER(ctypes.c_int64)
    c_uint64_p = ctypes.POINTER(ctypes.c_uint64)
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)
    c_size_t_p = ctypes.POINTER(ctypes.c_size_t)
    c_char_pp = ctypes.POINTER(c_char_p)

    lib.of_free.argtypes = [c_void_p]
    lib.of_free.restype = None

    lib.of_free_ptr_array.argtypes = [ctypes.POINTER(c_void_p), c_int]
    lib.of_free_ptr_array.restype = None

    lib.of_has_openmp.argtypes = []
    lib.of_has_openmp.restype = c_int

    # Kernel 1: STRIDE batch
    lib.of_stride_batch.argtypes = [
        c_int,         # n_trees
        c_char_pp,     # tree_paths
        c_int,         # n_sp
        c_int,         # W
        c_int,         # sp_id_max
        c_int32_p,     # sp_id_to_bit (length sp_id_max + 1, -1 if absent)
        c_int,         # n_clades
        c_uint64_p,    # clade_masks (n_clades * W)
        c_int32_p,     # clade_sizes (n_clades)
        c_int32_p,     # size_start (n_sp + 2)
        c_int32_p,     # exp_nx (n_clades)
        c_int32_p,     # exp_ny (n_clades)
        c_uint64_p,    # exp_x0 (n_clades * W)
        c_uint64_p,    # exp_x1 (n_clades * W)
        c_uint64_p,    # exp_y0 (n_clades * W)
        c_uint64_p,    # exp_y1 (n_clades * W)
        c_uint64_p,    # exp_X (n_clades * W)
        c_uint64_p,    # exp_Y (n_clades * W)
        c_int32_p,     # clade_is_all_sp (n_clades)
        c_int,         # n_threads
        c_int64_p,     # out_clade_counts (n_clades)
        c_int64_p,     # out_term_counts (n_sp)
        c_int32_p,     # out_fallback (n_trees)
        ctypes.POINTER(c_void_p),  # out_hits_buf
        c_size_t_p,                # out_hits_len
    ]
    lib.of_stride_batch.restype = c_int

    # Kernel 2: Prune trees batch (update_trees)
    lib.of_prune_trees_batch.argtypes = [
        c_int,         # n_unique_ogs
        c_char_pp,     # in_paths
        c_int32_p,     # req_off (n_unique_ogs + 1)
        c_char_pp,     # out_paths (n_reqs)
        c_char_pp,     # parent_names (n_reqs)
        c_char_pp,     # kept_leaves_blob (n_reqs, '\n'-separated gene IDs)
        c_int32_p,     # kept_leaves_len (n_reqs)
        c_int,         # n_threads
        c_int32_p,     # out_status (n_reqs): 0=ok, 1=skipped(<2 leaves), 2=fallback
    ]
    lib.of_prune_trees_batch.restype = c_int

    # Kernel 3: Full Pass 1 / Pass 2 batch reconciliation + orthologs + HOGs + resolved tree write
    lib.of_analyse_trees_batch_v2.argtypes = [
        # Tree batch
        c_int,         # n_ogs
        c_int,         # compensated_sum
        c_int32_p,     # iogs
        c_char_pp,     # tree_paths
        c_char_p,      # out_recon_dir
        c_int,         # write_hog_tree (1=Pass1, 0=Pass2)
        c_int,         # q_no_recon
        c_int,         # q_split_para
        c_int,         # n_threads
        # Species tree index
        c_int,         # n_sp
        c_int,         # W
        c_int,         # n_sp_nodes
        c_int,         # n_sp_int
        c_int,         # W_int
        c_int,         # sp_id_max
        c_int32_p,     # sp_id_to_dfs (sp_id_max + 1)
        c_int32_p,     # sp_dfs_to_id (n_sp)
        c_int32_p,     # sp_dfs_to_olog_idx (n_sp)
        c_int32_p,     # sp_dfs_to_hog_col (n_sp)
        c_int,         # sp_root_node
        c_int32_p,     # lca_table (n_sp * n_sp)
        c_int32_p,     # sp_node_size (n_sp_nodes)
        c_int32_p,     # sp_node_is_leaf (n_sp_nodes)
        c_int32_p,     # sp_node_int_idx (n_sp_nodes)
        c_int32_p,     # sp_child_off (n_sp_nodes + 1)
        c_int32_p,     # sp_child_nodes
        c_uint64_p,    # sp_node_masks (n_sp_nodes * W)
        c_int32_p,     # sp_neighbours (n_sp * n_sp)
        c_char_pp,     # sp_node_names (n_sp_nodes)
        # HOG species tree tables
        c_int32_p,     # sp_tin (n_sp_nodes)
        c_int32_p,     # sp_tout (n_sp_nodes)
        c_uint64_p,    # sp_above_mask (n_sp_nodes * W_int)
        c_uint64_p,    # sp_subtree_int_mask (n_sp_int * W_int)
        c_int32_p,     # sp_int_child_off (n_sp_int + 1)
        c_int32_p,     # sp_int_children
        c_uint64_p,    # sp_writable_mask (W_int)
        c_int,         # n0_int_idx
        c_int,         # write_n0_ids
        c_uint8_p,     # sp_write_named (n_sp_int)
        c_int32_p,     # sp_below_col_off (n_sp_int + 1)
        c_int32_p,     # sp_below_cols
        c_char_pp,     # sp_int_names (n_sp_int)
        c_int64_p,     # hog_start_idx (n_sp_int + 1, updated in-place!)
        # Species labels & GeneNameTable raw buffers (indexed by dfs_idx 0..n_sp-1)
        c_char_pp,     # olog_sp_label_tab (n_sp, indexed by olog_idx: "<sp_name>\t")
        c_int32_p,     # olog_sp_label_len (n_sp)
        ctypes.POINTER(c_void_p),  # seq_bufs (n_sp, raw UTF-8 buffer ptrs)
        ctypes.POINTER(c_int64_p), # seq_offs (n_sp, int64 offset ptrs)
        c_int32_p,     # seq_counts (n_sp)
        c_char_pp,     # tree_prefixes (n_sp, indexed by dfs_idx, for Pass 2 resolved trees)
        c_int32_p,     # tree_prefix_lens (n_sp)
        c_char_pp,     # other_prefixes (n_sp, indexed by dfs_idx, for xenologs "Other")
        c_int32_p,     # other_prefix_lens (n_sp)
        # Outputs
        c_int32_p,     # out_status (n_ogs): 0=ok, 1=skip, 2=fallback
        c_uint64_p,    # out_n_ortho (5 * n_sp * n_sp, added in-place!)
        ctypes.POINTER(c_void_p),  # out_olog_bufs (n_sp)
        c_size_t_p,                # out_olog_lens (n_sp)
        ctypes.POINTER(c_void_p),  # out_xeno_bufs (n_sp)
        c_size_t_p,                # out_xeno_lens (n_sp)
        ctypes.POINTER(c_void_p),  # out_hog_bufs (n_sp_int + 1)
        c_size_t_p,                # out_hog_lens (n_sp_int + 1)
        ctypes.POINTER(c_void_p),  # out_dups_buf
        c_size_t_p,                # out_dups_len
        ctypes.POINTER(c_void_p),  # out_suspect_buf
        c_size_t_p,                # out_suspect_len
    ]
    lib.of_analyse_trees_batch_v2.restype = c_int

    # Kernel 4: Orthogroup FASTA writer batch
    lib.of_write_og_fastas_batch.argtypes = [
        c_int,                     # n_files
        c_char_pp,                 # sp_fa_paths
        c_int32_p,                 # file_sp_ids
        c_int,                     # sp_id_max
        c_int32_p,                 # sp_id_to_slot
        c_int,                     # has_names
        ctypes.POINTER(c_void_p),  # seq_bufs
        ctypes.POINTER(c_int64_p), # seq_offs
        c_int32_p,                 # seq_counts
        c_char_pp,                 # prefixes
        c_int32_p,                 # prefix_lens
        c_int,                     # n_ogs
        c_char_pp,                 # og_out_paths
        c_int32_p,                 # og_gene_off
        c_int32_p,                 # og_gene_sp
        c_int32_p,                 # og_gene_seq
        c_int,                     # n_threads
    ]
    lib.of_write_og_fastas_batch.restype = c_int


def _warn_fallback(reason: str) -> None:
    warnings.warn(
        f"autozyme fast_ofv3: native C99 kernel unavailable ({reason}); "
        "falling back to pure-Python acceleration.",
        RuntimeWarning,
        stacklevel=3,
    )


def load_native_lib() -> ctypes.CDLL | None:
    global _LIB_CACHE, _LIB_TRIED, _HAS_OPENMP
    if (
        os.environ.get("AUTOZYME_DISABLE_NATIVE") == "1"
        or os.environ.get("AUTOZYME_PORTABLE_KERNEL") == "0"
        or os.environ.get("AUTOZYME_DISABLE_FAST_OFV3") == "1"
    ):
        return None
    if _LIB_TRIED:
        return _LIB_CACHE
    _LIB_TRIED = True
    so_path = _find_bundled_lib()
    bundled = so_path is not None
    has_omp = False
    build_err = None
    if so_path is None:
        src_path = Path(__file__).resolve().parent / "_of_fast_c.c"
        if not src_path.is_file():
            _warn_fallback(f"missing C source {src_path}")
            return None
        so_path, has_omp, build_err = _build_shared_lib(src_path)
    if so_path is None:
        _warn_fallback(build_err or "build failed")
        return None
    if not bundled and not _is_safe_cached_binary(so_path):
        _warn_fallback(f"unsafe shared library permissions/ownership at {so_path}")
        return None
    try:
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            cc = _find_compiler()
            if cc:
                try:
                    os.add_dll_directory(str(Path(cc).resolve().parent))
                except OSError:
                    pass
        lib = ctypes.CDLL(str(so_path))
        _configure_prototypes(lib)
        _HAS_OPENMP = bool(lib.of_has_openmp())
        _LIB_CACHE = lib
        return lib
    except Exception as exc:
        _warn_fallback(f"dlopen failed: {type(exc).__name__}: {exc}")
        _LIB_CACHE = None
        return None


def native_has_openmp() -> bool:
    load_native_lib()
    return _HAS_OPENMP
