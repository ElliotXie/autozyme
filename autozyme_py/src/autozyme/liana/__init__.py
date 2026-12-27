# Lifted from autozyme task `test_liana`.
"""Accelerate LIANA's default five-method rank aggregate."""

import os
from pathlib import Path

from autozyme._core import register_patch

_ORIGINAL = None


def _prepare():
    global _ORIGINAL
    import liana

    if liana.__version__ != "2.1.2":
        return False
    from liana.method.sc._rank_aggregate import liana_pipe_consensus

    _ORIGINAL = liana_pipe_consensus
    return True


def _fast_target(*args, **kwargs):
    import liana

    if (
        args
        or kwargs.get("consensus") is not liana.mt.rank_aggregate
        or kwargs.get("spatial_key") is not None
        or os.getenv("AUTOZYME_DISABLE_NATIVE", "").lower().strip()
        in ("1", "true", "yes", "on")
    ):
        return _ORIGINAL(*args, **kwargs)
    from ._engine import accelerate

    return accelerate(_ORIGINAL, kwargs)


def _smoke_load(task_dir, tier):
    import anndata
    import liana  # Import outside both timed calls.

    return anndata.read_h5ad(Path(task_dir) / "data" / f"{tier}.h5ad")


def _smoke_call(adata):
    import liana

    threads = int(os.getenv("ZYME_THREADS") or os.getenv("AUTOZYME_THREADS") or "1")
    return liana.mt.rank_aggregate(
        adata,
        groupby="cell_type",
        resource_name="consensus",
        use_raw=False,
        n_perms=1000,
        seed=1337,
        n_jobs=threads,
        inplace=False,
        verbose=False,
    )


def _smoke_save(result, out_dir, **kwargs):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    result.to_pickle(Path(out_dir) / "scores.pkl")


register_patch(
    name="liana",
    targets=[("liana.method.sc._rank_aggregate", "liana_pipe_consensus", _fast_target)],
    prepare=_prepare,
    smoke={"load": _smoke_load, "call": _smoke_call, "save": _smoke_save},
    tested_against="liana 2.1.2",
    tested_upstream_versions={"liana": ["2.1.2"]},
)
