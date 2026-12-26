"""Lifted from autozyme task ``test_orthofinder_v3`` against OrthoFinder v3.2 (c2142b8).

Default MSA and DendroBLAST -fgt restarts support unequal -t and -a defaults.
Run one workflow per interpreter. Historical DendroBLAST speedups were
8.1–10.5× at 1T and about 4–5× at 4T–8T. MSA measured 3.7–7.0×.
Platform R re-attestation including 4T, 8T and defaults is pending.
On small, 1.1 s shutdown polling makes the roughly 8× median imprecise.
Ortholog .tsv.gz files use gzip level 1 instead of 6 (about 28% larger).
The small audit checked 20,075/20,075 files after decompression and path
normalization. Only three log and state files differed.
"""
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path

from autozyme._core import register_patch
from .smoke import load, call, save


def _source_version(pkg):
    # The v3.2 checkout lacks setuptools-scm's generated _version.py.
    # Fingerprint the Python sources at c2142b8, independent of Git EOLs.
    if pkg != "orthofinder":
        return None
    try:
        import orthofinder
        version = getattr(orthofinder, "__version__", None)
        if version and version != "unknown":
            return version
        root = Path(orthofinder.__file__).parent
        digest = hashlib.sha256()
        sources = (path.relative_to(root).as_posix() for path in root.rglob("*.py"))
        for name in sorted(sources):
            digest.update(name.encode() + b"\0")
            digest.update((root / name).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    except (AttributeError, ImportError, OSError, TypeError):
        return None
    if digest.hexdigest() == "153874c860bcab56277df970423dc8a3eadb3dc173737acfa7c03834de729440":
        return "3.2"
    return None


def _prepare():
    from .native_loader import load_native_lib
    load_native_lib()
    return os.getenv("AUTOZYME_DISABLE_FAST_OFV3") != "1"


def _from_gene_trees(ctx):
    from orthofinder.run import workflows
    original = workflows.from_gene_trees.__autozyme_original__
    opts = ctx.options
    if (not opts.q_start_from_trees or opts.q_phyldog
            or opts.species_tree_program or opts.tree_program != "fasttree"
            or opts.recon_method != "of_recon" or opts.species_tree_fn
            or not opts.q_add_species_to_ids or opts.q_split_para_clades
            or not opts.save_space
            or os.getenv("AUTOZYME_DISABLE_FAST_OFV3") == "1"):
        return original(ctx)

    from .fast_ofv3 import install_all_patches
    with ExitStack() as stack:
        install_all_patches(stack)
        return original(ctx)


register_patch(
    name="orthofinder",
    targets=[("orthofinder.run.workflows", "from_gene_trees", _from_gene_trees)],
    prepare=_prepare,
    smoke={"load": load, "call": call, "save": save},
    tested_against="orthofinder 3.2",
    tested_upstream_versions={"orthofinder": ["3.2"]},
    strict_upstream_versions=True,
    source_version=_source_version,
)
