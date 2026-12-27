"""Use the task's reference staging and output parsers on both sides."""
import importlib.util
import os
from pathlib import Path
import tempfile


def harness(task_dir):
    spec = importlib.util.spec_from_file_location("of_fgt_lib", Path(task_dir) / "of_fgt_lib.py")
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    lib.setup_paths()
    return lib


def load(task_dir, tier):
    lib = harness(task_dir)
    tmp = tempfile.TemporaryDirectory(prefix="ofv3_attest_")
    scratch = lib.stage_input_dir(Path(task_dir) / "data" / f"{tier}.tar.gz", Path(tmp.name))
    threads = os.environ.get("ZYME_THREADS", "1")
    return lib, tmp, ["-fgt", str(scratch), "-M", "dendroblast", "-a", threads, "-t", threads]


def call(inputs):
    from orthofinder.run import finish, start, workflows
    from orthofinder.run.context import RunContext
    from orthofinder.utils import file_handler, file_io, logging, parallel_task_manager

    lib, tmp, args = inputs
    file_handler.handler.reset()
    file_io.clear_caches()
    ctx = RunContext()
    manager = parallel_task_manager.ParallelTaskManagerSingleton()
    try:
        start.start_run(ctx, args, args.copy())
        results = Path(file_handler.handler.get_results_directory1())
        info, names = workflows.from_gene_trees(ctx)
        finish.process_output_files(ctx, info, names)
        return lib, tmp, results
    finally:
        logging.RunLogger.set_logger(None)
        if ctx.log is not None:
            ctx.log.close()
        manager.stop()
        file_handler.handler.reset()


def save(result, dir, **kwargs):
    import numpy as np
    lib, tmp, results = result
    try:
        pairs, counts = lib._parse_orthologs(results)
        dups = lib._parse_duplications(results)
        n0, all_hogs = lib._parse_hogs(results)
        np.savez_compressed(
            Path(dir) / "outputs.npz", ortholog_pairs=pairs,
            ortholog_count_per_species=counts, duplications=dups,
            hog_n0=n0, hog_all=all_hogs,
            species_tree_hash=lib._parse_species_tree_hash(results),
        )
    finally:
        tmp.cleanup()
