# AutoZyme

**AutoZyme** is an autonomous multi-agent framework that makes scientific software run faster on ordinary CPUs while keeping its results. **AutoZyme-Library** now ships **54 drop-in accelerators** (32 R + 22 Python) across single-cell genomics, phylogenetics, spatial transcriptomics, structural biology, and more, by up to **2,411×**. Install pre-built patches, or run the framework to optimize a function it doesn't ship yet.

<!-- TODO: point docs badge -> docs site once a stable docs URL is chosen (currently placeholder #) -->
[![Preprint](https://img.shields.io/badge/preprint-bioRxiv-brightgreen)](https://www.biorxiv.org/content/10.64898/2026.06.12.731250v1)
[![Docs](https://img.shields.io/badge/docs-available-brightgreen)](#)
[![Website](https://img.shields.io/badge/website-autozyme.com-1f6feb)](https://www.autozyme.com)
[![Datasets](https://img.shields.io/badge/datasets-HuggingFace-ffce1c?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/elliotxie/autozyme-datasets)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speedups_dark.svg">
  <img alt="AutoZyme speedups across 20 new v0.3.3 phylogenetics and single-cell packages (1 CPU thread Linux) and core preprint library" src="docs/img/speedups_light.svg">
</picture>

**Left (new in v0.3.3):** Linux (Intel Xeon Gold 6448Y), **1 CPU thread**, median paired runs from each patch's `speedups_finalized.tsv` — every new patch is verified across **5 independent real datasets** (including 2 blind out-of-distribution cohorts) and independently audited in an isolated sandbox. **Right (core library, [preprint](https://www.biorxiv.org/content/10.64898/2026.06.12.731250v1) Figure 2):** Windows 11, AMD Ryzen 9 7950X, 4 threads, median of 3 runs; Seurat and Scanpy on 208k PBMCs, other tools on their representative benchmark data. Every speedup keeps outputs within the task's concordance check.

† The current release added its own speedup for this function. Measured against it: Seurat 6.0 `FindAllMarkers` 1.3× (1 thread) to 4× (8 threads), `RunPCA` 5.6–5.9×, `ScaleData` 2–4×, `FindVariableFeatures` 5.3–6.7×; Scanpy 1.13 `rank_genes_groups` 6–17× over its new illico backend, `pca` 1.8–6.8× over `covariance_eigh`, `highly_variable_genes` (`seurat_v3`, batch) 4.3–7.9× and `scale` 3.3–3.8× on one thread (merged upstream in `scverse/scanpy#4602`).

## Drop-in fast packages

Install one of these in place of the original package and run the same code. Same functions, same arguments, same results.

| Package | Replaces | Speedup | Measured against | Install |
|---|---|---|---|---|
| [fastmonocle](standalone/r/fastmonocle/) | Monocle 2 `orderCells()` | **42–2,411×**, peak memory O(N²) → near linear | monocle 2.42.0 (current) | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastmonocle", repos = BiocManager::repositories())` |
| [fastinfercnv](standalone/r/fastinfercnv/) | inferCNV `run(HMM = TRUE)` | **14–45×** | infercnv 1.30.0 (current) | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastinfercnv")` |
| [fastCellChat](standalone/r/fastCellChat/) | CellChat `computeCommunProb()` | **5.5–37×**, identical output | CellChat GitHub `main` (`75253cd`, current) | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastCellChat")` |
| [fastSoupX](standalone/r/fastSoupX/) | SoupX `autoEstCont()` + `adjustCounts()` | **8–19×** | SoupX 1.6.2 (current) | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastSoupX")` |

Linux (Intel Xeon Gold 6448Y), one thread. Each package README has the full timing table and how its output compares with the original.

## Using pre-built patches

Three steps in either language: **install**, **activate** a package or domain bundle, then call its functions exactly as before.

### R

```r
# install
remotes::install_github("ElliotXie/autozyme", subdir = "autozyme_r")

# activate one package, or a curated bundle (e.g. "scrna_core", "phylogenetics")
library(autozyme)
autozyme::activate("seurat")          # or "aucell", "batchelor", "bayesprism", "zinbwave", ...
autozyme::activate("phylogenetics")   # ape_ace, biogeobears, caper_pgls, corhmm, geiger, phytools_simmap, picante_sespd, rpanda

# run your existing code, now faster
markers <- FindAllMarkers(obj)
```

> The R package compiles C++ kernels at install. This only really trips up **Windows** (no built-in compiler): install [Rtools](https://cran.r-project.org/bin/windows/Rtools/) matching your R version first, or the build fails. macOS (Xcode Command Line Tools) and Linux (gcc) normally already have a compiler.

### Python

```python
# install
pip install autozyme

# activate one package, or a curated bundle (e.g. "scrna_core", "phylogenetics")
import autozyme
autozyme.activate("scanpy")           # or "liana", "pertpy", "harmonypy", "palantir", ...
autozyme.activate("phylogenetics")    # ete4, treetime, orthofinder

# run your existing code, now faster
sc.tl.rank_genes_groups(adata, "leiden")
```

Activate as many packages or domain bundles (`scrna_core`, `scrna_signaling`, `scrna_trajectory`, `scrna_spatial`, `phylogenetics`, `molecular_dynamics`, `climate`) as you need — only packages installed in your environment are activated. Run `autozyme::dashboard()` (R) or `python -m autozyme` (Python) to list all 54 available patches (32 R + 22 Python).

### New patches

| Patch | Speeds up | Speedup | Measured against | Activate |
|---|---|---|---|---|
| `milor` | miloR `calcNhoodDistance()` | **221–372×** on 1 thread, up to 902× on 8 | miloR 2.9.1 | `autozyme::activate("milor")` |
| `soupx` | SoupX `autoEstCont()` + `adjustCounts()` | **11–19×** on 1 thread | SoupX 1.6.2 | `autozyme::activate("soupx")` |

Linux (Intel Xeon Gold 6448Y), five single-cell datasets each. miloR distances match upstream within 1.4e-14; SoupX gives the same rho and sparse structure, with corrected counts within 4.6e-13. The same SoupX speedups also ship as the drop-in [fastSoupX](standalone/r/fastSoupX/).

## Optimizing a new function

AutoZyme can also optimize functions it doesn't ship yet, driven by any coding agent that can run shell commands ([Claude Code](https://claude.ai/code), [Codex](https://chatgpt.com/codex), [Cursor](https://cursor.com), and others). The examples below target Seurat's `FindAllMarkers`; swap in your own function and repo. Run it two ways.

### Autonomous (one session)

The manager agent runs the whole pipeline for you: it launches workers, waits for them, checks progress every 15 minutes, and advances through scaffold, init, validate, iterate, scaling, and package. Paste this to your agent:

```
Clone https://github.com/ElliotXie/autozyme.git,
install the CLI (pip install -e autozyme/autozyme_cli/).

I want to optimize FindAllMarkers from Seurat.
Repo: https://github.com/satijalab/seurat

Read and follow autozyme/autozyme_cli/zyme/prompts/manager/0_pipeline.md
```

Typical wall time is 4 to 10 hours, depending on the target function.

### Manual (phase by phase)

Scaffold the task, either by pasting the bootstrap prompt to your agent:

```
I want to speed up FindAllMarkers from Seurat using AutoZyme.
Clone https://github.com/ElliotXie/autozyme.git,
install the CLI (pip install -e autozyme/autozyme_cli/),
then read and follow autozyme/autozyme_cli/zyme/prompts/Bio/0_bootstrap.md
```

or by running the CLI yourself:

```bash
git clone https://github.com/ElliotXie/autozyme.git
cd autozyme && pip install -e autozyme_cli/

mkdir ../test_findallmarkers && cd ../test_findallmarkers
zyme init https://github.com/satijalab/seurat FindAllMarkers
```

Then paste each phase prompt in a fresh agent session:

1. **Init**: `prompts/1_init.md` fills the scaffold, picks datasets, and records baselines. Then run `zyme validate init`.
2. **Iterate**: `prompts/2_iterate.md` runs the 50-round optimization loop. Then run `zyme validate iterate`.
3. **Scaling validation**: `prompts/3_validate_scaling.md` checks OOD and threading robustness.
4. **Package**: `prompts/4_package.md` lifts the converged patch into `autozyme_r` or `autozyme_py`.

## Contributing

AutoZyme-Library grows by community demand, and contributions of every kind are welcome:

- **Request or vote** on what we optimize next at **[autozyme.com](https://www.autozyme.com)**: nominate a function or package, upvote the bottlenecks you hit most, and track requests through optimization, validation, and release.
- **Contribute a patch**: optimize a function yourself with the framework above, then open a pull request to add it to AutoZyme-Library.
- **Share feedback or report bugs**: open a [GitHub issue](https://github.com/ElliotXie/autozyme/issues) with ideas, comments, or problems.

## Datasets

Benchmark datasets are hosted on HuggingFace: [`elliotxie/autozyme-datasets`](https://huggingface.co/datasets/elliotxie/autozyme-datasets)

```bash
hf download elliotxie/autozyme-datasets \
  --repo-type dataset --include "single_cell/raw/pbmc68k.rds"
```

## Citation

```bibtex
@article{xie2026autozyme,
  title   = {AutoZyme: An Autonomous Agentic Framework to Optimize Bioinformatics Software},
  author  = {Xie, Elliot and Cheng, Lingxin and Cai, Yujia and Shireman, Jack and Kendziorski, Christina},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.06.12.731250},
  url     = {https://www.biorxiv.org/content/10.64898/2026.06.12.731250v1}
}
```
