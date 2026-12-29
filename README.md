# AutoZyme

**AutoZyme** is an autonomous multi-agent framework that makes scientific software run faster on ordinary CPUs while preserving validated scientific outputs. **AutoZyme-Library** now ships **66 drop-in accelerators** (38 R + 28 Python) plus **4 standalone R packages** across single-cell genomics, epigenomics & 3D genome, phylogenetics, spatial transcriptomics, structural biology, and more — up to **2,411×** on 1 CPU thread (`fastmonocle`) and **3,293×** on 8 CPU threads (`TOBIAS` raw cut-count kernel). Install pre-built patches, or run the framework to optimize a function it doesn't ship yet.

[![Preprint](https://img.shields.io/badge/preprint-bioRxiv-brightgreen)](https://www.biorxiv.org/content/10.64898/2026.06.12.731250v1)
[![Docs](https://img.shields.io/badge/docs-autozyme.com-brightgreen)](https://autozyme.com/docs/)
[![Website](https://img.shields.io/badge/website-autozyme.com-1f6feb)](https://www.autozyme.com)
[![Datasets](https://img.shields.io/badge/datasets-HuggingFace-ffce1c?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/elliotxie/autozyme-datasets)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speedups_dark.svg">
  <img alt="AutoZyme speedups across Epigenomics (10), Community (2), Phylogenetics (11), Single-cell (9) on 1 CPU thread Linux, and core preprint library" src="docs/img/speedups_light.svg">
</picture>

**Left & top-right (v0.3.4 Epigenomics & Community + v0.3.3 Phylogenetics & Single-cell, 32 packages):** Linux (Intel Xeon Gold 6448Y; AMD EPYC 9754 for 2 of 5 `phytools` 1T workloads incl. peak and `GSVA` 8T `large`/`ood_xlarge`), **1 CPU thread**, plotting each patch's **peak of recorded per-workload median speedup ratios** from its `speedups_finalized.tsv` (repetition counts and baseline reuse vary by task; see the tables below and each patch's `SCOPE.md`, where available, for full 5-workload ranges and caveats). Each package is evaluated across **5 real-data benchmark workloads** (including 2 designated out-of-distribution cohorts; some workloads share a source preparation or cohort, and selected OOD workloads were also exercised during validation/debugging where noted per task) and reviewed in an isolated sandbox. **Bottom-right (core library, [preprint](https://www.biorxiv.org/content/10.64898/2026.06.12.731250v1) Figure 2):** Windows 11, AMD Ryzen 9 7950X, 4 threads (`*` = measured at 1 thread), median across benchmark runs; Seurat and Scanpy on 208k PBMCs, other tools on their representative benchmark data.

† The current release added its own speedup for this function. Measured against it: Seurat 6.0 `FindAllMarkers` 1.3× (1 thread) to 4× (8 threads), `RunPCA` 5.6–5.9×, `ScaleData` 2–4×, `FindVariableFeatures` 5.3–6.7×; Scanpy 1.13 `rank_genes_groups` 1.9–6.9× over its new illico backend, `pca` 1.8–6.8× over `covariance_eigh`, `highly_variable_genes` (`seurat_v3`, batch) 4.3–7.9× and `scale` 3.3–3.8× on one thread (merged upstream in `scverse/scanpy#4602`).

## Drop-in fast packages

Install one of these in place of the original package and run the same code. Same functions, same arguments, validated concordance (see each package README for defaults, opt-outs, and numerical scope).

| Package | Replaces | Speedup | Measured against | Install |
|---|---|---|---|---|
| [fastmonocle](standalone/r/fastmonocle/) | Monocle 2 `orderCells()` (DDRTree) | **42–2,411×**, peak memory O(N²) → near linear (identical states, Spearman ≥ 0.9999999) | monocle 2.42.0 (current) | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastmonocle", repos = BiocManager::repositories())` |
| [fastinfercnv](standalone/r/fastinfercnv/) | inferCNV `run(HMM = TRUE, analysis_mode = "samples")` | **14–45×** with accelerated MCMC/clustering default (**1.1–9×** with full upstream MCMC + Ward clustering) | infercnv 1.30.0 (current) | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastinfercnv")` |
| [fastCellChat](standalone/r/fastCellChat/) | CellChat `computeCommunProb()` | **5.5–36×**, identical output | CellChat GitHub `main` (`75253cd`, current) | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastCellChat")` |
| [fastSoupX](standalone/r/fastSoupX/) | SoupX `autoEstCont()` + `adjustCounts()` | **8–19×** | SoupX 1.6.2 (current) | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastSoupX")` |

Linux (Intel Xeon Gold 6448Y), one thread. Each package README has the full timing table and how its output compares with the original.

## Using pre-built patches

Three steps in either language: **install**, **activate** a package or domain bundle, then call its functions exactly as before.

### R

```r
# install
remotes::install_github("ElliotXie/autozyme", subdir = "autozyme_r")

# activate one package, or a curated bundle (e.g. "scrna_core", "epigenomics", "phylogenetics")
library(autozyme)
autozyme::activate("seurat")          # or "gsva", "aucell", "batchelor", "bayesprism", "zinbwave", ...
autozyme::activate("epigenomics")     # chippeakanno, bsseq, cicero, archr, figr
autozyme::activate("phylogenetics")   # ape_ace, biogeobears, caper_pgls, corhmm, geiger, phytools_simmap, picante_sespd, rpanda

# run your existing code, now faster
library(Seurat)
markers <- FindAllMarkers(obj)
```

> The R package compiles C++ kernels at install. This only really trips up **Windows** (no built-in compiler): install [Rtools](https://cran.r-project.org/bin/windows/Rtools/) matching your R version first, or the build fails. macOS (Xcode Command Line Tools) and Linux (gcc) normally already have a compiler.

### Python

```python
# install
pip install autozyme

# activate one package, or a curated bundle (e.g. "scrna_core", "epigenomics", "phylogenetics")
import autozyme
autozyme.activate("scanpy")           # or "graphst", "liana", "pertpy", "harmonypy", "palantir", ...
autozyme.activate("epigenomics")      # cooler, cooltools, mustache, tobias, pycistopic
autozyme.activate("phylogenetics")    # ete4, treetime, orthofinder

# run your existing code, now faster
import scanpy as sc
sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon")
```

Activate as many packages or domain bundles (`scrna_core`, `scrna_signaling`, `scrna_trajectory`, `scrna_spatial`, `epigenomics`, `phylogenetics`, `molecular_dynamics`, `climate`) as you need — only packages installed in your environment are activated. Run `autozyme::dashboard()` in R (lists the 38 R patches) or `python -m autozyme` in Python (lists the 28 Python patches; 66 total), or browse the [full documentation and patch catalog](https://autozyme.com/docs/users/patch-catalog) at [autozyme.com/docs](https://autozyme.com/docs/).

### New in v0.3.4

All 12 new patches below were evaluated on Linux (Intel Xeon Gold 6448Y, plus AMD EPYC 9754 for `GSVA` 8T `large`/`ood_xlarge`; 1 / 4 / 8 CPU threads) across **5 real-data benchmark workloads** (including 2 designated out-of-distribution cohorts; see each patch's `SCOPE.md` for dataset details and scope limits) and reviewed in an isolated sandbox.

**Epigenomics & 3D Genome (`activate("epigenomics")`):**

| Patch | Upstream | 1T Linux speedup (5 real workloads) | Activate |
|---|---|---|---|
| `tobias` | tobias 0.17.5 `tobias_footprint_array()` | **426–1,231×** 1T (up to **3,293×** on 8T; raw cut-count kernel, 0-ULP; signed ~55–69×, wrapped CLI ~3×+) | `autozyme.activate("tobias")` |
| `bsseq` | bsseq 1.50.0 `BSmooth()` | **115–501×** 1T (up to **520×** on 4T/8T; WGBS blocks, coef err `≤ 1.7e-4`) | `autozyme::activate("bsseq")` |
| `figr` | FigR 0.1.0 `runGenePeakcorr()` | **110–284×** 1T (up to **341×** on 8T; sampled 173–455 genes, exact links, err `≤ 1.6e-15`) | `autozyme::activate("figr")` |
| `cicero` | cicero 1.29.2 `run_cicero()` | **54–143×** 1T (up to **553×** on 8T; pre-aggregated dense CDS, Jaccard 1.0 at `>0.25`, `q99 ≤ 2.62e-8`) | `autozyme::activate("cicero")` |
| `cooltools` | cooltools 0.7.1 `insulation()` | **55–98×** 1T (up to **385×** on 8T, exact boundaries) | `autozyme.activate("cooltools")` |
| `chippeakanno` | ChIPpeakAnno 3.49.0 `findOverlapsOfPeaks()` | **33–72×** 1T (100% `identical()` 7-component classed list) | `autozyme::activate("chippeakanno")` |
| `cooler` | cooler 0.12.1 `balance_cooler()` | **56–60×** 1T (up to **150×** on 8T; 0-ULP on single-chunk `<10M` px, `60M` cap) | `autozyme.activate("cooler")` |
| `mustache` | mustache_hic 1.3.3 `regulator()` | **32–45×** 1T (up to **72×** on 8T, Jaccard 1.0) | `autozyme.activate("mustache")` |
| `pycistopic` | pycisTopic 2.0a `run_cgs_models()` | **33–38×** 1T (peak-sampled `<8M` tokens, topics 5–12; aligned dominant = 1.0, `L1 q99 ≤ 1.2e-13`) | `autozyme.activate("pycistopic")` |
| `archr` | ArchR 1.0.3 `addPeak2GeneLinks()` | **25–30×** 1T (Linux paired multiome Arrow; obs. corr abs err `≤ 1.7e-14`, FDR abs err `≤ 2.5e-14`, gate `≤ 1e-3`) | `autozyme::activate("archr")` |

**Community Requests (`autozyme.com/suggest`):**

| Patch | Upstream | 1T Linux speedup (5 real workloads) | Activate |
|---|---|---|---|
| `gsva` | GSVA 2.7.28 `gsva(gsvaParam(..., kcdf="Gaussian"))` | **108–876×** 1T Intel Xeon (**18–380×** 4T/8T incl. AMD EPYC; approx. cubic Lagrange kernel, `r ≈ 1.000000`, `q99 ≤ 0.0007`)* | `autozyme::activate("gsva")` |
| `graphst` | GraphST 1.1.1 `GraphST.train()` | **8.8–36.3×** 1T (full-objective FP32 default; 1T `r ≥ 0.9984`, all-thread `r ≥ 0.9977`, `top-50 ≥ 0.9715`)** | `autozyme.activate("graphst")` |

\* `gsva` is strictly version-gated to archived Bioconductor snapshot `GSVA 2.7.28` with explicit `kcdf = "Gaussian"` on Unix; it uses an approximate cubic Lagrange CDF kernel with quantized gene ranks (with `maxDiff = FALSE`, rare near-ties between positive and negative enrichment extrema can reverse the score's sign, including scores appreciably different from zero). Other `GSVA` releases and default `kcdf = "auto"` delegate unchanged to upstream (see `autozyme_r/inst/patches/gsva/SCOPE.md`).
\** `graphst` defaults to full-objective 600-epoch FP32 training (`approx=False`, observed `r 0.9977–1.000`, `top-50 0.9716–1.000` across 1T/4T/8T); an explicit opt-in approximate mode (`autozyme.graphst.approx_mode()`) is available strictly for coarse exploratory prototyping (see `autozyme_py/src/autozyme/graphst/SCOPE.md`).

### New in v0.3.3

All 20 new patches below (plus existing `soupx`, which also ships standalone as `fastSoupX`) were evaluated on Linux (Intel Xeon Gold 6448Y, plus AMD EPYC 9754 for 2 of 5 `phytools` 1T workloads; 1 CPU thread, plus 4T/8T where applicable) across **5 real-data benchmark workloads** (including 2 designated out-of-distribution cohorts; see each patch's `SCOPE.md`, where available, for dataset details and scope limits) and reviewed in an isolated sandbox.

**Phylogenetics (`activate("phylogenetics")`):**

| Patch | Upstream | 1T Linux speedup (5 real workloads) | Activate |
|---|---|---|---|
| `picante_sespd` | picante 1.8.4 `ses.pd()` | **342–1,621×** (compensated sum + exact `.Random.seed`) | `autozyme::activate("picante_sespd")` |
| `phytools_simmap` | phytools 2.5.2 `make.simmap()` | **27–357×** (2 EPYC + 3 Xeon workloads; 0-ULP + exact `.Random.seed`) | `autozyme::activate("phytools_simmap")` |
| `caper_pgls` | caper 1.0.4 `pgls()` | **6.0–354×** | `autozyme::activate("caper_pgls")` |
| `geiger` | geiger 2.0.12 `fitContinuous()` | **5.0–116×** | `autozyme::activate("geiger")` |
| `ape_ace` | ape 5.8.1 `ace()` | **33–90×** | `autozyme::activate("ape_ace")` |
| `biogeobears` | BioGeoBEARS 1.1.4 `bears_optim_run()` | **18–47×** (0-ULP `lnL`) | `autozyme::activate("biogeobears")` |
| `rpanda` | RPANDA 2.5 `fit_bd()` / `fit_env()` | **5.2–33×** (exact MLE, rel likelihood diff `≤ 2.11e-15`) | `autozyme::activate("rpanda")` |
| `corhmm` | corHMM 2.10.5 `corHMM()` | **10.5–29×** (0-ULP `ll`/`AICc`/`solution` + exact `.Random.seed`) | `autozyme::activate("corhmm")` |
| `treetime` | treetime 0.12.1 `run()` | **13.3–19.2×** (pure Python/NumPy) | `autozyme.activate("treetime")` |
| `ete4` | ete4 4.4.0 tree comparisons | **9.0–16×** (0-ULP) | `autozyme.activate("ete4")` |
| `orthofinder` | OrthoFinder 3.2 `orthologs_from_gene_trees()` | **9.3–10.4×** (identical ortholog sets, gzip-1 `.tsv.gz`) | `autozyme.activate("orthofinder")` |

**Single-cell (`activate("scrna_core")` / `scrna_trajectory` / `scrna_spatial`):**

| Patch | Upstream | 1T Linux speedup (5 real workloads) | Activate |
|---|---|---|---|
| `aucell` | AUCell 1.28+ `AUCell_run()` | **127–199×** (208k cells: 513s → 3.2s; stochastic tie-sampling, global mean bias `≤ 2.6e-5`) | `autozyme::activate("aucell")` |
| `destiny` | destiny 3.27.0 `DiffusionMap()` | **12.3–58×** (up to 194× on 8T) | `autozyme::activate("destiny")` |
| `liana` | liana 2.1.2 `rank_aggregate()` | **7.2–22×** 1T (up to **42×** on 4T/8T, 0-ULP) | `autozyme.activate("liana")` |
| `bayesprism` | BayesPrism 2.2.3 `run.prism()` | **4.3–19.4×** (26× on a separate simulated tumor workload, 1 core; exact `.Random.seed`) | `autozyme::activate("bayesprism")` |
| `soupx` | SoupX 1.6.2 `autoEstCont()` + `adjustCounts()` | **11–19×** (also ships as [fastSoupX](standalone/r/fastSoupX/)) | `autozyme::activate("soupx")` |
| `batchelor` | batchelor 1.26.0 `fastMNN()` | **4.0–9.8×** 1T (up to 28× on 8T) | `autozyme::activate("batchelor")` |
| `zinbwave` | zinbwave 1.28+ `zinbFit()` | **3.1–9.3×** 1T (up to **24×** on 8T, 0-ULP) | `autozyme::activate("zinbwave")` |
| `pertpy` | pertpy 1.4.0 `Distance("edistance")` | **4.1–7.4×** 1T f64 (**8.4×** 1T / **13.7×** 8T f32) | `autozyme.activate("pertpy")` |
| `palantir` | palantir 1.4.6 `run_palantir()` | **2.7–4.1×** | `autozyme.activate("palantir")` |
| `harmonypy` | harmonypy 2.1.0 `run_harmony()` | **3.0–3.3×** 1T | `autozyme.activate("harmonypy")` |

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
