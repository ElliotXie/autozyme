# fastCellChat

A faster standalone version of [CellChat](https://github.com/jinworks/CellChat) (Suoqin Jin), with `computeCommunProb()` rewritten by [AutoZyme](https://github.com/ElliotXie/autozyme). It does not need the original package installed.

Not affiliated with or endorsed by the CellChat authors.

## Install

On Windows, building fastCellChat needs [Rtools](https://cran.r-project.org/bin/windows/Rtools/).

```r
remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastCellChat")
```

## Use

Use it exactly like CellChat:

```r
library(fastCellChat)

cellchat <- createCellChat(object = data.input, meta = meta, group.by = "labels")
cellchat@DB <- CellChatDB.human
cellchat <- subsetData(cellchat)
cellchat <- identifyOverExpressedGenes(cellchat)
cellchat <- identifyOverExpressedInteractions(cellchat)
cellchat <- computeCommunProb(cellchat)
```

The functions, arguments and outputs are the same as in CellChat.

## What is faster

`computeCommunProb()` for single-cell data (`datatype = "RNA"`) with the default `type = "triMean"`:

- per-group trimeans and the `nboot` permutation averages are computed in C++, the permutations in one batched call;
- ligand, receptor, complex and cofactor lookups are resolved once, before the permutation loop;
- the communication probabilities and the permutation comparisons run in C++.

The permutations come from the same `set.seed(seed.use)` draw as in CellChat. Other settings (`type` other than `"triMean"`, `population.size = TRUE`, spatial data) run CellChat's own code.

The C++ kernels use OpenMP where the compiler supports it. The thread count is `options(fastCellChat.threads = n)`, else `OMP_NUM_THREADS`, else up to 4. `options(fastCellChat.fast = FALSE)` runs CellChat's own code for every call.

## Results

fastCellChat is based on CellChat 2.2.0.9001 (GitHub `jinworks/CellChat`, commit `75253cd`, 2026-03-04).

Time of `computeCommunProb(type = "triMean", nboot = 100, seed.use = 1)` on Linux (Intel Xeon Gold 6448Y, R 4.4.2), one thread, each run in a fresh process, median of 2 rounds:

| data | cells | groups | L-R pairs | CellChat | fastCellChat | speedup |
|---|---|---|---|---|---|---|
| IFN-β PBMC (2k subsample) | 1,894 | 16 | 407 | 18.6 s | 0.68 s | 27x |
| PBMC 68k (2k subsample) | 1,964 | 16 | 861 | 50.8 s | 1.43 s | 36x |
| Tabula Muris Senis SS2 (3k subsample) | 3,312 | 42 | 2,549 | 162.9 s | 8.4 s | 19x |
| Adult heart, 30k cells | 31,300 | 34 | 3,053 | 301.8 s | 37.8 s | 8.0x |
| Adult heart, 80k cells | 86,264 | 34 | 3,111 | 652.9 s | 118.9 s | 5.5x |

Peak memory on the 80k-cell data is 5.8 GB, against 12.5 GB for CellChat.

Compared with CellChat at that commit, on the five datasets above (one thread) and on synthetic data (600 cells, 6 groups, 958 L-R pairs; default settings, `seed.use = 7, nboot = 50`, `Kh = 1, n = 2`, and `raw.use = FALSE`; 1 and 4 threads):

`net` (`prob` and `pval`), `options$parameter` and the random-number state after the call are identical (`identical()` is `TRUE`). The C++ code does its sums and products in the same order and precision as CellChat's R code, so it rounds the same way.

## Citation

If you use fastCellChat, please cite CellChat and AutoZyme:

- Jin S et al. CellChat for systematic analysis of cell–cell communication from single-cell transcriptomics. *Nature Protocols* (2024). <https://www.nature.com/articles/s41596-024-01045-4>
- AutoZyme preprint: <https://doi.org/10.64898/2026.06.12.731250>

## License

GPL-3, as CellChat. The original license and copyright notice are kept in `LICENSE`.
