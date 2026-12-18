# fastmonocle

A faster standalone version of [Monocle 2](https://github.com/cole-trapnell-lab/monocle-release) (Bioconductor package `monocle`, Trapnell lab), with the slow step of `orderCells()` rewritten by [AutoZyme](https://github.com/ElliotXie/autozyme). It does not need the original package installed.

Not affiliated with or endorsed by Cole Trapnell or the Trapnell lab.

## Install

On Windows, building fastmonocle needs [Rtools](https://cran.r-project.org/bin/windows/Rtools/). Some dependencies come from Bioconductor:

```r
remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastmonocle",
                        repos = BiocManager::repositories())
```

## Use

Use it exactly like monocle:

```r
library(fastmonocle)

cds <- estimateSizeFactors(cds)
cds <- reduceDimension(cds, max_components = 2, reduction_method = "DDRTree")
cds <- orderCells(cds)
cds <- orderCells(cds, root_state = 3)
```

The functions, arguments and returned objects are the same as in monocle.

## Results

fastmonocle is based on monocle 2.42.0 (Bioconductor 3.24). Monocle 2 has not changed since 2019.

`orderCells()` on Linux (Intel Xeon Gold 6448Y, one thread, median of 2 runs):

| Data | monocle 2.42.0 | fastmonocle | Peak memory |
|---|---|---|---|
| IFN-beta PBMCs, 3,000 cells | 14.3 s | 0.34 s (42x) | 1.6 → 0.4 GB |
| IFN-beta PBMCs, 7,000 cells | 74.1 s | 0.44 s (170x) | 7.3 → 0.5 GB |
| PBMC 68k, 14,000 cells | 247.7 s | 0.65 s (381x) | 28.5 → 0.7 GB |
| Glaucoma retina, 21,000 cells | 608.6 s | 0.87 s (703x) | 63.6 → 1.1 GB |
| Mouse gastrulation, 28,000 cells | 878.7 s | 1.08 s (817x) | 105.1 → 2.9 GB |
| Tabula Muris Senis, 42,000 cells | 3,558 s | 1.48 s (2,411x) | 298.4 → 3.1 GB |

All six datasets run fastmonocle's fast path. Inputs that fall back to monocle's own code for the tree (see below) run at monocle's speed and memory.

monocle's memory grows with the square of the number of cells; fastmonocle's grows roughly linearly.

`orderCells()` on a DDRTree reduction was compared with monocle on real data (IFN-beta PBMCs, 3,000 and 7,000 cells; PBMC 68k, 14,000 cells), with and without `root_state` and with `reverse = TRUE`, and with default arguments on the three larger datasets in the timing table:
- `State`, `reducedDimS/K/W/A`, `minSpanningTree`, `cellPairwiseDistances`, the projections, `root_cell` and `branch_points` are byte-identical;
- `Pseudotime` differs by at most 1.7e-6 (7e-8 of its range) on the first three datasets and 6.1e-6 on the larger ones; up to 1.4% of cells change rank among near-equal Pseudotime values (Spearman correlation 0.9999999 or higher);
- the projected-cell tree `pr_graph_cell_proj_tree` differs among cells projected onto the same point.

Cells projected onto the same point have several equally short trees, and monocle picks one by the order of igraph's heap. fastmonocle attaches each such cell to the first cell at that point, so path lengths can differ by multiples of the smallest distance. When all projected points are distinct, every output, the tree included, is byte-identical.

When the tree is not unique in other ways (tied distances), or when many cells share points, fastmonocle runs monocle's own code for that step, at monocle's speed, and every output is byte-identical.

## What changed

The original monocle source is kept as it is, apart from the package name. Every replacement is in [`R/zzz_autozyme.R`](R/zzz_autozyme.R), with C++ kernels in [`src/monocle2_order_cells.cpp`](src/monocle2_order_cells.cpp).

For DDRTree reductions, `orderCells()` projects each cell onto the principal graph and links the projected cells with a minimum spanning tree. Monocle builds the full cell-by-cell distance matrix and a complete graph for this, which costs O(N^2) time and memory. fastmonocle computes the Euclidean minimum spanning tree with a k-d tree instead. The tree walk that assigns Pseudotime and State uses plain arrays instead of one igraph call per cell.

`orderCells()` also works with igraph 2.1 and later, where monocle stops with an error in `graph.dfs()` and `nei()`. Wherever fastmonocle runs monocle's own code (the fallback cases, other reduction types, and the two options below), it runs it with those two calls replaced.

Two small changes sit on top of the AutoZyme patch: the projected-cell tree keeps monocle's edge order, and the choice between a cell's candidate projections compares distances exactly as `dist()` computes them. `options(fastmonocle.variant = "asis")` turns them off and runs the patch as AutoZyme shipped it.

ICA and SimplePPT reductions, and all other monocle functions, are unchanged. To run monocle's original code for `orderCells()`, set `options(fastmonocle.fast = FALSE)`; on igraph 2.1 and later it runs with the two igraph calls replaced.

## Citation

If you use fastmonocle, please cite Monocle 2 and AutoZyme:

- Trapnell C, Cacchiarelli D, Grimsby J, et al. The dynamics and regulators of cell fate decisions are revealed by pseudotemporal ordering of single cells. Nature Biotechnology 32, 381–386 (2014). https://doi.org/10.1038/nbt.2859
- Qiu X, Mao Q, Tang Y, et al. Reversed graph embedding resolves complex single-cell trajectories. Nature Methods 14, 979–982 (2017). https://doi.org/10.1038/nmeth.4402
- Qiu X, Hill A, Packer J, et al. Single-cell mRNA quantification and differential analysis with Census. Nature Methods 14, 309–315 (2017). https://doi.org/10.1038/nmeth.4150
- Xie E, Cheng L, Cai Y, Shireman J, Kendziorski C. AutoZyme: An Autonomous Agentic Framework to Optimize Bioinformatics Software. bioRxiv (2026). https://doi.org/10.64898/2026.06.12.731250

## License

Artistic-2.0, as monocle.
