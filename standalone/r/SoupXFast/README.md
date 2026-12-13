# SoupXFast

A faster standalone version of [SoupX](https://github.com/constantAmateur/SoupX) (Matthew Daniel Young), with its slowest internals rewritten by [AutoZyme](https://github.com/ElliotXie/autozyme). It does not need the original package installed.

Not affiliated with or endorsed by the SoupX authors.

## Install

On Windows, building SoupXFast needs [Rtools](https://cran.r-project.org/bin/windows/Rtools/).

```r
remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/SoupXFast")
```

## Use

Use it exactly like SoupX:

```r
library(SoupXFast)

sc  <- load10X("path/to/cellranger/outs/")
sc  <- autoEstCont(sc)
out <- adjustCounts(sc)
```

The functions, arguments and outputs are the same as in SoupX.

## Results

SoupXFast is based on SoupX 1.6.2 (CRAN). SoupX's code has not changed since 1.6.2.

`autoEstCont()` followed by `adjustCounts()` on Linux (Intel Xeon Gold 6448Y, R 4.4.2, one thread, median of 2 runs); the `adjustCounts()` column times that step alone. OOD marks datasets outside the three AutoZyme development tiers.

| Data | Cells | SoupX 1.6.2 | SoupXFast | Speedup | `adjustCounts()` alone | Peak memory |
|---|---|---|---|---|---|---|
| PBMC 68k | 68,579 | 48.2 s | 4.1 s | 12× | 34.7 → 1.24 s (28×) | 7.0 → 2.5 GB |
| SPLiT-seq mouse brain | 156,049 | 131.7 s | 9.8 s | 13× | 109.4 → 3.70 s (30×) | 20.1 → 6.7 GB |
| PBMC (glaucoma atlas) | 207,952 | 225.3 s | 15.9 s | 14× | 190.5 → 6.26 s (30×) | 35.7 → 12.0 GB |
| IFN-β PBMC (OOD) | 6,548 | 6.2 s | 0.8 s | 8× | 4.0 → 0.16 s (26×) | 1.4 → 0.7 GB |
| Adult heart (OOD) | 86,264 | 118.8 s | 6.7 s | 18× | 102.8 → 3.07 s (33×) | 19.7 → 5.2 GB |
| Mouse gastrulation (OOD) | 139,331 | 478.0 s | 25.4 s | 19× | 417.7 → 10.9 s (38×) | 74.1 → 26.0 GB |

We compared SoupXFast with SoupX on the six datasets above, the bundled `PBMC_sc` and `scToy` data, and synthetic edge cases, with the same inputs and seed.

`autoEstCont()` gives the same contamination fraction (`rho`) and the same per-gene estimates (`fit$dd`). The posterior curve (`fit$posterior`) differs by at most 1e-15. `fit$markersUsed` has the same rows, with different row names.

`adjustCounts()` gives the same sparse structure (explicit zeros included), class, dimnames and random-number use as SoupX. The corrected counts differ by at most 4.6e-13 absolute across the six datasets (1.2e-13 on the bundled `PBMC_sc` as `dgCMatrix`); relative to the corrected value, by at most 2.3e-10 at the estimated contamination fraction and 9e-10 at a fraction of 0.3 (on values close to zero). The rewritten code adds and divides numbers in a different order, so the last bits can differ. With `roundToInt = TRUE` the rounded counts were identical in every case we ran.

`quickMarkers()` returns the same marker rows as SoupX. When several genes have the same tf-idf score within a cluster, they can be listed in a different order.

`estimateNonExpressingCells()` gives identical results.

Messages and warnings differ in two places: with `verbose > 1`, `adjustCounts()` does not print the per-cluster "Expanding cluster" lines; and SoupX triggers a Matrix deprecation warning (`'giveCsparse' is deprecated`) on the default path, which SoupXFast does not.

## What changed

The original SoupX source is kept as it is, apart from the package name. Every replacement is in [`R/zzz_autozyme.R`](R/zzz_autozyme.R), with C++ kernels in [`src/SoupXFast.cpp`](src/SoupXFast.cpp). The replacements cover:

- `adjustCounts()`: per-cluster aggregation, the cluster-level subtraction, and the final subtraction;
- `expandClusters()`, which spreads each cluster's soup counts over its cells;
- `autoEstCont()`: cluster aggregation, confidence intervals and the posterior;
- `quickMarkers()`;
- `estimateNonExpressingCells()` for single-gene sets (as used by `autoEstCont()`).

Other inputs run SoupX's original code: `clusters = FALSE`, clusters that are not a character vector named in the column order of the count matrix, count matrices other than `dgCMatrix` (such as the `dgTMatrix` in `scToy` and `PBMC_sc`), and multi-gene sets in `estimateNonExpressingCells()`. `method = "soupOnly"` and `"multinomial"` use SoupX's cell-level code with the faster cluster steps.

## Citation

If you use SoupXFast, please cite both SoupX and AutoZyme:

- Young MD, Behjati S. SoupX removes ambient RNA contamination from droplet-based single-cell RNA sequencing data. GigaScience 9(12), giaa151 (2020). https://doi.org/10.1093/gigascience/giaa151
- Xie E, Cheng L, Cai Y, Shireman J, Kendziorski C. AutoZyme: An Autonomous Agentic Framework to Optimize Bioinformatics Software. bioRxiv (2026). https://doi.org/10.64898/2026.06.12.731250

## License

GPL-2, as SoupX.
