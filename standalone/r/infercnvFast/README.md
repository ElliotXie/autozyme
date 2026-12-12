# infercnvFast

A faster standalone version of [inferCNV](https://github.com/broadinstitute/inferCNV) (Broad Institute), with its slowest internals rewritten by [AutoZyme](https://github.com/ElliotXie/autozyme). It does not need inferCNV installed.

The same speedups are also available as a patch on an installed inferCNV: install the `autozyme` R package and call `autozyme::activate("infercnv")`.

Not affiliated with or endorsed by the Broad Institute.

## Install

infercnvFast needs [JAGS](https://mcmc-jags.sourceforge.io/) 4.x, like inferCNV. On Windows, building it also needs [Rtools](https://cran.r-project.org/bin/windows/Rtools/).

```r
remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/infercnvFast")
```

## Use

Use it exactly like inferCNV:

```r
library(infercnvFast)

obj <- CreateInfercnvObject(raw_counts_matrix = counts,
                            annotations_file  = annotations,
                            gene_order_file   = gene_order,
                            ref_group_names   = c("normal"))
obj <- run(obj, cutoff = 1, out_dir = "out", cluster_by_groups = TRUE,
           denoise = TRUE, HMM = TRUE)
```

The functions, arguments and output files are the same as in inferCNV.

### Options

Two steps are shortened by default. Each can be switched back to inferCNV's own code:

```r
options(infercnvFast.mcmc = "full")          # default "fast"
options(infercnvFast.subclusters = "exact")  # default "skip"
```

- **Bayesian network sampler** (`infercnvFast.mcmc`). inferCNV runs rjags with 6 chains (3 for `i3`), 500 adaptation steps, 200 burn-in steps and 1,000 iterations, and keeps only the posterior means. The default `"fast"` runs 3 chains (started at the lowest, middle and highest state), 500 adaptation steps, no burn-in and 20 iterations. `"full"` runs inferCNV's sampler unchanged.
- **Cell order within groups** (`infercnvFast.subclusters`). With `analysis_mode = "samples"`, inferCNV clusters each group's cells (distance matrix + Ward) only to order them in the heatmap. The default `"skip"` keeps the cells in input order and stores a flat tree with that order, so the heatmap and dendrogram files are still written. `"exact"` runs inferCNV's clustering. Other analysis modes always use inferCNV's code.

## Results

infercnvFast is based on inferCNV 1.30.0 (Bioconductor 3.24). inferCNV's code has not changed since 1.24.0.

`run()` with `HMM = TRUE`, `analysis_mode = "samples"` and one thread, on Linux (Intel Xeon Gold 6448Y; one run per setting, 4 to 5 runs at a time on separate cores):

| Data | inferCNV 1.30.0 | infercnvFast (default) | `subclusters = "exact"` | `mcmc = "full"`, `subclusters = "exact"` |
|---|---|---|---|---|
| Melanoma, tiny (499 cells) | 140 s | 10.3 s (14x) | 11.3 s (12x) | 15.3 s (9x) |
| Melanoma (4,139 cells) | 435 s | 26.2 s (17x) | 82.3 s (5.3x) | 261 s (1.7x) |
| Head and neck (5,370 cells) | 976 s | 38.6 s (25x) | 114 s (8.5x) | 800 s (1.2x) |
| Glioblastoma (12,003 cells) | 795 s | 17.5 s (45x) | 630 s (1.3x) | 627 s (1.3x) |
| Breast (47,058 cells) | 3026 s | 101 s (30x) | 136 s (22x) | 2651 s (1.1x) |

With the same seed, in all four settings and on all five datasets:
- the HMM predictions (`pred_cnv_genes.dat`, `pred_cnv_regions.dat`, `genes_used.dat`) are byte-identical to inferCNV;
- the final CNV calls after the Bayesian network filter (`HMM_CNV_predictions.*.pred_cnv_genes.dat` and `pred_cnv_regions.dat`) are byte-identical to inferCNV. Glioblastoma had no HMM CNVs, so this step did not run there;
- the expression matrices differ by at most 1.2e-14. The rewritten kernels add numbers in a different order, so the last bits can differ;
- `cell_groupings` lists the same cells in the same groups. With `subclusters = "exact"` it is byte-identical; with the default `"skip"` the cells within each group are in input order.

The default sampler was also run three times against the full sampler on four of the datasets: every final CNV call was the same in every pair. inferCNV does not seed rjags (`set.seed()` does not reach JAGS), so the Bayesian network step can vary between runs of inferCNV itself (this has been reported for `analysis_mode = "subclusters"` on the bundled example). These matches were observed with `analysis_mode = "samples"`; they are not a guarantee.

On the bundled oligodendroglioma example, with `subclusters = "exact"`, the tumor subclusters and HMM outputs are byte-identical to inferCNV in both `analysis_mode = "samples"` and `"subclusters"`, with denoising.

## What changed

The original inferCNV package source is kept as it is, apart from the package name and the removed `gc()` calls in `run()`. The repository's helper scripts, examples, WDL and Docker files are not included. Every replacement is in [`R/zzz_autozyme.R`](R/zzz_autozyme.R), with C++ kernels in [`src/infercnvFast.cpp`](src/infercnvFast.cpp). The replacements cover:

- smoothing by chromosome;
- depth normalization;
- the log transform and its inverse;
- reference subtraction, centering and clipping;
- hidden-spike simulation (same random draws as inferCNV);
- the Viterbi decoder;
- HMM state consensus and CNV region building;
- Bayesian-network post-processing;
- the rjags sampler settings and the cell ordering step (see Options).

## Citation

If you use infercnvFast, please cite both inferCNV and AutoZyme:

- inferCNV of the Trinity CTAT Project. https://github.com/broadinstitute/inferCNV
- Xie E, Cheng L, Cai Y, Shireman J, Kendziorski C. AutoZyme: An Autonomous Agentic Framework to Optimize Bioinformatics Software. bioRxiv (2026). https://doi.org/10.64898/2026.06.12.731250

## License

BSD 3-clause, as inferCNV. The original copyright notice is in [LICENSE](LICENSE).
