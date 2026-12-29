# autozyme `figr` (R) — supported parameter scope

This patch accelerates `FigR::runGenePeakcorr` (cis peak-to-gene correlation with chromVAR-matched background peak testing) via a native C++ / OpenMP sparse correlation and background-sampling kernel.

## `FigR::runGenePeakcorr`

- **In-scope output equivalence:** `numerically_close` (observed `r_obs_max_abs ≤ 1.25e-16`, `pval_max_abs ≤ 1.56e-15`, `links_exact = 1.0`, `calls_exact = 1.0`, `r_obs_pearson = 1.0`, `pval_spearman = 1.0`; `0.0` median max-abs error on the finalized 5-tier matrix)
- **Validated against:** `FigR 0.1.0` on Linux (Intel Xeon Gold 6448Y), 1 / 4 / 8 CPU threads.
- **Validated workloads:** Five real 10x single-cell Multiome cohorts (sampled workloads: 1,200–2,600 nuclei and 173–455 selected genes, 1,805–4,208 gene-peak pairs):
  - `small`: `pbmc_unsorted_3k` (113.5× 1T, 119.4× 4T, 100.8× 8T)
  - `medium`: `pbmc_granulocyte_sorted_10k` (110.0× 1T, 87.9× 4T, 69.2× 8T)
  - `large`: `pbmc_unsorted_10k` (175.6× 1T, 105.3× 4T, 86.7× 8T)
  - `ood_large`: `human_brain_3k` (175.5× 1T, 299.0× 4T, 340.6× 8T)
  - `ood_xlarge`: `lymph_node_lymphoma_14k` (283.6× 1T, 202.7× 4T, 141.0× 8T)
- **Supported scope & platform caveats:**
  - Accelerates `dgCMatrix` ATAC (`RangedSummarizedExperiment`) and `dgCMatrix` or dense base-matrix RNA inputs.
  - The fused chromVAR background-peak sampling fast path requires `"counts"` as the first assay of `ATAC.se`; otherwise the patch falls back to upstream background sampling.
  - When `bias` is not pre-populated in `rowData(ATAC.se)`, a matching `BSgenome` package is required (matching upstream `FigR`). On Linux, GC bias computation uses a native `.2bit` reader; on Windows, GC bias calculation delegates to upstream `chromVAR::addGCBias`.
- **Out-of-scope behavior:** Falls back cleanly to upstream `FigR::runGenePeakcorr`.
