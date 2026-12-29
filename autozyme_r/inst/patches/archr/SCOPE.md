# autozyme `archr` (R) — supported parameter scope

This patch accelerates `ArchR::addPeak2GeneLinks` (peak-to-gene linkage across paired single-cell ATAC + RNA multiome Arrow files) using a native C++ HDF5/OpenMP aggregation and correlation kernel.

## `ArchR::addPeak2GeneLinks`

- **In-scope output equivalence:** `numerically_close` (observed `correlation_max_abs ≤ 1.70e-14`, `fdr_max_abs ≤ 2.43e-14`, `assays_exact = 1.0`, `calls_exact = 1.0`, `features_exact = 1.0`; `0.0` median max-abs error on the finalized 5-tier matrix; task validation gate `≤ 1e-3`)
- **Validated against:** `ArchR 1.0.3` on Linux (Intel Xeon Gold 6448Y), 1 / 4 / 8 CPU threads.
- **Validated workloads:** Five paired 10x single-cell Multiome (ATAC + Gene Expression) single-Arrow projects with integer RNA count matrices:
  - `small`: `pbmc_unsorted_3k` (29.9× 1T, 31.2× 4T, 24.3× 8T)
  - `medium`: `pbmc_granulocyte_sorted_10k` (24.8× 1T, 26.6× 4T, 22.7× 8T)
  - `large`: `pbmc_unsorted_10k` (27.4× 1T, 28.5× 4T, 23.3× 8T)
  - `ood_large`: `human_brain_3k` (25.0× 1T, 28.0× 4T, 25.2× 8T)
  - `ood_xlarge`: `lymph_node_lymphoma_14k` (26.9× 1T, 27.4× 4T, 25.3× 8T)
- **Supported scope & platform caveats:**
  - Fast path targets Linux paired multiome single-Arrow projects with integer RNA counts (`GeneExpressionMatrix`). Conventional scATAC + scRNA integration workflows using normalized floating-point `GeneIntegrationMatrix` or multi-Arrow layouts outside the native fast-path guards delegate to upstream `ArchR::addPeak2GeneLinks`.
  - On Windows, the native HDF5/serialization fast path is disabled and calls delegate to upstream `ArchR::addPeak2GeneLinks`.
- **Out-of-scope behavior:** Falls back cleanly to upstream `ArchR::addPeak2GeneLinks`.
