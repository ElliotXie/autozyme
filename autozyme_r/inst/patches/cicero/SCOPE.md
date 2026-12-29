# autozyme `cicero` (R) — supported parameter scope

This patch accelerates `cicero::run_cicero` (distance-penalized graphical lasso co-accessibility estimation) with a native C++ / OpenMP solver for per-window graphical lasso and covariance assembly.

## `cicero::run_cicero`

- **In-scope output equivalence:** `numerically_close` (`link_jaccard = 1.0` at `coaccess > 0.25`, `score_pearson = 1.0`, `score_q99_abs ≤ 2.62e-8`, `0.0` on finalized 5-tier matrix)
- **Validated against:** `cicero 1.29.2` on Linux (Intel Xeon Gold 6448Y), 1 / 4 / 8 CPU threads.
- **Validated workloads:** Five pre-aggregated single-cell ATAC datasets (4–16 autosome workloads, Monocle 2 `CellDataSet` dense double expression matrix):
  - `small`: `PBMC_1k` (142.6× 1T, 403.5× 4T, 533.4× 8T)
  - `medium`: `PBMC_5k` (139.6× 1T, 402.6× 4T, 552.7× 8T)
  - `large`: `PBMC_10k` (89.9× 1T, 259.7× 4T, 363.3× 8T)
  - `ood_large`: `Human_brain_3k` (62.7× 1T, 172.2× 4T, 224.6× 8T)
  - `ood_xlarge`: `Mouse_cortex_5k` (53.7× 1T, 134.2× 4T, 197.0× 8T)
- **Supported scope & fallback behavior:**
  - Targets Monocle 2 `CellDataSet` objects holding a pre-aggregated dense `double` expression matrix. Monocle 3 `cell_data_set` inputs or non-standard matrix representations delegate automatically to upstream `cicero::run_cicero`.
  - If any genomic window hits the 10,000-iteration inner graphical lasso cap in the native solver, the patch restores `.Random.seed` and replays the entire call through upstream `cicero::run_cicero` to guarantee fidelity.
- **Out-of-scope behavior:** Falls back cleanly to upstream `cicero::run_cicero`.
