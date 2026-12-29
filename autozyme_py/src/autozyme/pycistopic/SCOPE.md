# autozyme `pycistopic` (Python) — supported parameter scope

This patch accelerates `pycisTopic.lda_models.run_cgs_models` (collapsed Gibbs sampling LDA topic modeling) via a Numba-compiled CGS sampler and thread-aware worker orchestration.

## `pycisTopic.lda_models.run_cgs_models`

- **In-scope output equivalence:** `numerically_close` (exact dominant-topic alignment and sub-`1e-12` posterior L1 error on validated workloads)
- **Validated against:** `pycisTopic 2.0a (787ce422)` on Linux (Intel Xeon Gold 6448Y), 1 / 4 / 8 CPU threads.
- **Validated workloads:** Five real 10x single-cell ATAC datasets (peak-sampled matrices with 0.45M–1.75M cell-region pairs, topic grids 5–12):
  - `small`: `atac_pbmc_1k_nextgem` (37.6× 1T, 20.6× 4T, 16.8× 8T)
  - `medium`: `atac_pbmc_5k_nextgem` (34.9× 1T, 18.0× 4T, 13.6× 8T)
  - `large`: `atac_pbmc_10k_nextgem` (34.1× 1T, 16.2× 4T, 12.1× 8T)
  - `ood_large`: `human_brain_3k` (34.0× 1T, 16.8× 4T, 13.1× 8T)
  - `ood_xlarge`: `atac_v1_adult_brain_fresh_5k` (32.9× 1T, 17.1× 4T, 12.3× 8T)
- **Observed parity across finalized tiers:** `dominant_agreement = 1.0`, `posterior_spearman = 1.0`, `metadata_exact = 1.0`, `quality_scaled_error = 0.0`, and `posterior_l1_q99 ≤ 1.2e-13` (0.0 on the finalized 5-tier matrix).
- **Workload & scaling caveats:**
  - The AVX-512 / fast Numba collapsed Gibbs sampler path activates for matrices under the 8M token threshold (`< 8M` non-zero peak-cell tokens) and standard `run_cgs_models` topic-modeling parameters.
  - On full-peak, un-subsampled scATAC matrices above the peak-sampled regime, speedup is lower because memory footprint and token sweeps dominate: independent workstation sampler-only checks measured `2.5×` on 8.43M adult-brain pairs and `13.1×` on 7.41M PBMC pairs.
  - Requires `numba` and `threadpoolctl>=3.5` (install with `pip install 'autozyme[pycistopic]'` or `pip install 'autozyme[epigenomics]'`). If Numba kernel compilation fails or Numba is unavailable, `autozyme.activate("pycistopic")` returns `False` and leaves upstream `pycisTopic` untouched.
- **Out-of-scope behavior:** Unsupported argument combinations or oversized/non-standard inputs fall back to upstream `pycisTopic.lda_models.run_cgs_models`.
