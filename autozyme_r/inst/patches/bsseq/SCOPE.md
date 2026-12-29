# `autozyme.bsseq` — Scope & Performance Notes

- **Target**: `bsseq::BSmooth` (in-memory matrix `BSseq` objects).
- **Tested against**: `bsseq 1.50.0` (and verified identical to `1.46.0` / `1.49.2`), `locfit 1.5-9.12`, R 4.4 / 4.5.
- **Speedup Scope (Platform R, 5 real Roadmap Epigenomics WGBS cohorts × 1T/4T/8T)**:
  - **Whole-genome bisulfite sequencing (WGBS, standard `ns >= 50`, `h >= 1000`, base matrix assays)**: **116.4×–501.3× (1T)**, **436.8×–520.1× (4T)**, **250.9×–516.0× (8T)** (`metadata_exact = 1`, `coef_pearson = 1.0`, `coef_max_abs <= 1.68e-4`, peak RAM -85% to -87%).
  - **Clustered CpG-island / RRBS / capture data & narrow smoothing windows (`ns < 50` or `h < 1000`)**: Automatically routed to the exact parallel `locfit.raw` + $O(N)$ Hermite R path honoring caller `BPPARAM` (**~1.5×–2.5×** faster than upstream with `coef_max_abs <= 2.3e-13` across all tested RRBS/narrow-window cohorts).
  - **`DelayedMatrix`, HDF5-backed assays, `keep.se = TRUE`, or non-single-machine `BPPARAM`**: Silently delegate to unmodified upstream `bsseq::BSmooth` (~1× speed, exact upstream behavior).
- **Diagnostics & Fork Safety**:
  - Native C++ OpenMP regions include a POSIX `getpid()` fork guard and `R_CheckUserInterrupt()`.
  - Native fits omit upstream `locfit` convergence warnings on cleanly fitted WGBS blocks (blocks routed to `locfit.raw` preserve warnings).
