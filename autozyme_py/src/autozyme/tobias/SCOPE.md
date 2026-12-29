# `autozyme.tobias` — Scope & Performance Notes

- **Target**: `tobias.utils.signals.tobias_footprint_array` (also synchronizes `tobias.tools.score_bigwig.tobias_footprint_array` even when `score_bigwig` was imported before `activate("tobias")`).
- **Tested against**: `tobias 0.17.5` (Python 3.10–3.12, NumPy 1.26/2.4, Numba 0.61–0.68+).
- **Speedup Scope (Honest Disclosure)**:
  - **Kernel-level raw count signals** (5 real 10x PBMC / human brain / mouse cortex ATAC-seq cohorts on Platform R, 1.2–5.4 Mb tracks, 0.0 ULP bit-exact across all 15 attested cells): **425.7×–1,230.8× (1T)**, **715.6×–1,742.6× (4T)**, **1,365.4×–3,292.8× (8T)**.
  - **Kernel-level signed bias-corrected signals** (ATACorrect `*_corrected.bw` style dense signed signals): **~55×–69× (1T)**, 0.0 ULP bit-exact (unattested workstation PoC; dense negative chunks take the exact signed Van Herk path instead of sparse gap-skipping).
  - **End-to-end `TOBIAS ScoreBigwig` CLI**: Plain `TOBIAS ScoreBigwig` runs in its own interpreter without calling `autozyme.activate()`; activate via a Python wrapper (`autozyme.activate("tobias"); from tobias.tools.score_bigwig import run_scorebigwig`). End-to-end speedups include BigWig I/O and multiprocessing overhead (e.g., ~3×+ on 20,000 peaks once JIT cache is warm; smaller peak sets benefit directly now that top-level `_kernels.py` hits Numba's on-disk cache across processes).
- **Caching, Optional `numba`, & Parallelism**:
  - Top-level Numba kernels (`autozyme.tobias._kernels`) hit Numba's persistent disk cache across fresh processes (first cold compile ~10–15 s; warm subsequent processes load from disk cache in <1 s). Read-only filesystems automatically fall back to in-memory compilation (`cache=False`).
  - Full speed requires `numba` (`pip install autozyme[tobias]`). When `numba` is absent, activation emits a `RuntimeWarning` and uses the 0-ULP NumPy/SciPy fallback (~6×–12× on peak-sized regions).
  - Multi-threaded Numba `prange` engages for arrays with `L >= 65,536` bases and honors POSIX GNU OpenMP fork-safety guards (never initializing OpenMP during `activate()`).
