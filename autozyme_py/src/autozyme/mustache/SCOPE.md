# `autozyme.mustache` — Scope & Performance Notes

- **Target**: `mustache.mustache.regulator` (and internal `read_mcooler`, `read_cooler`, `normalize_sparse`, `mustache` cis loop-calling pipeline).
- **Tested against**: `mustache` (`ay-lab/mustache`, Python 3.12, NumPy 1.26.4, SciPy 1.15.3, Numba 0.65+, h5py 3.8–3.16, `threadpoolctl >= 3.5`). Install optional dependencies via `pip install autozyme[mustache]`.
- **Attested Speedups (Platform R, 5 real mouse/human balanced `.mcool` cohorts × 1T/4T/8T)**:
  - **1T** (`mustache-attest-20261227T194749`): **32.1×–44.7×** (`large` 1 kb `1193.6s → 27.40s`, `small` 5 kb `114.0s → 2.87s`, `ood_large` HFF `80.4s → 1.80s`).
  - **4T** (`mustache-fix-a1ea1a27`): **44.5×–61.7×** (`large` `455.1s → 7.37s`, `small` `44.1s → 0.87s`, `ood_large` `37.3s → 0.64s`).
  - **8T** (`mustache-fix-a1ea1a27`): **36.8×–72.0×** (`large` `326.0s → 4.54s`, `medium` `71.5s → 1.65s`, `small` `32.2s → 0.66s`).
  - **Exactness & Memory (balanced `.cool`/`.mcool` maps)**: `loop_jaccard = 1.0`, `scale_exact = 1.0`, `fdr_spearman = 1.0`, `fdr_max_abs <= 6.50e-13`; peak RAM reduced **47%–55%**.
- **Scope & Edge Cases**:
  - Headline figures cover cis loop calling on balanced `.cool` / `.mcool` inputs (supporting multiplicative weights and Cooler divisive columns `KR`, `VC`, `VC_SQRT`).
  - Text contact maps delegate file reading to upstream `read_pd`, then run the accelerated `normalize_sparse` (deduplicating mirrored `(i,j)`/`(j,i)` rows with exact last-write-wins semantics) and `mustache` detector. `.hic` files and `trans` loop calling delegate `regulator` to upstream (~1×).
  - Unbalanced integer count maps have exact-zero tie sensitivity (`val == 0.0` vs `1e-15`) even across upstream OpenBLAS kernels (Haswell vs Nehalem); exact `loop_jaccard = 1.0` parity is verified for balanced maps.
  - Multi-threaded tile execution requires verified BLAS single-thread limiting (`threadpoolctl >= 3.5` / OpenBLAS limiter) to prevent nested BLAS thread oversubscription; if BLAS limiting cannot be verified, the patch warns and restricts outer tile work to 1 worker.
