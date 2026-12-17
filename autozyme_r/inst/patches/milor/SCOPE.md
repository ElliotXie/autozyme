# autozyme `milor` (R) — supported parameter scope

This patch accelerates the function(s) below but is **validated only for a
specific parameter envelope**. Within that envelope the fast path reproduces the
upstream result (to the stated output-equivalence class); outside it, behavior
is one of: falls back to upstream, raises, or — for a few documented
approximations — silently approximates.

Supported parameters (e.g. `n_comps` / `npcs`, resolution, the data itself) can
be set freely. Only the parameters listed under each entry change behavior.

_Auto-generated from `scripts/patch_scope.tsv`. Do not edit by hand — run
`scripts/gen_scope_docs.py`._


## Tested environment

Linux Platform R (sc-rna-r, R 4.4.2, miloR 2.9.1), threads 1/4/8, 2026-12-15; macOS arm64 dev runs (bit-identical)

## `miloR::calcNhoodDistance`

- **In-scope output equivalence:** tolerance
- **Validated at:** `calcNhoodDistance(<data: Milo object after buildGraph + makeNhoods>, d = 30, reduced.dim = "PCA") on tms_ss2_brain, heart_adult_80k, gastrulation_pijuansala, pbmc200k_glaucoma and splitseq_rosenberg`
- **Supported scope:** Accelerates calcNhoodDistance for every reduced.dim form upstream supports: a reducedDim name, a numeric matrix, or NULL (uses the PCA slot, computing PCA first when the object has no reduced dimensions, as upstream). The reduced dimension is resolved once and all neighbourhoods are computed in one C++ call (fast_milor_pdist_batch) with a std::thread pool over neighbourhoods; per pair the squared differences are summed left to right over the d columns, then square-rooted, as upstream. Output: per-neighbourhood dgCMatrix with the neighbourhood's cell names as rownames and colnames (NULL when the reduced dimension has no rownames), list names = nhoodIndex(x) except for a matrix reduced.dim, the same class and dimnames upstream stores. On x86_64 about 34-38% of distances differ from upstream by <= 1.4e-14 (max rel 6.5e-16) because R's sum() accumulates in long double there; bit-identical on arm64; values do not depend on the thread count. Downstream testNhoods(fdr.weighting = "k-distance") PValue/FDR/SpatialFDR identical() to upstream on small and large.
- **Out-of-scope behavior:** Out-of-scope parameters **fall back to the upstream implementation** (correct result, no speedup).

