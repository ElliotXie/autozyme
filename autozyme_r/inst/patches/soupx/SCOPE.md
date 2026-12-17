# autozyme `soupx` (R) — supported parameter scope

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

Linux Platform R (sc-rna-r, R 4.4.2, SoupX 1.6.2), 1 thread, 2026-12-13/14

## `SoupX::autoEstCont + SoupX::adjustCounts`

- **In-scope output equivalence:** tolerance
- **Validated at:** `sc <- autoEstCont(<data: SoupChannel with dgCMatrix toc and clusters set via setClusters>, doPlot = FALSE, verbose = FALSE); adjustCounts(sc, verbose = 0) on pbmc68k, splitseq_rosenberg, pbmc200k_glaucoma, heart_adult_80k and gastrulation_pijuansala`
- **Supported scope:** Fast path: a SoupChannel whose table of counts is a dgCMatrix and whose clusters are a character vector named in the column order of the counts (metaData rows in the same order). autoEstCont aggregates by cluster in C++ and vectorises the confidence intervals and the 1001-point posterior; quickMarkers and estimateNonExpressingCells (single-gene sets) are replaced with equivalent vectorised code; adjustCounts(method = "subtraction", the default) aggregates cells by cluster with one sparse product, computes the cluster-level subtraction directly with SoupX's alloc() and expands it back to cells in one C++ pass. rho, fit$dd and the sparse structure of the corrected counts are identical to SoupX 1.6.2; corrected counts differ by at most 4.6e-13 absolute (summation order) on six datasets; roundToInt = TRUE draws the same random numbers.
- **Out-of-scope behavior:** Out-of-scope parameters **fall back to the upstream implementation** (correct result, no speedup).

