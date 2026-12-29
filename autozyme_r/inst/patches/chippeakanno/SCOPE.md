# `autozyme::chippeakanno` — Scope & Performance Notes

- **Target**: `ChIPpeakAnno::findOverlapsOfPeaks`
- **Tested against**: `ChIPpeakAnno 3.49.0` (commit `3cc233ea`, Bioconductor R 4.4 / 4.5).
- **Attested Performance (Platform R, 5 real ENCODE ChIP-seq cohorts, group `chippeakanno-attest-20261227T111255`)**:
  - **1T**: **33.2×–72.5×** (`HepG2` `33.2×`, `GM12878` `55.7–57.2×`, `K562` `54.9–55.4×`, `NHEK` `70.8–72.5×`, `H1hESC` `52.7–53.5×`), with **100% exact `identical()` parity** across all 6 return slots (`venn_cnt`, `peaklist`, `uniquePeaks`, `mergedPeaks`, `peaksInMergedPeaks`, `overlappingPeaks`, `all.peaks`).
  - **4T/8T disclosure**: Upstream `findOverlapsOfPeaks` is serial; 4T/8T attest baselines are same-node copies of 1T upstream, and patched runtime is predominantly single-threaded (`~0.9–2.4s`), so headline speedup should be quoted at **1T (33.2×–72.5×)** rather than parallel scaling.
- **Fast-Path Scope & Safe Delegation (Disclosure)**:
  - The full C++ OpenMP sweep-line + Union-Find + Venn + pairwise builder runs on standard `GRanges` inputs (named or unnamed, including `rtracklayer::import()` plain BEDs) with native/ASCII names, plain atomic metadata columns (`integer`, `double`, `logical`, `character`), linear (non-circular) `seqinfo`, and standard integer-range scalar arguments.
  - Inputs carrying **non-ASCII / marked-encoding names** (UTF-8/latin1 in C/UTF-8 locales), **attributed metadata columns** (`factor`, `Rle`, `Date`, `CharacterList`, matrix columns, or `IRanges` `thick`), **reserved metadata column names** (`shortestDistance`, `overlapFeature`), **circular chromosomes** (`chrM` with `isCircular = TRUE`), **`GRanges` subclasses** (`UCSCData`), **range/column S4 metadata annotations**, or invalid/out-of-range scalar arguments automatically delegate to upstream `ChIPpeakAnno::findOverlapsOfPeaks` (~1× speed, 100% exact upstream behavior and errors).
  - Non-syntactic MACS/MACS2 metadata column names (e.g., `-log10(pvalue)`) are normalized via `make.names(..., unique = TRUE)` on the fast path to match upstream `as.data.frame(unname(q))`.
