# Curated patch bundles and known cross-patch conflicts. See
# ../../autozyme_py/src/autozyme/_subsets.py for the matching Python registry —
# keep both languages coordinated when adding patches that exist in both.

# Bundle naming reflects realistic co-activation -- the cross-domain CI
# matrix would burn time (and produce false-positive bugs) trying to
# co-activate maftools (cancer mutations) with vegan (ecology), so bundles
# are scoped per-domain and CI exercises each bundle as one unit.
#
#   - "scrna_core": seurat + batchelor + zinbwave + aucell + soupx --
#     core scRNA-seq QC, integration, dimensionality reduction, and gene-set
#     scoring workflow.
#   - "scrna_signaling": seurat + cellchat + nichenetr + scriabin --
#     three cell-cell communication tools that all run downstream of a
#     Seurat object; canonical post-clustering workflow.
#   - "scrna_trajectory": seurat + mast + slingshot + tradeseq + destiny --
#     diffusion-map / trajectory inference + lineage-DE pipeline.
#   - "scrna_spatial": seurat + bayesspace + infercnv + rctd + bayesprism --
#     spatial transcriptomics with CNV and deconvolution, common in tumor /
#     TME analyses.
#   - "epigenomics": chippeakanno + bsseq + cicero + archr + figr --
#     ChIP-seq peak overlaps, WGBS smoothing, and scATAC co-accessibility /
#     peak-to-gene regulatory linkage.
#   - "phylogenetics": ape_ace + biogeobears + caper_pgls + corhmm + geiger +
#     phytools_simmap + picante_sespd + rpanda -- phylogenetic comparative
#     methods, ancestral state reconstruction, and community phylogenetics.
.zyme_subsets <- list(
  scrna_core       = c("seurat", "batchelor", "zinbwave", "aucell", "soupx"),
  scrna_signaling  = c("seurat", "cellchat", "nichenetr", "scriabin"),
  scrna_trajectory = c("seurat", "mast", "slingshot", "tradeseq", "destiny"),
  scrna_spatial    = c("seurat", "bayesspace", "infercnv", "rctd", "bayesprism"),
  epigenomics      = c("chippeakanno", "bsseq", "cicero", "archr", "figr"),
  phylogenetics    = c(
    "ape_ace", "biogeobears", "caper_pgls", "corhmm",
    "geiger", "phytools_simmap", "picante_sespd", "rpanda"
  )
)

# Pairs of patches known to interact badly when activated in the same process.
# `activate()` consults this and warns (does not stop) when both sides are
# being lit up. Each entry: list(pair = c("a", "b"), reason = "...").
# Empty for now — no R-side conflicts have been observed in 5 lifted patches.
.zyme_conflicts <- list()

# Declarative manifest: patch name -> upstream package(s) it depends on.
# `list_patches(installed = TRUE)` / dashboard / env_snapshot consult this via
# `requireNamespace(..., quietly = TRUE)` to answer "is upstream available?".
# This avoids sourcing the patch file (which would probe every helper in
# inst/patches/<name>.R via getFromNamespace, slowing dashboard significantly).
#
# Keep in sync with each patch's register_patch(upstream = ...). New patches
# packaged via 4_package.md must add their entry here.
# AUTOZYME-GENERATED-UPSTREAMS-BEGIN
.zyme_upstreams <- list(
  ape_ace         = "ape",
  archr           = "ArchR",
  aucell          = "AUCell",
  batchelor       = "batchelor",
  bayesprism      = "BayesPrism",
  bayesspace      = "BayesSpace",
  biogeobears     = "BioGeoBEARS",
  bsseq           = "bsseq",
  caper_pgls      = "caper",
  cellchat        = "CellChat",
  chippeakanno    = "ChIPpeakAnno",
  cicero          = "cicero",
  clusterprofiler = "clusterProfiler",
  corhmm          = "corHMM",
  decontx         = "celda",
  destiny         = "destiny",
  fgsea           = "fgsea",
  figr            = "FigR",
  geiger          = "geiger",
  gsva            = "GSVA",
  infercnv        = "infercnv",
  maftools        = "maftools",
  mast            = "MAST",
  milor           = "miloR",
  nichenetr       = "nichenetr",
  phytools_simmap = "phytools",
  picante_sespd   = "picante",
  rctd            = "spacexr",
  rpanda          = "RPANDA",
  scriabin        = "scriabin",
  seurat          = "Seurat",
  slingshot       = "slingshot",
  soupx           = "SoupX",
  tradeseq        = "tradeSeq",
  ucell           = "UCell",
  vegan           = "vegan",
  wgcna           = "WGCNA",
  zinbwave        = "zinbwave"
)
# AUTOZYME-GENERATED-UPSTREAMS-END
