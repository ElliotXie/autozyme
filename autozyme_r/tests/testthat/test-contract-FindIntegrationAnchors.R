# Contract: Seurat::FindIntegrationAnchors
#
# Patched fn has explicit `zyme = TRUE, turbo = NULL`. The anchor-finding
# pipeline internally calls RunCCA / ScaleData / FindAnchors (all of
# which are also patched). FindIntegrationAnchors needs a LIST of
# normalized + variable-feature-marked Seurat objects.

.make_two_hvg_seurats <- function() {
  # FindIntegrationAnchors needs enough cells per object for anchor
  # filtering (k.filter default 200; we set 30 below). Build slightly
  # larger Seurats specifically for this test rather than re-using
  # .make_hvg_seurat's 60-cell default.
  build_one <- function(seed) {
    set.seed(seed)
    n_cells <- 80
    n_genes <- 150
    counts <- matrix(stats::rpois(n_cells * n_genes, lambda = 2),
                     nrow = n_genes, ncol = n_cells)
    latent <- rep(c(0L, 5L), each = n_cells / 2)
    counts[1:20, ] <- counts[1:20, ] +
      matrix(rep(latent, each = 20), nrow = 20)
    rownames(counts) <- paste0("g", seq_len(n_genes))
    colnames(counts) <- paste0("c", seq_len(n_cells))
    obj <- suppressWarnings(
      Seurat::CreateSeuratObject(counts = counts, min.cells = 0,
                                 min.features = 0)
    )
    obj <- suppressWarnings(Seurat::NormalizeData(obj, verbose = FALSE,
                                                  zyme = FALSE))
    obj <- suppressWarnings(
      Seurat::FindVariableFeatures(obj, nfeatures = 80, verbose = FALSE,
                                   zyme = FALSE)
    )
    obj
  }
  obj_a <- build_one(0)
  obj_b <- build_one(1)
  obj_b <- SeuratObject::RenameCells(obj_b, new.names = paste0("b_", colnames(obj_b)))
  list(obj_a, obj_b)
}

test_that("FindIntegrationAnchors returns AnchorSet on a 2-object list", {
  .skip_if_no_seurat()
  obj_list <- .make_two_hvg_seurats()
  out <- suppressWarnings(suppressMessages(
    Seurat::FindIntegrationAnchors(
      object.list = obj_list, anchor.features = 60, dims = 1:5,
      k.anchor = 3, k.filter = NA, k.score = 10, max.features = 60,
      n.trees = 10, verbose = FALSE)
  ))
  expect_s4_class(out, "IntegrationAnchorSet")
})

test_that("FindIntegrationAnchors zyme=FALSE returns same anchor set class", {
  .skip_if_no_seurat()
  obj_list <- .make_two_hvg_seurats()
  patched <- suppressWarnings(suppressMessages(
    Seurat::FindIntegrationAnchors(
      object.list = obj_list, anchor.features = 60, dims = 1:5,
      k.anchor = 3, k.filter = NA, k.score = 10, max.features = 60,
      n.trees = 10, verbose = FALSE)
  ))
  vanilla <- suppressWarnings(suppressMessages(autozyme::with_disabled(
    Seurat::FindIntegrationAnchors(
      object.list = obj_list, anchor.features = 60, dims = 1:5,
      k.anchor = 3, k.filter = NA, k.score = 10, max.features = 60,
      n.trees = 10, verbose = FALSE)
  )))
  expect_s4_class(patched, "IntegrationAnchorSet")
  expect_s4_class(vanilla, "IntegrationAnchorSet")
})

# Regression (2026-12-30): the fast path only covers CCAIntegration's call.
# Other options used to fail, or ignore `reference`, instead of going to Seurat.

.anchor_pairs <- function(...) {
  a <- suppressWarnings(suppressMessages(Seurat::FindIntegrationAnchors(
    anchor.features = 60, dims = 1:5, k.anchor = 3, k.score = 10,
    n.trees = 10, ...)))
  a <- methods::slot(a, "anchors")
  sort(paste(a$dataset1, a$cell1, a$dataset2, a$cell2))
}

.expect_anchors_like_stock <- function(...) {
  patched <- .anchor_pairs(...)
  stock <- autozyme::with_disabled(.anchor_pairs(...))
  expect_gt(length(stock), 0L)
  expect_gt(length(intersect(patched, stock)) / length(union(patched, stock)), 0.95)
}

test_that("FindIntegrationAnchors with anchor filtering matches vanilla", {
  .skip_if_no_seurat()
  .expect_anchors_like_stock(object.list = .make_two_hvg_seurats(),
                             k.filter = 30, verbose = FALSE)
})

test_that("FindIntegrationAnchors with reciprocal PCA matches vanilla", {
  .skip_if_no_seurat()
  objs <- .make_two_hvg_seurats()
  features <- Seurat::SelectIntegrationFeatures(objs, nfeatures = 60)
  objs <- lapply(objs, function(o) autozyme::with_disabled(suppressWarnings(
    Seurat::RunPCA(Seurat::ScaleData(o, features = features, verbose = FALSE),
                   features = features, npcs = 10, verbose = FALSE))))
  .expect_anchors_like_stock(object.list = objs, reduction = "rpca",
                             k.filter = NA, verbose = FALSE)
})

test_that("FindIntegrationAnchors honors reference", {
  .skip_if_no_seurat()
  objs <- .make_two_hvg_seurats()
  objs <- c(objs, SeuratObject::RenameCells(objs[[1]], add.cell.id = "c"))
  # Seurat 5.4 applies `reference` only when verbose = TRUE.
  .expect_anchors_like_stock(object.list = objs, reference = 1, k.filter = NA,
                             verbose = TRUE)
})
