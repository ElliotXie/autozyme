# Contract: on-disk (DelayedArray / BPCells) layers go back to stock Seurat.
#
# The in-memory kernels would load the whole matrix, which exhausts memory on
# the large datasets these backends exist for. DelayedArray stands in for
# BPCells here because it is on Bioconductor; both take the same guard.

.on_disk_seurat <- function(obj, layer) {
  testthat::skip_if_not_installed("DelayedArray")
  assay <- obj[["RNA"]]
  layers <- methods::slot(assay, "layers")
  layers[[layer]] <- DelayedArray::DelayedArray(layers[[layer]])
  methods::slot(assay, "layers") <- layers
  methods::slot(obj, "assays")[["RNA"]] <- assay
  obj
}

# Same outcome as stock Seurat: equal value, or the same error if this Seurat
# version has no method for the backend.
.expect_same_as_stock <- function(run, value) {
  outcome <- function(expr) tryCatch(
    list(value = value(suppressWarnings(expr))),
    error = function(e) list(error = conditionMessage(e)))
  stock <- autozyme::with_disabled(outcome(run()))
  patched <- outcome(run())
  testthat::expect_equal(patched, stock)
  invisible(stock)
}

.layer_of <- function(name) function(obj) {
  as.matrix(methods::slot(obj[["RNA"]], "layers")[[name]])
}

test_that("NormalizeData leaves on-disk counts to Seurat", {
  .skip_if_no_seurat()
  obj <- .on_disk_seurat(.make_tiny_seurat(), "counts")
  .expect_same_as_stock(
    function() Seurat::NormalizeData(obj, verbose = FALSE), .layer_of("data"))
})

test_that("FindVariableFeatures leaves on-disk counts to Seurat", {
  .skip_if_no_seurat()
  obj <- .on_disk_seurat(.make_normalized_seurat(), "counts")
  .expect_same_as_stock(
    function() Seurat::FindVariableFeatures(obj, nfeatures = 50, verbose = FALSE),
    SeuratObject::VariableFeatures)
})

test_that("ScaleData leaves on-disk data to Seurat", {
  .skip_if_no_seurat()
  obj <- .on_disk_seurat(.make_hvg_seurat(), "data")
  .expect_same_as_stock(
    function() Seurat::ScaleData(obj, verbose = FALSE), .layer_of("scale.data"))
})

test_that("RunPCA leaves on-disk scaled data to Seurat", {
  .skip_if_no_seurat()
  obj <- .on_disk_seurat(.make_scaled_seurat(), "scale.data")
  .expect_same_as_stock(
    function() Seurat::RunPCA(obj, npcs = 10, verbose = FALSE),
    function(x) abs(unname(SeuratObject::Embeddings(x, "pca"))))
})

test_that("RunPCA on a BPCells-class layer keeps cell and feature names", {
  # Stock RunPCA streams BPCells matrices but takes the names from the matrix,
  # so the hand-over must happen before the fast path drops them. A matrix
  # subclass with BPCells' class name exercises this without the package.
  .skip_if_no_seurat()
  skip_if(isNamespaceLoaded("BPCells"))
  methods::setClass("IterableMatrix", contains = "matrix", where = globalenv())
  on.exit(methods::removeClass("IterableMatrix", where = globalenv()))
  obj <- .make_scaled_seurat()
  assay <- obj[["RNA"]]
  layers <- methods::slot(assay, "layers")
  layers[["scale.data"]] <- methods::new("IterableMatrix", layers[["scale.data"]])
  methods::slot(assay, "layers") <- layers
  methods::slot(obj, "assays")[["RNA"]] <- assay
  stock <- .expect_same_as_stock(
    function() Seurat::RunPCA(obj, npcs = 10, verbose = FALSE),
    function(x) SeuratObject::Embeddings(x, "pca"))
  expect_null(stock$error)
})
