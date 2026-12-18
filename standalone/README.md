# Standalone packages

Faster standalone versions of packages whose upstream no longer takes changes. Each one keeps the original package's functions and outputs, is installed and used like the original, and does not need the original installed. For inferCNV, the same speedups are also available as a patch on the installed original through the [autozyme R package](../autozyme_r/) (`autozyme::activate("infercnv")`).

| Package | Fork of | Language | Install |
|---|---|---|---|
| [fastinfercnv](r/fastinfercnv/) | inferCNV (Broad Institute) | R | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastinfercnv")` |
| [fastSoupX](r/fastSoupX/) | SoupX | R | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastSoupX")` |
| [fastCellChat](r/fastCellChat/) | CellChat (`computeCommunProb`) | R | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastCellChat")` |
| [fastmonocle](r/fastmonocle/) | Monocle 2 (`orderCells`) | R | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/fastmonocle", repos = BiocManager::repositories())` |

Layout: `standalone/<language>/fast<name>/`. Each fork keeps the original license and copyright notice, and states that it is not affiliated with the original authors.
