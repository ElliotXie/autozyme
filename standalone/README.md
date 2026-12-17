# Standalone packages

Faster standalone versions of packages whose upstream no longer takes changes. Each one keeps the original package's functions and outputs, is installed and used like the original, and does not need the original installed. For inferCNV, the same speedups are also available as a patch on the installed original through the [autozyme R package](../autozyme_r/) (`autozyme::activate("infercnv")`).

| Package | Fork of | Language | Install |
|---|---|---|---|
| [infercnvFast](r/infercnvFast/) | inferCNV (Broad Institute) | R | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/infercnvFast")` |
| [SoupXFast](r/SoupXFast/) | SoupX | R | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/SoupXFast")` |
| [CellChatFast](r/CellChatFast/) | CellChat (`computeCommunProb`) | R | `remotes::install_github("ElliotXie/autozyme", subdir = "standalone/r/CellChatFast")` |

Layout: `standalone/<language>/<name>Fast/`. Each fork keeps the original license and copyright notice, and states that it is not affiliated with the original authors.
