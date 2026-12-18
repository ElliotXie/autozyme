"""README speedup chart: preprint Figure 2 numbers (Windows 11, Ryzen 9 7950X, 4 threads,
median of 3 runs; Seurat/Scanpy on PBMC 208k, other tools on their representative dataset),
each row labelled with the upstream version measured and the current release."""
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt

# (label, measured version, current release, fold, group, dagger)
# dagger: the current release changed this function's speed (re-measured numbers in the footnote)
ROWS = [
    ("NicheNet ligand activity", "nichenetr 2.2.1.1", "2.2.1.1", 579.5, "Other tools", False),
    ("UCell scoring", "UCell 2.17.0", "2.19.0", 458.9, "Other tools", False),
    ("vegan adonis2", "vegan 2.8-0", "2.8-0", 175.5, "Other tools", False),
    ("ProDy ANM", "ProDy 2.6.1", "2.6.1", 81.6, "Other tools", False),
    ("inferCNV HMM", "infercnv 1.24.0", "1.30.0", 56.9, "Other tools", False),
    ("WGCNA network", "WGCNA 1.74", "1.74", 48.1, "Other tools", False),
    ("clusterProfiler compareCluster", "clusterProfiler 4.16.0", "4.22.1", 24.0, "Other tools", False),
    ("maftools", "maftools 2.24.0", "2.30.0", 21.4, "Other tools", False),
    ("CellPhoneDB", "cellphonedb 5.0.1", "5.0.1", 9.8, "Other tools", False),
    ("RCTD", "spacexr 2.2.1", "2.2.1", 7.9, "Other tools", False),
    ("FindAllMarkers", "Seurat 5.4.0", "6.0.1", 88.2, "Seurat", True),
    ("RunPCA", "Seurat 5.4.0", "6.0.1", 28.8, "Seurat", True),
    ("NormalizeData", "Seurat 5.4.0", "6.0.1", 22.2, "Seurat", False),
    ("ScaleData", "Seurat 5.4.0", "6.0.1", 9.6, "Seurat", True),
    ("FindVariableFeatures", "Seurat 5.4.0", "6.0.1", 9.1, "Seurat", True),
    ("rank_genes_groups", "scanpy 1.11.5", "1.13.1", 26.6, "Scanpy", True),
    ("pca", "scanpy 1.11.5", "1.13.1", 24.7, "Scanpy", True),
    ("highly_variable_genes (v3, batch)", "scanpy 1.11.5", "1.13.1", 8.5, "Scanpy", True),
    ("scale", "scanpy 1.11.5", "1.13.1", 5.1, "Scanpy", True),
]
COLORS = {"Seurat": "#2f6fdf", "Scanpy": "#e8833a", "Other tools": "#2a9d6f"}
ORDER = ["Seurat", "Scanpy", "Other tools"]

def draw(path, fg, grid, sub):
    rows = []
    for g in ORDER:
        rows += sorted([r for r in ROWS if r[4] == g], key=lambda r: -r[3])
    n = len(rows)
    fig, ax = plt.subplots(figsize=(10, 0.36 * n + 1.3))
    fig.patch.set_alpha(0); ax.patch.set_alpha(0)
    y = list(range(n))[::-1]
    for yi, (lab, ver, cur, fold, g, dag) in zip(y, rows):
        c = COLORS[g]
        ax.hlines(yi, 1, fold, color=c, lw=2.2, alpha=0.55)
        ax.plot(fold, yi, "o", color=c, ms=8)
        ax.text(fold * 1.12, yi, f"{fold:,.0f}×" if fold >= 10 else f"{fold:.1f}×", va="center", ha="left",
                fontsize=10, fontweight="bold", color=fg)
        newer = "" if cur in ver else f" → now {cur}" + ("†" if dag else "")
        ax.text(-0.01, yi, f"{lab}", va="center", ha="right", fontsize=10, color=fg, transform=ax.get_yaxis_transform())
        ax.text(3500, yi, f"{ver}{newer}", va="center", ha="left", fontsize=8.5, color=sub)
    ax.set_xscale("log"); ax.set_xlim(1, 2500); ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks([]); ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1×", "10×", "100×", "1000×"], color=fg)
    ax.tick_params(axis="x", colors=fg)
    for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.grid(axis="x", color=grid, lw=0.6, alpha=0.6)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[g], label=g) for g in ORDER]
    ax.legend(handles=handles, loc="lower left", ncol=3, frameon=False, labelcolor=fg, fontsize=9.5, bbox_to_anchor=(0.0, 1.0))
    ax.set_xlabel("speedup over the original implementation (log scale)", color=fg, fontsize=9.5)
    ax.text(3500, n - 0.3, "measured on", fontsize=8.5, color=sub, va="bottom", fontweight="bold")
    fig.subplots_adjust(left=0.28, right=0.70, top=0.93, bottom=0.10)
    fig.savefig(path, transparent=True)

import os
out = os.path.dirname(os.path.abspath(__file__))
draw(os.path.join(out, "speedups_light.svg"), fg="#1f2328", grid="#d0d7de", sub="#59636e")
draw(os.path.join(out, "speedups_dark.svg"), fg="#e6edf3", grid="#3d444d", sub="#9198a1")
matplotlib.use("agg", force=True)
