"""README speedup chart (light & dark SVG):
Left panel  — New in v0.3.4 (12 packages: 10 epigenomics & 3D genome + 2 community
              requests) plus v0.3.3 highlights (phylogenetics & single-cell),
              Linux Intel Xeon Gold 6448Y, 1 CPU thread, median across paired runs
              from speedups_finalized.tsv (each verified on 5 real datasets).
Right panel — Core library from the preprint (Figure 2): Windows 11, Ryzen 9 7950X,
              4 threads, median of 3 runs; each row labelled with the upstream
              version measured and the current release.
"""
import os
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt

# Left panel: (label, version, fold, group)
V034_ROWS = [
    # Epigenomics & 3D Genome (v0.3.4, 10)
    ("TOBIAS footprint", "tobias 0.17.5", 1230.8, "Epigenomics (v0.3.4)"),
    ("bsseq BSmooth", "bsseq 1.50.0", 501.3, "Epigenomics (v0.3.4)"),
    ("FigR runGenePeakcorr", "FigR 0.1.0", 283.6, "Epigenomics (v0.3.4)"),
    ("cicero run_cicero", "cicero 1.29.2", 142.6, "Epigenomics (v0.3.4)"),
    ("cooltools insulation", "cooltools 0.7.1", 97.7, "Epigenomics (v0.3.4)"),
    ("ChIPpeakAnno overlaps", "ChIPpeakAnno 3.49.0", 71.6, "Epigenomics (v0.3.4)"),
    ("cooler balance", "cooler 0.12.1", 60.1, "Epigenomics (v0.3.4)"),
    ("Mustache loops", "mustache_hic 1.3.3", 44.7, "Epigenomics (v0.3.4)"),
    ("pycisTopic LDA", "pycisTopic 2.0a", 37.6, "Epigenomics (v0.3.4)"),
    ("ArchR Peak2Gene", "ArchR 1.0.3", 29.9, "Epigenomics (v0.3.4)"),
    # Community requests (v0.3.4, 2)
    ("GSVA Gaussian", "GSVA 2.7.28", 876.1, "Community (v0.3.4)"),
    ("GraphST train", "GraphST 1.1.1", 36.3, "Community (v0.3.4)"),
    # Phylogenetics & Single-cell highlights (v0.3.3, 8)
    ("picante ses.pd", "picante 1.8.4", 1615.8, "v0.3.3 highlights"),
    ("phytools make.simmap", "phytools 2.5.2", 357.8, "v0.3.3 highlights"),
    ("caper pgls", "caper 1.0.4", 353.4, "v0.3.3 highlights"),
    ("AUCell AUCell_run", "AUCell 1.28.0", 198.1, "v0.3.3 highlights"),
    ("geiger fitContinuous", "geiger 2.0.12", 115.5, "v0.3.3 highlights"),
    ("ape ace", "ape 5.8.1", 89.4, "v0.3.3 highlights"),
    ("destiny DiffusionMap", "destiny 3.27.0", 57.7, "v0.3.3 highlights"),
    ("BioGeoBEARS", "BioGeoBEARS 1.1.4", 46.7, "v0.3.3 highlights"),
]

# Right panel: (label, measured version, current release, fold, group, dagger)
CORE_ROWS = [
    ("FindAllMarkers", "Seurat 5.4.0", "6.0.1", 88.2, "Seurat", True),
    ("RunPCA", "Seurat 5.4.0", "6.0.1", 28.8, "Seurat", True),
    ("NormalizeData", "Seurat 5.4.0", "6.0.1", 22.2, "Seurat", False),
    ("ScaleData", "Seurat 5.4.0", "6.0.1", 9.6, "Seurat", True),
    ("FindVariableFeatures", "Seurat 5.4.0", "6.0.1", 9.1, "Seurat", True),
    ("rank_genes_groups", "scanpy 1.11.5", "1.13.1", 26.6, "Scanpy", True),
    ("pca", "scanpy 1.11.5", "1.13.1", 24.7, "Scanpy", True),
    ("highly_variable_genes (v3)", "scanpy 1.11.5", "1.13.1", 8.5, "Scanpy", True),
    ("scale", "scanpy 1.11.5", "1.13.1", 5.1, "Scanpy", True),
    ("NicheNet ligand activity", "nichenetr 2.2.1.1", "2.2.1.1", 579.5, "Other tools", False),
    ("UCell scoring", "UCell 2.17.0", "2.19.0", 458.9, "Other tools", False),
    ("vegan adonis2", "vegan 2.8-0", "2.8-0", 175.5, "Other tools", False),
    ("ProDy ANM", "ProDy 2.6.1", "2.6.1", 81.6, "Other tools", False),
    ("inferCNV HMM", "infercnv 1.24.0", "1.30.0", 56.9, "Other tools", False),
    ("WGCNA network", "WGCNA 1.74", "1.74", 48.1, "Other tools", False),
    ("clusterProfiler", "clusterProfiler 4.16", "4.22.1", 24.0, "Other tools", False),
    ("maftools", "maftools 2.24.0", "2.30.0", 21.4, "Other tools", False),
    ("CellPhoneDB", "cellphonedb 5.0.1", "5.0.1", 9.8, "Other tools", False),
    ("RCTD", "spacexr 2.2.1", "2.2.1", 7.9, "Other tools", False),
]

COLORS = {
    "Epigenomics (v0.3.4)": "#db2777",
    "Community (v0.3.4)": "#d97706",
    "v0.3.3 highlights": "#7c3aed",
    "Seurat": "#2f6fdf",
    "Scanpy": "#e8833a",
    "Other tools": "#2a9d6f",
}


def _style_axis(ax, n_rows, fg, grid):
    ax.patch.set_alpha(0)
    ax.set_xscale("log")
    ax.set_xlim(1, 5500)
    ax.set_ylim(-0.7, n_rows - 0.3)
    ax.set_yticks([])
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(["1×", "10×", "100×", "1000×"], color=fg, fontsize=9)
    ax.tick_params(axis="x", colors=fg)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.grid(axis="x", color=grid, lw=0.6, alpha=0.55)
    ax.set_xlabel("speedup over original (log scale)", color=fg, fontsize=9)


def draw(path, fg, grid, sub):
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.2, 7.8))
    fig.patch.set_alpha(0)

    # Left panel: v0.3.4 (12) + v0.3.3 highlights (8)
    l_order = ["Epigenomics (v0.3.4)", "Community (v0.3.4)", "v0.3.3 highlights"]
    l_rows = []
    for g in l_order:
        l_rows += sorted([r for r in V034_ROWS if r[3] == g], key=lambda r: -r[2])
    n_l = len(l_rows)
    _style_axis(ax_l, n_l, fg, grid)
    for yi, (lab, ver, fold, g) in zip(range(n_l - 1, -1, -1), l_rows):
        c = COLORS[g]
        ax_l.hlines(yi, 1, fold, color=c, lw=2.2, alpha=0.55)
        ax_l.plot(fold, yi, "o", color=c, ms=7.2)
        txt = f"{fold:,.0f}×" if fold >= 10 else f"{fold:.1f}×"
        ax_l.text(fold * 1.15, yi, txt, va="center", ha="left", fontsize=9.2, fontweight="bold", color=fg)
        ax_l.text(-0.02, yi, lab, va="center", ha="right", fontsize=9.2, color=fg, transform=ax_l.get_yaxis_transform())
    ax_l.set_title("New in v0.3.4 & v0.3.3 · 1 CPU thread (Linux, 5 real datasets)", fontsize=10.5, fontweight="bold", color=fg, loc="left", pad=22)
    l_handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[g], label=g.replace(" (v0.3.4)", "")) for g in l_order]
    ax_l.legend(handles=l_handles, loc="lower left", ncol=3, frameon=False, labelcolor=fg, fontsize=8.8, bbox_to_anchor=(0.0, 1.0))

    # Right panel: Core library (19 rows)
    r_order = ["Seurat", "Scanpy", "Other tools"]
    r_rows = []
    for g in r_order:
        r_rows += sorted([r for r in CORE_ROWS if r[4] == g], key=lambda r: -r[3])
    n_r = len(r_rows)
    _style_axis(ax_r, n_r, fg, grid)
    for yi, (lab, ver, cur, fold, g, dag) in zip(range(n_r - 1, -1, -1), r_rows):
        c = COLORS[g]
        ax_r.hlines(yi, 1, fold, color=c, lw=2.2, alpha=0.55)
        ax_r.plot(fold, yi, "o", color=c, ms=7.2)
        txt = f"{fold:,.0f}×" if fold >= 10 else f"{fold:.1f}×"
        ax_r.text(fold * 1.15, yi, txt, va="center", ha="left", fontsize=9.2, fontweight="bold", color=fg)
        lab_txt = f"{lab}{'†' if dag else ''}"
        ax_r.text(-0.02, yi, lab_txt, va="center", ha="right", fontsize=9.2, color=fg, transform=ax_r.get_yaxis_transform())
    ax_r.set_title("Core library · preprint Figure 2 (4 threads, Windows)", fontsize=10.5, fontweight="bold", color=fg, loc="left", pad=22)
    r_handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[g], label=g) for g in r_order]
    ax_r.legend(handles=r_handles, loc="lower left", ncol=3, frameon=False, labelcolor=fg, fontsize=9, bbox_to_anchor=(0.0, 1.0))

    fig.subplots_adjust(left=0.16, right=0.98, top=0.90, bottom=0.09, wspace=0.46)
    fig.savefig(path, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    out = os.path.dirname(os.path.abspath(__file__))
    draw(os.path.join(out, "speedups_light.svg"), fg="#1f2328", grid="#d0d7de", sub="#59636e")
    draw(os.path.join(out, "speedups_dark.svg"), fg="#e6edf3", grid="#3d444d", sub="#9198a1")
