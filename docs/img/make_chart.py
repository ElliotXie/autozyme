"""README speedup chart (light & dark SVG):
Left column       — Epigenomics (v0.3.4, 10), Community requests (v0.3.4, 2), and
                    Phylogenetics (v0.3.3, 11): all 23 packages on Linux (Intel Xeon
                    Gold 6448Y; AMD EPYC 9754 for phytools 1T), 1 CPU thread, peak
                    dataset median across 5 real-data workloads from speedups_finalized.tsv.
Top-right panel   — Single-cell (v0.3.3, 9 packages): Linux 1 CPU thread, peak dataset
                    median across 5 real-data workloads.
Bottom-right panel— Core library from the preprint (Figure 2, 19 rows): Windows 11,
                    Ryzen 9 7950X, 4 threads (* = 1 thread), median across paired runs.
"""
import os
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Left column: 23 rows (all Linux 1T, 5 real datasets)
LEFT_ROWS = [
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
    # Phylogenetics (v0.3.3, 11)
    ("picante ses.pd", "picante 1.8.4", 1620.5, "Phylogenetics (v0.3.3)"),
    ("phytools make.simmap", "phytools 2.5.2", 357.3, "Phylogenetics (v0.3.3)"),
    ("caper pgls", "caper 1.0.4", 353.7, "Phylogenetics (v0.3.3)"),
    ("geiger fitContinuous", "geiger 2.0.12", 115.5, "Phylogenetics (v0.3.3)"),
    ("ape ace", "ape 5.8.1", 89.6, "Phylogenetics (v0.3.3)"),
    ("BioGeoBEARS", "BioGeoBEARS 1.1.4", 46.7, "Phylogenetics (v0.3.3)"),
    ("RPANDA fit_env", "RPANDA 2.5", 32.8, "Phylogenetics (v0.3.3)"),
    ("corHMM", "corHMM 2.10.5", 28.6, "Phylogenetics (v0.3.3)"),
    ("TreeTime run", "treetime 0.12.1", 19.2, "Phylogenetics (v0.3.3)"),
    ("ETE4 tree tools", "ete4 4.4.0", 16.3, "Phylogenetics (v0.3.3)"),
    ("OrthoFinder orthologs", "orthofinder 3.2", 10.4, "Phylogenetics (v0.3.3)"),
]

# Top-right panel: Single-cell (v0.3.3, 9 rows, all Linux 1T, 5 real datasets)
SC_V033_ROWS = [
    ("AUCell AUCell_run", "AUCell 1.28.0", 198.9, "Single-cell (v0.3.3)"),
    ("destiny DiffusionMap", "destiny 3.27.0", 57.7, "Single-cell (v0.3.3)"),
    ("liana rank_aggregate", "liana 2.1.2", 21.6, "Single-cell (v0.3.3)"),
    ("BayesPrism run.prism", "BayesPrism 2.2.3", 19.4, "Single-cell (v0.3.3)"),
    ("batchelor fastMNN", "batchelor 1.26.0", 9.8, "Single-cell (v0.3.3)"),
    ("zinbwave zinbFit", "zinbwave 1.28.0", 9.3, "Single-cell (v0.3.3)"),
    ("pertpy edistance", "pertpy 1.4.0", 7.4, "Single-cell (v0.3.3)"),
    ("Palantir run_palantir", "palantir 1.4.6", 4.1, "Single-cell (v0.3.3)"),
    ("harmonypy run_harmony", "harmonypy 2.1.0", 3.3, "Single-cell (v0.3.3)"),
]

# Bottom-right panel: Core library from the preprint (Figure 2, 19 rows, 4T Windows)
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
    ("UCell scoring*", "UCell 2.17.0", "2.19.0", 458.9, "Other tools", False),
    ("vegan adonis2*", "vegan 2.8-0", "2.8-0", 175.5, "Other tools", False),
    ("ProDy ANM*", "ProDy 2.6.1", "2.6.1", 81.6, "Other tools", False),
    ("inferCNV HMM*", "infercnv 1.24.0", "1.30.0", 56.9, "Other tools", False),
    ("WGCNA network", "WGCNA 1.74", "1.74", 48.1, "Other tools", False),
    ("clusterProfiler", "clusterProfiler 4.16", "4.22.1", 24.0, "Other tools", False),
    ("maftools", "maftools 2.24.0", "2.30.0", 21.4, "Other tools", False),
    ("CellPhoneDB*", "cellphonedb 5.0.1", "5.0.1", 9.8, "Other tools", False),
    ("RCTD", "spacexr 2.2.1", "2.2.1", 7.9, "Other tools", False),
]

COLORS = {
    "Epigenomics (v0.3.4)": "#db2777",
    "Community (v0.3.4)": "#d97706",
    "Phylogenetics (v0.3.3)": "#7c3aed",
    "Single-cell (v0.3.3)": "#0891b2",
    "Seurat": "#2f6fdf",
    "Scanpy": "#e8833a",
    "Other tools": "#2a9d6f",
}


def _style_axis(ax, n_rows, fg, grid, show_xlabel=True):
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
    if show_xlabel:
        ax.set_xlabel("speedup over original (log scale)", color=fg, fontsize=9)


def draw(path, fg, grid, sub):
    fig = plt.figure(figsize=(14.6, 10.6))
    fig.patch.set_alpha(0)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[10, 20], hspace=0.22, wspace=0.46)
    ax_l = fig.add_subplot(gs[:, 0])
    ax_rt = fig.add_subplot(gs[0, 1])
    ax_rb = fig.add_subplot(gs[1, 1])

    # Left column: Epigenomics (10) + Community (2) + Phylogenetics (11) = 23 rows
    l_order = ["Epigenomics (v0.3.4)", "Community (v0.3.4)", "Phylogenetics (v0.3.3)"]
    l_rows = []
    for g in l_order:
        l_rows += sorted([r for r in LEFT_ROWS if r[3] == g], key=lambda r: -r[2])
    n_l = len(l_rows)
    _style_axis(ax_l, n_l, fg, grid, show_xlabel=True)
    for yi, (lab, ver, fold, g) in zip(range(n_l - 1, -1, -1), l_rows):
        c = COLORS[g]
        ax_l.hlines(yi, 1, fold, color=c, lw=2.2, alpha=0.55)
        ax_l.plot(fold, yi, "o", color=c, ms=7.0)
        txt = f"{fold:,.0f}×" if fold >= 10 else f"{fold:.1f}×"
        ax_l.text(fold * 1.15, yi, txt, va="center", ha="left", fontsize=9.0, fontweight="bold", color=fg)
        ax_l.text(-0.02, yi, lab, va="center", ha="right", fontsize=9.0, color=fg, transform=ax_l.get_yaxis_transform())
    ax_l.set_title("Epigenomics, Community & Phylogenetics · peak dataset median (1T Linux)", fontsize=9.8, fontweight="bold", color=fg, loc="left", pad=22)
    l_handles = [
        plt.Line2D([], [], marker="o", ls="", color=COLORS[g],
                   label=g.replace(" (v0.3.4)", " (v0.3.4)").replace(" (v0.3.3)", " (v0.3.3)"))
        for g in l_order
    ]
    ax_l.legend(handles=l_handles, loc="lower left", ncol=3, frameon=False, labelcolor=fg, fontsize=8.3, bbox_to_anchor=(-0.03, 1.0))

    # Top-right: Single-cell v0.3.3 (9 rows, 1T Linux)
    sc_rows = sorted(SC_V033_ROWS, key=lambda r: -r[2])
    n_sc = len(sc_rows)
    _style_axis(ax_rt, n_sc, fg, grid, show_xlabel=False)
    for yi, (lab, ver, fold, g) in zip(range(n_sc - 1, -1, -1), sc_rows):
        c = COLORS[g]
        ax_rt.hlines(yi, 1, fold, color=c, lw=2.2, alpha=0.55)
        ax_rt.plot(fold, yi, "o", color=c, ms=7.0)
        txt = f"{fold:,.0f}×" if fold >= 10 else f"{fold:.1f}×"
        ax_rt.text(fold * 1.15, yi, txt, va="center", ha="left", fontsize=9.0, fontweight="bold", color=fg)
        ax_rt.text(-0.02, yi, lab, va="center", ha="right", fontsize=9.0, color=fg, transform=ax_rt.get_yaxis_transform())
    ax_rt.set_title("Single-cell (v0.3.3) · peak dataset median (1T Linux)", fontsize=9.8, fontweight="bold", color=fg, loc="left", pad=10)

    # Bottom-right: Core library (19 rows, 4T Windows preprint Fig 2)
    r_order = ["Seurat", "Scanpy", "Other tools"]
    r_rows = []
    for g in r_order:
        r_rows += sorted([r for r in CORE_ROWS if r[4] == g], key=lambda r: -r[3])
    n_r = len(r_rows)
    _style_axis(ax_rb, n_r, fg, grid, show_xlabel=True)
    for yi, (lab, ver, cur, fold, g, dag) in zip(range(n_r - 1, -1, -1), r_rows):
        c = COLORS[g]
        ax_rb.hlines(yi, 1, fold, color=c, lw=2.2, alpha=0.55)
        ax_rb.plot(fold, yi, "o", color=c, ms=7.0)
        txt = f"{fold:,.0f}×" if fold >= 10 else f"{fold:.1f}×"
        ax_rb.text(fold * 1.15, yi, txt, va="center", ha="left", fontsize=9.0, fontweight="bold", color=fg)
        lab_txt = f"{lab}{'†' if dag else ''}"
        ax_rb.text(-0.02, yi, lab_txt, va="center", ha="right", fontsize=9.0, color=fg, transform=ax_rb.get_yaxis_transform())
    ax_rb.set_title("Core library · preprint Figure 2 (Windows; 4T, * = 1T)", fontsize=9.8, fontweight="bold", color=fg, loc="left", pad=22)
    r_handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[g], label=g) for g in r_order]
    ax_rb.legend(handles=r_handles, loc="lower left", ncol=3, frameon=False, labelcolor=fg, fontsize=8.8, bbox_to_anchor=(0.0, 1.0))

    fig.subplots_adjust(left=0.16, right=0.98, top=0.92, bottom=0.06)
    fig.savefig(path, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    out = os.path.dirname(os.path.abspath(__file__))
    draw(os.path.join(out, "speedups_light.svg"), fg="#1f2328", grid="#d0d7de", sub="#59636e")
    draw(os.path.join(out, "speedups_dark.svg"), fg="#e6edf3", grid="#3d444d", sub="#9198a1")
