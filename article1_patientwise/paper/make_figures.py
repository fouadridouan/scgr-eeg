#!/usr/bin/env python3
"""Generate the result figures of article 1 directly from the JSON result files.

Leakage-free results (protocol B, 30 paired folds). Usage (from article1_patientwise/):
    py -3.13 paper/make_figures.py
Writes paper/figures/fig_raw_vs_scgr.pdf and fig_gcd.pdf. Read-only on all result folders.
Palette checked for colour-vision deficiency (OKLab dE x100: normal 16.5, protan 10.3,
deutan 14.6, tritan 14.3).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tables as mt  # noqa: E402  (loaders and statistics, unchanged)

OUT = Path(__file__).resolve().parent / "figures"
GNNS = ["GCN", "GIN", "GAT"]
GRAPHS = ["PCC", "MSC", "PLV"]
COL = {"GCN": "#356C93", "GIN": "#D49A3A", "GAT": "#4FA38A"}
RAW = "#B9C2C8"; INK = "#222222"; GRID = "#E6E6E6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
    "axes.unicode_minus": True})


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


def confirm_data():
    """Per (graph, GNN): raw / SCGR AUC over 30 folds, LogReg AUC, Holm p as pre-registered
    (PCC: family of 3; MSC+PLV: family of 6)."""
    d = {}
    for graph in GRAPHS:
        seeds = mt.available_seeds(graph)
        lr, _ = mt.stack([mt.ROOT / "results_confirm_B" / f"seed{s}_LogReg_{graph}.json" for s in seeds],
                         mt.lr_json)
        for g in GNNS:
            ra, _ = mt.stack([mt.confirm(s, g, graph, "raw") for s in seeds])
            sa, _ = mt.stack([mt.confirm(s, g, graph, "scgr") for s in seeds])
            d[graph, g] = dict(raw=ra, scgr=sa, lr=lr, p=mt.ttest(sa - ra)[1])
    for fam in (["PCC"], ["MSC", "PLV"]):
        keys = [(gr, g) for gr in fam for g in GNNS]
        for k, ph in zip(keys, mt.holm([d[k]["p"] for k in keys])):
            d[k]["pH"] = ph
    return d


def fig_raw_vs_scgr(d):
    """Raw GNN vs SCGR, mean +- SD over 30 folds, one panel per GNN, shared legend."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True)
    w = 0.36
    for ax, g in zip(axes, GNNS):
        for i, graph in enumerate(GRAPHS):
            r = d[graph, g]
            for off, arr, col in [(-w / 2, r["raw"], RAW), (w / 2, r["scgr"], COL[g])]:
                ax.bar(i + off, arr.mean(), w - 0.03, color=col, yerr=arr.std(ddof=1),
                       error_kw=dict(lw=0.8, capsize=2, ecolor=INK), zorder=2)
            ax.text(i + w / 2, r["scgr"].mean() + r["scgr"].std(ddof=1) + 0.005,
                    f"{r['scgr'].mean():.3f}\n{stars(r['pH'])}", ha="center", va="bottom",
                    fontsize=6.5, color=INK)
            ax.plot([i - w - 0.02, i + w + 0.02], [r["lr"].mean()] * 2, ls="--", lw=1.0, color=INK,
                    zorder=3)
        ax.set_xticks(range(3), GRAPHS); ax.set_title(g); ax.set_ylim(0.80, 1.0)
    axes[0].set_ylabel("AUC (mean $\\pm$ SD, 30 folds)")
    handles = [Patch(color=RAW, label="Raw GNN")] + \
              [Patch(color=COL[g], label=f"SCGR-{g}") for g in GNNS] + \
              [Line2D([], [], ls="--", lw=1.0, color=INK, label="Logistic regression")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(bottom=0.17, wspace=0.12)
    fig.savefig(OUT / "fig_raw_vs_scgr.pdf"); plt.close(fig)


def fig_gcd():
    """Paired gains of GCD and SCGR over their own raw GCN (30 folds)."""
    gs, gg = [], []
    for s in mt.SEEDS:
        sc = mt.gnn_json(mt.confirm(s, "GCN", "PCC", "scgr"))[0]
        rw = mt.gnn_json(mt.confirm(s, "GCN", "PCC", "raw"))[0]
        f = {m: np.array([x["auc"] for x in json.load(open(
            mt.ROOT / "results_gcd" / f"B_seed{s}_PCC_gcn_{m}.json"))["folds"]]) for m in ("gcd", "raw")}
        gs.append(sc - rw); gg.append(f["gcd"] - f["raw"])
    gs, gg = np.concatenate(gs), np.concatenate(gg)
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    ax.axhline(0, color=INK, lw=0.8)
    for a, b in zip(gg, gs):
        ax.plot([0, 1], [a, b], color=GRID, lw=0.8, zorder=1)
    rng = np.random.default_rng(0)
    for x, arr, col, side in [(0, gg, "#8A949B", -1), (1, gs, COL["GCN"], 1)]:
        ax.scatter(x + rng.uniform(-0.06, 0.06, len(arr)), arr, s=14, color=col, edgecolor="white",
                   linewidth=0.6, zorder=3)
        ax.plot([x - 0.18, x + 0.18], [arr.mean()] * 2, color=INK, lw=1.6, zorder=4)
        ax.text(x + side * 0.24, arr.mean(), f"{arr.mean():+.3f}".replace("-", "−"),
                va="center", ha="right" if side < 0 else "left", fontsize=7.5, color=INK)
    ax.set_xticks([0, 1], ["GCD", "SCGR"]); ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("$\\Delta$AUC vs own raw GCN")
    fig.savefig(OUT / "fig_gcd.pdf"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_raw_vs_scgr(confirm_data()); fig_gcd()
    for f in ("fig_raw_vs_scgr.pdf", "fig_gcd.pdf"):
        print("wrote", OUT / f)
