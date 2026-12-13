#!/usr/bin/env python3
"""Fig. 1: class-wise mean input connectivity (as given to the models: symmetrised, zero diagonal,
clipped to [-1, 1]) and the ictal - preictal difference, for PCC, MSC and PLV. All windows used.
Usage (from article1_patientwise/): py -3.13 paper/make_fig_connectivity.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common_folds import load  # noqa: E402  (same graph cleaning as the original utils.load_data)

CH = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
      "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "F8-T8", "FZ-CZ", "CZ-PZ", "FP2-F8"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 8,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300})

fig, axes = plt.subplots(3, 3, figsize=(7.1, 7.0), constrained_layout=True)
for r, g in enumerate(["PCC", "MSC", "PLV"]):
    _, G, y, _, _, _ = load("B", f"G_{g}")
    off = ~np.eye(16, dtype=bool)
    ict, pre = G[y == 1].mean(0), G[y == 0].mean(0)
    diff = ict - pre
    lo = min(ict[off].min(), pre[off].min()); hi = max(ict[off].max(), pre[off].max())
    dm = np.abs(diff[off]).max()
    for c, (M, title) in enumerate([(ict, "ictal"), (pre, "preictal"), (diff, "ictal $-$ preictal")]):
        ax = axes[r, c]
        M = np.where(off, M, np.nan)
        if c < 2 and g != "PCC":
            cm, vmin, vmax = plt.get_cmap("Blues").copy(), lo, hi
        elif c < 2:
            m = max(abs(lo), abs(hi)); cm, vmin, vmax = plt.get_cmap("RdBu_r").copy(), -m, m
        else:
            cm, vmin, vmax = plt.get_cmap("RdBu_r").copy(), -dm, dm
        cm.set_bad("#BBBBBB")
        im = ax.imshow(M, cmap=cm, vmin=vmin, vmax=vmax)
        ax.set_title(f"{g} | {title}")
        ax.set_xticks(range(16)); ax.set_yticks(range(16))
        ax.set_xticklabels(CH if r == 2 else [], rotation=90, fontsize=5.5)
        ax.set_yticklabels(CH if c == 0 else [], fontsize=5.5)
        ax.tick_params(length=1.5)
        if c >= 1:
            fig.colorbar(im, ax=ax if c == 2 else axes[r, :2].tolist(), shrink=0.8, pad=0.02)
    print(f"{g}: n_ictal={int((y == 1).sum())} n_preictal={int((y == 0).sum())} "
          f"mean off-diag ictal {ict[off].mean():.3f} preictal {pre[off].mean():.3f} max|diff| {dm:.3f}")
fig.savefig(HERE / "figures" / "fig_connectivity.pdf")
print("wrote", HERE / "figures" / "fig_connectivity.pdf")
