#!/usr/bin/env python3
"""Pre-registered analysis of the learnable-refiner control (PREREGISTRATION_B_CONTROL.md)."""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "paper"))
import make_tables as mt  # noqa: E402  (ttest, holm, gnn_json, stack)

SEEDS = [42, 1, 2, 3, 4]
C = HERE / "results_control_B"
arms = {
    "FULL": [mt.confirm(s, "GCN", "PCC", "scgr") for s in SEEDS],
    "RAW": [mt.confirm(s, "GCN", "PCC", "raw") for s in SEEDS],
    "CONTROL": [C / f"seed{s}_GCN_PCC_control.json" for s in SEEDS],
    "NOPRE_REG": [C / f"seed{s}_GCN_PCC_nopre_reg.json" for s in SEEDS],
    "PRE_NOREG": [C / f"seed{s}_GCN_PCC_pre_noreg.json" for s in SEEDS],
}
auc, acc = {}, {}
for k, paths in arms.items():
    auc[k], acc[k] = mt.stack(paths)
n = len(auc["FULL"])


def ci(d, level=0.95):
    se = np.sqrt((1 / n + mt.RATIO) * np.var(d, ddof=1))
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return d.mean() - h, d.mean() + h


lines = [f"Learnable-refiner control, GCN PCC protocol B, {n} paired folds\n"]
for k in arms:
    lines.append(f"{k:10s} AUC {auc[k].mean():.4f} +- {auc[k].std(ddof=1):.4f}  acc {acc[k].mean():.1f}")

d = auc["FULL"] - auc["CONTROL"]
t, p2 = mt.ttest(d)
p1 = p2 / 2 if d.mean() > 0 else 1 - p2 / 2
lo, hi = ci(d)
lines.append(f"\nH1 FULL - CONTROL: dAUC {d.mean():+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], "
             f"FULL higher in {(d > 0).sum()}/{n}, t={t:.2f}, p(one-sided)={p1:.4g}")
if p1 < 0.05 and d.mean() > 0:
    verdict = "SUPPORTED: SCGR adds value beyond a learnable refiner"
elif lo >= -0.01 and hi <= 0.01:
    verdict = "EQUIVALENT (CI within +-0.01): no measurable added value of SCGR objectives/pre-training"
else:
    verdict = "INCONCLUSIVE"
lines.append(f"H1 verdict: {verdict}")

ps, txt = [], []
for k in ["NOPRE_REG", "PRE_NOREG"]:
    dd = auc["FULL"] - auc[k]; tt, pp = mt.ttest(dd); ps.append(pp)
    txt.append((k, dd, ci(dd)))
for (k, dd, (l, h)), ph in zip(txt, mt.holm(ps)):
    lines.append(f"H2 FULL - {k}: dAUC {dd.mean():+.4f}, 95% CI [{l:+.4f}, {h:+.4f}], "
                 f"higher in {(dd > 0).sum()}/{n}, p_Holm={ph:.4g}")

lines.append("\nDescriptive: each arm vs RAW")
for k in ["FULL", "CONTROL", "NOPRE_REG", "PRE_NOREG"]:
    dd = auc[k] - auc["RAW"]
    lines.append(f"  {k:10s} - RAW: {dd.mean():+.4f}, won {(dd > 0).sum()}/{n}, p={mt.ttest(dd)[1]:.3g}")
pre = (auc["FULL"] + auc["PRE_NOREG"]) / 2 - (auc["NOPRE_REG"] + auc["CONTROL"]) / 2
reg = (auc["FULL"] + auc["NOPRE_REG"]) / 2 - (auc["PRE_NOREG"] + auc["CONTROL"]) / 2
inter = (auc["FULL"] - auc["NOPRE_REG"]) - (auc["PRE_NOREG"] - auc["CONTROL"])
lines.append(f"  main effect pre-training {pre.mean():+.4f}, regulariser {reg.mean():+.4f}, "
             f"interaction {inter.mean():+.4f}")

e = C / "control_seed42_fold1_test_edges.npz"
if e.exists():
    from sklearn.decomposition import PCA
    F = np.load(e)["refined"].astype(float)
    lines.append(f"  CONTROL fold-1 refined edges: PC1 variance {PCA(3).fit(F).explained_variance_ratio_[0]:.3f} "
                 f"(FULL PCC: 0.945)")

out = "\n".join(lines)
print(out)
(C / "final_control_summary.txt").write_text(out + "\n", encoding="utf-8")
