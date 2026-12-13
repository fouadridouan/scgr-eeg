#!/usr/bin/env python3
"""Pre-registered analysis of the official GCD code under protocol B
(PREREGISTRATION_B_GCD_OFFICIAL.md). Writes results_gcd_official/final_gcd_official_summary.txt."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "paper"))
import make_tables as mt  # noqa: E402  (ttest, confirm, stack, RATIO)

SEEDS = [42, 1, 2, 3, 4]
O = HERE / "results_gcd_official"


def official(protocol, seeds, arm):
    auc, acc = [], []
    for s in seeds:
        f = json.load(open(O / f"{protocol}_seed{s}_GCN_PCC_{arm}.json"))["folds"]
        auc += [x["auc"] for x in f]; acc += [x["accuracy"] for x in f]
    return np.array(auc), np.array(acc)


def reimpl(arm):
    auc = []
    for s in SEEDS:
        auc += [x["auc"] for x in json.load(open(HERE / "results_gcd" / f"B_seed{s}_PCC_gcn_{arm}.json"))["folds"]]
    return np.array(auc)


def ci(d, level=0.95):
    n = len(d); se = np.sqrt((1 / n + mt.RATIO) * np.var(d, ddof=1))
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return d.mean() - h, d.mean() + h


L = ["Official GCD code under protocol B (GCN, PCC)\n"]
fa = O / "A_seed42_GCN_PCC_gcd.json"
if fa.exists() and (O / "A_seed42_GCN_PCC_raw.json").exists():
    ga, gacc = official("A", [42], "gcd"); ra, racc = official("A", [42], "raw")
    L.append(f"Fidelity check (official split, KFold 10, seed 42): raw acc {racc.mean():.1f}% AUC {ra.mean():.4f}"
             f" -> GCD acc {gacc.mean():.1f}% AUC {ga.mean():.4f}   (published: 81.9% -> 95.5%)\n")

g, gacc = official("B", SEEDS, "gcd"); r, racc = official("B", SEEDS, "raw"); n = len(g)
L.append(f"Protocol B, {n} paired folds")
L.append(f"  RAW_OFF  AUC {r.mean():.4f} +- {r.std(ddof=1):.4f}  acc {racc.mean():.1f}")
L.append(f"  GCD_OFF  AUC {g.mean():.4f} +- {g.std(ddof=1):.4f}  acc {gacc.mean():.1f}")

d = g - r; t, p = mt.ttest(d); lo, hi = ci(d)
L.append(f"\nH1 gain of official GCD: {d.mean():+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], positive in "
         f"{(d > 0).sum()}/{n}, t={t:.2f}, p={p:.4g}")
L.append("H1 verdict: " + ("SIGNIFICANT GAIN (official GCD retains a gain under protocol B)"
                           if p < 0.05 and d.mean() > 0 else
                           "NO SIGNIFICANT GAIN (official code confirms the re-implementation)"))

s_auc, _ = mt.stack([mt.confirm(s, "GCN", "PCC", "scgr") for s in SEEDS])
s_raw, _ = mt.stack([mt.confirm(s, "GCN", "PCC", "raw") for s in SEEDS])
gs = s_auc - s_raw; dd = gs - d; t2, p2 = mt.ttest(dd); lo2, hi2 = ci(dd)
L.append(f"\nH2 gain(SCGR) - gain(GCD_OFF): {dd.mean():+.4f}, 95% CI [{lo2:+.4f}, {hi2:+.4f}], larger in "
         f"{(dd > 0).sum()}/{n}, t={t2:.2f}, p={p2:.4g}   (gain SCGR {gs.mean():+.4f})")

da = s_auc - g
L.append(f"\nH3 (descriptive) SCGR(GCN) - GCD_OFF absolute AUC: {da.mean():+.4f}, SCGR higher in "
         f"{(da > 0).sum()}/{n}, p={mt.ttest(da)[1]:.4g}")
ri = reimpl("gcd") - reimpl("raw")
L.append(f"    gain of GCD re-implementation {ri.mean():+.4f} vs official {d.mean():+.4f}; "
         f"official - re-implementation gain: {(d - ri).mean():+.4f}, p={mt.ttest(d - ri)[1]:.4g}")

out = "\n".join(L)
print(out)
(O / "final_gcd_official_summary.txt").write_text(out + "\n", encoding="utf-8")
