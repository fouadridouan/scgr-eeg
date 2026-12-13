#!/usr/bin/env python3
"""Pre-specified GCD comparison (PREREGISTRATION_B_ABLATION_GCD.md, section GCD comparison).

Protocol B, PCC, seeds 42,1,2,3,4 -> 30 paired folds (same splits).
(i)  gain of GCD  = GCD - its own raw GNN (article-2 framework, results_gcd/)
(ii) gain of SCGR = SCGR(GCN) - raw GCN (original train.py, results_confirm_B/)
Primary: (ii) - (i) per fold, corrected repeated k-fold t-test (df = 29), alpha = 0.05.
Secondary: absolute AUC SCGR - GCD (different GNN implementations; interpret with caution).
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
SEEDS = [42, 1, 2, 3, 4]
RATIO = 1 / 5


def ttest(d):
    d = np.asarray(d, float); n = len(d)
    t = d.mean() / np.sqrt((1 / n + RATIO) * d.var(ddof=1))
    return t, 2 * stats.t.sf(abs(t), n - 1)


def scgr_side(seed, mode):
    d = json.load(open(HERE / "results_confirm_B" / f"seed{seed}_GCN_PCC_{mode}.json"))["folds"]["GCN"]
    return (np.array([x["auc"] for x in d]), np.array([x["accuracy"] for x in d]),
            [int(np.sum(x["confusion_matrix"])) for x in d])


def gcd_side(seed, model):
    d = json.load(open(HERE / "results_gcd" / f"B_seed{seed}_PCC_gcn_{model}.json"))["folds"]
    return (np.array([x["auc"] for x in d]), np.array([x["accuracy"] for x in d]),
            [x["n_test"] for x in d])


cols = {k: ([], []) for k in ["scgr", "raw", "gcd", "graw"]}
for s in SEEDS:
    parts = dict(scgr=scgr_side(s, "scgr"), raw=scgr_side(s, "raw"),
                 gcd=gcd_side(s, "gcd"), graw=gcd_side(s, "raw"))
    sizes = {k: v[2] for k, v in parts.items()}
    assert len({tuple(v) for v in sizes.values()}) == 1, f"fold mismatch seed {s}: {sizes}"
    for k, v in parts.items():
        cols[k][0].append(v[0]); cols[k][1].append(v[1])
auc = {k: np.concatenate(v[0]) for k, v in cols.items()}
acc = {k: np.concatenate(v[1]) for k, v in cols.items()}
n = len(auc["scgr"])

print(f"n folds = {n}")
for k, lab in [("raw", "raw GCN (train.py)"), ("scgr", "SCGR (GCN)"),
               ("graw", "raw GCN (GCD framework)"), ("gcd", "GCD (GCN)")]:
    print(f"{lab:26s} AUC {auc[k].mean():.4f} (sd {auc[k].std(ddof=1):.4f})  acc {acc[k].mean():.2f}")

g_scgr, g_gcd = auc["scgr"] - auc["raw"], auc["gcd"] - auc["graw"]
print("\n--- gains (descriptive) ---")
for lab, g in [("(ii) SCGR gain", g_scgr), ("(i)  GCD gain", g_gcd)]:
    t, p = ttest(g)
    print(f"{lab}: dAUC {g.mean():+.4f} wins {int((g > 0).sum())}/{n} t={t:+.2f} p={p:.2g}")

d = g_scgr - g_gcd; t, p = ttest(d)
print("\n--- PRIMARY: (ii) - (i), difference of paired gains ---")
print(f"dGain {d.mean():+.4f} SCGR-gain larger in {int((d > 0).sum())}/{n} folds t={t:+.2f} p={p:.2g}")
print("PRE-SPECIFIED RESULT:", "SCGR gain > GCD gain (significant)" if d.mean() > 0 and p < 0.05 else
      "GCD gain > SCGR gain (significant)" if d.mean() < 0 and p < 0.05 else "no significant difference")

da = auc["scgr"] - auc["gcd"]; t, p = ttest(da)
dacc = acc["scgr"] - acc["gcd"]
print("\n--- SECONDARY: absolute AUC SCGR - GCD (different implementations) ---")
print(f"dAUC {da.mean():+.4f} SCGR higher in {int((da > 0).sum())}/{n} folds t={t:+.2f} p={p:.2g} | dAcc {dacc.mean():+.2f}")
