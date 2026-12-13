#!/usr/bin/env python3
"""Pre-specified ablation analysis (PREREGISTRATION_B_ABLATION_GCD.md, section Ablation).

GCN, PCC, protocol B, seeds 42,1,2,3,4 -> 30 paired folds.
Each variant vs full SCGR: corrected repeated k-fold t-test on AUC (df = 29), Holm over 4 variants.
"Necessary" component = removing it lowers AUC with p_Holm < 0.05. Raw GCN reported as floor.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
FULL = HERE / "results_confirm_B"
ABL = HERE / "results_ablation_B"
SEEDS = [42, 1, 2, 3, 4]
VARIANTS = ["no_con", "no_rec", "no_spec", "con_only"]
REMOVED = {"no_con": "contrastive", "no_rec": "reconstruction", "no_spec": "spectral",
           "con_only": "reconstruction+spectral"}
RATIO = 1 / 5


def ttest(d):
    d = np.asarray(d, float); n = len(d)
    t = d.mean() / np.sqrt((1 / n + RATIO) * d.var(ddof=1))
    return t, 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj


def load(path):
    d = json.load(open(path))["folds"]["GCN"]
    return (np.array([x["auc"] for x in d]), np.array([x["accuracy"] for x in d]),
            [int(np.sum(x["confusion_matrix"])) for x in d])


def collect(get):
    auc, acc, sizes = [], [], []
    for s in SEEDS:
        a, c, n = load(get(s)); auc.append(a); acc.append(c); sizes.append(n)
    return np.concatenate(auc), np.concatenate(acc), sizes


full = collect(lambda s: FULL / f"seed{s}_GCN_PCC_scgr.json")
raw = collect(lambda s: FULL / f"seed{s}_GCN_PCC_raw.json")
var = {v: collect(lambda s, v=v: ABL / f"seed{s}_GCN_PCC_{v}.json") for v in VARIANTS}
for v, x in var.items():
    assert x[2] == full[2] == raw[2], f"fold mismatch for {v}"

print(f"n folds = {len(full[0])}")
print(f"raw GCN   AUC {raw[0].mean():.4f} (sd {raw[0].std(ddof=1):.4f})  acc {raw[1].mean():.2f}")
print(f"full SCGR AUC {full[0].mean():.4f} (sd {full[0].std(ddof=1):.4f})  acc {full[1].mean():.2f}")

res = {v: ttest(x[0] - full[0]) for v, x in var.items()}
adj = holm([res[v][1] for v in VARIANTS])
print("\n--- variant - full SCGR (AUC), Holm over 4 ---")
for v, a in zip(VARIANTS, adj):
    x = var[v]; d = x[0] - full[0]; t, p = res[v]
    verdict = ("NECESSARY (removal lowers AUC)" if d.mean() < 0 and a < 0.05 else
               "removal RAISES AUC (significant)" if d.mean() > 0 and a < 0.05 else
               "no measurable contribution")
    print(f"{v:9s} (removes {REMOVED[v]:24s}) AUC {x[0].mean():.4f} dAUC {d.mean():+.4f} "
          f"higher {int((d > 0).sum())}/{len(d)} t={t:+.2f} p={p:.2g} p_Holm={a:.2g} "
          f"dAcc {(x[1] - full[1]).mean():+.2f} -> {verdict}")

print("\n--- descriptive: each variant - raw GCN (AUC), no correction ---")
for v in VARIANTS:
    d = var[v][0] - raw[0]; t, p = ttest(d)
    print(f"{v:9s} dAUC {d.mean():+.4f} wins {int((d > 0).sum())}/{len(d)} t={t:+.2f} p={p:.2g}")
d = full[0] - raw[0]; t, p = ttest(d)
print(f"{'full':9s} dAUC {d.mean():+.4f} wins {int((d > 0).sum())}/{len(d)} t={t:+.2f} p={p:.2g}")
