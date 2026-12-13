#!/usr/bin/env python3
"""Pre-specified analysis of protocol B (see PREREGISTRATION_B.md).

Corrected resampled t-test (Nadeau & Bengio 2003) on 6 paired folds, df = k - 1,
variance factor (1/k + n_test/n_train) = 1/6 + 1/5; Holm over the 3 GNNs.
Primary: SCGR - raw (AUC). Secondary: SCGR - LogReg (AUC), accuracy for both.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
K = 6
FACTOR = 1 / K + 1 / (K - 1)


def corrected_t(d):
    d = np.asarray(d, float)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt(FACTOR * var) if var > 0 else np.inf * np.sign(d.mean())
    return t, 2 * stats.t.sf(abs(t), K - 1)


def holm(p):
    p = np.asarray(p); order = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj


def gnn_folds(path):
    d = json.load(open(path)); g = list(d["folds"])[0]
    f = d["folds"][g]
    return (np.array([x["auc"] for x in f]), np.array([x["accuracy"] for x in f]),
            [int(np.sum(x["confusion_matrix"])) for x in f])


lr = json.load(open(HERE / "results_baselines" / "B_PCC.json"))["LogReg"]["folds"]
lr_auc = np.array([f["auc"] for f in lr]); lr_acc = np.array([f["accuracy"] for f in lr])

rows = []
for gnn in ["GCN", "GIN", "GAT"]:
    r_auc, r_acc, n_r = gnn_folds(HERE / "results_protocol_B" / f"{gnn}_PCC_raw.json")
    s_auc, s_acc, n_s = gnn_folds(HERE / "results_protocol_B" / f"{gnn}_PCC_scgr.json")
    assert n_r == n_s, "fold sizes differ between raw and SCGR"
    for comp, a, b, aa, bb in [("SCGR-raw", s_auc, r_auc, s_acc, r_acc),
                               ("SCGR-LogReg", s_auc, lr_auc, s_acc, lr_acc)]:
        t, p = corrected_t(a - b)
        ta, pa = corrected_t(aa - bb)
        rows.append(dict(gnn=gnn, comp=comp, dauc=(a - b).mean(), wins=int(((a - b) > 0).sum()),
                         t=t, p=p, dacc=(aa - bb).mean(), p_acc=pa))
    print(f"{gnn} fold sizes {n_r}")

for comp in ["SCGR-raw", "SCGR-LogReg"]:
    sub = [r for r in rows if r["comp"] == comp]
    adj = holm([r["p"] for r in sub]); adj_a = holm([r["p_acc"] for r in sub])
    print(f"\n=== {comp} (AUC primary; accuracy secondary) ===")
    for r, a, aa in zip(sub, adj, adj_a):
        print(f"{r['gnn']}: dAUC {r['dauc']:+.3f} (wins {r['wins']}/6) t={r['t']:.2f} "
              f"p={r['p']:.4f} p_Holm={a:.4f} | dAcc {r['dacc']:+.1f} pts p_Holm={aa:.4f}")
    if comp == "SCGR-raw":
        ok = all(r["dauc"] > 0 for r in sub) and (adj < 0.05).any()
        print("PRE-SPECIFIED RULE:", "SCGR HELPS" if ok else "no reliable improvement")
