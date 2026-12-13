#!/usr/bin/env python3
"""Pre-specified analysis of the protocol-B confirmation (PREREGISTRATION_B_CONFIRM.md).

C1: PCC, seeds 42,1,2,3,4 -> 30 paired folds per GNN; corrected repeated k-fold t-test
    t = mean(d) / sqrt((1/(k r) + n_test/n_train) var(d)), df = k r - 1; Holm over 3 GNNs.
C2: MSC / PLV, seed 42 (whatever is available), r = 1, Holm over available tests.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
R = HERE / "results_confirm_B"
K, RATIO = 6, 1 / 5


def ttest(d):
    d = np.asarray(d, float); n = len(d)
    t = d.mean() / np.sqrt((1 / n + RATIO) * d.var(ddof=1))
    return t, 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj


def gnn(seed, g, graph, mode):
    f = R / f"seed{seed}_{g}_{graph}_{mode}.json"
    if not f.exists():
        return None
    d = json.load(open(f))["folds"][g]
    return (np.array([x["auc"] for x in d]), np.array([x["accuracy"] for x in d]),
            [int(np.sum(x["confusion_matrix"])) for x in d])


def lr(seed, graph):
    d = json.load(open(R / f"seed{seed}_LogReg_{graph}.json"))["folds"]
    return (np.array([x["auc"] for x in d]), np.array([x["accuracy"] for x in d]),
            [x["n_test"] for x in d])


def block(title, seeds, graph, gnns=("GCN", "GIN", "GAT")):
    print(f"\n=== {title} ===")
    out = {}
    for g in gnns:
        R_, S_, L_ = [], [], []
        for s in seeds:
            r, sc, l = gnn(s, g, graph, "raw"), gnn(s, g, graph, "scgr"), lr(s, graph)
            if r is None or sc is None:
                break
            assert r[2] == sc[2] == l[2], f"fold mismatch {g} seed {s}"
            R_.append(r); S_.append(sc); L_.append(l)
        else:
            cat = lambda L, i: np.concatenate([x[i] for x in L])  # noqa: E731
            out[g] = dict(raw=cat(R_, 0), scgr=cat(S_, 0), lr=cat(L_, 0),
                          raw_acc=cat(R_, 1), scgr_acc=cat(S_, 1), lr_acc=cat(L_, 1))
    for comp, ref in [("SCGR - raw", "raw"), ("SCGR - LogReg", "lr")]:
        res = {g: (ttest(o["scgr"] - o[ref]), ttest(o["scgr_acc"] - o[ref + "_acc"]), o)
               for g, o in out.items()}
        if not res:
            print("  (no complete data)"); continue
        adj = holm([v[0][1] for v in res.values()]); adja = holm([v[1][1] for v in res.values()])
        print(f"  -- {comp}")
        for (g, ((t, p), (ta, pa), o)), a, aa in zip(res.items(), adj, adja):
            d = o["scgr"] - o[ref]; da = o["scgr_acc"] - o[ref + "_acc"]
            print(f"  {g}: n={len(d)} AUC {o['scgr'].mean():.3f} vs {o[ref].mean():.3f} "
                  f"dAUC {d.mean():+.3f} wins {int((d > 0).sum())}/{len(d)} t={t:.2f} "
                  f"p={p:.2g} p_Holm={a:.2g} | dAcc {da.mean():+.1f} p_Holm={aa:.2g}")
        if comp == "SCGR - raw" and title.startswith("C1"):
            ok = len(res) == 3 and all((v[2]["scgr"] - v[2]["raw"]).mean() > 0
                                       for v in res.values()) and (adj < 0.05).all()
            print("  PRE-SPECIFIED C1 RULE:", "CONFIRMED" if ok else "NOT confirmed")
    return out


block("C1: PCC, seeds 42,1,2,3,4", [42, 1, 2, 3, 4], "PCC")
for graph in ["MSC", "PLV"]:
    block(f"C2: {graph}, seed 42", [42], graph)
