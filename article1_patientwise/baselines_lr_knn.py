#!/usr/bin/env python3
"""Non-graph baselines on the same folds as train.py, for protocols A/B/C and PCC/MSC/PLV.

Input vector = node features (16 x 10) + upper triangle of the connectivity graph (120).
  * LogReg: L2 logistic regression (C = 1), median imputation + scaling fitted on train only.
  * 1-NN : nearest neighbour (memorisation probe: high only if near-duplicates cross the split).
Writes results_baselines/<protocol>_<graph>.json with per-fold metrics.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common_folds import load

OUT = Path(__file__).resolve().parent / "results_baselines"
OUT.mkdir(exist_ok=True)

MODELS = {
    "LogReg": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                    LogisticRegression(C=1.0, max_iter=3000)),
    "1NN": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 KNeighborsClassifier(n_neighbors=1)),
}

for protocol in ["A", "B", "C"]:
    for graph in ["G_PCC", "G_MSC", "G_PLV"]:
        X, G, y, patient, groups, splits = load(protocol, graph)
        iu = np.triu_indices(G.shape[1], 1)
        Z = np.concatenate([X.reshape(len(X), -1), G[:, iu[0], iu[1]]], axis=1)
        Z[~np.isfinite(Z)] = np.nan
        res = {}
        for name, make in MODELS.items():
            folds = []
            for tr, te in splits:
                m = make().fit(Z[tr], y[tr])
                p = m.predict_proba(Z[te])[:, 1]
                folds.append(dict(accuracy=100 * accuracy_score(y[te], (p >= 0.5).astype(int)),
                                  auc=roc_auc_score(y[te], p),
                                  test_patients=sorted(map(int, set(patient[te])))))
            acc = [f["accuracy"] for f in folds]
            auc = [f["auc"] for f in folds]
            res[name] = dict(folds=folds, accuracy_mean=float(np.mean(acc)),
                             accuracy_std=float(np.std(acc)), auc_mean=float(np.mean(auc)),
                             auc_std=float(np.std(auc)))
            print(f"{protocol} {graph} {name:6s} acc {np.mean(acc):5.1f} +/- {np.std(acc):4.1f}"
                  f"  AUC {np.mean(auc):.3f}", flush=True)
        (OUT / f"{protocol}_{graph[2:]}.json").write_text(json.dumps(res, indent=1))
