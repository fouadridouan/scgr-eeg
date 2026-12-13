#!/usr/bin/env python3
"""Confirmation of protocol B (PREREGISTRATION_B_CONFIRM.md), ORIGINAL train.py unmodified.

C1: PCC, seeds 42 (re-used from results_protocol_B), 1, 2, 3, 4.   C2: MSC, PLV, seed 42.
Also LogReg on the same folds for every (graph, seed). Resumable.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common_folds import H5, load

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "SCGR_corrige_diagnostic" / "train.py"
OUT = HERE / "results_confirm_B"
(OUT / "logs").mkdir(parents=True, exist_ok=True)

JOBS = [("G_PCC", s) for s in [42, 1, 2, 3, 4]] + [("G_MSC", 42), ("G_PLV", 42)]
if sys.argv[1:]:                      # optional override, e.g. G_MSC:1 G_PLV:2 (extension C3)
    JOBS = [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[1:]]


def logreg(graph, seed):
    out = OUT / f"seed{seed}_LogReg_{graph[2:]}.json"
    if out.exists():
        return
    X, G, y, patient, groups, splits = load("B", graph, seed)
    iu = np.triu_indices(G.shape[1], 1)
    Z = np.concatenate([X.reshape(len(X), -1), G[:, iu[0], iu[1]]], axis=1)
    Z[~np.isfinite(Z)] = np.nan
    folds = []
    for tr, te in splits:
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=1.0, max_iter=3000)).fit(Z[tr], y[tr])
        p = m.predict_proba(Z[te])[:, 1]
        folds.append(dict(accuracy=100 * accuracy_score(y[te], (p >= .5).astype(int)),
                          auc=roc_auc_score(y[te], p), n_test=int(len(te))))
    out.write_text(json.dumps({"folds": folds}, indent=1))
    print(f"[done] LogReg {graph} seed {seed}: AUC {np.mean([f['auc'] for f in folds]):.3f}",
          flush=True)


for graph, seed in JOBS:
    logreg(graph, seed)
    for gnn in ["GCN", "GIN", "GAT"]:
        for mode in ["raw", "scgr"]:
            name = f"seed{seed}_{gnn}_{graph[2:]}_{mode}"
            out = OUT / f"{name}.json"
            if out.exists():
                print(f"[skip] {name}", flush=True)
                continue
            prev = HERE / "results_protocol_B" / f"{gnn}_PCC_{mode}.json"
            if graph == "G_PCC" and seed == 42 and prev.exists():
                shutil.copyfile(prev, out)                      # pre-stated re-use of seed 42
                print(f"[copy] {name} from results_protocol_B", flush=True)
                continue
            cmd = [sys.executable, str(TRAIN), "--filepath", str(H5["B"]), "--gnn_type", gnn,
                   "--graph_type", graph, "--n_splits", "6", "--seed", str(seed),
                   "--output", str(out)]
            if mode == "raw":
                cmd.append("--no_pretrain")
            if gnn == "GAT":
                cmd += ["--neighbor_rate", "1.0", "--gat_edge_bias"]
            t = time.time()
            print(f"[run ] {name} ...", flush=True)
            with open(OUT / "logs" / f"{name}.log", "w", encoding="utf-8") as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
            print(f"[done] {name} rc={rc} in {(time.time() - t) / 60:.1f} min", flush=True)
