#!/usr/bin/env python3
"""GCD vs raw-graph GNN (article-2 implementation, imported unmodified) on the article-1 data,
same folds as train.py, protocols A/B/C, graph PCC.

Inner validation (early stopping) uses the protocol's own grouping: windows (A), seizures (B),
patients (C), so each protocol is internally consistent.
Usage: py -3.13 gcd_protocols.py [--protocols A B C] [--archs gcn gat] [--quick]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from common_folds import load

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scgr_eeg.gcd import GCDConfig, run_fold_gcd  # noqa: E402
from scgr_eeg.train import TrainConfig, run_fold  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--protocols", nargs="+", default=["A", "B", "C"])
ap.add_argument("--archs", nargs="+", default=["gcn", "gat"])
ap.add_argument("--graph", default="G_PCC")
ap.add_argument("--quick", action="store_true", help="2 epochs, 1 fold (smoke test)")
ap.add_argument("--seeds", nargs="+", type=int, default=[42])
args = ap.parse_args()

OUT = HERE / ("results_gcd_smoke" if args.quick else "results_gcd")
OUT.mkdir(exist_ok=True)

for protocol, seed in [(p, s) for p in args.protocols for s in args.seeds]:
    X, G, y, patient, groups, splits = load(protocol, args.graph, seed)
    subj = np.arange(len(y)) if groups is None else groups
    for arch in args.archs:
        for model in ["raw", "gcd"]:
            name = f"{protocol}_seed{seed}_{args.graph[2:]}_{arch}_{model}"
            out = OUT / f"{name}.json"
            if out.exists():
                print(f"[skip] {name}", flush=True)
                continue
            folds = []
            for k, (tr, te) in enumerate(splits[:1] if args.quick else splits):
                Xf = X.copy()
                med = np.nanmedian(Xf[tr], axis=0)                 # train-only imputation
                bad = ~np.isfinite(Xf)
                Xf[bad] = np.broadcast_to(med, Xf.shape)[bad]
                ep = dict(max_epochs=2, pretrain_epochs=2) if args.quick else {}
                if model == "raw":
                    cfg = TrainConfig(use_scgr=False, arch=arch, jk=True, **ep)
                    p, log = run_fold(G, Xf, y, subj, tr, te, cfg, seed=seed + k, signed=True)
                else:
                    cfg = GCDConfig(arch=arch, **ep)
                    p, log = run_fold_gcd(G, Xf, y, subj, tr, te, cfg, seed=seed + k,
                                          signed=True)
                folds.append(dict(accuracy=100 * accuracy_score(y[te], (p >= 0.5).astype(int)),
                                  auc=roc_auc_score(y[te], p), n_test=int(len(te)),
                                  test_patients=sorted(map(int, set(patient[te])))))
                print(f"  {name} fold {k + 1}: acc {folds[-1]['accuracy']:.1f} "
                      f"AUC {folds[-1]['auc']:.3f}", flush=True)
            acc = [f["accuracy"] for f in folds]
            auc = [f["auc"] for f in folds]
            res = dict(folds=folds, accuracy_mean=float(np.mean(acc)),
                       accuracy_std=float(np.std(acc)), auc_mean=float(np.mean(auc)),
                       auc_std=float(np.std(auc)))
            out.write_text(json.dumps(res, indent=1))
            print(f"[done] {name}: acc {np.mean(acc):.1f} +/- {np.std(acc):.1f} "
                  f"AUC {np.mean(auc):.3f}", flush=True)
