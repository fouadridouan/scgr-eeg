#!/usr/bin/env python3
"""Patient-wise re-evaluation grid for article 1 (calls the ORIGINAL train.py, unmodified).

3 GNNs x 3 graphs x {SCGR, raw}, StratifiedGroupKFold by patient (6 folds, seed 42).
Skips runs whose JSON already exists (resumable). Logs to results/logs/.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "SCGR_corrige_diagnostic" / "train.py"
H5 = HERE / "processed_data_with_subject.h5"
OUT = HERE / "results"
LOGS = OUT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

GNNS = ["GCN", "GIN", "GAT"]
GRAPHS = ["G_PCC", "G_MSC", "G_PLV"]

runs = []
for gnn in GNNS:
    for graph in GRAPHS:
        for mode in ["raw", "scgr"]:
            runs.append((gnn, graph, mode))

for gnn, graph, mode in runs:
    name = f"{gnn}_{graph[2:]}_{mode}"
    out = OUT / f"{name}.json"
    if out.exists():
        print(f"[skip] {name}", flush=True)
        continue
    cmd = [sys.executable, str(TRAIN), "--filepath", str(H5), "--gnn_type", gnn,
           "--graph_type", graph, "--n_splits", "6", "--seed", "42", "--output", str(out)]
    if mode == "raw":
        cmd.append("--no_pretrain")
    if gnn == "GAT":
        cmd += ["--neighbor_rate", "1.0", "--gat_edge_bias"]
    t = time.time()
    print(f"[run ] {name} ...", flush=True)
    with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
    print(f"[done] {name} rc={rc} in {(time.time() - t) / 60:.1f} min", flush=True)
