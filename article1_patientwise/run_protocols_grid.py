#!/usr/bin/env python3
"""Protocols A (random windows) and B (seizure-grouped) with the ORIGINAL train.py (unmodified):
graph PCC, GCN/GIN/GAT, raw and SCGR, 6 folds, seed 42. Protocol C is run_patientwise_grid.py.
Resumable: existing JSON outputs are skipped.
"""
import subprocess
import sys
import time
from pathlib import Path

from common_folds import H5

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "SCGR_corrige_diagnostic" / "train.py"

PROTOCOLS = sys.argv[1:] or ["B", "A"]   # B first (patient-specific setting, priority)
for protocol in PROTOCOLS:
    out_dir = HERE / f"results_protocol_{protocol}"
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    for gnn in ["GCN", "GIN", "GAT"]:
        for mode in ["raw", "scgr"]:
            name = f"{gnn}_PCC_{mode}"
            out = out_dir / f"{name}.json"
            if out.exists():
                print(f"[skip] {protocol} {name}", flush=True)
                continue
            cmd = [sys.executable, str(TRAIN), "--filepath", str(H5[protocol]), "--gnn_type", gnn,
                   "--graph_type", "G_PCC", "--n_splits", "6", "--seed", "42", "--output", str(out)]
            if mode == "raw":
                cmd.append("--no_pretrain")
            if gnn == "GAT":
                cmd += ["--neighbor_rate", "1.0", "--gat_edge_bias"]
            t = time.time()
            print(f"[run ] {protocol} {name} ...", flush=True)
            with open(out_dir / "logs" / f"{name}.log", "w", encoding="utf-8") as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
            print(f"[done] {protocol} {name} rc={rc} in {(time.time() - t) / 60:.1f} min", flush=True)
