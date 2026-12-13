#!/usr/bin/env python3
"""SCGR ablation in protocol B (PREREGISTRATION_B_ABLATION_GCD.md). ORIGINAL train.py unmodified.
GCN, PCC, seeds 42,1,2,3,4. Resumable."""
import subprocess
import sys
import time
from pathlib import Path

from common_folds import H5

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "SCGR_corrige_diagnostic" / "train.py"
OUT = HERE / "results_ablation_B"
(OUT / "logs").mkdir(parents=True, exist_ok=True)

VARIANTS = {"no_con": ["--lambda_con", "0"],
            "no_rec": ["--lambda_rec", "0"],
            "no_spec": ["--lambda_spec", "0"],
            "con_only": ["--lambda_rec", "0", "--lambda_spec", "0"]}

for seed in [42, 1, 2, 3, 4]:
    for var, extra in VARIANTS.items():
        name = f"seed{seed}_GCN_PCC_{var}"
        out = OUT / f"{name}.json"
        if out.exists():
            print(f"[skip] {name}", flush=True)
            continue
        cmd = [sys.executable, str(TRAIN), "--filepath", str(H5["B"]), "--gnn_type", "GCN",
               "--graph_type", "G_PCC", "--n_splits", "6", "--seed", str(seed),
               "--output", str(out)] + extra
        t = time.time()
        print(f"[run ] {name} ...", flush=True)
        with open(OUT / "logs" / f"{name}.log", "w", encoding="utf-8") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
        print(f"[done] {name} rc={rc} in {(time.time() - t) / 60:.1f} min", flush=True)
