#!/usr/bin/env python3
"""Official GCD code (Quentin2022/Graph-Contrastive-Denoising-Module) under protocol B
(PREREGISTRATION_B_GCD_OFFICIAL.md). The official train.py is executed in a fresh process with only
the pre-registered changes, applied in memory: protocol-B split, set_seed(seed), if_pretrain arm,
data path, plots disabled. No official file is edited.

Usage:
    py -3.13 run_gcd_official_B.py                 # fidelity check + 5 seeds x 2 arms (resumable)
    py -3.13 run_gcd_official_B.py --check-folds   # verify folds == results_confirm_B folds
    py -3.13 run_gcd_official_B.py --one B 42 gcd  # one run (used internally)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = HERE.parent.parent / "external" / "GCD-official"
DATA = HERE.parent / "SCGR_corrige_diagnostic" / "processed_data.h5"
H5B = HERE / "processed_data_seizure_groups.h5"
OUT = HERE / "results_gcd_official"
SEEDS = [42, 1, 2, 3, 4]
N_SPLITS = 6


def protocol_b_splits(labels, seed):
    import h5py
    from sklearn.model_selection import StratifiedGroupKFold
    with h5py.File(H5B, "r") as f:
        groups = f["subject_id"][:]
    cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
    return list(cv.split(labels.reshape(-1, 1), labels, groups))


def run_one(protocol, seed, arm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None                      # change 5: no interactive plots
    sys.argv = [sys.argv[0]]                             # official argparse reads sys.argv
    sys.path.insert(0, str(EXT))
    import torch
    import utils as U                                    # official utils.py

    orig_load = U.load_data

    def load_data(filepath=None, **kw):                  # change 4: data path
        return orig_load(filepath=str(DATA), **kw)
    U.load_data = load_data

    if protocol == "B":                                  # change 1: protocol-B split
        def split(node_features, labels, graphs, n_splits=10):
            out = []
            for tr, te in protocol_b_splits(labels, seed):
                pack = lambda i: {"features": torch.tensor(node_features[i], dtype=torch.float32),
                                  "labels": torch.tensor(labels[i], dtype=torch.long),
                                  "graphs": torch.tensor(graphs[i], dtype=torch.float32)}
                out.append({"train": pack(tr), "test": pack(te)})
            return out
        U.ten_fold_split = split

    src = (EXT / "train.py").read_text(encoding="utf-8")
    for old, new in [("set_seed()\n", f"set_seed({seed})\n"),                     # change 2
                     ("if_pretrain = True", f"if_pretrain = {arm == 'gcd'}")]:      # change 3
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    ns = {"__name__": "__main__", "__file__": str(EXT / "train.py")}
    t0 = time.time()
    exec(compile(src, str(EXT / "train.py"), "exec"), ns)
    folds = [{"auc": float(a), "accuracy": float(c), "sensitivity": float(s), "specificity": float(p)}
             for a, c, s, p in zip(ns["auc_scores"], ns["fold_accuracies"],
                                   ns["sensitivities"], ns["specificities"])]
    res = {"code": "official GCD (Quentin2022/Graph-Contrastive-Denoising-Module, main)",
           "protocol": protocol, "seed": seed, "arm": arm, "gnn": "GCN", "graph": "G_PCC",
           "minutes": round((time.time() - t0) / 60, 1), "folds": folds}
    OUT.mkdir(exist_ok=True)
    (OUT / f"{protocol}_seed{seed}_GCN_PCC_{arm}.json").write_text(json.dumps(res, indent=1))
    print("AUC per fold:", [round(f["auc"], 4) for f in folds])


def check_folds():
    """Compare the test indices with those of common_folds (same as results_confirm_B)."""
    import h5py
    import numpy as np
    import common_folds
    with h5py.File(DATA, "r") as f:
        lab = np.array([0 if l == b"preical" else 1 for l in f["labels"][:]])
    for s in SEEDS:
        ref = common_folds.load("B", "G_PCC", seed=s)[-1]
        mine = protocol_b_splits(lab, s)
        same = all(np.array_equal(a[1], b[1]) for a, b in zip(ref, mine)) and len(ref) == len(mine)
        print(f"seed {s}: folds identical = {same}")
        assert same


def main():
    if "--one" in sys.argv:
        i = sys.argv.index("--one")
        run_one(sys.argv[i + 1], int(sys.argv[i + 2]), sys.argv[i + 3])
        return
    if "--check-folds" in sys.argv:
        check_folds()
        return
    OUT.mkdir(exist_ok=True)
    jobs = [("A", 42, a) for a in ("gcd", "raw")] + [("B", s, a) for s in SEEDS for a in ("gcd", "raw")]
    for protocol, seed, arm in jobs:
        out = OUT / f"{protocol}_seed{seed}_GCN_PCC_{arm}.json"
        if out.exists():
            continue
        t0 = time.time()
        with open(OUT / f"{protocol}_seed{seed}_{arm}.log", "w") as log:
            rc = subprocess.call([sys.executable, __file__, "--one", protocol, str(seed), arm],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
        with open(OUT / "progress.txt", "a") as p:
            p.write(f"{time.strftime('%H:%M')} {protocol} seed{seed} {arm} rc={rc} "
                    f"{(time.time() - t0) / 60:.1f} min\n")


if __name__ == "__main__":
    main()
