#!/usr/bin/env python3
"""Learnable-refiner control in protocol B (PREREGISTRATION_B_CONTROL.md). GCN, PCC, seeds 42,1,2,3,4.

Arms: PRE_NOREG  -> original train.py unmodified with --alpha 0 (subprocess)
      NOPRE_REG  -> untrained refiner, alpha = 0.1   (fold loop of train.py, functions imported read-only)
      CONTROL    -> untrained refiner, alpha = 0     (idem)
FULL and RAW are the existing results_confirm_B files.
First step: fidelity check (FULL, seed 42, fold 1 must give AUC 0.9385). Resumable.
"""
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common_folds import H5

HERE = Path(__file__).resolve().parent
ORIG = HERE.parent / "SCGR_corrige_diagnostic"
TRAIN = ORIG / "train.py"
OUT = HERE / "results_control_B"
(OUT / "logs").mkdir(parents=True, exist_ok=True)
SEEDS = [42, 1, 2, 3, 4]
CHECK_AUC = 0.9385

sys.path.insert(0, str(ORIG))
import torch  # noqa: E402
from torch import optim  # noqa: E402
from hyperparameters import get_model_params, parse_args_SCGR  # noqa: E402
from pretraining import SCGR, build_scgr_refiner  # noqa: E402
from utils import load_data  # noqa: E402
import train as T  # noqa: E402


def log(msg):
    print(msg, flush=True)
    with open(OUT / "progress.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def get_args(seed, alpha):
    sys.argv = [sys.argv[0], "--filepath", str(H5["B"]), "--gnn_type", "GCN", "--graph_type", "G_PCC",
                "--n_splits", "6", "--seed", str(seed), "--alpha", str(alpha)]
    return parse_args_SCGR()


def run_folds(seed, alpha, pretrain, folds=None, dump_edges=None):
    """Fold loop of train.py main() for GCN; pretrain=False replaces SCGR() by an untrained refiner."""
    args = get_args(seed, alpha)
    T.set_seed(args.seed)
    device = torch.device("cpu")
    datasets = load_data(filepath=args.filepath, graph_type=args.graph_type,
                         n_splits=args.n_splits, seed=args.seed)
    num_nodes = datasets[0]["train"]["graphs"].shape[-1]
    num_features = datasets[0]["train"]["features"].shape[-1]
    results = []
    for fold, data in enumerate(datasets):
        if folds is not None and fold not in folds:
            continue
        T.set_seed(args.seed + fold)
        train_loader = T.make_loader(data["train"], args.batch_size, True)
        test_loader = T.make_loader(data["test"], args.batch_size, False)
        if pretrain:
            refiner, _ = SCGR(train_loader, num_nodes=num_nodes, epochs=args.pretraining_epochs,
                              hidden_layers=tuple(args.embeddings_layers), latent_dim=args.latent_dim,
                              projection_dim=args.projection_dim,
                              dropout_rate=args.embeddings_dropout_rate,
                              pretraining_lr=args.pretraining_lr,
                              pretraining_weight_decay=args.pretraining_weight_decay,
                              lambda_con=args.lambda_con, lambda_rec=args.lambda_rec,
                              lambda_spec=args.lambda_spec, spectral_k=args.spectral_k,
                              temperature=args.temperature, graph_activation=args.graph_activation,
                              device=device)
        else:
            refiner = build_scgr_refiner(num_nodes, None, tuple(args.embeddings_layers), args.latent_dim,
                                         args.embeddings_dropout_rate, args.projection_dim,
                                         args.graph_activation).to(device)
        state = copy.deepcopy(refiner.state_dict())
        T.set_seed(args.seed + fold + 1000)
        params = get_model_params("GCN")
        model = T.build_gnn("GCN", params, args, num_nodes, num_features, 2, refiner).to(device)
        model.graph_embedding.load_state_dict(state)
        gp, op = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (gp if name.startswith("graph_embedding.") else op).append(p)
        groups = [{"params": op, "lr": params["learning_rate"]}]
        if gp:
            groups.append({"params": gp, "lr": params["finetune_lr"]})
        optimizer = optim.Adam(groups, weight_decay=params["weight_decay"])
        for _ in range(args.finetune_epochs or params["epochs"]):
            T.train_epoch(model, train_loader, optimizer, device, params, args)
        m = T.evaluate(model, test_loader, device, params["smoothing_rate"], 2)
        results.append(m)
        log(f"    seed {seed} fold {fold + 1}: AUC {m['auc']:.4f}")
        if dump_edges is not None and fold == 0:
            model.eval()
            iu = np.triu_indices(num_nodes, 1)
            ref, lab = [], []
            with torch.no_grad():
                for x, y, adj in test_loader:
                    _, r, _ = model(x, adj, return_aux=True)
                    ref.append(r.numpy()[:, iu[0], iu[1]]); lab.append(y.numpy())
            np.savez_compressed(dump_edges, refined=np.concatenate(ref), y=np.concatenate(lab))
    return results


def save(path, results, arm, seed):
    path.write_text(json.dumps({"config": {"arm": arm, "seed": seed, "gnn": "GCN", "graph": "PCC",
                                           "protocol": "B"},
                                "folds": {"GCN": results}}, indent=1, default=float))


if __name__ == "__main__":
    # 1) fidelity check
    chk = OUT / "fidelity_check.json"
    if not chk.exists():
        log("[check] FULL seed 42 fold 1 with the replicated loop ...")
        auc = run_folds(42, 0.1, True, folds=[0])[0]["auc"]
        ok = abs(auc - CHECK_AUC) < 5e-4
        chk.write_text(json.dumps({"auc": auc, "expected": CHECK_AUC, "ok": ok}))
        log(f"[check] AUC {auc:.4f} vs recorded {CHECK_AUC} -> {'OK' if ok else 'FAILED'}")
    if not json.loads(chk.read_text())["ok"]:
        log("[stop] fidelity check failed: no control run, see PREREGISTRATION_B_CONTROL.md")
        sys.exit(1)

    # 2) arms
    for seed in SEEDS:
        for arm, alpha in [("control", 0.0), ("nopre_reg", 0.1)]:
            out = OUT / f"seed{seed}_GCN_PCC_{arm}.json"
            if out.exists():
                log(f"[skip] {out.name}"); continue
            t = time.time(); log(f"[run ] {out.name}")
            dump = OUT / "control_seed42_fold1_test_edges.npz" if (arm == "control" and seed == 42) else None
            save(out, run_folds(seed, alpha, False, dump_edges=dump), arm, seed)
            log(f"[done] {out.name} in {(time.time() - t) / 60:.1f} min")
        out = OUT / f"seed{seed}_GCN_PCC_pre_noreg.json"
        if out.exists():
            log(f"[skip] {out.name}"); continue
        cmd = [sys.executable, str(TRAIN), "--filepath", str(H5["B"]), "--gnn_type", "GCN",
               "--graph_type", "G_PCC", "--n_splits", "6", "--seed", str(seed), "--alpha", "0",
               "--output", str(out)]
        t = time.time(); log(f"[run ] {out.name} (original train.py --alpha 0)")
        with open(OUT / "logs" / f"{out.stem}.log", "w", encoding="utf-8") as lg:
            rc = subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT, cwd=str(HERE))
        log(f"[done] {out.name} rc={rc} in {(time.time() - t) / 60:.1f} min")
    log("[all done]")
