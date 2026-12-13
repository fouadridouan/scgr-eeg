#!/usr/bin/env python3
"""t-SNE of original vs SCGR-refined edges on the HELD-OUT windows of protocol B, fold 1.

Reproduces fold 1 of SCGR_corrige_diagnostic/train.py for GCN (same seeds, same pre-training and
joint fine-tuning), importing the original functions read-only. The refined graph is the one
produced by the jointly fine-tuned refinement module (model.graph_embedding) on the test windows,
i.e. seizures never seen in pre-training or fine-tuning.

Usage (from article1_patientwise/, with the project venv):
    python tsne_protocolB.py            # train fold 1 for PCC, MSC, PLV, dump, then plot
    python tsne_protocolB.py --plot     # plot only, from the saved dumps
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIG = HERE.parent / "SCGR_corrige_diagnostic"
OUT = HERE / "results_tsne_B"
FIG = HERE / "paper" / "figures" / "fig_tsne_B.pdf"
GRAPHS = ["G_PCC", "G_MSC", "G_PLV"]
SEED, FOLD, GNN = 42, 0, "GCN"


def dump(graph):
    import torch
    from torch import optim
    sys.path.insert(0, str(ORIG))
    sys.argv = [sys.argv[0], "--filepath", str(HERE / "processed_data_seizure_groups.h5"),
                "--gnn_type", GNN, "--graph_type", graph, "--n_splits", "6", "--seed", str(SEED)]
    from hyperparameters import get_model_params, parse_args_SCGR
    from pretraining import SCGR
    from utils import load_data
    import train as T

    args = parse_args_SCGR()
    T.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = load_data(filepath=args.filepath, graph_type=args.graph_type,
                         n_splits=args.n_splits, seed=args.seed)
    data = datasets[FOLD]
    num_nodes = data["train"]["graphs"].shape[-1]
    num_features = data["train"]["features"].shape[-1]
    T.set_seed(args.seed + FOLD)
    train_loader = T.make_loader(data["train"], args.batch_size, True)
    test_loader = T.make_loader(data["test"], args.batch_size, False)
    refiner, _ = SCGR(train_loader, num_nodes=num_nodes, epochs=args.pretraining_epochs,
                      hidden_layers=tuple(args.embeddings_layers), latent_dim=args.latent_dim,
                      projection_dim=args.projection_dim, dropout_rate=args.embeddings_dropout_rate,
                      pretraining_lr=args.pretraining_lr,
                      pretraining_weight_decay=args.pretraining_weight_decay,
                      lambda_con=args.lambda_con, lambda_rec=args.lambda_rec,
                      lambda_spec=args.lambda_spec, spectral_k=args.spectral_k,
                      temperature=args.temperature, graph_activation=args.graph_activation,
                      device=device)
    state = {k: v.clone() for k, v in refiner.state_dict().items()}
    T.set_seed(args.seed + FOLD + 1000)
    params = get_model_params(GNN)
    model = T.build_gnn(GNN, params, args, num_nodes, num_features, 2, refiner).to(device)
    model.graph_embedding.load_state_dict(state)
    gp = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("graph_embedding.")]
    op = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("graph_embedding.")]
    optimizer = optim.Adam([{"params": op, "lr": params["learning_rate"]},
                            {"params": gp, "lr": params["finetune_lr"]}],
                           weight_decay=params["weight_decay"])
    for _ in range(args.finetune_epochs or params["epochs"]):
        T.train_epoch(model, train_loader, optimizer, device, params, args)
    metrics = T.evaluate(model, test_loader, device, params["smoothing_rate"], 2)

    model.eval()
    iu = np.triu_indices(num_nodes, 1)
    raw, ref, lab = [], [], []
    with torch.no_grad():
        for x, y, adj in test_loader:
            _, refined, _ = model(x.to(device), adj.to(device), return_aux=True)
            raw.append(adj.numpy()[:, iu[0], iu[1]])
            ref.append(refined.cpu().numpy()[:, iu[0], iu[1]])
            lab.append(y.numpy())
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"{graph[2:]}_fold1_test.npz", raw=np.concatenate(raw),
                        refined=np.concatenate(ref), y=np.concatenate(lab))
    ref_auc = json.load(open(HERE / "results_confirm_B" / f"seed42_{GNN}_{graph[2:]}_scgr.json"))["folds"][GNN][FOLD]["auc"]
    print(f"{graph}: fold-1 test AUC here {metrics['auc']:.4f} | in results_confirm_B {ref_auc:.4f} | "
          f"n_test={len(np.concatenate(lab))}", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score

    COL = {1: "#356C93", 0: "#D49A3A"}           # ictal blue, preictal orange (validated palette)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300})
    fig, axes = plt.subplots(3, 2, figsize=(3.45, 5.0))
    for r, graph in enumerate(GRAPHS):
        d = np.load(OUT / f"{graph[2:]}_fold1_test.npz")
        for c, key in enumerate(["raw", "refined"]):
            F, y = d[key].astype(np.float64), d["y"]
            sil = silhouette_score(F, y)
            Z = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(F)
            ax = axes[r, c]
            for k in (0, 1):
                ax.scatter(Z[y == k, 0], Z[y == k, 1], s=2, color=COL[k], alpha=0.6, linewidths=0,
                           rasterized=True)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#999999"); s.set_linewidth(0.6)
            ax.text(0.02, 0.02, f"silhouette {sil:.2f}", transform=ax.transAxes, fontsize=6.5,
                    color="#222222")
            if r == 0:
                ax.set_title("Original $A$" if c == 0 else "SCGR-refined $\\hat{A}$")
            if c == 0:
                ax.set_ylabel(graph[2:], fontweight="bold")
            print(f"{graph} {key}: silhouette {sil:.3f}")
    h = [plt.Line2D([], [], marker="o", ls="", color=COL[k], ms=4) for k in (1, 0)]
    fig.legend(h, ["ictal", "preictal"], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(hspace=0.08, wspace=0.05, bottom=0.05)
    fig.savefig(FIG)
    print("wrote", FIG)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        for g in GRAPHS:
            dump(g)
    plot()
