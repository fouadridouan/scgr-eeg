"""Re-implementation of GCD (Graph Contrastive Denoising; Liu et al., Expert Systems with
Applications 265 (2025) 126013) as a baseline, inside our leakage-free protocol.

Faithful to the paper:
  * f: MLP R^d -> R^d on the flattened upper triangle, sigmoid output (Eq. 12-14);
  * global features u = eigenvalues 2..n of the normalised Laplacian of the refined graph (Eq. 16-17);
  * similarity sim(A_i, A_j) = cos(E_i, E_j) + gamma/(n-1) * K(u_i, u_j), with the Gaussian-kernel
    K = sum_k sqrt(pi) sigma_k exp(-(u_i,k - u_j,k)^2 / (4 sigma_k^2)), sigma_k = batch SD (Eq. 18-20);
  * SUPERVISED InfoNCE: positives = other samples of the same class (Eq. 21);
  * pre-training (lr 1e-3, at most 30 epochs, gamma = 0.01), then fine-tuning of GCD + GNN with the
    classification loss only (Eq. 22).
Choices the paper leaves open (stated in the article): temperature tau = 0.1 (as SCGR); MLP hidden
width 256; multi-band input handled by concatenating the bands in E and in u; early stopping on an
inner subject-wise validation set; the downstream GNN is the same as for every other model.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import normalized_laplacian_eigs
from .models import GNNClassifier, unvec_u, vec_u
from .train import TrainConfig, _batches, inner_split, set_seed


class GCD(nn.Module):
    def __init__(self, n_nodes=19, n_bands=1, hidden=256, dropout=0.2):
        super().__init__()
        self.n, self.n_bands = n_nodes, n_bands
        d = n_bands * n_nodes * (n_nodes - 1) // 2
        self.f = nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(),
                               nn.Dropout(dropout), nn.Linear(hidden, d))

    def forward(self, A):
        e = vec_u(A)                                             # (B, [nb,] m)
        e_t = torch.sigmoid(self.f(e.flatten(1))).view_as(e)     # refined edges in (0, 1)
        A_t = unvec_u(e_t, self.n, diag=0.0)                     # no self-loops (paper)
        return e_t.flatten(1), A_t

    def global_features(self, A_t):
        lam = normalized_laplacian_eigs(A_t)[..., 1:]            # (B, [nb,] n-1)
        return lam.flatten(1)


def gcd_similarity(E, U, gamma=0.01, n_nodes=19):
    """Pairwise sim(A_i, A_j) of Eq. (20), (B, B)."""
    En = F.normalize(E, dim=1)
    cos = En @ En.T
    sigma = U.std(0, unbiased=False).detach().clamp_min(1e-6)    # (D,)
    diff2 = (U[:, None, :] - U[None, :, :]) ** 2
    K = (math.sqrt(math.pi) * sigma * torch.exp(-diff2 / (4 * sigma ** 2))).sum(-1)
    return cos + gamma / (n_nodes - 1) * K


def gcd_infonce(sim, y, temperature=0.1):
    """Supervised InfoNCE (Eq. 21): positives = other samples of the same class."""
    n = sim.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=sim.device)
    logits = (sim / temperature).masked_fill(eye, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    n_pos = pos.sum(1)
    has = n_pos > 0
    if not has.any():
        return sim.sum() * 0.0
    return -(log_prob.masked_fill(~pos, 0.0).sum(1)[has] / n_pos[has]).mean()


@dataclass
class GCDConfig(TrainConfig):
    jk: bool = True                 # same downstream GNN as the other models
    fuse_z: bool = False            # GCD has no latent code
    pretrain_epochs: int = 30       # paper: at most 30 iterations
    gcd_gamma: float = 0.01
    gcd_temperature: float = 0.1


def run_fold_gcd(A, X, y, subj, train_idx, test_idx, cfg: GCDConfig, seed: int, signed: bool,
                 target_idx=None):
    """Same contract as scgr_eeg.train.run_fold (target_idx is ignored: GCD is source-only)."""
    assert not set(subj[train_idx]) & set(subj[test_idx]), "subject leakage between train and test"
    set_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(cfg.device)

    tr_rel, va_rel = inner_split(y[train_idx], subj[train_idx], cfg.val_frac_splits, seed)
    tr, va = train_idx[tr_rel], train_idx[va_rel]
    assert not set(subj[tr]) & set(subj[va])

    mu = X[tr].mean(0, keepdims=True)
    sd = X[tr].std(0, keepdims=True) + 1e-6
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    At, Xt = T(A), T((X - mu) / sd)
    y_lab = {int(i): int(y[i]) for i in np.concatenate([tr, va])}
    Y = lambda i: torch.as_tensor([y_lab[int(k)] for k in i], device=dev)  # noqa: E731

    n_classes = int(y[train_idx].max()) + 1
    counts = np.bincount(y[tr], minlength=n_classes)
    cls_w = T(len(tr) / (n_classes * np.maximum(counts, 1)))

    n_bands = A.shape[1] if A.ndim == 4 else 1
    gcd = GCD(A.shape[-1], n_bands, cfg.hidden_scgr).to(dev)
    gnn = GNNClassifier(X.shape[-1], n_classes, cfg.hidden_gnn, cfg.layers, cfg.arch, cfg.dropout,
                        cfg.topk, n_bands, cfg.jk, 0).to(dev)
    log = {}

    def pre_loss(i):
        E, A_t = gcd(At[i])
        sim = gcd_similarity(E, gcd.global_features(A_t), cfg.gcd_gamma, A.shape[-1])
        return gcd_infonce(sim, Y(i), cfg.gcd_temperature)

    # ---------------------------------------------------------------- stage A: supervised contrastive pre-training
    if cfg.pretrain_epochs > 0:
        opt = torch.optim.AdamW(gcd.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        best, best_state, wait = np.inf, copy.deepcopy(gcd.state_dict()), 0
        for ep in range(cfg.pretrain_epochs):
            gcd.train()
            for b in _batches(len(tr), cfg.batch_size, rng):
                loss = pre_loss(tr[b])
                opt.zero_grad(); loss.backward(); opt.step()
            gcd.eval()
            with torch.no_grad():
                vl = float(np.mean([pre_loss(va[b]).item()
                                    for b in _batches(len(va), 1024, rng, False)]))
            if vl < best - 1e-5:
                best, best_state, wait = vl, copy.deepcopy(gcd.state_dict()), 0
            else:
                wait += 1
                if wait >= cfg.patience:
                    break
        gcd.load_state_dict(best_state)
        log["pretrain_val_loss"] = best

    # ---------------------------------------------------------------- stage B: fine-tuning (L_cls only)
    groups = [{"params": gnn.parameters(), "lr": cfg.lr},
              {"params": gcd.parameters(), "lr": cfg.lr_scgr_ft}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)

    def forward(i, train):
        gcd.train(train); gnn.train(train)
        _, A_t = gcd(At[i])
        n = A.shape[-1]
        return gnn(Xt[i], A_t + torch.eye(n, device=dev))       # Eq. (22): GCD(A) + I

    best, best_states, wait = np.inf, None, 0
    for ep in range(cfg.max_epochs):
        for b in _batches(len(tr), cfg.batch_size, rng):
            i = tr[b]
            loss = F.cross_entropy(forward(i, True), Y(i), weight=cls_w)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            vl = sum(F.cross_entropy(forward(va[b], False), Y(va[b]), weight=cls_w,
                                     reduction="sum").item()
                     for b in _batches(len(va), 1024, rng, False)) / len(va)
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_states = (copy.deepcopy(gnn.state_dict()), copy.deepcopy(gcd.state_dict()))
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    gnn.load_state_dict(best_states[0]); gcd.load_state_dict(best_states[1])
    log.update(finetune_val_loss=best, epochs=ep + 1)

    with torch.no_grad():
        probs = [torch.softmax(forward(test_idx[b], False), -1)[:, 1].cpu().numpy()
                 for b in _batches(len(test_idx), 1024, rng, False)]
    return np.concatenate(probs), log
