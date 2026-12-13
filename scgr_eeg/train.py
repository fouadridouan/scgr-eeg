"""Training of one outer fold: SCGR pre-training (train subjects only) + joint fine-tuning.

Leakage safeguards (asserted at run time):
  * outer test subjects never appear in pre-training, fine-tuning, early stopping or scaling;
  * the inner validation set (early stopping) is made of whole held-out TRAINING subjects;
  * node-feature standardisation uses training-window statistics only.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

from .models import SCGR, GNNClassifier


@dataclass
class TrainConfig:
    # SCGR
    use_scgr: bool = True
    latent: int = 32
    hidden_scgr: int = 256
    lam_con: float = 1.0
    lam_rec: float = 1.0
    lam_spec: float = 1.0
    temperature: float = 0.1
    K: int = 10
    subject_aware: bool = True
    pretrain_epochs: int = 60
    joint: bool = True          # update SCGR (theta, phi) during fine-tuning
    alpha: float = 0.1          # L_total = L_cls + alpha * L_SCGR
    # GNN
    arch: str = "gcn"
    hidden_gnn: int = 64
    layers: int = 2
    topk: int = 8
    dropout: float = 0.3
    jk: bool = False            # jumping-knowledge readout (keeps node-feature information)
    fuse_z: bool = False        # concatenate SCGR embedding z to the GNN readout
    # optimisation
    lr: float = 1e-3
    lr_scgr_ft: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 100
    patience: int = 15
    val_frac_splits: int = 6    # inner validation = 1/6 of training subjects
    device: str = "cpu"


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batches(n, bs, rng, shuffle=True):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for s in range(0, n, bs):
        yield idx[s:s + bs]


def inner_split(y, groups, n_splits, seed):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(np.zeros(len(y)), y, groups))
    return tr, va


def run_fold(A, X, y, subj, train_idx, test_idx, cfg: TrainConfig, seed: int, signed: bool):
    """Returns test-window probabilities of class 1 (MDD) and a small training log."""
    assert not set(subj[train_idx]) & set(subj[test_idx]), "subject leakage between train and test"
    set_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(cfg.device)

    _, subj_codes = np.unique(subj, return_inverse=True)
    tr_rel, va_rel = inner_split(y[train_idx], subj[train_idx], cfg.val_frac_splits, seed)
    tr, va = train_idx[tr_rel], train_idx[va_rel]
    assert not set(subj[tr]) & set(subj[va])

    mu = X[tr].mean(0, keepdims=True)
    sd = X[tr].std(0, keepdims=True) + 1e-6
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    At, Xt = T(A), T((X - mu) / sd)
    yt = torch.as_tensor(y, device=dev)
    st = torch.as_tensor(subj_codes, device=dev)

    n_classes = int(y.max()) + 1
    counts = np.bincount(y[tr], minlength=n_classes)
    cls_w = T(len(tr) / (n_classes * np.maximum(counts, 1)))

    n_bands = A.shape[1] if A.ndim == 4 else 1
    scgr = None
    if cfg.use_scgr:
        scgr = SCGR(A.shape[-1], cfg.latent, cfg.hidden_scgr, 0.2, signed, cfg.lam_con,
                    cfg.lam_rec, cfg.lam_spec, cfg.temperature, cfg.K, cfg.subject_aware,
                    n_bands).to(dev)
    use_z = scgr is not None and cfg.fuse_z
    gnn = GNNClassifier(X.shape[-1], n_classes, cfg.hidden_gnn, cfg.layers, cfg.arch,
                        cfg.dropout, cfg.topk, n_bands, cfg.jk,
                        cfg.latent if use_z else 0).to(dev)
    log = {}

    # ---------------------------------------------------------------- stage A: SCGR pre-training
    if scgr is not None and cfg.pretrain_epochs > 0:
        opt = torch.optim.AdamW(scgr.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        best, best_state, wait = np.inf, None, 0
        for ep in range(cfg.pretrain_epochs):
            scgr.train()
            for b in _batches(len(tr), cfg.batch_size, rng):
                i = tr[b]
                loss = scgr.loss(At[i], yt[i], st[i])[0]
                opt.zero_grad(); loss.backward(); opt.step()
            scgr.eval()
            with torch.no_grad():
                vl = np.mean([scgr.loss(At[va[b]], yt[va[b]], st[va[b]])[0].item()
                              for b in _batches(len(va), 1024, rng, False)])
            if vl < best - 1e-5:
                best, best_state, wait = vl, copy.deepcopy(scgr.state_dict()), 0
            else:
                wait += 1
                if wait >= cfg.patience:
                    break
        scgr.load_state_dict(best_state)
        log["pretrain_val_loss"] = best

    # ---------------------------------------------------------------- stage B: (joint) fine-tuning
    groups = [{"params": gnn.parameters(), "lr": cfg.lr}]
    if scgr is not None and cfg.joint:
        groups.append({"params": scgr.parameters(), "lr": cfg.lr_scgr_ft})
    elif scgr is not None:
        for p in scgr.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)

    def forward(i, train):
        if scgr is not None:
            scgr.train(train and cfg.joint)
            if cfg.joint and cfg.alpha > 0 and train:
                l_scgr, _, A_hat, z = scgr.loss(At[i], yt[i], st[i])
            else:
                z, _, A_hat = scgr(At[i]); l_scgr = At.new_zeros(())
        else:
            A_hat, l_scgr, z = At[i], At.new_zeros(()), None
        gnn.train(train)
        return gnn(Xt[i], A_hat, z if use_z else None), l_scgr

    best, best_states, wait = np.inf, None, 0
    for ep in range(cfg.max_epochs):
        for b in _batches(len(tr), cfg.batch_size, rng):
            i = tr[b]
            logits, l_scgr = forward(i, True)
            loss = F.cross_entropy(logits, yt[i], weight=cls_w) + cfg.alpha * l_scgr
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            vl = []
            for b in _batches(len(va), 1024, rng, False):
                logits, _ = forward(va[b], False)
                vl.append(F.cross_entropy(logits, yt[va[b]], weight=cls_w, reduction="sum").item())
            vl = sum(vl) / len(va)
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_states = (copy.deepcopy(gnn.state_dict()),
                           copy.deepcopy(scgr.state_dict()) if scgr is not None else None)
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    gnn.load_state_dict(best_states[0])
    if scgr is not None:
        scgr.load_state_dict(best_states[1])
    log.update(finetune_val_loss=best, epochs=ep + 1)

    with torch.no_grad():
        probs = []
        for b in _batches(len(test_idx), 1024, rng, False):
            logits, _ = forward(test_idx[b], False)
            probs.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(probs), log
