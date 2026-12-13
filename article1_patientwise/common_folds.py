"""Folds identical to SCGR_corrige_diagnostic/utils.py::load_data, for the three protocols.

A = random window-level StratifiedKFold (original article-1 protocol, leaky)
B = StratifiedGroupKFold grouped by seizure (same patients in train and test)
C = StratifiedGroupKFold grouped by patient (leakage-free)
"""
import sys
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HERE = Path(__file__).resolve().parent
ORIG = HERE.parent / "SCGR_corrige_diagnostic"
sys.path.insert(0, str(ORIG))
from utils import convert_labels_to_int  # noqa: E402  (original code, imported read-only)

H5 = {"A": ORIG / "processed_data.h5",
      "B": HERE / "processed_data_seizure_groups.h5",
      "C": HERE / "processed_data_with_subject.h5"}
N_SPLITS, SEED = 6, 42


def load(protocol, graph_type="G_PCC", seed=SEED):
    """Return features (N, channels, feats) raw, graphs (N, c, c) cleaned as in utils.py, labels,
    patient ids, and the list of (train_idx, test_idx)."""
    with h5py.File(H5[protocol], "r") as f:
        X = np.transpose(f["node_features"][:], (0, 2, 1)).astype(np.float32)
        y = convert_labels_to_int(f["labels"][:])
        G = np.asarray(f[graph_type][:], dtype=np.float32)
        groups = np.asarray(f["subject_id"][:]) if "subject_id" in f else None
    with h5py.File(H5["C"], "r") as f:
        patient = np.asarray(f["subject_id"][:])
    G = np.nan_to_num(G, nan=0., posinf=0., neginf=0.)
    G = 0.5 * (G + np.swapaxes(G, -1, -2))
    idx = np.arange(G.shape[1])
    G[:, idx, idx] = 0.
    G = np.clip(G, -1., 1.)
    if protocol == "A":
        assert groups is None
        splits = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(X, y))
    else:
        splits = list(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
                      .split(X, y, groups))
        for tr, te in splits:
            assert not set(groups[tr]) & set(groups[te])
    return X, G, y, patient, groups, splits
