#!/usr/bin/env python3
"""Build the two grouped HDF5 files used by protocols B and C from processed_data.h5 and groups.csv.

  processed_data_seizure_groups.h5  (protocol B): subject_id = seizure index (0..122), patient_id = 1..24
  processed_data_with_subject.h5    (protocol C): subject_id = patient number (1..24), seizure_id = 0..122

All other datasets are copied unchanged. The seizure index is pandas.factorize(groups.seizure_id)
(order of first appearance), which is the encoding used for every result in the article; since
StratifiedGroupKFold(shuffle=True) depends on the group values, another encoding gives other folds.

Usage:
    python build_grouped_h5.py --h5 ../SCGR_corrige_diagnostic/processed_data.h5 --groups groups.csv
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def build(src, out, extra):
    with h5py.File(src, "r") as fi, h5py.File(out, "w") as fo:
        for k in fi.keys():
            fi.copy(k, fo)
        for k, v in extra.items():
            fo.create_dataset(k, data=np.asarray(v, dtype=np.int64))
    print("written", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default="../SCGR_corrige_diagnostic/processed_data.h5")
    ap.add_argument("--groups", default="groups.csv")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    g = pd.read_csv(a.groups)
    with h5py.File(a.h5, "r") as f:
        n = f["labels"].shape[0]
    if len(g) != n:
        raise ValueError(f"groups.csv has {len(g)} rows, {a.h5} has {n} windows")
    seizure = pd.factorize(g["seizure_id"])[0]
    patient = g["patient"].str[3:].astype(int).to_numpy()   # chb01 -> 1
    out = Path(a.outdir)
    build(a.h5, out / "processed_data_seizure_groups.h5", {"subject_id": seizure, "patient_id": patient})
    build(a.h5, out / "processed_data_with_subject.h5", {"subject_id": patient, "seizure_id": seizure})
    print(f"{len(np.unique(seizure))} seizures, {len(np.unique(patient))} patients, {n} windows")


if __name__ == "__main__":
    main()
