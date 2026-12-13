#!/usr/bin/env python3
"""Recover patient / seizure identifiers for the windows of processed_data.h5 (article 1).

The H5 file has no subject field, but its windows are stored chronologically as
123 (preictal block, ictal block) pairs of equal length. The ictal block length is
(seizure duration - offset) windows. This script aligns, in order, the 123 ictal block
lengths with the 198 CHB-MIT seizure durations (chbXX-summary.txt), allowing seizures
to be skipped (excluded during the original preprocessing), and writes groups.csv.

READ-ONLY on the H5. Usage:
    py -3.13 map_blocks_to_patients.py --h5 ../SCGR_corrige_diagnostic/processed_data.h5 \
        --summaries summaries --out groups.csv
"""
import argparse
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def parse_summaries(folder):
    rows = []
    for f in sorted(Path(folder).glob("chb*-summary.txt")):
        patient = f.name.split("-")[0]
        current, starts, ends = None, [], []
        for line in f.read_text(errors="replace").splitlines():
            m = re.match(r"\s*File Name:\s*(\S+)", line)
            if m:
                current = m.group(1)
                continue
            m = re.match(r"\s*Seizure\s*\d*\s*Start Time:\s*(\d+)", line)
            if m:
                starts.append((current, int(m.group(1))))
                continue
            m = re.match(r"\s*Seizure\s*\d*\s*End Time:\s*(\d+)", line)
            if m:
                ends.append(int(m.group(1)))
        assert len(starts) == len(ends), f
        for (edf, s), e in zip(starts, ends):
            rows.append(dict(patient=patient, edf=edf, start=s, end=e, duration=e - s))
    return pd.DataFrame(rows)


def read_blocks(h5path):
    with h5py.File(h5path, "r") as h5:
        y = np.array([v.decode() if isinstance(v, bytes) else str(v) for v in h5["labels"][:]])
    b = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
    blocks = [(int(b[i]), int(b[i + 1]), y[b[i]]) for i in range(len(b) - 1)]
    return y, blocks


def align(block_len, durations, offset):
    """Monotone alignment of every block to a distinct seizure (skips allowed in seizures).
    cost = |block - (duration - offset)|. Returns total cost and matched seizure indices."""
    n, m = len(block_len), len(durations)
    INF = 1e18
    D = np.full((n + 1, m + 1), INF)
    D[0, :] = 0
    for i in range(1, n + 1):
        for j in range(i, m + 1):
            match = D[i - 1, j - 1] + abs(block_len[i - 1] - (durations[j - 1] - offset))
            skip = D[i, j - 1]
            D[i, j] = min(match, skip)
    # backtrack
    i, j, idx = n, m, []
    while i > 0:
        if D[i, j] == D[i, j - 1] and j > i:
            j -= 1
        else:
            idx.append(j - 1)
            i, j = i - 1, j - 1
    return D[n, m], idx[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--summaries", default="summaries")
    ap.add_argument("--out", default="groups.csv")
    args = ap.parse_args()

    sz = parse_summaries(args.summaries)
    y, blocks = read_blocks(args.h5)
    pairs = [(blocks[k], blocks[k + 1]) for k in range(0, len(blocks), 2)]
    assert all(p[0][2] != p[1][2] and (p[0][1] - p[0][0]) == (p[1][1] - p[1][0]) for p in pairs)
    ict_len = np.array([p[1][1] - p[1][0] for p in pairs])
    print(f"{len(sz)} seizures in summaries; {len(pairs)} (preictal, ictal) block pairs in H5")

    best = None
    for off in range(0, 6):
        cost, idx = align(ict_len, sz["duration"].to_numpy(), off)
        print(f"offset {off}: total |error| = {cost:.0f}")
        if best is None or cost < best[0]:
            best = (cost, idx, off)
    cost, idx, off = best
    matched = sz.iloc[idx].reset_index(drop=True)
    err = ict_len - (matched["duration"].to_numpy() - off)
    print(f"\nBest offset = {off}; exact matches {np.sum(err == 0)}/{len(err)}; "
          f"max |error| = {np.abs(err).max()}")

    rows = []
    for k, ((ps, pe, _), (is_, ie, _)) in enumerate(pairs):
        info = matched.iloc[k]
        sid = f"{info.patient}_{info.edf}_{info.start}"
        for s in range(ps, ie):
            rows.append(dict(index=s, label=y[s], patient=info.patient, seizure_id=sid,
                             edf=info.edf, pair=k))
    groups = pd.DataFrame(rows)
    assert len(groups) == len(y) and (groups["index"].to_numpy() == np.arange(len(y))).all()
    groups.to_csv(args.out, index=False)

    rep = matched.assign(ictal_windows=ict_len, error=err)
    rep.to_csv(Path(args.out).with_name("alignment_report.csv"), index=False)
    print("\nPer patient (matched / available seizures, windows):")
    avail = sz.groupby("patient").size()
    for p, g in groups.groupby("patient"):
        print(f"  {p}: {g.seizure_id.nunique():3d}/{avail[p]:3d} seizures, {len(g):5d} windows")
    nz = rep[rep.error != 0]
    if len(nz):
        print("\nNon-exact matches:\n", nz.to_string())
    print(f"\nSaved {args.out} and alignment_report.csv")


if __name__ == "__main__":
    main()
