# Pre-registration — Extension C3 of protocol B (MSC and PLV, 5 seeds)

**Written:** 2026-12-09, BEFORE any run with seeds 1–4 on MSC or PLV.
**Context already known when writing:** C1 (PCC, 5 seeds) confirmed; C2 (MSC, PLV, seed 42 only):
SCGR − raw dAUC positive in 6/6 configurations, none significant (6 folds); SCGR − LogReg ≈ 0.

## Design (identical to C1)
- Protocol B (StratifiedGroupKFold by seizure, 6 folds), original `train.py` unmodified,
  default hyperparameters, same command lines as C1.
- Graphs: G_MSC, G_PLV. Seeds 42 (already run), 1, 2, 3, 4 → 30 paired folds per (graph, GNN).
- GNNs: GCN, GIN, GAT; modes raw / scgr. LogReg on the same folds per (graph, seed).

## Hypothesis and decision rule
- **H (primary):** SCGR > raw GNN in AUC.
- Test: repeated corrected resampled t-test (factor 1/30 + 1/5, df = 29), Holm over the
  **6** comparisons (3 GNNs × 2 graphs).
- **Confirmed for a graph** iff dAUC > 0 and p_Holm < 0.05 for all 3 GNNs on that graph.
- Secondary (descriptive, same test, separate Holm family of 6): SCGR vs LogReg.

## Commitment
All results are reported, whatever the outcome; seed 42 results are included as they are.
