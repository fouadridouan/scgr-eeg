# Pre-specification — Confirmation of protocol B (article 1)

Written on 2026-12-08, AFTER the exploratory protocol-B run with seed 42 (PCC) and BEFORE any
confirmation run. Seed-42 result: SCGR > raw for GCN/GIN/GAT, 18/18 folds, p_Holm (GAT) = 0.049.

## Design (fixed in advance)
- Protocol B (StratifiedGroupKFold by seizure, 6 folds), original train.py unmodified, default
  hyper-parameters, GAT with --neighbor_rate 1.0 --gat_edge_bias.
- **Confirmation C1 (primary)**: graph PCC, seeds {42, 1, 2, 3, 4} (seed changes folds and init)
  -> 5 x 6 = 30 paired folds per GNN. Seed 42 = the exploratory run, included as pre-stated.
- **Confirmation C2 (secondary)**: graphs MSC and PLV, seed 42.
- LogReg (same features and folds as baselines_lr_knn.py) for every seed / graph.

## Tests
- C1: corrected repeated k-fold t-test (Bouckaert & Frank 2004; Nadeau & Bengio):
  t = mean(d) / sqrt((1/(k r) + n_test/n_train) var(d)), df = k r - 1, k = 6, r = 5.
  Primary metric AUC; Holm over the 3 GNNs; alpha = 0.05.
  "SCGR helps (confirmed)" iff mean dAUC > 0 for all 3 GNNs AND p_Holm < 0.05 for all 3 GNNs.
  Weaker outcome reported as such ("consistent but not significant for X").
- C2: same test with r = 1 per graph; reported descriptively + p_Holm over 3 GNNs x 2 graphs.
- Secondary: SCGR vs LogReg with the same tests.

## Commitment
All outcomes reported, favourable or not. No hyper-parameter change, no seed exclusion.
