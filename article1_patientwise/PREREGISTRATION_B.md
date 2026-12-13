# Pre-specification — Article 1, patient-specific setting (protocol B)

Written on 2026-12-08, BEFORE any protocol-B GNN/SCGR result was computed.
(Protocol-B LogReg / 1-NN baselines were already known: LogReg PCC acc 87.0 %, AUC 0.939.)

## Setting
- Data: processed_data.h5 (CHB-MIT, 24 patients, 123 seizures, preictal vs ictal windows of 3 s, step 1 s).
- Protocol B: StratifiedGroupKFold, 6 folds, seed 42, groups = seizures (a seizure's preictal and
  ictal windows are never split between train and test; the same patients appear in train and test).
  Interpretation: patient-specific seizure detection (unseen seizures of known patients).
- Models: original train.py, unmodified; GCN, GIN, GAT (--neighbor_rate 1.0 --gat_edge_bias);
  raw graph (--no_pretrain) vs SCGR (default hyper-parameters, not tuned). Graph: PCC.

## Primary hypothesis
SCGR improves the raw-graph GNN in protocol B.

- Primary metric: AUC (secondary: accuracy).
- Test: corrected resampled t-test (Nadeau & Bengio) on the 6 paired folds, per GNN;
  Holm correction over the 3 GNNs; alpha = 0.05.
- Conclusion rule: "SCGR helps" only if the mean paired difference is positive for all three GNNs
  AND significant after Holm for at least one; otherwise reported as no reliable improvement.
- Secondary: SCGR vs logistic regression on the same folds (same test).

## Reporting commitment
All results of protocols A, B and C (including unfavourable ones) will be reported.
No additional dataset, protocol or hyper-parameter will be selected based on these results;
any later analysis will be labelled exploratory.
