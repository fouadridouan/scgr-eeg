# Pre-specification — Ablation of SCGR and GCD comparison in protocol B (article 1)

Written on 2026-12-09, AFTER the C1 confirmation (SCGR > raw, 90/90 folds) and BEFORE any
ablation or GCD protocol-B run.

## Common design
Protocol B (StratifiedGroupKFold by seizure, 6 folds), graph PCC, seeds {42, 1, 2, 3, 4}
(30 paired folds; identical folds to results_confirm_B). Original train.py unmodified, default
hyper-parameters (lambda_con = 1, lambda_rec = 1, lambda_spec = 0.1, alpha = 0.1).

## Ablation (backbone GCN)
Variants: full SCGR (results_confirm_B), no_con (lambda_con = 0), no_rec (lambda_rec = 0),
no_spec (lambda_spec = 0), con_only (lambda_rec = 0, lambda_spec = 0); raw GNN as floor.
Test: corrected repeated k-fold t-test (df = 29), AUC, each variant vs full SCGR, Holm over the
4 variants. A component is called "necessary" if removing it lowers AUC with p_Holm < 0.05;
otherwise "no measurable contribution". All variants are reported.

## GCD comparison
GCD = article-2 re-implementation (scgr_eeg/gcd.py, unmodified), backbone 'gcn' of the article-2
framework, with its own raw-graph GNN of the same framework as reference.
Reported: (i) GCD - its raw GNN (gain of GCD), (ii) SCGR(GCN) - its raw GCN (gain of SCGR),
(iii) absolute AUC SCGR(GCN) vs GCD. Primary GCD test: (ii) - (i), i.e. difference of paired gains
per fold (backbone-matched comparison), corrected repeated t-test, alpha = 0.05.
Secondary: absolute AUC SCGR - GCD (different GNN implementations, interpreted with caution).

## Commitment
All outcomes reported; no variant, seed or hyper-parameter added or removed based on results.
