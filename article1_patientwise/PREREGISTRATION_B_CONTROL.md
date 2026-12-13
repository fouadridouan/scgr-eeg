# Pre-specification — Learnable-refiner control for SCGR in protocol B (article 1)

Written on 2026-12-11, AFTER the C1/C3 confirmation, the ablation (no single SCGR objective
necessary) and the descriptive t-SNE of fold 1 (refined graphs nearly one-dimensional), and BEFORE
any run of the arms below.

## Question
Is the gain of SCGR over the raw GNN due to the SCGR pre-training and objectives, or would any
learnable edge-refinement module of the same architecture, trained jointly with the GNN using the
classification loss only, give the same gain?

## Design: 2 x 2 factorial (pre-training x refinement regulariser during fine-tuning)
| Arm        | SCGR pre-training (30 epochs) | alpha * L_SCGR in fine-tuning | Source |
|------------|-------------------------------|-------------------------------|--------|
| FULL       | yes                           | alpha = 0.1                   | existing results_confirm_B (not re-run) |
| NOPRE_REG  | no (random init)              | alpha = 0.1                   | new |
| PRE_NOREG  | yes                           | alpha = 0                     | new |
| CONTROL    | no (random init)              | alpha = 0 (classification only)| new |
| RAW        | no refiner                    | –                             | existing results_confirm_B (floor) |

CONTROL is the parameter-matched control: identical refiner architecture
(120-512-256-128-64-128-256-512-120, tanh output), identical GNN, optimiser, learning rates
(GNN 1e-3, refiner 5e-4), 50 fine-tuning epochs, batch size and seeds; only the SCGR pre-training
and the SCGR loss are removed.

Common: protocol B (StratifiedGroupKFold by seizure, 6 folds), PCC graph, GCN backbone, seeds
{42, 1, 2, 3, 4} = 30 paired folds identical to results_confirm_B. Default hyper-parameters.

## Implementation
- PRE_NOREG: original train.py unmodified, flag `--alpha 0`.
- NOPRE_REG and CONTROL: train.py does not accept 0 pre-training epochs, so a new script
  (run_control_B.py) reproduces the fold loop of train.py by importing its functions read-only
  (set_seed, make_loader, build_gnn, train_epoch, evaluate, load_data, get_model_params) and
  replaces the call to SCGR() by an untrained refiner from pretraining.build_scgr_refiner() with
  the same architecture, created after set_seed(seed + fold) as in train.py.
- Fidelity check (pre-specified): the same script with pre-training enabled must reproduce the
  recorded FULL AUC of seed 42 fold 1 (0.9385, already reproduced exactly by tsne_protocolB.py).
  If it does not, the runs are stopped and the discrepancy is reported before any analysis.

## Hypotheses and tests
Corrected repeated k-fold t-test (Nadeau-Bengio, n = 30, n_test/n_train = 1/5, df = 29), AUC.

- H1 (primary, single test, alpha = 0.05): FULL > CONTROL.
  - If p < 0.05 and mean difference > 0: "SCGR adds value beyond a learnable refiner".
  - If the 95% CI of FULL - CONTROL lies entirely within [-0.01, +0.01] AUC: "equivalent to a
    learnable refiner trained with the classification loss only".
  - Otherwise: "inconclusive".
- H2 (secondary, Holm over 2): FULL vs NOPRE_REG (effect of pre-training) and FULL vs PRE_NOREG
  (effect of the regulariser), two-sided.
- Descriptive: each arm vs RAW (mean dAUC, folds won), factorial main effects and interaction,
  accuracy. Optional, descriptive only: first-principal-component variance of the refined test
  edges of fold 1 for CONTROL, to compare with the t-SNE of FULL.

## Consequences for the article (decided now)
- H1 supported: SCGR presented as a method whose pre-training/objectives add value; control
  reported in Results.
- Equivalence or inconclusive: the article states that the gain comes from a jointly trained
  learnable edge refiner and that the SCGR objectives give no measurable added value in this
  setting; the contribution is reframed accordingly (refiner + leakage-free evaluation), and the
  result is reported in Results and Discussion.

## Scope and commitment
GCN + PCC only. Any extension (other GNNs or graphs) will be pre-registered separately before
running. All outcomes reported; no arm, seed or hyper-parameter added or removed based on results.
Estimated cost: 3 arms x 5 seeds x ~20 min = about 5 h on CPU.
