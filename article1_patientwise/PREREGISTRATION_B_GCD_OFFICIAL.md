# Pre-specification — Official GCD code under protocol B (article 1)

Written on 2026-12-12, BEFORE any run of the official GCD code. All earlier results (SCGR, raw GNNs,
GCD re-implementation, ablation, control) are already known; this file fixes how the official code
is run and judged, and what changes in the article for each outcome.

## Code
Official GCD code released with Liu et al. (ESWA 265 (2025) 126013):
https://github.com/Quentin2022/Graph-Contrastive-Denoising-Module, branch `main`, downloaded as a
ZIP on 2026-12-12 (SHA-256 677E14F0515CE82F302AAE4ACE5D83FCF2D0BF3FF3CA8BD3B1EC252538C9E1A9),
stored unmodified in `../../external/GCD-official/`.

The runner `run_gcd_official_B.py` executes the official `train.py` with ONLY these changes,
applied in memory (no official file is edited):
1. Data split: `utils.ten_fold_split` (KFold, 10 folds, random windows) is replaced by the
   protocol-B folds: StratifiedGroupKFold(6, shuffle=True, random_state=seed) grouped by seizure,
   i.e. the same test indices as `results_confirm_B` (checked before the runs).
2. Seed: the initial `set_seed()` (42) becomes `set_seed(seed)`; identical for seed 42.
3. Arm: `if_pretrain = True` (GCD) or `False` (official raw GNN).
4. Data path: `SCGR_corrige_diagnostic/processed_data.h5` (the authors' processed file).
5. Plots disabled (`plt.show` is a no-op); metrics collected from the script's own lists.
Everything else is the released code: global feature standardisation, raw graphs with zero
diagonal, GCN [10, 16, 4] with fc read-out, GCD MLP [240, 240] with sigmoid, InfoNCE (tau 0.1,
gamma 0.001), 30 pre-training epochs, 50 fine-tuning epochs, batch 256, Adam, final-epoch
evaluation, CPU.

## Design
Backbone GCN, graph PCC, protocol B, seeds {42, 1, 2, 3, 4} -> 30 paired folds.
Arms: GCD_OFF (if_pretrain = True), RAW_OFF (if_pretrain = False).
Fidelity check (descriptive, not gating): the unmodified official split (KFold 10, seed 42),
GCD_OFF and RAW_OFF, to compare with the published 81.9% -> 95.5% accuracy (GCN, PCC).

## Hypotheses and tests (corrected resampled t-test, n = 30, df = 29, ratio 1/5)
H1 (primary): gain of official GCD = AUC(GCD_OFF) - AUC(RAW_OFF) per fold; two-sided,
    alpha = 0.05. Reported: mean, 95% CI, folds with positive gain, p.
H2 (secondary): difference of paired gains, gain(SCGR) - gain(GCD_OFF), where gain(SCGR) =
    SCGR(GCN) - raw GCN from results_confirm_B; two-sided, alpha = 0.05.
H3 (descriptive): absolute AUC of GCD_OFF vs SCGR(GCN), and gain of GCD_OFF vs gain of the
    re-implementation (results_gcd). The official raw GCN propagates with the unnormalised
    adjacency, unlike the raw GCN of the SCGR code, so absolute AUCs are compared with caution.

## Decision rules for the article
- H1 not significant or mean gain <= 0: the official code confirms the re-implementation; the
  article states that GCD loses its gain under protocol B with both the official code and the
  re-implementation.
- H1 significant with mean gain > 0: reported as such; every statement that GCD loses its gain
  is revised to the official result, the highlight is changed, and the GCD comparison relies on
  H2.
- H2 is reported whatever its outcome; the article claims that SCGR's gain exceeds GCD's only if
  H2 is significant in favour of SCGR.

## Commitment
All outcomes are reported; no seed, fold, arm or hyper-parameter is added or removed based on
results.
