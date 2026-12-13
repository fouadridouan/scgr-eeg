# SCGR: Spectral–Contrastive Graph Refinement for EEG seizure detection

Code, pre-registration files and per-fold results for the article

> F. Ridouane, H. Belmajdoub, K. Minaoui. *Spectral–Contrastive Graph Refinement for EEG seizure
> detection under leakage-free, pre-registered validation.* Submitted to Biomedical Signal Processing
> and Control.

Every number in the article's tables can be recomputed from the JSON files in this repository
without retraining (see [Reproduce the tables](#reproduce-the-tables)). Retraining requires the data
described in [Data](#data).

## Repository layout

| Path | Content |
|---|---|
| `SCGR_corrige_diagnostic/` | SCGR refiner (`pretraining.py`), GCN / GIN / GAT backbones (`models_*.py`), training loop with per-fold pre-training and joint fine-tuning (`train.py`), data loading and folds (`utils.py`), hyperparameters (`hyperparameters.py`) |
| `scgr_eeg/` | Our earlier re-implementation of GCD (Liu et al., 2025) and the raw-graph GNN it is compared with (`gcd.py`, `models.py`, `losses.py`, `train.py`) |
| `article1_patientwise/` | Experiment launchers, pre-registered analyses, pre-registration files and results |
| `article1_patientwise/PREREGISTRATION_*.md` | Hypotheses, comparisons and decision rules, written before each set of runs |
| `article1_patientwise/results*/` | Per-fold metrics (JSON) of every run reported in the article |
| `article1_patientwise/paper/` | Scripts that generate the tables and figures of the article from the JSON files; TikZ source of the framework figure (`paper/figures/`) |

The authors' GCD code is **not** included; `run_gcd_official_B.py` runs it from a separate,
unmodified download (see [Comparison with GCD](#comparison-with-gcd)).

## Validation protocols

All protocols use 6 folds; seeds 42, 1, 2, 3, 4. Folds are identical for all models of a given
protocol and seed.

| Protocol | Split | Data file | Results |
|---|---|---|---|
| A | random windows (`StratifiedKFold`) | `processed_data.h5` | `results_protocol_A/` |
| B | seizure-grouped (`StratifiedGroupKFold`, group = seizure) | `processed_data_seizure_groups.h5` | `results_protocol_B/`, `results_confirm_B/`, `results_ablation_B/`, `results_control_B/`, `results_gcd/`, `results_gcd_official/` |
| C | patient-grouped (`StratifiedGroupKFold`, group = patient) | `processed_data_with_subject.h5` | `results/` |

Non-graph baselines (logistic regression, 1-nearest-neighbour memorisation probe) on the same folds:
`results_baselines/`.

## Pre-registration

| File | Experiment | Article |
|---|---|---|
| `PREREGISTRATION_B.md` | SCGR vs raw GNN, protocol B, seed 42 | Table 1 |
| `PREREGISTRATION_B_CONFIRM.md` | Confirmation on PCC, 5 seeds (30 paired folds) | Table 2, Fig. 3 |
| `PREREGISTRATION_B_EXT.md` | Extension to MSC and PLV graphs | Table 3, Fig. 3 |
| `PREREGISTRATION_B_ABLATION_GCD.md` | Ablation of the SCGR objectives; comparison with our GCD re-implementation | Table 5; Table 4 (re-implementation column) |
| `PREREGISTRATION_B_GCD_OFFICIAL.md` | Authors' GCD code under protocol B (H1–H3, decision rules) | Table 4 |
| `PREREGISTRATION_B_CONTROL.md` | Parameter-matched learnable-refiner control | Table 6 |

## Statistical analysis

Models are compared on per-fold AUC with the corrected resampled *t*-test (Nadeau & Bengio, 2003;
Bouckaert & Frank, 2004): for *n* = *k r* paired differences *d*,
*t* = mean(*d*) / sqrt((1/*n* + *n*<sub>test</sub>/*n*<sub>train</sub>) var(*d*)), *df* = *n* − 1,
*n*<sub>test</sub>/*n*<sub>train</sub> = 1/5. Families of comparisons are adjusted with Holm's
procedure. The implementation is `ttest()` and `holm()` in `article1_patientwise/paper/make_tables.py`,
and the pre-registered analyses are:

| Script | Pre-registration | Output |
|---|---|---|
| `analyse_protocol_B.py` | `PREREGISTRATION_B.md` | printed report |
| `analyse_confirm_B.py` | `PREREGISTRATION_B_CONFIRM.md` | printed report |
| `analyse_ext_C3.py` | `PREREGISTRATION_B_EXT.md` | printed report (Holm over 6 comparisons) |
| `analyse_ablation_B.py` | `PREREGISTRATION_B_ABLATION_GCD.md` (ablation) | printed report |
| `analyse_gcd_B.py` | `PREREGISTRATION_B_ABLATION_GCD.md` (GCD re-implementation) | printed report |
| `analyse_gcd_official_B.py` | `PREREGISTRATION_B_GCD_OFFICIAL.md` | `results_gcd_official/final_gcd_official_summary.txt` |
| `analyse_control_B.py` | `PREREGISTRATION_B_CONTROL.md` | `results_control_B/final_control_summary.txt` |

## Comparison with GCD

**Authors' code (Table 4).** `article1_patientwise/run_gcd_official_B.py` runs the public GCD code
(<https://github.com/Quentin2022/Graph-Contrastive-Denoising-Module>, branch `main`; the SHA-256 of
the ZIP used is recorded in `PREREGISTRATION_B_GCD_OFFICIAL.md`) with a GCN backbone on PCC graphs.
No official file is edited: only the fold assignment (protocol B), the random seed, the data path
and the switch between refined and raw graphs are set in memory, as pre-registered; plots are
disabled. The script first runs a fidelity check on the code's own random ten-fold split (seed 42),
then 5 seeds × 6 folds × 2 arms under protocol B. The script expects the official code in
`external/GCD-official/`, in the folder that **contains** this repository:

```
<parent>/
├── scgr-eeg/                 (this repository)
└── external/GCD-official/    (unzipped official GCD code)
```

Results: fidelity check 81.8% → 95.3% accuracy (published: 81.9% → 95.5%); under protocol B, AUC
0.873 → 0.950 (gain +0.077, 30/30 folds, *p* < 0.001), equivalent to SCGR (0.948 vs 0.950,
*p* = 0.74).

**Re-implementation.** `scgr_eeg/gcd.py` is our earlier re-implementation of GCD from its
description (γ = 0.01, one refiner shared by all layers, early stopping on an inner validation split
grouped like the outer protocol). `article1_patientwise/gcd_protocols.py` runs it and the raw GNN of
the same implementation. Under protocol B it brought no gain (−0.007 AUC); its gain differed from
that of the authors' code by +0.084 AUC (*p* < 0.001). It is kept for transparency, as reported in
the article; it is not the authors' code.

## Requirements

Python 3.13; package versions used for the article are in `requirements.txt`
(`pip install -r requirements.txt`). All runs were performed on CPU.

## Data

The raw recordings are the CHB-MIT Scalp EEG Database (Shoeb, 2009; Goldberger et al., 2000),
publicly available on PhysioNet: <https://physionet.org/content/chbmit/1.0.0/>.

The experiments use the preprocessed windows of Liu et al. (2025) (`processed_data.h5`: 15,568
two-second windows, 7,784 preictal and 7,784 ictal, 16 bipolar channels, 10 node features per channel,
connectivity graphs `G_PCC`, `G_MSC`, `G_PLV`, …). This file is **not** redistributed here; it is
distributed by the GCD authors (download link in the README of
<https://github.com/Quentin2022/Graph-Contrastive-Denoising-Module>); see
[`data/README.md`](data/README.md).

The window-to-seizure and window-to-patient assignment is provided in
`article1_patientwise/groups.csv`. It was recovered with `map_blocks_to_patients.py` from the CHB-MIT
seizure annotations (`summaries/chbXX-summary.txt`); `alignment_report.csv` documents the alignment.
To build the files of protocols B and C:

```bash
cd article1_patientwise
python build_grouped_h5.py --h5 ../SCGR_corrige_diagnostic/processed_data.h5 --groups groups.csv
```

## Reproduce the tables

From the JSON results only (no data, no training):

```bash
cd article1_patientwise/paper
python make_tables.py              # Tables 1-3, 5 and 7 -> paper/tables/
python make_figures.py             # Fig. 3
cd ..
python analyse_ext_C3.py           # Table 3, pre-registered Holm family (MSC, PLV)
python analyse_gcd_official_B.py   # Table 4 (authors' GCD code), pre-registered H1-H3
python analyse_gcd_B.py            # Table 4 (re-implementation column)
python analyse_control_B.py        # Table 6 (control), pre-registered verdict
```

Tables 4 and 6 (`paper/tables/tab_gcd_official.tex`, `tab_control.tex`) were written from the
outputs of `analyse_gcd_official_B.py`, `analyse_gcd_B.py` and `analyse_control_B.py`.

## Re-run the experiments

Requires the data files above. From `article1_patientwise/`:

```bash
python run_protocols_grid.py   # protocols A and B, seed 42 (Table 1)
python run_patientwise_grid.py # protocol C (Tables 1, 7)
python baselines_lr_knn.py     # logistic regression and 1-NN, protocols A/B/C
python run_confirm_B.py        # protocol B, seeds 42,1,2,3,4 (Tables 2-3)
python run_ablation_B.py       # ablation (Table 5)
python gcd_protocols.py --protocols B --archs gcn --seeds 42 1 2 3 4   # GCD re-implementation (Table 4)
python run_gcd_official_B.py   # authors' GCD code: fidelity check + protocol B (Table 4)
python run_control_B.py        # learnable-refiner control (Table 6), starts with a fidelity check
python tsne_protocolB.py       # refined-graph analysis (Fig. 4)
```

Launchers skip runs whose JSON output already exists; delete or move a results folder to re-run it.

## Citation

See `CITATION.cff`. Please also cite the CHB-MIT database and PhysioNet.

## License and origin of the code

Apache License 2.0 (see `LICENSE` and `NOTICE`). The data loading, GNN backbones and training loop
in `SCGR_corrige_diagnostic/` are derived from the public GCD code
(<https://github.com/Quentin2022/Graph-Contrastive-Denoising-Module>, Apache-2.0); SCGR replaces
its refinement module (the modifications are listed in `NOTICE`). The CHB-MIT data are subject to
their own PhysioNet license.
