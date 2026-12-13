# Data

No EEG data are stored in this repository.

1. **CHB-MIT Scalp EEG Database** (raw recordings and seizure annotations):
   <https://physionet.org/content/chbmit/1.0.0/>. The seizure summaries used to assign windows to
   seizures and patients are copied in `article1_patientwise/summaries/`.

2. **Preprocessed windows** `processed_data.h5` (from Liu et al., 2025), distributed by the GCD
   authors (download link in the README of
   <https://github.com/Quentin2022/Graph-Contrastive-Denoising-Module>): place the file in
   `SCGR_corrige_diagnostic/processed_data.h5`. Expected content:

   | Dataset | Shape | Description |
   |---|---|---|
   | `labels` | (15568,) | `preical` / `ictal` |
   | `node_features` | (15568, 10, 16) | 10 features per channel |
   | `G_PCC`, `G_MSC`, `G_PLV`, … | (15568, 16, 16) | connectivity graphs |

3. Build the grouped files of protocols B and C with
   `article1_patientwise/build_grouped_h5.py` (see the main README). The script reproduces the files
   used in the article exactly.
