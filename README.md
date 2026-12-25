# Cross-Dataset Attribution: Evaluating the Stability and Transferability of SHAP Frameworks in 12-Lead ECG Classification

Official code repository for the revised manuscript **"Cross-Dataset Attribution: Evaluating the Stability and Transferability of SHAP Frameworks in 12-Lead ECG Classification"** submitted to the *IEEE Open Journal of Engineering in Medicine and Biology (OJ-EMB)*.

All analysis code—cohort construction, SNOMED CT–to–SCP-ECG label mapping, model training (**1D CNN** and **ResNet1D**), post-hoc attribution benchmarking (**GradientSHAP**, **ClusteredSHAP**, **WindowSHAP**, and **Grad-CAM**), **Cross-Dataset Lead Agreement (CDLA)** evaluation, paired patient-level bootstrapping, X-SHIELD ablation, noise robustness, TENT-style test-time adaptation, and reverse transfer—is contained in a single self-contained Jupyter notebook.

## Repository Structure

```text
.
├── cross_dataset_ecg_shap_cdla.ipynb     # Complete end-to-end analysis notebook (rename to match your file)
├── data/
│   ├── mappings/
│   │   ├── snomed_to_scp_49codes.csv     # 49-code SNOMED CT (Dx/Hx axes) to PTB-XL superclass mapping
│   │   └── canonical_lead_order.json     # Verified 12-lead ordering (I, II, III, aVR, aVL, aVF, V1–V6)
│   └── splits/                           # Generated cohort manifests & inclusion/exclusion logs
├── results/
│   ├── tables/                           # Lightweight CSV/Markdown summary tables matching the paper
│   └── artifacts/                        # Compact JSON metadata, manifests, and summary outputs
├── .gitignore                            # Excludes large .npy arrays and temporary caches
├── requirements.txt
└── README.md
```

> **Note on Large Binary Artifacts (~9.5 GB):** Intermediate `.npy` attribution arrays and large checkpoint/export files (~9.5 GB total) exceed GitHub's file-size limits and are **not** stored directly in this repository. Only compact, reviewer-friendly `.csv` and `.json` summary outputs are committed under `results/tables/` and `results/artifacts/`. The full archived bundle can be accessed via Zenodo/OSF/Figshare at: `<insert-external-archive-DOI-or-URL>` (or regenerated end-to-end using the notebook).

## Datasets & Cohort Reconciliation

Source datasets are publicly available from their original providers:

* **PTB-XL:** [PhysioNet PTB-XL](https://physionet.org/content/ptb-xl/) (`100 Hz`, 21,799 raw → **21,388** retained after removing records without mapped diagnostic superclasses; patient-grouped 10-fold split: folds 1–8 train, fold 9 validation, fold 10 test with **2,158** instances).
* **Chapman-Shaoxing:** [PhysioNet Chapman-Shaoxing 12-Lead ECG](https://physionet.org/content/ecg-arrhythmia/) (`500 Hz` downsampled to `100 Hz`, zero-padded/truncated to 1,000 samples).

### Cohort Filtering & Revision Reconciliation

| Cohort / Subset | Records | Details |
| :--- | :---: | :--- |
| Chapman-Shaoxing source | 45,152 | Raw recordings |
| Excluded records | 10,554 | 2 read errors, 10,471 unmapped Dx/Hx labels, 81 non-finite signals |
| **Chapman-Shaoxing retained** | **34,598** | Updated via the 49-code SNOMED CT–to–SCP-ECG mapping (`data/mappings/snomed_to_scp_49codes.csv`) |
| **Balanced evaluation set (Table 1)** | **1,955** | Up to 200 positives and 200 negatives per superclass (multi-label deduplicated) |
| **PTB-XL SHAP benchmark set** | **145** | `k = min(30, len(pos))` per class after deduplication (**144 unique patients**) |
| **PTB-XL SHAP background set** | **200** | Uniformly sampled training examples (`torch.Size([200, 12, 1000])`) |
| **Chapman CDLA attribution cohort** | **200** | 40 samples per class across 5 superclasses (`NORM`, `MI`, `STTC`, `CD`, `HYP`) |

> **Lead Ordering Note:** Canonical 12-lead order (`I, II, III, aVR, aVL, aVF, V1–V6`) is verified at load time for both datasets. `V1` and `V2` correspond to channels 6 and 7.

## Installation

Experiments were run on an **NVIDIA RTX 3060** using **Python 3.10+**, **PyTorch 2.12**, and **CUDA 13.0**.

```bash
git clone https://github.com/Serkalem-negusse1/CDLA.git
cd <CDLA>

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to Reproduce

1. **Download the datasets** (PTB-XL and Chapman-Shaoxing) from PhysioNet using the links above.
2. **Open the notebook** in Jupyter Lab, Jupyter Notebook, or Google Colab:
   ```bash
   jupyter notebook cross_dataset_ecg_shap_cdla.ipynb
   ```
3. **Set dataset paths** in the configuration cell at the top of the notebook (`PTBXL_DIR`, `CHAPMAN_DIR`, and `MAPPING_PATH`).
4. **Run cells sequentially** from top to bottom. The notebook is organized into the following sections:
   1. **Data Loading & Preprocessing** — Bandpass filtering (`0.5–40 Hz`), resampling to `100 Hz`, per-lead z-scoring, 49-code SNOMED CT–to–SCP-ECG mapping, and canonical 12-lead verification.
   2. **Model Training (`1D CNN` & `ResNet1D`)** — Cost-sensitive training (`pos_weight`, AdamW, cosine annealing) with optional X-SHIELD auxiliary loss (`xshield_weight = 0.1` or `0.0` for ablation).
   3. **SHAP Benchmarking** — `GradientSHAP`, `ClusteredSHAP` (`n_clusters=5`), and `WindowSHAP` (`window=50`) across 10 runs per `(class, variant)` pair (150 SHAP runs total), plus corrected per-position faithfulness and stability metrics (CoV, SRA).
   4. **CDLA & Statistical Testing** — `CDLA_full` (`0–1000`), `CDLA_win1` (`300–500`), and `CDLA_win2` (`500–800`) on unaligned recordings, 6 reference baselines (`random_weights`, `random_inputs_chapman`, `label_permuted`, `between_class_ptbxl`, `eight_independent_leads`, `variance_ranking`), outcome stratification, and paired patient-level bootstrapping (1,000 draws, Holm-Bonferroni correction).
   5. **Grad-CAM vs. SHAP Agreement** — Spearman `ρ`, `Jaccard@10%`, and peak distance.
   6. **Noise Robustness & TENT-Style TTA** — Baseline wander, powerline, EMG, and Gaussian noise at `20, 15, 10, 5, 0 dB` SNR and GroupNorm adaptation.
   7. **Reverse Transfer** — Bidirectional evaluation training on Chapman-Shaoxing and testing on PTB-XL.

## Citation

If you use this code or mapping in your research, please cite:

```bibtex
@article{kassaye2026cdla,
  title   = {Cross-Dataset Attribution: Evaluating the Stability and Transferability of SHAP Frameworks in 12-Lead ECG Classification},
  author  = {Kassaye, Serkalem Negusse and Girma, Taye and Mohammed, Habib and Genetu, Gashayeneh},
  journal = {IEEE Open Journal of Engineering in Medicine and Biology},
  year    = {2026},
  note    = {Manuscript ID: OJEMB-00248-2026}
}
```

## Contact

* **Serkalem Negusse Kassaye** — Addis Ababa Science and Technology University (AASTU) & EAII (`serkalem.negusse@aastustudent.edu.et`)
* **Habib Mohammed** — AASTU (`habib.mohammed@aastu.edu.et`)
