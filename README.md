# MobileViT Variants for EGFR Mutation Prediction from TCGA-LUAD Whole Slide Images

Code for the study comparing **MobileViT-XXS, MobileViT-XS, and MobileViT-S** as frozen feature extractors for predicting **EGFR mutation status** from H&E whole slide images (WSIs) of lung adenocarcinoma (TCGA-LUAD).

> Manuscript: *Comparing MobileViT Variants for EGFR Mutation Prediction from Lung Adenocarcinoma Histopathology Slides* (submitted to CommIT Journal).
> Corresponding author: Wahyudi Setiawan, Department of Information Systems, Universitas Trunojoyo Madura (wsetiawan@trunojoyo.ac.id).

All code is in a single notebook, `mobilevit_1.ipynb`. The sections below explain what each part does and which cells to run, in order.

---

## 1. Study overview

| Item | Setting |
|---|---|
| Data | TCGA-LUAD diagnostic (DX) H&E slides, primary tumor (`-01`), native 40× level, one slide per patient |
| Cases | 200 patients: 50 EGFR-mutant, 150 wild type |
| Split | Patient-level split **before tiling**: 160 development cases (40 / 120) and 40 independent test cases (10 / 30) |
| Patches | 224 × 224 px at level 0 (40×), no overlap, tissue ≥ 70%, blur filter (variance of Laplacian ≥ 100) |
| Stain normalization | Macenko (2009), reference = medoid of 100 patches from 10 training slides |
| Backbones | `mobilevit_xxs`, `mobilevit_xs`, `mobilevit_s` from `timm` v1.0.30, ImageNet weights, **frozen**, global average pooling (320 / 384 / 640 features) |
| Classifier | z-score standardization + `Linear(D → 1)` + sigmoid, weighted BCE, AdamW (lr 2e-4, weight decay 0.01), batch 64, max 50 epochs, early stopping patience 10 on case-level validation AUC |
| Aggregation | Mean of patch probabilities per case |
| Threshold | Youden's index on each validation fold; the final threshold is the median of the five fold thresholds |
| Validation | Stratified 5-fold CV on 160 cases (seed 42); final model retrained on all 160 cases and applied **once** to the 40 test cases |
| Statistics | Bootstrap 95% CI for AUC (2,000 resamples), Clopper–Pearson CI for proportions, paired DeLong test with Bonferroni correction, one-sided permutation test (10,000 shuffles) |
| Efficiency | Parameters, GFLOPs (PyTorch `FlopCounterMode`), GPU time (batch 64), CPU time (batch 1), peak GPU memory on a Colab NVIDIA T4 |

---

## 2. Environment

The pipeline ran on two platforms:

| Stage | Platform | Root folder in the code |
|---|---|---|
| WSI download, tissue detection, patch extraction, Macenko normalization | RunPod (Linux, multi-core CPU) | `/workspace/TCGA-LUAD` (env var `TCGA_BASE`) |
| Feature extraction, training, evaluation, analysis | Google Colab (NVIDIA Tesla T4) | `/content/gdrive/MyDrive/TCGA-LUAD-WSI` |

After normalization, the `Patches_Macenko_paper/` folder was copied to Google Drive as `Patches_Macenko/`.

### Main dependencies

```
python >= 3.10
torch, torchvision
timm == 1.0.30
openslide-python (+ system library openslide-tools)
opencv-python, scikit-image, scipy, numpy, pandas, openpyxl
scikit-learn, matplotlib, pillow, requests
transformers, huggingface_hub     # only for the Phikon baseline
google-api-python-client          # only for the Drive API checks of the ResNet50 baseline
```

On RunPod/Ubuntu, install OpenSlide first:

```bash
apt-get install -y openslide-tools
pip install openslide-python opencv-python scikit-image pandas openpyxl requests
```

---

## 3. Data

The WSIs and mutation data are public and come from the NCI Genomic Data Commons (GDC), project **TCGA-LUAD** (<https://portal.gdc.cancer.gov/projects/TCGA-LUAD>). **WSIs, patches, and features are not included in this repository** because of their size (about 11.6 million patches). They can be regenerated with the code below.

Labels are read from `EGFR.xlsx` (placed in the root folder), which has three sheets:

| Sheet | Content |
|---|---|
| `EGFR Mutation` | Detailed EGFR somatic mutation table (70 patients); used as the mutant source |
| `Mutation` | List of EGFR-mutated patients (84 patients) |
| `Wild Type` | Verified wild-type patients (482 patients) |

A patient is **mutant** when at least one somatic EGFR variant is recorded, and **wild type** only when mutation data are available and show no EGFR variant. Patients outside both lists are not used.

---

## 4. Pipeline and notebook cells

Run the cells in the order below. The notebook also keeps earlier versions of some cells; the cell numbers listed here are the versions used for the reported results (0-based index, as shown by `nbformat`).

### Stage A — Data selection and preprocessing (RunPod)

| Step | Cell | Script name in the cell header | Output |
|---|---|---|---|
| A1. Download WSIs | 1 | `download_wsi_from_xlsx.py` | `WSI/*.svs`, `labels.csv`, `selection_report.csv` |
| A2. Split cases by patient | — | `split_dataset_luad.py` (see note below) | `WSI/split.csv` |
| A3. Tissue detection (HSV saturation + Otsu, 1/32 thumbnail) | 3 | `tissue_detection_luad.py` | `Tissue_Detection/*_tissue_mask.png` |
| A4. Patch extraction (224 × 224, level 0) | 4 | `patch_extraction_luad.py` | `Patches/<split>/<label>/<slide>.zip` |
| A5. Macenko normalization | 5 | Macenko script (zip → zip) | `Patches_Macenko_paper/<split>/<label>/<slide>.zip` |

Each cell is a standalone script. To run one outside the notebook, save the cell content as a `.py` file, for example:

```bash
python download_wsi_from_xlsx.py --dry-run      # select slides and check 40x, no download
nohup python download_wsi_from_xlsx.py > download.log 2>&1 &
python tissue_detection_luad.py
python patch_extraction_luad.py --calibrate     # check the blur threshold first
python patch_extraction_luad.py
```

The scripts resume automatically and write files atomically (`.tmp` → rename), so an interrupted run can simply be restarted.

### Stage B — Feature extraction (Colab)

| Step | Cell | Notes |
|---|---|---|
| B1. Mount Drive and check environment | 6, 31–32 | Prints PyTorch, timm, and GPU versions |
| B2. Pilot tests (one ZIP, storage estimate, shard check) | 12–27 | Optional; used to check feature shape and storage format |
| B3. Extract MobileViT-XXS features (200 cases) | 33 | Output: `Features_MobileViT/mobilevit_xxs/<split>/<case_id>/` |
| B4. Extract MobileViT-XS features | 53 | Output: `Features_MobileViT/mobilevit_xs/...` |
| B5. Check XS extraction against source ZIPs | 55 | Patch count, finite values, unique names |
| B6. Extract MobileViT-S features | 60 | Output: `Features_MobileViT/mobilevit_s/...` |

Features are stored in float16 shards (`part_*.pt`, 1,024 patches per shard) with a `status.json` per case. Completed cases are skipped when the cell is run again.

### Stage C — Classifier training and testing (Colab)

| Step | Cell | Notes |
|---|---|---|
| C1. Train head, MobileViT-XXS | 43 | `MODEL_NAME = "mobilevit_xxs"` |
| C2. Train head, MobileViT-XS | 57 | `MODEL_NAME = "mobilevit_xs"` |
| C3. Train head, MobileViT-S | 62 | `MODEL_NAME = "mobilevit_s"` |
| C4. Training curves and per-case predictions | 44–45 | Reads saved results, no retraining |

Each training cell runs 5-fold CV on the 160 development cases, retrains on all 160 cases with the median best epoch, and evaluates the 40 test cases once. Results go to `Results_MobileViT/<model>/` (`cv_per_fold.csv`, `fold_k.json`, `final_results.json`, `test_predictions.csv`). Set `SMOKE_TEST = True` for a quick 2-epoch check that writes to a separate folder.

### Stage D — Comparison, statistics, and efficiency (Colab)

| Analysis | Cell | Manuscript |
|---|---|---|
| Duplicate-patient check | 64 | Section II.A |
| Comparison of the three variants | 65 | Tables 2–3, Figure 3 |
| Pooled out-of-fold AUC and paired DeLong tests | 66 | Table 4 |
| Computational efficiency | 67 | Table 5, Figure 4 |
| Figures for the report | 68, 111 | Figures 3–4 |
| Per-case error analysis and threshold diagnostics | 74 | Section III.C |
| Threshold per fold vs out-of-fold | 114 | Section III.C |
| Patch counts per case | 103 | Section II.B |
| Magnification / MPP check of the 200 slides | 107 | Section II.A |
| Preprocessing figure for one case | 9 | Figure 2 |

### Stage E — Exploratory checks on development data only (Colab)

None of these checks use the 40 test cases.

| Check (Table 6) | Cell |
|---|---|
| Input normalization (ImageNet vs 0–1) | 73 |
| Frozen ResNet50 baseline (40-case subset) | 78–85 |
| Classifier head, learning rate, patches per case | 87 |
| Tissue source site (TSS) effect, site-grouped CV | 88 |
| Gated ABMIL (Ilse et al., 2018) | 92 |
| Frozen pathology encoder (Phikon) | 94 |
| Statistical power of the test set | 96 |
| Learning curve (32 to 128 training cases) | 98 |
| Feature projection by TSS and by label | 100 |
| Patch-count-only baseline | 109 |

---

## 5. Folder structure

```
TCGA-LUAD/  (RunPod)                      TCGA-LUAD-WSI/  (Google Drive)
├── EGFR.xlsx                             ├── Patches_Macenko/<split>/<label>/*.zip
├── WSI/                                  ├── Features_MobileViT/
│   ├── *.svs                             │   ├── mobilevit_xxs/<split>/<case_id>/part_*.pt
│   ├── labels.csv                        │   ├── mobilevit_xs/...
│   └── split.csv                         │   └── mobilevit_s/...
├── Tissue_Detection/                     └── Results_MobileViT/
├── Patches/<split>/<label>/*.zip             ├── mobilevit_xxs/ | mobilevit_xs/ | mobilevit_s/
└── Patches_Macenko_paper/                    ├── perbandingan/        (variant comparison)
                                              ├── cek_kepala/          (exploratory checks)
                                              ├── baseline_resnet50/
                                              └── baseline_patologi/
```

`<split>` is `train` (160 development cases) or `test` (40 independent test cases); `<label>` is `Mutant` or `Wildtype`.

---

## 6. Main results

| Variant | CV AUC (mean ± SD) | Out-of-fold AUC | Test AUC [95% CI] | Params (M) | GFLOPs |
|---|---|---|---|---|---|
| MobileViT-XXS | 0.644 ± 0.065 | 0.630 | 0.483 [0.30–0.66] | 0.951 | 0.510 |
| MobileViT-XS | 0.675 ± 0.043 | 0.661 | 0.570 [0.37–0.76] | 1.933 | 1.406 |
| MobileViT-S | 0.680 ± 0.038 | 0.653 | 0.553 [0.36–0.74] | 4.938 | 2.832 |

All test CIs include 0.5, and paired DeLong tests show no significant difference between variants. See the manuscript for the full discussion.

---

## 7. Reproducibility notes

- The random seed is 42 for case selection, fold assignment, and sampling.
- The test set is never used for model selection, threshold selection, or the exploratory checks.
- GPU times depend on the Colab runtime; the reported values were measured on an NVIDIA Tesla T4 with a 4-thread CPU.
- The notebook uses Indonesian comments and output messages.

---

## 8. Citation

If you use this code, please cite the manuscript (citation details will be added after publication).

## 9. Acknowledgement

The results are in part based upon data generated by the TCGA Research Network: <https://www.cancer.gov/tcga>.
