# nCRT Response Prediction from H&E WSIs

End-to-end pipeline for predicting neoadjuvant chemoradiotherapy (nCRT) response from H&E whole-slide images (WSIs) using computational pathology foundation models and multiple-instance learning (MIL).

## Overview

This pipeline processes CZI whole-slide images through five sequential stages:

```
CZI Slides
    │
    ▼
1. Patch Preprocessing      — tissue filtering, memory-efficient streaming
    │
    ▼
2. Feature Extraction       — UNI (ViT-L/16, 1024-dim) or Prov-GigaPath (768-dim)
    │
    ▼
3. MIL Aggregation          — mean / max / mean_max per patient → patient-level H5
    │
    ▼
4. Classification (LOOCV)   — SVM, RF, XGBoost, MLP, Linear Probe, SLIM-GSGP
    │
    ▼
5. Statistical Analysis     — bootstrap CIs, permutation tests, AUC comparison
```

## Setup

### Requirements

```bash
pip install -r requirements.txt
```

Foundation models must be installed from source:

```bash
# UNI (ViT-L/16 — 1024-dim patch embeddings)
pip install git+https://github.com/mahmoodlab/UNI.git

# Prov-GigaPath (768-dim patch + slide-level embeddings)
pip install git+https://github.com/prov-gigapath/prov-gigapath.git
```

### HuggingFace Token

Both foundation models require a HuggingFace access token. Set it via environment variable or a local file:

```bash
export HF_TOKEN=your_token_here
# OR
echo "your_token_here" > .hf_token
```

## Usage

Every script is a standalone CLI that accepts an optional YAML config path (defaults to `configs/<script_name>.yaml`):

```bash
# 1. Patch preprocessing
python patch_processing_optimized.py

# 2. Feature extraction
python extract_uni_features.py configs/extract_uni_features.yaml
python extract_prov_gigapath_features.py configs/extract_prov_gigapath_features.yaml
python prov_gigapath_slide_encoder_features.py   # slide-level embeddings

# 3. MIL aggregation (patch → patient features)
python mil_aggregation.py configs/mil_aggregation.yaml

# 4. Classifiers
python svm_classifier_loocv.py configs/svm_classifier_loocv.yaml
python rf_classifier_loocv.py configs/rf_classifier_loocv.yaml
python xgb_classifier_loocv.py configs/xgb_classifier_loocv.yaml
python mlp_classifier_loocv.py configs/mlp_classifier_loocv.yaml
python linear_probe_uni_loocv.py configs/linear_probe_uni_loocv.yaml
python slim_classifier_loocv.py configs/slim_classifier_loocv.yaml

# 5. Patient-level aggregation and statistics
python aggregate_patient_predictions.py configs/aggregate_patient_predictions.yaml
python patient_level_statistical_tests.py configs/patient_level_statistical_tests.yaml
```

## Configuration

Each script uses a `@dataclass Config` populated from YAML via `yaml_dataclass.py`. Edit the corresponding file under `configs/` to set your paths and hyperparameters. Unknown YAML keys are silently ignored.

**Minimum config to run:**

| Script | Required YAML keys |
|---|---|
| `extract_uni_features.py` | `metadata_path` |
| `extract_prov_gigapath_features.py` | `metadata_path` |
| `mil_aggregation.py` | `feature_path`, `output_dir` |
| All classifiers | `h5_path` |
| `aggregate_patient_predictions.py` | `input_dir` |
| `patient_level_statistical_tests.py` | `predictions_csv` |

## Data Format

### Input metadata (patch preprocessing output)

A hierarchical JSON produced by `patch_processing_optimized.py`:

```
{
  "<slide_id>": {
    "case_ide": "<patient_id>",
    "stain": "H&E",
    "clinical_response": "responder" | "non-responder",
    "frames": {
      "frame_0": {
        "patches": {
          "patch_0": {
            "patch_path": "/path/to/patch.png",
            "patch_coordinates": [y1, x1, y2, x2]
          }
        }
      }
    }
  }
}
```

### HDF5 feature files

All feature files share the same schema:

- `features` dataset: `(N, D)` float32
- `metadata` group: subgroups `sample_0 … sample_{N-1}`, each with attrs `case_id`, `clinical_response`, `stain`, `frame_key`, `patch_key`, `image_path`, plus coordinate attrs.

After MIL aggregation, `N` = number of patients; `D` doubles for `mean_max`. Root attrs include `aggregation_method`, `num_patients`, `feature_dim`.

## Classifier Conventions

All classifiers use `LeaveOneGroupOut` where groups = `case_id`, preventing patient-level data leakage. Inner CV uses `StratifiedGroupKFold` on the training split for hyperparameter tuning. Per-fold outputs:

```
Results/<experiment_name>/
  fold_XX_patient_YY.csv    # patch-level predictions for held-out patient
  fold_XX_train.csv         # training predictions (overfitting check)
  fold_XX_metrics.json
  fold_XX_model.pkl         # fitted pipeline (scaler + classifier)
  all_results.csv
  final_metrics.json
```

Labels: `responder → 0`, `non-responder → 1`. `prob_class_1` is the non-responder probability used for AUC.

## Models

| Model | Architecture | Dim | Source |
|---|---|---|---|
| UNI | ViT-L/16 | 1024 | [MahmoodLab/uni](https://huggingface.co/MahmoodLab/uni) |
| Prov-GigaPath (tile) | ViT-g/14 | 1536 | [prov-gigapath](https://huggingface.co/prov-gigapath/prov-gigapath) |
| Prov-GigaPath (slide) | LongNet | 768 | [prov-gigapath](https://huggingface.co/prov-gigapath/prov-gigapath) |

## References

Chen, R. J., Ding, T., Lu, M. Y., Williamson, D. F. K., Jaume, G., Song, A. H., Chen, B., Zhang, A., Shao, D., Shaban, M., Williams, M., Oldenburg, L., Weishaupt, L. L., Wang, J. J., Vaidya, A., Le, L. P., Gerber, G., Sahai, S., Williams, W., & Mahmood, F. (2024). Towards a general-purpose foundation model for computational pathology. *Nature Medicine*, *30*(3), 850–862. https://doi.org/10.1038/s41591-024-02857-3

Xu, H., Usuyama, N., Bagga, J., Zhang, S., Rao, R., Naumann, T., Wong, C., Gero, Z., González, J., Gu, Y., Xu, Y., Wei, M., Wang, W., Ma, S., Wei, F., Yang, J., Li, C., Gao, J., Rosemon, J., … Poon, H. (2024). A whole-slide foundation model for digital pathology from real-world data. *Nature*, *630*(8015), 181–188. https://doi.org/10.1038/s41586-024-07441-w

## Project Structure

```
├── patch_processing_optimized.py        # Stage 1: CZI → tissue patches (PNG + JSON)
├── extract_uni_features.py              # Stage 2a: UNI patch embeddings → H5
├── extract_prov_gigapath_features.py    # Stage 2b: GigaPath tile embeddings → H5
├── prov_gigapath_slide_encoder_features.py  # Stage 2c: GigaPath slide embeddings → H5
├── mil_aggregation.py                   # Stage 3: patch features → patient features
├── svm_classifier_loocv.py             # Stage 4: SVM + LOOCV
├── rf_classifier_loocv.py              # Stage 4: Random Forest + LOOCV
├── xgb_classifier_loocv.py             # Stage 4: XGBoost + LOOCV
├── mlp_classifier_loocv.py             # Stage 4: MLP + LOOCV
├── linear_probe_uni_loocv.py           # Stage 4: Linear probe + LOOCV
├── slim_classifier_loocv.py            # Stage 4: SLIM-GSGP + LOOCV
├── aggregate_patient_predictions.py    # Stage 5a: patch probs → patient-level AUC
├── patient_level_statistical_tests.py  # Stage 5b: bootstrap CIs, permutation tests
├── yaml_dataclass.py                   # YAML → dataclass loader
├── requirements.txt
└── configs/                            # Per-script YAML configs
```
