import glob
import sys
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.yaml_dataclass import load_dataclass_yaml

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# ================================================================================================
# Configuration
# ================================================================================================


@dataclass
class Config:
    input_dir: str = ""
    output_dir: Optional[str] = None
    patient_col: str = "patient_id"
    label_col: str = "correct_label"
    prob_col: str = "prob_class_1"
    threshold: float = 0.5
    threshold_method: str = "fixed"


# ================================================================================================
# INPUT DISCOVERY
# ================================================================================================


def discover_patch_data(
    input_dir: str,
    patient_col: str,
    label_col: str,
    prob_col: str,
) -> Tuple[pd.DataFrame, bool]:
    """
    Discover and load patch-level prediction data.

    Prefers all_results.csv if present. Otherwise loads and concatenates
    fold_*_patient_*.csv files (excludes *_metrics.json, *_model.pkl).

    Returns:
        (combined_df, has_fold_info): DataFrame with normalized columns, and whether
        fold information was available (from individual fold CSVs).
    """
    input_dir = os.path.abspath(input_dir)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    all_results_path = os.path.join(input_dir, "all_results.csv")
    fold_pattern = os.path.join(input_dir, "fold_*_patient_*.csv")

    # Exclude metrics and model files (we're matching CSV only)
    fold_files = sorted(glob.glob(fold_pattern))
    # Filter out any accidental matches to non-CSV or metrics
    fold_files = [f for f in fold_files if f.endswith(".csv") and "_metrics" not in f]

    if os.path.isfile(all_results_path):
        df = pd.read_csv(all_results_path)
        # Preserve fold assignment if present (classifiers add fold_index, held_out_patient)
        has_fold = False
        if "fold_index" in df.columns:
            df["_fold"] = df["fold_index"].astype(int)
            has_fold = True
        elif "fold" in df.columns:
            df["_fold"] = df["fold"].astype(int)
            has_fold = True
        if "held_out_patient" in df.columns:
            df["_held_out_patient"] = df["held_out_patient"].astype(str)
        elif has_fold and "patient_id" in df.columns:
            # In LOOCV each fold has one patient; use patient_id as held_out_patient
            df["_held_out_patient"] = df["patient_id"].astype(str)
        print(f"Loaded: {all_results_path} ({len(df)} rows)" + (" with fold info" if has_fold else ""))
    elif fold_files:
        dfs = []
        for fp in fold_files:
            fname = os.path.basename(fp)
            # Parse fold_01_patient_1542.csv -> fold=1, patient=1542
            m = re.match(r"fold_(\d+)_patient_(.+)\.csv", fname, re.IGNORECASE)
            fold_num = int(m.group(1)) if m else -1
            patient_from_fname = m.group(2) if m else ""
            part = pd.read_csv(fp)
            part["_fold"] = fold_num
            part["_held_out_patient"] = patient_from_fname
            dfs.append(part)
        df = pd.concat(dfs, ignore_index=True)
        has_fold = True
        print(f"Loaded {len(fold_files)} fold CSVs ({len(df)} total rows)")
    else:
        raise FileNotFoundError(
            f"No patch-level data found in {input_dir}. "
            "Expected 'all_results.csv' or 'fold_*_patient_*.csv' files."
        )

    if df.empty:
        raise ValueError("Patch-level data is empty.")

    # Normalize column names
    df = _normalize_columns(df, patient_col, label_col, prob_col)
    return df, has_fold


def discover_train_patch_data(
    input_dir: str,
    patient_col: str,
    label_col: str,
    prob_col: str,
) -> Optional[Dict[int, pd.DataFrame]]:
    """
    Discover and load train predictions per fold (fold_XX_train.csv).

    Returns:
        Dict[fold_num, DataFrame] if train files exist, else None.
    """
    input_dir = os.path.abspath(input_dir)
    train_pattern = os.path.join(input_dir, "fold_*_train.csv")
    train_files = sorted(glob.glob(train_pattern))
    if not train_files:
        return None

    result = {}
    for fp in train_files:
        fname = os.path.basename(fp)
        m = re.match(r"fold_(\d+)_train\.csv", fname, re.IGNORECASE)
        if m:
            fold_num = int(m.group(1))
            part = pd.read_csv(fp)
            part = _normalize_columns(part.copy(), patient_col, label_col, prob_col)
            result[fold_num] = part
    if not result:
        return None
    print(f"Loaded {len(result)} train fold CSVs")
    return result


def _normalize_columns(
    df: pd.DataFrame,
    patient_col: str,
    label_col: str,
    prob_col: str,
) -> pd.DataFrame:
    """Map user-specified or auto-detected columns to standard names."""
    # Patient ID
    for col in (patient_col, "patient_id", "case_id"):
        if col in df.columns:
            if col != "patient_id":
                df = df.rename(columns={col: "patient_id"})
            break
    else:
        raise ValueError(
            f"Patient column not found. Expected: {patient_col}, patient_id, or case_id. "
            f"Found: {list(df.columns)}"
        )
    df["patient_id"] = df["patient_id"].astype(str)

    # Label
    for col in (label_col, "correct_label", "true_label"):
        if col in df.columns:
            if col != "true_label":
                df = df.rename(columns={col: "true_label"})
            break
    else:
        raise ValueError(
            f"Label column not found. Expected: {label_col}, correct_label, or true_label. "
            f"Found: {list(df.columns)}"
        )

    # Probability
    for col in (prob_col, "prob_class_1"):
        if col in df.columns:
            if col != "prob_class_1":
                df = df.rename(columns={col: "prob_class_1"})
            break
    else:
        raise ValueError(
            f"Probability column not found. Expected: {prob_col} or prob_class_1. "
            f"Found: {list(df.columns)}"
        )

    return df


# ================================================================================================
# AGGREGATION
# ================================================================================================
 

def aggregate_to_patient_level(
    df: pd.DataFrame,
    threshold: float = 0.5,
    assign_pred_label: bool = True,
) -> pd.DataFrame:
    """
    Aggregate patch-level predictions to patient level.

    Groups by patient_id, takes mean of prob_class_1. Optionally assigns pred_label
    by threshold (set assign_pred_label=False when the caller will determine the
    threshold and assign pred_label themselves, e.g. after Youden's J).
    """
    agg_df = df.groupby("patient_id").agg(
        true_label=("true_label", "first"),
        prob_class_1_mean=("prob_class_1", "mean"),
        n_patches=("prob_class_1", "count"),
    ).reset_index()

    if assign_pred_label:
        agg_df["pred_label"] = (agg_df["prob_class_1_mean"] >= threshold).astype(int)

    # Preserve fold info if present
    if "_fold" in df.columns and "_held_out_patient" in df.columns:
        fold_map = df.groupby("patient_id").agg(
            _fold=("_fold", "first"),
            _held_out_patient=("_held_out_patient", "first"),
        )
        agg_df = agg_df.merge(
            fold_map.reset_index(),
            on="patient_id",
            how="left",
        )

    return agg_df


def _round_or_none(val: float) -> Optional[float]:
    """Round value for JSON; return None if NaN."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), 6)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    zero_division: float = 0,
) -> Dict[str, float]:
    """Compute accuracy, f1, precision, recall, specificity; AUC if y_prob provided and both classes present."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=zero_division)),
        "precision": float(precision_score(y_true, y_pred, zero_division=zero_division)),
        "recall": float(recall_score(y_true, y_pred, zero_division=zero_division)),
    }
    # Specificity = TN / (TN + FP)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    specificity = tn / (tn + fp) if (tn + fp) > 0 else zero_division
    metrics["specificity"] = float(specificity)
    if y_prob is not None and len(np.unique(y_true)) >= 2:
        try:
            metrics["auc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics["auc"] = None  # undefined on failure
    else:
        metrics["auc"] = None  # undefined for single class
    return metrics


def compute_youden_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Youden's J optimal threshold from ROC curve.
    Youden's J = sensitivity + specificity - 1.

    Returns:
        (optimal_threshold, fpr, tpr, thresholds)
    """
    if len(np.unique(y_true)) < 2:
        return 0.5, np.array([0, 1]), np.array([0, 1]), np.array([0.5])
    fpr, tpr, thresholds = roc_curve(y_true, y_prob, drop_intermediate=False)
    # sensitivity = tpr, specificity = 1 - fpr
    j_scores = tpr - fpr  # = sensitivity + specificity - 1
    best_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[best_idx]
    return float(optimal_threshold), fpr, tpr, thresholds


# ================================================================================================
# MAIN AGGREGATION PIPELINE
# ================================================================================================


def run_aggregation(
    input_dir: str,
    output_dir: Optional[str] = None,
    patient_col: str = "patient_id",
    label_col: str = "correct_label",
    prob_col: str = "prob_class_1",
    threshold: float = 0.5,
    threshold_method: str = "fixed",
) -> None:
    """
    Load patch data, aggregate to patient level, compute metrics, save outputs.

    - Per-fold TRAIN metrics: aggregate train patches to patients per fold, compute metrics.
    - Average per-fold train metrics -> overall train performance.
    - Test metrics: computed once from all held-out patients (no per-fold; LOOCV test folds
      have 1 patient each, so per-fold test metrics would be meaningless 0/1).
    - Train vs test comparison for overfitting check.
    """
    output_dir = output_dir or input_dir
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # 1. Load test (held-out) patch-level data
    df, has_fold = discover_patch_data(input_dir, patient_col, label_col, prob_col)

    # 2. Load train patch-level data per fold (optional; classifiers must output fold_XX_train.csv)
    train_per_fold = discover_train_patch_data(input_dir, patient_col, label_col, prob_col)

    # 3. Save combined test patch results (for traceability)
    patch_out = os.path.join(output_dir, "aggregation_all_patch_results.csv")
    df.to_csv(patch_out, index=False)
    print(f"Saved: {patch_out}")

    # 4. Aggregate TEST to patient level (probs only; pred_label set after threshold determined)
    patient_agg = aggregate_to_patient_level(df, assign_pred_label=False)
    y_true_test = patient_agg["true_label"].values
    y_prob_test = patient_agg["prob_class_1_mean"].values

    # 4b. Determine threshold: fixed or Youden's J optimal from ROC
    if threshold_method == "youden" and len(np.unique(y_true_test)) >= 2:
        threshold_used, fpr, tpr, thresholds = compute_youden_threshold(y_true_test, y_prob_test)
        threshold_justification = "Youden's J optimal from ROC curve"
    else:
        threshold_used = threshold
        threshold_justification = (
            "Fixed 0.5 (default); clinical threshold may be adjusted" if threshold_method == "fixed"
            else f"Fixed {threshold}"
        )
        if len(np.unique(y_true_test)) >= 2:
            fpr, tpr, thresholds = roc_curve(y_true_test, y_prob_test, drop_intermediate=False)
        else:
            fpr, tpr, thresholds = np.array([0, 1]), np.array([0, 1]), np.array([0.5])

    patient_agg["pred_label"] = (
        patient_agg["prob_class_1_mean"].values >= threshold_used
    ).astype(int)
    y_pred_test = patient_agg["pred_label"].values

    # 5. TEST metrics: compute once from all collected held-out patients (AUC, F1, recall, precision, accuracy)
    test_metrics = compute_metrics(y_true_test, y_pred_test, y_prob_test)

    # Patch-level AUC (on test patches); None when single class (undefined)
    if len(np.unique(df["true_label"])) >= 2:
        auc_patch = float(roc_auc_score(df["true_label"], df["prob_class_1"]))
    else:
        auc_patch = None

    auc_patient_test = test_metrics["auc"]  # None when single class (undefined)

    # 6. TRAIN metrics: per-fold aggregation, then average
    per_fold_train_metrics: List[Dict] = []
    train_metrics_mean: Optional[Dict[str, float]] = None
    train_metrics_std: Optional[Dict[str, float]] = None

    if train_per_fold:
        for fold_num in sorted(train_per_fold.keys()):
            fold_train_patches = train_per_fold[fold_num]
            train_agg = aggregate_to_patient_level(fold_train_patches, threshold=threshold_used)
            yt = train_agg["true_label"].values
            yp = train_agg["pred_label"].values
            yprob = train_agg["prob_class_1_mean"].values
            m = compute_metrics(yt, yp, yprob)
            per_fold_train_metrics.append({
                "fold": fold_num,
                "accuracy": round(m["accuracy"], 6),
                "f1": round(m["f1"], 6),
                "precision": round(m["precision"], 6),
                "recall": round(m["recall"], 6),
                "specificity": round(m["specificity"], 6),
                "auc": round(m["auc"], 6) if m["auc"] is not None else None,
            })

        if per_fold_train_metrics:
            per_fold_metrics_df = pd.DataFrame(per_fold_train_metrics)
            numeric_cols = ["accuracy", "f1", "precision", "recall", "specificity", "auc"]
            train_metrics_mean = per_fold_metrics_df[numeric_cols].mean().to_dict()
            train_metrics_std = per_fold_metrics_df[numeric_cols].std().to_dict()
            for k in train_metrics_std:
                train_metrics_std[k] = 0.0 if pd.isna(train_metrics_std[k]) else float(train_metrics_std[k])

    # 7. Train vs test comparison (overfitting check); test side uses five metrics only
    train_vs_test: Optional[Dict[str, Dict[str, float]]] = None
    if train_metrics_mean is not None:
        train_auc_val = train_metrics_mean.get("auc")
        if train_auc_val is None or (isinstance(train_auc_val, float) and np.isnan(train_auc_val)):
            train_auc_val = None
        train_vs_test = {
            "train": {k: _round_or_none(v) for k, v in train_metrics_mean.items()},
            "test": {
                "accuracy": round(test_metrics["accuracy"], 6),
                "f1": round(test_metrics["f1"], 6),
                "precision": round(test_metrics["precision"], 6),
                "recall": round(test_metrics["recall"], 6),
                "auc": _round_or_none(auc_patient_test),
            },
            "gap": {
                "accuracy": round(train_metrics_mean["accuracy"] - test_metrics["accuracy"], 6),
                "f1": round(train_metrics_mean["f1"] - test_metrics["f1"], 6),
                "precision": round(train_metrics_mean["precision"] - test_metrics["precision"], 6),
                "recall": round(train_metrics_mean["recall"] - test_metrics["recall"], 6),
                "auc": (
                    _round_or_none(train_auc_val - auc_patient_test)
                    if train_auc_val is not None and auc_patient_test is not None
                    else None
                ),
            },
        }

    # 8. Save patient-level predictions (test set)
    out_cols = ["patient_id", "true_label", "prob_class_1_mean", "pred_label", "n_patches"]
    if "_fold" in patient_agg.columns:
        out_cols.extend(["_fold", "_held_out_patient"])
    patient_out_df = patient_agg[[c for c in out_cols if c in patient_agg.columns]].copy()
    if "_fold" in patient_out_df.columns:
        patient_out_df = patient_out_df.rename(columns={"_fold": "fold", "_held_out_patient": "held_out_patient"})
    pred_path = os.path.join(output_dir, "patient_level_predictions.csv")
    patient_out_df.to_csv(pred_path, index=False)
    print(f"Saved: {pred_path}")

    # 8b. Save confusion matrix (test set)
    cm = confusion_matrix(y_true_test, y_pred_test, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["actual_0", "actual_1"],
        columns=["pred_0", "pred_1"],
    )
    cm_path = os.path.join(output_dir, "confusion_matrix_test.csv")
    cm_df.to_csv(cm_path)
    print(f"Saved: {cm_path}")

    # 8c. Save ROC curve and data
    auc_val = auc_patient_test
    auc_label = f"{auc_val:.3f}" if auc_val is not None else "N/A"
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {auc_label})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Patient-Level Test)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    roc_path = os.path.join(output_dir, "roc_curve_test.png")
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {roc_path}")
    roc_data = {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
        "optimal_threshold_youden": float(threshold_used) if threshold_method == "youden" else None,
        "threshold_used": float(threshold_used),
        "auc": _round_or_none(auc_val),
    }
    roc_json_path = os.path.join(output_dir, "roc_curve_data.json")
    with open(roc_json_path, "w") as f:
        json.dump(roc_data, f, indent=2)
    print(f"Saved: {roc_json_path}")

    # 9. Save per-fold TRAIN metrics
    if per_fold_train_metrics:
        fold_metrics_path = os.path.join(output_dir, "per_fold_train_metrics.csv")
        pd.DataFrame(per_fold_train_metrics).to_csv(fold_metrics_path, index=False)
        print(f"Saved: {fold_metrics_path}")

    # 10. Save overall metrics JSON (five metrics: AUC, F1, recall, precision, accuracy)
    overall_dict = {
        "n_folds": len(per_fold_train_metrics) if per_fold_train_metrics else 0,
        "n_test_patients": len(patient_agg),
        "threshold_used": float(threshold_used),
        "threshold_method": threshold_method,
        "threshold_justification": threshold_justification,
        "test_metrics": {
            "accuracy": round(test_metrics["accuracy"], 6),
            "f1": round(test_metrics["f1"], 6),
            "precision": round(test_metrics["precision"], 6),
            "recall": round(test_metrics["recall"], 6),
            "auc": _round_or_none(auc_patient_test),
        },
        "confusion_matrix": cm.tolist(),
        "auc_patch": _round_or_none(auc_patch),
    }
    if train_metrics_mean is not None and train_metrics_std is not None:
        overall_dict["train_metrics"] = {
            "mean": {k: _round_or_none(v) for k, v in train_metrics_mean.items()},
            "std": {k: round(v, 6) for k, v in train_metrics_std.items()},
        }
        overall_dict["per_fold_train_metrics"] = per_fold_train_metrics
    if train_vs_test is not None:
        overall_dict["train_vs_test"] = train_vs_test

    metrics_path = os.path.join(output_dir, "overall_aggregation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(overall_dict, f, indent=2)
    print(f"Saved: {metrics_path}")

    # 11. Print summary (five metrics: AUC, F1, recall, precision, accuracy)
    print("\n" + "=" * 60)
    print("Aggregation complete")
    print("=" * 60)
    print(f"Test patients: {len(patient_agg)}")
    print(f"Threshold: {threshold_used:.4f} ({threshold_justification})")
    print(f"AUC (patch-level): {auc_patch:.4f}" if auc_patch is not None else "AUC (patch-level): N/A (single class)")
    print(f"AUC (patient-level, test): {auc_patient_test:.4f}" if auc_patient_test is not None else "AUC (patient-level, test): N/A (single class)")
    print("\nTest metrics (from all held-out patients):")
    for m in ["accuracy", "f1", "precision", "recall"]:
        print(f"  {m}: {test_metrics[m]:.4f}")
    print(f"  auc: {auc_patient_test:.4f}" if auc_patient_test is not None else "  auc: N/A")
    if train_metrics_mean is not None:
        print("\nTrain metrics (mean of per-fold, patient-level):")
        print(f"  Accuracy: {train_metrics_mean['accuracy']:.4f} ± {train_metrics_std['accuracy']:.4f}")
        print(f"  F1: {train_metrics_mean['f1']:.4f} ± {train_metrics_std['f1']:.4f}")
        auc_mean = train_metrics_mean.get("auc")
        if auc_mean is not None and not (isinstance(auc_mean, float) and np.isnan(auc_mean)):
            print(f"  AUC: {auc_mean:.4f} ± {train_metrics_std.get('auc', 0):.4f}")
    if train_vs_test is not None:
        print("\nTrain vs Test (overfitting check):")
        for k, v in train_vs_test["gap"].items():
            print(f"  {k} gap: {v:+.4f}" if v is not None else f"  {k} gap: N/A")



# ================================================================================================
# CLI
# ================================================================================================


def main(cfg: Config) -> None:
    if cfg.threshold_method not in ("fixed", "youden"):
        raise ValueError(
            "threshold_method must be 'fixed' or 'youden', "
            f"got {cfg.threshold_method!r}"
        )

    run_aggregation(
        input_dir=cfg.input_dir,
        output_dir=cfg.output_dir,
        patient_col=cfg.patient_col,
        label_col=cfg.label_col,
        prob_col=cfg.prob_col,
        threshold=cfg.threshold,
        threshold_method=cfg.threshold_method,
    )


if __name__ == "__main__":
    cfg_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (
        Path(__file__).resolve().parent.parent / "configs" / "aggregate_patient_predictions.yaml"
    )
    main(load_dataclass_yaml(cfg_path, Config))
