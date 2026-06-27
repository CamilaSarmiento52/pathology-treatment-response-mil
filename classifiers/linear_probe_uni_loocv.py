import json
import os
import random
import sys
import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.yaml_dataclass import load_dataclass_yaml

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, desc="", **kwargs):
        return iterable

from uni.downstream.eval_patch_features.logistic_regression import (  # type: ignore[import-untyped]
    LogisticRegression as _UNILogisticRegressionBase,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def _setup_balanced_weights(labels: torch.Tensor, device: torch.device) -> nn.CrossEntropyLoss:
    """Compute balanced class weights. bincount[i]=count of class i; weight[i] for class i."""
    labels_np = labels.cpu().numpy()
    counts = np.bincount(labels_np)
    n_samples = len(labels_np)
    n_classes = len(counts)
    weights = n_samples / (n_classes * np.maximum(counts, 1))
    weight_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
    return nn.CrossEntropyLoss(weight=weight_tensor)


class UNILogisticRegression(_UNILogisticRegressionBase):
    """
    UNI's LogisticRegression with class_weight='balanced' support.
    Injects a weighted CrossEntropyLoss before calling UNI's fit.
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        verbose: bool = False,
        random_state: int = 42,
        class_weight: Optional[str] = None,
        **kwargs,
    ):
        self.class_weight = class_weight  # None or "balanced"
        super().__init__(
            C=C, max_iter=max_iter, verbose=verbose, random_state=random_state, **kwargs
        )

    def fit(self, feats: torch.Tensor, labels: torch.Tensor) -> "UNILogisticRegression":
        if self.class_weight == "balanced":
            self.loss_func = _setup_balanced_weights(labels, self.device)
        return super().fit(feats, labels)


# ================================================================================================
# CONFIGURATION
# ================================================================================================


@dataclass
class Config:
    h5_path: str = ""
    output_dir: str = "Results/linear_probe_uni_results"
    experiment_name: str = ""
    C: Optional[float] = None  # If None, use UNI formula: (feat_dim * num_classes) / 100
    max_iter: int = 1000
    wandb_project: str = "UNI-Linear-Probe-LOOCV"
    use_wandb: bool = True
    response_column: str = "clinical_response"
    label_mapping: Optional[Dict[str, int]] = None

    def __post_init__(self):
        if self.label_mapping is None:
            self.label_mapping = {"responder": 0, "non-responder": 1}
        if self.experiment_name:
            self.output_dir = os.path.join(self.output_dir, self.experiment_name)


# ================================================================================================
# METADATA LOADING (simplified from uni_feature_classifier_cv)
# ================================================================================================


def _get_metadata_cache_path(h5_path: str) -> str:
    h5_hash = hashlib.md5(h5_path.encode()).hexdigest()[:8]
    cache_dir = os.path.dirname(h5_path)
    return os.path.join(cache_dir, f"metadata_cache_{h5_hash}.pkl")


def load_metadata_from_h5(h5_path: str) -> pd.DataFrame:
    with h5py.File(h5_path, "r") as f:
        if "metadata" not in f:
            raise ValueError("H5 file does not contain 'metadata' group")
        metadata_group = f["metadata"]
        num_samples = len(metadata_group)
        metadata_list = []
        for i in tqdm(range(num_samples), desc="Loading metadata", unit=" samples"):
            sample_key = f"sample_{i}"
            if sample_key in metadata_group:
                attrs = dict(metadata_group[sample_key].attrs)
                for k, v in attrs.items():
                    if isinstance(v, bytes):
                        attrs[k] = v.decode("utf-8")
                metadata_list.append(attrs)
            else:
                metadata_list.append({})
    return pd.DataFrame(metadata_list)


def load_metadata_with_caching(
    h5_path: str, force_recompute: bool = False
) -> pd.DataFrame:
    cache_path = _get_metadata_cache_path(h5_path)
    if not force_recompute and os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    metadata_df = load_metadata_from_h5(h5_path)
    try:
        with open(cache_path, "wb") as f:
            pickle.dump(metadata_df, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass
    return metadata_df


# ================================================================================================
# DATA LOADING
# ================================================================================================


def load_h5_data(
    h5_path: str,
    response_column: str,
    label_mapping: Dict[str, int],
) -> Tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Load features, metadata, and labels. Returns (features, metadata_df, labels)."""
    with h5py.File(h5_path, "r") as f:
        features = np.array(f["features"][:], dtype=np.float32)
    metadata_df = load_metadata_with_caching(h5_path)
    if len(metadata_df) != features.shape[0]:
        raise ValueError(
            f"Metadata row count ({len(metadata_df)}) must match feature count ({features.shape[0]}). "
            "Metadata and features must be built with identical sample order."
        )
    if response_column not in metadata_df.columns:
        raise ValueError(f"Column '{response_column}' not found in metadata")
    metadata_df["label"] = metadata_df[response_column].map(label_mapping)
    labels = metadata_df["label"].values.astype(np.int64)
    return features, metadata_df, labels


def get_patch_id(meta_row: pd.Series, idx: int) -> str:
    """Form patch_id from case_id, frame_key, patch_key if available else sample_{idx}."""
    case = meta_row.get("case_id", "") or ""
    frame = meta_row.get("frame_key", "") or ""
    patch = meta_row.get("patch_key", "") or ""
    comp = f"{case}_{frame}_{patch}".strip("_")
    return comp if comp else f"sample_{idx}"


# ================================================================================================
# MAIN LOOCV LOOP
# ================================================================================================


def run_loocv(config: Config) -> None:
    print("=" * 80)
    print("UNI Linear Probe - Leave-One-Patient-Out (LOOCV)")
    print("=" * 80)
    print("Logistic regression: UNI (class_weight=balanced)")
    print(f"H5 path: {config.h5_path}")
    print(f"Output dir: {config.output_dir}")
    print(f"C=(feat_dim*n_classes)/100 (UNI formula), max_iter={config.max_iter}, class_weight=balanced")
    print()

    os.makedirs(config.output_dir, exist_ok=True)

    features, metadata_df, labels = load_h5_data(
        config.h5_path, config.response_column, config.label_mapping
    )
    groups = metadata_df["case_id"].astype(str).values
    unique_patients = np.unique(groups)
    n_patients = len(unique_patients)

    print(f"Loaded {len(features)} patches from {n_patients} patients")
    print(f"Feature dim: {features.shape[1]}")
    print(f"Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    print()

    logo = LeaveOneGroupOut()
    fold_splits = list(logo.split(features, labels, groups=groups))
    all_fold_metrics: List[Dict] = []
    all_fold_train_metrics: List[Dict] = []
    all_fold_results: List[pd.DataFrame] = []

    for fold_idx, (train_idx, test_idx) in enumerate(fold_splits):
        test_patient = np.unique(groups[test_idx])[0]
        print(f"\n{'='*80}")
        print(f"FOLD {fold_idx + 1}/{len(fold_splits)} - Held-out patient: {test_patient}")
        print("=" * 80)

        X_train = torch.from_numpy(features[train_idx]).float()
        y_train = torch.from_numpy(labels[train_idx]).long()
        X_test = torch.from_numpy(features[test_idx]).float()
        y_test = labels[test_idx]

        if len(np.unique(y_train)) < 2:
            print(f"  Skipping fold {fold_idx + 1}: train set has only one class")
            # Skipped folds do not add to all_fold_results; global AUC is over non-skipped patients only
            continue

        # C (cost) as per UNI linear_probe.py: cost = (feat_dim * num_classes) / 100
        # https://github.com/mahmoodlab/UNI/blob/main/uni/downstream/eval_patch_features/linear_probe.py
        if config.C is not None:
            C = config.C
        else:
            num_classes_train = len(set(y_train.cpu().numpy()))
            C = (X_train.shape[1] * num_classes_train) / 100

        # Optional wandb (wrapped in try/except so offline/unauthenticated does not crash)
        wandb_ok = False
        if config.use_wandb:
            try:
                import wandb
                wandb.init(
                    project=config.wandb_project,
                    name=f"fold_{fold_idx + 1:02d}_patient_{test_patient}",
                    config={
                        "h5_path": config.h5_path,
                        "C": C,
                        "C_source": "UNI_formula" if config.C is None else "override",
                        "max_iter": config.max_iter,
                        "fold_index": fold_idx + 1,
                        "held_out_patient": test_patient,
                        "seed": SEED,
                        "class_weight": "balanced",
                    },
                    tags=["linear_probe", "UNI", "LOOCV"],
                )
                wandb_ok = True
            except Exception:
                pass

        # Train UNI logistic regression (C from UNI formula)
        clf = UNILogisticRegression(
            C=C,
            max_iter=config.max_iter,
            verbose=False,
            random_state=SEED,
            class_weight="balanced",
        )
        clf.fit(X_train, y_train)

        # Predict
        with torch.no_grad():
            probs = clf.predict_proba(X_test).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        # Build results DataFrame: patient_id, patch_id, correct_label, probability_of_label,
        # prob_class_1 (for patch-level AUC), prediction
        rows = []
        for i, global_idx in enumerate(test_idx):
            meta_row = metadata_df.iloc[global_idx]
            label = int(y_test[i])
            prob_of_label = float(probs[i, label])
            prob_class_1 = float(probs[i, 1])
            pred = int(preds[i])
            patch_id = get_patch_id(meta_row, global_idx)
            patient_id = str(meta_row["case_id"])
            rows.append(
                {
                    "patient_id": patient_id,
                    "patch_id": patch_id,
                    "correct_label": label,
                    "probability_of_label": prob_of_label,
                    "prob_class_1": prob_class_1,
                    "prediction": pred,
                }
            )

        results_df = pd.DataFrame(rows)
        results_df["fold_index"] = fold_idx + 1
        results_df["held_out_patient"] = test_patient

        # Save test CSV
        csv_path = os.path.join(
            config.output_dir, f"fold_{fold_idx + 1:02d}_patient_{test_patient}.csv"
        )
        results_df.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path}")
        all_fold_results.append(results_df)

        # Train predictions for per-fold train metrics and overfitting check
        with torch.no_grad():
            probs_train = clf.predict_proba(X_train).cpu().numpy()
        preds_train = np.argmax(probs_train, axis=1)
        train_rows = []
        for i, global_idx in enumerate(train_idx):
            meta_row = metadata_df.iloc[global_idx]
            label = int(y_train[i].item())
            prob_class_1 = float(probs_train[i, 1])
            pred = int(preds_train[i])
            patch_id = get_patch_id(meta_row, global_idx)
            patient_id = str(meta_row["case_id"])
            train_rows.append({
                "patient_id": patient_id,
                "patch_id": patch_id,
                "correct_label": label,
                "prob_class_1": prob_class_1,
                "prediction": pred,
            })
        train_df = pd.DataFrame(train_rows)
        train_csv_path = os.path.join(config.output_dir, f"fold_{fold_idx + 1:02d}_train.csv")
        train_df.to_csv(train_csv_path, index=False)
        print(f"  Saved: {train_csv_path}")

        # Compute per-fold train metrics (AUC, F1, Precision, Recall, Accuracy)
        y_train_np = y_train.cpu().numpy()
        acc_train = float(accuracy_score(y_train_np, preds_train))
        f1_train = float(f1_score(y_train_np, preds_train, zero_division=0))
        prec_train = float(precision_score(y_train_np, preds_train, zero_division=0))
        rec_train = float(recall_score(y_train_np, preds_train, zero_division=0))
        auc_train: Optional[float] = None
        if len(np.unique(y_train_np)) >= 2:
            auc_train = float(roc_auc_score(y_train_np, probs_train[:, 1]))

        fold_train_metrics = {
            "fold": fold_idx + 1,
            "held_out_patient": test_patient,
            "accuracy": round(acc_train, 6),
            "f1": round(f1_train, 6),
            "precision": round(prec_train, 6),
            "recall": round(rec_train, 6),
            "auc": round(auc_train, 6) if auc_train is not None else None,
            "n_train_patches": len(train_idx),
        }
        train_metrics_path = os.path.join(
            config.output_dir, f"fold_{fold_idx + 1:02d}_train_metrics.json"
        )
        with open(train_metrics_path, "w") as f:
            json.dump(fold_train_metrics, f, indent=2)
        print(f"  Saved: {train_metrics_path}")
        all_fold_train_metrics.append(fold_train_metrics)

        # Compute fold metrics (AUC undefined per fold: one patient = one class in LOOCV)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, zero_division=0)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)

        print(f"  Accuracy: {acc:.4f}, F1: {f1:.4f}")

        # Save per-fold metrics (auc omitted: undefined per fold in LOOCV)
        fold_metrics = {
            "fold": fold_idx + 1,
            "held_out_patient": test_patient,
            "accuracy": acc,
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "n_test_patches": len(test_idx),
        }
        metrics_path = os.path.join(
            config.output_dir, f"fold_{fold_idx + 1:02d}_patient_{test_patient}_metrics.json"
        )
        with open(metrics_path, "w") as f:
            json.dump(fold_metrics, f, indent=2)
        print(f"  Saved: {metrics_path}")
        all_fold_metrics.append(fold_metrics)

        # Save model
        model_path = os.path.join(
            config.output_dir, f"fold_{fold_idx + 1:02d}_patient_{test_patient}_model.pkl"
        )
        with open(model_path, "wb") as f:
            pickle.dump(clf, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved: {model_path}")

        # Log to wandb (only if init succeeded)
        if wandb_ok:
            try:
                import wandb
                wandb.log(
                    {
                        "fold/accuracy": acc,
                        "fold/f1": f1,
                        "fold/precision": prec,
                        "fold/recall": rec,
                    }
                )
                wandb.log({"predictions": wandb.Table(dataframe=results_df)})
                wandb.run.summary.update(
                    {
                        "accuracy": acc,
                        "f1": f1,
                        "precision": prec,
                        "recall": rec,
                        "predictions_file": csv_path,
                    }
                )
                wandb.finish()
            except Exception:
                pass

    # Save final metrics across all runs
    if all_fold_metrics:
        metrics_df = pd.DataFrame(all_fold_metrics)
        metrics_df.to_csv(
            os.path.join(config.output_dir, "per_fold_metrics.csv"),
            index=False,
        )
        print(f"\nSaved: {os.path.join(config.output_dir, 'per_fold_metrics.csv')}")

        # Pool all held-out predictions; compute ALL final metrics from pooled data
        # (AUC undefined per-fold in LOOCV; for consistency, acc/f1/prec/rec also pooled)
        all_results_df = pd.concat(all_fold_results, ignore_index=True)
        y_true = all_results_df["correct_label"].values
        y_pred = all_results_df["prediction"].values

        acc_pooled = float(accuracy_score(y_true, y_pred))
        f1_pooled = float(f1_score(y_true, y_pred, zero_division=0))
        prec_pooled = float(precision_score(y_true, y_pred, zero_division=0))
        rec_pooled = float(recall_score(y_true, y_pred, zero_division=0))

        auc_patch: Optional[float]
        if len(np.unique(y_true)) >= 2:
            auc_patch = float(roc_auc_score(y_true, all_results_df["prob_class_1"].values))
        else:
            auc_patch = None  # undefined when only one class

        all_results_path = os.path.join(config.output_dir, "all_results.csv")
        all_results_df.to_csv(all_results_path, index=False)
        print(f"Saved: {all_results_path}")

        # Save pooled test metrics (all held-out patients at patch level)
        overall_test_pooled = {
            "accuracy": round(acc_pooled, 6),
            "f1": round(f1_pooled, 6),
            "precision": round(prec_pooled, 6),
            "recall": round(rec_pooled, 6),
            "auc": round(auc_patch, 6) if auc_patch is not None else None,
            "n_test_patches": len(all_results_df),
        }
        overall_test_pooled_path = os.path.join(
            config.output_dir, "overall_metrics_test_pooled.json"
        )
        with open(overall_test_pooled_path, "w") as f:
            json.dump(overall_test_pooled, f, indent=2)
        print(f"Saved: {overall_test_pooled_path}")

        # Overall train metrics (mean and std across folds)
        if all_fold_train_metrics:
            train_metrics_df = pd.DataFrame(all_fold_train_metrics)
            train_numeric = ["accuracy", "f1", "precision", "recall"]
            train_mean = train_metrics_df[train_numeric].mean().to_dict()
            train_std = train_metrics_df[train_numeric].std().fillna(0).to_dict()
            train_mean = {k: round(v, 6) for k, v in train_mean.items()}
            train_std = {k: round(v, 6) for k, v in train_std.items()}

            # AUC: mean/std only over folds where AUC is defined
            auc_vals = [m["auc"] for m in all_fold_train_metrics if m["auc"] is not None]
            if auc_vals:
                auc_mean = round(float(np.mean(auc_vals)), 6)
                auc_std = round(float(np.std(auc_vals)), 6)
            else:
                auc_mean = None
                auc_std = 0.0

            overall_train = {
                "mean": {**train_mean, "auc": auc_mean},
                "std": {**train_std, "auc": auc_std},
                "n_folds": len(all_fold_train_metrics),
            }
            overall_train_path = os.path.join(
                config.output_dir, "overall_metrics_train.json"
            )
            with open(overall_train_path, "w") as f:
                json.dump(overall_train, f, indent=2)
            print(f"Saved: {overall_train_path}")

        # summary: all metrics from pooled held-out predictions (no std for single pooled computation)
        numeric_cols = ["accuracy", "f1", "precision", "recall", "auc_patch"]
        summary = {
            "mean": {
                "accuracy": round(acc_pooled, 6),
                "f1": round(f1_pooled, 6),
                "precision": round(prec_pooled, 6),
                "recall": round(rec_pooled, 6),
                "auc_patch": round(auc_patch, 6) if auc_patch is not None else None,
            },
            "std": {m: 0.0 for m in numeric_cols},
        }

        # per_fold_summary: mean ± std of per-fold patch metrics (for reference)
        per_fold_numeric = ["accuracy", "f1", "precision", "recall"]
        per_fold_summary = {
            "mean": metrics_df[per_fold_numeric].mean().to_dict(),
            "std": metrics_df[per_fold_numeric].std().fillna(0).to_dict(),
        }

        final_path = os.path.join(config.output_dir, "final_metrics.json")
        with open(final_path, "w") as f:
            json.dump(
                {
                    "n_folds": len(all_fold_metrics),
                    "per_fold_metrics": all_fold_metrics,
                    "summary": summary,
                    "per_fold_summary": {
                        k: {m: round(v, 6) if isinstance(v, (int, float)) else v for m, v in per_fold_summary[k].items()}
                        for k in ("mean", "std")
                    },
                },
                f,
                indent=2,
            )
        print(f"Saved: {final_path}")
        print("\nFinal metrics (pooled held-out patches):")
        for m in ["accuracy", "f1", "precision", "recall", "auc_patch"]:
            v = summary["mean"][m]
            print(f"  {m}: {v:.4f}" if v is not None else f"  {m}: N/A (undefined)")
        print("\nPer-fold summary (mean ± std across folds, for reference):")
        for m in per_fold_numeric:
            print(f"  {m}: {per_fold_summary['mean'][m]:.4f} ± {per_fold_summary['std'][m]:.4f}")

    print("\n" + "=" * 80)
    print("LOOCV complete")
    print("=" * 80)


# ================================================================================================
# CLI
# ================================================================================================


def main(cfg: Config) -> None:
    if not os.path.exists(cfg.h5_path):
        raise FileNotFoundError(f"H5 file not found: {cfg.h5_path}")
    run_loocv(cfg)


if __name__ == "__main__":
    cfg_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (
        Path(__file__).resolve().parent.parent / "configs" / "linear_probe_uni_loocv.yaml"
    )
    main(load_dataclass_yaml(cfg_path, Config))
