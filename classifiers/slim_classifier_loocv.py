import json
import os
import random
import hashlib
import sys
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.yaml_dataclass import load_dataclass_yaml

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from slim_gsgp.main_slim import slim
except ImportError as e:
    raise ImportError(
        "slim_gsgp is not installed. Run: pip install slim_gsgp"
    ) from e

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, desc="", **kwargs):
        return iterable


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ================================================================================================
# CONFIGURATION
# ================================================================================================


@dataclass
class Config:
    h5_path: str = ""
    output_dir: str = "Results/slim_classifier_loocv_results"
    response_column: str = "clinical_response"
    label_mapping: Dict[str, int] = field(
        default_factory=lambda: {"responder": 0, "non-responder": 1}
    )
    # PCA pre-processing (mandatory for GP tractability at 768–1024-dim)
    pca_components: int = 50
    use_scale: bool = True
    # SLIM hyperparameters
    slim_version: str = "SLIM+SIG2"
    pop_size: int = 100
    n_iter: int = 200
    p_inflate: float = 0.5
    ms_lower: float = 0.0
    ms_upper: float = 1.0
    init_depth: int = 6
    seed: int = 42
    # Logging
    wandb_project: str = "SLIM-Classifier-LOOCV"
    use_wandb: bool = True


# ================================================================================================
# METADATA LOADING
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
            f"Metadata row count ({len(metadata_df)}) must match feature count "
            f"({features.shape[0]}). Metadata and features must be built with "
            "identical sample order."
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
    print("SLIM-GSGP Classifier - Leave-One-Patient-Out (LOOCV)")
    print("=" * 80)
    print(f"SLIM version : {config.slim_version}")
    print(f"pop_size     : {config.pop_size}")
    print(f"n_iter       : {config.n_iter}")
    print(f"p_inflate    : {config.p_inflate}")
    print(f"pca_components: {config.pca_components}")
    print(f"H5 path      : {config.h5_path}")
    print(f"Output dir   : {config.output_dir}")
    print()

    os.makedirs(config.output_dir, exist_ok=True)

    features, metadata_df, labels = load_h5_data(
        config.h5_path, config.response_column, config.label_mapping
    )
    groups = metadata_df["case_id"].astype(str).values
    unique_patients = np.unique(groups)
    n_patients = len(unique_patients)

    print(f"Loaded {len(features)} patches from {n_patients} patients")
    print(f"Feature dim  : {features.shape[1]}  →  PCA → {config.pca_components}")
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

        X_train_raw = features[train_idx].astype(np.float64)
        y_train = labels[train_idx]
        X_test_raw = features[test_idx].astype(np.float64)
        y_test = labels[test_idx]

        if len(np.unique(y_train)) < 2:
            print(f"  Skipping fold {fold_idx + 1}: train set has only one class")
            continue

        # Pre-processing: StandardScaler → PCA, fit on train only to prevent leakage
        scaler = StandardScaler() if config.use_scale else None
        if scaler is not None:
            X_train_scaled = scaler.fit_transform(X_train_raw)
            X_test_scaled = scaler.transform(X_test_raw)
        else:
            X_train_scaled = X_train_raw
            X_test_scaled = X_test_raw

        n_components = min(config.pca_components, X_train_scaled.shape[0], X_train_scaled.shape[1])
        pca = PCA(n_components=n_components, random_state=SEED)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)

        print(f"  PCA variance explained: {pca.explained_variance_ratio_.sum():.3f} "
              f"({n_components} components)")

        # Convert to float32 torch tensors (SLIM requirement)
        X_tr_t = torch.tensor(X_train_pca, dtype=torch.float32)
        y_tr_t = torch.tensor(y_train.astype(np.float32), dtype=torch.float32)
        X_te_t = torch.tensor(X_test_pca, dtype=torch.float32)
        y_te_t = torch.tensor(y_test.astype(np.float32), dtype=torch.float32)

        print(f"  Running SLIM ({config.slim_version}), pop={config.pop_size}, "
              f"iter={config.n_iter} ...")

        slim_model = slim(
            X_train=X_tr_t,
            y_train=y_tr_t,
            X_test=X_te_t,
            y_test=y_te_t,
            dataset_name=f"fold_{fold_idx + 1:02d}_patient_{test_patient}",
            slim_version=config.slim_version,
            pop_size=config.pop_size,
            n_iter=config.n_iter,
            p_inflate=config.p_inflate,
            ms_lower=config.ms_lower,
            ms_upper=config.ms_upper,
            init_depth=config.init_depth,
            seed=config.seed,
            verbose=0,
            log_level=0,
        )

        # SLIM+SIG2 outputs are in (0,1); clip for safety and use as prob_class_1
        raw_test = slim_model.predict(X_te_t)
        if isinstance(raw_test, torch.Tensor):
            raw_test = raw_test.detach().numpy()
        prob_class_1_test = np.clip(raw_test.ravel(), 0.0, 1.0)
        preds = (prob_class_1_test >= 0.5).astype(int)

        # Build test results DataFrame
        rows = []
        for i, global_idx in enumerate(test_idx):
            meta_row = metadata_df.iloc[global_idx]
            label = int(y_test[i])
            prob_label = float(prob_class_1_test[i]) if label == 1 else float(1.0 - prob_class_1_test[i])
            rows.append(
                {
                    "patient_id": str(meta_row["case_id"]),
                    "patch_id": get_patch_id(meta_row, global_idx),
                    "correct_label": label,
                    "probability_of_label": prob_label,
                    "prob_class_1": float(prob_class_1_test[i]),
                    "prediction": int(preds[i]),
                }
            )

        results_df = pd.DataFrame(rows)
        results_df["fold_index"] = fold_idx + 1
        results_df["held_out_patient"] = test_patient

        csv_path = os.path.join(
            config.output_dir, f"fold_{fold_idx + 1:02d}_patient_{test_patient}.csv"
        )
        results_df.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path}")
        all_fold_results.append(results_df)

        # Train predictions for overfitting check
        raw_train = slim_model.predict(X_tr_t)
        if isinstance(raw_train, torch.Tensor):
            raw_train = raw_train.detach().numpy()
        prob_class_1_train = np.clip(raw_train.ravel(), 0.0, 1.0)
        preds_train = (prob_class_1_train >= 0.5).astype(int)

        train_rows = []
        for i, global_idx in enumerate(train_idx):
            meta_row = metadata_df.iloc[global_idx]
            train_rows.append(
                {
                    "patient_id": str(meta_row["case_id"]),
                    "patch_id": get_patch_id(meta_row, global_idx),
                    "correct_label": int(y_train[i]),
                    "prob_class_1": float(prob_class_1_train[i]),
                    "prediction": int(preds_train[i]),
                }
            )
        train_df = pd.DataFrame(train_rows)
        train_csv_path = os.path.join(config.output_dir, f"fold_{fold_idx + 1:02d}_train.csv")
        train_df.to_csv(train_csv_path, index=False)
        print(f"  Saved: {train_csv_path}")

        # Per-fold train metrics
        acc_train = float(accuracy_score(y_train, preds_train))
        f1_train = float(f1_score(y_train, preds_train, zero_division=0))
        prec_train = float(precision_score(y_train, preds_train, zero_division=0))
        rec_train = float(recall_score(y_train, preds_train, zero_division=0))
        auc_train: Optional[float] = None
        if len(np.unique(y_train)) >= 2:
            auc_train = float(roc_auc_score(y_train, prob_class_1_train))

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

        # Per-fold test metrics (AUC undefined per fold in LOOCV)
        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))

        print(f"  Accuracy: {acc:.4f}, F1: {f1:.4f}")

        fold_metrics = {
            "fold": fold_idx + 1,
            "held_out_patient": test_patient,
            "accuracy": acc,
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "n_test_patches": len(test_idx),
            "slim_version": config.slim_version,
            "pop_size": config.pop_size,
            "n_iter": config.n_iter,
            "pca_components": n_components,
        }
        metrics_path = os.path.join(
            config.output_dir,
            f"fold_{fold_idx + 1:02d}_patient_{test_patient}_metrics.json",
        )
        with open(metrics_path, "w") as f:
            json.dump(fold_metrics, f, indent=2)
        print(f"  Saved: {metrics_path}")
        all_fold_metrics.append(fold_metrics)

        # Save model artifacts (scaler + pca + slim model)
        model_obj = {"scaler": scaler, "pca": pca, "slim_model": slim_model}
        model_path = os.path.join(
            config.output_dir,
            f"fold_{fold_idx + 1:02d}_patient_{test_patient}_model.pkl",
        )
        with open(model_path, "wb") as f:
            pickle.dump(model_obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved: {model_path}")

        # Optional wandb logging
        if config.use_wandb:
            try:
                import wandb

                wandb.init(
                    project=config.wandb_project,
                    name=f"fold_{fold_idx + 1:02d}_patient_{test_patient}",
                    config={
                        "h5_path": config.h5_path,
                        "fold_index": fold_idx + 1,
                        "held_out_patient": test_patient,
                        "slim_version": config.slim_version,
                        "pop_size": config.pop_size,
                        "n_iter": config.n_iter,
                        "p_inflate": config.p_inflate,
                        "pca_components": n_components,
                        "seed": config.seed,
                    },
                    tags=["SLIM", "LOOCV"],
                )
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
            except ImportError:
                pass

    # ================================================================================================
    # AGGREGATE RESULTS
    # ================================================================================================

    if not all_fold_metrics:
        print("\nNo folds completed — check your data.")
        return

    metrics_df = pd.DataFrame(all_fold_metrics)
    metrics_df.to_csv(
        os.path.join(config.output_dir, "per_fold_metrics.csv"), index=False
    )
    print(f"\nSaved: {os.path.join(config.output_dir, 'per_fold_metrics.csv')}")

    all_results_df = pd.concat(all_fold_results, ignore_index=True)
    y_true = all_results_df["correct_label"].values
    y_pred = all_results_df["prediction"].values

    acc_pooled = float(accuracy_score(y_true, y_pred))
    f1_pooled = float(f1_score(y_true, y_pred, zero_division=0))
    prec_pooled = float(precision_score(y_true, y_pred, zero_division=0))
    rec_pooled = float(recall_score(y_true, y_pred, zero_division=0))

    auc_patch: Optional[float]
    if len(np.unique(y_true)) >= 2:
        y_score = all_results_df["prob_class_1"].values
        auc_patch = float(roc_auc_score(y_true, y_score))
        if auc_patch < 0.5:
            print(
                f"\n  NOTE: AUC={auc_patch:.4f} < 0.5. The model's P(non-responder) scores "
                "are higher for actual responders than non-responders, indicating poor "
                "calibration or near-chance discrimination."
            )
    else:
        auc_patch = None

    all_results_path = os.path.join(config.output_dir, "all_results.csv")
    all_results_df.to_csv(all_results_path, index=False)
    print(f"Saved: {all_results_path}")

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

    # Train metrics: mean ± std across folds
    if all_fold_train_metrics:
        train_metrics_df = pd.DataFrame(all_fold_train_metrics)
        train_numeric = ["accuracy", "f1", "precision", "recall"]
        train_mean = train_metrics_df[train_numeric].mean().to_dict()
        train_std = train_metrics_df[train_numeric].std().fillna(0).to_dict()
        train_mean = {k: round(v, 6) for k, v in train_mean.items()}
        train_std = {k: round(v, 6) for k, v in train_std.items()}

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
        overall_train_path = os.path.join(config.output_dir, "overall_metrics_train.json")
        with open(overall_train_path, "w") as f:
            json.dump(overall_train, f, indent=2)
        print(f"Saved: {overall_train_path}")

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
                    k: {
                        m: round(v, 6) if isinstance(v, (int, float)) else v
                        for m, v in per_fold_summary[k].items()
                    }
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
        print(
            f"  {m}: {per_fold_summary['mean'][m]:.4f} ± {per_fold_summary['std'][m]:.4f}"
        )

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
    cfg_path = (
        Path(sys.argv[1]).resolve()
        if len(sys.argv) > 1
        else (Path(__file__).resolve().parent.parent / "configs" / "slim_classifier_loocv.yaml")
    )
    main(load_dataclass_yaml(cfg_path, Config))
