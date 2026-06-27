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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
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

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(4)
print(f"Using {torch.get_num_threads()} threads")

# ================================================================================================
# MLP MODEL
# ================================================================================================


class MLPClassifier(nn.Module):
    """Two-layer MLP: input → Linear → SiLU → Dropout → output."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        return self.fc2(x)


# ================================================================================================
# CONFIGURATION
# ================================================================================================


@dataclass
class Config:
    h5_path: str = ""
    output_dir: str = "Results/mlp_classifier_loocv_results"
    experiment_name: str = ""
    response_column: str = "clinical_response"
    label_mapping: Dict[str, int] = field(default_factory=lambda: {"responder": 0, "non-responder": 1})
    batch_size: int = 32
    epochs: int = 20
    lr: float = 0.0001
    weight_decay: float = 1e-3
    hidden_dim: int = 64
    dropout: float = 0.1
    wandb_project: str = "MLP-Classifier-LOOCV"
    use_wandb: bool = True

    def __post_init__(self):
        if self.experiment_name:
            self.output_dir = os.path.join(self.output_dir, self.experiment_name)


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


def _compute_class_weights(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    """Balanced class weights: n_samples / (n_classes * count per class)."""
    counts = np.bincount(labels)
    n_samples = len(labels)
    n_classes = len(counts)
    weights = n_samples / (n_classes * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32, device=device)


# ================================================================================================
# TRAINING
# ================================================================================================


def train_one_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: Config,
    device: torch.device,
    input_dim: int,
    num_classes: int,
    wandb_run=None,
) -> MLPClassifier:
    """Train MLP for config.epochs with AdamW + OneCycleLR. Returns final-epoch model."""
    dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long(),
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )

    model = MLPClassifier(
        input_dim=input_dim,
        hidden_dim=config.hidden_dim,
        num_classes=num_classes,
        dropout=config.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=_compute_class_weights(y_train, device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    steps_per_epoch = len(loader)
    total_steps = config.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.lr,
        total_steps=total_steps,
    )

    model.train()
    for epoch in range(config.epochs):
        epoch_loss = 0.0
        all_preds, all_labels, all_probs = [], [], []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()
            with torch.no_grad():
                probs = torch.softmax(logits, dim=1)
                all_preds.append(torch.argmax(probs, dim=1).cpu().numpy())
                all_labels.append(yb.cpu().numpy())
                all_probs.append(probs[:, 1].cpu().numpy())
        epoch_loss /= len(loader)
        current_lr = scheduler.get_last_lr()[0]
        if wandb_run is not None:
            all_preds_np = np.concatenate(all_preds)
            all_labels_np = np.concatenate(all_labels)
            all_probs_np = np.concatenate(all_probs)
            from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
            epoch_acc = float(accuracy_score(all_labels_np, all_preds_np))
            epoch_f1 = float(f1_score(all_labels_np, all_preds_np, zero_division=0))
            epoch_prec = float(precision_score(all_labels_np, all_preds_np, zero_division=0))
            epoch_rec = float(recall_score(all_labels_np, all_preds_np, zero_division=0))
            epoch_auc = float(roc_auc_score(all_labels_np, all_probs_np)) if len(np.unique(all_labels_np)) >= 2 else None
            log_dict = {
                "train/loss": epoch_loss,
                "train/lr": current_lr,
                "train/accuracy": epoch_acc,
                "train/f1": epoch_f1,
                "train/precision": epoch_prec,
                "train/recall": epoch_rec,
                "epoch": epoch + 1,
            }
            if epoch_auc is not None:
                log_dict["train/auc"] = epoch_auc
            wandb_run.log(log_dict)

    return model


def predict_proba(model: MLPClassifier, X: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    """Predict class probabilities."""
    model.eval()
    probs_list = []
    dataset = TensorDataset(torch.from_numpy(X).float())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1)
            probs_list.append(probs.cpu().numpy())
    return np.vstack(probs_list)


# ================================================================================================
# MAIN LOOCV LOOP
# ================================================================================================


def run_loocv(config: Config) -> None:
    print("=" * 80)
    print("MLP Classifier - Leave-One-Patient-Out (LOOCV)")
    print("=" * 80)
    print("Two-layer MLP (SiLU, 50%% dropout), AdamW + OneCycleLR, 32 epochs, class-weighted CE")
    print(f"H5 path: {config.h5_path}")
    print(f"Output dir: {config.output_dir}")
    print(f"Batch size: {config.batch_size}, epochs: {config.epochs}")
    print("LOOCV split at patient level (no patch from same patient in train and test)")
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(config.output_dir, exist_ok=True)

    features, metadata_df, labels = load_h5_data(
        config.h5_path, config.response_column, config.label_mapping
    )
    groups = metadata_df["case_id"].astype(str).values
    unique_patients = np.unique(groups)
    n_patients = len(unique_patients)

    print(f"Loaded {len(features)} patches from {n_patients} patients")
    input_dim = features.shape[1]
    print(f"Feature dim (input_dim): {input_dim}")
    print(f"Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    num_classes = len(np.unique(labels))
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

        X_train = features[train_idx].astype(np.float32)
        y_train = labels[train_idx]
        X_test = features[test_idx].astype(np.float32)
        y_test = labels[test_idx]

        if len(np.unique(y_train)) < 2:
            print(f"  Skipping fold {fold_idx + 1}: train set has only one class")
            continue

        wandb_run = None
        if config.use_wandb:
            try:
                import wandb
                wandb_run = wandb.init(
                    project=config.wandb_project,
                    name=f"fold_{fold_idx + 1:02d}_patient_{test_patient}",
                    config={
                        "h5_path": config.h5_path,
                        "fold_index": fold_idx + 1,
                        "held_out_patient": test_patient,
                        "seed": SEED,
                        "epochs": config.epochs,
                        "batch_size": config.batch_size,
                        "lr": config.lr,
                        "weight_decay": config.weight_decay,
                        "hidden_dim": config.hidden_dim,
                        "dropout": config.dropout,
                    },
                    tags=["MLP", "LOOCV"],
                )
            except ImportError:
                wandb_run = None

        model = train_one_fold(
            X_train, y_train, config, device, input_dim, num_classes, wandb_run=wandb_run
        )

        probs = predict_proba(model, X_test, device, config.batch_size)
        preds = np.argmax(probs, axis=1)

        rows = []
        for i, global_idx in enumerate(test_idx):
            meta_row = metadata_df.iloc[global_idx]
            label = int(y_test[i])
            prob_of_label = float(probs[i, label])
            prob_class_1 = float(probs[i, 1])
            pred = int(preds[i])
            patch_id = get_patch_id(meta_row, global_idx)
            patient_id = str(meta_row["case_id"])
            rows.append({
                "patient_id": patient_id,
                "patch_id": patch_id,
                "correct_label": label,
                "probability_of_label": prob_of_label,
                "prob_class_1": prob_class_1,
                "prediction": pred,
            })

        results_df = pd.DataFrame(rows)
        results_df["fold_index"] = fold_idx + 1
        results_df["held_out_patient"] = test_patient

        csv_path = os.path.join(
            config.output_dir, f"fold_{fold_idx + 1:02d}_patient_{test_patient}.csv"
        )
        results_df.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path}")
        all_fold_results.append(results_df)

        probs_train = predict_proba(model, X_train, device, config.batch_size)
        preds_train = np.argmax(probs_train, axis=1)
        train_rows = []
        for i, global_idx in enumerate(train_idx):
            meta_row = metadata_df.iloc[global_idx]
            label = int(y_train[i])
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

        acc_train = float(accuracy_score(y_train, preds_train))
        f1_train = float(f1_score(y_train, preds_train, zero_division=0))
        prec_train = float(precision_score(y_train, preds_train, zero_division=0))
        rec_train = float(recall_score(y_train, preds_train, zero_division=0))
        auc_train: Optional[float] = None
        if len(np.unique(y_train)) >= 2:
            auc_train = float(roc_auc_score(y_train, probs_train[:, 1]))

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

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, zero_division=0)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)

        print(f"  Accuracy: {acc:.4f}, F1: {f1:.4f}")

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

        model_path = os.path.join(
            config.output_dir, f"fold_{fold_idx + 1:02d}_patient_{test_patient}_model.pt"
        )
        ckpt = {
            "state_dict": model.state_dict(),
            "input_dim": input_dim,
            "hidden_dim": config.hidden_dim,
            "num_classes": num_classes,
            "dropout": config.dropout,
        }
        torch.save(ckpt, model_path)
        print(f"  Saved: {model_path}")

        if wandb_run is not None:
            try:
                import wandb
                wandb_run.log({
                    "fold/accuracy": acc,
                    "fold/f1": f1,
                    "fold/precision": prec,
                    "fold/recall": rec,
                    "fold/accuracy_train": acc_train,
                    "fold/f1_train": f1_train,
                    "fold/precision_train": prec_train,
                    "fold/recall_train": rec_train,
                })
                wandb_run.log({"predictions": wandb.Table(dataframe=results_df)})
                wandb_run.summary.update({
                    "accuracy": acc,
                    "f1": f1,
                    "precision": prec,
                    "recall": rec,
                    "predictions_file": csv_path,
                })
                wandb_run.finish()
            except ImportError:
                pass

    if all_fold_metrics:
        metrics_df = pd.DataFrame(all_fold_metrics)
        metrics_df.to_csv(
            os.path.join(config.output_dir, "per_fold_metrics.csv"),
            index=False,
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
            auc_patch = float(roc_auc_score(y_true, all_results_df["prob_class_1"].values))
            if auc_patch < 0.5:
                print(
                    f"\n  NOTE: AUC={auc_patch:.4f} < 0.5. The model's P(non-responder) scores "
                    "are higher for actual responders than non-responders."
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
            overall_train_path = os.path.join(
                config.output_dir, "overall_metrics_train.json"
            )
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
        Path(__file__).resolve().parent.parent / "configs" / "mlp_classifier_loocv.yaml"
    )
    main(load_dataclass_yaml(cfg_path, Config))
