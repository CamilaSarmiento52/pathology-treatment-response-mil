import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.yaml_dataclass import load_dataclass_yaml


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------


@dataclass
class Config:
    feature_path: str = ""
    output_dir: str = ""
    methods: List[str] = field(default_factory=lambda: ["mean", "max", "mean_max"])


# -----------------------------------------------------------------------------
# Helpers for H5 metadata
# -----------------------------------------------------------------------------


def _to_h5_friendly(value: Any) -> Any:
    """
    Convert a value to a type h5py accepts for attributes (str, int, float).

    h5py group/dataset attrs support only scalar strings, integers, and floats.
    """
    if value is None:
        return ""
    if isinstance(value, (np.integer, np.int64, np.int32)):
        return int(value)
    if isinstance(value, (np.floating, np.float64, np.float32)):
        return float(value)
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


# -----------------------------------------------------------------------------
# Load and group
# -----------------------------------------------------------------------------


def load_h5_features_and_metadata(h5_path: str) -> Tuple[np.ndarray, List[Dict], Dict]:
    """
    Load features array and metadata from a patch-level H5 file.

    Opens the H5 with h5py, reads the 'features' dataset as float32, builds
    a list of metadata dicts from metadata/sample_0 ... sample_{N-1} (decoding
    bytes to str), and copies root-level attributes.

    Args:
        h5_path: Path to the H5 file.

    Returns:
        features: np.ndarray of shape (N_patches, D).
        metadata_list: List of N dicts (one per patch) with keys such as
            case_id, clinical_response, stain, etc.
        root_attrs: Dict of root-level file attributes.
    """
    with h5py.File(h5_path, "r") as f:
        if "features" not in f:
            raise ValueError(f"H5 file does not contain 'features' dataset: {h5_path}")
        features = np.array(f["features"][:], dtype=np.float32)

        if "metadata" not in f:
            raise ValueError(f"H5 file does not contain 'metadata' group: {h5_path}")
        metadata_group = f["metadata"]
        num_samples = features.shape[0]
        metadata_list = []
        for i in range(num_samples):
            sample_key = f"sample_{i}"
            if sample_key in metadata_group:
                attrs = dict(metadata_group[sample_key].attrs)
                for k, v in attrs.items():
                    if isinstance(v, bytes):
                        attrs[k] = v.decode("utf-8")
                metadata_list.append(attrs)
            else:
                metadata_list.append({})

        root_attrs = dict(f.attrs)

    return features, metadata_list, root_attrs


def group_patches_by_case(
    features: np.ndarray, metadata_list: List[Dict]
) -> Tuple[List[Tuple[str, np.ndarray]], List[Dict]]:
    """
    Group patch indices by case_id and collect representative metadata per patient.

    Builds a DataFrame from metadata_list, groups by case_id, and returns
    (1) a list of (case_id, patch_indices) and (2) one representative metadata
    dict per patient (from the first patch of each case) so output H5 has
    case_id and clinical_response for downstream classifiers.

    Args:
        features: Feature matrix (N, D); used only for length check.
        metadata_list: List of metadata dicts, one per patch.

    Returns:
        case_groups: List of (case_id, indices) with indices into the feature matrix.
        patient_metadata_list: List of metadata dicts, one per patient (same order as case_groups).
    """
    df = pd.DataFrame(metadata_list)
    df["feature_idx"] = np.arange(len(metadata_list))

    case_groups: List[Tuple[str, np.ndarray]] = []
    patient_metadata_list: List[Dict] = []

    for case_id in df["case_id"].unique():
        patient_df = df[df["case_id"] == case_id]
        indices = patient_df["feature_idx"].values
        case_groups.append((str(case_id), indices))
        # Representative metadata: first patch of this case
        first_idx = int(patient_df["feature_idx"].iloc[0])
        patient_metadata_list.append(dict(metadata_list[first_idx]))

    return case_groups, patient_metadata_list


# -----------------------------------------------------------------------------
# Aggregation (MIL)
# -----------------------------------------------------------------------------


def aggregate(features: torch.Tensor, method: str) -> torch.Tensor:
    """
    Aggregate patch-level features for a single patient using the given MIL method.

    features is assumed to be the patch set for one patient; aggregation is
    over dim=0 (patch dimension).

    Args:
        features: Patch-level features of shape (N, D).

    Returns:
        Aggregated vector of shape (D,) for mean/max, or (2*D,) for mean_max.
    """
    if method == "mean":
        return features.mean(dim=0)
    if method == "max":
        return features.max(dim=0).values
    if method == "mean_max":
        mean_vec = features.mean(dim=0)
        max_vec = features.max(dim=0).values
        return torch.cat([mean_vec, max_vec], dim=0)
    raise ValueError(f"Unknown aggregation method: {method}. Use 'mean', 'max', or 'mean_max'.")


# -----------------------------------------------------------------------------
# Write output H5
# -----------------------------------------------------------------------------


def write_aggregated_h5(
    output_path: str,
    aggregated_features: np.ndarray,
    patient_metadata_list: List[Dict],
    root_attrs: Dict,
    aggregation_method: str,
    source_h5_path: str,
    original_feature_dim: int,
) -> None:
    """
    Write one patient-level H5 file with features and metadata in input structure.

    Creates 'features' dataset and 'metadata' group with sample_0 ... sample_{K-1}
    and root attributes including aggregation_method, source_h5, num_patients, feature_dim.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    n_patients = aggregated_features.shape[0]
    feature_dim = aggregated_features.shape[1]

    with h5py.File(output_path, "w") as f:
        f.create_dataset("features", data=aggregated_features.astype(np.float32), compression="gzip")
        metadata_group = f.create_group("metadata")
        for i, meta in enumerate(patient_metadata_list):
            sample_group = metadata_group.create_group(f"sample_{i}")
            for k, v in meta.items():
                try:
                    sample_group.attrs[k] = _to_h5_friendly(v)
                except (TypeError, ValueError):
                    sample_group.attrs[k] = str(v)

        for key, value in root_attrs.items():
            try:
                f.attrs[key] = _to_h5_friendly(value)
            except (TypeError, ValueError):
                f.attrs[key] = str(value)

        f.attrs["aggregation_method"] = aggregation_method
        f.attrs["source_h5"] = os.path.abspath(source_h5_path)
        f.attrs["num_patients"] = int(n_patients)
        f.attrs["feature_dim"] = int(feature_dim)
        f.attrs["patch_feature_dim"] = int(original_feature_dim)


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------


def run_aggregation(
    feature_path: str,
    output_dir: str,
    methods: List[str],
) -> None:
    """
    Aggregate patch-level H5 features per patient with each method, write to output_dir.

    feature_path can be a single .h5 file or a directory containing .h5 files.
    """
    feature_path = os.path.abspath(feature_path)
    output_dir = os.path.abspath(output_dir)

    if os.path.isfile(feature_path):
        if not feature_path.endswith(".h5"):
            raise ValueError(f"File is not an .h5 file: {feature_path}")
        h5_files = [Path(feature_path)]
    elif os.path.isdir(feature_path):
        h5_files = sorted(Path(feature_path).glob("*.h5"))
        if not h5_files:
            print(f"No .h5 files found in {feature_path}")
            return
    else:
        raise FileNotFoundError(f"Feature path not found: {feature_path}")

    print(f"Found {len(h5_files)} H5 file(s) to process")
    os.makedirs(output_dir, exist_ok=True)

    for h5_path in h5_files:
        h5_path = str(h5_path)
        input_stem = Path(h5_path).stem
        print(f"\n--- Processing: {h5_path} ---")

        try:
            features, metadata_list, root_attrs = load_h5_features_and_metadata(h5_path)
        except Exception as e:
            print(f"  Skipping (load error): {e}")
            continue

        n_patches, feature_dim = features.shape
        print(f"  Loaded patches: {n_patches}, feature dim: {feature_dim}")

        try:
            case_groups, patient_metadata_list = group_patches_by_case(features, metadata_list)
        except ValueError as e:
            print(f"  Skipping (group error): {e}")
            continue

        n_patients = len(case_groups)
        print(f"  Unique patients (case_id): {n_patients}")

        for method in methods:
            if method not in ("mean", "max", "mean_max"):
                print(f"  Skipping unknown method: {method}")
                continue

            aggregated_list = []
            for case_id, indices in case_groups:
                patch_feats = features[indices]
                patch_tensor = torch.from_numpy(patch_feats)
                agg_vec = aggregate(patch_tensor, method)
                aggregated_list.append(agg_vec.numpy())

            aggregated_matrix = np.stack(aggregated_list, axis=0).astype(np.float32)
            out_shape = aggregated_matrix.shape
            print(f"  Method '{method}': output shape {out_shape}")

            out_name = f"{input_stem}_mil_{method}.h5"
            out_path = os.path.join(output_dir, out_name)
            original_dim = feature_dim
            write_aggregated_h5(
                output_path=out_path,
                aggregated_features=aggregated_matrix,
                patient_metadata_list=patient_metadata_list,
                root_attrs=root_attrs,
                aggregation_method=method,
                source_h5_path=h5_path,
                original_feature_dim=original_dim,
            )
            print(f"  Saved: {out_path}")


def main(cfg: Config) -> None:
    invalid = set(cfg.methods) - {"mean", "max", "mean_max"}
    if invalid:
        raise ValueError(f"Invalid methods {invalid}; choices: mean, max, mean_max")

    print("=" * 60)
    print("MIL feature aggregation")
    print("=" * 60)
    print(f"Feature path: {cfg.feature_path}")
    print(f"Output dir:   {cfg.output_dir}")
    print(f"Methods:      {cfg.methods}")

    run_aggregation(
        feature_path=cfg.feature_path,
        output_dir=cfg.output_dir,
        methods=list(cfg.methods),
    )
    print("\nDone.")


if __name__ == "__main__":
    cfg_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (
        Path(__file__).resolve().parent.parent / "configs" / "mil_aggregation.yaml"
    )
    main(load_dataclass_yaml(cfg_path, Config))
