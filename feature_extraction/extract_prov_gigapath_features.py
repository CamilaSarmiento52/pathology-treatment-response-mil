import os
import json
import h5py
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.yaml_dataclass import load_dataclass_yaml
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
import torchvision.transforms.functional as TF

# Optional imports
try:
    from rich.progress import track
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False

try:
    import timm
except ImportError as e:
    raise ImportError(
        "timm>=1.0.3 is required. Install with: pip install timm>=1.0.3"
    ) from e

try:
    from huggingface_hub import login
except ImportError as e:
    raise ImportError(
        "huggingface_hub is required for model auth. Install with: pip install huggingface_hub"
    ) from e

if "HF_TOKEN" not in os.environ:
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _candidate_paths = [
        os.path.join(_script_dir, ".hf_token"),
        os.path.join(_script_dir, "..", ".hf_token"),
    ]
    _found = False
    for _token_path in _candidate_paths:
        if os.path.isfile(_token_path):
            with open(_token_path, "r") as _f:
                os.environ["HF_TOKEN"] = _f.read().strip()
            _found = True
            break
    if not _found:
        raise EnvironmentError(
            "Please set the HF_TOKEN environment variable or place a .hf_token file "
            "next to this script or in the parent directory"
        )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ================================================================================================
# CONFIGURATION
# ================================================================================================


@dataclass
class Config:
    """Configuration for Prov-GigaPath feature extraction."""

    # Paths
    metadata_path: str = "/path/to/your/patches/metadata.json"  # <-- set via YAML config
    output_dir: str = "extracted_features_gigapath"

    # Model
    model_name: str = "hf_hub:prov-gigapath/prov-gigapath"
    feature_dim: int = 1536
    batch_size: int = 32
    num_workers: int = 4

    # Data filtering
    csv_path: Optional[str] = None
    sep_csv: str = ";"
    stain: str = "H&E"
    case_ids: Optional[List[str]] = None
    max_samples: Optional[int] = None

    # Storage (features saved to HDF5 .h5 files)
    experiment_name: str = "prov_gigapath_extraction_256_False_resize_crop"

    # Device
    device: str = "auto"
    use_mixed_precision: bool = True

    def __post_init__(self):
        output_dir = Path(self.output_dir).expanduser()
        self.output_dir = str(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)

        if self.metadata_path:
            metadata_path = Path(self.metadata_path).expanduser()
            self.metadata_path = str(metadata_path)
            self.dataset_dir = str(metadata_path.parent)
        else:
            self.dataset_dir = ""

        if self.device == "auto":
            self.device = self._get_best_device()

    def _get_best_device(self) -> str:
        if torch.cuda.is_available():
            if HAS_PYNVML:
                try:
                    pynvml.nvmlInit()
                    best_gpu = 0
                    max_free = 0
                    for i in range(torch.cuda.device_count()):
                        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                        if mem_info.free > max_free:
                            max_free = mem_info.free
                            best_gpu = i
                    pynvml.nvmlShutdown()
                    return f"cuda:{best_gpu}"
                except Exception:
                    pass
            return "cuda:0"
        return "cpu"

    def to_dict(self) -> Dict:
        return asdict(self)

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# ================================================================================================
# TRANSFORMS (Prov-GigaPath standard)
# ================================================================================================


def get_prov_gigapath_transforms() -> transforms.Compose:
    """
    Prov-GigaPath standard preprocessing: Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize.
    """
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


# ================================================================================================
# TILE ENCODER
# ================================================================================================


class ProvGigaPathTileEncoder(nn.Module):
    """
    Prov-GigaPath tile encoder for 1536-dim patch embeddings.
    Uses timm to load the model; the default forward() returns embeddings directly
    (foundation model, not a classifier with logits).
    """

    def __init__(
        self,
        model_name: str = "hf_hub:prov-gigapath/prov-gigapath",
        feature_dim: int = 1536,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        logger.info(f"Loading Prov-GigaPath from: {model_name}")
        self.model = self._load_model(model_name)
        for p in self.model.parameters():
            p.requires_grad = False
        self.eval()
        logger.info("Prov-GigaPath tile encoder loaded and frozen")

    def _load_model(self, model_name: str):
        login(token=os.environ["HF_TOKEN"])
        try:
            return timm.create_model(model_name, pretrained=True)
        except Exception as e:
            logger.error(f"Model load failed: {e}")
            raise RuntimeError(
                "Failed to load Prov-GigaPath. Ensure timm>=1.0.3 and HF_TOKEN is set."
            ) from e

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.model(x)
        if features.ndim > 2:
            features = torch.flatten(features, 1)
        return features.float()


# ================================================================================================
# DATASET
# ================================================================================================


def _flatten_metadata(raw: Dict) -> Dict[str, Dict]:
    """Flatten nested JSON: case -> frames -> patches to flat patch dict."""
    flattened = {}
    for case_key, case_data in raw.items():
        case_id = case_data.get("case_ide", case_data.get("case_id", "unknown"))
        for frame_key, frame_data in case_data.get("frames", {}).items():
            for patch_key, patch_data in frame_data.get("patches", {}).items():
                unique_key = f"{case_id}_{frame_key}_{patch_key}"
                coords = patch_data.get("patch_coordinates", [])
                patch_coords = {}
                if len(coords) >= 4:
                    patch_coords = {
                        "x": coords[0],
                        "y": coords[1],
                        "width": coords[2] - coords[0],
                        "height": coords[3] - coords[1],
                    }
                flattened[unique_key] = {
                    "case_id": str(case_id),
                    "image_path": patch_data.get("patch_path", ""),
                    "patch_coords": patch_coords,
                    "frame_key": frame_key,
                    "patch_key": patch_key,
                    "stain": case_data.get("stain", "H&E"),
                    "clinical_response": case_data.get("clinical_response", "unknown"),
                }
    return flattened


def _find_csv(csv_path: Optional[str], script_dir: Path, metadata_dir: Optional[Path] = None) -> Optional[str]:
    if not csv_path:
        return None
    candidates = [
        Path(csv_path).expanduser(),
        Path.cwd() / csv_path,
        script_dir.parent / Path(csv_path).name,
    ]
    if metadata_dir is not None:
        candidates.append(metadata_dir / Path(csv_path).name)
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return None


class ProvGigaPathDataset(Dataset):
    """Dataset for patches from hierarchical metadata JSON."""

    def __init__(self, config: Config):
        self.config = config
        self.transform = get_prov_gigapath_transforms()
        script_dir = Path(__file__).resolve().parent
        self.dataset_dir = Path(config.metadata_path).parent

        with open(config.metadata_path, "r") as f:
            self.raw_metadata = json.load(f)

        csv_path = _find_csv(config.csv_path, script_dir, self.dataset_dir)
        self.csv_data = None
        if csv_path:
            self.csv_data = pd.read_csv(csv_path, sep=config.sep_csv)
            logger.info(f"CSV loaded: {csv_path}")

        self.metadata = _flatten_metadata(self.raw_metadata)
        self._filter_data()
        logger.info(f"Dataset: {len(self.indices)} patches from {len(self.raw_metadata)} cases")

    def _filter_data(self):
        self.indices = list(self.metadata.keys())

        if self.csv_data is not None and "case_id" in self.csv_data.columns:
            if "stain" in self.csv_data.columns:
                valid = set(
                    self.csv_data[self.csv_data["stain"] == self.config.stain]["case_id"].astype(str)
                )
            else:
                valid = set(self.csv_data["case_id"].astype(str))
            self.indices = [
                i for i in self.indices
                if str(self.metadata[i].get("case_id")) in valid
            ]
            logger.info(f"After CSV filter: {len(self.indices)} patches")

        if self.config.case_ids is not None:
            case_ids_str = [str(c) for c in self.config.case_ids]
            self.indices = [
                i for i in self.indices
                if self.metadata[i].get("case_id") in case_ids_str
            ]
            logger.info(f"After case ID filter: {len(self.indices)} patches")

        if self.config.max_samples is not None:
            self.indices = self.indices[: self.config.max_samples]
            logger.info(f"After max_samples: {len(self.indices)} patches")

    def _resolve_path(self, image_path: str) -> str:
        p = Path(image_path).expanduser()
        if p.exists():
            return str(p)
        for cand in [
            self.dataset_dir / p,
            Path.cwd() / p,
            Path(__file__).resolve().parent.parent / p,
        ]:
            if cand.exists():
                return str(cand)
        return str(p)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        key = self.indices[idx]
        meta = self.metadata[key]
        path = self._resolve_path(meta["image_path"])
        if not os.path.exists(path):
            raise FileNotFoundError(f"Patch not found: {path}")
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        out_meta = {
            "index": key,
            "case_id": meta.get("case_id", "unknown"),
            "image_path": path,
            "original_image_path": meta["image_path"],
            "patch_coords": meta.get("patch_coords", {}),
            "frame_key": meta.get("frame_key", ""),
            "patch_key": meta.get("patch_key", ""),
            "stain": meta.get("stain", "H&E"),
            "clinical_response": meta.get("clinical_response", "unknown"),
        }
        return img, out_meta


# ================================================================================================
# FEATURE STORAGE
# ================================================================================================


class FeatureStorage:
    """Save features and metadata in HDF5 (.h5) files."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def save(
        self,
        features: np.ndarray,
        metadata: Optional[List[Dict]],
        filename: str,
    ) -> str:
        path = os.path.join(self.output_dir, f"{filename}.h5")
        with h5py.File(path, "w") as f:
            f.create_dataset("features", data=features, compression="gzip")
            if metadata:
                grp = f.create_group("metadata")
                for i, m in enumerate(metadata):
                    sg = grp.create_group(f"sample_{i}")
                    for k, v in m.items():
                        if isinstance(v, (str, int, float)):
                            sg.attrs[k] = v
                        elif isinstance(v, dict):
                            for sk, sv in v.items():
                                if isinstance(sv, (str, int, float)):
                                    sg.attrs[f"{k}_{sk}"] = sv
        logger.info(f"Saved HDF5: {path}")
        return path



# ================================================================================================
# PIPELINE
# ================================================================================================


class ProvGigaPathExtractionPipeline:
    """End-to-end Prov-GigaPath feature extraction pipeline."""

    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)

        logger.info(f"Initializing on {self.device}")
        self.model = ProvGigaPathTileEncoder(
            model_name=config.model_name,
            feature_dim=config.feature_dim,
        ).to(self.device)

        self.storage = FeatureStorage(config.output_dir)
        self.use_autocast = config.use_mixed_precision and self.device.type == "cuda"

    def extract_features(self) -> Tuple[np.ndarray, List[Dict]]:
        def collate_fn(batch):
            imgs = torch.stack([b[0] for b in batch])
            metas = [b[1] for b in batch]
            return imgs, metas

        dataset = ProvGigaPathDataset(self.config)
        if len(dataset) == 0:
            logger.warning("No samples after filtering")
            return np.empty((0, self.config.feature_dim), dtype=np.float32), []

        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
            collate_fn=collate_fn,
        )

        all_features = []
        all_metadata = []
        iterator = track(loader, description="Extracting") if HAS_RICH else loader

        with torch.no_grad():
            for imgs, metas in iterator:
                imgs = imgs.to(self.device)
                if self.use_autocast:
                    with torch.cuda.amp.autocast():
                        feats = self.model(imgs)
                else:
                    feats = self.model(imgs)
                all_features.append(feats.cpu().float().numpy())
                all_metadata.extend(metas)

        features = np.concatenate(all_features, axis=0)
        logger.info(f"Extracted features shape: {features.shape}")
        return features, all_metadata

    def run(self) -> str:
        logger.info("=" * 60)
        logger.info("PROV-GIGAPATH FEATURE EXTRACTION")
        logger.info(f"Experiment: {self.config.experiment_name}")
        logger.info("=" * 60)

        config_path = os.path.join(
            self.config.output_dir,
            f"config_{self.config.experiment_name}.json",
        )
        self.config.save(config_path)

        features, metadata = self.extract_features()
        unique_cases = {m.get("case_id") for m in metadata}

        ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        filename = f"features_{self.config.experiment_name}_{ts}"
        output_path = self.storage.save(features, metadata, filename)

        summary = {
            "experiment_name": self.config.experiment_name,
            "timestamp": ts,
            "num_samples": features.shape[0],
            "num_unique_cases": len(unique_cases),
            "case_ids_processed": sorted(unique_cases),
            "feature_dim": features.shape[1] if features.ndim > 1 else 0,
            "output_path": output_path,
        }
        summary_path = os.path.join(
            self.config.output_dir,
            f"summary_{self.config.experiment_name}_{ts}.json",
        )
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Summary: {summary_path}")
        logger.info("=" * 60)
        logger.info("EXTRACTION COMPLETE")
        logger.info("=" * 60)
        return output_path


# ================================================================================================
# CLI
# ================================================================================================


def main(cfg: Config) -> None:
    if not cfg.metadata_path or not os.path.isfile(cfg.metadata_path):
        raise SystemExit(
            "Please provide a valid metadata_path in YAML to the hierarchical patch JSON"
        )

    logger.info("Config:")
    for k, v in cfg.to_dict().items():
        logger.info(f"  {k}: {v}")

    pipeline = ProvGigaPathExtractionPipeline(cfg)
    output_path = pipeline.run()
    logger.info(f"Features saved to: {output_path}")


if __name__ == "__main__":
    cfg_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (
        Path(__file__).resolve().parent.parent / "configs" / "extract_prov_gigapath_features.yaml"
    )
    main(load_dataclass_yaml(cfg_path, Config))
