import os
import re
import json
import h5py
import random
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Paths for default output and token lookup
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parent

# HF token setup (same pattern as extract_prov_gigapath_features)
if "HF_TOKEN" not in os.environ:
    _candidate_paths = [
        _script_dir / ".hf_token",
        _project_root / ".hf_token",
    ]
    _found = False
    for _token_path in _candidate_paths:
        if _token_path.is_file():
            os.environ["HF_TOKEN"] = _token_path.read_text().strip()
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
# HUGGINGFACE TOKEN LOGIN
# ================================================================================================

_hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
if _hf_token:
    try:
        from huggingface_hub import login
        login(token=_hf_token)
    except ImportError:
        logger.warning("huggingface_hub not installed; skipping login.")
else:
    logger.info("No HF token found. Using cached credentials or public access.")

# ================================================================================================
# OPTIONAL DEPENDENCY CHECKS
# ================================================================================================

try:
    from rich.progress import track
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    def track(iterable, description=""):  # type: ignore[misc]
        return iterable

try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False


# ================================================================================================
# GIGAPATH IMPORT (lazy – deferred to first use)
# ================================================================================================

_gigapath_module = None
_create_slide_encoder = None
HAS_GIGAPATH = None  # will be set on first call to _ensure_gigapath()


def _ensure_gigapath():
    """Lazily import gigapath on first use. Returns True if available."""
    global _gigapath_module, _create_slide_encoder, HAS_GIGAPATH
    if HAS_GIGAPATH is not None:
        return HAS_GIGAPATH
    try:
        import gigapath as _gp
        from gigapath.slide_encoder import create_model as _csm
        _gigapath_module = _gp
        _create_slide_encoder = _csm
        HAS_GIGAPATH = True
    except Exception as e:
        HAS_GIGAPATH = False
        logger.warning(
            f"gigapath package could not be imported: {type(e).__name__}: {e}. "
            f"If the package is installed but fails to load, check for NumPy "
            f"version incompatibilities (try: pip install 'numpy<2') or "
            f"torch/torchvision version mismatches."
        )
    return HAS_GIGAPATH


# ================================================================================================
# UTILITY FUNCTIONS
# ================================================================================================

def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_best_device() -> str:
    """Detect the best available device (GPU with most free memory, or CPU)."""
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
                return "cuda:0"
        return "cuda:0"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ================================================================================================
# GIGAPATH SLIDE ENCODER WRAPPER
# ================================================================================================

class GigaPathSlideEncoderWrapper(nn.Module):
    """
    Wrapper for GigaPath slide encoder that aggregates tile embeddings.

    The slide encoder uses a LongNet-based architecture to aggregate
    tile embeddings with attention, producing a single slide-level embedding.

    Input:
        - tile_embeddings: [1, N, 1536] - N tile embeddings from the tile encoder
        - coordinates: [1, N, 2] - (x, y) pixel coordinates of each tile

    Output:
        - slide_embedding: [1, output_dim] - Aggregated slide-level representation

    Note:
        Only 'gigapath_slide_enc12l768d' has official pretrained weights.
        Other architectures will be randomly initialized.
    """

    def __init__(
        self,
        model_name: str = "hf_hub:prov-gigapath/prov-gigapath",
        slide_encoder_arch: str = "gigapath_slide_enc12l768d",
        tile_feature_dim: int = 1536,
        tile_size: int = 256,
        patch_size: int = 256,
        global_pool: bool = True,
    ):
        super().__init__()

        if not _ensure_gigapath():
            raise ImportError(
                "gigapath package is required for the slide encoder but could "
                "not be imported. Check the WARNING log above for the exact "
                "error. Common causes: NumPy version mismatch (pip install "
                "'numpy<2') or torch/torchvision version mismatch."
            )

        self.tile_feature_dim = tile_feature_dim
        self.tile_size = tile_size
        self.patch_size = patch_size
        self.coord_scale = tile_size / patch_size
        self.global_pool = global_pool

        if self.coord_scale != 1.0:
            logger.info(
                f"Patch size ({patch_size}) differs from model tile_size "
                f"({tile_size}). Coordinates will be scaled by "
                f"{self.coord_scale:.4f} before positional encoding."
            )

        if not global_pool:
            logger.warning(
                "global_pool=False uses the CLS token, which was NOT trained "
                "during GigaPath slide-level pretraining. The official demo "
                "uses global_pool=True (mean-pooled patch embeddings). Only "
                "set global_pool=False if you know what you are doing."
            )

        if slide_encoder_arch != "gigapath_slide_enc12l768d":
            logger.warning(
                f"Architecture '{slide_encoder_arch}' selected, but only "
                f"'gigapath_slide_enc12l768d' has official pretrained weights. "
                f"The model will be randomly initialized!"
            )

        logger.info(f"Loading GigaPath slide encoder: {slide_encoder_arch} (tile_size={tile_size})")

  
        try:
            import torchscale.architecture.config as config_module
            config_module.np = np

            original_postprocessing = config_module.EncoderConfig.postprocessing

            def patched_postprocessing(self):
                import builtins
                original_eval = builtins.eval

                def eval_with_numpy(expr, globals_dict=None, locals_dict=None):
                    if globals_dict is None:
                        globals_dict = config_module.__dict__.copy()
                    if locals_dict is None:
                        locals_dict = {}
                    globals_dict['np'] = np
                    locals_dict['np'] = np
                    return original_eval(expr, globals_dict, locals_dict)

                builtins.eval = eval_with_numpy
                try:
                    result = original_postprocessing(self)
                finally:
                    builtins.eval = original_eval
                return result

            config_module.EncoderConfig.postprocessing = patched_postprocessing

            try:
                self.slide_encoder = _create_slide_encoder(
                    model_name,
                    slide_encoder_arch,
                    tile_feature_dim,
                    tile_size=tile_size,
                    global_pool=global_pool,
                )
            finally:
                config_module.EncoderConfig.postprocessing = original_postprocessing

        except Exception as e:
            logger.warning(f"Could not patch config module for numpy eval fix: {e}. "
                           "Trying without patch...")
            try:
                self.slide_encoder = _create_slide_encoder(
                    model_name,
                    slide_encoder_arch,
                    tile_feature_dim,
                    tile_size=tile_size,
                    global_pool=global_pool,
                )
            except NameError as name_err:
                if 'np' in str(name_err):
                    raise RuntimeError(
                        "Failed to fix numpy eval issue in torchscale config. "
                        "This is a known issue in the GigaPath/torchscale library. "
                        "Please ensure numpy is available or update the library."
                    ) from name_err
                raise

        for param in self.slide_encoder.parameters():
            param.requires_grad = False
        self.eval()

        if "768d" in slide_encoder_arch:
            self.output_dim = 768
        elif "1024d" in slide_encoder_arch:
            self.output_dim = 1024
        elif "1536d" in slide_encoder_arch:
            self.output_dim = 1536
        else:
            self.output_dim = 768

        logger.info(f"GigaPath slide encoder loaded (output dim: {self.output_dim})")

    def forward(
        self,
        tile_embeddings: torch.Tensor,
        coordinates: torch.Tensor,
        all_layer_embed: bool = True,
    ) -> Dict:
        if self.coord_scale != 1.0:
            coordinates = coordinates * self.coord_scale

        with torch.no_grad():
            slide_outputs = self.slide_encoder(
                tile_embeddings, coordinates, all_layer_embed=all_layer_embed
            )

            if not isinstance(slide_outputs, (list, tuple)):
                slide_outputs = [slide_outputs]

        outputs = {
            f"layer_{i}_embed": slide_outputs[i].float()
            for i in range(len(slide_outputs))
        }
        outputs["last_layer_embed"] = slide_outputs[-1].float()
        return outputs

    def forward_tile_features(
        self,
        tile_embeddings: torch.Tensor,
        coordinates: torch.Tensor,
    ) -> Dict:
        """
        Per-tile contextualized features by replaying the slide encoder forward pass.
        """
        if tile_embeddings.shape[0] != 1:
            raise ValueError(
                f"forward_tile_features expects batch_size=1 (one slide at a time), "
                f"got batch_size={tile_embeddings.shape[0]}. Process slides one at a time."
            )

        if self.coord_scale != 1.0:
            coordinates = coordinates * self.coord_scale

        enc = self.slide_encoder
        # Fragile: uses internal LongNetViT attributes. If gigapath changes
        # (patch_embed, coords_to_pos, pos_embed, cls_token, encoder, norm),
        # this will break; use --mode slide as a stable fallback.
        try:
            with torch.no_grad():
                x = enc.patch_embed(tile_embeddings)
                pos = enc.coords_to_pos(coordinates.squeeze(0), enc.tile_size)
                pos_emb = enc.pos_embed[:, pos, :]
                x = x + pos_emb

                cls_token = enc.cls_token + enc.pos_embed[:, :1, :]
                cls_tokens = cls_token.expand(x.shape[0], -1, -1)
                x = torch.cat((cls_tokens, x), dim=1)

                x = enc.encoder(
                    src_tokens=None, token_embeddings=x
                )["encoder_out"]

                x = enc.norm(x)

                cls_feature = x[:, 0, :].float()
                tile_features = x[:, 1:, :].float()
                slide_pooled = tile_features.mean(dim=1)
        except (AttributeError, KeyError, TypeError) as e:
            raise RuntimeError(
                f"slide-level features. Original error: {e}"
            ) from e

        return {
            "tile_features": tile_features,
            "cls_feature": cls_feature,
            "slide_embed_pooled": slide_pooled,
        }


# ================================================================================================
# CORE AGGREGATION FUNCTIONS
# ================================================================================================

def aggregate_tile_features_to_slide(
    input_h5_path: str,
    output_dir: str,
    slide_encoder_arch: str = "gigapath_slide_enc12l768d",
    gigapath_model_name: str = "hf_hub:prov-gigapath/prov-gigapath",
    tile_feature_dim: int = 1536,
    tile_size: int = 256,
    patch_size: int = 512,
    use_mixed_precision: bool = True,
    device: str = "auto",
    seed: int = 42,
) -> str:
    """Aggregate pre-extracted tile features into slide-level features."""
    set_seed(seed)

    if device == "auto":
        device = get_best_device()
    device_obj = torch.device(device)
    logger.info(f"Using device: {device_obj}")

    if not os.path.exists(input_h5_path):
        raise FileNotFoundError(f"Tile features H5 not found: {input_h5_path}")

    logger.info(f"Loading tile features from: {input_h5_path}")

    with h5py.File(input_h5_path, 'r') as f:
        all_tile_features = f['features'][:]
        num_tiles = all_tile_features.shape[0]
        tile_dim = all_tile_features.shape[1]
        logger.info(f"Loaded {num_tiles} tiles with {tile_dim}-dim features")

        if tile_dim != tile_feature_dim:
            logger.warning(
                f"Tile feature dimension ({tile_dim}) differs from expected "
                f"({tile_feature_dim}). Proceeding with actual dimension."
            )
            tile_feature_dim = tile_dim

        tile_metadata: List[Dict] = []
        for i in range(num_tiles):
            sample_key = f'sample_{i}'
            if sample_key in f['metadata']:
                attrs = dict(f['metadata'][sample_key].attrs)
                for key, value in attrs.items():
                    if isinstance(value, bytes):
                        attrs[key] = value.decode('utf-8')
                tile_metadata.append(attrs)
            else:
                tile_metadata.append({})

    tile_df = pd.DataFrame(tile_metadata)
    tile_df['feature_idx'] = range(num_tiles)

    required_cols = ['case_id', 'patch_coords_x', 'patch_coords_y', 'clinical_response']
    missing_cols = [col for col in required_cols if col not in tile_df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in tile H5 metadata: {missing_cols}. "
            f"Available columns: {list(tile_df.columns)}"
        )

    coord_x_max = tile_df['patch_coords_x'].max()
    coord_y_max = tile_df['patch_coords_y'].max()
    logger.info(
        f"Coordinate ranges: x=[{tile_df['patch_coords_x'].min()}, {coord_x_max}], "
        f"y=[{tile_df['patch_coords_y'].min()}, {coord_y_max}]"
    )

    if coord_x_max <= patch_size and coord_y_max <= patch_size:
        logger.warning(
            f"All coordinates are <= patch_size ({patch_size}). "
            f"These may be grid indices rather than pixel coordinates."
        )

    max_grid_pos = max(coord_x_max, coord_y_max) / patch_size
    slide_ngrids = 1000
    if max_grid_pos >= slide_ngrids:
        logger.warning(
            f"Max grid position ({max_grid_pos:.0f}) exceeds slide_ngrids "
            f"({slide_ngrids}). Verify coordinates and patch_size."
        )

    case_ids = tile_df['case_id'].unique()
    logger.info(f"Found {len(case_ids)} unique cases")

    logger.info("Initialising slide encoder...")
    slide_encoder = GigaPathSlideEncoderWrapper(
        model_name=gigapath_model_name,
        slide_encoder_arch=slide_encoder_arch,
        tile_feature_dim=tile_feature_dim,
        tile_size=tile_size,
        patch_size=patch_size,
    ).to(device_obj)

    logger.info("Testing slide encoder with dummy data...")
    use_autocast = use_mixed_precision and device_obj.type == "cuda"
    dummy_tiles = torch.zeros(1, 10, tile_feature_dim, device=device_obj)
    dummy_coords = torch.zeros(1, 10, 2, device=device_obj)
    with torch.no_grad():
        if use_autocast:
            with torch.amp.autocast('cuda'):
                test_out = slide_encoder(dummy_tiles, dummy_coords)
        else:
            test_out = slide_encoder(dummy_tiles, dummy_coords)
    logger.info(f"Slide encoder test passed — returned {len(test_out)} keys: {list(test_out.keys())}")

    slide_features: List[np.ndarray] = []
    all_layer_features: Dict[str, List[np.ndarray]] = {}
    slide_metadata_list: List[Dict] = []

    logger.info("Aggregating tile embeddings into slide-level features...")

    for case_id in track(case_ids, description="Aggregating slides"):
        case_tiles = tile_df[tile_df['case_id'] == case_id]

        if len(case_tiles) == 0:
            logger.warning(f"Case {case_id} has no tiles, skipping")
            continue

        feature_indices = case_tiles['feature_idx'].values
        tile_embeddings = torch.from_numpy(
            all_tile_features[feature_indices]
        ).float().to(device_obj)

        coords_x = case_tiles['patch_coords_x'].values.astype(np.float32)
        coords_y = case_tiles['patch_coords_y'].values.astype(np.float32)
        coordinates = np.stack([coords_x, coords_y], axis=1)
        coords_tensor = torch.from_numpy(coordinates).float().to(device_obj)

        tile_embeddings = tile_embeddings.unsqueeze(0)
        coords_tensor = coords_tensor.unsqueeze(0)

        with torch.no_grad():
            if use_autocast:
                with torch.amp.autocast('cuda'):
                    slide_out = slide_encoder(tile_embeddings, coords_tensor)
            else:
                slide_out = slide_encoder(tile_embeddings, coords_tensor)

        last_embed = slide_out["last_layer_embed"].squeeze(0).cpu().numpy()
        slide_features.append(last_embed)

        for key, tensor in slide_out.items():
            if key not in all_layer_features:
                all_layer_features[key] = []
            all_layer_features[key].append(tensor.squeeze(0).cpu().numpy())

        first_tile = case_tiles.iloc[0]
        clinical_response = first_tile.get('clinical_response', 'unknown')
        stain = first_tile.get('stain', 'H&E')

        slide_metadata_list.append({
            "case_id": str(case_id),
            "clinical_response": str(clinical_response),
            "stain": str(stain),
            "num_patches": int(len(case_tiles)),
        })

        logger.info(
            f"  Case {case_id}: {len(case_tiles)} tiles -> "
            f"{last_embed.shape[0]}-dim slide embedding ({len(slide_out)} layer outputs)"
        )

        del tile_embeddings, coords_tensor, slide_out
        if device_obj.type == "cuda":
            torch.cuda.empty_cache()

    if not slide_features:
        logger.error("No slide features were produced. Check the input H5.")
        raise RuntimeError("No slide features produced; nothing to save.")

    slide_features_arr = np.array(slide_features)

    logger.info(f"Aggregated slide features shape: {slide_features_arr.shape}")
    logger.info(f"Number of slides: {len(slide_metadata_list)}")

    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    input_basename = os.path.splitext(os.path.basename(input_h5_path))[0]
    h5_filename = f"slide_{input_basename}_{slide_encoder_arch}_{slide_features_arr.shape[1]}d_{timestamp}.h5"
    h5_path = os.path.join(output_dir, h5_filename)

    with h5py.File(h5_path, 'w') as f:
        f.create_dataset("features", data=slide_features_arr, compression="gzip")

        layer_group = f.create_group("layer_embeddings")
        layer_keys_saved = []
        for layer_key, layer_list in all_layer_features.items():
            layer_arr = np.array(layer_list)
            layer_group.create_dataset(layer_key, data=layer_arr, compression="gzip")
            layer_keys_saved.append(layer_key)
        logger.info(f"Saved {len(layer_keys_saved)} layer embedding sets: {layer_keys_saved}")

        f.attrs["feature_type"] = "slide_level"
        f.attrs["slide_encoder_arch"] = slide_encoder_arch
        f.attrs["feature_dim"] = int(slide_features_arr.shape[1])
        f.attrs["num_slides"] = int(slide_features_arr.shape[0])
        f.attrs["num_layers_saved"] = len(layer_keys_saved)
        f.attrs["source_tile_h5"] = os.path.abspath(input_h5_path)
        f.attrs["tile_feature_dim"] = int(tile_feature_dim)
        f.attrs["tile_size"] = int(tile_size)
        f.attrs["patch_size"] = int(patch_size)
        f.attrs["global_pool"] = True
        f.attrs["extraction_timestamp"] = timestamp
        f.attrs["seed"] = int(seed)

        metadata_group = f.create_group("metadata")
        for i, meta in enumerate(slide_metadata_list):
            sample_group = metadata_group.create_group(f"sample_{i}")
            for key, value in meta.items():
                sample_group.attrs[key] = value

    logger.info(f"Slide features saved to: {h5_path}")

    summary = {
        "output_h5": h5_path,
        "source_tile_h5": os.path.abspath(input_h5_path),
        "slide_encoder_arch": slide_encoder_arch,
        "feature_dim": int(slide_features_arr.shape[1]),
        "num_slides": int(slide_features_arr.shape[0]),
        "num_layers_saved": len(layer_keys_saved),
        "layer_keys": layer_keys_saved,
        "global_pool": True,
        "total_tiles_in_source": int(num_tiles),
        "tile_size": tile_size,
        "patch_size": patch_size,
        "seed": seed,
        "timestamp": timestamp,
        "device": str(device_obj),
        "slides": slide_metadata_list,
    }
    summary_path = os.path.join(
        output_dir,
        f"summary_slide_{input_basename}_{timestamp}.json"
    )
    with open(summary_path, 'w') as sf:
        json.dump(summary, sf, indent=2)
    logger.info(f"Summary saved to: {summary_path}")

    return h5_path


def extract_contextualized_tile_features(
    input_h5_path: str,
    output_dir: str,
    slide_encoder_arch: str = "gigapath_slide_enc12l768d",
    gigapath_model_name: str = "hf_hub:prov-gigapath/prov-gigapath",
    tile_feature_dim: int = 1536,
    tile_size: int = 256,
    patch_size: int = 512,
    use_mixed_precision: bool = True,
    device: str = "auto",
    seed: int = 42,
) -> str:
    """Extract per-tile contextualized features from the slide encoder."""
    set_seed(seed)

    if device == "auto":
        device = get_best_device()
    device_obj = torch.device(device)
    logger.info(f"Using device: {device_obj}")

    if not os.path.exists(input_h5_path):
        raise FileNotFoundError(f"Tile features H5 not found: {input_h5_path}")

    logger.info(f"Loading tile features from: {input_h5_path}")

    with h5py.File(input_h5_path, 'r') as f:
        all_tile_features = f['features'][:]
        num_tiles = all_tile_features.shape[0]
        tile_dim = all_tile_features.shape[1]
        logger.info(f"Loaded {num_tiles} tiles with {tile_dim}-dim features")

        if tile_dim != tile_feature_dim:
            logger.warning(
                f"Tile feature dimension ({tile_dim}) differs from expected "
                f"({tile_feature_dim}). Proceeding with actual dimension."
            )
            tile_feature_dim = tile_dim

        tile_metadata: List[Dict] = []
        for i in range(num_tiles):
            sample_key = f'sample_{i}'
            if sample_key in f['metadata']:
                attrs = dict(f['metadata'][sample_key].attrs)
                for key, value in attrs.items():
                    if isinstance(value, bytes):
                        attrs[key] = value.decode('utf-8')
                tile_metadata.append(attrs)
            else:
                tile_metadata.append({})

    tile_df = pd.DataFrame(tile_metadata)
    tile_df['feature_idx'] = range(num_tiles)

    required_cols = ['case_id', 'patch_coords_x', 'patch_coords_y', 'clinical_response']
    missing_cols = [col for col in required_cols if col not in tile_df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in tile H5 metadata: {missing_cols}. "
            f"Available columns: {list(tile_df.columns)}"
        )

    case_ids = tile_df['case_id'].unique()
    logger.info(f"Found {len(case_ids)} unique cases")

    logger.info("Initialising slide encoder for tile-level feature extraction...")
    slide_encoder = GigaPathSlideEncoderWrapper(
        model_name=gigapath_model_name,
        slide_encoder_arch=slide_encoder_arch,
        tile_feature_dim=tile_feature_dim,
        tile_size=tile_size,
        patch_size=patch_size,
    ).to(device_obj)

    use_autocast = use_mixed_precision and device_obj.type == "cuda"
    output_dim = slide_encoder.output_dim

    ctx_features = np.zeros((num_tiles, output_dim), dtype=np.float32)

    logger.info(f"Extracting contextualized tile features: {num_tiles} tiles x {output_dim}-dim")

    for case_id in track(case_ids, description="Extracting tile features"):
        case_tiles = tile_df[tile_df['case_id'] == case_id]
        if len(case_tiles) == 0:
            continue

        feature_indices = case_tiles['feature_idx'].values
        tile_embeddings = torch.from_numpy(
            all_tile_features[feature_indices]
        ).float().to(device_obj)

        coords_x = case_tiles['patch_coords_x'].values.astype(np.float32)
        coords_y = case_tiles['patch_coords_y'].values.astype(np.float32)
        coordinates = np.stack([coords_x, coords_y], axis=1)
        coords_tensor = torch.from_numpy(coordinates).float().to(device_obj)

        tile_embeddings = tile_embeddings.unsqueeze(0)
        coords_tensor = coords_tensor.unsqueeze(0)

        with torch.no_grad():
            if use_autocast:
                with torch.amp.autocast('cuda'):
                    out = slide_encoder.forward_tile_features(
                        tile_embeddings, coords_tensor
                    )
            else:
                out = slide_encoder.forward_tile_features(
                    tile_embeddings, coords_tensor
                )

        tile_feats = out["tile_features"].squeeze(0).cpu().numpy()
        ctx_features[feature_indices] = tile_feats

        logger.info(
            f"  Case {case_id}: {len(case_tiles)} tiles -> "
            f"[{len(case_tiles)}, {output_dim}] contextualized features"
        )

        del tile_embeddings, coords_tensor, out
        if device_obj.type == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    input_basename = os.path.splitext(os.path.basename(input_h5_path))[0]
    h5_filename = (
        f"ctx_tile_{input_basename}_{slide_encoder_arch}_{output_dim}d_{timestamp}.h5"
    )
    h5_path = os.path.join(output_dir, h5_filename)

    with h5py.File(h5_path, 'w') as f:
        f.create_dataset("features", data=ctx_features, compression="gzip")

        f.attrs["feature_type"] = "contextualized_tile"
        f.attrs["slide_encoder_arch"] = slide_encoder_arch
        f.attrs["feature_dim"] = int(output_dim)
        f.attrs["num_tiles"] = int(num_tiles)
        f.attrs["source_tile_h5"] = os.path.abspath(input_h5_path)
        f.attrs["tile_feature_dim"] = int(tile_feature_dim)
        f.attrs["tile_size"] = int(tile_size)
        f.attrs["patch_size"] = int(patch_size)
        f.attrs["extraction_timestamp"] = timestamp
        f.attrs["seed"] = int(seed)

        metadata_group = f.create_group("metadata")
        for i, meta in enumerate(tile_metadata):
            sample_group = metadata_group.create_group(f"sample_{i}")
            for key, value in meta.items():
                sample_group.attrs[key] = str(value) if isinstance(value, (bytes,)) else value

    logger.info(f"Contextualized tile features saved to: {h5_path}")

    summary = {
        "output_h5": h5_path,
        "source_tile_h5": os.path.abspath(input_h5_path),
        "feature_type": "contextualized_tile",
        "slide_encoder_arch": slide_encoder_arch,
        "feature_dim": output_dim,
        "num_tiles": num_tiles,
        "num_cases": len(case_ids),
        "tile_size": tile_size,
        "patch_size": patch_size,
        "seed": seed,
        "timestamp": timestamp,
        "device": str(device_obj),
    }
    summary_path = os.path.join(
        output_dir,
        f"summary_ctx_tile_{input_basename}_{timestamp}.json"
    )
    with open(summary_path, 'w') as sf:
        json.dump(summary, sf, indent=2)
    logger.info(f"Summary saved to: {summary_path}")

    return h5_path


# ================================================================================================
# PAPER-SPECIFIC HELPERS
# ================================================================================================

def _rename_output_to_plan_convention(
    output_path: str,
    output_dir: str,
    input_basename: str,
    slide_encoder_arch: str,
    feature_dim: int,
    mode: str,
) -> str:
    """Rename output H5 to plan's naming: slide_encoder_{tile|slide}_{input_basename}_{arch}_{dim}d_{timestamp}.h5"""
    stem = Path(output_path).stem
    ts_match = re.search(r"(\d{8}_\d{6})$", stem)
    timestamp = ts_match.group(1) if ts_match else datetime.now().strftime("%Y%m%d_%H%M%S")

    target_name = f"slide_encoder_{mode}_{input_basename}_{slide_encoder_arch}_{feature_dim}d_{timestamp}.h5"
    target_path = os.path.join(output_dir, target_name)

    if os.path.abspath(output_path) != os.path.abspath(target_path):
        os.rename(output_path, target_path)
        logger.info(f"Renamed output to: {target_path}")
        return target_path
    return output_path


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Prov-GigaPath slide encoder: aggregate tile features into slide/tile embeddings",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-h5",
        type=str,
        required=True,
        help="Path to tile features H5 from extract_prov_gigapath_features.py",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save the output H5 file (default: Paper/extracted_features_gigapath_slide)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="slide",
        choices=["tile", "slide"],
        help="tile: contextualized per-patch (same rows as input). slide: one embedding per case",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=512,
        help="Pixel size of patches (256 or 512) for coordinate scaling",
    )
    parser.add_argument(
        "--slide-encoder-arch",
        type=str,
        default="gigapath_slide_enc12l768d",
        choices=["gigapath_slide_enc12l768d", "gigapath_slide_enc24l1024d", "gigapath_slide_enc12l1536d"],
        help="GigaPath slide encoder architecture",
    )
    parser.add_argument(
        "--gigapath-model-name",
        type=str,
        default="hf_hub:prov-gigapath/prov-gigapath",
        help="HuggingFace model identifier",
    )
    parser.add_argument(
        "--tile-feature-dim",
        type=int,
        default=1536,
        help="Expected tile feature dimension",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=256,
        help="Internal tile size the pretrained slide encoder was trained with",
    )
    parser.add_argument(
        "--no-mixed-precision",
        dest="use_mixed_precision",
        action="store_false",
        help="Disable FP16 autocast on CUDA",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto, cpu, cuda:0, cuda:1, mps, etc.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--no-rename",
        action="store_true",
        help="Keep original output filename from gigapath_slide_feature_extractor",
    )
    parser.set_defaults(use_mixed_precision=True)
    args = parser.parse_args()

    input_h5 = os.path.abspath(args.input_h5)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = str(_script_dir / "extracted_features_gigapath_slide")
    output_dir = os.path.abspath(output_dir)
    input_basename = os.path.splitext(os.path.basename(input_h5))[0]

    if not os.path.isfile(input_h5):
        raise FileNotFoundError(f"Input H5 not found: {input_h5}")

    logger.info("=" * 70)
    logger.info("PROV-GIGAPATH SLIDE ENCODER FEATURE EXTRACTION")
    logger.info("=" * 70)
    logger.info(f"Input H5:         {input_h5}")
    logger.info(f"Output dir:       {output_dir}")
    logger.info(f"Mode:             {args.mode}")
    logger.info(f"Patch size:       {args.patch_size}")
    logger.info(f"Slide encoder:    {args.slide_encoder_arch}")
    logger.info("=" * 70)

    common_kwargs = dict(
        input_h5_path=input_h5,
        output_dir=output_dir,
        slide_encoder_arch=args.slide_encoder_arch,
        gigapath_model_name=args.gigapath_model_name,
        tile_feature_dim=args.tile_feature_dim,
        tile_size=args.tile_size,
        patch_size=args.patch_size,
        use_mixed_precision=args.use_mixed_precision,
        device=args.device,
        seed=args.seed,
    )

    if args.mode == "tile":
        output_path = extract_contextualized_tile_features(**common_kwargs)
    else:
        output_path = aggregate_tile_features_to_slide(**common_kwargs)

    if "768d" in args.slide_encoder_arch:
        feature_dim = 768
    elif "1024d" in args.slide_encoder_arch:
        feature_dim = 1024
    elif "1536d" in args.slide_encoder_arch:
        feature_dim = 1536
    else:
        feature_dim = 768

    if not args.no_rename:
        output_path = _rename_output_to_plan_convention(
            output_path=output_path,
            output_dir=output_dir,
            input_basename=input_basename,
            slide_encoder_arch=args.slide_encoder_arch,
            feature_dim=feature_dim,
            mode=args.mode,
        )

    logger.info("=" * 70)
    logger.info("DONE!")
    logger.info(f"Features saved to: {output_path}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
