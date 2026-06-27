from pylibCZIrw import czi as pyczi
import json
import numpy as np
import os
from PIL import Image
import cv2
from skimage import filters, morphology, measure
from scipy import ndimage

import openslide
import logging

if logging.getLogger().hasHandlers():
    logging.getLogger().handlers.clear()

from tiatoolbox import logger
from tiatoolbox.wsicore.wsireader import WSIReader
from tiatoolbox.tools import patchextraction
from tiatoolbox.tools.tissuemask import MorphologicalMasker

import pandas as pd


class OptimizedPatchProcessor:
    def __init__(self, patch_size, stride, general_info_path="image_data.csv",
                 threshold_tissue=0.3, save_frame=False, adaptive_thresholding=True):
        """
        Optimized patch processor specifically designed for H&E images.

        Args:
            patch_size: Size of patches to extract
            stride: Stride for patch extraction
            general_info_path: Path to a semicolon-separated CSV file containing one row
                per slide with the following required columns:

                  file_name         - CZI filename (e.g. "slide_001.czi"); used to look up
                                      each slide's metadata before processing
                  id                - Unique slide identifier; embedded in output filenames
                                      and propagated to every patch entry in the metadata JSON
                  case_id           - Patient identifier; groups all slides/patches from the
                                      same patient — required for patient-level LOOCV later
                  stain             - Stain type (e.g. "H&E"); written into patch metadata
                                      so downstream scripts can filter by stain
                  No_Scenes         - Number of scenes/frames in the CZI file; controls how
                                      many frames the processor iterates over
                  CLINICAL RESPONSE - Patient-level label ("responder" or "non-responder");
                                      propagated to every patch and used as the training label

                Example row:
                  file_name;id;case_id;stain;No_Scenes;CLINICAL RESPONSE
                  slide_001.czi;1;patient_A;H&E;2;responder

            threshold_tissue: Threshold for tissue detection (can be adaptive)
            save_frame: Whether to save full frames
            adaptive_thresholding: Whether to use adaptive thresholding per image
        """
        self.general_info = pd.read_csv(general_info_path, sep=',')
        print(f"CSV loaded successfully. Shape: {self.general_info.shape}")
        print(f"Available columns: {list(self.general_info.columns)}")
        print(f"First few rows:\n{self.general_info.head()}")
        
        self.threshold_tissue = threshold_tissue
        self.save_frame = save_frame
        self.patch_size = patch_size
        self.stride = stride
        self.adaptive_thresholding = adaptive_thresholding
        
        # Statistics tracking
        self.processing_stats = {}

    def analyze_image_characteristics(self, image):
        """
        Analyze image characteristics to determine optimal filtering parameters.
        Particularly useful for CDX2 images with varying staining intensity.
        """
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
            
        # Calculate statistics
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        # Calculate background threshold using Otsu's method
        otsu_threshold = filters.threshold_otsu(gray)
        
        # Detect if image is predominantly light (common in CDX2)
        is_light_image = mean_intensity > 200
        
        # Calculate tissue area estimation
        tissue_mask_rough = gray < (otsu_threshold + 20)
        tissue_ratio = np.sum(tissue_mask_rough) / tissue_mask_rough.size
        
        return {
            'mean_intensity': mean_intensity,
            'std_intensity': std_intensity,
            'otsu_threshold': otsu_threshold,
            'is_light_image': is_light_image,
            'tissue_ratio': tissue_ratio
        }

    def is_background_patch(self, patch: np.ndarray, image_stats: dict) -> bool:
        """
        Enhanced background detection using image-specific statistics.
        """
        # Original checks
        if np.all(patch == 0):  # All black
            return True
            
        # Calculate patch statistics
        patch_mean = np.mean(patch)
        patch_std = np.std(patch)
        
        # Adaptive background detection based on image characteristics
        if image_stats['is_light_image']:
            # For light images (common in CDX2), background is very bright
            background_threshold = image_stats['otsu_threshold'] + 30
            if patch_mean > background_threshold and patch_std < 15:
                return True
        else:
            # For darker images, use original gray detection
            if np.all((patch >= 162) & (patch <= 222)):
                return True
                
        # Check for mixed black and gray (artifacts)
        if np.any(patch == 0) and np.any((patch >= 162) & (patch <= 222)):
            return True
            
        return False

    def calculate_tissue_content(self, patch: np.ndarray, image_stats: dict) -> float:
        """
        Calculate tissue content percentage using adaptive methods.
        """
        if len(patch.shape) == 3:
            # Convert to grayscale
            gray_patch = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        else:
            gray_patch = patch
            
        # Use adaptive threshold based on image characteristics
        if image_stats['is_light_image']:
            # For CDX2 images, tissue is typically darker than background
            tissue_threshold = image_stats['otsu_threshold']
            tissue_pixels = np.sum(gray_patch < tissue_threshold)
        else:
            # Use original method for darker images
            tissue_pixels = np.sum(gray_patch < 175)
            
        total_pixels = gray_patch.size
        return tissue_pixels / total_pixels

    def create_quality_tissue_mask(self, image, image_stats):
        """
        Create a high-quality tissue mask for visualization and validation.
        This is optional and used for quality control, not for patch filtering.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
            
        # Use adaptive thresholding
        threshold = image_stats['otsu_threshold']
        if image_stats['is_light_image']:
            tissue_mask = gray < threshold
        else:
            tissue_mask = gray < 180
            
        # Morphological operations to clean up the mask
        tissue_mask = morphology.remove_small_objects(tissue_mask, min_size=100)
        tissue_mask = morphology.remove_small_holes(tissue_mask, area_threshold=500)
        
        # Fill small gaps
        kernel = morphology.disk(2)
        tissue_mask = morphology.closing(tissue_mask, kernel)
        
        return tissue_mask.astype(np.uint8)

    def process_czi_file(self, file_path: str, output_dir: str) -> dict:
        """Process a single CZI file with optimized filtering for CDX2 images."""
        
        file_name = os.path.basename(file_path)
        print(f"\nProcessing: {file_name}")
        
        # Get metadata from CSV
        file_info = self.general_info[self.general_info['file_name'] == file_name]
        if file_info.empty:
            print(f"Warning: No metadata found for {file_name}")
            return {}
            
        id = file_info['id'].squeeze()
        case_id = file_info['case_id'].squeeze()
        stain = file_info['stain'].squeeze()
        no_frames = file_info['No_Scenes'].squeeze().astype(int)
        response = file_info['CLINICAL RESPONSE'].squeeze()

        metadata = {
            id: {
                "main_path": file_path,
                "stain": stain,
                "case_ide": case_id,
                "clinical_response": response,
                "frames": {}
            }
        }

        # Initialize stats for this file
        self.processing_stats[id] = {
            'total_patches': 0,
            'background_patches': 0,
            'low_tissue_patches': 0,
            'kept_patches': 0,
            'frames_processed': 0
        }

        with pyczi.open_czi(file_path) as czidoc:
            for n in range(no_frames):
                frame = czidoc.read(scene=n)
                frame_id = n

                if not os.path.exists(output_dir):
                    os.makedirs(output_dir)

                frame_filename = f"{file_name}_{id}_frame_{frame_id}.png"
                frame_path = os.path.join(output_dir, frame_filename)
                print(f"Processing frame: {frame_filename}")
                
                # Analyze image characteristics
                image_stats = self.analyze_image_characteristics(frame)
                print(f"  Image stats: mean={image_stats['mean_intensity']:.1f}, "
                      f"tissue_ratio={image_stats['tissue_ratio']:.3f}, "
                      f"light_image={image_stats['is_light_image']}")
                
                if self.save_frame:
                    image_frame = Image.fromarray(frame)
                    image_frame.save(frame_path)
                
                metadata[id]["frames"][f"frame_{frame_id}"] = {
                    "frame_path": frame_path if self.save_frame else file_path,
                    "image_stats": image_stats,
                    "patches": {}
                }

                # Create WSI reader for patch extraction
                reader = WSIReader.open(frame, power=40.0, mpp=(0.25, 0.25))
                
                # Use sliding window WITHOUT mask to capture all tissue
                patch_extractor = patchextraction.get_patch_extractor(
                    input_img=reader,
                    # No input_mask - extract all patches
                    method_name="slidingwindow",
                    patch_size=(self.patch_size, self.patch_size),
                    stride=(self.stride, self.stride),
                )
                
                # Optional: Create tissue mask for visualization/validation
                if self.save_frame:
                    tissue_mask = self.create_quality_tissue_mask(frame, image_stats)
                    mask_filename = f"{file_name}_{id}_frame_{frame_id}_tissue_mask.png"
                    mask_path = os.path.join(output_dir, mask_filename)
                    Image.fromarray((tissue_mask * 255)).save(mask_path)
                
                # Filter patches using enhanced methods
                self._filter_patches_optimized(
                    patch_extractor, image_stats, output_dir, 
                    file_name, id, frame_id, metadata
                )
                
                self.processing_stats[id]['frames_processed'] += 1

        # Print processing summary
        stats = self.processing_stats[id]
        print(f"\nProcessing summary for {file_name}:")
        print(f"  Total patches extracted: {stats['total_patches']}")
        print(f"  Background patches removed: {stats['background_patches']}")
        print(f"  Low tissue patches removed: {stats['low_tissue_patches']}")
        print(f"  Final patches kept: {stats['kept_patches']}")
        print(f"  Keep ratio: {stats['kept_patches']/max(stats['total_patches'], 1):.3f}")

        return metadata

    def _filter_patches_optimized(self, patch_extractor, image_stats, 
                                 output_dir, file_name, id, frame_id, metadata):
        """Optimized patch filtering using adaptive thresholds."""
        
        valid_patches = []
        background_count = 0
        low_tissue_count = 0
        
        # Determine adaptive tissue threshold
        adaptive_threshold = self.threshold_tissue
        if self.adaptive_thresholding:
            # Adjust threshold based on overall tissue content
            if image_stats['tissue_ratio'] < 0.1:  # Very sparse tissue
                adaptive_threshold = 0.15  # Lower threshold
            elif image_stats['tissue_ratio'] > 0.5:  # Dense tissue
                adaptive_threshold = 0.4   # Higher threshold
        
        print(f"  Using tissue threshold: {adaptive_threshold:.3f}")
        
        for idx, patch in enumerate(patch_extractor):
            self.processing_stats[id]['total_patches'] += 1
            
            # Check if patch is background
            if self.is_background_patch(patch, image_stats):
                background_count += 1
                continue
            
            # Calculate tissue content using adaptive method
            tissue_content = self.calculate_tissue_content(patch, image_stats)
            
            # Filter based on tissue content
            if tissue_content < adaptive_threshold:
                low_tissue_count += 1
                continue
            
            # Patch passed all filters
            patch_coords = patch_extractor.coordinate_list[idx]
            valid_patches.append((idx, patch, patch_coords, tissue_content))
        
        # Update statistics
        self.processing_stats[id]['background_patches'] += background_count
        self.processing_stats[id]['low_tissue_patches'] += low_tissue_count
        self.processing_stats[id]['kept_patches'] += len(valid_patches)
        
        print(f"  Filtered: {background_count} background, {low_tissue_count} low-tissue")
        print(f"  Kept: {len(valid_patches)} patches")
        
        # Save valid patches and update metadata
        for i, (original_idx, patch, coords, tissue_content) in enumerate(valid_patches):
            patch_filename = f"{file_name}_{id}_frame_{frame_id}_patch_{i}.png"
            patch_path = os.path.join(output_dir, patch_filename)
            
            # Save patch
            image_patch = Image.fromarray(patch)
            image_patch.save(patch_path)
            
            # Update metadata
            metadata[id]["frames"][f"frame_{frame_id}"]["patches"][f"patch_{i}"] = {
                "patch_path": patch_path,
                "patch_coordinates": coords.tolist(),
                "tissue_content": tissue_content,
                "original_index": original_idx,
                "adaptive_threshold_used": adaptive_threshold
            }

    def process_directory(self, directory: str, output_dir: str) -> dict:
        """Process all CZI files in a directory."""
        all_metadata = {}
        files = [f for f in os.listdir(directory) if f.endswith('.czi')]
        
        print(f"Found {len(files)} CZI files to process")
        
        for file in files:
            file_path = os.path.join(directory, file)
            metadata = self.process_czi_file(file_path, output_dir)
            all_metadata.update(metadata)
        
        # Print overall statistics
        self._print_overall_stats()
        
        return all_metadata
    
    def _print_overall_stats(self):
        """Print overall processing statistics."""
        print("\n" + "="*50)
        print("OVERALL PROCESSING STATISTICS")
        print("="*50)
        
        total_files = len(self.processing_stats)
        total_patches = sum(stats['total_patches'] for stats in self.processing_stats.values())
        total_kept = sum(stats['kept_patches'] for stats in self.processing_stats.values())
        
        print(f"Files processed: {total_files}")
        print(f"Total patches extracted: {total_patches}")
        print(f"Total patches kept: {total_kept}")
        print(f"Overall keep ratio: {total_kept/max(total_patches, 1):.3f}")
        
        # Per-file summary
        for file_id, stats in self.processing_stats.items():
            keep_ratio = stats['kept_patches'] / max(stats['total_patches'], 1)
            print(f"  {file_id}: {stats['kept_patches']}/{stats['total_patches']} "
                  f"(ratio: {keep_ratio:.3f})")



patch_size = 512
stride = 512
folder_name = f"patches_{patch_size}"

# Initialize optimized processor
processor = OptimizedPatchProcessor(
    patch_size=patch_size, 
    stride=stride, 
    threshold_tissue=0.3,  # Base threshold, will be adaptive
    save_frame=False,
    adaptive_thresholding=True
)

# Process directory
directory_path = "/path/to/your/wsi_directory/" 
output_directory = f"/path/to/your/output/{folder_name}" 

all_metadata = processor.process_directory(directory_path, output_directory)

# Save metadata
from numpyencoder import NumpyEncoder
metadata_filename = os.path.join(output_directory, f"metadata_{folder_name}.json")
with open(metadata_filename, 'w') as metadata_file:
    json.dump(all_metadata, metadata_file, indent=4, cls=NumpyEncoder)

print(f"\nMetadata saved to: {metadata_filename}")

