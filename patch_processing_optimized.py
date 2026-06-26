"""
Optimized Patch Processing Script
==================================
CRITICAL Memory Optimizations to Prevent OOM Kills:
1. ROI streaming: patches are read directly from the CZI file without loading the full frame
2. Single-pass filtering and saving (no intermediate storage of indices)
3. Aggressive garbage collection (every 10 patches, double-collect after frames)
4. Immediate deletion of processed patches
5. Memory monitoring and automatic cleanup at 2.5GB threshold
6. Lightweight on-the-fly filtering (no whole-slide mask storage)
7. Progress tracking to allow resume after crashes

Note: Frames are only saved to disk when save_frame=True
"""

from pylibCZIrw import czi as pyczi
import json
import numpy as np
import os
from PIL import Image
import gc  # For garbage collection
import psutil  # For memory monitoring
import logging
from typing import Optional, Tuple

if logging.getLogger().hasHandlers():
    logging.getLogger().handlers.clear()

from numpyencoder import NumpyEncoder

import pandas as pd


class PatchProcessor:
    def __init__(self, patch_size, stride, general_info_path="image_data_new.csv", threshold_tissue=0.3, save_frame=False):
        self.general_info = pd.read_csv(general_info_path, sep=';')
        self.threshold_tissue = threshold_tissue
        self.save_frame = save_frame
        self.patch_size = patch_size
        self.stride = stride

    def log_memory_usage(self, step=""):
        """Log current memory usage"""
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / 1024 / 1024
        print(f"Memory usage {step}: {memory_mb:.2f} MB")
        return memory_mb
    
    def check_memory_and_cleanup(self, threshold_mb=2500):
        """Check memory usage and force cleanup if above threshold"""
        memory_mb = self.log_memory_usage("check")
        if memory_mb > threshold_mb:
            print(f"  WARNING: High memory usage ({memory_mb:.2f} MB), forcing cleanup...")
            gc.collect()
            gc.collect()  # Run twice for more thorough cleanup
            memory_after = self.log_memory_usage("after cleanup")
            print(f"  Memory reduced by {memory_mb - memory_after:.2f} MB")

    def is_file_processed(self, file_name: str, output_dir: str, folder_name: str) -> bool:
        """Check if a file has already been processed by looking for its metadata file"""
        base_name = os.path.splitext(file_name)[0]
        metadata_filename = os.path.join(output_dir, f"metadata_{base_name}_{folder_name}.json")
        return os.path.exists(metadata_filename)

    def get_processed_files(self, output_dir: str, folder_name: str) -> set:
        """Get list of already processed files"""
        processed_files = set()
        if not os.path.exists(output_dir):
            return processed_files
            
        for file in os.listdir(output_dir):
            if file.startswith("metadata_") and file.endswith(f"_{folder_name}.json"):
                # Extract original filename from metadata filename
                # metadata_[original_name]_[folder_name].json
                parts = file.replace("metadata_", "").replace(f"_{folder_name}.json", "")
                processed_files.add(f"{parts}.czi")
        
        return processed_files

    def is_black_or_gray_or_mix(self, patch: np.ndarray) -> bool:
        if np.all(patch == 0):  # All black
            return True
        if np.all((patch >= 162) & (patch <= 222)):  # All gray shades
            return True
        if np.any(patch == 0) and np.any((patch >= 162) & (patch <= 222)):  # Mix of black and gray
            return True
        return False

    def is_gray_patch(self, patch: np.ndarray, threshold_gray_min: int) -> float:
        """Calculate the ratio of gray pixels in the patch"""
        # Check pixels where all channels are >= threshold_gray_min
        gray_pixels = np.all((patch >= threshold_gray_min) & (patch <= 255), axis=2)
        count = np.count_nonzero(gray_pixels)
        # Return ratio of gray pixels to total pixels
        total_pixels = patch.shape[0] * patch.shape[1]
        return count / total_pixels if total_pixels > 0 else 0

    def process_czi_file(self, file_path: str, output_dir: str) -> dict:
        file_name = os.path.basename(file_path)
        print(f"\nProcessing: {file_name}")
        self.log_memory_usage("before processing file")
        
        id = self.general_info[self.general_info['file_name'] == file_name]['id'].squeeze()
        case_id = self.general_info[self.general_info['file_name'] == file_name]['case_id'].squeeze()
        stain = self.general_info[self.general_info['file_name'] == file_name]['stain'].squeeze()
        no_frames = self.general_info[self.general_info['file_name'] == file_name]['No_Scenes'].squeeze().astype(int)
        response = self.general_info[self.general_info['file_name'] == file_name]['CLINICAL RESPONSE'].squeeze()

        metadata = {
            id: {
                "main_path": file_path,
                "stain": stain,
                "case_ide": case_id,
                "clinical_response": response,
                "frames": {}
            }
        }

        try:
            with pyczi.open_czi(file_path) as czidoc:
                try:
                    scene_rectangles = czidoc.scenes_bounding_rectangle
                except Exception:
                    scene_rectangles = {}

                try:
                    scene_rectangles_no_pyramid = czidoc.scenes_bounding_rectangle_no_pyramid
                except Exception:
                    scene_rectangles_no_pyramid = {}

                for n in range(no_frames):
                    print(f"  Processing frame {n+1}/{no_frames}")

                    # Check memory before processing each frame
                    self.check_memory_and_cleanup(threshold_mb=2500)
                    self.log_memory_usage(f"before frame {n}")

                    frame_id = n
                    if not os.path.exists(output_dir):
                        os.makedirs(output_dir)

                    frame_filename = f"{file_name}_{id}_frame_{frame_id}.png"
                    frame_disk_path = os.path.join(output_dir, frame_filename)
                    frame_metadata_path = frame_disk_path if self.save_frame else file_path

                    metadata[id]["frames"][f"frame_{frame_id}"] = {
                        "frame_path": frame_metadata_path,
                        "patches": {}
                    }

                    scene_rect = scene_rectangles.get(frame_id) or scene_rectangles_no_pyramid.get(frame_id)
                    origin_x = getattr(scene_rect, "x", 0)
                    origin_y = getattr(scene_rect, "y", 0)
                    frame_width = getattr(scene_rect, "w", None)
                    frame_height = getattr(scene_rect, "h", None)
                    frame_array: Optional[np.ndarray] = None

                    try:
                        if self.save_frame or frame_width is None or frame_height is None:
                            frame_array = czidoc.read(scene=n)
                            if frame_array is None:
                                raise ValueError("Frame data could not be read from the CZI file.")

                            frame_array = np.asarray(frame_array)
                            if frame_array.ndim == 2:
                                frame_array = np.stack((frame_array,) * 3, axis=-1)
                            elif frame_array.ndim == 3 and frame_array.shape[-1] == 4:
                                frame_array = frame_array[..., :3]

                            if frame_array.dtype != np.uint8:
                                frame_array = frame_array.astype(np.uint8, copy=False)

                            frame_height, frame_width = frame_array.shape[:2]

                        if frame_width is None or frame_height is None:
                            raise ValueError("Unable to determine frame dimensions from CZI metadata.")

                        approx_size_mb = (frame_height * frame_width * 3) / 1024 / 1024
                        print(f"    Frame dimensions: {frame_height}x{frame_width}, approx size: {approx_size_mb:.2f} MB")

                        if self.save_frame and frame_array is not None:
                            image_frame = Image.fromarray(np.ascontiguousarray(frame_array))
                            image_frame.save(frame_disk_path, compress_level=1)  # Fast compression
                            print(f"    Frame saved to disk: {frame_disk_path}")
                            del image_frame

                        self._filter_and_save_patches_single_pass(
                            czidoc=czidoc,
                            slide_id=id,
                            frame_id=frame_id,
                            scene_origin=(origin_x, origin_y),
                            frame_shape=(frame_height, frame_width),
                            output_dir=output_dir,
                            file_name=file_name,
                            metadata=metadata,
                        )

                    except Exception as e:
                        print(f"    Error processing frame {frame_id}: {str(e)}")
                        raise
                    finally:
                        if frame_array is not None:
                            del frame_array
                        gc.collect()
                        gc.collect()  # Run twice for thorough cleanup
                        self.log_memory_usage(f"after frame {n}")

        except Exception as e:
            print(f"Error processing {file_name}: {str(e)}")
            raise e
            
        finally:
            # Ensure cleanup
            gc.collect()

        return metadata

    def _filter_and_save_patches_single_pass(
        self,
        czidoc,
        slide_id,
        frame_id: int,
        scene_origin: Tuple[int, int],
        frame_shape: Tuple[int, int],
        output_dir: str,
        file_name: str,
        metadata: dict,
    ):
        """Stream patches directly from the CZI file and save the filtered subset."""
        origin_x, origin_y = scene_origin
        height, width = frame_shape

        frame_entry = metadata[slide_id]["frames"][f"frame_{frame_id}"]
        frame_entry["frame_origin"] = [int(origin_x), int(origin_y)]
        frame_entry["frame_shape"] = [int(height), int(width)]

        if height < self.patch_size or width < self.patch_size:
            print("    Frame smaller than patch size; skipping patch extraction for this frame.")
            return

        y_positions = range(0, height - self.patch_size + 1, self.stride)
        x_positions = range(0, width - self.patch_size + 1, self.stride)

        total_patches = len(y_positions) * len(x_positions)

        print(f"    Total potential patches: {total_patches}")

        saved_count = 0
        filtered_black_gray = 0
        filtered_tissue = 0
        processed_count = 0

        for y_rel in y_positions:
            abs_y = origin_y + y_rel
            for x_rel in x_positions:
                abs_x = origin_x + x_rel
                processed_count += 1
                patch = None
                try:
                    patch = czidoc.read(scene=frame_id, roi=(abs_x, abs_y, self.patch_size, self.patch_size))
                    if patch is None:
                        print(f"    Warning: Empty patch at ({abs_y}, {abs_x}), skipping.")
                        continue

                    patch = np.asarray(patch)
                    if patch.ndim == 2:
                        patch = np.stack((patch,) * 3, axis=-1)
                    elif patch.ndim == 3 and patch.shape[-1] == 4:
                        patch = patch[..., :3]

                    if patch.dtype != np.uint8:
                        patch = patch.astype(np.uint8, copy=False)

                    patch = np.ascontiguousarray(patch)

                    if self.is_black_or_gray_or_mix(patch):
                        filtered_black_gray += 1
                        continue

                    gray_ratio = self.is_gray_patch(patch, 175)
                    if gray_ratio > self.threshold_tissue:
                        filtered_tissue += 1
                        continue

                    patch_filename = f"{file_name}_{slide_id}_frame_{frame_id}_patch_{saved_count}.png"
                    patch_path = os.path.join(output_dir, patch_filename)

                    image_patch = Image.fromarray(patch)
                    image_patch.save(patch_path)
                    del image_patch

                    frame_entry["patches"][f"patch_{saved_count}"] = {
                        "patch_path": patch_path,
                        "patch_coordinates": [
                            int(y_rel),
                            int(x_rel),
                            int(y_rel + self.patch_size),
                            int(x_rel + self.patch_size)
                        ]
                    }

                    saved_count += 1

                    if saved_count % 10 == 0:
                        gc.collect()

                except Exception as e:
                    print(f"    Warning: Failed to process patch at ({abs_y}, {abs_x}): {str(e)}")
                finally:
                    if patch is not None:
                        del patch

                if processed_count % 50 == 0:
                    print(f"    Progress: {processed_count}/{total_patches} processed, {saved_count} saved")
                    self.check_memory_and_cleanup(threshold_mb=2500)
                    gc.collect()

        print(f"    Filtered (black/gray): {filtered_black_gray}")
        print(f"    Filtered (tissue threshold): {filtered_tissue}")
        print(f"    Final patches saved: {saved_count}")

    def save_metadata(self, metadata: dict, output_dir: str, file_name: str, folder_name: str):
        """Save metadata to JSON file"""
        base_name = os.path.splitext(file_name)[0]
        metadata_filename = os.path.join(output_dir, f"metadata_{base_name}_{folder_name}.json")
        
        try:
            with open(metadata_filename, 'w') as metadata_file:
                json.dump(metadata, metadata_file, indent=4, cls=NumpyEncoder)
            print(f"  Metadata saved: {metadata_filename}")
        except Exception as e:
            print(f"  Error saving metadata: {str(e)}")

    def create_progress_file(self, output_dir: str, folder_name: str, total_files: int, processed_files: set):
        """Create a progress tracking file"""
        progress_file = os.path.join(output_dir, f"progress_{folder_name}.json")
        progress_data = {
            "total_files": total_files,
            "processed_files": list(processed_files),
            "remaining_files": total_files - len(processed_files),
            "completion_percentage": (len(processed_files) / total_files) * 100
        }
        
        with open(progress_file, 'w') as f:
            json.dump(progress_data, f, indent=4)

    def load_existing_metadata(self, output_dir: str, folder_name: str) -> dict:
        """Load existing metadata - try combined file first, then individual files"""
        all_metadata = {}
        
        if not os.path.exists(output_dir):
            return all_metadata
        
        # First, try to load the combined metadata file if it exists
        combined_metadata_path = os.path.join(output_dir, f"metadata_{folder_name}.json")
        if os.path.exists(combined_metadata_path):
            try:
                with open(combined_metadata_path, 'r') as f:
                    all_metadata = json.load(f)
                print(f"Loaded existing combined metadata with {len(all_metadata)} slides")
                return all_metadata
            except Exception as e:
                print(f"  Warning: Could not load combined metadata: {str(e)}")
                print("  Falling back to individual metadata files...")
        
        # If no combined file, load all individual metadata files
        metadata_files = [
            f for f in os.listdir(output_dir) 
            if f.startswith("metadata_") and f.endswith(f"_{folder_name}.json")
            and not f == f"metadata_{folder_name}.json"  # Exclude combined file
        ]
        
        if not metadata_files:
            return all_metadata
        
        print(f"Loading {len(metadata_files)} existing individual metadata files...")
        
        for metadata_file in metadata_files:
            metadata_path = os.path.join(output_dir, metadata_file)
            try:
                with open(metadata_path, 'r') as f:
                    file_metadata = json.load(f)
                    all_metadata.update(file_metadata)
            except Exception as e:
                print(f"  Warning: Could not load {metadata_file}: {str(e)}")
                continue
        
        print(f"Loaded metadata for {len(all_metadata)} slides")
        return all_metadata

    def process_directory(self, directory: str, output_dir: str, folder_name: str, resume: bool = True) -> dict:
        # Load existing metadata first (if any)
        all_metadata = self.load_existing_metadata(output_dir, folder_name)
        files = [f for f in os.listdir(directory) if f.endswith('.czi')]
        
        # Ensure output directory exists before creating progress file
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        if resume:
            processed_files = self.get_processed_files(output_dir, folder_name)
            files_to_process = [f for f in files if f not in processed_files]
            
            print(f"Found {len(processed_files)} already processed files")
            print(f"Remaining files to process: {len(files_to_process)}")
            
            if processed_files:
                print("Already processed files:")
                for pf in sorted(processed_files):
                    print(f"  ✓ {pf}")
        else:
            files_to_process = files
            processed_files = set()
        
        self.create_progress_file(output_dir, folder_name, len(files), processed_files)
        
        if not files_to_process:
            print("All files have already been processed!")
            return all_metadata
        
        print(f"\nProcessing {len(files_to_process)} files...")
        
        for i, file in enumerate(files_to_process):
            file_path = os.path.join(directory, file)
            print(f"\n[{i+1}/{len(files_to_process)}] Processing: {file}")
            
            try:
                # Process individual file
                metadata = self.process_czi_file(file_path, output_dir)
                
                # Save metadata for this individual file
                self.save_metadata(metadata, output_dir, file, folder_name)
                
                # Add to combined metadata
                all_metadata.update(metadata)
                
                # Update progress
                processed_files.add(file)
                self.create_progress_file(output_dir, folder_name, len(files), processed_files)
                
                print(f"✓ Successfully processed: {file}")
                
            except Exception as e:
                print(f"✗ Failed to process {file}: {str(e)}")
                print("You can resume processing later - progress has been saved.")
                continue
            
            finally:
                # Force aggressive cleanup after each file
                gc.collect()
                gc.collect()  # Run twice for more thorough cleanup
                self.log_memory_usage(f"after processing {file}")
        
        return all_metadata


# Main execution
patch_size = 256
stride = 128

folder_name = f"patches_{patch_size}_over_new_noMask"

processor = PatchProcessor(patch_size=patch_size, stride=stride, threshold_tissue=0.3, save_frame=False)
directory_path = "/path/to/your/wsi_directory/"  # <-- set your CZI files directory  
output_directory = f"/path/to/your/output/{folder_name}"  # <-- set your output directory 

print("Starting patch processing with resume capability...")
processor.log_memory_usage("start")

# Process all files with resume capability (set resume=False to start fresh)
all_metadata = processor.process_directory(directory_path, output_directory, folder_name, resume=True)

# Save combined metadata at the end (only if we have new data)
metadata_filename = os.path.join(output_directory, f"metadata_{folder_name}.json")
with open(metadata_filename, 'w') as metadata_file:
    json.dump(all_metadata, metadata_file, indent=4, cls=NumpyEncoder)

print(f"\nCombined metadata saved: {metadata_filename}")
processor.log_memory_usage("end")
print("\nProcessing complete!")
