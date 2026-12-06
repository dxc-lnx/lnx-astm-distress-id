"""
Run this script after running "gen_dis_sum_from_labels.py" in the root of this project and 
after running "build_project_deliverables.py" 
It will replace the generated gt_masks images in the deliverables with the ones from 
the gt_masks folder, matching by day, video name, and frame number.
Make sure you want to do this for deliverables before running this script, as it will overwrite files.

"""
import re
import shutil
from pathlib import Path
from typing import Dict, Tuple, Optional

# Configuration
gt_masks_images_root = Path("/mnt/data0/projects/pro1-pave-distresses/output/2026-05-06/project_12_export_tasks_1778125652")
deliverable_root = Path("/mnt/data0/projects/pro1-pave-distresses/deliverables/2026spring")


def parse_gt_masks_filename(filename: str) -> Optional[Tuple[str, str, int]]:
    """
    Parse gt_masks filename to extract day, video name, and frame number.
    
    Expected format: {Group}_{Date}__{VideoPrefix}_{VideoName}.MP4__{FramePattern}__{suffix}.jpg
    Example: Group6_2026-04-18__chico_GX010276.MP4__st_td_frame_132__overlay.jpg
    
    Returns: (day, video_name, frame_num) or None if parsing fails
    """
    # Match: Group\d+_YYYY-MM-DD__..._GX\d+.MP4__..._frame_\d+__...
    pattern = r'Group\d+_(\d{4}-\d{2}-\d{2})__.*?_(GX\d+)\.MP4__.*?frame_(\d+)__'
    match = re.search(pattern, filename)
    if match:
        day = match.group(1)
        video = match.group(2).upper()
        frame_num = int(match.group(3))
        return (day, video, frame_num)
    return None


def extract_deliverable_metadata(file_path: Path, deliverable_root: Path) -> Optional[Tuple[str, str, int]]:
    """
    Extract day, video name, and frame number from a deliverable image path.
    
    Expected structure: deliverables/2026spring/{GroupDir}_{Date}/{VideoDir}.MP4/processed_frames/{ResultsDir}/{FrameFile}.jpg
    Example: deliverables/2026spring/Group6_2026-04-18/GX010276.MP4/processed_frames/Results_04-07-2026/chico_res_st_td_frame_132.jpg
    
    Returns: (day, video_name, frame_num) or None if parsing fails
    """
    try:
        parts = file_path.parts
        
        # Extract day from group directory name (e.g., "Group6_2026-04-18")
        group_dir = None
        for part in parts:
            if part.startswith("Group") and "_" in part:
                group_dir = part
                break
        
        if not group_dir:
            return None
        
        day_match = re.search(r'_(\d{4}-\d{2}-\d{2})$', group_dir)
        if not day_match:
            return None
        day = day_match.group(1)
        
        # Extract video name from directory (e.g., "GX010276.MP4")
        video_match = None
        for part in parts:
            if re.match(r'GX\d+\.MP4', part, re.IGNORECASE):
                video_match = re.match(r'(GX\d+)', part, re.IGNORECASE)
                break
        
        if not video_match:
            return None
        video = video_match.group(1).upper()
        
        # Extract frame number from filename
        filename = file_path.name
        # Try multiple frame filename patterns: res_st_td_frame_<n>, __st_td_frame_<n>, st_td_frame_<n>, frame_<n>
        frame_patterns = [
            r'res_st_td_frame_(\d+)',
            r'__st_td_frame_(\d+)',
            r'st_td_frame_(\d+)',
            r'frame_(\d+)',
        ]
        
        for pattern in frame_patterns:
            frame_match = re.search(pattern, filename)
            if frame_match:
                frame_num = int(frame_match.group(1))
                return (day, video, frame_num)
        
        return None
    except (IndexError, AttributeError):
        return None


def build_gt_masks_map(gt_masks_root: Path) -> Dict[Tuple[str, str, int], Path]:
    """
    Build a lookup map of gt_masks images: {(day, video, frame_num): source_path}
    
    Searches for images directly under any folder named 'gt_masks' (recursively).
    """
    lookup_map = {}
    unparseable = []
    
    if not gt_masks_root.exists():
        print(f"Error: gt_masks root directory not found: {gt_masks_root}")
        return lookup_map
    
    # Find all directories named 'gt_masks' (including the root if it matches)
    gt_masks_dirs = []
    if gt_masks_root.name == "gt_masks":
        gt_masks_dirs.append(gt_masks_root)
    
    # Find all subdirectories named 'gt_masks'
    for dir_path in gt_masks_root.rglob("gt_masks"):
        if dir_path.is_dir():
            gt_masks_dirs.append(dir_path)
    
    print(f"[GT_MASKS] Found {len(gt_masks_dirs)} gt_masks directories")
    
    # Process images directly in each gt_masks directory (not in subfolders)
    for gt_masks_dir in gt_masks_dirs:
        for file_path in gt_masks_dir.glob("*.jpg"):
            filename = file_path.name
            metadata = parse_gt_masks_filename(filename)
            
            if metadata:
                key = metadata
                if key in lookup_map:
                    print(f"Warning: Duplicate metadata {key} found in {file_path} (already have {lookup_map[key]})")
                lookup_map[key] = file_path
            else:
                unparseable.append(filename)
    
    print(f"[GT_MASKS] Parsed {len(lookup_map)} images from {len(gt_masks_dirs)} gt_masks directories")
    if unparseable:
        print(f"[GT_MASKS] Warning: {len(unparseable)} unparseable filenames:")
        for fname in unparseable:
            print(f"  - {fname}")
    
    return lookup_map


def replace_images(gt_masks_map: Dict[Tuple[str, str, int], Path], deliverable_root: Path) -> None:
    """
    Walk deliverables directory and replace matching images from gt_masks.
    """
    replaced_count = 0
    skipped_count = 0
    failed_count = 0
    
    # Walk all image files in deliverables
    for file_path in deliverable_root.rglob("*.jpg"):
        metadata = extract_deliverable_metadata(file_path, deliverable_root)
        
        if not metadata:
            skipped_count += 1
            continue
        
        # Look up in gt_masks map
        if metadata in gt_masks_map:
            source_path = gt_masks_map[metadata]
            try:
                # Copy source to destination, overwriting (keeps destination filename)
                shutil.copy2(source_path, file_path)
                replaced_count += 1
                print(f"✓ Replaced: {file_path.relative_to(deliverable_root)}")
            except Exception as e:
                failed_count += 1
                print(f"✗ Failed to replace {file_path}: {e}")
        else:
            skipped_count += 1
    
    # Report results
    print("\n" + "=" * 70)
    print(f"SUMMARY: {replaced_count} images replaced, {skipped_count} images not found, {failed_count} failed")
    print("=" * 70)


def main():
    """Main entry point."""
    print(f"Starting GT masks replacement...")
    print(f"GT masks source: {gt_masks_images_root.absolute()}")
    print(f"Deliverables target: {deliverable_root.absolute()}")
    print()
    
    # Phase 1: Build lookup map from gt_masks
    gt_masks_map = build_gt_masks_map(gt_masks_images_root)
    
    if not gt_masks_map:
        print("Error: No gt_masks images found. Aborting.")
        return
    
    print()
    
    # Phase 2: Walk deliverables and replace matching images
    replace_images(gt_masks_map, deliverable_root)


if __name__ == "__main__":
    main()
