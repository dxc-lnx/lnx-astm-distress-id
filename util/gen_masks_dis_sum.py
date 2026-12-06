# Obain new labels files from Roboflow. Replace the old labels files with new ones.
# Take the new labels from label folder, generate gt_masks overlays, and update predict_DC.csv
# Update the partial image size, with image length (height) and width.
# 
from skimage.morphology import skeletonize
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd
import piexif
import shutil
import cv2
import csv
import os
import re

from shapely.geometry import Polygon

# Folders using full PATH.
base_result_folder = '/home/dxcheng/mtc-distress-id/outputimages/2025-10-24Richmond/1016202544453PMGX010288.MP4/1016202544453PMGX010288.MP4/processed_frames/Results11-8-2025'  # Base folder for results
image_folder = os.path.join(base_result_folder, 'images')  # Path to the image folder
label_folder = os.path.join(base_result_folder, 'labels')  # Path to the label folder
output_folder = os.path.join(base_result_folder, 'gt_masks')  # Output folder for overlays
generate_overlays = True  # Set to True to generate overlay images
run_ravel_weather=True # set to True if you want to run raveling and weathering model
run_pothole=False # set to True if you want to run pothole model
input_img_size = 1200  # Original image size (assumed square)
# Toggle: keep a copy in gt_masks after replacing source?
KEEP_OVERLAY_COPY = True  # set True if you want to keep the jpg in gt_masks as well
STAT_MODE = "tiles"  # use 144-cell 'tiles' units 12 ft x12 ft for stats, or "full" for full image units
predict_dc_csv = "predict_DC1.csv"  # name of the CSV file to update
PX_TO_FT = 12.0 / 640.0  # 0.01875 ft per pixel


# Ensure the output directory exists
os.makedirs(output_folder, exist_ok=True)

Alligator_H = 0
Alligator_L = 1
Alligator_M = 2
Block_H = 3
Block_L = 4
Block_M = 5
L_T_H = 6
L_T_L = 7
L_T_M = 8
Patch_H = 9
Patch_L = 10
Patch_M = 11
Ravel_H = 12
Ravel_M = 13
Weather_H = 14
Weather_M = 15
if run_ravel_weather:
    Weather_No = 16 # weather no is 16
# Weather_L = 16 # weather low is not used yet.
if run_pothole:
    Pothole = 17 # pothole class is 17

THRESHOLD = 0.01 #confidence threshold for detection
# alligator_color = (255, 0, 0)
# longtrans_color = (0, 255, 0)
# bricks_color = (0, 0, 255)
# CV2 uses BGR by default, so we define the colors for each distress type in BGR format.
Alligator_H_C = (255, 0, 255) #color for alligator high is magenta
Alligator_L_C = (114, 128, 250) #color for alligator low is light salmon
Alligator_M_C = (0, 0, 250) #color for alligator medium is red
Block_H_C = (45, 171, 205) #color for block high is dark goldenrod
Block_L_C = (220, 245, 245)  #color for block low is beige
Block_M_C = (0, 255, 255) #color for block medium is yellow
L_T_H_C = (0, 165, 255) #color for long transverse high is orange
L_T_L_C = (170, 252, 83) #color for long transverse low is aquamarine
L_T_M_C = (0, 255, 0) #color for long transverse medium is green
Patch_H_C = (128, 0, 0) #color for patch high is dark blue
Patch_L_C = (255, 181, 77) #color for patch low is light blue
Patch_M_C = (255, 0, 0) #color for patch medium is blue
Ravel_H_C = (0, 63, 123) #color for ravel high is brown
Ravel_M_C = (129, 166, 196) #color for ravel medium is light brown
Weather_H_C = (110, 255, 110) #color for ravel high is light green    
Weather_M_C = (184, 205, 239) #color for ravel medium is light tan
# Weather_L_C = (150, 150, 150) #color for weather low is gray. Not used yet.
if run_ravel_weather:
    Weather_No_C = (0, 200, 200) #color for weather no is dark cyan
if run_pothole:
    Pothole_C = (0, 0, 200) #color for pothole high is dark red


CLASS_INFO = {
    Alligator_H: ("Alligator_H", Alligator_H_C),
    Alligator_L: ("Alligator_L", Alligator_L_C),
    Alligator_M: ("Alligator_M", Alligator_M_C),
    Block_H:     ("Block_H",     Block_H_C),
    Block_L:     ("Block_L",     Block_L_C),
    Block_M:     ("Block_M",     Block_M_C),
    L_T_H:       ("L_T_H",       L_T_H_C),
    L_T_L:       ("L_T_L",       L_T_L_C),
    L_T_M:       ("L_T_M",       L_T_M_C),
    Patch_H:     ("Patch_H",     Patch_H_C),
    Patch_L:     ("Patch_L",     Patch_L_C),
    Patch_M:     ("Patch_M",     Patch_M_C),
    Ravel_H:     ("Ravel_H",     Ravel_H_C),
    Ravel_M:     ("Ravel_M",     Ravel_M_C),
    Weather_H:   ("Weather_H",   Weather_H_C),
    Weather_M:   ("Weather_M",   Weather_M_C),
}
if run_ravel_weather:
    CLASS_INFO[Weather_No] = ("Weather_No", Weather_No_C)
if run_pothole:
    CLASS_INFO[Pothole]    = ("Pothole",    Pothole_C)

# classes considered "crack-like" for length calculation
# ---- 1) crack classes now include Alligator_L ----
CRACK_CLASSES = {L_T_H, L_T_M, L_T_L, Alligator_L}


def calculate_crack_length(mask):

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3)))  # Remove noise

    # Skeletonize the mask to get a single-pixel-wide line representation
    skeleton = skeletonize(mask // 255).astype(np.uint8)
    
    # Calculate the length by counting non-zero pixels in the skeleton
    length = np.sum(skeleton)
   
    return length


import subprocess
#sudo apt install libimage-exiftool-perl
# The function copy_gps_with_exiftool copies GPS information from the source image to the target image using the exiftool command-line tool.
def copy_gps_with_exiftool(source_image_path, target_image_path):
    command = [
        "exiftool",
        "-tagsfromfile", source_image_path,
        "-gps:all",
        target_image_path,
        "-overwrite_original"
    ]
    subprocess.run(command)
    print(f"GPS information copied from {source_image_path} to {target_image_path}")



def apply_transparent_mask_with_centered_label(image, mask, color, class_name, transparency=0.3, 
                                               label_bg_alpha=0.3, font_scale=0.5):
  
    # Ensure mask is single-channel and binary
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = (mask > 0).astype(np.uint8) * 255
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Create colored mask
    color_mask = np.zeros_like(image)
    color_mask[:] = color
    # Blend mask with image
    blended = cv2.addWeighted(color_mask, transparency, image, 1-transparency, 0)
    result = np.where(mask[:, :, None] > 0, blended, image)
    # Label parameters
    font = cv2.FONT_HERSHEY_SIMPLEX
    # font_scale = 0.5
    thickness = 1
    text_color = (255, 255, 255)  # White text
    bg_color = (0, 0, 0)  # Black background
    for cnt in contours:
        if cv2.contourArea(cnt) > 100:
            # Get contour center
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                # Get text size
                (text_width, text_height), _ = cv2.getTextSize(
                    class_name, font, font_scale, thickness)
                # Calculate text position
                text_x = cX - text_width // 2
                text_y = cY + text_height // 2
                # Ensure text stays within image
                text_x = max(0, min(text_x, image.shape[1] - text_width))
                text_y = max(text_height, min(text_y, image.shape[0]))
                # Coordinates for background rectangle
                x1, y1 = text_x - 2, text_y - text_height - 2
                x2, y2 = text_x + text_width + 2, text_y + 2
                # Create overlay for semi-transparent background
                overlay = result.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
                # Blend the overlay with original
                result = cv2.addWeighted(overlay, label_bg_alpha, 
                                       result, 1 - label_bg_alpha, 0)
                # Draw the text (fully opaque)
                cv2.putText(result, class_name, 
                          (text_x, text_y), 
                          font, font_scale, text_color, thickness)
    
    return result

# This function cleans the mask by applying morphological operations to remove small noise and fill small holes.
# It uses an elliptical kernel of a specified size to perform opening and closing operations on the mask
# to enhance the quality of the mask. the kernel size can be adjusted to control the extent of noise removal and hole filling for L&T vs Alligator
def clean_mask(mask, kernel_size=5):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    # Remove small noise (white specks)
    mask_opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Fill small holes in white objects
    mask_closed = cv2.morphologyEx(mask_opened, cv2.MORPH_CLOSE, kernel)

    return mask_closed



def _parse_label_file_to_polygons(label_file_path, input_img_size):
    """
    Returns: list of tuples (cls_id:int, polygon_pixels: np.ndarray Nx2 in PIXELS for the original image size).
             Supports both normalized [0..1] and absolute pixel coords in the file.
    """
    polys = []
    if not os.path.exists(label_file_path):
        return polys

    with open(label_file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                cls_id = int(float(parts[0]))
            except:
                # skip malformed line
                continue

            coords = np.array(list(map(float, parts[1:])), dtype=np.float32)
            if coords.size < 6 or coords.size % 2 != 0:
                # need at least 3 points (x,y)*3
                continue
            pts = coords.reshape(-1, 2)

            # Detect normalization: if most coords <= 1.0, treat as normalized.
            if np.nanmax(pts) <= 1.001:
                pts = pts * float(input_img_size)

            polys.append((cls_id, pts))
    return polys


def _resize_image_if_exists(image_file_path, out_size=(640, 640)):
    if image_file_path and os.path.exists(image_file_path):
        img = cv2.imread(image_file_path, cv2.IMREAD_COLOR)
        if img is not None:
            return cv2.resize(img, out_size, interpolation=cv2.INTER_AREA)
    # fallback to black if not available
    return np.zeros((out_size[1], out_size[0], 3), dtype=np.uint8)


def _candidate_source_paths_for_overlay(overlay_path: str) -> list[str]:
    """
    Given: <.../gt_masks>/<...>__st_td_frame_<n>__overlay.jpg
    Return: [ <parent_dir>/res_st_td_frame_<n>.jpg ]
    """
    basename = os.path.basename(overlay_path)
    m = re.search(r'__st_td_frame_(\d+)__overlay\.jpg$', basename)
    if not m:
        return []

    idx = m.group(1)
    parent_dir = os.path.dirname(os.path.dirname(overlay_path))
    src_name = f"res_st_td_frame_{idx}.jpg"
    return [os.path.join(parent_dir, src_name)]

def _find_existing_source_for_overlay(overlay_path: str) -> str | None:
    for p in _candidate_source_paths_for_overlay(overlay_path):
        if os.path.exists(p):
            return p
    return None

def transfer_gps_and_replace_source(overlay_path: str) -> str | None:
    """
    - Finds the matching 'res_st_td_frame_<n>.jpg' for the given overlay.
    - Copies GPS EXIF from source -> overlay.
    - Replaces the source file with the updated overlay.
    Returns: final path of the replaced source (or None if not found).
    """
    src = _find_existing_source_for_overlay(overlay_path)
    if not src:
        print(f"[INFO] No matching source image found for overlay: {overlay_path}")
        return None

    # Copy GPS from source -> overlay
    try:
        copy_gps_with_exiftool(src, overlay_path)
    except Exception as e:
        print(f"[WARN] EXIF copy failed ({src} -> {overlay_path}): {e}")

    # Replace source with the overlay content
    try:
        if KEEP_OVERLAY_COPY:
            # copy overlay over source, keep original overlay
            shutil.copy2(overlay_path, src)
        else:
            # atomic move: overlay now lives at 'src' path; overlay_path removed
            os.replace(overlay_path, src)
    except Exception as e:
        print(f"[WARN] Failed to replace source with overlay: {e}")
        return None

    return src

DISTRESS_COLUMNS = [
    "Alligator-H","Alligator-L","Alligator-M",
    "Block-H","Block-L","Block-M",
    "L-T-H","L-T-L","L-T-M",
    "Patch-H","Patch-L","Patch-M",
    "Ravel-H","Ravel-M",
    "Weather-H","Weather-M","Weather-L",
    "Pothole",
]

CSV_COLUMNS = [
    "Image-Name",
    *DISTRESS_COLUMNS,
    "Latitude","Longitude",
]

def _len_col_name_for_cid(cid: int) -> str:
    base = CID_TO_CSV.get(cid, str(cid)).replace("_", "-")
    return f"{base}-Len-ft"

def _calc_length_feet_for_crack_classes(class_bin_masks: dict) -> dict:
    """Return { '<CSV-name>-Len-ft': float } for each class in CRACK_CLASSES."""
    out = {}
    if not class_bin_masks:
        return out
    for cid in CRACK_CLASSES:
        if cid not in class_bin_masks:
            continue
        mask = class_bin_masks[cid]
        if mask is None or mask.size == 0 or not mask.any():
            feet = 0.0
        else:
            px = int(calculate_crack_length(mask))
            feet = round(px * PX_TO_FT, 1)
        out[_len_col_name_for_cid(cid)] = feet
    return out

def _update_predict_dc_csv(
    parent_dir: str,
    res_filename: str,
    per_class_summary: dict,
    final_image_path: str | None = None,
    class_bin_masks: dict | None = None,):
    """
    Updates ONLY distress & crack-length columns in parent_dir/<predict_dc_csv>.
    Row match is determined by searching Image-Name for:
      - res_filename
      - final_image_path
      - basename(final_image_path)
      - substring matches in either direction.
    Image-Name / Latitude / Longitude are NOT modified.
    If no match, a new row is appended (Image-Name set to res_filename if given,
    else basename(final_image_path)).
    Also writes per-class crack lengths (feet) for CRACK_CLASSES with columns '<CSV-name>-Len-ft'.
    """
    try:
        csv_path = os.path.join(parent_dir, predict_dc_csv)

        # 1) Build distress "tiles" from summary
        values = {k: 0 for k in DISTRESS_COLUMNS}
        for k, v in per_class_summary.get("values", {}).items():
            if k in values:
                values[k] = int(v)

        # 2) Weather-L with your extended formula (includes Patch H/M/L)
        GRID_CELLS = 144
        weather_no = int(per_class_summary.get("weather_no", 0))
        weather_h  = int(values.get("Weather-H", 0))
        weather_m  = int(values.get("Weather-M", 0))
        ravel_h    = int(values.get("Ravel-H", 0))
        ravel_m    = int(values.get("Ravel-M", 0))
        patch_h    = int(values.get("Patch-H", 0))
        patch_m    = int(values.get("Patch-M", 0))
        patch_l    = int(values.get("Patch-L", 0))
        values["Weather-L"] = max(
            0,
            min(
                GRID_CELLS,
                GRID_CELLS - (weather_h + weather_m + weather_no + ravel_h + ravel_m + patch_h + patch_m + patch_l),
            ),
        )

        # 3) Crack lengths (feet) for CRACK_CLASSES
        length_cols = _calc_length_feet_for_crack_classes(class_bin_masks)

        # 4) Load or initialize CSV
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
        else:
            df = pd.DataFrame(columns=CSV_COLUMNS)

        # Ensure base columns exist
        for c in CSV_COLUMNS:
            if c not in df.columns:
                df[c] = 0
        # Ensure crack-length columns exist

        # 5) Build match mask on Image-Name
        if len(df) > 0 and "Image-Name" in df.columns:
            s = df["Image-Name"].astype(str).fillna("")
            # normalize slashes + lowercase for robust matching
            s2 = s.str.replace("\\", "/", regex=False).str.lower()
            mask = pd.Series(False, index=df.index)

            candidates = []
            if res_filename:
                candidates.append(str(res_filename))
            if final_image_path:
                candidates.append(str(final_image_path))
                candidates.append(os.path.basename(str(final_image_path)))

            for cand in [c for c in candidates if c]:
                c2 = os.path.normpath(str(cand)).replace("\\", "/").lower()
                # exact or substring match (treat pattern as literal text)
                mask |= s2.eq(c2) | s2.str.contains(c2, regex=False, na=False)
        else:
            mask = pd.Series(False, index=df.index)  # align with df index

        # 6) Upsert: update distress columns + length columns only
        if mask.any():
            # 6a) Update: first write normal distress columns, then OVERRIDE crack classes with length (feet)
            for col in DISTRESS_COLUMNS:
                df.loc[mask, col] = values.get(col, 0)

            # OVERRIDE for crack classes: set base columns from length (feet)
            for cid in CRACK_CLASSES:
                base_col = CID_TO_CSV.get(cid)           # e.g. "L-T-L", "Alligator-L"
                len_col  = _len_col_name_for_cid(cid)    # e.g. "L-T-L-Len-ft"
                if base_col in df.columns:
                    df.loc[mask, base_col] = length_cols.get(len_col, 0.0)  # feet (float)
            
                # build a condition for the matched rows with Length < 12
                len_num = pd.to_numeric(df["Length"], errors="coerce").fillna(0)
                wid_num = pd.to_numeric(df["Width"], errors="coerce").fillna(0)
                cond = mask & (len_num < 12)

                # compute Weather-L only for rows satisfying 'cond'
                df.loc[cond, "Weather-L"] = (
                    (len_num[cond] * wid_num[cond])
                    - (
                        df.loc[cond, "Weather-H"].fillna(0)
                        + df.loc[cond, "Weather-M"].fillna(0)
                        + df.loc[cond, "Ravel-H"].fillna(0)
                        + df.loc[cond, "Ravel-M"].fillna(0)
                        + df.loc[cond, "Patch-H"].fillna(0)
                        + df.loc[cond, "Patch-M"].fillna(0)
                        + df.loc[cond, "Patch-L"].fillna(0)
                    )
                ).clip(lower=0)

        # 6b) Insert new row
        else:
            new_row = {col: 0 for col in df.columns}
            new_row["Image-Name"] = (res_filename or (os.path.basename(final_image_path) if final_image_path else ""))

            # Start with normal distress values
            for col in DISTRESS_COLUMNS:
                new_row[col] = values.get(col, 0)

            # OVERRIDE crack classes with their length (feet)
            for cid in CRACK_CLASSES:
                base_col = CID_TO_CSV.get(cid)
                len_col  = _len_col_name_for_cid(cid)
                if base_col:
                    # ensure columns exist
                    if base_col not in new_row:
                        new_row[base_col] = 0.0
                    new_row[base_col] = length_cols.get(len_col, 0.0)  # feet (float)


            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(csv_path, index=False)
        print(f"[OK] Updated {csv_path} (distress + crack lengths)")
    except Exception as e:
        print(f"[ERROR] Failed to update {predict_dc_csv} in {parent_dir}: {e}")
        raise

# --- Use tiles (0..144) for all distress numbers ---
STAT_MODE = "tiles"    # alternatives: "pixels", "polygons"
GRID_CELLS = 144
TARGET_SIZE = 640
TOTAL_PIXELS = TARGET_SIZE * TARGET_SIZE

# Map internal class IDs -> your CSV column names
CID_TO_CSV = {
    Alligator_H: "Alligator-H",
    Alligator_L: "Alligator-L",
    Alligator_M: "Alligator-M",
    Block_H:     "Block-H",
    Block_L:     "Block-L",
    Block_M:     "Block-M",
    L_T_H:       "L-T-H",
    L_T_L:       "L-T-L",
    L_T_M:       "L-T-M",
    Patch_H:     "Patch-H",
    Patch_L:     "Patch-L",
    Patch_M:     "Patch-M",
    Ravel_H:     "Ravel-H",
    Ravel_M:     "Ravel-M",
    Weather_H:   "Weather-H",
    Weather_M:   "Weather-M",
}
if run_pothole:
    CID_TO_CSV[Pothole] = "Pothole"

# Distress columns we write into predict_DC.csv (do NOT include Image-Name/Latitude/Longitude)
DISTRESS_COLUMNS = [
    "Alligator-H","Alligator-L","Alligator-M",
    "Block-H","Block-L","Block-M",
    "L-T-H","L-T-L","L-T-M",
    "Patch-H","Patch-L","Patch-M",
    "Ravel-H","Ravel-M",
    "Weather-H","Weather-M","Weather-L",
]
if run_pothole:
    DISTRESS_COLUMNS.append("Pothole")


def _image_stem_to_res_filename(img_stem: str) -> str:
    """
    Convert <...>__st_td_frame_<n>  ->  res_st_td_frame_<n>.jpg
    Falls back to <stem>.jpg if <n> not found.
    """
    m = re.search(r'__st_td_frame_(\d+)$', img_stem)
    idx = m.group(1) if m else None
    return f"res_st_td_frame_{idx}.jpg" if idx else f"{img_stem}.jpg"


def _class_value_from_mask(mask: np.ndarray, poly_count: int) -> int:
    """
    Convert a class mask to the CSV value according to STAT_MODE.
    - tiles: round(144 * area_fraction)
    - pixels: raw pixel area at 640x640
    - polygons: polygon count
    """
    if STAT_MODE == "pixels":
        return int(cv2.countNonZero(mask))
    if STAT_MODE == "polygons":
        return int(poly_count)
    # default: tiles
    area_px = int(cv2.countNonZero(mask))
    return int(round(GRID_CELLS * (area_px / float(TOTAL_PIXELS))))


def _collect_summary_from_masks(class_bin_masks: dict, class_counts: dict) -> dict:
    """
    Build per-image distress summary for predict_DC.csv.
    Returns:
      {
        "values": {<csv distress col>: int, ...},   # excludes Image-Name/Lat/Long
        "weather_no": int                           # tiles/pixels/polygons for Weather_No (no CSV column)
      }
    """
    # Initialize all distress columns to 0
    values = {k: 0 for k in DISTRESS_COLUMNS}
    weather_no_val = 0

    # Identify the class_id (if any) whose CLASS_INFO name is "Weather_No"
    weather_no_cid = None
    for cid, (name, _) in CLASS_INFO.items():
        if name == "Weather_No":
            weather_no_cid = cid
            break

    for cid, mask in class_bin_masks.items():
        if cid not in CLASS_INFO:
            continue

        poly_count = int(class_counts.get(cid, 0))
        present = np.count_nonzero(mask) > 0
        val = _class_value_from_mask(mask, poly_count) if present else 0

        # If this is a class we map into the CSV, store it
        csv_col = CID_TO_CSV.get(cid)
        if csv_col is not None and csv_col in values:
            values[csv_col] = int(val)

        # Capture Weather_No (not a CSV column, but needed for Weather-L formula)
        if weather_no_cid is not None and cid == weather_no_cid:
            weather_no_val = int(val)

    return {"values": values, "weather_no": weather_no_val}


# Per-class font scales (tweak as you like)
FONT_SCALES = {
    Alligator_H: 0.55,
    Alligator_M: 0.55,
    Alligator_L: 0.55,   # also in CRACK_CLASSES

    Block_H:     0.50,
    Block_M:     0.50,
    Block_L:     0.50,

    L_T_H:       0.45,   # long name -> slightly smaller
    L_T_M:       0.45,
    L_T_L:       0.45,

    Patch_H:     0.50,
    Patch_M:     0.50,
    Patch_L:     0.50,

    Ravel_H:     0.48,
    Ravel_M:     0.48,

    Weather_H:   0.46,
    Weather_M:   0.46,
}
if run_ravel_weather:
    FONT_SCALES[Weather_No] = 0.46
if run_pothole:
    FONT_SCALES[Pothole] = 0.50


def overlay_mask_from_label_file(label_file_path, image_file_path, output_folder):
    """
    - Reads polygons from label file (YOLO-seg style).
    - Builds per-class 640x640 binary masks and composites a colored overlay on the resized image.
    - Writes one overlay image per input (JPG).

    Returns: path to saved overlay image.
    """
    os.makedirs(output_folder, exist_ok=True)

    # Load base image (or black) and resize to 640x640
    base_img = _resize_image_if_exists(image_file_path, out_size=(640, 640))
    overlay_img = base_img.copy()

    # Read polygons (original pixel coords), scale to 640
    polys = _parse_label_file_to_polygons(label_file_path, input_img_size)

    # Per-class binary masks in 640x640 (single-channel). Not saved; only used for stats + overlay.
    class_bin_masks = {cid: np.zeros((640, 640), dtype=np.uint8) for cid in CLASS_INFO.keys()}
    class_counts = {cid: 0 for cid in CLASS_INFO.keys()}

    scale = 640.0 / float(input_img_size)

    for cls_id, poly_pix in polys:
        if cls_id not in CLASS_INFO:
            continue

        # Clamp before scaling
        poly_pix = np.clip(poly_pix, 0, float(input_img_size) - 1)

        # Scale and clamp to target bounds
        poly_640 = np.round(poly_pix * scale).astype(np.int32)
        poly_640[:, 0] = np.clip(poly_640[:, 0], 0, 639)
        poly_640[:, 1] = np.clip(poly_640[:, 1], 0, 639)

        if poly_640.shape[0] < 3 or np.any(np.isnan(poly_640)):
            continue

        cv2.fillPoly(class_bin_masks[cls_id], [poly_640], 255)
        class_counts[cls_id] += 1

    # Clean masks
    for cid in class_bin_masks:
        class_bin_masks[cid] = clean_mask(class_bin_masks[cid], kernel_size=5)

    # Composite overlay (draw cracks last so labels aren’t buried)
    draw_order = [cid for cid in sorted(class_bin_masks.keys()) if cid not in CRACK_CLASSES]
    draw_order += [cid for cid in sorted(class_bin_masks.keys()) if cid in CRACK_CLASSES]

    for cid in draw_order:
        mask = class_bin_masks[cid]
        if np.count_nonzero(mask) == 0:
            continue
        class_name, color = CLASS_INFO[cid]
        font_scale = FONT_SCALES.get(cid, 0.50)

        overlay_img = apply_transparent_mask_with_centered_label(
            overlay_img,
            mask,
            color,
            class_name,
            transparency=0.3,
            label_bg_alpha=0.3,
            font_scale=font_scale
        )

    # Stats + CSV (per-class)
    img_stem = os.path.splitext(os.path.basename(image_file_path if image_file_path else label_file_path))[0]

    for cid, mask in class_bin_masks.items():
        if np.count_nonzero(mask) == 0:
            continue
        class_name, _ = CLASS_INFO[cid]

    # Optional: totals
    total_area_sum = 0
    total_crack_len_sum = 0
    union_mask_all = np.zeros((640, 640), dtype=np.uint8)
    union_mask_crack = np.zeros((640, 640), dtype=np.uint8)

    for cid, mask in class_bin_masks.items():
        if np.count_nonzero(mask) == 0:
            continue
        total_area_sum += int(cv2.countNonZero(mask))
        union_mask_all = cv2.bitwise_or(union_mask_all, mask)
        if cid in CRACK_CLASSES:
            total_crack_len_sum += int(calculate_crack_length(mask))
            union_mask_crack = cv2.bitwise_or(union_mask_crack, mask)

    # Save the combined overlay image as JPG
    overlay_path = os.path.join(output_folder, f"{img_stem}__overlay.jpg")
    # Optionally tweak quality (default ~95). Set optimize for smaller size.
    cv2.imwrite(overlay_path, overlay_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95, int(cv2.IMWRITE_JPEG_OPTIMIZE), 1])

    # Copy GPS & replace the source image (parent dir has res_st_td_frame_<n>.jpg)
    replaced_path = transfer_gps_and_replace_source(overlay_path)
    final_image_path = replaced_path or overlay_path

    # ---- NEW: update predict_DC.csv in the parent dir ----
    parent_dir = os.path.dirname(os.path.dirname(overlay_path))
    res_filename = _image_stem_to_res_filename(img_stem)

    # Build per-class summary (includes Weather_No for formula)
    per_class_summary = _collect_summary_from_masks(class_bin_masks, class_counts)

    # Write/update CSV row
    _update_predict_dc_csv(
        parent_dir=parent_dir,
        res_filename=res_filename,
        per_class_summary=per_class_summary,
        final_image_path=final_image_path,   # or None
        class_bin_masks=class_bin_masks      # needed for crack lengths
    )

    return final_image_path



# -------------------- DRIVER: iterate folders & write CSV --------------------
import re

def _rf_to_target_label_name(rf_name: str) -> str:
    """
    Map an RF label filename to its canonical non-RF target filename.

    Example:
      2025-10-24Richmond__1016202544313PMGX010281_MP4__st_td_frame_1_jpg.rf.dd2014302117a8f3c40b3dea70c4c321.txt
      -> 2025-10-24Richmond__1016202544313PMGX010281.MP4__st_td_frame_1.txt
    """
    # 1) Strip the RF tail: __st_td_frame_<n>_jpg.rf.<hash>.txt -> __st_td_frame_<n>.txt
    name = re.sub(r'__st_td_frame_(\d+)_jpg\.rf\.[^.]+\.txt$', r'__st_td_frame_\1.txt', rf_name)

    # 2) Normalize video token: “…_MP4__st_td_frame_” -> “… .MP4__st_td_frame_”
    #    (works even if the exporter emits lowercase)
    name = re.sub(r'_([Mm][Pp]4)(__st_td_frame_)', r'.MP4\2', name)

    return name

def _collect_filtered_label_files(label_folder: str, *, overwrite: bool = True, backup: bool = False) -> list[str]:
    """
    If any '*.rf.*.txt' exist:
      - For each RF file, copy it to its canonical non-RF name (overwrite by default).
      - Return ONLY the set of those target non-RF filenames (basenames) to process.

    If none exist:
      - Return all '*.txt' in the folder (original behavior).

    Returns a sorted list of basenames.
    """
    all_txt = [f for f in os.listdir(label_folder) if f.endswith(".txt")]
    rf_txt = [f for f in all_txt if ".rf." in f]

    # No RF files: process everything like before
    if not rf_txt:
        return sorted(all_txt)

    targets = set()

    for rf in rf_txt:
        src_path = os.path.join(label_folder, rf)
        target_name = _rf_to_target_label_name(rf)
        tgt_path = os.path.join(label_folder, target_name)


        # Optional backup
        if backup and os.path.exists(tgt_path):
            bak_path = tgt_path + ".bak"
            try:
                shutil.copy2(tgt_path, bak_path)
                print(f"[INFO] Backed up existing target to {bak_path}")
            except Exception as e:
                print(f"[WARN] Failed to backup {tgt_path}: {e}")

        # Copy (overwrite by default)
        if not os.path.exists(tgt_path) or overwrite:
            try:
                shutil.copy2(src_path, tgt_path)
                # print(f"[OK] Copied RF -> target: {rf}  =>  {target_name}")
            except Exception as e:
                print(f"[WARN] Failed to copy {rf} -> {target_name}: {e}")
                continue  # skip adding this target if copy failed

        targets.add(target_name)

    return sorted(targets)

def process_all_labels_and_images(
    image_folder, label_folder, output_folder):
    """
    Pairs label files with images by matching stems.
    Supported image extensions: .jpg,.jpeg,.png,.bmp

    Filtering rule:
    - If any '*.rf.*.txt' are present in label_folder, only process the corresponding
      non-RF '...__st_td_frame_<n>.txt' files; otherwise process all *.txt files.
    """
    os.makedirs(output_folder, exist_ok=True)
    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    # Map stems -> image path
    stem_to_img = {}
    for fn in os.listdir(image_folder):
        ext = os.path.splitext(fn)[1].lower()
        if ext in img_exts:
            stem = os.path.splitext(fn)[0]
            stem_to_img[stem] = os.path.join(image_folder, fn)

    # --- filtered label list per your rule ---
    label_files = _collect_filtered_label_files(label_folder, overwrite=True, backup=False)

    for lbl in label_files:
        stem = os.path.splitext(lbl)[0]
        label_path = os.path.join(label_folder, lbl)
        image_path = stem_to_img.get(stem, None)  # None -> black base if missing

        try:
            overlay_mask_from_label_file(label_path, image_path, output_folder)
        except Exception as e:
            print(f"[WARN] Failed on {stem}: {e}")

# -------------------- RUN --------------------
if __name__ == "__main__":
    process_all_labels_and_images(
        image_folder=image_folder,
        label_folder=label_folder,
        output_folder=output_folder,
    )
    print("Done.")
