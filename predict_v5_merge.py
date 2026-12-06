# Predict the ASTM distresses in a folder. This script is used for predicting ASTM distresses only.
from ultralytics import YOLO
from ultralytics.utils import ops
from skimage.morphology import skeletonize
from PIL import Image
import numpy as np
import subprocess
import datetime
import piexif
import json
import cv2
import csv
import os
import re
import logging

import sys
import getopt
import builtins
from util.mask_clean_util import simplify_labels

def main(argv):
    global img_dir, run_ravel_weather, create_label, run_pothole, convert_LT_to_Block, simple_labels
    img_dir = ''
    run_ravel_weather = True
    create_label = False
    run_pothole = False
    convert_LT_to_Block = True
    simple_labels = False

    print(f"Received argv: {argv}")  # Debug: Show input arguments

    try:
        opts, args = getopt.getopt(argv, "hd:", ["img_dir="])
    except getopt.GetoptError as e:
        print(e)
        print('Usage: predict_v5_merge.py -d <img_dir> <run_ravel_weather> <create_label> <run_pothole> <convert_LT_to_Block> <simple_labels>')
        sys.exit(2)

    for opt, arg in opts:
        if opt == '-h':
            print('Usage: predict_v5_merge.py -d <img_dir> <run_ravel_weather> <create_label> <run_pothole> <convert_LT_to_Block> <simple_labels>')
            sys.exit()
        elif opt in ("-d", "--img_dir"):
            img_dir = arg

    if len(args) != 5:
        print('Usage: predict_v5_merge.py -d <img_dir> <run_ravel_weather> <create_label> <run_pothole> <convert_LT_to_Block> <simple_labels>')
        sys.exit(2)

    run_ravel_weather = args[0].lower() == 'true'
    create_label = args[1].lower() == 'true'
    run_pothole = args[2].lower() == 'true'
    convert_LT_to_Block = args[3].lower() == 'true'
    simple_labels = args[4].lower() == 'true'

    print(f'Image directory is {img_dir}')
    print(f'run_ravel_weather model is {run_ravel_weather}')
    print(f'Create_label is {create_label}')
    print(f'run_pothole is {run_pothole}')
    print(f'convert_LT_to_Block is {convert_LT_to_Block}')
    print(f'simple_labels is {simple_labels}')

# Initialize global variables before they're used
img_dir = ''
run_ravel_weather = True
create_label = False
run_pothole = False
convert_LT_to_Block = True
simple_labels = False

start_running_time = datetime.datetime.now()

logging.basicConfig(
    filename='image_pro_log.txt',
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logging.info(f'Start running the script: {start_running_time}')
# Note: img_dir will be logged after main() is called    
# The code block defines a function show_segmentation that takes an image and a segmentation label as input.
# It then visualizes the segmentation by drawing lines on the image based on the segmentation label. 
# The function uses different colors for different class IDs specified in the label. 
# The resulting image is displayed using OpenCV's imshow function. 
# The function also maintains a global variable unique to keep track of the number of images displayed.
# The function can generate labels after the segmentation inference is done. The labels are saved in text files.

# from ultralytics import YOLO
# from skimage.morphology import skeletonize
# import matplotlib.pyplot as plt
# from PIL import Image
# import numpy as np
# import subprocess
# import datetime
# import piexif
# import json
# import cv2
# import csv
# import os
# import re

# # predict all images in the image folder # run the following code to predict distress for all images in the image folder
agency_name = "" # ""  # Update this to your actual agency name
video_name_time = "" # ""  # Update this to your actual video name or timestamp

# img_dir='data/2025-4-12Alameda/GX010054AutoA19.MP4/GX010054AutoA19.MP4/processed_imgs'
csv_result_file='predict.csv'
current_date = datetime.datetime.now().strftime("%m-%d-%Y")
# result_dir will be set after main() is called and img_dir is set
result_dir = ''
# run_ravel_weather=True # set to True if you want to run raveling and weathering model
# run_pothole=False # set to True if you want to run pothole model
# Set to True if you want to convert long transverse to block when long transverse is more than 22% of the image
# convert_LT_to_Block=True #If True, use the 22% threshold for long transverse to block 

mdl_dirs = [
            # 'segment_runs/train2/weights/best.pt',
            # 'segment_runs/train2-hp-640/weights/best.pt',
            # 'segment_runs/train3/weights/best.pt',
            # 'segment_runs/train8_23.143/weights/best.pt',
            # 'segment_runs/train12_23.143/weights/best.pt',
            # 'segment_runs/train14ho/weights/best.pt',
            # 'segment_runs/train18ho/weights/best.pt',
            # 'segment_runs/train13-hp/weights/best.pt', 
            # 'segment_runs/train10-121.60/weights/best.pt',
            # 'segment_runs/train23-hp/weights/best.pt',
            # 'segment_runs/train36-hp/weights/best.pt',
            # 'segment_runs/train17.60/weights/best.pt',
            # 'segment_runs/train32_60_2025-12-21/weights/best.pt',
            'segment_runs/train33_60_2025-12-28/weights/best.pt',            
            ]  


if run_ravel_weather:
    mdl_dirs_ravel_weather = [
            # 'segment_runs/train4-prw/weights/best.pt',
            # 'segment_runs/train10-prw/weights/best.pt',
            # 'segment_runs/train11-prw/weights/best.pt',
            # 'segment_runs/train28-prw/weights/best.pt',
            # 'segment_runs/train27-prw.60/weights/best.pt',
            'segment_runs/train33-prw-61_2025-12-26/weights/best.pt',            
            ]  
    
if run_pothole:
    mdl_dirs_pothole = [
            # 'segment_runs/train7-pot/weights/best.pt',
            # 'segment_runs/train8-pot/weights/best.pt',
            'segment_runs/train32-pot-61_2025-12-23/weights/best.pt',
            ]  


print_mask=False # set to True if you want to print the mask to csv file
# create_label=True # set to True if you want to create label files
input_img_size=1200 # input the width of the image. It could be deteccted by the image size.
show_label_on_mask=True # set to True if you want to show the label on the mask

unique = 0

# Merging masks.Size thresholds for filtering small regions (in pixels)
merge_area_thresholds = {
    'Alligator-H': 676,     'Alligator-L': 208,    'Alligator-M': 1352,
    'Block-H':     11378,     'Block-M':     11378,     'Block-L':     11378,
    'L-T-H':       208,      'L-T-L':       208,  'L-T-M':       208,
    'Patch-H':     208,     'Patch-L':     208,     'Patch-M':     208,     
    'Ravel-H':     208,     'Ravel-M':     208, 
    'Weather-H':   416,     'Weather-M':   4096,     'Weather-No':  676,
    'Pothole':     208,  # Area threshold for pothole in pixels
}

# Prediction confidence thresholds for each class
show_predict_conf = True # set to True if you want to show the prediction confidence on console

THRESHOLD = 0.001 #General confidence threshold for detection
predict_threshold = {
    'Alligator-H': 0.1,     'Alligator-L': 0.1, 'Alligator-M': 0.01, 
    'Block-H':     0.1,     'Block-L':     0.1,   'Block-M':     0.1,     
    'L-T-H':       0.2,     'L-T-L':       0.2,    'L-T-M':       0.2,      
    'Patch-H':     0.01,     'Patch-L':     0.2,     'Patch-M':     0.3,
    'Ravel-H':     0.01,     'Ravel-M':     0.01,     'Weather-H':   0.01,
    'Weather-M':   0.01,    'Weather-No':   0.01,    'Pothole':     0.01,
}


# This function is used to display the segmentation results on the image. Each class ID is assigned a specific color. Each class ID corresponds to a different color, 
# and the function draws lines on the image based on the coordinates provided in the segmentation label. 
# The function uses OpenCV to draw these lines and displays the resulting image using cv2.imshow(). 
# The global variable 'unique' is used to keep track of the number of images displayed.
def show_segmentation(img, lbl):
    # img: image
    # lbl: segmentation label
    to_display = img.copy()
    global unique
    for cls in lbl:
        class_id = int(cls[0])
        color = (0, 0, 255) # default color is blue for class_id 0
        if class_id == 1:
            color = (255, 0, 0) # color for class_id 1 is red
        elif class_id == 2: # class_id 2 is green
            color = (0, 255, 0)
        elif class_id == 3:
            color = (0, 0, 255)  # color for class_id 3 is blue
        elif class_id == 4:
            color = (255, 255, 0) # color for class_id 4 is yellow
        elif class_id == 5:
            color = (255, 0, 255)  # color for class_id 5 is magenta 
        elif class_id == 6:
            color = (0, 255, 255) # color for class_id 6 is cyan
        elif class_id == 7:
            color = (255, 255, 255) # color for class_id 7 is white
        elif class_id == 8:
            color = (128, 0, 0) # color for class_id 8 is dark red
        elif class_id == 9:
            color = (0, 128, 0) # color for class_id 9 is dark green
        elif class_id == 10:
            color = (0, 0, 128) # color for class_id 10 is dark blue
        elif class_id == 11:
            color = (128, 128, 0) # color for class_id 11 is olive (dark yellow)
        elif class_id == 12:
            color = (128, 0, 128) # color for class_id 12 is purple
        elif class_id == 13:
            color = (0, 128, 128) # color for class_id 13 is teal
        elif class_id == 14:
            color = (128, 128, 128) # color for class_id 14 is gray
        elif class_id == 15:
            color = (64, 0, 0) # color for class_id 15 is brown
        else:
            color = (255, 255, 128) # default color for other class_ids is light yellow

        cls = cls[1:] # remove the class_id 0 from the list

        prev_x = 0
        prev_y = 0
        for i in range(len(cls) // 2): # cls = [class_id, x1, y1, x2, y2, ...] 
            x = cls[2 * i] * to_display.shape[1] # x coordinate
            y = cls[2 * i + 1] * to_display.shape[0] # y coordinate
            if i > 0:
                cv2.line(to_display, (int(prev_x), int(prev_y)), (int(x), int(y)), color, 2)
            prev_x = x
            prev_y = y
    cv2.imshow('image'+str(unique), to_display)
    unique += 1
    cv2.waitKey(0)
    # cv2.destroyAllWindows()
# 'Alligator-H', 'Alligator-L', 'Alligator-M', 'Block-H', 'Block-L', 'Block-M', 'L-T-H', 'L-T-L', 'L-T-M', 
# 'Patch-H', 'Patch-L', 'Patch-M', 'Ravel-H', 'Ravel-M', 'Weather-H', 'Weather-M'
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

# This creates a 640x640 pixel blank image where each pixel has three color channels (RGB), 
# and all pixel values are initialized to 0. Since each channel is 0, the image will be completely black.
blank_image = np.zeros([640,640,3],dtype=np.uint8) # create a blank image

# The function find_contour_area returns the total area of the detected contours 
# and the contours themselves from the input image, 
# which could be used for further analysis (e.g., shape detection, object measurement, etc.).
def find_contour_area(mask_img):
    # Check if the input image is None or has no data
    if mask_img is None or mask_img.size == 0:
        print("Error: The input image is empty or not loaded correctly.")
        return None, None
    mask_img=mask_img.astype(np.uint8)
    # mask_img=(mask_img*255).astype(np.uint8)
    if len(mask_img.shape) == 3:
        mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(mask_img, 20, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)    

    area = 0
    for cnt in contours:
        area += cv2.contourArea(cnt)
    # print(f"Area of the detected contours is {area}\n")
    return area, contours

# This function adds a detected instance (a list of separate contours, each an Nx2 array in
# original-image pixels) to an existing mask (mask_img). Each contour is filled on its own, so
# disconnected blobs are never joined by connecting lines, and the result is merged with a bitwise OR.
def combine_distress(mask_img, contours, c):
    mask_img = mask_img.astype(np.uint8)
    scale_factor = 640 / input_img_size
    filled_poly = blank_image.copy().astype(np.uint8)
    for contour in contours:
        if contour.size == 0:
            continue
        if np.isnan(contour).any():
            raise ValueError("Mask contains NaN values!")
        contour_resized = np.round(contour * scale_factor).astype(np.int32)
        cv2.fillPoly(filled_poly, pts=[contour_resized], color=c)
    return cv2.bitwise_or(mask_img, filled_poly)

# Area of an instance's contours in 640x640 pixels (contours are in original-image pixels).
def contours_area_640(contours):
    scale_factor = 640 / input_img_size
    return sum(cv2.contourArea(cnt.astype(np.float32)) for cnt in contours) * scale_factor * scale_factor

def calculate_crack_length(mask):

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3)))  # Remove noise

    # Skeletonize the mask to get a single-pixel-wide line representation
    skeleton = skeletonize(mask // 255).astype(np.uint8)
    
    # Calculate the length by counting non-zero pixels in the skeleton
    length = np.sum(skeleton)
    
    return length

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

class Distress:
    mask = blank_image.copy()
    color = (0,0,0) # default color is black
    area = 0
    cnt = 0

# Overlay a colored mask with transparency on the original image.
def apply_transparent_mask(image, mask, color, transparency=0.3):
    # Ensure mask is single-channel (H, W) and binary (0 or 255)
    if mask.ndim == 3:  # If mask is 3D (H, W, C), convert to grayscale
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = (mask > 0).astype(np.uint8) * 255  # Ensure binary (0 or 255)
    # cv2.imwrite("mask.jpg", mask)  # Save the mask for debugging
    # Create a colored mask (BGR)
    color_mask = np.zeros_like(image)
    color_mask[:] = color  # e.g., (0, 255, 0) for green
    masked_region = np.zeros_like(image)  # Initialize masked region
    # Apply mask: where mask > 0, use color; else keep original
    masked_region = np.where(mask[:, :, None] > 0, color_mask, masked_region)
    # cv2.imwrite("masked_region.jpg", masked_region)  # Save the masked region for debugging
    # Blend ONLY the masked region with transparency (30% mask, 70% original)
    blended = cv2.addWeighted(masked_region, transparency, image, 1 - transparency, 0)
    # cv2.imwrite("blended_mask.jpg", blended)  # Save the blended image for debugging
    blended_img=np.where(mask[:, :, None] > 0, blended, image)
    # cv2.imwrite("blended.jpg", blended_img)  # Save the blended image for debugging
    # Replace only the masked part in the original image
    return blended_img

# Apply colored mask with transparency and add centered class name label with semi-transparent background.
# Args:
#     image: Original BGR image
#     mask: Single-channel mask (0-255)
#     color: BGR tuple for mask color
#     class_name: String to display as label
#     transparency: Alpha value for masks (0.0-1.0)
#     label_bg_alpha: Alpha value for label background (0.0-1.0)

def apply_transparent_mask_with_centered_label(image, mask, color, class_name, transparency=0.3, label_bg_alpha=0.3, font_scale=0.5):
  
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

# This function applies a series of augmentations to an image using OpenCV.
# It includes flipping the image vertically, brightening it, and scaling it down to 95%
def tta_augmentations_cv2(image):
    aug_list = []

    aug_list.append(("original", image.copy()))
    aug_list.append(("vflip", cv2.flip(image, 0)))
    bright_img = cv2.convertScaleAbs(image, alpha=1.0, beta=25)
    aug_list.append(("brighten", bright_img))

    h, w = image.shape[:2]
    new_h, new_w = int(h * 0.95), int(w * 0.95)
    scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = np.zeros_like(image)
    padded[0:new_h, 0:new_w] = scaled
    aug_list.append(("scale95", padded))

    return aug_list

# This function reverses the polygon coordinates (original-image pixels) based on the augmentation type.
# For vertical flip, it mirrors the y-coordinates about the image height h.
def reverse_mask_polygon(polygon, aug_type, h):
    if aug_type == "vflip":
        polygon[:, 1] = (h - 1) - polygon[:, 1]

    elif aug_type == "scale95":
        scale = 0.95
        polygon[:, 0] /= scale
        polygon[:, 1] /= scale
    # No change needed for brighten
    return polygon

# Returns, for each instance in a Results object, a list of its separate outer contours in
# original-image pixels. Unlike r.masks.xy (masks2segments strategy="all"), disconnected blobs of
# one instance are NOT stitched into a single polygon with zero-width bridges, which after
# rounding turned into spurious connection lines and fake enclosed holes.
def instance_contours(r):
    data = r.masks.data
    instances = []
    for m in data.int().cpu().numpy().astype("uint8"):
        cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        instances.append([
            ops.scale_coords(data.shape[1:], cnt.reshape(-1, 2).astype("float32"), r.orig_shape, normalize=False)
            for cnt in cnts if len(cnt) >= 3
        ])
    return instances

def filter_small_regions(mask_bgr: np.ndarray, min_area: int) -> np.ndarray:
    """
    Remove connected components (8-connectivity) with area < min_area
    from a 3-channel mask image. Keeps color where present.
    """
    if mask_bgr is None or mask_bgr.size == 0:
        return mask_bgr

    gray = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2GRAY)
    # Binary occupancy (255 where any pixel is present)
    _, bin_mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    # Connected components on binary mask
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)

    if num <= 1:
        # Only background
        return np.zeros_like(mask_bgr)

    # Build keep mask for components with area >= min_area
    keep = np.zeros_like(bin_mask)
    for comp_id in range(1, num):  # 0 is background
        if stats[comp_id, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == comp_id] = 255

    # Apply keep mask to original color mask
    return cv2.bitwise_and(mask_bgr, mask_bgr, mask=keep)

# This function takes a list of model paths, an image file, an image directory, a result path, and an image name as input.

def predict_model(mdl_paths:list, img_file, img_dir, rst_path:str, img_name:str):

    alligator_h= Distress()
    alligator_l = Distress()
    alligator_m = Distress()
    block_h = Distress()
    block_l = Distress()
    block_m = Distress()
    l_t_h = Distress()
    l_t_l = Distress()
    l_t_m = Distress()
    patch_h = Distress()
    patch_l = Distress()
    patch_m = Distress()
    ravel_h = Distress()
    ravel_m = Distress()
    weather_h = Distress()
    weather_m = Distress()
    if run_ravel_weather:
        weather_no = Distress()
        weather_l = Distress()
    if run_pothole:
        pothole = Distress()

    alligator_h.color = Alligator_H_C
    alligator_l.color = Alligator_L_C
    alligator_m.color = Alligator_M_C
    block_h.color = Block_H_C
    block_l.color = Block_L_C
    block_m.color = Block_M_C
    l_t_h.color = L_T_H_C
    l_t_l.color = L_T_L_C
    l_t_m.color = L_T_M_C
    patch_h.color = Patch_H_C
    patch_l.color = Patch_L_C
    patch_m.color = Patch_M_C
    ravel_h.color = Ravel_H_C
    ravel_m.color = Ravel_M_C
    weather_h.color = Weather_H_C
    weather_m.color = Weather_M_C
    # weather_l.color = Weather_L_C #weather low is not used yet.
    if run_ravel_weather:
        weather_no.color = Weather_No_C
    if run_pothole:
        pothole.color = Pothole_C

    for mdl_path in mdl_paths:
        print('\n')
        print(f"Using model: {mdl_path}")
        # Run inference on '*.jpg'
        model = YOLO(mdl_path)  # load a model
        for aug_type, aug_img in tta_augmentations_cv2(img_file):
            results = model.predict(aug_img, show=False, save=False, conf=0.001, iou=0.8, agnostic_nms=True) # return a list of Results objects if batch_size > 1
            # Check if any detections were made
            if len(results[0].boxes) == 0:  # Check if no bounding boxes detected
                continue

            for r in results:
                id = 0

                if r.masks is None:
                    continue
                # print(f"Number of detected objects: {len(r.masks.xy)}\n")
                # print(r.masks.xy)
                if show_predict_conf:
                    names = model.model.names  # Get class names
                for contours in instance_contours(r): # separate outer contours of each instance mask
                    mask = [reverse_mask_polygon(cnt, aug_type, img_file.shape[0]) for cnt in contours]
                    cls = r.boxes.cls[id].item() # class id
                    if show_predict_conf:
                        builtins.print(f'{names[cls]} is {r.boxes.conf[id]}')

                    if len(mask) != 0 and r.boxes.conf[id] > THRESHOLD: # threshold for confidence score

                        cls = int(cls)
                        if cls == Patch_H and r.boxes.conf[id]> predict_threshold['Patch-H']:
                            patch_h.mask = combine_distress(patch_h.mask, mask, patch_h.color)
                            patch_h.cnt += 1
                        elif cls == Patch_M and r.boxes.conf[id]> predict_threshold['Patch-M'] and \
                                contours_area_640(mask) < 0.8*(640*640) :
                            patch_m.mask= combine_distress(patch_m.mask, mask, patch_m.color)
                            patch_m.cnt += 1
                        elif cls == Patch_L and \
                                contours_area_640(mask) < 0.8*(640*640) and \
                                contours_area_640(mask) > 100 and \
                                r.boxes.conf[id] > predict_threshold['Patch-L']:
                            patch_l.mask = combine_distress(patch_l.mask, mask, patch_l.color)
                            patch_l.cnt += 1
                        elif cls == Alligator_H and r.boxes.conf[id]> predict_threshold['Alligator-H']:
                            # print(f"Class ID: {cls} and Alligator-H is {Alligator_H}\n")
                            alligator_h.mask = combine_distress(alligator_h.mask, mask, alligator_h.color)
                            alligator_h.cnt += 1
                            # print(f"alligator_h.cnt is {alligator_h.cnt}\n")
                        elif cls == Alligator_M and r.boxes.conf[id]> predict_threshold['Alligator-M']:
                            alligator_m.mask = combine_distress(alligator_m.mask, mask, alligator_m.color)
                            alligator_m.cnt += 1
                        elif cls == Alligator_L and r.boxes.conf[id]> predict_threshold['Alligator-L']:
                            alligator_l.mask = combine_distress(alligator_l.mask, mask, alligator_l.color)
                            alligator_l.cnt += 1                    
                        elif cls == Block_H and r.boxes.conf[id] > predict_threshold['Block-H']:
                            block_h.mask = combine_distress(block_h.mask, mask, block_h.color)
                            block_h.cnt += 1
                        elif cls == Block_M and r.boxes.conf[id] > predict_threshold['Block-M']:
                            block_m.mask = combine_distress(block_m.mask, mask, block_m.color)
                            block_m.cnt += 1
                        elif cls == Block_L and r.boxes.conf[id] > predict_threshold['Block-L']:
                            block_l.mask = combine_distress(block_l.mask, mask, block_l.color)
                            block_l.cnt += 1               
                        elif cls == L_T_H and r.boxes.conf[id] > predict_threshold['L-T-H']:
                            l_t_h.mask= combine_distress(l_t_h.mask, mask, l_t_h.color)
                            l_t_h.cnt += 1
                        elif cls == L_T_M and r.boxes.conf[id] > predict_threshold['L-T-M']:
                            #print(f"Class ID: {cls} and L-T-M is {L_T_M}\n")
                            l_t_m.mask = combine_distress(l_t_m.mask, mask, l_t_m.color)
                            l_t_m.cnt += 1
                        elif cls == L_T_L and r.boxes.conf[id] > predict_threshold['L-T-L']:
                            l_t_l.mask= combine_distress(l_t_l.mask, mask, l_t_l.color)
                            l_t_l.cnt += 1
                        elif cls == Ravel_H and r.boxes.conf[id] > predict_threshold['Ravel-H']:
                            ravel_h.mask= combine_distress(ravel_h.mask, mask, ravel_h.color)
                            ravel_h.cnt += 1
                        elif cls == Ravel_M and r.boxes.conf[id] > predict_threshold['Ravel-M']:
                            ravel_m.mask= combine_distress(ravel_m.mask, mask, ravel_m.color)
                            ravel_m.cnt += 1
                        elif cls == Weather_H and r.boxes.conf[id] > predict_threshold['Weather-H']:
                            weather_h.mask = combine_distress(weather_h.mask, mask, weather_h.color)
                            weather_h.cnt += 1
                        elif cls == Weather_M and r.boxes.conf[id] > predict_threshold['Weather-M']:
                            weather_m.mask = combine_distress(weather_m.mask, mask, weather_m.color)
                            weather_m.cnt += 1

                    id += 1

    # run raveling and weathering models
    if run_ravel_weather:
        for mdl_path in mdl_dirs_ravel_weather:
            print('\n')
            print(f"Using model: {mdl_path}")
            # Run inference on '*.jpg'
            model = YOLO(mdl_path)  # load a model
            for aug_type, aug_img in tta_augmentations_cv2(img_file):
                results = model.predict(aug_img, show=False, save=False, conf=0.001, iou=0.8, agnostic_nms=True) # return a list of Results objects if batch_size > 1
                # Check if any detections were made
                if len(results[0].boxes) == 0:  # Check if no bounding boxes detected
                    continue
                for r in results:
                    id = 0
                    # cv2.imshow("img1", r.plot())
                    # cv2.waitKey(0)
                    if r.masks is None:
                        continue
                    # print(f"Number of detected objects: {len(r.masks.xy)}\n")
                    # print(r.masks.xy)
                    for contours in instance_contours(r): # separate outer contours of each instance mask
                        mask = [reverse_mask_polygon(cnt, aug_type, img_file.shape[0]) for cnt in contours]
                        cls = r.boxes.cls[id].item() # class id
                        # print(f'class is {cls}\n')
                        if len(mask) != 0 and r.boxes.conf[id] > THRESHOLD: # threshold for confidence score
                            # print(r.boxes.conf[id])

                            cls = int(cls) + 9 # offset class id for raveling and weathering
                            if cls == Ravel_H and r.boxes.conf[id] > predict_threshold['Ravel-H']:  
                                # print(f"Class ID: {cls} and Alligator-H is {Alligator_H}\n")
                                ravel_h.mask = combine_distress(ravel_h.mask, mask, ravel_h.color)
                                ravel_h.cnt += 1
                                # print(f"alligator_h.cnt is {alligator_h.cnt}\n")
                            elif cls == Ravel_M and r.boxes.conf[id] > predict_threshold['Ravel-M']:
                                ravel_m.mask = combine_distress(ravel_m.mask, mask, ravel_m.color)
                                ravel_m.cnt += 1
                            elif cls == Weather_H and r.boxes.conf[id] > predict_threshold['Weather-H']:
                                weather_h.mask = combine_distress(weather_h.mask, mask, weather_h.color)
                                weather_h.cnt += 1
                            elif cls == Weather_M and r.boxes.conf[id] > predict_threshold['Weather-M']:
                                weather_m.mask = combine_distress(weather_m.mask, mask, weather_m.color)
                                weather_m.cnt += 1
                            elif cls == Weather_No and r.boxes.conf[id] > predict_threshold['Weather-No']:
                                weather_no.mask = combine_distress(weather_no.mask, mask, weather_no.color)
                                weather_no.cnt += 1
                        id += 1

    # Size thresholds for filtering small regions (in pixels)
    AREA_THRESHOLDS = {
        builtins.id(alligator_h): merge_area_thresholds['Alligator-H'], # pixels
        builtins.id(alligator_m): merge_area_thresholds['Alligator-M'],
        builtins.id(block_h):     merge_area_thresholds['Block-H'],
        builtins.id(block_m):     merge_area_thresholds['Block-M'],
        builtins.id(block_l):     merge_area_thresholds['Block-L'],
        builtins.id(alligator_l): merge_area_thresholds['Alligator-L'],
        builtins.id(l_t_h):       merge_area_thresholds['L-T-H'],
        builtins.id(l_t_m):       merge_area_thresholds['L-T-M'],
        builtins.id(l_t_l):       merge_area_thresholds['L-T-L'],
        builtins.id(patch_h):     merge_area_thresholds['Patch-H'],
        builtins.id(patch_m):     merge_area_thresholds['Patch-M'],
        builtins.id(patch_l):     merge_area_thresholds['Patch-L'],
        builtins.id(ravel_h):     merge_area_thresholds['Ravel-H'],
        builtins.id(ravel_m):     merge_area_thresholds['Ravel-M'],
        builtins.id(weather_h):   merge_area_thresholds['Weather-H'],
        builtins.id(weather_m):   merge_area_thresholds['Weather-M'],
        builtins.id(weather_no):  merge_area_thresholds['Weather-No'],
        }
    if run_pothole:
        AREA_THRESHOLDS[builtins.id(pothole)] = merge_area_thresholds['Pothole']
    
    # Run merge rules when multiple models are used
    # Low priority masks are trimmed by high priority masks

    if len(mdl_paths) > 0: # if multiple models or TTA are used, run merge rules:
        # Combine masks based on merge rules
        base_mask = blank_image.copy()

        if patch_h.mask.size > 0:
            base_mask = patch_h.mask.copy()

        # List of all objects in merge order (from higher to lower severity)
        mask_items = [
            (patch_m, "mask"), (patch_l, "mask"),
            (alligator_h, "mask"), (alligator_m, "mask"), (alligator_l, "mask"),
            (block_h, "mask"), (block_m, "mask"), (block_l, "mask"),
            (l_t_h, "mask"), (l_t_m, "mask"), (l_t_l, "mask")
        ]

        for obj, attr in mask_items:
            mask = getattr(obj, attr)
            if mask.size > 0:
                base_gray = cv2.cvtColor(base_mask, cv2.COLOR_BGR2GRAY)
                _, inv_base_bin = cv2.threshold(base_gray, 1, 255, cv2.THRESH_BINARY_INV)

                gray_mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
                _, gray_bin = cv2.threshold(gray_mask, 1, 255, cv2.THRESH_BINARY)

                mask_bin = cv2.bitwise_and(gray_bin, inv_base_bin)
                trimmed_mask = cv2.bitwise_and(mask, mask, mask=mask_bin)

                setattr(obj, attr, trimmed_mask)  # update the original .mask
                base_mask = cv2.bitwise_or(base_mask, trimmed_mask)

        if run_ravel_weather:      
            base_mask = blank_image.copy()

            if patch_h.mask.size > 0:
                base_mask = patch_h.mask.copy()

            # List of all objects in merge order (from higher to lower severity)
            mask_items = [
                (patch_m, "mask"), (patch_l, "mask"),
                (ravel_h, "mask"), (ravel_m, "mask"), 
                (weather_h, "mask"), (weather_m, "mask"), (weather_no, "mask")
            ]

            for obj, attr in mask_items:
                mask = getattr(obj, attr)
                if mask.size > 0:
                    base_gray = cv2.cvtColor(base_mask, cv2.COLOR_BGR2GRAY)
                    _, inv_base_bin = cv2.threshold(base_gray, 1, 255, cv2.THRESH_BINARY_INV)

                    gray_mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
                    _, gray_bin = cv2.threshold(gray_mask, 1, 255, cv2.THRESH_BINARY)

                    mask_bin = cv2.bitwise_and(gray_bin, inv_base_bin)
                    trimmed_mask = cv2.bitwise_and(mask, mask, mask=mask_bin)

                    setattr(obj, attr, trimmed_mask)  # update the original .mask
                    base_mask = cv2.bitwise_or(base_mask, trimmed_mask)

    if run_pothole:
        for mdl_path in mdl_dirs_pothole:
            print('\n')
            print(f"Using model: {mdl_path}")
            # Run inference on '*.jpg'
            model = YOLO(mdl_path)
            results = model.predict(img_file, show=False, save=False) # return a list of Results objects if batch_size > 1
            # Check if any detections were made
            if len(results[0].boxes) == 0:  # Check if no bounding boxes detected
                continue
            for r in results:
                id = 0
                # cv2.imshow("img1", r.plot())
                # cv2.waitKey(0)
                if r.masks is None:
                    continue
                # print(f"Number of detected objects: {len(r.masks.xy)}\n")
                # print(r.masks.xy)
                for mask in instance_contours(r): # separate outer contours of each instance mask
                    cls = r.boxes.cls[id].item() # class id
                    # print(f'class is {cls}\n')
                    if len(mask) != 0 and r.boxes.conf[id] > THRESHOLD: # threshold for confidence score
                        # print(r.boxes.conf[id])
                        cls = int(cls) + 17 # offset class id for pothole
                        if cls == Pothole and r.boxes.conf[id] > predict_threshold['Pothole']:
                            pothole.mask = combine_distress(pothole.mask, mask, pothole.color)
                            pothole.cnt += 1
                    id += 1
    
    # # Save the segmentation result to the disk
    if(len(rst_path) !=0): # Save the segmentation result if the result path is provided
        if agency_name != "":
            rst_file_name = os.path.join(rst_path, agency_name + video_name_time +'_res_' + img_name)
        else:
            rst_file_name = os.path.join(rst_path,'res_' + img_name)            
    #     r.save(filename=str(rst_file_name))
        img_path1 = os.path.join(img_dir, img_name)
        resized_img = cv2.resize(cv2.imread(img_path1), (640, 640))  # resize the original image to 640x640
        # Create a copy of the original image (fully opaque)
        rst_img = resized_img.copy()
        number_of_distress_types=0
        
        # Filter masks for visualization to remove small polygons from result images
        alligator_h.mask = filter_small_regions(alligator_h.mask, merge_area_thresholds['Alligator-H'])
        alligator_l.mask = filter_small_regions(alligator_l.mask, merge_area_thresholds['Alligator-L'])
        alligator_m.mask = filter_small_regions(alligator_m.mask, merge_area_thresholds['Alligator-M'])
        block_h.mask = filter_small_regions(block_h.mask, merge_area_thresholds['Block-H'])
        block_l.mask = filter_small_regions(block_l.mask, merge_area_thresholds['Block-L'])
        block_m.mask = filter_small_regions(block_m.mask, merge_area_thresholds['Block-M'])
        l_t_h.mask = filter_small_regions(l_t_h.mask, merge_area_thresholds['L-T-H'])
        l_t_l.mask = filter_small_regions(l_t_l.mask, merge_area_thresholds['L-T-L'])
        l_t_m.mask = filter_small_regions(l_t_m.mask, merge_area_thresholds['L-T-M'])
        patch_h.mask = filter_small_regions(patch_h.mask, merge_area_thresholds['Patch-H'])
        patch_l.mask = filter_small_regions(patch_l.mask, merge_area_thresholds['Patch-L'])
        patch_m.mask = filter_small_regions(patch_m.mask, merge_area_thresholds['Patch-M'])
        ravel_h.mask = filter_small_regions(ravel_h.mask, merge_area_thresholds['Ravel-H'])
        ravel_m.mask = filter_small_regions(ravel_m.mask, merge_area_thresholds['Ravel-M'])
        weather_h.mask = filter_small_regions(weather_h.mask, merge_area_thresholds['Weather-H'])
        weather_m.mask = filter_small_regions(weather_m.mask, merge_area_thresholds['Weather-M'])
        if run_ravel_weather:
            weather_no.mask = filter_small_regions(weather_no.mask, merge_area_thresholds['Weather-No'])
        if run_pothole:
            pothole.mask = filter_small_regions(pothole.mask, merge_area_thresholds['Pothole'])

        if alligator_h.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, alligator_h.mask, alligator_h.color, "Alligator-H", font_scale=0.9)
            else:
                rst_img = apply_transparent_mask(rst_img, alligator_h.mask, alligator_h.color)            

        if alligator_l.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, alligator_l.mask, alligator_l.color, "Alligator-L", font_scale=0.9)
            else:
                rst_img = apply_transparent_mask(rst_img, alligator_l.mask, alligator_l.color)
        if alligator_m.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, alligator_m.mask, alligator_m.color, "Alligator-M", font_scale=0.9)
            else:                                                        
                rst_img = apply_transparent_mask(rst_img, alligator_m.mask, alligator_m.color)
        if block_h.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img=apply_transparent_mask_with_centered_label(rst_img, block_h.mask, block_h.color, "Block-H", font_scale=0.8)
            else:
                rst_img = apply_transparent_mask(rst_img, block_h.mask, block_h.color)
        if block_l.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img=apply_transparent_mask_with_centered_label(rst_img, block_l.mask, block_l.color, "Block-L", font_scale=0.8)
            else: 
                rst_img = apply_transparent_mask(rst_img, block_l.mask, block_l.color)
        if block_m.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img=apply_transparent_mask_with_centered_label(rst_img, block_m.mask, block_m.color, "Block-M", font_scale=0.8)
            else:
                rst_img = apply_transparent_mask(rst_img, block_m.mask, block_m.color)
        if l_t_h.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, l_t_h.mask, l_t_h.color, "L-T-H", font_scale=0.7)
            else:
                rst_img = apply_transparent_mask(rst_img, l_t_h.mask, l_t_h.color)
        if l_t_l.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, l_t_l.mask, l_t_l.color, "L-T-L", font_scale=0.6)
            else:
                rst_img = apply_transparent_mask(rst_img, l_t_l.mask, l_t_l.color)
        if l_t_m.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, l_t_m.mask, l_t_m.color, "L-T-M", font_scale=0.6)
            else:
                rst_img = apply_transparent_mask(rst_img, l_t_m.mask, l_t_m.color)
        if patch_h.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, patch_h.mask, patch_h.color, "Patch-H", font_scale=0.6)
            else:
                rst_img = apply_transparent_mask(rst_img, patch_h.mask, patch_h.color)
        if patch_l.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, patch_l.mask, patch_l.color, "Patch-L", font_scale=0.6)
            else:
                rst_img = apply_transparent_mask(rst_img, patch_l.mask, patch_l.color)
        if patch_m.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, patch_m.mask, patch_m.color, "Patch-M", font_scale=0.6)
            else:
                rst_img = apply_transparent_mask(rst_img, patch_m.mask, patch_m.color)
        if ravel_h.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, ravel_h.mask, ravel_h.color, "Ravel-H", font_scale=0.5)
            else:
                rst_img = apply_transparent_mask(rst_img, ravel_h.mask, ravel_h.color)
        if ravel_m.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, ravel_m.mask, ravel_m.color, "Ravel-M", font_scale=0.5)
            else:
                rst_img = apply_transparent_mask(rst_img, ravel_m.mask, ravel_m.color)
        if weather_h.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, weather_h.mask, weather_h.color, "Weather-H", font_scale=0.5)
            else:
                rst_img = apply_transparent_mask(rst_img, weather_h.mask, weather_h.color)
        if weather_m.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, weather_m.mask, weather_m.color, "Weather-M", font_scale=0.5)
            else:
                rst_img = apply_transparent_mask(rst_img, weather_m.mask, weather_m.color)
        # if weather_l.cnt > 0:
        #     if show_label_on_mask:
        #         rst_img = apply_transparent_mask_with_centered_label(rst_img, weather_l.mask, weather_l.color, "Weather-L")
        #     else:   
        #         rst_img = apply_transparent_mask(rst_img, weather_l.mask, weather_l.color)
        if run_pothole:
            if pothole.cnt > 0:
                number_of_distress_types += 1
                if show_label_on_mask: 
                    rst_img = apply_transparent_mask_with_centered_label(rst_img, pothole.mask, pothole.color, "Pothole", font_scale=0.5)
                else:
                    rst_img = apply_transparent_mask(rst_img, pothole.mask, pothole.color)
                 

        cv2.imwrite(rst_file_name, rst_img)  # save the final result image
        copy_gps_with_exiftool(img_path1, rst_file_name)
        print(f"Segmentation result saved in the folder '{rst_path}' with the name '{rst_file_name}'")

    # normalize the area to ft^2. The model is trained on 640x640 images. the input image size is 1200x1200 pixel^2. the unit is 1 ft/100 pixels.
    alligator_h.area = find_contour_area(alligator_h.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    # alligator_l.area = find_contour_area(alligator_l.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100)
    # Calculate the area of alligator_l using the crack length function
    # Convert the mask to grayscale and then to binary
    gray_mask_alligator_l = cv2.cvtColor(alligator_l.mask, cv2.COLOR_BGR2GRAY)
    _, bw_mask_alligator_l = cv2.threshold(gray_mask_alligator_l, 1, 255, cv2.THRESH_BINARY)    
    alligator_l.area = calculate_crack_length(bw_mask_alligator_l) / (640) * (input_img_size) / (100) # convert alligator_l.area to linear feet
    alligator_m.area = find_contour_area(alligator_m.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    block_h.area = find_contour_area(block_h.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    block_l.area = find_contour_area(block_l.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    block_m.area = find_contour_area(block_m.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    # l_t_h.area = find_contour_area(l_t_h.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    # l_t_l.area = find_contour_area(l_t_l.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    # l_t_m.area = find_contour_area(l_t_m.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100)
    gray_mask_l_t_h = cv2.cvtColor(l_t_h.mask, cv2.COLOR_BGR2GRAY)
    _, bw_mask_l_t_h = cv2.threshold(gray_mask_l_t_h, 1, 255, cv2.THRESH_BINARY)
    l_t_h.area = calculate_crack_length(bw_mask_l_t_h) / (640) * (input_img_size) / (100) # convert l_t_h.area to linear feet
    gray_mask_l_t_l = cv2.cvtColor(l_t_l.mask, cv2.COLOR_BGR2GRAY)
    _, bw_mask_l_t_l = cv2.threshold(gray_mask_l_t_l, 1, 255, cv2.THRESH_BINARY)
    l_t_l.area = calculate_crack_length(bw_mask_l_t_l) / (640) * (input_img_size) / (100) # convert l_t_l.area to linear feet
    # print(f"l_t_l.cnt is {l_t_l.cnt}\n")
    # print(f"l_t_l.length is {l_t_l.area}\n")
    gray_mask_l_t_m = cv2.cvtColor(l_t_m.mask, cv2.COLOR_BGR2GRAY)
    _, bw_mask_l_t_m = cv2.threshold(gray_mask_l_t_m, 1, 255, cv2.THRESH_BINARY)
    l_t_m.area = calculate_crack_length(bw_mask_l_t_m) / (640) * (input_img_size) / (100) # convert l_t_m.area to linear feet
    # print(f"l_t_m.length is {l_t_m.area}\n")
    
    patch_h.area = find_contour_area(patch_h.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    patch_l.area = find_contour_area(patch_l.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    patch_m.area = find_contour_area(patch_m.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    ravel_h.area = find_contour_area(ravel_h.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    ravel_m.area = find_contour_area(ravel_m.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    weather_h.area = find_contour_area(weather_h.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100) 
    weather_m.area = find_contour_area(weather_m.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100)

    if convert_LT_to_Block:
        if ((l_t_h.area + l_t_l.area + l_t_m.area) > (0.22*(144-alligator_h.area-alligator_l.area-alligator_m.area-block_h.area-block_l.area-block_m.area-patch_h.area-patch_l.area-patch_m.area))):
            x = 0.78*((l_t_h.area + l_t_l.area + l_t_m.area) - 
                      (0.22*(144-alligator_h.area-alligator_l.area-alligator_m.area-block_h.area-block_l.area-block_m.area-patch_h.area-patch_l.area-patch_m.area)))
            if l_t_m.area - x >= 0:
                l_t_m.area -= x
                block_h.area += x
            elif l_t_l.area + l_t_m.area - x >= 0:
                l_t_l.area -= x-l_t_m.area
                block_m.area += l_t_m.area
                block_l.area += x-l_t_m.area
                l_t_m.area = 0
            elif l_t_h.area + l_t_l.area + l_t_m.area - x >= 0:
                l_t_h.area -= x-l_t_m.area-l_t_l.area
                block_h.area += x -l_t_m.area - l_t_l.area
                block_m.area += l_t_m.area
                block_l.area += l_t_l.area
                l_t_m.area = 0
                l_t_l.area = 0
            else:
                print("Error: The area of L-T is not enough to convert to Block.")

    if run_ravel_weather and run_pothole:
        weather_no.area = find_contour_area(weather_no.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100)
        weather_l.area = max(144 - weather_no.area - patch_h.area - patch_l.area - patch_m.area - ravel_h.area - ravel_m.area - weather_h.area - weather_m.area,0)
        pothole.area = find_contour_area(pothole.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100)
        return(alligator_h, alligator_l, alligator_m, block_h, block_l, block_m, l_t_h, l_t_l, l_t_m, patch_h, patch_l, patch_m, ravel_h, ravel_m, weather_h, weather_m, weather_no, weather_l,pothole)
    elif run_ravel_weather:
        weather_no.area = find_contour_area(weather_no.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100)
        weather_l.area = max(144 - weather_no.area - patch_h.area - patch_l.area - patch_m.area - ravel_h.area - ravel_m.area - weather_h.area - weather_m.area,0)
        return(alligator_h, alligator_l, alligator_m, block_h, block_l, block_m, l_t_h, l_t_l, l_t_m, patch_h, patch_l, patch_m, ravel_h, ravel_m, weather_h, weather_m, weather_no, weather_l)
    else:
        return(alligator_h, alligator_l, alligator_m, block_h, block_l, block_m, l_t_h, l_t_l, l_t_m, patch_h, patch_l, patch_m, ravel_h, ravel_m, weather_h, weather_m)
    # return (alligator_l, alligator_m, bricks, longtrans, raveling)
    # print('alligator area: ', find_contour_area(alligator_mask)[0] / (640 * 640))
    # print('longtrans area: ', find_contour_area(longtrans_mask)[0] / (640 * 640))
    # print('bricks area: ', find_contour_area(bricks_mask)[0] / (640 * 640))


# The function write_points takes a mask image as input and 
# returns a string representation of the normalized coordinates of the points 
# for each contour in the mask image.
# The function returns the string res, which contains:
# The number of detected contours on the first line.
# The normalized coordinates of the points for each contour on the following lines, 
# with points separated by commas, and each contour ending with a newline.

def write_points(mask, min_area=None):
    """
    Extract normalized polygon coordinates from mask image.
    
    Args:
        mask: BGR mask image
        min_area: Minimum contour area in pixels to keep (None = no filtering)
        
    Returns:
        String with number of contours followed by normalized coordinates
    """
    gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    # plt.imshow(gray)
    # plt.show()
    _, thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    # _, thresh = cv2.threshold(gray, 30, 30, cv2.THRESH_BINARY)
    pnts, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE) # pnts is a list of contours
    # print(f"The number of contours is {pnts}\n")
    
    # Filter contours by area if min_area is provided
    if min_area is not None:
        filtered_pnts = []
        for cnt in pnts:
            area = cv2.contourArea(cnt)
            if area >= min_area:
                filtered_pnts.append(cnt)
        pnts = filtered_pnts

    res = str(len(pnts)) + "\n"
    for cnt in pnts:
        for i in range(len(cnt)):
            pnt = cnt[i][0] #cnt[i][0] extracts the actual coordinates [x, y].
            res += str(pnt[0]/640) + "," + str(pnt[1]/640)
            if i != len(cnt) - 1:
                res += ","
            else:
                res += "\n"
    return res

def rename_file(original_filename):
    
    # Extract the frame number from the original filename
    parts = original_filename.split("_")
    if len(parts) < 4 or not parts[-1].split(".")[0].isdigit():
        # print("Filename format is incorrect!")
        return original_filename
    
    frame_number = parts[-1].split(".")[0]  # Extract number before the extension
    prefix = "_".join(parts[:-1])  # Join the rest of the parts as prefix
    
    # Get the current timestamp
    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # Create the new filename
    new_filename = f"{frame_number}_{prefix}_{current_time}.jpg"

    return new_filename


def get_gps_data(exif_data):
    # Extracts GPS latitude, longitude, and altitude from EXIF data.
    
    if "GPS" not in exif_data or not exif_data["GPS"]:
        return None, None, None

    gps_info = exif_data["GPS"]

    def decode_coord(coord):

        # Decodes GPS coordinates from EXIF format (rational numbers)
        # to degrees, minutes, seconds.

        return [value[0] / value[1] for value in coord]

    def get_coordinate(coord, ref):
        """Converts GPS coordinates to decimal degrees."""
        if coord is None or ref is None:
            return None
        degrees, minutes, seconds = decode_coord(coord)
        decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
        if ref in [b'S', b'W']:
            decimal = -decimal
        return decimal

    lat = get_coordinate(gps_info.get(2), gps_info.get(1))  # Latitude
    lon = get_coordinate(gps_info.get(4), gps_info.get(3))  # Longitude
    # Altitude
    altitude_data = gps_info.get(6)
    if altitude_data and len(altitude_data) == 2:
        alt = altitude_data[0] / altitude_data[1]
    else:
        alt = None

    return lat, lon, alt

def detect_nonblank_height(img_path):
    """
    Detect width and non-blank height of an image
    assuming the blank region is at the top or bottom and is pure black.
    """
    # Read as grayscale (fastest)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image not found.")

    h, w = img.shape

    # ---------- Find first non-blank row (top) ----------
    top = 0
    for i in range(h):
        if img[i].any():   # any non-zero pixel?
            top = i
            break

    # ---------- Find last non-blank row (bottom) ----------
    bottom = h - 1
    for i in range(h - 1, -1, -1):
        if img[i].any():  # any non-zero pixel?
            bottom = i
            break

    # Non-blank height
    nonblank_height = bottom - top + 1

    return w, nonblank_height

def natural_key(text):
    # Helper for natural sorting
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', text)]

def predict_all_imgs(mdl_dirs, img_dir, rst_dir, csv_path, print_mask, create_label):
    cnt = 0
       
    # Ensure the result folder exists, if not, create it
    if not os.path.exists(rst_dir):
        os.makedirs(rst_dir)

    if create_label:

        # Create two folders to store the images and the labels
        new_img_dir = os.path.join(rst_dir, 'images')
        if not os.path.exists(new_img_dir):
            os.makedirs(new_img_dir)
        lbl_dir = os.path.join(rst_dir, 'labels')
        if not os.path.exists(lbl_dir):
            os.makedirs(lbl_dir)

    # CSV file name
    csv_file = os.path.join(rst_dir, csv_path)
    # Write the header of the CSV file
    headers = ['Image-Name', 'Alligator-H', 'Alligator-L', 'Alligator-M', 'Block-H', 'Block-L', 'Block-M', 
              'L-T-H', 'L-T-L', 'L-T-M', 'Patch-H', 'Patch-L', 'Patch-M', 'Ravel-H', 'Ravel-M', 'Weather-H', 'Weather-L', 'Weather-M','Pothole',
              'Latitude', 'Longitude', 'Width', 'Length']
    
    # Write headers to the CSV file
    with open(csv_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(headers)

    print(f"CSV file '{csv_file}' created with headers: {headers}")

    # Predict distress for all images in the image folder
    for img_name in sorted(os.listdir(img_dir), key=natural_key):
        if img_name.lower().endswith(('.jpg', '.png')):
            img_path = os.path.join(img_dir, img_name)
            img_file=Image.open(img_path)
            img_file_cv = cv2.imread(img_path)
            # Retrieve EXIF data safely
            exif_bytes = img_file.info.get('exif', b"")
            if exif_bytes:
                try:
                    exif_data = piexif.load(exif_bytes)
                    lat, lon, _ = get_gps_data(exif_data)
                except Exception as e:
                    print(f"Error loading EXIF data: {e}")
                    lat = None
                    lon = None
            else:
                print("No EXIF data found.")
                lat = None
                lon = None
            # exif_data = piexif.load(img_file.info.get('exif', b""))
            # lat, lon, alt = get_gps_data(exif_data)
            global input_img_size  # Use 'global' to modify the global variable
            input_img_size, nonblank_height = detect_nonblank_height(img_path)
            ft_px_ratio = 1/100  # 100 pixels per foot; The road is 12 feet wide.
            csv_width = input_img_size * ft_px_ratio
            csv_length = nonblank_height * ft_px_ratio
            # input_img_size = img_file.size[0] # get the width of the image
            print(f"the name of the image is {img_name}")
            print(f"the width of the image is {input_img_size}")
            # img_width=640
            # img_height=640
            # img_file.resize((img_width, img_height))
            if create_label:
                # time_now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") # get the current time as part of the image and label name
                # new_img_name = rename_file(img_name)
                new_img_name = rename_file(img_name)
                new_img_path = os.path.join(new_img_dir, new_img_name)
                img_file.save(new_img_path)
                lbl_name = new_img_name.replace('.jpg', '.txt').replace('.png', '.txt')
                label_path = os.path.join(lbl_dir, lbl_name)
                # print(f"Image saved in the folder '{new_img_dir}' with the name '{new_img_path}'")
                # print(f"Label saved in the folder '{lbl_dir}' with the name '{label_path}'")
                with open(label_path, 'w') as f:
                    f.write("")

            # print(img_path)
            res = predict_model(mdl_dirs, img_file_cv, img_dir, rst_dir, img_name)
            cvs_file_1 = open(csv_file, "a")
            # pci = img_name.split('_')[0]
            # if int(pci) > 50:
                # continue
            # predictedPCI = regr.predict([[res[0].area,res[1].area,res[2].area,res[3].area,res[4].area]])
            to_write = img_dir+"/res_"+ img_name + ","
            to_write += str(round(res[0].area,1)) + "," #Alligator-H
            to_write += str(round(res[1].area,1)) + "," #Alligator-L #Unit is linear feet
            to_write += str(round(res[2].area,1)) + "," #Alligator-M
            to_write += str(round(res[3].area,1)) + "," #Block-H
            to_write += str(round(res[4].area,1)) + "," #Block-L
            to_write += str(round(res[5].area,1)) + "," #Block-M
            to_write += str(round(res[6].area,1)) + "," #L-T-H # Unit is linear feet
            to_write += str(round(res[7].area,1)) + "," #L-T-L # Unit is linear feet
            to_write += str(round(res[8].area,1)) + "," #L-T-M # Unit is linear feet
            to_write += str(round(res[9].area,1)) + "," #Patch-H
            to_write += str(round(res[10].area,1)) + "," #Patch-L
            to_write += str(round(res[11].area,1)) + "," #Patch-M

            if run_ravel_weather:
                to_write += str(round(res[12].area,1)) + "," #Ravel-H
                to_write += str(round(res[13].area,1)) + "," #Ravel-M
                to_write += str(round(res[14].area,1)) + "," #Weather-H
                if csv_length < 12:
                    # If the length of the road segment is less than 12 ft, set Weather-L area to 0
                    to_write += str(round(res[17].area - 144 + csv_length*12,1)) + "," #Weather-L
                else:
                    to_write += str(round(res[17].area,1)) + "," #Weather-L
                to_write += str(round(res[15].area,1)) + "," #Weather-M
            else:
                to_write += str(0) + "," + str(0) + "," + str(0) + "," + str(0) + "," + str(0) + ","
            if run_pothole:
                to_write += str(round(res[18].area,1)) + "," #Pothole
            else:
                to_write += str(0) + ","
            if not print_mask:
                if lat is not None and lon is not None:
                    to_write += str(lat) + "," + str(lon) + ","
                else:
                    to_write += "None,None,"
                # to_write += str(int(predictedPCI)) + "\n"
            else:
                if lat is not None and lon is not None:
                    to_write += str(lat) + "," + str(lon) + ","
                else:
                    to_write += "None,None,"
                # to_write += "alligator," + write_points(res[0].mask)
                # to_write += "longtrans," + write_points(res[1].mask)
                # to_write += "bricks," + write_points(res[2].mask)
                to_write += "alligator_h," + write_points(res[0].mask)+","
                to_write += "alligator_l," + write_points(res[1].mask)+","
                to_write += "alligator_m," + write_points(res[2].mask)+","
                to_write += "block_h," + write_points(res[3].mask)+","
                to_write += "block_l," + write_points(res[4].mask)+","
                to_write += "block_m," + write_points(res[5].mask)+","
                to_write += "l_t_h," + write_points(res[6].mask)+","
                to_write += "l_t_l," + write_points(res[7].mask)+","
                to_write += "l_t_m," + write_points(res[8].mask)+","
                to_write += "patch_h," + write_points(res[9].mask)+","
                to_write += "patch_l," + write_points(res[10].mask)+","
                to_write += "patch_m," + write_points(res[11].mask)+","
                to_write += "ravel_h," + write_points(res[12].mask)+","
                to_write += "ravel_m," + write_points(res[13].mask)+","
                to_write += "weather_h," + write_points(res[14].mask)+","
                to_write += "weather_m," + write_points(res[15].mask)+","
            to_write += str(round(csv_width,1)) + ","
            to_write += str(round(csv_length,1)) + "\n"
            cvs_file_1.write(to_write)

            if create_label:
                # Map class ID to (class_name, res_index) for getting threshold and accessing res
                class_id_to_info = {
                    0: ('Alligator-H', 0), 1: ('Alligator-L', 1), 2: ('Alligator-M', 2),
                    3: ('Block-H', 3), 4: ('Block-L', 4), 5: ('Block-M', 5),
                    6: ('L-T-H', 6), 7: ('L-T-L', 7), 8: ('L-T-M', 8),
                    9: ('Patch-H', 9), 10: ('Patch-L', 10), 11: ('Patch-M', 11),
                    12: ('Ravel-H', 12), 13: ('Ravel-M', 13),
                    14: ('Weather-H', 14), 15: ('Weather-M', 15)
                }
                if run_ravel_weather:
                    class_id_to_info[16] = ('Weather-No', 16)
                if run_pothole:
                    # Pothole is at res[18] if both flags, otherwise check return statement
                    # If both run_ravel_weather and run_pothole: res[18] = pothole
                    # If only run_pothole: pothole is not in res (needs check)
                    if run_ravel_weather:
                        class_id_to_info[17] = ('Pothole', 18)  # Both flags: pothole is at index 18
                    # else: pothole not in return if only run_pothole (needs to be handled separately)
                
                max_class_id = 17 if (run_ravel_weather and run_pothole) else (16 if run_ravel_weather else 15)
                
                with open(label_path, 'w') as f:
                    for class_id in range(0, max_class_id + 1, 1):
                        if class_id not in class_id_to_info:
                            continue
                        class_name, res_idx = class_id_to_info[class_id]
                        min_area = merge_area_thresholds.get(class_name)
                        mask_data = write_points(res[res_idx].mask, min_area=min_area)
                        if int(mask_data[0]) > 0:
                            for j, line in enumerate(mask_data.split('\n')):
                                if j > 0 and len(line) > 0:
                                    f.write(str(class_id) + " " + line.replace(",", " ") + "\n")
                        else:
                            continue

            cnt += 1
            # if cnt == 30: # # # # Uncomment this line to limit the number of images to process
            #     print(f"Processed {cnt} images. Stopping further processing.")
            #     break
    print(f"Predicted distress for {cnt} images in the folder '{img_dir}'")
    print(f"Results saved in the folder '{rst_dir}' and the CSV file '{csv_path}'")


# # # predict all images in the image folder # run the following code to predict distress for all images in the image folder
# # # Parameters: mdl_dir, img_dir, csv_path, print_mask
# mdl_dir='segment_runs/train3/weights/best.pt'
# img_dir='2024fall/cherrySt'
# csv_result_file='predict_DC1.csv'
# result_dir='2024fall/cherrySt/Results'
# print_mask=True
# create_label=True
# # # Predicting distress results for one image # uncomment the following section of code to run the example
# # # #Use relative file path for the image 
# mdl_dir='segment_runs/train3/weights/best.pt'
# testimage_file='civil586spring24/IvySt/trimmed_GX010170.MP4/processed_frames/td-frame_11.jpg'
# predict_one_image(testimage_file, mdl_dir)   # predict distress for one image

if __name__ == "__main__":
    main(sys.argv[1:])
    # Set result_dir after img_dir is set by main()
    result_dir = img_dir + '/Results_' + current_date
    logging.info(f'Image directory is {img_dir}')
    logging.info(f'Result directory is {result_dir}')
    
    # Run prediction
    predict_all_imgs(mdl_dirs, img_dir, result_dir, csv_result_file, print_mask, create_label)
    cmd=f"cp data.yaml {result_dir}/data.yaml"
    os.system(cmd)
    
    # Create JSON file
    video_info = {
        "video_path": "example_video.MP4",
        "video_creation_time": "data time"
    }
    csv_file_path = os.path.join(result_dir, csv_result_file)  # Update with the path to your CSV file
    output_json_filename = csv_result_file.split(".")[0] + ".json"
    output_json_path = os.path.join(result_dir, output_json_filename)

    # Parse the CSV file
    data_from_csv = []
    with open(csv_file_path, mode='r') as csv_file:
        csv_reader = csv.DictReader(csv_file)  # Automatically handles headers
        for row in csv_reader:
            data_from_csv.append(row)

    # Combine the information
    final_data = {
        "video_info": video_info,
        "frame_data": data_from_csv
    }

    # Save to JSON file
    with open(output_json_path, mode='w') as json_file:
        json.dump(final_data, json_file, indent=4)

    print(f"JSON file has been created: {output_json_path}")

    end_running_time = datetime.datetime.now()
    logging.info(f"Total running time: {end_running_time - start_running_time}")
    print(f"Total running time: {end_running_time - start_running_time}")
    
    if create_label:
        if simple_labels:
            # call the function in mask_clean_util.py
            simplify_labels(os.path.join(result_dir, 'labels'))