## This script will get information from command line.
# get video's information
# Gets the total frames and GPS information of a video.
# Returns:  A tuple containing the total frames information of the video.
# Run this one
# Extract images from a mp4 video
# Convert a perspective image to a top-down image
# Save the top-down images to a folder
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # CUDA GPU numbers match nvidia-smi
import cv2
import sys
import getopt
import subprocess
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import tkinter as tk
from ultralytics import YOLO
from ultralytics.utils import ops
from skimage.morphology import skeletonize
import datetime
import logging
import piexif
import json
import csv
import re
import concurrent.futures
import multiprocessing
import bisect
import torch

# video_path = 'data/10-25-24Keyes/GX010079.MP4'
# project_folder = '10-25-24Keyes'
# # python image_pro_sh_v3_para.py -v data/10-25-24Keyes/GX010079.MP4 -p 10-25-24Keyes True False
import getopt
import sys

def main(argv):
    global agency_name, video_path, project_folder, create_label, save_intermediate_images
    agency_name = ''
    video_path = ''
    project_folder = ''
    create_label = False
    save_intermediate_images = True
    print(f"Received argv: {argv}")  # Debug: Show input arguments
    try:
        opts, args = getopt.getopt(argv, "ha:v:p:", ["agency_name=", "video_path=", "p_folder="])
    except getopt.GetoptError as e:
        print(e)      
        print('Usage: image_pro_sh_v3.py -a <agency_name> -v <video_path> -p <project_folder> <create_label> <save_intermediate_images>')
        sys.exit(2)
    
    for opt, arg in opts:
        if opt == '-h':
            # python image_pro_sh_v3_para.py -v data/10-25-24Keyes/GX010079.MP4 -p 10-25-24Keyes True False
            print('Usage: image_pro_sh_v3.py -a <agency_name> -v <video_path> -p <project_folder> <create_label> <save_intermediate_images>')
            sys.exit()
        elif opt in ("-a", "--agency_name"):
            agency_name = arg
        elif opt in ("-v", "--video_path"):
            video_path = arg
        elif opt in ("-p", "--p_folder"):
            project_folder = arg

    if len(args) != 2:  
        print('Usage: image_pro_sh_v3.py -a <agency_name> -v <video_path> -p <project_folder> <create_label> <save_intermediate_images>')
        sys.exit(2)

    create_label = args[0].lower() == 'true'
    save_intermediate_images = True if args[1] == 'True' else False

    print(f'Video path is {video_path}')
    print(f'Project folder is {project_folder}')
    print(f'Create_label is {create_label}')
    print(f'Save_intermediate_images is {save_intermediate_images}')

if __name__ == "__main__":
    ## For debugging, comment the following line
    main(sys.argv[1:])

    # # For debugging, uncomment the following lines
    # video_path = 'data/10-25-24Keyes/GX010079.MP4'
    # project_folder = '10-25-24Keyes'
    # create_label = True
    # save_intermediate_images = False

start_running_time = datetime.datetime.now()

logging.basicConfig(
    filename='image_pro_log.txt',
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# Extract the file name
video_name = os.path.basename(video_path)

# Create the output folder
output_folder = os.path.join("outputimages", project_folder, video_name)

os.makedirs(output_folder, exist_ok=True)


def get_video_info(video_path):

  # Open the video file
  video = cv2.VideoCapture(video_path)

  # Get the total number of frames in the video
  num_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    # Get the frame rate of the video
  fps = video.get(cv2.CAP_PROP_FPS)

  # Get the width and height of the video frames
  frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
  frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

#   # Get the GPS information of the video
#   gps_info = video.get(cv2.CAP_PROP_GPS_LATITUDE)

  # Release the video capture object
  video.release()

  return num_frames, fps, frame_width, frame_height #, gps_info


# print(f"GPS information: {gps_info}")

# A function to get the GPS coordinates from a video
def get_gps_coords(video_path):
    """GoPro GPS track [(t_video_sec, lon, lat, None)] and its UTC offset (median GPSDateTime epoch - t), or None."""
    # The GPS track is stored as one embedded document per second of video ([DocK]), each holding
    # several samples ([DocK], [DocK-1], ...): 10 per second for GPS9, ~18 for GPS5. File-level
    # (non-Doc) GPS entries are not track samples and are skipped.
    result = subprocess.run(['exiftool', '-ee3', '-n', '-G3', '-s', '-GPSDateTime', '-GPSLatitude', '-GPSLongitude', video_path],
                            capture_output=True, text=True)
    samples = {} # (K, j) -> {'GPSLatitude': lat, 'GPSLongitude': lon, 'GPSDateTime': utc_epoch}
    for line in result.stdout.splitlines():
        # sample: [Doc1-3]        GPSLatitude                     : 39.7263788
        #         [Doc1-3]        GPSDateTime                     : 2026:10:18 17:57:19.200
        m = re.match(r'\[Doc(\d+)(?:-(\d+))?\]\s+(GPSLatitude|GPSLongitude|GPSDateTime)\s*:\s*(.+?)\s*$', line)
        if m:
            key = (int(m.group(1)), int(m.group(2) or 0))
            if m.group(3) == 'GPSDateTime':
                try:
                    dt = datetime.datetime.strptime(m.group(4).rstrip('Z'), '%Y:%m:%d %H:%M:%S.%f' if '.' in m.group(4) else '%Y:%m:%d %H:%M:%S')
                except ValueError:
                    continue
                samples.setdefault(key, {})['GPSDateTime'] = dt.replace(tzinfo=datetime.timezone.utc).timestamp()
            else:
                try:
                    samples.setdefault(key, {})[m.group(3)] = float(m.group(4))
                except ValueError:
                    continue

    per_doc = {} # K -> number of samples in that one-second document
    for k, _ in samples:
        per_doc[k] = per_doc.get(k, 0) + 1

    if not per_doc:
        return [], None
    # Sample rate = most common samples per document; the last document is usually a partial second.
    rate = max(set(per_doc.values()), key=list(per_doc.values()).count)

    coords = [] # list of (time in seconds, lon, lat, alt), sorted by time; GoPro altitude is not used
    utc_diffs = [] # GPSDateTime epoch - video time, per sample that has both
    for (k, j), s in sorted(samples.items()):
        t = (k - 1) + j / max(rate, per_doc[k])
        if 'GPSLatitude' in s and 'GPSLongitude' in s:
            coords.append((t, s['GPSLongitude'], s['GPSLatitude'], None))
        if 'GPSDateTime' in s:
            utc_diffs.append(s['GPSDateTime'] - t)
    utc_offset = float(np.median(utc_diffs)) if utc_diffs else None
    return coords, utc_offset
coords, gopro_utc_offset = get_gps_coords(video_path) # get the GPS coordinates from the video exif data
if coords:
    print(f"GPS samples: {len(coords)} over {coords[-1][0]:.1f} s (~{len(coords) / max(coords[-1][0], 1):.1f} Hz)")
else:
    print("GPS samples: 0")

# ---- RTK GPS: use an RTK CSV next to the video in place of GoPro GPS when its times cover the video ----
RTK_TIME_OFFSET = 0.0   # seconds added to RTK video times (latency tweak); GoPro GPSDateTime and RTK timestamp agreed at 0 on GX010300
LEVER_ARM_FT = 0.0     # tagged road patch is this far AHEAD of the RTK antenna along the direction of travel
RTK_MIN_COVERAGE = 0.9  # fraction of [0, video_length] the RTK samples must cover
RTK_MAX_GAP = 1.0       # seconds; largest allowed gap between RTK samples inside the video
RTK_MAX_MEDIAN_DIST = 15.0  # meters; median RTK-vs-GoPro distance must be under this
EARTH_R = 6371000.0

def _haversine_m(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))

def _track_at(track, times, t):
    """(lon, lat) of a sorted [(t, lon, lat, ...)] track at time t, linearly interpolated (clamped at the ends)."""
    k = bisect.bisect_right(times, t)
    if k == 0:
        return track[0][1], track[0][2]
    if k == len(track):
        return track[-1][1], track[-1][2]
    p1, p2 = track[k - 1], track[k]
    a = (t - p1[0]) / (p2[0] - p1[0]) if p2[0] > p1[0] else 0.0
    return p1[1] + (p2[1] - p1[1]) * a, p1[2] + (p2[2] - p1[2]) * a

def load_rtk_csv(path):
    """RTK export CSV -> sorted [(utc_epoch, lon, lat, alt)], or None if it is not an RTK export / too few rows."""
    try:
        with open(path, newline='') as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not {'timestamp', 'latitude', 'longitude'} <= set(reader.fieldnames):
                return None
            has_fix = 'fix_quality' in reader.fieldnames
            rows, fix_counts = [], {}
            for r in reader:
                try:
                    t = datetime.datetime.fromisoformat(r['timestamp'].strip().replace('Z', '+00:00')).timestamp()
                    lon, lat = float(r['longitude']), float(r['latitude'])
                except (ValueError, TypeError, AttributeError):
                    continue
                if has_fix:
                    try:
                        fix = int(float(r['fix_quality']))
                    except (ValueError, TypeError):
                        fix = None
                    fix_counts[fix] = fix_counts.get(fix, 0) + 1
                    if fix == 0: # no fix
                        continue
                # Altitude is written as-is; this unit reports an ellipsoid-like height (about -29 m at Alameda).
                try:
                    alt = float(r.get('altitude') or '')
                except ValueError:
                    alt = None
                rows.append((t, lon, lat, alt))
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        print(f"RTK: cannot read {path}: {e}")
        return None
    if has_fix:
        print(f"RTK {os.path.basename(path)} fix_quality: {dict(sorted(fix_counts.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)))}")
    rows.sort(key=lambda r: r[0])
    return rows if len(rows) >= 2 else None

def apply_lever_arm(track, lever_arm_ft):
    """Shift each point of a [(t, lon, lat, alt)] track forward along the travel heading by lever_arm_ft."""
    d = lever_arm_ft * 0.3048
    if d == 0 or len(track) < 2:
        return track
    times = [p[0] for p in track]
    headings = []
    for t, lon, lat, _ in track:
        lon1, lat1 = _track_at(track, times, t - 1.0)
        lon2, lat2 = _track_at(track, times, t + 1.0)
        # local equirectangular: east / north displacement in meters
        dx = np.radians(lon2 - lon1) * EARTH_R * np.cos(np.radians(lat))
        dy = np.radians(lat2 - lat1) * EARTH_R
        headings.append(np.arctan2(dx, dy) if np.hypot(dx, dy) >= 0.5 else None) # bearing from north, clockwise
    good = next((h for h in headings if h is not None), None)
    if good is None:
        print("Lever arm: vehicle never moved; not applied")
        return track
    out, last = [], good # before the first good heading, use the first one found later in the track
    for (t, lon, lat, alt), h in zip(track, headings):
        if h is not None:
            last = h
        dlat = d * np.cos(last) / EARTH_R
        dlon = d * np.sin(last) / (EARTH_R * np.cos(np.radians(lat)))
        out.append((t, float(lon + np.degrees(dlon)), float(lat + np.degrees(dlat)), alt))
    print(f"Lever arm: {lever_arm_ft} ft ahead")
    return out

def find_rtk_coords(video_path, gopro_coords, gopro_utc_offset, video_length):
    """RTK track [(t_video, lon, lat, alt)] from a CSV next to the video that matches its times, or None."""
    if gopro_utc_offset is None:
        print("RTK: no GoPro GPS time; using GoPro GPS")
        return None
    folder = os.path.dirname(video_path) or '.'
    # Candidate CSVs: every *.csv next to the video (change here once the CSV location is decided)
    candidates = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith('.csv'))
    if not candidates:
        print("RTK: no CSV next to the video")
        return None
    gopro_times = [c[0] for c in gopro_coords]
    for path in candidates:
        name = os.path.basename(path)
        rows = load_rtk_csv(path)
        if rows is None:
            print(f"RTK: {name} rejected: not an RTK export or fewer than 2 usable rows")
            continue
        track = [(utc - gopro_utc_offset + RTK_TIME_OFFSET, lon, lat, alt) for utc, lon, lat, alt in rows]
        times = [p[0] for p in track]

        # Coverage of [0, video_length] and largest gap inside the video
        inside = [t for t in times if 0 <= t <= video_length]
        lo = bisect.bisect_left(times, 0.0)
        hi = bisect.bisect_right(times, video_length)
        if lo > 0:
            inside = [times[lo - 1]] + inside # include the neighbors that bracket the video
        if hi < len(times):
            inside = inside + [times[hi]]
        if len(inside) < 2:
            print(f"RTK: {name} rejected: coverage 0% of video")
            continue
        covered = min(inside[-1], video_length) - max(inside[0], 0.0)
        coverage = covered / video_length if video_length > 0 else 0.0
        max_gap = max(b - a for a, b in zip(inside, inside[1:]))
        if coverage < RTK_MIN_COVERAGE:
            print(f"RTK: {name} rejected: coverage {coverage:.0%} of video (< {RTK_MIN_COVERAGE:.0%})")
            continue
        if max_gap > RTK_MAX_GAP:
            print(f"RTK: {name} rejected: gap of {max_gap:.2f} s inside video (> {RTK_MAX_GAP} s)")
            continue

        # Sanity: RTK vs GoPro positions at ~10 matched times (raw antenna position, before the lever arm)
        if gopro_coords:
            t0, t1 = max(0.0, inside[0]), min(video_length, inside[-1])
            dists = []
            for t in np.linspace(t0, t1, 10):
                glon, glat = _track_at(gopro_coords, gopro_times, t)
                rlon, rlat = _track_at(track, times, t)
                dists.append(_haversine_m(glon, glat, rlon, rlat))
            med = float(np.median(dists))
            if med >= RTK_MAX_MEDIAN_DIST:
                print(f"RTK: {name} rejected: median distance to GoPro {med:.1f} m (>= {RTK_MAX_MEDIAN_DIST} m)")
                continue
            print(f"RTK: {name} median distance to GoPro {med:.2f} m, coverage {coverage:.0%}, max gap {max_gap:.2f} s")

        track = apply_lever_arm(track, LEVER_ARM_FT)
        track = [p for p in track if -1.0 <= p[0] <= video_length + 1.0]
        logging.info(f"{video_path}: GPS source RTK {path} ({len(track)} samples, lever arm {LEVER_ARM_FT} ft)")
        return track
    logging.info(f"{video_path}: GPS source GoPro (no matching RTK CSV)")
    return None

def gps_at_frame(frame_idx):
    """[lon, lat, alt] at video frame *frame_idx*, linearly interpolated between GPS samples, or None.
    alt is None unless both neighboring samples have it (RTK only)."""
    if not coords:
        return None
    t = frame_idx / fps
    k = bisect.bisect_right(coord_times, t)
    if k == 0:
        return [coords[0][1], coords[0][2], coords[0][3]]
    if k == len(coords):
        return [coords[-1][1], coords[-1][2], coords[-1][3]]
    (t1, lon1, lat1, alt1), (t2, lon2, lat2, alt2) = coords[k - 1], coords[k]
    a = (t - t1) / (t2 - t1) if t2 > t1 else 0.0
    alt = alt1 + (alt2 - alt1) * a if alt1 is not None and alt2 is not None else None
    return [lon1 + (lon2 - lon1) * a, lat1 + (lat2 - lat1) * a, alt]

def tag_gps(image_path, frame_idx):
    """Write the GPS position of video frame *frame_idx* into *image_path* with exiftool."""
    cur_gps = gps_at_frame(frame_idx)
    if cur_gps is None:
        print(f"Warning: Insufficient GPS data from frame {frame_idx}")
        return
    print("GPS coords:", cur_gps)
    latitude_ref = 'N' if cur_gps[1] >= 0 else 'S'
    longitude_ref = 'E' if cur_gps[0] >= 0 else 'W'
    cmd = f"exiftool -GPSLatitude={abs(cur_gps[1]):.9f} -GPSLongitude={abs(cur_gps[0]):.9f} -GPSLatitudeRef={latitude_ref} -GPSLongitudeRef={longitude_ref}"
    if cur_gps[2] is not None:
        cmd += f" -GPSAltitude={abs(cur_gps[2]):.3f} -GPSAltitudeRef#={1 if cur_gps[2] < 0 else 0}"
    os.system(f"{cmd} {image_path}")

def get_creation_date(video_path):
    # Run exiftool to get the creation date
    result = subprocess.run(['exiftool', '-CreateDate', video_path], capture_output=True, text=True)
    output = result.stdout

    # Extract the creation date from the output
    for line in output.split('\n'):
        if 'Create Date' in line:
            create_date = line.split(':', 1)[1].strip()
            return create_date
    return None

# Get the creation date of the video
video_create_time = get_creation_date(video_path)
print(f"video path: {video_path}")
print(f"Video creation time: {video_create_time}")

num_frames, fps, frame_width, frame_height= get_video_info(video_path)
video_length = num_frames / fps
rounded_fps = round(fps)
print(f"Total frames: {num_frames}")

print(f"Frame width: {frame_width}")
print(f"Frame height: {frame_height}")
print(f"Video length: {video_length} seconds")

rtk_coords = find_rtk_coords(video_path, coords, gopro_utc_offset, video_length)
if rtk_coords:
    coords = rtk_coords
    print(f"GPS source: RTK ({len(coords)} samples)")
else:
    print("GPS source: GoPro")
coord_times = [c[0] for c in coords]

def _save_frame(output_path, frame):
    try:
        success = cv2.imwrite(output_path, frame)
        if not success:
            print(f"[ERROR] Failed to save frame: {output_path}")
    except Exception as e:
        print(f"[ERROR] Exception saving frame {output_path}: {e}")

def extract_images_from_video(video_path, output_folder, max_workers=None):

  # Open the video file
  video = cv2.VideoCapture(video_path)

  # Get the frame rate of the video
  fps = video.get(cv2.CAP_PROP_FPS)
  print(f"Frame rate: {fps}")
  fps = round(fps)
  # Get the total number of frames in the video
  num_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
  print("Running")

  # Extract images from the video
  if fps == 120:
      Gap = 3 # Extract every 3rd frame
  elif fps == 30:
      Gap = 1 # Extract every frame
  else:
      Gap = 1

  # Decoding stays sequential (one VideoCapture, read from one thread), but
  # each frame's JPEG encode + disk write is independent, so it runs in a
  # worker thread while the next frame is being decoded.
  with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
    for i in range(num_frames):
      ret, frame = video.read()
      if ret:
        if i in range(0, num_frames, Gap):
          # Save the frame to the output folder
          output_path = os.path.join(output_folder, f"frame_{i}.jpg")
          executor.submit(_save_frame, output_path, frame)

    # Release the video capture object once all frames are decoded
    video.release()
  # Exiting the `with` block above waits for any still-pending frame writes

# Use the function to extract images from the video
extract_images_from_video(video_path, output_folder)

# # Define four source points (top-left, top-right, bottom-right, bottom-left)
# pts1 = np.float32([    # 4 points of the original image for trimmed_GX010052.MP4
#   [1336, 346], 
#   [2745, 335], 
#   [3664, 1210], 
#   [376, 1176]
# ])

# # Define corresponding points in the output image
# pts2 = np.float32([ # 4 points of the top-down image for trimmed_GX010052.MP4
#   [1500, 100], 
#   [2700, 100], 
#   [2700, 1300], 
#   [1500, 1300]
# ]) 

# Path to the calibration_para.txt file
file_path = os.path.join("outputimages",project_folder,"calibration_para.txt")

# Initialize variables
pts1 = []
pts2 = []
roi_list = []

# Read the file and extract data
with open(file_path, "r") as file:
    # Skip the first line
    lines = file.readlines()[1:4]
    
    # Extract pts1
    pts1 = eval(lines[0].split(":", 1)[1].strip())
    
    # Extract pts2
    pts2 = eval(lines[1].split(":", 1)[1].strip())
    
    # Extract roi_list
    roi_list = eval(lines[2].split(":", 1)[1].strip())

# Output the parsed data
pts1 = np.float32(pts1)
pts2 = np.float32(pts2)
roi_list = [int(roi_list[0])-frame_width, int(roi_list[1]), int(roi_list[2]), int(roi_list[3])]
print("pts1:", pts1)
print("pts2:", pts2)
print("roi_list:", roi_list)
PX_PER_FT = 100  # project scale: 100 pixels per foot
road_width_px = roi_list[2]  # road width in pixels from calibration_para.txt (e.g. 1200, 1400)
print("road_width_px:", road_width_px)

# A function to convert a perspective image to a top-down image
def perspective_to_topdown(image, pts1, pts2):
    # Calculate the transformation matrix
    transformation_matrix = cv2.getPerspectiveTransform(pts1, pts2)

    # Get the width and height of the output image
    output_width = int(np.sqrt((pts2[0][0] - pts2[1][0])**2 + (pts2[0][1] - pts2[1][1])**2))*6
    output_height = int(np.sqrt((pts2[1][0] - pts2[2][0])**2 + (pts2[1][1] - pts2[2][1])**2))*6

    # Apply the transformation matrix to the image
    top_down_image = cv2.warpPerspective(image, transformation_matrix, (output_width, output_height))

    return top_down_image

def is_image_file(filename):
    """Check if a file is an image file."""
    image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp']
    return any(filename.lower().endswith(ext) for ext in image_extensions)

def process_image_file(filename, file_path, output_folder, pts1, pts2):
    """Process an image file. Runs in a worker process, so pts1/pts2 are passed
    in explicitly rather than relying on the module's global variables."""
    # Avoid OpenCV spawning its own thread pool inside each worker process,
    # which would oversubscribe the CPU on top of the process-level parallelism.
    cv2.setNumThreads(1)

    try:
        image = cv2.imread(file_path)
        top_down_image = perspective_to_topdown(image, pts1, pts2)

        # Convert the image to grayscale
        gray = cv2.cvtColor(top_down_image, cv2.COLOR_BGR2GRAY)

        # Create a binary mask where non-zero pixels are white
        _, binary_mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

        # Find the bounding rectangle of the non-zero regions
        coords = cv2.findNonZero(binary_mask)
        xx, yy, ww, hh = cv2.boundingRect(coords)

        # Crop the image using the bounding rectangle
        trimmed_top_down_image = top_down_image[yy:yy+hh, xx:xx+ww]

        cv2.imwrite(os.path.join(output_folder,"td-" + filename), trimmed_top_down_image)
        print("Processing:", file_path)
    except Exception as e:
        print(f"Skipping {filename}: {e}")

def process_all_image_files(folder_path, output_folder, max_workers=None):
    """Process all image files in a folder in parallel."""
    os.makedirs(output_folder, exist_ok=True)

    filenames = [
        filename for filename in os.listdir(folder_path)
        if is_image_file(filename) and os.path.isfile(os.path.join(folder_path, filename))
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_image_file, filename,
                             os.path.join(folder_path, filename),
                             output_folder, pts1, pts2): filename
            for filename in filenames
        }
        for future in concurrent.futures.as_completed(futures):
            filename = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"Error processing {filename}: {e}")


folder_path = output_folder  
output_folder_top_down = output_folder +'/output_top_down_images'
process_all_image_files(folder_path, output_folder_top_down)

input_folder_top_down = output_folder+'/output_top_down_images'
output_folder_crop = output_folder+'/output_cropped_td_images'
y_adjust = 0 # adjust the y-coordinate (height) of the top-down image if needed
x_adjust = 0 # adjust the starting of x-coordinate (width) (default=165) of the top-down image


# Function to detect the first row from the bottom with width >= road_width_px pixels
def detect_non_blank_line_and_column(image_path, min_width=road_width_px):
    # Load the image
    image = Image.open(image_path)
    
    # Convert the image to RGB format
    image = image.convert('RGB')
    
    # Get the dimensions of the image
    width, height = image.size
    
    # Iterate over each row from bottom to top; y is the row number
    for y in range(height - 1, -1, -1):
        # Get the pixels in the current row
        row_pixels = [image.getpixel((x, y)) for x in range(width)]
        
        # Count the number of non-blank pixels in the row
        non_blank_pixel_count = sum(1 for pixel in row_pixels if pixel != (0, 0, 0))
        
        # Check if the count is greater than or equal to the minimum width
        if non_blank_pixel_count >= min_width:
            # Find the column number of the first non-blank pixel in this row
            for x in range(0,width,1):
                if row_pixels[x] != (0, 0, 0):
                    return y, x
    
    # Return None if no such row is found
    return None, None

if len(roi_list) == 4:    
    x1 = roi_list[0]
    height = roi_list[3]
    x2 = roi_list[2]+x1
else:
    # Use dectect_non_blank_line_and_column function to find the height and x1
    image_path = os.path.join(input_folder_top_down, 'td-frame_0.jpg')
    height, x1 = detect_non_blank_line_and_column(image_path)
    height = height - 4 - y_adjust
    x1 = x1 + 4 + x_adjust
    x2 = x1 + road_width_px
    if height is not None: # if a row is found with width >= road_width_px pixels
        print(f"First row from the bottom with width >= {road_width_px} pixels: {height}")
        print(f"Column number of the first non-blank pixel in this row: {x1}")
    else:
        print(f"No row found with width >= {road_width_px} pixels")

# # Check the cropped image to adjust the height, x1, x2 as needed
# height = 1220
# x1 = 1255
# x2 = x1+road_width_px

# Trim image by remove_zero_region
def remove_zero_region(image_path):
    """
    Remove the zero-region (transparent or black) from the edges of the image.
    """
    img=Image.open(image_path)
    bbox = img.getbbox()
    cropped_img = img.crop(bbox)
    cropped_img.save(image_path)

def crop_image(image, pts):
    # Create a mask with the same shape as the image
    mask = np.zeros_like(image)

    # Draw a filled polygon on the mask using the four corners
    cv2.fillPoly(mask, [pts], (255, 255, 255))

    # Bitwise AND the image and the mask to get the cropped image
    cropped_image = cv2.bitwise_and(image, mask)

    return cropped_image


def crop_single_image(filename, input_folder, output_folder, height, x1, x2):
    """Crop a single image. Runs in a worker process."""
    cv2.setNumThreads(1)  # avoid oversubscription across worker processes
    file_path = os.path.join(input_folder, filename)
    try:
        image = cv2.imread(file_path)
        if image is None:
            print(f"[ERROR] Could not read image: {filename}")
            return
        img_h, img_w = image.shape[:2]
        crop_width = x2 - x1
        # Validate crop parameters
        if height <= 0:
            print(f"[SKIP] Invalid height={height}: {filename}")
            return
        if crop_width <= 0:
            print(f"[SKIP] Invalid x range: x1={x1}, x2={x2}: {filename}")
            return
        if x1 < 0 or x2 > img_w:
            print(f"[SKIP] x range outside image width {img_w}: x1={x1}, x2={x2}: {filename}")
            return
        if height > img_h:
            print(f"[SKIP] height={height} exceeds image height {img_h}: {filename}")
            return
        # Define y crop bounds
        if height <= crop_width:
            y1 = 0
            y2 = height
        else:
            y1 = height - crop_width
            y2 = height
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            print(f"[SKIP] Empty crop: {filename}")
            print(f"       image shape={image.shape}, y1={y1}, y2={y2}, x1={x1}, x2={x2}")
            return
        output_path = os.path.join(output_folder, filename)
        success = cv2.imwrite(output_path, crop)
        if success:
            print(f"Cropped image saved: {filename}")
        else:
            print(f"[ERROR] Failed to save cropped image: {filename}")
    except Exception as e:
        print(f"[ERROR] Exception processing {filename}: {e}")

def crop_all_images_2(input_folder, output_folder, height, x1, x2, max_workers=None):
    # Create the output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    filenames = [
        filename for filename in os.listdir(input_folder)
        if os.path.isfile(os.path.join(input_folder, filename))
        and filename.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(crop_single_image, filename, input_folder,
                             output_folder, height, x1, x2): filename
            for filename in filenames
        }
        for future in concurrent.futures.as_completed(futures):
            filename = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"Error processing {filename}: {e}")


# Define the four corners of the region to crop, top-left, top-right, bottom-right, bottom-left 
pts = np.array([[1810,245], [3449,191], [3427,1832], [1808,1848]], dtype=np.int32)

# crop_all_images_2(input_folder, output_folder, 1359, 1485, 2713) # for parking lot
# Use crop_all_image2 function to crop all images into road_width_px wide. # for road, need to adjust the height, x1, x2
crop_all_images_2(input_folder_top_down, output_folder_crop, height, x1, x2) # for road, need to adjust the height, x1, x2

# Function to find the disparity between two images

# This function, find_disparity, aims to compute the disparity between two images (img1 and img2) using feature matching. 
# It uses the SIFT (Scale-Invariant Feature Transform) algorithm for feature detection 
# and FLANN (Fast Library for Approximate Nearest Neighbors) for feature matching. Disparity, 
# in this context, refers to the difference or shift between corresponding points in the two images.
def find_disparity(img1, img2, filename1=None, filename2=None):
    descriptor = cv2.SIFT_create()
    matcher = cv2.DescriptorMatcher_create(cv2.DescriptorMatcher_FLANNBASED)

    kps1, desc1 = descriptor.detectAndCompute(img1, None) # detect keypoints and compute descriptors
    kps2, desc2 = descriptor.detectAndCompute(img2, None) 

    # Early return if descriptors are insufficient
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
                  
        # write the image name to the log file
        logging.warning(f"Insufficient descriptors in:\n- {filename1}\n- {filename2}")
        return 0
    
    # Match descriptors using k-nearest neighbors (k=2) from img2 to img1
    rawMatch = matcher.knnMatch(desc2, desc1, k=2) # find the 2 nearest neighbors for each descriptor
    
    good = [] # store the good matches
    # ensure the distance is within a certain ratio of each other (i.e. Lowe's ratio test)
    ratio = 0.35 # ratio of the distance to the two nearest neighbors. If the ratio is less than 0.35, then the match is good.
    for m in rawMatch:
        if len(m) == 2 and m[0].distance < m[1].distance * ratio: # Lowe's ratio test
            # matches.append((m[0].trainIdx, m[0].queryIdx))
            good.append(m[0])
    # Initialize the disparity distance        
    total_dist = 0
    # Compute the disparity distance
    for i in range(len(good)):
        # find x, y of the keypoint in the first image (train image)
        x1, y1 = kps1[good[i].trainIdx].pt
        # find x, y of the keypoint in the second image (query image)
        x2, y2 = kps2[good[i].queryIdx].pt
        # Compute the vertical displacement (difference in y-coordinates)
        v = np.array([x1, y1]) - np.array([x2, y2])
        v = np.dot(v, np.array([0, 1])) # we only care about the vertical displacement
        total_dist += np.linalg.norm(v) # compute the norm of the vertical displacement

    return int(total_dist/len(good)) if len(good) > 0 else 0 # return the average disparity distance

def compute_adjacent_disparity(input_dir, idx1, idx2):
    """Compute disparity between two adjacent candidate frames. Runs in a
    worker process; self-contained since detection and matching for a given
    pair never need to be shared with any other pair."""
    img1 = cv2.imread(f'{input_dir}/td-frame_{idx1}.jpg')
    img2 = cv2.imread(f'{input_dir}/td-frame_{idx2}.jpg')
    return find_disparity(img1, img2,
                           f'{input_dir}/td-frame_{idx1}.jpg',
                           f'{input_dir}/td-frame_{idx2}.jpg')

# def find_disparity2(img1, img2):
#     img1 = cv2.resize(img1, (img1.shape[1]//2, img1.shape[0]//2))
#     img2 = cv2.resize(img2, (img2.shape[1]//2, img2.shape[0]//2))

#     img1 = img1.T
#     img2 = img2.T

#     vol = compute_ncc_vol(img1, img2, 5, 70)
#     disp = np.mean(get_disparity(vol))
#     print(disp)

#     return int(disp)

def mean_blend(img1, img2):
    assert(img1.shape == img2.shape)
    locs1 = np.where(cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY) != 0)
    blended1 = np.copy(img2)
    blended1[locs1[0], locs1[1]] = img1[locs1[0], locs1[1]]
    locs2 = np.where(cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY) != 0)
    blended2 = np.copy(img1)
    blended2[locs2[0], locs2[1]] = img2[locs2[0], locs2[1]]
    blended = cv2.addWeighted(blended1, 0.5, blended2, 0.5, 0)
    return blended

def blend_with_mask_matrix(src1, src2, mask):
    res_channels = []
    for c in range(0, src1.shape[2]):
        a = src1[:, :, c]
        b = src2[:, :, c]
        m = mask[:, :, c]
        res = cv2.add(
            cv2.multiply(b, cv2.divide(np.full_like(m, 255) - m, 255.0, dtype=cv2.CV_32F), dtype=cv2.CV_32F),
            cv2.multiply(a, cv2.divide(m, 255.0, dtype=cv2.CV_32F), dtype=cv2.CV_32F),
           dtype=cv2.CV_8U)
        res_channels += [res]
    res = cv2.merge(res_channels)
    return res

def blur_image(cv_image, radius, center, gaussian_core, sigma_x):
    blurred = cv2.GaussianBlur(cv_image, gaussian_core, sigma_x)

    circle_not_mask = np.zeros_like(cv_image)
    cv2.circle(circle_not_mask, center, radius, (255, 255, 255), -1)
#Smoothing borders
    cv2.GaussianBlur(circle_not_mask, (101, 101), 111, dst=circle_not_mask)
# Computing
    res = blend_with_mask_matrix(cv_image, blurred, circle_not_mask)
    return res

def make_mask(w, h):
    import math

    def sigmoid(x):
        y = np.zeros(len(x))
        for i in range(len(x)):
            y[i] = 1 / (1 + math.exp(-x[i]))
        return y
    sigmoid_ = sigmoid(np.arange(-1, 1, 2/w))
    alpha = np.repeat(sigmoid_.reshape((len(sigmoid_), 1)), repeats=h, axis=1)
    out = np.ones((w, h)) * (1.0 - alpha) + np.zeros((w, h)) * alpha
    return np.vstack([1 - out, out])

# Make sure to update it with the number of frames from the video in pavement_distresses.ipynb
THRESHOLD = 0
if rounded_fps == 120:
    GAP = 3
elif rounded_fps == 30:
    GAP = 1
else:
    GAP = 1

print(f"number of frames: {num_frames}")
NUM_FRAMES = int((num_frames)/GAP -2) # int(1197 / GAP) # Make sure to update it with the number of frames from the video in pavement_distresses.ipynb
# Create the output folder if it doesn't exist
output_dir = output_folder + '/processed_frames'
os.makedirs(output_dir, exist_ok=True)

def stitch_frames(input_dir, max_workers=None):
    h1, w1, _ = cv2.imread(f'{input_dir}/td-frame_0.jpg').shape #Reads the first image to determine the height and width

    # Every frame that could ever be read below is knowable up front: it's
    # always either frame 0 or one of the (i+1)*GAP candidates, regardless of
    # which disparities end up clearing THRESHOLD at runtime.
    candidate_indices = [0] + [(i + 1) * GAP for i in range(0, NUM_FRAMES - GAP - 1)]

    # Disparity between two ADJACENT candidate frames never depends on any
    # runtime decision, so every pair can be computed independently and in
    # parallel (unlike comparing against a dynamically-advancing last_known
    # frame), then assembled into an ordered list.
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        adjacent_disparities = list(executor.map(
            compute_adjacent_disparity,
            [input_dir] * (len(candidate_indices) - 1),
            candidate_indices[:-1],
            candidate_indices[1:],
        ))

    # Reconstruct the original accept/skip bookkeeping from the precomputed
    # list: accumulate adjacent disparities until the cumulative shift clears
    # THRESHOLD, then commit it as the disparity for that segment. With
    # THRESHOLD == 0 (current value) and disparity always >= 0, this always
    # accepts every candidate immediately, reproducing the original per-frame
    # disparities and used_frames exactly.
    disparities = []
    sum_disp = 0
    cum_disp = 0
    last_known = candidate_indices[0] # The last known frame used in stitching with a disparity
    used_frames = [candidate_indices[0]] # The list of used frames starting with the first frame 0
    for k in range(len(candidate_indices) - 1):
        cum_disp += adjacent_disparities[k]
        next_index = candidate_indices[k + 1]
        disparity = cum_disp
        if disparity < THRESHOLD:
            disparity = 0 # If the disparity is less than the threshold, set it to 0
        print(f'{last_known} - {next_index} disparity: {disparity}') # Print the disparity
        if disparity < THRESHOLD:
            disparity = 0
        else:
            used_frames.append(next_index) # Append the next frame to the list of used frames
            last_known = next_index # Update the last known frame
            disparities.append(disparity) # Append the disparity to the list of disparities
            cum_disp = 0
        sum_disp += disparity # Add the disparity to the sum of disparities

    # The total height of the combined image is calculated by 
    # adding the total disparity to the height of the first image (h1), adjusted by the last disparity.
    combine = np.zeros((sum_disp + h1 - disparities[-1], w1, 3), dtype=np.uint8)
    h2, _, _ = combine.shape
    prev_disp_sum = 0  # Initialize the previous disparity sum to 0
    print(disparities) 

    st_index = 0 # the starting index of the stitched images
    hh1 = road_width_px # height of the stitched single image (square tile)
    ww1 = road_width_px # width of the stitched single image
    stitching_td_frame = np.zeros((hh1, ww1, 3), dtype=np.uint8) # a blank stitching top-down frame
    pre_st_sum=0 # the previous sum of disparities for the stitched frames

    for i in range(len(used_frames)):
        img1 = cv2.imread(f'{input_dir}/td-frame_{used_frames[i]}.jpg')
        if i != len(used_frames) - 1:

            disparity = disparities[i]
            # Add the image 1 to the combined image
            combine[h2 - disparity - prev_disp_sum:h2 - prev_disp_sum, :, :] = img1[h1 - disparity:, :, :] 
            # combine[h2 - disparity - prev_disp_sum:h2 - prev_disp_sum, :, :] = blend
            # combine[h2 - disparity - prev_disp_sum:h2 - prev_disp_sum, :, :] = blend[h1 - disparity:, :, :]
            if hh1-pre_st_sum-disparity > 0:
                # print(f'hh1-pre_st_sum-disparity: {hh1-pre_st_sum-disparity}\n')
                # print(f'hh1-pre_st_sum: {hh1-pre_st_sum}\n')
                # print(f'h1-disparity: {h1-disparity}\n')
                stitching_td_frame[hh1-pre_st_sum-disparity:hh1-pre_st_sum, :, :] = img1[h1-disparity:, :, :] # add the image 1 to the stitching top-down frame
                pre_st_sum += disparity
            else:
                stitching_td_frame[:hh1-pre_st_sum, :, :] = img1[h1-(hh1-pre_st_sum):, :, :] # add the image 1 to the stitching top-down frame
                cv2.imwrite(f'{output_dir}/st_td_frame_{st_index}.jpg', stitching_td_frame) # save the stitching top-down frame
                print(f'Stitched frame saved: {output_dir}/st_td_frame_{st_index}.jpg')
                stitching_td_frame = np.zeros((hh1, ww1, 3), dtype=np.uint8)
                stitching_td_frame[2*hh1-disparity-pre_st_sum:, :, :] = img1[h1-disparity:h1-(hh1-pre_st_sum), :, :] # add rest of img1 disprity to the stitching top-down frame
                # attach the GPS coords of the current frame to the stitched image
                tag_gps(f'{output_dir}/st_td_frame_{st_index}.jpg', used_frames[i])
                st_index += 1
                pre_st_sum += disparity - hh1
            prev_disp_sum += disparity
    if pre_st_sum > 0:
        cv2.imwrite(f'{output_dir}/st_td_frame_{st_index}.jpg', stitching_td_frame) 
        print(f'Stitched frame saved: {output_dir}/st_td_frame_{st_index}.jpg')
        # attach the GPS coords of the last frame to the final stitched image
        tag_gps(f'{output_dir}/st_td_frame_{st_index}.jpg', used_frames[i])
    cmd=f"rm -f {output_dir}/*.jpg_original"
    os.system(cmd)
    return combine

combine = stitch_frames(output_folder_crop)

h, w, _ = combine.shape
if h < w*17: # 17 square tiles of road width (e.g. 12 ft x 17 = ~200 ft)
    if cv2.imwrite(output_folder + '/combine.jpg', combine):
        print('Save the combined image')
    else:
        print('Failed to save the combined image')  
else:
    for i in range(0, h, w*17):
        if cv2.imwrite(f'{output_folder}/combine{(h-i)//(w*17)}.jpg', combine[i:i+w*17, :, :]):
            print(f'Save the combined{(h-i)//(w*17)}.jpg image')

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
import builtins
from util.mask_clean_util import simplify_labels
from util.segment_label_clean_holes import label_clean_holes

# # predict all images in the image folder # run the following code to predict distress for all images in the image folder
# # Parameters: mdl_dir, img_dir, csv_path, print_mask
# mdl_dir='segment_runs/train/weights/best.pt'
img_dir=output_dir
csv_result_file='predict.csv'
current_date = datetime.datetime.now().strftime("%m-%d-%Y")
result_dir = img_dir + '/Results_' + current_date
h2, w2, _ = cv2.imread(f'{img_dir}/st_td_frame_0.jpg').shape #Reads the first image to determine the height and width
input_img_size= w2 # road_width_px # input the width of the image. It could be deteccted by the image size.
run_ravel_weather=True # set to True if you want to run raveling and weathering model
run_pothole=False # set to True if you want to run pothole model
# Set to True if you want to convert long transverse to block when long transverse is more than 22% of the image
convert_LT_to_Block=True #If True, use the 22% threshold for long transverse to block 
simple_labels = True # set to True if you want to simplify the labels using mask_clean_util.simplify_labels function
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
            # 'segment_runs/train35_60_2026-1-11/weights/best.pt',
            # 'segment_runs/train38_60_2026-4-3/weights/best.pt',
            'segment_runs/train38hp_2026-10-16/weights/best.pt',
            ]  


if run_ravel_weather:
    mdl_dirs_ravel_weather = [
            # 'segment_runs/train4-prw/weights/best.pt',
            # 'segment_runs/train10-prw/weights/best.pt',
            # 'segment_runs/train11-prw/weights/best.pt',
            # 'segment_runs/train28-prw/weights/best.pt',
            'segment_runs/train38-prw-60_2026-3-30/weights/best.pt',
            ]  
    
if run_pothole:
    mdl_dirs_pothole = [
            # 'segment_runs/train7-pot/weights/best.pt',
            'segment_runs/train8-pot/weights/best.pt',
            'segment_runs/train32-pot-61_2025-12-23/weights/best.pt',
            ]  


print_mask=False # set to True if you want to print the mask to csv file
create_label=True # set to True if you want to create label files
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

# THRESHOLD = 0.30 #confidence threshold for detection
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
# Weathering covers most of the road, so it is drawn as a clear mask with a polygon border of this width (px)
WEATHER_BORDER_PX = 3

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
    # mask_img: image with mask
    # return: area of mask
    # gray = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    # ret, thresh = cv2.threshold(gray, 50, 50, 50)
    # contours, _ = cv2.findContours(gray, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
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
    # print(f"crack length from skeleton is {length}\n")
    # # Calculate the area of the mask
    # area = np.sum(mask > 0)
    
    # # Calculate the average width as area divided by length
    # if length > 0:  # To avoid division by zero
    #     average_width = area / length
    # else:
    #     average_width = 0  # Default to zero if no length is detected
    # return length, average_width, skeleton
    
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
# border_thickness > 0 also outlines the mask (holes included) in `color`; transparency=0 leaves the inside clear.
def apply_transparent_mask(image, mask, color, transparency=0.3, border_thickness=0):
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
    if border_thickness > 0:
        border_contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended_img, border_contours, -1, color, border_thickness)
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
#     border_thickness: If > 0, outline the mask (holes included) in `color` with this width (px)


def apply_transparent_mask_with_centered_label(image, mask, color, class_name, transparency=0.3, 
                                               label_bg_alpha=0.3, font_scale=0.5, border_thickness=0):
  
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
    if border_thickness > 0:
        border_contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, border_contours, -1, color, border_thickness)
    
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


# This function takes a list of model paths, an image file, an image directory, a result path, and an image name as input.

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

# Prediction worker processes per GPU (each loads its own copy of the models). Bounded mostly by
# system RAM, since run_para_video_pro.sh runs several videos at once. Override with the env var.
WORKERS_PER_GPU = int(os.environ.get("WORKERS_PER_GPU", 2))

def _get_worker_devices():
    """Physical GPU ids, each repeated WORKERS_PER_GPU times (interleaved), or 'cpu' per core."""
    n_gpus = torch.cuda.device_count()
    if n_gpus > 0:
        return [str(i) for i in range(n_gpus)] * max(WORKERS_PER_GPU, 1)
    return ['cpu'] * (os.cpu_count() or 1)

WORKER_DEVICE = 'cpu'
_model_cache = {}

def _init_predict_worker(counter, lock, devices):
    """Runs once per worker process: claims the next device round-robin.

    A GPU worker is pinned to its GPU with CUDA_VISIBLE_DEVICES before CUDA initializes, and then
    always uses 'cuda:0'. Passing e.g. 'cuda:1' to ultralytics doesn't work: its select_device()
    rewrites CUDA_VISIBLE_DEVICES and returns 'cuda:0', so every worker would land on one GPU.
    """
    global WORKER_DEVICE
    with lock:
        idx = counter.value
        counter.value += 1
    dev = devices[idx % len(devices)]
    if dev == 'cpu':
        WORKER_DEVICE = 'cpu'
        print(f"[worker {os.getpid()}] assigned device cpu")
        return
    if torch.cuda.is_initialized():
        # CUDA was inherited from the parent, so the GPU set can no longer be changed.
        WORKER_DEVICE = f'cuda:{dev}'
        print(f"[worker {os.getpid()}] Warning: CUDA already initialized; cannot pin to GPU {dev}")
        return
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = dev
    torch.cuda.init()
    WORKER_DEVICE = 'cuda:0'
    print(f"[worker {os.getpid()}] assigned GPU {dev} ({torch.cuda.get_device_name(0)}, "
          f"GPU-{str(torch.cuda.get_device_properties(0).uuid)[:8]})")

def _get_cached_model(mdl_path):
    model = _model_cache.get(mdl_path)
    if model is None:
        model = YOLO(mdl_path)
        if WORKER_DEVICE != 'cpu':
            model.to(WORKER_DEVICE)
        _model_cache[mdl_path] = model
    return model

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
        model = _get_cached_model(mdl_path)
        for aug_type, aug_img in tta_augmentations_cv2(img_file):
            results = model.predict(aug_img, show=False, save=False, conf=0.001, iou=0.8, agnostic_nms=True, device=WORKER_DEVICE) # return a list of Results objects if batch_size > 1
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
            model = _get_cached_model(mdl_path)
            for aug_type, aug_img in tta_augmentations_cv2(img_file):
                results = model.predict(aug_img, show=False, save=False, conf=0.001, iou=0.8, agnostic_nms=True, device=WORKER_DEVICE) # return a list of Results objects if batch_size > 1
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
            model = _get_cached_model(mdl_path)
            results = model.predict(img_file, show=False, save=False, device=WORKER_DEVICE) # return a list of Results objects if batch_size > 1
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
            rst_file_name = os.path.join(rst_path, agency_name +'_res_' + img_name)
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
                rst_img = apply_transparent_mask_with_centered_label(rst_img, weather_h.mask, weather_h.color, "Weather-H", font_scale=0.5,
                                                                     transparency=0.0, border_thickness=WEATHER_BORDER_PX)
            else:
                rst_img = apply_transparent_mask(rst_img, weather_h.mask, weather_h.color,
                                                 transparency=0.0, border_thickness=WEATHER_BORDER_PX)
        if weather_m.cnt > 0:
            number_of_distress_types += 1
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, weather_m.mask, weather_m.color, "Weather-M", font_scale=0.5,
                                                                     transparency=0.0, border_thickness=WEATHER_BORDER_PX)
            else:
                rst_img = apply_transparent_mask(rst_img, weather_m.mask, weather_m.color,
                                                 transparency=0.0, border_thickness=WEATHER_BORDER_PX)
        if run_ravel_weather and weather_no.cnt > 0:
            if show_label_on_mask:
                rst_img = apply_transparent_mask_with_centered_label(rst_img, weather_no.mask, weather_no.color, "Weather-No", font_scale=0.5,
                                                                     transparency=0.0, border_thickness=WEATHER_BORDER_PX)
            else:
                rst_img = apply_transparent_mask(rst_img, weather_no.mask, weather_no.color,
                                                 transparency=0.0, border_thickness=WEATHER_BORDER_PX)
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

    # normalize the area to ft^2. The model is trained on 640x640 images. the input image size is input_img_size x input_img_size pixel^2. the unit is 1 ft/100 pixels.
    tile_area = (input_img_size / PX_PER_FT) ** 2 # area of the square tile in ft^2 (144 for 12 ft)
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
        if ((l_t_h.area + l_t_l.area + l_t_m.area) > (0.22*(tile_area-alligator_h.area-alligator_l.area-alligator_m.area-block_h.area-block_l.area-block_m.area-patch_h.area-patch_l.area-patch_m.area))):
            x = 0.78*((l_t_h.area + l_t_l.area + l_t_m.area) - 
                      (0.22*(tile_area-alligator_h.area-alligator_l.area-alligator_m.area-block_h.area-block_l.area-block_m.area-patch_h.area-patch_l.area-patch_m.area)))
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
        weather_l.area = max(tile_area - weather_no.area - patch_h.area - patch_l.area - patch_m.area - ravel_h.area - ravel_m.area - weather_h.area - weather_m.area,0)
        pothole.area = find_contour_area(pothole.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100)
        return(alligator_h, alligator_l, alligator_m, block_h, block_l, block_m, l_t_h, l_t_l, l_t_m, patch_h, patch_l, patch_m, ravel_h, ravel_m, weather_h, weather_m, weather_no, weather_l,pothole)
    elif run_ravel_weather:
        weather_no.area = find_contour_area(weather_no.mask)[0] / (640 *640) * (input_img_size*input_img_size) / (100*100)
        weather_l.area = max(tile_area - weather_no.area - patch_h.area - patch_l.area - patch_m.area - ravel_h.area - ravel_m.area - weather_h.area - weather_m.area,0)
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

from pathlib import Path
def make_unique_name(video_path: str, result_file: str) -> str:
    p = Path(video_path)
    parts = p.parts

    # Use the last folder name and the video filename
    if len(parts) >= 2:
        folder = parts[-2]
        video_name = parts[-1]
    else:
        # If there's no parent folder, just use the video filename
        folder = ''
        video_name = parts[-1]

    # Build: <folder>__<video>__<result>
    if agency_name != "":
        video_name = agency_name + '_' + video_name
    return f"{folder}__{video_name}__{result_file}" if folder else f"{video_name}__{result_file}"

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

def predict_one_image_task(img_name, img_dir, rst_dir, mdl_dirs, print_mask, create_label):
    new_img_dir = os.path.join(rst_dir, 'images')
    lbl_dir = os.path.join(rst_dir, 'labels')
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
    ft_px_ratio = 1/PX_PER_FT  # 100 pixels per foot; road width = input_img_size pixels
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
        video_path_name = video_path
        new_img_name = make_unique_name(video_path_name, img_name)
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
        if csv_length < csv_width:
            # If the road segment is shorter than the square tile, remove the blank area from Weather-L
            to_write += str(round(res[17].area - csv_width**2 + csv_length*csv_width,1)) + "," #Weather-L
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
    return to_write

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

    img_names = [
        n for n in sorted(os.listdir(img_dir), key=natural_key)
        if n.lower().endswith(('.jpg', '.png'))
    ]

    # Every image's prediction is independent, so run them across a pool with
    # one worker process per available GPU (or per CPU core if there's no
    # GPU), each pinned to its own device. Processes are required rather than
    # threads: predict_model reads a `global input_img_size` that must be set
    # immediately before each call, and separate threads sharing one
    # process's globals would race on it across images.
    devices = _get_worker_devices()
    device_counter = multiprocessing.Value('i', 0)
    device_lock = multiprocessing.Lock()

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=len(devices),
        initializer=_init_predict_worker,
        initargs=(device_counter, device_lock, devices),
    ) as executor:
        rows = executor.map(
            predict_one_image_task,
            img_names,
            [img_dir] * len(img_names),
            [rst_dir] * len(img_names),
            [mdl_dirs] * len(img_names),
            [print_mask] * len(img_names),
            [create_label] * len(img_names),
        )
        # executor.map yields results in input order (not completion order),
        # so CSV rows come out in the same order as a sequential run.
        with open(csv_file, "a") as cvs_file_1:
            for row in rows:
                cvs_file_1.write(row)
                cnt += 1

    print(f"Predicted distress for {cnt} images in the folder '{img_dir}'")
    print(f"Results saved in the folder '{rst_dir}' and the CSV file '{csv_path}'")

def predict_one_image(testimage_file, mdl_dirs):

    testimage=Image.open(testimage_file)
    img_width=640
    img_height=640
    testimage.resize((img_width, img_height))
    res = predict_model(mdl_dirs, testimage, '', '')
    print("alligator-H area, ", res[0].area)
    print("alligator-L area, ", res[1].area)
    print("alligator-M area, ", res[2].area)
    print("block_h area, ", res[3].area)
    print("block_l area, ", res[4].area)
    print("block_m area, ", res[5].area)
    print("l_t_h area, ", res[6].area)
    print("l_t_l area, ", res[7].area)
    print("l_t_m area, ", res[8].area)
    print("patch_h area, ", res[9].area)
    print("patch_l area, ", res[10].area)
    print("patch_m area, ", res[11].area)
    print("ravel_h area, ", res[12].area)
    print("ravel_m area, ", res[13].area)
    print("weather_h area, ", res[14].area)
    print("weather_m area, ", res[15].area)

    # Display the image and the segmentation results
    img = cv2.imread(testimage_file)
    cv2.imshow(str(testimage_file),img)
    # cv2.imshow("img", img)
    if res[0].area > 0:
        cv2.imshow("alligator-h", res[0].mask)
    if res[1].area > 0:
        cv2.imshow("alligator-l", res[1].mask)
    if res[2].area > 0:
        cv2.imshow("alligator-m", res[2].mask)  
    if res[3].area > 0:    
        cv2.imshow("block_h", res[3].mask)
    if res[4].area > 0:    
        cv2.imshow("block_l", res[4].mask)
    if res[5].area > 0:    
        cv2.imshow("block_m", res[5].mask)
    if res[6].area > 0:    
        cv2.imshow("l_t_h", res[6].mask)
    if res[7].area > 0:    
        cv2.imshow("l_t_l", res[7].mask)
    if res[8].area > 0:
        cv2.imshow("l_t_m", res[8].mask)
    if res[9].area > 0:
        cv2.imshow("patch_h", res[9].mask)
    if res[10].area >0:
        cv2.imshow("patch_l", res[10].mask)
    if res[11].area >0:
        cv2.imshow("patch_m", res[11].mask)
    if res[12].area >0:
        cv2.imshow("ravel_h", res[12].mask)
    if res[13].area >0:
        cv2.imshow("ravel_m", res[13].mask)
    if res[14].area >0:
        cv2.imshow("weather_h", res[14].mask)
    if res[15].area >0:    
        cv2.imshow("weather_m", res[15].mask)

    cv2.waitKey(0)

    cv2.destroyAllWindows()

# # # predict all images in the image folder # run the following code to predict distress for all images in the image folder
# # # Parameters: mdl_dir, img_dir, csv_path, print_mask
# mdl_dir='segment_runs/train3/weights/best.pt'
# img_dir='2024fall/cherrySt'
# csv_result_file='predict_DC1.csv'
# result_dir='2024fall/cherrySt/Results'
# print_mask=True
# create_label=True
predict_all_imgs(mdl_dirs, img_dir, result_dir, csv_result_file, print_mask, create_label)
cmd=f"cp data.yaml {result_dir}/data.yaml"
os.system(cmd)
# # # Predicting distress results for one image # uncomment the following section of code to run the example
# # # #Use relative file path for the image 
# mdl_dir='segment_runs/train3/weights/best.pt'
# testimage_file='civil586spring24/IvySt/trimmed_GX010170.MP4/processed_frames/td-frame_11.jpg'
# predict_one_image(testimage_file, mdl_dir)   # predict distress for one image

# import csv
# import json
# Input details
video_info = {
    "video_path": "example_video.MP4",
    "video_creation_time": "data time"
}
csv_file_path = os.path.join(result_dir,csv_result_file)  # Update with the path to your CSV file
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

# Simplify labels if required
if create_label:
    if simple_labels:
        # call the function in mask_clean_util.py
        simplify_labels(os.path.join(result_dir, 'labels'))
        
    label_clean_holes(["-i", os.path.join(result_dir, 'labels'), "--in-place"])    

if not save_intermediate_images:
    # Delete the intermediate images
    cmd = f"rm -f {output_folder}/frame*.jpg"
    os.system(cmd)
    cmd = f"rm -f {output_folder}/output_top_down_images/*.jpg"
    os.system(cmd)
    cmd = f"rm -f {output_folder}/output_cropped_td_images/*.jpg"
    os.system(cmd)
    print("Intermediate images have been deleted.")

end_running_time = datetime.datetime.now()
print(f"Total running time: {end_running_time - start_running_time}")