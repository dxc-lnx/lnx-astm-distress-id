# Video splitting utility using OpenCV and FFmpeg
# Instructions:
# 1. Install OpenCV and FFmpeg.
# 2. Use the split_video function with one of the following modes:
#    - ("split", n): Split the video into n equal segments.
#    - ("timestamps", [(start, end), ...]): Split the video at the specified timestamps.
#    - ("segment", length): Split the video into segments of the specified length in seconds.
# 3. Make the "segment" as the default mode if no mode is specified.
#    if the length is not specified, the video will be split into 60-second segments.
# example usage:
# python split_video.py "input_video.mp4" # Split into 60-second segments
# python split_video.py "input_video.mp4" "segment" 30  # Split into 30-second segments
# python split_video.py "input_video.mp4" "split" 5  # Split into 5 equal parts
# python split_video.py "input_video.mp4" "timestamps" "0-10,20-35"  # Custom (start-end) ranges in seconds
# python split_video.py "video_folder"  # Split every video longer than 60s in the folder into <=60s segments,
#                                       # save them in the folder and move the original to video_folder/long_videos
# python split_video.py "video_folder" "segment" 30  # Same, with 30-second segments
import os
import re
import sys
import shutil
import math
import subprocess
import cv2

DEFAULT_MODE = "segment"
DEFAULT_SEGMENT_LENGTH = 60
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts", ".wmv"}
LONG_VIDEO_DIR = "long_videos"
SEGMENT_NAME_RE = re.compile(r"_\d+(\.\d+)?-\d+(\.\d+)?s$")  # e.g. "GX010131_0-60s"


def get_duration(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): raise IOError(f"Cannot open video {video_path}.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0: raise ValueError(f"Invalid FPS ({fps}) for {video_path}.")
    return math.ceil(total_frames / fps)  # Round up to the nearest second


def split_video(video_path, mode=(DEFAULT_MODE, DEFAULT_SEGMENT_LENGTH), output_dir=None):
    # output_dir=None: save to a new "<name>_<mode>" folder next to the video, named "<start>-<end>s"
    # otherwise: save to output_dir, named "<name>_<start>-<end>s"
    if not os.path.exists(video_path): raise FileNotFoundError(f"File {video_path} not found.")

    duration = get_duration(video_path)

    if mode[0] == "split":
        n = int(mode[1])
        segment_length = round(duration / n)
        timestamps = [(i * segment_length, min((i + 1) * segment_length, duration)) for i in range(n)]
        timestamps[-1] = (timestamps[-1][0], duration)  # Adjust last segment

    elif mode[0] == "timestamps":
        timestamps = mode[1]  # List of (start, end) tuples

    elif mode[0] == "segment":
        segment_length = int(mode[1])
        timestamps = [(i, min(i + segment_length, duration)) for i in range(0, duration, segment_length)]

    else:
        raise ValueError("Invalid mode. Use 'split', 'timestamps', or 'segment'.")

    base_name, ext = os.path.splitext(video_path)
    if output_dir is None:
        prefix = ""
        output_dir = f"{base_name}_{mode[0]}"
        if os.path.exists(output_dir):
            i = 1
            while os.path.exists(f"{output_dir}_{i}"):
                i += 1
            output_dir = f"{output_dir}_{i}"
    else:
        prefix = f"{os.path.basename(base_name)}_"

    output_paths = [os.path.join(output_dir, f"{prefix}{start}-{end}s{ext}") for start, end in timestamps]
    existing = [p for p in output_paths if os.path.exists(p)]
    if existing: raise FileExistsError(f"Output already exists: {', '.join(existing)}")

    os.makedirs(output_dir, exist_ok=True)

    for (start, end), output_path in zip(timestamps, output_paths):
        command = [
            "ffmpeg", "-i", video_path,
            "-ss", str(start), "-to", str(end),
            "-copy_unknown", "-map_metadata", "0",
            "-c", "copy", "-map", "0:u",
            output_path
        ]
        subprocess.run(command, check=True)
        print(f"Saved {output_path} from {start}s to {end}s")

    print("All segments saved successfully.")
    return timestamps


def split_folder(folder, segment_length=DEFAULT_SEGMENT_LENGTH):
    # Split every video in the folder (non-recursive) that is longer than segment_length,
    # save the segments in the same folder and move the original into folder/long_videos.
    # Files already named like segments ("<name>_<start>-<end>s") are skipped so re-runs are safe.
    videos = sorted(f for f in os.listdir(folder)
                    if os.path.splitext(f)[1].lower() in VIDEO_EXTS
                    and not SEGMENT_NAME_RE.search(os.path.splitext(f)[0]))
    long_dir = os.path.join(folder, LONG_VIDEO_DIR)
    if not videos:
        print(f"No videos found in {folder}.")
        return {}

    results, failed = {}, []
    for name in videos:
        video_path = os.path.join(folder, name)
        try:
            duration = get_duration(video_path)
            if duration <= segment_length:
                print(f"Skipped {video_path} ({duration}s <= {segment_length}s)")
                continue
            moved_path = os.path.join(long_dir, name)
            if os.path.exists(moved_path): raise FileExistsError(f"{moved_path} already exists.")
            results[video_path] = split_video(video_path, mode=("segment", segment_length), output_dir=folder)
            os.makedirs(long_dir, exist_ok=True)
            shutil.move(video_path, moved_path)
            print(f"Moved {video_path} -> {moved_path}")
        except (OSError, ValueError, subprocess.CalledProcessError) as e:
            print(f"Failed {video_path}: {e}")
            failed.append(video_path)

    print(f"Split {len(results)} of {len(videos)} videos; {len(failed)} failed.")
    return results


def parse_timestamps(arg):
    # "0-10,20-35" -> [(0, 10), (20, 35)]
    timestamps = []
    for item in arg.split(","):
        start, end = item.strip().split("-")
        timestamps.append((float(start) if "." in start else int(start),
                           float(end) if "." in end else int(end)))
    return timestamps


def main(argv):
    if len(argv) < 2:
        print("Usage: python split_video.py <video|folder> [segment|split|timestamps] [value]")
        sys.exit(1)

    video_path = argv[1]
    mode_name = argv[2] if len(argv) > 2 else DEFAULT_MODE

    if os.path.isdir(video_path):
        if mode_name != "segment": raise ValueError("Folder input only supports 'segment' mode.")
        split_folder(video_path, int(argv[3]) if len(argv) > 3 else DEFAULT_SEGMENT_LENGTH)
        return

    if mode_name == "segment":
        value = int(argv[3]) if len(argv) > 3 else DEFAULT_SEGMENT_LENGTH
    elif mode_name == "split":
        if len(argv) < 4: raise ValueError("'split' mode requires the number of segments.")
        value = int(argv[3])
    elif mode_name == "timestamps":
        if len(argv) < 4: raise ValueError("'timestamps' mode requires ranges, e.g. \"0-10,20-35\".")
        value = parse_timestamps(argv[3])
    else:
        raise ValueError("Invalid mode. Use 'split', 'timestamps', or 'segment'.")

    split_video(video_path, mode=(mode_name, value))


if __name__ == "__main__":
    main(sys.argv)
