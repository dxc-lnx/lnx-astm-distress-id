// Video-level info/extraction, ported from the top of image_pro_sh_v3_para.py:
// get_video_info, get_gps_coords, get_creation_date, extract_images_from_video.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "thread_pool.h"

struct VideoInfo {
  int num_frames = 0;
  double fps = 0.0;
  int frame_width = 0;
  int frame_height = 0;
};

VideoInfo get_video_info(const std::string& video_path);

// Each entry is a raw [lon, lat] pair (occasionally more components) parsed
// out of the exiftool-generated KML, matching the Python script's untyped
// coordinate lists. Written to `<video_path>.kml` as a side effect, same as
// the Python version.
std::vector<std::vector<double>> get_gps_coords(const std::string& video_path);

std::optional<std::string> get_creation_date(const std::string& video_path);

// Extracts frames into output_folder as frame_<i>.jpg, using `pool` for the
// (independent) JPEG-encode + disk-write step per decoded frame. Frame
// selection gap mirrors the Python logic: every 3rd frame at 120fps, every
// frame otherwise.
void extract_images_from_video(const std::string& video_path, const std::string& output_folder,
                                ThreadPool& pool);
