// SIFT-based frame stitching, ported from find_disparity, compute_adjacent_disparity,
// and stitch_frames in image_pro_sh_v3_para.py.
#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "thread_pool.h"

// Average vertical SIFT-match displacement between two top-down frames.
// Returns 0 if either image has fewer than 2 descriptors (logged, not thrown
// — matches the Python version's `logging.warning` + `return 0`).
int find_disparity(const cv::Mat& img1, const cv::Mat& img2, const std::string& filename1 = "",
                    const std::string& filename2 = "");

int compute_adjacent_disparity(const std::string& input_dir, int idx1, int idx2);

// Stitches td-frame_*.jpg images from input_dir into one tall combined
// image, and also writes 1200x1200 "st_td_frame_N.jpg" segments (with
// interpolated GPS EXIF, via exiftool) into output_dir.
//
// `gap`/`num_frames_for_stitch` correspond to the Python script's global
// GAP/NUM_FRAMES; `rounded_fps` and `coords` to rounded_fps/coords (the
// video's frame rate and exiftool-derived KML GPS track).
cv::Mat stitch_frames(const std::string& input_dir, const std::string& output_dir, int gap,
                      int num_frames_for_stitch, int rounded_fps,
                      const std::vector<std::vector<double>>& coords, ThreadPool& pool);
