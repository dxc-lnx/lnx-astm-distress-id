// Perspective warp + crop stage, ported from the middle section of
// image_pro_sh_v3_para.py: perspective_to_topdown, process_image_file /
// process_all_image_files, detect_non_blank_line_and_column,
// crop_single_image / crop_all_images_2.
//
// Not ported: remove_zero_region() and crop_image() are defined in the
// Python file but never called from the executed pipeline (dead code).
#pragma once

#include <array>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <utility>

#include "thread_pool.h"

cv::Mat perspective_to_topdown(const cv::Mat& image, const std::array<cv::Point2f, 4>& pts1,
                                const std::array<cv::Point2f, 4>& pts2);

bool is_image_file(const std::string& filename);

// Warps every image file in folder_path via perspective_to_topdown, trims
// the zero-padding border, and writes "td-<filename>" into output_folder.
// Runs across `pool` (order doesn't matter: each file is written
// independently, matching the Python version's as_completed() loop).
void process_all_image_files(const std::string& folder_path, const std::string& output_folder,
                              const std::array<cv::Point2f, 4>& pts1,
                              const std::array<cv::Point2f, 4>& pts2, ThreadPool& pool);

// Returns (y, x): the first row from the bottom with >= min_width non-black
// pixels, and the column of the first non-black pixel in that row.
// Returns std::nullopt for both if no such row exists.
std::pair<std::optional<int>, std::optional<int>> detect_non_blank_line_and_column(
    const std::string& image_path, int min_width = 1200);

// Crops a single image to [x1:x2] horizontally and a height-derived vertical
// window (see stitch geometry notes in the .cpp), writing to output_folder.
void crop_single_image(const std::string& filename, const std::string& input_folder,
                        const std::string& output_folder, int height, int x1, int x2);

void crop_all_images_2(const std::string& input_folder, const std::string& output_folder,
                        int height, int x1, int x2, ThreadPool& pool);
