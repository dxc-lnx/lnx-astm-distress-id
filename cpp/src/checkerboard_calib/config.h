// CONFIG block, ported from calibrate_checkerboard.py's module-level
// CONFIG section. Edit these defaults directly (same convention as the
// Python file) to change what a run does when the corresponding CLI flag
// isn't passed; see main.cpp for the 5 fields that *are* CLI-overridable
// (calibration/comparison video path, project folder, num_boards, road width) -- the
// C++ CLI-flag replacement for the Python script's tkinter startup dialog.
#pragma once

#include <array>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

// interior corners of ONE checkerboard = (squares_across - 1, squares_down - 1),
// as cv::Size(cols, rows) -- same argument order cv2.findChessboardCorners
// takes and the same order the Python CONFIG tuple used.
inline const cv::Size kCheckerboardInner{8, 11};
// extra grid sizes tried only if kCheckerboardInner does not detect at all
inline const std::vector<cv::Size> kCheckerboardFallbacks = {
    {11, 8}, {7, 7}, {8, 8}, {9, 9}, {6, 6}, {7, 6}, {6, 7}};

struct Config {
  // ---- defaults for the CLI-overridable fields (num_boards is below) ----
  std::string cali_video_path = "data/2026-9-18Chico/GX010381.MP4";  // 2 big boards
  // (4 big boards, 2x2: "data/2026-9-27Chico/GX010302.MP4" with --boards 4)
  std::string comparison_video_path = "data/2026-9-18Chico/GX010383.MP4";  // "" disables it
  std::string project_folder;  // "" -> basename of cali_video_path's folder
  double road_width_px = 1200.0;

  // ---- everything else: edit here, same as editing the Python CONFIG block ----
  std::string output_dir;  // "" -> same folder as cali_video_path
  std::optional<int> frame_index;  // unset -> auto-scan the clip
  int scan_step = 2;
  int scan_max_hits = 12;

  cv::Size checkerboard_inner = kCheckerboardInner;
  std::vector<cv::Size> checkerboard_fallbacks = kCheckerboardFallbacks;

  double square_edge = 4.0;
  std::string square_edge_unit = "in";  // "in" | "mm" | "cm" | "ft" | "m"

  // how many identical boards are laid out -- chosen per run with --boards
  // or the startup dialog (2 or 4); this is only the default.
  int num_boards = 2;
  // (rows, cols) layout, as seen from the camera, for each board count:
  // 2 = side by side, 4 = two rows of two. Any other count -> one row.
  std::map<int, std::pair<int, int>> board_layouts = {{2, {1, 2}}, {4, {2, 2}}};
  double board_gap_ft = 0.0;      // edge-to-edge gap within a row (0 = touching)
  double board_row_gap_ft = 0.4;  // edge-to-edge gap between rows
  // Both gaps are only a fallback: when every board auto-detects, the
  // actual offsets are measured from the detections instead.

  double pixels_per_foot = 100.0;
  double canvas_width_ft = 24.0;
  double canvas_length_ft = 40.0;
  double board_bottom_offset_ft = 8.0;

  int board_rotation = 0;  // 0 / 90 / 180 / 270
  int roi_top = 100;

  double para_square_ft_max = 12.0;
  double para_square_ft_min = 2.0;

  bool use_gui = true;
  // One entry per board (row-major over the board layout), matching MANUAL_CORNERS: empty ->
  // all None (auto-detect every board). A present-but-empty-array<4> entry
  // at index i is not representable here; instead use std::nullopt for "use
  // auto-detection for that board" and a filled array for an override, same
  // semantics as the Python list of [None | 4-point list].
  std::vector<std::optional<std::array<cv::Point2f, 4>>> manual_corners;

  int gui_main_w = 960;
  int gui_main_h = 540;
  int gui_preview_h = 900;

  double roi_click_height_min_ft = 12.0;
  double roi_click_height_max_ft = 24.0;
};

inline const std::unordered_map<std::string, double> kUnitToFeet = {
    {"in", 1.0 / 12.0}, {"mm", 1.0 / 304.8}, {"cm", 1.0 / 30.48}, {"ft", 1.0}, {"m", 3.2808398950131235}};

inline double to_feet(double value, const std::string& unit) {
  auto it = kUnitToFeet.find(unit);
  if (it == kUnitToFeet.end()) {
    throw std::runtime_error("square_edge_unit must be one of in|mm|cm|ft|m, got: " + unit);
  }
  return value * it->second;
}

inline const std::array<std::string, 4> kCornerLabels = {"TL", "TR", "BR", "BL"};
