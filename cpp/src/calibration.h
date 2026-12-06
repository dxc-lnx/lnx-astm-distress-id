// Parser for calibration_para.txt, e.g.:
//
//   Calibration Video: ... (ignored)
//   pts1: [(1653, 314), (2419, 308), (3777, 1238), (655, 1231)]
//   pts2: [(1526, -427), (2726, -427), (2726, 1973), (1526, 1973)]
//   roi_list: [5366, 100, 1200, 1973]
//   Calibration Video: ...   (further blocks, if present, are ignored)
//
// Matches the Python script's behavior of only ever reading the *first*
// calibration block (lines 1-3, 0-indexed after skipping the header line)
// via `eval()` on Python tuple/list literals.
#pragma once

#include <array>
#include <opencv2/core.hpp>
#include <string>

struct Calibration {
  std::array<cv::Point2f, 4> pts1;
  std::array<cv::Point2f, 4> pts2;
  // [x1, y1, width, height], with roi_list[0] already adjusted by
  // `-frame_width` as in the Python script (`roi_list[0]-frame_width`).
  std::array<int, 4> roi_list;
};

// Throws std::runtime_error on a malformed/missing file.
Calibration load_calibration(const std::string& file_path, int frame_width);
