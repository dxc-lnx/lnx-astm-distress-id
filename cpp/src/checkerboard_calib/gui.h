// Interactive OpenCV GUI, ported from calibrate_checkerboard.py's
// make_resizable_window/run_gui: mouse-driven corner selection/move, the
// 4-point manual-click fallback, r/t/g/s/q keys, the live top-down
// preview, and the optional comparison-video window.
#pragma once

#include <array>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "config.h"
#include "detect.h"

struct GuiResult {
  cv::Mat H;
  double err = 0.0;
  int rotation = 0;
  std::vector<std::array<cv::Point2f, 4>> handles_list;
  bool manual = false;
  std::optional<cv::Point2f> roi_click_pt;
};

// Returns std::nullopt if the user quit without saving ('q'/ESC).
std::optional<GuiResult> run_gui(const Config& cfg, const cv::Mat& frame,
                                  const std::vector<std::optional<BoardGrid>>& board_img_grids,
                                  cv::Size pattern, int num_boards, int width_axis,
                                  const std::vector<cv::Point2f>& offsets_px);
