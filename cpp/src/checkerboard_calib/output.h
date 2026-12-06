// Output stage, ported from calibrate_checkerboard.py's "output" section:
// draw_overlay, _finish_para/build_para/roi_click_quad/build_para_from_roi,
// prepend_calibration_entry, save_all.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "config.h"
#include "detect.h"

cv::Mat draw_overlay(const cv::Mat& frame, const std::vector<std::optional<BoardGrid>>& board_img_grids,
                      const std::vector<std::array<cv::Point2f, 4>>& handles_list);

// The 4 canvas-px corners (TL, TR, BR, BL) of the comparison-window ROI
// rectangle for a given bottom-right click point (canvas px). Returns
// (quad, width_ft, height_ft). See the Python docstring for the
// width/height rules.
std::pair<std::array<cv::Point2f, 4>, std::pair<double, double>> roi_click_quad(const Config& cfg,
                                                                                 cv::Point2f cmp_roi_pt);

struct ParaResult {
  std::array<cv::Point2i, 4> pts1;
  std::array<cv::Point2i, 4> pts2;
  std::array<int, 4> roi_list;
  cv::Mat preview;
};

// Derives a calibrate3.py-style (pts1, pts2, roi_list) from the metric
// homography H by placing a virtual ground square under the board
// assembly's centre and projecting it back into the oblique frame, shrunk
// to the largest size that stays in the frame. `side_ft` receives the
// square's actual side length.
ParaResult build_para(const Config& cfg, const cv::Mat& frame, const cv::Mat& H,
                       const std::vector<BoardGrid>& obj_grids, int frame_w, double& side_ft);

// Like build_para(), but pts1 comes from the comparison window's clicked
// ROI rectangle (projected back into the calibration frame via H) instead
// of a virtual square centred on the board assembly. Returns std::nullopt
// if the projected rectangle falls too far outside the calibration frame
// (the caller should fall back to build_para() and warn).
std::optional<ParaResult> build_para_from_roi(const Config& cfg, const cv::Mat& frame, const cv::Mat& H,
                                               cv::Point2f cmp_roi_pt, int frame_w, double& width_ft,
                                               double& height_ft);

// Prepends new_lines to the calibration_para.txt at `path`, creating its
// directory and the file itself if needed -- matches calibrate3.py's
// convention of keeping the newest calibration entry first.
void prepend_calibration_entry(const std::string& path, const std::vector<std::string>& new_lines);

// Writes <stem>_checkerboard_H.{npy,json}, the topdown/overlay/para preview
// jpgs, and prepends the calibration_para.txt entry both next to the video
// and into outputimages/<project_folder>/.
void save_all(const Config& cfg, const cv::Mat& frame, cv::VideoCapture& cap, cv::Size pattern, int idx,
              const cv::Mat& H, double err, int rotation,
              const std::vector<std::array<cv::Point2f, 4>>& handles_list, bool manual,
              const std::vector<std::optional<BoardGrid>>& board_img_grids, int width_axis,
              const std::vector<cv::Point2f>& offsets_px, std::optional<cv::Point2f> roi_click_pt);
