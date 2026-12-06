// Checkerboard detection, ported from calibrate_checkerboard.py's
// "detection" section: image_grid/outer/screen_labels/canonicalize_grid,
// quad_area, find_boards_quick/accurate, detect_all_boards, scan_video,
// warn_board_span.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

// A (rows, cols) grid of inner-corner points, row-major -- the C++
// equivalent of the Python (rows, cols, 2) numpy array. `rows`/`cols` here
// are the checkerboard *pattern's* rows/cols, i.e. cv::Size(cols, rows).
struct BoardGrid {
  int rows = 0;
  int cols = 0;
  std::vector<cv::Point2f> pts;  // size rows*cols, row-major

  const cv::Point2f& at(int r, int c) const { return pts[static_cast<size_t>(r) * cols + c]; }
  cv::Point2f& at(int r, int c) { return pts[static_cast<size_t>(r) * cols + c]; }
};

// Wraps a flat (pattern.width*pattern.height) corner vector as a
// (rows=pattern.height, cols=pattern.width) grid (no data movement, mirrors
// numpy's reshape).
BoardGrid image_grid(std::vector<cv::Point2f> corners, cv::Size pattern);

// 4 outer corners of a grid: TL, TR, BR, BL (by fixed array order, not
// on-screen position -- see screen_labels()).
std::array<cv::Point2f, 4> outer(const BoardGrid& grid);

// TL/TR/BR/BL by actual on-screen position, for display only (see the
// Python docstring: cv2's checkerboard corner order does not reliably start
// at a human "top-left" corner).
std::array<std::string, 4> screen_labels(const std::array<cv::Point2f, 4>& handles);

// Flip a grid to a canonical direction per axis (independent of cv2's
// arbitrary starting corner), so multiple boards' local axes agree with
// each other for pooled multi-board fits. See the Python docstring for why
// this can't assume "row" is the vertical axis.
BoardGrid canonicalize_grid(BoardGrid grid);

double quad_area(const std::array<cv::Point2f, 4>& pts);

// The physical board outline around an inner-corner grid: each outer inner
// corner pushed ~k squares outward along both grid axes (the printed board
// extends one square past its outermost inner corners). Same array order
// as outer().
std::array<cv::Point2f, 4> paper_quad(const BoardGrid& grid, float k = 1.1f);

// Paints thin white lines along every grid's 4 paper edges, extended
// across the whole image. Boards laid touching each other merge into one
// continuous checker pattern findChessboardCorners rejects; in a grid
// layout their seams line up with already-found boards' edges, so these
// strips cut the merged pattern back into separate boards.
void paint_seam_strips(cv::Mat& work, const std::vector<BoardGrid>& grids);

// No sub-pixel refinement -- used while scanning many frames.
std::vector<std::vector<cv::Point2f>> find_boards_quick(const cv::Mat& gray, cv::Size pattern,
                                                          int max_boards);

// Sub-pixel refined -- used once, on the chosen frame.
std::vector<std::vector<cv::Point2f>> find_boards_accurate(const cv::Mat& gray, cv::Size pattern,
                                                             int max_boards);

// Turns raw per-board corner arrays into canonicalized grids, ordered left
// to right by mean image x. main() then puts them in row-major BOARD_GRID
// order with order_boards_row_major() (geometry.h), which needs the Config.
std::vector<BoardGrid> detect_all_boards(const std::vector<std::vector<cv::Point2f>>& raw_corner_list,
                                          cv::Size pattern);

struct ScanResult {
  int idx = 0;
  cv::Mat frame;
  std::vector<std::vector<cv::Point2f>> raw_corners;
};

// Returns the best frame (see the Python docstring: prefers all boards
// found, falls back to the most boards found), or std::nullopt if no board
// was found in any scanned frame.
std::optional<ScanResult> scan_video(cv::VideoCapture& cap, cv::Size pattern, int step,
                                      int num_boards, int scan_max_hits);

// Prints how much of the frame the board(s) cover and warns if small.
void warn_board_span(const std::vector<std::array<cv::Point2f, 4>>& handles_list, cv::Size frame_size);

// Seeks to and reads frame `idx`. Throws std::runtime_error (naming
// `video_path_for_error`) if the read fails.
cv::Mat read_frame(cv::VideoCapture& cap, int idx, const std::string& video_path_for_error = "");
