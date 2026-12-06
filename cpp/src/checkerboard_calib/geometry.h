// Geometry / homography fitting, ported from calibrate_checkerboard.py's
// "geometry" section: canvas_size, rotate_points, detect_width_axis,
// local_board_grid, default_board_offsets, estimate_board_offsets,
// object_grids, assembly_extremal_corners, compute_homography_multi,
// compute_homography_assembly.
#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "config.h"
#include "detect.h"

cv::Size canvas_size(const Config& cfg);

// Rotates an array of points by `degrees` about their own centroid.
std::vector<cv::Point2f> rotate_points(const std::vector<cv::Point2f>& pts, double degrees);

// Returns 0 if a canonicalized grid's array axis 0 (its "row" count) is the
// one running more horizontally on screen, else 1. See the Python
// docstring: which physical board dimension ends up horizontal depends on
// how the board was actually laid down, not on CHECKERBOARD_INNER's order.
int detect_width_axis(const BoardGrid& grid);

// One board's ideal inner-corner grid in local pitch-spaced px units,
// origin at its own corner index (0, 0). `width_axis` (0 or 1, from
// detect_width_axis) says which array axis is local +x (the direction
// multiple boards are spread along) vs +y.
BoardGrid local_board_grid(const Config& cfg, cv::Size pattern, int width_axis);

// (rows, cols) of the board layout for num_boards (cfg.board_layouts), else
// a single side-by-side row.
std::pair<int, int> board_grid_shape(const Config& cfg, int num_boards);

// Where board i sits in the grid, for prompts: "row r/R, col c/C" (row 1 =
// farthest from the camera, col 1 = leftmost).
std::string board_slot_label(const Config& cfg, int i, int num_boards);

// (width, height) of one physical board in local px units: its
// inner-corner span plus one square on each side.
cv::Size2d board_paper_size(const Config& cfg, cv::Size pattern, int width_axis);

// Board-to-board offsets (px, board 0 at the origin), row-major over the
// board grid, from board_gap_ft (within a row) and board_row_gap_ft
// (between rows) -- the fallback when they can't be measured from the data.
std::vector<cv::Point2f> default_board_offsets(const Config& cfg, cv::Size pattern, int num_boards,
                                                int width_axis);

// Each board's (dx, dy) offset from board 0, in local px units, read
// straight off board 0's own homography -- for any layout, with no
// assumption about where the boards were placed.
std::vector<cv::Point2d> reference_offsets(const Config& cfg, cv::Size pattern,
                                            const std::vector<BoardGrid>& board_img_grids, int width_axis);

// Reorders detections row-major as laid out on the ground: farthest row
// first, each row left to right -- the order default_board_offsets() uses.
// Rows come from reference_offsets(), so perspective doesn't scramble them.
std::vector<BoardGrid> order_boards_row_major(const Config& cfg, cv::Size pattern,
                                               const std::vector<BoardGrid>& grids);

// Places a partial set of (row-major ordered) detections into their grid
// slots, so the boards left for clicking are the ones actually missing.
// Slots are each board's reference offset rounded to the fallback pitch,
// shifted so the smallest row/col is 0 (a guess when a whole row/column is
// missing). Falls back to detections-first-then-nullopt if they don't fit.
std::vector<std::optional<BoardGrid>> assign_grid_slots(const Config& cfg, cv::Size pattern,
                                                         const std::vector<BoardGrid>& grids, int num_boards,
                                                         int width_axis);

// Refines each board's offset from board 0 directly from the detections
// (starting from reference_offsets(), then alternating homography fit /
// per-board translation re-estimate) instead
// of trusting board_gap_ft exactly. Only meaningful when every board was
// auto-detected -- callers should use default_board_offsets() otherwise.
std::vector<cv::Point2f> estimate_board_offsets(const Config& cfg, cv::Size pattern,
                                                 const std::vector<BoardGrid>& board_img_grids,
                                                 int width_axis, int iterations = 50);

// Ideal inner-corner positions for `num_boards` identical boards placed at
// `offsets_px` on the top-down canvas, as one rigid assembly rotated by
// `rotation` degrees and centred on the canvas. Each returned grid has the
// same (rows, cols) layout as the corresponding canonicalize_grid()'d
// detection, so the two pair element-wise.
std::vector<BoardGrid> object_grids(const Config& cfg, cv::Size pattern, int num_boards, int rotation,
                                     int width_axis, const std::vector<cv::Point2f>& offsets_px);

// The whole multi-board assembly's own 4 outer corners, keyed "TL" ->
// (board_idx, corner_idx), for any grid layout: picked in object (top-down)
// space, where the assembly is a clean rectangle (min/max of x+y and x-y
// over every board's outer() points), then labelled by on-screen position.
// Boards still unset (std::nullopt, not yet detected/clicked) are skipped.
// Reduces to the single board's own 4 corners when there is only one.
std::map<std::string, std::pair<int, int>> assembly_extremal_corners(
    const std::vector<std::optional<std::array<cv::Point2f, 4>>>& handles_list,
    const std::vector<BoardGrid>& obj_grids);

struct HomographyFit {
  cv::Mat H;  // empty if the fit failed
  double err = 0.0;
};

// Fits one homography from N boards. Pools all boards' inner-corner grids
// via RANSAC when none were touched and every board was auto-detected;
// otherwise pools all boards' 4 outer corners (their current handle
// positions, auto or adjusted).
HomographyFit compute_homography_multi(const std::vector<std::optional<BoardGrid>>& board_img_grids,
                                        const std::vector<BoardGrid>& board_obj_grids,
                                        const std::vector<std::array<cv::Point2f, 4>>& handles_list,
                                        bool manual);

// Fits the homography from just the multi-board assembly's own 4 outer
// corners (ext, from assembly_extremal_corners()) instead of pooling every
// board's own 4 corners -- an exact 4-point solve, so a hand-nudge to one
// of these corners directly moves the fit.
HomographyFit compute_homography_assembly(const std::vector<std::array<cv::Point2f, 4>>& handles_list,
                                           const std::vector<BoardGrid>& board_obj_grids,
                                           const std::map<std::string, std::pair<int, int>>& ext);
