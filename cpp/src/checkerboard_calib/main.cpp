// Top-level orchestration, ported from calibrate_checkerboard.py's main()
// and __main__ block. The tkinter startup dialog (asking for the
// calibration/comparison video paths, project folder, board count, and road width) is
// ported as a GTK dialog (startup_dialog.h) -- shown only when --cal isn't
// given on the command line, so the CLI path (scripting/automation, and
// what this file's own headless testing used) still works without a
// display. Everything else stays a compile-time CONFIG default in
// config.h, same as editing the Python script's CONFIG block.
#include <getopt.h>
#include <cstdlib>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <utility>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "config.h"
#include "detect.h"
#include "geometry.h"
#include "gui.h"
#include "output.h"
#include "startup_dialog.h"

namespace fs = std::filesystem;

namespace {

const char* kUsage =
    "Usage: calibrate_checkerboard [--cal <video_path>] [--cmp <video_path>] "
    "[--project <folder>] [--boards <2|4>] [--road-width <px>]\n"
    "  --boards: number of checkerboards, 2 side by side or 4 as 2x2 (default 2)\n"
    "  --cal omitted -> opens a startup dialog for all 5 fields, like the "
    "Python script's tkinter prompt.";

[[noreturn]] void print_usage_and_exit(int code) {
  std::cout << kUsage << "\n";
  std::exit(code);
}

// "2" or "4" -> that count; anything else prints the usage and exits.
int parse_board_count(const std::string& text) {
  if (text == "2" || text == "4") return std::stoi(text);
  std::cerr << "number of boards must be 2 or 4, got: " << text << "\n" << kUsage << "\n";
  std::exit(2);
}

// Second element is whether --cal was actually given on the command line
// (vs. left at its config.h default) -- main() uses that to decide whether
// to show the startup dialog.
std::pair<Config, bool> parse_args(int argc, char** argv) {
  Config cfg;  // pre-filled with config.h's defaults, same role as the
               // Python tkinter dialog's pre-filled entry boxes.

  static struct option long_options[] = {
      {"cal", required_argument, nullptr, 'c'},
      {"cmp", required_argument, nullptr, 'm'},
      {"project", required_argument, nullptr, 'p'},
      {"boards", required_argument, nullptr, 'b'},
      {"road-width", required_argument, nullptr, 'w'},
      {"help", no_argument, nullptr, 'h'},
      {nullptr, 0, nullptr, 0},
  };

  bool cal_given = false;
  int opt;
  while ((opt = getopt_long(argc, argv, "hc:m:p:b:w:", long_options, nullptr)) != -1) {
    switch (opt) {
      case 'h':
        print_usage_and_exit(0);
      case 'c':
        cfg.cali_video_path = optarg;
        cal_given = true;
        break;
      case 'm':
        cfg.comparison_video_path = optarg;
        break;
      case 'p':
        cfg.project_folder = optarg;
        break;
      case 'b':
        cfg.num_boards = parse_board_count(optarg);
        break;
      case 'w':
        cfg.road_width_px = std::stod(optarg);
        break;
      default:
        std::cerr << kUsage << "\n";
        std::exit(2);
    }
  }
  return {cfg, cal_given};
}

// Prints each board's measured offset from board 0 and the edge-to-edge
// gaps to its right-hand and next-row neighbours in the board grid, next to
// the configured board_gap_ft / board_row_gap_ft.
void print_board_layout(const Config& cfg, cv::Size pattern, const std::vector<cv::Point2f>& offsets_px,
                        int width_axis) {
  int n = static_cast<int>(offsets_px.size());
  auto [rows, cols] = board_grid_shape(cfg, n);
  cv::Size2d paper = board_paper_size(cfg, pattern, width_axis);
  double ppf = cfg.pixels_per_foot;
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2) << std::showpos;
  for (int i = 0; i < n; ++i) {
    oss << "  board " << std::noshowpos << i + 1 << " (" << board_slot_label(cfg, i, n) << "): offset ("
        << std::showpos << offsets_px[i].x / ppf << ", " << offsets_px[i].y / ppf << ") ft\n";
  }
  oss << std::noshowpos;
  for (int i = 0; i < n; ++i) {
    int r = i / cols, c = i % cols;
    if (c + 1 < cols) {
      double gap = (offsets_px[i + 1].x - offsets_px[i].x - paper.width) / ppf;
      oss << "  measured gap, board " << i + 1 << "<->" << i + 2 << " (in row): " << gap
          << " ft (board_gap_ft is configured as " << cfg.board_gap_ft << " ft)\n";
    }
    if (r + 1 < rows) {
      int j = i + cols;
      double gap = (offsets_px[j].y - offsets_px[i].y - paper.height) / ppf;
      oss << "  measured gap, board " << i + 1 << "<->" << j + 1 << " (between rows): " << gap
          << " ft (board_row_gap_ft is configured as " << cfg.board_row_gap_ft << " ft)\n";
    }
  }
  std::cout << oss.str();
}

// De-duplicated pattern list: the primary checkerboard size, then any
// fallbacks not already equal to it or to an earlier fallback.
std::vector<cv::Size> pattern_list(const Config& cfg) {
  std::vector<cv::Size> patterns = {cfg.checkerboard_inner};
  for (const auto& p : cfg.checkerboard_fallbacks) {
    if (std::none_of(patterns.begin(), patterns.end(),
                      [&](const cv::Size& q) { return q == p; })) {
      patterns.push_back(p);
    }
  }
  return patterns;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef __linux__
  // Under WSLg, both DISPLAY and WAYLAND_DISPLAY are set; GTK3 then prefers
  // Wayland, and OpenCV's highgui windows silently never get mapped to the
  // screen under WSLg's Weston compositor (no error, cv::imshow "succeeds"
  // it just never becomes visible -- see third_party/README.md). Forcing
  // X11 fixes it; the `0` leaves an explicit GDK_BACKEND the user already
  // set alone.
  setenv("GDK_BACKEND", "x11", 0);
#endif
  auto [cfg, cal_given] = parse_args(argc, argv);

  if (!cal_given) {
    auto inputs = show_startup_dialog(cfg);
    if (!inputs) {
      std::cerr << "cancelled - no input submitted.\n";
      return 1;
    }
    if (inputs->cal.empty()) {
      std::cerr << "Calibration Video Path is required.\n";
      return 1;
    }
    cfg.cali_video_path = inputs->cal;
    cfg.comparison_video_path = inputs->cmp;
    cfg.project_folder = inputs->project;
    if (!inputs->boards.empty()) cfg.num_boards = parse_board_count(inputs->boards);
    if (!inputs->road_width.empty()) {
      cfg.road_width_px = std::stod(inputs->road_width);
    }
  }

  if (!fs::exists(cfg.cali_video_path)) {
    std::cerr << "video not found: " << cfg.cali_video_path << "\n";
    return 1;
  }

  std::vector<cv::Size> patterns = pattern_list(cfg);

  cv::VideoCapture cap(cfg.cali_video_path);
  if (!cap.isOpened()) {
    std::cerr << "could not open video: " << cfg.cali_video_path << "\n";
    return 1;
  }
  int n = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
  std::cout << "video: " << cfg.cali_video_path << "  (" << n << " frames, "
            << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH)) << "x"
            << static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT)) << ")"
            << "  looking for " << cfg.num_boards << " board(s)\n";

  cv::Mat frame;
  std::vector<BoardGrid> board_grids;
  cv::Size pattern = patterns[0];
  int idx = -1;

  if (cfg.frame_index) {
    idx = *cfg.frame_index;
    frame = read_frame(cap, idx, cfg.cali_video_path);
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    for (const auto& pat : patterns) {
      auto raw = find_boards_accurate(gray, pat, cfg.num_boards);
      if (!raw.empty()) {
        board_grids = detect_all_boards(raw, pat);
        pattern = pat;
        break;
      }
    }
    std::cout << "fixed frame " << idx << ": found " << board_grids.size() << "/" << cfg.num_boards
              << " board(s)";
    if (!board_grids.empty()) std::cout << " (" << pattern.width << "x" << pattern.height << ")";
    std::cout << "\n";
  } else {
    for (const auto& pat : patterns) {
      std::cout << "auto-scan with checkerboard " << pat.width << "x" << pat.height << " ...\n";
      auto hit = scan_video(cap, pat, cfg.scan_step, cfg.num_boards, cfg.scan_max_hits);
      if (hit) {
        idx = hit->idx;
        frame = hit->frame;
        cv::Mat gray;
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        auto raw = find_boards_accurate(gray, pat, cfg.num_boards);
        board_grids = detect_all_boards(raw, pat);
        pattern = pat;
        std::cout << "  best frame: " << idx << "  (" << board_grids.size() << "/" << cfg.num_boards
                  << " board(s))\n";
        if (!(pat == patterns[0])) {
          std::cout << "  NOTE: detected with " << pat.width << "x" << pat.height
                    << " - update checkerboard_inner to match.\n";
        }
        break;
      }
    }
  }

  if (frame.empty()) {
    idx = cfg.frame_index ? *cfg.frame_index : n / 2;
    frame = read_frame(cap, idx, cfg.cali_video_path);
  }

  if (static_cast<int>(board_grids.size()) < cfg.num_boards) {
    std::cout << "  only " << board_grids.size() << "/" << cfg.num_boards << " board(s) auto-detected.\n";
    if (!cfg.use_gui) {
      bool ok_manual = static_cast<int>(cfg.manual_corners.size()) == cfg.num_boards;
      if (!ok_manual) {
        std::cerr << "set manual_corners (config.h) to a list of num_boards entries (nullopt for boards "
                     "that did auto-detect, a 4-point array for the rest) or use use_gui=true.\n";
        return 1;
      }
    }
  }

  board_grids = order_boards_row_major(cfg, pattern, board_grids);
  std::vector<std::optional<BoardGrid>> board_img_grids(cfg.num_boards);

  int width_axis;
  if (!board_grids.empty()) {
    std::vector<std::array<cv::Point2f, 4>> outers;
    for (const auto& g : board_grids) outers.push_back(outer(g));
    warn_board_span(outers, frame.size());
    width_axis = detect_width_axis(board_grids[0]);
    board_img_grids = assign_grid_slots(cfg, pattern, board_grids, cfg.num_boards, width_axis);
    if (static_cast<int>(board_grids.size()) < cfg.num_boards) {
      std::cout << "  missing board slot(s):";
      for (int i = 0; i < cfg.num_boards; ++i) {
        if (!board_img_grids[i]) std::cout << " [" << board_slot_label(cfg, i, cfg.num_boards) << "]";
      }
      std::cout << "\n";
    }
  } else {
    width_axis = 1;
    std::cout << "  [warn] no board detected at all; can't tell which way boards are spread, assuming "
                 "board_gap_ft runs along the board's short (col) axis. Check the top-down preview.\n";
  }

  std::vector<cv::Point2f> offsets_px;
  if (static_cast<int>(board_grids.size()) == cfg.num_boards && cfg.num_boards > 1) {
    offsets_px = estimate_board_offsets(cfg, pattern, board_grids, width_axis);
    print_board_layout(cfg, pattern, offsets_px, width_axis);
  } else {
    offsets_px = default_board_offsets(cfg, pattern, cfg.num_boards, width_axis);
  }

  std::optional<cv::Point2f> roi_click_pt;
  cv::Mat H;
  double err = 0.0;
  int rotation;
  std::vector<std::array<cv::Point2f, 4>> handles_list;
  bool manual;

  if (cfg.use_gui) {
    auto res = run_gui(cfg, frame, board_img_grids, pattern, cfg.num_boards, width_axis, offsets_px);
    if (!res) {
      std::cout << "aborted - nothing saved.\n";
      return 0;
    }
    H = res->H;
    err = res->err;
    rotation = res->rotation;
    handles_list = res->handles_list;
    manual = res->manual;
    roi_click_pt = res->roi_click_pt;
  } else {
    rotation = cfg.board_rotation;
    handles_list.resize(cfg.num_boards);
    bool any_manual = false;
    for (int i = 0; i < cfg.num_boards; ++i) {
      std::optional<std::array<cv::Point2f, 4>> mc =
          i < static_cast<int>(cfg.manual_corners.size()) ? cfg.manual_corners[i] : std::nullopt;
      if (mc) {
        handles_list[i] = *mc;
        any_manual = true;
      } else if (board_img_grids[i]) {
        handles_list[i] = outer(*board_img_grids[i]);
      } else {
        std::cerr << "board " << i + 1 << " has no detection and no manual_corners entry.\n";
        return 1;
      }
    }
    manual = any_manual;
    auto obj_grids = object_grids(cfg, pattern, cfg.num_boards, rotation, width_axis, offsets_px);
    auto fit = compute_homography_multi(board_img_grids, obj_grids, handles_list, manual);
    H = fit.H;
    err = fit.err;
    std::cout << "headless fit: reproj err " << err << " px (" << (err / cfg.pixels_per_foot * 12.0)
              << " in)\n";
  }

  save_all(cfg, frame, cap, pattern, idx, H, err, rotation, handles_list, manual, board_img_grids,
           width_axis, offsets_px, roi_click_pt);
  cap.release();
  return 0;
}
