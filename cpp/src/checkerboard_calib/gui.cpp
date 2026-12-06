#include "gui.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "geometry.h"
#include "output.h"

namespace {

// Creates a window the user can freely drag-resize, with the image
// stretched to fill it (WINDOW_NORMAL alone still keeps the aspect ratio
// locked under the Qt backend). Silently no-ops on backends without
// WND_PROP_ASPECT_RATIO (e.g. GTK) -- the window is still resizable there.
void make_resizable_window(const std::string& name, int w, int h) {
  cv::namedWindow(name, cv::WINDOW_NORMAL);
  try {
    cv::setWindowProperty(name, cv::WND_PROP_ASPECT_RATIO, cv::WINDOW_FREERATIO);
  } catch (const cv::Exception&) {
  }
  cv::resizeWindow(name, w, h);
}

std::string fmt2(double v) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2) << v;
  return oss.str();
}

int next_missing_board(const std::vector<std::optional<std::array<cv::Point2f, 4>>>& handles) {
  for (size_t i = 0; i < handles.size(); ++i) {
    if (!handles[i]) return static_cast<int>(i);
  }
  return -1;
}

std::vector<std::array<cv::Point2f, 4>> flatten_handles(
    const std::vector<std::optional<std::array<cv::Point2f, 4>>>& handles) {
  std::vector<std::array<cv::Point2f, 4>> out;
  out.reserve(handles.size());
  for (const auto& h : handles) out.push_back(*h);
  return out;
}

bool any_board_missing(const std::vector<std::optional<BoardGrid>>& board_img_grids) {
  return std::any_of(board_img_grids.begin(), board_img_grids.end(),
                      [](const std::optional<BoardGrid>& g) { return !g.has_value(); });
}

// All mutable state the main window's mouse callback needs -- explicit
// state instead of Python closures, since a C++ mouse callback is a plain
// function taking a void* userdata.
struct GuiState {
  std::vector<std::optional<std::array<cv::Point2f, 4>>> handles_list;
  std::optional<std::pair<int, int>> active;
  int click_board = -1;
  std::vector<cv::Point2f> click_pts;
  bool manual = false;
  int num_boards = 0;
  const Config* cfg = nullptr;
  // latest assembly_extremal_corners(), refreshed each render loop -- the
  // mouse callback hit-tests against it (it needs obj_grids to compute)
  std::map<std::string, std::pair<int, int>> ext;

  // Scroll-wheel zoom (not in the Python original): `zoom` >= 1.0, 1.0 =
  // the whole frame; `pan_center` is the full-frame point centred in the
  // view. `crop_rect` is last render loop iteration's visible region in
  // full-frame px -- the callback uses it to translate the window's
  // reported coordinates (which OpenCV already remaps to the *displayed*
  // Mat's own pixel space, i.e. the crop's space) back to full-frame
  // coordinates, so every other click/drag code path below can keep
  // working in full-frame coordinates unchanged.
  double zoom = 1.0;
  cv::Point2d pan_center{0.0, 0.0};
  cv::Rect crop_rect;
};

constexpr double kMinZoom = 1.0;
constexpr double kMaxZoom = 12.0;

cv::Rect compute_crop_rect(cv::Size frame_size, double zoom, cv::Point2d center) {
  double w = frame_size.width / zoom;
  double h = frame_size.height / zoom;
  double x = std::clamp(center.x - w / 2.0, 0.0, frame_size.width - w);
  double y = std::clamp(center.y - h / 2.0, 0.0, frame_size.height - h);
  return cv::Rect(static_cast<int>(std::round(x)), static_cast<int>(std::round(y)),
                   std::max(1, static_cast<int>(std::round(w))), std::max(1, static_cast<int>(std::round(h))));
}

cv::Point2f crop_to_full(const cv::Rect& crop_rect, int x, int y) {
  return cv::Point2f(static_cast<float>(x + crop_rect.x), static_cast<float>(y + crop_rect.y));
}

void on_main_mouse(int event, int x, int y, int flags, void* userdata) {
  auto* gs = static_cast<GuiState*>(userdata);

  if (event == cv::EVENT_MOUSEWHEEL) {
    cv::Point2f full = crop_to_full(gs->crop_rect, x, y);
    double old_zoom = gs->zoom;
    double factor = cv::getMouseWheelDelta(flags) > 0 ? 1.2 : (1.0 / 1.2);
    double new_zoom = std::clamp(old_zoom * factor, kMinZoom, kMaxZoom);
    if (new_zoom != old_zoom) {
      // Keeps the image point under the cursor fixed on screen, standard
      // "zoom toward cursor" behavior.
      gs->pan_center.x = full.x + (gs->pan_center.x - full.x) * (old_zoom / new_zoom);
      gs->pan_center.y = full.y + (gs->pan_center.y - full.y) * (old_zoom / new_zoom);
      gs->zoom = new_zoom;
    }
    return;
  }

  cv::Point2f full = crop_to_full(gs->crop_rect, x, y);
  if (gs->click_board >= 0) {
    if (event == cv::EVENT_LBUTTONDOWN) {
      gs->click_pts.push_back(full);
      std::cout << "    board " << gs->click_board + 1 << "/" << gs->num_boards << " ("
                << board_slot_label(*gs->cfg, gs->click_board, gs->num_boards) << "): "
                << kCornerLabels[gs->click_pts.size() - 1] << " = (" << full.x << ", " << full.y << ")\n";
      if (gs->click_pts.size() == 4) {
        std::array<cv::Point2f, 4> arr;
        std::copy(gs->click_pts.begin(), gs->click_pts.end(), arr.begin());
        gs->handles_list[gs->click_board] = arr;
        gs->manual = true;
        gs->click_pts.clear();
        gs->click_board = next_missing_board(gs->handles_list);
      }
    }
    return;
  }
  if (event == cv::EVENT_LBUTTONDOWN) {
    if (gs->active) {
      auto [bi, ci] = *gs->active;
      (*gs->handles_list[bi])[ci] = full;
      gs->manual = true;
      return;
    }
    double best_d = 1e9;
    std::optional<std::pair<int, int>> best_i;
    for (const auto& [label, idx] : gs->ext) {
      (void)label;
      auto [bi, ci] = idx;
      double d = cv::norm((*gs->handles_list[bi])[ci] - full);
      if (d < best_d) {
        best_d = d;
        best_i = idx;
      }
    }
    // Hit-test radius is in on-screen px, same "feel" at any zoom level
    // (a tighter radius in full-frame px once zoomed in, for precision).
    if (best_d < 60.0 / gs->zoom) gs->active = best_i;
  } else if (event == cv::EVENT_RBUTTONDOWN) {
    gs->active.reset();
  }
}

struct CmpMouseState {
  std::optional<cv::Point2f> pt;
};

void on_cmp_mouse(int event, int x, int y, int /*flags*/, void* userdata) {
  auto* cm = static_cast<CmpMouseState*>(userdata);
  if (event == cv::EVENT_LBUTTONDOWN) {
    cm->pt = cv::Point2f(static_cast<float>(x), static_cast<float>(y));
  } else if (event == cv::EVENT_RBUTTONDOWN) {
    cm->pt.reset();
  }
}

}  // namespace

std::optional<GuiResult> run_gui(const Config& cfg, const cv::Mat& frame,
                                  const std::vector<std::optional<BoardGrid>>& board_img_grids,
                                  cv::Size pattern, int num_boards, int width_axis,
                                  const std::vector<cv::Point2f>& offsets_px) {
  int rotation = cfg.board_rotation;
  bool show_grid = true;

  GuiState gs;
  gs.num_boards = num_boards;
  gs.cfg = &cfg;
  gs.handles_list.resize(num_boards);
  for (int i = 0; i < num_boards; ++i) {
    if (board_img_grids[i]) gs.handles_list[i] = outer(*board_img_grids[i]);
  }
  for (int i = 0; i < num_boards && i < static_cast<int>(cfg.manual_corners.size()); ++i) {
    if (cfg.manual_corners[i]) {
      gs.handles_list[i] = *cfg.manual_corners[i];
      gs.manual = true;
    }
  }
  gs.click_board = next_missing_board(gs.handles_list);
  gs.pan_center = cv::Point2d(frame.cols / 2.0, frame.rows / 2.0);
  gs.crop_rect = cv::Rect(0, 0, frame.cols, frame.rows);

  const std::string win =
      "checkerboard calib   click a rectangle corner to select, click="
      "move (stays active)  right-click=release  scroll=zoom  r=redetect  "
      "t=rotate  g=grid  s=save  q=quit";
  make_resizable_window(win, cfg.gui_main_w, cfg.gui_main_h);
  cv::setMouseCallback(win, on_main_mouse, &gs);
  make_resizable_window("top-down preview", cfg.gui_preview_h / 2, cfg.gui_preview_h);

  const std::string cmp_win =
      "comparison top-down   e=forward  d=backward  click=ROI  right-click=clear";
  cv::VideoCapture cmp_cap;
  int cmp_n = 0, cmp_idx = 0;
  cv::Mat cmp_frame;
  CmpMouseState cmp_state;
  bool have_cmp = false;
  if (!cfg.comparison_video_path.empty()) {
    cmp_cap.open(cfg.comparison_video_path);
    if (!cmp_cap.isOpened()) {
      std::cout << "  [warn] could not open comparison video: " << cfg.comparison_video_path
                << " -- skipping comparison window.\n";
    } else {
      cmp_n = static_cast<int>(cmp_cap.get(cv::CAP_PROP_FRAME_COUNT));
      cmp_idx = cmp_n / 2;
      cmp_frame = read_frame(cmp_cap, cmp_idx, cfg.comparison_video_path);
      make_resizable_window(cmp_win, cfg.gui_preview_h / 2, cfg.gui_preview_h);
      cv::setMouseCallback(cmp_win, on_cmp_mouse, &cmp_state);
      have_cmp = true;
    }
  }

  static const std::array<std::string, 4> kOrder = {"TL", "TR", "BR", "BL"};

  while (true) {
    auto obj_grids = object_grids(cfg, pattern, num_boards, rotation, width_axis, offsets_px);
    auto ext = assembly_extremal_corners(gs.handles_list, obj_grids);
    gs.ext = ext;

    cv::Mat H;
    double err = 0.0;
    bool have_H = false;
    if (gs.click_board < 0) {
      auto flat = flatten_handles(gs.handles_list);
      HomographyFit fit;
      if (gs.manual && ext.size() == 4) {
        fit = compute_homography_assembly(flat, obj_grids, ext);
      } else {
        fit = compute_homography_multi(board_img_grids, obj_grids, flat, gs.manual);
      }
      if (!fit.H.empty()) {
        H = fit.H;
        err = fit.err;
        have_H = true;
      }
    }

    cv::Mat disp = frame.clone();
    if (show_grid) {
      for (const auto& g : board_img_grids) {
        if (!g) continue;
        for (const auto& p : g->pts) cv::circle(disp, p, 6, cv::Scalar(0, 200, 0), -1);
      }
    }

    std::map<std::pair<int, int>, std::string> ext_rev;
    for (const auto& [label, idx] : ext) ext_rev[idx] = label;

    if (ext.size() == 4) {
      std::vector<cv::Point> quad(4);
      for (int i = 0; i < 4; ++i) {
        auto [bi, ci] = ext.at(kOrder[i]);
        cv::Point2f p = (*gs.handles_list[bi])[ci];
        quad[i] = cv::Point(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
      }
      cv::polylines(disp, std::vector<std::vector<cv::Point>>{quad}, true, cv::Scalar(0, 255, 255), 3);
    }
    for (const auto& [idx, label] : ext_rev) {
      auto [bi, ci] = idx;
      cv::Point2f pf = (*gs.handles_list[bi])[ci];
      cv::Point p(static_cast<int>(std::lround(pf.x)), static_cast<int>(std::lround(pf.y)));
      bool active = gs.active && *gs.active == idx;
      cv::Scalar color = active ? cv::Scalar(255, 0, 255) : cv::Scalar(0, 0, 255);
      cv::circle(disp, p, 16, color, 3);
      cv::putText(disp, label, cv::Point(p.x + 20, p.y + 6), cv::FONT_HERSHEY_SIMPLEX, 1.1, color, 3);
    }

    // HUD text is drawn on the *cropped* view below (not on the full-frame
    // `disp`), so it stays pinned to a corner of whatever's currently
    // visible instead of scrolling out of sight once zoomed/panned away
    // from the frame's own top-left/bottom-left.
    gs.crop_rect = compute_crop_rect(frame.size(), gs.zoom, gs.pan_center);
    cv::Mat view = disp(gs.crop_rect);

    if (gs.click_board >= 0) {
      std::ostringstream oss;
      oss << "click 4 outer corners for board " << gs.click_board + 1 << "/" << num_boards << " ("
          << board_slot_label(cfg, gs.click_board, num_boards) << ")  TL, TR, BR, BL   (" << gs.click_pts.size() << "/4)";
      cv::putText(view, oss.str(), cv::Point(40, 70), cv::FONT_HERSHEY_SIMPLEX, 1.5, cv::Scalar(0, 0, 255), 3);
    } else if (gs.active) {
      auto it = ext_rev.find(*gs.active);
      std::string label = it != ext_rev.end() ? it->second : "?";
      cv::putText(view,
                  label + " selected - click to move it, again to move it more; right-click to release",
                  cv::Point(40, 70), cv::FONT_HERSHEY_SIMPLEX, 1.3, cv::Scalar(255, 0, 255), 3);
    }

    std::string mode;
    if (gs.click_board >= 0) {
      mode = "4pt/manual";
    } else if (gs.manual && ext.size() == 4) {
      mode = "assembly-rect";
    } else if (gs.manual) {
      mode = "4pt/manual";
    } else {
      mode = "full-grid RANSAC";
    }
    int found = 0;
    for (const auto& h : gs.handles_list) {
      if (h) ++found;
    }
    std::ostringstream msg;
    msg << "rot=" << rotation << "  mode=" << mode << "  boards=" << found << "/" << num_boards
        << "  zoom=" << fmt2(gs.zoom) << "x";
    if (have_H) {
      msg << "  reproj err=" << fmt2(err) << "px (" << fmt2(err / cfg.pixels_per_foot * 12.0) << " in)";
    }
    cv::putText(view, msg.str(), cv::Point(40, view.rows - 40), cv::FONT_HERSHEY_SIMPLEX, 1.3,
                cv::Scalar(255, 255, 0), 3);

    cv::imshow(win, view);
    if (have_H) {
      cv::Mat topdown;
      cv::warpPerspective(frame, topdown, H, canvas_size(cfg));
      cv::imshow("top-down preview", topdown);
    }
    if (have_cmp && have_H) {
      cv::Mat cmp_disp;
      cv::warpPerspective(cmp_frame, cmp_disp, H, canvas_size(cfg));
      std::ostringstream fc;
      fc << "frame " << cmp_idx << "/" << (cmp_n - 1);
      cv::putText(cmp_disp, fc.str(), cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 0), 2);
      if (cmp_state.pt) {
        auto [quad, wh] = roi_click_quad(cfg, *cmp_state.pt);
        cv::Point p0(static_cast<int>(std::lround(quad[0].x)), static_cast<int>(std::lround(quad[0].y)));
        cv::Point p1(static_cast<int>(std::lround(quad[2].x)), static_cast<int>(std::lround(quad[2].y)));
        cv::rectangle(cmp_disp, p0, p1, cv::Scalar(0, 255, 0), 3);
        std::ostringstream lbl;
        lbl << std::lround(wh.first) << "x" << std::lround(wh.second) << " ft (will be saved as ROI)";
        cv::putText(cmp_disp, lbl.str(), cv::Point(p0.x + 10, p0.y + 35), cv::FONT_HERSHEY_SIMPLEX, 0.9,
                    cv::Scalar(0, 255, 0), 2);
      }
      cv::imshow(cmp_win, cmp_disp);
    }

    int k = cv::waitKey(20) & 0xFF;
    if ((k == 's' || k == 13) && have_H) {
      if (have_cmp) cmp_cap.release();
      cv::destroyAllWindows();
      GuiResult res;
      res.H = H;
      res.err = err;
      res.rotation = rotation;
      res.handles_list = flatten_handles(gs.handles_list);
      res.manual = gs.manual || any_board_missing(board_img_grids);
      res.roi_click_pt = cmp_state.pt;
      return res;
    }
    if (k == 'q' || k == 27) {
      if (have_cmp) cmp_cap.release();
      cv::destroyAllWindows();
      return std::nullopt;
    }
    if (k == 'g') show_grid = !show_grid;
    if (k == 't') rotation = (rotation + 90) % 360;
    if (k == 'r') {
      gs.manual = false;
      gs.active.reset();
      for (int bi = 0; bi < num_boards; ++bi) {
        if (board_img_grids[bi]) gs.handles_list[bi] = outer(*board_img_grids[bi]);
      }
      gs.click_board = next_missing_board(gs.handles_list);
      gs.click_pts.clear();
    }
    if (have_cmp && k == 'e' && cmp_idx < cmp_n - 1) {
      ++cmp_idx;
      cmp_frame = read_frame(cmp_cap, cmp_idx, cfg.comparison_video_path);
    }
    if (have_cmp && k == 'd' && cmp_idx > 0) {
      --cmp_idx;
      cmp_frame = read_frame(cmp_cap, cmp_idx, cfg.comparison_video_path);
    }
  }
}
