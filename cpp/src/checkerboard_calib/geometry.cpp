#include "geometry.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <set>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

cv::Size canvas_size(const Config& cfg) {
  return cv::Size(static_cast<int>(std::lround(cfg.canvas_width_ft * cfg.pixels_per_foot)),
                   static_cast<int>(std::lround(cfg.canvas_length_ft * cfg.pixels_per_foot)));
}

std::vector<cv::Point2f> rotate_points(const std::vector<cv::Point2f>& pts, double degrees) {
  double theta = degrees * CV_PI / 180.0;
  double ct = std::cos(theta), st = std::sin(theta);
  cv::Point2d c(0.0, 0.0);
  for (const auto& p : pts) c += cv::Point2d(p.x, p.y);
  c *= 1.0 / static_cast<double>(pts.size());

  std::vector<cv::Point2f> out(pts.size());
  for (size_t i = 0; i < pts.size(); ++i) {
    double x = pts[i].x - c.x, y = pts[i].y - c.y;
    double rx = x * ct - y * st;
    double ry = x * st + y * ct;
    out[i] = cv::Point2f(static_cast<float>(rx + c.x), static_cast<float>(ry + c.y));
  }
  return out;
}

namespace {

cv::Point2f row_mean(const BoardGrid& g, int r) {
  cv::Point2f m(0.f, 0.f);
  for (int c = 0; c < g.cols; ++c) m += g.at(r, c);
  return m * (1.0f / g.cols);
}

cv::Point2f col_mean(const BoardGrid& g, int c) {
  cv::Point2f m(0.f, 0.f);
  for (int r = 0; r < g.rows; ++r) m += g.at(r, c);
  return m * (1.0f / g.rows);
}

}  // namespace

int detect_width_axis(const BoardGrid& grid) {
  cv::Point2f axis0 = row_mean(grid, grid.rows - 1) - row_mean(grid, 0);
  cv::Point2f axis1 = col_mean(grid, grid.cols - 1) - col_mean(grid, 0);
  return std::abs(axis0.x) > std::abs(axis1.x) ? 0 : 1;
}

BoardGrid local_board_grid(const Config& cfg, cv::Size pattern, int width_axis) {
  int cols = pattern.width, rows = pattern.height;
  double pitch = to_feet(cfg.square_edge, cfg.square_edge_unit) * cfg.pixels_per_foot;
  BoardGrid base;
  base.rows = rows;
  base.cols = cols;
  base.pts.resize(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      base.at(r, c) = width_axis == 0 ? cv::Point2f(static_cast<float>(r * pitch), static_cast<float>(c * pitch))
                                       : cv::Point2f(static_cast<float>(c * pitch), static_cast<float>(r * pitch));
    }
  }
  return base;
}

std::pair<int, int> board_grid_shape(const Config& cfg, int num_boards) {
  auto it = cfg.board_layouts.find(num_boards);
  return it != cfg.board_layouts.end() ? it->second : std::pair<int, int>{1, num_boards};
}

std::string board_slot_label(const Config& cfg, int i, int num_boards) {
  auto [rows, cols] = board_grid_shape(cfg, num_boards);
  return "row " + std::to_string(i / cols + 1) + "/" + std::to_string(rows) + ", col " +
         std::to_string(i % cols + 1) + "/" + std::to_string(cols);
}

cv::Size2d board_paper_size(const Config& cfg, cv::Size pattern, int width_axis) {
  BoardGrid local = local_board_grid(cfg, pattern, width_axis);
  double pitch = to_feet(cfg.square_edge, cfg.square_edge_unit) * cfg.pixels_per_foot;
  float max_x = 0.f, max_y = 0.f;
  for (const auto& p : local.pts) {
    max_x = std::max(max_x, p.x);
    max_y = std::max(max_y, p.y);
  }
  return {max_x + 2 * pitch, max_y + 2 * pitch};
}

namespace {

// Fallback origin-to-origin spacing (px) between neighbouring boards:
// (within a row, between rows), from board_gap_ft / board_row_gap_ft.
cv::Point2d board_steps(const Config& cfg, cv::Size pattern, int width_axis) {
  cv::Size2d paper = board_paper_size(cfg, pattern, width_axis);
  return {paper.width + cfg.board_gap_ft * cfg.pixels_per_foot,
          paper.height + cfg.board_row_gap_ft * cfg.pixels_per_foot};
}

}  // namespace

std::vector<cv::Point2f> default_board_offsets(const Config& cfg, cv::Size pattern, int num_boards,
                                                int width_axis) {
  cv::Point2d step = board_steps(cfg, pattern, width_axis);
  int cols = board_grid_shape(cfg, num_boards).second;
  std::vector<cv::Point2f> offsets(num_boards);
  for (int i = 0; i < num_boards; ++i) {
    offsets[i] = cv::Point2f(static_cast<float>((i % cols) * step.x), static_cast<float>((i / cols) * step.y));
  }
  return offsets;
}

std::vector<cv::Point2d> reference_offsets(const Config& cfg, cv::Size pattern,
                                            const std::vector<BoardGrid>& board_img_grids, int width_axis) {
  BoardGrid local = local_board_grid(cfg, pattern, width_axis);
  cv::Mat H0 = cv::findHomography(board_img_grids[0].pts, local.pts, 0);
  std::vector<cv::Point2d> out(board_img_grids.size(), cv::Point2d(0.0, 0.0));
  if (H0.empty()) return out;
  for (size_t b = 1; b < board_img_grids.size(); ++b) {
    std::vector<cv::Point2f> pred;
    cv::perspectiveTransform(board_img_grids[b].pts, pred, H0);
    cv::Point2d m(0.0, 0.0);
    for (size_t i = 0; i < pred.size(); ++i) m += cv::Point2d(pred[i] - local.pts[i]);
    out[b] = m * (1.0 / static_cast<double>(pred.size()));
  }
  return out;
}

std::vector<BoardGrid> order_boards_row_major(const Config& cfg, cv::Size pattern,
                                               const std::vector<BoardGrid>& grids) {
  if (grids.size() < 2) return grids;
  int width_axis = detect_width_axis(grids[0]);
  auto offs = reference_offsets(cfg, pattern, grids, width_axis);
  float y_span = 0.f;
  for (const auto& p : local_board_grid(cfg, pattern, width_axis).pts) y_span = std::max(y_span, p.y);

  std::vector<size_t> by_y(grids.size());
  for (size_t i = 0; i < by_y.size(); ++i) by_y[i] = i;
  std::sort(by_y.begin(), by_y.end(), [&](size_t a, size_t b) { return offs[a].y < offs[b].y; });
  std::vector<std::vector<size_t>> rows;
  double row_y = 0.0;
  for (size_t i : by_y) {
    if (rows.empty() || offs[i].y - row_y > 0.5 * y_span) {
      rows.emplace_back();
      row_y = offs[i].y;
    }
    rows.back().push_back(i);
  }
  std::vector<BoardGrid> out;
  for (auto& row : rows) {
    std::sort(row.begin(), row.end(), [&](size_t a, size_t b) { return offs[a].x < offs[b].x; });
    for (size_t i : row) out.push_back(grids[i]);
  }
  return out;
}

std::vector<std::optional<BoardGrid>> assign_grid_slots(const Config& cfg, cv::Size pattern,
                                                         const std::vector<BoardGrid>& grids, int num_boards,
                                                         int width_axis) {
  std::vector<std::optional<BoardGrid>> fallback(num_boards);
  for (size_t i = 0; i < grids.size() && i < fallback.size(); ++i) fallback[i] = grids[i];
  auto [rows, cols] = board_grid_shape(cfg, num_boards);
  if (grids.empty() || rows * cols == 1) return fallback;

  cv::Point2d step = board_steps(cfg, pattern, width_axis);
  auto offs = reference_offsets(cfg, pattern, grids, width_axis);
  std::vector<std::pair<int, int>> rc(grids.size());
  int r0 = INT_MAX, c0 = INT_MAX;
  for (size_t i = 0; i < grids.size(); ++i) {
    rc[i] = {static_cast<int>(std::lround(offs[i].y / step.y)), static_cast<int>(std::lround(offs[i].x / step.x))};
    r0 = std::min(r0, rc[i].first);
    c0 = std::min(c0, rc[i].second);
  }
  std::vector<std::optional<BoardGrid>> out(num_boards);
  for (size_t i = 0; i < grids.size(); ++i) {
    int r = rc[i].first - r0, c = rc[i].second - c0;
    if (r >= rows || c >= cols || out[r * cols + c]) return fallback;
    out[r * cols + c] = grids[i];
  }
  return out;
}

std::vector<cv::Point2f> estimate_board_offsets(const Config& cfg, cv::Size pattern,
                                                 const std::vector<BoardGrid>& board_img_grids,
                                                 int width_axis, int iterations) {
  BoardGrid local = local_board_grid(cfg, pattern, width_axis);
  std::vector<cv::Point2d> local_flat(local.pts.size());
  for (size_t i = 0; i < local.pts.size(); ++i) local_flat[i] = cv::Point2d(local.pts[i].x, local.pts[i].y);

  std::vector<std::vector<cv::Point2d>> img_flats(board_img_grids.size());
  for (size_t b = 0; b < board_img_grids.size(); ++b) {
    img_flats[b].resize(board_img_grids[b].pts.size());
    for (size_t i = 0; i < board_img_grids[b].pts.size(); ++i) {
      img_flats[b][i] = cv::Point2d(board_img_grids[b].pts[i].x, board_img_grids[b].pts[i].y);
    }
  }

  std::vector<cv::Point2d> offsets = reference_offsets(cfg, pattern, board_img_grids, width_axis);

  size_t n_boards = img_flats.size();
  for (int iter = 0; iter < iterations; ++iter) {
    std::vector<cv::Point2f> ip, op;
    for (size_t b = 0; b < n_boards; ++b) {
      for (const auto& p : img_flats[b]) ip.push_back(cv::Point2f(static_cast<float>(p.x), static_cast<float>(p.y)));
      for (const auto& p : local_flat) {
        op.push_back(cv::Point2f(static_cast<float>(p.x + offsets[b].x), static_cast<float>(p.y + offsets[b].y)));
      }
    }
    cv::Mat H = cv::findHomography(ip, op, 0);
    if (H.empty()) break;

    for (size_t b = 1; b < n_boards; ++b) {
      std::vector<cv::Point2f> src(img_flats[b].size());
      for (size_t i = 0; i < img_flats[b].size(); ++i) {
        src[i] = cv::Point2f(static_cast<float>(img_flats[b][i].x), static_cast<float>(img_flats[b][i].y));
      }
      std::vector<cv::Point2f> pred;
      cv::perspectiveTransform(src, pred, H);
      cv::Point2d mean_diff(0.0, 0.0);
      for (size_t i = 0; i < pred.size(); ++i) {
        cv::Point2d expected(local_flat[i].x + offsets[b].x, local_flat[i].y + offsets[b].y);
        mean_diff += cv::Point2d(pred[i].x, pred[i].y) - expected;
      }
      mean_diff *= 1.0 / static_cast<double>(pred.size());
      offsets[b] += mean_diff;
    }
  }

  std::vector<cv::Point2f> out(offsets.size());
  for (size_t i = 0; i < offsets.size(); ++i) out[i] = cv::Point2f(static_cast<float>(offsets[i].x), static_cast<float>(offsets[i].y));
  return out;
}

std::vector<BoardGrid> object_grids(const Config& cfg, cv::Size pattern, int num_boards, int rotation,
                                     int width_axis, const std::vector<cv::Point2f>& offsets_px) {
  BoardGrid local = local_board_grid(cfg, pattern, width_axis);

  std::vector<std::vector<cv::Point2f>> boards(num_boards);
  for (int i = 0; i < num_boards; ++i) {
    boards[i] = local.pts;
    for (auto& p : boards[i]) p += offsets_px[i];
  }

  std::vector<cv::Point2f> all_pts;
  for (const auto& b : boards) all_pts.insert(all_pts.end(), b.begin(), b.end());
  all_pts = rotate_points(all_pts, rotation);

  float minx = all_pts[0].x, miny = all_pts[0].y, maxx = minx, maxy = miny;
  for (const auto& p : all_pts) {
    minx = std::min(minx, p.x);
    miny = std::min(miny, p.y);
    maxx = std::max(maxx, p.x);
    maxy = std::max(maxy, p.y);
  }
  for (auto& p : all_pts) {
    p.x -= minx;
    p.y -= miny;
  }
  float assembly_w = maxx - minx;
  float assembly_h = maxy - miny;

  cv::Size canvas = canvas_size(cfg);
  float x0 = (canvas.width - assembly_w) / 2.0f;
  float y0 = static_cast<float>(canvas.height - cfg.board_bottom_offset_ft * cfg.pixels_per_foot) - assembly_h;
  for (auto& p : all_pts) {
    p.x += x0;
    p.y += y0;
  }

  std::vector<BoardGrid> out(num_boards);
  size_t off = 0;
  for (int i = 0; i < num_boards; ++i) {
    out[i].rows = local.rows;
    out[i].cols = local.cols;
    out[i].pts.assign(all_pts.begin() + off, all_pts.begin() + off + boards[i].size());
    off += boards[i].size();
  }
  return out;
}

std::map<std::string, std::pair<int, int>> assembly_extremal_corners(
    const std::vector<std::optional<std::array<cv::Point2f, 4>>>& handles_list,
    const std::vector<BoardGrid>& obj_grids) {
  struct Cand {
    int bi, ci;
    cv::Point2f p;
  };
  std::vector<Cand> cand;
  for (size_t bi = 0; bi < obj_grids.size() && bi < handles_list.size(); ++bi) {
    if (!handles_list[bi]) continue;
    auto o = outer(obj_grids[bi]);
    for (int ci = 0; ci < 4; ++ci) cand.push_back({static_cast<int>(bi), ci, o[ci]});
  }
  if (cand.empty()) return {};
  auto sum_less = [](const Cand& a, const Cand& b) { return a.p.x + a.p.y < b.p.x + b.p.y; };
  auto diff_less = [](const Cand& a, const Cand& b) { return a.p.x - a.p.y < b.p.x - b.p.y; };
  std::array<Cand, 4> picks = {*std::min_element(cand.begin(), cand.end(), sum_less),    // TL in object space
                               *std::max_element(cand.begin(), cand.end(), diff_less),   // TR
                               *std::max_element(cand.begin(), cand.end(), sum_less),    // BR
                               *std::min_element(cand.begin(), cand.end(), diff_less)};  // BL
  std::set<std::pair<int, int>> uniq;
  std::array<cv::Point2f, 4> screen;
  for (size_t i = 0; i < 4; ++i) {
    uniq.insert({picks[i].bi, picks[i].ci});
    screen[i] = (*handles_list[picks[i].bi])[picks[i].ci];
  }
  if (uniq.size() < 4) return {};
  auto labels = screen_labels(screen);
  if (std::set<std::string>(labels.begin(), labels.end()).size() < 4) {
    labels = kCornerLabels;  // extreme perspective/rotation: keep object order
  }
  std::map<std::string, std::pair<int, int>> out;
  for (size_t i = 0; i < 4; ++i) out[labels[i]] = {picks[i].bi, picks[i].ci};
  return out;
}

namespace {

HomographyFit fit_and_score(const std::vector<cv::Point2f>& ip, const std::vector<cv::Point2f>& op) {
  HomographyFit fit;
  if (ip.size() == 4) {
    fit.H = cv::getPerspectiveTransform(ip, op);
  } else {
    fit.H = cv::findHomography(ip, op, cv::RANSAC, 3.0);
  }
  if (fit.H.empty()) return fit;
  std::vector<cv::Point2f> proj;
  cv::perspectiveTransform(ip, proj, fit.H);
  double sum = 0.0;
  for (size_t i = 0; i < proj.size(); ++i) sum += cv::norm(proj[i] - op[i]);
  fit.err = sum / static_cast<double>(proj.size());
  return fit;
}

}  // namespace

HomographyFit compute_homography_multi(const std::vector<std::optional<BoardGrid>>& board_img_grids,
                                        const std::vector<BoardGrid>& board_obj_grids,
                                        const std::vector<std::array<cv::Point2f, 4>>& handles_list,
                                        bool manual) {
  std::vector<std::array<cv::Point2f, 4>> obj_outers(board_obj_grids.size());
  for (size_t i = 0; i < board_obj_grids.size(); ++i) obj_outers[i] = outer(board_obj_grids[i]);

  bool any_missing = std::any_of(board_img_grids.begin(), board_img_grids.end(),
                                  [](const std::optional<BoardGrid>& g) { return !g.has_value(); });

  std::vector<cv::Point2f> ip, op;
  if (manual || any_missing) {
    for (const auto& h : handles_list) ip.insert(ip.end(), h.begin(), h.end());
    for (const auto& o : obj_outers) op.insert(op.end(), o.begin(), o.end());
  } else {
    for (const auto& g : board_img_grids) ip.insert(ip.end(), g->pts.begin(), g->pts.end());
    for (const auto& g : board_obj_grids) op.insert(op.end(), g.pts.begin(), g.pts.end());
  }
  return fit_and_score(ip, op);
}

HomographyFit compute_homography_assembly(const std::vector<std::array<cv::Point2f, 4>>& handles_list,
                                           const std::vector<BoardGrid>& board_obj_grids,
                                           const std::map<std::string, std::pair<int, int>>& ext) {
  static const std::array<std::string, 4> order = {"TL", "TR", "BR", "BL"};
  std::vector<cv::Point2f> ip(4), op(4);
  for (size_t i = 0; i < 4; ++i) {
    auto [board_idx, corner_idx] = ext.at(order[i]);
    ip[i] = handles_list[board_idx][corner_idx];
    op[i] = outer(board_obj_grids[board_idx])[corner_idx];
  }
  HomographyFit fit;
  fit.H = cv::getPerspectiveTransform(ip, op);
  std::vector<cv::Point2f> proj;
  cv::perspectiveTransform(ip, proj, fit.H);
  double sum = 0.0;
  for (size_t i = 0; i < 4; ++i) sum += cv::norm(proj[i] - op[i]);
  fit.err = sum / 4.0;
  return fit;
}
