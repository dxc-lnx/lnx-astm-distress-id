#include "detect.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

BoardGrid image_grid(std::vector<cv::Point2f> corners, cv::Size pattern) {
  BoardGrid g;
  g.cols = pattern.width;
  g.rows = pattern.height;
  g.pts = std::move(corners);
  return g;
}

std::array<cv::Point2f, 4> outer(const BoardGrid& grid) {
  return {grid.at(0, 0), grid.at(0, grid.cols - 1), grid.at(grid.rows - 1, grid.cols - 1),
          grid.at(grid.rows - 1, 0)};
}

std::array<std::string, 4> screen_labels(const std::array<cv::Point2f, 4>& handles) {
  float cx = 0.f, cy = 0.f;
  for (const auto& p : handles) {
    cx += p.x;
    cy += p.y;
  }
  cx /= 4.f;
  cy /= 4.f;
  std::array<std::string, 4> labels;
  for (size_t i = 0; i < 4; ++i) {
    labels[i] = std::string(handles[i].y < cy ? "T" : "B") + (handles[i].x < cx ? "L" : "R");
  }
  return labels;
}

namespace {

bool flip_needed(cv::Point2f vec) {
  return std::abs(vec.x) >= std::abs(vec.y) ? (vec.x < 0) : (vec.y < 0);
}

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

BoardGrid canonicalize_grid(BoardGrid grid) {
  cv::Point2f axis0 = row_mean(grid, grid.rows - 1) - row_mean(grid, 0);
  cv::Point2f axis1 = col_mean(grid, grid.cols - 1) - col_mean(grid, 0);

  if (flip_needed(axis0)) {
    for (int c = 0; c < grid.cols; ++c) {
      for (int r = 0; r < grid.rows / 2; ++r) {
        std::swap(grid.at(r, c), grid.at(grid.rows - 1 - r, c));
      }
    }
  }
  if (flip_needed(axis1)) {
    for (int r = 0; r < grid.rows; ++r) {
      for (int c = 0; c < grid.cols / 2; ++c) {
        std::swap(grid.at(r, c), grid.at(r, grid.cols - 1 - c));
      }
    }
  }
  return grid;
}

double quad_area(const std::array<cv::Point2f, 4>& pts) {
  double sum = 0.0;
  for (size_t i = 0; i < 4; ++i) {
    size_t j = (i + 1) % 4;
    sum += static_cast<double>(pts[i].x) * pts[j].y - static_cast<double>(pts[j].x) * pts[i].y;
  }
  return 0.5 * std::abs(sum);
}

std::array<cv::Point2f, 4> paper_quad(const BoardGrid& g, float k) {
  auto push = [k](cv::Point2f p, cv::Point2f along_row, cv::Point2f along_col) {
    return p + k * ((p - along_row) + (p - along_col));
  };
  int R = g.rows - 1, C = g.cols - 1;
  return {push(g.at(0, 0), g.at(1, 0), g.at(0, 1)), push(g.at(0, C), g.at(1, C), g.at(0, C - 1)),
          push(g.at(R, C), g.at(R - 1, C), g.at(R, C - 1)), push(g.at(R, 0), g.at(R - 1, 0), g.at(R, 1))};
}

void paint_seam_strips(cv::Mat& work, const std::vector<BoardGrid>& grids) {
  double reach = static_cast<double>(work.rows + work.cols);
  for (const auto& g : grids) {
    auto q = paper_quad(g);
    double pitch = (cv::norm(g.at(0, 1) - g.at(0, 0)) + cv::norm(g.at(1, 0) - g.at(0, 0))) / 2.0;
    int width = std::max(6, static_cast<int>(std::lround(0.15 * pitch)));
    for (size_t a = 0; a < 4; ++a) {
      cv::Point2d pa(q[a].x, q[a].y), pb(q[(a + 1) % 4].x, q[(a + 1) % 4].y);
      cv::Point2d d = pb - pa;
      d *= 1.0 / (cv::norm(d) + 1e-9);
      cv::Point2d p0 = pa - d * reach, p1 = pa + d * reach;
      cv::line(work, cv::Point(static_cast<int>(std::lround(p0.x)), static_cast<int>(std::lround(p0.y))),
               cv::Point(static_cast<int>(std::lround(p1.x)), static_cast<int>(std::lround(p1.y))),
               cv::Scalar(255), width);
    }
  }
}

namespace {

// Locates up to max_boards instances of `pattern` in one frame: finds one,
// paints over its paper outline so it can't match again, repeats. If that
// stalls short of max_boards, paints seam strips (paint_seam_strips) along
// the boards found so far and keeps going -- that separates boards laid
// touching each other.
std::vector<std::vector<cv::Point2f>> find_boards(const cv::Mat& gray, cv::Size pattern, int max_boards,
                                                    bool subpix) {
  cv::Mat work = gray.clone();
  std::vector<std::vector<cv::Point2f>> found;
  cv::TermCriteria term(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30, 0.001);

  for (bool use_strips : {false, true}) {
    if (use_strips) {
      if (found.empty() || static_cast<int>(found.size()) >= max_boards) break;
      std::vector<BoardGrid> grids;
      for (const auto& c : found) grids.push_back(image_grid(c, pattern));
      paint_seam_strips(work, grids);
    }
    while (static_cast<int>(found.size()) < max_boards) {
      std::vector<cv::Point2f> corners;
      bool ok = cv::findChessboardCorners(work, pattern, corners,
                                           cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);
      if (!ok) break;
      if (subpix) {
        cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1), term);
      }
      found.push_back(corners);

      // so the next search skips this board
      auto quad = paper_quad(image_grid(corners, pattern));
      std::vector<cv::Point> poly(4);
      for (size_t k = 0; k < 4; ++k) {
        poly[k] = cv::Point(static_cast<int>(std::lround(quad[k].x)), static_cast<int>(std::lround(quad[k].y)));
      }
      cv::fillPoly(work, std::vector<std::vector<cv::Point>>{poly}, cv::Scalar(255));
    }
  }
  return found;
}

}  // namespace

std::vector<std::vector<cv::Point2f>> find_boards_quick(const cv::Mat& gray, cv::Size pattern,
                                                          int max_boards) {
  return find_boards(gray, pattern, max_boards, /*subpix=*/false);
}

std::vector<std::vector<cv::Point2f>> find_boards_accurate(const cv::Mat& gray, cv::Size pattern,
                                                             int max_boards) {
  return find_boards(gray, pattern, max_boards, /*subpix=*/true);
}

std::vector<BoardGrid> detect_all_boards(const std::vector<std::vector<cv::Point2f>>& raw_corner_list,
                                          cv::Size pattern) {
  std::vector<BoardGrid> grids;
  grids.reserve(raw_corner_list.size());
  for (const auto& c : raw_corner_list) {
    grids.push_back(canonicalize_grid(image_grid(c, pattern)));
  }
  std::sort(grids.begin(), grids.end(), [](const BoardGrid& a, const BoardGrid& b) {
    auto mean_x = [](const BoardGrid& g) {
      double s = 0.0;
      for (const auto& p : g.pts) s += p.x;
      return s / g.pts.size();
    };
    return mean_x(a) < mean_x(b);
  });
  return grids;
}

std::optional<ScanResult> scan_video(cv::VideoCapture& cap, cv::Size pattern, int step, int num_boards,
                                      int scan_max_hits) {
  int n = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
  std::optional<ScanResult> best_full, best_partial;
  double best_full_area = -1.0, best_partial_area = -1.0;
  size_t best_partial_count = 0;
  int full_hits = 0;

  for (int idx = 0; idx < n; idx += std::max(1, step)) {
    cap.set(cv::CAP_PROP_POS_FRAMES, idx);
    cv::Mat frame;
    if (!cap.read(frame)) continue;
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    auto raw = find_boards_quick(gray, pattern, num_boards);
    if (raw.empty()) continue;

    double area = 0.0;
    for (const auto& c : raw) area += quad_area(outer(image_grid(c, pattern)));

    if (static_cast<int>(raw.size()) >= num_boards) {
      if (!best_full || area > best_full_area) {
        best_full = ScanResult{idx, frame.clone(), raw};
        best_full_area = area;
      }
      ++full_hits;
      std::cout << "    frame " << idx << ": " << raw.size() << "/" << num_boards << " board(s) (area "
                << static_cast<long long>(area) << ")\n";
      if (full_hits >= scan_max_hits) break;
    } else if (!best_partial || raw.size() > best_partial_count ||
               (raw.size() == best_partial_count && area > best_partial_area)) {
      best_partial = ScanResult{idx, frame.clone(), raw};
      best_partial_area = area;
      best_partial_count = raw.size();
    }
  }

  std::optional<ScanResult> chosen = best_full ? best_full : best_partial;
  if (!chosen) return std::nullopt;
  if (!best_full) {
    std::cout << "  no frame showed all " << num_boards << " board(s); using the best partial hit ("
              << chosen->raw_corners.size() << " board(s) at frame " << chosen->idx << ").\n";
  }
  return chosen;
}

void warn_board_span(const std::vector<std::array<cv::Point2f, 4>>& handles_list, cv::Size frame_size) {
  float minx = handles_list[0][0].x, maxx = minx, miny = handles_list[0][0].y, maxy = miny;
  for (const auto& quad : handles_list) {
    for (const auto& p : quad) {
      minx = std::min(minx, p.x);
      maxx = std::max(maxx, p.x);
      miny = std::min(miny, p.y);
      maxy = std::max(maxy, p.y);
    }
  }
  double span_w = (maxx - minx) / frame_size.width;
  double span_h = (maxy - miny) / frame_size.height;
  std::cout << "  board(s) span " << std::lround(span_w * 100) << "% of frame width, "
            << std::lround(span_h * 100) << "% of height\n";
  if (span_w < 0.35) {
    std::cout << "  [warn] the checkerboard(s) cover a small part of the frame.\n"
                 "         The homography will be accurate near them but degrade\n"
                 "         fast with distance - the top-down view fans out and is\n"
                 "         not usable for wide-area road rectification. Use a\n"
                 "         physically larger board, or more of them spread wider.\n";
  }
}

cv::Mat read_frame(cv::VideoCapture& cap, int idx, const std::string& video_path_for_error) {
  cap.set(cv::CAP_PROP_POS_FRAMES, idx);
  cv::Mat frame;
  if (!cap.read(frame)) {
    throw std::runtime_error("could not read frame " + std::to_string(idx) + " of " + video_path_for_error);
  }
  return frame;
}
