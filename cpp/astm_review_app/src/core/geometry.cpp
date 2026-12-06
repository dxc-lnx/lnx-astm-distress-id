#include "core/geometry.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace dr {

namespace {

double signed_area(const std::vector<cv::Point>& ring) {
  double a = 0;
  for (size_t i = 0, n = ring.size(); i < n; ++i) {
    const cv::Point& p = ring[i];
    const cv::Point& q = ring[(i + 1) % n];
    a += static_cast<double>(p.x) * q.y - static_cast<double>(q.x) * p.y;
  }
  return a / 2;
}

double dist2(cv::Point a, cv::Point b) {
  const double dx = a.x - b.x, dy = a.y - b.y;
  return dx * dx + dy * dy;
}

// Splice `holes` into `ring`, nearest hole first, each through a zero-width bridge between the closest
// pair of vertices. A later hole may bridge to an already spliced one, which keeps bridges short.
std::vector<cv::Point> keyhole(std::vector<cv::Point> ring, std::vector<std::vector<cv::Point>> holes) {
  const bool ring_ccw = signed_area(ring) > 0;
  for (auto& h : holes) {
    if ((signed_area(h) > 0) == ring_ccw) std::reverse(h.begin(), h.end());  // holes run opposite to the ring
  }
  while (!holes.empty()) {
    double best = std::numeric_limits<double>::max();
    size_t bh = 0, bi = 0, bj = 0;
    for (size_t k = 0; k < holes.size(); ++k) {
      for (size_t i = 0; i < ring.size(); ++i) {
        for (size_t j = 0; j < holes[k].size(); ++j) {
          const double d = dist2(ring[i], holes[k][j]);
          if (d < best) best = d, bh = k, bi = i, bj = j;
        }
      }
    }
    const auto& h = holes[bh];
    // ring[0..i], h[j..], h[..j], h[j], ring[i..]
    std::vector<cv::Point> out(ring.begin(), ring.begin() + bi + 1);
    for (size_t t = 0; t <= h.size(); ++t) out.push_back(h[(bj + t) % h.size()]);
    out.insert(out.end(), ring.begin() + bi, ring.end());
    ring = std::move(out);
    holes.erase(holes.begin() + bh);
  }
  return ring;
}

}  // namespace

void fill_points(cv::Mat& mask, const Points& pts, double sx, double sy, cv::Point origin, uchar value) {
  if (pts.size() < 3) return;
  std::vector<cv::Point> px;
  px.reserve(pts.size());
  for (const auto& q : pts) {
    px.emplace_back(static_cast<int>(std::lround(q.x * sx)) - origin.x,
                    static_cast<int>(std::lround(q.y * sy)) - origin.y);
  }
  cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{px}, cv::Scalar(value));
}

std::vector<Points> mask_to_rings(const cv::Mat& mask, double eps_px, double min_area_px,
                                  const std::function<cv::Point2d(cv::Point)>& to_norm) {
  std::vector<std::vector<cv::Point>> contours;
  std::vector<cv::Vec4i> hierarchy;  // next, prev, first child, parent
  cv::findContours(mask.clone(), contours, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);
  const auto simplify = [eps_px](const std::vector<cv::Point>& c) {
    std::vector<cv::Point> out;
    cv::approxPolyDP(c, out, eps_px, true);
    return out;
  };

  std::vector<Points> out;
  for (size_t i = 0; i < contours.size(); ++i) {
    if (hierarchy[i][3] >= 0) continue;  // holes are handled with their outer ring
    std::vector<cv::Point> ring = simplify(contours[i]);
    if (ring.size() < 3 || std::abs(signed_area(ring)) < min_area_px) continue;
    std::vector<std::vector<cv::Point>> holes;
    for (int c = hierarchy[i][2]; c >= 0; c = hierarchy[c][0]) {
      std::vector<cv::Point> h = simplify(contours[c]);
      if (h.size() >= 3 && std::abs(signed_area(h)) >= min_area_px) holes.push_back(std::move(h));
    }
    ring = keyhole(std::move(ring), std::move(holes));
    Points pts;
    pts.reserve(ring.size());
    for (const auto& q : ring) pts.push_back(to_norm(q));
    out.push_back(std::move(pts));
  }
  return out;
}

}  // namespace dr
