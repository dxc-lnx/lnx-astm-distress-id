#include "sam/sam_geometry.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

namespace dr {

namespace {

std::pair<int, int> axis(double lo, double hi, double plo, double phi, double limit, double min_side, double max_side) {
  lo = std::max(0.0, lo);
  hi = std::min(limit, hi);
  if (hi <= lo) {  // view is off the image on this axis: start from the points
    lo = plo;
    hi = phi;
  }
  lo = std::min(lo, plo - 64);
  hi = std::max(hi, phi + 64);
  if (hi - lo > max_side) {  // too large: max_side around the points, but never cut them off
    const double c = (plo + phi) / 2;
    lo = std::min(c - max_side / 2, plo - 8);
    hi = std::max(c + max_side / 2, phi + 8);
  }
  if (hi - lo < min_side) {
    const double c = (lo + hi) / 2;
    lo = c - min_side / 2;
    hi = c + min_side / 2;
  }
  if (lo < 0) {
    hi = hi - lo;
    lo = 0.0;
  }
  if (hi > limit) {
    lo = lo - (hi - limit);
    hi = limit;
  }
  return {static_cast<int>(std::floor(std::max(0.0, lo))), static_cast<int>(std::ceil(std::min(limit, hi)))};
}

}  // namespace

Crop choose_crop(int img_w, int img_h, const cv::Rect2d& v, const Points& points, double min_side, double max_side) {
  double px0 = points[0].x, px1 = points[0].x, py0 = points[0].y, py1 = points[0].y;
  for (const auto& p : points) {
    px0 = std::min(px0, p.x), px1 = std::max(px1, p.x);
    py0 = std::min(py0, p.y), py1 = std::max(py1, p.y);
  }
  auto [x0, x1] = axis(v.x, v.x + v.width, px0, px1, img_w, min_side, max_side);
  auto [y0, y1] = axis(v.y, v.y + v.height, py0, py1, img_h, min_side, max_side);
  return {x0, y0, x1 - x0, y1 - y0};
}

bool crop_contains(const Crop& c, const Points& points) {
  return std::all_of(points.begin(), points.end(), [&](const cv::Point2d& p) {
    return p.x >= c.x && p.x <= c.x + c.w && p.y >= c.y && p.y <= c.y + c.h;
  });
}

std::optional<Points> mask_to_polygon(const cv::Mat& mask, cv::Point2d offset, double simplify_px) {
  if (mask.empty() || cv::countNonZero(mask) == 0) return std::nullopt;
  cv::Mat m;
  mask.convertTo(m, CV_8U);
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(m, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
  if (contours.empty()) return std::nullopt;
  size_t best = 0;
  double best_area = cv::contourArea(contours[0]);
  for (size_t i = 1; i < contours.size(); ++i) {
    const double a = cv::contourArea(contours[i]);
    if (a > best_area) best = i, best_area = a;  // first of equal maxima, like Python max()
  }
  std::vector<cv::Point> c = contours[best];
  if (simplify_px > 0) {
    std::vector<cv::Point> approx;
    cv::approxPolyDP(c, approx, simplify_px, true);
    c = std::move(approx);
  }
  if (c.size() < 3) return std::nullopt;
  Points out;
  out.reserve(c.size());
  for (const auto& p : c) out.emplace_back(p.x + offset.x, p.y + offset.y);
  return out;
}

SamDetail sam_detail(int level) {
  static const SamDetail table[5] = {{8, 7.0}, {4, 4.0}, {2, 2.5}, {1, 1.5}, {0, 0.75}};
  return table[std::clamp(level, 1, 5) - 1];
}

namespace {

// The largest region of a 0/1 mask with its holes filled.
cv::Mat largest_filled(const cv::Mat& m) {
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(m, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
  cv::Mat out = cv::Mat::zeros(m.size(), CV_8U);
  if (contours.empty()) return out;
  size_t best = 0;
  double best_area = cv::contourArea(contours[0]);
  for (size_t i = 1; i < contours.size(); ++i) {
    const double a = cv::contourArea(contours[i]);
    if (a > best_area) best = i, best_area = a;  // first of equal maxima, like Python max()
  }
  cv::drawContours(out, contours, static_cast<int>(best), cv::Scalar(1), cv::FILLED);
  return out;
}

}  // namespace

cv::Mat clean_sam_mask(const cv::Mat& mask, int close_px) {
  cv::Mat m = mask != 0;  // 0/255
  m /= 255;
  if (cv::countNonZero(m) == 0) return m;
  m = largest_filled(m);
  if (close_px > 0) {
    const cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * close_px + 1, 2 * close_px + 1));
    cv::Mat closed;
    cv::morphologyEx(m, closed, cv::MORPH_CLOSE, k);
    m = largest_filled(closed);
  }
  return m;
}

SamShape sam_polygon(const cv::Mat& mask, cv::Point2d offset, int level) {
  level = std::clamp(level, 1, 5);
  SamShape s;
  s.mask = clean_sam_mask(mask, sam_detail(level).close_px);
  for (int lv = level; lv <= 5 && !s.polygon; ++lv) s.polygon = mask_to_polygon(s.mask, offset, sam_detail(lv).epsilon_px);
  return s;
}

namespace {

// Every region of a 0/1 mask with its holes filled.
cv::Mat all_filled(const cv::Mat& m) {
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(m, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
  cv::Mat out = cv::Mat::zeros(m.size(), CV_8U);
  cv::drawContours(out, contours, -1, cv::Scalar(1), cv::FILLED);
  return out;
}

// Outlines every piece of the 0/1 mask m of at least min_area_px into s->polygons (+ offset), and the
// kept pieces into s->mask (m's size).
void outline_pieces(const cv::Mat& m, cv::Point2d offset, int level, double min_area_px, SamShapes* s) {
  s->mask = cv::Mat::zeros(m.size(), CV_8U);
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(m.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
  for (size_t i = 0; i < contours.size(); ++i) {
    if (cv::contourArea(contours[i]) < min_area_px) continue;
    std::vector<cv::Point> approx;
    for (int lv = level; lv <= 5 && approx.size() < 3; ++lv) {
      cv::approxPolyDP(contours[i], approx, sam_detail(lv).epsilon_px, true);
    }
    if (approx.size() < 3) continue;
    Points poly;
    poly.reserve(approx.size());
    for (const auto& p : approx) poly.emplace_back(p.x + offset.x, p.y + offset.y);
    s->polygons.push_back(std::move(poly));
    cv::drawContours(s->mask, contours, static_cast<int>(i), cv::Scalar(1), cv::FILLED);
  }
  s->mask &= m;
}

}  // namespace

SamShapes sam_region_polygons(const cv::Mat& mask, cv::Point2d offset, int level, const Points& region,
                              double min_area_px) {
  level = std::clamp(level, 1, 5);
  SamShapes s;
  s.mask = cv::Mat::zeros(mask.size(), CV_8U);
  if (mask.empty() || region.size() < 3) return s;
  cv::Mat inside = cv::Mat::zeros(mask.size(), CV_8U);
  std::vector<cv::Point> rp;
  for (const auto& p : region) {
    rp.emplace_back(static_cast<int>(std::lround(p.x - offset.x)), static_cast<int>(std::lround(p.y - offset.y)));
  }
  cv::fillPoly(inside, std::vector<std::vector<cv::Point>>{rp}, cv::Scalar(1));

  cv::Mat m = mask != 0;  // 0/255
  m /= 255;
  m = all_filled(m & inside);
  const int close_px = sam_detail(level).close_px;
  if (close_px > 0) {
    const cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * close_px + 1, 2 * close_px + 1));
    cv::Mat closed;
    cv::morphologyEx(m, closed, cv::MORPH_CLOSE, k);
    m = all_filled(closed);
  }
  m &= inside;  // pieces of a simple region stay hole-free

  outline_pieces(m, offset, level, min_area_px, &s);
  return s;
}

SamShapes sam_edit_polygons(const std::vector<Points>& seed, const std::vector<SamEdit>& edits, int level,
                            double min_area_px) {
  level = std::clamp(level, 1, 5);
  SamShapes s;
  // Compose in the bounding box of the seed and every mask
  cv::Rect2d box;
  bool any = false;
  auto grow = [&](const cv::Rect2d& r) {
    box = any ? (box | r) : r;
    any = true;
  };
  for (const Points& poly : seed) {
    if (poly.empty()) continue;
    double x0 = poly[0].x, y0 = poly[0].y, x1 = x0, y1 = y0;
    for (const auto& p : poly) {
      x0 = std::min(x0, p.x), y0 = std::min(y0, p.y), x1 = std::max(x1, p.x), y1 = std::max(y1, p.y);
    }
    grow(cv::Rect2d(x0, y0, x1 - x0, y1 - y0));
  }
  for (const SamEdit& e : edits) {
    if (!e.mask.empty()) grow(cv::Rect2d(e.offset.x, e.offset.y, e.mask.cols, e.mask.rows));
  }
  if (!any) return s;
  const int ox = static_cast<int>(std::floor(box.x)) - 1, oy = static_cast<int>(std::floor(box.y)) - 1;
  const int w = static_cast<int>(std::ceil(box.x + box.width)) + 2 - ox;
  const int h = static_cast<int>(std::ceil(box.y + box.height)) + 2 - oy;
  s.mask_offset = cv::Point2d(ox, oy);
  cv::Mat m = cv::Mat::zeros(h, w, CV_8U);
  std::vector<std::vector<cv::Point>> seed_px;
  for (const Points& poly : seed) {
    std::vector<cv::Point> pp;
    for (const auto& p : poly) pp.emplace_back(static_cast<int>(std::lround(p.x - ox)), static_cast<int>(std::lround(p.y - oy)));
    if (pp.size() >= 3) seed_px.push_back(std::move(pp));
  }
  if (!seed_px.empty()) cv::fillPoly(m, seed_px, cv::Scalar(1));

  const int close_px = sam_detail(level).close_px;
  for (const SamEdit& e : edits) {
    if (e.mask.empty()) continue;
    const cv::Mat piece = clean_sam_mask(e.mask, close_px);
    const int ex = static_cast<int>(std::lround(e.offset.x)) - ox, ey = static_cast<int>(std::lround(e.offset.y)) - oy;
    const cv::Rect dst = cv::Rect(ex, ey, piece.cols, piece.rows) & cv::Rect(0, 0, w, h);
    if (dst.empty()) continue;
    const cv::Mat src = piece(cv::Rect(dst.x - ex, dst.y - ey, dst.width, dst.height));
    cv::Mat roi = m(dst);
    if (e.add) {
      roi |= src;
    } else {
      roi.setTo(0, src);
    }
  }
  outline_pieces(all_filled(m), s.mask_offset, level, min_area_px, &s);
  return s;
}

}  // namespace dr
