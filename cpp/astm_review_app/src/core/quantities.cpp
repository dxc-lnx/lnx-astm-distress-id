#include "core/quantities.h"

#include "core/classes.h"
#include "core/pyfmt.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace dr {

std::pair<int, int> nonblank_rows(const cv::Mat& img) {
  cv::Mat gray = img;
  if (img.channels() == 3) cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
  int first = -1, last = -1;
  for (int y = 0; y < gray.rows; ++y) {
    if (cv::countNonZero(gray.row(y)) > 0) {
      if (first < 0) first = y;
      last = y;
    }
  }
  if (first < 0) return {0, gray.rows - 1};  // same as the pipeline: top=0, bottom=h-1
  return {first, last};
}

std::pair<int, int> detect_nonblank_height(const cv::Mat& img) {
  const auto [first, last] = nonblank_rows(img);
  return {img.cols, last - first + 1};
}

double find_contour_area(const cv::Mat& binary) {
  // Outer boundaries minus their holes (an island inside a hole is an outer boundary again)
  std::vector<std::vector<cv::Point>> contours;
  std::vector<cv::Vec4i> hierarchy;  // next, prev, first child, parent
  cv::Mat work = binary.clone();
  cv::findContours(work, contours, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);
  double total = 0.0;
  for (size_t i = 0; i < contours.size(); ++i) {
    const double a = cv::contourArea(contours[i]);
    total += hierarchy[i][3] < 0 ? a : -a;
  }
  return std::max(total, 0.0);
}

cv::Mat skeletonize(const cv::Mat& binary) {
  // skimage/morphology/_skeletonize_various_cy.pyx (_fast_skeletonize), scikit-image 0.26.
  // 1 = removable in the first pass, 2 = in the second, 3 = in both.
  static const uint8_t lut[256] = {
      0, 0, 0, 1, 0, 0, 1, 3, 0, 0, 3, 1, 1, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 3, 0, 3, 3,
      0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 3, 0, 2, 2,
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 3, 0, 2, 0,
      0, 0, 3, 1, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
      3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      2, 3, 1, 3, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      2, 3, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 0, 1, 0, 0, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0,
  };
  static_assert(sizeof(lut) == 256);
  const int nrows = binary.rows + 2, ncols = binary.cols + 2;
  cv::Mat skel = cv::Mat::zeros(nrows, ncols, CV_8U);
  cv::Mat inner = skel(cv::Rect(1, 1, binary.cols, binary.rows));
  cv::Mat bin8;
  binary.convertTo(bin8, CV_8U);
  cv::Mat(bin8 != 0).copyTo(inner);
  inner /= 255;
  cv::Mat cleaned = skel.clone();
  bool removed = true;
  while (removed) {
    removed = false;
    for (int pass = 0; pass < 2; ++pass) {
      const bool first_pass = pass == 0;
      for (int r = 1; r < nrows - 1; ++r) {
        const uint8_t* up = skel.ptr<uint8_t>(r - 1);
        const uint8_t* mid = skel.ptr<uint8_t>(r);
        const uint8_t* dn = skel.ptr<uint8_t>(r + 1);
        uint8_t* out = cleaned.ptr<uint8_t>(r);
        for (int c = 1; c < ncols - 1; ++c) {
          if (!mid[c]) continue;
          const uint8_t n = lut[up[c - 1] + 2 * up[c] + 4 * up[c + 1] + 8 * mid[c + 1] + 16 * dn[c + 1] +
                                32 * dn[c] + 64 * dn[c - 1] + 128 * mid[c - 1]];
          if (n == 0) continue;
          if (n == 3 || (n == 1 && first_pass) || (n == 2 && !first_pass)) {
            out[c] = 0;
            removed = true;
          }
        }
      }
      cleaned.copyTo(skel);
    }
  }
  return skel(cv::Rect(1, 1, binary.cols, binary.rows)).clone();
}

int calculate_crack_length(const cv::Mat& binary) {
  cv::Mat opened;
  cv::morphologyEx(binary, opened, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
  return cv::countNonZero(skeletonize(opened));
}

namespace {

std::vector<cv::Point> to_mask(const Polygon& p, const MaskGeom& g) {
  const double rx = g.img_width / kPxPerFt * kMaskPxPerFt, ry = rx * g.y_aspect;
  std::vector<cv::Point> pts;
  pts.reserve(p.pts.size());
  for (const auto& q : p.pts) {
    // np.round: half to even (the default FE_TONEAREST rounding mode)
    pts.emplace_back(static_cast<int>(std::nearbyint(q.x * rx)), static_cast<int>(std::nearbyint(q.y * ry)));
  }
  return pts;
}

cv::Mat rasterize_rings(const std::vector<std::vector<cv::Point>>& rings, const MaskGeom& g) {
  if (rings.empty()) return {};
  cv::Rect box = cv::boundingRect(rings[0]);
  for (size_t i = 1; i < rings.size(); ++i) box |= cv::boundingRect(rings[i]);
  // Margin so the outline isn't clipped; the frame's own edges clip like the full-frame mask did
  constexpr int kMargin = 2;
  const int frame_w = static_cast<int>(std::lround(g.img_width / kPxPerFt * kMaskPxPerFt));
  const int frame_h = g.img_height > 0 ? static_cast<int>(std::lround(g.img_height / kPxPerFt * kMaskPxPerFt))
                                       : std::numeric_limits<int>::max();
  const int x0 = std::max(0, box.x - kMargin), y0 = std::max(0, box.y - kMargin);
  const int x1 = std::min(frame_w, box.br().x + kMargin), y1 = std::min(frame_h, box.br().y + kMargin);
  if (x1 <= x0 || y1 <= y0) return {};
  cv::Mat mask = cv::Mat::zeros(y1 - y0, x1 - x0, CV_8U);
  // One ring per call: a multi-ring fillPoly is even-odd, so overlaps would turn into holes
  for (const auto& r : rings) {
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{r}, cv::Scalar(255), cv::LINE_8, 0, cv::Point(-x0, -y0));
  }
  return mask;
}

// ft^2 for area classes, skeleton length in ft for cracks, of a kMaskPxPerFt mask
double measure(const cv::Mat& mask, Kind kind) {
  if (mask.empty()) return 0;
  return kind == Kind::Length ? calculate_crack_length(mask) / kMaskPxPerFt
                              : find_contour_area(mask) / (kMaskPxPerFt * kMaskPxPerFt);
}

void convert_lt_to_block(Quantities& q, double road_area) {
  const double lt = q["L-T-H"] + q["L-T-L"] + q["L-T-M"];
  double used = 0;
  for (const char* k : {"Alligator-H", "Alligator-L", "Alligator-M", "Block-H", "Block-L", "Block-M", "Patch-H",
                        "Patch-L", "Patch-M"}) {
    used += q[k];
  }
  const double free = road_area - used;
  if (lt <= 0.22 * free) return;
  const double x = 0.78 * (lt - 0.22 * free);
  const double h = q["L-T-H"], l = q["L-T-L"], m = q["L-T-M"];
  if (m - x >= 0) {
    q["L-T-M"] = m - x;
    q["Block-H"] += x;
  } else if (l + m - x >= 0) {
    q["L-T-L"] = l - (x - m);
    q["Block-M"] += m;
    q["Block-L"] += x - m;
    q["L-T-M"] = 0;
  } else if (h + l + m - x >= 0) {
    q["L-T-H"] = h - (x - m - l);
    q["Block-H"] += x - m - l;
    q["Block-M"] += m;
    q["Block-L"] += l;
    q["L-T-M"] = 0;
    q["L-T-L"] = 0;
  }
}

}  // namespace

cv::Mat rasterize(const Polygons& polys, int cls_id, const MaskGeom& geom) {
  std::vector<std::vector<cv::Point>> rings;
  for (const auto& p : polys) {
    if (p.cls == cls_id && p.pts.size() >= 3) rings.push_back(to_mask(p, geom));
  }
  return rasterize_rings(rings, geom);
}

cv::Mat rasterize_one(const Polygon& poly, const MaskGeom& geom) {
  if (poly.pts.size() < 3) return {};
  return rasterize_rings({to_mask(poly, geom)}, geom);
}

Quantities compute(const Polygons& polys, double img_width, double nonblank_height, const Flags& flags,
                   MaskGeom geom) {
  geom.img_width = img_width;
  Quantities q;
  for (const auto& c : all_classes()) q[c.name] = measure(rasterize(polys, c.id, geom), c.kind);

  // Pothole severity counts: one per polygon, binned by that polygon's own (unrounded) area
  for (const auto& p : polys) {
    if (p.cls != kPotholeId || p.pts.size() < 3) continue;  // same validity rule as rasterize
    const double area = measure(rasterize_one(p, geom), Kind::Area);
    q[area < kPotholeMediumFt2 ? "Pothole-L" : area < kPotholeHighFt2 ? "Pothole-M" : "Pothole-H"] += 1;
  }

  const double csv_length = nonblank_height / kPxPerFt;
  const double road_area = img_width / kPxPerFt * csv_length;  // ft^2; 144 for a 12 x 12 ft frame
  if (flags.convert_LT_to_Block) convert_lt_to_block(q, road_area);
  if (flags.run_ravel_weather) {
    q["Weather-L"] = std::max(road_area - q["Weather-No"] - q["Patch-H"] - q["Patch-L"] - q["Patch-M"] - q["Ravel-H"] -
                                  q["Ravel-M"] - q["Weather-H"] - q["Weather-M"],
                              0.0);
  } else {
    for (const char* k : {"Ravel-H", "Ravel-M", "Weather-H", "Weather-L", "Weather-M"}) q[k] = 0;
  }
  if (!flags.run_pothole) {
    for (const char* k : {"Pothole", "Pothole-H", "Pothole-L", "Pothole-M"}) q[k] = 0;
  }

  Quantities out;
  for (const auto& k : csv_distress_columns()) out[k] = py_round(q.value(k, 0.0), 1);
  out["Width"] = img_width / kPxPerFt;
  out["Length"] = csv_length;
  return out;
}

std::pair<double, QString> polygon_size(const Polygon& poly, const MaskGeom& geom) {
  const Kind kind = class_get(poly.cls).kind;
  return {measure(rasterize_one(poly, geom), kind), kind == Kind::Length ? QStringLiteral("ft") : QStringLiteral("ft²")};
}

}  // namespace dr
