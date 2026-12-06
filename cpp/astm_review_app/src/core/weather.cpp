#include "core/weather.h"

#include "core/classes.h"
#include "core/geometry.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace dr {

namespace {

constexpr double kFillPxPerUnit = 1024;  // raster resolution: px per normalized unit (image width)
constexpr double kMinPieceArea = 4;     // px^2; smaller fill pieces are dropped
constexpr double kSnapPx = 1.5;         // outline points this close to the extent edge go onto it
// The unlabeled area of a frame with weathering counts as a level (Weather-L) from this share of the
// extent up; below it the gaps between polygons are ignored. Unlabeled pieces under the piece share are
// dropped.
constexpr double kMinUnlabeledFrac = 0.01;
constexpr double kMinUnlabeledPieceFrac = 0.001;

int class_named(const char* name) { return class_id_by_name(QString::fromLatin1(name)); }

double ring_area(const Points& pts) {
  double a = 0;
  for (size_t i = 0; i < pts.size(); ++i) {
    const auto& p = pts[i];
    const auto& q = pts[(i + 1) % pts.size()];
    a += p.x * q.y - q.x * p.y;
  }
  return std::abs(a) / 2;
}

}  // namespace

bool is_weather(int cls) {
  static const int h = class_named("Weather-H"), m = class_named("Weather-M"), no = class_named("Weather-No");
  return cls == h || cls == m || cls == no;
}

bool excludes_weather(int cls) {
  static const int ids[] = {class_named("Patch-H"), class_named("Patch-L"), class_named("Patch-M"),
                            class_named("Ravel-H"), class_named("Ravel-M")};
  return std::find(std::begin(ids), std::end(ids), cls) != std::end(ids);
}

Polygons weather_fill(const Polygons& polys, const FrameExtent& extent, int cls, bool skip_weather, double* covered) {
  if (covered) *covered = 0;
  const double r = kFillPxPerUnit;
  const int w = std::max(1, static_cast<int>(std::lround(extent.mx * r)));
  const int y0 = std::max(0, static_cast<int>(std::lround(extent.y0 * r)));
  const int y1 = static_cast<int>(std::lround(extent.y1 * r));
  if (y1 <= y0) return {};
  // One px of margin on every side so the outline isn't clipped by the mask border
  cv::Mat mask = cv::Mat::zeros(y1 + 2, w + 2, CV_8U);
  mask(cv::Rect(1, y0 + 1, w, y1 - y0)).setTo(255);
  for (const auto& p : polys) {
    if (excludes_weather(p.cls) || (skip_weather && is_weather(p.cls))) fill_points(mask, p.pts, r, r, {-1, -1}, 0);
  }
  if (covered) *covered = cv::countNonZero(mask) / (static_cast<double>(w) * (y1 - y0));
  // Pixel -> normalized; points on the extent's border pixels snap onto the border
  const auto to_norm = [&](cv::Point p) {
    double x = (p.x - 1) / r, y = (p.y - 1) / r;
    if (p.x - 1 <= kSnapPx) x = 0;
    if (p.x - 1 >= w - 1 - kSnapPx) x = extent.mx;
    if (p.y - 1 <= y0 + kSnapPx) y = std::max(extent.y0, 0.0);
    if (p.y - 1 >= y1 - 1 - kSnapPx) y = extent.y1;
    return cv::Point2d(x, y);
  };
  Polygons out;
  for (auto& pts : mask_to_rings(mask, 1.0, kMinPieceArea, to_norm)) {
    Polygon p;
    p.cls = cls;
    p.source = kSourceAdded;
    p.origin.reset();
    p.pts = std::move(pts);
    out.push_back(std::move(p));
  }
  return out;
}

int weather_level(int cls) {
  static const int h = class_named("Weather-H"), m = class_named("Weather-M"), no = class_named("Weather-No");
  return cls == no ? 0 : cls == kWeatherL ? 1 : cls == m ? 2 : cls == h ? 3 : -1;
}

int weather_class(int level) {
  static const int classes[] = {class_named("Weather-No"), kWeatherL, class_named("Weather-M"),
                                class_named("Weather-H")};
  return classes[std::clamp(level, 0, 3)];
}

WeatherChange apply_weather(Polygons& polys, int cls, const QString& user,
                            const std::function<FrameExtent()>& extent) {
  int lowest = 4;
  for (const auto& p : polys) {
    if (is_weather(p.cls)) lowest = std::min(lowest, weather_level(p.cls));
  }
  const bool drawn = lowest <= 3;
  WeatherChange change;
  if (!drawn && cls == kWeatherL) return change;  // nothing drawn and nothing to fill
  // The unlabeled area is level L. With Weather-No drawn and chosen nothing moves, so it isn't needed
  Polygons unlabeled;
  if (!(lowest == 0 && weather_level(cls) == 0)) {
    const FrameExtent ext = extent();
    double frac = 0;
    unlabeled = weather_fill(polys, ext, cls, true, &frac);
    if (drawn) {
      const double min_piece = kMinUnlabeledPieceFrac * ext.mx * (ext.y1 - std::max(ext.y0, 0.0));
      unlabeled.erase(std::remove_if(unlabeled.begin(), unlabeled.end(),
                                     [&](const Polygon& p) { return ring_area(p.pts) < min_piece; }),
                      unlabeled.end());
      if (frac < kMinUnlabeledFrac) unlabeled.clear();
    }
  }
  if (!unlabeled.empty()) lowest = std::min(lowest, 1);
  if (lowest > 3) return change;
  // Every level moves by the same delta, so the lowest lands on `cls`; H caps, No floors, L = no polygons
  const int delta = weather_level(cls) - lowest;
  Polygons out;
  out.reserve(polys.size() + unlabeled.size());
  for (auto& p : polys) {
    if (is_weather(p.cls)) {
      const int to = weather_class(weather_level(p.cls) + delta);
      if (to == kWeatherL) {
        change.removed = true;
        continue;
      }
      if (to != p.cls) {
        p.cls = to;
        p.user = user;
        change.reclassified = true;
      }
    }
    out.push_back(std::move(p));
  }
  if (const int to = weather_class(1 + delta); to != kWeatherL) {
    for (auto& p : unlabeled) {
      p.cls = to;
      p.user = user;
      out.push_back(std::move(p));
      change.filled = true;
    }
  }
  polys = std::move(out);
  return change;
}

}  // namespace dr
