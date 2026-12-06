// Bulk weathering: set one severity on a frame, filling the frame (minus patching and raveling) when
// it has no weathering yet.
#pragma once

#include "core/label_io.h"

#include <QString>

#include <functional>

namespace dr {

constexpr int kWeatherL = -1;  // Weather-L has no class: it is the leftover area, so "set to L" removes weathering

bool is_weather(int cls);       // Weather-H / Weather-M / Weather-No
bool excludes_weather(int cls);  // Patch-* / Ravel-*: never covered by a weathering fill

// Normalized label-space area to fill: x in [0, mx], y in [y0, y1].
struct FrameExtent {
  double mx = 1, y0 = 0, y1 = 1;
};

// Polygons of class `cls` covering the extent minus every Patch-* and Ravel-* polygon (and, with
// skip_weather, every weathering polygon), one per connected region. YOLO-seg polygons have no holes, so
// each hole is joined to the outer ring by a zero-width bridge (keyhole): in from the ring, around the hole,
// back out the same way. `covered` receives the filled share of the extent (0..1).
Polygons weather_fill(const Polygons& polys, const FrameExtent& extent, int cls, bool skip_weather = false,
                      double* covered = nullptr);

// What apply_weather did to a frame; one frame can be both reclassified and filled.
struct WeatherChange {
  bool reclassified = false;  // a weathering polygon changed class
  bool removed = false;       // a weathering polygon landed on L and was deleted
  bool filled = false;        // the unlabeled area got polygons
  bool changed() const { return reclassified || removed || filled; }
};

// Severity ladder: Weather-No 0 < Weather-L 1 (kWeatherL, no polygons) < Weather-M 2 < Weather-H 3.
int weather_level(int cls);    // -1 for non-weathering classes
int weather_class(int level);  // clamped to 0..3; 1 gives kWeatherL

// Set the frame's weathering to `cls` (Weather-H/M/No or kWeatherL). The lowest level in the frame becomes
// `cls` and every level moves by the same delta, capped at Weather-H and floored at Weather-No. The
// unlabeled area (the extent minus weathering, patching and raveling) is level L when it is at least 1 % of
// the extent, or when nothing is drawn: it is filled via weather_fill unless it stays L. Drawn weathering
// keeps its shapes and order; a level that lands on L is removed. `extent` may decode the image; it is not
// called when the unlabeled area cannot matter.
WeatherChange apply_weather(Polygons& polys, int cls, const QString& user, const std::function<FrameExtent()>& extent);

}  // namespace dr
