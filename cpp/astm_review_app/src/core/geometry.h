// Raster polygon geometry shared by the bulk edits (weathering fill, patch clean): normalized polygons
// are drawn into a CV_8U mask, combined there, and traced back into hole-free polygons.
#pragma once

#include "core/label_io.h"

#include <opencv2/core.hpp>

#include <functional>
#include <vector>

namespace dr {

// Fill normalized points into `mask` with `value`: pixel = (x * sx, y * sy) - origin.
void fill_points(cv::Mat& mask, const Points& pts, double sx, double sy, cv::Point origin, uchar value);

// Outer rings of a CV_8U mask, simplified with approxPolyDP(eps_px); rings and holes smaller than
// min_area_px are dropped. YOLO-seg polygons have no holes, so each hole is joined to its ring by a
// zero-width bridge (keyhole): in from the ring, around the hole, back out the same way.
// to_norm maps a mask pixel to label space.
std::vector<Points> mask_to_rings(const cv::Mat& mask, double eps_px, double min_area_px,
                                  const std::function<cv::Point2d(cv::Point)>& to_norm);

}  // namespace dr
