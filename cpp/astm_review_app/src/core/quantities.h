// Distress quantity computation, mirrored from predict_v5_merge.py via review_app/quantities.py:
// find_contour_area, calculate_crack_length (skimage skeletonize), detect_nonblank_height, the
// area/length block at the end of predict_model() (incl. convert_LT_to_Block and Weather-L), and
// the CSV row assembly in predict_all_imgs().
//
// Deliberate differences from the pipeline:
// - each class is rasterized as a binary mask, so reviewer-drawn Patch-H polygons are counted (the
//   pipeline's gray threshold at 20 always drops Patch-H's color);
// - find_contour_area subtracts holes (the pipeline adds them), so keyhole polygons around a patch or
//   ravel measure correctly;
// - masks keep the 640-px-per-12-ft resolution and grow with the frame instead of being a fixed 640 x 640,
//   and the frame area is width x length instead of 144 ft^2, so stitched or wide frames measure fully.
#pragma once

#include "core/label_io.h"

#include <QMap>
#include <QString>

#include <opencv2/core.hpp>

namespace dr {

constexpr int kMaskSize = 640;  // the pipeline works on 640x640 masks of a 12 x 12 ft frame
constexpr int kPxPerFt = 100;   // 100 image pixels per foot (road is 12 ft = 1200 px wide)
constexpr double kMaskPxPerFt = kMaskSize / 12.0;  // mask resolution, kept for any frame size

struct Flags {
  // Defaults match predict_v5_merge.sh, except run_pothole: on, so potholes a reviewer draws are counted
  bool run_ravel_weather = true;
  bool run_pothole = true;
  bool convert_LT_to_Block = true;
};

// Per-class quantities keyed by CSV column name, plus "Width" and "Length". "Pothole" is an area; Pothole-H/L/M are counts by area.
using Quantities = QMap<QString, double>;

// Port of detect_nonblank_height(): (width, height of rows that aren't pure black).
std::pair<int, int> detect_nonblank_height(const cv::Mat& gray_or_bgr);

// (first, last) row that isn't pure black; (0, h-1) if the whole image is black.
std::pair<int, int> nonblank_rows(const cv::Mat& gray_or_bgr);

double find_contour_area(const cv::Mat& binary);

// skimage.morphology.skeletonize (2-D, Zhang-Suen variant with skimage's lookup table) of a 0/1 or
// 0/255 mask; returns a 0/1 CV_8U mask of the same size.
cv::Mat skeletonize(const cv::Mat& binary);

// MORPH_OPEN 3x3 + skeleton pixel count, like the pipeline's calculate_crack_length().
int calculate_crack_length(const cv::Mat& binary);

// How a frame's normalized labels map onto the mask: x * width_ft * kMaskPxPerFt, and y the same
// times y_aspect (sy / sx: 1 when y is normalized by the width, h / w when by the height). Rows at
// or below img_height (image px; 0 = unknown) are clipped like the image's own edge.
struct MaskGeom {
  double img_width = 1200;
  double y_aspect = 1.0;
  double img_height = 0;
};

// Binary mask of all polygons of one class (rounded half to even like np.round), cropped to their
// bounding box plus a 2 px margin and clipped to the frame; empty if there is nothing to draw. A
// 1200 px wide frame gets the pipeline's 640 px across.
cv::Mat rasterize(const Polygons& polys, int cls_id, const MaskGeom& geom = MaskGeom());
cv::Mat rasterize_one(const Polygon& poly, const MaskGeom& geom = MaskGeom());

// Per-class quantities for one frame, rounded like predict.csv. geom.img_width is ignored in favor
// of img_width. Area totals are bounded by the frame's road area (width x non-blank length).
Quantities compute(const Polygons& polys, double img_width, double nonblank_height, const Flags& flags = Flags(),
                   MaskGeom geom = MaskGeom());

// (value, unit) for one polygon: ft^2 for area classes (and a single pothole), skeleton length in ft for cracks.
std::pair<double, QString> polygon_size(const Polygon& poly, const MaskGeom& geom);

}  // namespace dr
