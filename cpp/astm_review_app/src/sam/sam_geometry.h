// SAM helpers that need no model: which image region to encode, and mask -> polygon.
// Port of choose_crop / crop_contains / mask_to_polygon in review_app/sam_backend.py.
#pragma once

#include "core/label_io.h"

#include <opencv2/core.hpp>

#include <optional>

namespace dr {

// SAM box prompt: the box is sent as its two corners with these point labels
constexpr int kSamBoxTopLeft = 2;
constexpr int kSamBoxBottomRight = 3;

struct Crop {
  int x = 0, y = 0, w = 0, h = 0;
  bool operator==(const Crop& o) const { return x == o.x && y == o.y && w == o.w && h == o.h; }
  bool operator!=(const Crop& o) const { return !(*this == o); }
};

// Image region to encode: the visible part of the image (vx, vy, vw, vh), always containing every
// point (+ margin), at least min_side and at most max_side per axis where possible.
// SAM resizes its input to 1024 px, so encoding just the viewed region (instead of a whole
// 1200 x 12000 stitched frame) keeps thin cracks resolvable.
Crop choose_crop(int img_w, int img_h, const cv::Rect2d& visible, const Points& points, double min_side = 512,
                 double max_side = 2048);

bool crop_contains(const Crop& crop, const Points& points);

// Largest outer contour of a 0/1 (or 0/255) CV_8U mask as pixel points (+ offset). Empty if the
// mask is empty or collapses to fewer than 3 points.
std::optional<Points> mask_to_polygon(const cv::Mat& mask, cv::Point2d offset = {0, 0}, double simplify_px = 1.5);

// Outline detail, 1 = Rough ... 5 = Fine. Same table as SAM_DETAIL in review_app/sam_backend.py.
constexpr int kDefaultSamDetail = 3;
struct SamDetail {
  int close_px;       // morphological closing radius (image px): fills notches and small gaps
  double epsilon_px;  // approxPolyDP tolerance
};
SamDetail sam_detail(int level);

// SAM mask as it will be saved: only the largest region, holes filled (YOLO-seg polygons have none),
// and closed with an elliptical kernel of radius close_px. No opening step, so thin cracks survive.
// Returns a 0/1 CV_8U mask.
cv::Mat clean_sam_mask(const cv::Mat& mask, int close_px);

struct SamShape {
  std::optional<Points> polygon;  // image px (+ offset)
  cv::Mat mask;                   // cleaned 0/1 mask, for the preview
};
// Polygon for a SAM mask at a detail level. If the level's simplification collapses the outline,
// finer levels' tolerances are tried.
SamShape sam_polygon(const cv::Mat& mask, cv::Point2d offset, int level);

struct SamShapes {
  std::vector<Points> polygons;  // image px (+ offset), one per piece
  cv::Mat mask;                  // cleaned 0/1 mask clipped to the region, for the preview
  cv::Point2d mask_offset{};     // image px of mask(0, 0) when it is not the crop's (sam_edit_polygons)
};
// SAM Region: the mask clipped to `region` (image px polygon) with EVERY piece kept. Holes are filled
// and pieces closed at the level's close_px, clipped to the region again, and pieces smaller than
// min_area_px dropped. Each piece is outlined at the level's tolerance (finer if it collapses).
SamShapes sam_region_polygons(const cv::Mat& mask, cv::Point2d offset, int level, const Points& region,
                              double min_area_px = 30);

// To SAM: one click's SAM mask (crop-size 0/1, `offset` = crop origin in image px), added to or cut out of
// the seed.
struct SamEdit {
  cv::Mat mask;
  cv::Point2d offset;
  bool add = true;
};
// To SAM: `seed` polygons (image px) edited by SAM masks in order: + masks are added, - masks cut out.
// Each SAM mask is cleaned at the level's close_px (the seed is not), holes are filled, and every piece
// of at least min_area_px is outlined at the level's tolerance (finer if it collapses). The preview mask
// starts at mask_offset.
SamShapes sam_edit_polygons(const std::vector<Points>& seed, const std::vector<SamEdit>& edits, int level,
                            double min_area_px = 30);

}  // namespace dr
