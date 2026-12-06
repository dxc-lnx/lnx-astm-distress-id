// Distress class model, ported from the Distress class, class-id enum,
// color/threshold tables, and mask post-processing helpers in
// image_pro_sh_v3_para.py (find_contour_area, combine_distress,
// calculate_crack_length, filter_small_regions, apply_transparent_mask[_with_centered_label]).
//
// Not ported: clean_mask() is defined in the Python file but never called
// from the executed pipeline (dead code).
#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <unordered_map>
#include <vector>

// Ids 0-17 match Alligator_H=0, Alligator_L=1, ... Pothole=17 in the Python script. 18-26 are the
// ASTM D6433 additions; no model predicts them yet. The review app's table
// (astm_review_app/src/core/classes.cpp) must stay identical.
enum DistressClass : int {
  kAlligatorH = 0,
  kAlligatorL = 1,
  kAlligatorM = 2,
  kBlockH = 3,
  kBlockL = 4,
  kBlockM = 5,
  kLTH = 6,
  kLTL = 7,
  kLTM = 8,
  kPatchH = 9,
  kPatchL = 10,
  kPatchM = 11,
  kRavelH = 12,
  kRavelM = 13,
  kWeatherH = 14,
  kWeatherM = 15,
  kWeatherNo = 16,  // only meaningful when run_ravel_weather
  kPothole = 17,    // only meaningful when run_pothole; severity is derived from area, see below
  kBleedingH = 18,
  kBleedingL = 19,
  kBleedingM = 20,
  kEdgeH = 21,
  kEdgeL = 22,
  kEdgeM = 23,
  kReflectH = 24,
  kReflectL = 25,
  kReflectM = 26,
  kNumDistressClasses = 27,
};

// Potholes are one class. The CSV reports its area plus counts by severity, where the severity of a
// pothole comes from its own area: L < 1 ft^2 <= M < 5.5 ft^2 <= H. Same values as the review app.
inline constexpr double kPotholeMediumFt2 = 1.0;
inline constexpr double kPotholeHighFt2 = 5.5;

// Port of the Distress class: a per-class accumulator (merged mask, display
// color, computed area/length, detection count).
struct Distress {
  cv::Mat mask = cv::Mat::zeros(640, 640, CV_8UC3);
  cv::Scalar color{0, 0, 0};
  double area = 0.0;
  int cnt = 0;
};

// BGR display colors, matching Alligator_H_C, Alligator_L_C, ... Pothole_C.
cv::Scalar distress_color(DistressClass cls);

// Human-readable class name for headers/labels/log messages, matching the
// Python script's string keys ('Alligator-H', 'Alligator-L', ...).
std::string distress_class_name(DistressClass cls);

// merge_area_thresholds: connected-component / contour-area filtering
// thresholds in pixels (640x640 mask space).
double merge_area_threshold(DistressClass cls);

// predict_threshold: per-class confidence gate applied on top of the
// general THRESHOLD=0.001 confidence filter.
double predict_conf_threshold(DistressClass cls);

// Port of find_contour_area(): total contour area of a (possibly 3-channel)
// mask, thresholded at 20. Returns 0 for an empty/invalid mask (the Python
// version returns None, but every call site here only ever uses the area).
double find_contour_area(const cv::Mat& mask_img);

// Port of combine_distress(mask_img, new_mask, c): rasterizes new_mask
// (polygon points in pixel space, scaled by 640/input_img_size) into a
// 640x640 canvascolor mask are then merged (bitwise-OR'd) with mask_img.
// input_img_size is threaded through explicitly rather than read from a
// Python-style mutable global, since C++ GPU worker threads share memory
// (unlike the Python version's separate worker processes).
cv::Mat combine_distress(const cv::Mat& mask_img, const std::vector<cv::Point2f>& new_mask,
                          cv::Scalar color, int input_img_size);

// Port of calculate_crack_length(): morphological open + skeletonize (via
// cv::ximgproc::thinning, matching skimage's default Zhang thinning
// algorithm) + count of skeleton pixels.
double calculate_crack_length(const cv::Mat& binary_mask);

// Port of filter_small_regions(): drops 8-connected components smaller than
// min_area from a (possibly color) mask.
cv::Mat filter_small_regions(const cv::Mat& mask_bgr, double min_area);

// Port of apply_transparent_mask().
cv::Mat apply_transparent_mask(const cv::Mat& image, const cv::Mat& mask, cv::Scalar color,
                                double transparency = 0.3);

// Port of apply_transparent_mask_with_centered_label().
cv::Mat apply_transparent_mask_with_centered_label(const cv::Mat& image, const cv::Mat& mask,
                                                    cv::Scalar color, const std::string& class_name,
                                                    double transparency = 0.3,
                                                    double label_bg_alpha = 0.3,
                                                    double font_scale = 0.5);
