#include "distress.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <opencv2/ximgproc.hpp>
#include <stdexcept>

namespace {

// Index = DistressClass. BGR, matching *_C in the Python script.
const std::array<cv::Scalar, kNumDistressClasses> kColors = {{
    {255, 0, 255},    // Alligator-H
    {114, 128, 250},  // Alligator-L
    {0, 0, 250},      // Alligator-M
    {45, 171, 205},   // Block-H
    {220, 245, 245},  // Block-L
    {0, 255, 255},    // Block-M
    {0, 165, 255},    // L-T-H
    {170, 252, 83},   // L-T-L
    {0, 255, 0},      // L-T-M
    {128, 0, 0},      // Patch-H
    {255, 181, 77},   // Patch-L
    {255, 0, 0},      // Patch-M
    {0, 63, 123},      // Ravel-H
    {129, 166, 196},  // Ravel-M
    {110, 255, 110},  // Weather-H
    {184, 205, 239},  // Weather-M
    {0, 200, 200},    // Weather-No
    {0, 0, 200},      // Pothole
    {128, 128, 0},    // Bleeding-H
    {238, 238, 175},  // Bleeding-L
    {209, 206, 0},    // Bleeding-M
    {147, 20, 255},   // Edge-H
    {203, 192, 255},  // Edge-L
    {180, 105, 255},  // Edge-M
    {130, 0, 75},     // Reflect-H
    {221, 160, 221},  // Reflect-L
    {211, 0, 148},    // Reflect-M
}};

const std::array<const char*, kNumDistressClasses> kNames = {
    "Alligator-H", "Alligator-L", "Alligator-M", "Block-H",  "Block-L",   "Block-M",
    "L-T-H",       "L-T-L",       "L-T-M",       "Patch-H",  "Patch-L",   "Patch-M",
    "Ravel-H",     "Ravel-M",     "Weather-H",   "Weather-M", "Weather-No", "Pothole",
    "Bleeding-H",  "Bleeding-L",  "Bleeding-M",  "Edge-H",    "Edge-L",     "Edge-M",
    "Reflect-H",   "Reflect-L",   "Reflect-M",
};
static_assert(kNumDistressClasses == 27, "update kColors, kNames and the threshold tables");

const std::array<double, kNumDistressClasses> kMergeAreaThresholds = {
    676, 208, 1352,   // Alligator H/L/M
    11378, 11378, 11378,  // Block H/L/M
    208, 208, 208,    // L-T H/L/M
    208, 208, 208,    // Patch H/L/M
    208, 208,         // Ravel H/M
    416, 4096,        // Weather H/M
    676,              // Weather-No
    208,              // Pothole
    676, 676, 676,    // Bleeding H/L/M
    208, 208, 208,    // Edge H/L/M
    208, 208, 208,    // Reflect H/L/M
};

const std::array<double, kNumDistressClasses> kPredictConfThresholds = {
    0.1, 0.1, 0.01,   // Alligator H/L/M
    0.1, 0.1, 0.1,    // Block H/L/M
    0.2, 0.2, 0.2,    // L-T H/L/M
    0.01, 0.2, 0.3,   // Patch H/L/M
    0.01, 0.01,       // Ravel H/M
    0.01, 0.01,       // Weather H/M
    0.01,             // Weather-No
    0.01,             // Pothole
    0.1, 0.1, 0.1,    // Bleeding H/L/M
    0.2, 0.2, 0.2,    // Edge H/L/M
    0.2, 0.2, 0.2,    // Reflect H/L/M
};

}  // namespace

cv::Scalar distress_color(DistressClass cls) { return kColors.at(cls); }
std::string distress_class_name(DistressClass cls) { return kNames.at(cls); }
double merge_area_threshold(DistressClass cls) { return kMergeAreaThresholds.at(cls); }
double predict_conf_threshold(DistressClass cls) { return kPredictConfThresholds.at(cls); }

double find_contour_area(const cv::Mat& mask_img) {
  if (mask_img.empty()) return 0.0;

  cv::Mat gray;
  if (mask_img.channels() == 3) {
    cv::cvtColor(mask_img, gray, cv::COLOR_BGR2GRAY);
  } else {
    gray = mask_img;
  }

  cv::Mat thresh;
  cv::threshold(gray, thresh, 20, 255, cv::THRESH_BINARY);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(thresh, contours, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

  double area = 0.0;
  for (auto& c : contours) area += cv::contourArea(c);
  return area;
}

cv::Mat combine_distress(const cv::Mat& mask_img, const std::vector<cv::Point2f>& new_mask,
                          cv::Scalar color, int input_img_size) {
  double scale_factor = 640.0 / input_img_size;

  std::vector<cv::Point> resized;
  resized.reserve(new_mask.size());
  for (auto& p : new_mask) {
    resized.emplace_back(static_cast<int>(std::lround(p.x * scale_factor)),
                          static_cast<int>(std::lround(p.y * scale_factor)));
  }

  cv::Mat temp = cv::Mat::zeros(640, 640, CV_8UC3);
  if (!resized.empty()) {
    std::vector<std::vector<cv::Point>> polys = {resized};
    cv::fillPoly(temp, polys, color);
  }

  cv::Mat result;
  cv::bitwise_or(mask_img, temp, result);
  return result;
}

double calculate_crack_length(const cv::Mat& binary_mask) {
  cv::Mat opened;
  cv::Mat kernel = cv::Mat::ones(3, 3, CV_8U);
  cv::morphologyEx(binary_mask, opened, cv::MORPH_OPEN, kernel);

  cv::Mat skeleton;
  cv::ximgproc::thinning(opened, skeleton, cv::ximgproc::THINNING_ZHANGSUEN);

  return static_cast<double>(cv::countNonZero(skeleton));
}

cv::Mat filter_small_regions(const cv::Mat& mask_bgr, double min_area) {
  if (mask_bgr.empty()) return mask_bgr;

  cv::Mat gray;
  cv::cvtColor(mask_bgr, gray, cv::COLOR_BGR2GRAY);
  cv::Mat bin_mask;
  cv::threshold(gray, bin_mask, 1, 255, cv::THRESH_BINARY);

  cv::Mat labels, stats, centroids;
  int num = cv::connectedComponentsWithStats(bin_mask, labels, stats, centroids, 8);
  if (num <= 1) return cv::Mat::zeros(mask_bgr.size(), mask_bgr.type());

  cv::Mat keep = cv::Mat::zeros(bin_mask.size(), CV_8U);
  for (int comp_id = 1; comp_id < num; ++comp_id) {
    if (stats.at<int>(comp_id, cv::CC_STAT_AREA) >= min_area) {
      keep.setTo(255, labels == comp_id);
    }
  }

  cv::Mat result;
  cv::bitwise_and(mask_bgr, mask_bgr, result, keep);
  return result;
}

cv::Mat apply_transparent_mask(const cv::Mat& image, const cv::Mat& mask_in, cv::Scalar color,
                                double transparency) {
  cv::Mat mask = mask_in;
  if (mask.channels() == 3) cv::cvtColor(mask, mask, cv::COLOR_BGR2GRAY);
  cv::Mat bin_mask;
  cv::threshold(mask, bin_mask, 0, 255, cv::THRESH_BINARY);

  cv::Mat color_mask(image.size(), image.type(), color);
  cv::Mat blended;
  cv::addWeighted(color_mask, transparency, image, 1.0 - transparency, 0.0, blended);

  cv::Mat result = image.clone();
  blended.copyTo(result, bin_mask);
  return result;
}

cv::Mat apply_transparent_mask_with_centered_label(const cv::Mat& image, const cv::Mat& mask_in,
                                                    cv::Scalar color, const std::string& class_name,
                                                    double transparency, double label_bg_alpha,
                                                    double font_scale) {
  cv::Mat mask = mask_in;
  if (mask.channels() == 3) cv::cvtColor(mask, mask, cv::COLOR_BGR2GRAY);
  cv::Mat bin_mask;
  cv::threshold(mask, bin_mask, 0, 255, cv::THRESH_BINARY);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(bin_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  cv::Mat color_mask(image.size(), image.type(), color);
  cv::Mat blended;
  cv::addWeighted(color_mask, transparency, image, 1.0 - transparency, 0.0, blended);
  cv::Mat result = image.clone();
  blended.copyTo(result, bin_mask);

  const int font = cv::FONT_HERSHEY_SIMPLEX;
  const int thickness = 1;
  const cv::Scalar text_color(255, 255, 255);
  const cv::Scalar bg_color(0, 0, 0);

  for (auto& cnt : contours) {
    if (cv::contourArea(cnt) <= 100) continue;

    cv::Moments M = cv::moments(cnt);
    if (M.m00 == 0) continue;
    int cX = static_cast<int>(M.m10 / M.m00);
    int cY = static_cast<int>(M.m01 / M.m00);

    int baseline = 0;
    cv::Size text_size = cv::getTextSize(class_name, font, font_scale, thickness, &baseline);
    int text_width = text_size.width;
    int text_height = text_size.height;

    int text_x = cX - text_width / 2;
    int text_y = cY + text_height / 2;
    text_x = std::max(0, std::min(text_x, image.cols - text_width));
    text_y = std::max(text_height, std::min(text_y, image.rows));

    int x1 = text_x - 2, y1 = text_y - text_height - 2;
    int x2 = text_x + text_width + 2, y2 = text_y + 2;

    cv::Mat overlay = result.clone();
    cv::rectangle(overlay, cv::Point(x1, y1), cv::Point(x2, y2), bg_color, -1);
    cv::addWeighted(overlay, label_bg_alpha, result, 1.0 - label_bg_alpha, 0.0, result);
    cv::putText(result, class_name, cv::Point(text_x, text_y), font, font_scale, text_color,
                thickness);
  }

  return result;
}
