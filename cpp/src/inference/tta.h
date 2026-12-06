// Test-time augmentation, ported from tta_augmentations_cv2 and
// reverse_mask_polygon in image_pro_sh_v3_para.py.
#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

struct TtaAugmentation {
  std::string type;  // "original" | "vflip" | "brighten" | "scale95"
  cv::Mat image;
};

std::vector<TtaAugmentation> tta_augmentations_cv2(const cv::Mat& image);

// Reverses a detected mask polygon's coordinates back into the un-augmented
// frame, in place.
//
// NOTE (ported as-is, not fixed): the "vflip" branch does
// `y = 1.0 - y`, which only makes sense for polygon coordinates normalized
// to [0,1]. The caller (predict_model) instead works with polygons in
// pixel space (it later does `scale_factor = 640 / input_img_size` on the
// same coordinates). This mismatch exists in the Python source too — see
// image_pro_sh_v3_para.py's reverse_mask_polygon/combine_distress. Per the
// port's "preserve quirks" policy this arithmetic is kept exactly as written.
void reverse_mask_polygon(std::vector<cv::Point2f>& polygon, const std::string& aug_type);
