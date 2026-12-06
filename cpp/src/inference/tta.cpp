#include "tta.h"

#include <opencv2/imgproc.hpp>

std::vector<TtaAugmentation> tta_augmentations_cv2(const cv::Mat& image) {
  std::vector<TtaAugmentation> aug_list;
  aug_list.push_back({"original", image.clone()});

  cv::Mat vflip;
  cv::flip(image, vflip, 0);
  aug_list.push_back({"vflip", vflip});

  cv::Mat bright_img;
  cv::convertScaleAbs(image, bright_img, 1.0, 25);
  aug_list.push_back({"brighten", bright_img});

  int h = image.rows;
  int w = image.cols;
  int new_h = static_cast<int>(h * 0.95);
  int new_w = static_cast<int>(w * 0.95);
  cv::Mat scaled;
  cv::resize(image, scaled, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
  cv::Mat padded = cv::Mat::zeros(image.size(), image.type());
  scaled.copyTo(padded(cv::Rect(0, 0, new_w, new_h)));
  aug_list.push_back({"scale95", padded});

  return aug_list;
}

void reverse_mask_polygon(std::vector<cv::Point2f>& polygon, const std::string& aug_type) {
  if (aug_type == "vflip") {
    for (auto& p : polygon) p.y = 1.0f - p.y;
  } else if (aug_type == "scale95") {
    const float scale = 0.95f;
    for (auto& p : polygon) {
      p.x /= scale;
      p.y /= scale;
    }
  }
}
