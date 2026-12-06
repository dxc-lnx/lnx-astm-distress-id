#include "yolo_seg_decode.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace {

constexpr int kMaskCoeffCount = 32;

struct LetterboxResult {
  cv::Mat image;  // input_size x input_size, BGR
  float scale;
  int pad_x, pad_y;
  int new_w, new_h;  // resized (pre-pad) dimensions
};

LetterboxResult letterbox(const cv::Mat& img, int input_size) {
  int h = img.rows;
  int w = img.cols;
  float scale = std::min(static_cast<float>(input_size) / h, static_cast<float>(input_size) / w);
  int new_w = static_cast<int>(std::round(w * scale));
  int new_h = static_cast<int>(std::round(h * scale));

  cv::Mat resized;
  cv::resize(img, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

  int pad_w = input_size - new_w;
  int pad_h = input_size - new_h;
  int pad_left = pad_w / 2;
  int pad_top = pad_h / 2;
  int pad_right = pad_w - pad_left;
  int pad_bottom = pad_h - pad_top;

  LetterboxResult result;
  cv::copyMakeBorder(resized, result.image, pad_top, pad_bottom, pad_left, pad_right,
                      cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
  result.scale = scale;
  result.pad_x = pad_left;
  result.pad_y = pad_top;
  result.new_w = new_w;
  result.new_h = new_h;
  return result;
}

std::vector<float> to_chw_float(const cv::Mat& bgr_img) {
  cv::Mat rgb;
  cv::cvtColor(bgr_img, rgb, cv::COLOR_BGR2RGB);
  rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

  int h = rgb.rows;
  int w = rgb.cols;

  // split() into normally-allocated (non-fixed-size) Mats, then copy out —
  // pre-constructing Mats that wrap chw's raw buffer and handing them to
  // split() as the destination risks OpenCV trying to reallocate/release
  // memory it doesn't own (cv::Exception: "!fixedSize()" in Mat::release).
  std::vector<cv::Mat> channels;
  cv::split(rgb, channels);

  std::vector<float> chw(static_cast<size_t>(3) * h * w);
  for (int c = 0; c < 3; ++c) {
    cv::Mat ch = channels[c];
    if (!ch.isContinuous()) ch = ch.clone();
    std::memcpy(chw.data() + static_cast<size_t>(c) * h * w, ch.ptr<float>(0),
                static_cast<size_t>(h) * w * sizeof(float));
  }
  return chw;
}

struct Candidate {
  cv::Rect2f box;  // xyxy-derived (x, y, width, height), letterbox (input_size) pixel space
  int class_id = -1;
  float conf = 0.0f;
  std::array<float, kMaskCoeffCount> mask_coeffs{};
};

// Decodes the raw [1, 4+nc+32, N] box/cls/mask-coeff tensor into
// above-threshold candidates. Ultralytics' ONNX export applies sigmoid to
// class scores as part of the graph, so box values at channel >= 4 are
// already confidences in [0,1] — no extra sigmoid needed here.
std::vector<Candidate> decode_candidates(const OnnxYoloModel::RawOutput& out, float conf_threshold) {
  if (out.box_shape.size() != 3) {
    throw std::runtime_error("Expected a rank-3 YOLO-seg box output [1, 4+nc+32, N]");
  }
  int64_t C = out.box_shape[1];
  int64_t N = out.box_shape[2];
  int nc = static_cast<int>(C - 4 - kMaskCoeffCount);
  if (nc <= 0) throw std::runtime_error("YOLO-seg box output channel count is too small for 4+nc+32");

  std::vector<Candidate> candidates;
  candidates.reserve(static_cast<size_t>(N) / 8 + 1);

  const float* box = out.box.data();
  for (int64_t n = 0; n < N; ++n) {
    float cx = box[0 * N + n];
    float cy = box[1 * N + n];
    float w = box[2 * N + n];
    float h = box[3 * N + n];

    int best_class = -1;
    float best_conf = 0.0f;
    for (int k = 0; k < nc; ++k) {
      float s = box[(4 + k) * N + n];
      if (s > best_conf) {
        best_conf = s;
        best_class = k;
      }
    }
    if (best_class < 0 || best_conf < conf_threshold) continue;

    Candidate c;
    c.box = cv::Rect2f(cx - w / 2.0f, cy - h / 2.0f, w, h);
    c.class_id = best_class;
    c.conf = best_conf;
    for (int m = 0; m < kMaskCoeffCount; ++m) c.mask_coeffs[m] = box[(4 + nc + m) * N + n];
    candidates.push_back(c);
  }
  return candidates;
}

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
  float inter = (a & b).area();
  float uni = a.area() + b.area() - inter;
  return uni > 0.0f ? inter / uni : 0.0f;
}

// Class-agnostic greedy NMS, matching model.predict(..., agnostic_nms=True).
std::vector<int> nms_agnostic(const std::vector<Candidate>& candidates, float iou_threshold) {
  std::vector<int> order(candidates.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return candidates[a].conf > candidates[b].conf; });

  std::vector<bool> suppressed(candidates.size(), false);
  std::vector<int> keep;
  for (size_t oi = 0; oi < order.size(); ++oi) {
    int i = order[oi];
    if (suppressed[i]) continue;
    keep.push_back(i);
    for (size_t oj = oi + 1; oj < order.size(); ++oj) {
      int j = order[oj];
      if (suppressed[j]) continue;
      if (iou(candidates[i].box, candidates[j].box) > iou_threshold) suppressed[j] = true;
    }
  }
  return keep;
}

cv::Mat decode_instance_mask(const std::vector<float>& proto, const std::vector<int64_t>& proto_shape,
                              const std::array<float, kMaskCoeffCount>& coeffs, int input_size,
                              const LetterboxResult& lb, int orig_w, int orig_h) {
  int mc = static_cast<int>(proto_shape[1]);
  int mh = static_cast<int>(proto_shape[2]);
  int mw = static_cast<int>(proto_shape[3]);

  cv::Mat mask_low = cv::Mat::zeros(mh, mw, CV_32F);
  for (int m = 0; m < mc && m < kMaskCoeffCount; ++m) {
    float coeff = coeffs[m];
    if (coeff == 0.0f) continue;
    const float* proto_channel = proto.data() + static_cast<size_t>(m) * mh * mw;
    for (int y = 0; y < mh; ++y) {
      float* row = mask_low.ptr<float>(y);
      const float* prow = proto_channel + static_cast<size_t>(y) * mw;
      for (int x = 0; x < mw; ++x) row[x] += coeff * prow[x];
    }
  }

  cv::Mat mask_sigmoid;
  cv::exp(-mask_low, mask_sigmoid);
  mask_sigmoid = 1.0 / (1.0 + mask_sigmoid);

  cv::Mat mask_full;
  cv::resize(mask_sigmoid, mask_full, cv::Size(input_size, input_size), 0, 0, cv::INTER_LINEAR);

  cv::Rect valid_rect(lb.pad_x, lb.pad_y, lb.new_w, lb.new_h);
  valid_rect &= cv::Rect(0, 0, mask_full.cols, mask_full.rows);
  cv::Mat mask_cropped = mask_full(valid_rect);

  cv::Mat mask_orig;
  cv::resize(mask_cropped, mask_orig, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_LINEAR);

  cv::Mat mask_bin;
  cv::threshold(mask_orig, mask_bin, 0.5, 255, cv::THRESH_BINARY);
  mask_bin.convertTo(mask_bin, CV_8U);
  return mask_bin;
}

// Mirrors ultralytics.utils.ops.masks2segments(strategy='largest'): the
// outer contour with the most points, not necessarily the largest area.
std::vector<cv::Point2f> mask_to_polygon(const cv::Mat& mask_bin) {
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(mask_bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  if (contours.empty()) return {};

  size_t best = 0;
  for (size_t i = 1; i < contours.size(); ++i) {
    if (contours[i].size() > contours[best].size()) best = i;
  }

  std::vector<cv::Point2f> poly;
  poly.reserve(contours[best].size());
  for (auto& p : contours[best]) poly.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
  return poly;
}

}  // namespace

std::vector<Detection> run_yolo_seg(OnnxYoloModel& model, const cv::Mat& image, int input_size,
                                     float conf_threshold, float iou_threshold) {
  int orig_w = image.cols;
  int orig_h = image.rows;

  LetterboxResult lb = letterbox(image, input_size);
  std::vector<float> chw = to_chw_float(lb.image);
  OnnxYoloModel::RawOutput raw = model.run(chw, input_size, input_size);

  std::vector<Candidate> candidates = decode_candidates(raw, conf_threshold);
  std::vector<int> keep = nms_agnostic(candidates, iou_threshold);

  std::vector<Detection> detections;
  detections.reserve(keep.size());
  for (int idx : keep) {
    const Candidate& c = candidates[idx];
    cv::Mat mask_bin = decode_instance_mask(raw.proto, raw.proto_shape, c.mask_coeffs, input_size, lb,
                                             orig_w, orig_h);
    std::vector<cv::Point2f> polygon = mask_to_polygon(mask_bin);
    if (polygon.empty()) continue;

    Detection d;
    d.class_id = c.class_id;
    d.confidence = c.conf;
    d.mask_polygon = std::move(polygon);
    detections.push_back(std::move(d));
  }
  return detections;
}
