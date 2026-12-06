// YOLOv8/11-segmentation ONNX decode: letterbox preprocessing, box/mask-coeff
// decode, class-agnostic NMS, and mask-to-polygon extraction.
//
// There is no C++ equivalent of ultralytics.YOLO.predict(), so this
// reimplements its inference-time behavior against a plain ONNX export:
// letterbox -> session run -> per-anchor best-class+conf -> agnostic NMS ->
// mask = sigmoid(coeffs . proto), upsampled/cropped back to the original
// image -> outer contour (mimicking Results.masks.xy, which itself is
// `cv2.findContours(..., RETR_EXTERNAL)` picking the highest-point-count
// contour — see ultralytics.utils.ops.masks2segments).
//
// Exact numerical parity with the PyTorch/ultralytics pipeline is not
// achievable (different letterbox/resize/NMS-tiebreak numerics); this is an
// expected, documented source of small differences in detected
// areas/counts, not a bug to chase to zero.
#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "onnx_model.h"

struct Detection {
  int class_id = -1;
  float confidence = 0.0f;
  // Outer contour of the instance mask, in the ORIGINAL image's pixel
  // coordinates (matching r.masks.xy in the Python script, which
  // predict_model then scales by `640 / input_img_size`).
  std::vector<cv::Point2f> mask_polygon;
};

// conf_threshold/iou_threshold/input_size match predict_model()'s
// `model.predict(aug_img, conf=0.001, iou=0.8, agnostic_nms=True)` call
// (640 is ultralytics' default imgsz, matching the export in
// tools/export_yolo_to_onnx.py).
std::vector<Detection> run_yolo_seg(OnnxYoloModel& model, const cv::Mat& image,
                                     int input_size = 640, float conf_threshold = 0.001f,
                                     float iou_threshold = 0.8f);
