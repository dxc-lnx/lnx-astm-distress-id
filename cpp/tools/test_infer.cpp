// Ad-hoc manual test harness (not part of the CMake build): loads one
// exported ONNX model and runs run_yolo_seg() on a real image to sanity
// check the ONNX Runtime integration + decode pipeline end-to-end.
#include <iostream>
#include <opencv2/imgcodecs.hpp>

#include "distress.h"
#include "inference/onnx_model.h"
#include "inference/tta.h"
#include "inference/yolo_seg_decode.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: test_infer <model.onnx> <image.jpg> [device=cpu|cuda:0]\n";
    return 1;
  }
  std::string model_path = argv[1];
  std::string image_path = argv[2];
  std::string device = argc >= 4 ? argv[3] : "cpu";

  cv::Mat img = cv::imread(image_path);
  if (img.empty()) {
    std::cerr << "could not read image: " << image_path << "\n";
    return 1;
  }
  std::cout << "image size: " << img.cols << "x" << img.rows << "\n";

  OnnxYoloModel model(model_path, device);
  std::cout << "model loaded OK on " << device << "\n";

  // Exercise all four TTA variants, same as predict_model()'s
  // tta_augmentations_cv2() loop -- this is what actually triggered the
  // "!fixedSize()" crash (see to_chw_float's fix), not a single plain call.
  for (auto& aug : tta_augmentations_cv2(img)) {
    std::cout << "-- aug: " << aug.type << " (" << aug.image.cols << "x" << aug.image.rows << ") --\n";
    auto detections = run_yolo_seg(model, aug.image, 640, 0.001f, 0.8f);
    std::cout << "detections: " << detections.size() << "\n";
    for (auto& d : detections) {
      std::string name = (d.class_id >= 0 && d.class_id < kNumDistressClasses)
                              ? distress_class_name(static_cast<DistressClass>(d.class_id))
                              : ("class_" + std::to_string(d.class_id));
      std::cout << "  " << name << " conf=" << d.confidence << " poly_pts=" << d.mask_polygon.size()
                 << "\n";
    }
  }
  return 0;
}
