// A single exported YOLO-seg ONNX model pinned to one device ("cpu" or
// "cuda:<id>"). Mirrors the Python script's _get_cached_model()/WORKER_DEVICE:
// each GPU worker thread owns its own OnnxYoloModel instances (see predict.h),
// avoiding any need for a cross-thread model cache.
#pragma once

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <string>
#include <vector>

class OnnxYoloModel {
 public:
  // model_path: exported .onnx file (see tools/export_yolo_to_onnx.py).
  // device: "cpu" or "cuda:<id>".
  OnnxYoloModel(const std::string& model_path, const std::string& device);

  struct RawOutput {
    std::vector<float> box;          // flattened [1, 4+nc+32, num_anchors]
    std::vector<int64_t> box_shape;
    std::vector<float> proto;        // flattened [1, 32, mh, mw]
    std::vector<int64_t> proto_shape;
  };

  // input_chw: preprocessed float32 CHW tensor (RGB, normalized to [0,1]),
  // size 3*input_h*input_w.
  RawOutput run(const std::vector<float>& input_chw, int input_h, int input_w);

 private:
  Ort::Session session_;
  std::string input_name_;
  std::vector<std::string> output_names_;
};
