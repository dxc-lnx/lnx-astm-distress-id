#include "onnx_model.h"

#include <array>
#include <stdexcept>
#include <utility>

namespace {

// One process-wide Ort::Env, as ONNX Runtime requires; function-local static
// gives thread-safe one-time initialization.
Ort::Env& onnx_env() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "image_pro");
  return env;
}

// Parses "cpu" or "cuda:<id>" (matching the Python script's WORKER_DEVICE
// convention from _get_worker_devices()).
std::pair<bool, int> parse_device(const std::string& device) {
  if (device == "cpu") return {false, 0};
  auto pos = device.find(':');
  int id = pos == std::string::npos ? 0 : std::stoi(device.substr(pos + 1));
  return {true, id};
}

Ort::SessionOptions make_session_options(const std::string& device) {
  Ort::SessionOptions options;
  // One worker thread per device already provides the parallelism (mirrors
  // predict_all_imgs's one-process-per-device pool); avoid ORT spawning its
  // own intra-op thread pool on top of that.
  options.SetIntraOpNumThreads(1);

  auto [use_cuda, device_id] = parse_device(device);
  if (use_cuda) {
    OrtCUDAProviderOptions cuda_options;
    cuda_options.device_id = device_id;
    options.AppendExecutionProvider_CUDA(cuda_options);
  }
  return options;
}

}  // namespace

OnnxYoloModel::OnnxYoloModel(const std::string& model_path, const std::string& device)
    : session_(onnx_env(), model_path.c_str(), make_session_options(device)) {
  Ort::AllocatorWithDefaultOptions allocator;

  input_name_ = session_.GetInputNameAllocated(0, allocator).get();

  size_t num_outputs = session_.GetOutputCount();
  output_names_.reserve(num_outputs);
  for (size_t i = 0; i < num_outputs; ++i) {
    output_names_.push_back(session_.GetOutputNameAllocated(i, allocator).get());
  }
  if (output_names_.size() != 2) {
    throw std::runtime_error("Expected a YOLO-seg ONNX export with 2 outputs (box, proto) for " +
                              model_path + ", got " + std::to_string(output_names_.size()));
  }
}

OnnxYoloModel::RawOutput OnnxYoloModel::run(const std::vector<float>& input_chw, int input_h,
                                             int input_w) {
  Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<int64_t, 4> input_shape = {1, 3, input_h, input_w};
  Ort::Value input_tensor =
      Ort::Value::CreateTensor<float>(mem_info, const_cast<float*>(input_chw.data()),
                                       input_chw.size(), input_shape.data(), input_shape.size());

  std::array<const char*, 1> input_names_c = {input_name_.c_str()};
  std::vector<const char*> output_names_c;
  output_names_c.reserve(output_names_.size());
  for (auto& n : output_names_) output_names_c.push_back(n.c_str());

  std::vector<Ort::Value> outputs =
      session_.Run(Ort::RunOptions{nullptr}, input_names_c.data(), &input_tensor, 1,
                    output_names_c.data(), output_names_c.size());

  RawOutput result;
  for (auto& out : outputs) {
    auto info = out.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> shape = info.GetShape();
    size_t count = info.GetElementCount();
    const float* data = out.GetTensorData<float>();
    if (shape.size() == 4) {
      result.proto.assign(data, data + count);
      result.proto_shape = shape;
    } else {
      result.box.assign(data, data + count);
      result.box_shape = shape;
    }
  }

  if (result.box.empty() || result.proto.empty()) {
    throw std::runtime_error("Unexpected ONNX output tensor shapes (expected one 3-D box/cls/mask-coeff "
                              "output and one 4-D proto output)");
  }
  return result;
}
