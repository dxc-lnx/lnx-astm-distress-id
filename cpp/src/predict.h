// Orchestration layer ported from predict_model, predict_one_image_task,
// and predict_all_imgs in image_pro_sh_v3_para.py.
//
// Not ported: predict_one_image() is an interactive cv2.imshow-based
// single-image debug entry point, never called from the executed pipeline.
#pragma once

#include <opencv2/core.hpp>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "distress.h"
#include "inference/onnx_model.h"

// Config knobs that are module-level constants in the Python script
// (run_ravel_weather, run_pothole, convert_LT_to_Block, ...), plus the
// exported-model path lists (mdl_dirs, mdl_dirs_ravel_weather,
// mdl_dirs_pothole) and the two values (agency_name, video_path) predict_model
// and predict_one_image_task read from Python module globals.
struct PredictConfig {
  bool run_ravel_weather = true;
  bool run_pothole = false;  // matches the Python script's current default
  bool convert_LT_to_Block = true;
  bool show_predict_conf = true;
  bool show_label_on_mask = true;
  bool print_mask = false;

  std::string agency_name;
  std::string video_path;  // used by make_unique_name() when create_label

  std::vector<std::string> main_model_paths;            // mdl_dirs
  std::vector<std::string> ravel_weather_model_paths;    // mdl_dirs_ravel_weather
  std::vector<std::string> pothole_model_paths;          // mdl_dirs_pothole
};

// Result of predict_model(): one Distress per DistressClass, plus the
// derived "Weather-L" (remaining/low-severity weathering) area that the
// Python script returns as a bare extra tuple element rather than a
// detected class.
struct DistressResults {
  std::array<Distress, kNumDistressClasses> by_class;
  double weather_l_area = 0.0;
  // Number of potholes by area: L < kPotholeMediumFt2 <= M < kPotholeHighFt2 <= H
  int pothole_l = 0, pothole_m = 0, pothole_h = 0;

  Distress& operator[](DistressClass c) { return by_class[c]; }
  const Distress& operator[](DistressClass c) const { return by_class[c]; }
};

// Per-worker-thread cache of loaded ONNX sessions, pinned to one device.
// Mirrors _model_cache / _get_cached_model in the Python script: there, a
// fresh cache lives in each worker PROCESS (via ProcessPoolExecutor); here,
// each GPU worker THREAD owns its own ModelCache instance, giving the same
// "load once, reuse across images" behavior without any cross-thread
// sharing (see predict_all_imgs).
class ModelCache {
 public:
  explicit ModelCache(std::string device) : device_(std::move(device)) {}
  OnnxYoloModel& get(const std::string& model_path);

 private:
  std::string device_;
  std::unordered_map<std::string, std::unique_ptr<OnnxYoloModel>> models_;
};

// Port of predict_model(). input_img_size is threaded explicitly (see
// distress.h's combine_distress) rather than read from a mutable global.
DistressResults predict_model(const PredictConfig& config, const cv::Mat& img_file_cv,
                               const std::string& img_dir, const std::string& rst_dir,
                               const std::string& img_name, int input_img_size, ModelCache& models);

// Port of predict_one_image_task(): returns the CSV row text for one image.
std::string predict_one_image_task(const std::string& img_name, const std::string& img_dir,
                                    const std::string& rst_dir, const PredictConfig& config,
                                    bool create_label, ModelCache& models);

// Port of predict_all_imgs(). `devices` mirrors _get_worker_devices()
// (one "cuda:<id>" per GPU, or one "cpu" per core with no GPU).
void predict_all_imgs(const PredictConfig& config, const std::string& img_dir,
                       const std::string& rst_dir, const std::string& csv_path, bool create_label,
                       const std::vector<std::string>& devices);

// Port of _get_worker_devices() (via `nvidia-smi -L` instead of
// torch.cuda.device_count(), since the C++ binary has no CUDA runtime
// dependency of its own beyond ONNX Runtime's CUDA execution provider).
std::vector<std::string> get_worker_devices();
