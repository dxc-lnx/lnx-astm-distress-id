// Segment Anything 2.1 click-to-segment with ONNX Runtime. The graphs come from
// cpp/tools/export_sam2_to_onnx.py, which exports the same sam2.1_*.pt weights the Python app uses
// and checks the ONNX masks against ultralytics.
//
// Device: GPU first (DirectML on Windows: any DirectX 12 GPU; CUDA on Linux when the CUDA build of
// ONNX Runtime and its libraries are present), falling back to the CPU automatically when the GPU
// provider is missing, fails to create a session, or fails its warm-up run.
#pragma once

#include "sam/sam_geometry.h"

#include <QString>
#include <QStringList>

#include <opencv2/core.hpp>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace dr {

inline const QString kSamModelAuto = QStringLiteral("auto");
inline const QString kSamModelBase = QStringLiteral("sam2.1_b");  // base+ (~300 MB ONNX), best quality
inline const QString kSamModelTiny = QStringLiteral("sam2.1_t");  // tiny, much faster on CPU

inline const QString kSamDeviceAuto = QStringLiteral("auto");
inline const QString kSamDeviceGpu = QStringLiteral("gpu");
inline const QString kSamDeviceCpu = QStringLiteral("cpu");

struct SamModelFiles {
  QString name;  // e.g. "sam2.1_b"
  QString encoder, decoder_multi, decoder_single, meta;
};

// Directories searched for the ONNX files, in order: the configured one, <app>/models, and
// cpp/astm_review_app/models of a source checkout above the executable.
QStringList sam_model_dirs(const QString& configured_dir = QString());

// First complete set of ONNX files for `choice` (auto = base+ if present, else tiny).
std::optional<SamModelFiles> find_sam_model(const QString& choice, const QString& configured_dir = QString());

// (ok, reason): whether any SAM model is installed. Cheap (file checks only).
std::pair<bool, QString> sam_available(const QString& configured_dir = QString());

struct SamMask {
  cv::Mat mask;  // crop-size CV_8U, 0/1
  float score = 0;
};

class SamEngine {
 public:
  SamEngine(SamModelFiles files, QString device);
  ~SamEngine();

  // Creates the ONNX Runtime sessions (GPU with CPU fallback). Throws std::runtime_error.
  void load();

  QString device_used() const { return device_used_; }  // "DirectML (GPU)", "CUDA (GPU)" or "CPU"
  bool on_gpu() const { return on_gpu_; }
  QString fallback_reason() const { return fallback_reason_; }  // why the GPU was not used ('' if it was)
  const SamModelFiles& files() const { return files_; }

  // Encodes a BGR crop once; predict() is then cheap per click.
  void set_image(const cv::Mat& bgr);

  // Candidate masks for ONE object prompted by all points (label 1 = include, 0 = exclude,
  // kSamBoxTopLeft / kSamBoxBottomRight = box corners), best first. Points are in crop pixels. One click
  // or a box alone is ambiguous, so it returns up to 3 candidates; otherwise SAM's single best answer.
  std::vector<SamMask> predict(const Points& points, const std::vector<int>& labels);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  SamModelFiles files_;
  QString device_;
  QString device_used_;
  QString fallback_reason_;
  bool on_gpu_ = false;
};

}  // namespace dr
