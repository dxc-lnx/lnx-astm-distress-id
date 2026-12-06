#include "sam/sam_engine.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <onnxruntime_cxx_api.h>
#ifdef DR_HAVE_DML
#include <dml_provider_factory.h>
#endif

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace dr {

namespace {

Ort::Env& ort_env() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "distress_review_sam");
  return env;
}

std::basic_string<ORTCHAR_T> ort_path(const QString& p) {
#ifdef _WIN32
  return QDir::toNativeSeparators(p).toStdWString();
#else
  return p.toStdString();
#endif
}

bool model_complete(const QString& dir, const QString& name, SamModelFiles* out) {
  SamModelFiles f;
  f.name = name;
  f.encoder = dir + u'/' + name + ".encoder.onnx";
  f.decoder_multi = dir + u'/' + name + ".decoder_multi.onnx";
  f.decoder_single = dir + u'/' + name + ".decoder_single.onnx";
  f.meta = dir + u'/' + name + ".json";
  for (const QString& p : {f.encoder, f.decoder_multi, f.decoder_single}) {
    if (!QFileInfo::exists(p)) return false;
  }
  if (out) *out = f;
  return true;
}

// A tensor copied out of an ORT output (so it outlives the run and any GPU buffers).
struct HostTensor {
  std::vector<float> data;
  std::vector<int64_t> shape;
};

HostTensor to_host(Ort::Value& v) {
  auto info = v.GetTensorTypeAndShapeInfo();
  HostTensor t;
  t.shape = info.GetShape();
  const float* p = v.GetTensorData<float>();
  t.data.assign(p, p + info.GetElementCount());
  return t;
}

// ONNX Runtime errors carry source locations and template signatures; keep the readable part,
// e.g. "CUDA failure 101: invalid device ordinal".
QString short_error(const char* what) {
  QString s = QString::fromUtf8(what).simplified();
  const int bracket = s.lastIndexOf(QStringLiteral("] "));
  if (bracket >= 0) s = s.mid(bracket + 2);
  const int semi = s.indexOf(QStringLiteral(" ; "));
  if (semi > 0) s = s.left(semi);
  return s.size() > 200 ? s.left(200) + QStringLiteral("…") : s;
}

Ort::Value as_input(HostTensor& t) {
  static Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  return Ort::Value::CreateTensor<float>(mem, t.data.data(), t.data.size(), t.shape.data(), t.shape.size());
}

}  // namespace

// ---- model discovery --------------------------------------------------------------------------

QStringList sam_model_dirs(const QString& configured_dir) {
  QStringList dirs;
  if (!configured_dir.isEmpty()) dirs << configured_dir;
  const QString app = QCoreApplication::instance() ? QCoreApplication::applicationDirPath() : QDir::currentPath();
  dirs << app + "/models";
  // Source checkout: <repo>/cpp/astm_review_app/build/... -> <repo>/cpp/astm_review_app/models
  QDir d(app);
  for (int i = 0; i < 6; ++i) {
    if (QFileInfo(d.filePath("astm_review_app/models")).isDir()) {
      dirs << QDir::cleanPath(d.filePath("astm_review_app/models"));
      break;
    }
    if (!d.cdUp()) break;
  }
  dirs.removeDuplicates();
  return dirs;
}

std::optional<SamModelFiles> find_sam_model(const QString& choice, const QString& configured_dir) {
  const QStringList names = choice == kSamModelTiny   ? QStringList{kSamModelTiny}
                            : choice == kSamModelBase ? QStringList{kSamModelBase}
                                                      : QStringList{kSamModelBase, kSamModelTiny};
  for (const QString& name : names) {
    for (const QString& dir : sam_model_dirs(configured_dir)) {
      SamModelFiles f;
      if (model_complete(dir, name, &f)) return f;
    }
  }
  return std::nullopt;
}

std::pair<bool, QString> sam_available(const QString& configured_dir) {
  if (find_sam_model(kSamModelAuto, configured_dir)) return {true, QString()};
  return {false, QStringLiteral("SAM needs the ONNX model files (sam2.1_b.encoder.onnx, .decoder_multi.onnx, "
                                ".decoder_single.onnx). Create them with cpp/tools/export_sam2_to_onnx.py and put "
                                "them in a 'models' folder next to the app (searched: %1).")
                              .arg(sam_model_dirs(configured_dir).join(QStringLiteral("; ")))};
}

// ---- engine -----------------------------------------------------------------------------------

struct SamEngine::Impl {
  std::unique_ptr<Ort::Session> encoder, dec_multi, dec_single;
  int imgsz = 1024;
  int pad_value = 114;
  std::array<float, 3> mean{123.675f, 116.28f, 103.53f};  // RGB
  std::array<float, 3> std_{58.395f, 57.12f, 57.375f};
  float mask_threshold = 0.0f;

  // Current encoded image
  HostTensor image_embed, hr0, hr1;
  int crop_h = 0, crop_w = 0;
  double r = 1.0;  // letterbox scale
  bool has_image = false;

  void read_meta(const QString& path) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return;  // defaults above match the exporter
    const QJsonObject o = QJsonDocument::fromJson(f.readAll()).object();
    imgsz = o.value("imgsz").toInt(imgsz);
    pad_value = o.value("pad_value").toInt(pad_value);
    mask_threshold = static_cast<float>(o.value("mask_threshold").toDouble(mask_threshold));
    const QJsonArray m = o.value("mean_rgb").toArray(), s = o.value("std_rgb").toArray();
    if (m.size() == 3 && s.size() == 3) {
      for (int i = 0; i < 3; ++i) {
        mean[i] = static_cast<float>(m[i].toDouble());
        std_[i] = static_cast<float>(s[i].toDouble());
      }
    }
  }

  // Same as ultralytics LetterBox(imgsz, auto=False, center=False) + Predictor.preprocess:
  // resize (longest side -> imgsz), pad right/bottom with 114, BGR->RGB, (x - mean) / std, CHW.
  std::vector<float> preprocess(const cv::Mat& bgr, double* ratio) const {
    const int h = bgr.rows, w = bgr.cols;
    const double rr = std::min(static_cast<double>(imgsz) / h, static_cast<double>(imgsz) / w);
    const int nw = static_cast<int>(std::nearbyint(w * rr)), nh = static_cast<int>(std::nearbyint(h * rr));
    cv::Mat resized = bgr;
    if (nw != w || nh != h) cv::resize(bgr, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, 0, imgsz - nh, 0, imgsz - nw, cv::BORDER_CONSTANT,
                       cv::Scalar(pad_value, pad_value, pad_value));
    std::vector<float> chw(static_cast<size_t>(3) * imgsz * imgsz);
    const size_t plane = static_cast<size_t>(imgsz) * imgsz;
    for (int y = 0; y < imgsz; ++y) {
      const cv::Vec3b* row = padded.ptr<cv::Vec3b>(y);
      for (int x = 0; x < imgsz; ++x) {
        const size_t i = static_cast<size_t>(y) * imgsz + x;
        for (int c = 0; c < 3; ++c) {  // output channel c = RGB, input BGR index 2 - c
          chw[c * plane + i] = (static_cast<float>(row[x][2 - c]) - mean[c]) / std_[c];
        }
      }
    }
    *ratio = rr;
    return chw;
  }

  void encode(const cv::Mat& bgr) {
    double rr = 1.0;
    std::vector<float> chw = preprocess(bgr, &rr);
    std::array<int64_t, 4> shape{1, 3, imgsz, imgsz};
    static Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(mem, chw.data(), chw.size(), shape.data(), shape.size());
    const char* in_names[] = {"image"};
    const char* out_names[] = {"image_embed", "high_res_feats_0", "high_res_feats_1"};
    auto out = encoder->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 3);
    image_embed = to_host(out[0]);
    hr0 = to_host(out[1]);
    hr1 = to_host(out[2]);
    crop_h = bgr.rows;
    crop_w = bgr.cols;
    r = rr;
    has_image = true;
  }

  // (masks logits [K x 256 x 256], scores [K]) for points in crop pixels.
  std::pair<HostTensor, HostTensor> decode(const Points& points, const std::vector<int>& labels) {
    // A single click or a box alone is ambiguous: offer several candidates
    const bool box_only = labels.size() == 2 && labels[0] == kSamBoxTopLeft && labels[1] == kSamBoxBottomRight;
    Ort::Session& dec = points.size() == 1 || box_only ? *dec_multi : *dec_single;
    HostTensor coords;
    coords.shape = {1, static_cast<int64_t>(points.size()), 2};
    for (const auto& p : points) {
      coords.data.push_back(static_cast<float>(p.x * r));
      coords.data.push_back(static_cast<float>(p.y * r));
    }
    std::vector<int32_t> lbl(labels.begin(), labels.end());
    std::array<int64_t, 2> lshape{1, static_cast<int64_t>(lbl.size())};
    static Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Ort::Value> inputs;
    inputs.push_back(as_input(image_embed));
    inputs.push_back(as_input(hr0));
    inputs.push_back(as_input(hr1));
    inputs.push_back(as_input(coords));
    inputs.push_back(Ort::Value::CreateTensor<int32_t>(mem, lbl.data(), lbl.size(), lshape.data(), lshape.size()));
    const char* in_names[] = {"image_embed", "high_res_feats_0", "high_res_feats_1", "point_coords", "point_labels"};
    const char* out_names[] = {"masks", "scores"};
    auto out = dec.Run(Ort::RunOptions{nullptr}, in_names, inputs.data(), inputs.size(), out_names, 2);
    return {to_host(out[0]), to_host(out[1])};
  }

  // ops.scale_masks(padding=False) + threshold: crop the letterboxed part of the 256x256 logits and
  // upsample (bilinear, half-pixel centers) to the crop size.
  cv::Mat upscale(const float* logits, int mh, int mw) const {
    cv::Mat m(mh, mw, CV_32F, const_cast<float*>(logits));
    const double gain = std::min(static_cast<double>(mh) / crop_h, static_cast<double>(mw) / crop_w);
    const double pad_w = mw - std::nearbyint(crop_w * gain), pad_h = mh - std::nearbyint(crop_h * gain);
    const int bottom = mh - static_cast<int>(std::nearbyint(pad_h + 0.1));
    const int right = mw - static_cast<int>(std::nearbyint(pad_w + 0.1));
    cv::Mat up;
    cv::resize(m(cv::Rect(0, 0, right, bottom)), up, cv::Size(crop_w, crop_h), 0, 0, cv::INTER_LINEAR);
    cv::Mat bin = up > mask_threshold;  // 0/255
    return bin / 255;
  }
};

SamEngine::SamEngine(SamModelFiles files, QString device)
    : impl_(std::make_unique<Impl>()), files_(std::move(files)), device_(std::move(device)) {}

SamEngine::~SamEngine() = default;

void SamEngine::load() {
  impl_->read_meta(files_.meta);

  enum class Provider { Gpu, Cpu };
  std::vector<Provider> chain;
  const bool force_cpu = qEnvironmentVariableIntValue("DISTRESS_REVIEW_FORCE_CPU") == 1;
#ifndef __APPLE__
  if (device_ != kSamDeviceCpu && !force_cpu) chain.push_back(Provider::Gpu);
#endif
  chain.push_back(Provider::Cpu);
  const int gpu_id = qEnvironmentVariableIsSet("DISTRESS_REVIEW_GPU_DEVICE")
                         ? qEnvironmentVariableIntValue("DISTRESS_REVIEW_GPU_DEVICE")
                         : 0;

  fallback_reason_.clear();
  if (force_cpu && device_ != kSamDeviceCpu) fallback_reason_ = QStringLiteral("DISTRESS_REVIEW_FORCE_CPU=1");
  if (device_ == kSamDeviceCpu) fallback_reason_ = QStringLiteral("CPU selected in Settings");
#ifdef __APPLE__
  // ONNX Runtime's CoreML provider runs only part of the SAM 2.1 encoder (142 pieces): on an M2 Max it
  // encoded 5-20x slower than the CPU, and the decoders abort the process on the GPU
  if (device_ != kSamDeviceCpu) fallback_reason_ = QStringLiteral("a Mac runs SAM on the CPU (faster than CoreML)");
#endif

  for (Provider prov : chain) {
    try {
      Ort::SessionOptions opts;
      opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
      QString name = QStringLiteral("CPU");
      if (prov == Provider::Gpu) {
#ifdef DR_HAVE_DML
        // DirectML requires these (see onnxruntime DirectML EP docs)
        opts.DisableMemPattern();
        opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(opts, gpu_id));
        name = QStringLiteral("DirectML (GPU)");
#else
        OrtCUDAProviderOptions cuda;
        cuda.device_id = gpu_id;
        opts.AppendExecutionProvider_CUDA(cuda);
        name = QStringLiteral("CUDA (GPU)");
#endif
      }
      auto enc = std::make_unique<Ort::Session>(ort_env(), ort_path(files_.encoder).c_str(), opts);
      auto dm = std::make_unique<Ort::Session>(ort_env(), ort_path(files_.decoder_multi).c_str(), opts);
      auto ds = std::make_unique<Ort::Session>(ort_env(), ort_path(files_.decoder_single).c_str(), opts);
      impl_->encoder = std::move(enc);
      impl_->dec_multi = std::move(dm);
      impl_->dec_single = std::move(ds);
      if (prov == Provider::Gpu) {
        // A provider can load but still fail at run time (driver, out of memory): warm up once.
        cv::Mat blank(64, 64, CV_8UC3, cv::Scalar(114, 114, 114));
        impl_->encode(blank);
        impl_->decode({{32, 32}}, {1});
        impl_->decode({{32, 32}, {10, 10}}, {1, 0});
        impl_->has_image = false;
      }
      device_used_ = name;
      on_gpu_ = prov == Provider::Gpu;
      return;
    } catch (const std::exception& e) {
      impl_->encoder.reset();
      impl_->dec_multi.reset();
      impl_->dec_single.reset();
      if (prov == Provider::Cpu) {
        throw std::runtime_error(std::string("Could not load SAM model ") + files_.encoder.toStdString() + ": " +
                                 e.what());
      }
      qWarning("SAM: GPU provider failed, using the CPU: %s", e.what());
      fallback_reason_ = QStringLiteral("GPU unavailable: %1").arg(short_error(e.what()));
    }
  }
}

void SamEngine::set_image(const cv::Mat& bgr) {
  if (!impl_->encoder) throw std::runtime_error("SAM model is not loaded");
  impl_->encode(bgr);
}

std::vector<SamMask> SamEngine::predict(const Points& points, const std::vector<int>& labels) {
  if (!impl_->has_image) throw std::runtime_error("SAM: no image encoded");
  if (points.empty()) return {};
  auto [masks, scores] = impl_->decode(points, labels);
  const int k = static_cast<int>(masks.shape[1]);
  const int mh = static_cast<int>(masks.shape[2]), mw = static_cast<int>(masks.shape[3]);
  std::vector<SamMask> out;
  for (int i = 0; i < k; ++i) {
    const float score = scores.data[i];
    if (!(score > 0.0f)) continue;  // conf=0 in the Python app: keep every candidate with score > 0
    cv::Mat m = impl_->upscale(masks.data.data() + static_cast<size_t>(i) * mh * mw, mh, mw);
    if (cv::countNonZero(m) == 0) continue;
    out.push_back({m, score});
  }
  std::stable_sort(out.begin(), out.end(), [](const SamMask& a, const SamMask& b) { return a.score > b.score; });
  return out;
}

}  // namespace dr
