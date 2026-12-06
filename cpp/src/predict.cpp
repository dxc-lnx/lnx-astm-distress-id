#include "predict.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <thread>

#include "exif_gps.h"
#include "inference/tta.h"
#include "inference/yolo_seg_decode.h"
#include "process_util.h"
#include "report.h"

namespace fs = std::filesystem;

// General confidence gate applied before per-class thresholds, matching
// THRESHOLD=0.001 at the point predict_model() is defined in the Python
// script (a *different* THRESHOLD value/meaning than stitching.cpp's
// disparity-acceptance constant of the same Python global name — see the
// note there).
static constexpr double kPredictConfThreshold = 0.001;

OnnxYoloModel& ModelCache::get(const std::string& model_path) {
  auto it = models_.find(model_path);
  if (it == models_.end()) {
    it = models_.emplace(model_path, std::make_unique<OnnxYoloModel>(model_path, device_)).first;
  }
  return *it->second;
}

std::vector<std::string> get_worker_devices() {
  ProcessResult r = run_capture({"nvidia-smi", "-L"});
  int n_gpus = 0;
  if (r.exit_code == 0) {
    std::istringstream iss(r.stdout_text);
    std::string line;
    while (std::getline(iss, line)) {
      if (line.rfind("GPU ", 0) == 0) ++n_gpus;
    }
  }

  std::vector<std::string> devices;
  if (n_gpus > 0) {
    // The Python script runs one worker *process* per GPU because CUDA
    // contexts are expensive to share/duplicate across processes there.
    // That constraint doesn't apply here: each Ort::Session on the CUDA
    // execution provider gets its own internal CUDA stream, so several
    // concurrent ONNX Runtime sessions on the same physical GPU genuinely
    // overlap instead of just contending for one context. A single
    // "cuda:0" entry per GPU (the direct translation of the Python logic)
    // left predict_all_imgs running every image strictly sequentially on
    // one session -- benchmarked on a real 29-image batch (main +
    // ravel/weather models, TTA) against an RTX 6000 Ada: 1 worker/GPU =
    // 33.9s, 4 = 12.3s (best), 8 = 13.4s, 16 = 16.5s (throughput degrades
    // past ~8 from CUDA context/scheduling contention). 4 is used as a
    // conservative default rather than the observed best.
    constexpr int kInferenceWorkersPerGpu = 4;
    for (int i = 0; i < n_gpus; ++i) {
      for (int w = 0; w < kInferenceWorkersPerGpu; ++w) {
        devices.push_back("cuda:" + std::to_string(i));
      }
    }
  } else {
    unsigned cores = std::thread::hardware_concurrency();
    if (cores == 0) cores = 1;
    devices.assign(cores, "cpu");
  }
  return devices;
}

namespace {

// Ported as the sane reading of find_contour_area(mask)[0] as used at this
// specific call site in the Python source (predict_model's Patch-M/Patch-L
// gates): there, `mask` is a raw (N,2) polygon coordinate array, not a
// rasterized mask image, so calling image-oriented find_contour_area()
// (threshold + findContours) on it is a call-site bug relying on
// implementation-defined numpy/OpenCV overflow behavior, not a meaningful
// geometric computation. This computes the polygon's actual contour area
// instead, which is almost certainly what was intended. Flagged for the
// user's awareness rather than silently reproducing undefined behavior.
double polygon_gate_area(const std::vector<cv::Point2f>& polygon) {
  if (polygon.size() < 3) return 0.0;
  return cv::contourArea(polygon);
}

void route_main_detection(int cls, float conf, const std::vector<cv::Point2f>& mask,
                           int input_img_size, DistressResults& r) {
  auto combine = [&](DistressClass dc) {
    r[dc].mask = combine_distress(r[dc].mask, mask, distress_color(dc), input_img_size);
    r[dc].cnt += 1;
  };

  if (cls == kPatchH && conf > predict_conf_threshold(kPatchH)) {
    combine(kPatchH);
  } else if (cls == kPatchM && conf > predict_conf_threshold(kPatchM) &&
             polygon_gate_area(mask) < 0.8 * (640.0 * 640.0)) {
    combine(kPatchM);
  } else if (cls == kPatchL && polygon_gate_area(mask) < 0.8 * (640.0 * 640.0) &&
             polygon_gate_area(mask) > 100.0 && conf > predict_conf_threshold(kPatchL)) {
    combine(kPatchL);
  } else if (cls == kAlligatorH && conf > predict_conf_threshold(kAlligatorH)) {
    combine(kAlligatorH);
  } else if (cls == kAlligatorM && conf > predict_conf_threshold(kAlligatorM)) {
    combine(kAlligatorM);
  } else if (cls == kAlligatorL && conf > predict_conf_threshold(kAlligatorL)) {
    combine(kAlligatorL);
  } else if (cls == kBlockH && conf > predict_conf_threshold(kBlockH)) {
    combine(kBlockH);
  } else if (cls == kBlockM && conf > predict_conf_threshold(kBlockM)) {
    combine(kBlockM);
  } else if (cls == kBlockL && conf > predict_conf_threshold(kBlockL)) {
    combine(kBlockL);
  } else if (cls == kLTH && conf > predict_conf_threshold(kLTH)) {
    combine(kLTH);
  } else if (cls == kLTM && conf > predict_conf_threshold(kLTM)) {
    combine(kLTM);
  } else if (cls == kLTL && conf > predict_conf_threshold(kLTL)) {
    combine(kLTL);
  } else if (cls == kRavelH && conf > predict_conf_threshold(kRavelH)) {
    combine(kRavelH);
  } else if (cls == kRavelM && conf > predict_conf_threshold(kRavelM)) {
    combine(kRavelM);
  } else if (cls == kWeatherH && conf > predict_conf_threshold(kWeatherH)) {
    combine(kWeatherH);
  } else if (cls == kWeatherM && conf > predict_conf_threshold(kWeatherM)) {
    combine(kWeatherM);
  }
}

// Offset class id = raw class id + 9. Only Ravel-H/M and Weather-H/M/No are
// routed; raw classes 0-2 (Patch-H/L/M in the ravel/weather model) land on
// offset ids 9-11 and fall through unrouted, matching the Python script's
// if/elif chain here having no branch for them.
void route_ravel_weather_detection(int offset_cls, float conf, const std::vector<cv::Point2f>& mask,
                                    int input_img_size, DistressResults& r) {
  auto combine = [&](DistressClass dc) {
    r[dc].mask = combine_distress(r[dc].mask, mask, distress_color(dc), input_img_size);
    r[dc].cnt += 1;
  };

  if (offset_cls == kRavelH && conf > predict_conf_threshold(kRavelH)) {
    combine(kRavelH);
  } else if (offset_cls == kRavelM && conf > predict_conf_threshold(kRavelM)) {
    combine(kRavelM);
  } else if (offset_cls == kWeatherH && conf > predict_conf_threshold(kWeatherH)) {
    combine(kWeatherH);
  } else if (offset_cls == kWeatherM && conf > predict_conf_threshold(kWeatherM)) {
    combine(kWeatherM);
  } else if (offset_cls == kWeatherNo && conf > predict_conf_threshold(kWeatherNo)) {
    combine(kWeatherNo);
  }
}

// Port of the merge-priority block that appears twice in predict_model():
// trims each mask in `items`, in order, against everything already merged
// into base_mask (seeded from Patch-H), so higher-severity/higher-priority
// distress types "win" overlapping pixels.
void apply_merge_priority(DistressResults& r, const std::vector<DistressClass>& items) {
  cv::Mat base_mask = r[kPatchH].mask.clone();

  for (DistressClass cls : items) {
    cv::Mat mask = r[cls].mask;

    cv::Mat base_gray, inv_base_bin;
    cv::cvtColor(base_mask, base_gray, cv::COLOR_BGR2GRAY);
    cv::threshold(base_gray, inv_base_bin, 1, 255, cv::THRESH_BINARY_INV);

    cv::Mat gray_mask, gray_bin;
    cv::cvtColor(mask, gray_mask, cv::COLOR_BGR2GRAY);
    cv::threshold(gray_mask, gray_bin, 1, 255, cv::THRESH_BINARY);

    cv::Mat mask_bin;
    cv::bitwise_and(gray_bin, inv_base_bin, mask_bin);

    cv::Mat trimmed_mask;
    cv::bitwise_and(mask, mask, trimmed_mask, mask_bin);

    r[cls].mask = trimmed_mask;
    cv::bitwise_or(base_mask, trimmed_mask, base_mask);
  }
}

void area_from_contour(DistressResults& r, DistressClass cls, int input_img_size) {
  r[cls].area = find_contour_area(r[cls].mask) / (640.0 * 640.0) *
                (static_cast<double>(input_img_size) * input_img_size) / (100.0 * 100.0);
}

void area_from_crack_length(DistressResults& r, DistressClass cls, int input_img_size) {
  cv::Mat gray, bw;
  cv::cvtColor(r[cls].mask, gray, cv::COLOR_BGR2GRAY);
  cv::threshold(gray, bw, 1, 255, cv::THRESH_BINARY);
  r[cls].area = calculate_crack_length(bw) / 640.0 * input_img_size / 100.0;
}

// Contours of a class mask as the label file gets them, optionally dropping small ones.
std::vector<std::vector<cv::Point>> label_contours(const cv::Mat& mask, std::optional<double> min_area) {
  cv::Mat gray, thresh;
  cv::cvtColor(mask, gray, cv::COLOR_BGR2GRAY);
  cv::threshold(gray, thresh, 20, 255, cv::THRESH_BINARY);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(thresh, contours, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

  if (min_area) {
    std::vector<std::vector<cv::Point>> filtered;
    for (auto& c : contours) {
      if (cv::contourArea(c) >= *min_area) filtered.push_back(c);
    }
    contours = std::move(filtered);
  }
  return contours;
}

// Port of write_points(): normalized (0-1) polygon coordinates per contour,
// "<count>\n" followed by one comma-separated line per contour.
std::string write_points(const cv::Mat& mask, std::optional<double> min_area = std::nullopt) {
  const std::vector<std::vector<cv::Point>> contours = label_contours(mask, min_area);

  std::ostringstream res;
  res << contours.size() << "\n";
  for (auto& cnt : contours) {
    for (size_t i = 0; i < cnt.size(); ++i) {
      res << (cnt[i].x / 640.0) << "," << (cnt[i].y / 640.0);
      res << (i != cnt.size() - 1 ? "," : "\n");
    }
  }
  return res.str();
}

double round1(double v) { return std::round(v * 10.0) / 10.0; }

}  // namespace

DistressResults predict_model(const PredictConfig& config, const cv::Mat& img_file_cv,
                               const std::string& img_dir, const std::string& rst_dir,
                               const std::string& img_name, int input_img_size, ModelCache& models) {
  DistressResults r;
  for (int i = 0; i < kNumDistressClasses; ++i) {
    r.by_class[i].color = distress_color(static_cast<DistressClass>(i));
  }

  // Main models (Alligator/Block/L-T/Patch, plus the Ravel/Weather branches
  // that exist in this if/elif chain but are unreachable for a 12-class
  // main model — see route_main_detection).
  for (auto& mdl_path : config.main_model_paths) {
    std::cout << "\nUsing model: " << mdl_path << "\n";
    OnnxYoloModel& model = models.get(mdl_path);
    for (auto& aug : tta_augmentations_cv2(img_file_cv)) {
      std::vector<Detection> detections = run_yolo_seg(model, aug.image, 640, 0.001f, 0.8f);
      for (auto& det : detections) {
        std::vector<cv::Point2f> mask = det.mask_polygon;
        reverse_mask_polygon(mask, aug.type);
        if (config.show_predict_conf && det.class_id >= 0 && det.class_id < kNumDistressClasses) {
          std::cout << distress_class_name(static_cast<DistressClass>(det.class_id)) << " is "
                     << det.confidence << "\n";
        }
        if (!mask.empty() && det.confidence > kPredictConfThreshold) {
          route_main_detection(det.class_id, det.confidence, mask, input_img_size, r);
        }
      }
    }
  }

  if (config.run_ravel_weather) {
    for (auto& mdl_path : config.ravel_weather_model_paths) {
      std::cout << "\nUsing model: " << mdl_path << "\n";
      OnnxYoloModel& model = models.get(mdl_path);
      for (auto& aug : tta_augmentations_cv2(img_file_cv)) {
        std::vector<Detection> detections = run_yolo_seg(model, aug.image, 640, 0.001f, 0.8f);
        for (auto& det : detections) {
          std::vector<cv::Point2f> mask = det.mask_polygon;
          reverse_mask_polygon(mask, aug.type);
          int offset_cls = det.class_id + 9;
          if (!mask.empty() && det.confidence > kPredictConfThreshold) {
            route_ravel_weather_detection(offset_cls, det.confidence, mask, input_img_size, r);
          }
        }
      }
    }
  }

  apply_merge_priority(r, {kPatchM, kPatchL, kAlligatorH, kAlligatorM, kAlligatorL, kBlockH, kBlockM,
                            kBlockL, kLTH, kLTM, kLTL});
  if (config.run_ravel_weather) {
    apply_merge_priority(r, {kPatchM, kPatchL, kRavelH, kRavelM, kWeatherH, kWeatherM, kWeatherNo});
  }

  if (config.run_pothole) {
    for (auto& mdl_path : config.pothole_model_paths) {
      std::cout << "\nUsing model: " << mdl_path << "\n";
      OnnxYoloModel& model = models.get(mdl_path);
      // No TTA, and ultralytics' predict() defaults (conf=0.25, iou=0.7,
      // agnostic_nms=False) rather than the explicit 0.001/0.8/True used
      // for the main and ravel/weather models above — matches the Python
      // script's `model.predict(img_file, show=False, save=False,
      // device=WORKER_DEVICE)` call having no conf/iou/agnostic_nms
      // arguments. (agnostic vs. per-class NMS is equivalent here since the
      // pothole model has a single class.)
      std::vector<Detection> detections = run_yolo_seg(model, img_file_cv, 640, 0.25f, 0.7f);
      for (auto& det : detections) {
        int offset_cls = det.class_id + 17;
        if (!det.mask_polygon.empty() && det.confidence > kPredictConfThreshold) {
          if (offset_cls == kPothole && det.confidence > predict_conf_threshold(kPothole)) {
            r[kPothole].mask =
                combine_distress(r[kPothole].mask, det.mask_polygon, distress_color(kPothole), input_img_size);
            r[kPothole].cnt += 1;
          }
        }
      }
    }
  }

  for (int i = 0; i < kNumDistressClasses; ++i) {
    auto cls = static_cast<DistressClass>(i);
    r[cls].mask = filter_small_regions(r[cls].mask, merge_area_threshold(cls));
  }

  {
    std::string rst_file_name = config.agency_name.empty()
                                     ? (fs::path(rst_dir) / ("res_" + img_name)).string()
                                     : (fs::path(rst_dir) / (config.agency_name + "_res_" + img_name)).string();

    cv::Mat resized_img;
    cv::resize(img_file_cv, resized_img, cv::Size(640, 640));
    cv::Mat rst_img = resized_img.clone();

    struct DrawSpec {
      DistressClass cls;
      double font_scale;
    };
    std::vector<DrawSpec> draw_order = {
        {kAlligatorH, 0.9}, {kAlligatorL, 0.9}, {kAlligatorM, 0.9},
        {kBlockH, 0.8},     {kBlockL, 0.8},     {kBlockM, 0.8},
        {kLTH, 0.7},        {kLTL, 0.6},        {kLTM, 0.6},
        {kPatchH, 0.6},     {kPatchL, 0.6},     {kPatchM, 0.6},
        {kRavelH, 0.5},     {kRavelM, 0.5},     {kWeatherH, 0.5},
        {kWeatherM, 0.5},
    };
    if (config.run_pothole) draw_order.push_back({kPothole, 0.5});

    for (auto& spec : draw_order) {
      if (r[spec.cls].cnt <= 0) continue;
      if (config.show_label_on_mask) {
        rst_img = apply_transparent_mask_with_centered_label(
            rst_img, r[spec.cls].mask, r[spec.cls].color, distress_class_name(spec.cls), 0.3, 0.3,
            spec.font_scale);
      } else {
        rst_img = apply_transparent_mask(rst_img, r[spec.cls].mask, r[spec.cls].color);
      }
    }

    cv::imwrite(rst_file_name, rst_img);
    // img_path1 already has GPS EXIF written by stitch_frames(); copy it
    // onto the freshly-written result image.
    std::string img_path1 = (fs::path(img_dir) / img_name).string();
    copy_gps_with_exiftool(img_path1, rst_file_name);
    std::cout << "Segmentation result saved in the folder '" << rst_dir << "' with the name '"
              << rst_file_name << "'\n";
  }

  area_from_contour(r, kAlligatorH, input_img_size);
  area_from_crack_length(r, kAlligatorL, input_img_size);
  area_from_contour(r, kAlligatorM, input_img_size);
  area_from_contour(r, kBlockH, input_img_size);
  area_from_contour(r, kBlockL, input_img_size);
  area_from_contour(r, kBlockM, input_img_size);
  area_from_crack_length(r, kLTH, input_img_size);
  area_from_crack_length(r, kLTL, input_img_size);
  area_from_crack_length(r, kLTM, input_img_size);
  area_from_contour(r, kPatchH, input_img_size);
  area_from_contour(r, kPatchL, input_img_size);
  area_from_contour(r, kPatchM, input_img_size);
  area_from_contour(r, kRavelH, input_img_size);
  area_from_contour(r, kRavelM, input_img_size);
  area_from_contour(r, kWeatherH, input_img_size);
  area_from_contour(r, kWeatherM, input_img_size);

  if (config.convert_LT_to_Block) {
    double lt_sum = r[kLTH].area + r[kLTL].area + r[kLTM].area;
    double budget = 0.22 * (144.0 - r[kAlligatorH].area - r[kAlligatorL].area - r[kAlligatorM].area -
                             r[kBlockH].area - r[kBlockL].area - r[kBlockM].area - r[kPatchH].area -
                             r[kPatchL].area - r[kPatchM].area);
    if (lt_sum > budget) {
      double x = 0.78 * (lt_sum - budget);
      if (r[kLTM].area - x >= 0) {
        r[kLTM].area -= x;
        r[kBlockH].area += x;
      } else if (r[kLTL].area + r[kLTM].area - x >= 0) {
        r[kLTL].area -= x - r[kLTM].area;
        r[kBlockM].area += r[kLTM].area;
        r[kBlockL].area += x - r[kLTM].area;
        r[kLTM].area = 0;
      } else if (r[kLTH].area + r[kLTL].area + r[kLTM].area - x >= 0) {
        r[kLTH].area -= x - r[kLTM].area - r[kLTL].area;
        r[kBlockH].area += x - r[kLTM].area - r[kLTL].area;
        r[kBlockM].area += r[kLTM].area;
        r[kBlockL].area += r[kLTL].area;
        r[kLTM].area = 0;
        r[kLTL].area = 0;
      } else {
        std::cout << "Error: The area of L-T is not enough to convert to Block.\n";
      }
    }
  }

  if (config.run_ravel_weather) {
    area_from_contour(r, kWeatherNo, input_img_size);
    r.weather_l_area = std::max(144.0 - r[kWeatherNo].area - r[kPatchH].area - r[kPatchL].area -
                                     r[kPatchM].area - r[kRavelH].area - r[kRavelM].area -
                                     r[kWeatherH].area - r[kWeatherM].area,
                                 0.0);
  }
  if (config.run_pothole) {
    area_from_contour(r, kPothole, input_img_size);
    // Counts by severity: one per polygon the label file gets, binned by that polygon's own area
    const double ft2_per_px = (static_cast<double>(input_img_size) * input_img_size) / (640.0 * 640.0) / (100.0 * 100.0);
    for (const auto& c : label_contours(r[kPothole].mask, merge_area_threshold(kPothole))) {
      const double area = cv::contourArea(c) * ft2_per_px;
      ++(area < kPotholeMediumFt2 ? r.pothole_l : area < kPotholeHighFt2 ? r.pothole_m : r.pothole_h);
    }
  }

  return r;
}

std::string predict_one_image_task(const std::string& img_name, const std::string& img_dir,
                                    const std::string& rst_dir, const PredictConfig& config,
                                    bool create_label, ModelCache& models) {
  fs::path new_img_dir = fs::path(rst_dir) / "images";
  fs::path lbl_dir = fs::path(rst_dir) / "labels";
  std::string img_path = (fs::path(img_dir) / img_name).string();

  cv::Mat img_file_cv = cv::imread(img_path);
  std::optional<GpsPoint> gps = read_gps_from_image(img_path);

  auto [input_img_size, nonblank_height] = detect_nonblank_height(img_path);
  const double ft_px_ratio = 1.0 / 100.0;
  double csv_width = input_img_size * ft_px_ratio;
  double csv_length = nonblank_height * ft_px_ratio;

  std::string label_path;
  if (create_label) {
    std::string new_img_name = make_unique_name(config.video_path, img_name, config.agency_name);
    std::string new_img_path = (new_img_dir / new_img_name).string();
    cv::imwrite(new_img_path, img_file_cv);

    std::string lbl_name = new_img_name;
    auto strip_suffix = [](std::string s, const std::string& suffix) {
      if (s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0) {
        s.replace(s.size() - suffix.size(), suffix.size(), ".txt");
      }
      return s;
    };
    lbl_name = strip_suffix(lbl_name, ".jpg");
    lbl_name = strip_suffix(lbl_name, ".png");
    label_path = (lbl_dir / lbl_name).string();
    std::ofstream(label_path).close();  // create/truncate empty, matching open(...,'w').write("")
  }

  DistressResults res = predict_model(config, img_file_cv, img_dir, rst_dir, img_name, input_img_size, models);

  std::ostringstream to_write;
  to_write << img_dir << "/res_" << img_name << ",";
  to_write << round1(res[kAlligatorH].area) << ",";
  to_write << round1(res[kAlligatorL].area) << ",";
  to_write << round1(res[kAlligatorM].area) << ",";
  to_write << round1(res[kBlockH].area) << ",";
  to_write << round1(res[kBlockL].area) << ",";
  to_write << round1(res[kBlockM].area) << ",";
  to_write << round1(res[kLTH].area) << ",";
  to_write << round1(res[kLTL].area) << ",";
  to_write << round1(res[kLTM].area) << ",";
  to_write << round1(res[kPatchH].area) << ",";
  to_write << round1(res[kPatchL].area) << ",";
  to_write << round1(res[kPatchM].area) << ",";

  if (config.run_ravel_weather) {
    to_write << round1(res[kRavelH].area) << ",";
    to_write << round1(res[kRavelM].area) << ",";
    to_write << round1(res[kWeatherH].area) << ",";
    if (csv_length < 12) {
      to_write << round1(res.weather_l_area - 144 + csv_length * 12) << ",";
    } else {
      to_write << round1(res.weather_l_area) << ",";
    }
    to_write << round1(res[kWeatherM].area) << ",";
  } else {
    to_write << 0 << "," << 0 << "," << 0 << "," << 0 << "," << 0 << ",";
  }

  // Pothole (area), then Pothole-H, Pothole-L, Pothole-M (number of potholes by area)
  if (config.run_pothole) {
    to_write << round1(res[kPothole].area) << "," << res.pothole_h << "," << res.pothole_l << ","
             << res.pothole_m << ",";
  } else {
    to_write << 0 << "," << 0 << "," << 0 << "," << 0 << ",";
  }
  // No model predicts bleeding, edge cracking or reflective cracking yet; these stay 0
  to_write << round1(res[kBleedingH].area) << "," << round1(res[kBleedingL].area) << ","
           << round1(res[kBleedingM].area) << ",";
  to_write << round1(res[kEdgeH].area) << "," << round1(res[kEdgeL].area) << ","
           << round1(res[kEdgeM].area) << ",";
  to_write << round1(res[kReflectH].area) << "," << round1(res[kReflectL].area) << ","
           << round1(res[kReflectM].area) << ",";

  if (gps) {
    to_write << gps->lat << "," << gps->lon << ",";
  } else {
    to_write << "None,None,";
  }

  if (config.print_mask) {
    to_write << "alligator_h," << write_points(res[kAlligatorH].mask) << ",";
    to_write << "alligator_l," << write_points(res[kAlligatorL].mask) << ",";
    to_write << "alligator_m," << write_points(res[kAlligatorM].mask) << ",";
    to_write << "block_h," << write_points(res[kBlockH].mask) << ",";
    to_write << "block_l," << write_points(res[kBlockL].mask) << ",";
    to_write << "block_m," << write_points(res[kBlockM].mask) << ",";
    to_write << "l_t_h," << write_points(res[kLTH].mask) << ",";
    to_write << "l_t_l," << write_points(res[kLTL].mask) << ",";
    to_write << "l_t_m," << write_points(res[kLTM].mask) << ",";
    to_write << "patch_h," << write_points(res[kPatchH].mask) << ",";
    to_write << "patch_l," << write_points(res[kPatchL].mask) << ",";
    to_write << "patch_m," << write_points(res[kPatchM].mask) << ",";
    to_write << "ravel_h," << write_points(res[kRavelH].mask) << ",";
    to_write << "ravel_m," << write_points(res[kRavelM].mask) << ",";
    to_write << "weather_h," << write_points(res[kWeatherH].mask) << ",";
    to_write << "weather_m," << write_points(res[kWeatherM].mask) << ",";
  }
  to_write << round1(csv_width) << ",";
  to_write << round1(csv_length) << "\n";

  if (create_label) {
    std::vector<std::pair<int, DistressClass>> class_id_to_info = {
        {0, kAlligatorH}, {1, kAlligatorL}, {2, kAlligatorM}, {3, kBlockH},  {4, kBlockL},
        {5, kBlockM},     {6, kLTH},        {7, kLTL},        {8, kLTM},    {9, kPatchH},
        {10, kPatchL},    {11, kPatchM},    {12, kRavelH},    {13, kRavelM}, {14, kWeatherH},
        {15, kWeatherM},
    };
    if (config.run_ravel_weather) class_id_to_info.push_back({16, kWeatherNo});
    if (config.run_ravel_weather && config.run_pothole) class_id_to_info.push_back({17, kPothole});

    std::ofstream f(label_path);
    for (auto& [class_id, cls] : class_id_to_info) {
      double min_area = merge_area_threshold(cls);
      std::string mask_data = write_points(res[cls].mask, min_area);
      if (!mask_data.empty() && mask_data[0] != '0') {
        std::istringstream iss(mask_data);
        std::string line;
        int j = 0;
        while (std::getline(iss, line)) {
          if (j > 0 && !line.empty()) {
            std::replace(line.begin(), line.end(), ',', ' ');
            f << class_id << " " << line << "\n";
          }
          ++j;
        }
      }
    }
  }

  return to_write.str();
}

void predict_all_imgs(const PredictConfig& config, const std::string& img_dir,
                       const std::string& rst_dir, const std::string& csv_path, bool create_label,
                       const std::vector<std::string>& devices) {
  fs::create_directories(rst_dir);
  if (create_label) {
    fs::create_directories(fs::path(rst_dir) / "images");
    fs::create_directories(fs::path(rst_dir) / "labels");
  }

  std::string csv_file = (fs::path(rst_dir) / csv_path).string();
  {
    std::ofstream csv(csv_file);
    auto headers = csv_headers();
    for (size_t i = 0; i < headers.size(); ++i) csv << headers[i] << (i + 1 < headers.size() ? "," : "\n");
  }
  std::cout << "CSV file '" << csv_file << "' created\n";

  std::vector<std::string> img_names;
  for (auto& entry : fs::directory_iterator(img_dir)) {
    if (!entry.is_regular_file()) continue;
    std::string name = entry.path().filename().string();
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    if ((lower.size() >= 4 && lower.substr(lower.size() - 4) == ".jpg") ||
        (lower.size() >= 4 && lower.substr(lower.size() - 4) == ".png")) {
      img_names.push_back(name);
    }
  }
  std::sort(img_names.begin(), img_names.end(), natural_less);

  size_t n = img_names.size();
  std::vector<std::string> rows(n);

  std::atomic<size_t> next_index{0};
  std::vector<std::thread> workers;
  workers.reserve(devices.size());
  for (auto& device : devices) {
    workers.emplace_back([&, device]() {
      ModelCache models(device);
      size_t idx;
      while ((idx = next_index.fetch_add(1)) < n) {
        rows[idx] = predict_one_image_task(img_names[idx], img_dir, rst_dir, config, create_label, models);
      }
    });
  }
  for (auto& w : workers) w.join();

  int cnt = 0;
  {
    std::ofstream out(csv_file, std::ios::app);
    for (auto& row : rows) {
      out << row;
      ++cnt;
    }
  }

  std::cout << "Predicted distress for " << cnt << " images in the folder '" << img_dir << "'\n";
  std::cout << "Results saved in the folder '" << rst_dir << "' and the CSV file '" << csv_path << "'\n";
}
