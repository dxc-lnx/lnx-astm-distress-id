// Top-level orchestration, ported from the module-level script body of
// image_pro_sh_v3_para.py (everything outside function defs): parse args,
// extract frames, warp to top-down, crop, stitch, run distress prediction,
// write CSV/JSON, clean up labels, optionally delete intermediate images.
#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <sstream>

#include "args.h"
#include "calibration.h"
#include "label_cleanup/clean_holes.h"
#include "label_cleanup/simplify_labels.h"
#include "perspective.h"
#include "predict.h"
#include "process_util.h"
#include "report.h"
#include "stitching.h"
#include "thread_pool.h"
#include "video_io.h"

namespace fs = std::filesystem;

namespace {

std::string current_date_mdY() {
  auto now = std::chrono::system_clock::now();
  std::time_t now_c = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf{};
  localtime_r(&now_c, &tm_buf);
  std::ostringstream oss;
  oss << std::put_time(&tm_buf, "%m-%d-%Y");
  return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
  // The Python script calls cv2.setNumThreads(1) inside each worker
  // process's process_image_file()/crop_single_image() specifically to
  // stop OpenCV's own internal parallel_for_ from oversubscribing on top
  // of the multiprocessing-level parallelism. This C++ port uses one
  // process with an explicit thread pool instead (see thread_pool.h), so
  // the equivalent guard only needs setting once, process-wide, here.
  cv::setNumThreads(1);

  auto start_running_time = std::chrono::steady_clock::now();

  Args args = parse_args(argc, argv);
  std::cout << "Video path is " << args.video_path << "\n";
  std::cout << "Project folder is " << args.project_folder << "\n";
  std::cout << "Create_label is " << (args.create_label ? "True" : "False") << "\n";
  std::cout << "Save_intermediate_images is " << (args.save_intermediate_images ? "True" : "False")
             << "\n";

  ThreadPool pool;

  std::string video_name = fs::path(args.video_path).filename().string();
  std::string output_folder = (fs::path("outputimages") / args.project_folder / video_name).string();
  fs::create_directories(output_folder);

  std::vector<std::vector<double>> coords = get_gps_coords(args.video_path);
  std::cout << "Coords length: " << coords.size() << "\n";

  auto video_create_time = get_creation_date(args.video_path);
  std::cout << "Video path: " << args.video_path << "\n";
  std::cout << "Video creation time: " << (video_create_time ? *video_create_time : "unknown") << "\n";

  VideoInfo video_info = get_video_info(args.video_path);
  double video_length = video_info.fps > 0 ? video_info.num_frames / video_info.fps : 0.0;
  int rounded_fps = static_cast<int>(std::lround(video_info.fps));
  std::cout << "Total frames: " << video_info.num_frames << "\n";
  std::cout << "Frame width: " << video_info.frame_width << "\n";
  std::cout << "Frame height: " << video_info.frame_height << "\n";
  std::cout << "Video length: " << video_length << " seconds\n";

  extract_images_from_video(args.video_path, output_folder, pool);

  std::string calibration_path = (fs::path("outputimages") / args.project_folder / "calibration_para.txt").string();
  Calibration cal = load_calibration(calibration_path, video_info.frame_width);
  std::cout << "roi_list: [" << cal.roi_list[0] << ", " << cal.roi_list[1] << ", " << cal.roi_list[2]
             << ", " << cal.roi_list[3] << "]\n";

  std::string output_folder_top_down = output_folder + "/output_top_down_images";
  process_all_image_files(output_folder, output_folder_top_down, cal.pts1, cal.pts2, pool);

  std::string input_folder_top_down = output_folder + "/output_top_down_images";
  std::string output_folder_crop = output_folder + "/output_cropped_td_images";

  // roi_list always has exactly 4 entries in this port (load_calibration
  // throws otherwise), so the Python script's `detect_non_blank_line_and_column`
  // fallback branch (for a malformed/short roi_list) is unreachable here;
  // the function is still ported (perspective.h) in case that ever changes.
  int x1 = cal.roi_list[0];
  int height = cal.roi_list[3];
  int x2 = cal.roi_list[2] + x1;

  crop_all_images_2(input_folder_top_down, output_folder_crop, height, x1, x2, pool);

  std::string output_dir = output_folder + "/processed_frames";
  fs::create_directories(output_dir);

  int gap = (rounded_fps == 120) ? 3 : 1;
  int num_frames_for_stitch = video_info.num_frames / gap - 2;
  cv::Mat combine =
      stitch_frames(output_folder_crop, output_dir, gap, num_frames_for_stitch, rounded_fps, coords, pool);

  int h = combine.rows;
  int w = combine.cols;
  if (h < w * 17) {
    if (cv::imwrite(output_folder + "/combine.jpg", combine)) {
      std::cout << "Save the combined image\n";
    } else {
      std::cout << "Failed to save the combined image\n";
    }
  } else {
    for (int i = 0; i < h; i += w * 17) {
      int end = std::min(i + w * 17, h);
      cv::Mat segment = combine(cv::Range(i, end), cv::Range::all());
      int idx = (h - i) / (w * 17);
      if (cv::imwrite(output_dir + "/combine" + std::to_string(idx) + ".jpg", segment)) {
        std::cout << "Save the combined" << idx << ".jpg image\n";
      }
    }
  }

  // Pipeline configuration. These mirror module-level constants in the
  // Python script (run_ravel_weather/run_pothole/convert_LT_to_Block/
  // simple_labels/print_mask/show_label_on_mask), not CLI flags there
  // either.
  PredictConfig config;
  config.run_ravel_weather = true;
  config.run_pothole = false;  // matches the Python script's current default
  config.convert_LT_to_Block = true;
  config.show_predict_conf = true;
  config.show_label_on_mask = true;
  config.print_mask = false;
  config.agency_name = args.agency_name;
  config.video_path = args.video_path;
  // Exported ONNX siblings of the Python script's mdl_dirs / mdl_dirs_ravel_weather
  // / mdl_dirs_pothole .pt paths (see tools/export_yolo_to_onnx.py).
  config.main_model_paths = {"segment_runs/train38_60_2026-4-3/weights/best.onnx"};
  config.ravel_weather_model_paths = {"segment_runs/train38-prw-60_2026-3-30/weights/best.onnx"};
  config.pothole_model_paths = {"segment_runs/train32-pot-61_2025-12-23/weights/best.onnx"};
  const bool simple_labels = true;

  std::string img_dir = output_dir;
  std::string csv_result_file = "predict.csv";
  std::string result_dir = img_dir + "/Results_" + current_date_mdY();

  std::vector<std::string> devices = get_worker_devices();
  predict_all_imgs(config, img_dir, result_dir, csv_result_file, args.create_label, devices);

  run_shell("cp data.yaml " + result_dir + "/data.yaml");

  std::string csv_file_path = result_dir + "/" + csv_result_file;
  std::string output_json_path = result_dir + "/predict.json";
  write_predictions_json(csv_file_path, output_json_path);
  std::cout << "JSON file has been created: " << output_json_path << "\n";

  if (args.create_label) {
    if (simple_labels) {
      simplify_labels(result_dir + "/labels");
    }
    label_clean_holes(result_dir + "/labels", /*dry_run=*/false, std::nullopt, std::nullopt);
  }

  if (!args.save_intermediate_images) {
    run_shell("rm -f " + output_folder + "/frame*.jpg");
    run_shell("rm -f " + output_folder + "/output_top_down_images/*.jpg");
    run_shell("rm -f " + output_folder + "/output_cropped_td_images/*.jpg");
    std::cout << "Intermediate images have been deleted.\n";
  }

  auto end_running_time = std::chrono::steady_clock::now();
  double total_seconds = std::chrono::duration<double>(end_running_time - start_running_time).count();
  std::cout << "Total running time: " << total_seconds << " seconds\n";

  return 0;
}
