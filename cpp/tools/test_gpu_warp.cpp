// Ad-hoc manual test (not part of the CMake build): compares the CPU and
// GPU perspective_to_topdown paths on a real frame for correctness (not
// just "does it compile"), using a real calibration file's pts1/pts2.
#include <iostream>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudawarping.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "calibration.h"
#include "perspective.h"

int main(int argc, char** argv) {
  std::cout.setf(std::ios::unitbuf);  // flush after every << for crash debugging
  if (argc < 4) {
    std::cerr << "usage: test_gpu_warp <calibration_para.txt> <frame_width> <image.jpg>\n";
    return 1;
  }
  std::string cal_path = argv[1];
  int frame_width = std::stoi(argv[2]);
  std::string image_path = argv[3];

  Calibration cal = load_calibration(cal_path, frame_width);
  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    std::cerr << "could not read image\n";
    return 1;
  }
  std::cout << "input: " << image.cols << "x" << image.rows << "\n";
  std::cout << "cuda devices: " << cv::cuda::getCudaEnabledDeviceCount() << "\n";

  // CPU path (public function).
  cv::Mat cpu_result = perspective_to_topdown(image, cal.pts1, cal.pts2);
  std::cout << "CPU top-down: " << cpu_result.cols << "x" << cpu_result.rows << "\n";

  // GPU path, inlined here the same way perspective.cpp's process_image_file_gpu does it.
  cv::Mat transformation_matrix = cv::getPerspectiveTransform(cal.pts1.data(), cal.pts2.data());
  int output_width = static_cast<int>(std::sqrt(std::pow(cal.pts2[0].x - cal.pts2[1].x, 2) +
                                                  std::pow(cal.pts2[0].y - cal.pts2[1].y, 2))) *
                      6;
  int output_height = static_cast<int>(std::sqrt(std::pow(cal.pts2[1].x - cal.pts2[2].x, 2) +
                                                   std::pow(cal.pts2[1].y - cal.pts2[2].y, 2))) *
                       6;

  cv::cuda::GpuMat gpu_image, gpu_top_down;
  gpu_image.upload(image);
  cv::cuda::warpPerspective(gpu_image, gpu_top_down, transformation_matrix,
                             cv::Size(output_width, output_height));
  cv::Mat gpu_result;
  gpu_top_down.download(gpu_result);
  std::cout << "GPU top-down: " << gpu_result.cols << "x" << gpu_result.rows << "\n";

  // Compare.
  if (cpu_result.size() != gpu_result.size() || cpu_result.type() != gpu_result.type()) {
    std::cout << "MISMATCH: size/type differ\n";
    return 1;
  }
  cv::Mat diff;
  cv::absdiff(cpu_result, gpu_result, diff);
  cv::Mat diff_gray;
  cv::cvtColor(diff, diff_gray, cv::COLOR_BGR2GRAY);
  double max_diff;
  cv::minMaxLoc(diff_gray, nullptr, &max_diff);
  int nonzero = cv::countNonZero(diff_gray);
  double pct_differing = 100.0 * nonzero / (diff_gray.rows * diff_gray.cols);
  std::cout << "max pixel diff: " << max_diff << " / 255\n";
  std::cout << "pixels differing at all: " << nonzero << " (" << pct_differing << "%)\n";

  // Also sanity-check the full pipeline's threshold+bbox trim step matches
  // (both run on CPU post-download now -- see perspective.cpp's
  // process_image_file_gpu note on why cv::cuda::cvtColor/threshold aren't
  // used).
  cv::Mat cpu_gray, cpu_bin;
  cv::cvtColor(cpu_result, cpu_gray, cv::COLOR_BGR2GRAY);
  cv::threshold(cpu_gray, cpu_bin, 1, 255, cv::THRESH_BINARY);
  std::vector<cv::Point> cpu_nz;
  cv::findNonZero(cpu_bin, cpu_nz);
  cv::Rect cpu_bbox = cv::boundingRect(cpu_nz);

  cv::Mat gpu_gray, gpu_bin;
  cv::cvtColor(gpu_result, gpu_gray, cv::COLOR_BGR2GRAY);
  cv::threshold(gpu_gray, gpu_bin, 1, 255, cv::THRESH_BINARY);
  std::vector<cv::Point> gpu_nz;
  cv::findNonZero(gpu_bin, gpu_nz);
  cv::Rect gpu_bbox = cv::boundingRect(gpu_nz);

  std::cout << "CPU bbox: " << cpu_bbox << "\n";
  std::cout << "GPU bbox: " << gpu_bbox << "\n";
  std::cout << (cpu_bbox == gpu_bbox ? "bbox MATCH\n" : "bbox DIFFERS\n");

  return 0;
}
