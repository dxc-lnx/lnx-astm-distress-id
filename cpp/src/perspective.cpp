#include "perspective.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#ifdef IMAGE_PRO_HAVE_OPENCV_CUDA
// Deliberately not including cudaarithm.hpp/cudaimgproc.hpp: see the note
// on process_image_file_gpu below -- merely linking cv::cuda::cvtColor or
// cv::cuda::threshold (even unused) breaks CUDA device enumeration for the
// whole process on this machine, so this file only uses cudawarping's
// warpPerspective.
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudawarping.hpp>
#endif

namespace fs = std::filesystem;

namespace {

bool ends_with_ci(const std::string& s, const std::string& suffix) {
  if (s.size() < suffix.size()) return false;
  return std::equal(suffix.rbegin(), suffix.rend(), s.rbegin(),
                     [](char a, char b) { return std::tolower(a) == std::tolower(b); });
}

#ifdef IMAGE_PRO_HAVE_OPENCV_CUDA
// Checked once (cv::cuda::getCudaEnabledDeviceCount() opens/queries the
// driver): compiled with CUDA support is necessary but not sufficient --
// this also confirms a CUDA device is actually present at runtime, so a
// binary built on a GPU machine still runs correctly (just CPU-only for
// this stage) on one without.
bool gpu_available() {
  static const bool available = cv::cuda::getCudaEnabledDeviceCount() > 0;
  return available;
}
#endif

}  // namespace

cv::Mat perspective_to_topdown(const cv::Mat& image, const std::array<cv::Point2f, 4>& pts1,
                                const std::array<cv::Point2f, 4>& pts2) {
  cv::Mat transformation_matrix = cv::getPerspectiveTransform(pts1.data(), pts2.data());

  int output_width = static_cast<int>(std::sqrt(std::pow(pts2[0].x - pts2[1].x, 2) +
                                                  std::pow(pts2[0].y - pts2[1].y, 2))) *
                      6;
  int output_height = static_cast<int>(std::sqrt(std::pow(pts2[1].x - pts2[2].x, 2) +
                                                   std::pow(pts2[1].y - pts2[2].y, 2))) *
                       6;

  cv::Mat top_down_image;
  cv::warpPerspective(image, top_down_image, transformation_matrix,
                       cv::Size(output_width, output_height));
  return top_down_image;
}

bool is_image_file(const std::string& filename) {
  static const std::array<const char*, 5> exts = {".jpg", ".jpeg", ".png", ".gif", ".bmp"};
  for (const char* ext : exts) {
    if (ends_with_ci(filename, ext)) return true;
  }
  return false;
}

namespace {

// output_width/output_height match perspective_to_topdown()'s geometry
// (6x the pts2 edge lengths); shared by both the CPU and GPU paths so they
// stay in lock-step if that formula ever changes.
void topdown_output_size(const std::array<cv::Point2f, 4>& pts2, int& output_width,
                          int& output_height) {
  output_width = static_cast<int>(std::sqrt(std::pow(pts2[0].x - pts2[1].x, 2) +
                                             std::pow(pts2[0].y - pts2[1].y, 2))) *
                 6;
  output_height = static_cast<int>(std::sqrt(std::pow(pts2[1].x - pts2[2].x, 2) +
                                              std::pow(pts2[1].y - pts2[2].y, 2))) *
                  6;
}

// Same result as `cv::boundingRect(nonzero_points)` after `cv::findNonZero`
// (the minimal rectangle enclosing every nonzero pixel of a single-channel
// 0/255 mask), computed without materializing a point for every one of the
// (potentially tens of millions of) nonzero pixels -- the topdown canvas
// here can be 100+ megapixels (pts2 edge lengths * 6, per
// topdown_output_size), and findNonZero's vector of cv::Point ends up being
// the single largest cost in this whole function (profiled ~2.4x slower
// than this scan on a real frame). Verified to return byte-identical
// rectangles to the findNonZero+boundingRect it replaces.
cv::Rect bbox_of_nonzero(const cv::Mat& mask) {
  int h = mask.rows, w = mask.cols;
  int top = -1, bottom = -1, left = w, right = -1;
  for (int y = 0; y < h; ++y) {
    const uchar* row = mask.ptr<uchar>(y);
    int row_left = -1, row_right = -1;
    for (int x = 0; x < w; ++x) {
      if (row[x]) {
        if (row_left < 0) row_left = x;
        row_right = x;
      }
    }
    if (row_left >= 0) {
      if (top < 0) top = y;
      bottom = y;
      if (row_left < left) left = row_left;
      if (row_right > right) right = row_right;
    }
  }
  if (top < 0) return cv::Rect();
  return cv::Rect(left, top, right - left + 1, bottom - top + 1);
}

void process_image_file_cpu(const std::string& filename, const std::string& file_path,
                             const std::string& output_folder, const std::array<cv::Point2f, 4>& pts1,
                             const std::array<cv::Point2f, 4>& pts2) {
  cv::Mat image = cv::imread(file_path);
  if (image.empty()) throw std::runtime_error("could not read image");

  cv::Mat top_down_image = perspective_to_topdown(image, pts1, pts2);

  cv::Mat gray;
  cv::cvtColor(top_down_image, gray, cv::COLOR_BGR2GRAY);
  cv::Mat binary_mask;
  cv::threshold(gray, binary_mask, 1, 255, cv::THRESH_BINARY);

  cv::Rect bbox = bbox_of_nonzero(binary_mask);

  cv::Mat trimmed_top_down_image = top_down_image(bbox);
  cv::imwrite(output_folder + "/td-" + filename, trimmed_top_down_image);
  std::cout << "Processing: " << file_path << "\n";
}

#ifdef IMAGE_PRO_HAVE_OPENCV_CUDA
// Same computation as process_image_file_cpu, but the warp itself (by far
// the most expensive step here -- a full resampling of a multi-megapixel
// frame) runs on the GPU via cv::cuda::warpPerspective. cvtColor/threshold/
// findNonZero/boundingRect stay on CPU, on the much smaller already-warped
// output.
//
// NOTE: cv::cuda::cvtColor and cv::cuda::threshold are deliberately NOT
// used here, despite existing in cudaimgproc/cudaarithm: on this machine,
// merely linking either of them into the binary (even if never called --
// verified with a minimal repro isolating cvtColor/threshold from
// warpPerspective) breaks cv::cuda::getCudaEnabledDeviceCount() /
// GpuMat::upload for the *whole process* ("no CUDA-capable device is
// detected"), while warpPerspective alone is unaffected. This reproduced
// consistently under WSL2 with OpenCV 4.10.0 + CUDA 12.0; likely an NPP
// (NVIDIA Performance Primitives) static-initialization conflict specific
// to this environment, not a bug in this code. If moving to a different
// OpenCV/CUDA/OS combination fixes it upstream, cvtColor/threshold could
// move to the GPU too -- but verify with the same kind of isolated linking
// test before doing so, since the failure is otherwise silent (0 devices
// detected, not a build error).
void process_image_file_gpu(const std::string& filename, const std::string& file_path,
                             const std::string& output_folder, const std::array<cv::Point2f, 4>& pts1,
                             const std::array<cv::Point2f, 4>& pts2) {
  cv::Mat image = cv::imread(file_path);
  if (image.empty()) throw std::runtime_error("could not read image");

  cv::Mat transformation_matrix = cv::getPerspectiveTransform(pts1.data(), pts2.data());
  int output_width, output_height;
  topdown_output_size(pts2, output_width, output_height);

  // thread_local, not local: this function runs once per frame across the
  // thread pool. A fresh GpuMat/the implicit null stream on every call meant
  // every single frame paid for a cudaMalloc+cudaFree (a synchronizing
  // allocation, serializing against *all* CUDA work on the device, not just
  // this thread's) and ran on the legacy default stream (which serializes
  // against every other thread also using it) -- together forcing the whole
  // thread pool's GPU work to run essentially one frame at a time, with the
  // GPU idle between each tiny warp kernel waiting on CPU-side alloc/sync.
  // That's why utilization stayed under 10% despite many worker threads.
  // Reusing a per-thread stream + buffers (same size every call, since a
  // given video's frames and topdown_output_size() don't change mid-run, so
  // upload()/create() only reallocates once) lets the pool's threads issue
  // and overlap GPU work independently.
  thread_local cv::cuda::Stream stream;
  thread_local cv::cuda::GpuMat gpu_image, gpu_top_down;
  // Page-locked (pinned) download destination, reused across calls like the
  // GpuMat buffers above. A plain cv::Mat destination forces the driver
  // through a pageable-memory staging copy for the D2H transfer; on this
  // machine that measured ~4x slower than downloading into pinned memory
  // for a topdown canvas this size (profiled: ~230-290ms pageable vs
  // ~70ms pinned for a 7200x14400 frame). HostMem::download() only
  // reallocates if size/type differs from what it already holds, so this
  // stays a one-time cost per thread, same as the GpuMat buffers.
  thread_local cv::cuda::HostMem pinned_top_down(cv::cuda::HostMem::PAGE_LOCKED);

  gpu_image.upload(image, stream);
  cv::cuda::warpPerspective(gpu_image, gpu_top_down, transformation_matrix,
                             cv::Size(output_width, output_height), cv::INTER_LINEAR,
                             cv::BORDER_CONSTANT, cv::Scalar(), stream);
  gpu_top_down.download(pinned_top_down, stream);
  stream.waitForCompletion();
  // Zero-copy view over the pinned buffer above -- only ever read from
  // below (as a source for cvtColor and as the base of the ROI ultimately
  // passed to imwrite), never a copyTo/split destination, so it doesn't hit
  // the fixed-size-Mat pitfalls this codebase has run into elsewhere (see
  // stitching.cpp's copy_rows).
  cv::Mat top_down_image = pinned_top_down.createMatHeader();

  cv::Mat gray;
  cv::cvtColor(top_down_image, gray, cv::COLOR_BGR2GRAY);
  cv::Mat binary_mask;
  cv::threshold(gray, binary_mask, 1, 255, cv::THRESH_BINARY);

  cv::Rect bbox = bbox_of_nonzero(binary_mask);

  cv::Mat trimmed_top_down_image = top_down_image(bbox);
  cv::imwrite(output_folder + "/td-" + filename, trimmed_top_down_image);
  std::cout << "Processing: " << file_path << " (GPU)\n";
}
#endif

void process_image_file(const std::string& filename, const std::string& file_path,
                         const std::string& output_folder, const std::array<cv::Point2f, 4>& pts1,
                         const std::array<cv::Point2f, 4>& pts2) {
  try {
#ifdef IMAGE_PRO_HAVE_OPENCV_CUDA
    if (gpu_available()) {
      process_image_file_gpu(filename, file_path, output_folder, pts1, pts2);
      return;
    }
#endif
    process_image_file_cpu(filename, file_path, output_folder, pts1, pts2);
  } catch (const std::exception& e) {
    std::cout << "Skipping " << filename << ": " << e.what() << "\n";
  }
}

}  // namespace

void process_all_image_files(const std::string& folder_path, const std::string& output_folder,
                              const std::array<cv::Point2f, 4>& pts1,
                              const std::array<cv::Point2f, 4>& pts2, ThreadPool& pool) {
  fs::create_directories(output_folder);

  std::vector<std::string> filenames;
  for (const auto& entry : fs::directory_iterator(folder_path)) {
    if (entry.is_regular_file() && is_image_file(entry.path().filename().string())) {
      filenames.push_back(entry.path().filename().string());
    }
  }

  pool.for_each(filenames, [&](const std::string& filename) {
    process_image_file(filename, folder_path + "/" + filename, output_folder, pts1, pts2);
  });
}

std::pair<std::optional<int>, std::optional<int>> detect_non_blank_line_and_column(
    const std::string& image_path, int min_width) {
  cv::Mat image = cv::imread(image_path);
  if (image.empty()) throw std::runtime_error("Could not open image: " + image_path);

  int width = image.cols;
  int height = image.rows;
  const cv::Vec3b zero(0, 0, 0);

  for (int y = height - 1; y >= 0; --y) {
    const cv::Vec3b* row = image.ptr<cv::Vec3b>(y);
    int non_blank_count = 0;
    for (int x = 0; x < width; ++x) {
      if (row[x] != zero) ++non_blank_count;
    }
    if (non_blank_count >= min_width) {
      for (int x = 0; x < width; ++x) {
        if (row[x] != zero) {
          return {y, x};
        }
      }
    }
  }
  return {std::nullopt, std::nullopt};
}

void crop_single_image(const std::string& filename, const std::string& input_folder,
                        const std::string& output_folder, int height, int x1, int x2) {
  std::string file_path = input_folder + "/" + filename;
  try {
    cv::Mat image = cv::imread(file_path);
    if (image.empty()) {
      std::cout << "[ERROR] Could not read image: " << filename << "\n";
      return;
    }
    int img_h = image.rows;
    int img_w = image.cols;
    int crop_width = x2 - x1;

    if (height <= 0) {
      std::cout << "[SKIP] Invalid height=" << height << ": " << filename << "\n";
      return;
    }
    if (crop_width <= 0) {
      std::cout << "[SKIP] Invalid x range: x1=" << x1 << ", x2=" << x2 << ": " << filename
                 << "\n";
      return;
    }
    if (x1 < 0 || x2 > img_w) {
      std::cout << "[SKIP] x range outside image width " << img_w << ": x1=" << x1
                 << ", x2=" << x2 << ": " << filename << "\n";
      return;
    }
    if (height > img_h) {
      std::cout << "[SKIP] height=" << height << " exceeds image height " << img_h << ": "
                 << filename << "\n";
      return;
    }

    int y1, y2;
    if (height <= crop_width) {
      y1 = 0;
      y2 = height;
    } else {
      y1 = height - crop_width;
      y2 = height;
    }

    cv::Mat crop = image(cv::Range(y1, y2), cv::Range(x1, x2));
    if (crop.empty()) {
      std::cout << "[SKIP] Empty crop: " << filename << "\n";
      std::cout << "       image shape=(" << img_h << "," << img_w << "," << image.channels()
                 << "), y1=" << y1 << ", y2=" << y2 << ", x1=" << x1 << ", x2=" << x2 << "\n";
      return;
    }

    std::string output_path = output_folder + "/" + filename;
    if (cv::imwrite(output_path, crop)) {
      std::cout << "Cropped image saved: " << filename << "\n";
    } else {
      std::cout << "[ERROR] Failed to save cropped image: " << filename << "\n";
    }
  } catch (const std::exception& e) {
    std::cout << "[ERROR] Exception processing " << filename << ": " << e.what() << "\n";
  }
}

void crop_all_images_2(const std::string& input_folder, const std::string& output_folder,
                        int height, int x1, int x2, ThreadPool& pool) {
  fs::create_directories(output_folder);

  std::vector<std::string> filenames;
  for (const auto& entry : fs::directory_iterator(input_folder)) {
    if (!entry.is_regular_file()) continue;
    std::string name = entry.path().filename().string();
    if (ends_with_ci(name, ".jpg") || ends_with_ci(name, ".jpeg") || ends_with_ci(name, ".png")) {
      filenames.push_back(name);
    }
  }

  pool.for_each(filenames, [&](const std::string& filename) {
    crop_single_image(filename, input_folder, output_folder, height, x1, x2);
  });
}
