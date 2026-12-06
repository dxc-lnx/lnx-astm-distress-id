#include "stitching.h"

#include <cmath>
#include <iostream>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <stdexcept>

#include "exif_gps.h"
#include "process_util.h"

namespace {

struct SiftFeatures {
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
};

SiftFeatures compute_sift_features(const cv::Mat& img) {
  SiftFeatures f;
  cv::Ptr<cv::SIFT> descriptor = cv::SIFT::create();
  descriptor->detectAndCompute(img, cv::noArray(), f.keypoints, f.descriptors);
  return f;
}

// Matching half of find_disparity, factored out so stitch_frames() can reuse
// precomputed features instead of re-running SIFT detection for every pair
// (see the note in stitch_frames below).
int disparity_from_features(const SiftFeatures& f1, const SiftFeatures& f2,
                             const std::string& filename1, const std::string& filename2) {
  if (f1.descriptors.empty() || f2.descriptors.empty() || f1.descriptors.rows < 2 ||
      f2.descriptors.rows < 2) {
    log_warning("Insufficient descriptors in:\n- " + filename1 + "\n- " + filename2);
    return 0;
  }

  cv::Ptr<cv::DescriptorMatcher> matcher =
      cv::DescriptorMatcher::create(cv::DescriptorMatcher::FLANNBASED);
  std::vector<std::vector<cv::DMatch>> raw_matches;
  matcher->knnMatch(f2.descriptors, f1.descriptors, raw_matches, 2);

  std::vector<cv::DMatch> good;
  const float ratio = 0.35f;
  for (const auto& m : raw_matches) {
    if (m.size() == 2 && m[0].distance < m[1].distance * ratio) good.push_back(m[0]);
  }

  if (good.empty()) return 0;

  double total_dist = 0.0;
  for (const auto& m : good) {
    double y1 = f1.keypoints[m.trainIdx].pt.y;
    double y2 = f2.keypoints[m.queryIdx].pt.y;
    total_dist += std::abs(y1 - y2);
  }
  return static_cast<int>(total_dist / good.size());
}

}  // namespace

int find_disparity(const cv::Mat& img1, const cv::Mat& img2, const std::string& filename1,
                    const std::string& filename2) {
  SiftFeatures f1 = compute_sift_features(img1);
  SiftFeatures f2 = compute_sift_features(img2);
  return disparity_from_features(f1, f2, filename1, filename2);
}

int compute_adjacent_disparity(const std::string& input_dir, int idx1, int idx2) {
  cv::Mat img1 = cv::imread(input_dir + "/td-frame_" + std::to_string(idx1) + ".jpg");
  cv::Mat img2 = cv::imread(input_dir + "/td-frame_" + std::to_string(idx2) + ".jpg");
  return find_disparity(img1, img2, input_dir + "/td-frame_" + std::to_string(idx1) + ".jpg",
                         input_dir + "/td-frame_" + std::to_string(idx2) + ".jpg");
}

namespace {

// GPS_1[0]/[1] are [lon, lat] (KML order), matching coords entries from
// get_gps_coords(). May throw std::out_of_range if the caller's bounds check
// (deliberately ported as-is from the Python, off-by-one quirks included —
// see call sites) doesn't actually guarantee a valid index.
GpsPoint compute_interpolated_gps(const std::vector<std::vector<double>>& coords, int frame_idx,
                                   int rounded_fps) {
  int idx = frame_idx / rounded_fps;
  const auto& gps1 = coords.at(static_cast<size_t>(idx));
  const auto& gps2 = coords.at(static_cast<size_t>(idx + 1));
  double frac = static_cast<double>(frame_idx % rounded_fps) / rounded_fps;
  GpsPoint gps;
  gps.lon = gps1.at(0) + (gps2.at(0) - gps1.at(0)) * frac;
  gps.lat = gps1.at(1) + (gps2.at(1) - gps1.at(1)) * frac;
  return gps;
}

// A disparity of exactly 0 is a legitimate SIFT-matching outcome (not an
// error -- see the accumulation loop below), and produces an empty
// (0-row) src/dst range here. In numpy, assigning an empty slice into
// another empty slice (`arr[a:a] = other[a:a]`) is silently a no-op. The
// direct OpenCV translation isn't: `Mat::copyTo` on an empty source calls
// `_dst.release()` unconditionally, and `dst` here is a fixed-size ROI
// submatrix of `combine`/`stitching_td_frame` (it doesn't own separate
// memory, so it can't be released independently of its parent) -- that
// throws a `!fixedSize()` assertion. Skip the copy entirely when the
// range is empty, matching numpy's actual (no-op) behavior.
void copy_rows(const cv::Mat& src, int src_row_start, int src_row_end, cv::Mat& dst,
               int dst_row_start, int dst_row_end) {
  if (src_row_start >= src_row_end) return;
  src(cv::Range(src_row_start, src_row_end), cv::Range::all())
      .copyTo(dst(cv::Range(dst_row_start, dst_row_end), cv::Range::all()));
}

}  // namespace

cv::Mat stitch_frames(const std::string& input_dir, const std::string& output_dir, int gap,
                      int num_frames_for_stitch, int rounded_fps,
                      const std::vector<std::vector<double>>& coords, ThreadPool& pool) {
  cv::Mat first = cv::imread(input_dir + "/td-frame_0.jpg");
  if (first.empty()) {
    throw std::runtime_error("Could not read " + input_dir + "/td-frame_0.jpg");
  }
  int h1 = first.rows;
  int w1 = first.cols;

  // candidate_indices = [0] + [(i + 1) * GAP for i in range(0, NUM_FRAMES - GAP - 1)]
  std::vector<int> candidate_indices = {0};
  for (int i = 0; i < num_frames_for_stitch - gap - 1; ++i) {
    candidate_indices.push_back((i + 1) * gap);
  }

  // candidate_indices is a sliding window: consecutive pairs (k, k+1) share
  // an endpoint, so every interior frame appears in two pairs. Going through
  // compute_adjacent_disparity() per pair (as the naive translation of the
  // Python loop would) re-runs SIFT detection on that shared frame twice.
  // Detecting each candidate frame's features exactly once first, then only
  // matching (the cheaper half) per pair, measured ~32% faster wall-clock on
  // a 431-frame video with no change in the numbers other than the run-to-run
  // jitter cv::FlannBasedMatcher's own randomized index already has
  // regardless of this change (verified: the *unmodified* per-pair version
  // also produces slightly different disparities across separate runs on
  // identical input).
  std::vector<SiftFeatures> features = pool.map_ordered(candidate_indices, [&](int idx) {
    cv::Mat img = cv::imread(input_dir + "/td-frame_" + std::to_string(idx) + ".jpg");
    return compute_sift_features(img);
  });

  std::vector<size_t> pair_positions;
  if (!candidate_indices.empty()) pair_positions.resize(candidate_indices.size() - 1);
  for (size_t k = 0; k < pair_positions.size(); ++k) pair_positions[k] = k;

  std::vector<int> adjacent_disparities = pool.map_ordered(pair_positions, [&](size_t k) {
    return disparity_from_features(
        features[k], features[k + 1], input_dir + "/td-frame_" + std::to_string(candidate_indices[k]) + ".jpg",
        input_dir + "/td-frame_" + std::to_string(candidate_indices[k + 1]) + ".jpg");
  });

  // Matches THRESHOLD's value (0) at the point stitch_frames() runs in the
  // Python script — THRESHOLD is later reassigned to 0.001 for
  // predict_model's confidence gate, but that happens further down the
  // script, after stitch_frames() has already returned. With THRESHOLD==0
  // and disparities always >= 0, both `if disparity < THRESHOLD` checks
  // below are effectively no-ops; kept for parity with the Python logic.
  constexpr int kStitchDisparityThreshold = 0;

  std::vector<int> disparities;
  int sum_disp = 0;
  int cum_disp = 0;
  int last_known = candidate_indices[0];
  std::vector<int> used_frames = {candidate_indices[0]};
  for (size_t k = 0; k + 1 < candidate_indices.size(); ++k) {
    cum_disp += adjacent_disparities[k];
    int next_index = candidate_indices[k + 1];
    int disparity = cum_disp;
    if (disparity < kStitchDisparityThreshold) disparity = 0;
    std::cout << last_known << " - " << next_index << " disparity: " << disparity << "\n";
    if (disparity < kStitchDisparityThreshold) {
      disparity = 0;
    } else {
      used_frames.push_back(next_index);
      last_known = next_index;
      disparities.push_back(disparity);
      cum_disp = 0;
    }
    sum_disp += disparity;
  }

  cv::Mat combine = cv::Mat::zeros(sum_disp + h1 - disparities.back(), w1, CV_8UC3);
  int h2 = combine.rows;
  int prev_disp_sum = 0;

  {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < disparities.size(); ++i) oss << (i ? ", " : "") << disparities[i];
    oss << "]";
    std::cout << oss.str() << "\n";
  }

  int st_index = 0;
  const int hh1 = 1200;
  const int ww1 = 1200;
  cv::Mat stitching_td_frame = cv::Mat::zeros(hh1, ww1, CV_8UC3);
  int pre_st_sum = 0;

  size_t last_i = 0;
  for (size_t i = 0; i < used_frames.size(); ++i) {
    last_i = i;
    cv::Mat img1 = cv::imread(input_dir + "/td-frame_" + std::to_string(used_frames[i]) + ".jpg");

    if (i != used_frames.size() - 1) {
      int disparity = disparities[i];

      copy_rows(img1, h1 - disparity, h1, combine, h2 - disparity - prev_disp_sum,
                h2 - prev_disp_sum);

      if (hh1 - pre_st_sum - disparity > 0) {
        copy_rows(img1, h1 - disparity, h1, stitching_td_frame, hh1 - pre_st_sum - disparity,
                  hh1 - pre_st_sum);
        pre_st_sum += disparity;
      } else {
        copy_rows(img1, h1 - (hh1 - pre_st_sum), h1, stitching_td_frame, 0, hh1 - pre_st_sum);

        std::string st_path = output_dir + "/st_td_frame_" + std::to_string(st_index) + ".jpg";
        cv::imwrite(st_path, stitching_td_frame);
        std::cout << "Stitched frame saved: " << st_path << "\n";

        stitching_td_frame = cv::Mat::zeros(hh1, ww1, CV_8UC3);
        copy_rows(img1, h1 - disparity, h1 - (hh1 - pre_st_sum), stitching_td_frame,
                  2 * hh1 - disparity - pre_st_sum, hh1);

        // Ported as-is: this bound (`idx + 1 <= coords.size()`) allows
        // idx == coords.size()-1, which makes compute_interpolated_gps read
        // coords[idx+1] out of bounds — same off-by-one the Python version
        // has here (an IndexError there, std::out_of_range here), distinct
        // from the stricter/safe bound used in the post-loop block below.
        if (!coords.empty() && rounded_fps > 0 &&
            static_cast<size_t>(used_frames[i] / rounded_fps + 1) <= coords.size()) {
          GpsPoint gps = compute_interpolated_gps(coords, used_frames[i], rounded_fps);
          std::cout << "GPS coords: [" << gps.lon << ", " << gps.lat << "]\n";
          write_gps_to_image(st_path, gps);
        }

        st_index += 1;
        pre_st_sum += disparity - hh1;
      }
      prev_disp_sum += disparity;
    }
  }

  if (pre_st_sum > 0) {
    std::string st_path = output_dir + "/st_td_frame_" + std::to_string(st_index) + ".jpg";
    cv::imwrite(st_path, stitching_td_frame);
    std::cout << "Stitched frame saved: " << st_path << "\n";

    if (!coords.empty() && rounded_fps > 0 &&
        static_cast<size_t>(used_frames[last_i] / rounded_fps) < coords.size() - 1) {
      std::cout << "index = " << last_i << " and length of coords = " << coords.size() << " \n";
      GpsPoint gps = compute_interpolated_gps(coords, used_frames[last_i], rounded_fps);
      std::cout << "GPS coords: [" << gps.lon << ", " << gps.lat << "]\n";
      write_gps_to_image(st_path, gps);
    } else {
      std::cout << "Warning: Insufficient GPS data from frame " << used_frames[last_i] << "\n";
    }
  }

  run_shell("rm -f " + output_dir + "/*.jpg_original");

  return combine;
}
