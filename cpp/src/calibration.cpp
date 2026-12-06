#include "calibration.h"

#include <fstream>
#include <regex>
#include <stdexcept>
#include <vector>

namespace {

std::string value_after_colon(const std::string& line) {
  auto pos = line.find(':');
  if (pos == std::string::npos) {
    throw std::runtime_error("calibration_para.txt: expected 'key: value' line, got: " + line);
  }
  std::string value = line.substr(pos + 1);
  // trim
  size_t start = value.find_first_not_of(" \t\r\n");
  size_t end = value.find_last_not_of(" \t\r\n");
  if (start == std::string::npos) return "";
  return value.substr(start, end - start + 1);
}

std::vector<cv::Point2f> parse_point_list(const std::string& text) {
  static const std::regex pair_re(R"(\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\))");
  std::vector<cv::Point2f> points;
  for (auto it = std::sregex_iterator(text.begin(), text.end(), pair_re);
       it != std::sregex_iterator(); ++it) {
    const std::smatch& m = *it;
    points.emplace_back(std::stof(m[1].str()), std::stof(m[2].str()));
  }
  return points;
}

std::vector<int> parse_int_list(const std::string& text) {
  static const std::regex num_re(R"(-?\d+)");
  std::vector<int> nums;
  for (auto it = std::sregex_iterator(text.begin(), text.end(), num_re);
       it != std::sregex_iterator(); ++it) {
    nums.push_back(std::stoi((*it).str()));
  }
  return nums;
}

template <size_t N, class T>
std::array<T, N> to_array(const std::vector<T>& v, const char* what) {
  if (v.size() < N) {
    throw std::runtime_error(std::string("calibration_para.txt: expected ") + std::to_string(N) +
                              " values for " + what + ", got " + std::to_string(v.size()));
  }
  std::array<T, N> arr{};
  for (size_t i = 0; i < N; ++i) arr[i] = v[i];
  return arr;
}

}  // namespace

Calibration load_calibration(const std::string& file_path, int frame_width) {
  std::ifstream file(file_path);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open calibration file: " + file_path);
  }

  std::vector<std::string> lines;
  std::string line;
  while (std::getline(file, line)) lines.push_back(line);

  // Mirrors Python's `file.readlines()[1:4]`: skip the header line, take the
  // next three (pts1, pts2, roi_list).
  if (lines.size() < 4) {
    throw std::runtime_error("calibration_para.txt has too few lines: " + file_path);
  }

  Calibration cal;
  cal.pts1 = to_array<4>(parse_point_list(value_after_colon(lines[1])), "pts1");
  cal.pts2 = to_array<4>(parse_point_list(value_after_colon(lines[2])), "pts2");
  cal.roi_list = to_array<4>(parse_int_list(value_after_colon(lines[3])), "roi_list");
  cal.roi_list[0] -= frame_width;

  return cal;
}
