#include "simplify_labels.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <sstream>

namespace fs = std::filesystem;

namespace {

std::string trim(const std::string& s) {
  size_t start = s.find_first_not_of(" \t\r\n");
  size_t end = s.find_last_not_of(" \t\r\n");
  if (start == std::string::npos) return "";
  return s.substr(start, end - start + 1);
}

double point_to_line_distance(const cv::Point2d& point, const cv::Point2d& line_start,
                               const cv::Point2d& line_end) {
  cv::Point2d line_vec = line_end - line_start;
  cv::Point2d point_vec = point - line_start;
  double line_len_sq = line_vec.dot(line_vec);
  if (line_len_sq == 0.0) {
    cv::Point2d diff = point - line_start;
    return std::sqrt(diff.dot(diff));
  }
  double t = point_vec.dot(line_vec) / line_len_sq;
  t = std::clamp(t, 0.0, 1.0);
  cv::Point2d closest = line_start + t * line_vec;
  cv::Point2d diff = point - closest;
  return std::sqrt(diff.dot(diff));
}

std::vector<cv::Point2d> douglas_peucker_simplify(const std::vector<cv::Point2d>& points,
                                                    double epsilon) {
  if (points.size() <= 2) return points;

  double max_dist = 0.0;
  size_t max_idx = 0;
  const cv::Point2d& first = points.front();
  const cv::Point2d& last = points.back();
  for (size_t i = 1; i + 1 < points.size(); ++i) {
    double d = point_to_line_distance(points[i], first, last);
    if (d > max_dist) {
      max_dist = d;
      max_idx = i;
    }
  }

  if (max_dist > epsilon) {
    std::vector<cv::Point2d> left(points.begin(), points.begin() + max_idx + 1);
    std::vector<cv::Point2d> right(points.begin() + max_idx, points.end());
    std::vector<cv::Point2d> left_simplified = douglas_peucker_simplify(left, epsilon);
    std::vector<cv::Point2d> right_simplified = douglas_peucker_simplify(right, epsilon);
    left_simplified.pop_back();  // drop the duplicate point at max_idx
    left_simplified.insert(left_simplified.end(), right_simplified.begin(),
                            right_simplified.end());
    return left_simplified;
  }
  return {first, last};
}

std::vector<double> simplify_polygon(const std::vector<double>& coords, double epsilon,
                                      int min_vertices) {
  if (coords.size() < 6) return coords;

  std::vector<cv::Point2d> points;
  for (size_t i = 0; i + 1 < coords.size(); i += 2) points.emplace_back(coords[i], coords[i + 1]);

  std::vector<cv::Point2d> simplified = douglas_peucker_simplify(points, epsilon);

  if (static_cast<int>(simplified.size()) < min_vertices) {
    if (static_cast<int>(points.size()) > min_vertices) {
      std::vector<cv::Point2d> chosen;
      for (int k = 0; k < min_vertices; ++k) {
        double idx_f = (min_vertices == 1)
                           ? 0.0
                           : static_cast<double>(k) * (points.size() - 1) / (min_vertices - 1);
        chosen.push_back(points[static_cast<size_t>(idx_f)]);  // truncation, matches np astype(int)
      }
      simplified = chosen;
    } else {
      simplified = points;
    }
  }

  std::vector<double> flat;
  flat.reserve(simplified.size() * 2);
  for (auto& p : simplified) {
    flat.push_back(p.x);
    flat.push_back(p.y);
  }
  return flat;
}

double calculate_polygon_area(const std::vector<double>& coords) {
  if (coords.size() < 6) return 0.0;
  std::vector<cv::Point2d> points;
  for (size_t i = 0; i + 1 < coords.size(); i += 2) points.emplace_back(coords[i], coords[i + 1]);
  size_t n = points.size();
  double area = 0.0;
  for (size_t i = 0; i < n; ++i) {
    size_t j = (i + 1) % n;
    area += points[i].x * points[j].y;
    area -= points[j].x * points[i].y;
  }
  return std::abs(area) / 2.0;
}

struct CleanStats {
  int removed_count = 0;
  int kept_count = 0;
  long long total_vertices_before = 0;
  long long total_vertices_after = 0;
  double total_area_before = 0.0;
  double total_area_after = 0.0;
};

CleanStats clean_label_file(const std::string& file_path, const std::set<int>& classes_to_filter,
                             double min_area, bool simplify, double simplify_epsilon,
                             int min_vertices, const std::optional<std::set<int>>& simplify_class_ids,
                             double max_area_change_ratio) {
  std::ifstream in(file_path);
  std::vector<std::string> lines;
  std::string raw;
  while (std::getline(in, raw)) lines.push_back(raw);
  in.close();

  std::vector<std::string> cleaned_lines;
  CleanStats stats;

  for (const auto& raw_line : lines) {
    std::string line = trim(raw_line);
    if (line.empty()) {
      cleaned_lines.push_back(line);
      continue;
    }

    std::istringstream iss(line);
    std::vector<std::string> parts;
    std::string tok;
    while (iss >> tok) parts.push_back(tok);
    if (parts.size() < 3) {
      cleaned_lines.push_back(line);
      continue;
    }

    int class_id = std::stoi(parts[0]);
    std::vector<double> coords;
    coords.reserve(parts.size() - 1);
    for (size_t i = 1; i < parts.size(); ++i) coords.push_back(std::stod(parts[i]));

    int original_vertices = static_cast<int>(coords.size() / 2);
    double original_area = calculate_polygon_area(coords);
    stats.total_vertices_before += original_vertices;
    stats.total_area_before += original_area;

    if (classes_to_filter.count(class_id) && original_area < min_area) {
      stats.removed_count++;
      continue;
    }

    bool should_simplify_this_class =
        !simplify_class_ids.has_value() || simplify_class_ids->count(class_id) != 0;
    if (simplify && should_simplify_this_class && original_vertices > min_vertices) {
      std::vector<double> simplified_coords = simplify_polygon(coords, simplify_epsilon, min_vertices);
      int simplified_vertices = static_cast<int>(simplified_coords.size() / 2);
      double simplified_area = calculate_polygon_area(simplified_coords);
      if (simplified_area > 0 &&
          std::abs(simplified_area - original_area) / original_area < max_area_change_ratio) {
        coords = simplified_coords;
        stats.total_vertices_after += simplified_vertices;
        stats.total_area_after += simplified_area;
      } else {
        stats.total_vertices_after += original_vertices;
        stats.total_area_after += original_area;
      }
    } else {
      stats.total_vertices_after += original_vertices;
      stats.total_area_after += original_area;
    }

    std::ostringstream oss;
    oss << class_id;
    for (double c : coords) {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.6f", c);
      oss << ' ' << buf;
    }
    cleaned_lines.push_back(oss.str());
  }

  std::vector<std::string> non_empty, empty_lines;
  for (auto& l : cleaned_lines) {
    if (trim(l).empty())
      empty_lines.push_back(l);
    else
      non_empty.push_back(l);
  }

  auto get_class_id = [](const std::string& line) -> int {
    std::istringstream iss(line);
    std::string first;
    if (iss >> first) {
      try {
        return std::stoi(first);
      } catch (...) {
        return -1;
      }
    }
    return -1;
  };
  std::stable_sort(non_empty.begin(), non_empty.end(),
                    [&](const std::string& a, const std::string& b) {
                      return get_class_id(a) > get_class_id(b);
                    });

  std::vector<std::string> sorted_lines = non_empty;
  sorted_lines.insert(sorted_lines.end(), empty_lines.begin(), empty_lines.end());

  std::ofstream out(file_path);
  for (const auto& l : sorted_lines) out << l << "\n";

  stats.kept_count = static_cast<int>(sorted_lines.size());
  return stats;
}

}  // namespace

void simplify_labels(const std::string& labels_dir, std::optional<std::set<int>> simplify_class_ids,
                      double simplify_epsilon, int min_vertices, double max_area_change_ratio) {
  const std::set<int> classes_to_filter = {3, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16};
  const double min_area = 0.005;

  std::vector<fs::path> txt_files;
  for (const auto& entry : fs::directory_iterator(labels_dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".txt") {
      txt_files.push_back(entry.path());
    }
  }
  std::cout << "Found " << txt_files.size() << " label files to process\n";
  std::cout << "Polygon simplification: Enabled (epsilon=" << simplify_epsilon
            << ", min_vertices=" << min_vertices << ")\n";

  int total_removed = 0, total_kept = 0, files_processed = 0;
  long long total_vertices_before = 0, total_vertices_after = 0;
  double total_area_before = 0.0, total_area_after = 0.0;

  for (const auto& txt_file : txt_files) {
    try {
      CleanStats s = clean_label_file(txt_file.string(), classes_to_filter, min_area, true,
                                       simplify_epsilon, min_vertices, simplify_class_ids,
                                       max_area_change_ratio);
      total_removed += s.removed_count;
      total_kept += s.kept_count;
      total_vertices_before += s.total_vertices_before;
      total_vertices_after += s.total_vertices_after;
      total_area_before += s.total_area_before;
      total_area_after += s.total_area_after;
      files_processed++;

      if (s.removed_count > 0 || s.total_vertices_before > s.total_vertices_after) {
        std::ostringstream msg;
        msg << "  " << txt_file.filename().string() << ": Removed " << s.removed_count
            << " line(s), Kept " << s.kept_count << " line(s)";
        if (s.total_vertices_before > s.total_vertices_after) {
          double reduction = s.total_vertices_before > 0
                                  ? static_cast<double>(s.total_vertices_before - s.total_vertices_after) /
                                        s.total_vertices_before * 100
                                  : 0;
          msg << ", Vertices: " << s.total_vertices_before << " -> " << s.total_vertices_after
              << " (" << std::fixed << std::setprecision(1) << reduction << "% reduction)";
        }
        std::cout << msg.str() << "\n";
      }
    } catch (const std::exception& e) {
      std::cout << "Error processing " << txt_file.filename().string() << ": " << e.what() << "\n";
    }
  }

  std::cout << "\nSummary:\n";
  std::cout << "  Files processed: " << files_processed << "\n";
  std::cout << "  Total lines removed: " << total_removed << "\n";
  std::cout << "  Total lines kept: " << total_kept << "\n";
  std::cout << "  Minimum area threshold: " << min_area << "\n";

  double vertex_reduction =
      total_vertices_before > 0
          ? static_cast<double>(total_vertices_before - total_vertices_after) / total_vertices_before * 100
          : 0;
  double area_change =
      total_area_before > 0 ? (total_area_after - total_area_before) / total_area_before * 100 : 0;
  std::cout << "\nSimplification Statistics:\n";
  std::cout << "  Total vertices: " << total_vertices_before << " -> " << total_vertices_after
            << " (" << std::fixed << std::setprecision(1) << vertex_reduction << "% reduction)\n";
  std::cout << "  Total area: " << std::fixed << std::setprecision(6) << total_area_before << " -> "
            << total_area_after << " (" << std::showpos << std::setprecision(2) << area_change
            << std::noshowpos << "% change)\n";
  std::cout << "  Minimum vertices: " << min_vertices << "\n";
}
