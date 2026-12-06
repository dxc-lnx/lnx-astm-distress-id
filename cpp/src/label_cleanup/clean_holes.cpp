#include "clean_holes.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

namespace {

const std::set<int> kDefaultHoleClasses = {0, 2, 3, 4, 5, 12, 13, 14, 15, 16};
constexpr double kBridgeMaxDist = 0.002;
constexpr double kBridgeStep = 0.002;

std::string trim(const std::string& s) {
  size_t start = s.find_first_not_of(" \t\r\n");
  size_t end = s.find_last_not_of(" \t\r\n");
  if (start == std::string::npos) return "";
  return s.substr(start, end - start + 1);
}

struct PolygonRecord {
  int class_id = 0;
  std::vector<cv::Point2d> points;
  int line_index = 0;
};

std::optional<PolygonRecord> parse_line(const std::string& raw_line, int line_index) {
  std::string stripped = trim(raw_line);
  if (stripped.empty()) return std::nullopt;

  std::istringstream iss(stripped);
  std::vector<std::string> parts;
  std::string tok;
  while (iss >> tok) parts.push_back(tok);
  if (parts.size() < 3) return std::nullopt;

  int class_id;
  try {
    class_id = std::stoi(parts[0]);
  } catch (...) {
    return std::nullopt;
  }

  std::vector<double> coords;
  try {
    for (size_t i = 1; i < parts.size(); ++i) coords.push_back(std::stod(parts[i]));
  } catch (...) {
    return std::nullopt;
  }
  if (coords.size() % 2 != 0 || coords.size() < 6) return std::nullopt;

  PolygonRecord rec;
  rec.class_id = class_id;
  rec.line_index = line_index;
  for (size_t i = 0; i + 1 < coords.size(); i += 2) rec.points.emplace_back(coords[i], coords[i + 1]);
  return rec;
}

bool polygon_contains_polygon(const std::vector<cv::Point2d>& outer,
                               const std::vector<cv::Point2d>& inner) {
  if (outer.size() < 3 || inner.size() < 3) return false;

  std::vector<cv::Point2f> outer_f;
  outer_f.reserve(outer.size());
  for (auto& p : outer) outer_f.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));

  for (auto& p : inner) {
    double res = cv::pointPolygonTest(outer_f, cv::Point2f(static_cast<float>(p.x), static_cast<float>(p.y)),
                                       false);
    if (res <= 0) return false;  // must be strictly inside, matching shapely's contains()
  }
  return true;
}

// Equivalent to pairwise_closest_vertices(outer, inner)[0]: the globally
// closest (outer_idx, inner_idx) pair, first-occurrence tie-broken in the
// same row-major (outer varies slower) order numpy's ravel()+argsort gives.
std::tuple<int, int, double> closest_vertex_pair(const std::vector<cv::Point2d>& outer,
                                                   const std::vector<cv::Point2d>& inner) {
  int best_o = 0, best_i = 0;
  double best_d = std::numeric_limits<double>::infinity();
  for (size_t oi = 0; oi < outer.size(); ++oi) {
    for (size_t ii = 0; ii < inner.size(); ++ii) {
      double dx = outer[oi].x - inner[ii].x;
      double dy = outer[oi].y - inner[ii].y;
      double d = std::sqrt(dx * dx + dy * dy);
      if (d < best_d) {
        best_d = d;
        best_o = static_cast<int>(oi);
        best_i = static_cast<int>(ii);
      }
    }
  }
  return {best_o, best_i, best_d};
}

double signed_area(const std::vector<cv::Point2d>& points) {
  if (points.size() < 3) return 0.0;
  size_t n = points.size();
  double total = 0.0;
  for (size_t i = 0; i < n; ++i) {
    size_t j = (i + 1) % n;
    total += points[i].x * points[j].y - points[j].x * points[i].y;
  }
  return total / 2.0;
}

std::pair<int, int> choose_second_bridge(const std::vector<cv::Point2d>& outer,
                                          const std::vector<cv::Point2d>& inner, int o1, int i1) {
  int n_outer = static_cast<int>(outer.size());
  int n_inner = static_cast<int>(inner.size());
  int step_outer = signed_area(outer) > 0 ? 1 : -1;
  int step_inner = signed_area(inner) > 0 ? 1 : -1;
  int o2 = ((o1 + step_outer) % n_outer + n_outer) % n_outer;
  int i2 = ((i1 + step_inner) % n_inner + n_inner) % n_inner;
  return {o2, i2};
}

std::vector<int> iter_ring_indices(int n, int start, int end, int step) {
  std::vector<int> result;
  int idx = ((start % n) + n) % n;
  int end_mod = ((end % n) + n) % n;
  while (true) {
    result.push_back(idx);
    if (idx == end_mod) break;
    idx = ((idx + step) % n + n) % n;
  }
  return result;
}

std::vector<cv::Point2d> merge_outer_inner_with_bridges(const std::vector<cv::Point2d>& outer,
                                                          const std::vector<cv::Point2d>& inner,
                                                          int o1, int i1, int o2, int i2) {
  int n_outer = static_cast<int>(outer.size());
  int n_inner = static_cast<int>(inner.size());
  if (n_outer < 3 || n_inner < 3) return outer;

  bool outer_ccw = signed_area(outer) > 0;
  bool inner_ccw = signed_area(inner) > 0;
  int outer_step_ccw = outer_ccw ? 1 : -1;
  int inner_step_cw = inner_ccw ? -1 : 1;

  std::vector<int> inner_indices = iter_ring_indices(n_inner, i1, i2, inner_step_cw);
  std::vector<int> outer_indices = iter_ring_indices(n_outer, o2, o1, outer_step_ccw);

  double dist_o = cv::norm(outer[o2] - outer[o1]);
  double dist_i = cv::norm(inner[i2] - inner[i1]);
  std::optional<cv::Point2d> new_o2_pt, new_i2_pt;
  if (dist_o > kBridgeMaxDist) {
    cv::Point2d d = (outer[o2] - outer[o1]) * (1.0 / dist_o);
    new_o2_pt = outer[o1] + kBridgeStep * d;
  }
  if (dist_i > kBridgeMaxDist) {
    cv::Point2d d = (inner[i2] - inner[i1]) * (1.0 / dist_i);
    new_i2_pt = inner[i1] + kBridgeStep * d;
  }

  std::vector<cv::Point2d> merged;
  merged.push_back(outer[o1]);
  merged.push_back(inner[i1]);

  size_t inner_path_len = new_i2_pt ? inner_indices.size() - 1 : inner_indices.size();
  for (size_t k = 0; k < inner_path_len; ++k) merged.push_back(inner[inner_indices[k]]);
  if (new_i2_pt) merged.push_back(*new_i2_pt);
  if (new_o2_pt) merged.push_back(*new_o2_pt);
  for (int idx : outer_indices) merged.push_back(outer[idx]);

  return merged;
}

std::optional<std::vector<cv::Point2d>> merge_polygon_pair(const std::vector<cv::Point2d>& outer,
                                                             const std::vector<cv::Point2d>& inner) {
  if (outer.empty() || inner.empty()) return std::nullopt;
  auto [o1, i1, dist] = closest_vertex_pair(outer, inner);
  (void)dist;
  auto [o2, i2] = choose_second_bridge(outer, inner, o1, i1);
  return merge_outer_inner_with_bridges(outer, inner, o1, i1, o2, i2);
}

struct MergeResult {
  std::vector<PolygonRecord> updated_records;
  std::vector<std::pair<PolygonRecord, PolygonRecord>> merged_pairs;
  std::set<int> consumed_line_indices;
};

MergeResult process_polygons_for_class(std::vector<PolygonRecord> records,
                                        const std::set<int>& classes_to_include) {
  MergeResult result;
  if (records.size() < 2 || !classes_to_include.count(records[0].class_id)) {
    result.updated_records = std::move(records);
    return result;
  }

  std::vector<PolygonRecord> remaining = records;
  bool changed = true;
  while (changed) {
    changed = false;
    int n = static_cast<int>(remaining.size());
    if (n < 2) break;

    bool pair_found = false;
    for (int i = 0; i < n && !pair_found; ++i) {
      for (int j = 0; j < n && !pair_found; ++j) {
        if (i == j) continue;
        const PolygonRecord outer_rec = remaining[i];
        const PolygonRecord inner_rec = remaining[j];

        if (polygon_contains_polygon(outer_rec.points, inner_rec.points)) {
          auto merged_points = merge_polygon_pair(outer_rec.points, inner_rec.points);
          if (!merged_points) continue;

          PolygonRecord new_rec{outer_rec.class_id, *merged_points, outer_rec.line_index};
          result.consumed_line_indices.insert(outer_rec.line_index);
          result.consumed_line_indices.insert(inner_rec.line_index);
          result.merged_pairs.emplace_back(outer_rec, inner_rec);

          int hi = std::max(i, j), lo = std::min(i, j);
          remaining.erase(remaining.begin() + hi);
          remaining.erase(remaining.begin() + lo);
          remaining.push_back(new_rec);

          changed = true;
          pair_found = true;
        }
      }
    }
  }

  result.updated_records = remaining;
  return result;
}

std::string format_polygon_line(const PolygonRecord& rec) {
  std::ostringstream oss;
  oss << rec.class_id;
  for (auto& p : rec.points) {
    char bufx[32], bufy[32];
    std::snprintf(bufx, sizeof(bufx), "%.7f", p.x);
    std::snprintf(bufy, sizeof(bufy), "%.7f", p.y);
    oss << ' ' << bufx << ' ' << bufy;
  }
  return oss.str();
}

int process_label_file(const std::string& path_str, const std::set<int>& classes_to_include,
                        bool dry_run) {
  std::ifstream in(path_str);
  std::vector<std::string> original_lines;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    original_lines.push_back(line);
  }
  in.close();

  // std::map iterates classes in ascending numeric order rather than the
  // Python dict's first-seen insertion order; this only affects dry-run
  // print ordering, not the merged output (each class is processed and
  // reconstructed independently by original line_index).
  std::map<int, std::vector<PolygonRecord>> records_by_class;
  for (int idx = 0; idx < static_cast<int>(original_lines.size()); ++idx) {
    auto rec = parse_line(original_lines[idx], idx);
    if (!rec) continue;
    records_by_class[rec->class_id].push_back(*rec);
  }

  int merged_total = 0;
  std::vector<PolygonRecord> updated_records;
  std::set<int> consumed_indices_all;

  for (auto& [class_id, recs] : records_by_class) {
    MergeResult mr = process_polygons_for_class(recs, classes_to_include);
    merged_total += static_cast<int>(mr.merged_pairs.size());
    updated_records.insert(updated_records.end(), mr.updated_records.begin(), mr.updated_records.end());
    consumed_indices_all.insert(mr.consumed_line_indices.begin(), mr.consumed_line_indices.end());

    if (dry_run && !mr.merged_pairs.empty()) {
      std::cout << "[" << path_str << "] class " << class_id << ": merged " << mr.merged_pairs.size()
                << " pair(s)\n";
      for (auto& [outer_rec, inner_rec] : mr.merged_pairs) {
        std::cout << "  merged lines " << (outer_rec.line_index + 1) << " (outer) and "
                  << (inner_rec.line_index + 1) << " (inner)\n";
      }
    }
  }

  if (dry_run || merged_total == 0) return merged_total;

  std::map<int, std::vector<PolygonRecord>> by_line_index;
  for (auto& rec : updated_records) by_line_index[rec.line_index].push_back(rec);

  std::vector<std::string> new_lines;
  for (int idx = 0; idx < static_cast<int>(original_lines.size()); ++idx) {
    auto it = by_line_index.find(idx);
    if (it != by_line_index.end()) {
      for (auto& rec : it->second) new_lines.push_back(format_polygon_line(rec));
    } else if (consumed_indices_all.count(idx)) {
      continue;
    } else {
      new_lines.push_back(original_lines[idx]);
    }
  }

  std::ofstream out(path_str);
  for (size_t i = 0; i < new_lines.size(); ++i) {
    out << new_lines[i];
    if (i + 1 < new_lines.size()) out << "\n";
  }
  if (!new_lines.empty()) out << "\n";

  return merged_total;
}

}  // namespace

int label_clean_holes(const std::string& input_path, bool dry_run,
                       std::optional<std::string> output_dir, std::optional<std::set<int>> classes) {
  fs::path input(input_path);
  if (!fs::exists(input)) throw std::runtime_error("Input path does not exist: " + input_path);

  std::optional<fs::path> out_root;
  if (output_dir) {
    out_root = fs::path(*output_dir);
    fs::create_directories(*out_root);
  }

  std::vector<fs::path> files;
  if (fs::is_regular_file(input)) {
    files.push_back(input);
  } else {
    for (const auto& entry : fs::recursive_directory_iterator(input)) {
      if (entry.is_regular_file() && entry.path().extension() == ".txt") files.push_back(entry.path());
    }
  }

  if (files.empty()) {
    std::cout << "No label files found.\n";
    return 0;
  }

  const std::set<int>& classes_to_include = classes ? *classes : kDefaultHoleClasses;

  int total_merged = 0;
  for (const auto& src : files) {
    if (out_root) {
      if (dry_run) {
        total_merged += process_label_file(src.string(), classes_to_include, true);
      } else {
        fs::path rel = fs::is_directory(input) ? fs::relative(src, input) : src.filename();
        fs::path dst = *out_root / rel;
        fs::create_directories(dst.parent_path());
        {
          std::ifstream in(src, std::ios::binary);
          std::ofstream out(dst, std::ios::binary);
          out << in.rdbuf();
        }
        total_merged += process_label_file(dst.string(), classes_to_include, false);
      }
    } else {
      total_merged += process_label_file(src.string(), classes_to_include, dry_run);
    }
  }

  std::cout << "Total merged pairs: " << total_merged << "\n";
  return total_merged;
}
