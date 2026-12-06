// Port of util/mask_clean_util.py: removes small polygons for specific
// classes and simplifies polygons (Douglas-Peucker) in YOLO-seg label files.
#pragma once

#include <optional>
#include <set>
#include <string>

// Port of simplify_labels(): processes every .txt file directly under
// labels_dir. Matches the Python defaults (classes_to_filter =
// {3,4,5,9,10,11,12,13,14,15,16}, min_area = 0.005).
void simplify_labels(const std::string& labels_dir,
                      std::optional<std::set<int>> simplify_class_ids = std::nullopt,
                      double simplify_epsilon = 0.0005, int min_vertices = 3,
                      double max_area_change_ratio = 0.05);
