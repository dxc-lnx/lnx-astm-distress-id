// Port of util/segment_label_clean_holes.py: merges same-class YOLO
// segmentation polygons when one polygon lies entirely inside another
// (e.g. Alligator-H drawn as a ring around untouched pavement), bridging the
// two rings into a single polygon.
//
// The Python module exposes a full argparse CLI (-i, --dry-run, --in-place,
// --output-dir, --classes); this port only exposes the underlying operation
// as a function, since the pipeline's only call site is the equivalent of
// `label_clean_holes(["-i", labels_dir, "--in-place"])`.
#pragma once

#include <optional>
#include <set>
#include <string>

// Merges same-class polygon holes under `input_path` (a single label file or
// a directory, searched recursively for *.txt).
//   - dry_run=true: report merges without writing.
//   - output_dir: write merged copies there (mirroring input_path's
//     structure) instead of modifying input_path in place.
//   - classes: restrict merging to these class IDs; std::nullopt uses the
//     Python module's DEFAULT_HOLE_CLASSES ({0,2,3,4,5,12,13,14,15,16}).
// Returns the total number of merged polygon pairs, and prints the same
// "Total merged pairs: N" summary as the Python CLI.
int label_clean_holes(const std::string& input_path, bool dry_run = false,
                       std::optional<std::string> output_dir = std::nullopt,
                       std::optional<std::set<int>> classes = std::nullopt);
