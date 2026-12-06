// Reusable reporting helpers ported from image_pro_sh_v3_para.py:
// natural_key (as a sort comparator), make_unique_name, detect_nonblank_height,
// the CSV header list, and the trailing CSV->JSON conversion block.
#pragma once

#include <string>
#include <utility>
#include <vector>

// Natural/human sort comparator for filenames (e.g. "frame_2.jpg" before
// "frame_10.jpg"), used the way Python's `sorted(..., key=natural_key)` is.
bool natural_less(const std::string& a, const std::string& b);

// Port of make_unique_name(): "<parent_folder>__<video_name>__<result_file>",
// or "<video_name>__<result_file>" when video_path has no parent directory.
// video_name is prefixed "<agency_name>_" when agency_name is non-empty.
std::string make_unique_name(const std::string& video_path, const std::string& result_file,
                              const std::string& agency_name);

// Port of detect_nonblank_height(): returns (width, nonblank_height),
// assuming any black (all-zero) rows are a blank margin at top/bottom.
std::pair<int, int> detect_nonblank_height(const std::string& img_path);

// Matches predict_all_imgs()'s `headers` list/column order exactly.
std::vector<std::string> csv_headers();

// Port of the trailing script-level block that re-reads the CSV predict_all_imgs
// wrote and re-emits it as JSON (video_info + frame_data).
//
// NOTE: the Python source hardcodes video_info to the literal placeholder
// values {"video_path": "example_video.MP4", "video_creation_time": "data time"}
// rather than the actual video_path/video_create_time already in scope at that
// point in the script — this looks like a leftover placeholder/bug, not
// intentional. Ported exactly (same hardcoded strings) per "preserve quirks,
// don't silently fix"; flagged here for whoever reviews this.
void write_predictions_json(const std::string& csv_file_path, const std::string& output_json_path);
