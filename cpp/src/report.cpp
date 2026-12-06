#include "report.h"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/core.hpp>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

bool natural_less(const std::string& a, const std::string& b) {
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    bool da = std::isdigit(static_cast<unsigned char>(a[i]));
    bool db = std::isdigit(static_cast<unsigned char>(b[j]));
    if (da && db) {
      size_t i0 = i, j0 = j;
      while (i < a.size() && std::isdigit(static_cast<unsigned char>(a[i]))) ++i;
      while (j < b.size() && std::isdigit(static_cast<unsigned char>(b[j]))) ++j;
      std::string na = a.substr(i0, i - i0);
      std::string nb = b.substr(j0, j - j0);
      size_t na_start = na.find_first_not_of('0');
      size_t nb_start = nb.find_first_not_of('0');
      std::string na_trim = na_start == std::string::npos ? "0" : na.substr(na_start);
      std::string nb_trim = nb_start == std::string::npos ? "0" : nb.substr(nb_start);
      if (na_trim.size() != nb_trim.size()) return na_trim.size() < nb_trim.size();
      if (na_trim != nb_trim) return na_trim < nb_trim;
      // equal numeric value, keep comparing the rest of the strings
    } else {
      char ca = static_cast<char>(std::tolower(static_cast<unsigned char>(a[i])));
      char cb = static_cast<char>(std::tolower(static_cast<unsigned char>(b[j])));
      if (ca != cb) return ca < cb;
      ++i;
      ++j;
    }
  }
  return (a.size() - i) < (b.size() - j);
}

std::string make_unique_name(const std::string& video_path, const std::string& result_file,
                              const std::string& agency_name) {
  fs::path p(video_path);
  std::string video_name = p.filename().string();
  std::string folder;
  if (p.has_parent_path()) {
    fs::path parent = p.parent_path();
    if (!parent.empty()) folder = parent.filename().string();
  }

  if (!agency_name.empty()) video_name = agency_name + "_" + video_name;

  if (!folder.empty()) return folder + "__" + video_name + "__" + result_file;
  return video_name + "__" + result_file;
}

std::pair<int, int> detect_nonblank_height(const std::string& img_path) {
  cv::Mat img = cv::imread(img_path, cv::IMREAD_GRAYSCALE);
  if (img.empty()) throw std::runtime_error("Image not found: " + img_path);

  int h = img.rows;
  int w = img.cols;

  int top = 0;
  for (int i = 0; i < h; ++i) {
    if (cv::countNonZero(img.row(i)) > 0) {
      top = i;
      break;
    }
  }
  int bottom = h - 1;
  for (int i = h - 1; i >= 0; --i) {
    if (cv::countNonZero(img.row(i)) > 0) {
      bottom = i;
      break;
    }
  }
  return {w, bottom - top + 1};
}

std::vector<std::string> csv_headers() {
  return {"Image-Name", "Alligator-H", "Alligator-L", "Alligator-M", "Block-H",  "Block-L",
          "Block-M",    "L-T-H",       "L-T-L",       "L-T-M",       "Patch-H",  "Patch-L",
          "Patch-M",    "Ravel-H",     "Ravel-M",     "Weather-H",   "Weather-L", "Weather-M",
          "Pothole",    "Pothole-H",   "Pothole-L",   "Pothole-M",   "Bleeding-H", "Bleeding-L",
          "Bleeding-M", "Edge-H",      "Edge-L",      "Edge-M",      "Reflect-H",  "Reflect-L",
          "Reflect-M",  "Latitude",    "Longitude",   "Width",       "Length"};
}

namespace {

std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> fields;
  std::string cur;
  for (char c : line) {
    if (c == ',') {
      fields.push_back(cur);
      cur.clear();
    } else if (c != '\r') {
      cur.push_back(c);
    }
  }
  fields.push_back(cur);
  return fields;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

}  // namespace

void write_predictions_json(const std::string& csv_file_path,
                             const std::string& output_json_path) {
  std::ifstream csv(csv_file_path);
  if (!csv.is_open()) throw std::runtime_error("Could not open CSV: " + csv_file_path);

  std::string header_line;
  if (!std::getline(csv, header_line)) throw std::runtime_error("Empty CSV: " + csv_file_path);
  std::vector<std::string> headers = split_csv_line(header_line);

  std::vector<std::vector<std::string>> rows;
  std::string line;
  while (std::getline(csv, line)) {
    if (line.empty()) continue;
    rows.push_back(split_csv_line(line));
  }

  std::ofstream out(output_json_path);
  if (!out.is_open()) throw std::runtime_error("Could not write JSON: " + output_json_path);

  out << "{\n";
  // See report.h: these two values are hardcoded placeholders in the Python
  // source, not the actual video_path/video_create_time. Ported as-is.
  out << "    \"video_info\": {\n";
  out << "        \"video_path\": \"example_video.MP4\",\n";
  out << "        \"video_creation_time\": \"data time\"\n";
  out << "    },\n";
  out << "    \"frame_data\": [\n";
  for (size_t r = 0; r < rows.size(); ++r) {
    out << "        {\n";
    for (size_t c = 0; c < headers.size(); ++c) {
      std::string value = c < rows[r].size() ? rows[r][c] : "";
      out << "            \"" << json_escape(headers[c]) << "\": \"" << json_escape(value)
          << "\"" << (c + 1 < headers.size() ? "," : "") << "\n";
    }
    out << "        }" << (r + 1 < rows.size() ? "," : "") << "\n";
  }
  out << "    ]\n";
  out << "}\n";
}
