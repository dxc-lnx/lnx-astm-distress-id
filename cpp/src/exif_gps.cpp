#include "exif_gps.h"

#include <cmath>
#include <iostream>
#include <sstream>

#include "process_util.h"

namespace {

std::string format_double(double v) {
  std::ostringstream oss;
  oss.precision(15);
  oss << v;
  return oss.str();
}

// Parses a value out of an exiftool `-n` output line of the form
// "GPS Latitude                    : 39.739992".
std::optional<double> parse_tag_value(const std::string& line, const std::string& tag) {
  if (line.find(tag) != 0 && line.find(tag) == std::string::npos) return std::nullopt;
  auto pos = line.find(':');
  if (pos == std::string::npos) return std::nullopt;
  std::string value = line.substr(pos + 1);
  try {
    return std::stod(value);
  } catch (...) {
    return std::nullopt;
  }
}

}  // namespace

void copy_gps_with_exiftool(const std::string& source_image_path,
                             const std::string& target_image_path) {
  run_capture({"exiftool", "-tagsfromfile", source_image_path, "-gps:all", target_image_path,
               "-overwrite_original"});
  std::cout << "GPS information copied from " << source_image_path << " to "
            << target_image_path << "\n";
}

void write_gps_to_image(const std::string& image_path, const GpsPoint& gps) {
  const char* lat_ref = gps.lat >= 0 ? "N" : "S";
  const char* lon_ref = gps.lon >= 0 ? "E" : "W";
  std::string cmd = "exiftool -GPSLatitude=" + format_double(std::abs(gps.lat)) +
                     " -GPSLongitude=" + format_double(std::abs(gps.lon)) +
                     " -GPSLatitudeRef=" + lat_ref + " -GPSLongitudeRef=" + lon_ref + " " +
                     image_path;
  run_shell(cmd);
}

std::optional<GpsPoint> read_gps_from_image(const std::string& image_path) {
  ProcessResult result =
      run_capture({"exiftool", "-n", "-GPSLatitude", "-GPSLongitude", image_path});

  std::optional<double> lat, lon;
  std::istringstream iss(result.stdout_text);
  std::string line;
  while (std::getline(iss, line)) {
    if (line.find("GPS Latitude") != std::string::npos && line.find("Ref") == std::string::npos) {
      lat = parse_tag_value(line, "GPS Latitude");
    } else if (line.find("GPS Longitude") != std::string::npos &&
               line.find("Ref") == std::string::npos) {
      lon = parse_tag_value(line, "GPS Longitude");
    }
  }

  if (!lat || !lon) return std::nullopt;
  GpsPoint gps;
  gps.lat = *lat;
  gps.lon = *lon;
  return gps;
}
