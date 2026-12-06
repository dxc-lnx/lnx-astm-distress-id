// Thin wrappers over `exiftool` for per-image GPS metadata, replacing the
// Python script's `piexif`-based read with an `exiftool` round-trip too
// (see plan notes): stitch_frames() already writes GPS into the stitched
// frame via exiftool, so reading it back the same way avoids needing a
// separate EXIF-parsing library.
#pragma once

#include <optional>
#include <string>

struct GpsPoint {
  double lon = 0.0;
  double lat = 0.0;
};

// Port of copy_gps_with_exiftool(): copies all GPS tags from source_image_path
// onto target_image_path in place.
void copy_gps_with_exiftool(const std::string& source_image_path,
                             const std::string& target_image_path);

// Port of the inline `exiftool -GPSLatitude=... -GPSLongitude=...` command
// built twice in stitch_frames().
void write_gps_to_image(const std::string& image_path, const GpsPoint& gps);

// Reads back GPS lat/lon previously written to an image (e.g. by
// write_gps_to_image), via `exiftool -n -GPSLatitude -GPSLongitude`.
// Returns std::nullopt if either tag is absent, matching predict_one_image_task's
// `lat = None; lon = None` fallback.
std::optional<GpsPoint> read_gps_from_image(const std::string& image_path);
