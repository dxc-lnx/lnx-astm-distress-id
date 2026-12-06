// Read/write YOLO-seg label files: one polygon per line, `cls x1 y1 x2 y2 ...` normalized 0-1.
// Port of review_app/label_io.py.
#pragma once

#include <QString>

#include <opencv2/core.hpp>

#include <optional>
#include <utility>
#include <vector>

namespace dr {

using Points = std::vector<cv::Point2d>;

// Where a human-layer polygon came from. "ai" = unchanged or edited copy of an AI polygon.
inline const QString kSourceAi = QStringLiteral("ai");
inline const QString kSourceAdded = QStringLiteral("added");
inline const QString kSourcePasted = QStringLiteral("pasted");
inline const QString kSourceSam = QStringLiteral("sam");  // drawn with the Segment Anything tool
inline const QString kSourceUnknown = QStringLiteral("unknown");

qint64 next_uid();

struct Polygon {
  int cls = 0;
  Points pts;                 // normalized
  std::optional<int> origin;  // index of the AI polygon this was copied from; empty if drawn by a human
  QString source = kSourceAi;
  qint64 uid = next_uid();
  QString user;  // reviewer who last added or changed it ('' = nobody: untouched AI, or unknown)

  Polygon copy(bool keep_uid = false) const {
    Polygon p = *this;
    if (!keep_uid) p.uid = next_uid();
    return p;
  }
};

using Polygons = std::vector<Polygon>;

// (cls, points) of one label line, or nothing for blank/malformed lines.
std::optional<std::pair<int, Points>> parse_line(const QString& line);

// Polygons of a label file. Missing file -> empty list. origin = line index.
Polygons read_labels(const QString& path);

// Smallest (dx, dy) that moves the points' bounding box inside [0, max_x] x [0, max_y]
// (0 on an axis where the box is larger than the image).
cv::Point2d inside_shift(const Points& pts, double max_x, double max_y);

// Keep normalized points inside [0, max_x] x [0, max_y] (the image). A shape that fits is
// shifted back in without distortion; only a shape larger than the image gets clipped.
Points fit_inside(const Points& pts, double max_x, double max_y);

// Douglas–Peucker on the closed ring, measured in image pixels (normalized pts scaled by sx, sy).
// Kept vertices are the original points. Never returns fewer than 3 points: if the shape would
// collapse, the input is returned unchanged.
Points simplify_points(const Points& pts, double sx, double sy, double eps_px);

// One "Reduce vertices" press: simplify at eps_px; if that removes less than a quarter of the
// vertices, double the tolerance (up to 64x) until about half are gone. Unchanged when already minimal.
Points reduce_vertices(const Points& pts, double sx, double sy, double eps_px);

QString format_labels(const Polygons& polys);

// Write via a temp file + rename, so a crash never leaves a half-written file. Creates parent dirs.
// Throws std::runtime_error on failure.
void atomic_write_text(const QString& path, const QString& text);
void atomic_write_bytes(const QString& path, const QByteArray& data);

void write_labels(const QString& path, const Polygons& polys);

}  // namespace dr
