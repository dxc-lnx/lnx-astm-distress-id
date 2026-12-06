// File exports: reviewed quantities (CSV), QA reports, and a YOLO training set.
// Port of review_app/exports.py; output files have the same names, columns and formatting.
#pragma once

#include "core/qa.h"
#include "core/quantities.h"
#include "core/session.h"

#include <QMap>
#include <QString>
#include <QStringList>
#include <QVariant>

#include <functional>
#include <map>
#include <utility>
#include <vector>

namespace dr {

// (image width, non-blank height) as used by the pipeline for the Width/Length columns. Cached.
std::pair<int, int> frame_geometry(const Frame& f);

// Grayscale image read through Qt (non-ASCII paths work); empty Mat on failure.
cv::Mat imread_gray(const QString& path);

// Mask geometry of a frame in the session's label space. Cached with frame_geometry().
MaskGeom frame_mask_geom(const Session& s, const Frame& f);

Quantities frame_quantities(const Session& s, const Frame& f, const Polygons& polys, const Flags& flags);

// AI numbers: the predict.csv row when there is one, else recomputed from the AI labels.
Quantities ai_quantities(const Session& s, const Frame& f, const Flags& flags);

// Write predict_reviewed.csv into each Results folder. Returns written paths. Throws on I/O errors.
// `progress(i, n)` runs per frame and returns true to cancel (folders already written stay written).
QStringList export_reviewed_results(const Session& s, const Flags& flags,
                                    const std::function<bool(int, int)>& progress = {});

struct QaFrameRow {
  QString results, frame, cls, reviewer;
  int tp = 0, fp = 0, fn = 0;
  QString ai_qty, reviewed_qty;  // formatted like Python str(float), '' if missing
};

struct QaReport {
  std::map<int, ClassStats> per_class;
  std::map<int, QMap<QString, int>> edits;             // class -> {'added': n, ...}
  QMap<QString, std::pair<double, double>> quantities;  // column -> (ai total, reviewed total)
  std::vector<QaFrameRow> frames;
  QMap<QString, int> reviewers;
  int reclassified = 0, reviewed = 0, flagged = 0, total = 0;
  double iou_thr = 0.5;
};

// progress(i, total) returns true to cancel.
QaReport compute_qa(const Session& s, const Flags& flags, double iou_thr = 0.5,
                    const std::function<bool(int, int)>& progress = nullptr);

// One row per class that appears anywhere in the report (shared by dialog and CSV). Values are
// ints, doubles or strings ('' for empty cells).
std::vector<std::vector<QVariant>> summary_rows(const QaReport& r);

// Python str() of a summary cell.
QString cell_text(const QVariant& v);

QStringList export_qa(const QaReport& r, const QString& out_dir);

// Copy reviewed frames' images and labels into out_dir/{images,labels} + data.yaml. Returns count.
// `progress(i, n)` runs per reviewed frame and returns true to cancel (data.yaml is still written).
int export_training_set(const Session& s, const QString& out_dir, const std::function<bool(int, int)>& progress = {});

}  // namespace dr
