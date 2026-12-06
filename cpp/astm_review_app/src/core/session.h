// A review session: one or more `Results_*` folders written by predict_v5_merge.py.
// Port of review_app/session.py; reads and writes the same files, so the Python and C++ apps
// can review the same folders.
//
// Per Results folder:
//   images/<stem>.jpg            source frames (read only)
//   labels/<stem>.txt            AI polygons (read only, never modified)
//   labels_reviewed/<stem>.txt   human polygons, same YOLO-seg format (written by this app)
//   review_status.json           per-frame review state, reviewer, timestamps, edit counts
//   _deleted/                    frames removed with Session::delete_frame, same layout (recoverable)
#pragma once

#include "core/label_io.h"

#include <QHash>
#include <QJsonObject>
#include <QString>
#include <QStringList>

#include <memory>
#include <utility>
#include <vector>

namespace dr {

inline const QString kStatusFile = QStringLiteral("review_status.json");
inline const QString kReviewedDir = QStringLiteral("labels_reviewed");
inline const QString kUnreviewed = QStringLiteral("unreviewed");
inline const QString kReviewed = QStringLiteral("reviewed");
inline const QString kDeletedDir = QStringLiteral("_deleted");

// How normalized label y maps to pixels. predict_v5_merge.py normalizes both axes by the image
// *width* (its 640x640 masks are scaled by 640/width), which matters only for the tall stitched
// "combine" images; standard YOLO normalizes y by the image height.
inline const QString kLabelSpaceWidth = QStringLiteral("width");
inline const QString kLabelSpaceImage = QStringLiteral("image");

bool is_results_dir(const QString& path);
QStringList find_results_dirs(const QString& root);
QString now_iso();

class ResultsDir;

struct Frame {
  ResultsDir* results = nullptr;
  QString stem;
  QString image_path;
  QString ai_label_path;
  QString reviewed_label_path;

  QJsonObject status() const;
  bool is_reviewed() const;
  bool is_flagged() const;
  bool has_edits() const;
  // Results stems look like '<location>__<video>__<frame>'; the last part is the frame id.
  QString display_name() const;
};

using CsvRow = QHash<QString, QString>;

class ResultsDir {
 public:
  explicit ResultsDir(const QString& path);  // throws std::runtime_error on a corrupt status file

  QString path;
  QString status_path;
  mutable QJsonObject data;  // refreshed from disk by frame_status(); {"version": 1, "frames": {stem: {...}}}
  std::vector<std::unique_ptr<Frame>> frames;
  QHash<QString, CsvRow> csv_rows;  // predict.csv rows keyed by frame stem
  QStringList csv_header;

  // e.g. '2026-9-18Chico/GX010382.MP4/Results_09-22-2026'
  QString label() const;

  // Reads re-load the status file when another reviewer changed it (e.g. synced through Dropbox), and
  // writes merge into the on-disk copy, so one reviewer's save does not wipe the other's frames.
  QJsonObject frame_status(const QString& stem) const;
  QJsonObject update_status(const QString& stem, const QJsonObject& fields);
  void clear_status(const QString& stem);
  void save_status();

  // Drop the frame's row from predict.csv and rewrite predict.json from the remaining rows (the
  // pipeline writes predict.json as a copy of the CSV). Throws std::runtime_error on a write failure.
  void remove_predict_rows(const QString& stem);

  // Batch mode for range edits: updates stay in memory and the status file is written once at the end
  // (merged with the on-disk copy), instead of once per frame. Rewriting one file hundreds of times in a
  // row fails on Windows as soon as another program (antivirus, indexer, Dropbox) has it open. Nestable;
  // use StatusBatch rather than calling these directly.
  void begin_status_batch();
  void end_status_batch();  // writes the pending changes, if any; throws std::runtime_error on failure
  int status_writes() const { return status_writes_; }  // times the status file was written (for tests)

 private:
  void load_csv();
  QHash<QString, QString> stems_by_orig() const;  // predict.csv '<orig>' (from Image-Name) -> frame stem
  // Re-read status_path if its mtime/size changed (checked at most once a second unless `force`).
  // A file that cannot be parsed (e.g. mid-sync) keeps the cached data.
  void refresh_status(bool force = false) const;
  void apply_pending() const;  // re-apply batched changes on top of `data`
  mutable qint64 status_mtime_ = -1, status_size_ = -1, status_checked_ms_ = -1;
  int batch_depth_ = 0;
  QHash<QString, std::optional<QJsonObject>> pending_;  // batched: stem -> entry (nullopt = cleared)
  int status_writes_ = 0;
};

// Holds a ResultsDir in batch mode (see begin_status_batch). commit() writes and reports errors; if the
// guard is destroyed without commit (e.g. after an exception), it writes and swallows errors.
class StatusBatch {
 public:
  explicit StatusBatch(ResultsDir& r) : r_(&r) { r.begin_status_batch(); }
  StatusBatch(StatusBatch&& o) noexcept : r_(std::exchange(o.r_, nullptr)) {}
  StatusBatch(const StatusBatch&) = delete;
  StatusBatch& operator=(const StatusBatch&) = delete;
  StatusBatch& operator=(StatusBatch&&) = delete;
  ~StatusBatch() {
    try {
      if (r_) r_->end_status_batch();
    } catch (...) {
    }
  }
  void commit() { std::exchange(r_, nullptr)->end_status_batch(); }

 private:
  ResultsDir* r_;
};

struct Counts {
  int reviewed = 0, flagged = 0, total = 0;
};

class Session {
 public:
  explicit Session(const QString& root, const QString& label_space = kLabelSpaceWidth);

  QString root;
  QString label_space;
  std::vector<std::unique_ptr<ResultsDir>> results;
  std::vector<Frame*> frames;

  // (sx, sy) such that pixel = normalized * (sx, sy).
  std::pair<double, double> norm_scale(double img_w, double img_h) const;

  Polygons ai_polygons(const Frame& f) const;
  bool has_reviewed_labels(const Frame& f) const;
  // The editable layer: labels_reviewed if it exists, otherwise a copy of the AI layer.
  Polygons human_polygons(const Frame& f) const;
  QJsonObject save_human(const Frame& f, const Polygons& polys, const QString& reviewer);
  void mark_reviewed(const Frame& f, const Polygons& polys, const QString& reviewer, bool reviewed = true);
  void set_flag(const Frame& f, bool flagged, const QString& comment, const QString& reviewer);
  void reset_to_ai(const Frame& f);
  // Remove frames[index] from the dataset: its image, label files and prediction image move to
  // <Results>/_deleted/ (same relative paths), and its entries leave review_status.json, predict.csv
  // and predict.json. Throws std::runtime_error, changing nothing, if the image cannot be moved; later
  // problems do not stop the delete and are returned as messages.
  QStringList delete_frame(int index);
  Counts counts() const;
};

}  // namespace dr
