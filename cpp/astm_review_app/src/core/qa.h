// AI-vs-reviewed comparison: per-polygon edit status and per-class TP/FP/FN. Port of review_app/qa.py.
#pragma once

#include "core/label_io.h"

#include <QHash>
#include <QString>

#include <optional>
#include <utility>
#include <vector>

namespace dr {

enum class EditStatus { Unchanged, Modified, Reclassified, Added, Deleted };

// 'unchanged', 'modified', ... (the keys used in review_status.json "edits")
QString edit_status_name(EditStatus s);

// IoU of two normalized polygons, by rasterizing their joint bounding box at `res` px.
double polygon_iou(const Points& a, const Points& b, int res = 256);

struct EditResult {
  QHash<qint64, EditStatus> status;  // by human polygon uid
  std::vector<int> deleted;          // AI polygon indices nobody claims
};

// Classify each human polygon and find deleted AI polygons. Uses each human polygon's `origin`
// when present (exact); reviewer-drawn polygons ('added'/'pasted'/'sam') are always ADDED; other
// polygons without an origin fall back to IoU matching against unclaimed AI polygons.
EditResult edit_status(const Polygons& ai, const Polygons& human, double iou_thr = 0.5);

struct EditCounts {
  int added = 0, deleted = 0, modified = 0, reclassified = 0, unchanged = 0;
};
EditCounts edit_counts(const Polygons& ai, const Polygons& human);

struct ClassStats {
  int tp = 0, fp = 0, fn = 0;
  std::optional<double> precision() const;
  std::optional<double> recall() const;
  std::optional<double> f1() const;
};

// Per-class stats in first-seen order (like the Python defaultdict).
class ClassStatsMap {
 public:
  ClassStats& operator[](int cls);
  const ClassStats* find(int cls) const;
  const std::vector<std::pair<int, ClassStats>>& items() const { return items_; }

 private:
  std::vector<std::pair<int, ClassStats>> items_;
};

struct FrameMatch {
  ClassStatsMap per_class;
  int reclassified = 0;  // AI polygon kept in place but given another class
};

// Greedy IoU matching within each class (AI = prediction, human = ground truth): matched = TP,
// unmatched AI = FP, unmatched human = FN. Unmatched AI/human pairs of different classes that
// overlap >= iou_thr are also counted as `reclassified`.
FrameMatch match(const Polygons& ai, const Polygons& human, double iou_thr = 0.5);

}  // namespace dr
