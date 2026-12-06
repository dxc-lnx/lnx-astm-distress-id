#include "core/qa.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

namespace dr {

namespace {

constexpr double kIdenticalTol = 1e-6;

bool is_human_source(const QString& s) { return s == kSourceAdded || s == kSourcePasted || s == kSourceSam; }

bool same_shape(const Points& a, const Points& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    // np.allclose(a, b, atol=1e-6): |a - b| <= atol + rtol * |b|, rtol = 1e-5
    if (std::fabs(a[i].x - b[i].x) > kIdenticalTol + 1e-5 * std::fabs(b[i].x)) return false;
    if (std::fabs(a[i].y - b[i].y) > kIdenticalTol + 1e-5 * std::fabs(b[i].y)) return false;
  }
  return true;
}

std::vector<cv::Point> to_raster(const Points& pts, cv::Point2d lo, double scale) {
  std::vector<cv::Point> out;
  out.reserve(pts.size());
  for (const auto& p : pts) {
    out.emplace_back(static_cast<int>(std::nearbyint((p.x - lo.x) * scale)),
                     static_cast<int>(std::nearbyint((p.y - lo.y) * scale)));
  }
  return out;
}

EditStatus compare(const Polygon& h, const Polygon& src) {
  if (h.cls != src.cls) return EditStatus::Reclassified;
  return same_shape(h.pts, src.pts) ? EditStatus::Unchanged : EditStatus::Modified;
}

}  // namespace

QString edit_status_name(EditStatus s) {
  switch (s) {
    case EditStatus::Unchanged: return QStringLiteral("unchanged");
    case EditStatus::Modified: return QStringLiteral("modified");
    case EditStatus::Reclassified: return QStringLiteral("reclassified");
    case EditStatus::Added: return QStringLiteral("added");
    case EditStatus::Deleted: return QStringLiteral("deleted");
  }
  return {};
}

double polygon_iou(const Points& a, const Points& b, int res) {
  if (a.empty() || b.empty()) return 0.0;
  cv::Point2d lo = a[0], hi = a[0];
  for (const Points* ps : {&a, &b}) {
    for (const auto& p : *ps) {
      lo.x = std::min(lo.x, p.x), lo.y = std::min(lo.y, p.y);
      hi.x = std::max(hi.x, p.x), hi.y = std::max(hi.y, p.y);
    }
  }
  const double span = std::max(std::max(hi.x - lo.x, hi.y - lo.y), 1e-9);
  const double scale = (res - 1) / span;
  const int h = static_cast<int>(std::ceil((hi.y - lo.y) * scale)) + 1;
  const int w = static_cast<int>(std::ceil((hi.x - lo.x) * scale)) + 1;
  cv::Mat ma = cv::Mat::zeros(h, w, CV_8U), mb = cv::Mat::zeros(h, w, CV_8U);
  cv::fillPoly(ma, std::vector<std::vector<cv::Point>>{to_raster(a, lo, scale)}, cv::Scalar(1));
  cv::fillPoly(mb, std::vector<std::vector<cv::Point>>{to_raster(b, lo, scale)}, cv::Scalar(1));
  const int inter = cv::countNonZero(ma & mb);
  const int uni = cv::countNonZero(ma | mb);
  return uni ? static_cast<double>(inter) / uni : 0.0;
}

EditResult edit_status(const Polygons& ai, const Polygons& human, double iou_thr) {
  EditResult r;
  std::set<int> claimed;
  const int n_ai = static_cast<int>(ai.size());
  for (const auto& p : human) {
    if (p.origin && *p.origin >= 0 && *p.origin < n_ai && !claimed.count(*p.origin)) {
      claimed.insert(*p.origin);
      r.status[p.uid] = compare(p, ai[*p.origin]);
    }
  }
  std::vector<const Polygon*> orphans;
  for (const auto& p : human) {
    if (!r.status.contains(p.uid) && !is_human_source(p.source)) orphans.push_back(&p);
  }
  if (!orphans.empty()) {
    std::vector<int> free;
    for (int i = 0; i < n_ai; ++i) {
      if (!claimed.count(i)) free.push_back(i);
    }
    for (const Polygon* p : orphans) {
      int best = -1;
      double best_iou = 0.0;
      for (int i : free) {
        double iou = polygon_iou(p->pts, ai[i].pts);
        if (iou > best_iou) best = i, best_iou = iou;
      }
      if (best >= 0 && best_iou >= iou_thr) {
        free.erase(std::find(free.begin(), free.end(), best));
        claimed.insert(best);
        r.status[p->uid] = compare(*p, ai[best]);
      }
    }
  }
  for (const auto& p : human) {
    if (!r.status.contains(p.uid)) r.status[p.uid] = EditStatus::Added;
  }
  for (int i = 0; i < n_ai; ++i) {
    if (!claimed.count(i)) r.deleted.push_back(i);
  }
  return r;
}

EditCounts edit_counts(const Polygons& ai, const Polygons& human) {
  EditResult r = edit_status(ai, human);
  EditCounts c;
  c.deleted = static_cast<int>(r.deleted.size());
  for (auto s : r.status) {
    switch (s) {
      case EditStatus::Added: ++c.added; break;
      case EditStatus::Modified: ++c.modified; break;
      case EditStatus::Reclassified: ++c.reclassified; break;
      case EditStatus::Unchanged: ++c.unchanged; break;
      case EditStatus::Deleted: break;
    }
  }
  return c;
}

std::optional<double> ClassStats::precision() const {
  if (tp + fp == 0) return std::nullopt;
  return static_cast<double>(tp) / (tp + fp);
}

std::optional<double> ClassStats::recall() const {
  if (tp + fn == 0) return std::nullopt;
  return static_cast<double>(tp) / (tp + fn);
}

std::optional<double> ClassStats::f1() const {
  auto p = precision(), r = recall();
  if (!p || !r || *p + *r == 0) return std::nullopt;
  return 2 * *p * *r / (*p + *r);
}

ClassStats& ClassStatsMap::operator[](int cls) {
  for (auto& [k, v] : items_) {
    if (k == cls) return v;
  }
  items_.emplace_back(cls, ClassStats{});
  return items_.back().second;
}

const ClassStats* ClassStatsMap::find(int cls) const {
  for (const auto& [k, v] : items_) {
    if (k == cls) return &v;
  }
  return nullptr;
}

FrameMatch match(const Polygons& ai, const Polygons& human, double iou_thr) {
  FrameMatch res;
  std::vector<std::tuple<double, int, int>> pairs;
  for (int i = 0; i < static_cast<int>(ai.size()); ++i) {
    for (int j = 0; j < static_cast<int>(human.size()); ++j) {
      if (ai[i].cls != human[j].cls) continue;
      double iou = polygon_iou(ai[i].pts, human[j].pts);
      if (iou >= iou_thr) pairs.emplace_back(iou, i, j);
    }
  }
  std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a > b; });
  std::set<int> used_ai, used_h;
  for (const auto& [iou, i, j] : pairs) {
    if (used_ai.count(i) || used_h.count(j)) continue;
    used_ai.insert(i);
    used_h.insert(j);
    res.per_class[ai[i].cls].tp += 1;
  }
  for (int i = 0; i < static_cast<int>(ai.size()); ++i) {
    if (!used_ai.count(i)) res.per_class[ai[i].cls].fp += 1;
  }
  for (int j = 0; j < static_cast<int>(human.size()); ++j) {
    if (!used_h.count(j)) res.per_class[human[j].cls].fn += 1;
  }
  std::vector<int> free_h;
  for (int j = 0; j < static_cast<int>(human.size()); ++j) {
    if (!used_h.count(j)) free_h.push_back(j);
  }
  for (int i = 0; i < static_cast<int>(ai.size()); ++i) {
    if (used_ai.count(i)) continue;
    for (auto it = free_h.begin(); it != free_h.end(); ++it) {
      if (human[*it].cls != ai[i].cls && polygon_iou(ai[i].pts, human[*it].pts) >= iou_thr) {
        res.reclassified += 1;
        free_h.erase(it);
        break;
      }
    }
  }
  return res;
}

}  // namespace dr
