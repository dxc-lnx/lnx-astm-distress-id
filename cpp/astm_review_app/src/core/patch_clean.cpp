#include "core/patch_clean.h"

#include "core/classes.h"
#include "core/geometry.h"
#include "core/weather.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <optional>

namespace dr {

namespace {

constexpr int kMinOverlapPx = 5;     // smaller overlaps (past the 1 px edge band) are left alone
constexpr double kTraceEpsPx = 1.0;  // approxPolyDP tolerance for re-traced outlines
constexpr double kMinPieceArea = 4;  // px^2; smaller pieces are dropped

int class_named(const char* name) { return class_id_by_name(QString::fromLatin1(name)); }

cv::Rect pixel_bounds(const Points& pts, double sx, double sy) {
  double x0 = pts[0].x, x1 = x0, y0 = pts[0].y, y1 = y0;
  for (const auto& p : pts) {
    x0 = std::min(x0, p.x), x1 = std::max(x1, p.x);
    y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
  }
  const int l = static_cast<int>(std::floor(x0 * sx)) - 2, t = static_cast<int>(std::floor(y0 * sy)) - 2;
  const int r = static_cast<int>(std::ceil(x1 * sx)) + 3, b = static_cast<int>(std::ceil(y1 * sy)) + 3;
  return {l, t, r - l, b - t};
}

// `p` minus `cutters`. nullopt when they don't overlap (p stays as it is); otherwise the remaining pieces,
// empty when nothing is left.
std::optional<std::vector<Points>> cut(const Polygon& p, const std::vector<const Points*>& cutters, double sx,
                                       double sy) {
  if (p.pts.size() < 3) return std::nullopt;
  const cv::Rect roi = pixel_bounds(p.pts, sx, sy);
  bool any = false;
  for (const Points* c : cutters) any = any || (c->size() >= 3 && (pixel_bounds(*c, sx, sy) & roi).area() > 0);
  if (!any) return std::nullopt;

  cv::Mat mask = cv::Mat::zeros(roi.size(), CV_8U), cutter = mask.clone();
  fill_points(mask, p.pts, sx, sy, roi.tl(), 255);
  for (const Points* c : cutters) fill_points(cutter, *c, sx, sy, roi.tl(), 255);
  // Both sides of a shared edge rasterize the boundary pixels, so measure against the cutters shrunk by 1 px
  cv::Mat core;
  cv::erode(cutter, core, cv::Mat::ones(3, 3, CV_8U));
  if (cv::countNonZero(mask & core) < kMinOverlapPx) return std::nullopt;
  mask.setTo(0, cutter);

  const auto to_norm = [&](cv::Point q) { return cv::Point2d((q.x + roi.x) / sx, (q.y + roi.y) / sy); };
  return mask_to_rings(mask, kTraceEpsPx, kMinPieceArea, to_norm);
}

// Replace each polygon by its pieces (nullopt = keep as is); pieces get a new uid and `user`.
PatchCleanResult apply_pieces(Polygons& polys, std::vector<std::optional<std::vector<Points>>>& pieces,
                              const QString& user) {
  PatchCleanResult res;
  Polygons out;
  out.reserve(polys.size());
  for (size_t i = 0; i < polys.size(); ++i) {
    if (!pieces[i]) {
      out.push_back(std::move(polys[i]));
      continue;
    }
    if (pieces[i]->empty()) {
      ++res.removed;
      continue;
    }
    ++res.trimmed;
    for (auto& pts : *pieces[i]) {
      Polygon q = polys[i].copy();
      q.pts = std::move(pts);
      q.user = user;
      out.push_back(std::move(q));
    }
  }
  polys = std::move(out);
  return res;
}

}  // namespace

int patch_rank(int cls) {
  static const int h = class_named("Patch-H"), m = class_named("Patch-M"), l = class_named("Patch-L");
  return cls == h ? 3 : cls == m ? 2 : cls == l ? 1 : 0;
}

bool is_patch(int cls) { return patch_rank(cls) > 0; }

namespace {

// Ranked polygons (rank > 0), highest first, are cut by the already-cut polygons of higher rank. Unranked
// polygons (rank 0) are cut by every ranked one when `cut_unranked`, otherwise left alone.
PatchCleanResult rank_clean(Polygons& polys, const std::function<int(int)>& rank, bool cut_unranked, double sx,
                            double sy, const QString& user) {
  // pieces[i]: what polygon i becomes (nullopt = unchanged)
  std::vector<std::optional<std::vector<Points>>> pieces(polys.size());
  const auto current = [&](size_t i, std::vector<const Points*>& out) {
    if (!pieces[i]) {
      out.push_back(&polys[i].pts);
    } else {
      for (const auto& pts : *pieces[i]) out.push_back(&pts);
    }
  };
  std::vector<int> ranks(polys.size());
  for (size_t i = 0; i < polys.size(); ++i) ranks[i] = rank(polys[i].cls);
  std::vector<size_t> order(polys.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ranks[a] > ranks[b]; });
  for (size_t i : order) {
    if (ranks[i] == 0 && !cut_unranked) continue;
    std::vector<const Points*> cutters;
    for (size_t j = 0; j < polys.size(); ++j) {
      if (j != i && ranks[j] > ranks[i]) current(j, cutters);
    }
    if (!cutters.empty()) pieces[i] = cut(polys[i], cutters, sx, sy);
  }
  return apply_pieces(polys, pieces, user);
}

}  // namespace

int surface_rank(int cls) {
  static const int ranked[] = {class_named("Weather-No"), class_named("Weather-M"), class_named("Weather-H"),
                               class_named("Ravel-M"), class_named("Ravel-H")};
  for (int i = 0; i < 5; ++i) {
    if (cls == ranked[i]) return i + 1;
  }
  return 0;
}

PatchCleanResult patch_clean(Polygons& polys, double sx, double sy, const QString& user) {
  // Non-patches are cut by every patch, patches only by higher-severity ones
  return rank_clean(polys, patch_rank, true, sx, sy, user);
}

PatchCleanResult surface_clean(Polygons& polys, double sx, double sy, const QString& user) {
  return rank_clean(polys, surface_rank, false, sx, sy, user);
}

PatchCleanResult alligator_clean(Polygons& polys, double sx, double sy, const QString& user) {
  static const int ah = class_named("Alligator-H"), am = class_named("Alligator-M"), al = class_named("Alligator-L");
  static const int bh = class_named("Block-H"), bm = class_named("Block-M"), bl = class_named("Block-L");
  std::vector<std::optional<std::vector<Points>>> pieces(polys.size());
  const auto cutters_of = [&](std::initializer_list<int> classes) {
    std::vector<const Points*> out;
    for (size_t j = 0; j < polys.size(); ++j) {
      if (std::find(classes.begin(), classes.end(), polys[j].cls) != classes.end()) out.push_back(&polys[j].pts);
    }
    return out;
  };

  // Alligator-M under Alligator-H, then Block under any Alligator. Using the untrimmed Alligator-M as a Block
  // cutter is fine: the union of all Alligators is the same before and after the first step.
  const std::vector<const Points*> high = cutters_of({ah}), any = cutters_of({ah, am, al});
  for (size_t i = 0; i < polys.size(); ++i) {
    const int c = polys[i].cls;
    if (c == am && !high.empty()) pieces[i] = cut(polys[i], high, sx, sy);
    if ((c == bh || c == bm || c == bl) && !any.empty()) pieces[i] = cut(polys[i], any, sx, sy);
  }
  return apply_pieces(polys, pieces, user);
}

PatchCleanResult pothole_clean(Polygons& polys, double sx, double sy, const QString& user) {
  static const int cut_classes[] = {class_named("Alligator-H"), class_named("Alligator-M"), class_named("Alligator-L"),
                                    class_named("Block-H"),     class_named("Block-M"),     class_named("Block-L")};
  std::vector<const Points*> potholes;
  for (const auto& p : polys) {
    if (p.cls == kPotholeId) potholes.push_back(&p.pts);
  }
  std::vector<std::optional<std::vector<Points>>> pieces(polys.size());
  if (!potholes.empty()) {
    for (size_t i = 0; i < polys.size(); ++i) {
      if (std::find(std::begin(cut_classes), std::end(cut_classes), polys[i].cls) != std::end(cut_classes)) {
        pieces[i] = cut(polys[i], potholes, sx, sy);
      }
    }
  }
  return apply_pieces(polys, pieces, user);
}

PatchCleanResult polygon_delete(Polygons& polys, const Points& region, double sx, double sy, const QString& user,
                                const QSet<int>& skip, const QSet<qint64>& skip_uids) {
  std::vector<std::optional<std::vector<Points>>> pieces(polys.size());
  if (region.size() >= 3) {
    for (size_t i = 0; i < polys.size(); ++i) {
      if (skip.contains(polys[i].cls) || skip_uids.contains(polys[i].uid) || is_weather(polys[i].cls)) continue;
      pieces[i] = cut(polys[i], {&region}, sx, sy);
    }
  }
  return apply_pieces(polys, pieces, user);
}

namespace {

// Same rule as cut(): the overlap must reach past the 1 px edge band of one of the two.
bool overlaps(const Points& a, const Points& b, double sx, double sy) {
  const cv::Rect roi = pixel_bounds(a, sx, sy) & pixel_bounds(b, sx, sy);
  if (roi.area() <= 0) return false;
  cv::Mat ma = cv::Mat::zeros(roi.size(), CV_8U), mb = ma.clone(), core;
  fill_points(ma, a, sx, sy, roi.tl(), 255);
  fill_points(mb, b, sx, sy, roi.tl(), 255);
  const cv::Mat k = cv::Mat::ones(3, 3, CV_8U);
  cv::erode(mb, core, k);
  if (cv::countNonZero(ma & core) >= kMinOverlapPx) return true;
  cv::erode(ma, core, k);  // a thin crack inside a wide polygon has no core of its own
  return cv::countNonZero(mb & core) >= kMinOverlapPx;
}

}  // namespace

MergeResult merge_overlapping(Polygons& polys, const QSet<qint64>& uids, double sx, double sy) {
  MergeResult res;
  std::vector<size_t> cand;
  for (size_t i = 0; i < polys.size(); ++i) {
    if (uids.contains(polys[i].uid) && polys[i].pts.size() >= 3) cand.push_back(i);
  }
  // Union-find over the overlapping same-class pairs
  std::vector<size_t> parent(cand.size());
  std::iota(parent.begin(), parent.end(), 0);
  const std::function<size_t(size_t)> find = [&](size_t x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
  for (size_t a = 0; a < cand.size(); ++a) {
    for (size_t b = a + 1; b < cand.size(); ++b) {
      const Polygon &p = polys[cand[a]], &q = polys[cand[b]];
      if (p.cls != q.cls || find(a) == find(b)) continue;
      if (overlaps(p.pts, q.pts, sx, sy)) parent[find(b)] = find(a);  // root = the group's first member
    }
  }
  std::vector<std::vector<size_t>> groups(cand.size());  // by root; members in `polys` order
  for (size_t a = 0; a < cand.size(); ++a) groups[find(a)].push_back(cand[a]);

  std::vector<std::optional<Polygon>> replace(polys.size());  // at the kept member's index
  std::vector<bool> drop(polys.size(), false);
  for (const auto& g : groups) {
    if (g.size() < 2) continue;
    cv::Rect roi = pixel_bounds(polys[g[0]].pts, sx, sy);
    for (size_t i : g) roi |= pixel_bounds(polys[i].pts, sx, sy);
    cv::Mat mask = cv::Mat::zeros(roi.size(), CV_8U);
    for (size_t i : g) fill_points(mask, polys[i].pts, sx, sy, roi.tl(), 255);
    const auto to_norm = [&](cv::Point q) { return cv::Point2d((q.x + roi.x) / sx, (q.y + roi.y) / sy); };
    std::vector<Points> rings = mask_to_rings(mask, kTraceEpsPx, kMinPieceArea, to_norm);
    if (rings.size() != 1) continue;  // not expected for an overlapping group: leave it alone
    size_t keep = g[0];
    for (size_t i : g) {
      if (polys[i].origin) {
        keep = i;
        break;
      }
    }
    Polygon merged = polys[keep].copy();
    merged.pts = std::move(rings[0]);
    res.new_uids.insert(merged.uid);
    for (size_t i : g) drop[i] = true;
    replace[keep] = std::move(merged);
    res.merged += static_cast<int>(g.size());
    ++res.groups;
  }
  if (!res.changed()) return res;
  Polygons out;
  out.reserve(polys.size());
  for (size_t i = 0; i < polys.size(); ++i) {
    if (replace[i]) {
      out.push_back(std::move(*replace[i]));
    } else if (!drop[i]) {
      out.push_back(std::move(polys[i]));
    }
  }
  polys = std::move(out);
  return res;
}

}  // namespace dr
