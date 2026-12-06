#include "core/label_io.h"

#include "core/pyfmt.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QSaveFile>
#include <QThread>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace dr {

qint64 next_uid() {
  static std::atomic<qint64> counter{1};
  return counter++;
}

namespace {

// Python float(): accepts surrounding whitespace, inf/nan, '1_0' is not allowed here either.
std::optional<double> parse_float(const QString& s) {
  bool ok = false;
  double v = s.toDouble(&ok);  // C locale, like Python
  if (ok) return v;
  QString l = s.toLower();
  if (l == u"inf" || l == u"+inf" || l == u"infinity" || l == u"+infinity") return INFINITY;
  if (l == u"-inf" || l == u"-infinity") return -INFINITY;
  if (l == u"nan" || l == u"+nan" || l == u"-nan") return NAN;
  return std::nullopt;
}

}  // namespace

std::optional<std::pair<int, Points>> parse_line(const QString& line) {
  static const QRegularExpression ws(QStringLiteral("\\s+"));
  QStringList parts = line.split(ws, Qt::SkipEmptyParts);
  if (parts.size() < 7) return std::nullopt;  // class + at least 3 points
  auto cls = parse_float(parts[0]);
  if (!cls || !std::isfinite(*cls)) return std::nullopt;
  std::vector<double> coords;
  coords.reserve(parts.size() - 1);
  for (int i = 1; i < parts.size(); ++i) {
    auto v = parse_float(parts[i]);
    if (!v) return std::nullopt;
    coords.push_back(*v);
  }
  if (coords.size() % 2) coords.pop_back();
  Points pts;
  pts.reserve(coords.size() / 2);
  for (size_t i = 0; i + 1 < coords.size(); i += 2) pts.emplace_back(coords[i], coords[i + 1]);
  return std::make_pair(static_cast<int>(std::trunc(*cls)), pts);
}

Polygons read_labels(const QString& path) {
  Polygons polys;
  if (path.isEmpty()) return polys;
  QFile f(path);
  if (!f.exists() || !f.open(QIODevice::ReadOnly)) return polys;
  const QString text = QString::fromUtf8(f.readAll());
  static const QRegularExpression newline(QStringLiteral("\r\n|\r|\n"));
  for (const QString& line : text.split(newline)) {
    auto parsed = parse_line(line);
    if (!parsed) continue;
    Polygon p;
    p.cls = parsed->first;
    p.pts = std::move(parsed->second);
    p.origin = static_cast<int>(polys.size());
    p.source = kSourceAi;
    polys.push_back(std::move(p));
  }
  return polys;
}

cv::Point2d inside_shift(const Points& pts, double max_x, double max_y) {
  cv::Point2d shift(0, 0);
  if (pts.empty()) return shift;
  double lo[2] = {pts[0].x, pts[0].y}, hi[2] = {pts[0].x, pts[0].y};
  for (const auto& p : pts) {
    lo[0] = std::min(lo[0], p.x), hi[0] = std::max(hi[0], p.x);
    lo[1] = std::min(lo[1], p.y), hi[1] = std::max(hi[1], p.y);
  }
  const double lim[2] = {max_x, max_y};
  double out[2] = {0, 0};
  for (int a = 0; a < 2; ++a) {
    if (hi[a] - lo[a] <= lim[a]) {
      if (lo[a] < 0) {
        out[a] = -lo[a];
      } else if (hi[a] > lim[a]) {
        out[a] = lim[a] - hi[a];
      }
    }
  }
  return {out[0], out[1]};
}

Points fit_inside(const Points& pts, double max_x, double max_y) {
  cv::Point2d s = inside_shift(pts, max_x, max_y);
  Points out;
  out.reserve(pts.size());
  for (const auto& p : pts) {
    out.emplace_back(std::clamp(p.x + s.x, 0.0, max_x), std::clamp(p.y + s.y, 0.0, max_y));
  }
  return out;
}

namespace {

// Douglas–Peucker on pts[a..b] (pixel coords): marks kept indices strictly between a and b.
void dp_keep(const std::vector<cv::Point2d>& px, size_t a, size_t b, double eps2, std::vector<bool>& keep) {
  if (b <= a + 1) return;
  const cv::Point2d d = px[b] - px[a];
  const double len2 = d.dot(d);
  double best = -1;
  size_t bi = a;
  for (size_t i = a + 1; i < b; ++i) {
    const cv::Point2d v = px[i] - px[a];
    double dist2;
    if (len2 == 0) {
      dist2 = v.dot(v);
    } else {
      const double cross = d.x * v.y - d.y * v.x;
      dist2 = cross * cross / len2;
    }
    if (dist2 > best) best = dist2, bi = i;
  }
  if (best <= eps2) return;
  keep[bi] = true;
  dp_keep(px, a, bi, eps2, keep);
  dp_keep(px, bi, b, eps2, keep);
}

}  // namespace

Points simplify_points(const Points& pts, double sx, double sy, double eps_px) {
  const size_t n = pts.size();
  if (n <= 3) return pts;
  std::vector<cv::Point2d> px;
  px.reserve(n + 1);
  for (const auto& p : pts) px.emplace_back(p.x * sx, p.y * sy);
  // Split the ring at vertex 0 and the vertex farthest from it, and simplify both chains
  size_t far = 1;
  for (size_t i = 2; i < n; ++i) {
    if ((px[i] - px[0]).dot(px[i] - px[0]) > (px[far] - px[0]).dot(px[far] - px[0])) far = i;
  }
  px.push_back(px[0]);  // index n closes the ring
  std::vector<bool> keep(n + 1, false);
  keep[0] = keep[far] = true;
  const double eps2 = eps_px * eps_px;
  dp_keep(px, 0, far, eps2, keep);
  dp_keep(px, far, n, eps2, keep);
  Points out;
  for (size_t i = 0; i < n; ++i) {
    if (keep[i]) out.push_back(pts[i]);
  }
  return out.size() >= 3 ? out : pts;  // never collapse a polygon
}

Points reduce_vertices(const Points& pts, double sx, double sy, double eps_px) {
  const size_t n = pts.size();
  Points out = simplify_points(pts, sx, sy, eps_px);
  if (out.size() * 4 <= n * 3) return out;  // the tolerance alone removed at least a quarter
  // Already simple at this tolerance: coarsen until about half the vertices are gone
  for (double e = eps_px * 2; e <= eps_px * 64 && out.size() * 2 > n; e *= 2) out = simplify_points(pts, sx, sy, e);
  return out;
}

QString format_labels(const Polygons& polys) {
  QString out;
  for (const auto& p : polys) {
    // Callers keep points inside the image. Not clipped to 1 here: with predict_v5_merge's
    // width-based normalization, y on tall stitched frames legitimately exceeds 1.
    out += QString::number(p.cls);
    for (const auto& pt : p.pts) {
      out += u' ' + fixed(std::max(pt.x, 0.0), 6) + u' ' + fixed(std::max(pt.y, 0.0), 6);
    }
    out += u'\n';
  }
  return out;
}

void atomic_write_bytes(const QString& path, const QByteArray& data) {
  QDir().mkpath(QFileInfo(path).absolutePath());
  // On Windows the final rename fails while another program (antivirus, indexer, Dropbox) has the file
  // open for a moment, so retry for a few seconds. A failed QSaveFile can't be committed again: start over.
  QString error;
  int wait_ms = 25;
  for (int attempt = 0; attempt < 10; ++attempt) {
    if (attempt > 0) {
      QThread::msleep(wait_ms);
      wait_ms = std::min(wait_ms * 2, 500);
    }
    QSaveFile f(path);
    if (f.open(QIODevice::WriteOnly) && f.write(data) == data.size() && f.commit()) return;
    error = f.errorString();
  }
  throw std::runtime_error(
      QStringLiteral("Could not write %1: %2 (is the file open in another program?)").arg(path, error).toStdString());
}

void atomic_write_text(const QString& path, const QString& text) { atomic_write_bytes(path, text.toUtf8()); }

void write_labels(const QString& path, const Polygons& polys) { atomic_write_text(path, format_labels(polys)); }

}  // namespace dr
