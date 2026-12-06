#include "core/pred_images.h"

#include "core/classes.h"
#include "core/weather.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <map>
#include <stdexcept>
#include <vector>

namespace dr {

namespace {

constexpr double kMaskAlpha = 0.3, kLabelBgAlpha = 0.3;
// Weathering covers most of the road: clear mask with a polygon border this wide, no fill
constexpr int kWeatherBorderPx = 3;  // WEATHER_BORDER_PX in image_pro_sh_v3_para.py

// Font scales used per class by predict_v5_merge.py
double font_scale(const QString& name) {
  if (name.startsWith(QStringLiteral("Alligator"))) return 0.9;
  if (name.startsWith(QStringLiteral("Block"))) return 0.8;
  if (name == QStringLiteral("L-T-H")) return 0.7;
  if (name.startsWith(QStringLiteral("L-T")) || name.startsWith(QStringLiteral("Patch")) ||
      name.startsWith(QStringLiteral("Edge")) || name.startsWith(QStringLiteral("Reflect"))) {
    return 0.6;
  }
  return 0.5;  // Ravel, Weather, Pothole, Bleeding
}

QByteArray read_bytes(const QString& path) {
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly)) throw std::runtime_error(QStringLiteral("Could not read %1").arg(path).toStdString());
  return f.readAll();
}

cv::Mat decode(const QByteArray& data, int flags) {
  if (data.isEmpty()) return {};
  return cv::imdecode(cv::Mat(1, static_cast<int>(data.size()), CV_8U, const_cast<char*>(data.data())), flags);
}

// Python's apply_transparent_mask_with_centered_label()
void draw_class(cv::Mat& img, const cv::Mat& mask, const DistressClass& c) {
  const cv::Scalar color(c.b, c.g, c.r);
  if (is_weather(c.id)) {
    std::vector<std::vector<cv::Point>> border;  // RETR_CCOMP: hole edges get a border too
    cv::findContours(mask, border, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);
    cv::drawContours(img, border, -1, color, kWeatherBorderPx);
  } else {
    cv::Mat blended;
    cv::addWeighted(cv::Mat(img.size(), img.type(), color), kMaskAlpha, img, 1 - kMaskAlpha, 0, blended);
    blended.copyTo(img, mask);
  }

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  const std::string text = c.name.toStdString();
  const int font = cv::FONT_HERSHEY_SIMPLEX, thickness = 1;
  const double scale = font_scale(c.name);
  for (const auto& cnt : contours) {
    if (cv::contourArea(cnt) <= 100) continue;
    const cv::Moments m = cv::moments(cnt);
    if (m.m00 == 0) continue;
    const int cx = static_cast<int>(m.m10 / m.m00), cy = static_cast<int>(m.m01 / m.m00);
    int baseline = 0;
    const cv::Size ts = cv::getTextSize(text, font, scale, thickness, &baseline);
    const int tx = std::max(0, std::min(cx - ts.width / 2, img.cols - ts.width));
    const int ty = std::max(ts.height, std::min(cy + ts.height / 2, img.rows));
    cv::Mat overlay = img.clone();
    cv::rectangle(overlay, {tx - 2, ty - ts.height - 2}, {tx + ts.width + 2, ty + 2}, cv::Scalar(0, 0, 0), cv::FILLED);
    cv::addWeighted(overlay, kLabelBgAlpha, img, 1 - kLabelBgAlpha, 0, img);
    cv::putText(img, text, {tx, ty}, font, scale, cv::Scalar(255, 255, 255), thickness);
  }
}

quint16 be16(const QByteArray& b, qsizetype i) {
  return static_cast<quint16>((static_cast<quint8>(b[i]) << 8) | static_cast<quint8>(b[i + 1]));
}

bool is_jpeg(const QByteArray& b) {
  return b.size() >= 4 && static_cast<quint8>(b[0]) == 0xFF && static_cast<quint8>(b[1]) == 0xD8;
}

// Calls fn(marker, offset, total segment size) for each header segment before the image data.
template <typename Fn>
void for_each_segment(const QByteArray& b, Fn fn) {
  qsizetype pos = 2;
  while (pos + 4 <= b.size() && static_cast<quint8>(b[pos]) == 0xFF) {
    const quint8 marker = static_cast<quint8>(b[pos + 1]);
    if (marker == 0xFF) {  // fill byte
      ++pos;
      continue;
    }
    if (marker == 0xDA || marker == 0xD9) break;  // start of scan / end of image
    const qsizetype size = 2 + be16(b, pos + 2);
    if (pos + size > b.size()) break;
    if (!fn(marker, pos, size)) break;
    pos += size;
  }
}

constexpr QFileDevice::FileTime kFileTimes[] = {QFileDevice::FileBirthTime, QFileDevice::FileModificationTime,
                                                QFileDevice::FileAccessTime};

std::vector<QDateTime> file_times(const QString& path) {
  const QFileInfo info(path);
  std::vector<QDateTime> times;
  for (auto t : kFileTimes) times.push_back(info.fileTime(t));
  return times;
}

void restore_file_times(const QString& path, const std::vector<QDateTime>& times) {
  QFile f(path);
  if (!f.open(QIODevice::ReadWrite)) return;  // ReadWrite without Truncate keeps the contents
  // Birth time can only be set on some platforms (e.g. Windows); failures are harmless.
  for (size_t i = 0; i < times.size(); ++i) {
    if (times[i].isValid()) f.setFileTime(times[i], kFileTimes[i]);
  }
}

}  // namespace

QString find_prediction_image(const Frame& f) {
  const QString orig = f.display_name();
  const QDir dir(f.results->path);
  for (const QString& pattern : {QStringLiteral("*_res_%1.jpg").arg(orig), QStringLiteral("res_%1.jpg").arg(orig)}) {
    const QStringList hits = dir.entryList({pattern}, QDir::Files, QDir::Name);
    if (!hits.isEmpty()) return dir.filePath(hits.first());
  }
  return {};
}

cv::Mat render_prediction_overlay(const cv::Mat& frame_bgr, const Polygons& polys, double sx, double sy,
                                  cv::Size out) {
  cv::Mat img;
  cv::resize(frame_bgr, img, out, 0, 0, cv::INTER_LINEAR);
  const double kx = sx * out.width / frame_bgr.cols, ky = sy * out.height / frame_bgr.rows;

  // One mask per class; each polygon filled on its own so overlaps do not cancel out
  std::map<int, cv::Mat> masks;
  for (const Polygon& p : polys) {
    if (p.pts.size() < 3) continue;
    cv::Mat& mask = masks[p.cls];
    if (mask.empty()) mask = cv::Mat::zeros(out, CV_8UC1);
    std::vector<cv::Point> pts;
    pts.reserve(p.pts.size());
    for (const auto& q : p.pts) pts.emplace_back(cvRound(q.x * kx), cvRound(q.y * ky));
    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{pts}, cv::Scalar(255));
  }
  for (const DistressClass& c : all_classes()) {  // id order, like the pipeline
    const auto it = masks.find(c.id);
    if (it != masks.end()) draw_class(img, it->second, c);
  }
  return img;
}

QByteArray splice_jpeg_metadata(const QByteArray& src, const QByteArray& dst) {
  if (!is_jpeg(src) || !is_jpeg(dst)) return dst;
  QByteArray meta;
  for_each_segment(src, [&](quint8 marker, qsizetype pos, qsizetype size) {
    if (marker == 0xE1 || marker == 0xED) meta += src.mid(pos, size);  // APP1, APP13
    return true;
  });
  if (meta.isEmpty()) return dst;
  qsizetype insert_at = 2;
  for_each_segment(dst, [&](quint8 marker, qsizetype pos, qsizetype size) {
    if (marker == 0xE0) insert_at = pos + size;  // keep JFIF APP0 first
    return marker == 0xE0;
  });
  return dst.left(insert_at) + meta + dst.mid(insert_at);
}

namespace {

bool in_scope(const Session& s, const Frame& f, PredImageScope scope) {
  if (s.has_reviewed_labels(f)) return true;
  return scope == PredImageScope::All && QFileInfo::exists(f.ai_label_path);
}

}  // namespace

int count_prediction_updates(const Session& s, PredImageScope scope) {
  int n = 0;
  for (const Frame* f : s.frames) n += in_scope(s, *f, scope) ? 1 : 0;
  return n;
}

PredImageReport update_prediction_images(const Session& s, PredImageScope scope,
                                         const std::function<bool(int, int)>& progress) {
  PredImageReport r;
  std::vector<const Frame*> todo;
  for (const Frame* f : s.frames) {
    if (in_scope(s, *f, scope)) {
      todo.push_back(f);
    } else if (scope == PredImageScope::All) {
      ++r.skipped_no_labels;
      r.missing_labels << f->results->label() + u'/' + f->stem;
    }
  }
  const int n = static_cast<int>(todo.size());
  for (int i = 0; i < n; ++i) {
    if (progress && progress(i, n)) {
      r.canceled = true;
      return r;
    }
    const Frame& f = *todo[i];
    const QString target = find_prediction_image(f);
    if (target.isEmpty()) {
      ++r.skipped_no_overlay;
      continue;
    }
    try {
      const std::vector<QDateTime> old_times = file_times(target);
      const QByteArray old_bytes = read_bytes(target);
      const cv::Mat old_img = decode(old_bytes, cv::IMREAD_COLOR);
      const cv::Mat frame = decode(read_bytes(f.image_path), cv::IMREAD_COLOR);
      if (frame.empty()) throw std::runtime_error(QStringLiteral("Could not decode %1").arg(f.image_path).toStdString());
      const cv::Size out = old_img.empty() ? cv::Size(640, 640) : old_img.size();
      const auto [sx, sy] = s.norm_scale(frame.cols, frame.rows);
      const bool reviewed = s.has_reviewed_labels(f);
      const Polygons polys = read_labels(reviewed ? f.reviewed_label_path : f.ai_label_path);
      const cv::Mat img = render_prediction_overlay(frame, polys, sx, sy, out);

      std::vector<uchar> buf;
      if (!cv::imencode(".jpg", img, buf, {cv::IMWRITE_JPEG_QUALITY, 95})) {
        throw std::runtime_error(QStringLiteral("Could not encode %1").arg(target).toStdString());
      }
      const QByteArray fresh(reinterpret_cast<const char*>(buf.data()), static_cast<qsizetype>(buf.size()));
      atomic_write_bytes(target, splice_jpeg_metadata(old_bytes, fresh));
      restore_file_times(target, old_times);
      ++r.updated;
      ++(reviewed ? r.from_reviewed : r.from_ai);
    } catch (const std::exception& e) {
      r.errors << QStringLiteral("%1: %2").arg(f.results->label() + u'/' + f.stem, QString::fromUtf8(e.what()));
    }
  }
  if (progress) progress(n, n);
  return r;
}

}  // namespace dr
