#include "core/exports.h"

#include "core/classes.h"
#include "core/pyfmt.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMutex>
#include <QSet>

#include <opencv2/imgcodecs.hpp>

#include <stdexcept>

namespace dr {

cv::Mat imread_gray(const QString& path) {
  // Read the bytes with Qt (handles non-ASCII Windows paths, which cv::imread doesn't)
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly)) return {};
  QByteArray data = f.readAll();
  return cv::imdecode(cv::Mat(1, static_cast<int>(data.size()), CV_8U, data.data()), cv::IMREAD_GRAYSCALE);
}

namespace {

const QStringList kReviewColumns = {"Review-Status", "Reviewer", "Reviewed-At", "Flagged", "Comment"};

// Python float(): None/'' raise; whitespace allowed.
std::optional<double> to_float(const QString& s) {
  bool ok = false;
  double v = s.trimmed().toDouble(&ok);
  return ok ? std::optional<double>(v) : std::nullopt;
}

QString status_str(const QJsonObject& st, const char* key, const QString& dflt) {
  const QJsonValue v = st.value(key);
  if (v.isUndefined()) return dflt;
  if (v.isString()) return v.toString();
  if (v.isNull()) return QString();
  return v.toVariant().toString();
}

void write_file(const QString& path, const QString& text) {
  QDir().mkpath(QFileInfo(path).absolutePath());
  QFile f(path);
  if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate) || f.write(text.toUtf8()) < 0) {
    throw std::runtime_error(QStringLiteral("Could not write %1: %2").arg(path, f.errorString()).toStdString());
  }
}

QString py_list_repr(const QStringList& items) {
  QStringList q;
  for (const auto& s : items) q << u'\'' + s + u'\'';
  return u'[' + q.join(QStringLiteral(", ")) + u']';
}

std::optional<double> pct(std::optional<double> v) {
  if (!v) return std::nullopt;
  return py_round(*v * 100, 1);
}

QVariant opt_cell(std::optional<double> v) { return v ? QVariant(*v) : QVariant(QString()); }

}  // namespace

namespace {

struct ImageGeometry {
  int width, nonblank_height, height;
};

ImageGeometry image_geometry(const Frame& f) {
  static QMutex mutex;
  static QHash<QString, std::pair<qint64, ImageGeometry>> cache;
  const qint64 mtime = QFileInfo(f.image_path).lastModified().toMSecsSinceEpoch();
  {
    QMutexLocker lock(&mutex);
    auto it = cache.constFind(f.image_path);
    if (it != cache.constEnd() && it->first == mtime) return it->second;
  }
  cv::Mat gray = imread_gray(f.image_path);
  if (gray.empty()) throw std::runtime_error(("Could not read image " + f.image_path).toStdString());
  const auto [w, nb] = detect_nonblank_height(gray);
  const ImageGeometry geo{w, nb, gray.rows};
  QMutexLocker lock(&mutex);
  cache[f.image_path] = {mtime, geo};
  return geo;
}

}  // namespace

std::pair<int, int> frame_geometry(const Frame& f) {
  const ImageGeometry g = image_geometry(f);
  return {g.width, g.nonblank_height};
}

MaskGeom frame_mask_geom(const Session& s, const Frame& f) {
  const ImageGeometry g = image_geometry(f);
  const auto [sx, sy] = s.norm_scale(g.width, g.height);
  return {static_cast<double>(g.width), sy / sx, static_cast<double>(g.height)};
}

Quantities frame_quantities(const Session& s, const Frame& f, const Polygons& polys, const Flags& flags) {
  auto [wi, hi] = frame_geometry(f);
  double w = wi, h = hi;
  // Prefer the pipeline's Width/Length: images/ holds a re-encoded JPEG copy whose black padding
  // rows can differ slightly from the original frame, shifting Length and Weather-L.
  auto it = f.results->csv_rows.constFind(f.stem);
  if (it != f.results->csv_rows.constEnd()) {
    // Same order as Python: Width is taken even if Length then fails to parse
    if (auto wv = to_float(it->value("Width"))) {
      w = *wv * kPxPerFt;
      if (auto hv = to_float(it->value("Length"))) h = *hv * kPxPerFt;
    }
  }
  MaskGeom geom = frame_mask_geom(s, f);
  if (geom.img_height > 0) geom.img_height *= w / geom.img_width;  // images/ may hold a resized copy
  return compute(polys, w, h, flags, geom);
}

Quantities ai_quantities(const Session& s, const Frame& f, const Flags& flags) {
  auto it = f.results->csv_rows.constFind(f.stem);
  if (it != f.results->csv_rows.constEnd()) {
    Quantities out;
    for (const QString& k : csv_distress_columns() + QStringList{"Width", "Length"}) {
      const QString v = it->value(k);
      out[k] = v.isEmpty() ? 0.0 : to_float(v).value_or(0.0);
    }
    // Only a predict.csv with both "Pothole" (area) and "Pothole-M" has the pothole area and the
    // counts by area. Older files (one "Pothole" column, or severities counted per label class)
    // get the four pothole columns from the AI labels instead.
    if (!it->contains(QStringLiteral("Pothole")) || !it->contains(QStringLiteral("Pothole-M"))) {
      const Quantities q = frame_quantities(s, f, s.ai_polygons(f), flags);
      for (const char* k : {"Pothole", "Pothole-H", "Pothole-L", "Pothole-M"}) out[k] = q.value(k);
    }
    return out;
  }
  return frame_quantities(s, f, s.ai_polygons(f), flags);
}

QStringList export_reviewed_results(const Session& s, const Flags& flags,
                                    const std::function<bool(int, int)>& progress) {
  QStringList written;
  const QStringList headers = csv_headers() + kReviewColumns;
  const int total = static_cast<int>(s.frames.size());
  int done = 0;
  for (const auto& res : s.results) {
    std::vector<QHash<QString, QString>> rows;
    for (const auto& fr : res->frames) {
      // canceling drops this folder's rows, so no CSV is left half written
      if (progress && progress(done, total)) return written;
      ++done;
      const QJsonObject st = fr->status();
      const CsvRow orig = res->csv_rows.value(fr->stem);
      const Quantities q =
          fr->is_reviewed() ? frame_quantities(s, *fr, s.human_polygons(*fr), flags) : ai_quantities(s, *fr, flags);
      QHash<QString, QString> row;
      row["Image-Name"] = orig.contains("Image-Name") ? orig.value("Image-Name") : QDir::toNativeSeparators(fr->image_path);
      for (const auto& k : csv_distress_columns()) row[k] = fmt_quantity(q.value(k));
      row["Latitude"] = orig.contains("Latitude") ? orig.value("Latitude") : QStringLiteral("None");
      row["Longitude"] = orig.contains("Longitude") ? orig.value("Longitude") : QStringLiteral("None");
      row["Width"] = !orig.value("Width").isEmpty() ? orig.value("Width") : fmt_quantity(q.value("Width"));
      row["Length"] = !orig.value("Length").isEmpty() ? orig.value("Length") : fmt_quantity(q.value("Length"));
      row["Review-Status"] = status_str(st, "status", kUnreviewed);
      row["Reviewer"] = status_str(st, "reviewer", "");
      row["Reviewed-At"] = status_str(st, "reviewed_at", "");
      row["Flagged"] = fr->is_flagged() ? QStringLiteral("yes") : QString();
      row["Comment"] = status_str(st, "comment", "");
      rows.push_back(row);
    }

    const QString csv_path = res->path + "/predict_reviewed.csv";
    QString csv = csv_row(headers);
    for (const auto& row : rows) {
      QStringList fields;
      for (const auto& h : headers) fields << row.value(h);
      csv += csv_row(fields);
    }
    write_file(csv_path, csv);
    written << QDir::toNativeSeparators(csv_path);
  }
  if (progress) progress(total, total);
  return written;
}

QaReport compute_qa(const Session& s, const Flags& flags, double iou_thr, const std::function<bool(int, int)>& progress) {
  QaReport r;
  r.iou_thr = iou_thr;
  for (const auto& k : csv_distress_columns()) r.quantities[k] = {0.0, 0.0};
  std::vector<Frame*> reviewed;
  for (Frame* f : s.frames) {
    if (f->is_reviewed()) reviewed.push_back(f);
  }
  const int total = static_cast<int>(reviewed.size());
  for (int n = 0; n < total; ++n) {
    if (progress && progress(n, total)) break;
    const Frame& fr = *reviewed[n];
    const Polygons ai = s.ai_polygons(fr);
    const Polygons human = s.human_polygons(fr);
    const FrameMatch m = match(ai, human, iou_thr);
    r.reclassified += m.reclassified;
    const EditResult er = edit_status(ai, human, iou_thr);
    for (const auto& p : human) {
      const EditStatus st = er.status.value(p.uid, EditStatus::Unchanged);
      if (st == EditStatus::Unchanged) continue;
      // a reclassification is an error of the class the AI predicted
      int key = p.cls;
      if (st == EditStatus::Reclassified && p.origin && *p.origin >= 0 && *p.origin < static_cast<int>(ai.size())) {
        key = ai[*p.origin].cls;
      }
      r.edits[key][edit_status_name(st)] += 1;
    }
    for (int i : er.deleted) r.edits[ai[i].cls][QStringLiteral("deleted")] += 1;
    const Quantities q_ai = ai_quantities(s, fr, flags);
    const Quantities q_rev = frame_quantities(s, fr, human, flags);
    for (auto it = r.quantities.begin(); it != r.quantities.end(); ++it) {
      it->first += q_ai.value(it.key());
      it->second += q_rev.value(it.key());
    }
    const QJsonObject st = fr.status();
    r.reviewers[status_str(st, "reviewer", QStringLiteral("?"))] += 1;
    for (const auto& [cls_id, cs] : m.per_class.items()) {
      ClassStats& agg = r.per_class[cls_id];
      agg.tp += cs.tp;
      agg.fp += cs.fp;
      agg.fn += cs.fn;
      const QString name = class_get(cls_id).name;
      QaFrameRow row;
      row.results = fr.results->label();
      row.frame = fr.stem;
      row.cls = name;
      row.tp = cs.tp;
      row.fp = cs.fp;
      row.fn = cs.fn;
      row.ai_qty = q_ai.contains(name) ? py_float_str(q_ai.value(name)) : QString();
      row.reviewed_qty = q_rev.contains(name) ? py_float_str(q_rev.value(name)) : QString();
      row.reviewer = status_str(st, "reviewer", "");
      r.frames.push_back(row);
    }
  }
  const Counts c = s.counts();
  r.reviewed = c.reviewed;
  r.flagged = c.flagged;
  r.total = c.total;
  return r;
}

std::vector<std::vector<QVariant>> summary_rows(const QaReport& r) {
  std::vector<std::vector<QVariant>> rows;
  auto diff_cell = [](double ai_q, double rev_q) {
    return ai_q ? QVariant(py_round((rev_q - ai_q) / ai_q * 100, 1)) : QVariant(QString());
  };
  for (const auto& c : all_classes()) {
    auto pc = r.per_class.find(c.id);
    const ClassStats cs = pc != r.per_class.end() ? pc->second : ClassStats{};
    auto pe = r.edits.find(c.id);
    const QMap<QString, int> ed = pe != r.edits.end() ? pe->second : QMap<QString, int>{};
    const auto q = r.quantities.value(c.name, {0.0, 0.0});
    if (!(cs.tp || cs.fp || cs.fn || !ed.isEmpty() || q.first || q.second)) continue;
    rows.push_back({c.name, cs.tp, cs.fp, cs.fn, opt_cell(pct(cs.precision())), opt_cell(pct(cs.recall())),
                    opt_cell(pct(cs.f1())), ed.value("added"), ed.value("deleted"), ed.value("modified"),
                    ed.value("reclassified"), py_round(q.first, 1), py_round(q.second, 1),
                    diff_cell(q.first, q.second)});
  }
  // Derived columns are not drawn, so they only have quantities: Weather-L is the frame's road area
  // minus other surface classes, and Pothole-H/L/M count the Pothole polygons by area.
  for (const char* name : {"Weather-L", "Pothole-H", "Pothole-L", "Pothole-M"}) {
    const auto dq = r.quantities.value(name, {0.0, 0.0});
    if (!(dq.first || dq.second)) continue;
    std::vector<QVariant> row{QString::fromLatin1(name)};
    for (int i = 0; i < 10; ++i) row.push_back(QString());
    row.push_back(py_round(dq.first, 1));
    row.push_back(py_round(dq.second, 1));
    row.push_back(diff_cell(dq.first, dq.second));
    rows.push_back(row);
  }
  return rows;
}

QString cell_text(const QVariant& v) {
  if (v.typeId() == QMetaType::Double) return py_float_str(v.toDouble());
  return v.toString();
}

QStringList export_qa(const QaReport& r, const QString& out_dir) {
  QDir().mkpath(out_dir);
  const QString frame_path = out_dir + "/qa_report.csv";
  QString text = csv_row({"Results", "Frame", "Class", "TP", "FP", "FN", "AI-Qty", "Reviewed-Qty", "Reviewer"});
  for (const auto& f : r.frames) {
    text += csv_row({f.results, f.frame, f.cls, QString::number(f.tp), QString::number(f.fp), QString::number(f.fn),
                     f.ai_qty, f.reviewed_qty, f.reviewer});
  }
  write_file(frame_path, text);

  const QString summary_path = out_dir + "/qa_summary.csv";
  text = csv_row({"Class", "TP", "FP", "FN", "Precision", "Recall", "F1", "Added", "Deleted", "Modified",
                  "Reclassified", "AI-Qty", "Reviewed-Qty", "Qty-Diff-%"});
  for (const auto& row : summary_rows(r)) {
    QStringList fields;
    for (const auto& v : row) fields << cell_text(v);
    text += csv_row(fields);
  }
  text += QStringLiteral("\r\n");
  text += csv_row({"Reviewed frames", QString::number(r.reviewed), "of", QString::number(r.total)});
  text += csv_row({"Flagged frames", QString::number(r.flagged)});
  text += csv_row({"IoU threshold", py_float_str(r.iou_thr)});
  for (auto it = r.reviewers.begin(); it != r.reviewers.end(); ++it) {
    text += csv_row({"Reviewer", it.key(), QString::number(it.value())});
  }
  write_file(summary_path, text);
  return {QDir::toNativeSeparators(frame_path), QDir::toNativeSeparators(summary_path)};
}

int export_training_set(const Session& s, const QString& out_dir, const std::function<bool(int, int)>& progress) {
  const QString img_out = out_dir + "/images";
  const QString lbl_out = out_dir + "/labels";
  QDir().mkpath(img_out);
  QDir().mkpath(lbl_out);
  std::vector<const Frame*> reviewed;
  for (const Frame* fr : s.frames) {
    if (fr->is_reviewed()) reviewed.push_back(fr);
  }
  const int total = static_cast<int>(reviewed.size());
  QSet<QString> used;
  int n = 0;
  for (const Frame* fr : reviewed) {
    // canceling keeps the frames copied so far; data.yaml is still written below
    if (progress && progress(n, total)) break;
    QString name = fr->stem;
    if (used.contains(name)) name += "__" + QFileInfo(fr->results->path).fileName();  // same frame in two Results folders
    used.insert(name);
    const QString ext = u'.' + QFileInfo(fr->image_path).suffix();
    const QString dst = img_out + u'/' + name + ext;
    QFile::remove(dst);
    if (!QFile::copy(fr->image_path, dst)) {
      throw std::runtime_error(("Could not copy " + fr->image_path + " to " + dst).toStdString());
    }
    QFile copied(dst);  // keep the modification time, like shutil.copy2
    if (copied.open(QIODevice::ReadWrite)) {
      copied.setFileTime(QFileInfo(fr->image_path).lastModified(), QFileDevice::FileModificationTime);
    }
    write_labels(lbl_out + u'/' + name + ".txt", s.human_polygons(*fr));
    ++n;
  }
  QStringList names;
  for (const auto& c : all_classes()) names << c.name;
  const QString native = QDir::toNativeSeparators(img_out);
  write_file(out_dir + "/data.yaml", QStringLiteral("train: %1\nval: %1\n\nnc: %2\nnames: %3\n")
                                         .arg(native)
                                         .arg(names.size())
                                         .arg(py_list_repr(names)));
  if (progress) progress(n, total);
  return n;
}

}  // namespace dr
