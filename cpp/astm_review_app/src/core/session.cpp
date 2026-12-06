#include "core/session.h"

#include "core/pred_images.h"
#include "core/pyfmt.h"
#include "core/qa.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>

#include <algorithm>
#include <stdexcept>

namespace dr {

namespace {

const QStringList kImageExts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"};

QString abspath(const QString& p) { return QDir::cleanPath(QFileInfo(p).absoluteFilePath()); }

QString join(const QString& a, const QString& b) { return a + u'/' + b; }

void walk(const QString& dir, QStringList& found) {
  if (is_results_dir(dir)) {
    found << dir;
    return;  // don't descend into images/labels
  }
  // os.walk(followlinks=False): symlinked directories are not entered
  const auto subdirs = QDir(dir).entryList(QDir::Dirs | QDir::NoDotAndDotDot | QDir::NoSymLinks | QDir::Hidden);
  for (const QString& d : subdirs) {
    if (d.startsWith(u'.') || d == u"venv") continue;
    walk(join(dir, d), found);
  }
}

// predict.csv names frames '<img_dir>/res_<orig>.jpg'; returns '<orig>'.
QString orig_from_image_name(QString name) {
  name.replace(u'\\', u'/');
  QString orig = QFileInfo(name.section(u'/', -1)).completeBaseName();
  if (orig.startsWith(QStringLiteral("res_"))) orig = orig.mid(4);
  return orig;
}

// Moves `src` (inside Results folder `root`) to root/_deleted/<same relative path>. An existing file
// there (a frame deleted, restored and deleted again) is kept and the new one gets a time suffix.
bool move_to_deleted(const QString& root, const QString& src, QString* error) {
  const QString rel = QDir(root).relativeFilePath(src);
  QString dst = join(join(root, kDeletedDir), rel);
  if (QFileInfo::exists(dst)) {
    const QFileInfo fi(dst);
    dst = join(fi.path(), fi.completeBaseName() + u'_' +
                              QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd-HHmmss")) + u'.' +
                              fi.suffix());
  }
  QDir().mkpath(QFileInfo(dst).absolutePath());
  QFile f(src);
  if (f.rename(dst)) return true;  // falls back to copy + remove across drives
  *error = QStringLiteral("Cannot move %1 to %2: %3").arg(QDir::toNativeSeparators(src),
                                                         QDir::toNativeSeparators(dst), f.errorString());
  return false;
}

bool edits_nonzero(const QJsonObject& st) {
  const QJsonObject e = st.value("edits").toObject();
  for (const char* k : {"added", "deleted", "modified", "reclassified"}) {
    if (e.value(k).toDouble() != 0) return true;
  }
  return false;
}

}  // namespace

bool is_results_dir(const QString& path) {
  return QFileInfo(join(path, "images")).isDir() && QFileInfo(join(path, "labels")).isDir();
}

QStringList find_results_dirs(const QString& root) {
  if (is_results_dir(root)) return {root};
  QStringList found;
  walk(root, found);
  std::stable_sort(found.begin(), found.end(), natural_less);
  return found;
}

QString now_iso() { return QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-ddTHH:mm:ss")); }

// ---- Frame ----------------------------------------------------------------------------

QJsonObject Frame::status() const { return results->frame_status(stem); }

bool Frame::is_reviewed() const { return status().value("status").toString() == kReviewed; }

bool Frame::is_flagged() const {
  const QJsonValue v = status().value("flagged");
  return v.isBool() ? v.toBool() : (!v.isNull() && !v.isUndefined() && v.toVariant().toBool());
}

bool Frame::has_edits() const { return edits_nonzero(status()); }

QString Frame::display_name() const { return stem.split(QStringLiteral("__")).last(); }

// ---- ResultsDir ---------------------------------------------------------------------------

ResultsDir::ResultsDir(const QString& p) : path(abspath(p)), status_path(join(path, kStatusFile)) {
  data = QJsonObject{{"version", 1}, {"frames", QJsonObject{}}};
  QFile f(status_path);
  if (f.exists()) {
    if (!f.open(QIODevice::ReadOnly)) {
      throw std::runtime_error(("Cannot read " + status_path + ": " + f.errorString()).toStdString());
    }
    QJsonParseError err;
    QJsonDocument doc = QJsonDocument::fromJson(f.readAll(), &err);
    if (err.error != QJsonParseError::NoError || !doc.isObject()) {
      throw std::runtime_error(("Corrupt " + status_path + ": " + err.errorString()).toStdString());
    }
    data = doc.object();
    if (!data.value("frames").isObject()) data["frames"] = QJsonObject{};
    const QFileInfo fi(status_path);
    status_mtime_ = fi.lastModified().toMSecsSinceEpoch();
    status_size_ = fi.size();
  }
  const QString img_dir = join(path, "images");
  QStringList names = QDir(img_dir).entryList(QDir::Files | QDir::Hidden | QDir::System, QDir::NoSort);
  std::sort(names.begin(), names.end());  // stable base order, then natural order like Python
  std::stable_sort(names.begin(), names.end(), natural_less);
  for (const QString& name : names) {
    const QString lower = name.toLower();
    if (std::none_of(kImageExts.begin(), kImageExts.end(), [&](const QString& e) { return lower.endsWith(e); })) {
      continue;
    }
    auto fr = std::make_unique<Frame>();
    fr->results = this;
    fr->stem = QFileInfo(name).completeBaseName();
    fr->image_path = join(img_dir, name);
    fr->ai_label_path = join(join(path, "labels"), fr->stem + ".txt");
    fr->reviewed_label_path = join(join(path, kReviewedDir), fr->stem + ".txt");
    frames.push_back(std::move(fr));
  }
  load_csv();
}

QString ResultsDir::label() const {
  QStringList parts = QString(path).replace(u'\\', u'/').split(u'/');
  QStringList tail = parts.mid(std::max<qsizetype>(0, parts.size() - 4));
  QStringList out;
  for (const auto& p : tail) {
    if (p != u"processed_frames") out << p;
  }
  return out.join(u'/');
}

void ResultsDir::refresh_status(bool force) const {
  const qint64 now = QDateTime::currentMSecsSinceEpoch();
  if (!force && status_checked_ms_ >= 0 && now - status_checked_ms_ < 1000) return;
  status_checked_ms_ = now;
  const QFileInfo fi(status_path);
  if (!fi.exists()) return;
  const qint64 mtime = fi.lastModified().toMSecsSinceEpoch(), size = fi.size();
  if (mtime == status_mtime_ && size == status_size_) return;
  QFile f(status_path);
  if (!f.open(QIODevice::ReadOnly)) return;
  QJsonParseError err;
  const QJsonDocument doc = QJsonDocument::fromJson(f.readAll(), &err);
  if (err.error != QJsonParseError::NoError || !doc.isObject()) return;
  data = doc.object();
  if (!data.value("frames").isObject()) data["frames"] = QJsonObject{};
  status_mtime_ = mtime;
  status_size_ = size;
  apply_pending();
}

void ResultsDir::apply_pending() const {
  if (pending_.isEmpty()) return;
  QJsonObject all = data.value("frames").toObject();
  for (auto it = pending_.cbegin(); it != pending_.cend(); ++it) {
    if (it.value()) {
      all[it.key()] = *it.value();
    } else {
      all.remove(it.key());
    }
  }
  data["frames"] = all;
}

void ResultsDir::begin_status_batch() { ++batch_depth_; }

void ResultsDir::end_status_batch() {
  if (batch_depth_ == 0 || --batch_depth_ > 0 || pending_.isEmpty()) return;
  refresh_status(true);  // other reviewers' writes made meanwhile, with our changes re-applied on top
  apply_pending();
  save_status();
  pending_.clear();
}

QJsonObject ResultsDir::frame_status(const QString& stem) const {
  refresh_status();
  return data.value("frames").toObject().value(stem).toObject();
}

QJsonObject ResultsDir::update_status(const QString& stem, const QJsonObject& fields) {
  refresh_status(batch_depth_ == 0);
  QJsonObject all = data.value("frames").toObject();
  QJsonObject entry = all.contains(stem) ? all.value(stem).toObject() : QJsonObject{{"status", kUnreviewed}};
  for (auto it = fields.begin(); it != fields.end(); ++it) entry[it.key()] = it.value();
  all[stem] = entry;
  data["frames"] = all;
  if (batch_depth_) {
    pending_[stem] = entry;
  } else {
    save_status();
  }
  return entry;
}

void ResultsDir::clear_status(const QString& stem) {
  refresh_status(batch_depth_ == 0);
  QJsonObject all = data.value("frames").toObject();
  all.remove(stem);
  data["frames"] = all;
  if (batch_depth_) {
    pending_[stem] = std::nullopt;
  } else {
    save_status();
  }
}

void ResultsDir::save_status() {
  atomic_write_text(status_path, json_dump(data, 2));
  ++status_writes_;
  const QFileInfo fi(status_path);
  status_mtime_ = fi.lastModified().toMSecsSinceEpoch();
  status_size_ = fi.size();
}

QHash<QString, QString> ResultsDir::stems_by_orig() const {
  QHash<QString, QString> by_orig;
  for (const auto& fr : frames) by_orig[fr->stem] = fr->stem;
  for (const auto& fr : frames) {
    const QString last = fr->stem.split(QStringLiteral("__")).last();
    if (!by_orig.contains(last)) by_orig[last] = fr->stem;
  }
  return by_orig;
}

void ResultsDir::load_csv() {
  // The CSV names frames '<img_dir>/res_<orig>.jpg' while images/ holds '<location>__<video>__<orig>.jpg'.
  QFile f(join(path, "predict.csv"));
  if (!f.exists() || !f.open(QIODevice::ReadOnly)) return;
  const QHash<QString, QString> by_orig = stems_by_orig();
  QString text = QString::fromUtf8(f.readAll());
  if (text.startsWith(QChar(0xfeff))) text.remove(0, 1);
  auto rows = csv_parse(text);
  if (rows.empty()) return;
  csv_header = rows[0];
  for (size_t r = 1; r < rows.size(); ++r) {
    CsvRow row;
    for (int c = 0; c < csv_header.size(); ++c) {
      row[csv_header[c]] = c < rows[r].size() ? rows[r][c] : QString();  // DictReader restval=None
    }
    const QString stem = by_orig.value(orig_from_image_name(row.value("Image-Name")));
    if (!stem.isEmpty()) csv_rows[stem] = row;
  }
}

void ResultsDir::remove_predict_rows(const QString& stem) {
  csv_rows.remove(stem);
  const QString csv_path = join(path, "predict.csv");
  QFile f(csv_path);
  if (!f.exists()) return;
  if (!f.open(QIODevice::ReadOnly)) {
    throw std::runtime_error(("Cannot read " + csv_path + ": " + f.errorString()).toStdString());
  }
  QString text = QString::fromUtf8(f.readAll());
  f.close();
  const bool bom = text.startsWith(QChar(0xfeff));
  if (bom) text.remove(0, 1);
  const auto rows = csv_parse(text);
  if (rows.empty()) return;
  const QStringList header = rows[0];
  const int name_col = header.indexOf(QStringLiteral("Image-Name"));
  if (name_col < 0) return;
  const QHash<QString, QString> by_orig = stems_by_orig();
  std::vector<QStringList> kept;
  for (size_t r = 1; r < rows.size(); ++r) {
    const QString name = name_col < rows[r].size() ? rows[r][name_col] : QString();
    if (by_orig.value(orig_from_image_name(name)) != stem) kept.push_back(rows[r]);
  }
  if (kept.size() + 1 == rows.size()) return;  // the frame had no row

  QString csv = bom ? QString(QChar(0xfeff)) : QString();
  csv += csv_row(header);
  for (const auto& row : kept) csv += csv_row(row);
  if (!text.contains(QStringLiteral("\r\n"))) csv.replace(QStringLiteral("\r\n"), QStringLiteral("\n"));  // keep its line endings
  atomic_write_text(csv_path, csv);

  // predict_v5_merge.py writes predict.json as {"video_info": {...}, "frame_data": [csv rows]} with
  // json.dump(indent=4); rebuild it the same way from the remaining rows.
  const QString json_path = join(path, "predict.json");
  QFile jf(json_path);
  if (!jf.exists()) return;
  if (!jf.open(QIODevice::ReadOnly)) {
    throw std::runtime_error(("Cannot read " + json_path + ": " + jf.errorString()).toStdString());
  }
  const QByteArray old_json = jf.readAll();
  jf.close();
  const QString pad1(4, u' '), pad2(8, u' '), pad3(12, u' ');
  QStringList members;
  if (const auto info = json_redump_member(old_json, QStringLiteral("video_info"), 4, 1)) {
    members << pad1 + json_string(QStringLiteral("video_info")) + QStringLiteral(": ") + *info;
  }
  QStringList items;
  for (const auto& row : kept) {
    QStringList fields;
    for (int c = 0; c < header.size(); ++c) {
      const QString v = c < row.size() ? json_string(row[c]) : QStringLiteral("null");  // DictReader restval=None
      fields << pad3 + json_string(header[c]) + QStringLiteral(": ") + v;
    }
    items << pad2 + QStringLiteral("{\n") + fields.join(QStringLiteral(",\n")) + u'\n' + pad2 + u'}';
  }
  const QString frame_data =
      items.isEmpty() ? QStringLiteral("[]") : QStringLiteral("[\n") + items.join(QStringLiteral(",\n")) + u'\n' + pad1 + u']';
  members << pad1 + json_string(QStringLiteral("frame_data")) + QStringLiteral(": ") + frame_data;
  atomic_write_text(json_path, QStringLiteral("{\n") + members.join(QStringLiteral(",\n")) + QStringLiteral("\n}"));
}

// ---- Session --------------------------------------------------------------------------------

Session::Session(const QString& r, const QString& space) : root(abspath(r)), label_space(space) {
  for (const QString& p : find_results_dirs(root)) {
    results.push_back(std::make_unique<ResultsDir>(p));
  }
  for (const auto& res : results) {
    for (const auto& fr : res->frames) frames.push_back(fr.get());
  }
}

std::pair<double, double> Session::norm_scale(double img_w, double img_h) const {
  if (label_space == kLabelSpaceWidth) return {img_w, img_w};
  return {img_w, img_h};
}

Polygons Session::ai_polygons(const Frame& f) const { return read_labels(f.ai_label_path); }

bool Session::has_reviewed_labels(const Frame& f) const { return QFileInfo::exists(f.reviewed_label_path); }

Polygons Session::human_polygons(const Frame& f) const {
  if (!has_reviewed_labels(f)) return ai_polygons(f);
  Polygons polys = read_labels(f.reviewed_label_path);
  const QJsonObject st = f.status();
  const QJsonValue origins = st.value("origins"), sources = st.value("sources"), users = st.value("users");
  if (origins.isArray() && origins.toArray().size() == static_cast<qsizetype>(polys.size())) {
    const QJsonArray o = origins.toArray();
    const QJsonArray s = sources.isArray() ? sources.toArray() : QJsonArray();
    // saved before per-polygon users existed, or edited outside the apps: no users
    const QJsonArray u = users.isArray() && users.toArray().size() == static_cast<qsizetype>(polys.size())
                             ? users.toArray()
                             : QJsonArray();
    for (size_t i = 0; i < polys.size(); ++i) {
      const QJsonValue ov = o[static_cast<qsizetype>(i)];
      polys[i].origin = ov.isDouble() ? std::optional<int>(ov.toInt()) : std::nullopt;
      const QString src = i < static_cast<size_t>(s.size()) ? s[static_cast<qsizetype>(i)].toString() : QString();
      polys[i].source = !src.isEmpty() ? src : (polys[i].origin ? kSourceAi : kSourceAdded);
      if (!u.isEmpty()) polys[i].user = u[static_cast<qsizetype>(i)].toString();
    }
  } else {  // written outside the app: let qa::edit_status fall back to IoU matching
    for (auto& p : polys) {
      p.origin.reset();
      p.source = kSourceUnknown;
    }
  }
  return polys;
}

QJsonObject Session::save_human(const Frame& f, const Polygons& polys, const QString& reviewer) {
  write_labels(f.reviewed_label_path, polys);
  const EditCounts c = edit_counts(ai_polygons(f), polys);
  QJsonArray origins, sources, users;
  for (const auto& p : polys) {
    origins.append(p.origin ? QJsonValue(*p.origin) : QJsonValue(QJsonValue::Null));
    sources.append(p.source);
    users.append(p.user);
  }
  QJsonObject fields{
      {"origins", origins},
      {"sources", sources},
      {"users", users},
      {"edits", QJsonObject{{"added", c.added}, {"deleted", c.deleted}, {"modified", c.modified},
                            {"reclassified", c.reclassified}}},
      {"last_editor", reviewer},
      {"edited_at", now_iso()},
  };
  return f.results->update_status(f.stem, fields);
}

void Session::mark_reviewed(const Frame& f, const Polygons& polys, const QString& reviewer, bool reviewed) {
  if (reviewed) {
    save_human(f, polys, reviewer);
    f.results->update_status(f.stem, {{"status", kReviewed}, {"reviewer", reviewer}, {"reviewed_at", now_iso()}});
  } else {
    f.results->update_status(f.stem, {{"status", kUnreviewed}});
  }
}

void Session::set_flag(const Frame& f, bool flagged, const QString& comment, const QString& reviewer) {
  f.results->update_status(f.stem, {{"flagged", flagged}, {"comment", comment}, {"flagged_by", reviewer},
                                    {"flagged_at", now_iso()}});
}

void Session::reset_to_ai(const Frame& f) {
  QFile::remove(f.reviewed_label_path);
  f.results->clear_status(f.stem);
}

QStringList Session::delete_frame(int index) {
  if (index < 0 || index >= static_cast<int>(frames.size())) throw std::runtime_error("No such frame");
  Frame* fr = frames[index];
  ResultsDir* res = fr->results;
  const QString root = res->path;
  QString error;
  if (!move_to_deleted(root, fr->image_path, &error)) throw std::runtime_error(error.toStdString());

  QStringList problems;
  for (const QString& p : {find_prediction_image(*fr), fr->ai_label_path, fr->reviewed_label_path}) {
    if (!p.isEmpty() && QFileInfo::exists(p) && !move_to_deleted(root, p, &error)) problems << error;
  }
  try {
    res->clear_status(fr->stem);
  } catch (const std::exception& e) {
    problems << QString::fromUtf8(e.what());
  }
  try {
    res->remove_predict_rows(fr->stem);
  } catch (const std::exception& e) {
    problems << QString::fromUtf8(e.what());
  }

  // frames holds raw pointers into res->frames, so drop it here before freeing the Frame
  frames.erase(frames.begin() + index);
  auto& owned = res->frames;
  owned.erase(std::find_if(owned.begin(), owned.end(), [fr](const auto& p) { return p.get() == fr; }));
  return problems;
}

Counts Session::counts() const {
  Counts c;
  c.total = static_cast<int>(frames.size());
  for (const Frame* f : frames) {
    if (f->is_reviewed()) ++c.reviewed;
    if (f->is_flagged()) ++c.flagged;
  }
  return c;
}

}  // namespace dr
