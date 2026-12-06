#include "core/presence.h"
#include "core/label_io.h"
#include <QDir>
#include <QFile>
#include <QHash>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QSysInfo>
#include <algorithm>

namespace dr::presence {

namespace {

QString file_path(const QString& results_path, const QString& reviewer, const QString& host) {
  static const QRegularExpression unsafe(QStringLiteral("[^A-Za-z0-9_-]"));
  QString name = (reviewer + QStringLiteral("__") + host).replace(unsafe, QStringLiteral("_"));
  return QDir(results_path).filePath(kDir + u'/' + name + QStringLiteral(".json"));
}

bool same(const QString& a, const QString& b) { return a.compare(b, Qt::CaseInsensitive) == 0; }

}  // namespace

QString this_host() {
  const QString h = QSysInfo::machineHostName();
  return h.isEmpty() ? QStringLiteral("unknown") : h;
}

void touch(const QString& results_path, const QString& reviewer, const QString& host) {
  if (reviewer.isEmpty()) return;
  QDir(results_path).mkpath(kDir);
  const QJsonObject o{{"reviewer", reviewer},
                      {"host", host},
                      {"seen", QDateTime::currentDateTimeUtc().toString(Qt::ISODate)}};
  try {
    atomic_write_text(file_path(results_path, reviewer, host), QString::fromUtf8(QJsonDocument(o).toJson()));
  } catch (...) {  // read-only folder, sync client holding the file, ...: presence is best effort
  }
}

void leave(const QString& results_path, const QString& reviewer, const QString& host) {
  if (!reviewer.isEmpty()) QFile::remove(file_path(results_path, reviewer, host));
}

QList<Entry> others(const QString& results_path, const QString& reviewer, const QString& host, const QDateTime& now) {
  const QDir dir(QDir(results_path).filePath(kDir));
  QHash<QString, Entry> by_key;  // Dropbox "conflicted copy" files repeat a reviewer: keep the newest
  for (const QString& name : dir.entryList({QStringLiteral("*.json")}, QDir::Files)) {
    QFile f(dir.filePath(name));
    if (!f.open(QIODevice::ReadOnly)) continue;
    const QJsonObject o = QJsonDocument::fromJson(f.readAll()).object();
    Entry e{o.value("reviewer").toString(), o.value("host").toString(),
            QDateTime::fromString(o.value("seen").toString(), Qt::ISODate)};
    if (e.reviewer.isEmpty() || !e.seen.isValid()) continue;
    if (same(e.reviewer, reviewer) && same(e.host, host)) continue;
    if (e.seen.secsTo(now) > kStaleSec) continue;
    auto it = by_key.find(e.key().toLower());
    if (it == by_key.end() || it->seen < e.seen) by_key.insert(e.key().toLower(), e);
  }
  QList<Entry> out = by_key.values();
  std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) { return a.seen > b.seen; });
  return out;
}

}  // namespace dr::presence
