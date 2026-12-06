// Who else has a Results folder open, so reviewers sharing it (e.g. through Dropbox) can coordinate.
//
// Each running app keeps one small file per (reviewer, computer) in <Results>/review_presence/ for the
// folder it is showing, rewrites it every kHeartbeatSec, and removes it when it moves to another folder or
// quits. A file not refreshed within kStaleSec (crash, sleep, lost sync) is ignored. Times are UTC, so
// reviewers in different time zones compare correctly; clocks only need to agree within a few minutes.
#pragma once

#include <QDateTime>
#include <QList>
#include <QString>

namespace dr::presence {

inline const QString kDir = QStringLiteral("review_presence");
constexpr int kHeartbeatSec = 60;
constexpr int kStaleSec = 5 * 60;

struct Entry {
  QString reviewer, host;
  QDateTime seen;  // UTC
  QString key() const { return reviewer + u'@' + host; }
};

QString this_host();

// Announce / refresh `reviewer` on `host` in the Results folder `results_path`. Errors are ignored.
void touch(const QString& results_path, const QString& reviewer, const QString& host);
// Remove that announcement.
void leave(const QString& results_path, const QString& reviewer, const QString& host);
// Fresh announcements by anyone but (`reviewer`, `host`), newest first, one per reviewer and computer.
QList<Entry> others(const QString& results_path, const QString& reviewer, const QString& host,
                    const QDateTime& now = QDateTime::currentDateTimeUtc());

}  // namespace dr::presence
