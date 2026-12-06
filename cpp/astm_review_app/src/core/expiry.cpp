#include "core/expiry.h"

#include "core/session.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QMessageAuthenticationCode>
#include <QSaveFile>
#include <QSettings>
#include <QStandardPaths>
#include <QSysInfo>

#include <algorithm>

#ifndef DR_BUILD_DATE
#define DR_BUILD_DATE ""
#endif
#ifndef DR_VALID_DAYS
#define DR_VALID_DAYS 0
#endif
#ifndef DR_EXPIRES_ON
#define DR_EXPIRES_ON ""
#endif
#ifndef DR_EXPIRY_CONTACT
#define DR_EXPIRY_CONTACT "the person who gave you this app"
#endif

namespace dr::expiry {

namespace {

// Part of the HMAC key (together with the machine id). Changing it invalidates existing records,
// which then count as tampered, so keep it stable across releases.
const char kSecret[] = "dr-review-7f3c1e9a-4b62-4d8e-a1f5-2c9b8e0d6a73";
const QString kRecordFormat = QStringLiteral("1|%1|%2");  // version | date | machine hash

QByteArray machine_hash(const Store& s) {
  return QCryptographicHash::hash(s.machine_id + kSecret, QCryptographicHash::Sha256).toHex().left(16);
}

QByteArray sign(const QString& payload, const Store& s) {
  return QMessageAuthenticationCode::hash(payload.toUtf8(), QByteArray(kSecret) + s.machine_id,
                                          QCryptographicHash::Sha256)
      .toHex();
}

QString make_record(const QDate& d, const Store& s) {
  const QString payload = kRecordFormat.arg(d.toString(Qt::ISODate), QString::fromLatin1(machine_hash(s)));
  return payload + u'|' + QString::fromLatin1(sign(payload, s));
}

// Valid date, or nothing when the text is absent; *bad = true when present but not genuine.
std::optional<QDate> parse_record(const QString& text, const Store& s, bool* bad) {
  if (text.isEmpty()) return std::nullopt;
  const int cut = text.lastIndexOf(u'|');
  const QString payload = text.left(cut);
  const QStringList parts = payload.split(u'|');
  const QDate d = parts.size() == 3 ? QDate::fromString(parts[1], Qt::ISODate) : QDate();
  if (cut < 0 || !d.isValid() || parts[0] != u"1" || parts[2] != QString::fromLatin1(machine_hash(s)) ||
      text.mid(cut + 1).toLatin1() != sign(payload, s)) {
    *bad = true;
    return std::nullopt;
  }
  return d;
}

QString settings_key(const Store& s) { return QStringLiteral("cpp_lic/") + QString::fromLatin1(machine_hash(s)); }

QString file_path(const Store& s) {
  return s.file_dir + QStringLiteral("/state-") + QString::fromLatin1(machine_hash(s)) + QStringLiteral(".dat");
}

QDate later(const QDate& a, const QDate& b) {
  if (!a.isValid()) return b;
  if (!b.isValid()) return a;
  return std::max(a, b);
}

}  // namespace

Config build_config() {
  Config c;
  c.build_date = QDate::fromString(QStringLiteral(DR_BUILD_DATE), Qt::ISODate);
  const QDate fixed = QDate::fromString(QStringLiteral(DR_EXPIRES_ON), Qt::ISODate);
  if (fixed.isValid()) {
    c.expires_on = fixed;
  } else if (DR_VALID_DAYS > 0 && c.build_date.isValid()) {
    c.expires_on = c.build_date.addDays(DR_VALID_DAYS);
  }
  c.contact = QStringLiteral(DR_EXPIRY_CONTACT);
  return c;
}

Result evaluate(const QDate& today, const Config& cfg, const QDate& latest_evidence) {
  Result r;
  r.today = today;
  r.evidence = later(latest_evidence, cfg.build_date);
  if (!cfg.expires_on) return r;  // no expiry: nothing to guard either
  if (r.evidence.isValid() && r.evidence > today.addDays(kClockToleranceDays)) {
    r.status = Status::ClockBack;
    return r;
  }
  const QDate effective = later(today, r.evidence);
  r.days_left = static_cast<int>(effective.daysTo(*cfg.expires_on));
  if (effective > *cfg.expires_on) {
    r.status = Status::Expired;
  } else if (r.days_left <= kWarnDays) {
    r.status = Status::Warn;
  }
  return r;
}

QDate today() {
#ifdef DR_ALLOW_DATE_OVERRIDE
  const QDate forced = QDate::fromString(qEnvironmentVariable("DISTRESS_REVIEW_TODAY"), Qt::ISODate);
  if (forced.isValid()) return forced;
#endif
  return QDate::currentDate();
}

Store default_store() {
  Store s;
  s.machine_id = QSysInfo::machineUniqueId();
  if (s.machine_id.isEmpty()) s.machine_id = QSysInfo::machineHostName().toUtf8();
  s.file_dir = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
  return s;
}

Records read_records(const Store& store) {
  Records out;
  bool bad = false;
  QSettings settings(store.settings_org, store.settings_app);
  if (auto d = parse_record(settings.value(settings_key(store)).toString(), store, &bad)) out.latest = later(out.latest, *d);
  QFile f(file_path(store));
  if (f.open(QIODevice::ReadOnly)) {
    if (auto d = parse_record(QString::fromUtf8(f.readAll()).trimmed(), store, &bad)) out.latest = later(out.latest, *d);
  }
  out.tampered = bad;
  return out;
}

void record_seen(const Store& store, const QDate& d) {
  if (!d.isValid()) return;
  const Records existing = read_records(store);
  // Always rewrite both places: one of them may have been deleted
  const QString rec = make_record(later(existing.latest, d), store);
  QSettings settings(store.settings_org, store.settings_app);
  settings.setValue(settings_key(store), rec);
  settings.sync();
  if (!store.file_dir.isEmpty()) {
    QDir().mkpath(store.file_dir);
    QSaveFile f(file_path(store));
    if (f.open(QIODevice::WriteOnly)) {
      f.write(rec.toUtf8());
      f.commit();
    }
  }
}

QDate newest_review_date(const Session& session) {
  QDate newest;
  for (const auto& res : session.results) {
    if (QFileInfo::exists(res->status_path)) {
      newest = later(newest, QFileInfo(res->status_path).lastModified().date());
    }
    const QJsonObject frames = res->data.value("frames").toObject();
    for (auto it = frames.begin(); it != frames.end(); ++it) {
      const QJsonObject st = it.value().toObject();
      for (const char* key : {"reviewed_at", "edited_at", "flagged_at"}) {
        const QDateTime t = QDateTime::fromString(st.value(key).toString(), Qt::ISODate);
        if (t.isValid()) newest = later(newest, t.date());
      }
    }
  }
  return newest;
}

Result check(const Store& store, const Config& cfg, const QDate& extra_evidence) {
  if (!cfg.expires_on) return evaluate(today(), cfg, QDate());
  const Records rec = read_records(store);
  Result r = evaluate(today(), cfg, later(rec.latest, extra_evidence));
  if (rec.tampered) r.status = Status::Tampered;
  if (!r.blocks()) record_seen(store, later(r.today, extra_evidence));
  return r;
}

QString message(const Result& r, const Config& cfg) {
  const QString exp = cfg.expires_on ? cfg.expires_on->toString(Qt::ISODate) : QString();
  switch (r.status) {
    case Status::Expired:
      return QStringLiteral("This version of ASTM Distress Review expired on %1.\n\nPlease get a new version from %2.\n\n"
                            "Reviews already saved in the Results folders are not affected.")
          .arg(exp, cfg.contact);
    case Status::ClockBack:
      return QStringLiteral("The date on this PC (%1) is earlier than the date ASTM Distress Review was last used or "
                            "reviews were saved (%2).\n\nPlease correct the date and time (Windows Settings › Time & "
                            "language), then start the app again.")
          .arg(r.today.toString(Qt::ISODate), r.evidence.toString(Qt::ISODate));
    case Status::Tampered:
      return QStringLiteral("ASTM Distress Review's license data on this PC was modified, so the app cannot start.\n\n"
                            "Please contact %1.")
          .arg(cfg.contact);
    case Status::Warn:
      return QStringLiteral("This version of ASTM Distress Review expires on %1 (in %2 day(s)). Please get a new version "
                            "from %3.")
          .arg(exp)
          .arg(r.days_left)
          .arg(cfg.contact);
    case Status::Ok:
      break;
  }
  return exp.isEmpty() ? QStringLiteral("This version does not expire.") : QStringLiteral("Valid until %1.").arg(exp);
}

}  // namespace dr::expiry
