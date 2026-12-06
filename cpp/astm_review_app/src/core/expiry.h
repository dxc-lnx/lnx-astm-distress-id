// Expiration date of this build, with an offline guard against setting the PC clock back.
//
// The expiry date is fixed at build (configure) time: DR_VALID_DAYS after the build date, or
// DR_EXPIRES_ON. To detect a clock that was set back, the app keeps the latest date it has seen in two
// HMAC-signed records (registry/QSettings and a file in the local app data folder), and also looks at the
// review dates in the review_status.json files it opens. This is a deterrent, not copy protection: a
// determined person can still patch the executable.
#pragma once

#include "core/app_settings.h"
#include <QDate>
#include <QString>

#include <optional>

namespace dr {

class Session;

namespace expiry {

struct Config {
  QDate build_date;
  std::optional<QDate> expires_on;  // empty = never expires
  QString contact;                  // who to ask for a new version
};

// From the compile definitions (DR_BUILD_DATE, DR_VALID_DAYS, DR_EXPIRES_ON, DR_EXPIRY_CONTACT).
Config build_config();

enum class Status { Ok, Warn, Expired, ClockBack, Tampered };

struct Result {
  Status status = Status::Ok;
  QDate today;
  QDate evidence;  // latest date seen before today (build date, records, review files)
  int days_left = 0;
  bool blocks() const { return status == Status::Expired || status == Status::ClockBack || status == Status::Tampered; }
};

constexpr int kWarnDays = 30;       // warn this many days before expiry
constexpr int kClockToleranceDays = 2;  // time zones / slightly wrong clocks

// The decision, without any I/O.
Result evaluate(const QDate& today, const Config& cfg, const QDate& latest_evidence);

// Today's local date. Builds configured with DR_ALLOW_DATE_OVERRIDE=ON (testing only) honour the
// DISTRESS_REVIEW_TODAY=YYYY-MM-DD environment variable.
QDate today();

// Where the signed "latest date seen" records live. Records are keyed by a hash of the machine id, so
// a roaming profile or copied app-data folder from another PC is simply ignored.
struct Store {
  QString settings_org = kSettingsOrg;
  QString settings_app = kSettingsApp;
  QString file_dir;      // folder for the file record
  QByteArray machine_id;  // QSysInfo::machineUniqueId(), or the host name
};
Store default_store();

struct Records {
  QDate latest;           // newest valid record (invalid date if none)
  bool tampered = false;  // a record for this machine exists but its signature does not match
};
Records read_records(const Store& store);
// Stores max(existing, d) in both places. Never lowers the stored date.
void record_seen(const Store& store, const QDate& d);

// Newest review/edit/flag date written into the session's review_status.json files (their timestamps
// and file modification times). Invalid date if there are none.
QDate newest_review_date(const Session& session);

// Reads the records, evaluates, and on success records today. `extra_evidence`: e.g. a session's
// newest review date.
Result check(const Store& store, const Config& cfg, const QDate& extra_evidence = QDate());

// Text for the user: why the app is blocked, or the upcoming-expiry warning.
QString message(const Result& r, const Config& cfg);

}  // namespace expiry
}  // namespace dr
