// Where the app keeps its settings (QSettings organization / application), and the one-time copy of
// settings saved by the earlier "Distress Review" builds, which used "MTC" / "DistressReview".
#pragma once

#include <QSettings>
#include <QString>

namespace dr {

inline const QString kSettingsOrg = QStringLiteral("ASTM");
inline const QString kSettingsApp = QStringLiteral("ASTMDistressReview");
inline const QString kLegacySettingsOrg = QStringLiteral("MTC");
inline const QString kLegacySettingsApp = QStringLiteral("DistressReview");

// Copies every key of `from` into `to` when `to` has none of its own. Returns true if it copied.
// `from` is left as it is.
bool copy_settings_if_empty(QSettings& from, QSettings& to);

// Run once at startup, before anything reads settings: brings the legacy settings (including the
// signed expiry record under cpp_lic/) over to the new location on the first start of this app.
bool migrate_legacy_settings();

}  // namespace dr
