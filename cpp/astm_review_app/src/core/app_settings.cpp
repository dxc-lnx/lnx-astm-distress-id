#include "core/app_settings.h"

namespace dr {

bool copy_settings_if_empty(QSettings& from, QSettings& to) {
  // Without this, allKeys() also lists organization-wide and system keys (on macOS the global domain)
  from.setFallbacksEnabled(false);
  to.setFallbacksEnabled(false);
  if (!to.allKeys().isEmpty()) return false;
  const QStringList keys = from.allKeys();
  if (keys.isEmpty()) return false;
  for (const QString& k : keys) to.setValue(k, from.value(k));
  to.sync();
  return true;
}

bool migrate_legacy_settings() {
  QSettings from(kLegacySettingsOrg, kLegacySettingsApp);
  QSettings to(kSettingsOrg, kSettingsApp);
  return copy_settings_if_empty(from, to);
}

}  // namespace dr
