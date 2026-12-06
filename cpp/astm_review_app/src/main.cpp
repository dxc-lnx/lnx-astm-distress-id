// Entry point: ASTMDistressReview [results_or_project_folder]
#include "core/app_settings.h"
#include "core/expiry.h"
#include "ui/main_window.h"

#include <QApplication>
#include <QIcon>
#include <QImageReader>
#include <QMessageBox>
#include <QSettings>
#include <QTimer>

int main(int argc, char** argv) {
  // Stitched "combine" frames can be 1200 x 20000+ px and wide frames larger still; drop Qt's 256 MB
  // image limit so only available memory bounds the image size
  QImageReader::setAllocationLimit(0);
  QApplication app(argc, argv);
  QApplication::setApplicationName(QStringLiteral("ASTM Distress Review"));
  QApplication::setOrganizationName(dr::kSettingsOrg);
  QApplication::setStyle(QStringLiteral("Fusion"));
  QApplication::setWindowIcon(QIcon(QStringLiteral(":/resources/app_icon_256.png")));

  // First start after the rename from "Distress Review" (MTC): keep the saved settings and expiry record
  dr::migrate_legacy_settings();

  // Expiry: block an expired build (or a PC clock set back) before anything else
  const dr::expiry::Config cfg = dr::expiry::build_config();
  const dr::expiry::Result r = dr::expiry::check(dr::expiry::default_store(), cfg);
  if (r.blocks()) {
    QMessageBox::critical(nullptr, QStringLiteral("ASTM Distress Review"), dr::expiry::message(r, cfg));
    return 1;
  }

  const QStringList args = QApplication::arguments();
  dr::MainWindow win(args.size() > 1 ? args[1] : QString());
  win.show();
  if (r.status == dr::expiry::Status::Warn) {
    // Remind at most once a day
    QSettings settings(dr::kSettingsOrg, dr::kSettingsApp);
    const QString today = r.today.toString(Qt::ISODate);
    if (settings.value("cpp_lic_warned").toString() != today) {
      settings.setValue("cpp_lic_warned", today);
      QTimer::singleShot(500, &win, [&win, r, cfg] {
        QMessageBox::information(&win, QStringLiteral("ASTM Distress Review"), dr::expiry::message(r, cfg));
      });
    }
  }
  return QApplication::exec();
}
