// QA summary dashboard, settings, flag comment, and shortcut help dialogs.
// Port of review_app/ui/dialogs.py.
#pragma once

#include "core/exports.h"
#include "core/quantities.h"

#include <QDialog>
#include <QMap>
#include <QSet>
#include <QString>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QTableWidget;
class QSettings;

namespace dr {

class Session;

class QaDialog : public QDialog {
  Q_OBJECT

 public:
  QaDialog(Session* session, const Flags& flags, double iou_thr, QWidget* parent = nullptr);

 private:
  void compute();
  void export_csv();

  Session* session_;
  Flags flags_;
  QaReport report_;
  QDoubleSpinBox* iou_;
  QLabel* header_;
  QTableWidget* table_;
};

struct SamSettings {
  QString model;       // kSamModelAuto / kSamModelBase / kSamModelTiny
  QString models_dir;  // '' = default locations
  QString device;      // kSamDeviceAuto / kSamDeviceGpu / kSamDeviceCpu
};

class SettingsDialog : public QDialog {
  Q_OBJECT

 public:
  SettingsDialog(const QString& reviewer, const Flags& flags, const QString& label_space, double iou_thr,
                 const SamSettings& sam, const QString& sam_device_info, QWidget* parent = nullptr);

  QString reviewer() const;
  Flags flags() const;
  QString label_space() const;
  double iou_thr() const;
  SamSettings sam_settings() const;

 private:
  QLineEdit* reviewer_;
  QCheckBox* ravel_;
  QCheckBox* pothole_;
  QCheckBox* lt_block_;
  QComboBox* space_;
  QDoubleSpinBox* iou_;
  QComboBox* sam_model_;
  QLineEdit* sam_dir_;
  QComboBox* sam_device_;
};

// Review > Filter by Distress: type x severity grid of class checkboxes.
class DistressFilterDialog : public QDialog {
  Q_OBJECT

 public:
  explicit DistressFilterDialog(const QSet<int>& selected, QWidget* parent = nullptr);

  QSet<int> selected() const;

 private:
  QMap<int, QCheckBox*> boxes_;  // class id -> checkbox
};

// Recent reviewer names (QSettings "recent_reviewers", newline-separated, shared with the Python app).
QStringList recent_reviewers(const QSettings& settings);
void remember_reviewer(QSettings& settings, const QString& name);  // also sets "reviewer"

// "Who is reviewing?" at every start: several people may share one PC or Windows account.
class SignInDialog : public QDialog {
  Q_OBJECT

 public:
  SignInDialog(const QStringList& recent, const QString& current, bool startup, QWidget* parent = nullptr);
  QString value() const;

 private:
  QComboBox* name_;
};

class FlagDialog : public QDialog {
  Q_OBJECT

 public:
  FlagDialog(const QString& comment, QWidget* parent = nullptr);
  bool flagged() const;
  QString comment() const;

 private:
  QCheckBox* flagged_;
  QLineEdit* comment_;
};

class ShortcutsDialog : public QDialog {
  Q_OBJECT

 public:
  explicit ShortcutsDialog(QWidget* parent = nullptr);
};

}  // namespace dr
