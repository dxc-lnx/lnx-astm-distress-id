// Right dock: polygons on the current frame and per-class quantities (AI vs reviewed).
// Port of review_app/ui/distress_panel.py.
#pragma once

#include "core/label_io.h"
#include "core/quantities.h"
#include "ui/canvas.h"

#include <QIcon>
#include <QSet>
#include <QWidget>

#include <optional>
#include <vector>

class QComboBox;
class QLabel;
class QTableWidget;

namespace dr {

QIcon class_icon(int cls_id);
QComboBox* class_combo(std::optional<int> current = std::nullopt);

class DistressPanel : public QWidget {
  Q_OBJECT

 public:
  explicit DistressPanel(QWidget* parent = nullptr);

  // Rebuild the table. In AI mode lists AI polygons (read only), otherwise the human layer plus (in
  // AI vs Human mode) the AI polygons the reviewer deleted. `fallback_user` (the frame's last editor)
  // is shown for edited polygons saved before per-polygon users were recorded.
  // `hidden`: human polygons hidden on the canvas (greyed rows; the eye button shows them again).
  void set_polygons(DisplayMode mode, const Polygons& ai, const Polygons& human, const MaskGeom& geom,
                    const QString& fallback_user = QString(), const QSet<qint64>& hidden = {});
  void select_uids(const QSet<qint64>& uids);
  void set_quantities(DisplayMode mode, const Quantities& q_ai, const Quantities& q_rev);

 signals:
  void polygon_clicked(qint64 uid);
  void delete_requested(qint64 uid);
  void class_change_requested(qint64 uid, int cls);
  void hide_toggled(qint64 uid, bool hidden);

 private:
  QLabel* title_;
  QTableWidget* table_;
  QTableWidget* qty_;
  std::vector<std::optional<qint64>> uids_;
  QSet<qint64> hidden_;
};

}  // namespace dr
