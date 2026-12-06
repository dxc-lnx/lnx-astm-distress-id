#include "ui/distress_panel.h"

#include "core/classes.h"
#include "core/pyfmt.h"
#include "core/qa.h"
#include "ui/polygon_item.h"

#include <QComboBox>
#include <QHash>
#include <QHeaderView>
#include <QLabel>
#include <QPixmap>
#include <QSplitter>
#include <QTableWidget>
#include <QToolButton>
#include <QVBoxLayout>

#include <cmath>

namespace dr {

namespace {

QTableWidgetItem* num_item(double v, bool is_signed = false) {
  QString text = fixed(v, 1);  // Python f'{v:.1f}'
  if (is_signed && !text.startsWith(u'-')) text.prepend(u'+');
  auto* item = new QTableWidgetItem(text);
  item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
  return item;
}

std::optional<QColor> status_color(EditStatus s) {
  switch (s) {
    case EditStatus::Added: return kColorAdded;
    case EditStatus::Modified:
    case EditStatus::Reclassified: return kColorEdited;
    case EditStatus::Deleted: return kColorDeleted;
    case EditStatus::Unchanged: break;
  }
  return std::nullopt;
}

// User column: first 4 letters of who last added or changed the polygon; 'AI' if untouched.
QTableWidgetItem* user_item(const Polygon& p, const QString& status, bool editable, const QString& fallback_user) {
  auto* item = new QTableWidgetItem;
  if (editable && !p.user.isEmpty()) {
    item->setText(p.user.left(4));
    item->setToolTip(QStringLiteral("Last added or changed by %1").arg(p.user));
  } else if (!editable || status == edit_status_name(EditStatus::Unchanged)) {
    item->setText(QStringLiteral("AI"));
    item->setToolTip(QStringLiteral("AI polygon, not changed by a reviewer"));
  } else if (!fallback_user.isEmpty()) {
    item->setText(fallback_user.left(4));
    item->setForeground(QBrush(QColor(140, 140, 140)));
    item->setToolTip(
        QStringLiteral("No per-polygon user was saved; last editor of this frame: %1").arg(fallback_user));
  } else {
    item->setText(QStringLiteral("?"));
    item->setToolTip(QStringLiteral("No reviewer name was saved for this polygon or frame"));
  }
  return item;
}

}  // namespace

QIcon class_icon(int cls_id) {
  static QHash<int, QIcon> swatches;
  if (!swatches.contains(cls_id)) {
    QPixmap pix(12, 12);
    pix.fill(class_qcolor(cls_id));
    swatches[cls_id] = QIcon(pix);
  }
  return swatches[cls_id];
}

QComboBox* class_combo(std::optional<int> current) {
  auto* combo = new QComboBox;
  for (const auto& c : all_classes()) combo->addItem(class_icon(c.id), QStringLiteral("%1  %2").arg(c.id).arg(c.name), c.id);
  if (current) {
    const int idx = combo->findData(*current);
    combo->setCurrentIndex(idx >= 0 ? idx : 0);
  }
  return combo;
}

DistressPanel::DistressPanel(QWidget* parent) : QWidget(parent) {
  title_ = new QLabel;
  title_->setWordWrap(true);

  table_ = new QTableWidget(0, 7);
  table_->setHorizontalHeaderLabels({"#", "Class", "User", "Status", "Size", "", ""});
  table_->verticalHeader()->setVisible(false);
  table_->setSelectionBehavior(QAbstractItemView::SelectRows);
  table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
  table_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
  table_->horizontalHeader()->setSectionResizeMode(1, QHeaderView::Stretch);
  connect(table_, &QTableWidget::cellClicked, this, [this](int row, int) {
    // a hidden polygon has nothing on the canvas to select
    if (row < static_cast<int>(uids_.size()) && uids_[row] && !hidden_.contains(*uids_[row])) {
      emit polygon_clicked(*uids_[row]);
    }
  });

  qty_ = new QTableWidget(0, 4);
  qty_->setHorizontalHeaderLabels({"Distress", "AI", "Reviewed", "Δ"});
  qty_->verticalHeader()->setVisible(false);
  qty_->setEditTriggers(QAbstractItemView::NoEditTriggers);
  qty_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
  qty_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
  auto* qty_note = new QLabel(QStringLiteral("Units: ft² (area) / ft (cracks: Alligator-L, L-T-*, Edge-*, Reflect-*) / count (Pothole-H/L/M: potholes by area, L < 1 ft² ≤ M < 5.5 ft² ≤ H). Only non-zero rows are shown. "
                                              "Weather-L (derived: the frame's road area, width × length, minus the other surface classes) is not "
                                              "listed but is included in exports."));
  qty_note->setWordWrap(true);
  qty_note->setStyleSheet(QStringLiteral("color: gray; font-size: 9pt;"));

  auto* top = new QWidget;
  auto* tl = new QVBoxLayout(top);
  tl->setContentsMargins(0, 0, 0, 0);
  tl->addWidget(title_);
  tl->addWidget(table_);
  auto* bottom = new QWidget;
  auto* bl = new QVBoxLayout(bottom);
  bl->setContentsMargins(0, 0, 0, 0);
  bl->addWidget(new QLabel(QStringLiteral("<b>Quantities for this frame</b>")));
  bl->addWidget(qty_);
  bl->addWidget(qty_note);
  auto* split = new QSplitter(Qt::Vertical);
  split->addWidget(top);
  split->addWidget(bottom);
  auto* lay = new QVBoxLayout(this);
  lay->setContentsMargins(4, 4, 4, 4);
  lay->addWidget(split);
}

void DistressPanel::set_polygons(DisplayMode mode, const Polygons& ai, const Polygons& human, const MaskGeom& geom,
                                 const QString& fallback_user, const QSet<qint64>& hidden) {
  table_->setRowCount(0);
  uids_.clear();
  hidden_ = hidden;
  struct Row {
    const Polygon* p;
    QString status;
    std::optional<QColor> color;
    bool editable;
  };
  std::vector<Row> rows;
  if (mode == DisplayMode::Ai) {
    for (const auto& p : ai) rows.push_back({&p, QStringLiteral("AI"), std::nullopt, false});
    title_->setText(QStringLiteral("<b>AI polygons</b> (%1) — read-only").arg(ai.size()));
  } else {
    const EditResult er = edit_status(ai, human);
    for (const auto& p : human) {
      const EditStatus s = er.status.value(p.uid, EditStatus::Unchanged);
      rows.push_back({&p, edit_status_name(s), status_color(s), true});
    }
    if (mode == DisplayMode::Both) {
      for (int i : er.deleted) rows.push_back({&ai[i], edit_status_name(EditStatus::Deleted), kColorDeleted, false});
    }
    const EditCounts c = edit_counts(ai, human);
    title_->setText(QStringLiteral("<b>Reviewed polygons</b> (%1) &nbsp; AI: %2 &nbsp; "
                                   "<span style=\"color:#00dc46\">+%3</span> "
                                   "<span style=\"color:#e61e1e\">−%4</span> "
                                   "<span style=\"color:#ff8c00\">✎%5</span>")
                        .arg(human.size())
                        .arg(ai.size())
                        .arg(c.added)
                        .arg(c.deleted)
                        .arg(c.modified + c.reclassified));
  }
  table_->setRowCount(static_cast<int>(rows.size()));
  for (int r = 0; r < static_cast<int>(rows.size()); ++r) {
    const Row& row = rows[r];
    const Polygon& p = *row.p;
    uids_.push_back(row.editable ? std::optional<qint64>(p.uid) : std::nullopt);
    const bool is_hidden = row.editable && hidden.contains(p.uid);
    table_->setItem(r, 0, new QTableWidgetItem(QString::number(r + 1)));
    if (row.editable) {
      QComboBox* combo = class_combo(p.cls);
      const qint64 uid = p.uid;
      connect(combo, &QComboBox::currentIndexChanged, this,
              [this, combo, uid](int) { emit class_change_requested(uid, combo->currentData().toInt()); });
      combo->setEnabled(!is_hidden);  // changing the class works on the canvas selection
      table_->setCellWidget(r, 1, combo);
    } else {
      table_->setItem(r, 1, new QTableWidgetItem(class_icon(p.cls), class_get(p.cls).name));
    }
    auto* st = new QTableWidgetItem(is_hidden ? row.status + QStringLiteral(" (hidden)") : row.status);
    if (row.color) st->setForeground(QBrush(*row.color));
    table_->setItem(r, 2, user_item(p, row.status, row.editable, fallback_user));
    table_->setItem(r, 3, st);
    auto [v, unit] = polygon_size(p, geom);
    table_->setItem(r, 4, new QTableWidgetItem(fixed(v, 1) + u' ' + unit));
    if (row.editable) {
      const qint64 uid = p.uid;
      auto* eye = new QToolButton;
      eye->setCheckable(true);
      eye->setChecked(!is_hidden);
      eye->setText(is_hidden ? QStringLiteral("◌") : QStringLiteral("👁"));
      eye->setToolTip(is_hidden ? QStringLiteral("Hidden – click to show this polygon again")
                                : QStringLiteral("Hide this polygon (Shift+H hides the selection)"));
      connect(eye, &QToolButton::toggled, this, [this, uid](bool shown) { emit hide_toggled(uid, !shown); });
      table_->setCellWidget(r, 5, eye);
      auto* btn = new QToolButton;
      btn->setText(QStringLiteral("✕"));
      btn->setToolTip(QStringLiteral("Delete this polygon"));
      connect(btn, &QToolButton::clicked, this, [this, uid] { emit delete_requested(uid); });
      table_->setCellWidget(r, 6, btn);
    }
    if (is_hidden) {
      for (int c = 0; c < table_->columnCount(); ++c) {
        if (QTableWidgetItem* it = table_->item(r, c)) {
          it->setForeground(QBrush(Qt::gray));
          it->setToolTip(QStringLiteral("Hidden on the canvas – click 👁 to show it"));
        }
      }
    }
  }
}

void DistressPanel::select_uids(const QSet<qint64>& uids) {
  table_->blockSignals(true);
  table_->clearSelection();
  for (int r = 0; r < static_cast<int>(uids_.size()); ++r) {
    if (uids_[r] && uids.contains(*uids_[r])) table_->selectRow(r);
  }
  table_->blockSignals(false);
}

void DistressPanel::set_quantities(DisplayMode mode, const Quantities& q_ai, const Quantities& q_rev) {
  const bool show_ai = mode == DisplayMode::Ai || mode == DisplayMode::Both;
  const bool show_rev = mode == DisplayMode::Human || mode == DisplayMode::Both;
  qty_->setColumnHidden(1, !show_ai);
  qty_->setColumnHidden(2, !show_rev);
  qty_->setColumnHidden(3, mode != DisplayMode::Both);
  QStringList keys;
  for (const QString& k : csv_distress_columns()) {
    // Weather-L is derived, never drawn, and non-zero on almost every frame, so it isn't listed here
    if (k == u"Weather-L") continue;
    if ((show_ai && q_ai.value(k)) || (show_rev && q_rev.value(k))) keys << k;
  }
  qty_->setRowCount(static_cast<int>(keys.size()));
  for (int r = 0; r < keys.size(); ++r) {
    const QString& k = keys[r];
    const double a = q_ai.value(k, 0.0), b = q_rev.value(k, 0.0);
    const int id = class_id_by_name(k);
    qty_->setItem(r, 0, new QTableWidgetItem(id >= 0 ? class_icon(id) : QIcon(), k));
    qty_->setItem(r, 1, num_item(a));
    qty_->setItem(r, 2, num_item(b));
    QTableWidgetItem* d = num_item(b - a, true);
    if (std::fabs(b - a) >= 0.05) d->setForeground(QBrush(b > a ? kColorAdded : kColorDeleted));
    qty_->setItem(r, 3, d);
  }
}

}  // namespace dr
