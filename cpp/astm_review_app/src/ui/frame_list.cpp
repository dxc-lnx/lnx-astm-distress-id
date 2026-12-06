#include "ui/frame_list.h"

#include "core/classes.h"
#include "core/label_io.h"
#include "core/session.h"

#include <QAbstractItemView>
#include <QComboBox>
#include <QCompleter>
#include <QEvent>
#include <QFile>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QHash>
#include <QJsonArray>
#include <QIcon>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QPainter>
#include <QPixmap>
#include <QProgressBar>
#include <QSet>
#include <QSignalBlocker>
#include <QTextStream>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>

namespace dr {

namespace {

const QStringList kFilters = {kFilterAll, kFilterUnreviewed, kFilterReviewed, kFilterEdited, kFilterUnedited, kFilterFlagged};

QIcon dot_icon(const QColor& color) {
  QPixmap pix(14, 14);
  pix.fill(Qt::transparent);
  QPainter p(&pix);
  p.setRenderHint(QPainter::Antialiasing);
  p.setBrush(color);
  p.setPen(Qt::NoPen);
  p.drawEllipse(2, 2, 10, 10);
  p.end();
  return QIcon(pix);
}

QIcon status_icon(const Frame& f) {
  static QHash<QString, QIcon> icons;
  QString key;
  QColor color;
  if (f.is_flagged()) {
    key = "flagged", color = QColor(220, 40, 40);
  } else if (f.is_reviewed()) {
    const bool edited = f.has_edits();
    key = edited ? "edited" : "reviewed";
    color = edited ? QColor(255, 140, 0) : QColor(40, 180, 70);
  } else {
    key = "unreviewed", color = QColor(150, 150, 150);
  }
  if (!icons.contains(key)) icons[key] = dot_icon(color);
  return icons[key];
}

QString tooltip(const Frame& f, bool with_comment) {
  QString t = f.stem + u'\n' + status_text(f);
  const QString comment = f.status().value("comment").toString();
  if (with_comment && !comment.isEmpty()) t += QStringLiteral("\nComment: ") + comment;
  return t;
}

// Every user name recorded in a frame's status: last editor, reviewer, flagger, per-polygon users
QStringList frame_users(const Frame& f) {
  const QJsonObject st = f.status();
  QStringList names;
  for (const char* key : {"last_editor", "reviewer", "flagged_by"}) names << st.value(QLatin1String(key)).toString();
  for (const QJsonValue& u : st.value("users").toArray()) names << u.toString();
  QStringList out;
  for (const QString& n : names) {
    const QString t = n.trimmed();
    if (!t.isEmpty()) out << t;
  }
  return out;
}

}  // namespace

bool touched_by(const Frame& f, const QString& prefix) {
  if (prefix.isEmpty()) return true;
  for (const QString& n : frame_users(f)) {
    if (n.startsWith(prefix, Qt::CaseInsensitive)) return true;
  }
  return false;
}

QString status_text(const Frame& f) {
  QStringList parts;
  if (f.is_reviewed()) {
    parts << QStringLiteral("reviewed") + (f.has_edits() ? QStringLiteral(" (edited)") : QString());
  } else {
    parts << QStringLiteral("unreviewed");
  }
  if (f.is_flagged()) parts << QStringLiteral("flagged");
  return parts.join(QStringLiteral(", "));
}

bool matches(const Frame& f, const QString& filter, const QString& user) {
  if (!touched_by(f, user)) return false;
  if (filter == kFilterUnreviewed) return !f.is_reviewed();
  if (filter == kFilterReviewed) return f.is_reviewed();
  if (filter == kFilterEdited) return f.is_reviewed() && f.has_edits();
  if (filter == kFilterUnedited) return f.is_reviewed() && !f.has_edits();
  if (filter == kFilterFlagged) return f.is_flagged();
  return true;
}

FrameList::FrameList(QWidget* parent) : QWidget(parent) {
  filter_box_ = new QComboBox;
  for (const QString& f : kFilters) filter_box_->addItem(f, f);
  connect(filter_box_, &QComboBox::currentIndexChanged, this, [this](int) {
    refresh();
    emit filter_changed(current_filter());
  });
  // Editable combo: the dropdown lists every user saved in the project's frames; typing a prefix also works
  user_box_ = new QComboBox;
  user_box_->setEditable(true);
  user_box_->setInsertPolicy(QComboBox::NoInsert);
  user_box_->setToolTip(QStringLiteral("Show only frames edited, reviewed or flagged by a user whose name starts with this"));
  user_box_->lineEdit()->setPlaceholderText(QStringLiteral("user…"));
  user_box_->lineEdit()->setClearButtonEnabled(true);
  user_box_->lineEdit()->installEventFilter(this);
  // Popup (not inline) completion, so typing a prefix doesn't silently expand the filter to a full name
  user_box_->completer()->setCompletionMode(QCompleter::PopupCompletion);
  user_box_->completer()->setCaseSensitivity(Qt::CaseInsensitive);
  connect(user_box_, &QComboBox::editTextChanged, this, [this] {
    refresh();
    emit filter_changed(current_filter());
  });
  class_label_ = new QLabel;
  class_label_->setWordWrap(true);
  auto* clear_classes = new QToolButton;
  clear_classes->setText(QStringLiteral("✕"));
  clear_classes->setAutoRaise(true);
  clear_classes->setToolTip(QStringLiteral("Clear the distress filter"));
  connect(clear_classes, &QToolButton::clicked, this, [this] { set_class_filter({}); });
  class_row_ = new QWidget;
  auto* class_lay = new QHBoxLayout(class_row_);
  class_lay->setContentsMargins(0, 0, 0, 0);
  class_lay->addWidget(class_label_, 1);
  class_lay->addWidget(clear_classes);
  class_row_->hide();
  list_ = new QListWidget;
  list_->setUniformItemSizes(true);
  connect(list_, &QListWidget::itemActivated, this, &FrameList::on_activated);
  connect(list_, &QListWidget::itemClicked, this, &FrameList::on_activated);
  list_->setContextMenuPolicy(Qt::CustomContextMenu);
  connect(list_, &QListWidget::customContextMenuRequested, this, &FrameList::show_context_menu);
  progress_ = new QProgressBar;
  progress_->setFormat(QStringLiteral("%v / %m reviewed"));
  summary_ = new QLabel;
  summary_->setWordWrap(true);
  auto* legend = new QLabel(QStringLiteral(
      "<span style=\"color:#969696\">●</span>&nbsp;unreviewed &nbsp; "
      "<span style=\"color:#28b446\">●</span>&nbsp;reviewed &nbsp; "
      "<span style=\"color:#ff8c00\">●</span>&nbsp;reviewed&nbsp;+&nbsp;edited &nbsp; "
      "<span style=\"color:#dc2828\">●</span>&nbsp;flagged"));
  legend->setWordWrap(true);
  auto* lay = new QVBoxLayout(this);
  lay->setContentsMargins(4, 4, 4, 4);
  auto* row = new QHBoxLayout;
  row->addWidget(new QLabel(QStringLiteral("Show:")));
  row->addWidget(filter_box_, 1);
  row->addWidget(user_box_, 1);
  lay->addLayout(row);
  lay->addWidget(class_row_);
  lay->addWidget(list_, 1);
  lay->addWidget(progress_);
  lay->addWidget(summary_);
  lay->addWidget(legend);
}

QString FrameList::current_filter() const { return filter_box_->currentData().toString(); }

QString FrameList::current_user() const { return user_box_->currentText().trimmed(); }

// Clicking the user box's text area opens the full list of users, not only the arrow
bool FrameList::eventFilter(QObject* watched, QEvent* event) {
  if (watched == user_box_->lineEdit() && event->type() == QEvent::MouseButtonPress && user_box_->count() > 0 &&
      !user_box_->view()->isVisible()) {
    user_box_->showPopup();
  }
  return QWidget::eventFilter(watched, event);
}

void FrameList::set_filter(const QString& filter) { filter_box_->setCurrentIndex(kFilters.indexOf(filter)); }

void FrameList::set_class_filter(const QSet<int>& classes) {
  class_filter_ = classes;
  QList<int> ids(classes.begin(), classes.end());
  std::sort(ids.begin(), ids.end());
  QStringList names;
  for (int id : ids) names << class_get(id).name;
  class_label_->setText(QStringLiteral("Distress: ") + names.join(QStringLiteral(", ")));
  class_row_->setVisible(!classes.isEmpty());
  refresh();
  emit filter_changed(current_filter());
}

// Class ids in the frame's current labels (reviewed if saved, else AI, as Session::human_polygons).
// Re-read only when the file changed, so saves from any tool are picked up.
QSet<int> FrameList::frame_classes(const Frame& f) {
  const QString path = QFileInfo::exists(f.reviewed_label_path) ? f.reviewed_label_path : f.ai_label_path;
  const QFileInfo info(path);
  ClassCache& c = class_cache_[&f];
  if (c.path == path && c.mtime == info.lastModified() && c.size == info.size()) return c.classes;
  c = {path, info.lastModified(), info.size(), {}};
  QFile file(path);
  if (file.open(QIODevice::ReadOnly | QIODevice::Text)) {
    QTextStream in(&file);
    while (!in.atEnd()) {
      if (const auto parsed = parse_line(in.readLine())) c.classes.insert(parsed->first);
    }
  }
  return c.classes;
}

bool FrameList::accepts(int index) {
  const Frame& fr = *session_->frames[index];
  if (!matches(fr, current_filter(), current_user())) return false;
  return class_filter_.isEmpty() || frame_classes(fr).intersects(class_filter_);
}

void FrameList::set_session(Session* session) {
  session_ = session;
  class_cache_.clear();
  update_user_names();
  refresh();
}

void FrameList::refresh(int current_index) {
  list_->blockSignals(true);
  list_->clear();
  if (!session_) {
    list_->blockSignals(false);
    return;
  }
  const bool multi = session_->results.size() > 1;
  const ResultsDir* last_group = nullptr;
  for (int i = 0; i < static_cast<int>(session_->frames.size()); ++i) {
    const Frame& fr = *session_->frames[i];
    if (multi && fr.results != last_group) {
      last_group = fr.results;
      auto* header = new QListWidgetItem(fr.results->label());
      header->setFlags(Qt::NoItemFlags);
      QFont f = header->font();
      f.setBold(true);
      header->setFont(f);
      list_->addItem(header);
    }
    if (!accepts(i)) continue;
    auto* item = new QListWidgetItem(status_icon(fr), QStringLiteral("%1. %2").arg(i + 1).arg(fr.display_name()));
    item->setData(Qt::UserRole, i);
    item->setToolTip(tooltip(fr, true));
    list_->addItem(item);
    if (i == current_index) list_->setCurrentItem(item);
  }
  list_->blockSignals(false);
  update_progress();
}

void FrameList::update_frame(int index) {
  const Frame& fr = *session_->frames[index];
  for (int row = 0; row < list_->count(); ++row) {
    QListWidgetItem* item = list_->item(row);
    const QVariant d = item->data(Qt::UserRole);
    if (d.isValid() && d.toInt() == index) {
      item->setIcon(status_icon(fr));
      item->setToolTip(tooltip(fr, false));
      break;
    }
  }
  update_user_names();
  update_progress();
}

void FrameList::select_index(int index) {
  for (int row = 0; row < list_->count(); ++row) {
    QListWidgetItem* item = list_->item(row);
    const QVariant d = item->data(Qt::UserRole);
    if (d.isValid() && d.toInt() == index) {
      list_->setCurrentItem(item);
      list_->scrollToItem(item);
      return;
    }
  }
  list_->clearSelection();
}

void FrameList::update_progress() {
  const Counts c = session_->counts();
  progress_->setMaximum(std::max(c.total, 1));
  progress_->setValue(c.reviewed);
  int edited = 0;
  for (const Frame* f : session_->frames) {
    if (f->is_reviewed() && f->has_edits()) ++edited;
  }
  // Combo counts honour the user box and the distress filter, so "All (N)" tells how many frames match them
  const QString user = current_user();
  int counts[] = {0, 0, 0, 0, 0, 0};
  for (const Frame* f : session_->frames) {
    if (!touched_by(*f, user)) continue;
    if (!class_filter_.isEmpty() && !frame_classes(*f).intersects(class_filter_)) continue;
    for (int i = 0; i < kFilters.size(); ++i) counts[i] += matches(*f, kFilters[i]);
  }
  for (int i = 0; i < kFilters.size(); ++i) {
    filter_box_->setItemText(i, QStringLiteral("%1 (%2)").arg(kFilters[i]).arg(counts[i]));
  }
  summary_->setText(QStringLiteral("%1 frames • %2 reviewed (%3 edited) • %4 unreviewed • %5 flagged")
                        .arg(c.total)
                        .arg(c.reviewed)
                        .arg(edited)
                        .arg(c.total - c.reviewed)
                        .arg(c.flagged));
}

void FrameList::update_user_names() {
  QSet<QString> seen;
  QStringList names;
  if (session_) {
    for (const Frame* f : session_->frames) {
      for (const QString& n : frame_users(*f)) {
        if (!seen.contains(n.toLower())) seen.insert(n.toLower()), names << n;
      }
    }
  }
  names.sort(Qt::CaseInsensitive);
  QStringList current;
  for (int i = 0; i < user_box_->count(); ++i) current << user_box_->itemText(i);
  if (current == names) return;
  // Rebuild without touching the typed filter text or emitting change signals
  const QString text = user_box_->currentText();
  const QSignalBlocker block(user_box_);
  user_box_->clear();
  user_box_->addItems(names);
  user_box_->setCurrentIndex(-1);
  user_box_->setEditText(text);
}

void FrameList::on_activated(QListWidgetItem* item) {
  const QVariant d = item->data(Qt::UserRole);
  if (d.isValid()) emit frame_activated(d.toInt());
}

void FrameList::show_context_menu(const QPoint& pos) {
  QListWidgetItem* item = list_->itemAt(pos);
  const QVariant d = item ? item->data(Qt::UserRole) : QVariant();
  if (!d.isValid()) return;  // empty space or a Results folder header
  QMenu menu(this);
  const QAction* del = menu.addAction(QStringLiteral("Delete frame…"));
  if (menu.exec(list_->viewport()->mapToGlobal(pos)) == del) emit delete_requested(d.toInt());
}

}  // namespace dr
