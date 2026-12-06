// Left dock: frames filtered by review state, user and distress class, with status icons and a progress bar.
// Port of review_app/ui/frame_list.py.
#pragma once

#include <QDateTime>
#include <QHash>
#include <QSet>
#include <QString>
#include <QWidget>

class QComboBox;
class QLabel;
class QListWidget;
class QListWidgetItem;
class QProgressBar;
class QToolButton;

namespace dr {

class Session;
struct Frame;

inline const QString kFilterAll = QStringLiteral("All");
inline const QString kFilterUnreviewed = QStringLiteral("Unreviewed");
inline const QString kFilterReviewed = QStringLiteral("Reviewed");
inline const QString kFilterEdited = QStringLiteral("Edited");
inline const QString kFilterUnedited = QStringLiteral("Unedited");
inline const QString kFilterFlagged = QStringLiteral("Flagged");

QString status_text(const Frame& f);
// True when `prefix` is empty or starts (case-insensitively) a user saved in the frame's status
bool touched_by(const Frame& f, const QString& prefix);
bool matches(const Frame& f, const QString& filter, const QString& user = {});

class FrameList : public QWidget {
  Q_OBJECT

 public:
  explicit FrameList(QWidget* parent = nullptr);

  QString current_filter() const;
  QString current_user() const;  // "user…" box text, trimmed
  void set_filter(const QString& filter);
  // Distress classes a frame must contain (any of them) in its current labels; empty = no filter
  QSet<int> class_filter() const { return class_filter_; }
  void set_class_filter(const QSet<int>& classes);
  // Frame passes the Show: filter, the user box and the distress filter
  bool accepts(int index);
  void set_session(Session* session);
  void refresh(int current_index = -1);
  void update_frame(int index);  // refresh one row's icon/tooltip after its status changed
  void select_index(int index);

 signals:
  void frame_activated(int index);  // index into session->frames
  void filter_changed(const QString& filter);
  void delete_requested(int index);  // right-click > Delete frame...

 private:
  bool eventFilter(QObject* watched, QEvent* event) override;
  void update_progress();
  void update_user_names();
  void on_activated(QListWidgetItem* item);
  void show_context_menu(const QPoint& pos);
  QSet<int> frame_classes(const Frame& f);

  struct ClassCache {
    QString path;
    QDateTime mtime;
    qint64 size = -1;
    QSet<int> classes;
  };

  Session* session_ = nullptr;
  QComboBox* filter_box_;
  QComboBox* user_box_;  // editable: lists every user in the project, or type a prefix
  QSet<int> class_filter_;
  QHash<const Frame*, ClassCache> class_cache_;
  QWidget* class_row_;
  QLabel* class_label_;
  QListWidget* list_;
  QProgressBar* progress_;
  QLabel* summary_;
};

}  // namespace dr
