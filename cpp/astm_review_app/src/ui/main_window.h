// Main window: menus, toolbars, docks, navigation, review workflow, clipboard, exports.
// Port of review_app/ui/main_window.py.
#pragma once

#include "core/expiry.h"
#include "core/quantities.h"
#include "core/session.h"
#include "ui/canvas.h"
#include "ui/dialogs.h"

#include <QHash>
#include <QKeySequence>
#include <QMainWindow>
#include <QSet>
#include <QSettings>

#include <memory>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

class QAction;
class QActionGroup;
class QComboBox;
class QDoubleSpinBox;
class QDockWidget;
class QFormLayout;
class QLabel;
class QSlider;
class QSpinBox;
class QSplitter;

namespace dr {

class DistressPanel;
class FrameList;
class SamService;

class MainWindow : public QMainWindow {
  Q_OBJECT

 public:
  explicit MainWindow(const QString& open_path = QString());
  ~MainWindow() override;
  const Session* session() const { return session_.get(); }  // read-only, for tests

 protected:
  void closeEvent(QCloseEvent* event) override;

 private:
  using Clip = std::vector<std::pair<int, Points>>;  // (cls, normalized pts)

  // construction
  QWidget* build_split_view();
  void build_docks();
  QAction* act(const QString& text, std::function<void()> slot = nullptr, const QList<QKeySequence>& keys = {},
               const QString& tip = QString(), bool checkable = false);
  void build_actions();
  void build_menus();
  void build_toolbars();
  void build_statusbar();
  void connect_signals();
  bool bool_setting(const QString& key, bool dflt) const;

  // window size
  QRect available_rect() const;
  bool fits_screen() const;
  void fit_to_screen();
  void toggle_maximized();

  // session / frames
  void startup(const QString& open_path);
  bool sign_in(bool startup);  // false if cancelled (at startup that quits the app)
  void set_reviewer(const QString& name);
  void open_dialog();
  void open_path(const QString& path);
  Frame* frame() const;
  bool is_dirty() const;
  bool save_current();
  void go_to(int index);
  void load_frame(std::optional<bool> keep_view = std::nullopt);
  void update_frame_status();
  void update_dirty();
  void step(int direction);
  void focus_goto();
  void on_filter_changed(const QString& filter);
  void filter_by_distress();
  // Announce this reviewer in the current frame's Results folder and warn about others working there.
  // `heartbeat` rewrites the announcement even if the folder did not change.
  void update_presence(bool heartbeat);
  void leave_presence();

  // review workflow
  void mark_reviewed_next();
  void mark_unreviewed();
  void flag_frame();
  void reset_frame();
  void delete_frame(int index);

  // modes / tools
  void set_mode(DisplayMode mode);
  void load_ai_pane();
  void sync_view(Canvas* src, Canvas* dst);
  void mirror_cursor(Canvas* dst, double x, double y);
  SamService* ensure_sam();
  void on_sam_prompt();
  void toggle_sam_region();
  void to_sam();
  void on_sam_status(const QString& text);
  void on_detail(int level);
  void on_sam_error(const QString& text);
  void set_tool(Tool tool);
  void set_current_class(int cls_id);
  void on_class_box();
  void on_polygons_visibility(bool visible);
  void on_class_visibility();
  void update_enabled();
  void update_undo_actions();
  void update_merge_action();

  // editing
  bool require_editable();
  void delete_selected();
  void merge_selected();
  void select_all();
  void change_class();
  void reduce_vertices();
  void on_canvas_changed();
  void refresh_side_panel();

  // clipboard
  void copy_selected();
  void cut_selected();
  Clip clip_polys() const;
  Polygons make_pasted(const Clip& clip, cv::Point2d offset = {0, 0},
                       std::optional<std::pair<double, double>> limits = std::nullopt) const;
  void paste(bool at_cursor);
  void duplicate_selected();
  void paste_to_next_frames();
  void update_weather_range();
  void patch_clean_range();
  void alligator_clean_range();
  void pothole_clean_range();
  void restore_ai_range();
  // Image px per normalized unit of frame i (reads only the image header for frames other than the current one)
  std::pair<double, double> frame_scale(int i);
  // Frame range dialog (From/To, default: current frame) with the caller's extra rows; 0-based (lo, hi).
  // Widgets made in extra_rows belong to the dialog and are destroyed when this returns: read them in
  // on_accept, which runs after OK while the dialog still exists.
  std::optional<std::pair<int, int>> ask_frame_range(const QString& title, const QString& note,
                                                     const std::function<void(QFormLayout*)>& extra_rows = nullptr,
                                                     const std::function<void()>& on_accept = nullptr);
  // Run `fn(frame index, polygons)` on frames lo..hi; it returns true when it changed them. The current
  // frame goes through the canvas (one undoable step), the others straight to disk. False on error (shown).
  bool apply_to_frames(int lo, int hi, const QString& undo_text, const std::function<bool(int, Polygons&)>& fn,
                       bool stamp_user = true);
  // Batch guards for the Results folders of frames lo..hi: review_status.json is written once per range edit.
  std::vector<StatusBatch> status_batches(int lo, int hi);

  // exports / dialogs
  void export_results();
  void export_training();
  void update_prediction_images();
  void show_qa();
  void open_settings();
  void about();
  void check_expiry();  // hourly: close the app if it expired while running

  QSettings settings_;
  std::unique_ptr<Session> session_;
  int index_ = -1;
  Clip clip_;
  QString reviewer_;
  Flags flags_;
  QString label_space_;
  double iou_thr_ = 0.5;
  bool sam_ok_ = false;
  QString sam_reason_;
  SamSettings sam_cfg_;
  SamService* sam_ = nullptr;
  int sam_req_ = 0;
  std::optional<std::pair<QString, Crop>> sam_crop_;  // (image_path, crop) encoded for the current frame
  bool syncing_ = false;
  expiry::Config expiry_cfg_ = expiry::build_config();
  QString presence_path_, presence_reviewer_;  // folder / name currently announced
  QSet<QString> presence_warned_;              // others already warned about in presence_path_

  Canvas* canvas_;     // editable (human) canvas
  Canvas* ai_canvas_;  // left pane of the AI vs Human split view, read only
  QWidget* ai_pane_ = nullptr;
  QWidget* human_pane_ = nullptr;
  QLabel* human_header_ = nullptr;
  QSplitter* split_ = nullptr;
  FrameList* frame_list_;
  DistressPanel* panel_;
  QDockWidget* frames_dock_ = nullptr;
  QDockWidget* distress_dock_ = nullptr;

  QSpinBox* goto_ = nullptr;
  QLabel* goto_total_ = nullptr;
  QSlider* fill_slider_ = nullptr;
  QSlider* detail_slider_ = nullptr;  // SAM outline detail, 1 = rough ... 5 = fine
  QComboBox* class_box_ = nullptr;
  QDoubleSpinBox* simplify_box_ = nullptr;  // Reduce Vertices tolerance, image px
  QLabel* mode_banner_ = nullptr;
  QLabel *sb_frame_ = nullptr, *sb_zoom_ = nullptr, *sb_cursor_ = nullptr, *sb_dirty_ = nullptr, *sb_sam_ = nullptr,
         *sb_user_ = nullptr, *sb_presence_ = nullptr, *sb_flag_ = nullptr;

  QAction *a_open_, *a_save_, *a_export_, *a_export_train_, *a_update_pred_images_, *a_settings_, *a_quit_,
      *a_switch_user_;
  QAction *a_prev_, *a_next_, *a_review_, *a_unreview_, *a_flag_, *a_goto_, *a_reset_, *a_only_unrev_;
  QAction *a_distress_filter_, *a_clear_distress_filter_;
  QAction *a_undo_, *a_redo_, *a_copy_, *a_cut_, *a_paste_, *a_paste_cursor_, *a_paste_next_, *a_duplicate_,
      *a_update_weather_, *a_patch_clean_, *a_alligator_clean_, *a_pothole_clean_, *a_restore_ai_, *a_merge_, *a_reduce_vertices_, *a_delete_, *a_change_class_, *a_select_all_, *a_hide_selected_, *a_show_hidden_,
      *a_rougher_, *a_finer_;
  QActionGroup* tool_group_;
  QAction *a_tool_select_, *a_tool_add_, *a_tool_edit_, *a_tool_sam_, *a_tool_erase_, *a_tool_distance_, *a_sam_region_, *a_to_sam_;
  QActionGroup* mode_group_;
  QHash<int, QAction*> a_mode_;  // by DisplayMode
  QAction *a_zoom_in_, *a_zoom_out_, *a_fit_, *a_fit_width_, *a_actual_, *a_keep_view_, *a_labels_, *a_show_polys_,
      *a_clear_weather_, *a_shortcuts_, *a_qa_;
  QList<QAction*> edit_actions_, frame_actions_;
  QHash<int, QAction*> class_actions_;
};

}  // namespace dr
