#include "ui/main_window.h"

#include "core/app_settings.h"
#include "core/classes.h"
#include "core/exports.h"
#include "core/patch_clean.h"
#include "core/pred_images.h"
#include "core/presence.h"
#include "core/qa.h"
#include "core/weather.h"
#include "sam/sam_engine.h"
#include "ui/distress_panel.h"
#include "ui/frame_list.h"
#include "ui/sam_worker.h"

#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QClipboard>
#include <QCloseEvent>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDockWidget>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QImageReader>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QMenuBar>
#include <QMessageBox>
#include <QProgressDialog>
#include <QPushButton>
#include <QScreen>
#include <QScrollBar>
#include <QShortcut>
#include <QSizePolicy>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QStandardPaths>
#include <QStatusBar>
#include <QTimer>
#include <QToolBar>
#include <QUndoStack>
#include <QVBoxLayout>

#include <algorithm>
#include <stdexcept>

namespace dr {

namespace {

const QString kClipboardTag = QStringLiteral("distress-review-polygons");

QString mode_label(DisplayMode m) {
  switch (m) {
    case DisplayMode::Ai: return QStringLiteral("AI only");
    case DisplayMode::Both: return QStringLiteral("AI vs Human");
    case DisplayMode::Human: return QStringLiteral("Human only");
  }
  return {};
}

// Python app stores 'cuda' for the GPU; this app says 'gpu'.
QString normalize_device(const QString& d) {
  if (d == u"cuda") return kSamDeviceGpu;
  if (d == kSamDeviceGpu || d == kSamDeviceCpu) return d;
  return kSamDeviceAuto;
}

std::pair<cv::Point2d, cv::Point2d> bounds(const Points& pts) {
  cv::Point2d lo = pts[0], hi = pts[0];
  for (const auto& p : pts) {
    lo.x = std::min(lo.x, p.x), lo.y = std::min(lo.y, p.y);
    hi.x = std::max(hi.x, p.x), hi.y = std::max(hi.y, p.y);
  }
  return {lo, hi};
}

// Road area of a frame in label space: full width, rows between the black padding.
FrameExtent weather_extent(const Session& s, const Frame& fr) {
  const cv::Mat gray = imread_gray(fr.image_path);
  if (gray.empty()) throw std::runtime_error(("Could not read image " + fr.image_path).toStdString());
  const auto [sx, sy] = s.norm_scale(gray.cols, gray.rows);
  const auto [first, last] = nonblank_rows(gray);
  return {gray.cols / sx, first / sy, (last + 1) / sy};
}

}  // namespace

// Under QStandardPaths test mode (the UI tests) settings go to an INI file, which QSettings::setPath can
// redirect; the native format on Windows is the registry, which would leak into the user's real settings.
MainWindow::MainWindow(const QString& open_path)
    : settings_(QStandardPaths::isTestModeEnabled() ? QSettings::IniFormat : QSettings::NativeFormat, QSettings::UserScope,
                kSettingsOrg, kSettingsApp) {
  reviewer_ = settings_.value("reviewer", "").toString();
  flags_.run_ravel_weather = bool_setting("run_ravel_weather", true);
  flags_.run_pothole = bool_setting("run_pothole", true);
  flags_.convert_LT_to_Block = bool_setting("convert_LT_to_Block", true);
  label_space_ = settings_.value("label_space", kLabelSpaceWidth).toString();
  iou_thr_ = settings_.value("iou_thr", 0.5).toDouble();
  // Segment Anything: runs in a worker thread created on first use
  sam_cfg_.model = settings_.value("cpp_sam_model", kSamModelAuto).toString();
  sam_cfg_.models_dir = settings_.value("cpp_sam_models_dir", "").toString();
  sam_cfg_.device = normalize_device(settings_.value("sam_device", kSamDeviceAuto).toString());
  std::tie(sam_ok_, sam_reason_) = sam_available(sam_cfg_.models_dir);

  canvas_ = new Canvas;
  ai_canvas_ = new Canvas;
  ai_canvas_->set_mode(DisplayMode::Ai);
  setCentralWidget(build_split_view());
  frame_list_ = new FrameList;
  panel_ = new DistressPanel;
  build_docks();
  build_actions();
  build_menus();
  build_toolbars();
  build_statusbar();
  connect_signals();

  const int alpha = settings_.value("fill_alpha", 60).toInt();
  canvas_->set_fill_alpha(alpha);
  ai_canvas_->set_fill_alpha(alpha);
  fill_slider_->setValue(alpha);
  canvas_->set_clear_weather(a_clear_weather_->isChecked());
  ai_canvas_->set_clear_weather(a_clear_weather_->isChecked());
  set_mode(mode_from_key(settings_.value("display_mode", "human").toString()));
  set_tool(Tool::Select);
  setWindowTitle(QStringLiteral("ASTM Distress Review"));
  // Normal title bar with minimize / maximize / close; the window is freely resizable
  setWindowFlags(Qt::Window | Qt::WindowTitleHint | Qt::WindowSystemMenuHint | Qt::WindowMinMaxButtonsHint |
                 Qt::WindowCloseButtonHint);
  setMinimumSize(640, 400);
  const QByteArray geo = settings_.value("geometry").toByteArray();
  if (geo.isEmpty() || !restoreGeometry(geo) || !fits_screen()) fit_to_screen();
  const QByteArray st = settings_.value("window_state").toByteArray();
  if (!st.isEmpty()) restoreState(st);
  update_enabled();

  QTimer::singleShot(0, this, [this, open_path] { startup(open_path); });
  if (expiry_cfg_.expires_on) {
    auto* expiry_timer = new QTimer(this);
    connect(expiry_timer, &QTimer::timeout, this, &MainWindow::check_expiry);
    expiry_timer->start(60 * 60 * 1000);
  }
  auto* presence_timer = new QTimer(this);
  connect(presence_timer, &QTimer::timeout, this, [this] { update_presence(true); });
  presence_timer->start(presence::kHeartbeatSec * 1000);
}

MainWindow::~MainWindow() = default;

bool MainWindow::bool_setting(const QString& key, bool dflt) const {
  const QVariant v = settings_.value(key, dflt);
  if (v.typeId() == QMetaType::Bool) return v.toBool();
  return v.toString().toLower() == u"true";
}

// ---- window size ------------------------------------------------------------------------------------

QRect MainWindow::available_rect() const {
  QScreen* s = screen() ? screen() : QApplication::primaryScreen();
  return s->availableGeometry();
}

// True if the (restored) window lies on a screen and comfortably fits it. Qt clamps a window saved on
// a bigger monitor to the full screen, so >95% counts as not fitting.
bool MainWindow::fits_screen() const {
  if (isMaximized()) return true;
  const QRect g = frameGeometry();
  for (QScreen* s : QApplication::screens()) {
    const QRect avail = s->availableGeometry();
    if (avail.contains(g.center()) && g.width() <= avail.width() * 0.95 && g.height() <= avail.height() * 0.95) {
      return true;
    }
  }
  return false;
}

// Normal-size window: 85% of the screen's free area (above the taskbar), centered.
void MainWindow::fit_to_screen() {
  if (isMaximized() || isFullScreen()) showNormal();
  const QRect avail = available_rect();
  const int w = std::max(minimumWidth(), static_cast<int>(avail.width() * 0.85));
  const int h = std::max(minimumHeight(), static_cast<int>(avail.height() * 0.85));
  resize(std::min(w, avail.width()), std::min(h, avail.height()));
  QRect frame = frameGeometry();
  frame.moveCenter(avail.center());
  move(frame.topLeft());
}

void MainWindow::toggle_maximized() { isMaximized() ? showNormal() : showMaximized(); }

// ---- construction -------------------------------------------------------------------------------------

// AI (left, read only) | reviewed (right, editable). The left pane only shows in AI vs Human mode;
// otherwise the editable canvas fills the window.
QWidget* MainWindow::build_split_view() {
  auto pane = [](Canvas* canvas, const QString& title, const QString& color, QLabel** header_out) {
    auto* w = new QWidget;
    auto* lay = new QVBoxLayout(w);
    lay->setContentsMargins(0, 0, 0, 0);
    lay->setSpacing(0);
    auto* header = new QLabel(title);
    header->setAlignment(Qt::AlignCenter);
    header->setStyleSheet(QStringLiteral("background:%1; color:white; font-weight:bold; padding:3px;").arg(color));
    lay->addWidget(header);
    lay->addWidget(canvas, 1);
    if (header_out) *header_out = header;
    return w;
  };
  ai_pane_ = pane(ai_canvas_, QStringLiteral("AI result (read-only)"), QStringLiteral("#8a5a00"), nullptr);
  human_pane_ = pane(canvas_, QStringLiteral("Reviewed (editable)"), QStringLiteral("#1f6f3a"), &human_header_);
  split_ = new QSplitter(Qt::Horizontal);
  split_->addWidget(ai_pane_);
  split_->addWidget(human_pane_);
  split_->setChildrenCollapsible(false);
  split_->setSizes({1, 1});
  return split_;
}

void MainWindow::build_docks() {
  frames_dock_ = new QDockWidget(QStringLiteral("Frames"), this);
  frames_dock_->setObjectName("frames_dock");
  frames_dock_->setWidget(frame_list_);
  addDockWidget(Qt::LeftDockWidgetArea, frames_dock_);
  distress_dock_ = new QDockWidget(QStringLiteral("Distresses"), this);
  distress_dock_->setObjectName("distress_dock");
  distress_dock_->setWidget(panel_);
  addDockWidget(Qt::RightDockWidgetArea, distress_dock_);
  resizeDocks({frames_dock_, distress_dock_}, {260, 360}, Qt::Horizontal);
}

QAction* MainWindow::act(const QString& text, std::function<void()> slot, const QList<QKeySequence>& keys,
                         const QString& tip, bool checkable) {
  auto* a = new QAction(text, this);
  if (!keys.isEmpty()) a->setShortcuts(keys);
  if (!tip.isEmpty()) {
    a->setStatusTip(tip);
    a->setToolTip(keys.isEmpty() ? tip
                                 : QStringLiteral("%1 (%2)").arg(tip, a->shortcut().toString(QKeySequence::NativeText)));
  }
  a->setCheckable(checkable);
  if (slot) connect(a, &QAction::triggered, this, [slot] { slot(); });
  return a;
}

void MainWindow::build_actions() {
  using KS = QKeySequence;
  // File
  a_open_ = act(QStringLiteral("&Open Results / Project Folder…"), [this] { open_dialog(); }, {KS::Open},
                QStringLiteral("Open a Results_* folder, or any folder containing several"));
  a_save_ = act(QStringLiteral("&Save"), [this] { save_current(); }, {KS::Save},
                QStringLiteral("Save the reviewed labels of this frame"));
  a_export_ = act(QStringLiteral("Export &Reviewed Results…"), [this] { export_results(); }, {},
                  QStringLiteral("Pick a folder and write predict_reviewed.csv with recomputed quantities into every "
                                 "Results folder under it"));
  a_export_train_ = act(QStringLiteral("Export &Training Set…"), [this] { export_training(); }, {},
                        QStringLiteral("Pick a folder and copy the reviewed images + labels of every Results folder under "
                                       "it into a YOLO dataset folder you choose"));
  a_update_pred_images_ =
      act(QStringLiteral("&Update Prediction Images…"), [this] { update_prediction_images(); }, {},
          QStringLiteral("Pick a folder and redraw the res_*.jpg overlays of all frames with reviewed labels under "
                         "it, keeping their GPS/EXIF and file times"));
  a_settings_ = act(QStringLiteral("Se&ttings…"), [this] { open_settings(); }, {KS("Ctrl+,")});
  a_switch_user_ = act(QStringLiteral("S&witch User…"), [this] { sign_in(false); }, {KS("Ctrl+Shift+U")},
                       QStringLiteral("Change the name saved with new edits and reviews"));
  a_quit_ = act(QStringLiteral("&Quit"), [this] { close(); }, {KS::Quit});
  // Review / navigation
  a_prev_ = act(QStringLiteral("◀ Prev"), [this] { step(-1); }, {KS("Left"), KS("PgUp")}, QStringLiteral("Previous frame"));
  a_next_ = act(QStringLiteral("Next ▶"), [this] { step(+1); }, {KS("Right"), KS("PgDown")}, QStringLiteral("Next frame"));
  a_review_ = act(QStringLiteral("✔ Mark Reviewed && Next"), [this] { mark_reviewed_next(); },
                  {KS("R"), KS("Ctrl+Return"), KS("Ctrl+Enter")},
                  QStringLiteral("Save, mark this frame reviewed and go to the next one"));
  a_unreview_ = act(QStringLiteral("Mark &Unreviewed"), [this] { mark_unreviewed(); }, {KS("U")});
  a_flag_ = act(QStringLiteral("⚑ Flag…"), [this] { flag_frame(); }, {KS("F")},
                QStringLiteral("Flag this frame for a second opinion"));
  a_goto_ = act(QStringLiteral("&Go to Frame…"), [this] { focus_goto(); }, {KS("Ctrl+G")});
  a_reset_ = act(QStringLiteral("Reset Frame to AI Labels…"), [this] { reset_frame(); }, {},
                 QStringLiteral("Discard the reviewed labels of this frame and start from the AI result again"));
  a_only_unrev_ = act(QStringLiteral("Show Only &Unreviewed"), nullptr, {},
                      QStringLiteral("Filter the frame list and Prev/Next to unreviewed frames"), true);
  connect(a_only_unrev_, &QAction::toggled, this,
          [this](bool checked) { frame_list_->set_filter(checked ? kFilterUnreviewed : kFilterAll); });
  a_distress_filter_ = act(QStringLiteral("Filter by &Distress…"), [this] { filter_by_distress(); },
                          {KS("Ctrl+Shift+D")},
                          QStringLiteral("Filter the frame list and Prev/Next to frames containing chosen distresses"));
  a_clear_distress_filter_ = act(QStringLiteral("Clear Distress Filter"), [this] { frame_list_->set_class_filter({}); });
  a_clear_distress_filter_->setEnabled(false);
  // Edit. Own undo/redo actions (not QUndoStack::createUndoAction) so they can be disabled in the
  // read-only AI view, where undoing would silently change the hidden human layer.
  a_undo_ = act(QStringLiteral("&Undo"), [this] { canvas_->undo_stack()->undo(); }, {KS::Undo});
  a_redo_ = act(QStringLiteral("&Redo"), [this] { canvas_->undo_stack()->redo(); }, {KS("Ctrl+Y"), KS("Ctrl+Shift+Z")});
  a_copy_ = act(QStringLiteral("&Copy"), [this] { copy_selected(); }, {KS::Copy}, QStringLiteral("Copy selected polygons"));
  a_cut_ = act(QStringLiteral("Cu&t"), [this] { cut_selected(); }, {KS::Cut});
  a_paste_ = act(QStringLiteral("&Paste (same position)"), [this] { paste(false); }, {KS::Paste},
                 QStringLiteral("Paste copied polygons at the same position"));
  a_paste_cursor_ = act(QStringLiteral("Paste at &Cursor"), [this] { paste(true); }, {KS("Ctrl+Shift+V")},
                        QStringLiteral("Paste copied polygons centered on the mouse"));
  a_paste_next_ = act(QStringLiteral("Paste to &Next N Frames…"), [this] { paste_to_next_frames(); });
  a_patch_clean_ = act(QStringLiteral("Patc&h Clean…"), [this] { patch_clean_range(); }, {},
                       QStringLiteral("Trim distresses that overlap patches on a range of frames"));
  a_alligator_clean_ = act(QStringLiteral("Alli&gator Clean…"), [this] { alligator_clean_range(); }, {},
                           QStringLiteral("Trim Alligator-M under Alligator-H, and Block cracking under any Alligator, "
                                          "on a range of frames"));
  a_pothole_clean_ = act(QStringLiteral("P&othole Clean…"), [this] { pothole_clean_range(); }, {},
                         QStringLiteral("Cut potholes out of Alligator and Block cracking on a range of frames"));
  a_restore_ai_ = act(QStringLiteral("Restore A&I…"), [this] { restore_ai_range(); }, {},
                      QStringLiteral("Discard the edits on a range of frames and go back to the AI predictions"));
  a_merge_ = act(QStringLiteral("&Merge"), [this] { merge_selected(); }, {},
                 QStringLiteral("Merge the selected polygons that have the same class and overlap "
                                "(Ctrl+click to select several)"));
  a_update_weather_ = act(QStringLiteral("Update &Weathering in Frames…"), [this] { update_weather_range(); }, {},
                          QStringLiteral("Set one weathering severity on a range of frames; frames without weathering "
                                         "are filled except patching and raveling"));
  a_duplicate_ = act(QStringLiteral("&Duplicate"), [this] { duplicate_selected(); }, {KS("Ctrl+D")});
  a_delete_ = act(QStringLiteral("&Delete"), [this] { delete_selected(); },
#ifdef Q_OS_MACOS
                  {KS("Delete"), KS("Backspace")},  // a Mac's delete key sends Backspace
#else
                  {KS("Delete")},
#endif
                  QStringLiteral("Delete selected polygons"));
  a_change_class_ = act(QStringLiteral("Change C&lass…"), [this] { change_class(); }, {KS("C")},
                        QStringLiteral("Change the class of selected polygons"));
  a_reduce_vertices_ = act(QStringLiteral("Reduce &Vertices"), [this] { reduce_vertices(); }, {KS("V")},
                           QStringLiteral("Simplify the selected polygons (V again to simplify more)"));
  a_select_all_ = act(QStringLiteral("Select &All"), [this] { select_all(); }, {KS::SelectAll});
  a_hide_selected_ = act(
      QStringLiteral("&Hide Selected"),
      [this] {
        const int n = canvas_->hide_selected();
        if (n > 0) {
          statusBar()->showMessage(
              QStringLiteral("%1 distress(es) hidden – Ctrl+Shift+H shows them again (view only, nothing is deleted).").arg(n),
              6000);
        }
      },
      {KS("Shift+H")},
      QStringLiteral("Hide the selected polygons on this frame so you can reach the ones under them (view only)"));
  a_show_hidden_ = act(
      QStringLiteral("Show Hi&dden"),
      [this] {
        const int n = canvas_->show_hidden();
        if (n > 0) statusBar()->showMessage(QStringLiteral("%1 hidden distress(es) shown again.").arg(n), 4000);
      },
      {KS("Ctrl+Shift+H")}, QStringLiteral("Show the polygons hidden with Hide Selected on this frame"));
  a_rougher_ = act(QStringLiteral("SAM Outline &Rougher"), [this] { detail_slider_->setValue(detail_slider_->value() - 1); },
                   {KS("[")}, QStringLiteral("Fewer vertices, notches and small gaps filled"));
  a_finer_ = act(QStringLiteral("SAM Outline &Finer"), [this] { detail_slider_->setValue(detail_slider_->value() + 1); },
                 {KS("]")}, QStringLiteral("More vertices, closer to the SAM mask"));
  // Tools
  tool_group_ = new QActionGroup(this);
  a_tool_select_ = act(QStringLiteral("Select"), [this] { set_tool(Tool::Select); }, {KS("S")},
                       QStringLiteral("Select polygons"), true);
  a_tool_add_ = act(QStringLiteral("Add"), [this] { set_tool(Tool::Add); }, {KS("A")}, QStringLiteral("Draw a new polygon"),
                    true);
  a_tool_edit_ = act(QStringLiteral("Edit"), [this] { set_tool(Tool::Edit); }, {KS("E")},
                     QStringLiteral("Drag vertices / polygons; Shift+click edge adds vertex; right-click vertex removes it"),
                     true);
  a_tool_sam_ = act(QStringLiteral("SAM"), [this] { set_tool(Tool::Sam); }, {KS("M")},
                    QStringLiteral("Segment Anything: left-click the distress (+), right-click background (−), "
                                   "C / Enter to accept"),
                    true);
  if (!sam_ok_) {
    a_tool_sam_->setToolTip(sam_reason_);
    a_tool_sam_->setStatusTip(sam_reason_);
  }
  a_tool_erase_ = act(QStringLiteral("Polygon Delete"), [this] { set_tool(Tool::Erase); }, {KS("X")},
                      QStringLiteral("Draw a polygon: the parts of all visible distresses except weathering inside it are deleted, the "
                                     "rest are re-traced (C / Enter / right-click closes it)"),
                      true);
  a_tool_distance_ = act(QStringLiteral("Distance"), [this] { set_tool(Tool::Distance); }, {KS("D")},
                        QStringLiteral("Click two points to measure the distance in feet and inches "
                                       "(right-click / Esc clears)"),
                        true);
  for (QAction* a : {a_tool_select_, a_tool_add_, a_tool_edit_, a_tool_sam_, a_tool_erase_, a_tool_distance_})
    tool_group_->addAction(a);
  a_sam_region_ = act(QStringLiteral("SAM &Region"), [this] { toggle_sam_region(); }, {KS("G")},
                      QStringLiteral("Draw a region, then SAM finds distresses only inside it"), true);
  a_to_sam_ = act(QStringLiteral("To SAM"), [this] { to_sam(); }, {KS("T")},
                  QStringLiteral("Turn the selected polygon into a SAM preview: left-click adds SAM's segment, "
                                 "right-click cuts it out, C / Enter replaces the polygon"));
  // Display modes
  mode_group_ = new QActionGroup(this);
  const std::pair<DisplayMode, const char*> modes[] = {
      {DisplayMode::Ai, "F1"}, {DisplayMode::Both, "F2"}, {DisplayMode::Human, "F3"}};
  for (const auto& [mode, key] : modes) {
    const QString tip = mode == DisplayMode::Ai     ? QStringLiteral("Show original AI polygons (read-only)")
                        : mode == DisplayMode::Both ? QStringLiteral("Side by side: AI on the left, reviewed (editable) on the right")
                                                    : QStringLiteral("Show reviewed polygons (editing view)");
    const DisplayMode m = mode;
    QAction* a = act(mode_label(mode), [this, m] { set_mode(m); }, {KS(key)}, tip, true);
    mode_group_->addAction(a);
    a_mode_[static_cast<int>(mode)] = a;
  }
  // View
  a_zoom_in_ = act(QStringLiteral("Zoom &In"), [this] { canvas_->zoom_in(); }, {KS("+"), KS("="), KS("Ctrl++")},
                   QStringLiteral("Zoom in"));
  a_zoom_out_ = act(QStringLiteral("Zoom &Out"), [this] { canvas_->zoom_out(); }, {KS("-"), KS("Ctrl+-")},
                    QStringLiteral("Zoom out"));
  a_fit_ = act(QStringLiteral("&Fit to Window"), [this] { canvas_->fit(); }, {KS("Ctrl+0")},
               QStringLiteral("Fit image to window"));
  a_fit_width_ = act(QStringLiteral("Fit &Width"), [this] { canvas_->fit_width(); }, {KS("W")},
                     QStringLiteral("Fit image width (tall images)"));
  a_actual_ = act(QStringLiteral("&Actual Size (100%)"), [this] { canvas_->actual_size(); }, {KS("Ctrl+1")},
                  QStringLiteral("Zoom 100%"));
  a_keep_view_ = act(QStringLiteral("&Keep Zoom When Changing Frame"), nullptr, {},
                     QStringLiteral("Keep zoom and position when moving to another frame"), true);
  a_keep_view_->setChecked(bool_setting("keep_view", false));
  a_labels_ = act(QStringLiteral("Show Class &Labels"), nullptr, {KS("L")}, QString(), true);
  a_labels_->setChecked(true);
  connect(a_labels_, &QAction::toggled, this, [this](bool c) {
    canvas_->set_show_labels(c);
    ai_canvas_->set_show_labels(c);
  });
  a_clear_weather_ = act(QStringLiteral("Clear &Weathering"), nullptr, {},
                         QStringLiteral("Draw weathering as a 3 px outline with no fill so the pavement stays visible"),
                         true);
  a_clear_weather_->setChecked(bool_setting("clear_weather", true));
  connect(a_clear_weather_, &QAction::toggled, this, [this](bool c) {
    canvas_->set_clear_weather(c);
    ai_canvas_->set_clear_weather(c);
  });
  // Checked = hidden, so the toolbar button looks pressed while distresses are hidden
  a_show_polys_ = act(QStringLiteral("&Hide Distresses"), nullptr, {KS("H")},
                      QStringLiteral("Hide / show all distress polygons to see the bare pavement"), true);
  connect(a_show_polys_, &QAction::toggled, this, [this](bool hide) { canvas_->set_polygons_visible(!hide); });
  a_shortcuts_ = act(QStringLiteral("&Keyboard Shortcuts"), [this] { ShortcutsDialog(this).exec(); }, {KS("F11")});
  a_qa_ = act(QStringLiteral("&QA Summary…"), [this] { show_qa(); }, {KS("F9")},
              QStringLiteral("Precision/recall and edit statistics"));

  edit_actions_ = {a_cut_, a_paste_, a_paste_cursor_, a_paste_next_, a_duplicate_, a_delete_, a_change_class_,
                   a_reduce_vertices_, a_update_weather_, a_patch_clean_, a_alligator_clean_, a_pothole_clean_,
                   a_restore_ai_, a_tool_add_,
                   a_tool_edit_, a_tool_erase_};
  frame_actions_ = {a_save_, a_prev_, a_next_, a_review_, a_unreview_, a_flag_, a_goto_, a_reset_, a_copy_,
                    a_select_all_, a_qa_, a_tool_distance_};
  frame_actions_ += edit_actions_;

  // Digit keys pick the drawing class
  for (int d = 0; d < 10; ++d) {
    auto* sc = new QShortcut(QKeySequence(QString::number(d)), this);
    connect(sc, &QShortcut::activated, this, [this, d] { set_current_class(d); });
  }
}

void MainWindow::build_menus() {
  QMenuBar* mb = menuBar();
  auto add_all = [](QMenu* m, std::initializer_list<QAction*> actions) {
    for (QAction* a : actions) {
      if (a) {
        m->addAction(a);
      } else {
        m->addSeparator();
      }
    }
  };
  QMenu* m = mb->addMenu(QStringLiteral("&File"));
  add_all(m, {a_open_, a_save_, nullptr, a_switch_user_, nullptr, a_export_, a_export_train_, a_update_pred_images_,
              nullptr, a_settings_, nullptr, a_quit_});
  m = mb->addMenu(QStringLiteral("&Edit"));
  add_all(m, {a_undo_, a_redo_, nullptr, a_cut_, a_copy_, a_paste_, a_paste_cursor_, a_paste_next_, a_duplicate_,
              nullptr, a_delete_, a_change_class_, a_reduce_vertices_, a_update_weather_, a_patch_clean_,
              a_alligator_clean_, a_pothole_clean_, a_restore_ai_, a_merge_, a_select_all_, a_hide_selected_, a_show_hidden_, nullptr, a_tool_select_, a_tool_add_, a_tool_edit_, a_tool_erase_,
              a_tool_distance_, a_tool_sam_, a_sam_region_, a_to_sam_, a_rougher_,
              a_finer_});
  m = mb->addMenu(QStringLiteral("&View"));
  add_all(m, {a_mode_[int(DisplayMode::Ai)], a_mode_[int(DisplayMode::Both)], a_mode_[int(DisplayMode::Human)], nullptr,
              a_zoom_in_, a_zoom_out_, a_fit_, a_fit_width_, a_actual_, a_keep_view_, nullptr, a_show_polys_,
              a_labels_, a_clear_weather_});
  QMenu* cm = m->addMenu(QStringLiteral("Visible &Classes"));
  QSet<int> hidden;
  for (const QString& x : settings_.value("hidden_classes", "").toString().split(u',', Qt::SkipEmptyParts)) {
    hidden.insert(x.toInt());
  }
  for (const auto& c : all_classes()) {
    auto* a = new QAction(QStringLiteral("%1  %2").arg(c.id).arg(c.name), this);
    a->setCheckable(true);
    a->setChecked(!hidden.contains(c.id));
    connect(a, &QAction::toggled, this, [this](bool) { on_class_visibility(); });
    cm->addAction(a);
    class_actions_[c.id] = a;
  }
  cm->addSeparator();
  cm->addAction(QStringLiteral("Show All"), this, [this] {
    for (QAction* a : std::as_const(class_actions_)) a->setChecked(true);
  });
  canvas_->set_hidden_classes(hidden);
  ai_canvas_->set_hidden_classes(hidden);
  m->addSeparator();
  m->addAction(frames_dock_->toggleViewAction());
  m->addAction(distress_dock_->toggleViewAction());
  m = mb->addMenu(QStringLiteral("&Review"));
  add_all(m, {a_prev_, a_next_, a_goto_, nullptr, a_review_, a_unreview_, a_flag_, nullptr, a_only_unrev_, a_distress_filter_,
              a_clear_distress_filter_, nullptr, a_reset_});
  m = mb->addMenu(QStringLiteral("&Tools"));
  m->addAction(a_qa_);
  m = mb->addMenu(QStringLiteral("&Window"));
  m->addAction(act(QStringLiteral("Mi&nimize"), [this] { showMinimized(); }, {QKeySequence("Ctrl+M")}));
  m->addAction(act(QStringLiteral("Ma&ximize / Restore"), [this] { toggle_maximized(); }, {QKeySequence("F10")}));
  m->addAction(act(QStringLiteral("&Normal Size (fit screen)"), [this] { fit_to_screen(); }, {QKeySequence("Ctrl+Shift+0")},
                   QStringLiteral("Restore a resizable window sized to 85% of the screen")));
  m->addAction(act(QStringLiteral("&Full Screen"), [this] { isFullScreen() ? showNormal() : showFullScreen(); },
#ifdef Q_OS_MACOS
                   {QKeySequence("F12"), QKeySequence(QKeySequence::FullScreen)}));  // also ⌃⌘F
#else
                   {QKeySequence("F12")}));
#endif
  m = mb->addMenu(QStringLiteral("&Help"));
  m->addAction(a_shortcuts_);
  m->addAction(QStringLiteral("&About"), this, [this] { about(); });
}

void MainWindow::build_toolbars() {
  auto* tb = new QToolBar(QStringLiteral("Navigation"));
  tb->setObjectName("nav_toolbar");
  tb->setToolButtonStyle(Qt::ToolButtonTextOnly);
  addToolBar(tb);
  tb->addAction(a_prev_);
  goto_ = new QSpinBox;
  goto_->setMinimum(1);
  goto_->setKeyboardTracking(false);
  goto_->setToolTip(QStringLiteral("Frame number (Ctrl+G)"));
  connect(goto_, &QSpinBox::editingFinished, this, [this] { go_to(goto_->value() - 1); });
  tb->addWidget(goto_);
  goto_total_ = new QLabel(QStringLiteral(" / 0 "));
  tb->addWidget(goto_total_);
  tb->addAction(a_next_);
  tb->addSeparator();
  tb->addAction(a_review_);
  tb->addAction(a_flag_);

  tb = new QToolBar(QStringLiteral("Display"));
  tb->setObjectName("display_toolbar");
  tb->setToolButtonStyle(Qt::ToolButtonTextOnly);
  addToolBar(tb);
  tb->addWidget(new QLabel(QStringLiteral(" View: ")));
  for (DisplayMode m : {DisplayMode::Ai, DisplayMode::Both, DisplayMode::Human}) tb->addAction(a_mode_[int(m)]);
  tb->addSeparator();
  tb->addWidget(new QLabel(QStringLiteral(" Fill ")));
  fill_slider_ = new QSlider(Qt::Horizontal);
  fill_slider_->setRange(0, 200);
  fill_slider_->setFixedWidth(80);
  fill_slider_->setToolTip(QStringLiteral("Polygon fill opacity"));
  tb->addWidget(fill_slider_);
  tb->addSeparator();
  for (QAction* a : {a_zoom_out_, a_zoom_in_, a_fit_, a_actual_}) tb->addAction(a);
  tb->addSeparator();
  tb->addAction(a_show_polys_);
  tb->addSeparator();
  tb->addAction(a_delete_);
  tb->addAction(a_tool_erase_);
  tb->addAction(a_alligator_clean_);
  tb->addAction(a_pothole_clean_);
  tb->addAction(a_restore_ai_);
  tb->addAction(a_merge_);
  a_zoom_in_->setIconText(QStringLiteral("Zoom +"));
  a_zoom_out_->setIconText(QStringLiteral("Zoom −"));
  a_fit_->setIconText(QStringLiteral("Fit"));
  a_actual_->setIconText(QStringLiteral("100%"));

  addToolBarBreak();
  tb = new QToolBar(QStringLiteral("Edit"));
  tb->setObjectName("edit_toolbar");
  tb->setToolButtonStyle(Qt::ToolButtonTextOnly);
  addToolBar(tb);
  tb->addWidget(new QLabel(QStringLiteral(" Tool: ")));
  for (QAction* a : {a_tool_select_, a_tool_add_, a_tool_edit_, a_tool_sam_, a_sam_region_, a_to_sam_, a_tool_distance_})
    tb->addAction(a);
  // SAM outline detail: live, re-shapes the current SAM preview (keys [ and ])
  tb->addWidget(new QLabel(QStringLiteral(" SAM detail: Rough ")));
  detail_slider_ = new QSlider(Qt::Horizontal);
  detail_slider_->setObjectName("sam_detail_slider");
  detail_slider_->setRange(1, 5);
  detail_slider_->setPageStep(1);
  detail_slider_->setTickPosition(QSlider::TicksBelow);
  detail_slider_->setFixedWidth(90);
  detail_slider_->setToolTip(QStringLiteral("SAM outline detail ([ rougher, ] finer). Rough: fewer vertices, notches and "
                                            "small gaps filled. Fine: follows the SAM mask closely. Holes are always filled."));
  detail_slider_->setValue(settings_.value("sam_detail", kDefaultSamDetail).toInt());
  tb->addWidget(detail_slider_);
  tb->addWidget(new QLabel(QStringLiteral("Fine ")));
  tb->addSeparator();
  tb->addWidget(new QLabel(QStringLiteral(" New polygon class: ")));
  class_box_ = class_combo(settings_.value("current_class", 7).toInt());
  class_box_->setToolTip(QStringLiteral("Class for new polygons (keys 0–9)"));
  tb->addWidget(class_box_);
  tb->addSeparator();
  a_undo_->setIconText(QStringLiteral("Undo"));
  a_redo_->setIconText(QStringLiteral("Redo"));
  a_update_weather_->setIconText(QStringLiteral("Update Weathering"));
  a_patch_clean_->setIconText(QStringLiteral("Patch Clean"));
  a_alligator_clean_->setIconText(QStringLiteral("Alligator Clean"));
  a_pothole_clean_->setIconText(QStringLiteral("Pothole Clean"));
  a_restore_ai_->setIconText(QStringLiteral("Restore AI"));
  for (QAction* a : {a_change_class_, a_reduce_vertices_}) tb->addAction(a);
  simplify_box_ = new QDoubleSpinBox;
  simplify_box_->setObjectName("simplify_tolerance");
  simplify_box_->setRange(0.5, 50);
  simplify_box_->setSingleStep(0.5);
  simplify_box_->setDecimals(1);
  simplify_box_->setSuffix(QStringLiteral(" px"));
  simplify_box_->setToolTip(QStringLiteral("Reduce Vertices tolerance: how far (image px) the simplified outline may "
                                           "move from the original"));
  simplify_box_->setValue(settings_.value("simplify_px", 3.0).toDouble());
  connect(simplify_box_, &QDoubleSpinBox::valueChanged, this, [this](double v) { settings_.setValue("simplify_px", v); });
  tb->addWidget(simplify_box_);
  for (QAction* a : {a_update_weather_, a_patch_clean_, static_cast<QAction*>(nullptr), a_copy_, a_paste_,
                     a_paste_cursor_, static_cast<QAction*>(nullptr), a_undo_, a_redo_}) {
    if (a) {
      tb->addAction(a);
    } else {
      tb->addSeparator();
    }
  }
  auto* spacer = new QWidget;
  spacer->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
  tb->addWidget(spacer);
  mode_banner_ = new QLabel;
  tb->addWidget(mode_banner_);
}

void MainWindow::build_statusbar() {
  QStatusBar* sb = statusBar();
  sb_frame_ = new QLabel;
  sb_zoom_ = new QLabel;
  sb_cursor_ = new QLabel;
  sb_dirty_ = new QLabel;
  sb_sam_ = new QLabel;
  sb_user_ = new QLabel;
  sb_user_->setToolTip(QStringLiteral("Reviewer (File › Switch User, Ctrl+Shift+U)"));
  sb_presence_ = new QLabel;
  sb_presence_->setStyleSheet(QStringLiteral("color: #e65c00; font-weight: bold;"));
  sb_presence_->hide();
  // Comment of the flagged frame on screen; same red as the Frames panel's flagged dot
  sb_flag_ = new QLabel;
  sb_flag_->setObjectName(QStringLiteral("sb_flag"));
  sb_flag_->setTextFormat(Qt::PlainText);
  sb_flag_->setStyleSheet(QStringLiteral("color: #dc2828; font-weight: bold;"));
  sb_flag_->hide();
  for (QLabel* w : {sb_flag_, sb_presence_,sb_user_, sb_sam_, sb_dirty_, sb_cursor_, sb_zoom_, sb_frame_}) sb->addPermanentWidget(w);
}

void MainWindow::connect_signals() {
  Canvas* c = canvas_;
  connect(c, &Canvas::changed, this, &MainWindow::on_canvas_changed);
  connect(c, &Canvas::polygons_visibility_changed, this, &MainWindow::on_polygons_visibility);
  connect(c, &Canvas::selection_changed, this, [this] {
    panel_->select_uids(canvas_->selected_uids());
    update_merge_action();
  });
  connect(c, &Canvas::hidden_changed, this, [this] {
    refresh_side_panel();
    update_merge_action();
  });
  connect(c, &Canvas::zoom_changed, this, [this](double z) { sb_zoom_->setText(QStringLiteral("Zoom %1%").arg(z * 100, 0, 'f', 0)); });
  for (Canvas* cv : {canvas_, ai_canvas_}) {
    connect(cv, &Canvas::cursor_moved, this, [this](double x, double y) {
      sb_cursor_->setText(QStringLiteral("x %1, y %2 px").arg(x, 0, 'f', 0).arg(y, 0, 'f', 0));
    });
    connect(cv, &Canvas::message, this, [this](const QString& m) { statusBar()->showMessage(m, 6000); });
  }
  connect(c, &Canvas::sam_prompt_changed, this, &MainWindow::on_sam_prompt);
  connect(c, &Canvas::sam_region_mode_changed, a_sam_region_, &QAction::setChecked);
  connect(c, &Canvas::sam_accepted, this, [this] { set_tool(Tool::Select); });
  connect(c->undo_stack(), &QUndoStack::cleanChanged, this, [this](bool) { update_dirty(); });
  connect(c->undo_stack(), &QUndoStack::indexChanged, this, [this](int) { update_undo_actions(); });
  connect(frame_list_, &FrameList::frame_activated, this, &MainWindow::go_to);
  connect(frame_list_, &FrameList::filter_changed, this, &MainWindow::on_filter_changed);
  connect(frame_list_, &FrameList::delete_requested, this, &MainWindow::delete_frame);
  connect(panel_, &DistressPanel::polygon_clicked, this, [this](qint64 uid) {
    canvas_->select_uids({uid});
    canvas_->center_on_uid(uid);
  });
  connect(panel_, &DistressPanel::delete_requested, canvas_, &Canvas::delete_uid);
  // queued: the panel rebuilds its table (and the clicked button) when the canvas reports the change
  connect(panel_, &DistressPanel::hide_toggled, canvas_, &Canvas::set_uid_hidden, Qt::QueuedConnection);
  connect(panel_, &DistressPanel::class_change_requested, this, [this](qint64 uid, int cls) {
    canvas_->select_uids({uid});
    canvas_->set_class_selected(cls);
  });
  connect(class_box_, &QComboBox::currentIndexChanged, this, [this](int) { on_class_box(); });
  connect(detail_slider_, &QSlider::valueChanged, this, &MainWindow::on_detail);
  canvas_->set_sam_detail(detail_slider_->value());
  connect(fill_slider_, &QSlider::valueChanged, this, [this](int v) {
    canvas_->set_fill_alpha(v);
    ai_canvas_->set_fill_alpha(v);
  });
  // Split view: zoom/pan in either pane moves the other; the mouse is mirrored as a crosshair
  for (auto [src, dst] : {std::pair{canvas_, ai_canvas_}, std::pair{ai_canvas_, canvas_}}) {
    Canvas* a = src;
    Canvas* b = dst;
    connect(a, &Canvas::zoom_changed, this, [this, a, b](double) { sync_view(a, b); });
    connect(a->horizontalScrollBar(), &QScrollBar::valueChanged, this, [this, a, b](int) { sync_view(a, b); });
    connect(a->verticalScrollBar(), &QScrollBar::valueChanged, this, [this, a, b](int) { sync_view(a, b); });
    connect(a, &Canvas::cursor_moved, this, [this, b](double x, double y) { mirror_cursor(b, x, y); });
    connect(a, &Canvas::cursor_left, b, &Canvas::hide_ghost_cursor);
  }
  on_class_box();
}

// ---- startup / session ---------------------------------------------------------------------------------

void MainWindow::startup(const QString& open_path) {
  if (!sign_in(true)) {
    close();
    return;
  }
  const QString path = !open_path.isEmpty() ? open_path : settings_.value("last_root").toString();
  if (!path.isEmpty() && QFileInfo(path).isDir()) {
    this->open_path(path);
  } else {
    statusBar()->showMessage(QStringLiteral("File › Open to choose a Results_* folder (or a folder that contains them)."));
  }
}

bool MainWindow::sign_in(bool startup) {
  if (!startup) save_current();  // edits so far belong to the previous user
  QString current = reviewer_;
  if (current.isEmpty()) current = qEnvironmentVariable("USERNAME", qEnvironmentVariable("USER"));
  SignInDialog dlg(recent_reviewers(settings_), current, startup, this);
  if (!dlg.exec()) return false;
  set_reviewer(dlg.value());
  return true;
}

void MainWindow::set_reviewer(const QString& name) {
  reviewer_ = name;
  remember_reviewer(settings_, name);
  canvas_->set_user(name);
  sb_user_->setText(QStringLiteral("User: %1").arg(name));
  update_presence(true);
}

void MainWindow::open_dialog() {
  QString start = settings_.value("last_root").toString();
  if (start.isEmpty()) start = QDir::homePath();
  const QString path = QFileDialog::getExistingDirectory(this, QStringLiteral("Open Results folder or project folder"), start);
  if (!path.isEmpty()) open_path(path);
}

void MainWindow::open_path(const QString& path) {
  save_current();
  QApplication::setOverrideCursor(Qt::WaitCursor);
  std::unique_ptr<Session> session;
  try {
    session = std::make_unique<Session>(path, label_space_);
  } catch (const std::exception& e) {  // corrupt status file, permissions, ...
    QApplication::restoreOverrideCursor();
    QMessageBox::critical(this, QStringLiteral("Open failed"),
                          QStringLiteral("Could not open %1:\n%2").arg(path, QString::fromUtf8(e.what())));
    return;
  }
  QApplication::restoreOverrideCursor();
  // Review dates in the folder are evidence of the real date: they expose a PC clock set back
  if (expiry_cfg_.expires_on) {
    const expiry::Result r = expiry::check(expiry::default_store(), expiry_cfg_, expiry::newest_review_date(*session));
    if (r.blocks()) {
      QMessageBox::critical(this, QStringLiteral("ASTM Distress Review"), expiry::message(r, expiry_cfg_));
      if (r.status != expiry::Status::ClockBack) close();  // expired or tampered: stop the app
      return;
    }
  }
  if (session->frames.empty()) {
    QMessageBox::warning(this, QStringLiteral("No frames found"),
                         QStringLiteral("No Results folders (with images/ and labels/) were found under:\n%1").arg(path));
    return;
  }
  leave_presence();
  session_ = std::move(session);
  settings_.setValue("last_root", path);
  index_ = -1;
  frame_list_->set_session(session_.get());
  const int n = static_cast<int>(session_->frames.size());
  goto_->setMaximum(n);
  goto_total_->setText(QStringLiteral(" / %1 ").arg(n));
  // Resume at the first unreviewed frame
  int start = 0;
  for (int i = 0; i < n; ++i) {
    if (!session_->frames[i]->is_reviewed()) {
      start = i;
      break;
    }
  }
  go_to(start);
  statusBar()->showMessage(
      QStringLiteral("Opened %1 frames from %2 Results folder(s).").arg(n).arg(session_->results.size()), 8000);
  update_enabled();
}

// ---- frame loading / saving ---------------------------------------------------------------------------------

Frame* MainWindow::frame() const {
  if (session_ && index_ >= 0 && index_ < static_cast<int>(session_->frames.size())) return session_->frames[index_];
  return nullptr;
}

bool MainWindow::is_dirty() const { return frame() && !canvas_->undo_stack()->isClean(); }

bool MainWindow::save_current() {
  Frame* fr = frame();
  if (!fr || !is_dirty()) return true;
  try {
    session_->save_human(*fr, canvas_->human(), reviewer_);
  } catch (const std::exception& e) {
    QMessageBox::critical(this, QStringLiteral("Save failed"),
                          QStringLiteral("Could not save %1:\n%2").arg(fr->reviewed_label_path, QString::fromUtf8(e.what())));
    return false;
  }
  canvas_->undo_stack()->setClean();
  frame_list_->update_frame(index_);
  statusBar()->showMessage(QStringLiteral("Saved."), 2000);
  return true;
}

void MainWindow::go_to(int index) {
  if (!session_ || index < 0 || index >= static_cast<int>(session_->frames.size())) return;
  if (index == index_) return;
  if (!save_current()) return;
  index_ = index;
  load_frame();
}

void MainWindow::load_frame(std::optional<bool> keep_view) {
  Frame* fr = frame();
  if (!fr) return;
  const bool keep = keep_view.value_or(a_keep_view_->isChecked());
  Session* s = session_.get();
  canvas_->load(fr->image_path, [s](double w, double h) { return s->norm_scale(w, h); }, s->ai_polygons(*fr),
                s->human_polygons(*fr), keep);
  sam_crop_.reset();
  load_ai_pane();
  frame_list_->select_index(index_);
  goto_->blockSignals(true);
  goto_->setValue(index_ + 1);
  goto_->blockSignals(false);
  refresh_side_panel();
  update_frame_status();
  update_dirty();
  update_presence(false);
  canvas_->setFocus();
}

void MainWindow::update_presence(bool heartbeat) {
  Frame* fr = frame();
  const QString path = fr ? fr->results->path : QString();
  if (path != presence_path_ || reviewer_ != presence_reviewer_) {
    leave_presence();
    presence_path_ = path;
    presence_reviewer_ = reviewer_;
    heartbeat = true;
  }
  if (path.isEmpty()) return;
  const QString host = presence::this_host();
  if (heartbeat) presence::touch(path, reviewer_, host);
  const QList<presence::Entry> others = presence::others(path, reviewer_, host);

  QStringList names, details, fresh;
  QSet<QString> present;
  const QDateTime now = QDateTime::currentDateTimeUtc();
  for (const auto& e : others) {
    names << e.reviewer;
    const qint64 mins = e.seen.secsTo(now) / 60;
    details << QStringLiteral("%1 on %2 (active %3)")
                   .arg(e.reviewer, e.host, mins < 1 ? QStringLiteral("just now") : QStringLiteral("%1 min ago").arg(mins));
    present.insert(e.key());
    if (!presence_warned_.contains(e.key())) fresh << details.last();
  }
  presence_warned_ = present;  // someone who leaves and comes back is warned again
  sb_presence_->setVisible(!others.isEmpty());
  sb_presence_->setText(QStringLiteral("⚠ Also in this folder: %1").arg(names.join(QStringLiteral(", "))));
  sb_presence_->setToolTip(QStringLiteral("Also working in %1:\n%2").arg(fr->results->label(), details.join(u'\n')));
  if (fresh.isEmpty()) return;
  auto* box = new QMessageBox(QMessageBox::Warning, QStringLiteral("Someone else is in this folder"),
                              QStringLiteral("Also working in this Results folder:\n\n%1\n\n%2\n\nTo avoid overwriting "
                                             "each other's edits, agree who reviews which folder.")
                                  .arg(fr->results->label(), fresh.join(u'\n')),
                              QMessageBox::Ok, this);
  box->setAttribute(Qt::WA_DeleteOnClose);
  box->open();  // non-blocking: the heartbeat and review keep running
}

void MainWindow::leave_presence() {
  if (!presence_path_.isEmpty()) presence::leave(presence_path_, presence_reviewer_, presence::this_host());
  presence_path_.clear();
  presence_warned_.clear();
  if (sb_presence_) sb_presence_->hide();
}

void MainWindow::update_frame_status() {
  Frame* fr = frame();
  if (!fr) return;
  const QJsonObject st = fr->status();
  const QString who = fr->is_reviewed() ? QStringLiteral(" by %1 %2").arg(st.value("reviewer").toString(),
                                                                          st.value("reviewed_at").toString())
                                        : QString();
  sb_frame_->setText(QStringLiteral("Frame %1/%2 • %3 • %4%5")
                         .arg(index_ + 1)
                         .arg(session_->frames.size())
                         .arg(fr->display_name(), status_text(*fr), who));
  const bool flagged = fr->is_flagged();
  sb_flag_->setVisible(flagged);
  if (flagged) {
    const QString comment = st.value("comment").toString().simplified();
    // Keep a long comment from pushing the other status widgets off; the tooltip has it in full
    const QString shown = comment.size() > 80 ? comment.left(79) + QChar(0x2026) : comment;
    sb_flag_->setText(comment.isEmpty() ? QStringLiteral("⚑ Flagged (no comment)") : QStringLiteral("⚑ %1").arg(shown));
    const QString by = st.value("flagged_by").toString().trimmed();
    QString tip = comment.isEmpty() ? QStringLiteral("Flagged, no comment") : comment;
    tip += QStringLiteral("\nFlagged");
    if (!by.isEmpty()) tip += QStringLiteral(" by %1").arg(by);
    tip += QStringLiteral(" %1").arg(st.value("flagged_at").toString());
    sb_flag_->setToolTip(tip.trimmed());
  }
  setWindowTitle(QStringLiteral("%1 — %2 — ASTM Distress Review").arg(fr->stem, fr->results->label()));
}

void MainWindow::update_dirty() { sb_dirty_->setText(is_dirty() ? QStringLiteral("● unsaved edits") : QString()); }

// ---- navigation --------------------------------------------------------------------------------------------

void MainWindow::step(int direction) {
  if (!session_) return;
  const QString flt = frame_list_->current_filter();
  const QString user = frame_list_->current_user();
  for (int i = index_ + direction; i >= 0 && i < static_cast<int>(session_->frames.size()); i += direction) {
    if (frame_list_->accepts(i)) {
      go_to(i);
      return;
    }
  }
  statusBar()->showMessage(QStringLiteral("No more frames in this direction") +
                               (flt == kFilterAll ? QString() : QStringLiteral(" (%1 filter)").arg(flt)) +
                               (user.isEmpty() ? QString() : QStringLiteral(" (user \"%1\")").arg(user)) +
                               (frame_list_->class_filter().isEmpty() ? QString() : QStringLiteral(" (distress filter)")) +
                               u'.',
                           4000);
}

void MainWindow::focus_goto() {
  goto_->setFocus();
  goto_->selectAll();
}

void MainWindow::on_filter_changed(const QString& filter) {
  a_only_unrev_->blockSignals(true);
  a_only_unrev_->setChecked(filter == kFilterUnreviewed);
  a_only_unrev_->blockSignals(false);
  a_clear_distress_filter_->setEnabled(!frame_list_->class_filter().isEmpty());
  frame_list_->select_index(index_);
}

void MainWindow::filter_by_distress() {
  DistressFilterDialog dlg(frame_list_->class_filter(), this);
  if (dlg.exec() == QDialog::Accepted) frame_list_->set_class_filter(dlg.selected());
}

// ---- review workflow -----------------------------------------------------------------------------------------

void MainWindow::mark_reviewed_next() {
  Frame* fr = frame();
  if (!fr) return;
  if (canvas_->is_drafting()) {
    canvas_->finish_draft();
    QApplication::processEvents();
  }
  if (canvas_->is_sam_pending()) {
    canvas_->accept_sam();
    QApplication::processEvents();
  }
  if (reviewer_.isEmpty() && !sign_in(false)) return;
  try {
    session_->mark_reviewed(*fr, canvas_->human(), reviewer_);
  } catch (const std::exception& e) {
    QMessageBox::critical(this, QStringLiteral("Save failed"), QString::fromUtf8(e.what()));
    return;
  }
  canvas_->undo_stack()->setClean();
  frame_list_->refresh(index_);
  update_frame_status();
  statusBar()->showMessage(QStringLiteral("%1 marked reviewed.").arg(fr->display_name()), 3000);
  const int old = index_;
  step(+1);
  if (index_ == old) {
    const Counts c = session_->counts();
    if (c.reviewed == c.total) {
      QMessageBox::information(this, QStringLiteral("Done"), QStringLiteral("All %1 frames are reviewed.").arg(c.total));
    }
  }
}

void MainWindow::mark_unreviewed() {
  Frame* fr = frame();
  if (!fr) return;
  save_current();
  session_->mark_reviewed(*fr, canvas_->human(), reviewer_, false);
  frame_list_->refresh(index_);
  update_frame_status();
}

void MainWindow::flag_frame() {
  Frame* fr = frame();
  if (!fr) return;
  FlagDialog dlg(fr->status().value("comment").toString(), this);
  if (dlg.exec()) {
    session_->set_flag(*fr, dlg.flagged(), dlg.comment(), reviewer_);
    frame_list_->refresh(index_);
    update_frame_status();
  }
}

void MainWindow::reset_frame() {
  Frame* fr = frame();
  if (!fr) return;
  if (QMessageBox::question(this, QStringLiteral("Reset frame"),
                            QStringLiteral("Discard all reviewed edits and review status for this frame and start again "
                                           "from the AI labels?")) != QMessageBox::Yes) {
    return;
  }
  session_->reset_to_ai(*fr);
  canvas_->undo_stack()->clear();
  load_frame(true);
  frame_list_->refresh(index_);
}

void MainWindow::delete_frame(int index) {
  if (!session_ || index < 0 || index >= static_cast<int>(session_->frames.size())) return;
  if (session_->frames.size() == 1) {
    QMessageBox::information(this, QStringLiteral("Delete frame"),
                             QStringLiteral("This is the only frame in the session; it cannot be deleted here."));
    return;
  }
  const Frame* fr = session_->frames[index];
  const QString name = fr->display_name();
  QMessageBox box(QMessageBox::Warning, QStringLiteral("Delete frame"),
                  QStringLiteral("Delete frame %1 from %2?\n\nIts image, labels and prediction image move to %3/, and it "
                                 "is removed from review_status.json, predict.csv and predict.json.%4")
                      .arg(name, fr->results->label(), kDeletedDir,
                           index == index_ && is_dirty() ? QStringLiteral("\n\nUnsaved edits to this frame are discarded.")
                                                         : QString()),
                  QMessageBox::Yes | QMessageBox::No, this);
  box.setDefaultButton(QMessageBox::No);
  if (box.exec() != QMessageBox::Yes) return;
  if (index == index_) {
    canvas_->undo_stack()->clear();  // the frame is going away; don't write labels_reviewed for it
  } else if (!save_current()) {
    return;
  }

  QStringList problems;
  try {
    problems = session_->delete_frame(index);
  } catch (const std::exception& e) {
    QMessageBox::critical(this, QStringLiteral("Delete failed"),
                          QStringLiteral("Could not delete %1:\n%2").arg(name, QString::fromUtf8(e.what())));
    return;
  }
  const int n = static_cast<int>(session_->frames.size());
  const bool was_current = index == index_;
  if (index < index_) --index_;
  index_ = std::min(index_, n - 1);
  goto_->setMaximum(n);
  goto_total_->setText(QStringLiteral(" / %1 ").arg(n));
  frame_list_->refresh(index_);
  if (was_current) {
    load_frame();
  } else {
    frame_list_->select_index(index_);
    goto_->blockSignals(true);
    goto_->setValue(index_ + 1);
    goto_->blockSignals(false);
    update_frame_status();
  }
  if (!problems.isEmpty()) {
    QMessageBox::warning(this, QStringLiteral("Delete frame"),
                         QStringLiteral("%1 was removed from the session, but:\n\n%2").arg(name, problems.join(u'\n')));
  }
  // The app never writes KML; the scripts rebuild it from the res_*.jpg overlays left in the Results folder.
  statusBar()->showMessage(QStringLiteral("Deleted %1 (moved to %2/). Re-run build_results_kml.py / "
                                          "gen_project_delivery.py to update an existing KML.")
                               .arg(name, kDeletedDir),
                           10000);
}

// ---- modes / tools --------------------------------------------------------------------------------------------

void MainWindow::set_mode(DisplayMode mode) {
  if (canvas_->is_drafting()) canvas_->finish_draft();
  a_mode_[int(mode)]->setChecked(true);
  canvas_->set_mode(mode);
  settings_.setValue("display_mode", mode_key(mode));
  const bool split = mode == DisplayMode::Both;
  ai_pane_->setVisible(split);
  human_header_->setVisible(split);
  if (split) {
    split_->setSizes({1, 1});
    load_ai_pane();
  }
  if (mode == DisplayMode::Ai) {
    a_tool_select_->setChecked(true);
    mode_banner_->setText(QStringLiteral("<b style=\"color:#e08000\">AI view – read-only</b> "));
  } else if (mode == DisplayMode::Both) {
    mode_banner_->setText(QStringLiteral("<span style=\"color:gray\">Left: AI • Right: reviewed • </span>"
                                         "<span style=\"color:#00b43c\">+ added</span> "
                                         "<span style=\"color:#ff8c00\">✎ edited</span> "
                                         "<span style=\"color:#e61e1e\">× deleted (left)</span> "));
  } else {
    mode_banner_->setText(QStringLiteral("<b>Human (reviewed) view</b> "));
  }
  update_enabled();
  refresh_side_panel();
}

// Fill the left pane with the current frame's AI polygons (split view only).
void MainWindow::load_ai_pane() {
  Frame* fr = frame();
  if (!fr || canvas_->mode() != DisplayMode::Both || !canvas_->has_image()) return;
  ai_canvas_->set_compare_human(&canvas_->human());
  const QPixmap pix = canvas_->pixmap();
  Session* s = session_.get();
  ai_canvas_->load(fr->image_path, [s](double w, double h) { return s->norm_scale(w, h); }, canvas_->ai(), {}, false, &pix);
  QTimer::singleShot(0, this, [this] { sync_view(canvas_, ai_canvas_); });
}

// Give dst the same zoom and the same image point at its center as src.
void MainWindow::sync_view(Canvas* src, Canvas* dst) {
  if (syncing_ || canvas_->mode() != DisplayMode::Both || !dst->has_image()) return;
  syncing_ = true;
  dst->setTransform(src->transform());
  dst->centerOn(src->mapToScene(src->viewport()->rect().center()));
  dst->update_smoothing();
  syncing_ = false;
}

void MainWindow::mirror_cursor(Canvas* dst, double x, double y) {
  if (canvas_->mode() == DisplayMode::Both) dst->show_ghost_cursor(x, y);
}

// ---- Segment Anything -------------------------------------------------------------------------------------------

SamService* MainWindow::ensure_sam() {
  if (!sam_) {
    sam_ = new SamService(this);
    connect(sam_, &SamService::status, this, &MainWindow::on_sam_status);
    connect(sam_, &SamService::error, this, &MainWindow::on_sam_error);
    connect(sam_, &SamService::mask_ready, canvas_, &Canvas::set_sam_result);
  }
  sam_->configure(sam_cfg_.model, sam_cfg_.models_dir, sam_cfg_.device);
  return sam_;
}

void MainWindow::toggle_sam_region() {
  const bool on = a_sam_region_->isChecked();
  if (on && canvas_->tool() != Tool::Sam) {
    set_tool(Tool::Sam);
    if (canvas_->tool() != Tool::Sam) {  // read-only view or no SAM model
      a_sam_region_->setChecked(false);
      return;
    }
  }
  canvas_->set_sam_region_mode(on);
}

void MainWindow::to_sam() {
  if (!require_editable()) return;
  const QSet<qint64> uids = canvas_->selected_uids();
  if (uids.size() != 1) {
    statusBar()->showMessage(QStringLiteral("To SAM: select exactly one polygon first."), 5000);
    return;
  }
  set_tool(Tool::Sam);  // clears the selection, hence the uid captured above
  if (canvas_->tool() != Tool::Sam) return;  // no SAM model
  canvas_->start_to_sam(*uids.begin());
}

void MainWindow::on_sam_prompt() {
  Frame* fr = frame();
  Points pts;
  std::vector<int> labels;
  cv::Rect2d visible;
  canvas_->sam_prompt(&pts, &labels, &visible);
  if (!fr || pts.empty()) return;
  const QSize sz = canvas_->img_size();
  // Keep the encoded region while the points stay inside it; re-encode otherwise
  if (!sam_crop_ || sam_crop_->first != fr->image_path || !crop_contains(sam_crop_->second, pts)) {
    sam_crop_ = std::make_pair(fr->image_path, choose_crop(sz.width(), sz.height(), visible, pts));
  }
  canvas_->sam_request_id = ++sam_req_;
  SamRequest req;
  req.req_id = sam_req_;
  req.image_path = fr->image_path;
  req.crop = sam_crop_->second;
  req.points = pts;
  req.labels = labels;
  ensure_sam()->submit(req);
}

void MainWindow::on_detail(int level) {
  canvas_->set_sam_detail(level);
  settings_.setValue("sam_detail", level);
  if (!canvas_->is_sam_pending()) {
    const QString name = level < 3 ? QStringLiteral("rough") : level > 3 ? QStringLiteral("fine") : QStringLiteral("medium");
    statusBar()->showMessage(QStringLiteral("SAM outline detail %1/5 (%2)").arg(level).arg(name), 3000);
  }
}

void MainWindow::on_sam_status(const QString& text) {
  sb_sam_->setStyleSheet(QString());
  const QString info = sam_ ? sam_->device_info() : QString();
  // Make a GPU -> CPU fallback visible: amber text when the GPU was requested but not used
  if (sam_cfg_.device == kSamDeviceGpu && info.contains(QStringLiteral("GPU unavailable"))) {
    sb_sam_->setStyleSheet(QStringLiteral("color: #c06000;"));
  }
  sb_sam_->setText(text);
  sb_sam_->setToolTip(info);
}

void MainWindow::on_sam_error(const QString& text) {
  sb_sam_->setStyleSheet(QStringLiteral("color: #d03030;"));
  sb_sam_->setText(QStringLiteral("SAM error"));
  sb_sam_->setToolTip(text);
  statusBar()->showMessage(text, 10000);
}

void MainWindow::set_tool(Tool tool) {
  if (tool == Tool::Sam && !sam_ok_) {
    std::tie(sam_ok_, sam_reason_) = sam_available(sam_cfg_.models_dir);  // installed since startup?
    if (!sam_ok_) {
      QMessageBox::information(this, QStringLiteral("SAM model not found"), sam_reason_);
      set_tool(Tool::Select);
      return;
    }
    update_enabled();
  }
  if (tool == Tool::Sam) ensure_sam()->preload();
  if (!canvas_->set_tool(tool)) {
    a_tool_select_->setChecked(true);
    return;
  }
  switch (tool) {
    case Tool::Select: a_tool_select_->setChecked(true); break;
    case Tool::Add: a_tool_add_->setChecked(true); break;
    case Tool::Edit: a_tool_edit_->setChecked(true); break;
    case Tool::Sam: a_tool_sam_->setChecked(true); break;
    case Tool::Erase: a_tool_erase_->setChecked(true); break;
    case Tool::Distance: a_tool_distance_->setChecked(true); break;
  }
}

void MainWindow::set_current_class(int cls_id) {
  const int idx = class_box_->findData(cls_id);
  if (idx >= 0) {
    class_box_->setCurrentIndex(idx);
    statusBar()->showMessage(QStringLiteral("New polygons: %1").arg(class_get(cls_id).name), 3000);
  }
}

void MainWindow::on_class_box() {
  const int cid = class_box_->currentData().toInt();
  canvas_->set_current_class(cid);
  settings_.setValue("current_class", cid);
}

void MainWindow::on_polygons_visibility(bool visible) {
  ai_canvas_->set_polygons_visible(visible);
  a_show_polys_->blockSignals(true);
  a_show_polys_->setChecked(!visible);
  a_show_polys_->blockSignals(false);
  if (!visible) statusBar()->showMessage(QStringLiteral("Distresses hidden – press H to show them again."), 4000);
}

void MainWindow::on_class_visibility() {
  QSet<int> hidden;
  QStringList ids;
  for (const auto& c : all_classes()) {
    if (!class_actions_[c.id]->isChecked()) {
      hidden.insert(c.id);
      ids << QString::number(c.id);
    }
  }
  settings_.setValue("hidden_classes", ids.join(u','));
  canvas_->set_hidden_classes(hidden);
  ai_canvas_->set_hidden_classes(hidden);
}

void MainWindow::update_enabled() {
  const bool has_frame = frame() != nullptr;
  for (QAction* a : std::as_const(frame_actions_)) a->setEnabled(has_frame);
  const bool editable = has_frame && canvas_->mode() != DisplayMode::Ai;
  for (QAction* a : std::as_const(edit_actions_)) a->setEnabled(editable);
  a_tool_sam_->setEnabled(editable && sam_ok_);
  a_sam_region_->setEnabled(editable && sam_ok_);
  a_to_sam_->setEnabled(editable && sam_ok_);
  update_merge_action();
  update_undo_actions();
}

void MainWindow::update_merge_action() {
  const bool editable = frame() && canvas_->mode() != DisplayMode::Ai;
  const qsizetype n_sel = canvas_->selected_uids().size();
  a_merge_->setEnabled(editable && n_sel >= 2);
  a_hide_selected_->setEnabled(editable && n_sel >= 1);
  a_show_hidden_->setEnabled(frame() && !canvas_->hidden_uids().isEmpty());
}

void MainWindow::update_undo_actions() {
  QUndoStack* st = canvas_->undo_stack();
  const bool editable = frame() && canvas_->mode() != DisplayMode::Ai;
  a_undo_->setEnabled(editable && st->canUndo());
  a_redo_->setEnabled(editable && st->canRedo());
  a_undo_->setText(QStringLiteral("&Undo %1").arg(st->undoText()).trimmed());
  a_redo_->setText(QStringLiteral("&Redo %1").arg(st->redoText()).trimmed());
}

// ---- editing ------------------------------------------------------------------------------------------------------

bool MainWindow::require_editable() {
  if (canvas_->mode() == DisplayMode::Ai) {
    statusBar()->showMessage(QStringLiteral("AI view is read-only. Press F3 (Human) or F2 (AI vs Human) to edit."), 5000);
    return false;
  }
  return frame() != nullptr;
}

void MainWindow::delete_selected() {
  if (require_editable() && !canvas_->delete_selected()) statusBar()->showMessage(QStringLiteral("Nothing selected."), 3000);
}

void MainWindow::merge_selected() {
  if (!require_editable()) return;
  const int selected = static_cast<int>(canvas_->selected_uids().size());
  if (selected < 2) {
    statusBar()->showMessage(QStringLiteral("Select two or more polygons to merge (Ctrl+click)."), 4000);
    return;
  }
  const MergeResult r = canvas_->merge_selected();
  if (!r.changed()) {
    statusBar()->showMessage(
        QStringLiteral("Nothing to merge: the selected polygons differ in class or do not overlap."), 5000);
    return;
  }
  QString msg = QStringLiteral("Merged %1 polygons into %2.").arg(r.merged).arg(r.groups);
  if (selected > r.merged) {
    msg += QStringLiteral(" %1 left unchanged (different class or no overlap).").arg(selected - r.merged);
  }
  statusBar()->showMessage(msg, 5000);
}

void MainWindow::select_all() {
  QSet<qint64> uids;
  for (const auto& p : canvas_->human()) uids.insert(p.uid);
  canvas_->select_uids(uids);
}

void MainWindow::reduce_vertices() {
  if (!require_editable()) return;
  if (canvas_->selected_uids().isEmpty()) {
    statusBar()->showMessage(QStringLiteral("Select polygon(s) first, then Reduce Vertices (V)."), 3000);
    return;
  }
  const auto [before, after] = canvas_->reduce_vertices_selected(simplify_box_->value());
  const int n = static_cast<int>(canvas_->selected_uids().size());
  if (after < before) {
    statusBar()->showMessage(QStringLiteral("Vertices %1 → %2 in %3 polygon(s). Press V again to simplify more.")
                                 .arg(before)
                                 .arg(after)
                                 .arg(n),
                             4000);
  } else {
    statusBar()->showMessage(QStringLiteral("Already minimal (%1 vertices).").arg(after), 3000);
  }
}

void MainWindow::change_class() {
  // C is shared: while drawing it closes the polygon (Add) or accepts the mask (SAM)
  if (canvas_->is_drafting()) {
    canvas_->finish_draft();
    return;
  }
  if (canvas_->is_sam_pending()) {
    canvas_->accept_sam();
    return;
  }
  if (!require_editable()) return;
  const Polygons sel = canvas_->selected_polys();
  if (sel.empty()) {
    statusBar()->showMessage(QStringLiteral("Select polygon(s) first."), 3000);
    return;
  }
  QStringList names;
  int cur = 0;
  const auto& classes = all_classes();
  for (int i = 0; i < static_cast<int>(classes.size()); ++i) {
    names << QStringLiteral("%1  %2").arg(classes[i].id).arg(classes[i].name);
    if (classes[i].id == sel[0].cls) cur = i;
  }
  bool ok = false;
  const QString choice = QInputDialog::getItem(this, QStringLiteral("Change class"),
                                               QStringLiteral("New class for %1 polygon(s):").arg(sel.size()), names, cur,
                                               false, &ok);
  if (ok) canvas_->set_class_selected(classes[names.indexOf(choice)].id);
}

void MainWindow::on_canvas_changed() {
  if (canvas_->mode() == DisplayMode::Both) ai_canvas_->set_compare_human(&canvas_->human());
  refresh_side_panel();
  update_dirty();
  update_merge_action();
}

void MainWindow::refresh_side_panel() {
  Frame* fr = frame();
  if (!fr) return;
  const DisplayMode mode = canvas_->mode();
  // Name shown for edited polygons that carry no per-polygon user
  const QJsonObject st = fr->status();
  QString fallback_user;
  for (const char* key : {"last_editor", "reviewer", "flagged_by"}) {
    fallback_user = st.value(QLatin1String(key)).toString().trimmed();
    if (!fallback_user.isEmpty()) break;
  }
  const auto [sx, sy] = canvas_->scale_xy();
  const MaskGeom geom{static_cast<double>(canvas_->img_size().width()), sy / sx,
                      static_cast<double>(canvas_->img_size().height())};
  panel_->set_polygons(mode, canvas_->ai(), canvas_->human(), geom, fallback_user, canvas_->hidden_uids());
  Quantities q_ai, q_rev;
  try {
    if (mode != DisplayMode::Human) q_ai = ai_quantities(*session_, *fr, flags_);
    if (mode != DisplayMode::Ai) q_rev = frame_quantities(*session_, *fr, canvas_->human(), flags_);
  } catch (const std::exception& e) {  // never let a quantity glitch block reviewing
    statusBar()->showMessage(QStringLiteral("Quantity computation failed: %1").arg(QString::fromUtf8(e.what())), 6000);
    q_ai.clear();
    q_rev.clear();
  }
  panel_->set_quantities(mode, q_ai, q_rev);
  panel_->select_uids(canvas_->selected_uids());
}

// ---- clipboard ----------------------------------------------------------------------------------------------------

void MainWindow::copy_selected() {
  const Polygons sel = canvas_->selected_polys();
  if (sel.empty() && canvas_->mode() == DisplayMode::Ai) {
    statusBar()->showMessage(QStringLiteral("AI view is read-only; switch to F2/F3 to copy."), 4000);
    return;
  }
  if (sel.empty()) {
    statusBar()->showMessage(QStringLiteral("Select polygon(s) to copy."), 3000);
    return;
  }
  clip_.clear();
  QJsonArray items;
  for (const auto& p : sel) {
    clip_.emplace_back(p.cls, p.pts);
    QJsonArray pts;
    for (const auto& q : p.pts) pts.append(QJsonArray{q.x, q.y});
    items.append(QJsonObject{{"cls", p.cls}, {"pts", pts}});
  }
  // Same payload as the Python app, so polygons can be pasted between the two
  QApplication::clipboard()->setText(
      QString::fromUtf8(QJsonDocument(QJsonObject{{kClipboardTag, items}}).toJson(QJsonDocument::Compact)));
  statusBar()->showMessage(QStringLiteral("Copied %1 polygon(s).").arg(sel.size()), 3000);
}

void MainWindow::cut_selected() {
  if (!require_editable()) return;
  copy_selected();
  if (!clip_.empty()) canvas_->delete_selected();
}

MainWindow::Clip MainWindow::clip_polys() const {
  if (!clip_.empty()) return clip_;
  // e.g. copied in another instance of the app (or in the Python app)
  Clip clip;
  const QJsonDocument doc = QJsonDocument::fromJson(QApplication::clipboard()->text().toUtf8());
  const QJsonValue items = doc.object().value(kClipboardTag);
  if (!items.isArray()) return {};
  for (const QJsonValue& v : items.toArray()) {
    const QJsonObject o = v.toObject();
    Points pts;
    for (const QJsonValue& q : o.value("pts").toArray()) {
      const QJsonArray a = q.toArray();
      if (a.size() != 2) return {};
      pts.emplace_back(a[0].toDouble(), a[1].toDouble());
    }
    if (!o.value("cls").isDouble() || pts.empty()) return {};
    clip.emplace_back(o.value("cls").toInt(), pts);
  }
  return clip;
}

// New polygons from clipboard entries, shifted by `offset` and kept inside the image. The group moves
// as one so pasted shapes keep their relative positions.
Polygons MainWindow::make_pasted(const Clip& clip, cv::Point2d offset,
                                 std::optional<std::pair<double, double>> limits) const {
  const auto [mx, my] = limits.value_or(canvas_->norm_limits());
  if (clip.empty()) return {};
  std::vector<Points> moved;
  Points all;
  for (const auto& [cls, pts] : clip) {
    Points m;
    for (const auto& p : pts) m.push_back(p + offset);
    all.insert(all.end(), m.begin(), m.end());
    moved.push_back(std::move(m));
  }
  const cv::Point2d shift = inside_shift(all, mx, my);
  Polygons out;
  for (size_t i = 0; i < clip.size(); ++i) {
    Points shifted;
    for (const auto& p : moved[i]) shifted.push_back(p + shift);
    Polygon p;
    p.cls = clip[i].first;
    p.pts = fit_inside(shifted, mx, my);
    p.source = kSourcePasted;
    p.user = reviewer_;
    out.push_back(std::move(p));
  }
  return out;
}

void MainWindow::paste(bool at_cursor) {
  if (!require_editable()) return;
  const Clip clip = clip_polys();
  if (clip.empty()) {
    statusBar()->showMessage(QStringLiteral("Clipboard is empty – copy polygon(s) first (Ctrl+C)."), 3000);
    return;
  }
  cv::Point2d offset(0, 0);
  if (at_cursor) {
    Points all;
    for (const auto& [cls, pts] : clip) all.insert(all.end(), pts.begin(), pts.end());
    const auto [lo, hi] = bounds(all);
    offset = canvas_->last_cursor_norm() - (lo + hi) * 0.5;
  }
  Polygons polys = make_pasted(clip, offset);
  const size_t n = polys.size();
  canvas_->add_polygons(std::move(polys), QStringLiteral("Paste %1 polygon(s)").arg(n));
  if (canvas_->tool() == Tool::Add) set_tool(Tool::Edit);
  statusBar()->showMessage(QStringLiteral("Pasted %1 polygon(s). Use Edit (E) to adjust.").arg(n), 4000);
}

void MainWindow::duplicate_selected() {
  if (!require_editable()) return;
  const Polygons sel = canvas_->selected_polys();
  if (sel.empty()) return;
  Clip clip;
  for (const auto& p : sel) clip.emplace_back(p.cls, p.pts);
  const auto [sx, sy] = canvas_->scale_xy();
  canvas_->add_polygons(make_pasted(clip, {20 / sx, 20 / sy}), QStringLiteral("Duplicate"));
}

void MainWindow::paste_to_next_frames() {
  if (!require_editable()) return;
  const Clip clip = clip_polys();
  if (clip.empty()) {
    statusBar()->showMessage(QStringLiteral("Clipboard is empty – copy polygon(s) first."), 3000);
    return;
  }
  const int remaining = static_cast<int>(session_->frames.size()) - index_ - 1;
  if (remaining <= 0) return;
  bool ok = false;
  const int n = QInputDialog::getInt(this, QStringLiteral("Paste to next frames"),
                                     QStringLiteral("Paste %1 polygon(s) at the same position into how many following "
                                                    "frames?")
                                         .arg(clip.size()),
                                     1, 1, remaining, 1, &ok);
  if (!ok) return;
  save_current();
  try {
    std::vector<StatusBatch> batches = status_batches(index_ + 1, index_ + n);  // one status write
    for (int i = index_ + 1; i < index_ + 1 + n; ++i) {
      const Frame& fr = *session_->frames[i];
      Polygons human = session_->human_polygons(fr);
      const QSize size = QImageReader(fr.image_path).size();  // header only, no decode
      std::optional<std::pair<double, double>> limits;
      if (size.isValid() && size.width() > 0) {
        const auto [sx, sy] = session_->norm_scale(size.width(), size.height());
        limits = std::make_pair(size.width() / sx, size.height() / sy);
      }
      for (auto& p : make_pasted(clip, {0, 0}, limits)) human.push_back(std::move(p));
      session_->save_human(fr, human, reviewer_);
      frame_list_->update_frame(i);
    }
    for (StatusBatch& b : batches) b.commit();
  } catch (const std::exception& e) {
    QMessageBox::critical(this, QStringLiteral("Paste failed"), QString::fromUtf8(e.what()));
    return;
  }
  statusBar()->showMessage(
      QStringLiteral("Pasted into frames %1–%2. They still need review.").arg(index_ + 2).arg(index_ + 1 + n), 6000);
}

std::optional<std::pair<int, int>> MainWindow::ask_frame_range(const QString& title, const QString& note,
                                                               const std::function<void(QFormLayout*)>& extra_rows,
                                                               const std::function<void()>& on_accept) {
  QDialog dlg(this);
  dlg.setWindowTitle(title);
  auto* form = new QFormLayout(&dlg);
  auto* from = new QSpinBox;
  auto* to = new QSpinBox;
  for (QSpinBox* sb : {from, to}) {
    sb->setRange(1, static_cast<int>(session_->frames.size()));
    sb->setValue(index_ + 1);
  }
  form->addRow(QStringLiteral("From frame:"), from);
  form->addRow(QStringLiteral("To frame:"), to);
  if (extra_rows) extra_rows(form);
  auto* label = new QLabel(note);
  label->setWordWrap(true);
  form->addRow(label);
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  connect(buttons, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
  connect(buttons, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
  form->addRow(buttons);
  if (dlg.exec() != QDialog::Accepted) return std::nullopt;
  if (on_accept) on_accept();  // the extra widgets die with the dialog: read them now
  return std::make_pair(std::min(from->value(), to->value()) - 1, std::max(from->value(), to->value()) - 1);
}

std::vector<StatusBatch> MainWindow::status_batches(int lo, int hi) {
  std::vector<StatusBatch> out;
  QSet<ResultsDir*> seen;
  for (int i = lo; i <= hi; ++i) {
    ResultsDir* r = session_->frames[i]->results;
    if (!seen.contains(r)) {
      seen.insert(r);
      out.emplace_back(*r);
    }
  }
  return out;
}

bool MainWindow::apply_to_frames(int lo, int hi, const QString& undo_text,
                                 const std::function<bool(int, Polygons&)>& fn, bool stamp_user) {
  save_current();
  QApplication::setOverrideCursor(Qt::WaitCursor);
  try {
    std::vector<StatusBatch> batches = status_batches(lo, hi);  // review_status.json written once, at the end
    for (int i = lo; i <= hi; ++i) {
      if (i == index_) {  // through the canvas, so it can be undone
        Polygons human = canvas_->human();
        if (fn(i, human)) canvas_->replace_human(std::move(human), undo_text, stamp_user);
        continue;
      }
      const Frame& fr = *session_->frames[i];
      Polygons human = session_->human_polygons(fr);
      if (fn(i, human)) {
        session_->save_human(fr, human, reviewer_);
        frame_list_->update_frame(i);
      }
    }
    for (StatusBatch& b : batches) b.commit();
  } catch (const std::exception& e) {
    QApplication::restoreOverrideCursor();
    QMessageBox::critical(this, undo_text + QStringLiteral(" failed"), QString::fromUtf8(e.what()));
    return false;
  }
  QApplication::restoreOverrideCursor();
  return true;
}

void MainWindow::update_weather_range() {
  if (!require_editable()) return;
  QComboBox* severity = nullptr;  // owned by the dialog: only valid until ask_frame_range returns
  int cls = kWeatherL;
  const auto range = ask_frame_range(
      QStringLiteral("Update weathering"),
      QStringLiteral("Four levels: Weather-No < no label (Weather-L) < Weather-M < Weather-H. The lowest level in "
                     "a frame, including its unlabeled area, becomes the chosen severity; the others move by the "
                     "same step (H is the top, No the bottom; a level reaching L loses its polygons). Patching "
                     "and raveling are never covered. Higher weathering and raveling are then cut out of lower "
                     "weathering (and Ravel-H out of Ravel-M)."),
      [&](QFormLayout* form) {
        severity = new QComboBox;
        for (const char* name : {"Weather-H", "Weather-M", "Weather-No"}) {
          severity->addItem(QString::fromLatin1(name), class_id_by_name(QString::fromLatin1(name)));
        }
        severity->addItem(QStringLiteral("Weather-L (no label)"), kWeatherL);
        severity->setCurrentIndex(std::clamp(settings_.value("weather_severity", 0).toInt(), 0, severity->count() - 1));
        form->addRow(QStringLiteral("Severity:"), severity);
      },
      [&] {
        cls = severity->currentData().toInt();
        settings_.setValue("weather_severity", severity->currentIndex());
      });
  if (!range) return;
  const auto [lo, hi] = *range;
  const QString name = cls == kWeatherL ? QStringLiteral("Weather-L") : class_get(cls).name;

  int reclassified = 0, filled = 0, removed = 0, unchanged = 0, trimmed = 0;
  const bool ok = apply_to_frames(lo, hi, QStringLiteral("Weathering → %1").arg(name), [&](int i, Polygons& polys) {
    const Frame& fr = *session_->frames[i];
    const WeatherChange c = apply_weather(polys, cls, reviewer_, [&] { return weather_extent(*session_, fr); });
    const auto [sx, sy] = frame_scale(i);
    const PatchCleanResult r = surface_clean(polys, sx, sy, reviewer_);  // higher levels cut out of lower
    trimmed += r.trimmed + r.removed;
    reclassified += c.reclassified;
    filled += c.filled;
    removed += c.removed;
    unchanged += !c.changed() && !r.changed();
    return c.changed() || r.changed();
  });
  if (!ok) return;
  QStringList parts;
  if (reclassified) parts << QStringLiteral("%1 reclassified").arg(reclassified);
  if (filled) parts << QStringLiteral("%1 filled").arg(filled);
  if (removed) parts << QStringLiteral("%1 cleared").arg(removed);
  if (unchanged) parts << QStringLiteral("%1 unchanged").arg(unchanged);
  if (trimmed) parts << QStringLiteral("%1 overlapping polygon(s) trimmed").arg(trimmed);
  statusBar()->showMessage(QStringLiteral("Weathering → %1 in frames %2–%3: %4. They still need review.")
                               .arg(name)
                               .arg(lo + 1)
                               .arg(hi + 1)
                               .arg(parts.join(QStringLiteral(", "))),
                           8000);
}

std::pair<double, double> MainWindow::frame_scale(int i) {
  if (i == index_) return canvas_->scale_xy();
  const QSize size = QImageReader(session_->frames[i]->image_path).size();  // header only, no decode
  if (!size.isValid() || size.width() <= 0) {
    throw std::runtime_error(("Could not read image " + session_->frames[i]->image_path).toStdString());
  }
  return session_->norm_scale(size.width(), size.height());
}

void MainWindow::patch_clean_range() {
  if (!require_editable()) return;
  const auto range = ask_frame_range(QStringLiteral("Patch clean"),
                                     QStringLiteral("Trim every distress that overlaps a patch, so nothing remains "
                                                    "inside patches. Where patches overlap, the higher severity wins "
                                                    "(H > M > L)."));
  if (!range) return;
  const auto [lo, hi] = *range;
  int trimmed = 0, removed = 0, frames = 0;
  const bool ok = apply_to_frames(lo, hi, QStringLiteral("Patch clean"), [&](int i, Polygons& polys) {
    const auto [sx, sy] = frame_scale(i);
    const PatchCleanResult r = patch_clean(polys, sx, sy, reviewer_);
    trimmed += r.trimmed;
    removed += r.removed;
    frames += r.changed();
    return r.changed();
  });
  if (!ok) return;
  if (!frames) {
    statusBar()->showMessage(
        QStringLiteral("Patch clean, frames %1–%2: nothing overlaps a patch.").arg(lo + 1).arg(hi + 1), 5000);
    return;
  }
  statusBar()->showMessage(QStringLiteral("Patch clean, frames %1–%2: %3 polygon(s) trimmed, %4 removed in %5 "
                                          "frame(s). They still need review. Reduce Vertices (V) simplifies trimmed "
                                          "outlines.")
                               .arg(lo + 1)
                               .arg(hi + 1)
                               .arg(trimmed)
                               .arg(removed)
                               .arg(frames),
                           8000);
}

void MainWindow::alligator_clean_range() {
  if (!require_editable()) return;
  const auto range = ask_frame_range(QStringLiteral("Alligator clean"),
                                     QStringLiteral("Remove the part of Alligator-M that overlaps Alligator-H, and the "
                                                    "part of Block cracking that overlaps any Alligator (H, M or L)."));
  if (!range) return;
  const auto [lo, hi] = *range;
  int trimmed = 0, removed = 0, frames = 0;
  const bool ok = apply_to_frames(lo, hi, QStringLiteral("Alligator clean"), [&](int i, Polygons& polys) {
    const auto [sx, sy] = frame_scale(i);
    const PatchCleanResult r = alligator_clean(polys, sx, sy, reviewer_);
    trimmed += r.trimmed;
    removed += r.removed;
    frames += r.changed();
    return r.changed();
  });
  if (!ok) return;
  if (!frames) {
    statusBar()->showMessage(
        QStringLiteral("Alligator clean, frames %1–%2: no Alligator-M or Block cracking overlaps an Alligator.")
            .arg(lo + 1)
            .arg(hi + 1),
        5000);
    return;
  }
  statusBar()->showMessage(QStringLiteral("Alligator clean, frames %1–%2: %3 polygon(s) trimmed, %4 removed in %5 "
                                          "frame(s). They still need review. Reduce Vertices (V) simplifies trimmed "
                                          "outlines.")
                               .arg(lo + 1)
                               .arg(hi + 1)
                               .arg(trimmed)
                               .arg(removed)
                               .arg(frames),
                           8000);
}

void MainWindow::pothole_clean_range() {
  if (!require_editable()) return;
  const auto range = ask_frame_range(QStringLiteral("Pothole clean"),
                                     QStringLiteral("Remove the part of Alligator and Block cracking that a Pothole "
                                                    "covers. Potholes are not changed."));
  if (!range) return;
  const auto [lo, hi] = *range;
  int trimmed = 0, removed = 0, frames = 0;
  const bool ok = apply_to_frames(lo, hi, QStringLiteral("Pothole clean"), [&](int i, Polygons& polys) {
    const auto [sx, sy] = frame_scale(i);
    const PatchCleanResult r = pothole_clean(polys, sx, sy, reviewer_);
    trimmed += r.trimmed;
    removed += r.removed;
    frames += r.changed();
    return r.changed();
  });
  if (!ok) return;
  if (!frames) {
    statusBar()->showMessage(
        QStringLiteral("Pothole clean, frames %1–%2: no Pothole overlaps Alligator or Block cracking.")
            .arg(lo + 1)
            .arg(hi + 1),
        5000);
    return;
  }
  statusBar()->showMessage(QStringLiteral("Pothole clean, frames %1–%2: %3 polygon(s) trimmed, %4 removed in %5 "
                                          "frame(s). They still need review. Reduce Vertices (V) simplifies trimmed "
                                          "outlines.")
                               .arg(lo + 1)
                               .arg(hi + 1)
                               .arg(trimmed)
                               .arg(removed)
                               .arg(frames),
                           8000);
}

void MainWindow::restore_ai_range() {
  if (!require_editable()) return;
  const auto range = ask_frame_range(QStringLiteral("Restore AI"),
                                     QStringLiteral("All polygons in these frames go back to the AI predictions; your "
                                                    "edits there are discarded. Reviewed marks, flags and comments are "
                                                    "kept. Only the current frame can be undone."));
  if (!range) return;
  const auto [lo, hi] = *range;
  int frames = 0;
  // stamp_user = false: restored polygons are untouched AI again, nobody's edit
  const bool ok = apply_to_frames(
      lo, hi, QStringLiteral("Restore AI"),
      [&](int i, Polygons& polys) {
        Polygons ai = session_->ai_polygons(*session_->frames[i]);  // fresh: origin = AI index, source ai, no user
        const EditCounts c = edit_counts(ai, polys);
        const bool credited = std::any_of(polys.begin(), polys.end(), [](const Polygon& p) { return !p.user.isEmpty(); });
        if (!c.added && !c.deleted && !c.modified && !c.reclassified && !credited) return false;
        polys = std::move(ai);
        ++frames;
        return true;
      },
      false);
  if (!ok) return;
  if (!frames) {
    statusBar()->showMessage(
        QStringLiteral("Restore AI, frames %1–%2: nothing to restore, these frames already match the AI predictions.")
            .arg(lo + 1)
            .arg(hi + 1),
        5000);
    return;
  }
  statusBar()->showMessage(QStringLiteral("Restore AI, frames %1–%2: %3 frame(s) put back to the AI predictions.")
                               .arg(lo + 1)
                               .arg(hi + 1)
                               .arg(frames),
                           8000);
}

// ---- exports / dialogs ----------------------------------------------------------------------------------------------

void MainWindow::export_results() {
  if (session_) save_current();
  const QString title = QStringLiteral("Export Reviewed Results");
  QString start = session_ ? session_->root : settings_.value("last_root").toString();
  if (start.isEmpty()) start = QDir::homePath();
  const QString folder =
      QFileDialog::getExistingDirectory(this, QStringLiteral("Export reviewed results under folder"), start);
  if (folder.isEmpty()) return;
  // a separate session over the chosen folder (a Results folder or any parent of several)
  QApplication::setOverrideCursor(Qt::WaitCursor);
  std::unique_ptr<Session> scope;
  try {
    scope = std::make_unique<Session>(folder, label_space_);
  } catch (const std::exception& e) {
    QApplication::restoreOverrideCursor();
    QMessageBox::critical(this, title, QString::fromUtf8(e.what()));
    return;
  }
  QApplication::restoreOverrideCursor();
  const QString where = QDir::toNativeSeparators(scope->root);
  if (scope->results.empty()) {
    QMessageBox::information(this, title, QStringLiteral("No Results folder under\n%1.").arg(where));
    return;
  }
  QProgressDialog dlg(QStringLiteral("Exporting reviewed results…"), QStringLiteral("Cancel"), 0,
                      static_cast<int>(scope->frames.size()), this);
  dlg.setWindowModality(Qt::WindowModal);
  dlg.setMinimumDuration(300);
  bool canceled = false;
  QStringList paths;
  try {
    paths = export_reviewed_results(*scope, flags_, [&](int i, int) {
      dlg.setValue(i);
      QApplication::processEvents();
      canceled = dlg.wasCanceled();
      return canceled;
    });
  } catch (const std::exception& e) {
    dlg.close();
    QMessageBox::critical(this, QStringLiteral("Export failed"), QString::fromUtf8(e.what()));
    return;
  }
  dlg.close();
  QString msg = QStringLiteral("Wrote %1 CSV file(s) in %2 Results folder(s) under\n%3")
                    .arg(paths.size())
                    .arg(scope->results.size())
                    .arg(where);
  if (canceled) msg += QStringLiteral("\nCanceled before all folders were done.");
  if (!paths.isEmpty()) {
    msg += QStringLiteral("\n\n") + paths.mid(0, 10).join(u'\n');
    if (paths.size() > 10) msg += QStringLiteral("\n…");
  }
  QMessageBox::information(this, title, msg);
}

void MainWindow::export_training() {
  if (session_) save_current();
  const QString title = QStringLiteral("Export Training Set");
  QString start = session_ ? session_->root : settings_.value("last_root").toString();
  if (start.isEmpty()) start = QDir::homePath();
  const QString folder = QFileDialog::getExistingDirectory(
      this, QStringLiteral("Export training set: reviewed frames under folder"), start);
  if (folder.isEmpty()) return;
  // a separate session over the chosen folder (a Results folder or any parent of several)
  QApplication::setOverrideCursor(Qt::WaitCursor);
  std::unique_ptr<Session> scope;
  try {
    scope = std::make_unique<Session>(folder, label_space_);
  } catch (const std::exception& e) {
    QApplication::restoreOverrideCursor();
    QMessageBox::critical(this, title, QString::fromUtf8(e.what()));
    return;
  }
  QApplication::restoreOverrideCursor();
  const QString where = QDir::toNativeSeparators(scope->root);
  int n_reviewed = 0;
  QSet<const ResultsDir*> folders;
  for (const Frame* f : scope->frames) {
    if (!f->is_reviewed()) continue;
    ++n_reviewed;
    folders.insert(f->results);
  }
  if (n_reviewed == 0) {
    QMessageBox::information(this, title, QStringLiteral("No reviewed frames under\n%1.").arg(where));
    return;
  }
  QString out_start = settings_.value("last_train_out").toString();
  if (out_start.isEmpty() || !QDir(out_start).exists()) out_start = QFileInfo(scope->root).absolutePath();
  const QString out = QFileDialog::getExistingDirectory(this, QStringLiteral("Export training set to folder"), out_start);
  if (out.isEmpty()) return;
  settings_.setValue("last_train_out", out);
  QProgressDialog dlg(QStringLiteral("Exporting training set…"), QStringLiteral("Cancel"), 0, n_reviewed, this);
  dlg.setWindowModality(Qt::WindowModal);
  dlg.setMinimumDuration(300);
  bool canceled = false;
  int n = 0;
  try {
    n = export_training_set(*scope, out, [&](int i, int) {
      dlg.setValue(i);
      QApplication::processEvents();
      canceled = dlg.wasCanceled();
      return canceled;
    });
  } catch (const std::exception& e) {
    dlg.close();
    QMessageBox::critical(this, QStringLiteral("Export failed"), QString::fromUtf8(e.what()));
    return;
  }
  dlg.close();
  QString msg = QStringLiteral("Exported %1 reviewed frame(s) from %2 Results folder(s) under\n%3\nto\n%4")
                    .arg(n)
                    .arg(folders.size())
                    .arg(where)
                    .arg(QDir::toNativeSeparators(out));
  if (canceled) msg += QStringLiteral("\n\nCanceled before all frames were done.");
  QMessageBox::information(this, title, msg);
}

void MainWindow::update_prediction_images() {
  if (session_) save_current();
  const QString title = QStringLiteral("Update Prediction Images");
  QString start = session_ ? session_->root : settings_.value("last_root").toString();
  if (start.isEmpty()) start = QDir::homePath();
  const QString folder =
      QFileDialog::getExistingDirectory(this, QStringLiteral("Update prediction images under folder"), start);
  if (folder.isEmpty()) return;
  // a separate session over the chosen folder (a Results folder or any parent of several)
  QApplication::setOverrideCursor(Qt::WaitCursor);
  std::unique_ptr<Session> scope;
  try {
    scope = std::make_unique<Session>(folder, label_space_);
  } catch (const std::exception& e) {
    QApplication::restoreOverrideCursor();
    QMessageBox::critical(this, title, QString::fromUtf8(e.what()));
    return;
  }
  const int n_rev = count_prediction_updates(*scope, PredImageScope::Reviewed);
  const int n_all = count_prediction_updates(*scope, PredImageScope::All);
  QApplication::restoreOverrideCursor();
  const QString where = QDir::toNativeSeparators(scope->root);
  if (n_all == 0) {
    QMessageBox::information(this, title, QStringLiteral("No frame under\n%1\nhas labels.").arg(where));
    return;
  }
  QMessageBox ask(QMessageBox::Question, title,
                  QStringLiteral("Redraw the prediction overlays (res_*.jpg) in %1 Results folder(s) under\n%2\n\n"
                                 "Reviewed only: %3 frame(s) with reviewed labels.\n"
                                 "All frames: %4 frame(s), from reviewed labels if any, otherwise the AI labels. "
                                 "Frames without AI labels are skipped.\n\n"
                                 "The existing images are overwritten; their GPS/EXIF and file times are kept.")
                      .arg(scope->results.size())
                      .arg(where)
                      .arg(n_rev)
                      .arg(n_all),
                  QMessageBox::Cancel, this);
  QPushButton* b_rev = ask.addButton(QStringLiteral("Reviewed only (%1)").arg(n_rev), QMessageBox::AcceptRole);
  QPushButton* b_all = ask.addButton(QStringLiteral("All frames (%1)").arg(n_all), QMessageBox::AcceptRole);
  b_rev->setEnabled(n_rev > 0);
  ask.setDefaultButton(n_rev > 0 ? b_rev : b_all);
  ask.exec();
  PredImageScope which;
  if (ask.clickedButton() == b_rev) {
    which = PredImageScope::Reviewed;
  } else if (ask.clickedButton() == b_all) {
    which = PredImageScope::All;
  } else {
    return;
  }
  const int n = which == PredImageScope::All ? n_all : n_rev;
  QProgressDialog dlg(QStringLiteral("Updating prediction images…"), QStringLiteral("Cancel"), 0, n, this);
  dlg.setWindowModality(Qt::WindowModal);
  dlg.setMinimumDuration(300);
  const PredImageReport r = dr::update_prediction_images(*scope, which, [&](int i, int) {
    dlg.setValue(i);
    QApplication::processEvents();
    return dlg.wasCanceled();
  });
  dlg.close();
  QString msg = QStringLiteral("Updated %1 image(s) (%2 from reviewed labels, %3 from AI labels).")
                    .arg(r.updated)
                    .arg(r.from_reviewed)
                    .arg(r.from_ai);
  if (r.canceled) msg += QStringLiteral("\nCanceled before all frames were done.");
  if (r.skipped_no_overlay > 0) {
    msg += QStringLiteral("\nSkipped %1 frame(s) with no res_*.jpg overlay.").arg(r.skipped_no_overlay);
  }
  if (r.skipped_no_labels > 0) {
    msg += QStringLiteral("\n\nSkipped %1 frame(s) with no AI labels (labels/<stem>.txt missing):\n")
               .arg(r.skipped_no_labels) +
           r.missing_labels.mid(0, 10).join(u'\n');
    if (r.skipped_no_labels > 10) msg += QStringLiteral("\n…");
  }
  if (!r.errors.isEmpty()) {
    msg += QStringLiteral("\n\n%1 error(s):\n").arg(r.errors.size()) + r.errors.mid(0, 10).join(u'\n');
  }
  if (!r.errors.isEmpty() || r.skipped_no_labels > 0) {
    QMessageBox::warning(this, title, msg);
    return;
  }
  QMessageBox::information(this, title, msg);
}

void MainWindow::show_qa() {
  if (!session_) return;
  save_current();
  QaDialog(session_.get(), flags_, iou_thr_, this).exec();
}

void MainWindow::open_settings() {
  SettingsDialog dlg(reviewer_, flags_, label_space_, iou_thr_, sam_cfg_, sam_ ? sam_->device_info() : QString(), this);
  if (!dlg.exec()) return;
  if (!dlg.reviewer().isEmpty()) set_reviewer(dlg.reviewer());
  flags_ = dlg.flags();
  iou_thr_ = dlg.iou_thr();
  const QString new_space = dlg.label_space();
  QSettings& s = settings_;
  s.setValue("reviewer", reviewer_);
  s.setValue("run_ravel_weather", flags_.run_ravel_weather);
  s.setValue("run_pothole", flags_.run_pothole);
  s.setValue("convert_LT_to_Block", flags_.convert_LT_to_Block);
  s.setValue("iou_thr", iou_thr_);
  s.setValue("label_space", new_space);
  sam_cfg_ = dlg.sam_settings();
  s.setValue("cpp_sam_model", sam_cfg_.model);
  s.setValue("cpp_sam_models_dir", sam_cfg_.models_dir);
  s.setValue("sam_device", sam_cfg_.device);
  std::tie(sam_ok_, sam_reason_) = sam_available(sam_cfg_.models_dir);
  a_tool_sam_->setToolTip(sam_ok_ ? QStringLiteral("Segment Anything (M)") : sam_reason_);
  // takes effect on the next click (the model reloads if it changed)
  if (sam_) sam_->configure(sam_cfg_.model, sam_cfg_.models_dir, sam_cfg_.device);
  if (new_space != label_space_) {
    label_space_ = new_space;
    if (session_) {
      save_current();
      session_->label_space = new_space;
      load_frame(false);
    }
  }
  update_enabled();
  refresh_side_panel();
}

void MainWindow::check_expiry() {
  const expiry::Result r = expiry::check(expiry::default_store(), expiry_cfg_);
  if (!r.blocks()) return;
  save_current();
  QMessageBox::critical(this, QStringLiteral("ASTM Distress Review"), expiry::message(r, expiry_cfg_));
  close();
}

void MainWindow::about() {
  QMessageBox::about(this, QStringLiteral("ASTM Distress Review"),
                     QStringLiteral("<b>ASTM Distress Review</b><br>By Devin Cheng<br><br>Review and correct AI-identified "
                                    "pavement distresses and measure AI quality.<br><br>AI labels (labels/) are never "
                                    "modified; reviewed labels are written to labels_reviewed/ and review_status.json in "
                                    "each Results folder.<br><br>%1")
                         .arg(expiry::message(expiry::Result{}, expiry_cfg_).toHtmlEscaped()));
}

void MainWindow::closeEvent(QCloseEvent* event) {
  if (!save_current()) {
    if (QMessageBox::question(this, QStringLiteral("Quit"), QStringLiteral("Saving failed. Quit anyway and lose edits?")) !=
        QMessageBox::Yes) {
      event->ignore();
      return;
    }
  }
  settings_.setValue("geometry", saveGeometry());
  settings_.setValue("window_state", saveState());
  settings_.setValue("keep_view", a_keep_view_->isChecked());
  settings_.setValue("clear_weather", a_clear_weather_->isChecked());
  settings_.setValue("fill_alpha", canvas_->fill_alpha());
  leave_presence();
  if (sam_) sam_->stop();
  QMainWindow::closeEvent(event);
}

}  // namespace dr
