// End-to-end UI smoke test: opens a copy of the sample Results folder in the real MainWindow on Qt's
// offscreen platform and drives it with mouse/key events and menu actions — SAM click + accept, Add
// polygon, undo/redo, AI vs Human view, mark reviewed, export, QA dialog. Checks the files written.
//
//   QT_QPA_PLATFORM=offscreen ./dr_ui_smoke [screenshot_dir]
//
// Uses a temporary QSettings location, so the user's settings are untouched.
#include "core/app_settings.h"
#include "core/session.h"
#include "sam/sam_engine.h"
#include "ui/canvas.h"
#include "ui/main_window.h"
#include "ui/sam_worker.h"

#include <QAction>
#include <QApplication>
#include <QDialog>
#include <QDirIterator>
#include <QElapsedTimer>
#include <QFile>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMessageBox>
#include <QNativeGestureEvent>
#include <QPointingDevice>
#include <QScrollBar>
#include <QSettings>
#include <QComboBox>
#include <QSignalSpy>
#include <QTableWidget>
#include "ui/dialogs.h"
#include "ui/frame_list.h"
#include "core/classes.h"
#include <QCheckBox>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QSlider>
#include <QSpinBox>
#include <QStatusBar>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QTest>
#include <QUndoStack>
#include <QWheelEvent>
#include <QTimer>

#include <cstdio>
#include <functional>

using namespace dr;

namespace {

int failures = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      ++failures;                                                            \
    } else {                                                                 \
      std::printf("ok   %s\n", #cond);                                       \
    }                                                                        \
  } while (0)

bool wait_until(const std::function<bool()>& pred, int timeout_ms) {
  QElapsedTimer t;
  t.start();
  while (!pred()) {
    if (t.elapsed() > timeout_ms) return false;
    QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    QTest::qWait(10);
  }
  return true;
}

QAction* find_action(QWidget* w, const QString& prefix) {
  const auto actions = w->findChildren<QAction*>();
  for (QAction* a : actions) {  // exact text first ("Select" the tool, not "Select All")
    if (a->text().remove(u'&') == prefix) return a;
  }
  for (QAction* a : actions) {
    if (a->text().remove(u'&').startsWith(prefix)) return a;
  }
  std::fprintf(stderr, "no action '%s'\n", qPrintable(prefix));
  return nullptr;
}

QJsonObject read_json(const QString& path) {
  QFile f(path);
  f.open(QIODevice::ReadOnly);
  return QJsonDocument::fromJson(f.readAll()).object();
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // keep the progress lines if the test crashes (ctest captures a pipe)
  QApplication app(argc, argv);
  const QString sample =
      QStringLiteral(DR_REPO_ROOT "/outputimages/2026-9-18Chico/GX010382.MP4/processed_frames/Results_09-22-2026");
  if (!QFileInfo(sample).isDir()) {
    std::printf("sample Results folder not present; skipping\n");
    return 0;
  }
  QTemporaryDir tmp;
  const QString shots = argc > 1 ? QString::fromLocal8Bit(argv[1]) : tmp.path();
  QStandardPaths::setTestModeEnabled(true);  // expiry records go to a test location, not real app data
  QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope, tmp.path() + "/settings");
  QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, tmp.path() + "/settings");
  {
    // The app uses an INI file in test mode (the Windows registry can't be redirected)
    QSettings s(QSettings::IniFormat, QSettings::UserScope, kSettingsOrg, kSettingsApp);
    s.setValue("reviewer", "smoke");
  }
  // Copy the sample without any reviewed outputs
  const QString copy = tmp.path() + "/Results_sample";
  QDirIterator it(sample, QDir::Files, QDirIterator::Subdirectories);
  while (it.hasNext()) {
    const QString src = it.next();
    const QString rel = QDir(sample).relativeFilePath(src);
    if (rel.startsWith("labels_reviewed") || rel == "review_status.json" || rel.startsWith("predict_reviewed.")) continue;
    QDir().mkpath(QFileInfo(copy + u'/' + rel).absolutePath());
    QFile::copy(src, copy + u'/' + rel);
  }

  // Close message boxes / dialogs opened with exec() (screenshot the QA dialog first). The sign-in
  // dialog gets `sign_in_as` typed in (empty: keep the prefilled name).
  QString sign_in_as;
  int sign_ins = 0;
  std::function<void(QDialog*)> prepare_dialog;  // fills in a dialog before it is accepted
  QTimer dismiss;
  QObject::connect(&dismiss, &QTimer::timeout, [&] {
    if (QWidget* m = QApplication::activeModalWidget()) {
      if (m->windowTitle() == u"QA Summary") m->grab().save(shots + "/ui_qa.png");
      if (auto* s = qobject_cast<SignInDialog*>(m)) {
        if (!sign_in_as.isEmpty()) s->findChild<QComboBox*>()->setCurrentText(sign_in_as);
        ++sign_ins;
      }
      if (auto* d = qobject_cast<QDialog*>(m)) {
        if (prepare_dialog) prepare_dialog(d);
        d->accept();
      }
    }
  });
  dismiss.start(300);

  MainWindow w(copy);
  w.resize(1500, 950);
  w.show();
  Canvas* canvas = nullptr;
  CHECK(wait_until(
      [&] {
        for (Canvas* c : w.findChildren<Canvas*>()) {
          if (c->mode() != DisplayMode::Ai && c->has_image()) canvas = c;
        }
        return canvas != nullptr;
      },
      10000));
  if (!canvas) return 1;
  QTest::qWait(300);
  w.grab().save(shots + "/ui_human.png");
  const size_t n0 = canvas->human().size();
  std::printf("frame loaded: %d x %d px, %zu polygons\n", canvas->img_size().width(), canvas->img_size().height(), n0);

  // ---- Distance: two clicks 300 px apart horizontally = 3.00 ft; labels untouched ----
  {
    find_action(&w, "Distance")->trigger();
    CHECK(canvas->tool() == Tool::Distance);
    canvas->set_zoom(1.0);
    canvas->centerOn(QPointF(canvas->img_size().width() / 2.0, canvas->img_size().height() / 2.0));
    QTest::qWait(50);
    const QPointF c(canvas->img_size().width() / 2.0, canvas->img_size().height() / 2.0);
    QSignalSpy msgs(canvas, &Canvas::message);
    QTest::mouseClick(canvas->viewport(), Qt::LeftButton, {}, canvas->mapFromScene(c - QPointF(150, 0)));
    QTest::mouseClick(canvas->viewport(), Qt::LeftButton, {}, canvas->mapFromScene(c + QPointF(150, 0)));
    CHECK(!msgs.isEmpty());
    const QString last = msgs.isEmpty() ? QString() : msgs.last().at(0).toString();
    std::printf("distance: %s\n", qPrintable(last));
    CHECK(last.startsWith(QStringLiteral("Distance: 3.00 ft = 3 ft 0.000 in")));
    CHECK(canvas->human().size() == n0);
    w.grab().save(shots + "/ui_distance.png");
    QTest::keyClick(canvas, Qt::Key_Escape);
    find_action(&w, "Select")->trigger();
    CHECK(canvas->tool() == Tool::Select);
  }

  // ---- SAM: click, wait for the preview, accept with C ----
  const bool sam_installed = sam_available().first;
  if (sam_installed) {
    find_action(&w, "SAM")->trigger();
    SamService* sam = w.findChild<SamService*>();
    CHECK(sam != nullptr);
    QSignalSpy ready(sam, &SamService::mask_ready);
    const QSize sz = canvas->img_size();
    canvas->centerOn(sz.width() / 2.0, std::min(sz.width(), sz.height()) / 2.0);
    const QPoint click = canvas->mapFromScene(QPointF(sz.width() / 2.0, std::min(sz.width(), sz.height()) / 2.0));
    QTest::mouseClick(canvas->viewport(), Qt::LeftButton, {}, click);
    CHECK(canvas->is_sam_pending());
    CHECK(wait_until([&] { return ready.count() > 0; }, 60000));
    if (!ready.isEmpty()) {
      const auto cands = ready.first().at(1).value<QVector<SamCandidate>>();
      std::printf("SAM: %lld candidate(s); %s\n", static_cast<long long>(cands.size()), qPrintable(sam->device_info()));
      CHECK(!cands.isEmpty());
    }
    QTest::qWait(100);
    // Outline detail slider re-shapes the preview live: Fine has more vertices than Rough
    auto vertices_shown = [&] {
      const QString m = w.statusBar()->currentMessage();
      const int at = m.indexOf(" vertices");
      return at < 0 ? -1 : m.left(at).section(u' ', -1).toInt();
    };
    QSlider* detail = w.findChild<QSlider*>("sam_detail_slider");
    CHECK(detail != nullptr);
    detail->setValue(5);
    QTest::qWait(100);
    const int fine = vertices_shown();
    w.grab().save(shots + "/ui_sam_fine.png");
    detail->setValue(1);
    QTest::qWait(100);
    const int rough = vertices_shown();
    w.grab().save(shots + "/ui_sam_preview.png");
    std::printf("SAM outline: %d vertices at Fine, %d at Rough\n", fine, rough);
    CHECK(rough > 2 && fine > rough);
    find_action(&w, "Change Class")->trigger();  // C: accepts the SAM mask
    CHECK(wait_until([&] { return canvas->human().size() == n0 + 1; }, 2000));
    CHECK(static_cast<int>(canvas->human().back().pts.size()) == rough);  // the level shown is what's saved
    detail->setValue(3);
    CHECK(!canvas->human().empty() && canvas->human().back().source == kSourceSam);

    // ---- SAM Region: draw a region (G), SAM runs on its box, result stays inside, Enter accepts ----
    const size_t before_region = canvas->human().size();
    const int requests = ready.count();
    find_action(&w, "SAM Region")->trigger();
    CHECK(canvas->sam_region_mode());
    const double side = std::min(sz.width(), sz.height());
    const QRectF region(sz.width() / 2.0 - side * 0.2, side * 0.3, side * 0.4, side * 0.4);  // image px
    for (QPointF p : {region.topLeft(), region.topRight(), region.bottomRight(), region.bottomLeft()}) {
      QTest::mouseClick(canvas->viewport(), Qt::LeftButton, {}, canvas->mapFromScene(p));
    }
    QTest::keyClick(canvas, Qt::Key_Return);  // closes the region and runs SAM
    CHECK(!canvas->sam_region_mode());
    CHECK(!find_action(&w, "SAM Region")->isChecked());
    CHECK(canvas->is_sam_pending());
    CHECK(wait_until([&] { return ready.count() > requests; }, 60000));
    QTest::qWait(100);
    w.grab().save(shots + "/ui_sam_region.png");
    std::printf("SAM region: %s\n", qPrintable(w.statusBar()->currentMessage()));
    QTest::keyClick(canvas, Qt::Key_Return);  // accept
    const size_t added = canvas->human().size() - before_region;
    std::printf("SAM region added %zu polygon(s)\n", added);
    if (added > 0) {
      const auto [sx, sy] = canvas->scale_xy();
      for (size_t i = before_region; i < canvas->human().size(); ++i) {
        for (const auto& p : canvas->human()[i].pts) {
          CHECK(region.adjusted(-8, -8, 8, 8).contains(QPointF(p.x * sx, p.y * sy)));  // within the outline tolerance
        }
      }
      canvas->undo_stack()->undo();  // one step removes them all
      CHECK(canvas->human().size() == before_region);
    }

    // ---- To SAM: a polygon becomes the SAM preview; Esc keeps it, a + click and Enter replace it ----
    find_action(&w, "Select")->trigger();
    const Polygon seed = canvas->human().back();  // the SAM polygon accepted above, under `click`
    const size_t before_to_sam = canvas->human().size();
    canvas->select_uids({seed.uid});
    find_action(&w, "To SAM")->trigger();
    CHECK(canvas->to_sam_mode() && canvas->is_sam_pending());
    QTest::keyClick(canvas, Qt::Key_Escape);
    CHECK(!canvas->to_sam_mode() && canvas->human().size() == before_to_sam);
    canvas->select_uids({seed.uid});
    find_action(&w, "To SAM")->trigger();
    const int to_sam_requests = ready.count();
    QTest::mouseClick(canvas->viewport(), Qt::LeftButton, {}, click);
    CHECK(wait_until([&] { return ready.count() > to_sam_requests; }, 60000));
    QTest::qWait(100);
    w.grab().save(shots + "/ui_to_sam.png");
    std::printf("To SAM: %s\n", qPrintable(w.statusBar()->currentMessage()));
    QTest::keyClick(canvas, Qt::Key_Return);  // replace
    CHECK(!canvas->to_sam_mode());
    const auto& after_to_sam = canvas->human();
    CHECK(std::none_of(after_to_sam.begin(), after_to_sam.end(), [&](const Polygon& p) { return p.uid == seed.uid; }));
    CHECK(after_to_sam.size() >= before_to_sam && after_to_sam.back().cls == seed.cls);
    canvas->undo_stack()->undo();  // one step brings the original back
    CHECK(canvas->human().size() == before_to_sam && canvas->human().back().uid == seed.uid);
    find_action(&w, "Select")->trigger();
  } else {
    std::printf("SAM model not installed; skipping the SAM steps\n");
  }
  // ---- Update Weathering on the current frame: the lowest level, the unlabeled area included, becomes the
  // chosen severity; other classes are left alone ----
  {
    const auto is_weather_cls = [](int c) { return c == 14 || c == 15 || c == 16; };  // Weather-H / M / No
    const auto count_cls = [&](auto pred) {
      return std::count_if(canvas->human().begin(), canvas->human().end(), [&](const Polygon& p) { return pred(p.cls); });
    };
    const size_t before = canvas->human().size();
    const auto n_weather = count_cls(is_weather_cls);
    const auto n_other0 = count_cls([](int c) { return c == 0; });
    QSettings app_settings(QSettings::IniFormat, QSettings::UserScope, kSettingsOrg, kSettingsApp);
    // The dismiss timer accepts the dialog with the remembered choice; a no-op leaves the undo stack alone
    const auto update_to = [&](int item) {
      const int index = canvas->undo_stack()->index();
      app_settings.setValue("weather_severity", item);
      find_action(&w, "Update Weathering")->trigger();
      CHECK(count_cls([](int c) { return c == 0; }) == n_other0);  // nothing became Alligator-H
      return canvas->undo_stack()->index() != index;
    };
    const auto undo_if = [&](bool changed) {
      if (changed) canvas->undo_stack()->undo();
      CHECK(canvas->human().size() == before && count_cls(is_weather_cls) == n_weather);
    };
    // Weather-L (item 3): no Weather-No survives (the lowest level is L)
    bool changed = update_to(3);
    CHECK(count_cls([](int c) { return c == 16; }) == 0);
    std::printf("Update Weathering → Weather-L: %lld → %lld weathering polygon(s)\n", static_cast<long long>(n_weather),
                static_cast<long long>(count_cls(is_weather_cls)));
    undo_if(changed);
    // Weather-H (item 0): every level caps at H, and the frame has weathering afterwards
    changed = update_to(0);
    CHECK(count_cls(is_weather_cls) > 0);
    CHECK(count_cls([](int c) { return c == 14; }) == count_cls(is_weather_cls));
    std::printf("Update Weathering → Weather-H: %lld → %lld weathering polygon(s)\n", static_cast<long long>(n_weather),
                static_cast<long long>(count_cls(is_weather_cls)));
    undo_if(changed);
  }
  // ---- Trackpad and mouse wheel: two-finger scroll pans, Ctrl (⌘) + scroll and pinch zoom, a mouse
  // wheel zooms ----
  {
    static const QPointingDevice trackpad(QStringLiteral("smoke trackpad"), 1001, QInputDevice::DeviceType::TouchPad,
                                          QPointingDevice::PointerType::Finger,
                                          QInputDevice::Capability::Position | QInputDevice::Capability::Scroll, 2, 0);
    canvas->fit();
    canvas->set_zoom(canvas->zoom() * 3);  // scrollable both ways
    const QPointF mid = canvas->viewport()->rect().center();
    auto wheel = [&](const QPointingDevice* dev, Qt::KeyboardModifiers mods) {
      QWheelEvent e(mid, canvas->viewport()->mapToGlobal(mid), QPoint(0, -60), QPoint(0, -120), Qt::NoButton, mods,
                    Qt::NoScrollPhase, false, Qt::MouseEventNotSynthesized, dev);
      QApplication::sendEvent(canvas->viewport(), &e);
    };
    const double z0 = canvas->zoom();
    const int v0 = canvas->verticalScrollBar()->value();
    wheel(&trackpad, Qt::NoModifier);
    CHECK(canvas->zoom() == z0 && canvas->verticalScrollBar()->value() > v0);  // panned down
    wheel(&trackpad, Qt::ControlModifier);
    CHECK(canvas->zoom() < z0);
    const double z1 = canvas->zoom();
    wheel(QPointingDevice::primaryPointingDevice(), Qt::NoModifier);
    CHECK(canvas->zoom() < z1);
    const double z2 = canvas->zoom();
    QNativeGestureEvent pinch(Qt::ZoomNativeGesture, &trackpad, 2, mid, mid, canvas->viewport()->mapToGlobal(mid), 0.5,
                              QPointF(), 1);
    QApplication::sendEvent(canvas->viewport(), &pinch);
    CHECK(std::abs(canvas->zoom() - z2 * 1.5) < 1e-6);
    canvas->fit();
  }

  // ---- Backspace removes the last point while drawing; on a Mac it also deletes the selection ----
  {
    w.activateWindow();  // menu shortcuts (Delete, and Backspace on a Mac) fire only in the active window
    CHECK(QTest::qWaitForWindowActive(&w));
    const size_t before = canvas->human().size();
    find_action(&w, "Add")->trigger();
    canvas->setFocus();
    const QSize isz = canvas->img_size();
    for (auto [fx, fy] : {std::pair{0.5, 0.5}, {0.65, 0.5}, {0.6, 0.65}, {0.9, 0.9}}) {
      QTest::mouseClick(canvas->viewport(), Qt::LeftButton, {},
                        canvas->mapFromScene(QPointF(isz.width() * fx, isz.width() * fy)));
    }
    QTest::keyClick(canvas, Qt::Key_Backspace);  // drops (0.9, 0.9)
    QTest::keyClick(canvas, Qt::Key_Return);
    CHECK(wait_until([&] { return canvas->human().size() == before + 1; }, 2000));
    CHECK(canvas->human().back().pts.size() == 3u);
    find_action(&w, "Select")->trigger();
    CHECK(wait_until(  // the polygon items are rebuilt after the commit
        [&] {
          canvas->select_uids({canvas->human().back().uid});
          return canvas->selected_uids().size() == 1;
        },
        2000));
#ifdef Q_OS_MACOS
    QTest::keyClick(canvas, Qt::Key_Backspace);
#else
    QTest::keyClick(canvas, Qt::Key_Delete);
#endif
    CHECK(wait_until([&] { return canvas->human().size() == before; }, 2000));
  }
  const size_t n1 = canvas->human().size();

  // ---- Add polygon with clicks + Enter, then undo / redo ----
  find_action(&w, "Add")->trigger();
  const QSize sz = canvas->img_size();
  for (auto [fx, fy] : {std::pair{0.2, 0.2}, {0.35, 0.2}, {0.3, 0.35}}) {
    QTest::mouseClick(canvas->viewport(), Qt::LeftButton, {},
                      canvas->mapFromScene(QPointF(sz.width() * fx, sz.width() * fy)));
  }
  QTest::keyClick(canvas, Qt::Key_Return);
  CHECK(wait_until([&] { return canvas->human().size() == n1 + 1; }, 2000));
  CHECK(canvas->human().back().source == kSourceAdded);
  find_action(&w, "Undo")->trigger();
  CHECK(wait_until([&] { return canvas->human().size() == n1; }, 2000));
  find_action(&w, "Redo")->trigger();
  CHECK(wait_until([&] { return canvas->human().size() == n1 + 1; }, 2000));
  find_action(&w, "Select")->trigger();

  // ---- User column: signed in at startup as "smoke"; switch to "Mary" and change a polygon ----
  CHECK(sign_ins == 1);
  CHECK(canvas->human().back().user == "smoke");
  QTableWidget* table = nullptr;
  for (QTableWidget* t : w.findChildren<QTableWidget*>()) {
    if (t->columnCount() == 7 && t->horizontalHeaderItem(2)->text() == u"User") table = t;
  }
  CHECK(table != nullptr);
  auto user_cell = [&](int row) { return table && row < table->rowCount() ? table->item(row, 2)->text() : QString(); };
  QTest::qWait(300);
  CHECK(user_cell(table->rowCount() - 1) == "smok");  // first 4 letters
  CHECK(user_cell(0) == "AI");                         // untouched AI polygon
  // The derived Weather-L is not listed in the quantities panel
  bool weather_l_row = false;
  for (QTableWidget* t : w.findChildren<QTableWidget*>()) {
    if (t->columnCount() == 4) {
      for (int r = 0; r < t->rowCount(); ++r) weather_l_row |= t->item(r, 0)->text() == u"Weather-L";
    }
  }
  CHECK(!weather_l_row);
  sign_in_as = "Mary";
  find_action(&w, "Switch User")->trigger();
  CHECK(sign_ins == 2);
  canvas->select_uids({canvas->human().back().uid});
  canvas->set_class_selected(8);  // a change by Mary
  CHECK(wait_until([&] { return user_cell(table->rowCount() - 1) == "Mary"; }, 2000));
  CHECK(canvas->human().back().user == "Mary");
  CHECK(user_cell(0) == "AI");
  w.grab().save(shots + "/ui_user_column.png");

  // ---- AI vs Human split view ----
  find_action(&w, "AI vs Human")->trigger();
  QTest::qWait(300);
  CHECK(canvas->mode() == DisplayMode::Both);
  w.grab().save(shots + "/ui_ai_vs_human.png");
  find_action(&w, "Human only")->trigger();

  // ---- Mark reviewed & next: status file written ----
  const QString status_path = copy + "/review_status.json";
  find_action(&w, "✔ Mark Reviewed")->trigger();
  QTest::qWait(300);
  const QJsonObject frames = read_json(status_path).value("frames").toObject();
  CHECK(frames.size() == 1);
  if (!frames.isEmpty()) {
    const QJsonObject st = frames.begin().value().toObject();
    CHECK(st.value("status").toString() == kReviewed);
    CHECK(st.value("reviewer").toString() == "Mary");  // switched user reviews the frame
    CHECK(st.value("users").toArray().last().toString() == "Mary");
    const QJsonObject edits = st.value("edits").toObject();
    CHECK(edits.value("added").toInt() == (sam_installed ? 2 : 1));
    const QJsonArray sources = st.value("sources").toArray();
    CHECK(sources.last().toString() == kSourceAdded);
    if (sam_installed) CHECK(sources.at(sources.size() - 2).toString() == kSourceSam);
  }

  // ---- exports + QA dialog ----
  find_action(&w, "Export Reviewed Results")->trigger();
  CHECK(QFileInfo::exists(copy + "/predict_reviewed.csv"));
  CHECK(!QFileInfo::exists(copy + "/predict_reviewed.json"));
  find_action(&w, "QA Summary")->trigger();
  CHECK(QFileInfo::exists(shots + "/ui_qa.png"));

  // ---- Review > Filter by Distress: only frames whose current labels hold the class ----
  {
    const Session* s = w.session();
    const int n = static_cast<int>(s->frames.size());
    QMap<int, QSet<int>> frames_with;  // class -> frame indexes
    for (int i = 0; i < n; ++i) {
      for (const Polygon& p : s->human_polygons(*s->frames[i])) frames_with[p.cls].insert(i);
    }
    int cls = -1;  // rarest class that some frame has, so the filter visibly narrows the list
    for (auto it = frames_with.begin(); it != frames_with.end(); ++it) {
      if (cls < 0 || it.value().size() < frames_with[cls].size()) cls = it.key();
    }
    CHECK(cls >= 0);
    FrameList* fl = w.findChild<FrameList*>();
    QListWidget* list = fl->findChild<QListWidget*>();
    const auto listed = [&] {
      QSet<int> ids;
      for (int r = 0; r < list->count(); ++r) {
        const QVariant d = list->item(r)->data(Qt::UserRole);
        if (d.isValid()) ids.insert(d.toInt());
      }
      return ids;
    };
    prepare_dialog = [cls, &shots](QDialog* d) {
      if (!qobject_cast<DistressFilterDialog*>(d)) return;
      for (QCheckBox* b : d->findChildren<QCheckBox*>()) b->setChecked(b->toolTip() == class_get(cls).name);
      d->grab().save(shots + "/ui_distress_dialog.png");
    };
    find_action(&w, "Filter by Distress")->trigger();
    prepare_dialog = nullptr;
    CHECK(fl->class_filter() == QSet<int>{cls});
    CHECK(listed() == frames_with[cls]);
    std::printf("distress filter %s: %lld of %d frame(s)\n", qPrintable(class_get(cls).name),
                static_cast<long long>(listed().size()), n);
    w.grab().save(shots + "/ui_distress_filter.png");
    find_action(&w, "Clear Distress Filter")->trigger();
    CHECK(fl->class_filter().isEmpty() && listed().size() == n);
  }

  // ---- Status bar shows the comment of the flagged frame on screen ----
  {
    QLabel* flag = w.findChild<QLabel*>("sb_flag");
    CHECK(flag != nullptr);
    CHECK(!flag->isVisible());
    const QString comment = QStringLiteral("unsure if L-T-M or L-T-H");
    bool flagged = true;
    prepare_dialog = [&](QDialog* d) {
      if (!qobject_cast<FlagDialog*>(d)) return;
      d->findChild<QLineEdit*>()->setText(comment);
      d->findChild<QCheckBox*>()->setChecked(flagged);
    };
    find_action(&w, "⚑ Flag")->trigger();
    CHECK(flag->isVisible() && flag->text().contains(comment));
    CHECK(flag->toolTip().contains("Flagged by Mary"));
    QTest::qWait(100);  // let the status bar lay the label out
    CHECK(flag->width() >= flag->sizeHint().width());  // the comment is not clipped
    w.grab().save(shots + "/ui_flag_comment.png");
    find_action(&w, "Next")->trigger();
    CHECK(wait_until([&] { return !flag->isVisible(); }, 5000));
    find_action(&w, "◀ Prev")->trigger();
    CHECK(wait_until([&] { return flag->isVisible() && flag->text().contains(comment); }, 5000));
    flagged = false;  // unflag: the label goes away
    find_action(&w, "⚑ Flag")->trigger();
    CHECK(!flag->isVisible());
    prepare_dialog = nullptr;
  }

  // ---- Range edits write review_status.json once per operation (not once per frame) ----
  {
    const ResultsDir& results = *w.session()->results[0];
    const auto entries = [&] { return read_json(status_path).value("frames").toObject(); };
    // Paste to Next N Frames: copy one polygon, paste into the next 9 frames
    Polygon p;
    p.cls = 8;
    p.pts = {{0.4, 0.4}, {0.5, 0.4}, {0.5, 0.5}};
    canvas->add_polygons({p}, QStringLiteral("smoke"));
    QTest::qWait(100);  // selection is applied on the deferred rebuild
    find_action(&w, "Copy")->trigger();
    find_action(&w, "Save")->trigger();  // the current frame's own save is not part of the range write
    int writes = results.status_writes();
    prepare_dialog = [](QDialog* d) {
      if (auto* in = qobject_cast<QInputDialog*>(d)) in->setIntValue(9);
    };
    find_action(&w, "Paste to Next N Frames")->trigger();
    int pasted = 0;
    for (const auto& [stem, st] : entries().toVariantMap().asKeyValueRange()) {
      pasted += st.toMap().value("sources").toList().contains(kSourcePasted);
    }
    std::printf("paste to next 9 frames: %d frame(s) with pasted polygons, %d status write(s)\n", pasted,
                results.status_writes() - writes);
    CHECK(pasted == 9);
    CHECK(results.status_writes() - writes == 1);
    // Frame-range operations on frames 12-21 (current frame excluded)
    prepare_dialog = [](QDialog* d) {
      const auto boxes = d->findChildren<QSpinBox*>();
      if (boxes.size() >= 2) boxes[0]->setValue(12), boxes[1]->setValue(21);
    };
    QSettings(QSettings::IniFormat, QSettings::UserScope, kSettingsOrg, kSettingsApp)
        .setValue("weather_severity", 1);  // Weather-M: fills frames without weathering
    for (const char* op : {"Update Weathering", "Patch Clean", "Alligator Clean", "Pothole Clean"}) {
      const QJsonObject before = entries();
      writes = results.status_writes();
      find_action(&w, op)->trigger();
      const int n = results.status_writes() - writes;
      const QJsonObject after = entries();
      int changed = 0;
      for (auto it = after.begin(); it != after.end(); ++it) changed += before.value(it.key()) != it.value();
      std::printf("%s on frames 12-21: %d frame(s) changed, %d status write(s)\n", op, changed, n);
      CHECK(n == (changed > 0 ? 1 : 0));
    }
    // Restore AI puts those frames back to the AI predictions and keeps their review state
    {
      const QJsonObject before = entries();
      writes = results.status_writes();
      find_action(&w, "Restore AI")->trigger();
      const QJsonObject after = entries();
      int restored = 0;
      bool clean = true, state_kept = true;
      for (auto it = after.begin(); it != after.end(); ++it) {
        const QJsonObject b = before.value(it.key()).toObject(), a = it.value().toObject();
        for (const char* k : {"status", "flagged", "comment"}) state_kept = state_kept && b.value(k) == a.value(k);
        if (b == a) continue;
        ++restored;
        const QJsonObject e = a.value("edits").toObject();
        for (const char* k : {"added", "deleted", "modified", "reclassified"}) clean = clean && e.value(k).toInt() == 0;
        for (const QJsonValue u : a.value("users").toArray()) clean = clean && u.toString().isEmpty();
        for (const QJsonValue s : a.value("sources").toArray()) clean = clean && s.toString() == kSourceAi;
      }
      std::printf("Restore AI on frames 12-21: %d frame(s) restored, %d status write(s)\n", restored,
                  results.status_writes() - writes);
      CHECK(restored > 0);
      CHECK(clean);
      CHECK(state_kept);
      CHECK(results.status_writes() - writes == 1);
      writes = results.status_writes();
      find_action(&w, "Restore AI")->trigger();  // nothing left to restore: nothing written
      CHECK(results.status_writes() == writes);
      CHECK(entries() == after);
    }
    // Restore AI on the current frame (the dialog's default range) is one undoable step
    {
      prepare_dialog = nullptr;
      const size_t edited = canvas->human().size();  // includes the "smoke" polygon added above
      find_action(&w, "Restore AI")->trigger();
      bool is_ai = canvas->human().size() == canvas->ai().size();
      for (size_t i = 0; is_ai && i < canvas->human().size(); ++i) {
        const Polygon &h = canvas->human()[i], &a = canvas->ai()[i];
        is_ai = h.cls == a.cls && h.pts == a.pts && h.user.isEmpty() && h.source == kSourceAi;
      }
      CHECK(canvas->human().size() < edited);
      CHECK(is_ai);
      canvas->undo_stack()->undo();
      CHECK(canvas->human().size() == edited);
      canvas->undo_stack()->redo();  // leave the frame restored
      CHECK(canvas->human().size() == canvas->ai().size());
    }
    // Merge: two overlapping polygons of one class become one; a third of another class is left alone
    {
      const auto box = [](double x0, double y0, double x1, double y1, int cls) {
        Polygon p;
        p.cls = cls;
        p.source = kSourceAdded;
        p.pts = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
        return p;
      };
      const Polygon a = box(0.30, 0.30, 0.40, 0.40, 2), b = box(0.35, 0.35, 0.45, 0.45, 2),
                    c = box(0.32, 0.32, 0.38, 0.38, 3);
      QAction* merge = find_action(&w, "Merge");
      canvas->add_polygons({a, b, c}, QStringLiteral("merge smoke"));
      QTest::qWait(100);
      const size_t before = canvas->human().size();
      canvas->select_uids({a.uid});
      CHECK(!merge->isEnabled());  // needs two or more
      canvas->select_uids({a.uid, b.uid, c.uid});
      CHECK(merge->isEnabled());
      merge->trigger();
      QTest::qWait(100);
      CHECK(canvas->human().size() == before - 1);
      const QSet<qint64> sel = canvas->selected_uids();
      CHECK(sel.size() == 1 && !sel.contains(a.uid) && !sel.contains(b.uid));
      bool c_kept = false;
      for (const auto& p : canvas->human()) c_kept = c_kept || (p.uid == c.uid && p.pts == c.pts);
      CHECK(c_kept);
      w.grab().save(shots + "/ui_merge.png");
      canvas->undo_stack()->undo();
      QTest::qWait(100);
      CHECK(canvas->human().size() == before);
      canvas->undo_stack()->undo();  // remove the three test polygons
      QTest::qWait(100);
    }
    // Hide Selected: a large polygon is hidden (view only) so the one under it can be selected
    {
      Polygon big, small;
      big.cls = class_id_by_name("Weather-M");
      big.source = small.source = kSourceAdded;
      big.pts = {{0.20, 0.20}, {0.60, 0.20}, {0.60, 0.60}, {0.20, 0.60}};
      small.cls = 2;
      small.pts = {{0.35, 0.35}, {0.45, 0.35}, {0.45, 0.45}, {0.35, 0.45}};
      canvas->add_polygons({big, small}, QStringLiteral("hide smoke"));
      QTest::qWait(100);
      const size_t before = canvas->human().size();
      QAction* hide = find_action(&w, "Hide Selected");
      QAction* show = find_action(&w, "Show Hidden");
      canvas->select_uids({big.uid});
      CHECK(hide->isEnabled() && !show->isEnabled());
      hide->trigger();
      QTest::qWait(100);
      CHECK(canvas->hidden_uids() == QSet<qint64>{big.uid});
      CHECK(canvas->human().size() == before);  // still in the labels
      CHECK(canvas->selected_uids().isEmpty());
      CHECK(show->isEnabled());
      bool greyed = false;
      for (QTableWidget* t : w.findChildren<QTableWidget*>()) {
        for (int r = 0; r < t->rowCount(); ++r) {
          if (t->item(r, 3) && t->item(r, 3)->text().endsWith("(hidden)")) greyed = true;
        }
      }
      CHECK(greyed);
      find_action(&w, "Select All")->trigger();
      CHECK(!canvas->selected_uids().contains(big.uid) && canvas->selected_uids().contains(small.uid));
      w.grab().save(shots + "/ui_hide_selected.png");
      show->trigger();
      QTest::qWait(100);
      CHECK(canvas->hidden_uids().isEmpty());
      CHECK(canvas->selected_uids() == QSet<qint64>{big.uid});
      canvas->set_uid_hidden(big.uid, true);  // per frame: cleared by moving to another frame
      CHECK(canvas->hidden_uids().size() == 1);
      canvas->undo_stack()->undo();  // remove the two test polygons: the hidden uid goes too
      QTest::qWait(100);
      CHECK(canvas->human().size() == before - 2);
      CHECK(canvas->hidden_uids().isEmpty());
      CHECK(!show->isEnabled());
      // per frame: hiding is not an edit, and moving to another frame forgets it
      if (!canvas->human().empty()) {
        canvas->select_uids({canvas->human().front().uid});
        hide->trigger();
        CHECK(canvas->hidden_uids().size() == 1);
        find_action(&w, "Next")->trigger();
        QTest::qWait(200);
        find_action(&w, "◀ Prev")->trigger();
        QTest::qWait(200);
        CHECK(canvas->hidden_uids().isEmpty());
      }
    }
    prepare_dialog = nullptr;
  }

  w.close();
  if (argc > 1) {  // keep the reviewed folder for cross-checks with the Python app
    QDir(shots + "/Results_reviewed").removeRecursively();
    QDirIterator out(copy, QDir::Files, QDirIterator::Subdirectories);
    while (out.hasNext()) {
      const QString src = out.next();
      const QString dst = shots + "/Results_reviewed/" + QDir(copy).relativeFilePath(src);
      QDir().mkpath(QFileInfo(dst).absolutePath());
      QFile::copy(src, dst);
    }
  }
  std::printf("%s (%d failure(s)); screenshots in %s\n", failures ? "FAILED" : "PASSED", failures, qPrintable(shots));
  return failures ? 1 : 0;
}
