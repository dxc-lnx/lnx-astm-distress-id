#include "ui/canvas.h"

#include "core/patch_clean.h"
#include "core/qa.h"
#include "core/quantities.h"
#include "ui/polygon_item.h"

#include <QCursor>
#include <QGraphicsPathItem>
#include <QGraphicsPixmapItem>
#include <QGraphicsRectItem>
#include <QGraphicsScene>
#include <QGraphicsSimpleTextItem>
#include <QImage>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QNativeGestureEvent>
#include <QPointingDevice>
#include <QPen>
#include <QScrollBar>
#include <QTimer>
#include <QUndoCommand>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <utility>

namespace dr {

namespace {

constexpr double kZoomMin = 0.05, kZoomMax = 32.0;
constexpr double kZoomStep = 1.25;

bool is_draw_tool(Tool t) { return t == Tool::Add || t == Tool::Sam || t == Tool::Erase || t == Tool::Distance; }  // clicks draw, not select

Polygons copy_polys(const Polygons& polys) {
  Polygons out;
  out.reserve(polys.size());
  for (const auto& p : polys) out.push_back(p.copy(true));
  return out;
}

double seg_dist(const QPointF& p, const QPointF& a, const QPointF& b) {
  const double dx = b.x() - a.x(), dy = b.y() - a.y();
  const double l2 = dx * dx + dy * dy;
  const double t = l2 == 0 ? 0.0 : std::clamp(((p.x() - a.x()) * dx + (p.y() - a.y()) * dy) / l2, 0.0, 1.0);
  return std::hypot(p.x() - a.x() - t * dx, p.y() - a.y() - t * dy);
}

// Screen-size marker: a disc with + (include) or − (exclude).
QPainterPath dot_path(bool include) {
  QPainterPath path;
  path.addEllipse(QPointF(0, 0), 7, 7);
  path.moveTo(-4, 0);
  path.lineTo(4, 0);
  if (include) {
    path.moveTo(0, -4);
    path.lineTo(0, 4);
  }
  return path;
}

class SnapshotCommand : public QUndoCommand {
 public:
  SnapshotCommand(Canvas* canvas, Polygons before, Polygons after, const QString& text)
      : QUndoCommand(text), canvas_(canvas), before_(std::move(before)), after_(std::move(after)) {}
  void redo() override {
    if (first_) {  // the edit is already applied when the command is pushed
      first_ = false;
      return;
    }
    canvas_->restore(after_);
  }
  void undo() override { canvas_->restore(before_); }

 private:
  Canvas* canvas_;
  Polygons before_, after_;
  bool first_ = true;
};

}  // namespace

QString mode_key(DisplayMode m) {
  switch (m) {
    case DisplayMode::Ai: return QStringLiteral("ai");
    case DisplayMode::Both: return QStringLiteral("both");
    case DisplayMode::Human: return QStringLiteral("human");
  }
  return QStringLiteral("human");
}

DisplayMode mode_from_key(const QString& key) {
  if (key == u"ai") return DisplayMode::Ai;
  if (key == u"both") return DisplayMode::Both;
  return DisplayMode::Human;
}

Canvas::Canvas(QWidget* parent) : QGraphicsView(parent), undo_stack_(new QUndoStack(this)) {
  setScene(new QGraphicsScene(this));
  setRenderHints(QPainter::Antialiasing | QPainter::SmoothPixmapTransform);
  setTransformationAnchor(AnchorUnderMouse);
  setResizeAnchor(AnchorViewCenter);
  setViewportUpdateMode(FullViewportUpdate);
  setMouseTracking(true);
  setBackgroundBrush(QColor(40, 40, 40));
  setDragMode(RubberBandDrag);
  connect(scene(), &QGraphicsScene::selectionChanged, this, &Canvas::on_scene_selection_changed);
  // Debounce so a burst of edits recomputes the side panel once
  changed_timer_ = new QTimer(this);
  changed_timer_->setSingleShot(true);
  changed_timer_->setInterval(120);
  connect(changed_timer_, &QTimer::timeout, this, &Canvas::changed);
}

Canvas::~Canvas() {
  // The scene is a child and is destroyed after this object: deleting a selected item then emits
  // selectionChanged, which must not reach this half-destroyed canvas or the main window's handlers.
  disconnect(scene(), nullptr, this, nullptr);
  blockSignals(true);
  items_.clear();
  ai_items_.clear();
}

// ---- loading ------------------------------------------------------------------------------------

void Canvas::load(const QString& image_path, const NormScaleFn& scale_fn, Polygons ai, Polygons human, bool keep_view,
                  const QPixmap* pixmap) {
  const QTransform old_transform = transform();
  const QPointF old_center = mapToScene(viewport()->rect().center());
  cancel_draft();
  const bool had_hidden = !hidden_uids_.isEmpty();
  hidden_uids_.clear();  // per frame
  // Forget item pointers before clear(): clear() emits selectionChanged, and the handlers must not
  // touch items that are being destroyed.
  items_.clear();
  ai_items_.clear();
  rebuilding_ = true;
  scene()->clear();
  rebuilding_ = false;
  draft_item_ = nullptr;
  ghost_ = nullptr;
  sam_items_.clear();
  sam_preview_ = nullptr;
  sam_outline_ = nullptr;
  sam_points_.clear();
  sam_polys_.clear();
  sam_cands_.clear();
  region_item_ = nullptr;
  region_draft_.clear();
  sam_region_.reset();
  to_sam_.reset();
  to_sam_clicks_.clear();
  distance_item_ = nullptr;
  distance_label_ = nullptr;
  distance_a_.reset();
  distance_b_.reset();
  if (region_mode_) {
    region_mode_ = false;
    emit sam_region_mode_changed(false);
  }

  QPixmap pix = pixmap ? *pixmap : QPixmap(image_path);
  if (pix.isNull()) {
    emit message(QStringLiteral("Could not load image: %1").arg(image_path));
    pix = QPixmap(640, 640);
    pix.fill(Qt::black);
  }
  img_size_ = pix.size();
  scale_xy_ = scale_fn(pix.width(), pix.height());
  pixmap_item_ = new QGraphicsPixmapItem(pix);
  pixmap_item_->setZValue(-10);
  scene()->addItem(pixmap_item_);
  // Some margin so polygons at the edge can be grabbed
  scene()->setSceneRect(QRectF(pix.rect()).adjusted(-200, -200, 200, 200));
  ai_ = std::move(ai);
  human_ = std::move(human);
  snapshot_ = copy_polys(human_);
  undo_stack_->clear();
  rebuild();
  if (had_hidden) emit hidden_changed();
  if (keep_view && !old_transform.isIdentity()) {
    setTransform(old_transform);
    centerOn(old_center);
    update_smoothing();
    emit zoom_changed(zoom());
  } else {
    fit();
  }
}

QPixmap Canvas::pixmap() const { return pixmap_item_ ? pixmap_item_->pixmap() : QPixmap(); }

// ---- rendering -------------------------------------------------------------------------------------

void Canvas::clear_polygon_items() {
  for (PolygonItem* item : std::as_const(items_)) {
    scene()->removeItem(item);
    delete item;
  }
  for (PolygonItem* item : std::as_const(ai_items_)) {
    scene()->removeItem(item);
    delete item;
  }
  items_.clear();
  ai_items_.clear();
}

// MODE_AI:    AI polygons, read only. If compare_human_ is set (the left pane of the AI vs Human
//             split view), AI polygons the reviewer deleted are marked red.
// MODE_BOTH:  the right pane of the split view: reviewed polygons, editable, outlined by edit
//             status (green = added, orange = edited/reclassified).
// MODE_HUMAN: reviewed polygons, editable.
void Canvas::rebuild() {
  const QSet<qint64> selected = selected_uids();
  rebuilding_ = true;
  clear_polygon_items();
  if (mode_ == DisplayMode::Ai) {
    QSet<int> deleted;
    if (compare_human_) {
      for (int i : edit_status(ai_, *compare_human_).deleted) deleted.insert(i);
    }
    for (int i = 0; i < static_cast<int>(ai_.size()); ++i) {
      const Polygon& p = ai_[i];
      if (hidden_classes_.contains(p.cls)) continue;
      auto* item = new PolygonItem(this, p, scale_xy_, deleted.contains(i) ? PolyStyle::AiDeleted : PolyStyle::Ai, false,
                                   fill_alpha_, show_labels_);
      item->setZValue(1);
      scene()->addItem(item);
      ai_items_[p.uid] = item;
    }
  } else {
    QHash<qint64, EditStatus> status;
    if (mode_ == DisplayMode::Both) status = edit_status(ai_, human_).status;
    if (!hidden_uids_.isEmpty()) {  // forget polygons that no longer exist (deleted, merged, undone)
      QSet<qint64> live;
      for (const Polygon& p : human_) live.insert(p.uid);
      const qsizetype n = hidden_uids_.size();
      hidden_uids_.intersect(live);
      if (hidden_uids_.size() != n) QTimer::singleShot(0, this, [this] { emit hidden_changed(); });
    }
    for (const Polygon& p : human_) {
      if (hidden_classes_.contains(p.cls) || hidden_uids_.contains(p.uid)) continue;
      const EditStatus s = status.value(p.uid, EditStatus::Unchanged);
      const PolyStyle style = s == EditStatus::Added                                          ? PolyStyle::Added
                              : (s == EditStatus::Modified || s == EditStatus::Reclassified) ? PolyStyle::Edited
                                                                                              : PolyStyle::Human;
      auto* item = new PolygonItem(this, p, scale_xy_, style, true, fill_alpha_, show_labels_);
      item->setZValue(2);
      item->setFlag(QGraphicsItem::ItemIsMovable, tool_ == Tool::Edit);
      scene()->addItem(item);
      items_[p.uid] = item;
      if (to_sam_ && p.uid == to_sam_->uid) {
        item->setVisible(false);  // shown as the To SAM preview instead
      } else if (selected.contains(p.uid)) {
        item->setSelected(true);
      }
    }
  }
  if (!show_polygons_) {
    scene()->clearSelection();
    for (PolygonItem* item : std::as_const(items_)) item->setVisible(false);
    for (PolygonItem* item : std::as_const(ai_items_)) item->setVisible(false);
  }
  rebuilding_ = false;
  on_scene_selection_changed();
}

void Canvas::set_compare_human(const Polygons* human) {
  compare_human_ = human;
  rebuild();
}

// ---- mirrored cursor (split view) --------------------------------------------------------------------

void Canvas::show_ghost_cursor(double x, double y) {
  if (!pixmap_item_) return;
  if (!ghost_) {
    QPainterPath path;
    for (auto [dx, dy] : {std::pair{-12, 0}, {12, 0}, {0, -12}, {0, 12}}) {
      path.moveTo(0, 0);
      path.lineTo(dx, dy);
    }
    ghost_ = new QGraphicsPathItem(path);
    QPen pen(QColor(0, 230, 255), 2);
    pen.setCosmetic(true);
    ghost_->setPen(pen);
    ghost_->setFlag(QGraphicsItem::ItemIgnoresTransformations);
    ghost_->setAcceptedMouseButtons(Qt::NoButton);
    ghost_->setZValue(50);
    scene()->addItem(ghost_);
  }
  ghost_->setPos(x, y);
  ghost_->setVisible(true);
}

void Canvas::hide_ghost_cursor() {
  if (ghost_) ghost_->setVisible(false);
}

void Canvas::leaveEvent(QEvent* event) {
  emit cursor_left();
  QGraphicsView::leaveEvent(event);
}

// ---- modes / tools ----------------------------------------------------------------------------------

void Canvas::set_mode(DisplayMode mode) {
  mode_ = mode;
  cancel_draft();
  cancel_sam();
  if (mode == DisplayMode::Ai && tool_ != Tool::Select && tool_ != Tool::Distance) {  // Distance is read-only
    tool_ = Tool::Select;
    setDragMode(RubberBandDrag);
  }
  apply_tool_cursor();
  rebuild();
}

bool Canvas::set_tool(Tool tool) {
  if (mode_ == DisplayMode::Ai && tool != Tool::Select && tool != Tool::Distance) {
    emit message(QStringLiteral("AI view is read-only. Switch to Human (F3) or AI vs Human (F2, right pane) to edit."));
    return false;
  }
  cancel_draft();
  cancel_sam();
  clear_distance();
  tool_ = tool;
  setDragMode(is_draw_tool(tool) ? NoDrag : RubberBandDrag);
  for (PolygonItem* item : std::as_const(items_)) {
    item->setFlag(QGraphicsItem::ItemIsMovable, tool == Tool::Edit);
    item->show_handles(item->isSelected() && handles_enabled());
  }
  apply_tool_cursor();
  return true;
}

void Canvas::apply_tool_cursor() { viewport()->setCursor(is_draw_tool(tool_) ? Qt::CrossCursor : Qt::ArrowCursor); }

void Canvas::set_fill_alpha(int alpha) {
  fill_alpha_ = alpha;
  rebuild();
}

void Canvas::set_show_labels(bool show) {
  show_labels_ = show;
  rebuild();
}

void Canvas::set_clear_weather(bool clear) {
  clear_weather_ = clear;
  rebuild();
}

void Canvas::set_polygons_visible(bool visible) {
  if (visible == show_polygons_) return;
  show_polygons_ = visible;
  rebuild();
  emit polygons_visibility_changed(visible);
}

void Canvas::set_hidden_classes(const QSet<int>& hidden) {
  hidden_classes_ = hidden;
  rebuild();
}

int Canvas::hide_selected() {
  const QSet<qint64> uids = selected_uids();
  if (uids.isEmpty()) return 0;
  hidden_uids_.unite(uids);
  scene()->clearSelection();
  rebuild();
  emit hidden_changed();
  return static_cast<int>(uids.size());
}

int Canvas::show_hidden() {
  const QSet<qint64> uids = std::exchange(hidden_uids_, {});
  if (uids.isEmpty()) return 0;
  rebuild();
  select_uids(uids);
  emit hidden_changed();
  return static_cast<int>(uids.size());
}

void Canvas::set_uid_hidden(qint64 uid, bool hidden) {
  if (hidden == hidden_uids_.contains(uid)) return;
  if (hidden) {
    hidden_uids_.insert(uid);
  } else {
    hidden_uids_.remove(uid);
  }
  rebuild();
  if (!hidden) select_uids({uid});
  emit hidden_changed();
}

// ---- selection -----------------------------------------------------------------------------------------

QSet<qint64> Canvas::selected_uids() const {
  QSet<qint64> out;
  for (auto it = items_.begin(); it != items_.end(); ++it) {
    if (it.value()->isSelected()) out.insert(it.key());
  }
  return out;
}

Polygons Canvas::selected_polys() const {
  const QSet<qint64> uids = selected_uids();
  Polygons out;
  for (const auto& p : human_) {
    if (uids.contains(p.uid)) out.push_back(p);
  }
  return out;
}

void Canvas::select_uids(const QSet<qint64>& uids) {
  scene()->clearSelection();
  for (qint64 uid : uids) {
    if (PolygonItem* item = items_.value(uid)) item->setSelected(true);
  }
}

void Canvas::on_scene_selection_changed() {
  if (!rebuilding_) emit selection_changed();
}

void Canvas::center_on_uid(qint64 uid) {
  PolygonItem* item = items_.value(uid);
  if (!item) item = ai_items_.value(uid);
  if (item) centerOn(item->sceneBoundingRect().center());
}

// ---- edits (all go through commit) ------------------------------------------------------------------------

Polygon* Canvas::find_human(qint64 uid) {
  for (auto& p : human_) {
    if (p.uid == uid) return &p;
  }
  return nullptr;
}

void Canvas::commit(const QString& text, std::optional<QSet<qint64>> select, bool stamp_user) {
  if (!show_polygons_) set_polygons_visible(true);  // never edit invisibly: show the result of the edit
  // Whoever adds a polygon or changes its class/shape becomes its user
  QHash<qint64, const Polygon*> before;
  for (const auto& p : snapshot_) before.insert(p.uid, &p);
  for (auto& p : human_) {
    if (!stamp_user) break;  // Restore AI: the polygons are untouched AI again
    const Polygon* b = before.value(p.uid);
    if (!b || b->cls != p.cls || b->pts != p.pts) p.user = user_;
  }
  Polygons after = copy_polys(human_);
  undo_stack_->push(new SnapshotCommand(this, snapshot_, std::move(after), text));
  snapshot_ = copy_polys(human_);
  schedule_rebuild(std::move(select));
  changed_timer_->start();
}

void Canvas::restore(const Polygons& polys) {
  if (to_sam_) cancel_sam();  // undo/redo may remove or change the To SAM polygon
  human_ = copy_polys(polys);
  snapshot_ = copy_polys(polys);
  schedule_rebuild();
  changed_timer_->start();
}

void Canvas::schedule_rebuild(std::optional<QSet<qint64>> select) {
  // Deferred: edits are often committed from inside an item's own mouse handler, and destroying
  // that item mid-event is unsafe.
  pending_select_ = std::move(select);
  if (!rebuild_pending_) {
    rebuild_pending_ = true;
    QTimer::singleShot(0, this, &Canvas::do_scheduled_rebuild);
  }
}

void Canvas::do_scheduled_rebuild() {
  rebuild_pending_ = false;
  rebuild();
  if (pending_select_) {
    select_uids(*pending_select_);
    pending_select_.reset();
  }
}

void Canvas::commit_item_geometry(PolygonItem* item, const QString& text) {
  // keep the item where it is: bake the drag offset into the points
  if (Polygon* p = find_human(item->uid())) p->pts = item->normalized_points();
  commit(text);
}

void Canvas::commit_moved_items() {
  for (qint64 uid : selected_uids()) {
    if (Polygon* p = find_human(uid)) p->pts = items_.value(uid)->normalized_points();
  }
  commit(QStringLiteral("Move polygon"));
}

int Canvas::delete_selected() {
  const QSet<qint64> uids = selected_uids();
  if (uids.isEmpty()) return 0;
  human_.erase(std::remove_if(human_.begin(), human_.end(), [&](const Polygon& p) { return uids.contains(p.uid); }),
               human_.end());
  commit(QStringLiteral("Delete %1 polygon(s)").arg(uids.size()));
  return static_cast<int>(uids.size());
}

MergeResult Canvas::merge_selected() {
  const auto [sx, sy] = scale_xy_;
  const MergeResult res = merge_overlapping(human_, selected_uids(), sx, sy);
  if (res.changed()) commit(QStringLiteral("Merge %1 polygon(s)").arg(res.merged), res.new_uids);
  return res;
}

void Canvas::delete_uid(qint64 uid) {
  human_.erase(std::remove_if(human_.begin(), human_.end(), [&](const Polygon& p) { return p.uid == uid; }),
               human_.end());
  commit(QStringLiteral("Delete polygon"));
}

int Canvas::set_class_selected(int cls_id) {
  const QSet<qint64> uids = selected_uids();
  int n = 0;
  for (auto& p : human_) {
    if (uids.contains(p.uid)) {
      p.cls = cls_id;
      ++n;
    }
  }
  if (n) commit(QStringLiteral("Change class of %1 polygon(s)").arg(n));
  return n;
}

std::pair<int, int> Canvas::reduce_vertices_selected(double eps_px) {
  const QSet<qint64> uids = selected_uids();
  const auto [sx, sy] = scale_xy_;
  int before = 0, after = 0, n = 0;
  for (auto& p : human_) {
    if (!uids.contains(p.uid)) continue;
    Points pts = reduce_vertices(p.pts, sx, sy, eps_px);
    before += static_cast<int>(p.pts.size());
    after += static_cast<int>(pts.size());
    if (pts.size() < p.pts.size()) {
      p.pts = std::move(pts);
      ++n;
    }
  }
  if (n) commit(QStringLiteral("Reduce vertices of %1 polygon(s)").arg(n), uids);
  return {before, after};
}

void Canvas::add_polygons(Polygons polys, const QString& text) {
  QSet<qint64> uids;
  for (auto& p : polys) {
    uids.insert(p.uid);
    human_.push_back(std::move(p));
  }
  commit(text, uids);
}

void Canvas::replace_human(Polygons polys, const QString& text, bool stamp_user) {
  human_ = std::move(polys);
  commit(text, std::nullopt, stamp_user);
}

// ---- zoom ---------------------------------------------------------------------------------------------

void Canvas::set_zoom(double z, bool anchor_under_mouse) {
  z = std::clamp(z, kZoomMin, kZoomMax);
  const double factor = z / zoom();
  if (!anchor_under_mouse) setTransformationAnchor(AnchorViewCenter);
  scale(factor, factor);
  setTransformationAnchor(AnchorUnderMouse);
  update_smoothing();
  emit zoom_changed(zoom());
}

void Canvas::zoom_in() { set_zoom(zoom() * kZoomStep); }
void Canvas::zoom_out() { set_zoom(zoom() / kZoomStep); }
void Canvas::actual_size() { set_zoom(1.0); }

void Canvas::fit() {
  if (!pixmap_item_) return;
  resetTransform();
  fitInView(pixmap_item_, Qt::KeepAspectRatio);
  if (zoom() < kZoomMin) set_zoom(kZoomMin);
  update_smoothing();
  emit zoom_changed(zoom());
}

void Canvas::fit_width() {
  if (!pixmap_item_) return;
  const int vw = viewport()->width() - 4;
  resetTransform();
  set_zoom(static_cast<double>(vw) / std::max(1, img_size_.width()));
  centerOn(img_size_.width() / 2.0, 0);
}

void Canvas::update_smoothing() {
  // Smooth when shrinking; sharp pixels when zoomed in to trace cracks
  if (pixmap_item_) pixmap_item_->setTransformationMode(zoom() < 2.0 ? Qt::SmoothTransformation : Qt::FastTransformation);
}

void Canvas::wheelEvent(QWheelEvent* event) {
  if (event->modifiers() & Qt::ShiftModifier) {  // Shift+wheel scrolls horizontally
    QGraphicsView::wheelEvent(event);
    return;
  }
  // Trackpad (MacBook, precision touchpads): two-finger scroll pans like any other app, pinch zooms
  // (viewportEvent); Ctrl (⌘ on a Mac) + scroll zooms. A mouse wheel always zooms around the cursor.
  const bool touchpad = event->pointingDevice() &&
                        event->pointingDevice()->type() == QInputDevice::DeviceType::TouchPad;
  if (touchpad && !(event->modifiers() & Qt::ControlModifier)) {
    QGraphicsView::wheelEvent(event);
    return;
  }
  const int delta = event->angleDelta().y();
  if (delta == 0) return;
  set_zoom(zoom() * std::pow(kZoomStep, delta / 120.0), true);
}

bool Canvas::viewportEvent(QEvent* event) {
  if (event->type() == QEvent::NativeGesture) {
    auto* g = static_cast<QNativeGestureEvent*>(event);
    if (g->gestureType() == Qt::ZoomNativeGesture) {  // trackpad pinch
      set_zoom(zoom() * (1.0 + g->value()), true);
      return true;
    }
    if (g->gestureType() == Qt::SmartZoomNativeGesture) {  // two-finger double tap: fit
      fit();
      return true;
    }
  }
  return QGraphicsView::viewportEvent(event);
}

bool Canvas::event(QEvent* event) {
  // Backspace is also the Mac "Delete selected" shortcut; while a polygon, SAM points or a SAM
  // region are being drawn it removes the last point instead (keyPressEvent).
  if (event->type() == QEvent::ShortcutOverride) {
    auto* k = static_cast<QKeyEvent*>(event);
    if (k->key() == Qt::Key_Backspace && k->modifiers() == Qt::NoModifier &&
        (!draft_.empty() || region_mode_ || !sam_points_.empty())) {
      event->accept();
      return true;
    }
  }
  return QGraphicsView::event(event);
}

// ---- mouse / keyboard -----------------------------------------------------------------------------------

void Canvas::mousePressEvent(QMouseEvent* event) {
  if (event->button() == Qt::MiddleButton || (event->button() == Qt::LeftButton && space_down_)) {
    pan_start_ = event->position();
    viewport()->setCursor(Qt::ClosedHandCursor);
    event->accept();
    return;
  }
  if (handles_enabled() && event->button() == Qt::LeftButton && (event->modifiers() & Qt::ShiftModifier) &&
      insert_vertex_at(event->position())) {
    event->accept();
    return;
  }
  if (tool_ == Tool::Distance) {  // read-only, so in every mode
    if (event->button() == Qt::LeftButton) {
      const QPointF sp = clamp_to_image(mapToScene(event->position().toPoint()));
      if (!distance_a_ || distance_b_) {  // start a new measurement
        clear_distance();
        distance_a_ = sp;
        update_distance(sp);
      } else {
        distance_b_ = sp;
        update_distance(sp);
      }
    } else if (event->button() == Qt::RightButton) {
      clear_distance();
    }
    event->accept();
    return;
  }
  if (tool_ == Tool::Sam && mode_ != DisplayMode::Ai) {
    if (region_mode_) {
      if (event->button() == Qt::LeftButton) {
        add_region_point(mapToScene(event->position().toPoint()));
      } else if (event->button() == Qt::RightButton) {
        close_region();
      }
    } else if (event->button() == Qt::LeftButton || event->button() == Qt::RightButton) {
      add_sam_point(mapToScene(event->position().toPoint()), event->button() == Qt::LeftButton ? 1 : 0);
    }
    event->accept();
    return;
  }
  if ((tool_ == Tool::Add || tool_ == Tool::Erase) && mode_ != DisplayMode::Ai) {
    if (event->button() == Qt::LeftButton) {
      add_draft_point(mapToScene(event->position().toPoint()));
    } else if (event->button() == Qt::RightButton) {
      finish_draft();
    }
    event->accept();
    return;
  }
  QGraphicsView::mousePressEvent(event);
}

void Canvas::mouseMoveEvent(QMouseEvent* event) {
  if (pan_start_) {
    const QPointF d = event->position() - *pan_start_;
    pan_start_ = event->position();
    horizontalScrollBar()->setValue(horizontalScrollBar()->value() - static_cast<int>(d.x()));
    verticalScrollBar()->setValue(verticalScrollBar()->value() - static_cast<int>(d.y()));
    event->accept();
    return;
  }
  const QPointF sp = mapToScene(event->position().toPoint());
  last_scene_pos_ = sp;
  emit cursor_moved(sp.x(), sp.y());
  if (!draft_.empty()) update_draft(sp);
  if (region_mode_ && !region_draft_.empty()) update_region_item(&sp);
  if (tool_ == Tool::Distance && distance_a_ && !distance_b_) update_distance(clamp_to_image(sp));
  QGraphicsView::mouseMoveEvent(event);
}

void Canvas::mouseReleaseEvent(QMouseEvent* event) {
  if (pan_start_ && (event->button() == Qt::MiddleButton || event->button() == Qt::LeftButton)) {
    pan_start_.reset();
    viewport()->setCursor(space_down_ ? Qt::OpenHandCursor : (is_draw_tool(tool_) ? Qt::CrossCursor : Qt::ArrowCursor));
    event->accept();
    return;
  }
  QGraphicsView::mouseReleaseEvent(event);
}

void Canvas::mouseDoubleClickEvent(QMouseEvent* event) {
  if (tool_ == Tool::Sam && region_mode_ && !region_draft_.empty()) {
    close_region();
    event->accept();
    return;
  }
  if ((tool_ == Tool::Add || tool_ == Tool::Erase) && !draft_.empty()) {
    // the double-click's first press already added this point; don't add it twice
    finish_draft();
    event->accept();
    return;
  }
  QGraphicsView::mouseDoubleClickEvent(event);
}

void Canvas::keyPressEvent(QKeyEvent* event) {
  const int key = event->key();
  if (key == Qt::Key_Space && !event->isAutoRepeat()) {
    space_down_ = true;
    viewport()->setCursor(Qt::OpenHandCursor);
    return;
  }
  if (key == Qt::Key_Escape && distance_a_) {
    clear_distance();
    return;
  }
  if (region_mode_) {
    if (key == Qt::Key_Return || key == Qt::Key_Enter) {
      close_region();
      return;
    }
    if (key == Qt::Key_Escape) {
      cancel_sam();
      emit message(QStringLiteral("SAM region cancelled."));
      return;
    }
    if (key == Qt::Key_Backspace) {
      if (!region_draft_.empty()) region_draft_.pop_back();
      update_region_item(&last_scene_pos_);
      return;
    }
  }
  if (has_sam_prompt()) {
    if (key == Qt::Key_Return || key == Qt::Key_Enter) {
      accept_sam();
      return;
    }
    if (key == Qt::Key_Escape) {
      const bool to_sam = to_sam_.has_value();
      cancel_sam();
      emit message(to_sam ? QStringLiteral("To SAM cancelled – polygon unchanged.")
                          : QStringLiteral("SAM points and region cleared."));
      return;
    }
    if (key == Qt::Key_Backspace && !sam_points_.empty()) {
      sam_points_.pop_back();
      if (to_sam_) to_sam_clicks_.pop_back();
      sam_changed();
      return;
    }
  }
  if (!draft_.empty()) {
    if (key == Qt::Key_Return || key == Qt::Key_Enter) {
      finish_draft();
      return;
    }
    if (key == Qt::Key_Escape) {
      cancel_draft();
      return;
    }
    if (key == Qt::Key_Backspace) {
      draft_.pop_back();
      update_draft(last_scene_pos_);
      return;
    }
  }
  QGraphicsView::keyPressEvent(event);
}

void Canvas::keyReleaseEvent(QKeyEvent* event) {
  if (event->key() == Qt::Key_Space && !event->isAutoRepeat()) {
    space_down_ = false;
    apply_tool_cursor();
    return;
  }
  QGraphicsView::keyReleaseEvent(event);
}

void Canvas::focusOutEvent(QFocusEvent* event) {
  space_down_ = false;
  QGraphicsView::focusOutEvent(event);
}

cv::Point2d Canvas::last_cursor_norm() const {
  const QPoint local = viewport()->mapFromGlobal(QCursor::pos());
  const QPointF sp = viewport()->rect().contains(local) ? mapToScene(local) : mapToScene(viewport()->rect().center());
  return {sp.x() / scale_xy_.first, sp.y() / scale_xy_.second};
}

// Shift+click in Edit mode: insert a vertex on the nearest edge of a selected polygon, if that edge
// is within max_px screen pixels of the click.
bool Canvas::insert_vertex_at(const QPointF& view_pos, double max_px) {
  PolygonItem* best_item = nullptr;
  int best_i = -1;
  double best_d = 0;
  for (qint64 uid : selected_uids()) {
    PolygonItem* item = items_.value(uid);
    const QPolygonF poly = item->polygon();
    const int n = poly.size();
    for (int i = 0; i < n; ++i) {
      const QPointF a = mapFromScene(item->mapToScene(poly[i]));
      const QPointF b = mapFromScene(item->mapToScene(poly[(i + 1) % n]));
      const double d = seg_dist(view_pos, a, b);
      if (d <= max_px && (!best_item || d < best_d)) {
        best_item = item;
        best_i = i;
        best_d = d;
      }
    }
  }
  if (!best_item) return false;
  best_item->insert_vertex_after(best_i, best_item->mapFromScene(mapToScene(view_pos.toPoint())));
  return true;
}

// ---- Distance tool ---------------------------------------------------------------------------------------

namespace {

// "4.30 ft = 4 ft 3.600 in" for a length in image px
QString distance_text(double px) {
  const double ft = px / kPxPerFt;
  const double in = ft * 12.0;
  int whole_ft = static_cast<int>(std::floor(in / 12.0));
  double rest_in = std::round((in - whole_ft * 12.0) * 1000.0) / 1000.0;
  if (rest_in >= 12.0) {  // 11.9996 in rounds to 12.000
    ++whole_ft;
    rest_in = 0.0;
  }
  return QStringLiteral("%1 ft = %2 ft %3 in").arg(ft, 0, 'f', 2).arg(whole_ft).arg(rest_in, 0, 'f', 3);
}

}  // namespace

void Canvas::update_distance(const QPointF& end) {
  if (!distance_a_) return;
  const QPointF a = *distance_a_;
  if (!distance_item_) {
    distance_item_ = new QGraphicsPathItem();
    QPen pen(QColor(255, 230, 0), 2);
    pen.setCosmetic(true);
    distance_item_->setPen(pen);
    distance_item_->setZValue(1000);
    scene()->addItem(distance_item_);
    distance_label_ = new QGraphicsSimpleTextItem();
    distance_label_->setFlag(QGraphicsItem::ItemIgnoresTransformations);
    distance_label_->setBrush(QColor(255, 230, 0));
    QFont f = distance_label_->font();
    f.setBold(true);
    f.setPointSizeF(f.pointSizeF() * 1.2);
    distance_label_->setFont(f);
    distance_label_->setZValue(1001);
    // Dark box behind the text (a child, so it moves and is deleted with the label)
    auto* box = new QGraphicsRectItem(distance_label_);
    box->setFlag(QGraphicsItem::ItemStacksBehindParent);
    box->setPen(Qt::NoPen);
    box->setBrush(QColor(0, 0, 0, 190));
    scene()->addItem(distance_label_);
  }
  // Line plus end ticks a few screen px long, square to the line
  QPainterPath path;
  path.moveTo(a);
  path.lineTo(end);
  const QPointF d = end - a;
  const double len = std::hypot(d.x(), d.y());
  const double tick = 6.0 / std::max(zoom(), 1e-6);
  const QPointF n = len > 0 ? QPointF(-d.y() / len, d.x() / len) * tick : QPointF(tick, 0);
  for (const QPointF& p : {a, end}) {
    path.moveTo(p - n);
    path.lineTo(p + n);
  }
  distance_item_->setPath(path);
  const QString text = distance_text(len);
  distance_label_->setText(text);
  const QRectF tr = distance_label_->boundingRect();
  if (auto* box = qgraphicsitem_cast<QGraphicsRectItem*>(distance_label_->childItems().value(0)))
    box->setRect(tr.adjusted(-4, -2, 4, 2));
  // Centered above the line's midpoint (label offsets are in screen px: it ignores the zoom)
  distance_label_->setPos((a + end) / 2.0);
  distance_label_->setTransform(QTransform::fromTranslate(-tr.width() / 2.0, -tr.height() - 8));
  emit message(distance_b_ ? QStringLiteral("Distance: %1   (click to start a new one, right-click / Esc clears)").arg(text)
                          : QStringLiteral("Measuring: %1   (click the end point)").arg(text));
}

void Canvas::clear_distance() {
  distance_a_.reset();
  distance_b_.reset();
  delete distance_item_;
  delete distance_label_;
  distance_item_ = nullptr;
  distance_label_ = nullptr;
}

// ---- image bounds -------------------------------------------------------------------------------------------

QPointF Canvas::clamp_to_image(const QPointF& p) const {
  return {std::clamp(p.x(), 0.0, static_cast<double>(img_size_.width())),
          std::clamp(p.y(), 0.0, static_cast<double>(img_size_.height()))};
}

std::pair<double, double> Canvas::norm_limits() const {
  return {img_size_.width() / scale_xy_.first, img_size_.height() / scale_xy_.second};
}

// ---- add tool ------------------------------------------------------------------------------------------------

void Canvas::add_draft_point(QPointF sp) {
  sp = clamp_to_image(sp);
  if (draft_.size() >= 3) {
    // clicking near the first point closes the polygon
    const QPoint first = mapFromScene(draft_[0]);
    if ((first - mapFromScene(sp)).manhattanLength() < 10) {
      finish_draft();
      return;
    }
  }
  draft_.push_back(sp);
  update_draft(sp);
}

void Canvas::update_draft(QPointF cursor) {
  cursor = clamp_to_image(cursor);
  if (!draft_item_) {
    draft_item_ = new QGraphicsPathItem();
    QPen pen(tool_ == Tool::Erase ? QColor(255, 40, 40) : class_qcolor(current_class_), 2, Qt::DashLine);
    pen.setCosmetic(true);
    draft_item_->setPen(pen);
    draft_item_->setZValue(30);
    scene()->addItem(draft_item_);
  }
  draft_item_->setPath(draft_path(draft_, &cursor));
  emit message(QStringLiteral("%1: %2 point(s). Click to add; C / double-click / Enter / right-click to "
                              "finish, Backspace to undo point, Esc to cancel.")
                   .arg(tool_ == Tool::Erase ? QStringLiteral("Polygon delete") : QStringLiteral("Adding polygon"))
                   .arg(draft_.size()));
}

void Canvas::cancel_draft() {
  draft_.clear();
  if (draft_item_) {
    scene()->removeItem(draft_item_);
    delete draft_item_;
    draft_item_ = nullptr;
  }
}

void Canvas::finish_draft() {
  // a double-click adds its location twice; drop consecutive duplicates
  std::vector<QPointF> dedup;
  for (const QPointF& p : draft_) {
    if (dedup.empty() || (mapFromScene(p) - mapFromScene(dedup.back())).manhattanLength() > 2) dedup.push_back(p);
  }
  cancel_draft();
  if (dedup.size() < 3) {
    emit message(QStringLiteral("Polygon needs at least 3 points; discarded."));
    return;
  }
  Points arr;
  for (const QPointF& p : dedup) arr.emplace_back(p.x() / scale_xy_.first, p.y() / scale_xy_.second);
  auto [mx, my] = norm_limits();
  if (tool_ == Tool::Erase) {
    Polygons polys = copy_polys(human_);
    const PatchCleanResult r =
        polygon_delete(polys, fit_inside(arr, mx, my), scale_xy_.first, scale_xy_.second, user_, hidden_classes_,
                       hidden_uids_);
    if (!r.changed()) {
      emit message(QStringLiteral("Polygon delete: no visible distress inside the polygon."));
      return;
    }
    replace_human(std::move(polys), QStringLiteral("Polygon delete"));
    emit message(QStringLiteral("Polygon delete: %1 polygon(s) trimmed, %2 removed.").arg(r.trimmed).arg(r.removed));
    return;
  }
  Polygon poly;
  poly.cls = current_class_;
  poly.pts = fit_inside(arr, mx, my);
  poly.source = kSourceAdded;
  add_polygons({poly}, QStringLiteral("Add polygon"));
  emit message(QStringLiteral("Polygon added."));
}

// ---- SAM tool --------------------------------------------------------------------------------------------------

void Canvas::add_sam_point(const QPointF& sp, int label) {
  if (to_sam_) {
    // the worker drops superseded requests, so a click made before the last one is answered would never be
    if (!to_sam_clicks_.empty() && !to_sam_clicks_.back().done) {
      emit message(QStringLiteral("SAM is still working – wait for the preview, then click again."));
      return;
    }
    to_sam_clicks_.emplace_back();
  }
  sam_points_.emplace_back(clamp_to_image(sp), label);
  sam_changed();
}

void Canvas::sam_prompt(Points* points, std::vector<int>* labels, cv::Rect2d* visible) const {
  points->clear();
  labels->clear();
  const QRectF r = mapToScene(viewport()->rect()).boundingRect();
  *visible = cv::Rect2d(r.x(), r.y(), r.width(), r.height());
  if (to_sam_) {  // only the newest click, as an include point: SAM's segment under it is added or cut out
    if (!sam_points_.empty()) {
      points->emplace_back(sam_points_.back().first.x(), sam_points_.back().first.y());
      labels->push_back(1);
    }
    return;
  }
  for (const auto& [p, lbl] : sam_points_) {
    points->emplace_back(p.x(), p.y());
    labels->push_back(lbl);
  }
  if (sam_region_) {  // the region's bounding box as SAM's box prompt
    QPolygonF poly;
    for (const QPointF& p : *sam_region_) poly << p;
    const QRectF b = poly.boundingRect();
    points->emplace_back(b.left(), b.top());
    labels->push_back(kSamBoxTopLeft);
    points->emplace_back(b.right(), b.bottom());
    labels->push_back(kSamBoxBottomRight);
  }
}

void Canvas::sam_changed() {
  draw_sam_points();
  if (to_sam_) {
    show_to_sam();
    if (!to_sam_clicks_.empty() && !to_sam_clicks_.back().done) emit sam_prompt_changed();
    return;
  }
  sam_polys_.clear();
  sam_cands_.clear();
  if (!has_sam_prompt()) {
    clear_sam_preview();
    emit message(QStringLiteral("SAM: left-click the distress (+), right-click background (−). G draws a region."));
    return;
  }
  const auto n_pos = std::count_if(sam_points_.begin(), sam_points_.end(), [](const auto& p) { return p.second; });
  emit message(QStringLiteral("SAM%1: %2 include / %3 exclude point(s). C / Enter to accept, Backspace removes last "
                              "point, Esc clears.")
                   .arg(sam_region_ ? QStringLiteral(" (in region)") : QString())
                   .arg(n_pos)
                   .arg(static_cast<qsizetype>(sam_points_.size()) - n_pos));
  emit sam_prompt_changed();
}

void Canvas::set_sam_result(int req_id, const QVector<SamCandidate>& candidates, const Crop& crop) {
  // ignored unless it answers the latest request
  if (req_id != sam_request_id || !has_sam_prompt()) return;
  if (to_sam_) {
    if (to_sam_clicks_.empty() || to_sam_clicks_.back().done) return;  // its click was removed
    ToSamClick& click = to_sam_clicks_.back();
    click.cands = candidates;
    click.cand_i = 0;
    click.crop_xy = QPointF(crop.x, crop.y);
    click.done = true;
    show_to_sam();
    return;
  }
  sam_cands_ = candidates;
  sam_cand_i_ = 0;
  sam_crop_xy_ = QPointF(crop.x, crop.y);
  show_sam_candidate();
}

void Canvas::set_sam_detail(int level) {
  sam_detail_ = std::clamp(level, 1, 5);
  if (!sam_cands_.isEmpty() || to_sam_) show_sam_candidate();
}

void Canvas::cycle_sam_candidate(int step) {
  if (to_sam_) {  // the newest click's candidates
    if (!to_sam_clicks_.empty() && to_sam_clicks_.back().cands.size() > 1) {
      ToSamClick& c = to_sam_clicks_.back();
      c.cand_i = static_cast<int>((c.cand_i + step + c.cands.size()) % c.cands.size());
      show_to_sam();
    }
    return;
  }
  if (sam_cands_.size() > 1) {
    sam_cand_i_ = static_cast<int>((sam_cand_i_ + step + sam_cands_.size()) % sam_cands_.size());
    show_sam_candidate();
  }
}

void Canvas::show_sam_candidate() {
  if (to_sam_) {
    show_to_sam();
    return;
  }
  clear_sam_preview();
  sam_polys_.clear();
  if (sam_cands_.isEmpty()) {
    emit message(QStringLiteral("SAM found no region at these points – try another point."));
    return;
  }
  const SamCandidate& cand = sam_cands_[sam_cand_i_];
  const cv::Point2d offset(sam_crop_xy_.x(), sam_crop_xy_.y());
  cv::Mat shown;  // cleaned 0/1 mask (crop size) for the overlay
  if (sam_region_) {
    Points region;
    for (const QPointF& p : *sam_region_) region.emplace_back(p.x(), p.y());
    SamShapes shapes = sam_region_polygons(cand.mask, offset, sam_detail_, region);
    sam_polys_ = std::move(shapes.polygons);
    shown = shapes.mask;
  } else {
    SamShape shape = sam_polygon(cand.mask, offset, sam_detail_);
    if (shape.polygon) sam_polys_.push_back(std::move(*shape.polygon));
    shown = shape.mask;
  }
  if (sam_polys_.empty()) {
    emit message(sam_region_ ? QStringLiteral("SAM found nothing inside the region – Tab for another candidate, or "
                                              "add + points inside it.")
                             : QStringLiteral("SAM mask is too small to outline – try a finer detail level or "
                                              "another point."));
    return;
  }
  show_sam_shapes(sam_polys_, shown, sam_crop_xy_, class_qcolor(current_class_));
  size_t vertices = 0;
  for (const Points& poly : sam_polys_) vertices += poly.size();
  const auto n = sam_cands_.size();
  const QString more = n > 1 ? QStringLiteral(" • Tab: next of %1 candidates").arg(n) : QString();
  const QString pieces =
      sam_polys_.size() > 1 ? QStringLiteral("%1 pieces, ").arg(sam_polys_.size()) : QString();
  emit message(QStringLiteral("SAM mask %1/%2 (score %3)%4 • %5%6 vertices, detail %7/5 ([ rougher, ] finer) • "
                              "C / Enter accept • add +/− points to refine • Esc clear")
                   .arg(sam_cand_i_ + 1)
                   .arg(n)
                   .arg(cand.score, 0, 'f', 2)
                   .arg(more)
                   .arg(pieces)
                   .arg(vertices)
                   .arg(sam_detail_));
}

// The SAM preview: mask overlay (crop-size 0/1, top-left at mask_xy; empty = fill the outline instead) and
// the dashed outline of polys (image px).
void Canvas::show_sam_shapes(const std::vector<Points>& polys, const cv::Mat& mask, const QPointF& mask_xy,
                             const QColor& color) {
  if (!mask.empty()) {
    const int h = mask.rows, w = mask.cols;
    QImage img(w, h, QImage::Format_RGBA8888);
    img.fill(Qt::transparent);
    const QRgb fill = qRgba(color.red(), color.green(), color.blue(), 110);
    for (int y = 0; y < h; ++y) {
      const uint8_t* m = mask.ptr<uint8_t>(y);
      auto* line = reinterpret_cast<uint32_t*>(img.scanLine(y));
      for (int x = 0; x < w; ++x) {
        if (m[x]) {
          // Format_RGBA8888 is byte-ordered R, G, B, A
          uint8_t* px = reinterpret_cast<uint8_t*>(line + x);
          px[0] = qRed(fill), px[1] = qGreen(fill), px[2] = qBlue(fill), px[3] = qAlpha(fill);
        }
      }
    }
    sam_preview_ = new QGraphicsPixmapItem(QPixmap::fromImage(img));
    sam_preview_->setPos(mask_xy);
    sam_preview_->setZValue(25);
    sam_preview_->setAcceptedMouseButtons(Qt::NoButton);
    scene()->addItem(sam_preview_);
  }
  QPainterPath path;
  for (const Points& poly : polys) {
    path.moveTo(poly[0].x, poly[0].y);
    for (size_t i = 1; i < poly.size(); ++i) path.lineTo(poly[i].x, poly[i].y);
    path.closeSubpath();
  }
  sam_outline_ = new QGraphicsPathItem(path);
  QPen pen(color, 2, Qt::DashLine);
  pen.setCosmetic(true);
  sam_outline_->setPen(pen);
  if (mask.empty()) sam_outline_->setBrush(QColor(color.red(), color.green(), color.blue(), 110));
  sam_outline_->setZValue(26);
  sam_outline_->setAcceptedMouseButtons(Qt::NoButton);
  scene()->addItem(sam_outline_);
}

bool Canvas::focusNextPrevChild(bool next) {
  // Tab / Shift+Tab cycle SAM candidates instead of moving keyboard focus
  if ((!sam_cands_.isEmpty() || to_sam_) && tool_ == Tool::Sam) {
    cycle_sam_candidate(next ? 1 : -1);
    return true;
  }
  return QGraphicsView::focusNextPrevChild(next);
}

bool Canvas::accept_sam() {
  if (!has_sam_prompt()) return false;
  if (to_sam_) {
    if (!to_sam_clicks_.empty() && !to_sam_clicks_.back().done) {
      emit message(QStringLiteral("SAM is still working – wait for the preview, then press C."));
      return true;
    }
    const Polygon* seed = find_human(to_sam_->uid);
    if (to_sam_clicks_.empty() || !seed) {
      const qint64 uid = to_sam_->uid;
      cancel_sam();
      select_uids({uid});
      emit message(QStringLiteral("To SAM: no clicks – polygon unchanged."));
      emit sam_accepted();
      return true;
    }
    if (sam_polys_.empty()) {
      emit message(QStringLiteral("To SAM: nothing is left – Backspace undoes the last click, Esc cancels."));
      return true;
    }
    auto [mx, my] = norm_limits();
    Polygons polys;
    size_t vertices = 0;
    for (const Points& sp : sam_polys_) {
      Points arr;
      for (const auto& p : sp) arr.emplace_back(p.x / scale_xy_.first, p.y / scale_xy_.second);
      Polygon poly = seed->copy();  // same class (and AI origin) as the polygon it replaces
      poly.pts = fit_inside(arr, mx, my);
      poly.source = kSourceSam;
      vertices += arr.size();
      polys.push_back(std::move(poly));
    }
    const qint64 uid = to_sam_->uid;
    const size_t n = polys.size();
    cancel_sam();
    human_.erase(std::remove_if(human_.begin(), human_.end(), [uid](const Polygon& p) { return p.uid == uid; }),
                 human_.end());
    add_polygons(std::move(polys), QStringLiteral("To SAM"));
    emit message(QStringLiteral("To SAM: polygon replaced by %1 SAM polygon(s) (%2 vertices).").arg(n).arg(vertices));
    emit sam_accepted();
    return true;
  }
  if (sam_polys_.empty()) {
    emit message(QStringLiteral("SAM is still working (or found nothing) – wait for the preview, then press C."));
    return true;
  }
  auto [mx, my] = norm_limits();
  Polygons polys;
  size_t vertices = 0;
  for (const Points& sp : sam_polys_) {
    Points arr;
    for (const auto& p : sp) arr.emplace_back(p.x / scale_xy_.first, p.y / scale_xy_.second);
    Polygon poly;
    poly.cls = current_class_;
    poly.pts = fit_inside(arr, mx, my);
    poly.source = kSourceSam;
    vertices += arr.size();
    polys.push_back(std::move(poly));
  }
  const size_t n = polys.size();
  cancel_sam();
  if (n == 1) {
    add_polygons(std::move(polys), QStringLiteral("Add SAM polygon"));
    emit message(QStringLiteral("SAM polygon added (%1 vertices). Use Edit (E) to adjust.").arg(vertices));
  } else {
    add_polygons(std::move(polys), QStringLiteral("Add %1 SAM polygons").arg(n));
    emit message(QStringLiteral("%1 SAM polygons added (%2 vertices). Use Edit (E) to adjust.").arg(n).arg(vertices));
  }
  emit sam_accepted();
  return true;
}

void Canvas::cancel_sam() {
  if (to_sam_) {
    set_seed_item_visible(true);
    to_sam_.reset();
    to_sam_clicks_.clear();
  }
  sam_points_.clear();
  sam_polys_.clear();
  sam_cands_.clear();
  draw_sam_points();
  clear_sam_preview();
  region_draft_.clear();
  sam_region_.reset();
  update_region_item();
  if (region_mode_) {
    region_mode_ = false;
    emit sam_region_mode_changed(false);
  }
}

bool Canvas::start_to_sam(qint64 uid) {
  const Polygon* p = find_human(uid);
  if (!p) {
    emit message(QStringLiteral("To SAM: select one polygon first."));
    return false;
  }
  cancel_sam();  // a new seed starts a new prompt
  ToSamSeed seed;
  seed.uid = uid;
  seed.cls = p->cls;
  for (const auto& q : p->pts) seed.px.emplace_back(q.x * scale_xy_.first, q.y * scale_xy_.second);
  to_sam_ = std::move(seed);
  scene()->clearSelection();
  set_seed_item_visible(false);
  sam_changed();
  return true;
}

void Canvas::set_seed_item_visible(bool visible) {
  if (PolygonItem* item = to_sam_ ? items_.value(to_sam_->uid) : nullptr) item->setVisible(visible && show_polygons_);
}

// To SAM preview: the seed with every answered click's chosen SAM mask added (+) or cut out (−).
void Canvas::show_to_sam() {
  clear_sam_preview();
  sam_polys_.clear();
  std::vector<SamEdit> edits;
  int n_add = 0;
  for (size_t i = 0; i < to_sam_clicks_.size(); ++i) {
    const ToSamClick& c = to_sam_clicks_[i];
    const bool add = sam_points_[i].second != 0;
    n_add += add;
    if (c.done && !c.cands.isEmpty()) edits.push_back({c.cands[c.cand_i].mask, {c.crop_xy.x(), c.crop_xy.y()}, add});
  }
  const QColor color = class_qcolor(to_sam_->cls);
  if (edits.empty()) {  // the polygon as it is, not re-traced
    sam_polys_.push_back(to_sam_->px);
    show_sam_shapes(sam_polys_, cv::Mat(), {}, color);
  } else {
    SamShapes shapes = sam_edit_polygons({to_sam_->px}, edits, sam_detail_);
    sam_polys_ = std::move(shapes.polygons);
    if (!sam_polys_.empty()) {
      show_sam_shapes(sam_polys_, shapes.mask, QPointF(shapes.mask_offset.x, shapes.mask_offset.y), color);
    }
  }
  size_t vertices = 0;
  for (const Points& poly : sam_polys_) vertices += poly.size();
  QString last;
  if (!to_sam_clicks_.empty()) {
    const ToSamClick& c = to_sam_clicks_.back();
    last = !c.done                ? QStringLiteral(" • SAM working…")
           : c.cands.isEmpty()    ? QStringLiteral(" • SAM found nothing at the last click")
           : c.cands.size() > 1   ? QStringLiteral(" • Tab: next of %1 candidates").arg(c.cands.size())
                                  : QString();
  }
  const QString shape = sam_polys_.empty() ? QStringLiteral("nothing left")
                                           : QStringLiteral("%1 piece(s), %2 vertices").arg(sam_polys_.size()).arg(vertices);
  emit message(QStringLiteral("To SAM: %1 + / %2 − click(s), %3%4 • left-click adds, right-click cuts • detail %5/5 "
                              "• C / Enter replace • Backspace undo click • Esc cancel")
                   .arg(n_add)
                   .arg(static_cast<qsizetype>(to_sam_clicks_.size()) - n_add)
                   .arg(shape)
                   .arg(last)
                   .arg(sam_detail_));
}

void Canvas::set_sam_region_mode(bool on) {
  if (on == region_mode_) return;
  if (on) {
    cancel_sam();  // a new region starts a new prompt
    region_mode_ = true;
    emit message(QStringLiteral("SAM Region: click the region's corners; Enter / click the first point / right-click "
                                "to close, Backspace removes a point, Esc cancels."));
  } else {
    region_mode_ = false;
    region_draft_.clear();
    update_region_item();
  }
  emit sam_region_mode_changed(region_mode_);
}

void Canvas::add_region_point(QPointF sp) {
  sp = clamp_to_image(sp);
  if (region_draft_.size() >= 3) {
    // clicking near the first point closes the region
    if ((mapFromScene(region_draft_[0]) - mapFromScene(sp)).manhattanLength() < 10) {
      close_region();
      return;
    }
  }
  region_draft_.push_back(sp);
  update_region_item(&sp);
}

void Canvas::close_region() {
  // a double-click adds its location twice; drop consecutive duplicates
  std::vector<QPointF> dedup;
  for (const QPointF& p : region_draft_) {
    if (dedup.empty() || (mapFromScene(p) - mapFromScene(dedup.back())).manhattanLength() > 2) dedup.push_back(p);
  }
  if (dedup.size() < 3) {
    emit message(QStringLiteral("SAM Region needs at least 3 points – keep clicking, or Esc to cancel."));
    return;
  }
  region_draft_.clear();
  sam_region_ = std::move(dedup);
  region_mode_ = false;
  emit sam_region_mode_changed(false);
  update_region_item();
  sam_changed();  // runs SAM with the region's box
}

void Canvas::update_region_item(const QPointF* cursor) {
  if (!sam_region_ && region_draft_.empty()) {
    if (region_item_) {
      scene()->removeItem(region_item_);
      delete region_item_;
      region_item_ = nullptr;
    }
    return;
  }
  if (!region_item_) {
    region_item_ = new QGraphicsPathItem();
    QPen pen(QColor(255, 210, 0), 2, Qt::DashLine);
    pen.setCosmetic(true);
    region_item_->setPen(pen);
    region_item_->setZValue(35);
    region_item_->setAcceptedMouseButtons(Qt::NoButton);
    scene()->addItem(region_item_);
  }
  if (sam_region_) {
    QPolygonF poly;
    for (const QPointF& p : *sam_region_) poly << p;
    QPainterPath path;
    path.addPolygon(poly);
    path.closeSubpath();
    region_item_->setPath(path);
  } else {
    const QPointF c = cursor ? clamp_to_image(*cursor) : region_draft_.back();
    region_item_->setPath(draft_path(region_draft_, &c));
  }
}

void Canvas::draw_sam_points() {
  for (QGraphicsPathItem* it : sam_items_) {
    scene()->removeItem(it);
    delete it;
  }
  sam_items_.clear();
  for (const auto& [p, lbl] : sam_points_) {
    auto* dot = new QGraphicsPathItem(dot_path(lbl != 0));
    QPen pen(Qt::white, 1.5);
    pen.setCosmetic(true);
    dot->setPen(pen);
    dot->setBrush(lbl ? QColor(0, 200, 70) : QColor(230, 40, 40));
    dot->setFlag(QGraphicsItem::ItemIgnoresTransformations);
    dot->setAcceptedMouseButtons(Qt::NoButton);
    dot->setZValue(40);
    dot->setPos(p);
    scene()->addItem(dot);
    sam_items_.push_back(dot);
  }
}

void Canvas::clear_sam_preview() {
  for (QGraphicsItem* it : {static_cast<QGraphicsItem*>(sam_preview_), static_cast<QGraphicsItem*>(sam_outline_)}) {
    if (it) {
      scene()->removeItem(it);
      delete it;
    }
  }
  sam_preview_ = nullptr;
  sam_outline_ = nullptr;
}

}  // namespace dr
