#include "ui/polygon_item.h"

#include "core/classes.h"
#include "core/weather.h"
#include "ui/canvas.h"

#include <QBrush>
#include <QCursor>
#include <QFontMetricsF>
#include <QGraphicsScene>
#include <QGraphicsSceneMouseEvent>
#include <QPainter>
#include <QPen>

#include <algorithm>

namespace dr {

constexpr double kHandleSize = 9;
constexpr double kWeatherBorderPx = 3;  // like the result images (pred_images.cpp)

// Display-only overrides: the pipeline's navy/blue patches are unreadable on the dark canvas.
// Result images (pred_images.cpp) keep the class-table colors to match the Python output.
QColor class_qcolor(int cls_id, int alpha) {
  static const int patch_m = class_id_by_name(QStringLiteral("Patch-M")),
                   patch_h = class_id_by_name(QStringLiteral("Patch-H"));
  if (cls_id == patch_m) return QColor(170, 120, 255, alpha);  // violet
  if (cls_id == patch_h) return QColor(255, 105, 180, alpha);  // hot pink
  const DistressClass c = class_get(cls_id);
  return QColor(c.r, c.g, c.b, alpha);
}

// ---- BadgeItem ---------------------------------------------------------------------------------

BadgeItem::BadgeItem(const QString& text, const QColor& color, QGraphicsItem* parent)
    : QGraphicsItem(parent), text_(text), color_(color) {
  font_.setPointSize(9);
  font_.setBold(true);
  QFontMetricsF fm(font_);
  const double w = fm.horizontalAdvance(text) + 8, h = fm.height() + 2;
  rect_ = QRectF(-w / 2, -h / 2, w, h);
  setFlag(ItemIgnoresTransformations);
  setAcceptedMouseButtons(Qt::NoButton);
  setZValue(10);
}

void BadgeItem::paint(QPainter* painter, const QStyleOptionGraphicsItem*, QWidget*) {
  painter->setPen(Qt::NoPen);
  painter->setBrush(QColor(0, 0, 0, 150));
  painter->drawRoundedRect(rect_, 3, 3);
  painter->setFont(font_);
  painter->setPen(color_);
  painter->drawText(rect_, Qt::AlignCenter, text_);
}

// ---- VertexHandle --------------------------------------------------------------------------------

VertexHandle::VertexHandle(int index, PolygonItem* parent)
    : QGraphicsRectItem(-kHandleSize / 2, -kHandleSize / 2, kHandleSize, kHandleSize, parent), index_(index) {
  setFlag(ItemIgnoresTransformations);
  setBrush(QBrush(Qt::white));
  QPen pen(Qt::black);
  pen.setCosmetic(true);
  setPen(pen);
  setCursor(Qt::SizeAllCursor);
  setZValue(20);
}

PolygonItem* VertexHandle::poly_item() const { return static_cast<PolygonItem*>(parentItem()); }

void VertexHandle::mousePressEvent(QGraphicsSceneMouseEvent* event) {
  // Right-click or Alt+click removes the vertex
  if (event->button() == Qt::RightButton || (event->modifiers() & Qt::AltModifier)) {
    event->accept();
    poly_item()->remove_vertex(index_);
    return;
  }
  if (event->button() == Qt::LeftButton) {
    dragging_ = true;
    moved_ = false;
    event->accept();
    return;
  }
  QGraphicsRectItem::mousePressEvent(event);
}

void VertexHandle::mouseMoveEvent(QGraphicsSceneMouseEvent* event) {
  if (!dragging_) {
    QGraphicsRectItem::mouseMoveEvent(event);
    return;
  }
  PolygonItem* parent = poly_item();
  const QPointF pos = parent->mapFromScene(parent->canvas()->clamp_to_image(event->scenePos()));
  setPos(pos);
  parent->vertex_moved(index_, pos);
  moved_ = true;
  event->accept();
}

void VertexHandle::mouseReleaseEvent(QGraphicsSceneMouseEvent* event) {
  if (dragging_) {
    dragging_ = false;
    event->accept();
    if (moved_) {
      moved_ = false;
      poly_item()->edit_finished(QStringLiteral("Move vertex"));
    }
    return;
  }
  QGraphicsRectItem::mouseReleaseEvent(event);
}

// ---- PolygonItem ----------------------------------------------------------------------------------

PolygonItem::PolygonItem(Canvas* canvas, const Polygon& poly, std::pair<double, double> scale, PolyStyle style,
                         bool editable, int fill_alpha, bool show_label)
    : canvas_(canvas),
      uid_(poly.uid),
      cls_(poly.cls),
      scale_(scale),
      style_(style),
      editable_(editable),
      fill_alpha_(fill_alpha) {
  QPolygonF qp;
  for (const auto& p : poly.pts) qp << QPointF(p.x * scale.first, p.y * scale.second);
  setPolygon(qp);
  setFlag(ItemIsSelectable, editable);
  setFlag(ItemSendsGeometryChanges, editable);
  setAcceptHoverEvents(editable);
  apply_style();
  if (show_label) add_badges();
}

Points PolygonItem::normalized_points() const {
  const QPointF off = pos();
  Points out;
  for (const QPointF& p : polygon()) {
    out.emplace_back((p.x() + off.x()) / scale_.first, (p.y() + off.y()) / scale_.second);
  }
  return out;
}

void PolygonItem::apply_style() {
  const QColor base = class_qcolor(cls_);
  double width = 2.0;
  bool dashed = false;
  QColor fill = base;
  fill.setAlpha(fill_alpha_);
  QColor outline = base;
  switch (style_) {
    case PolyStyle::Ai:
      dashed = true;
      fill.setAlpha(fill_alpha_ / 2);
      break;
    case PolyStyle::AiDeleted:
      dashed = true;
      outline = kColorDeleted;
      fill = kColorDeleted;
      fill.setAlpha(std::min(40, fill_alpha_));
      break;
    case PolyStyle::Edited:
      outline = kColorEdited;
      width = 2.5;
      break;
    case PolyStyle::Added:
      outline = kColorAdded;
      width = 2.5;
      break;
    case PolyStyle::Human:
      break;
  }
  if (isSelected()) {
    outline = kColorSelected;
    width = 3.0;
  }
  if (canvas_->clear_weather() && is_weather(cls_)) {
    fill.setAlpha(0);
    width = std::max(width, kWeatherBorderPx);
  }
  QPen pen(outline, width);
  pen.setCosmetic(true);
  if (dashed) pen.setStyle(Qt::DashLine);
  setPen(pen);
  setBrush(QBrush(fill));
}

void PolygonItem::add_badges() {
  QString name = class_get(cls_).name;
  const QPointF c = polygon().boundingRect().center();
  QString prefix;
  QColor color = class_qcolor(cls_);
  switch (style_) {
    case PolyStyle::Added:
      prefix = QStringLiteral("+ ");
      color = kColorAdded;
      break;
    case PolyStyle::AiDeleted:
      prefix = QStringLiteral("× ");
      color = kColorDeleted;
      break;
    case PolyStyle::Edited:
      color = kColorEdited;
      break;
    case PolyStyle::Ai:
      name = QStringLiteral("AI: ") + name;
      break;
    case PolyStyle::Human:
      break;
  }
  auto* badge = new BadgeItem(prefix + name, color, this);
  badge->setPos(c);
}

QVariant PolygonItem::itemChange(GraphicsItemChange change, const QVariant& value) {
  if (change == ItemPositionChange && scene()) {
    // Dragging the whole polygon: stop at the image border instead of leaving it
    const QRectF br = polygon().boundingRect();
    const QSize img = canvas_->img_size();
    const QPointF v = value.toPointF();
    const double x = std::min(std::max(v.x(), -br.left()), img.width() - br.right());
    const double y = std::min(std::max(v.y(), -br.top()), img.height() - br.bottom());
    return QPointF(x, y);
  }
  if (change == ItemSelectedHasChanged) {
    apply_style();
    show_handles(value.toBool() && canvas_->handles_enabled());
  } else if (change == ItemPositionHasChanged) {
    moved_ = true;
  }
  return QGraphicsPolygonItem::itemChange(change, value);
}

void PolygonItem::show_handles(bool show) {
  for (VertexHandle* h : handles_) {
    if (h->scene()) h->scene()->removeItem(h);
    delete h;
  }
  handles_.clear();
  if (!show) return;
  const QPolygonF poly = polygon();
  for (int i = 0; i < poly.size(); ++i) {
    auto* h = new VertexHandle(i, this);
    h->setPos(poly[i]);
    handles_.push_back(h);
  }
}

void PolygonItem::vertex_moved(int index, const QPointF& pos) {
  QPolygonF poly = polygon();
  if (index >= 0 && index < poly.size()) {
    poly[index] = pos;
    setPolygon(poly);
  }
}

void PolygonItem::remove_vertex(int index) {
  QPolygonF poly = polygon();
  if (poly.size() <= 3) {
    canvas_->status_message(QStringLiteral("A polygon needs at least 3 vertices; use Delete to remove it."));
    return;
  }
  poly.remove(index);
  setPolygon(poly);
  edit_finished(QStringLiteral("Remove vertex"));
}

void PolygonItem::insert_vertex_after(int index, const QPointF& pos) {
  QPolygonF poly = polygon();
  poly.insert(index + 1, pos);
  setPolygon(poly);
  edit_finished(QStringLiteral("Insert vertex"));
}

void PolygonItem::edit_finished(const QString& text) { canvas_->commit_item_geometry(this, text); }

void PolygonItem::mousePressEvent(QGraphicsSceneMouseEvent* event) {
  moved_ = false;
  QGraphicsPolygonItem::mousePressEvent(event);
}

void PolygonItem::mouseReleaseEvent(QGraphicsSceneMouseEvent* event) {
  QGraphicsPolygonItem::mouseReleaseEvent(event);
  if (moved_) {
    moved_ = false;
    canvas_->commit_moved_items();
  }
}

void PolygonItem::hoverEnterEvent(QGraphicsSceneHoverEvent* event) {
  setCursor(canvas_->handles_enabled() && isSelected() ? Qt::SizeAllCursor : Qt::PointingHandCursor);
  QGraphicsPolygonItem::hoverEnterEvent(event);
}

QPainterPath draft_path(const std::vector<QPointF>& points, const QPointF* cursor) {
  QPainterPath path;
  if (points.empty()) return path;
  path.moveTo(points[0]);
  for (size_t i = 1; i < points.size(); ++i) path.lineTo(points[i]);
  if (cursor) path.lineTo(*cursor);
  return path;
}

}  // namespace dr
