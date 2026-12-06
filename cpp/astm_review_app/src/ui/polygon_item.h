// Graphics items for distress polygons: the polygon itself, vertex handles, and text badges.
// Port of review_app/ui/polygon_item.py. Outlines use cosmetic pens and handles/badges ignore view
// transforms, so they stay the same size on screen at any zoom level.
#pragma once

#include "core/label_io.h"

#include <QColor>
#include <QFont>
#include <QGraphicsItem>
#include <QGraphicsPolygonItem>
#include <QGraphicsRectItem>
#include <QPainterPath>

#include <vector>

namespace dr {

class Canvas;

// Outline colors for edit-status markers in the AI vs Human split view
inline const QColor kColorEdited(255, 140, 0);
inline const QColor kColorAdded(0, 220, 70);
inline const QColor kColorDeleted(230, 30, 30);
inline const QColor kColorSelected(0, 200, 255);

enum class PolyStyle {
  Human,      // solid, class color
  Ai,         // dashed, class color, read only
  AiDeleted,  // red dashed with x, read only
  Edited,
  Added,
};

// Screen color for a class; Patch-M/Patch-H are brightened for the dark canvas.
QColor class_qcolor(int cls_id, int alpha = 255);

// Screen-size text label with a translucent background, anchored at a scene point.
class BadgeItem : public QGraphicsItem {
 public:
  BadgeItem(const QString& text, const QColor& color, QGraphicsItem* parent = nullptr);
  QRectF boundingRect() const override { return rect_; }
  void paint(QPainter* painter, const QStyleOptionGraphicsItem* option, QWidget* widget = nullptr) override;

 private:
  QString text_;
  QColor color_;
  QFont font_;
  QRectF rect_;
};

class PolygonItem;

// Draggable vertex. Dragging is done by hand rather than with ItemIsMovable: Qt would also move the
// (selected, movable) parent polygon along with the handle.
class VertexHandle : public QGraphicsRectItem {
 public:
  VertexHandle(int index, PolygonItem* parent);

 protected:
  void mousePressEvent(QGraphicsSceneMouseEvent* event) override;
  void mouseMoveEvent(QGraphicsSceneMouseEvent* event) override;
  void mouseReleaseEvent(QGraphicsSceneMouseEvent* event) override;

 private:
  PolygonItem* poly_item() const;
  int index_;
  bool dragging_ = false;
  bool moved_ = false;
};

// One polygon; `scale` maps its normalized points to image pixels.
class PolygonItem : public QGraphicsPolygonItem {
 public:
  PolygonItem(Canvas* canvas, const Polygon& poly, std::pair<double, double> scale, PolyStyle style, bool editable,
              int fill_alpha, bool show_label);

  Canvas* canvas() const { return canvas_; }
  qint64 uid() const { return uid_; }
  int cls() const { return cls_; }

  // Current outline (including any whole-item drag offset) in normalized coords.
  Points normalized_points() const;

  void show_handles(bool show);
  void vertex_moved(int index, const QPointF& pos);
  void remove_vertex(int index);
  void insert_vertex_after(int index, const QPointF& pos);  // item coords
  void edit_finished(const QString& text);

 protected:
  QVariant itemChange(GraphicsItemChange change, const QVariant& value) override;
  void mousePressEvent(QGraphicsSceneMouseEvent* event) override;
  void mouseReleaseEvent(QGraphicsSceneMouseEvent* event) override;
  void hoverEnterEvent(QGraphicsSceneHoverEvent* event) override;

 private:
  void apply_style();
  void add_badges();

  Canvas* canvas_;
  qint64 uid_;
  int cls_;
  std::pair<double, double> scale_;
  PolyStyle style_;
  bool editable_;
  int fill_alpha_;
  bool moved_ = false;
  std::vector<VertexHandle*> handles_;
};

// Path for the in-progress polygon in Add mode (open polyline + rubber band to the cursor).
QPainterPath draft_path(const std::vector<QPointF>& points, const QPointF* cursor);

}  // namespace dr
