// Image canvas: zoom/pan, AI + human polygon layers, and the Select / Add / Edit / SAM / Polygon Delete tools.
// Port of review_app/ui/canvas.py.
//
// Undo works on snapshots of the human layer: every edit pushes (before, after) copies of the
// polygon list onto the frame's QUndoStack. Frames hold tens of polygons, so this is cheap and much
// simpler than per-operation commands.
#pragma once

#include "core/label_io.h"
#include "core/patch_clean.h"
#include "sam/sam_geometry.h"

#include <QGraphicsView>
#include <QHash>
#include <QPixmap>
#include <QPointF>
#include <QSet>
#include <QUndoStack>
#include <QVector>

#include <functional>
#include <optional>
#include <utility>
#include <vector>

class QGraphicsPathItem;
class QGraphicsPixmapItem;
class QGraphicsSimpleTextItem;

namespace dr {

class PolygonItem;

enum class DisplayMode { Ai, Both, Human };
enum class Tool { Select, Add, Edit, Sam, Erase, Distance };  // Erase = Polygon Delete; Distance = two-click measuring tool

QString mode_key(DisplayMode m);  // 'ai' / 'both' / 'human' (the Python app's settings values)
DisplayMode mode_from_key(const QString& key);

// One SAM result candidate: raw crop-size 0/1 mask and score. The canvas turns the shown one into a
// polygon at the current detail level (sam_polygon).
struct SamCandidate {
  cv::Mat mask;
  double score = 0;
};

using NormScaleFn = std::function<std::pair<double, double>(double, double)>;

class Canvas : public QGraphicsView {
  Q_OBJECT

 public:
  explicit Canvas(QWidget* parent = nullptr);
  ~Canvas() override;

  QUndoStack* undo_stack() const { return undo_stack_; }

  // Show a frame. scale_fn(img_w, img_h) -> (sx, sy) maps normalized coords to pixels. `pixmap`
  // lets the side-by-side AI pane share the already-decoded image.
  void load(const QString& image_path, const NormScaleFn& scale_fn, Polygons ai, Polygons human, bool keep_view = false,
            const QPixmap* pixmap = nullptr);
  void rebuild();
  // Left (AI) pane of the split view: which reviewed polygons to compare against (null = none).
  void set_compare_human(const Polygons* human);

  // Mirrored cursor (split view)
  void show_ghost_cursor(double x, double y);
  void hide_ghost_cursor();

  DisplayMode mode() const { return mode_; }
  void set_mode(DisplayMode mode);
  Tool tool() const { return tool_; }
  bool set_tool(Tool tool);
  bool handles_enabled() const { return tool_ == Tool::Edit && mode_ != DisplayMode::Ai; }
  int fill_alpha() const { return fill_alpha_; }
  void set_fill_alpha(int alpha);
  void set_show_labels(bool show);
  // Weathering drawn as a clear outline (no fill) so the pavement under it stays visible
  bool clear_weather() const { return clear_weather_; }
  void set_clear_weather(bool clear);
  void set_polygons_visible(bool visible);
  bool polygons_visible() const { return show_polygons_; }
  void set_hidden_classes(const QSet<int>& hidden);
  // Per-polygon hiding (view only, this frame): a hidden polygon has no scene item, so it cannot be
  // selected or edited and no longer blocks clicks on the polygons under it. Cleared by load().
  int hide_selected();  // returns how many were hidden
  int show_hidden();    // shows and selects every hidden polygon; returns how many
  void set_uid_hidden(qint64 uid, bool hidden);
  const QSet<qint64>& hidden_uids() const { return hidden_uids_; }
  void set_current_class(int cls) { current_class_ = cls; }
  // Reviewer name stamped on polygons that are added or changed
  void set_user(const QString& name) { user_ = name; }

  const Polygons& ai() const { return ai_; }
  const Polygons& human() const { return human_; }
  QSize img_size() const { return img_size_; }
  std::pair<double, double> scale_xy() const { return scale_xy_; }
  bool has_image() const { return pixmap_item_ != nullptr; }
  QPixmap pixmap() const;

  // Selection
  QSet<qint64> selected_uids() const;
  Polygons selected_polys() const;
  void select_uids(const QSet<qint64>& uids);
  void center_on_uid(qint64 uid);

  // Edits (all go through commit)
  void restore(const Polygons& polys);
  void commit_item_geometry(PolygonItem* item, const QString& text);
  void commit_moved_items();
  int delete_selected();
  // Merge the selected polygons that have the same class and overlap (see merge_overlapping); one undo step
  MergeResult merge_selected();
  void delete_uid(qint64 uid);
  int set_class_selected(int cls_id);
  std::pair<int, int> reduce_vertices_selected(double eps_px);  // (vertices before, after) of the selection
  void add_polygons(Polygons polys, const QString& text);  // appends (already new copies) and selects them
  // Whole human layer, as one undoable edit. stamp_user = false leaves each polygon's user as given.
  void replace_human(Polygons polys, const QString& text, bool stamp_user = true);

  // Zoom
  double zoom() const { return transform().m11(); }
  void set_zoom(double z, bool anchor_under_mouse = false);
  void zoom_in();
  void zoom_out();
  void actual_size();
  void fit();
  void fit_width();
  void update_smoothing();

  // Image bounds
  QPointF clamp_to_image(const QPointF& p) const;
  std::pair<double, double> norm_limits() const;  // (max_x, max_y) of the image in normalized coords
  cv::Point2d last_cursor_norm() const;           // mouse position (normalized), or the view center

  // Add and Polygon Delete tools (both draw a polygon)
  bool is_drafting() const { return !draft_.empty(); }
  void cancel_draft();
  void finish_draft();

  // SAM tool
  // (points [image px], labels, visible image-space rect)
  void sam_prompt(Points* points, std::vector<int>* labels, cv::Rect2d* visible) const;
  void set_sam_result(int req_id, const QVector<SamCandidate>& candidates, const Crop& crop);
  void cycle_sam_candidate(int step = 1);
  // Outline detail, 1 = rough ... 5 = fine; re-shapes the shown candidate without re-running SAM.
  void set_sam_detail(int level);
  int sam_detail() const { return sam_detail_; }
  bool accept_sam();
  void cancel_sam();
  bool is_sam_pending() const { return has_sam_prompt(); }
  // SAM Region: draw a polygon, then SAM segments only inside it (its bounding box is the SAM box prompt,
  // the result is clipped to it and every piece is kept).
  void set_sam_region_mode(bool on);
  bool sam_region_mode() const { return region_mode_; }
  // To SAM: polygon `uid` becomes the SAM preview; each + click adds SAM's segment under it, each −
  // click cuts it out, and accepting replaces the polygon (same class). False if uid is not found.
  bool start_to_sam(qint64 uid);
  bool to_sam_mode() const { return to_sam_.has_value(); }
  int sam_request_id = 0;  // id of the request whose result we want

  void status_message(const QString& text) { emit message(text); }

 signals:
  void changed();  // human layer edited (or undo/redo)
  void selection_changed();
  void hidden_changed();  // hidden_uids() changed
  void polygons_visibility_changed(bool visible);
  void zoom_changed(double zoom);
  void cursor_moved(double x, double y);  // image pixel coords
  void cursor_left();
  void message(const QString& text);
  void sam_prompt_changed();  // SAM points changed: main window sends a new request
  void sam_region_mode_changed(bool on);
  void sam_accepted();  // SAM polygon(s) added: main window returns to the Select tool

 protected:
  void wheelEvent(QWheelEvent* event) override;
  bool viewportEvent(QEvent* event) override;
  bool event(QEvent* event) override;
  void mousePressEvent(QMouseEvent* event) override;
  void mouseMoveEvent(QMouseEvent* event) override;
  void mouseReleaseEvent(QMouseEvent* event) override;
  void mouseDoubleClickEvent(QMouseEvent* event) override;
  void keyPressEvent(QKeyEvent* event) override;
  void keyReleaseEvent(QKeyEvent* event) override;
  void focusOutEvent(QFocusEvent* event) override;
  void leaveEvent(QEvent* event) override;
  bool focusNextPrevChild(bool next) override;

 private:
  void commit(const QString& text, std::optional<QSet<qint64>> select = std::nullopt, bool stamp_user = true);
  void schedule_rebuild(std::optional<QSet<qint64>> select = std::nullopt);
  void do_scheduled_rebuild();
  void clear_polygon_items();
  void on_scene_selection_changed();
  void apply_tool_cursor();
  bool insert_vertex_at(const QPointF& view_pos, double max_px = 12);
  void add_draft_point(QPointF sp);
  void update_draft(QPointF cursor);
  void add_sam_point(const QPointF& sp, int label);
  void sam_changed();
  void show_sam_candidate();
  void draw_sam_points();
  void clear_sam_preview();
  bool has_sam_prompt() const { return !sam_points_.empty() || sam_region_.has_value() || to_sam_.has_value(); }
  void show_to_sam();
  void show_sam_shapes(const std::vector<Points>& polys, const cv::Mat& mask, const QPointF& mask_xy,
                       const QColor& color);
  void set_seed_item_visible(bool visible);
  void add_region_point(QPointF sp);
  void close_region();
  void update_region_item(const QPointF* cursor = nullptr);
  Polygon* find_human(qint64 uid);
  // Distance tool: line from distance_a_ to `end` with its length in ft and in
  void update_distance(const QPointF& end);
  void clear_distance();

  QUndoStack* undo_stack_;
  QGraphicsPixmapItem* pixmap_item_ = nullptr;
  QSize img_size_;
  std::pair<double, double> scale_xy_{1.0, 1.0};
  Polygons ai_, human_, snapshot_;
  QHash<qint64, PolygonItem*> items_;     // human layer, by uid
  QHash<qint64, PolygonItem*> ai_items_;  // AI layer (MODE_AI), by uid

  DisplayMode mode_ = DisplayMode::Human;
  Tool tool_ = Tool::Select;
  int current_class_ = 0;
  QString user_;
  int fill_alpha_ = 60;
  const Polygons* compare_human_ = nullptr;  // set on the AI pane of the split view
  QGraphicsPathItem* ghost_ = nullptr;
  bool show_labels_ = true;
  bool clear_weather_ = true;
  QSet<int> hidden_classes_;
  QSet<qint64> hidden_uids_;  // human-layer polygons hidden one by one
  bool show_polygons_ = true;  // false = image only (hide/show distresses button)

  std::vector<QPointF> draft_;  // points while adding a polygon
  QGraphicsPathItem* draft_item_ = nullptr;
  std::vector<std::pair<QPointF, int>> sam_points_;  // (point, 1 include | 0 exclude)
  std::vector<QGraphicsPathItem*> sam_items_;         // point markers
  QGraphicsPixmapItem* sam_preview_ = nullptr;        // mask overlay
  QGraphicsPathItem* sam_outline_ = nullptr;
  std::vector<Points> sam_polys_;  // chosen candidate's polygon(s) (image px) for the current prompt
  bool region_mode_ = false;                       // SAM Region: clicks draw the region
  std::vector<QPointF> region_draft_;              // region points while drawing
  std::optional<std::vector<QPointF>> sam_region_;  // closed region (image px)
  QGraphicsPathItem* region_item_ = nullptr;
  std::optional<QPointF> distance_a_, distance_b_;  // Distance tool end points (image px)
  QGraphicsPathItem* distance_item_ = nullptr;
  QGraphicsSimpleTextItem* distance_label_ = nullptr;
  struct ToSamSeed {
    qint64 uid = 0;
    int cls = 0;
    Points px;  // image px
  };
  struct ToSamClick {  // one + / − click (parallel to sam_points_)
    QVector<SamCandidate> cands;
    int cand_i = 0;
    QPointF crop_xy;
    bool done = false;  // SAM answered
  };
  std::optional<ToSamSeed> to_sam_;
  std::vector<ToSamClick> to_sam_clicks_;
  QVector<SamCandidate> sam_cands_;
  int sam_cand_i_ = 0;
  int sam_detail_ = kDefaultSamDetail;
  QPointF sam_crop_xy_;
  std::optional<QPointF> pan_start_;
  bool space_down_ = false;
  QPointF last_scene_pos_;
  bool rebuilding_ = false;
  bool rebuild_pending_ = false;
  std::optional<QSet<qint64>> pending_select_;
  class QTimer* changed_timer_;
};

}  // namespace dr

Q_DECLARE_METATYPE(dr::SamCandidate)
