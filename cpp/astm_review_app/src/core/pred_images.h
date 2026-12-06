// Redraw the masked prediction overlays (Results_*/<agency>_res_<frame>.jpg) from reviewed labels.
// Rendering follows apply_transparent_mask_with_centered_label() in predict_v5_merge.py; the old
// overlay's EXIF (GPS etc.) and file times are kept.
#pragma once

#include "core/label_io.h"
#include "core/session.h"

#include <QByteArray>
#include <QString>
#include <QStringList>

#include <opencv2/core.hpp>

#include <functional>

namespace dr {

// Overlay of a frame: '*_res_<frame>.jpg' (with agency prefix) or 'res_<frame>.jpg' in its Results
// folder; empty if there is none.
QString find_prediction_image(const Frame& f);

// Resize `frame_bgr` to `out` and draw `polys` (normalized; pixel = norm * (sx, sy) in the frame) as
// 30% class-color masks with centered class names, like the pipeline. Weather-H/M/No are a clear mask
// with a 3 px class-color border instead of a fill.
cv::Mat render_prediction_overlay(const cv::Mat& frame_bgr, const Polygons& polys, double sx, double sy,
                                  cv::Size out);

// `dst` JPEG with the APP1 (EXIF/XMP) and APP13 (IPTC) segments of `src` inserted after its JFIF
// header. Returns `dst` unchanged if `src` has none or is not a JPEG.
QByteArray splice_jpeg_metadata(const QByteArray& src, const QByteArray& dst);

// Which frames to redraw: only those with reviewed labels, or every frame with labels (reviewed labels
// first, the AI labels otherwise).
enum class PredImageScope { Reviewed, All };

struct PredImageReport {
  int updated = 0;
  int from_reviewed = 0, from_ai = 0;  // label source of the updated images
  int skipped_no_overlay = 0;
  int skipped_no_labels = 0;  // All: neither labels_reviewed nor labels/<stem>.txt (AI labels missing)
  QStringList missing_labels;  // '<Results label>/<stem>' of those frames
  bool canceled = false;
  QStringList errors;
};

// Frames whose overlay update_prediction_images() would redraw for `scope`.
int count_prediction_updates(const Session& s, PredImageScope scope = PredImageScope::Reviewed);

// Redraw overlays in place. Reviewed: frames with labels_reviewed/<stem>.txt. All: also frames with
// only AI labels (labels/<stem>.txt); frames with neither are skipped, not drawn empty, since a missing
// AI label file means missing predictions. `progress(i, n)` returns true to cancel. Per-frame failures
// go to `errors`; the rest are still processed.
PredImageReport update_prediction_images(const Session& s, PredImageScope scope = PredImageScope::Reviewed,
                                         const std::function<bool(int, int)>& progress = {});

}  // namespace dr
