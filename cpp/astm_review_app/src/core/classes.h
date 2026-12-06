// Distress class table: ids, names, colors and merge thresholds from predict_v5_merge.py
// (class_id_to_info, *_C color constants, merge_area_thresholds) for ids 0-17, which are the ids the
// prediction pipeline (cpp/src/distress.h) writes to label files. Ids 18-26 are the ASTM D6433
// additions (bleeding, edge cracking, reflective cracking). 17 is the single Pothole class.
#pragma once

#include <QString>
#include <QStringList>

#include <vector>

namespace dr {

enum class Kind { Area, Length };  // ft^2, or linear ft via skeleton length

// Potholes are labeled as one class. The CSV reports its area plus counts by severity, where the
// severity of a pothole comes from its own area: L < 1 ft^2 <= M < 5.5 ft^2 <= H.
inline constexpr int kPotholeId = 17;
inline constexpr double kPotholeMediumFt2 = 1.0;
inline constexpr double kPotholeHighFt2 = 5.5;

struct DistressClass {
  int id;
  QString name;
  int b, g, r;  // display color, same as the *_C constants in predict_v5_merge.py
  Kind kind;
  int merge_area_threshold;  // pixels in 640x640 mask space
};

const std::vector<DistressClass>& all_classes();

// Class for an id; unknown ids get a grey placeholder so odd label files still display.
DistressClass class_get(int id);

// Id for a class name, or -1.
int class_id_by_name(const QString& name);

// Column order of predict.csv, as written by the C++ pipeline (csv_headers() in cpp/src/report.cpp).
const QStringList& csv_distress_columns();
const QStringList& csv_headers();

}  // namespace dr
