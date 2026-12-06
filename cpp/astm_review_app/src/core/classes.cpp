#include "core/classes.h"

namespace dr {

const std::vector<DistressClass>& all_classes() {
  // Index == id (the training export writes names in this order). Ids 0-17 are the ids the
  // prediction pipeline writes to label files; never renumber them. Pothole severity is not a
  // class: it is derived from each pothole's area when quantities are computed.
  static const std::vector<DistressClass> classes = {
      {0, "Alligator-H", 255, 0, 255, Kind::Area, 676},
      {1, "Alligator-L", 114, 128, 250, Kind::Length, 208},
      {2, "Alligator-M", 0, 0, 250, Kind::Area, 1352},
      {3, "Block-H", 45, 171, 205, Kind::Area, 11378},
      {4, "Block-L", 220, 245, 245, Kind::Area, 11378},
      {5, "Block-M", 0, 255, 255, Kind::Area, 11378},
      {6, "L-T-H", 0, 165, 255, Kind::Length, 208},
      {7, "L-T-L", 170, 252, 83, Kind::Length, 208},
      {8, "L-T-M", 0, 255, 0, Kind::Length, 208},
      {9, "Patch-H", 128, 0, 0, Kind::Area, 208},
      {10, "Patch-L", 255, 181, 77, Kind::Area, 208},
      {11, "Patch-M", 255, 0, 0, Kind::Area, 208},
      {12, "Ravel-H", 0, 63, 123, Kind::Area, 208},
      {13, "Ravel-M", 129, 166, 196, Kind::Area, 208},
      {14, "Weather-H", 110, 255, 110, Kind::Area, 416},
      {15, "Weather-M", 184, 205, 239, Kind::Area, 4096},
      {16, "Weather-No", 0, 200, 200, Kind::Area, 676},
      {kPotholeId, "Pothole", 0, 0, 200, Kind::Area, 208},
      {18, "Bleeding-H", 128, 128, 0, Kind::Area, 676},
      {19, "Bleeding-L", 238, 238, 175, Kind::Area, 676},
      {20, "Bleeding-M", 209, 206, 0, Kind::Area, 676},
      {21, "Edge-H", 147, 20, 255, Kind::Length, 208},
      {22, "Edge-L", 203, 192, 255, Kind::Length, 208},
      {23, "Edge-M", 180, 105, 255, Kind::Length, 208},
      {24, "Reflect-H", 130, 0, 75, Kind::Length, 208},
      {25, "Reflect-L", 221, 160, 221, Kind::Length, 208},
      {26, "Reflect-M", 211, 0, 148, Kind::Length, 208},
  };
  return classes;
}

DistressClass class_get(int id) {
  for (const auto& c : all_classes()) {
    if (c.id == id) return c;
  }
  return {id, QStringLiteral("Class-%1").arg(id), 160, 160, 160, Kind::Area, 0};
}

int class_id_by_name(const QString& name) {
  for (const auto& c : all_classes()) {
    if (c.name == name) return c.id;
  }
  return -1;
}

const QStringList& csv_distress_columns() {
  // The first 17 keep their predict.csv positions. "Pothole" is the area of class 17; Pothole-H/L/M
  // are counts of potholes binned by area and have no class of their own (like Weather-L).
  static const QStringList cols = {
      "Alligator-H", "Alligator-L", "Alligator-M", "Block-H",    "Block-L",    "Block-M",
      "L-T-H",       "L-T-L",       "L-T-M",       "Patch-H",    "Patch-L",    "Patch-M",
      "Ravel-H",     "Ravel-M",     "Weather-H",   "Weather-L",  "Weather-M",  "Pothole",
      "Pothole-H",   "Pothole-L",   "Pothole-M",   "Bleeding-H", "Bleeding-L", "Bleeding-M",
      "Edge-H",      "Edge-L",      "Edge-M",      "Reflect-H",  "Reflect-L",  "Reflect-M",
  };
  return cols;
}

const QStringList& csv_headers() {
  static const QStringList headers = QStringList{"Image-Name"} + csv_distress_columns() +
                                     QStringList{"Latitude", "Longitude", "Width", "Length"};
  return headers;
}

}  // namespace dr
