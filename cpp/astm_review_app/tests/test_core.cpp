// Port of review_app/tests/test_core.py, plus checks of the Python-compatible formatting helpers.
#include "core/app_settings.h"
#include "core/classes.h"
#include "core/exports.h"
#include "core/expiry.h"
#include "core/label_io.h"
#include "core/patch_clean.h"
#include "core/pred_images.h"
#include "core/presence.h"
#include "core/pyfmt.h"
#include "core/qa.h"
#include "core/quantities.h"
#include "core/session.h"
#include "core/weather.h"

#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QSettings>
#include <QTemporaryDir>

#include <gtest/gtest.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <memory>
#include <cmath>
#include <thread>

#ifdef Q_OS_WIN
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#endif

using namespace dr;

namespace {

const QString kSample = QStringLiteral(DR_REPO_ROOT
                                       "/outputimages/2026-9-18Chico/GX010382.MP4/processed_frames/Results_09-22-2026");

bool have_sample() { return QFileInfo(kSample).isDir(); }

#define NEEDS_SAMPLE() \
  if (!have_sample()) GTEST_SKIP() << "sample Results folder not present"

Polygon square(double x0, double y0, double s, int cls = 0, std::optional<int> origin = std::nullopt) {
  Polygon p;
  p.cls = cls;
  p.pts = {{x0, y0}, {x0 + s, y0}, {x0 + s, y0 + s}, {x0, y0 + s}};
  p.origin = origin;
  return p;
}

// Copy the sample Results folder without reviewed outputs (like the pytest `sample_copy` fixture).
QString sample_copy(const QTemporaryDir& tmp) {
  const QString dst = tmp.path() + "/Results_sample";
  QDirIterator it(kSample, QDir::Files, QDirIterator::Subdirectories);
  while (it.hasNext()) {
    const QString src = it.next();
    const QString rel = QDir(kSample).relativeFilePath(src);
    if (rel.startsWith("labels_reviewed") || rel == "review_status.json" || rel.startsWith("predict_reviewed.")) continue;
    QDir().mkpath(QFileInfo(dst + u'/' + rel).absolutePath());
    QFile::copy(src, dst + u'/' + rel);
  }
  return dst;
}

QString read_text(const QString& path) {
  QFile f(path);
  f.open(QIODevice::ReadOnly);
  return QString::fromUtf8(f.readAll());
}

}  // namespace

// ---- python formatting ---------------------------------------------------------------------

TEST(PyFmt, RoundHalfEvenLikePython) {
  EXPECT_DOUBLE_EQ(py_round(0.25, 1), 0.2);   // exact tie -> even
  EXPECT_DOUBLE_EQ(py_round(0.35, 1), 0.3);   // 0.35 is 0.34999... in binary
  EXPECT_DOUBLE_EQ(py_round(2.675, 2), 2.67);
  EXPECT_DOUBLE_EQ(py_round(-1.25, 1), -1.2);
  EXPECT_DOUBLE_EQ(py_round(12.345678, 1), 12.3);
}

TEST(PyFmt, FloatStrLikePython) {
  EXPECT_EQ(py_float_str(12.0), "12.0");
  EXPECT_EQ(py_float_str(0.1), "0.1");
  EXPECT_EQ(py_float_str(-0.0), "-0.0");
  EXPECT_EQ(py_float_str(1e-05), "1e-05");
  EXPECT_EQ(py_float_str(1.5e16), "1.5e+16");
  EXPECT_EQ(py_float_str(123456.7), "123456.7");
  EXPECT_EQ(py_float_str(0.1 + 0.2), "0.30000000000000004");
  EXPECT_EQ(fmt_quantity(12.0), "12");
  EXPECT_EQ(fmt_quantity(1000000.0), "1000000");
  EXPECT_EQ(fmt_quantity(3.5), "3.5");
  // Python f'{v:.6f}' reference values (correct rounding of the binary value)
  EXPECT_EQ(fixed(0.1234565, 6), "0.123456");
  EXPECT_EQ(fixed(1.0000005, 6), "1.000001");
  EXPECT_EQ(fixed(0.3333335, 6), "0.333334");
  EXPECT_EQ(fixed(5e-07, 6), "0.000000");
}

TEST(PyFmt, NaturalSort) {
  EXPECT_TRUE(natural_less("frame_2", "frame_10"));
  EXPECT_FALSE(natural_less("frame_10", "frame_2"));
  EXPECT_TRUE(natural_less("Results_09-21-2026", "Results_09-22-2026"));
  EXPECT_TRUE(natural_less("a", "B"));
  EXPECT_TRUE(natural_less("x9", "x09a"));
}

TEST(PyFmt, CsvRoundTrip) {
  EXPECT_EQ(csv_row({"a", "b,c", "d\"e", ""}), "a,\"b,c\",\"d\"\"e\",\r\n");
  EXPECT_EQ(csv_row({""}), "\"\"\r\n");
  auto rows = csv_parse("h1,h2\r\n1,\"x,y\"\n\n2,\"q\"\"r\"\n");
  ASSERT_EQ(rows.size(), 3u);
  EXPECT_EQ(rows[1], (QStringList{"1", "x,y"}));
  EXPECT_EQ(rows[2], (QStringList{"2", "q\"r"}));
}

TEST(PyFmt, JsonEnsureAscii) { EXPECT_EQ(json_string(QString::fromUtf8("é\"\n")), "\"\\u00e9\\\"\\n\""); }

// ---- label io -------------------------------------------------------------------------------

TEST(LabelIo, RoundtripRealFiles) {
  NEEDS_SAMPLE();
  QTemporaryDir tmp;
  const auto files = QDir(kSample + "/labels").entryList({"*.txt"}, QDir::Files);
  ASSERT_FALSE(files.isEmpty());
  for (const QString& name : files) {
    Polygons polys = read_labels(kSample + "/labels/" + name);
    const QString out = tmp.path() + "/x.txt";
    write_labels(out, polys);
    Polygons again = read_labels(out);
    ASSERT_EQ(again.size(), polys.size());
    for (size_t i = 0; i < polys.size(); ++i) {
      EXPECT_EQ(again[i].cls, polys[i].cls);
      ASSERT_EQ(again[i].pts.size(), polys[i].pts.size());
      for (size_t k = 0; k < polys[i].pts.size(); ++k) {
        EXPECT_NEAR(again[i].pts[k].x, polys[i].pts[k].x, 1e-6);
        EXPECT_NEAR(again[i].pts[k].y, polys[i].pts[k].y, 1e-6);
      }
    }
  }
}

TEST(LabelIo, BadLinesAreSkipped) {
  QTemporaryDir tmp;
  const QString f = tmp.path() + "/l.txt";
  atomic_write_text(f, "0 0.1 0.1 0.2 0.1 0.2 0.2\n\nnonsense\n3 0.1 0.2\n");
  Polygons polys = read_labels(f);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].origin, 0);
}

TEST(LabelIo, FormatEmpty) { EXPECT_EQ(format_labels({}), ""); }

// ---- qa ------------------------------------------------------------------------------------

TEST(Qa, Iou) {
  Polygon a = square(0.1, 0.1, 0.2);
  EXPECT_NEAR(polygon_iou(a.pts, a.pts), 1.0, 1e-9);
  Polygon b = square(0.2, 0.1, 0.2);  // half overlap -> 1/3
  EXPECT_NEAR(polygon_iou(a.pts, b.pts), 1.0 / 3, 0.02);
  EXPECT_EQ(polygon_iou(a.pts, square(0.6, 0.6, 0.1).pts), 0.0);
}

TEST(Qa, MatchIdenticalAllTp) {
  Polygons ai = {square(0.1, 0.1, 0.2, 0), square(0.5, 0.5, 0.2, 7)};
  Polygons human = {ai[0].copy(), ai[1].copy()};
  FrameMatch m = match(ai, human);
  EXPECT_EQ(m.per_class.find(0)->tp, 1);
  EXPECT_EQ(m.per_class.find(7)->tp, 1);
  for (const auto& [cls, cs] : m.per_class.items()) {
    EXPECT_EQ(cs.fp, 0);
    EXPECT_EQ(cs.fn, 0);
  }
}

TEST(Qa, MatchDeletedIsFpAddedIsFnReclassified) {
  Polygons ai = {square(0.1, 0.1, 0.2, 0), square(0.5, 0.5, 0.2, 7)};
  Polygons human = {square(0.5, 0.5, 0.2, 8), square(0.7, 0.1, 0.1, 11)};
  FrameMatch m = match(ai, human);
  EXPECT_EQ(m.per_class.find(0)->fp, 1);   // deleted
  EXPECT_EQ(m.per_class.find(11)->fn, 1);  // added
  EXPECT_EQ(m.per_class.find(7)->fp, 1);
  EXPECT_EQ(m.per_class.find(8)->fn, 1);
  EXPECT_EQ(m.reclassified, 1);
}

TEST(Qa, EditStatusWithOrigins) {
  Polygons ai = {square(0.1, 0.1, 0.2, 0), square(0.5, 0.5, 0.2, 7), square(0.3, 0.6, 0.1, 11)};
  Polygons human;
  for (int i = 0; i < 3; ++i) {
    human.push_back(ai[i].copy());
    human.back().origin = i;
  }
  human[1].pts[0].x += 0.01;  // modified
  human[1].pts[0].y += 0.01;
  human[2].cls = 10;  // reclassified
  human.erase(human.begin());  // deleted
  human.push_back(square(0.8, 0.8, 0.1, 5));  // added
  human.back().source = kSourceAdded;
  EditCounts c = edit_counts(ai, human);
  EXPECT_EQ(c.added, 1);
  EXPECT_EQ(c.deleted, 1);
  EXPECT_EQ(c.modified, 1);
  EXPECT_EQ(c.reclassified, 1);
  EXPECT_EQ(c.unchanged, 0);
}

TEST(Qa, EditStatusWithoutOriginsFallsBackToIou) {
  Polygons ai = {square(0.1, 0.1, 0.2, 0), square(0.5, 0.5, 0.2, 7)};
  Polygons human = {square(0.1, 0.1, 0.2, 0)};
  EditCounts c = edit_counts(ai, human);
  EXPECT_EQ(c.unchanged, 1);
  EXPECT_EQ(c.deleted, 1);
}

TEST(Qa, SamPolygonsCountAsAdded) {
  Polygon t;
  t.cls = 7;
  t.pts = {{0.1, 0.1}, {0.2, 0.1}, {0.2, 0.2}};
  Polygons ai = {t};
  Polygons human = {ai[0].copy()};
  human[0].origin = 0;
  Polygon sam = t.copy();
  sam.origin.reset();
  sam.source = kSourceSam;
  human.push_back(sam);
  EditCounts c = edit_counts(ai, human);
  EXPECT_EQ(c.added, 1);
  EXPECT_EQ(c.unchanged, 1);
}

// ---- quantities -------------------------------------------------------------------------------

TEST(Quantities, AreaUnits) {
  // a 0.5 x 0.5 square on a 1200 px image is 600 x 600 px = 6 x 6 ft = 36 ft^2
  Flags f;
  f.convert_LT_to_Block = false;
  Quantities q = compute({square(0.25, 0.25, 0.5, 11)}, 1200, 1200, f);
  EXPECT_NEAR(q["Patch-M"], 36, 0.5);
  EXPECT_NEAR(q["Weather-L"], 144 - 36, 0.5);
}

TEST(Quantities, CrackLengthUnits) {
  Polygon p;
  p.cls = 7;
  p.pts = {{0.25, 0.5}, {0.75, 0.5}, {0.75, 0.51}, {0.25, 0.51}};
  Flags f;
  f.convert_LT_to_Block = false;
  EXPECT_NEAR(compute({p}, 1200, 1200, f)["L-T-L"], 6, 0.3);
}

Polygon band(double x0, double y0, double x1, double y1, int cls) {
  Polygon p;
  p.cls = cls;
  p.pts = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
  return p;
}

TEST(Classes, TableIsStable) {
  // Label files store ids, so ids 0-17 must never move; Bleeding, Edge and Reflect follow at 18-26
  const auto& cs = all_classes();
  ASSERT_EQ(cs.size(), 27u);
  for (size_t i = 0; i < cs.size(); ++i) EXPECT_EQ(cs[i].id, static_cast<int>(i));
  EXPECT_EQ(class_get(0).name, "Alligator-H");
  EXPECT_EQ(class_get(7).name, "L-T-L");
  EXPECT_EQ(class_get(11).name, "Patch-M");
  EXPECT_EQ(class_get(16).name, "Weather-No");
  const QStringList added = {"Pothole", "Bleeding-H", "Bleeding-L", "Bleeding-M", "Edge-H",
                             "Edge-L",  "Edge-M",     "Reflect-H",  "Reflect-L",  "Reflect-M"};
  for (int i = 0; i < added.size(); ++i) EXPECT_EQ(class_get(17 + i).name, added[i]);
  EXPECT_EQ(class_id_by_name("Pothole"), kPotholeId);
  // derived columns, not classes
  const QStringList derived = {"Weather-L", "Pothole-H", "Pothole-L", "Pothole-M"};
  for (const QString& d : derived) EXPECT_EQ(class_id_by_name(d), -1) << d.toStdString();
  for (int id : {17, 18, 19, 20}) EXPECT_EQ(class_get(id).kind, Kind::Area);
  for (int id : {21, 22, 23, 24, 25, 26}) EXPECT_EQ(class_get(id).kind, Kind::Length);

  const QStringList& cols = csv_distress_columns();
  EXPECT_EQ(cols.size(), 30);
  EXPECT_EQ(csv_headers().size(), 35);
  EXPECT_EQ(cols.indexOf("Bleeding-M") + 1, cols.indexOf("Edge-H"));
  EXPECT_EQ(cols.indexOf("Edge-M") + 1, cols.indexOf("Reflect-H"));
  EXPECT_EQ(cols.indexOf("Pothole") + 1, cols.indexOf("Pothole-H"));
  for (const QString& c : cols) {
    if (!derived.contains(c)) {
      EXPECT_GE(class_id_by_name(c), 0) << c.toStdString();
    }
  }
  for (const auto& c : cs) {
    if (c.name != QLatin1String("Weather-No")) {
      EXPECT_TRUE(cols.contains(c.name)) << c.name.toStdString();
    }
  }
}

TEST(Quantities, PotholeAreaAndCountsBySize) {
  // One Pothole class; severity comes from each polygon's area: L < 1 ft^2 <= M < 5.5 ft^2 <= H.
  // A square of side s on a 1200 px frame is (12 s)^2 ft^2: 0.36, 1.44, 5.2, 5.76 and 12.96 ft^2.
  const Polygons polys = {square(0.02, 0.02, 0.05, kPotholeId), square(0.1, 0.02, 0.1, kPotholeId),
                          square(0.25, 0.02, 0.19, kPotholeId), square(0.5, 0.02, 0.2, kPotholeId),
                          square(0.02, 0.4, 0.3, kPotholeId),   square(0.5, 0.5, 0.2, 11)};
  Quantities q = compute(polys, 1200, 1200);
  EXPECT_NEAR(q["Pothole"], 0.36 + 1.44 + 5.2 + 5.76 + 12.96, 0.5);
  EXPECT_DOUBLE_EQ(q["Pothole-L"], 1);
  EXPECT_DOUBLE_EQ(q["Pothole-M"], 2);
  EXPECT_DOUBLE_EQ(q["Pothole-H"], 2);
  // Overlapping potholes are two potholes, but the shared area is counted once
  q = compute({square(0.1, 0.1, 0.1, kPotholeId), square(0.1, 0.1, 0.1, kPotholeId)}, 1200, 1200);
  EXPECT_NEAR(q["Pothole"], 1.44, 0.1);
  EXPECT_DOUBLE_EQ(q["Pothole-M"], 2);
  Flags off;
  off.run_pothole = false;
  q = compute(polys, 1200, 1200, off);
  for (const char* k : {"Pothole", "Pothole-H", "Pothole-L", "Pothole-M"}) EXPECT_DOUBLE_EQ(q[k], 0) << k;
  const auto [v, unit] = polygon_size(polys[3], MaskGeom());
  EXPECT_NEAR(v, 5.76, 0.2);
  EXPECT_EQ(unit, QStringLiteral("ft²"));
}

TEST(Quantities, BleedingAreaReflectLength) {
  Flags f;
  f.convert_LT_to_Block = false;
  // 6 x 6 ft bleeding square; it is not a surface class, so Weather-L stays the whole frame
  Quantities q = compute({square(0.25, 0.25, 0.5, class_id_by_name("Bleeding-M"))}, 1200, 1200, f);
  EXPECT_NEAR(q["Bleeding-M"], 36, 0.5);
  EXPECT_NEAR(q["Weather-L"], 144, 0.01);
  // 6 ft long, 0.12 ft wide reflective crack
  const Polygon crack = band(0.5, 0.25, 0.51, 0.75, class_id_by_name("Reflect-L"));
  q = compute({crack}, 1200, 1200, f);
  EXPECT_NEAR(q["Reflect-L"], 6, 0.5);
  // edge cracking is a length too
  const Polygon edge = band(0.02, 0.25, 0.03, 0.75, class_id_by_name("Edge-M"));
  q = compute({edge}, 1200, 1200, f);
  EXPECT_NEAR(q["Edge-M"], 6, 0.5);
  EXPECT_DOUBLE_EQ(q["Reflect-L"], 0);
  EXPECT_EQ(polygon_size(edge, MaskGeom()).second, QStringLiteral("ft"));
  EXPECT_EQ(polygon_size(crack, MaskGeom()).second, QStringLiteral("ft"));
}

TEST(Quantities, TallFrameArea) {
  // 1200 x 6000 px = 12 x 60 ft; y normalized by width runs to 5. 9.6 x 48 ft patch below the first 12 ft
  Flags f;
  f.convert_LT_to_Block = false;
  const Polygon p = band(0.1, 0.5, 0.9, 4.5, class_id_by_name("Patch-M"));
  const Quantities q = compute({p}, 1200, 6000, f, MaskGeom{1200, 1.0, 6000});
  EXPECT_NEAR(q["Patch-M"], 460.8, 1.0);
  EXPECT_NEAR(q["Weather-L"], 720 - 460.8, 1.0);
  EXPECT_DOUBLE_EQ(q["Length"], 60);
  const auto [v, unit] = polygon_size(p, MaskGeom{1200, 1.0, 6000});
  EXPECT_NEAR(v, 460.8, 1.0);
  EXPECT_EQ(unit, QStringLiteral("ft²"));
}

TEST(Quantities, TallFrameCrack) {
  // 40 ft long, 0.12 ft wide L-T-L strip running down a 12 x 60 ft frame
  Flags f;
  f.convert_LT_to_Block = false;
  const Polygon p = band(0.5, 0.5, 0.51, 0.5 + 40.0 / 12, class_id_by_name("L-T-L"));
  EXPECT_NEAR(compute({p}, 1200, 6000, f, MaskGeom{1200, 1.0, 6000})["L-T-L"], 40, 0.5);
}

TEST(Quantities, ImageLabelSpaceAspect) {
  // Same patch as TallFrameArea with y normalized by the height (6000 px): y_aspect = 5
  Flags f;
  f.convert_LT_to_Block = false;
  const Polygon p = band(0.1, 0.1, 0.9, 0.9, class_id_by_name("Patch-M"));
  EXPECT_NEAR(compute({p}, 1200, 6000, f, MaskGeom{1200, 5.0, 6000})["Patch-M"], 460.8, 1.0);
}

TEST(Quantities, WideFrameArea) {
  // 2400 x 2400 px = 24 x 24 ft; a 0.5 x 0.5 square is 12 x 12 ft
  Flags f;
  f.convert_LT_to_Block = false;
  const Quantities q = compute({square(0.25, 0.25, 0.5, 11)}, 2400, 2400, f, MaskGeom{2400, 1.0, 2400});
  EXPECT_NEAR(q["Patch-M"], 144, 1.0);
  EXPECT_NEAR(q["Weather-L"], 576 - 144, 1.0);
}

TEST(Quantities, LargeAreaBeyond144) {
  // A 200 ft stitched frame almost fully weathered: far more than 144 ft^2
  Flags f;
  const Polygon p = band(0, 0, 1, 200.0 / 12, class_id_by_name("Weather-M"));
  const Quantities q = compute({p}, 1200, 20000, f, MaskGeom{1200, 1.0, 20000});
  EXPECT_NEAR(q["Weather-M"], 2400, 5);
  EXPECT_NEAR(q["Weather-L"], 0, 5);
}

TEST(Quantities, PatchHCounted) { EXPECT_GT(compute({square(0.25, 0.25, 0.5, 9)}, 1200, 1200)["Patch-H"], 30); }

TEST(Quantities, SkeletonOfRectangleLikeSkimage) {
  // Expected pixels are skimage.morphology.skeletonize's output for the same rectangle
  cv::Mat m = cv::Mat::zeros(12, 20, CV_8U);
  m(cv::Rect(2, 3, 15, 6)).setTo(1);
  cv::Mat s = skeletonize(m);
  EXPECT_EQ(cv::countNonZero(s), 12);
  EXPECT_EQ(s.at<uint8_t>(6, 3), 1);
  EXPECT_EQ(s.at<uint8_t>(6, 4), 1);
  for (int c = 5; c <= 14; ++c) EXPECT_EQ(s.at<uint8_t>(5, c), 1) << c;
}

TEST(Quantities, MatchPredictCsvOnUneditedFrames) {
  // Recomputing from the AI labels should reproduce predict.csv. The pipeline measures its merged
  // masks before contour-simplifying them into labels, so allow 0.25 ft of slack.
  // The pipeline adds hole areas instead of subtracting them, so frames whose area masks have holes
  // are expected to differ and are skipped.
  NEEDS_SAMPLE();
  Session s(kSample);
  ResultsDir& res = *s.results[0];
  const auto has_holes = [](const Polygons& polys) {
    for (const auto& c : all_classes()) {
      if (c.kind != Kind::Area) continue;
      std::vector<std::vector<cv::Point>> contours;
      std::vector<cv::Vec4i> hierarchy;
      cv::Mat mask = rasterize(polys, c.id);
      if (mask.empty()) continue;
      cv::findContours(mask, contours, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);
      for (const auto& h : hierarchy) {
        if (h[3] >= 0) return true;
      }
    }
    return false;
  };
  int checked = 0, skipped = 0;
  QStringList mismatches;
  for (const auto& fr : res.frames) {
    auto it = res.csv_rows.constFind(fr->stem);
    if (it == res.csv_rows.constEnd()) continue;
    const Polygons ai = s.ai_polygons(*fr);
    if (has_holes(ai)) {
      ++skipped;
      continue;
    }
    Quantities q = frame_quantities(s, *fr, ai, Flags());
    for (const QString& k : csv_distress_columns() + QStringList{"Width", "Length"}) {
      const double expected = it->value(k).toDouble();
      // The pipeline takes 144 ft^2 as the frame area, so its Weather-L is wrong for frames longer
      // than 12 ft and can go negative for short ones; the app uses width x length and clamps at 0
      if (k == QLatin1String("Weather-L") && (it->value("Length").toDouble() > 12 || expected < 0)) continue;
      if (std::fabs(q[k] - expected) > 0.25) {
        mismatches << QStringLiteral("%1 %2: csv %3, got %4").arg(fr->stem, k).arg(expected).arg(q[k]);
      }
    }
    ++checked;
  }
  EXPECT_EQ(checked + skipped, static_cast<int>(res.frames.size()));
  EXPECT_GT(checked, 0);
  EXPECT_TRUE(mismatches.isEmpty()) << mismatches.join("\n").toStdString();
}

// ---- session / export ----------------------------------------------------------------------------

TEST(Session, ReviewRoundtrip) {
  NEEDS_SAMPLE();
  QTemporaryDir tmp;
  const QString copy = sample_copy(tmp);
  Session s(copy);
  ASSERT_EQ(s.frames.size(), 29u);
  EXPECT_EQ(s.results[0]->csv_rows.size(), 29);
  Frame& fr = *s.frames[2];
  Polygons human = s.human_polygons(fr);
  EXPECT_FALSE(s.has_reviewed_labels(fr));
  Polygon added = square(0.1, 0.1, 0.3, 11);
  added.source = kSourceAdded;
  human.push_back(added);
  human.erase(human.begin());
  s.mark_reviewed(fr, human, "tester");

  Session s2(copy);
  Frame& fr2 = *s2.frames[2];
  EXPECT_TRUE(fr2.is_reviewed());
  EXPECT_EQ(fr2.status().value("reviewer").toString(), "tester");
  const QJsonObject edits = fr2.status().value("edits").toObject();
  EXPECT_EQ(edits.value("added").toInt(), 1);
  EXPECT_EQ(edits.value("deleted").toInt(), 1);
  EXPECT_EQ(edits.value("modified").toInt(), 0);
  EXPECT_EQ(edits.value("reclassified").toInt(), 0);
  Polygons reloaded = s2.human_polygons(fr2);
  ASSERT_EQ(reloaded.size(), human.size());
  for (size_t i = 0; i < human.size(); ++i) EXPECT_EQ(reloaded[i].origin, human[i].origin);

  QStringList paths = export_reviewed_results(s2, Flags());
  auto rows = csv_parse(read_text(paths[0]));
  ASSERT_EQ(rows.size(), 30u);  // header + 29
  const QStringList& header = rows[0];
  EXPECT_EQ(rows[3][header.indexOf("Review-Status")], kReviewed);
  EXPECT_GT(rows[3][header.indexOf("Patch-M")].toDouble(), 10);
  for (const char* k : {"Pothole", "Pothole-H", "Pothole-L", "Pothole-M", "Edge-M", "Reflect-M"}) {
    EXPECT_TRUE(header.contains(k)) << k;
  }
  ASSERT_EQ(paths.size(), 1);
  EXPECT_FALSE(QFileInfo::exists(copy + "/predict_reviewed.json"));

  QaReport report = compute_qa(s2, Flags());
  EXPECT_EQ(report.reviewed, 1);
  EXPECT_EQ(export_qa(report, tmp.path() + "/qa").size(), 2);
  EXPECT_EQ(export_training_set(s2, tmp.path() + "/train"), 1);
  EXPECT_TRUE(read_text(tmp.path() + "/train/data.yaml").contains("names: ['Alligator-H', "));
  EXPECT_TRUE(read_text(tmp.path() + "/train/data.yaml").contains("nc: 27"));
  EXPECT_EQ(export_training_set(s2, tmp.path() + "/train_canceled", [](int, int) { return true; }), 0);
  EXPECT_TRUE(QFileInfo::exists(tmp.path() + "/train_canceled/data.yaml"));

  s2.reset_to_ai(fr2);
  EXPECT_FALSE(Session(copy).frames[2]->is_reviewed());
}

TEST(Exports, LegacyPotholeColumn) {
  // A predict.csv with one "Pothole" column and no counts by size: the column is not trusted, and
  // the pothole area and counts come from the AI labels instead
  NEEDS_SAMPLE();
  QTemporaryDir tmp;
  const QString copy = sample_copy(tmp);
  auto rows = csv_parse(read_text(copy + "/predict.csv"));
  ASSERT_GT(rows.size(), 1u);
  const int col = rows[0].indexOf("Pothole");
  ASSERT_GE(col, 0);
  ASSERT_FALSE(rows[0].contains("Pothole-M"));
  QStringList lines;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (i > 0) rows[i][col] = QStringLiteral("3");
    lines << rows[i].join(u',');
  }
  QFile f(copy + "/predict.csv");
  ASSERT_TRUE(f.open(QIODevice::WriteOnly | QIODevice::Truncate));
  f.write((lines.join(u'\n') + u'\n').toUtf8());
  f.close();

  Session s(copy);
  Quantities q = ai_quantities(s, *s.frames[0], Flags());
  for (const char* k : {"Pothole", "Pothole-H", "Pothole-L", "Pothole-M"}) EXPECT_DOUBLE_EQ(q[k], 0) << k;

  // a 0.2 x 0.2 pothole in the AI labels: 0.2 of the 12 ft width squared is 5.76 ft^2, so it is a Pothole-H
  QFile lbl(s.frames[0]->ai_label_path);
  ASSERT_TRUE(lbl.open(QIODevice::WriteOnly | QIODevice::Append));
  lbl.write("\n17 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6\n");
  lbl.close();
  Session s2(copy);
  q = ai_quantities(s2, *s2.frames[0], Flags());
  EXPECT_NEAR(q["Pothole"], 5.76, 0.3);
  EXPECT_DOUBLE_EQ(q["Pothole-H"], 1);
  EXPECT_DOUBLE_EQ(q["Pothole-L"] + q["Pothole-M"], 0);
  EXPECT_DOUBLE_EQ(q["Bleeding-H"], 0);
  EXPECT_DOUBLE_EQ(q["Reflect-L"], 0);
}

TEST(Session, DeleteFrameMovesFilesAndDropsRows) {
  QTemporaryDir tmp;
  const QString r = tmp.path() + "/Results_x";
  const QString a = "Loc__GX01.MP4__st_td_frame_0", b = "Loc__GX01.MP4__st_td_frame_1";
  for (const QString& stem : {a, b}) {
    atomic_write_text(r + "/images/" + stem + ".jpg", "img");
    atomic_write_text(r + "/labels/" + stem + ".txt", "0 0.1 0.1 0.2 0.1 0.2 0.2\n");
  }
  atomic_write_text(r + "/labels_reviewed/" + a + ".txt", "1 0.1 0.1 0.2 0.1 0.2 0.2\n");
  atomic_write_text(r + "/res_st_td_frame_0.jpg", "overlay");
  atomic_write_text(r + "/res_st_td_frame_1.jpg", "overlay");
  atomic_write_text(r + "/predict.csv", QStringLiteral("Image-Name,L-T-L,Latitude\r\n"
                                                       "out/res_st_td_frame_0.jpg,1.5,39.7\r\n"
                                                       "out/res_st_td_frame_1.jpg,2.5\r\n"));
  atomic_write_text(r + "/predict.json", QStringLiteral("{\n    \"video_info\": {\n        \"video_path\": \"v.MP4\",\n"
                                                        "        \"video_creation_time\": \"t\"\n    },\n"
                                                        "    \"frame_data\": []\n}"));
  // A frame deleted before (and restored) leaves its image in _deleted/ already.
  atomic_write_text(r + "/_deleted/images/" + a + ".jpg", "older");

  Session s(r);
  ASSERT_EQ(s.frames.size(), 2u);
  s.results[0]->update_status(a, {{"status", kReviewed}});
  s.results[0]->update_status(b, {{"status", kReviewed}});
  EXPECT_TRUE(s.delete_frame(0).isEmpty());

  ASSERT_EQ(s.frames.size(), 1u);
  EXPECT_EQ(s.frames[0]->stem, b);
  EXPECT_EQ(s.results[0]->frames.size(), 1u);
  EXPECT_FALSE(s.results[0]->csv_rows.contains(a));
  EXPECT_TRUE(s.results[0]->csv_rows.contains(b));
  for (const QString& rel : {"images/" + a + ".jpg", "labels/" + a + ".txt", "labels_reviewed/" + a + ".txt",
                             QStringLiteral("res_st_td_frame_0.jpg")}) {
    EXPECT_FALSE(QFileInfo::exists(r + u'/' + rel)) << rel.toStdString();
    if (!rel.startsWith("images/")) {
      EXPECT_TRUE(QFileInfo::exists(r + "/_deleted/" + rel)) << rel.toStdString();
    }
  }
  EXPECT_EQ(read_text(r + "/_deleted/images/" + a + ".jpg"), "older");
  EXPECT_EQ(QDir(r + "/_deleted/images").entryList(QDir::Files).size(), 2);  // the new one has a time suffix
  EXPECT_TRUE(QFileInfo::exists(r + "/images/" + b + ".jpg"));

  Session fresh(r);
  ASSERT_EQ(fresh.frames.size(), 1u);
  EXPECT_TRUE(fresh.results[0]->frame_status(a).isEmpty());
  EXPECT_TRUE(fresh.frames[0]->is_reviewed());
  EXPECT_EQ(read_text(r + "/predict.csv"), "Image-Name,L-T-L,Latitude\r\nout/res_st_td_frame_1.jpg,2.5\r\n");
  EXPECT_EQ(read_text(r + "/predict.json"),
            "{\n    \"video_info\": {\n        \"video_path\": \"v.MP4\",\n        \"video_creation_time\": \"t\"\n    },\n"
            "    \"frame_data\": [\n        {\n            \"Image-Name\": \"out/res_st_td_frame_1.jpg\",\n"
            "            \"L-T-L\": \"2.5\",\n            \"Latitude\": null\n        }\n    ]\n}");

  // a CSV with '\n' line endings keeps them
  atomic_write_text(r + "/predict.csv", QStringLiteral("Image-Name,L-T-L\nout/res_st_td_frame_1.jpg,2.5\n"));
  Session s3(r);
  ASSERT_EQ(s3.frames.size(), 1u);
  s3.delete_frame(0);  // only the session may refuse a last frame; the core deletes it
  EXPECT_EQ(read_text(r + "/predict.csv"), "Image-Name,L-T-L\n");
  EXPECT_TRUE(read_text(r + "/predict.json").endsWith("\"frame_data\": []\n}"));
}

// ---- keeping vertices inside the image ------------------------------------------------------------

TEST(LabelIo, FitInsideShiftsWithoutDistortion) {
  Points pts = {{0.9, 0.2}, {1.1, 0.2}, {1.1, 0.4}};  // sticks out on the right
  Points out = fit_inside(pts, 1.0, 1.0);
  EXPECT_NEAR(std::max({out[0].x, out[1].x, out[2].x}), 1.0, 1e-12);
  for (size_t i = 1; i < pts.size(); ++i) {
    EXPECT_NEAR(out[i].x - out[i - 1].x, pts[i].x - pts[i - 1].x, 1e-12);
    EXPECT_NEAR(out[i].y - out[i - 1].y, pts[i].y - pts[i - 1].y, 1e-12);
  }
}

TEST(LabelIo, FitInsideClipsShapesLargerThanImage) {
  Points out = fit_inside({{-0.2, 0.1}, {1.3, 0.1}, {0.5, 0.5}}, 1.0, 1.0);
  EXPECT_EQ(std::min({out[0].x, out[1].x, out[2].x}), 0.0);
  EXPECT_EQ(std::max({out[0].x, out[1].x, out[2].x}), 1.0);
}

TEST(LabelIo, TallImageYAboveOneIsKept) {
  // width-normalized labels on a tall stitched frame: y may exceed 1
  QTemporaryDir tmp;
  Polygon p;
  p.cls = 3;
  p.pts = {{0.1, 1.5}, {0.5, 1.5}, {0.5, 2.0}};
  const QString f = tmp.path() + "/l.txt";
  write_labels(f, {p});
  Polygons back = read_labels(f);
  ASSERT_EQ(back.size(), 1u);
  for (size_t k = 0; k < p.pts.size(); ++k) EXPECT_NEAR(back[0].pts[k].y, p.pts[k].y, 1e-6);
}

// ---- expiry -------------------------------------------------------------------------------------------

namespace {

expiry::Config cfg_365() {
  expiry::Config c;
  c.build_date = QDate(2026, 1, 1);
  c.expires_on = c.build_date.addDays(365);  // 2027-01-01
  c.contact = "the admin";
  return c;
}

TEST(Settings, MigratesLegacyOnce) {
  // First start after the rename: the old "MTC" settings (and the expiry record in them) are copied
  QTemporaryDir tmp;
  QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, tmp.path() + "/settings");
  const auto open = [](const QString& org, const QString& app) {
    return std::make_unique<QSettings>(QSettings::IniFormat, QSettings::UserScope, org, app);
  };
  {
    auto from = open(kLegacySettingsOrg, kLegacySettingsApp), to = open(kSettingsOrg, kSettingsApp);
    EXPECT_FALSE(copy_settings_if_empty(*from, *to));  // nothing to copy
    EXPECT_TRUE(to->allKeys().isEmpty());
    from->setValue("reviewer", "alice");
    from->setValue("cpp_lic/abc123", "1|2026-11-01|abc123.sig");
    EXPECT_TRUE(copy_settings_if_empty(*from, *to));
    EXPECT_EQ(from->value("reviewer").toString(), "alice");  // the old settings stay
  }
  auto from = open(kLegacySettingsOrg, kLegacySettingsApp), to = open(kSettingsOrg, kSettingsApp);
  EXPECT_EQ(to->value("reviewer").toString(), "alice");
  EXPECT_EQ(to->value("cpp_lic/abc123").toString(), "1|2026-11-01|abc123.sig");
  to->setValue("reviewer", "bob");
  EXPECT_FALSE(copy_settings_if_empty(*from, *to));  // only once: later changes are not overwritten
  EXPECT_EQ(to->value("reviewer").toString(), "bob");
}

// A record store in a temporary folder, isolated from the real registry/app data.
expiry::Store temp_store(const QTemporaryDir& tmp, const QByteArray& machine = "machine-A") {
  QSettings::setPath(QSettings::NativeFormat, QSettings::UserScope, tmp.path() + "/settings");
  QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, tmp.path() + "/settings");
  expiry::Store s;
  s.settings_app = "DistressReviewTest";
  s.file_dir = tmp.path() + "/appdata";
  s.machine_id = machine;
  // setPath doesn't redirect the Windows registry (NativeFormat), so records from earlier runs survive
  // there: start each test (each temp dir) from an empty key
  static QString last_tmp;
  if (tmp.path() != last_tmp) {
    QSettings(s.settings_org, s.settings_app).clear();
    last_tmp = tmp.path();
  }
  return s;
}

}  // namespace

TEST(Expiry, Evaluate) {
  using expiry::Status;
  const auto c = cfg_365();
  EXPECT_EQ(expiry::evaluate(QDate(2026, 6, 1), c, QDate()).status, Status::Ok);
  EXPECT_EQ(expiry::evaluate(QDate(2026, 12, 2), c, QDate()).status, Status::Warn);  // 30 days left
  EXPECT_EQ(expiry::evaluate(QDate(2026, 12, 2), c, QDate()).days_left, 30);
  EXPECT_EQ(expiry::evaluate(QDate(2027, 1, 1), c, QDate()).status, Status::Warn);  // last valid day
  EXPECT_EQ(expiry::evaluate(QDate(2027, 1, 2), c, QDate()).status, Status::Expired);
  // Clock set back more than 2 days behind the latest date seen
  EXPECT_EQ(expiry::evaluate(QDate(2026, 6, 1), c, QDate(2026, 6, 10)).status, Status::ClockBack);
  EXPECT_EQ(expiry::evaluate(QDate(2026, 6, 1), c, QDate(2026, 6, 3)).status, Status::Ok);  // within tolerance
  // Clock set before the build date
  EXPECT_EQ(expiry::evaluate(QDate(2025, 12, 1), c, QDate()).status, Status::ClockBack);
  // No expiry configured (DR_VALID_DAYS=0)
  expiry::Config never = c;
  never.expires_on.reset();
  EXPECT_EQ(expiry::evaluate(QDate(2099, 1, 1), never, QDate()).status, Status::Ok);
  EXPECT_TRUE(expiry::message(expiry::evaluate(QDate(2027, 2, 1), c, QDate()), c).contains("2027-01-01"));
}

TEST(Expiry, BuildConfigHasBuildDate) { EXPECT_TRUE(expiry::build_config().build_date.isValid()); }

TEST(Expiry, RecordsRoundTripAndNeverGoBack) {
  QTemporaryDir tmp;
  const auto s = temp_store(tmp);
  EXPECT_FALSE(expiry::read_records(s).latest.isValid());
  expiry::record_seen(s, QDate(2026, 5, 5));
  expiry::record_seen(s, QDate(2026, 3, 3));  // older: ignored
  const auto r = expiry::read_records(s);
  EXPECT_EQ(r.latest, QDate(2026, 5, 5));
  EXPECT_FALSE(r.tampered);
  // Deleting one of the two records keeps the other
  QSettings(s.settings_org, s.settings_app).clear();
  EXPECT_EQ(expiry::read_records(s).latest, QDate(2026, 5, 5));
}

TEST(Expiry, EditedRecordIsTampered) {
  QTemporaryDir tmp;
  const auto s = temp_store(tmp);
  expiry::record_seen(s, QDate(2026, 5, 5));
  const QStringList files = QDir(s.file_dir).entryList(QDir::Files);
  ASSERT_EQ(files.size(), 1);
  const QString path = s.file_dir + u'/' + files[0];
  QFile f(path);
  ASSERT_TRUE(f.open(QIODevice::ReadOnly));
  QString text = QString::fromUtf8(f.readAll());
  f.close();
  text.replace("2026-05-05", "2026-01-05");  // set the date back by hand
  atomic_write_text(path, text);
  EXPECT_TRUE(expiry::read_records(s).tampered);
  // check() blocks when a record was tampered with
  auto c = cfg_365();
  EXPECT_EQ(expiry::check(s, c).status, expiry::Status::Tampered);
}

TEST(Expiry, OtherMachinesRecordsAreIgnored) {
  QTemporaryDir tmp;
  expiry::record_seen(temp_store(tmp, "machine-A"), QDate(2026, 5, 5));
  const auto b = expiry::read_records(temp_store(tmp, "machine-B"));
  EXPECT_FALSE(b.latest.isValid());
  EXPECT_FALSE(b.tampered);
}

TEST(Expiry, NewestReviewDateFromSession) {
  NEEDS_SAMPLE();
  QTemporaryDir tmp;
  const QString copy = sample_copy(tmp);
  Session s(copy);
  EXPECT_FALSE(expiry::newest_review_date(s).isValid());
  s.results[0]->update_status(s.frames[0]->stem, {{"reviewed_at", "2031-02-03T10:00:00"}});
  Session again(copy);
  EXPECT_EQ(expiry::newest_review_date(again), std::max(QDate(2031, 2, 3), QDate::currentDate()));
}

// ---- per-polygon users ---------------------------------------------------------------------------

TEST(Session, StatusWritesFromTwoReviewersMerge) {
  // Two app instances on one Dropbox-shared Results folder must not wipe each other's frames
  QTemporaryDir tmp;
  ResultsDir a(tmp.path()), b(tmp.path());
  a.update_status("f1", {{"last_editor", "Alice"}, {"users", QJsonArray{"Alice"}}});
  b.update_status("f2", {{"last_editor", "Bobby"}, {"users", QJsonArray{"Bobby"}}});
  EXPECT_EQ(b.frame_status("f1").value("last_editor").toString(), "Alice");
  a.update_status("f3", {{"last_editor", "Alice"}});
  EXPECT_EQ(a.frame_status("f2").value("users").toArray().at(0).toString(), "Bobby");
  ResultsDir fresh(tmp.path());
  for (const char* stem : {"f1", "f2", "f3"}) EXPECT_FALSE(fresh.frame_status(stem).isEmpty()) << stem;
}

TEST(Session, StatusBatchWritesOnce) {
  QTemporaryDir tmp;
  ResultsDir r(tmp.path());
  {
    StatusBatch batch(r);
    for (int i = 0; i < 50; ++i) r.update_status(QStringLiteral("f%1").arg(i), {{"last_editor", "Alice"}});
    EXPECT_FALSE(QFileInfo::exists(r.status_path));  // nothing written yet
    EXPECT_EQ(r.frame_status("f7").value("last_editor").toString(), "Alice");  // but visible in memory
    batch.commit();
  }
  EXPECT_EQ(r.status_writes(), 1);
  ResultsDir fresh(tmp.path());
  for (int i = 0; i < 50; ++i) EXPECT_FALSE(fresh.frame_status(QStringLiteral("f%1").arg(i)).isEmpty()) << i;
}

TEST(Session, StatusBatchKeepsOtherReviewersWrites) {
  QTemporaryDir tmp;
  ResultsDir a(tmp.path()), b(tmp.path());
  {
    StatusBatch batch(a);
    a.update_status("f1", {{"last_editor", "Alice"}});
    b.update_status("f2", {{"last_editor", "Bobby"}});  // another reviewer saves meanwhile
    a.update_status("f3", {{"last_editor", "Alice"}});
    a.clear_status("f1");
  }  // guard destroyed without commit (e.g. after an error): still written
  ResultsDir fresh(tmp.path());
  EXPECT_TRUE(fresh.frame_status("f1").isEmpty());
  EXPECT_EQ(fresh.frame_status("f2").value("last_editor").toString(), "Bobby");
  EXPECT_EQ(fresh.frame_status("f3").value("last_editor").toString(), "Alice");
}

#ifdef Q_OS_WIN
TEST(LabelIo, AtomicWriteRetriesWhileLocked) {
  // Another program (antivirus, Dropbox) holds the file open for a moment: the write waits and succeeds
  QTemporaryDir tmp;
  const QString path = tmp.path() + "/locked.json";
  atomic_write_text(path, "old");
  int fd = -1;  // opened with no sharing, like a scanner holding the file
  ASSERT_EQ(_wsopen_s(&fd, reinterpret_cast<const wchar_t*>(QDir::toNativeSeparators(path).utf16()), _O_RDONLY,
                      _SH_DENYRW, _S_IREAD),
            0);
  std::thread release([fd] {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    _close(fd);
  });
  EXPECT_NO_THROW(atomic_write_text(path, "new"));
  release.join();
  EXPECT_EQ(read_text(path), "new");
}
#endif

TEST(Session, PolygonUsersRoundTrip) {
  NEEDS_SAMPLE();
  QTemporaryDir tmp;
  const QString copy = sample_copy(tmp);
  Session s(copy);
  Frame& fr = *s.frames[4];
  Polygons human = s.human_polygons(fr);
  for (const auto& p : human) EXPECT_TRUE(p.user.isEmpty());
  Polygon added = square(0.1, 0.1, 0.3, 11);
  added.source = kSourceAdded;
  added.user = "Mary Smith";
  human.push_back(added);
  s.save_human(fr, human, "Mary Smith");
  Session again(copy);
  Polygons back = again.human_polygons(*again.frames[4]);
  ASSERT_EQ(back.size(), human.size());
  for (size_t i = 0; i < human.size(); ++i) EXPECT_EQ(back[i].user, human[i].user);
  // a list that doesn't match the polygons (edited outside the apps) is ignored
  again.results[0]->update_status(again.frames[4]->stem, {{"users", QJsonArray{"x"}}});
  for (const auto& p : Session(copy).human_polygons(*Session(copy).frames[4])) EXPECT_TRUE(p.user.isEmpty());
}

// ---- presence ----------------------------------------------------------------------------

TEST(Presence, SeesOthersNotSelf) {
  QTemporaryDir tmp;
  presence::touch(tmp.path(), "Alice", "PC1");
  presence::touch(tmp.path(), "Bobby", "PC2");
  presence::touch(tmp.path(), "Alice", "PC3");  // same name on another computer counts as someone else
  const auto o = presence::others(tmp.path(), "alice", "pc1");
  ASSERT_EQ(o.size(), 2);
  QStringList keys;
  for (const auto& e : o) keys << e.key();
  keys.sort();
  EXPECT_EQ(keys, (QStringList{"Alice@PC3", "Bobby@PC2"}));
}

TEST(Presence, StaleAndLeftAreIgnored) {
  QTemporaryDir tmp;
  presence::touch(tmp.path(), "Bobby", "PC2");
  presence::touch(tmp.path(), "Carol", "PC4");
  presence::leave(tmp.path(), "Carol", "PC4");
  EXPECT_EQ(presence::others(tmp.path(), "Alice", "PC1").size(), 1);
  const QDateTime later = QDateTime::currentDateTimeUtc().addSecs(presence::kStaleSec + 5);
  EXPECT_TRUE(presence::others(tmp.path(), "Alice", "PC1", later).isEmpty());
}

// ---- bulk weathering ------------------------------------------------------------------------------------------------

namespace {

// Polygons filled into a w x h mask at `r` px per normalized unit (fillPoly, so keyhole bridges vanish).
cv::Mat fill_mask(const Polygons& polys, int w, int h, double r = 200) {
  cv::Mat m = cv::Mat::zeros(h, w, CV_8U);
  for (const auto& p : polys) {
    std::vector<cv::Point> pts;
    for (const auto& q : p.pts) {
      pts.emplace_back(static_cast<int>(std::lround(q.x * r)), static_cast<int>(std::lround(q.y * r)));
    }
    cv::fillPoly(m, std::vector<std::vector<cv::Point>>{pts}, cv::Scalar(255));
  }
  return m;
}

const int kPatchM = class_id_by_name("Patch-M"), kRavelH = class_id_by_name("Ravel-H"),
          kWeatherH = class_id_by_name("Weather-H"), kWeatherM = class_id_by_name("Weather-M");

}  // namespace

TEST(WeatherFill, EmptyFrameIsFullRect) {
  const Polygons out = weather_fill({square(0.1, 0.1, 0.2, 0)}, {1.0, 0.0, 2.0}, kWeatherM);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].cls, kWeatherM);
  EXPECT_EQ(out[0].source, kSourceAdded);
  ASSERT_EQ(out[0].pts.size(), 4u);
  for (const auto& p : out[0].pts) {
    EXPECT_TRUE(p.x == 0 || p.x == 1.0);
    EXPECT_TRUE(p.y == 0 || p.y == 2.0);
  }
}

TEST(WeatherFill, RespectsRowRange) {
  const Polygons out = weather_fill({}, {1.0, 0.25, 0.75}, kWeatherM);
  ASSERT_EQ(out.size(), 1u);
  for (const auto& p : out[0].pts) EXPECT_TRUE(p.y == 0.25 || p.y == 0.75);
}

TEST(WeatherFill, InteriorPatchKeyhole) {
  const Polygon patch = square(0.4, 0.4, 0.2, kPatchM);
  const Polygons out = weather_fill({patch}, {1.0, 0.0, 1.0}, kWeatherH);
  ASSERT_EQ(out.size(), 1u);  // one polygon, the patch is a keyhole
  const cv::Mat weather = fill_mask(out, 200, 200), hole = fill_mask({patch}, 200, 200);
  // Covers the frame except the patch (a 1-2 px seam at the patch edge is fine)
  EXPECT_NEAR(cv::countNonZero(weather), 200 * 200 - 40 * 40, 400);
  cv::Mat inner;
  cv::erode(hole, inner, cv::Mat::ones(5, 5, CV_8U));
  EXPECT_EQ(cv::countNonZero(weather & inner), 0);
}

TEST(WeatherFill, PatchAndRavelHoles) {
  const Polygon patch = square(0.2, 0.2, 0.2, kPatchM), ravel = square(0.6, 0.6, 0.2, kRavelH);
  const Polygons out = weather_fill({patch, ravel}, {1.0, 0.0, 1.0}, kWeatherH);
  ASSERT_EQ(out.size(), 1u);
  const cv::Mat weather = fill_mask(out, 200, 200);
  EXPECT_NEAR(cv::countNonZero(weather), 200 * 200 - 2 * 40 * 40, 600);
  cv::Mat inner;
  cv::erode(fill_mask({patch, ravel}, 200, 200), inner, cv::Mat::ones(5, 5, CV_8U));
  EXPECT_EQ(cv::countNonZero(weather & inner), 0);
}

TEST(WeatherFill, FullWidthPatchSplits) {
  Polygon band;
  band.cls = kPatchM;
  band.pts = {{-0.1, 0.4}, {1.1, 0.4}, {1.1, 0.6}, {-0.1, 0.6}};
  const Polygons out = weather_fill({band}, {1.0, 0.0, 1.0}, kWeatherH);
  EXPECT_EQ(out.size(), 2u);
}

// Frames here are the unit square; `full` covers it, so there is no unlabeled area
const auto unit_extent = [] { return FrameExtent{}; };

TEST(ApplyWeather, ReclassifiesExisting) {
  Polygons polys{square(0, 0, 1, kWeatherM), square(0.5, 0.5, 0.2, kPatchM)};
  const Points before = polys[0].pts;
  const WeatherChange c = apply_weather(polys, kWeatherH, "Bob", unit_extent);
  EXPECT_TRUE(c.reclassified);
  EXPECT_FALSE(c.filled || c.removed);
  ASSERT_EQ(polys.size(), 2u);
  EXPECT_EQ(polys[0].cls, kWeatherH);
  EXPECT_EQ(polys[0].pts, before);
  EXPECT_EQ(polys[0].user, "Bob");
  EXPECT_EQ(polys[1].cls, kPatchM);
  EXPECT_FALSE(apply_weather(polys, kWeatherH, "Bob", unit_extent).changed());
}

TEST(ApplyWeather, FillsFrameWithoutWeather) {
  Polygons polys{square(0.4, 0.4, 0.2, kPatchM)};
  const WeatherChange c = apply_weather(polys, kWeatherM, "Bob", unit_extent);
  EXPECT_TRUE(c.filled);
  EXPECT_FALSE(c.reclassified || c.removed);
  ASSERT_EQ(polys.size(), 2u);
  EXPECT_EQ(polys[1].cls, kWeatherM);
  EXPECT_EQ(polys[1].user, "Bob");
}

TEST(ApplyWeather, UnlabeledAreaIsLevelL) {
  // Weather-H strip + patch, the rest unlabeled; choose M: the unlabeled area becomes M, H stays
  const Polygon strip = band(0, 0, 0.1, 1, kWeatherH), patch = square(0.5, 0.5, 0.2, kPatchM);
  Polygons polys{strip, patch};
  WeatherChange c = apply_weather(polys, kWeatherM, "Bob", unit_extent);
  EXPECT_TRUE(c.filled);
  EXPECT_FALSE(c.reclassified || c.removed);
  ASSERT_EQ(polys.size(), 3u);
  EXPECT_EQ(polys[0].cls, kWeatherH);
  EXPECT_EQ(polys[0].pts, strip.pts);
  EXPECT_TRUE(polys[0].user.isEmpty());
  EXPECT_EQ(polys[2].cls, kWeatherM);
  EXPECT_EQ(polys[2].user, "Bob");
  const cv::Mat fill = fill_mask({polys[2]}, 200, 200);
  EXPECT_NEAR(cv::countNonZero(fill), 200 * 200 - 20 * 200 - 40 * 40, 600);
  cv::Mat inner;
  cv::erode(fill_mask({strip, patch}, 200, 200), inner, cv::Mat::ones(5, 5, CV_8U));
  EXPECT_EQ(cv::countNonZero(fill & inner), 0);
  // Now fully labeled (M + H): choosing M again changes nothing
  EXPECT_FALSE(apply_weather(polys, kWeatherM, "Bob", unit_extent).changed());

  // M + unlabeled, choose H: both end at H
  Polygons up{square(0.1, 0.1, 0.3, kWeatherM)};
  c = apply_weather(up, kWeatherH, "Bob", unit_extent);
  EXPECT_TRUE(c.filled && c.reclassified);
  ASSERT_EQ(up.size(), 2u);
  EXPECT_EQ(up[0].cls, kWeatherH);
  EXPECT_EQ(up[1].cls, kWeatherH);

  // H + unlabeled, choose No: unlabeled -> No, H -> M
  const int no = class_id_by_name("Weather-No");
  Polygons down{band(0, 0, 0.1, 1, kWeatherH)};
  c = apply_weather(down, no, "Bob", unit_extent);
  EXPECT_TRUE(c.filled && c.reclassified);
  ASSERT_EQ(down.size(), 2u);
  EXPECT_EQ(down[0].cls, kWeatherM);
  EXPECT_EQ(down[1].cls, no);

  // M + unlabeled, choose L: the lowest level is already L
  Polygons same{square(0.1, 0.1, 0.3, kWeatherM)};
  EXPECT_FALSE(apply_weather(same, kWeatherL, "Bob", unit_extent).changed());
  ASSERT_EQ(same.size(), 1u);
  EXPECT_EQ(same[0].cls, kWeatherM);
}

TEST(ApplyWeather, SliverIsNotALevel) {
  // 0.5 % of the frame is unlabeled: it does not count, so H (the lowest drawn level) becomes M
  Polygons polys{band(0, 0, 0.995, 1, kWeatherH)};
  const WeatherChange c = apply_weather(polys, kWeatherM, "Bob", unit_extent);
  EXPECT_TRUE(c.reclassified);
  EXPECT_FALSE(c.filled);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].cls, kWeatherM);
}

TEST(ApplyWeather, L_ShiftsLevels) {
  // Weather-No + Weather-M covering the frame, choose L (delta +1): No lands on L and is removed, M -> H
  const int no = class_id_by_name("Weather-No");
  Polygons polys{band(0, 0, 1, 0.5, kWeatherM), square(0.5, 0.6, 0.2, kPatchM), band(0, 0.5, 1, 1, no)};
  WeatherChange c = apply_weather(polys, kWeatherL, "Bob", unit_extent);
  EXPECT_TRUE(c.reclassified && c.removed);
  EXPECT_FALSE(c.filled);
  ASSERT_EQ(polys.size(), 2u);
  EXPECT_EQ(polys[0].cls, kWeatherH);
  EXPECT_EQ(polys[1].cls, kPatchM);
  // A single level covering the frame, chosen as L, is removed
  Polygons one{square(0, 0, 1, kWeatherM), square(0.5, 0.5, 0.2, kPatchM)};
  c = apply_weather(one, kWeatherL, "Bob", unit_extent);
  EXPECT_TRUE(c.removed);
  EXPECT_FALSE(c.reclassified || c.filled);
  ASSERT_EQ(one.size(), 1u);
  EXPECT_EQ(one[0].cls, kPatchM);
  // Nothing drawn: no image decode, nothing to do
  bool called = false;
  Polygons none{square(0.5, 0.5, 0.2, kPatchM)};
  EXPECT_FALSE(apply_weather(none, kWeatherL, "Bob", [&] {
                 called = true;
                 return FrameExtent{};
               }).changed());
  EXPECT_FALSE(called);
}

TEST(ApplyWeather, ShiftKeepsOrder) {
  const int no = class_id_by_name("Weather-No");
  // No + M, choose M (delta +2): No -> M, M -> H
  Polygons two{square(0, 0, 1, no), square(0.4, 0.4, 0.1, kWeatherM)};
  EXPECT_TRUE(apply_weather(two, kWeatherM, "Bob", unit_extent).reclassified);
  ASSERT_EQ(two.size(), 2u);
  EXPECT_EQ(two[0].cls, kWeatherM);
  EXPECT_EQ(two[1].cls, kWeatherH);
  // No + M + H, choose M: H is the cap
  Polygons three{square(0, 0, 1, no), square(0.4, 0.4, 0.1, kWeatherM), square(0.7, 0.7, 0.1, kWeatherH)};
  apply_weather(three, kWeatherM, "Bob", unit_extent);
  ASSERT_EQ(three.size(), 3u);
  EXPECT_EQ(three[0].cls, kWeatherM);
  EXPECT_EQ(three[1].cls, kWeatherH);
  EXPECT_EQ(three[2].cls, kWeatherH);
}

TEST(ApplyWeather, ShiftDownClampsAndRemovesL) {
  // M + H, choose No (delta -2): M -> No, H -> L = removed
  Polygons polys{square(0, 0, 1, kWeatherM), square(0.4, 0.4, 0.1, kWeatherH)};
  const WeatherChange c = apply_weather(polys, class_id_by_name("Weather-No"), "Bob", unit_extent);
  EXPECT_TRUE(c.reclassified && c.removed);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].cls, class_id_by_name("Weather-No"));
}

TEST(Quantities, NonblankRows) {
  cv::Mat img = cv::Mat::zeros(100, 50, CV_8U);
  img.rowRange(10, 91).setTo(80);
  EXPECT_EQ(nonblank_rows(img), std::make_pair(10, 90));
  EXPECT_EQ(detect_nonblank_height(img), std::make_pair(50, 81));
  EXPECT_EQ(nonblank_rows(cv::Mat::zeros(30, 5, CV_8U)), std::make_pair(0, 29));
}

TEST(Quantities, ContourAreaSubtractsHoles) {
  cv::Mat m = cv::Mat::zeros(100, 100, CV_8U);
  m(cv::Rect(10, 10, 80, 80)).setTo(255);
  const double solid = find_contour_area(m);
  m(cv::Rect(30, 30, 40, 40)).setTo(0);
  const double holed = find_contour_area(m);
  EXPECT_NEAR(solid - holed, 41 * 41, 41 * 4);  // hole contour runs through the bordering pixels
  m(cv::Rect(45, 45, 10, 10)).setTo(255);       // island inside the hole counts again
  EXPECT_GT(find_contour_area(m), holed + 9 * 9 - 1);
}

TEST(Quantities, WeatherKeyholeMeasuresFrameMinusPatch) {
  // 12 x 12 ft frame, Weather-M everywhere except a 2.4 x 2.4 ft patch in the middle
  const Polygon patch = square(0.4, 0.4, 0.2, kPatchM);
  Polygons polys{patch};
  ASSERT_TRUE(apply_weather(polys, kWeatherM, "Bob", [] { return FrameExtent{}; }).filled);
  const Quantities q = compute(polys, 1200, 1200);
  EXPECT_NEAR(q["Patch-M"], 2.4 * 2.4, 0.2);
  EXPECT_NEAR(q["Weather-M"], 144 - 2.4 * 2.4, 1.0);
  EXPECT_NEAR(q["Weather-L"], 0, 1.0);
}

// ---- reduce vertices ------------------------------------------------------------------------------------------------

TEST(Simplify, DropsCollinearAndNoise) {
  // 400 px square (normalized by 1000 px) with 100 points per edge, jittered +-0.5 px
  Points pts;
  const double s = 1000;
  const auto jitter = [](int i) { return ((i * 7919) % 11 - 5) / 10.0 / 1000; };
  for (int i = 0; i < 100; ++i) pts.push_back({0.1 + 0.4 * i / 100, 0.1 + jitter(i)});
  for (int i = 0; i < 100; ++i) pts.push_back({0.5 + jitter(i), 0.1 + 0.4 * i / 100});
  for (int i = 0; i < 100; ++i) pts.push_back({0.5 - 0.4 * i / 100, 0.5 + jitter(i)});
  for (int i = 0; i < 100; ++i) pts.push_back({0.1 + jitter(i), 0.5 - 0.4 * i / 100});
  const Points out = simplify_points(pts, s, s, 3);
  EXPECT_GE(out.size(), 4u);
  EXPECT_LE(out.size(), 6u);
  for (const auto& p : out) EXPECT_NE(std::find(pts.begin(), pts.end(), p), pts.end());  // original vertices
  std::vector<cv::Point2f> px;
  for (const auto& p : out) px.emplace_back(static_cast<float>(p.x * s), static_cast<float>(p.y * s));
  EXPECT_NEAR(std::fabs(cv::contourArea(px)), 400.0 * 400.0, 400.0 * 400.0 * 0.01);
}

TEST(Simplify, NeverBelowThree) {
  const Points sliver{{0.1, 0.1}, {0.5, 0.1001}, {0.9, 0.1}, {0.5, 0.0999}};
  const Points out = simplify_points(sliver, 1000, 1000, 5);
  EXPECT_GE(out.size(), 3u);
  EXPECT_GE(reduce_vertices(out, 1000, 1000, 5).size(), 3u);
}

TEST(Simplify, RepeatKeepsReducing) {
  Points circle;
  for (int i = 0; i < 200; ++i) {
    const double a = 2 * M_PI * i / 200;
    circle.push_back({0.5 + 0.3 * std::cos(a), 0.5 + 0.3 * std::sin(a)});
  }
  Points pts = circle;
  size_t prev = pts.size();
  int presses = 0;
  while (true) {
    pts = reduce_vertices(pts, 1000, 1000, 1);
    ASSERT_GE(pts.size(), 3u);
    if (pts.size() == prev) break;
    EXPECT_LT(pts.size(), prev);
    prev = pts.size();
    ASSERT_LT(++presses, 20);
  }
  EXPECT_GE(presses, 3);  // several presses before it stops
  EXPECT_LE(pts.size(), 8u);
}

// ---- patch clean ----------------------------------------------------------------------------------------------------

namespace {

const int kPatchH = class_id_by_name("Patch-H"), kPatchL = class_id_by_name("Patch-L"),
          kLtM = class_id_by_name("L-T-M");

Polygon rect(double x0, double y0, double x1, double y1, int cls) {
  Polygon p;
  p.cls = cls;
  p.pts = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
  return p;
}

// Pixels of `polys` (1200 px frame) that lie inside `patch` shrunk by 2 px
int inside_patch_px(const Polygons& polys, const Polygon& patch) {
  cv::Mat inner;
  cv::erode(fill_mask({patch}, 1200, 1200, 1200), inner, cv::Mat::ones(5, 5, CV_8U));
  return cv::countNonZero(fill_mask(polys, 1200, 1200, 1200) & inner);
}

}  // namespace

TEST(PatchClean, CrackThroughPatchSplits) {
  const Polygon patch = rect(0.4, 0.4, 0.6, 0.6, kPatchM);
  Polygons polys{rect(0.1, 0.49, 0.9, 0.51, kLtM), patch};
  const PatchCleanResult r = patch_clean(polys, 1200, 1200, "Bob");
  EXPECT_EQ(r.trimmed, 1);
  EXPECT_EQ(r.removed, 0);
  ASSERT_EQ(polys.size(), 3u);  // two crack pieces + the patch
  EXPECT_EQ(polys[0].cls, kLtM);
  EXPECT_EQ(polys[1].cls, kLtM);
  EXPECT_EQ(polys[0].user, "Bob");
  EXPECT_EQ(inside_patch_px({polys[0], polys[1]}, patch), 0);
}

TEST(PatchClean, InsidePatchRemoved) {
  Polygons polys{rect(0.3, 0.3, 0.7, 0.7, kPatchL), rect(0.4, 0.4, 0.5, 0.5, kRavelH)};
  const PatchCleanResult r = patch_clean(polys, 1200, 1200, "Bob");
  EXPECT_EQ(r.removed, 1);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].cls, kPatchL);
}

TEST(PatchClean, WeatherAroundPatchKeyhole) {
  const Polygon patch = rect(0.4, 0.4, 0.6, 0.6, kPatchM);
  Polygons polys{rect(0, 0, 1, 1, kWeatherM), patch};
  patch_clean(polys, 1200, 1200, "Bob");
  ASSERT_EQ(polys.size(), 2u);  // one keyhole weathering polygon
  const Quantities q = compute(polys, 1200, 1200);
  EXPECT_NEAR(q["Patch-M"], 2.4 * 2.4, 0.2);
  EXPECT_NEAR(q["Weather-M"], 144 - 2.4 * 2.4, 1.0);
}

TEST(PatchClean, HigherSeverityWins) {
  const Polygon h = rect(0.1, 0.1, 0.5, 0.5, kPatchH);
  Polygons polys{rect(0.3, 0.3, 0.7, 0.7, kPatchM), h, rect(0.6, 0.6, 0.9, 0.9, kPatchL)};
  const PatchCleanResult r = patch_clean(polys, 1200, 1200, "Bob");
  EXPECT_EQ(r.trimmed, 2);
  const auto it = std::find_if(polys.begin(), polys.end(), [&](const Polygon& p) { return p.uid == h.uid; });
  ASSERT_NE(it, polys.end());  // Patch-H untouched
  EXPECT_EQ(it->pts, h.pts);
  Polygons m, l;
  for (const auto& p : polys) {
    if (p.cls == kPatchM) m.push_back(p);
    if (p.cls == kPatchL) l.push_back(p);
  }
  ASSERT_FALSE(m.empty());
  ASSERT_FALSE(l.empty());
  EXPECT_EQ(inside_patch_px(m, h), 0);
  EXPECT_EQ(inside_patch_px(l, rect(0.3, 0.3, 0.7, 0.7, kPatchM)), 0);  // L lost the corner M covered
}

TEST(PatchClean, UntouchedKept) {
  const Polygon far = square(0.8, 0.8, 0.1, kLtM), touching = rect(0.6, 0.4, 0.7, 0.6, kRavelH);
  Polygons polys{rect(0.4, 0.4, 0.6, 0.6, kPatchM), far, touching};
  const PatchCleanResult r = patch_clean(polys, 1200, 1200, "Bob");
  EXPECT_FALSE(r.changed());  // sharing an edge with the patch is not an overlap
  ASSERT_EQ(polys.size(), 3u);
  EXPECT_EQ(polys[1].uid, far.uid);
  EXPECT_EQ(polys[1].pts, far.pts);
  EXPECT_EQ(polys[2].uid, touching.uid);
}

// ---- polygon delete ---------------------------------------------------------------------------------------------------

TEST(PolygonDelete, CrackSplits) {
  const Polygon region = rect(0.4, 0.3, 0.6, 0.7, kPatchM);  // cls unused, just the outline
  Polygons polys{rect(0.1, 0.49, 0.9, 0.51, kLtM)};
  const PatchCleanResult r = polygon_delete(polys, region.pts, 1200, 1200, "Bob");
  EXPECT_EQ(r.trimmed, 1);
  ASSERT_EQ(polys.size(), 2u);
  EXPECT_EQ(polys[0].cls, kLtM);
  EXPECT_EQ(polys[1].cls, kLtM);
  EXPECT_EQ(polys[0].user, "Bob");
  EXPECT_EQ(inside_patch_px(polys, region), 0);
}

TEST(PolygonDelete, InsideRemovedAndPatchesToo) {
  Polygons polys{rect(0.4, 0.4, 0.5, 0.5, kRavelH), rect(0.42, 0.42, 0.48, 0.48, kPatchL)};
  const PatchCleanResult r = polygon_delete(polys, rect(0.3, 0.3, 0.7, 0.7, 0).pts, 1200, 1200, "Bob");
  EXPECT_EQ(r.removed, 2);
  EXPECT_TRUE(polys.empty());
}

TEST(PolygonDelete, WeatherUntouched) {
  const Polygon weather = rect(0, 0, 1, 1, kWeatherM);
  Polygons polys{weather, rect(0.45, 0.45, 0.55, 0.55, kRavelH)};
  const PatchCleanResult r = polygon_delete(polys, rect(0.4, 0.4, 0.6, 0.6, 0).pts, 1200, 1200, "Bob");
  EXPECT_EQ(r.removed, 1);
  EXPECT_EQ(r.trimmed, 0);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].uid, weather.uid);
  EXPECT_EQ(polys[0].pts, weather.pts);
}

TEST(PolygonDelete, UntouchedAndHiddenKept) {
  const Polygon far = square(0.8, 0.8, 0.1, kLtM), hidden = rect(0.45, 0.45, 0.55, 0.55, kRavelH);
  Polygons polys{far, hidden};
  const PatchCleanResult r =
      polygon_delete(polys, rect(0.4, 0.4, 0.6, 0.6, 0).pts, 1200, 1200, "Bob", QSet<int>{kRavelH});
  EXPECT_FALSE(r.changed());
  ASSERT_EQ(polys.size(), 2u);
  EXPECT_EQ(polys[0].uid, far.uid);
  EXPECT_EQ(polys[0].pts, far.pts);
  EXPECT_EQ(polys[1].uid, hidden.uid);
}

TEST(PolygonDelete, SkipsHiddenUids) {
  const Polygon hidden = rect(0.45, 0.45, 0.55, 0.55, kRavelH), shown = rect(0.42, 0.42, 0.48, 0.48, kRavelH);
  Polygons polys{hidden, shown};
  const PatchCleanResult r =
      polygon_delete(polys, rect(0.4, 0.4, 0.6, 0.6, 0).pts, 1200, 1200, "Bob", {}, QSet<qint64>{hidden.uid});
  EXPECT_EQ(r.removed, 1);  // same class: only the uid decides
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].uid, hidden.uid);
  EXPECT_EQ(polys[0].pts, hidden.pts);
}

// ---- alligator clean --------------------------------------------------------------------------------------------------

namespace {

const int kAllH = class_id_by_name("Alligator-H"), kAllM = class_id_by_name("Alligator-M"),
          kAllL = class_id_by_name("Alligator-L"), kBlockH = class_id_by_name("Block-H"),
          kBlockM = class_id_by_name("Block-M");

Polygons of_class(const Polygons& polys, int cls) {
  Polygons out;
  for (const auto& p : polys) {
    if (p.cls == cls) out.push_back(p);
  }
  return out;
}

}  // namespace

TEST(AlligatorClean, MediumTrimmedByHigh) {
  const Polygon h = rect(0.1, 0.1, 0.5, 0.5, kAllH);
  Polygons polys{rect(0.3, 0.3, 0.7, 0.7, kAllM), h};
  const PatchCleanResult r = alligator_clean(polys, 1200, 1200, "Bob");
  EXPECT_EQ(r.trimmed, 1);
  EXPECT_EQ(r.removed, 0);
  const Polygons hs = of_class(polys, kAllH), ms = of_class(polys, kAllM);
  ASSERT_EQ(hs.size(), 1u);
  EXPECT_EQ(hs[0].uid, h.uid);  // Alligator-H untouched
  EXPECT_EQ(hs[0].pts, h.pts);
  ASSERT_FALSE(ms.empty());
  EXPECT_EQ(ms[0].user, "Bob");
  EXPECT_EQ(inside_patch_px(ms, h), 0);
}

TEST(AlligatorClean, MediumInsideHighRemoved) {
  Polygons polys{rect(0.2, 0.2, 0.8, 0.8, kAllH), rect(0.4, 0.4, 0.5, 0.5, kAllM)};
  const PatchCleanResult r = alligator_clean(polys, 1200, 1200, "Bob");
  EXPECT_EQ(r.removed, 1);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].cls, kAllH);
}

TEST(AlligatorClean, BlockTrimmedByAnyAlligator) {
  const Polygon m = rect(0.1, 0.1, 0.3, 0.3, kAllM), l = rect(0.5, 0.45, 0.95, 0.47, kAllL);
  Polygons polys{rect(0.2, 0.2, 0.8, 0.8, kBlockM), m, l};
  const PatchCleanResult r = alligator_clean(polys, 1200, 1200, "Bob");
  EXPECT_EQ(r.trimmed, 1);
  const Polygons blocks = of_class(polys, kBlockM);
  ASSERT_FALSE(blocks.empty());
  EXPECT_EQ(inside_patch_px(blocks, m), 0);
  EXPECT_EQ(inside_patch_px(blocks, l), 0);
  EXPECT_EQ(of_class(polys, kAllM)[0].pts, m.pts);  // the alligators stay as they are
  EXPECT_EQ(of_class(polys, kAllL)[0].pts, l.pts);
}

TEST(AlligatorClean, OtherOverlapsKept) {
  // Alligator-L in Alligator-H, Block vs Block, Patch over Alligator-M: none of these are cleaned
  Polygons polys{rect(0.1, 0.1, 0.4, 0.4, kAllH), rect(0.2, 0.25, 0.3, 0.27, kAllL),
                 rect(0.5, 0.5, 0.7, 0.7, kBlockH), rect(0.6, 0.6, 0.8, 0.8, kBlockM),
                 rect(0.5, 0.1, 0.7, 0.3, kAllM), rect(0.6, 0.2, 0.8, 0.4, kPatchM)};
  const Polygons before = polys;
  const PatchCleanResult r = alligator_clean(polys, 1200, 1200, "Bob");
  EXPECT_FALSE(r.changed());
  ASSERT_EQ(polys.size(), before.size());
  for (size_t i = 0; i < polys.size(); ++i) EXPECT_EQ(polys[i].uid, before[i].uid);
}

// ---- pothole clean ----------------------------------------------------------------------------------------------------

TEST(PotholeClean, PotholeInsideAlligatorLeavesHole) {
  const Polygon pot = rect(0.4, 0.4, 0.5, 0.5, kPotholeId);
  Polygons polys{rect(0.2, 0.2, 0.8, 0.8, kAllH), pot};
  const double before = compute(polys, 1200, 1200)["Alligator-H"];
  const PatchCleanResult r = pothole_clean(polys, 1200, 1200, "Bob");
  EXPECT_EQ(r.trimmed, 1);
  EXPECT_EQ(r.removed, 0);
  const Polygons pots = of_class(polys, kPotholeId), alls = of_class(polys, kAllH);
  ASSERT_EQ(pots.size(), 1u);
  EXPECT_EQ(pots[0].uid, pot.uid);  // the pothole is untouched
  EXPECT_EQ(pots[0].pts, pot.pts);
  ASSERT_FALSE(alls.empty());
  EXPECT_EQ(alls[0].user, "Bob");
  EXPECT_EQ(inside_patch_px(alls, pot), 0);
  // the alligator area drops by the pothole's 1.2 x 1.2 ft
  EXPECT_NEAR(before - compute(polys, 1200, 1200)["Alligator-H"], 1.44, 0.3);
}

TEST(PotholeClean, BlockTrimmedAndCoveredCrackRemoved) {
  const Polygon pot = rect(0.1, 0.1, 0.3, 0.3, kPotholeId);
  // the pothole straddles the Block-M corner and fully covers a thin Alligator-L
  Polygons polys{rect(0.2, 0.2, 0.8, 0.8, kBlockM), pot, rect(0.15, 0.2, 0.25, 0.21, kAllL)};
  const PatchCleanResult r = pothole_clean(polys, 1200, 1200, "Bob");
  EXPECT_EQ(r.trimmed, 1);
  EXPECT_EQ(r.removed, 1);
  EXPECT_TRUE(of_class(polys, kAllL).empty());
  const Polygons blocks = of_class(polys, kBlockM);
  ASSERT_FALSE(blocks.empty());
  EXPECT_EQ(inside_patch_px(blocks, pot), 0);
  EXPECT_EQ(of_class(polys, kPotholeId)[0].pts, pot.pts);
}

TEST(PotholeClean, OtherClassesKept) {
  // Patch, L-T crack and weathering under a pothole, and cracking with no pothole on it: none are cleaned
  Polygons polys{rect(0.1, 0.1, 0.4, 0.4, kPotholeId),  rect(0.2, 0.2, 0.5, 0.5, kPatchM),
                 rect(0.05, 0.25, 0.6, 0.26, 7),        rect(0.0, 0.0, 0.6, 0.6, class_id_by_name("Weather-M")),
                 rect(0.6, 0.6, 0.9, 0.9, kAllM),       rect(0.7, 0.1, 0.9, 0.3, kBlockH)};
  const Polygons before = polys;
  const PatchCleanResult r = pothole_clean(polys, 1200, 1200, "Bob");
  EXPECT_FALSE(r.changed());
  ASSERT_EQ(polys.size(), before.size());
  for (size_t i = 0; i < polys.size(); ++i) EXPECT_EQ(polys[i].uid, before[i].uid);
}

// ---- prediction images -----------------------------------------------------------------------------------------------

namespace {

// APP1 segment with a minimal big-endian TIFF header, standing in for exiftool's GPS block
QByteArray fake_exif_segment() {
  const QByteArray payload = QByteArray("Exif\0\0MM\0*\0\0\0\x08\0\0\0\0\0\0", 20);
  QByteArray seg("\xFF\xE1", 2);
  const int len = static_cast<int>(payload.size()) + 2;
  seg.append(static_cast<char>(len >> 8)).append(static_cast<char>(len & 0xFF));
  return seg + payload;
}

QByteArray encode_jpg(const cv::Mat& img) {
  std::vector<uchar> buf;
  cv::imencode(".jpg", img, buf);
  return QByteArray(reinterpret_cast<const char*>(buf.data()), static_cast<qsizetype>(buf.size()));
}

void write_bytes(const QString& path, const QByteArray& data) {
  QDir().mkpath(QFileInfo(path).absolutePath());
  QFile f(path);
  ASSERT_TRUE(f.open(QIODevice::WriteOnly));
  f.write(data);
}

QByteArray read_bytes(const QString& path) {
  QFile f(path);
  f.open(QIODevice::ReadOnly);
  return f.readAll();
}

}  // namespace

TEST(PredImages, SpliceKeepsExif) {
  const QByteArray exif = fake_exif_segment();
  const QByteArray plain = encode_jpg(cv::Mat(32, 32, CV_8UC3, cv::Scalar(10, 20, 30)));
  const QByteArray old = plain.left(2) + exif + plain.mid(2);
  const QByteArray fresh = encode_jpg(cv::Mat(32, 32, CV_8UC3, cv::Scalar(200, 100, 50)));

  const QByteArray out = splice_jpeg_metadata(old, fresh);
  EXPECT_EQ(out.size(), fresh.size() + exif.size());
  EXPECT_TRUE(out.contains(exif));
  EXPECT_EQ(static_cast<quint8>(out[3]), 0xE0);  // JFIF APP0 stays first
  const cv::Mat dec = cv::imdecode(cv::Mat(1, static_cast<int>(out.size()), CV_8U, const_cast<char*>(out.data())),
                                   cv::IMREAD_COLOR);
  ASSERT_FALSE(dec.empty());
  EXPECT_NEAR(dec.at<cv::Vec3b>(16, 16)[0], 200, 3);
  EXPECT_EQ(splice_jpeg_metadata(plain, fresh), fresh);  // nothing to copy
}

TEST(PredImages, RenderColorsPolygon) {
  const cv::Mat frame(200, 200, CV_8UC3, cv::Scalar(100, 100, 100));
  // Small enough (area <= 100 px) that no class name is drawn over it
  const cv::Mat out = render_prediction_overlay(frame, {square(0.1, 0.1, 0.05, 8)}, 200, 200, {100, 100});
  ASSERT_EQ(out.size(), cv::Size(100, 100));
  const DistressClass c = class_get(8);
  const cv::Vec3b in = out.at<cv::Vec3b>(12, 12);
  EXPECT_NEAR(in[0], 0.3 * c.b + 0.7 * 100, 1);
  EXPECT_NEAR(in[1], 0.3 * c.g + 0.7 * 100, 1);
  EXPECT_NEAR(in[2], 0.3 * c.r + 0.7 * 100, 1);
  EXPECT_EQ(out.at<cv::Vec3b>(80, 80), cv::Vec3b(100, 100, 100));
  // Weather-M / Weather-No: clear inside, 3 px class-color border (square spans px 10..50)
  for (const int cls : {15, 16}) {
    const cv::Mat w = render_prediction_overlay(frame, {square(0.1, 0.1, 0.4, cls)}, 200, 200, {100, 100});
    const DistressClass wc = class_get(cls);
    EXPECT_EQ(w.at<cv::Vec3b>(14, 14), cv::Vec3b(100, 100, 100));  // inside, clear of border and label
    EXPECT_EQ(w.at<cv::Vec3b>(10, 14), cv::Vec3b(wc.b, wc.g, wc.r));
  }
}

TEST(PredImages, UpdateKeepsExifAndTimes) {
  QTemporaryDir tmp;
  const QString res = tmp.path() + "/Results_10-08-2026";
  const cv::Mat frame(120, 120, CV_8UC3, cv::Scalar(90, 90, 90));
  const QByteArray exif = fake_exif_segment();
  const QDateTime old_time = QDateTime::fromString("2026-10-08T22:57:49", Qt::ISODate);
  for (const QString& n : {QStringLiteral("1"), QStringLiteral("2")}) {
    const QString stem = "Loc__Chico_GX1.MP4__st_td_frame_" + n;
    write_bytes(res + "/images/" + stem + ".jpg", encode_jpg(frame));
    write_bytes(res + "/labels/" + stem + ".txt", "8 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n");
    const QByteArray plain = encode_jpg(cv::Mat(64, 64, CV_8UC3, cv::Scalar(90, 90, 90)));
    const QString overlay = res + "/Chico_res_st_td_frame_" + n + ".jpg";
    write_bytes(overlay, plain.left(2) + exif + plain.mid(2));
    QFile f(overlay);
    ASSERT_TRUE(f.open(QIODevice::ReadWrite));
    f.setFileTime(old_time, QFileDevice::FileModificationTime);
  }
  write_bytes(res + "/labels_reviewed/Loc__Chico_GX1.MP4__st_td_frame_1.txt", "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n");
  const QByteArray untouched = read_bytes(res + "/Chico_res_st_td_frame_2.jpg");

  Session s(res);
  ASSERT_EQ(count_prediction_updates(s), 1);
  const PredImageReport r = update_prediction_images(s);
  EXPECT_EQ(r.updated, 1);
  EXPECT_EQ(r.skipped_no_overlay, 0);
  EXPECT_TRUE(r.errors.isEmpty()) << r.errors.join(u'\n').toStdString();

  const QString updated = res + "/Chico_res_st_td_frame_1.jpg";
  const QByteArray bytes = read_bytes(updated);
  EXPECT_TRUE(bytes.contains(exif));
  const cv::Mat img = cv::imdecode(cv::Mat(1, static_cast<int>(bytes.size()), CV_8U, const_cast<char*>(bytes.data())),
                                   cv::IMREAD_COLOR);
  ASSERT_EQ(img.size(), cv::Size(64, 64));  // keeps the old overlay's size
  EXPECT_NEAR(img.at<cv::Vec3b>(15, 15)[0], 0.3 * class_get(0).b + 0.7 * 90, 8);  // Alligator-H from reviewed labels
  EXPECT_EQ(QFileInfo(updated).fileTime(QFileDevice::FileModificationTime), old_time);
  EXPECT_EQ(read_bytes(res + "/Chico_res_st_td_frame_2.jpg"), untouched);
}

TEST(PredImages, ParentFolderCoversAllResults) {
  QTemporaryDir tmp;
  const cv::Mat frame(120, 120, CV_8UC3, cv::Scalar(90, 90, 90));
  const QByteArray plain = encode_jpg(cv::Mat(64, 64, CV_8UC3, cv::Scalar(90, 90, 90)));
  QStringList overlays;
  for (const QString& sub : {QStringLiteral("A/GX1.MP4"), QStringLiteral("B/GX2.MP4")}) {
    const QString res = tmp.path() + "/" + sub + "/Results_10-08-2026";
    const QString stem = "Loc__Chico_GX.MP4__st_td_frame_1";
    write_bytes(res + "/images/" + stem + ".jpg", encode_jpg(frame));
    write_bytes(res + "/labels/" + stem + ".txt", "8 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n");
    write_bytes(res + "/labels_reviewed/" + stem + ".txt", "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n");
    overlays << res + "/Chico_res_st_td_frame_1.jpg";
    write_bytes(overlays.back(), plain);
  }

  Session s(tmp.path());
  ASSERT_EQ(s.results.size(), 2u);
  ASSERT_EQ(count_prediction_updates(s), 2);
  const PredImageReport r = update_prediction_images(s);
  EXPECT_EQ(r.updated, 2);
  EXPECT_TRUE(r.errors.isEmpty()) << r.errors.join(u'\n').toStdString();
  for (const QString& o : overlays) EXPECT_NE(read_bytes(o), plain) << o.toStdString();
}

TEST(PredImages, AllScopeUsesReviewedThenAi) {
  QTemporaryDir tmp;
  const QString res = tmp.path() + "/Results_10-08-2026";
  const cv::Mat frame(120, 120, CV_8UC3, cv::Scalar(90, 90, 90));
  const QByteArray exif = fake_exif_segment();
  const QByteArray plain = encode_jpg(cv::Mat(64, 64, CV_8UC3, cv::Scalar(90, 90, 90)));
  auto stem = [](int n) { return QStringLiteral("Loc__Chico_GX1.MP4__st_td_frame_%1").arg(n); };
  auto overlay = [&](int n) { return res + QStringLiteral("/Chico_res_st_td_frame_%1.jpg").arg(n); };
  for (int n : {1, 2, 3}) {
    write_bytes(res + "/images/" + stem(n) + ".jpg", encode_jpg(frame));
    write_bytes(overlay(n), plain.left(2) + exif + plain.mid(2));
  }
  // 1: reviewed (Alligator-H) over AI; 2: AI only (class 8); 3: no labels at all
  write_bytes(res + "/labels/" + stem(1) + ".txt", "8 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n");
  write_bytes(res + "/labels_reviewed/" + stem(1) + ".txt", "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n");
  write_bytes(res + "/labels/" + stem(2) + ".txt", "8 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n");
  const QByteArray untouched = read_bytes(overlay(3));

  Session s(res);
  ASSERT_EQ(count_prediction_updates(s), 1);
  ASSERT_EQ(count_prediction_updates(s, PredImageScope::All), 2);
  const PredImageReport r = update_prediction_images(s, PredImageScope::All);
  EXPECT_EQ(r.updated, 2);
  EXPECT_EQ(r.from_reviewed, 1);
  EXPECT_EQ(r.from_ai, 1);
  EXPECT_EQ(r.skipped_no_labels, 1);
  ASSERT_EQ(r.missing_labels.size(), 1);
  EXPECT_TRUE(r.missing_labels[0].endsWith(stem(3)));
  EXPECT_TRUE(r.errors.isEmpty()) << r.errors.join(u'\n').toStdString();

  auto load = [](const QByteArray& b) {
    return cv::imdecode(cv::Mat(1, static_cast<int>(b.size()), CV_8U, const_cast<char*>(b.data())), cv::IMREAD_COLOR);
  };
  const QByteArray b1 = read_bytes(overlay(1)), b2 = read_bytes(overlay(2));
  EXPECT_TRUE(b1.contains(exif));
  EXPECT_TRUE(b2.contains(exif));
  const DistressClass& c0 = class_get(0);
  const DistressClass& c8 = class_get(8);
  const cv::Vec3b p1 = load(b1).at<cv::Vec3b>(16, 16), p2 = load(b2).at<cv::Vec3b>(16, 16);  // clear of the centered name
  for (int ch = 0; ch < 3; ++ch) {
    const int b0[] = {c0.b, c0.g, c0.r}, b8[] = {c8.b, c8.g, c8.r};
    EXPECT_NEAR(p1[ch], 0.3 * b0[ch] + 0.7 * 90, 8) << ch;  // reviewed labels win over AI
    EXPECT_NEAR(p2[ch], 0.3 * b8[ch] + 0.7 * 90, 8) << ch;  // AI labels used when not reviewed
  }
  EXPECT_EQ(read_bytes(overlay(3)), untouched);  // missing AI labels: left alone
}

// ---- surface clean (weathering / raveling overlaps) -----------------------------------------------------------------

TEST(SurfaceClean, HigherWeatherCutFromLower) {
  const Polygon m = rect(0.4, 0.4, 0.6, 0.6, kWeatherM);
  Polygons polys{rect(0, 0, 1, 1, class_id_by_name("Weather-No")), m};
  const PatchCleanResult r = surface_clean(polys, 1200, 1200, "Bob");
  EXPECT_EQ(r.trimmed, 1);
  ASSERT_EQ(polys.size(), 2u);  // Weather-No becomes one keyhole polygon
  EXPECT_EQ(polys[1].uid, m.uid);  // the higher level is untouched
  EXPECT_EQ(polys[1].pts, m.pts);
  EXPECT_NEAR(polygon_size(polys[0], MaskGeom{1200, 1.0, 1200}).first, 144 - 2.4 * 2.4, 1.0);  // ft^2: the frame minus Weather-M
  EXPECT_NEAR(polygon_size(polys[1], MaskGeom{1200, 1.0, 1200}).first, 2.4 * 2.4, 0.2);
}

TEST(SurfaceClean, RavelCutsWeatherAndRavelHCutsRavelM) {
  const Polygon rh = rect(0.45, 0.45, 0.55, 0.55, kRavelH);
  Polygons polys{rect(0.1, 0.1, 0.9, 0.9, kWeatherH), rect(0.3, 0.3, 0.7, 0.7, class_id_by_name("Ravel-M")), rh};
  surface_clean(polys, 1200, 1200, "Bob");
  Polygons weather, ravel_m;
  for (const auto& p : polys) {
    if (p.cls == kWeatherH) weather.push_back(p);
    if (p.cls == class_id_by_name("Ravel-M")) ravel_m.push_back(p);
  }
  ASSERT_FALSE(weather.empty());
  ASSERT_FALSE(ravel_m.empty());
  EXPECT_EQ(inside_patch_px(weather, rect(0.3, 0.3, 0.7, 0.7, 0)), 0);  // no weathering under any raveling
  EXPECT_EQ(inside_patch_px(ravel_m, rh), 0);                          // no Ravel-M under Ravel-H
}

TEST(SurfaceClean, OtherClassesUntouched) {
  const Polygon crack = rect(0.1, 0.49, 0.9, 0.51, kLtM), patch = rect(0.2, 0.2, 0.3, 0.3, kPatchM);
  Polygons polys{rect(0, 0, 1, 1, class_id_by_name("Weather-No")), rect(0.4, 0.4, 0.6, 0.6, kWeatherH), crack, patch};
  surface_clean(polys, 1200, 1200, "Bob");
  const auto find = [&](qint64 uid) {
    return std::find_if(polys.begin(), polys.end(), [&](const Polygon& p) { return p.uid == uid; });
  };
  ASSERT_NE(find(crack.uid), polys.end());
  EXPECT_EQ(find(crack.uid)->pts, crack.pts);
  ASSERT_NE(find(patch.uid), polys.end());
  EXPECT_EQ(find(patch.uid)->pts, patch.pts);
}

// ---- merge tool ---------------------------------------------------------------------------------------------------

namespace {

QSet<qint64> uids_of(const Polygons& polys) {
  QSet<qint64> out;
  for (const auto& p : polys) out.insert(p.uid);
  return out;
}

}  // namespace

TEST(Merge, TwoOverlappingBecomeOne) {
  Polygon a = rect(0.1, 0.1, 0.3, 0.3, kPatchM), b = rect(0.2, 0.2, 0.4, 0.4, kPatchM);
  b.origin = 4;  // the member with an AI origin is the one kept
  b.source = kSourceAi;
  a.source = kSourceAdded;
  Polygons polys{a, b};
  const MergeResult r = merge_overlapping(polys, uids_of(polys), 1200, 1200);
  EXPECT_EQ(r.merged, 2);
  EXPECT_EQ(r.groups, 1);
  ASSERT_EQ(polys.size(), 1u);
  EXPECT_EQ(polys[0].cls, kPatchM);
  EXPECT_EQ(polys[0].origin, std::optional<int>(4));
  EXPECT_EQ(polys[0].source, kSourceAi);
  EXPECT_NE(polys[0].uid, a.uid);
  EXPECT_NE(polys[0].uid, b.uid);
  EXPECT_EQ(r.new_uids, QSet<qint64>{polys[0].uid});
  // the union: both squares, nothing else
  const cv::Mat merged = fill_mask(polys, 1200, 1200, 1200), both = fill_mask({a, b}, 1200, 1200, 1200);
  EXPECT_LT(cv::countNonZero(merged != both), 0.01 * cv::countNonZero(both));
}

TEST(Merge, ChainMergesIntoOne) {
  Polygons polys{rect(0.1, 0.1, 0.3, 0.2, kLtM), rect(0.5, 0.1, 0.7, 0.2, kLtM), rect(0.25, 0.1, 0.55, 0.2, kLtM)};
  const MergeResult r = merge_overlapping(polys, uids_of(polys), 1200, 1200);  // 1st and 2nd only meet through the 3rd
  EXPECT_EQ(r.merged, 3);
  EXPECT_EQ(r.groups, 1);
  ASSERT_EQ(polys.size(), 1u);
  const Quantities q = compute(polys, 1200, 1200);
  EXPECT_GT(q["L-T-M"], 0);
}

TEST(Merge, NotMerged) {
  const auto unchanged = [](Polygons polys) {
    const Polygons before = polys;
    const MergeResult r = merge_overlapping(polys, uids_of(polys), 1200, 1200);
    bool same = !r.changed() && r.merged == 0 && polys.size() == before.size();
    for (size_t i = 0; same && i < polys.size(); ++i) same = polys[i].uid == before[i].uid && polys[i].pts == before[i].pts;
    return same;
  };
  EXPECT_TRUE(unchanged({rect(0.1, 0.1, 0.3, 0.3, kPatchM), rect(0.2, 0.2, 0.4, 0.4, kPatchH)}));  // other severity
  EXPECT_TRUE(unchanged({rect(0.1, 0.1, 0.3, 0.3, kPatchM), rect(0.2, 0.2, 0.4, 0.4, kRavelH)}));  // other type
  EXPECT_TRUE(unchanged({rect(0.1, 0.1, 0.2, 0.2, kPatchM), rect(0.5, 0.5, 0.6, 0.6, kPatchM)}));  // apart
  EXPECT_TRUE(unchanged({rect(0.1, 0.1, 0.3, 0.3, kPatchM), rect(0.3, 0.1, 0.5, 0.3, kPatchM)}));  // shared edge only
  EXPECT_TRUE(unchanged({rect(0.1, 0.1, 0.3, 0.3, kPatchM)}));
  EXPECT_TRUE(unchanged({}));
}

TEST(Merge, ThinCrackInsideWidePolygon) {
  // 2 px wide: it has no eroded core of its own, the wide polygon's core decides
  Polygons polys{rect(0.1, 0.1, 0.5, 0.5, kLtM), rect(0.2, 0.3, 0.4, 0.3 + 2.0 / 1200, kLtM)};
  EXPECT_EQ(merge_overlapping(polys, uids_of(polys), 1200, 1200).groups, 1);
  EXPECT_EQ(polys.size(), 1u);
}

TEST(Merge, MixedSelectionMergesWhatQualifies) {
  const Polygon loner = rect(0.8, 0.8, 0.9, 0.9, kPatchM), other_cls = rect(0.15, 0.15, 0.25, 0.25, kRavelH);
  Polygons polys{rect(0.1, 0.1, 0.3, 0.3, kPatchM), other_cls,
                 rect(0.2, 0.2, 0.4, 0.4, kPatchM), loner,
                 rect(0.6, 0.1, 0.7, 0.2, kLtM),    rect(0.65, 0.1, 0.75, 0.2, kLtM)};
  const MergeResult r = merge_overlapping(polys, uids_of(polys), 1200, 1200);
  EXPECT_EQ(r.groups, 2);
  EXPECT_EQ(r.merged, 4);
  EXPECT_EQ(r.new_uids.size(), 2);
  ASSERT_EQ(polys.size(), 4u);
  EXPECT_EQ(polys[0].cls, kPatchM);  // merged polygons take the place of their first member
  EXPECT_EQ(polys[1].uid, other_cls.uid);
  EXPECT_EQ(polys[1].pts, other_cls.pts);
  EXPECT_EQ(polys[2].uid, loner.uid);
  EXPECT_EQ(polys[2].pts, loner.pts);
  EXPECT_EQ(polys[3].cls, kLtM);
}

TEST(Merge, OnlySelectedPolygons) {
  const Polygon a = rect(0.1, 0.1, 0.3, 0.3, kPatchM), b = rect(0.2, 0.2, 0.4, 0.4, kPatchM),
                c = rect(0.35, 0.35, 0.5, 0.5, kPatchM);  // overlaps b but is not selected
  Polygons polys{a, b, c};
  const MergeResult r = merge_overlapping(polys, {a.uid, b.uid}, 1200, 1200);
  EXPECT_EQ(r.merged, 2);
  ASSERT_EQ(polys.size(), 2u);
  EXPECT_EQ(polys[1].uid, c.uid);
  EXPECT_EQ(polys[1].pts, c.pts);
  Polygons one{a, b};
  EXPECT_FALSE(merge_overlapping(one, {a.uid}, 1200, 1200).changed());
}
