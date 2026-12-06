// Port of review_app/tests/test_sam.py (helpers that need no model), plus an engine smoke test
// that runs when the exported ONNX files are present.
#include "sam/sam_engine.h"
#include "sam/sam_geometry.h"

#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>

#include <gtest/gtest.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>

using namespace dr;

namespace {

double min_x(const Points& p) {
  return std::min_element(p.begin(), p.end(), [](auto& a, auto& b) { return a.x < b.x; })->x;
}
double max_x(const Points& p) {
  return std::max_element(p.begin(), p.end(), [](auto& a, auto& b) { return a.x < b.x; })->x;
}
double min_y(const Points& p) {
  return std::min_element(p.begin(), p.end(), [](auto& a, auto& b) { return a.y < b.y; })->y;
}
double max_y(const Points& p) {
  return std::max_element(p.begin(), p.end(), [](auto& a, auto& b) { return a.y < b.y; })->y;
}

}  // namespace

TEST(SamGeometry, MaskToPolygonRectangleWithOffset) {
  cv::Mat m = cv::Mat::zeros(100, 200, CV_8U);
  m(cv::Range(20, 60), cv::Range(30, 130)).setTo(1);
  auto poly = mask_to_polygon(m, {1000, 500}, 1.5);
  ASSERT_TRUE(poly);
  EXPECT_EQ(poly->size(), 4u);
  EXPECT_EQ(min_x(*poly), 1030);
  EXPECT_EQ(max_x(*poly), 1129);
  EXPECT_EQ(min_y(*poly), 520);
  EXPECT_EQ(max_y(*poly), 559);
}

TEST(SamGeometry, MaskToPolygonKeepsLargestRegionAndHandlesEmpty) {
  cv::Mat m = cv::Mat::zeros(100, 100, CV_8U);
  m(cv::Range(10, 15), cv::Range(10, 15)).setTo(1);
  m(cv::Range(40, 90), cv::Range(40, 90)).setTo(1);
  auto poly = mask_to_polygon(m);
  ASSERT_TRUE(poly);
  EXPECT_GE(min_x(*poly), 40);
  EXPECT_FALSE(mask_to_polygon(cv::Mat::zeros(10, 10, CV_8U)));
  EXPECT_FALSE(mask_to_polygon(cv::Mat()));
}

TEST(SamGeometry, ChooseCropSquareFrameUsesWholeVisibleImage) {
  EXPECT_EQ(choose_crop(1200, 1200, {-100, -100, 1500, 1500}, {{600, 600}}), (Crop{0, 0, 1200, 1200}));
}

TEST(SamGeometry, ChooseCropTallFrameLimitsSizeAndContainsPoints) {
  // 1200 x 12000 stitched frame, whole image visible (zoomed out): don't encode it all
  Points pts = {{500, 9000}};
  Crop c = choose_crop(1200, 12000, {0, 0, 1200, 12000}, pts);
  EXPECT_LE(c.h, 2048);
  EXPECT_LE(c.w, 1200);
  EXPECT_TRUE(crop_contains(c, pts));
  EXPECT_GE(c.y, 0);
  EXPECT_LE(c.y + c.h, 12000);
}

TEST(SamGeometry, ChooseCropZoomedInGrowsToMinSideInsideImage) {
  Crop c = choose_crop(1200, 1200, {1150, 10, 100, 100}, {{1190, 40}});
  EXPECT_GE(c.w, 512);
  EXPECT_GE(c.h, 512);
  EXPECT_LE(c.x + c.w, 1200);
  EXPECT_GE(c.y, 0);
  EXPECT_TRUE(crop_contains(c, {{1190, 40}}));
}

TEST(SamGeometry, ChooseCropPointsSpreadWiderThanMaxAreKept) {
  Points pts = {{100, 100}, {100, 5000}};
  EXPECT_TRUE(crop_contains(choose_crop(1200, 12000, {0, 0, 800, 800}, pts), pts));
}

TEST(SamModel, AvailabilityReportsMissingFiles) {
  QTemporaryDir tmp;
  // An empty configured dir still searches the default dirs; when nothing is found the reason says where it looked
  auto [ok, reason] = sam_available(tmp.path());
  if (!ok) {
    EXPECT_TRUE(reason.contains("export_sam2_to_onnx.py"));
    EXPECT_TRUE(reason.contains(tmp.path()));
  }
  // Nothing is ever found inside the empty dir itself
  auto f = find_sam_model(kSamModelAuto, tmp.path());
  if (f) {
    EXPECT_FALSE(f->encoder.startsWith(tmp.path()));
  }
}

TEST(SamEngine, SegmentsABrightSquareOnCpu) {
  auto files = find_sam_model(kSamModelAuto, QStringLiteral(DR_REPO_ROOT "/cpp/astm_review_app/models"));
  if (!files) GTEST_SKIP() << "SAM ONNX files not exported";
  SamEngine engine(*files, kSamDeviceCpu);
  engine.load();
  EXPECT_EQ(engine.device_used(), "CPU");
  cv::Mat img(512, 512, CV_8UC3, cv::Scalar(60, 60, 60));
  img(cv::Rect(150, 200, 180, 120)).setTo(cv::Scalar(230, 230, 230));
  engine.set_image(img);
  auto masks = engine.predict({{240, 260}}, {1});
  ASSERT_FALSE(masks.empty());
  EXPECT_LE(masks.size(), 3u);
  for (size_t i = 1; i < masks.size(); ++i) EXPECT_GE(masks[i - 1].score, masks[i].score);
  // Some candidate is (close to) the square
  double best = 0;
  cv::Mat truth = cv::Mat::zeros(512, 512, CV_8U);
  truth(cv::Rect(150, 200, 180, 120)).setTo(1);
  for (const auto& m : masks) {
    ASSERT_EQ(m.mask.size(), img.size());
    const double inter = cv::countNonZero(m.mask & truth), uni = cv::countNonZero(m.mask | truth);
    best = std::max(best, inter / uni);
  }
  EXPECT_GT(best, 0.9);
  // Two points -> one answer
  EXPECT_EQ(engine.predict({{240, 260}, {50, 50}}, {1, 0}).size(), 1u);
}

TEST(SamEngine, BoxPromptFindsSquare) {
  auto files = find_sam_model(kSamModelAuto, QStringLiteral(DR_REPO_ROOT "/cpp/astm_review_app/models"));
  if (!files) GTEST_SKIP() << "SAM ONNX files not exported";
  SamEngine engine(*files, kSamDeviceCpu);
  engine.load();
  cv::Mat img(512, 512, CV_8UC3, cv::Scalar(60, 60, 60));
  img(cv::Rect(150, 200, 180, 120)).setTo(cv::Scalar(230, 230, 230));
  engine.set_image(img);
  cv::Mat truth = cv::Mat::zeros(512, 512, CV_8U);
  truth(cv::Rect(150, 200, 180, 120)).setTo(1);
  const auto best_iou = [&](const std::vector<SamMask>& masks) {
    double best = 0;
    for (const auto& m : masks) {
      best = std::max(best, cv::countNonZero(m.mask & truth) / double(cv::countNonZero(m.mask | truth)));
    }
    return best;
  };
  // Box alone: several candidates, one of them the square
  const auto masks = engine.predict({{130, 180}, {350, 340}}, {kSamBoxTopLeft, kSamBoxBottomRight});
  ASSERT_FALSE(masks.empty());
  EXPECT_GT(best_iou(masks), 0.9);
  // Box + an include click: one answer, still the square
  const auto refined = engine.predict({{130, 180}, {350, 340}, {240, 260}}, {kSamBoxTopLeft, kSamBoxBottomRight, 1});
  ASSERT_EQ(refined.size(), 1u);
  EXPECT_GT(best_iou(refined), 0.9);
}

// ---- outline detail (Rough ... Fine) ------------------------------------------------------------

namespace {

// Fixture written by review_app/tests/test_sam.py::test_write_cpp_parity_fixture
const QString kData = QStringLiteral(DR_REPO_ROOT "/cpp/astm_review_app/tests/data");

cv::Mat messy_mask() { return cv::imread((kData + "/sam_messy_mask.png").toStdString(), cv::IMREAD_GRAYSCALE); }

}  // namespace

TEST(SamDetail, IdenticalToPythonAtEveryLevel) {
  cv::Mat m = messy_mask();
  if (m.empty()) GTEST_SKIP() << "fixture missing: run pytest review_app/tests/test_sam.py";
  QFile f(kData + "/sam_detail_expected.json");
  ASSERT_TRUE(f.open(QIODevice::ReadOnly));
  const QJsonObject expected = QJsonDocument::fromJson(f.readAll()).object();
  for (int level = 1; level <= 5; ++level) {
    const SamShape s = sam_polygon(m, {1000, 500}, level);
    ASSERT_TRUE(s.polygon);
    const QJsonArray want = expected.value(QString::number(level)).toArray();
    ASSERT_EQ(static_cast<qsizetype>(s.polygon->size()), want.size()) << "level " << level;
    for (qsizetype i = 0; i < want.size(); ++i) {
      EXPECT_EQ((*s.polygon)[i].x, want[i].toArray()[0].toInt()) << "level " << level << " vertex " << i;
      EXPECT_EQ((*s.polygon)[i].y, want[i].toArray()[1].toInt()) << "level " << level << " vertex " << i;
    }
  }
}

TEST(SamDetail, CleanupFillsHolesKeepsCracksAndRougherHasFewerVertices) {
  cv::Mat m = messy_mask();
  if (m.empty()) GTEST_SKIP() << "fixture missing";
  cv::Mat cleaned = clean_sam_mask(m, 0);
  EXPECT_EQ(cleaned.at<uint8_t>(150, 150), 1);  // hole filled
  EXPECT_EQ(cleaned.at<uint8_t>(30, 30), 0);    // island dropped
  size_t prev = 0;
  for (int level = 1; level <= 5; ++level) {
    const SamShape s = sam_polygon(m, {0, 0}, level);
    ASSERT_TRUE(s.polygon);
    EXPECT_GE(s.polygon->size(), prev);  // finer = more vertices
    prev = s.polygon->size();
    EXPECT_EQ(s.mask.at<uint8_t>(285, 392), 1);  // 6-px crack tail survives every level
  }
  EXPECT_EQ(sam_polygon(m, {0, 0}, 1).mask.at<uint8_t>(100, 200), 1);  // notch closed at Rough
  EXPECT_EQ(sam_polygon(m, {0, 0}, 5).mask.at<uint8_t>(100, 200), 0);  // kept at Fine
}

// ---- SAM Region ---------------------------------------------------------------------------------------------------

namespace {

const Points kRegion{{100, 100}, {300, 100}, {300, 300}, {100, 300}};  // image px

}  // namespace

TEST(SamRegion, ClipsToRegion) {
  // Crop at (50, 50); the mask spills well past the region's right edge (x = 300)
  cv::Mat mask = cv::Mat::zeros(400, 400, CV_8U);
  mask(cv::Rect(100, 100, 250, 100)).setTo(1);
  const SamShapes s = sam_region_polygons(mask, {50, 50}, 3, kRegion);
  ASSERT_EQ(s.polygons.size(), 1u);
  for (const auto& p : s.polygons[0]) {
    EXPECT_GE(p.x, 99);
    EXPECT_LE(p.x, 301);
    EXPECT_GE(p.y, 99);
    EXPECT_LE(p.y, 301);
  }
  // Preview mask: nothing right of the region (crop x 250 = image x 300)
  EXPECT_EQ(cv::countNonZero(s.mask(cv::Rect(252, 0, 148, 400))), 0);
  EXPECT_GT(cv::countNonZero(s.mask), 140 * 100);
}

TEST(SamRegion, KeepsEveryPiece) {
  cv::Mat mask = cv::Mat::zeros(400, 400, CV_8U);
  mask(cv::Rect(60, 60, 40, 40)).setTo(1);    // inside (image 110..150)
  mask(cv::Rect(180, 180, 40, 40)).setTo(1);  // inside (image 230..270)
  mask(cv::Rect(300, 20, 40, 40)).setTo(1);   // outside (image x 350..390)
  const SamShapes s = sam_region_polygons(mask, {50, 50}, 3, kRegion);
  EXPECT_EQ(s.polygons.size(), 2u);
}

TEST(SamRegion, DropsTinyAndEmpty) {
  cv::Mat specks = cv::Mat::zeros(400, 400, CV_8U);
  specks(cv::Rect(100, 100, 3, 3)).setTo(1);
  EXPECT_TRUE(sam_region_polygons(specks, {50, 50}, 5, kRegion).polygons.empty());
  cv::Mat outside = cv::Mat::zeros(400, 400, CV_8U);
  outside(cv::Rect(300, 300, 80, 80)).setTo(1);
  EXPECT_TRUE(sam_region_polygons(outside, {50, 50}, 3, kRegion).polygons.empty());
}

// ---- To SAM: seed polygon edited by SAM masks ----

namespace {
const std::vector<Points> kSeed = {{{100, 100}, {200, 100}, {200, 140}, {100, 140}}};

double area_of(const SamShapes& s) {
  double a = 0;
  for (const auto& poly : s.polygons) {
    std::vector<cv::Point2f> c;
    for (const auto& p : poly) c.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
    a += cv::contourArea(c);
  }
  return a;
}
}  // namespace

TEST(SamEdit, SeedOnly) {
  const SamShapes s = sam_edit_polygons(kSeed, {}, 3);
  ASSERT_EQ(s.polygons.size(), 1u);
  EXPECT_NEAR(area_of(s), 100 * 40, 300);
  for (const auto& p : s.polygons[0]) {
    EXPECT_GE(p.x, 99);
    EXPECT_LE(p.x, 201);
    EXPECT_GE(p.y, 99);
    EXPECT_LE(p.y, 141);
  }
}

TEST(SamEdit, AddMergesAdjacentMask) {
  cv::Mat mask = cv::Mat::zeros(300, 300, CV_8U);
  mask(cv::Rect(140, 50, 100, 40)).setTo(1);  // image x 190..290, y 100..140: overlaps the seed's right end
  const SamShapes s = sam_edit_polygons(kSeed, {{mask, {50, 50}, true}}, 3);
  ASSERT_EQ(s.polygons.size(), 1u);
  EXPECT_NEAR(area_of(s), 190 * 40, 600);
}

TEST(SamEdit, RemoveSplitsSeed) {
  cv::Mat mask = cv::Mat::zeros(300, 300, CV_8U);
  mask(cv::Rect(90, 0, 20, 200)).setTo(1);  // image x 140..160 across the seed
  const SamShapes s = sam_edit_polygons(kSeed, {{mask, {50, 50}, false}}, 3);
  EXPECT_EQ(s.polygons.size(), 2u);
  EXPECT_NEAR(area_of(s), 80 * 40, 400);
}

TEST(SamEdit, RemoveEverything) {
  cv::Mat mask = cv::Mat::zeros(300, 300, CV_8U);
  mask(cv::Rect(0, 0, 250, 150)).setTo(1);
  EXPECT_TRUE(sam_edit_polygons(kSeed, {{mask, {50, 50}, false}}, 3).polygons.empty());
}
