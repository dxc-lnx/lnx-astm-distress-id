// Command-line SAM smoke test: loads the ONNX model on the requested device (with the same
// GPU -> CPU fallback as the app), encodes an image region, and prints the candidate polygons
// for the given clicks, the device actually used, and timings.
//
//   sam_probe <image> <x,y[,label]>... [--device auto|gpu|cpu] [--model auto|sam2.1_b|sam2.1_t]
//             [--models-dir DIR] [--crop x,y,w,h] [--save-masks PREFIX]
//
// Points are image pixels; label 1 = include (default), 0 = exclude. Without --crop the region is
// chosen like the app does for a view showing the whole image.
#include "sam/sam_engine.h"
#include "sam/sam_geometry.h"

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QFile>
#include <QStringList>

#include <opencv2/imgcodecs.hpp>

#include <cstdio>
#include <iostream>

using namespace dr;

int main(int argc, char** argv) {
  QCoreApplication app(argc, argv);
  QStringList args = app.arguments().mid(1);
  QString device = kSamDeviceAuto, model = kSamModelAuto, models_dir, save_prefix, image_path;
  Points points;
  std::vector<int> labels;
  std::optional<Crop> crop;
  for (int i = 0; i < args.size(); ++i) {
    const QString a = args[i];
    auto next = [&]() { return i + 1 < args.size() ? args[++i] : QString(); };
    if (a == "--device") {
      device = next();
    } else if (a == "--model") {
      model = next();
    } else if (a == "--models-dir") {
      models_dir = next();
    } else if (a == "--save-masks") {
      save_prefix = next();
    } else if (a == "--crop") {
      const QStringList v = next().split(',');
      if (v.size() == 4) crop = Crop{v[0].toInt(), v[1].toInt(), v[2].toInt(), v[3].toInt()};
    } else if (image_path.isEmpty()) {
      image_path = a;
    } else {
      const QStringList v = a.split(',');
      if (v.size() < 2) {
        std::cerr << "bad point: " << a.toStdString() << "\n";
        return 2;
      }
      points.emplace_back(v[0].toDouble(), v[1].toDouble());
      labels.push_back(v.size() > 2 ? v[2].toInt() : 1);
    }
  }
  if (image_path.isEmpty() || points.empty()) {
    std::cerr << "usage: sam_probe <image> <x,y[,label]>... [--device auto|gpu|cpu] [--model auto|sam2.1_b|sam2.1_t]"
                 " [--models-dir DIR] [--crop x,y,w,h] [--save-masks PREFIX]\n";
    return 2;
  }

  auto files = find_sam_model(model, models_dir);
  if (!files) {
    std::cerr << sam_available(models_dir).second.toStdString() << "\n";
    return 1;
  }
  QFile f(image_path);
  if (!f.open(QIODevice::ReadOnly)) {
    std::cerr << "cannot read " << image_path.toStdString() << "\n";
    return 1;
  }
  QByteArray bytes = f.readAll();
  cv::Mat img = cv::imdecode(cv::Mat(1, static_cast<int>(bytes.size()), CV_8U, bytes.data()), cv::IMREAD_COLOR);
  if (img.empty()) {
    std::cerr << "cannot decode " << image_path.toStdString() << "\n";
    return 1;
  }
  if (!crop) crop = choose_crop(img.cols, img.rows, cv::Rect2d(0, 0, img.cols, img.rows), points);

  try {
    QElapsedTimer t;
    t.start();
    SamEngine engine(*files, device);
    engine.load();
    std::printf("model   %s\n", files->encoder.toStdString().c_str());
    std::printf("device  %s%s\n", engine.device_used().toStdString().c_str(),
                engine.fallback_reason().isEmpty() ? "" : ("  (" + engine.fallback_reason().toStdString() + ")").c_str());
    std::printf("load    %lld ms\n", static_cast<long long>(t.restart()));
    engine.set_image(img(cv::Rect(crop->x, crop->y, crop->w, crop->h)).clone());
    std::printf("encode  %lld ms  (crop %d,%d %dx%d)\n", static_cast<long long>(t.restart()), crop->x, crop->y, crop->w,
                crop->h);
    Points local;
    for (const auto& p : points) local.emplace_back(p.x - crop->x, p.y - crop->y);
    auto masks = engine.predict(local, labels);
    std::printf("predict %lld ms  (%zu candidates)\n", static_cast<long long>(t.restart()), masks.size());
    for (size_t i = 0; i < masks.size(); ++i) {
      auto poly = mask_to_polygon(masks[i].mask, {double(crop->x), double(crop->y)}, 1.5);
      std::printf("  #%zu score %.3f  area %d px  polygon %zu vertices\n", i + 1, masks[i].score,
                  cv::countNonZero(masks[i].mask), poly ? poly->size() : 0);
      if (!save_prefix.isEmpty()) {
        cv::imwrite((save_prefix + QStringLiteral("_%1.png").arg(i)).toStdString(), masks[i].mask * 255);
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
