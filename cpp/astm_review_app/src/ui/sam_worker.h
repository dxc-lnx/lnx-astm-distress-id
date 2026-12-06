// Runs SAM off the UI thread: model load, image encoding and per-click prediction.
// Port of review_app/ui/sam_worker.py.
//
// Requests are coalesced: while one prediction runs, newer clicks replace any waiting request, so
// the preview always catches up with the latest set of points.
#pragma once

#include "sam/sam_engine.h"
#include "ui/canvas.h"

#include <QMutex>
#include <QObject>
#include <QThread>

#include <memory>
#include <optional>

namespace dr {

struct SamRequest {
  int req_id = 0;
  QString image_path;  // empty = preload only (tool selected)
  Crop crop;           // image pixels
  Points points;       // image pixels
  std::vector<int> labels;
};

class SamWorker : public QObject {
  Q_OBJECT

 public:
  // called from the UI thread
  void configure(const QString& model, const QString& models_dir, const QString& device);
  void submit(const SamRequest& request);
  QString device_info() const;

 signals:
  void status(const QString& text);
  // req_id, candidates best first, crop
  void mask_ready(int req_id, const QVector<dr::SamCandidate>& candidates, const dr::Crop& crop);
  void error(const QString& text);
  void wake();

 public slots:
  void process();
  void shutdown();

 private:
  QString ready_text(std::optional<double> ms = std::nullopt) const;
  void ensure_engine(const QString& model, const QString& models_dir, const QString& device);

  mutable QMutex lock_;
  std::optional<SamRequest> pending_;
  QString model_ = kSamModelAuto, models_dir_, device_ = kSamDeviceAuto;
  QString device_info_;

  // worker thread only
  std::unique_ptr<SamEngine> engine_;
  QString engine_key_;
  QString image_path_;
  cv::Mat image_;
  std::optional<std::pair<QString, Crop>> encoded_;
};

// Owns the worker thread. Lives in the UI thread.
class SamService : public QObject {
  Q_OBJECT

 public:
  explicit SamService(QObject* parent = nullptr);
  ~SamService() override;

  void configure(const QString& model, const QString& models_dir, const QString& device);
  void submit(const SamRequest& request);
  void preload();  // load the model now (when the SAM tool is picked) so the first click is fast
  QString device_info() const;
  void stop();

 signals:
  void status(const QString& text);
  void mask_ready(int req_id, const QVector<dr::SamCandidate>& candidates, const dr::Crop& crop);
  void error(const QString& text);

 private:
  QThread thread_;
  SamWorker* worker_;
};

}  // namespace dr

Q_DECLARE_METATYPE(dr::Crop)
