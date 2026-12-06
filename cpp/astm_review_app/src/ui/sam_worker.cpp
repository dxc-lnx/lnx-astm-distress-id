#include "ui/sam_worker.h"

#include <QElapsedTimer>
#include <QFile>

#include <opencv2/imgcodecs.hpp>

namespace dr {

namespace {

cv::Mat imread_color(const QString& path) {
  // Read the bytes with Qt (handles non-ASCII Windows paths, which cv::imread doesn't)
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly)) return {};
  QByteArray data = f.readAll();
  return cv::imdecode(cv::Mat(1, static_cast<int>(data.size()), CV_8U, data.data()), cv::IMREAD_COLOR);
}

}  // namespace

// ---- SamWorker ---------------------------------------------------------------------------------------

void SamWorker::configure(const QString& model, const QString& models_dir, const QString& device) {
  QMutexLocker l(&lock_);
  model_ = model;
  models_dir_ = models_dir;
  device_ = device;
}

void SamWorker::submit(const SamRequest& request) {
  {
    QMutexLocker l(&lock_);
    pending_ = request;
  }
  emit wake();  // queued to the worker thread
}

QString SamWorker::device_info() const {
  QMutexLocker l(&lock_);
  return device_info_;
}

void SamWorker::process() {
  std::optional<SamRequest> req;
  QString model, models_dir, device;
  {
    QMutexLocker l(&lock_);
    req.swap(pending_);
    model = model_, models_dir = models_dir_, device = device_;
  }
  if (!req) return;
  try {
    ensure_engine(model, models_dir, device);
    if (req->points.empty()) {  // preload only (tool selected): model is ready
      emit status(ready_text());
      return;
    }
    if (!encoded_ || encoded_->first != req->image_path || encoded_->second != req->crop) {
      if (image_path_ != req->image_path) {
        image_ = imread_color(req->image_path);
        if (image_.empty()) throw std::runtime_error(("could not read " + req->image_path).toStdString());
        image_path_ = req->image_path;
      }
      const Crop c = req->crop;
      emit status(QStringLiteral("SAM: encoding %1×%2 px region on %3…")
                      .arg(c.w)
                      .arg(c.h)
                      .arg(engine_->on_gpu() ? QStringLiteral("GPU") : QStringLiteral("CPU")));
      const cv::Rect roi = cv::Rect(c.x, c.y, c.w, c.h) & cv::Rect(0, 0, image_.cols, image_.rows);
      engine_->set_image(image_(roi).clone());
      encoded_ = std::make_pair(req->image_path, req->crop);
    }
    {
      QMutexLocker l(&lock_);
      if (pending_) {  // a newer click arrived while encoding
        l.unlock();
        emit wake();
        return;
      }
    }
    Points local;
    for (const auto& p : req->points) local.emplace_back(p.x - req->crop.x, p.y - req->crop.y);
    QElapsedTimer t;
    t.start();
    QVector<SamCandidate> candidates;
    for (auto& m : engine_->predict(local, req->labels)) candidates.push_back({m.mask, m.score});  // non-empty masks
    const double ms = t.nsecsElapsed() / 1e6;
    emit mask_ready(req->req_id, candidates, req->crop);
    emit status(ready_text(ms));
  } catch (const std::exception& e) {  // show, don't crash the app
    emit error(QStringLiteral("SAM failed: %1").arg(QString::fromUtf8(e.what())));
  }
}

QString SamWorker::ready_text(std::optional<double> ms) const {
  QString text = QStringLiteral("SAM 2.1 %1 • %2")
                     .arg(engine_->files().name == kSamModelTiny ? QStringLiteral("tiny") : QStringLiteral("base+"))
                     .arg(engine_->on_gpu() ? QStringLiteral("GPU") : QStringLiteral("CPU"));
  return text + (ms ? QStringLiteral(" • %1 ms").arg(*ms, 0, 'f', 0) : QStringLiteral(" • ready"));
}

void SamWorker::ensure_engine(const QString& model, const QString& models_dir, const QString& device) {
  auto files = find_sam_model(model, models_dir);
  if (!files) throw std::runtime_error(sam_available(models_dir).second.toStdString());
  const QString key = files->encoder + u'|' + device;
  if (engine_ && engine_key_ == key) return;
  engine_.reset();
  emit status(QStringLiteral("SAM: loading %1…").arg(files->name));
  auto engine = std::make_unique<SamEngine>(*files, device);
  engine->load();
  engine_ = std::move(engine);
  engine_key_ = key;
  encoded_.reset();
  QString info = QStringLiteral("%1 on %2").arg(files->name, engine_->device_used());
  if (!engine_->fallback_reason().isEmpty()) info += QStringLiteral(" (%1)").arg(engine_->fallback_reason());
  QMutexLocker l(&lock_);
  device_info_ = info;
}

void SamWorker::shutdown() {
  engine_.reset();
  image_.release();
}

// ---- SamService --------------------------------------------------------------------------------------

SamService::SamService(QObject* parent) : QObject(parent), worker_(new SamWorker) {
  qRegisterMetaType<dr::Crop>();
  qRegisterMetaType<QVector<dr::SamCandidate>>();
  worker_->moveToThread(&thread_);
  connect(&thread_, &QThread::finished, worker_, &QObject::deleteLater);
  connect(worker_, &SamWorker::wake, worker_, &SamWorker::process, Qt::QueuedConnection);
  connect(worker_, &SamWorker::status, this, &SamService::status);
  connect(worker_, &SamWorker::mask_ready, this, &SamService::mask_ready);
  connect(worker_, &SamWorker::error, this, &SamService::error);
  thread_.start();
}

SamService::~SamService() { stop(); }

void SamService::configure(const QString& model, const QString& models_dir, const QString& device) {
  worker_->configure(model, models_dir, device);
}

void SamService::submit(const SamRequest& request) { worker_->submit(request); }

void SamService::preload() { worker_->submit(SamRequest{}); }

QString SamService::device_info() const { return worker_->device_info(); }

void SamService::stop() {
  if (thread_.isRunning()) {
    QMetaObject::invokeMethod(worker_, &SamWorker::shutdown, Qt::BlockingQueuedConnection);
    thread_.quit();
    thread_.wait(10000);  // let a running prediction finish
  }
}

}  // namespace dr
