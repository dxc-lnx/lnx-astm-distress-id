#include "video_io.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <cmath>
#include <fstream>
#include <future>
#include <iostream>
#include <sstream>

#include "process_util.h"

namespace {

std::string trim(const std::string& s) {
  size_t start = s.find_first_not_of(" \t\r\n");
  size_t end = s.find_last_not_of(" \t\r\n");
  if (start == std::string::npos) return "";
  return s.substr(start, end - start + 1);
}

}  // namespace

VideoInfo get_video_info(const std::string& video_path) {
  cv::VideoCapture video(video_path);
  VideoInfo info;
  info.num_frames = static_cast<int>(video.get(cv::CAP_PROP_FRAME_COUNT));
  info.fps = video.get(cv::CAP_PROP_FPS);
  info.frame_width = static_cast<int>(video.get(cv::CAP_PROP_FRAME_WIDTH));
  info.frame_height = static_cast<int>(video.get(cv::CAP_PROP_FRAME_HEIGHT));
  video.release();
  return info;
}

std::vector<std::vector<double>> get_gps_coords(const std::string& video_path) {
  // exiftool -p kml.fmt -ee3 <video> > <video>.kml
  std::string cmd = "exiftool -p kml.fmt -ee3 " + video_path + " > " + video_path + ".kml";
  run_shell(cmd);

  std::vector<std::vector<double>> coords;
  std::ifstream f(video_path + ".kml");
  std::string line;
  const std::string open_tag = "<coordinates>";
  const std::string close_suffix = ",0</coordinates>";

  while (std::getline(f, line)) {
    if (line.find("coordinates") == std::string::npos) continue;

    size_t pos;
    while ((pos = line.find(open_tag)) != std::string::npos) line.erase(pos, open_tag.size());
    if ((pos = line.find(close_suffix)) != std::string::npos) line.erase(pos, close_suffix.size());

    std::vector<double> vals;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      // Matches Python's `[float(x) for x in line.split(',')]`: a malformed
      // token (e.g. a leftover closing tag when altitude != 0) throws, same
      // as the Python version's uncaught ValueError would.
      vals.push_back(std::stod(tok));
    }
    coords.push_back(vals);
  }

  return coords;
}

std::optional<std::string> get_creation_date(const std::string& video_path) {
  ProcessResult result = run_capture({"exiftool", "-CreateDate", video_path});

  std::istringstream iss(result.stdout_text);
  std::string line;
  while (std::getline(iss, line)) {
    if (line.find("Create Date") != std::string::npos) {
      auto pos = line.find(':');
      if (pos != std::string::npos) {
        return trim(line.substr(pos + 1));
      }
    }
  }
  return std::nullopt;
}

void extract_images_from_video(const std::string& video_path, const std::string& output_folder,
                                ThreadPool& pool) {
  cv::VideoCapture video(video_path);

  double fps_raw = video.get(cv::CAP_PROP_FPS);
  std::cout << "Frame rate: " << fps_raw << "\n";
  int fps = static_cast<int>(std::lround(fps_raw));
  int num_frames = static_cast<int>(video.get(cv::CAP_PROP_FRAME_COUNT));
  std::cout << "Running\n";

  int gap = (fps == 120) ? 3 : 1;  // matches Python: 30fps and "else" both use Gap=1

  std::vector<std::future<void>> pending;
  cv::Mat frame;
  for (int i = 0; i < num_frames; ++i) {
    bool ret = video.read(frame);
    if (ret && i % gap == 0) {
      std::string output_path = output_folder + "/frame_" + std::to_string(i) + ".jpg";
      cv::Mat frame_copy = frame.clone();  // independent buffer for the async writer
      pending.push_back(pool.submit([output_path, frame_copy]() {
        try {
          if (!cv::imwrite(output_path, frame_copy)) {
            std::cerr << "[ERROR] Failed to save frame: " << output_path << "\n";
          }
        } catch (const std::exception& e) {
          std::cerr << "[ERROR] Exception saving frame " << output_path << ": " << e.what()
                     << "\n";
        }
      }));
    }
  }
  video.release();

  // Mirrors exiting the Python `with ThreadPoolExecutor(...) as executor:`
  // block, which blocks until every submitted frame write has finished.
  for (auto& fut : pending) fut.get();
}
