#include "output.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "geometry.h"

namespace fs = std::filesystem;

cv::Mat draw_overlay(const cv::Mat& frame, const std::vector<std::optional<BoardGrid>>& board_img_grids,
                      const std::vector<std::array<cv::Point2f, 4>>& handles_list) {
  cv::Mat out = frame.clone();
  for (const auto& g : board_img_grids) {
    if (!g) continue;
    for (const auto& p : g->pts) cv::circle(out, p, 6, cv::Scalar(0, 200, 0), -1);
  }
  for (size_t bi = 0; bi < handles_list.size(); ++bi) {
    const auto& h = handles_list[bi];
    std::vector<cv::Point> hs(4);
    for (int i = 0; i < 4; ++i) {
      hs[i] = cv::Point(static_cast<int>(std::lround(h[i].x)), static_cast<int>(std::lround(h[i].y)));
    }
    auto labels = screen_labels(h);
    cv::polylines(out, std::vector<std::vector<cv::Point>>{hs}, true, cv::Scalar(0, 255, 255), 3);
    for (int i = 0; i < 4; ++i) {
      cv::circle(out, hs[i], 16, cv::Scalar(0, 0, 255), 3);
      std::string tag = handles_list.size() == 1 ? labels[i] : (std::to_string(bi + 1) + ":" + labels[i]);
      cv::putText(out, tag, cv::Point(hs[i].x + 20, hs[i].y + 6), cv::FONT_HERSHEY_SIMPLEX, 1.1,
                  cv::Scalar(0, 0, 255), 3);
    }
  }
  return out;
}

std::pair<std::array<cv::Point2f, 4>, std::pair<double, double>> roi_click_quad(const Config& cfg,
                                                                                 cv::Point2f cmp_roi_pt) {
  double rx = cmp_roi_pt.x, ry = cmp_roi_pt.y;
  double w_px = cfg.road_width_px;
  double h_px = std::min(cfg.roi_click_height_max_ft * cfg.pixels_per_foot,
                          std::max(cfg.roi_click_height_min_ft * cfg.pixels_per_foot, ry));
  double x0 = rx - w_px, y0 = ry - h_px;
  std::array<cv::Point2f, 4> quad = {cv::Point2f(static_cast<float>(x0), static_cast<float>(y0)),
                                      cv::Point2f(static_cast<float>(rx), static_cast<float>(y0)),
                                      cv::Point2f(static_cast<float>(rx), static_cast<float>(ry)),
                                      cv::Point2f(static_cast<float>(x0), static_cast<float>(ry))};
  return {quad, {w_px / cfg.pixels_per_foot, h_px / cfg.pixels_per_foot}};
}

namespace {

// Shared tail of build_para()/build_para_from_roi(): fits M from pts1_f
// (oblique px, TL/TR/BR/BL) to pts2_f (canvas px), replicates
// image_pro_sh_v3.perspective_to_topdown() exactly, and derives roi_list.
// crop_size unset: roi_list is pts2_f's own bounding box in the trimmed
// canvas. crop_size set: roi_list is a fixed-size window centered on the
// calibration target's own centroid (see the Python docstring).
ParaResult finish_para(const Config& cfg, const cv::Mat& frame, const std::array<cv::Point2f, 4>& pts1_f,
                        const std::array<cv::Point2f, 4>& pts2_f, int frame_w,
                        const std::optional<cv::Point2d>& crop_size) {
  std::vector<cv::Point2f> ip(pts1_f.begin(), pts1_f.end());
  std::vector<cv::Point2f> op(pts2_f.begin(), pts2_f.end());
  cv::Mat M = cv::getPerspectiveTransform(ip, op);

  int out_w = static_cast<int>(cv::norm(pts2_f[0] - pts2_f[1])) * 6;
  int out_h = static_cast<int>(cv::norm(pts2_f[1] - pts2_f[2])) * 6;
  cv::Mat warp;
  cv::warpPerspective(frame, warp, M, cv::Size(out_w, out_h));

  cv::Mat gray, mask;
  cv::cvtColor(warp, gray, cv::COLOR_BGR2GRAY);
  cv::threshold(gray, mask, 1, 255, cv::THRESH_BINARY);
  std::vector<cv::Point> nz;
  cv::findNonZero(mask, nz);
  cv::Rect bbox = cv::boundingRect(nz);
  cv::Mat trimmed = warp(bbox).clone();

  int x1_trim, width, height;
  if (!crop_size) {
    float pxmin = pts2_f[0].x - bbox.x, pxmax = pxmin, pymax = pts2_f[0].y - bbox.y;
    for (const auto& p : pts2_f) {
      float px = p.x - bbox.x, py = p.y - bbox.y;
      pxmin = std::min(pxmin, px);
      pxmax = std::max(pxmax, px);
      pymax = std::max(pymax, py);
    }
    x1_trim = static_cast<int>(std::lround(pxmin));
    width = static_cast<int>(std::lround(pxmax - pxmin));
    height = static_cast<int>(std::lround(pymax));
  } else {
    double w_px = crop_size->x, h_px = crop_size->y;
    cv::Point2f c(0.f, 0.f);
    for (const auto& p : pts1_f) c += p;
    c *= 0.25f;
    std::vector<cv::Point2f> csrc{c}, cdst;
    cv::perspectiveTransform(csrc, cdst, M);
    double tx = cdst[0].x - bbox.x, ty = cdst[0].y - bbox.y;
    x1_trim = static_cast<int>(std::lround(tx - w_px / 2.0));
    width = static_cast<int>(std::lround(w_px));
    height = static_cast<int>(std::lround(ty + h_px / 2.0));
  }

  x1_trim = std::max(0, std::min(x1_trim, std::max(0, bbox.width - width)));
  height = std::max(1, std::min(height, bbox.height));

  ParaResult res;
  for (int i = 0; i < 4; ++i) {
    res.pts1[i] = cv::Point2i(static_cast<int>(std::lround(pts1_f[i].x)), static_cast<int>(std::lround(pts1_f[i].y)));
    res.pts2[i] = cv::Point2i(static_cast<int>(std::lround(pts2_f[i].x)), static_cast<int>(std::lround(pts2_f[i].y)));
  }
  res.roi_list = {x1_trim + frame_w, cfg.roi_top, width, height};

  res.preview = trimmed;
  cv::rectangle(res.preview, cv::Point(x1_trim, 0), cv::Point(x1_trim + width, height), cv::Scalar(0, 255, 255), 4);
  return res;
}

std::string format_g(double v) {
  std::ostringstream oss;
  oss << std::defaultfloat << std::setprecision(6) << v;
  return oss.str();
}

}  // namespace

ParaResult build_para(const Config& cfg, const cv::Mat& frame, const cv::Mat& H,
                       const std::vector<BoardGrid>& obj_grids, int frame_w, double& side_ft) {
  std::vector<cv::Point2f> all_obj;
  for (const auto& g : obj_grids) all_obj.insert(all_obj.end(), g.pts.begin(), g.pts.end());
  double bcx = 0.0, bcy = 0.0;
  for (const auto& p : all_obj) {
    bcx += p.x;
    bcy += p.y;
  }
  bcx /= all_obj.size();
  bcy /= all_obj.size();

  cv::Mat Hinv = H.inv();
  int fh = frame.rows, fw = frame.cols;
  double mx = 0.15 * fw, my = 0.15 * fh;

  std::array<cv::Point2f, 4> pts1_f{};
  bool found = false;
  const double step = 0.5;
  int n_steps = static_cast<int>(std::lround((cfg.para_square_ft_max - cfg.para_square_ft_min) / step));
  for (int i = 0; i <= n_steps; ++i) {
    double s = cfg.para_square_ft_max - i * step;
    double half = s * cfg.pixels_per_foot / 2.0;
    std::vector<cv::Point2f> sq = {
        cv::Point2f(static_cast<float>(bcx - half), static_cast<float>(bcy - half)),
        cv::Point2f(static_cast<float>(bcx + half), static_cast<float>(bcy - half)),
        cv::Point2f(static_cast<float>(bcx + half), static_cast<float>(bcy + half)),
        cv::Point2f(static_cast<float>(bcx - half), static_cast<float>(bcy + half))};
    std::vector<cv::Point2f> p;
    cv::perspectiveTransform(sq, p, Hinv);
    bool ok = std::all_of(p.begin(), p.end(), [&](const cv::Point2f& pt) {
      return pt.x > -mx && pt.x < fw + mx && pt.y > -my && pt.y < fh + my;
    });
    if (ok) {
      side_ft = s;
      std::copy(p.begin(), p.end(), pts1_f.begin());
      found = true;
      break;
    }
  }
  if (!found) {
    side_ft = cfg.para_square_ft_min;
    double half = side_ft * cfg.pixels_per_foot / 2.0;
    std::vector<cv::Point2f> sq = {
        cv::Point2f(static_cast<float>(bcx - half), static_cast<float>(bcy - half)),
        cv::Point2f(static_cast<float>(bcx + half), static_cast<float>(bcy - half)),
        cv::Point2f(static_cast<float>(bcx + half), static_cast<float>(bcy + half)),
        cv::Point2f(static_cast<float>(bcx - half), static_cast<float>(bcy + half))};
    std::vector<cv::Point2f> p;
    cv::perspectiveTransform(sq, p, Hinv);
    std::copy(p.begin(), p.end(), pts1_f.begin());
    std::cout << "  [warn] even a " << format_g(cfg.para_square_ft_min)
              << " ft virtual square leaves the frame; calibration_para.txt will be rough. Consider "
                 "calibrating with the large ruler square (calibrate3.py).\n";
  }
  std::cout << "  calibration_para.txt virtual ground square: " << format_g(side_ft) << " ft\n";

  double s_px = side_ft * cfg.pixels_per_foot;
  cv::Point2f c(0.f, 0.f);
  for (const auto& p : pts1_f) c += p;
  c *= 0.25f;
  std::array<cv::Point2f, 4> pts2_f = {
      cv::Point2f(static_cast<float>(c.x - s_px / 2), static_cast<float>(c.y - s_px / 2)),
      cv::Point2f(static_cast<float>(c.x + s_px / 2), static_cast<float>(c.y - s_px / 2)),
      cv::Point2f(static_cast<float>(c.x + s_px / 2), static_cast<float>(c.y + s_px / 2)),
      cv::Point2f(static_cast<float>(c.x - s_px / 2), static_cast<float>(c.y + s_px / 2))};

  return finish_para(cfg, frame, pts1_f, pts2_f, frame_w,
                      cv::Point2d(cfg.road_width_px, cfg.road_width_px));
}

std::optional<ParaResult> build_para_from_roi(const Config& cfg, const cv::Mat& frame, const cv::Mat& H,
                                               cv::Point2f cmp_roi_pt, int frame_w, double& width_ft,
                                               double& height_ft) {
  auto [quad, wh] = roi_click_quad(cfg, cmp_roi_pt);
  width_ft = wh.first;
  height_ft = wh.second;

  cv::Mat Hinv = H.inv();
  std::vector<cv::Point2f> qv(quad.begin(), quad.end());
  std::vector<cv::Point2f> pts1_v;
  cv::perspectiveTransform(qv, pts1_v, Hinv);

  int fh = frame.rows, fw = frame.cols;
  double mx = 0.15 * fw, my = 0.15 * fh;
  bool ok = std::all_of(pts1_v.begin(), pts1_v.end(), [&](const cv::Point2f& p) {
    return p.x > -mx && p.x < fw + mx && p.y > -my && p.y < fh + my;
  });
  if (!ok) return std::nullopt;

  cv::Point2f c(0.f, 0.f);
  for (const auto& p : pts1_v) c += p;
  c *= 0.25f;
  double w_px = width_ft * cfg.pixels_per_foot, h_px = height_ft * cfg.pixels_per_foot;
  std::array<cv::Point2f, 4> pts2_f = {
      cv::Point2f(static_cast<float>(c.x - w_px / 2), static_cast<float>(c.y - h_px / 2)),
      cv::Point2f(static_cast<float>(c.x + w_px / 2), static_cast<float>(c.y - h_px / 2)),
      cv::Point2f(static_cast<float>(c.x + w_px / 2), static_cast<float>(c.y + h_px / 2)),
      cv::Point2f(static_cast<float>(c.x - w_px / 2), static_cast<float>(c.y + h_px / 2))};
  std::array<cv::Point2f, 4> pts1_f;
  std::copy(pts1_v.begin(), pts1_v.end(), pts1_f.begin());

  return finish_para(cfg, frame, pts1_f, pts2_f, frame_w, std::nullopt);
}

void prepend_calibration_entry(const std::string& path, const std::vector<std::string>& new_lines) {
  std::vector<std::string> old;
  {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) old.push_back(line + "\n");
  }
  fs::path p(path);
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::ofstream out(path, std::ios::trunc);
  for (const auto& l : new_lines) out << l;
  for (const auto& l : old) out << l;
}

namespace {

// Minimal NPY v1.0 writer (np.load-compatible) for a row-major double
// matrix -- nothing in cpp/ writes .npy today, and adding a dependency for
// one 3x3 matrix isn't worth it.
void write_npy_f64(const std::string& path, const double* data, int rows, int cols) {
  std::ostringstream header_stream;
  header_stream << "{'descr': '<f8', 'fortran_order': False, 'shape': (" << rows << ", " << cols << "), }";
  std::string header = header_stream.str();
  size_t unpadded = 6 + 2 + 2 + header.size() + 1;
  size_t padded = ((unpadded + 63) / 64) * 64;
  header.append(padded - unpadded, ' ');
  header.push_back('\n');

  std::ofstream out(path, std::ios::binary);
  if (!out.is_open()) throw std::runtime_error("Could not write npy: " + path);
  const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
  out.write(magic, 6);
  const char version[2] = {1, 0};
  out.write(version, 2);
  uint16_t header_len = static_cast<uint16_t>(header.size());
  out.write(reinterpret_cast<const char*>(&header_len), 2);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(sizeof(double) * rows * cols));
}

std::string json_num(double v) {
  std::ostringstream oss;
  oss << std::setprecision(12) << v;
  return oss.str();
}

template <size_t N>
std::string json_point2i_array(const std::array<cv::Point2i, N>& pts) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < N; ++i) {
    oss << "[" << pts[i].x << ", " << pts[i].y << "]" << (i + 1 < N ? ", " : "");
  }
  oss << "]";
  return oss.str();
}

template <size_t N>
std::string json_int_array(const std::array<int, N>& v) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < N; ++i) oss << v[i] << (i + 1 < N ? ", " : "");
  oss << "]";
  return oss.str();
}

std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out;
}

std::string iso_now() {
  std::time_t now = std::time(nullptr);
  std::tm tm_buf{};
  localtime_r(&now, &tm_buf);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm_buf);
  return buf;
}

void write_calibration_json(const std::string& path, const Config& cfg, int idx, cv::Size pattern,
                             int num_boards, int rotation, bool manual, double err, const cv::Mat& H,
                             const std::vector<std::array<cv::Point2i, 4>>& board_outer_oblique,
                             const std::vector<std::array<cv::Point2i, 4>>& board_outer_topdown,
                             const std::optional<double>& para_square_ft, const std::string& roi_source,
                             const std::array<cv::Point2i, 4>& pts1, const std::array<cv::Point2i, 4>& pts2,
                             const std::array<int, 4>& roi_list, const std::vector<cv::Point2f>& offsets_px) {
  cv::Size canvas = canvas_size(cfg);
  auto [grid_rows, grid_cols] = board_grid_shape(cfg, num_boards);
  std::ofstream out(path);
  if (!out.is_open()) throw std::runtime_error("Could not write JSON: " + path);

  out << "{\n";
  out << "  \"video\": \"" << json_escape(cfg.cali_video_path) << "\",\n";
  out << "  \"frame_index\": " << idx << ",\n";
  out << "  \"checkerboard_inner\": [" << pattern.width << ", " << pattern.height << "],\n";
  out << "  \"num_boards\": " << num_boards << ",\n";
  out << "  \"board_grid\": [" << grid_rows << ", " << grid_cols << "],\n";
  out << "  \"board_gap_ft\": " << (num_boards > 1 ? json_num(cfg.board_gap_ft) : "null") << ",\n";
  out << "  \"board_row_gap_ft\": " << (grid_rows > 1 ? json_num(cfg.board_row_gap_ft) : "null") << ",\n";
  out << "  \"board_offsets_ft\": [";
  for (size_t i = 0; i < offsets_px.size(); ++i) {
    out << (i ? ", " : "") << "[" << json_num(std::round(offsets_px[i].x / cfg.pixels_per_foot * 1000.0) / 1000.0)
        << ", " << json_num(std::round(offsets_px[i].y / cfg.pixels_per_foot * 1000.0) / 1000.0) << "]";
  }
  out << "],\n";
  out << "  \"square_edge\": " << json_num(cfg.square_edge) << ",\n";
  out << "  \"square_edge_unit\": \"" << cfg.square_edge_unit << "\",\n";
  out << "  \"pixels_per_foot\": " << json_num(cfg.pixels_per_foot) << ",\n";
  out << "  \"canvas_size_px\": [" << canvas.width << ", " << canvas.height << "],\n";
  out << "  \"board_rotation\": " << rotation << ",\n";
  out << "  \"manual_adjusted\": " << (manual ? "true" : "false") << ",\n";
  out << "  \"reprojection_error_px\": " << json_num(err) << ",\n";
  out << "  \"reprojection_error_in\": " << json_num(err / cfg.pixels_per_foot * 12.0) << ",\n";

  out << "  \"H\": [\n";
  cv::Mat Hd;
  H.convertTo(Hd, CV_64F);
  for (int r = 0; r < Hd.rows; ++r) {
    out << "    [";
    for (int c = 0; c < Hd.cols; ++c) {
      out << json_num(Hd.at<double>(r, c)) << (c + 1 < Hd.cols ? ", " : "");
    }
    out << "]" << (r + 1 < Hd.rows ? ",\n" : "\n");
  }
  out << "  ],\n";

  out << "  \"board_outer_oblique\": [";
  for (size_t i = 0; i < board_outer_oblique.size(); ++i) {
    out << json_point2i_array(board_outer_oblique[i]) << (i + 1 < board_outer_oblique.size() ? ", " : "");
  }
  out << "],\n";

  out << "  \"board_outer_topdown\": [";
  for (size_t i = 0; i < board_outer_topdown.size(); ++i) {
    out << json_point2i_array(board_outer_topdown[i]) << (i + 1 < board_outer_topdown.size() ? ", " : "");
  }
  out << "],\n";

  out << "  \"para_square_ft\": " << (para_square_ft ? json_num(*para_square_ft) : "null") << ",\n";
  out << "  \"roi_source\": \"" << json_escape(roi_source) << "\",\n";
  out << "  \"pts1\": " << json_point2i_array(pts1) << ",\n";
  out << "  \"pts2\": " << json_point2i_array(pts2) << ",\n";
  out << "  \"roi_list\": " << json_int_array(roi_list) << ",\n";
  out << "  \"created\": \"" << iso_now() << "\"\n";
  out << "}\n";
}

}  // namespace

void save_all(const Config& cfg, const cv::Mat& frame, cv::VideoCapture& cap, cv::Size pattern, int idx,
              const cv::Mat& H, double err, int rotation,
              const std::vector<std::array<cv::Point2f, 4>>& handles_list, bool manual,
              const std::vector<std::optional<BoardGrid>>& board_img_grids, int width_axis,
              const std::vector<cv::Point2f>& offsets_px, std::optional<cv::Point2f> roi_click_pt) {
  std::string out_dir = !cfg.output_dir.empty() ? cfg.output_dir
                                                 : fs::absolute(cfg.cali_video_path).parent_path().string();
  fs::create_directories(out_dir);
  std::string stem = fs::path(cfg.cali_video_path).stem().string();
  int num_boards = static_cast<int>(handles_list.size());
  auto obj_grids = object_grids(cfg, pattern, num_boards, rotation, width_axis, offsets_px);

  int frame_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));

  std::vector<std::array<cv::Point2i, 4>> board_outer_oblique(num_boards), board_outer_topdown(num_boards);
  for (int i = 0; i < num_boards; ++i) {
    for (int k = 0; k < 4; ++k) {
      board_outer_oblique[i][k] = cv::Point2i(static_cast<int>(std::lround(handles_list[i][k].x)),
                                               static_cast<int>(std::lround(handles_list[i][k].y)));
    }
    auto o = outer(obj_grids[i]);
    for (int k = 0; k < 4; ++k) {
      board_outer_topdown[i][k] =
          cv::Point2i(static_cast<int>(std::lround(o[k].x)), static_cast<int>(std::lround(o[k].y)));
    }
  }

  std::optional<double> para_side_ft;
  std::string roi_source = "auto (virtual square on the board assembly)";
  std::optional<ParaResult> result;
  if (roi_click_pt) {
    double roi_w_ft = 0.0, roi_h_ft = 0.0;
    result = build_para_from_roi(cfg, frame, H, *roi_click_pt, frame_w, roi_w_ft, roi_h_ft);
    if (!result) {
      std::cout << "  [warn] the comparison-window ROI box projects outside the calibration frame -- "
                   "falling back to the auto virtual square instead.\n";
    } else {
      roi_source = "comparison-window click (" + format_g(roi_w_ft) + "x" + format_g(roi_h_ft) + " ft)";
    }
  }
  ParaResult para;
  if (result) {
    para = *result;
  } else {
    double side_ft = 0.0;
    para = build_para(cfg, frame, H, obj_grids, frame_w, side_ft);
    para_side_ft = side_ft;
  }

  std::string npy_path = out_dir + "/" + stem + "_checkerboard_H.npy";
  std::string json_path = out_dir + "/" + stem + "_checkerboard_H.json";
  std::string td_path = out_dir + "/" + stem + "_topdown_preview.jpg";
  std::string ov_path = out_dir + "/" + stem + "_overlay_preview.jpg";
  std::string para_path = out_dir + "/" + stem + "_para_topdown_preview.jpg";
  std::string cal_path = out_dir + "/calibration_para.txt";

  cv::Mat Hc;
  H.convertTo(Hc, CV_64F);
  if (!Hc.isContinuous()) Hc = Hc.clone();
  write_npy_f64(npy_path, Hc.ptr<double>(), Hc.rows, Hc.cols);

  write_calibration_json(json_path, cfg, idx, pattern, num_boards, rotation, manual, err, H,
                          board_outer_oblique, board_outer_topdown, para_side_ft, roi_source, para.pts1,
                          para.pts2, para.roi_list, offsets_px);

  cv::Mat topdown;
  cv::warpPerspective(frame, topdown, H, canvas_size(cfg));
  cv::imwrite(td_path, topdown);

  std::vector<std::optional<BoardGrid>> overlay_grids(num_boards);
  for (int i = 0; i < num_boards; ++i) overlay_grids[i] = manual ? std::nullopt : board_img_grids[i];
  cv::imwrite(ov_path, draw_overlay(frame, overlay_grids, handles_list));
  cv::imwrite(para_path, para.preview);

  std::ostringstream header;
  header << "Calibration Video: " << cfg.cali_video_path << " frame " << idx << " (" << num_boards
         << "x checkerboard " << pattern.width << "x" << pattern.height << ", ROI: " << roi_source << ")";
  auto point_list_str = [](const std::array<cv::Point2i, 4>& pts) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < 4; ++i) oss << "(" << pts[i].x << ", " << pts[i].y << ")" << (i + 1 < 4 ? ", " : "");
    oss << "]";
    return oss.str();
  };
  auto int_list_str = [](const std::array<int, 4>& v) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < 4; ++i) oss << v[i] << (i + 1 < 4 ? ", " : "");
    oss << "]";
    return oss.str();
  };

  std::vector<std::string> new_lines = {header.str() + "\n", "pts1: " + point_list_str(para.pts1) + "\n",
                                         "pts2: " + point_list_str(para.pts2) + "\n",
                                         "roi_list: " + int_list_str(para.roi_list) + "\n"};
  prepend_calibration_entry(cal_path, new_lines);

  std::string project_folder = !cfg.project_folder.empty()
                                    ? cfg.project_folder
                                    : fs::absolute(cfg.cali_video_path).parent_path().filename().string();
  std::string project_cal_path = "outputimages/" + project_folder + "/calibration_para.txt";
  prepend_calibration_entry(project_cal_path, new_lines);

  std::cout << "\n  ROI source: " << roi_source << "\n";
  std::cout << "\n  wrote:\n";
  for (const auto& p : {npy_path, json_path, td_path, ov_path, para_path, cal_path}) {
    std::cout << "    " << p << "\n";
  }
  std::cout << "\n  reprojection error: " << format_g(err) << " px (" << format_g(err / cfg.pixels_per_foot * 12)
            << " in)\n";
  if (err > 3.0) {
    std::cout << "  [warn] reprojection error is high - re-check the corners, BOARD_ROTATION, BOARD_GAP_FT, "
                 "or CHECKERBOARD_INNER.\n";
  }
  std::cout << "\n  also copied into: " << project_cal_path << "\n";
  std::cout << "        (image_pro_sh_v3.py reads calibration_para.txt from there)\n";
}
