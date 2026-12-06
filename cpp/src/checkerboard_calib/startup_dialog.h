// GTK startup dialog, ported from calibrate_checkerboard.py's
// prompt_for_inputs(): a small window asking for the calibration/comparison
// video paths, project folder, number of checkerboards (2 / 4 dropdown), and
// road width in pixels, each pre-filled
// with a default. Shown by main.cpp only when --cal wasn't given on the
// command line, so the CLI path (scripting/automation) stays available.
#pragma once

#include <optional>
#include <string>

#include "config.h"

struct StartupInputs {
  std::string cal;
  std::string cmp;
  std::string project;
  std::string boards;      // "2" or "4"
  std::string road_width;  // raw text; caller parses/validates
};

// Returns std::nullopt if the window was closed without submitting
// (matches the Python script's "cancelled - no input submitted").
std::optional<StartupInputs> show_startup_dialog(const Config& cfg);
