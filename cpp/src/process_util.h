// Small helpers for shelling out, used by video_io.cpp and exif_gps.cpp to
// mirror the Python script's `subprocess.run([...])` and `os.system(cmd)`
// calls to exiftool.
#pragma once

#include <string>
#include <vector>

struct ProcessResult {
  int exit_code = -1;
  std::string stdout_text;
};

// Runs argv[0] with the given arguments (no shell involved), capturing
// stdout. Equivalent to Python's subprocess.run(argv, capture_output=True,
// text=True).
ProcessResult run_capture(const std::vector<std::string>& argv);

// Runs a shell command string via /bin/sh, matching Python's os.system(cmd)
// (used only where the Python code itself relies on shell features like
// `>` redirection).
int run_shell(const std::string& cmd);

// Appends "[YYYY-MM-DD HH:MM:SS] WARNING: <msg>" to image_pro_log.txt in the
// current directory, matching the Python script's
// `logging.basicConfig(filename='image_pro_log.txt', ...)` +
// `logging.warning(...)` in find_disparity().
void log_warning(const std::string& msg);
