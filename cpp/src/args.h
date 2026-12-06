// CLI parsing, mirroring image_pro_sh_v3_para.py's main(argv):
//   image_pro -v <video_path> -p <project_folder> [-a <agency_name>] <create_label> <save_intermediate_images>
// e.g. image_pro -v data/10-25-24Keyes/GX010079.MP4 -p 10-25-24Keyes True False
#pragma once

#include <string>

struct Args {
  std::string agency_name;
  std::string video_path;
  std::string project_folder;
  bool create_label = false;
  bool save_intermediate_images = true;
};

// Prints the usage string and exits the process (matching the Python
// script's `-h` and error-path behavior of calling sys.exit()).
[[noreturn]] void print_usage_and_exit(int code);

// Parses argv (excluding argv[0]) the same way the Python script's
// getopt(argv, "ha:v:p:", [...]) does. Exits the process on `-h` or on a
// malformed command line, matching the Python behavior.
Args parse_args(int argc, char** argv);
