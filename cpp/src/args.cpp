#include "args.h"

#include <getopt.h>

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

const char* kUsage =
    "Usage: image_pro -a <agency_name> -v <video_path> -p <project_folder> "
    "<create_label> <save_intermediate_images>";

std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

}  // namespace

void print_usage_and_exit(int code) {
  std::cout << kUsage << "\n";
  std::exit(code);
}

Args parse_args(int argc, char** argv) {
  Args args;

  static struct option long_options[] = {
      {"agency_name", required_argument, nullptr, 'a'},
      {"video_path", required_argument, nullptr, 'v'},
      {"p_folder", required_argument, nullptr, 'p'},
      {nullptr, 0, nullptr, 0},
  };

  optind = 1;  // allow repeated calls (e.g. in tests) to reset getopt's state
  int opt;
  while ((opt = getopt_long(argc, argv, "ha:v:p:", long_options, nullptr)) != -1) {
    switch (opt) {
      case 'h':
        print_usage_and_exit(0);
      case 'a':
        args.agency_name = optarg;
        break;
      case 'v':
        args.video_path = optarg;
        break;
      case 'p':
        args.project_folder = optarg;
        break;
      default:
        std::cerr << kUsage << "\n";
        std::exit(2);
    }
  }

  // Remaining positional args: create_label, save_intermediate_images.
  int remaining = argc - optind;
  if (remaining != 2) {
    std::cerr << kUsage << "\n";
    std::exit(2);
  }

  args.create_label = to_lower(argv[optind]) == "true";
  args.save_intermediate_images = std::string(argv[optind + 1]) == "True";

  return args;
}
