#include "process_util.h"

#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

ProcessResult run_capture(const std::vector<std::string>& argv) {
  if (argv.empty()) throw std::runtime_error("run_capture: empty argv");

  int out_pipe[2];
  if (pipe(out_pipe) != 0) throw std::runtime_error("pipe() failed");

  pid_t pid = fork();
  if (pid < 0) throw std::runtime_error("fork() failed");

  if (pid == 0) {
    // Child: redirect stdout to the pipe, exec.
    dup2(out_pipe[1], STDOUT_FILENO);
    close(out_pipe[0]);
    close(out_pipe[1]);

    std::vector<char*> c_argv;
    c_argv.reserve(argv.size() + 1);
    for (const auto& s : argv) c_argv.push_back(const_cast<char*>(s.c_str()));
    c_argv.push_back(nullptr);

    execvp(c_argv[0], c_argv.data());
    _exit(127);  // exec failed
  }

  // Parent
  close(out_pipe[1]);
  ProcessResult result;
  std::array<char, 4096> buf{};
  ssize_t n;
  while ((n = read(out_pipe[0], buf.data(), buf.size())) > 0) {
    result.stdout_text.append(buf.data(), static_cast<size_t>(n));
  }
  close(out_pipe[0]);

  int status = 0;
  waitpid(pid, &status, 0);
  result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  return result;
}

int run_shell(const std::string& cmd) { return std::system(cmd.c_str()); }

void log_warning(const std::string& msg) {
  std::ofstream log("image_pro_log.txt", std::ios::app);
  if (!log.is_open()) return;

  auto now = std::chrono::system_clock::now();
  std::time_t now_c = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf{};
  localtime_r(&now_c, &tm_buf);

  std::ostringstream ts;
  ts << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S");
  log << "[" << ts.str() << "] WARNING: " << msg << "\n";
}
