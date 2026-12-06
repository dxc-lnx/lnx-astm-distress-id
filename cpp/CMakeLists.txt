cmake_minimum_required(VERSION 3.18)
project(image_pro_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio features2d calib3d flann ximgproc)
find_package(Threads REQUIRED)

# Optional: GPU-accelerated perspective warp, only available when the
# resolved OpenCV (see OpenCV_DIR / CMAKE_PREFIX_PATH) was itself built with
# CUDA modules -- e.g. the custom build under third_party/opencv_src (there
# is no apt package for this; see third_party/README.md). SIFT-based
# stitching (stitching.cpp) stays CPU-only regardless: OpenCV has no CUDA
# SIFT implementation, and switching detectors would change the Python
# script's actual stitching algorithm, not just its speed. Only cudawarping
# is used (not cudaarithm/cudaimgproc's cvtColor/threshold) -- see
# perspective.cpp's process_image_file_gpu for why.
find_package(OpenCV QUIET COMPONENTS cudev cudawarping)
if(TARGET opencv_cudawarping)
  set(HAVE_OPENCV_CUDA ON)
  message(STATUS "OpenCV CUDA modules found - GPU-accelerated perspective warp enabled")
else()
  set(HAVE_OPENCV_CUDA OFF)
  message(STATUS "OpenCV CUDA modules not found - perspective warp stays CPU-only "
                  "(build OpenCV with CUDA support and pass -DOpenCV_DIR=... to enable)")
endif()

# ONNX Runtime: no apt package exists for this, so it's expected as a locally
# extracted prebuilt release (see cpp/third_party/README.md). Point
# ONNXRUNTIME_ROOT at it, e.g.:
#   cmake -S cpp -B cpp/build -DONNXRUNTIME_ROOT=cpp/third_party/onnxruntime
if(NOT ONNXRUNTIME_ROOT)
  set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime")
endif()

find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  PATHS "${ONNXRUNTIME_ROOT}/include")
find_library(ONNXRUNTIME_LIB onnxruntime
  PATHS "${ONNXRUNTIME_ROOT}/lib")

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
  message(WARNING
    "ONNX Runtime not found under ONNXRUNTIME_ROOT='${ONNXRUNTIME_ROOT}'. "
    "Download a prebuilt onnxruntime-linux-x64-gpu-*.tgz release, extract it there "
    "(so include/onnxruntime_cxx_api.h and lib/libonnxruntime.so exist), and re-run "
    "cmake. The YOLO inference sources will not build until this is available.")
  set(HAVE_ONNXRUNTIME OFF)
else()
  message(STATUS "Found ONNX Runtime headers: ${ONNXRUNTIME_INCLUDE_DIR}")
  message(STATUS "Found ONNX Runtime library: ${ONNXRUNTIME_LIB}")
  set(HAVE_ONNXRUNTIME ON)
endif()

add_library(image_pro_core STATIC
  src/thread_pool.h
  src/process_util.cpp
  src/args.cpp
  src/calibration.cpp
  src/exif_gps.cpp
  src/video_io.cpp
  src/perspective.cpp
  src/stitching.cpp
  src/report.cpp
  src/label_cleanup/simplify_labels.cpp
  src/label_cleanup/clean_holes.cpp
)
target_include_directories(image_pro_core PUBLIC src)
target_link_libraries(image_pro_core PUBLIC ${OpenCV_LIBS} Threads::Threads)
if(HAVE_OPENCV_CUDA)
  target_compile_definitions(image_pro_core PUBLIC IMAGE_PRO_HAVE_OPENCV_CUDA=1)
endif()

# Optional: the interactive checkerboard calibration GUI (calibrate_checkerboard.py's
# port) needs highgui for its mouse-driven windows -- unlike image_pro, which
# is a headless batch pipeline and never opens a window. apt's libopencv-dev
# includes highgui (backed by GTK/Qt); the custom CUDA OpenCV build under
# third_party/opencv_cuda now also builds it with GTK (see third_party/README.md).
# startup_dialog.cpp additionally talks to GTK3 directly (raw gtk_* calls, not
# through OpenCV) for the calibration/comparison-path/project/road-width entry
# dialog shown when --cal isn't given on the command line.
find_package(OpenCV QUIET COMPONENTS highgui)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(GTK3 QUIET gtk+-3.0)
endif()
if(TARGET opencv_highgui AND GTK3_FOUND)
  message(STATUS "OpenCV highgui + GTK3 found - calibrate_checkerboard executable enabled")
  add_executable(calibrate_checkerboard
    src/checkerboard_calib/detect.cpp
    src/checkerboard_calib/geometry.cpp
    src/checkerboard_calib/output.cpp
    src/checkerboard_calib/gui.cpp
    src/checkerboard_calib/startup_dialog.cpp
    src/checkerboard_calib/main.cpp
  )
  target_include_directories(calibrate_checkerboard PRIVATE src ${GTK3_INCLUDE_DIRS})
  target_compile_options(calibrate_checkerboard PRIVATE ${GTK3_CFLAGS_OTHER})
  target_link_libraries(calibrate_checkerboard PRIVATE ${OpenCV_LIBS} opencv_highgui ${GTK3_LIBRARIES} Threads::Threads)
else()
  message(STATUS "OpenCV highgui and/or GTK3 (pkg-config gtk+-3.0) not found - "
                  "skipping calibrate_checkerboard executable.")
endif()

if(HAVE_ONNXRUNTIME)
  add_library(image_pro_inference STATIC
    src/inference/onnx_model.cpp
    src/inference/yolo_seg_decode.cpp
    src/inference/tta.cpp
    src/distress.cpp
    src/predict.cpp
  )
  target_include_directories(image_pro_inference PUBLIC src ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(image_pro_inference PUBLIC image_pro_core ${ONNXRUNTIME_LIB})
  target_compile_definitions(image_pro_inference PUBLIC IMAGE_PRO_HAVE_ONNXRUNTIME=1)

  add_executable(image_pro src/main.cpp)
  target_link_libraries(image_pro PRIVATE image_pro_inference)

  # Bake the CUDA execution provider's runtime dependencies (libonnxruntime,
  # and libcudnn/libcublasLt/etc from the pip-installed nvidia-*-cu12
  # packages in this repo's venv -- see third_party/README.md "Running on
  # GPU") into image_pro's RPATH, so it runs correctly without manually
  # exporting LD_LIBRARY_PATH every time. A missing library here previously
  # surfaced as an uncaught Ort::Exception ("libcudnn.so.9: cannot open
  # shared object file") that aborted the whole process.
  set(CMAKE_SKIP_BUILD_RPATH FALSE)
  set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)

  set(IMAGE_PRO_RPATH_DIRS "${ONNXRUNTIME_ROOT}/lib")
  if(HAVE_OPENCV_CUDA AND OpenCV_DIR)
    get_filename_component(_opencv_cuda_lib_dir "${OpenCV_DIR}/../.." ABSOLUTE)
    list(APPEND IMAGE_PRO_RPATH_DIRS "${_opencv_cuda_lib_dir}")
  endif()
  file(GLOB IMAGE_PRO_VENV_NVIDIA_LIB_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/../venv/lib/python*/site-packages/nvidia/*/lib")
  list(APPEND IMAGE_PRO_RPATH_DIRS ${IMAGE_PRO_VENV_NVIDIA_LIB_DIRS})

  set_target_properties(image_pro PROPERTIES
    BUILD_RPATH "${IMAGE_PRO_RPATH_DIRS}"
    INSTALL_RPATH "${IMAGE_PRO_RPATH_DIRS}")
  # libonnxruntime_providers_cuda.so is loaded via dlopen() from inside
  # libonnxruntime.so at CUDA-session-creation time, not linked directly into
  # image_pro -- so its own transitive deps (libcudnn.so.9 etc) need the
  # *process-wide* fallback search path that only classic DT_RPATH provides;
  # the default new-style DT_RUNPATH only covers an object's own direct
  # dependencies and would not reach it.
  target_link_options(image_pro PRIVATE "-Wl,--disable-new-dtags")
else()
  message(STATUS "Skipping image_pro executable and inference library (no ONNX Runtime).")
endif()
