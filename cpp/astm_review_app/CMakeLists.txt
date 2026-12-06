# ASTM Distress Review (C++): native port of review_app/ (PySide6) with an ONNX Runtime SAM tool that
# runs on the GPU (DirectML on Windows, CUDA on Linux) or the CPU (macOS, or no usable GPU).
# See README.md for Windows (MSVC + vcpkg), Linux and macOS build steps.
cmake_minimum_required(VERSION 3.21)
project(distress_review VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_AUTOMOC ON)
if(WIN32)
  # dml_provider_factory.h pulls in windows.h: keep its min/max macros away from std::min/max
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
  add_compile_options(/utf-8 /W3 /permissive-)
else()
  add_compile_options(-Wall -Wextra -Wno-unused-parameter)
endif()

option(DR_BUILD_TESTS "Build unit tests (downloads GoogleTest at configure time)" ON)
option(DR_BUILD_APP "Build the Qt Widgets app" ON)

find_package(Qt6 REQUIRED COMPONENTS Core Gui Widgets)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

# ---- ONNX Runtime --------------------------------------------------------------------------
# A prebuilt release, extracted so that include/onnxruntime_cxx_api.h exists under it:
#   Windows: Microsoft.ML.OnnxRuntime.DirectML NuGet package (DirectML GPU + CPU)
#   Linux:   onnxruntime-linux-x64-gpu-*.tgz (CUDA GPU + CPU); defaults to ../third_party/onnxruntime
#   macOS:   onnxruntime-osx-arm64-*.tgz (CPU)
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime" CACHE PATH "ONNX Runtime root")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  PATHS "${ONNXRUNTIME_ROOT}/include" "${ONNXRUNTIME_ROOT}/build/native/include" NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_LIB onnxruntime
  PATHS "${ONNXRUNTIME_ROOT}/lib" "${ONNXRUNTIME_ROOT}/runtimes/win-x64/native" NO_DEFAULT_PATH)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
  message(FATAL_ERROR "ONNX Runtime not found under ONNXRUNTIME_ROOT='${ONNXRUNTIME_ROOT}'. See README.md.")
endif()
get_filename_component(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)
set(DR_HAVE_DML OFF)
if(WIN32 AND EXISTS "${ONNXRUNTIME_INCLUDE_DIR}/dml_provider_factory.h")
  set(DR_HAVE_DML ON)
endif()
message(STATUS "ONNX Runtime: ${ONNXRUNTIME_LIB} (DirectML: ${DR_HAVE_DML})")
# DirectML.dll from the Microsoft.AI.DirectML NuGet package (onnxruntime needs a newer DirectML than
# the one Windows ships in System32). Optional: without it Windows' own copy is tried.
set(DIRECTML_ROOT "" CACHE PATH "Extracted Microsoft.AI.DirectML package (contains bin/x64-win/DirectML.dll)")
set(DR_DIRECTML_DLL "")
if(DR_HAVE_DML AND DIRECTML_ROOT AND EXISTS "${DIRECTML_ROOT}/bin/x64-win/DirectML.dll")
  set(DR_DIRECTML_DLL "${DIRECTML_ROOT}/bin/x64-win/DirectML.dll")
  message(STATUS "DirectML: ${DR_DIRECTML_DLL}")
elseif(DR_HAVE_DML)
  message(WARNING "DIRECTML_ROOT not set (or has no bin/x64-win/DirectML.dll): the app will use Windows' "
                  "System32 DirectML.dll, which may be too old for ONNX Runtime. SAM then falls back to the CPU.")
endif()

# ---- libraries -------------------------------------------------------------------------------
add_library(dr_core STATIC
  src/core/pyfmt.cpp
  src/core/classes.cpp
  src/core/label_io.cpp
  src/core/quantities.cpp
  src/core/qa.cpp
  src/core/session.cpp
  src/core/exports.cpp
  src/core/expiry.cpp
  src/core/app_settings.cpp
  src/core/presence.cpp
  src/core/weather.cpp
  src/core/geometry.cpp
  src/core/patch_clean.cpp
  src/core/pred_images.cpp
)
target_include_directories(dr_core PUBLIC src)
target_link_libraries(dr_core PUBLIC Qt6::Core ${OpenCV_LIBS})
target_include_directories(dr_core PUBLIC ${OpenCV_INCLUDE_DIRS})

# ---- expiry -------------------------------------------------------------------------------------
# The app stops working after DR_EXPIRES_ON, or DR_VALID_DAYS after the configure date when DR_EXPIRES_ON
# is empty. The windows and macos presets in CMakePresets.json set DR_EXPIRES_ON on every configure.
# The date is fixed when cmake configures: re-run `cmake --preset ...` before packaging a new release.
set(DR_VALID_DAYS 365 CACHE STRING "Days the build stays usable, counted from the configure date (0 = never expires)")
set(DR_EXPIRES_ON "" CACHE STRING "Fixed expiry date YYYY-MM-DD (overrides DR_VALID_DAYS)")
set(DR_EXPIRY_CONTACT "the person who gave you this app" CACHE STRING "Who to ask for a new version (shown on expiry)")
option(DR_ALLOW_DATE_OVERRIDE "TESTING ONLY: honour DISTRESS_REVIEW_TODAY=YYYY-MM-DD" OFF)
string(TIMESTAMP DR_BUILD_DATE "%Y-%m-%d")
set(_dr_expiry_defs DR_BUILD_DATE="${DR_BUILD_DATE}" DR_VALID_DAYS=${DR_VALID_DAYS}
    DR_EXPIRES_ON="${DR_EXPIRES_ON}" DR_EXPIRY_CONTACT="${DR_EXPIRY_CONTACT}")
if(DR_ALLOW_DATE_OVERRIDE)
  list(APPEND _dr_expiry_defs DR_ALLOW_DATE_OVERRIDE=1)
  message(WARNING "DR_ALLOW_DATE_OVERRIDE is ON: do not ship this build (the expiry can be bypassed).")
endif()
set_source_files_properties(src/core/expiry.cpp PROPERTIES COMPILE_DEFINITIONS "${_dr_expiry_defs}")
if(DR_EXPIRES_ON)
  message(STATUS "ASTM Distress Review expires on ${DR_EXPIRES_ON}")
elseif(DR_VALID_DAYS GREATER 0)
  message(STATUS "ASTM Distress Review expires ${DR_VALID_DAYS} days after ${DR_BUILD_DATE} (exact date: Help > About)")
else()
  message(STATUS "ASTM Distress Review does not expire (DR_VALID_DAYS=0)")
endif()

add_library(dr_sam STATIC
  src/sam/sam_geometry.cpp
  src/sam/sam_engine.cpp
)
target_include_directories(dr_sam PUBLIC src ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(dr_sam PUBLIC dr_core ${ONNXRUNTIME_LIB})
if(DR_HAVE_DML)
  target_compile_definitions(dr_sam PRIVATE DR_HAVE_DML=1)
  if(DIRECTML_ROOT AND EXISTS "${DIRECTML_ROOT}/include/DirectML.h")
    # Prefer the package's DirectML.h over the (older) Windows SDK one
    target_include_directories(dr_sam BEFORE PRIVATE "${DIRECTML_ROOT}/include")
  endif()
endif()

# ---- app -------------------------------------------------------------------------------------
if(DR_BUILD_APP)
  add_library(dr_ui STATIC
    src/ui/polygon_item.cpp
    src/ui/canvas.cpp
    src/ui/frame_list.cpp
    src/ui/distress_panel.cpp
    src/ui/dialogs.cpp
    src/ui/sam_worker.cpp
    src/ui/main_window.cpp
  )
  target_link_libraries(dr_ui PUBLIC dr_sam Qt6::Widgets)
  # App icon (generated by tools/make_icon.py): .ico via .rc on Windows, .icns in the bundle on macOS,
  # and a PNG in Qt resources for the runtime window icon
  set(dr_icon_sources)
  if(WIN32)
    list(APPEND dr_icon_sources resources/app.rc)
  elseif(APPLE)
    list(APPEND dr_icon_sources resources/app.icns)
    set_source_files_properties(resources/app.icns PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
  endif()
  add_executable(ASTMDistressReview WIN32 MACOSX_BUNDLE src/main.cpp ${dr_icon_sources})
  qt_add_resources(ASTMDistressReview "app_icons" PREFIX "/" FILES resources/app_icon_256.png)
  target_link_libraries(ASTMDistressReview PRIVATE dr_ui)
  set_target_properties(ASTMDistressReview PROPERTIES
    MACOSX_BUNDLE_ICON_FILE app.icns
    MACOSX_BUNDLE_GUI_IDENTIFIER com.mtc.DistressReview
    MACOSX_BUNDLE_BUNDLE_NAME "ASTM Distress Review"
    MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
    MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}"
    MACOSX_BUNDLE_COPYRIGHT "MTC")
endif()

# Command-line SAM smoke test: image + point -> polygon, device used, timings
add_executable(sam_probe tools/sam_probe.cpp)
target_link_libraries(sam_probe PRIVATE dr_sam)

# ---- runtime library lookup ------------------------------------------------------------------
set(DR_EXE_TARGETS sam_probe)
if(DR_BUILD_APP)
  list(APPEND DR_EXE_TARGETS ASTMDistressReview)
endif()
if(WIN32)
  # onnxruntime.dll (+ DirectML.dll) next to the executables
  file(GLOB DR_ORT_DLLS "${ONNXRUNTIME_LIB_DIR}/*.dll")
  if(DR_DIRECTML_DLL)
    list(APPEND DR_ORT_DLLS "${DR_DIRECTML_DLL}")
  endif()
  foreach(tgt ${DR_EXE_TARGETS})
    foreach(dll ${DR_ORT_DLLS})
      add_custom_command(TARGET ${tgt} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dll}" "$<TARGET_FILE_DIR:${tgt}>")
    endforeach()
  endforeach()
elseif(APPLE)
  # libonnxruntime.dylib: from the ONNX Runtime folder in the build tree, from Contents/Frameworks in
  # the installed .app (sam_probe sits next to the app in Contents/MacOS)
  set(DR_RPATH "${ONNXRUNTIME_LIB_DIR}")
  foreach(tgt ${DR_EXE_TARGETS})
    set_target_properties(${tgt} PROPERTIES BUILD_RPATH "${DR_RPATH}" INSTALL_RPATH "@executable_path/../Frameworks")
  endforeach()
else()
  # libonnxruntime.so, and for the CUDA provider (dlopen'ed by libonnxruntime) cuDNN/cuBLAS from
  # the repo venv's pip nvidia-* packages. Classic DT_RPATH (not RUNPATH) so the dlopen'ed
  # provider's own dependencies resolve too; see cpp/CMakeLists.txt.
  set(DR_RPATH "${ONNXRUNTIME_LIB_DIR}")
  file(GLOB DR_VENV_NVIDIA_LIB_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/../../venv/lib/python*/site-packages/nvidia/*/lib"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../.venv-review/lib/python*/site-packages/nvidia/*/lib")
  list(APPEND DR_RPATH ${DR_VENV_NVIDIA_LIB_DIRS})
  foreach(tgt ${DR_EXE_TARGETS})
    set_target_properties(${tgt} PROPERTIES BUILD_RPATH "${DR_RPATH}" INSTALL_RPATH "${DR_RPATH}")
    target_link_options(${tgt} PRIVATE "-Wl,--disable-new-dtags")
  endforeach()
endif()

# ---- tests -------------------------------------------------------------------------------------
if(DR_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(dr_tests tests/test_core.cpp tests/test_sam.cpp)
  target_link_libraries(dr_tests PRIVATE dr_sam GTest::gtest_main)
  target_compile_definitions(dr_tests PRIVATE DR_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/../..")
  if(WIN32)
    foreach(dll ${DR_ORT_DLLS})
      add_custom_command(TARGET dr_tests POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dll}" "$<TARGET_FILE_DIR:dr_tests>")
    endforeach()
  else()
    set_target_properties(dr_tests PROPERTIES BUILD_RPATH "${DR_RPATH}")
    if(NOT APPLE)
      target_link_options(dr_tests PRIVATE "-Wl,--disable-new-dtags")
    endif()
  endif()
  include(GoogleTest)
  gtest_discover_tests(dr_tests DISCOVERY_TIMEOUT 60)

  # Scripted end-to-end UI test on Qt's offscreen platform (drives MainWindow with mouse/key events)
  if(DR_BUILD_APP)
    find_package(Qt6 REQUIRED COMPONENTS Test)
    add_executable(dr_ui_smoke tests/ui_smoke.cpp)
    target_link_libraries(dr_ui_smoke PRIVATE dr_ui Qt6::Test)
    target_compile_definitions(dr_ui_smoke PRIVATE DR_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/../..")
    if(WIN32)
      foreach(dll ${DR_ORT_DLLS})
        add_custom_command(TARGET dr_ui_smoke POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dll}" "$<TARGET_FILE_DIR:dr_ui_smoke>")
      endforeach()
    else()
      set_target_properties(dr_ui_smoke PROPERTIES BUILD_RPATH "${DR_RPATH}")
      if(NOT APPLE)
        target_link_options(dr_ui_smoke PRIVATE "-Wl,--disable-new-dtags")
      endif()
    endif()
    add_test(NAME dr_ui_smoke COMMAND dr_ui_smoke)
    set_tests_properties(dr_ui_smoke PROPERTIES TIMEOUT 300)
    # vcpkg's Qt on Windows has only the native "windows" platform plugin, so the test window opens
    # briefly on the desktop there; elsewhere it runs off-screen. The build folder has no plugins next
    # to the exe (only the installed package does), so point Qt at vcpkg's.
    if(WIN32)
      if(DEFINED QT6_INSTALL_PREFIX)
        set(_dr_qt_plugins "${QT6_INSTALL_PREFIX}/${QT6_INSTALL_PLUGINS}")
      else()
        set(_dr_qt_plugins "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/Qt6/plugins")
      endif()
      set_tests_properties(dr_ui_smoke PROPERTIES ENVIRONMENT "QT_PLUGIN_PATH=${_dr_qt_plugins}")
    else()
      set_tests_properties(dr_ui_smoke PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
    endif()
  endif()
endif()

# ---- install / package: cmake --install build --prefix dist/ASTMDistressReview ---------------------
# macOS: cmake --install build/macos --prefix dist -> dist/ASTMDistressReview.app (everything inside the bundle)
set(DR_MODELS_DEST models)
if(APPLE AND DR_BUILD_APP)
  set(DR_MODELS_DEST ASTMDistressReview.app/Contents/MacOS/models)
  install(TARGETS ASTMDistressReview BUNDLE DESTINATION .)
  install(TARGETS sam_probe RUNTIME DESTINATION ASTMDistressReview.app/Contents/MacOS)
  # libonnxruntime.dylib and its versioned name (the symlink is kept)
  file(GLOB DR_ORT_DYLIBS "${ONNXRUNTIME_LIB_DIR}/libonnxruntime*.dylib")
  install(FILES ${DR_ORT_DYLIBS} DESTINATION ASTMDistressReview.app/Contents/Frameworks)
  # Qt frameworks and plugins (macdeployqt); OpenCV is linked statically
  qt_generate_deploy_app_script(TARGET ASTMDistressReview OUTPUT_SCRIPT DR_DEPLOY_SCRIPT NO_UNSUPPORTED_PLATFORM_ERROR)
  install(SCRIPT ${DR_DEPLOY_SCRIPT})
  # macdeployqt copies Homebrew's SVG icon plugin but can't resolve its QtSvg ("Cannot resolve rpath"
  # error). The app has no SVG icons, and the Windows package has no SVG plugin either: drop it.
  install(CODE [[
    file(REMOVE_RECURSE "${CMAKE_INSTALL_PREFIX}/ASTMDistressReview.app/Contents/PlugIns/iconengines")
  ]])
  # sam_probe uses the app's copy of QtCore: point its absolute Homebrew Qt paths at Contents/Frameworks
  install(CODE [[
    set(_probe "${CMAKE_INSTALL_PREFIX}/ASTMDistressReview.app/Contents/MacOS/sam_probe")
    execute_process(COMMAND otool -L "${_probe}" OUTPUT_VARIABLE _deps COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCHALL "/[^\n\t ]+/(Qt[A-Za-z0-9]+)\\.framework/Versions/A/Qt[A-Za-z0-9]+" _qt_deps "${_deps}")
    foreach(_dep IN LISTS _qt_deps)
      string(REGEX REPLACE ".*/(Qt[A-Za-z0-9]+\\.framework/.*)" "@rpath/\\1" _new "${_dep}")
      execute_process(COMMAND install_name_tool -change "${_dep}" "${_new}" "${_probe}" COMMAND_ERROR_IS_FATAL ANY)
    endforeach()
  ]])
else()
  install(TARGETS ${DR_EXE_TARGETS} RUNTIME DESTINATION .)
endif()
if(WIN32 AND DR_BUILD_APP)
  install(FILES ${DR_ORT_DLLS} DESTINATION .)
  # MSVC runtime (vcruntime140*.dll, msvcp140*.dll) next to the exe, so target PCs need no
  # Visual C++ Redistributable install
  set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION .)
  set(CMAKE_INSTALL_UCRT_LIBRARIES TRUE)
  include(InstallRequiredSystemLibraries)
  # Qt DLLs and plugins
  qt_generate_deploy_app_script(TARGET ASTMDistressReview OUTPUT_SCRIPT DR_DEPLOY_SCRIPT NO_UNSUPPORTED_PLATFORM_ERROR)
  install(SCRIPT ${DR_DEPLOY_SCRIPT})
  # OpenCV and its image libraries (zlib, libjpeg, libpng, libtiff, ...): every release DLL vcpkg
  # built. Copying the whole bin folder is simpler and more reliable than dependency scanning,
  # which missed opencv_*.dll on some PCs.
  if(DEFINED VCPKG_INSTALLED_DIR AND DEFINED VCPKG_TARGET_TRIPLET)
    install(DIRECTORY "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/bin/" DESTINATION .
            FILES_MATCHING PATTERN "*.dll")
  else()
    message(WARNING "Not configured with the vcpkg toolchain: copy the OpenCV DLLs next to the exe yourself.")
  endif()
endif()
# SAM model files (created by cpp/tools/export_sam2_to_onnx.py), if present
# in cpp/astm_review_app/models
set(DR_MODELS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/models")
install(DIRECTORY "${DR_MODELS_SRC}/" DESTINATION ${DR_MODELS_DEST} OPTIONAL
  FILES_MATCHING PATTERN "sam2.1_*.onnx" PATTERN "sam2.1_*.json"
  PATTERN "ultralytics_config" EXCLUDE)
