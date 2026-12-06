# ASTM Distress Review (C++)

A native C++ (Qt 6 Widgets) app for reviewing the pipeline's distress predictions, originally ported from
a Python review app that has since been removed. It includes a **SAM tool that runs
without Python or PyTorch**: SAM 2.1 runs through ONNX Runtime on the GPU (DirectML on Windows, so any
DirectX 12 GPU works; CUDA on Linux), and falls back to the CPU automatically when no usable GPU is present.
On macOS (Apple Silicon) it runs on the CPU.

The app reads a pipeline `Results_*` folder and writes `labels_reviewed/`, `review_status.json` and the
exports (`predict_reviewed.csv/.json`, `qa_report.csv`, `qa_summary.csv`) into it.
Quantities use the same math as `predict_v5_merge.py`, including the skimage skeleton for crack lengths.

Distress classes follow ASTM D6433: label ids 0-17 are the ids the prediction pipeline writes (17 is
the single Pothole class), and ids 18-26 are Bleeding-H/L/M, Edge-H/L/M (edge cracking) and
Reflect-H/L/M. Bleeding is reported in ft², Edge and Reflect in ft. Potholes are labeled without a severity: the CSV reports their area in ft²
(`Pothole`) and the number of potholes by size, `Pothole-L` (under 1 ft²), `Pothole-M` (1 ft² up to
5.5 ft²) and `Pothole-H` (5.5 ft² and over), taken from each pothole polygon's own area.

For the display modes and shortcuts, see the in-app help (Help › Keyboard Shortcuts, F11).
The project [README](../../README.md) lists all the features. These are the most recent ones:

- **Distance** (D): click two points to measure between them in feet and inches (100 px = 1 ft). It
  changes no labels and works in every view. Right-click or Esc clears it.
- **Merge** (toolbar, right of Restore AI): joins the selected polygons that have the same class and
  overlap, including through a chain (A–B and B–C). The rest of the selection is left as it is. A merge
  is one undo step.
- **Hide Selected (Shift+H) / Show Hidden (Ctrl+Shift+H)**, and a 👁 button on each row of the distress
  list: hide single polygons on the current frame so that a large one, such as Weather-M, no longer
  blocks selecting the distresses under it. View only: labels, quantities and exports do not change.
  Select All and Polygon Delete skip hidden polygons, and the hidden set is cleared when another frame
  loads.
- **Update Prediction Images** asks for **Reviewed only** or **All frames**. All frames redraws each
  `res_*.jpg` overlay from the reviewed labels if the frame has them, otherwise from the AI labels, so the
  overlays match the labels again. Frames without an AI label file (`labels/<stem>.txt`) are skipped and
  listed. The report counts the images drawn from each label source.

## SAM: models and devices

The app loads three ONNX files per model. Export them once from the `.pt` weights the Python app uses:

```bash
# in the review app's venv (ultralytics >= 8.4, torch), plus the `onnx` package
.venv-review/bin/pip install onnx
.venv-review/bin/python cpp/tools/export_sam2_to_onnx.py                                          # SAM 2.1 base+
.venv-review/bin/python cpp/tools/export_sam2_to_onnx.py --weights cpp/astm_review_app/models/sam2.1_t.pt  # optional: tiny
# optional check against the ultralytics predictor (any venv with onnxruntime)
venv/bin/python cpp/tools/export_sam2_to_onnx.py --check cpp/astm_review_app/models/sam2.1_b
```

This writes `sam2.1_b.encoder.onnx` (~280 MB), `.decoder_multi.onnx`, `.decoder_single.onnx`, and `.json`
to `cpp/astm_review_app/models/`. The app looks for them in *File › Settings › Model folder*, then in `models\` next
to the executable, then in `cpp/astm_review_app/models` of a source checkout.

| Setting | |
|---|---|
| Model | *Auto* uses base+ when it is installed, else tiny. Tiny encodes about 2× faster on the CPU. |
| Device | *Auto* tries the GPU and falls back to the CPU; *GPU* does the same but shows the status in amber when it fell back; *CPU only* skips the GPU. |

The status bar shows which device SAM is using. Hover it to see why the GPU was skipped, if it was.
Measured on the sample `combine0` frame (1200×1200 px region) with an RTX 6000 Ada and a 32-core CPU:

| | encode (once per view) | per click |
|---|---|---|
| base+, GPU (CUDA) | 0.16 s | 20 ms |
| base+, CPU | 1.7 s | 60 ms |
| tiny, CPU | 0.9 s | 60 ms |
| base+, Mac CPU (M2 Max) | 1.55 s | 22 ms |
| tiny, Mac CPU (M2 Max) | 0.73 s | 19 ms |

Laptop CPUs are slower, maybe 3–4× for the encode. Encoding runs in the background, and the view stays responsive.

On a Mac there is no GPU option. ONNX Runtime's CoreML provider takes only parts of the SAM 2.1 encoder
(142 separate pieces), so on an M2 Max it encoded 5–20× slower than the CPU and took ~16 s to load. On
the decoders, CoreML's GPU path aborts the process (an MPSGraph assertion in the prompt-point concat).

The *SAM detail* slider on the edit toolbar (keys **[** / **]**, levels 1 Rough … 5 Fine, default 3)
sets how the mask becomes a polygon: keep the largest region, fill holes, close notches (radius 8/4/2/1/0
px), then simplify (tolerance 7/4/2.5/1.5/0.75 px). It re-shapes the current preview live, and it is the
same table and code path as the Python app (`SAM_DETAIL` in `review_app/sam_backend.py`), checked vertex
for vertex by `SamDetail.IdenticalToPythonAtEveryLevel`.

Only SAM 2.1 is supported. SAM 3 has no reliable ONNX export yet.

## Expiry

A build stops working after `DR_EXPIRES_ON=YYYY-MM-DD`, which the `windows` and `macos` presets in
`CMakePresets.json` set to 2027-05-31. When `DR_EXPIRES_ON` is empty, it stops `DR_VALID_DAYS` (default
365) days after the date cmake configured it. `DR_VALID_DAYS=0` means it never expires, and `DR_EXPIRY_CONTACT` sets who the
message points to. An offline guard refuses to start when the PC clock is more than 2 days behind the
latest date seen. It keeps HMAC-signed records in QSettings and in the app-data folder, keyed per
machine, and also reads the review dates in opened `review_status.json` files. See
[src/core/expiry.h](src/core/expiry.h) and the install guide. `DR_ALLOW_DATE_OVERRIDE=ON` (testing only)
lets `DISTRESS_REVIEW_TODAY=YYYY-MM-DD` fake today's date.

## Build on Windows (MSVC + vcpkg)

For step-by-step packaging, and for installing the app on other PCs, see
[review_app_install_guide.md](review_app_install_guide.md).

Prerequisites: Visual Studio 2022 with the C++ workload, and [vcpkg](https://github.com/microsoft/vcpkg)
with `VCPKG_ROOT` set.

```bat
cd cpp\astm_review_app
powershell -ExecutionPolicy Bypass -File tools\fetch_windows_deps.ps1   & REM ONNX Runtime (DirectML) + DirectML.dll
cmake --preset windows                                                  & REM vcpkg builds Qt 6 + OpenCV (first time: long)
cmake --build --preset windows
ctest --test-dir build\windows -C Release
build\windows\Release\ASTMDistressReview.exe D:\path\to\Results_09-22-2026
```

To package it, run `cmake --install build\windows --config Release --prefix dist\ASTMDistressReview`. The
folder gets the exe, the Qt/OpenCV/ONNX Runtime/DirectML DLLs, and `models\` with the exported ONNX files.
Zip `dist\ASTMDistressReview` as `ASTMDistressReview_<yyyy-M-d_HHmm>.zip` to share it (about 400 MB with base+; the
install guide has the command). No Python is needed on the target PC.

## Build on macOS

Apple Silicon, macOS 14 or newer: Homebrew Qt (`qtbase`), OpenCV 4.12 built from source as static
libraries, and the macOS ONNX Runtime 1.20.0 (CPU), into a `ASTMDistressReview.app` bundle.
[review_app_install_guide_macos.md](review_app_install_guide_macos.md) has every step. In short:

```bash
cd cpp/astm_review_app
cmake --preset macos                # Qt from /opt/homebrew, OpenCV in ../third_party/opencv4-macos,
cmake --build --preset macos        #   ONNX Runtime in ../third_party/onnxruntime-osx
ctest --test-dir build/macos
open build/macos/ASTMDistressReview.app
cmake --install build/macos --prefix dist   # dist/ASTMDistressReview.app with Qt, ONNX Runtime and models inside
```

On a MacBook, two-finger scroll pans, pinch or ⌘ + scroll zooms, and the delete key (Backspace)
deletes the selected polygons. While you are drawing, it removes the last point, as it does elsewhere.

## Build on Linux / WSL

```bash
cd cpp/astm_review_app
# Qt 6 without root, into third_party/qt (or install qt6-base-dev and drop CMAKE_PREFIX_PATH)
python3 -m venv /tmp/aqt && /tmp/aqt/bin/pip install aqtinstall
/tmp/aqt/bin/aqt install-qt linux desktop 6.8.3 linux_gcc_64 -O third_party/qt --archives qtbase icu
sudo apt install libopencv-dev libxcb-cursor0   # libxcb-cursor0: Qt's X11 plugin needs it to open windows
# no sudo? put the library next to Qt's own (Qt's X11 plugin looks there first):
#   apt download libxcb-cursor0 && dpkg -x libxcb-cursor0_*.deb /tmp/xcbc
#   cp -a /tmp/xcbc/usr/lib/x86_64-linux-gnu/libxcb-cursor.so.0* third_party/qt/6.8.3/gcc_64/lib/
cmake --preset linux        # uses ../third_party/onnxruntime (see cpp/third_party/README.md)
cmake --build --preset linux -j
ctest --test-dir build
./build/ASTMDistressReview ~/lnx-astm-distress-id/outputimages/2026-9-18Chico
```

With the GPU build of ONNX Runtime in `cpp/third_party/onnxruntime`, SAM uses CUDA. The executables'
RPATH points at the cuDNN/cuBLAS libraries in the repo venvs' `nvidia-*` pip packages.

## App icon

`resources/` holds the generated icon (`app.ico` for Windows, `app.icns` for macOS, PNGs for the
window icon). They are committed, so builds don't need Python. To change the design, edit
`tools/make_icon.py` and run `venv/bin/python cpp/astm_review_app/tools/make_icon.py` from the repo root.

## Tests and tools

- `dr_tests` (GoogleTest) ports `review_app/tests`. It also checks that recomputed quantities match
  `predict.csv` on the sample frames, and that the C++ number and CSV/JSON formatting matches Python's.
- `dr_ui_smoke` opens a copy of the sample folder in the real window on Qt's offscreen platform. It
  runs a SAM click and accept, draws a polygon, runs undo/redo, switches to AI vs Human, marks the frame
  reviewed, exports, and opens the QA dialog, then checks the files. Pass a directory to keep its screenshots.
- `sam_probe <image> x,y[,label]... [--device cpu|gpu] [--model sam2.1_t]` runs SAM from the command
  line and prints the device, timings, and candidate polygons.
- Environment overrides for testing the fallback: `DISTRESS_REVIEW_FORCE_CPU=1`, or
  `DISTRESS_REVIEW_GPU_DEVICE=<n>` (an invalid id makes the GPU fail, so the CPU fallback runs).

## Layout

| | |
|---|---|
| `src/core/` | `classes`, `label_io`, `quantities`, `qa`, `session`, `exports`: ports of the Python modules of the same names. `pyfmt` reproduces Python's float formatting, rounding, csv module, and json module. |
| `src/sam/` | `sam_engine` (ONNX Runtime sessions, GPU→CPU fallback, SAM 2.1 pre/post-processing), `sam_geometry` (crop choice, mask→polygon) |
| `src/ui/` | Qt Widgets ports of `review_app/ui/*.py` |
| `tools/` | `sam_probe`, `fetch_windows_deps.ps1` |
| `../tools/export_sam2_to_onnx.py` | the one-time SAM export (next to the YOLO exporter) |
