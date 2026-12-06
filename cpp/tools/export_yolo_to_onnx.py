#!/usr/bin/env python3
"""One-time asset-prep step for the C++ port: exports the trained YOLO-seg
.pt models used by image_pro_sh_v3_para.py's predict_model() to ONNX, so the
C++ binary (cpp/src/inference/onnx_model.*, yolo_seg_decode.*) can run
inference without a Python/PyTorch runtime.

This is NOT run by the C++ pipeline itself -- run it once (or whenever a
model is retrained) from the existing Python venv that already has
`ultralytics` installed:

    pip install onnx onnxslim   # exporter dependencies, not yet in the venv
    python cpp/tools/export_yolo_to_onnx.py

Each <model>.pt produces a sibling <model>.onnx, which is the path
convention cpp/src/main.cpp's PredictConfig expects (see its
main_model_paths / ravel_weather_model_paths / pothole_model_paths).
"""
import os
import sys

from ultralytics import YOLO

# Mirrors image_pro_sh_v3_para.py's mdl_dirs / mdl_dirs_ravel_weather /
# mdl_dirs_pothole (only the currently-active entries in each list; see
# that script for the commented-out alternatives).
MODELS_TO_EXPORT = [
    "segment_runs/train38_60_2026-4-3/weights/best.pt",
    "segment_runs/train38-prw-60_2026-3-30/weights/best.pt",
    "segment_runs/train32-pot-61_2025-12-23/weights/best.pt",
]

IMGSZ = 640  # matches predict_model()'s TTA/inference image size


def export_one(pt_path: str) -> None:
    if not os.path.exists(pt_path):
        print(f"[SKIP] Model not found: {pt_path}")
        return

    onnx_path = os.path.splitext(pt_path)[0] + ".onnx"
    print(f"Exporting {pt_path} -> {onnx_path}")

    model = YOLO(pt_path)
    exported_path = model.export(format="onnx", imgsz=IMGSZ, opset=17, simplify=True, dynamic=False)

    # Ultralytics writes next to the .pt by default already, but normalize
    # just in case export() ever changes its naming.
    if os.path.abspath(exported_path) != os.path.abspath(onnx_path):
        os.replace(exported_path, onnx_path)

    print(f"  -> wrote {onnx_path}")


def main(argv):
    targets = argv if argv else MODELS_TO_EXPORT
    for pt_path in targets:
        export_one(pt_path)


if __name__ == "__main__":
    main(sys.argv[1:])
