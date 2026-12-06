#!/usr/bin/env python3
"""
Split YOLO labels into two sets:
- labels_no_rw: keep classes 0-11 (unchanged)
- labels_prw: keep classes 9-17 but remap to 0-8 by subtracting 9
- TODO: Weather-no is not handled yet.

Usage:
  python split_yolo_labels.py --labels_dir /path/to/labels \
      --out_root /path/to/output_root

This will create (if missing):
  /path/to/output_root/labels_no_rw
  /path/to/output_root/labels_prw

Notes:
- Only *.txt files are processed.
- Lines that do not conform to YOLO format are skipped with a warning.
- Empty results produce a 0-byte file (still created) for consistency.
- Overlap (classes 9-11) will appear in BOTH outputs by design.
"""
import argparse
import sys
import re
from pathlib import Path
from typing import List, Tuple

YOLO_LINE_RE = re.compile(r"^\s*(-?\d+)(?:\s+[-+]?(\d*\.?\d+(?:[eE][-+]?\d+)?)){4,}\s*$")

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split and remap YOLO label files.")
    # Modified default paths for your use case
    label_path=Path("/home/dxcheng/mtc-distress-id/data/segment_v15/richmond2025/valid/labels")
    # Modified default output path for your use case
    out_root_path = label_path #Path("./yolo_split_out")
    p.add_argument("--labels_dir", type=Path, 
                   default=label_path,
                   help="Directory containing YOLO label .txt files. (default: ./labels)")
    p.add_argument("--out_root", type=Path, 
                   default=out_root_path,
                   help="Root output directory where new label folders will be created. (default: ./yolo_split_out)")
    p.add_argument("--no_rw_range", type=str, default="0-11",
                   help="Inclusive range for labels_no_rw (default: 0-11).")
    p.add_argument("--prw_range", type=str, default="9-17",
                   help="Inclusive range for labels_prw BEFORE remap (default: 9-17).")
    p.add_argument("--dry_run", action="store_true",
                   help="Scan and report without writing files.")
    return p.parse_args()

def parse_range(s: str) -> Tuple[int, int]:
    try:
        a, b = s.split("-")
        return int(a), int(b)
    except Exception:
        raise ValueError(f"Invalid range '{s}'. Expected format like '0-11'.")

def process_file(fp: Path, no_rw_min: int, no_rw_max: int, prw_min: int, prw_max: int) -> Tuple[List[str], List[str], int, int]:
    """
    Returns (no_rw_lines, prw_lines, bad_lines, total_lines)
    """
    no_rw_lines: List[str] = []
    prw_lines: List[str] = []
    bad = 0
    total = 0

    try:
        text = fp.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = fp.read_text(encoding="utf-8", errors="ignore")

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        total += 1

        # Fast check for YOLO-ish line: class + >=4 floats/ints
        if not YOLO_LINE_RE.match(line):
            bad += 1
            continue

        parts = line.split()
        try:
            cls = int(parts[0])
        except Exception:
            bad += 1
            continue

        # labels_no_rw: keep 0-11 as-is
        if no_rw_min <= cls <= no_rw_max:
            no_rw_lines.append(line)

        # labels_prw: keep 9-17 but remap to 0-8 (cls - prw_min)
        if prw_min <= cls <= prw_max:
            parts[0] = str(cls - prw_min)
            prw_lines.append(" ".join(parts))

    return no_rw_lines, prw_lines, bad, total

def main() -> int:
    args = parse_args()

    labels_dir: Path = args.labels_dir
    out_root: Path = args.out_root
    no_rw_min, no_rw_max = parse_range(args.no_rw_range)
    prw_min, prw_max = parse_range(args.prw_range)

    if not labels_dir.exists() or not labels_dir.is_dir():
        print(f"[ERROR] labels_dir does not exist or is not a directory: {labels_dir}", file=sys.stderr)
        return 2

    out_no_rw = out_root / "labels_no_rw"
    out_prw = out_root / "labels_prw"
    if not args.dry_run:
        out_no_rw.mkdir(parents=True, exist_ok=True)
        out_prw.mkdir(parents=True, exist_ok=True)

    txt_files = sorted([p for p in labels_dir.rglob("*.txt") if p.is_file()])
    if not txt_files:
        print("[WARN] No .txt label files found.")
        return 0

    total_files = 0
    total_lines = 0
    total_bad = 0
    kept_no_rw = 0
    kept_prw = 0
    empty_no_rw = 0
    empty_prw = 0

    # Preserve relative structure if labels_dir has subfolders
    base = labels_dir.resolve()

    for src in txt_files:
        total_files += 1
        rel = src.resolve().relative_to(base)
        dst_no_rw = out_no_rw / rel
        dst_prw = out_prw / rel
        if not args.dry_run:
            dst_no_rw.parent.mkdir(parents=True, exist_ok=True)
            dst_prw.parent.mkdir(parents=True, exist_ok=True)

        lines_no_rw, lines_prw, bad, n = process_file(src, no_rw_min, no_rw_max, prw_min, prw_max)
        total_lines += n
        total_bad += bad
        kept_no_rw += len(lines_no_rw)
        kept_prw += len(lines_prw)

        # Write files (create empty file if none to keep, for consistency with many datasets)
        if not args.dry_run:
            dst_no_rw.write_text("\n".join(lines_no_rw), encoding="utf-8")
            dst_prw.write_text("\n".join(lines_prw), encoding="utf-8")

        if len(lines_no_rw) == 0:
            empty_no_rw += 1
        if len(lines_prw) == 0:
            empty_prw += 1

    print("Done.")
    print(f" Scanned files      : {total_files}")
    print(f" Total lines        : {total_lines}")
    print(f" Malformed lines    : {total_bad}")
    print(f" Kept (no_rw)      : {kept_no_rw}")
    print(f" Kept (prw, remapped): {kept_prw}")
    print(f" Empty files (no_rw): {empty_no_rw}")
    print(f" Empty files (prw)   : {empty_prw}")
    print(f"\nOutputs:")
    print(f"  - {out_no_rw}")
    print(f"  - {out_prw}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
