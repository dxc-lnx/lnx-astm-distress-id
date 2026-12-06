"""
Merge same-class YOLO segmentation polygons when one polygon lies entirely inside another.

For each label file:
- Lines are in YOLO v11 segmentation format:
  class_id x1 y1 x2 y2 ... xn yn
- For polygons of the same class, if one polygon is fully contained within another,
  we merge them into a single polygon by connecting the two contours with two
  bridges: (o1,i1) = closest vertex pair, (o2,i2) = one step CCW from o1/i1 on
  each ring. When bridge endpoints are far apart, synthetic vertices are inserted
  at 0.005 from o1 toward o2 and from i1 toward i2. Replace the original two
  lines with one merged line.

Usage (examples):
    python segment_label_clean_holes.py -i /path/to/labels --dry-run
    python segment_label_clean_holes.py -i /path/to/labels --in-place
    python segment_label_clean_holes.py -i some_file.txt --in-place
    python segment_label_clean_holes.py -i /path/to/labels --output-dir /tmp/cleaned
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from shapely.geometry import Point, Polygon


# Default classes that may legitimately have holes which we want to merge.
# You can override this at the CLI via --classes.
DEFAULT_HOLE_CLASSES: set[int] = {0, 2, 3, 4, 5, 12, 13, 14, 15, 16}


@dataclass
class PolygonRecord:
    class_id: int
    points: np.ndarray  # shape (n, 2)
    line_index: int     # index in original file's lines list


def parse_line(line: str, line_index: int) -> Optional[PolygonRecord]:
    """
    Parse a YOLO segmentation line into class_id and points array.

    Returns None for empty or malformed lines.
    """
    stripped = line.strip()
    if not stripped:
        return None

    parts = stripped.split()
    if len(parts) < 3:
        return None

    try:
        class_id = int(parts[0])
    except ValueError:
        return None

    try:
        coords = [float(x) for x in parts[1:]]
    except ValueError:
        return None

    if len(coords) % 2 != 0 or len(coords) < 6:
        # Need at least 3 points; coordinates must be in pairs
        return None

    pts = np.array(coords, dtype=float).reshape(-1, 2)
    return PolygonRecord(class_id=class_id, points=pts, line_index=line_index)


def polygon_contains_polygon(outer: np.ndarray, inner: np.ndarray) -> bool:
    """
    Return True if every vertex of inner lies strictly inside outer.
    """
    if len(outer) < 3 or len(inner) < 3:
        return False

    poly = Polygon(outer.tolist())
    if not poly.is_valid:
        # Attempt simple fix; if still invalid, skip containment test
        poly = poly.buffer(0)
        if not poly.is_valid:
            return False

    for x, y in inner:
        if not poly.contains(Point(float(x), float(y))):
            return False
    return True


def pairwise_closest_vertices(
    outer: np.ndarray, inner: np.ndarray
) -> List[Tuple[int, int, float]]:
    """
    Compute all pairwise distances between vertices of outer and inner.

    Returns list of (outer_idx, inner_idx, distance), sorted by distance ascending.
    """
    # outer: (N,2), inner: (M,2)
    diff = outer[:, None, :] - inner[None, :, :]
    dists = np.linalg.norm(diff, axis=2)  # (N,M)

    indices = np.indices(dists.shape)
    outer_idx_flat = indices[0].ravel()
    inner_idx_flat = indices[1].ravel()
    dist_flat = dists.ravel()

    order = np.argsort(dist_flat)
    ordered = [
        (int(outer_idx_flat[i]), int(inner_idx_flat[i]), float(dist_flat[i]))
        for i in order
    ]
    return ordered


def choose_second_bridge(
    outer: np.ndarray,
    inner: np.ndarray,
    o1: int,
    i1: int,
) -> Tuple[int, int]:
    """
    Choose (o2, i2) by ring position: o2 is one step CCW from o1 on the outer
    polygon, and i2 is one step CCW from i1 on the inner polygon (short distance
    in CCW direction on each ring).
    """
    n_outer = len(outer)
    n_inner = len(inner)
    # CCW step: positive signed area => stored CCW => +1 is CCW
    step_outer = 1 if signed_area(outer) > 0 else -1
    step_inner = 1 if signed_area(inner) > 0 else -1
    o2 = (o1 + step_outer) % n_outer
    i2 = (i1 + step_inner) % n_inner
    return (o2, i2)


# When the Euclidean distance between bridge endpoints on the same polygon
# exceeds this (in normalized 0-1 coords), we insert a synthetic vertex
# at BRIDGE_STEP from the first endpoint toward the second to keep bridges short.
BRIDGE_MAX_DIST: float = 0.002
BRIDGE_STEP: float = 0.002


def iter_ring_indices(n: int, start: int, end: int, step: int) -> Iterable[int]:
    """
    Iterate indices on a ring [0, n) from start to end inclusive, stepping by +1 or -1.
    """
    idx = start % n
    end = end % n
    while True:
        yield idx
        if idx == end:
            break
        idx = (idx + step) % n


def signed_area(points: np.ndarray) -> float:
    """
    Signed area of a simple polygon (shoelace). Positive => CCW, negative => CW.
    """
    if len(points) < 3:
        return 0.0
    n = len(points)
    total = 0.0
    for i in range(n):
        j = (i + 1) % n
        total += points[i, 0] * points[j, 1] - points[j, 0] * points[i, 1]
    return total / 2.0


def merge_outer_inner_with_bridges(
    outer: np.ndarray,
    inner: np.ndarray,
    o1: int,
    i1: int,
    o2: int,
    i2: int,
) -> np.ndarray:
    """
    Merge an outer and inner polygon given bridge pairs (o1, i1) and (o2, i2).
    Assume o2 is CCW of o1 at short distance, and i2 is CCW of i1 at short distance.

    Strategy:
    - Walk from o1 to i1 (bridge).
    - Walk inner from i1 to i2 in CW (long distance).
    - Walk from i2 to o2 (bridge).
    - Walk outer from o2 to o1 in CCW (long distance).
    """
    n_outer = len(outer)
    n_inner = len(inner)

    if n_outer < 3 or n_inner < 3:
        return outer.copy()

    # Winding: positive signed area => CCW storage
    outer_ccw = signed_area(outer) > 0
    inner_ccw = signed_area(inner) > 0

    # CCW step on outer; CW step on inner (CW = opposite of CCW)
    outer_step_ccw = 1 if outer_ccw else -1
    inner_step_cw = -1 if inner_ccw else 1

    # Inner: i1 -> i2 in CW, long distance (i2 is CCW of i1 at short distance)
    inner_indices = list(iter_ring_indices(n_inner, i1, i2, inner_step_cw))

    # Outer: o2 -> o1 in CCW, long distance (o2 is CCW of o1 at short distance)
    outer_indices = list(iter_ring_indices(n_outer, o2, o1, outer_step_ccw))

    # When o1-o2 or i1-i2 distance > BRIDGE_MAX_DIST, insert a vertex at BRIDGE_STEP
    # from o1 toward o2 (new o2) and from i1 toward i2 (new i2) so bridges stay short.
    dist_o = float(np.linalg.norm(outer[o2] - outer[o1]))
    dist_i = float(np.linalg.norm(inner[i2] - inner[i1]))
    new_o2_pt: Optional[Tuple[float, float]] = None
    new_i2_pt: Optional[Tuple[float, float]] = None
    if dist_o > BRIDGE_MAX_DIST:
        d = (outer[o2] - outer[o1]) / dist_o
        pt = outer[o1] + BRIDGE_STEP * d
        new_o2_pt = (float(pt[0]), float(pt[1]))
    if dist_i > BRIDGE_MAX_DIST:
        d = (inner[i2] - inner[i1]) / dist_i
        pt = inner[i1] + BRIDGE_STEP * d
        new_i2_pt = (float(pt[0]), float(pt[1]))

    merged_points: List[Tuple[float, float]] = []

    # 1. Walk from o1 to i1 (first bridge)
    merged_points.append((float(outer[o1][0]), float(outer[o1][1])))
    merged_points.append((float(inner[i1][0]), float(inner[i1][1])))

    # 2. Walk inner from i1 to i2 in CW (long distance); if using synthetic i2, omit real i2
    inner_path = inner_indices[:-1] if new_i2_pt is not None else inner_indices
    for idx in inner_path:
        x, y = inner[idx]
        merged_points.append((float(x), float(y)))
    if new_i2_pt is not None:
        merged_points.append(new_i2_pt)

    # 3. Walk from i2 to o2 (second bridge): new_o2_pt if we created it (short bridge)
    if new_o2_pt is not None:
        merged_points.append(new_o2_pt)

    # 4. Walk outer from o2 to o1 in CCW (long distance). Include all outer vertices
    # (including o2) so we don't drop any; new_o2_pt is just an extra point near o1.
    for idx in outer_indices:
        x, y = outer[idx]
        merged_points.append((float(x), float(y)))

    merged_arr = np.array(merged_points, dtype=float)
    return merged_arr


def merge_polygon_pair(
    outer: np.ndarray,
    inner: np.ndarray,
) -> Optional[np.ndarray]:
    """
    Merge an outer/inner polygon pair using two bridges: (o1,i1) = closest vertices,
    (o2,i2) = one step CCW from o1 and i1 on each ring (short distance).
    """
    closest_pairs = pairwise_closest_vertices(outer, inner)
    if not closest_pairs:
        return None

    o1, i1, _ = closest_pairs[0]
    o2, i2 = choose_second_bridge(outer, inner, o1, i1)
    merged = merge_outer_inner_with_bridges(outer, inner, o1, i1, o2, i2)
    return merged


def process_polygons_for_class(
    records: List[PolygonRecord],
    classes_to_include: Optional[set[int]] = None,
) -> Tuple[
    List[PolygonRecord],
    List[Tuple[PolygonRecord, PolygonRecord]],
    set[int],
]:
    """
    For a list of PolygonRecord for a single class_id, detect inner/outer
    relationships and merge polygons where possible.

    Returns:
        (updated_records, merged_pairs)
        updated_records: new list of PolygonRecord (with merged polygons)
        merged_pairs: list of (outer_rec, inner_rec) that were merged
    """
    if len(records) < 2:
        return records, [], set()

    # If class filtering is provided, skip all if this class not included
    if classes_to_include is not None and records[0].class_id not in classes_to_include:
        return records, [], set()

    remaining = records.copy()
    merged_pairs: List[Tuple[PolygonRecord, PolygonRecord]] = []
    consumed_line_indices: set[int] = set()

    changed = True
    while changed:
        changed = False

        n = len(remaining)
        if n < 2:
            break

        # Recompute containment pairs each iteration based on current polygons
        pair_found = False
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                outer_rec = remaining[i]
                inner_rec = remaining[j]

                if polygon_contains_polygon(outer_rec.points, inner_rec.points):
                    # Attempt merge
                    merged_points = merge_polygon_pair(
                        outer_rec.points,
                        inner_rec.points,
                    )
                    if merged_points is None:
                        # Cannot merge safely; skip this pair
                        continue

                    # Build new record; keep outer's line_index to preserve ordering
                    new_rec = PolygonRecord(
                        class_id=outer_rec.class_id,
                        points=merged_points,
                        line_index=outer_rec.line_index,
                    )

                    # Track which original line indices are being replaced
                    consumed_line_indices.add(outer_rec.line_index)
                    consumed_line_indices.add(inner_rec.line_index)

                    # Remove inner first (higher index) to avoid reindex issues
                    idxs_to_remove = sorted([i, j], reverse=True)
                    for idx in idxs_to_remove:
                        del remaining[idx]
                    remaining.append(new_rec)

                    merged_pairs.append((outer_rec, inner_rec))
                    changed = True
                    pair_found = True
                    break
            if pair_found:
                break

    return remaining, merged_pairs, consumed_line_indices


def format_polygon_line(rec: PolygonRecord) -> str:
    """
    Convert PolygonRecord back to YOLO segmentation line string.
    """
    coords = rec.points.reshape(-1, 2)
    flat: List[str] = []
    for x, y in coords:
        flat.append(f"{float(x):.7f}")
        flat.append(f"{float(y):.7f}")
    return f"{rec.class_id} " + " ".join(flat)


def process_label_file(
    path: Path,
    classes: Optional[Sequence[int]] = None,
    dry_run: bool = True,
) -> Tuple[int, int]:
    """
    Process a single label file.

    Returns:
        (merged_count, total_pairs_considered)
    """
    text = path.read_text(encoding="utf-8")
    original_lines = text.splitlines()

    records_by_class: dict[int, List[PolygonRecord]] = {}
    line_to_record: dict[int, PolygonRecord] = {}

    for idx, line in enumerate(original_lines):
        rec = parse_line(line, idx)
        if rec is None:
            continue
        records_by_class.setdefault(rec.class_id, []).append(rec)
        line_to_record[idx] = rec

    # Determine which classes are eligible for hole merging:
    # - If explicit --classes is provided, use that set.
    # - Otherwise, use DEFAULT_HOLE_CLASSES (only those classes may have holes).
    if classes is not None:
        classes_to_include = set(classes)
    else:
        classes_to_include = DEFAULT_HOLE_CLASSES

    merged_total = 0

    # Process per class
    updated_records: List[PolygonRecord] = []
    consumed_indices_all: set[int] = set()
    for class_id, recs in records_by_class.items():
        new_recs, merged_pairs, consumed_indices = process_polygons_for_class(
            recs,
            classes_to_include=classes_to_include,
        )
        merged_total += len(merged_pairs)
        updated_records.extend(new_recs)
        consumed_indices_all.update(consumed_indices)

        if dry_run and merged_pairs:
            print(f"[{path}] class {class_id}: merged {len(merged_pairs)} pair(s)")
            for outer_rec, inner_rec in merged_pairs:
                print(
                    f"  merged lines {outer_rec.line_index + 1} (outer) "
                    f"and {inner_rec.line_index + 1} (inner)"
                )

    if dry_run or merged_total == 0:
        return merged_total, 0

    # Reconstruct file lines: start with original, then replace/append polygons
    # Easiest: keep non-polygon lines unchanged and append updated polygons,
    # then sort by original line_index to preserve approximate order.
    # Build a mapping from original line_index to new PolygonRecord(s)
    by_line_index: dict[int, List[PolygonRecord]] = {}
    for rec in updated_records:
        by_line_index.setdefault(rec.line_index, []).append(rec)

    new_lines: List[str] = []
    n_lines = len(original_lines)
    for idx in range(n_lines):
        if idx in by_line_index:
            # Replace this line with new polygon(s)
            for rec in by_line_index[idx]:
                new_lines.append(format_polygon_line(rec))
        elif idx in consumed_indices_all:
            # This line's polygon was merged into another; skip it
            continue
        else:
            # Keep as-is
            new_lines.append(original_lines[idx])

    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return merged_total, 0


def find_label_files(root: Path) -> List[Path]:
    """
    Recursively find all .txt files under root.
    """
    return [p for p in root.rglob("*.txt") if p.is_file()]


def label_clean_holes(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Merge same-class YOLO segmentation polygons when one lies inside another."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=True,
        help="Input label file or directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write files; just report what would be merged.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--in-place",
        action="store_true",
        help="Modify files in place (default when not dry-run and no output-dir).",
    )
    group.add_argument(
        "--output-dir",
        type=str,
        help="Write cleaned labels to this directory, mirroring input structure.",
    )
    parser.add_argument(
        "--classes",
        type=int,
        nargs="*",
        help="Restrict merging to these class IDs (default: all classes).",
    )

    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input path does not exist: {input_path}")

    if args.output_dir:
        out_root = Path(args.output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
    else:
        out_root = None

    dry_run = bool(args.dry_run)

    if input_path.is_file():
        files = [input_path]
    else:
        files = find_label_files(input_path)

    if not files:
        print("No label files found.")
        return

    classes = args.classes

    total_merged = 0

    for src in files:
        if out_root is not None:
            # When an output directory is provided:
            # - If dry_run: just report merges against the source file.
            # - If not dry_run: copy the file to the mirrored path under out_root
            #   and run the merge in-place on that copy.
            if dry_run:
                merged, _ = process_label_file(
                    src,
                    classes=classes,
                    dry_run=True,
                )
                total_merged += merged
            else:
                rel = src.relative_to(input_path) if input_path.is_dir() else Path(src.name)
                dst = out_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                # Copy original content to destination
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                # Now process the copy in-place (dry_run=False so it writes)
                merged, _ = process_label_file(
                    dst,
                    classes=classes,
                    dry_run=False,
                )
                total_merged += merged
        else:
            # No output-dir: operate directly on the source (dry-run controls writing)
            merged, _ = process_label_file(
                src,
                classes=classes,
                dry_run=dry_run,
            )
            total_merged += merged

    print(f"Total merged pairs: {total_merged}")


if __name__ == "__main__":
    label_clean_holes()

