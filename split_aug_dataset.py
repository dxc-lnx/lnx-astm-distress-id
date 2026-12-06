#!/usr/bin/env python3
"""
Split a new YOLO segmentation dataset into three label sets, then augment each.

Input (under DATA_ROOT):
  images/            all images
  labels/            YOLO polygon labels with classes 0-17

Split output (under DATA_ROOT):
  labels_no_rw/      classes 0-11 (unchanged), one file per image in images/
  labels_prw/        classes 12-16 remapped to 0-4, one file per image in images/
  images_ph/         only images containing class 17
  labels_ph/         class 17 remapped to 0, one file per image in images_ph/

Augment output (under DATA_ROOT):
  auged_images/, auged_labels_no_rw/, auged_labels_prw/
  auged_images_ph/, auged_labels_ph/

Stratified split output (under DATA_ROOT, when DO_STRATIFIED_SPLIT):
  segment_splits_no_rw/, segment_splits_prw/, segment_splits_ph/
    each with {train,valid,test}/{images,labels}

Usage:
  python split_aug_dataset.py [DATA_ROOT]
"""
import sys
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import albumentations as A

# === CONFIG ===
DATA_ROOT = Path("data/segment_v15/chico2026-10-4")

# Inclusive class ranges; each subset is remapped so its first class becomes 0
NO_RW_RANGE = (0, 11)   # 0-11 -> 0-11
PRW_RANGE = (12, 16)    # 12-16 -> 0-4
PH_RANGE = (17, 17)     # 17 -> 0

SCALES = [0.90, 0.95, 1.0]  # resized copies; [] disables scale augmentation
FLIPS = ["hflip", "vflip"]
PIXEL_AUGS = [
    ("bright_up", A.RandomBrightnessContrast(brightness_limit=(0.1, 0.2), contrast_limit=0.0, p=1.0)),
    ("bright_down", A.RandomBrightnessContrast(brightness_limit=(-0.2, -0.1), contrast_limit=0.0, p=1.0)),
    ("exposure_up", A.RandomGamma(gamma_limit=(80, 100), p=1.0)),
    ("exposure_down", A.RandomGamma(gamma_limit=(120, 140), p=1.0)),
]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
JPEG_QUALITY = 95

# Stratified train/valid/test split of the augmented sets
DO_STRATIFIED_SPLIT = True
SPLIT_RATIOS = {"train": 0.75, "valid": 0.20, "test": 0.05}
SPLIT_SEED = 42
TARGET_SIZE = (640, 640)  # None = copy images unchanged


def list_images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def clamp01(value):
    return max(0.0, min(1.0, value))


# ---------------------------------------------------------------- split
def route_lines(label_path):
    """Return (no_rw_lines, prw_lines, ph_lines, bad_count) for one label file."""
    no_rw, prw, ph = [], [], []
    bad = 0
    if not label_path.exists():
        return no_rw, prw, ph, bad

    for line_num, raw in enumerate(label_path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        parts = raw.split()
        if not parts:
            continue
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            print(f"Warning: malformed line {line_num} in {label_path.name}")
            bad += 1
            continue
        try:
            cls = int(parts[0])
            [float(v) for v in parts[1:]]
        except ValueError:
            print(f"Warning: non-numeric value at line {line_num} in {label_path.name}")
            bad += 1
            continue

        coords = " ".join(parts[1:])
        for (lo, hi), out in ((NO_RW_RANGE, no_rw), (PRW_RANGE, prw), (PH_RANGE, ph)):
            if lo <= cls <= hi:
                out.append(f"{cls - lo} {coords}")
    return no_rw, prw, ph, bad


def write_lines(path, lines):
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def split_dataset(root):
    images_dir = root / "images"
    labels_dir = root / "labels"
    out = {name: root / name for name in ("labels_no_rw", "labels_prw", "images_ph", "labels_ph")}
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)

    stats = {"images": 0, "missing_labels": 0, "bad_lines": 0,
             "no_rw_lines": 0, "prw_lines": 0, "ph_lines": 0, "ph_images": 0}

    for img_path in list_images(images_dir):
        stats["images"] += 1
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            print(f"Warning: label not found for {img_path.name}; treating as empty")
            stats["missing_labels"] += 1

        no_rw, prw, ph, bad = route_lines(label_path)
        stats["bad_lines"] += bad
        stats["no_rw_lines"] += len(no_rw)
        stats["prw_lines"] += len(prw)

        write_lines(out["labels_no_rw"] / label_path.name, no_rw)
        write_lines(out["labels_prw"] / label_path.name, prw)

        if ph:
            stats["ph_lines"] += len(ph)
            stats["ph_images"] += 1
            shutil.copy2(img_path, out["images_ph"] / img_path.name)
            write_lines(out["labels_ph"] / label_path.name, ph)

    return stats


# -------------------------------------------------------------- augment
def read_label_yolo_v11(label_path):
    """Read normalized YOLO polygons: [(class_id, [(x, y), ...]), ...]."""
    labels = []
    if not label_path.exists():
        return labels
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue
        coords = list(map(float, parts[1:]))
        points = [(clamp01(coords[i]), clamp01(coords[i + 1])) for i in range(0, len(coords), 2)]
        labels.append((int(parts[0]), points))
    return labels


def write_label_yolo_v11(label_path, labels):
    """Write normalized YOLO polygons; creates an empty file if labels == []."""
    with open(label_path, "w") as f:
        for class_id, polygon in labels:
            coords = " ".join(f"{clamp01(x):.6f} {clamp01(y):.6f}" for x, y in polygon)
            f.write(f"{class_id} {coords}\n")


def flip_labels(labels, flip_type):
    """Mirror normalized polygons; reverse point order to preserve winding."""
    if flip_type == "hflip":
        return [(cls, [(1.0 - x, y) for x, y in poly][::-1]) for cls, poly in labels]
    if flip_type == "vflip":
        return [(cls, [(x, 1.0 - y) for x, y in poly][::-1]) for cls, poly in labels]
    raise ValueError(f"Unknown flip_type: {flip_type}")


def variants(img):
    """Yield (suffix, image, flip_type_or_None) for every augmentation of one image."""
    for flip in FLIPS:
        yield flip, cv2.flip(img, 1 if flip == "hflip" else 0), flip
    for suffix, aug in PIXEL_AUGS:
        yield suffix, aug(image=img)["image"], None
    h, w = img.shape[:2]
    for scale in SCALES:
        resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        yield f"{int(round(scale * 100))}", resized, None


def save_image(path, img):
    if path.suffix.lower() in (".jpg", ".jpeg"):
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    else:
        cv2.imwrite(str(path), img)


def augment(images_dir, label_dirs_in, images_out, label_dirs_out):
    """
    Augment every image in images_dir once; write transformed labels for each
    parallel (label_dirs_in[i] -> label_dirs_out[i]) pair. Returns image count written.
    """
    images_out.mkdir(parents=True, exist_ok=True)
    for d in label_dirs_out:
        d.mkdir(parents=True, exist_ok=True)

    image_files = list_images(images_dir)
    written = 0
    for idx, img_path in enumerate(image_files, 1):
        if idx % 100 == 0 or idx == len(image_files):
            print(f"  {images_dir.name}: {idx}/{len(image_files)}")

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: could not read image {img_path.name}")
            continue
        label_sets = [read_label_yolo_v11(d / f"{img_path.stem}.txt") for d in label_dirs_in]

        for suffix, aug_img, flip in variants(img):
            new_stem = f"{img_path.stem}_{suffix}"
            save_image(images_out / f"{new_stem}{img_path.suffix}", aug_img)
            for labels, out_dir in zip(label_sets, label_dirs_out):
                if flip:
                    labels = flip_labels(labels, flip)
                write_label_yolo_v11(out_dir / f"{new_stem}.txt", labels)
            written += 1
    return written


# ------------------------------------------------------ stratified split
def ratio_counts(total):
    n_train = round(SPLIT_RATIOS["train"] * total)
    n_valid = round(SPLIT_RATIOS["valid"] * total)
    return {"train": n_train, "valid": n_valid, "test": total - n_train - n_valid}


def stratified_split(images_dir, labels_dir, out_dir):
    """
    Class-balanced train/valid/test split: rarest classes are assigned first,
    and images with empty labels (NULL) are split by the same ratios.
    Returns {split: {"images": n, "classes": {cls: annotations}, "null": n}}.
    """
    rng = random.Random(SPLIT_SEED)
    for split in SPLIT_RATIOS:
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    images = {p.stem: p for p in list_images(images_dir)}
    stem_classes = {}  # stem -> list of class ids (one per annotation)
    for label_path in sorted(labels_dir.glob("*.txt")):
        if label_path.stem not in images:
            print(f"Warning: image not found for {label_path.name}")
            continue
        lines = [l.split() for l in label_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        stem_classes[label_path.stem] = [int(parts[0]) for parts in lines]

    assignment = {}  # stem -> split

    null_stems = sorted(s for s, c in stem_classes.items() if not c)
    rng.shuffle(null_stems)
    start = 0
    for split, n in ratio_counts(len(null_stems)).items():
        for stem in null_stems[start:start + n]:
            assignment[stem] = split
        start += n

    class_stems = defaultdict(list)
    for stem, classes in stem_classes.items():
        for cls in set(classes):
            class_stems[cls].append(stem)
    for cls in sorted(class_stems, key=lambda c: (len(class_stems[c]), c)):
        candidates = sorted(s for s in class_stems[cls] if s not in assignment)
        rng.shuffle(candidates)
        start = 0
        for split, n in ratio_counts(len(candidates)).items():
            for stem in candidates[start:start + n]:
                assignment[stem] = split
            start += n

    summary = {split: {"images": 0, "classes": defaultdict(int), "null": 0} for split in SPLIT_RATIOS}
    for stem, split in sorted(assignment.items()):
        img_path = images[stem]
        if TARGET_SIZE:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"Warning: could not read image {img_path.name}")
                continue
            save_image(out_dir / split / "images" / img_path.name, cv2.resize(img, TARGET_SIZE))
        else:
            shutil.copy2(img_path, out_dir / split / "images" / img_path.name)
        shutil.copy2(labels_dir / f"{stem}.txt", out_dir / split / "labels" / f"{stem}.txt")

        summary[split]["images"] += 1
        if not stem_classes[stem]:
            summary[split]["null"] += 1
        for cls in stem_classes[stem]:
            summary[split]["classes"][cls] += 1
    return summary


def print_split_summary(name, summary):
    all_classes = sorted({c for s in summary.values() for c in s["classes"]})
    print(f"\n--- {name} (annotations per class) ---")
    for split, s in summary.items():
        counts = ", ".join(f"{c}:{s['classes'].get(c, 0)}" for c in all_classes)
        print(f"  {split:<5} images: {s['images']:>6} | {counts} | NULL: {s['null']}")


# ----------------------------------------------------------------- main
def main(argv):
    root = Path(argv[1]) if len(argv) > 1 else DATA_ROOT
    if not (root / "images").is_dir():
        print(f"Error: images folder not found: {root / 'images'}", file=sys.stderr)
        return 2

    print(f"=== Split: {root} ===")
    stats = split_dataset(root)

    print("=== Augment no_rw / prw ===")
    n_main = augment(root / "images",
                     [root / "labels_no_rw", root / "labels_prw"],
                     root / "auged_images",
                     [root / "auged_labels_no_rw", root / "auged_labels_prw"])

    print("=== Augment ph ===")
    n_ph = augment(root / "images_ph",
                   [root / "labels_ph"],
                   root / "auged_images_ph",
                   [root / "auged_labels_ph"])

    split_summaries = []
    if DO_STRATIFIED_SPLIT:
        print("=== Stratified split ===")
        for name, img_dir, lbl_dir in (
            ("segment_splits_no_rw", "auged_images", "auged_labels_no_rw"),
            ("segment_splits_prw", "auged_images", "auged_labels_prw"),
            ("segment_splits_ph", "auged_images_ph", "auged_labels_ph"),
        ):
            split_summaries.append((name, stratified_split(root / img_dir, root / lbl_dir, root / name)))

    print("\n=== SUMMARY ===")
    print(f" Images scanned         : {stats['images']}")
    print(f" Missing label files    : {stats['missing_labels']}")
    print(f" Malformed lines        : {stats['bad_lines']}")
    print(f" no_rw lines            : {stats['no_rw_lines']}")
    print(f" prw lines (remapped)   : {stats['prw_lines']}")
    print(f" ph lines (remapped)    : {stats['ph_lines']} in {stats['ph_images']} images")
    print(f" Augmented no_rw/prw    : {n_main} images")
    print(f" Augmented ph           : {n_ph} images")
    for name, summary in split_summaries:
        print_split_summary(name, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
