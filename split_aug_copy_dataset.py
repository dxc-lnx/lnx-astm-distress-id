#!/usr/bin/env python3
"""
Copy the stratified splits made by split_aug_dataset.py into the big training datasets.

Each enabled pair rsyncs <src>/{train,valid,test}/{images,labels} into the same
folders under <dst>. Before copying, a pair is refused if any image/label stem
would end up in more than one split (within src, or between src and dst).
"""
import subprocess
import sys
from itertools import combinations, permutations
from pathlib import Path

# === CONFIG ===
DATA_ROOT = Path("/home/dxcheng/mtc-distress-id/data/segment_v15/chico2026-10-4")
COPY_PAIRS = [
    # (enabled, src, dst)
    (True,  DATA_ROOT / "segment_splits_no_rw", Path("/home/dxcheng/mtc-distress-id/data/segment_v15")),
    (False, DATA_ROOT / "segment_splits_prw",   Path("/home/dxcheng/mtc-distress-id/data/segment_prw_v7")),
    (False, DATA_ROOT / "segment_splits_ph",    Path("/home/dxcheng/mtc-distress-id/data/segment_ph_v1")),
]
SPLITS = ["train", "valid", "test"]

# True = only report what rsync would copy; nothing is written
DRY_RUN = True


def split_stems(root):
    """Return {split: set of file stems} under root/<split>/{images,labels}."""
    stems = {}
    for split in SPLITS:
        stems[split] = {p.stem for sub in ("images", "labels")
                        for p in (root / split / sub).glob("*") if p.is_file()}
    return stems


def find_split_conflicts(src, dst):
    """Return a list of 'stem: splitA vs splitB' messages; empty when safe to copy."""
    src_stems = split_stems(src)
    dst_stems = split_stems(dst) if dst.is_dir() else {s: set() for s in SPLITS}
    conflicts = []
    for a, b in combinations(SPLITS, 2):
        conflicts += [f"{stem}: src/{a} vs src/{b}" for stem in sorted(src_stems[a] & src_stems[b])]
    for a, b in permutations(SPLITS, 2):
        conflicts += [f"{stem}: src/{a} vs dst/{b}" for stem in sorted(src_stems[a] & dst_stems[b])]
    return conflicts


def copy_pair(src, dst):
    print(f"\n=== {src} -> {dst} ===")
    missing = [s for s in SPLITS if not (src / s).is_dir()]
    if missing:
        print(f"Error: missing split folders in src: {', '.join(missing)}", file=sys.stderr)
        return False

    conflicts = find_split_conflicts(src, dst)
    if conflicts:
        print(f"Error: {len(conflicts)} stems would appear in more than one split; not copying.",
              file=sys.stderr)
        for msg in conflicts[:20]:
            print(f"  {msg}", file=sys.stderr)
        if len(conflicts) > 20:
            print(f"  ... and {len(conflicts) - 20} more", file=sys.stderr)
        return False

    cmd = ["rsync", "-av"] + (["--dry-run"] if DRY_RUN else []) + [f"{src}/", f"{dst}/"]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error: rsync failed with exit code {e.returncode}", file=sys.stderr)
        return False
    return True


def main():
    pairs = [(src, dst) for enabled, src, dst in COPY_PAIRS if enabled]
    if not pairs:
        print("No copy pairs enabled.")
        return 0

    failed = [src.name for src, dst in pairs if not copy_pair(src, dst)]

    print("\n=== SUMMARY ===")
    for src, dst in pairs:
        status = "FAILED" if src.name in failed else ("would copy" if DRY_RUN else "copied")
        print(f" {src.name} -> {dst}: {status}")
    if DRY_RUN:
        print("\nDRY_RUN is True; nothing was copied. Set DRY_RUN = False to copy.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
