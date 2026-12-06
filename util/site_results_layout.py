"""
Shared layout rules for a site folder under outputimages/<Site>/:

- Video folders: any directory under the site (at any depth) that has a ``Results*``
  child; tree walks skip descending into ``Results*`` directories.
- Latest ``Results*`` run per video directory (by the ``MM-DD-YYYY`` date in the
  folder name, falling back to directory mtime for undated names), or an explicit
  ordered list of Results basenames via :func:`iter_results_dirs_for_video`.
- Overlay JPEGs: top level of that Results folder only, natural-sorted by filename.

Used by ``build_results_kml`` and ``build_project_deliverables``.
"""

from __future__ import annotations

import datetime as _dt
import os
import re
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg"}

_RESULTS_DATE_RE = re.compile(r"^Results_(\d{2})-(\d{2})-(\d{4})$")


def _natural_key(filename: str) -> list:
    """Sort key so frame_2 < frame_10 (human numeric order, not lexicographic)."""
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", filename)]


def _results_dir_sort_key(p: Path) -> tuple[int, float, str]:
    """
    Order Results* dirs newest-last. Prefer the ``MM-DD-YYYY`` date in the folder
    name (the analysis run date); fall back to directory mtime when the name has no
    parseable date (e.g. a bare ``Results`` folder). Named dirs always sort after
    unnamed ones so an explicit run date wins over a copy timestamp.
    """
    m = _RESULTS_DATE_RE.match(p.name)
    if m:
        mm, dd, yyyy = (int(g) for g in m.groups())
        try:
            ordinal = _dt.date(yyyy, mm, dd).toordinal()
        except ValueError:
            ordinal = 0
        else:
            return (1, float(ordinal), p.name)
    return (0, p.stat().st_mtime, p.name)


def pick_latest_results_dir(video_dir: Path) -> Path | None:
    """
    Return the newest ``Results*`` subdirectory, or None.

    "Newest" is the latest ``MM-DD-YYYY`` date in the folder name; dirs whose name
    carries no date fall back to directory mtime and sort before any dated dir.
    """
    candidates = [p for p in video_dir.glob("Results*") if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=_results_dir_sort_key)


def iter_results_dirs_for_video(
    video_dir: Path,
    *,
    results_basenames: list[str] | None = None,
) -> list[Path]:
    """
    If *results_basenames* is None or empty, return at most one path: the newest
    ``Results*`` child (same as :func:`pick_latest_results_dir`).

    If non-empty, return ``video_dir / name`` for each *name* in order, keeping only
    names that exist as ``Results*`` directories under *video_dir*.
    """
    if not results_basenames:
        latest = pick_latest_results_dir(video_dir)
        return [latest] if latest else []
    allowed = {c.name for c in video_dir.glob("Results*") if c.is_dir()}
    return [video_dir / name for name in results_basenames if name in allowed]


def iter_video_dirs_under_site(site_root: Path) -> list[Path]:
    """
    Directories under *site_root* that contain at least one ``Results*`` child
    (same rule as :func:`pick_latest_results_dir`). Does not descend into
    ``Results*`` directories to avoid scanning overlay trees.
    """
    site_root = site_root.resolve()
    found: list[Path] = []
    for dirpath, dirnames, _filenames in os.walk(site_root, topdown=True):
        d = Path(dirpath)
        if d == site_root:
            dirnames[:] = sorted(dirnames)
            continue
        dirnames[:] = sorted(n for n in dirnames if not n.startswith("Results"))
        if pick_latest_results_dir(d) is not None:
            found.append(d)
    found.sort(key=lambda p: p.relative_to(site_root).parts)
    return found


def iter_overlay_jpegs(results_dir: Path, require_res_in_name: bool = True) -> list[Path]:
    """JPEGs directly under results_dir only (not labels/ or images/), natural-sorted by filename."""
    out: list[Path] = []
    for p in results_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if require_res_in_name and "res" not in p.name.lower():
            continue
        out.append(p)
    out.sort(key=lambda x: _natural_key(x.name))
    return out


def iter_results_csvs(results_dir: Path) -> list[Path]:
    """CSV files directly under results_dir only (e.g. predict.csv), natural-sorted by filename."""
    out = [
        p
        for p in results_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".csv"
    ]
    out.sort(key=lambda x: _natural_key(x.name))
    return out
