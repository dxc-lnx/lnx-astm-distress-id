"""
Usage: python util/build_results_kml.py --root outputimages/Alameda2025-11-02

python -m util.build_results_kml --root outputimages/Alameda2025-11-02

python3 -m util.build_results_kml --root /path/to/SiteName \
  --results Results_04-07-2026 \
  --results Results_05-01-2026

Build a site-level KML from geotagged result JPEGs under outputimages/<site>/.

Walks nested subfolders under the site root at any depth; each directory that
contains a ``Results*`` child is treated as a video folder (walk skips descending
into ``Results*`` trees). For each such folder, either set ``RESULTS_DIR_NAMES`` at
the top of this module (or pass ``--results`` repeatedly) to use those Results
subfolder basenames in order, or leave that unset to select the most recently modified
``Results*`` directory only
(by filesystem mtime; folder names like Results4-14-2026 vs Results4-15-2026 do not sort by date lexicographically),
reads GPS from EXIF on overlay images at the Results folder root, and writes
<site>.kml next to the site folder.

Google Earth Pro (desktop): relative <img src> paths in placemark balloons resolve when
the KML file lives beside the image tree. Google Earth Web often cannot show local files.

By default, placemark names are short labels: `#N` where *N* is parsed from `frame_N` in the
JPEG basename (e.g. `alameda_res_frame_42.jpg` → `#42`), or the 1-based index in the Results
folder if no `frame_` number is found. Use --long-titles for
``parent/path · video · Results · #N`` (parent path omitted when the video folder is directly
under the site root), or --show-filenames for full names including the `.jpg` filename.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import piexif
from PIL import Image

from util.site_results_layout import (
    iter_overlay_jpegs,
    iter_results_dirs_for_video,
    iter_video_dirs_under_site,
)

# Optional: basenames only, e.g. ["Results_04-07-2026"]. Leave empty to pick the newest
# ``Results*`` folder per video directory by the date in its name (MM-DD-YYYY), falling
# back to mtime for undated names. ``--results`` overrides this.
RESULTS_DIR_NAMES: list[str] = []

# KML 2.2 default icon (same family as kml.fmt example)
_PHOTO_ICON = "http://maps.google.com/mapfiles/kml/pal4/icon38.png"
_KML_NS = "http://www.opengis.net/kml/2.2"


def _frame_index_for_title(filename: str, index_in_run: int) -> str:
    """Digits for `#N`: from `frame_123` in the name, else 1-based index in sorted list."""
    m = re.search(r"frame[_\s-]*(\d+)", filename, re.IGNORECASE)
    if m:
        return m.group(1)
    return str(index_in_run)


def placemark_title(
    video: str,
    results: str,
    filename: str,
    *,
    group: str | None = None,
    show_filenames: bool,
    long_titles: bool,
    index_in_run: int,
) -> str:
    """Label shown in <Placemark><name> (and dry-run)."""
    if group:
        base = f"{group} · {video} · {results}"
    else:
        base = f"{video} · {results}"
    if show_filenames:
        return f"{base} · {filename}"
    n = _frame_index_for_title(filename, index_in_run)
    if long_titles:
        return f"{base} · #{n}"
    return f"#{n}"


def _decode_coord(coord: tuple) -> list[float]:
    return [value[0] / value[1] for value in coord]


def _get_coordinate(coord, ref) -> float | None:
    if coord is None or ref is None:
        return None
    degrees, minutes, seconds = _decode_coord(coord)
    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in (b"S", b"W", "S", "W"):
        decimal = -decimal
    return decimal


# GPS IFD tag numbers (same as piexif.GPSIFD / EXIF spec)
_GPS_LAT_REF = 1
_GPS_LAT = 2
_GPS_LON_REF = 3
_GPS_LON = 4


def get_gps_decimal_from_piexif(exif_dict: dict) -> tuple[float, float] | None:
    """Return (lat, lon) in decimal degrees from a piexif-loaded dict, or None."""
    if "GPS" not in exif_dict or not exif_dict["GPS"]:
        return None
    gps_info = exif_dict["GPS"]
    lat = _get_coordinate(gps_info.get(_GPS_LAT), gps_info.get(_GPS_LAT_REF))
    lon = _get_coordinate(gps_info.get(_GPS_LON), gps_info.get(_GPS_LON_REF))
    if lat is None or lon is None:
        return None
    return lat, lon


def load_exif_dict(image_path: Path) -> dict | None:
    """Load EXIF as a piexif dict, or None if missing/unreadable."""
    try:
        exif_dict = piexif.load(str(image_path))
        if exif_dict and any(exif_dict.values()):
            return exif_dict
    except (piexif.InvalidImageDataError, OSError, ValueError):
        pass
    try:
        with Image.open(image_path) as img:
            raw = img.info.get("exif")
            if raw:
                return piexif.load(raw)
    except OSError:
        pass
    return None


def gps_from_image(image_path: Path) -> tuple[float, float] | None:
    exif_dict = load_exif_dict(image_path)
    if not exif_dict:
        return None
    return get_gps_decimal_from_piexif(exif_dict)


def relpath_for_kml(kml_path: Path, image_path: Path) -> str:
    """POSIX relative path from KML file to image for href."""
    return Path(
        image_path.resolve().relative_to(kml_path.parent.resolve())
    ).as_posix()


def collect_placemarks(
    site_root: Path,
    kml_out: Path,
    require_res_in_name: bool = True,
    show_filenames: bool = False,
    long_titles: bool = False,
    results_basenames: list[str] | None = None,
) -> tuple[
    list[tuple[str | None, str, str, str, str, float, float]],
    list[str],
]:
    """
    Returns (rows for build, skipped_messages).
    Each row: group_path, video_name, results_name, placemark_title, img_relpath, lon, lat.
    group_path is the POSIX path from site root to the video folder's parent, or None
    when the video folder is an immediate child of the site root.
    """
    skipped: list[str] = []
    rows: list[tuple[str | None, str, str, str, str, float, float]] = []

    if not site_root.is_dir():
        skipped.append(f"Site root is not a directory: {site_root}")
        return rows, skipped

    site_root = site_root.resolve()
    for video_dir in iter_video_dirs_under_site(site_root):
        rel_parent = video_dir.parent.relative_to(site_root)
        group_path: str | None = (
            None if not rel_parent.parts else rel_parent.as_posix()
        )
        for results_dir in iter_results_dirs_for_video(
            video_dir, results_basenames=results_basenames
        ):
            for idx, img_path in enumerate(
                iter_overlay_jpegs(
                    results_dir, require_res_in_name=require_res_in_name
                ),
                start=1,
            ):
                ll = gps_from_image(img_path)
                if ll is None:
                    skipped.append(
                        f"No GPS EXIF: {img_path.relative_to(site_root)}"
                    )
                    continue
                lat, lon = ll
                rel = relpath_for_kml(kml_out, img_path)
                title = placemark_title(
                    video_dir.name,
                    results_dir.name,
                    img_path.name,
                    group=group_path,
                    show_filenames=show_filenames,
                    long_titles=long_titles,
                    index_in_run=idx,
                )
                rows.append(
                    (
                        group_path,
                        video_dir.name,
                        results_dir.name,
                        title,
                        rel,
                        lon,
                        lat,
                    )
                )

    return rows, skipped


def build_kml_string(
    site_root: Path,
    rows: list[tuple[str | None, str, str, str, str, float, float]],
) -> str:
    """Build full KML including description balloons with img href."""
    site_name = escape(site_root.name)
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<kml xmlns="{_KML_NS}">',
        "  <Document>",
        f"    <name>{site_name}</name>",
        "    <open>1</open>",
        '    <Style id="Photo">',
        "      <IconStyle>",
        "        <Icon>",
        f"          <href>{_PHOTO_ICON}</href>",
        "          <scale>1.0</scale>",
        "        </Icon>",
        "      </IconStyle>",
        "    </Style>",
    ]

    current_group: str | None = None
    current_video = None
    current_results = None

    for (
        group_folder,
        video_folder,
        results_folder,
        pm_name,
        rel_href,
        lon,
        lat,
    ) in rows:
        if group_folder != current_group:
            if current_results is not None:
                parts.append("        </Folder>")
                current_results = None
            if current_video is not None:
                parts.append("      </Folder>")
                current_video = None
            if current_group is not None:
                parts.append("    </Folder>")
            current_group = group_folder
            if group_folder is not None:
                parts.append("    <Folder>")
                parts.append(f"      <name>{escape(group_folder)}</name>")
                parts.append("      <open>1</open>")

        if video_folder != current_video:
            if current_results is not None:
                parts.append("        </Folder>")
                current_results = None
            if current_video is not None:
                parts.append("      </Folder>")
            parts.append("      <Folder>")
            parts.append(f"        <name>{escape(video_folder)}</name>")
            parts.append("        <open>1</open>")
            current_video = video_folder

        if results_folder != current_results:
            if current_results is not None:
                parts.append("        </Folder>")
            parts.append("        <Folder>")
            parts.append(f"          <name>{escape(results_folder)}</name>")
            parts.append("          <open>1</open>")
            current_results = results_folder

        # CDATA: relative path with forward slashes; avoid ]]> in path
        safe_href = rel_href.replace("]]>", "]]&gt;")
        cdata = (
            f"<img src='{safe_href}' "
            "style='max-width:640px;max-height:640px;' alt=''>"
        )
        parts.append("          <Placemark>")
        parts.append(f"            <name>{escape(pm_name)}</name>")
        parts.append(f"            <description><![CDATA[{cdata}]]></description>")
        parts.append("            <styleUrl>#Photo</styleUrl>")
        parts.append("            <Point>")
        parts.append("              <altitudeMode>clampToGround</altitudeMode>")
        parts.append(f"              <coordinates>{lon},{lat},0</coordinates>")
        parts.append("            </Point>")
        parts.append("          </Placemark>")

    if current_results is not None:
        parts.append("        </Folder>")
    if current_video is not None:
        parts.append("      </Folder>")
    if current_group is not None:
        parts.append("    </Folder>")

    parts.extend(["  </Document>", "</kml>"])
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a KML of geotagged result images (per site: nested subfolders "
        "at any depth, then each directory that contains Results* (video folder) → "
        "newest Results* by the date in its name)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        help="Site folder, e.g. outputimages/Alameda2025-11-02",
    )
    parser.add_argument(
        "--site",
        type=str,
        default=None,
        help="Site folder name under outputimages/ (alternative to --root).",
    )
    parser.add_argument(
        "--outputimages-parent",
        type=Path,
        default=Path("outputimages"),
        help="Parent directory when using --site (default: outputimages).",
    )
    parser.add_argument(
        "--include-all-jpeg",
        action="store_true",
        help="Include every .jpg/.jpeg in Results root, not only names containing 'res'.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print placemark count and skipped files; do not write KML.",
    )
    parser.add_argument(
        "--show-filenames",
        action="store_true",
        help="Placemark title: full `path/to/parent · video · Results · filename.jpg` "
        "when not directly under the site root (overrides --long-titles).",
    )
    parser.add_argument(
        "--long-titles",
        action="store_true",
        help="Placemark title: `path/to/parent · video · Results · #N` when nested "
        "(#N from frame_N in the file name, else index). Default is short `#N` only.",
    )
    parser.add_argument(
        "--results",
        action="append",
        metavar="NAME",
        default=None,
        help="Basename of a Results folder under each video directory (repeatable, "
        "order preserved). Overrides RESULTS_DIR_NAMES when set; otherwise unset "
        "module list means newest Results* by the date in its name per video folder.",
    )
    args = parser.parse_args(argv)

    if args.site:
        site_root = (args.outputimages_parent / args.site).resolve()
    elif args.root:
        site_root = args.root.resolve()
    else:
        parser.error("Provide --root PATH or --site NAME")

    kml_path = site_root / f"{site_root.name}.kml"

    if args.results:
        results_basenames: list[str] | None = list(args.results)
    elif RESULTS_DIR_NAMES:
        results_basenames = list(RESULTS_DIR_NAMES)
    else:
        results_basenames = None

    rows, skipped = collect_placemarks(
        site_root,
        kml_path,
        require_res_in_name=not args.include_all_jpeg,
        show_filenames=args.show_filenames,
        long_titles=args.long_titles,
        results_basenames=results_basenames,
    )

    for msg in skipped:
        print(msg, file=sys.stderr)

    if not rows:
        print(f"No geotagged overlay images found under {site_root}", file=sys.stderr)
        if not args.dry_run:
            return 1

    print(f"Placemarks: {len(rows)}", file=sys.stderr)

    if args.dry_run:
        for _, _, _, title, rel, lon, lat in rows:
            print(f"  {title} -> ({lon:.6f}, {lat:.6f}) {rel}")
        return 0 if rows else 1

    kml_body = build_kml_string(site_root, rows)
    kml_path.parent.mkdir(parents=True, exist_ok=True)
    kml_path.write_text(kml_body, encoding="utf-8")
    print(f"Wrote {kml_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
