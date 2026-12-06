"""
Package a project under "outputimages" for delivery: copy each video's latest ``Results_<date>`` folder
(whole folder, same relative tree) to ``deliverables/<project>/`` and write a
zoom-aware ``deliverables/<project>/<project>.kml``.

KML behavior (Google Earth Pro):
- Zoomed out: one GPS path line per video.
- Zoomed in (street level): per-image photo pins appear (KML Region/Lod); each pin's
  balloon shows the overlay JPEG via a relative ``<img src>``.
- Clicking a path line opens a balloon with a "Zoom to street level" link; double-clicking
  the video in the Places panel flies there too.
- Videos are grouped under their parent folder (e.g. ``SR139``). Zoomed far out, each
  folder shows a star; clicking it opens a balloon with a "Zoom to first video" link, and
  double-clicking the folder or star in the Places panel flies there too.

Usage::

    python gen_project_delivery.py --project 2026-10-4Chico

    python gen_project_delivery.py --project 2026-10-4Chico --dry-run

    python gen_project_delivery.py --project 2026-10-4Chico --force

    # After renaming subfolders in deliverables/<project>/, rebuild the KML from what is there:
    python gen_project_delivery.py --project 2026-10-4Chico --update-kml

    # Build the KML from any project folder, not necessarily in deliverables:
    python gen_project_delivery.py --project-folder /data/dc-projects/s60/lnx-astm-distress-id/deliverables/2026Caltrans/SR299 --update-kml

With ``--update-kml`` the KML is built from the deliverables folder itself (or the
``--project-folder`` path), so renamed folders show up in the KML names and image links. Folder names above ``Results_<date>`` can be anything,
but the ``Results_<date>`` folder must keep its ``Results`` prefix (that is how videos are found).
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))

from util.build_project_deliverables import (  # noqa: E402
    _resolve_source_site,
    verify_kml_image_hrefs,
)
from util.build_results_kml import _frame_index_for_title, gps_from_image  # noqa: E402
from util.site_results_layout import (  # noqa: E402
    iter_overlay_jpegs,
    iter_video_dirs_under_site,
    pick_latest_results_dir,
)

_KML_NS = "http://www.opengis.net/kml/2.2"
_PHOTO_ICON = "http://maps.google.com/mapfiles/kml/pal4/icon38.png"
_STAR_ICON = "http://maps.google.com/mapfiles/kml/shapes/star.png"
_STAR_COLOR = "ff00ffff"  # yellow, aabbggrr
_STAR_SCALE = 1.6

# Track line colors, KML aabbggrr (opaque): red, blue, green, orange, purple, cyan, magenta, yellow
_TRACK_COLORS = [
    "ff3c14dc", "ffe16941", "ff32cd32", "ff008cff",
    "ffd30094", "ffd1ce00", "ffff00ff", "ff00d7ff",
]
_TRACK_WIDTH = 5

# Photo pins show once the video's (square) region is at least this many pixels on screen.
_PHOTO_MIN_LOD_PIXELS = 256
# Minimum half-size of a video's region in degrees (~55 m), so short clips still trigger Lod.
_MIN_REGION_HALF_DEG = 0.0005
# Camera distance (m) for "Zoom to street level".
_STREET_LEVEL_RANGE_M = 250
# Photo balloon: image box starts at this size (px) and can be drag-resized within min/max.
_PHOTO_BOX_PX = 480
_PHOTO_BOX_BIG_PX = 640  # size after one click on the image
_PHOTO_BOX_MIN_PX = 240
_PHOTO_BOX_MAX_PX = 1600
# Folder stars hide once the folder's (square) region exceeds this many pixels on screen.
_STAR_MAX_LOD_PIXELS = 128


@dataclass
class Photo:
    frame: str
    lon: float
    lat: float
    href: str


@dataclass
class Video:
    label: str
    results_dir: Path
    photos: list[Photo] = field(default_factory=list)


def video_label(video_dir: Path, project_root: Path) -> str:
    """Path from project root to the video folder, without a trailing ``processed_frames``."""
    parts = list(video_dir.relative_to(project_root).parts)
    if len(parts) > 1 and parts[-1] == "processed_frames":
        parts = parts[:-1]
    return "/".join(parts)


def collect_videos(project_root: Path) -> tuple[list[Video], list[str]]:
    videos: list[Video] = []
    warnings: list[str] = []
    for video_dir in iter_video_dirs_under_site(project_root):
        if video_dir.name.startswith("."):
            continue
        results_dir = pick_latest_results_dir(video_dir)
        if results_dir is None:
            continue
        video = Video(video_label(video_dir, project_root), results_dir)
        for idx, img in enumerate(iter_overlay_jpegs(results_dir), start=1):
            ll = gps_from_image(img)
            if ll is None:
                warnings.append(f"No GPS EXIF: {img.relative_to(project_root)}")
                continue
            lat, lon = ll
            video.photos.append(
                Photo(
                    frame=_frame_index_for_title(img.name, idx),
                    lon=lon,
                    lat=lat,
                    href=img.relative_to(project_root).as_posix(),
                )
            )
        if not video.photos:
            warnings.append(f"Skipping video with no geotagged images: {video.label}")
            continue
        videos.append(video)
    return videos, warnings


def _square_region(photos: list[Photo]) -> tuple[float, float, float, float]:
    """(north, south, east, west) of the photos' bbox, padded to a square of >= minimum size."""
    lats = [p.lat for p in photos]
    lons = [p.lon for p in photos]
    clat = (max(lats) + min(lats)) / 2
    clon = (max(lons) + min(lons)) / 2
    half = max(
        (max(lats) - min(lats)) / 2,
        (max(lons) - min(lons)) / 2,
        _MIN_REGION_HALF_DEG,
    )
    return clat + half, clat - half, clon + half, clon - half


def _video_center(video: Video) -> tuple[float, float]:
    """(lat, lon) center of the video's square region."""
    north, south, east, west = _square_region(video.photos)
    return (north + south) / 2, (east + west) / 2


def _look_at_kml(lat: float, lon: float) -> list[str]:
    return [
        "<LookAt>",
        f"  <longitude>{lon}</longitude>",
        f"  <latitude>{lat}</latitude>",
        "  <altitude>0</altitude>",
        "  <heading>0</heading>",
        "  <tilt>0</tilt>",
        f"  <range>{_STREET_LEVEL_RANGE_M}</range>",
        "  <altitudeMode>relativeToGround</altitudeMode>",
        "</LookAt>",
    ]


def _region_kml(photos: list[Photo], min_lod: int, max_lod: int) -> list[str]:
    north, south, east, west = _square_region(photos)
    return [
        "<Region>",
        "  <LatLonAltBox>",
        f"    <north>{north}</north>",
        f"    <south>{south}</south>",
        f"    <east>{east}</east>",
        f"    <west>{west}</west>",
        "  </LatLonAltBox>",
        "  <Lod>",
        f"    <minLodPixels>{min_lod}</minLodPixels>",
        f"    <maxLodPixels>{max_lod}</maxLodPixels>",
        "  </Lod>",
        "</Region>",
    ]


def _indent(lines: list[str], n: int) -> list[str]:
    pad = " " * n
    return [pad + line for line in lines]


def _video_folder_kml(vi: int, video: Video) -> list[str]:
    """One video's <Folder> (track line + zoom-gated photo pins), unindented."""
    vid = f"v{vi}"
    label = escape(video.label)
    parts = [
        f'<Folder id="{vid}">',
        f"  <name>{label}</name>",
        "  <open>0</open>",
        *_indent(_look_at_kml(*_video_center(video)), 2),
    ]

    if len(video.photos) >= 2:
        info = (
            f"<b>{label}</b><br>{escape(video.results_dir.name)}"
            f"<br>{len(video.photos)} photos"
            f"<br><a href='#{vid};flyto'>Zoom to street level</a>"
        )
        coords = " ".join(f"{p.lon},{p.lat},0" for p in video.photos)
        parts += [
            f'  <Placemark id="{vid}_track">',
            "    <name>Track</name>",
            f"    <description><![CDATA[{info}]]></description>",
            f"    <styleUrl>#track_{(vi - 1) % len(_TRACK_COLORS)}</styleUrl>",
            "    <LineString>",
            "      <tessellate>1</tessellate>",
            "      <altitudeMode>clampToGround</altitudeMode>",
            f"      <coordinates>{coords}</coordinates>",
            "    </LineString>",
            "  </Placemark>",
        ]

    parts += [
        "  <Folder>",
        "    <name>Photos</name>",
        *_indent(_region_kml(video.photos, _PHOTO_MIN_LOD_PIXELS, -1), 4),
    ]
    for p in video.photos:
        safe_href = p.href.replace("]]>", "]]&gt;")
        cdata = (
            "<div style='resize:both;overflow:hidden;"
            f"width:{_PHOTO_BOX_PX}px;height:{_PHOTO_BOX_PX}px;"
            f"min-width:{_PHOTO_BOX_MIN_PX}px;min-height:{_PHOTO_BOX_MIN_PX}px;"
            f"max-width:{_PHOTO_BOX_MAX_PX}px;max-height:{_PHOTO_BOX_MAX_PX}px;'>"
            f"<img src='{safe_href}' "
            "style='display:block;width:100%;height:100%;cursor:pointer;' alt='' "
            # One-click toggle between the initial and enlarged box size.
            f"onclick=\"var b=this.parentNode;"
            f"b.style.width=b.style.height="
            f"(b.offsetWidth<{_PHOTO_BOX_BIG_PX}?{_PHOTO_BOX_BIG_PX}:{_PHOTO_BOX_PX})+'px';\">"
            "</div>"
            "<div style='font-size:11px'>"
            "Click the image to enlarge/shrink; drag the corner to resize.</div>"
        )
        parts += [
            "    <Placemark>",
            f"      <name>#{escape(p.frame)}</name>",
            f"      <description><![CDATA[{cdata}]]></description>",
            "      <styleUrl>#Photo</styleUrl>",
            "      <Point>",
            "        <altitudeMode>clampToGround</altitudeMode>",
            f"        <coordinates>{p.lon},{p.lat},0</coordinates>",
            "      </Point>",
            "    </Placemark>",
        ]
    parts += ["  </Folder>", "</Folder>"]
    return parts


def _group_folder_kml(name: str, members: list[tuple[int, Video]]) -> list[str]:
    """A parent folder: a zoomed-out star (links to the first video) plus its video folders."""
    first_vi, first = members[0]
    lat, lon = _video_center(first)
    all_photos = [p for _, v in members for p in v.photos]
    label = escape(name)
    info = (
        f"<b>{label}</b><br>{len(members)} videos, {len(all_photos)} photos"
        f"<br><a href='#v{first_vi};flyto'>Zoom to first video</a>"
        f" ({escape(first.label.rsplit('/', 1)[-1])})"
    )
    parts = [
        "<Folder>",
        f"  <name>{label}</name>",
        "  <open>0</open>",
        *_indent(_look_at_kml(lat, lon), 2),
        "  <Placemark>",
        f"    <name>{label}</name>",
        f"    <description><![CDATA[{info}]]></description>",
        "    <styleUrl>#FolderStar</styleUrl>",
        *_indent(_look_at_kml(lat, lon), 4),
        *_indent(_region_kml(all_photos, 0, _STAR_MAX_LOD_PIXELS), 4),
        "    <Point>",
        "      <altitudeMode>clampToGround</altitudeMode>",
        f"      <coordinates>{lon},{lat},0</coordinates>",
        "    </Point>",
        "  </Placemark>",
    ]
    for vi, video in members:
        parts += _indent(_video_folder_kml(vi, video), 2)
    parts.append("</Folder>")
    return parts


def build_kml(project_name: str, videos: list[Video]) -> str:
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<kml xmlns="{_KML_NS}">',
        "  <Document>",
        f"    <name>{escape(project_name)}</name>",
        "    <open>1</open>",
        '    <Style id="Photo">',
        "      <IconStyle>",
        "        <Icon>",
        f"          <href>{_PHOTO_ICON}</href>",
        "          <scale>1.0</scale>",
        "        </Icon>",
        "      </IconStyle>",
        "    </Style>",
        '    <Style id="FolderStar">',
        "      <IconStyle>",
        f"        <color>{_STAR_COLOR}</color>",
        f"        <scale>{_STAR_SCALE}</scale>",
        "        <Icon>",
        f"          <href>{_STAR_ICON}</href>",
        "        </Icon>",
        "      </IconStyle>",
        "      <LabelStyle>",
        "        <scale>1.1</scale>",
        "      </LabelStyle>",
        "    </Style>",
    ]
    for i, color in enumerate(_TRACK_COLORS):
        parts += [
            f'    <Style id="track_{i}">',
            "      <LineStyle>",
            f"        <color>{color}</color>",
            f"        <width>{_TRACK_WIDTH}</width>",
            "      </LineStyle>",
            "    </Style>",
        ]

    # Group by parent folder, keeping first-seen order; top-level videos stay ungrouped.
    groups: dict[str, list[tuple[int, Video]]] = {}
    for vi, video in enumerate(videos, start=1):
        parent = video.label.rsplit("/", 1)[0] if "/" in video.label else ""
        groups.setdefault(parent, []).append((vi, video))

    for parent, members in groups.items():
        if parent:
            parts += _indent(_group_folder_kml(parent, members), 4)
        else:
            for vi, video in members:
                parts += _indent(_video_folder_kml(vi, video), 4)

    parts += ["  </Document>", "</kml>"]
    return "\n".join(parts) + "\n"


def _normalize_path(s: str) -> str:
    """On Linux/WSL, map a Windows path (``C:\\a\\b``, ``C:/a/b``, ``mnt:C:\\a``) to ``/mnt/c/a/b``."""
    if sys.platform == "win32":
        return s
    m = re.match(r"^(?:/?mnt:)?([A-Za-z]):[\\/]*(.*)$", s.strip())
    if not m:
        return s
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{m.group(1).lower()}/{rest}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Copy each video's latest Results_<date> folder to deliverables/<project>/ "
        "and write a zoom-aware <project>.kml (track lines zoomed out, photo pins zoomed in)."
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--project",
        help="Project folder: name under --source-parent (e.g. 2026-10-4Chico) or a path.",
    )
    target.add_argument(
        "--project-folder",
        help="Any folder to build the KML in (path, absolute or relative to the current "
        "directory); use with --update-kml.",
    )
    parser.add_argument(
        "--source-parent",
        type=Path,
        default=Path("outputimages"),
        help="Parent of the project folder (default: outputimages).",
    )
    parser.add_argument(
        "--deliverables-parent",
        type=Path,
        default=Path("deliverables"),
        help="Parent for deliverables/<project>/ (default: deliverables).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove an existing non-empty deliverables/<project>/ before copying.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned copies and counts; do not write files.",
    )
    parser.add_argument(
        "--update-kml",
        action="store_true",
        help="Do not copy; rebuild <project>.kml by scanning deliverables/<project>/ itself "
        "(use after renaming subfolders there).",
    )
    args = parser.parse_args(argv)
    if args.project_folder and not args.update_kml:
        parser.error("--project-folder requires --update-kml")

    if args.update_kml:
        if args.project_folder:
            dest = Path(_normalize_path(args.project_folder)).expanduser().resolve()
        else:
            dest = (args.deliverables_parent / Path(args.project).name).resolve()
        if not dest.is_dir():
            print(f"Project folder not found: {dest}", file=sys.stderr)
            return 1
        # Scan the delivered copy so renamed subfolders flow into the KML labels and hrefs.
        source = dest
    else:
        source, tried = _resolve_source_site(args.project, args.source_parent.resolve())
        if source is None:
            print("Project folder not found. Tried:\n  " + "\n  ".join(tried), file=sys.stderr)
            return 1
        dest = (args.deliverables_parent / source.name).resolve()
    kml_path = dest / f"{dest.name}.kml"

    videos, warnings = collect_videos(source)
    for msg in warnings:
        print(msg, file=sys.stderr)
    if not videos:
        print(f"No geotagged Results images found under {source}", file=sys.stderr)
        return 1

    n_photos = sum(len(v.photos) for v in videos)
    print(f"Project: {source}", file=sys.stderr)
    print(f"Destination: {dest}", file=sys.stderr)
    print(f"Videos: {len(videos)}  Photos: {n_photos}", file=sys.stderr)

    if args.dry_run:
        for v in videos:
            rel = v.results_dir.relative_to(source)
            if args.update_kml:
                print(f"  {v.label}: {len(v.photos)} photos  ({rel}/)")
            else:
                print(f"  {v.label}: {len(v.photos)} photos  copy {rel}/ -> {dest / rel}/")
        print(f"  KML -> {kml_path}")
        return 0

    if not args.update_kml:
        if dest.exists() and any(dest.iterdir()):
            if not args.force:
                print(f"Destination is not empty: {dest}\nUse --force to replace.", file=sys.stderr)
                return 1
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        for v in videos:
            target = dest / v.results_dir.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            # _deleted/ holds frames removed in the review app; they are not part of the delivery
            shutil.copytree(v.results_dir, target, ignore=shutil.ignore_patterns("_deleted"))
            print(f"Copied {v.label} ({v.results_dir.name})", file=sys.stderr)

    kml_path.write_text(build_kml(dest.name, videos), encoding="utf-8")
    print(f"Wrote {kml_path}", file=sys.stderr)

    missing = verify_kml_image_hrefs(kml_path, dest)
    if missing:
        print(f"KML href check failed; {len(missing)} missing images, e.g.:", file=sys.stderr)
        for m in missing[:10]:
            print(f"  {m}", file=sys.stderr)
        return 1
    print("KML image hrefs OK.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
