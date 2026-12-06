"""
calibrate_checkerboard.py

Build an oblique -> top-down homography from one or more identical printed
checkerboards visible in a road video, and write it out in the same
pts1/pts2/roi_list format that image_pro_sh_v3.py consumes.

Standalone: this script does NOT import or modify calibrate3.py or
image_pro_sh_v3.py.  It just mirrors their calibration_para.txt convention so
its output is a drop-in replacement.

Why multiple boards: a homography has 8 DOF. A single small board only
constrains it locally, so the top-down warp "fans out" a short distance away
(see the module's git history / prior calibration runs for a picture of
this). Placing NUM_BOARDS identical boards side by side, spaced BOARD_GAP_FT
apart, gives the fit a wide baseline -- much closer to the accuracy of a
large physical ground target, while keeping detection automatic.

Workflow
  0. A tkinter dialog prompts for the calibration/comparison video paths, the
     project folder, the number of checkerboards (2 side by side, or 4 laid
     out 2x2), and the road width in pixels (e.g. 1200 px == 12 ft),
     pre-filled from this file's CONFIG block as defaults -- edit CONFIG only
     to change those defaults, not to set them per run.
  1. Grab a frame from Cali_VIDEO_PATH (fixed FRAME_INDEX, or auto-scan the whole
     clip for the frame with the best board detections).
  2. Auto-detect up to NUM_BOARDS instances of CHECKERBOARD_INNER in that
     frame (find one, mask it out, look for the next), then canonicalize
     each board's row/col orientation to on-screen top/left so all boards
     agree on which physical corner is which, and order them left to right.
  3. Optional GUI to refine:
        drag any board's 4 outer corners  - manual correction
        r  re-run auto detection
        t  rotate the whole assembly's orientation 90 deg ("forward")
        g  toggle the detected-corner overlay
        s  save and exit
        q / ESC  quit without saving
     If a board fails to auto-detect, the GUI prompts you to click its 4
     outer corners (order: TL, TR, BR, BL as seen looking straight down).
  4. Fit one homography mapping the ground plane into a metric top-down
     canvas at PIXELS_PER_FOOT:
        - all boards' inner corners, pooled, via RANSAC when untouched
        - all boards' 4 outer corners, pooled, when any were adjusted/clicked
  5. Write, into the video's own folder:
        <stem>_checkerboard_H.npy        3x3 matrix
        <stem>_checkerboard_H.json       matrix + metadata + reproj error
        <stem>_topdown_preview.jpg       warped frame
        <stem>_overlay_preview.jpg       oblique frame with corners drawn
        calibration_para.txt             pts1 / pts2 / roi_list entry
                                         (prepended, like calibrate3.py)
     ...and also prepends the same entry into
        outputimages/<project_folder>/calibration_para.txt, the folder
        image_pro_sh_v3.py actually reads it from.

Limitations
  - If the board(s) cover only a small part of the frame the homography is
    accurate near them but degrades fast with distance, and the top-down
    warp becomes unusable for wide-area road rectification (image_pro_sh_v3
    strips). The script prints the combined span and warns when it is small.
  - BOARD_GAP_FT / BOARD_ROW_GAP_FT are real physical distances. They are
    only used when some board fails to auto-detect; otherwise each board's
    offset is measured from the detections (see estimate_board_offsets).
  - Assumes all boards lie flat on the pavement, in the same orientation
    (not rotated relative to each other), laid out per BOARD_LAYOUTS: 2
    boards side by side, or 4 as two rows of two.  Boards may touch: touching neighbours are separated during
    detection by painting thin strips along found boards' extended edges.
  - Small corner errors are amplified by extrapolation.  Watch the printed
    reprojection error; re-shoot or nudge the corners if it is large.
  - No GoPro fisheye undistortion (same as calibrate3.py); the homography
    only absorbs mild lens distortion near the boards.
  - The GUI relies on OpenCV mapping mouse coordinates back to image pixels
    for a WINDOW_NORMAL window (same assumption calibrate3.py makes).
"""

import os
import cv2
import json
import datetime
import numpy as np
import tkinter as tk
from collections import deque
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------------------------------
# CONFIG  --  edit these
# ---------------------------------------------------------------------------
# VIDEO_PATH = "data/2026Caltrans/SR299/GX010371.MP4"   # 1 small board (6in)
# VIDEO_PATH = "data/2026-9-17Chico/GX010287.MP4"       # 1 big board (36x48in)
# Cali_VIDEO_PATH = "data/2026-9-27Chico/GX010302.MP4"       # 4 big boards, 2x2
Cali_VIDEO_PATH = "data/2026-9-18Chico/GX010381.MP4"         # 2 big boards (36x48in)
Comparison_Video_PATH = "data/2026-9-18Chico/GX010383.MP4"
                                   # optional: "" or None disables it. When set,
                                   # the GUI opens a 3rd window showing this
                                   # video's middle frame warped top-down with
                                   # the calibration video's fitted H (updates
                                   # live as you adjust corners). e = step this
                                   # video's frame forward, d = step backward.
OUTPUT_DIR = None            # None -> same folder as Cali_VIDEO_PATH
PROJECT_FOLDER = None        # None -> basename of Cali_VIDEO_PATH's folder.
                             # calibration_para.txt is also copied into
                             # outputimages/<PROJECT_FOLDER>/ (the folder
                             # image_pro_sh_v3.py reads it from) once set.
FRAME_INDEX = None           # None -> auto-scan the clip; or an int frame number
SCAN_STEP = 2               # auto-scan stride in frames
SCAN_MAX_FRAMES = 16        # auto-scan only the first N frames (16 -> frames 0-15); None -> whole clip
SCAN_SCALE = 0.5            # auto-scan detects on frames resized by this factor
                            # (much faster on 4K), then refines the chosen
                            # frame's corners at full resolution; 1.0 -> off
SCAN_MAX_HITS = 12         # stop scanning once this many frames show all boards
SCAN_NEIGHBOR_TRIES = 5    # if no scanned frame shows all boards, re-search
                           # this many best partial-hit frames at full
                           # resolution in crops beside the found boards
                           # (slow on 4K: ~10 s per frame)
NEIGHBOR_ROI_PAD = 1.3     # neighbour crop = predicted board slot scaled by this
SCAN_WORKERS = None        # threads running checkerboard detection in
                           # parallel (cv2 releases the GIL, so threads scale);
                           # None -> min(CPU cores, 16). Each in-flight scan
                           # frame holds one decoded frame (~25 MB at 4K).
PARTIAL_MIN_CONTRAST = 0.3 # an extrapolated missing row/column must show at
                           # least this fraction of the detected corners'
                           # checker contrast (glare lowers it, asphalt kills it)

# interior corners of ONE checkerboard = (squares_across - 1, squares_down - 1).
# GX010287/288.MP4's boards are 36in x 48in with 4in squares (9 x 12 squares)
# -> (8, 11) inner corners.  GX010371.MP4's small board is 8 x 8 squares -> (7, 7).
CHECKERBOARD_INNER = (8, 11)
# extra grid sizes tried only if CHECKERBOARD_INNER does not detect at all
CHECKERBOARD_FALLBACKS = [(11, 8), (7, 7), (8, 8), (9, 9), (6, 6), (7, 6), (6, 7)]

SQUARE_EDGE = 4.0                    # physical edge length of ONE checker square
SQUARE_EDGE_UNIT = "in"             # "in" | "mm" | "cm" | "ft" | "m"

# how many identical boards are laid out in the video -- chosen per run in
# the startup dialog (2 or 4); this is only the dialog's default.
NUM_BOARDS = 2
# (rows, cols) layout, as seen from the camera, for each board count:
# 2 = side by side, 4 = two rows of two. Any other count -> one row.
BOARD_LAYOUTS = {2: (1, 2), 4: (2, 2)}
BOARD_GAP_FT = 0.0                 # edge-to-edge gap between adjacent boards
                                   # within a row (0 = touching).
BOARD_ROW_GAP_FT = 0.4             # edge-to-edge gap between rows.
                                   # Both gaps are only a fallback: when every
                                   # board auto-detects, the actual offsets are
                                   # measured from the detections instead.

PIXELS_PER_FOOT = 100.0             # top-down scale (1200 px ~= 12 ft, as image_pro_sh_v3)
CANVAS_WIDTH_FT = 24.0             # ground width the top-down canvas spans
CANVAS_LENGTH_FT = 40.0           # ground length (drive direction) it spans
BOARD_BOTTOM_OFFSET_FT = 8.0      # gap from the board assembly's near edge to canvas bottom

BOARD_ROTATION = 0                 # 0 / 90 / 180 / 270 - fix which way is "forward"
ROI_TOP = 100                     # written as roi_list[1]

# calibration_para.txt is consumed by image_pro_sh_v3.py, whose
# perspective_to_topdown() sizes its output as 6 x (pts2 edge) and then crops
# with roi_list -- math tuned to calibrate3.py's ~600 px destination square
# standing in for a large ground target.  Feeding the checkerboard quad
# straight in would not match that convention, so the entry is built from a
# virtual ground square instead: a square on the pavement, centred on the
# board assembly, projected back through the fitted homography.  If the
# board(s) are small relative to the frame, extrapolating far out is
# inaccurate -- the square is shrunk from PARA_SQUARE_FT_MAX down to the
# largest size whose corners still land inside the frame (>= PARA_SQUARE_FT_MIN).
PARA_SQUARE_FT_MAX = 12.0
PARA_SQUARE_FT_MIN = 2.0
ROAD_WIDTH_PX = 1200              # road width in pts2/roi_list space, e.g.
                                  # 1200 px == 12 ft (matches calibrate3.py's
                                  # roi_list width). The virtual ground
                                  # square build_para() writes into pts2 is
                                  # half of this, matching calibrate3.py's
                                  # w=600. Overridable via the startup GUI.

USE_GUI = True                     # False -> headless auto-detect + save
# None, or a list of exactly NUM_BOARDS entries (row-major over the board layout), each either
# None (use auto-detection for that board) or [[x,y],[x,y],[x,y],[x,y]] outer
# corners in oblique px (order TL, TR, BR, BL) to override it.
MANUAL_CORNERS = None

GUI_MAIN_W, GUI_MAIN_H = 960, 540   # initial size of the main calibration window
GUI_PREVIEW_H = 900                 # initial size of the top-down/comparison
                                    # preview windows (width = half of this)

# clicking in the comparison top-down window drops a lane-check rectangle,
# anchored at the click as its bottom-right corner, ROAD_WIDTH_PX wide (the
# same input road width used for roi_list -- see ROAD_WIDTH_PX above); its
# height grows upward from ROI_CLICK_HEIGHT_MIN_FT toward
# ROI_CLICK_HEIGHT_MAX_FT, as far as the canvas above the click allows.
ROI_CLICK_HEIGHT_MIN_FT = 12.0
ROI_CLICK_HEIGHT_MAX_FT = 24.0
# ---------------------------------------------------------------------------

UNIT_TO_FEET = {
    "in": 1.0 / 12.0,
    "mm": 1.0 / 304.8,
    "cm": 1.0 / 30.48,
    "ft": 1.0,
    "m": 3.2808398950131235,
}

CORNER_LABELS = ["TL", "TR", "BR", "BL"]


def to_feet(value, unit):
    if unit not in UNIT_TO_FEET:
        raise ValueError(f"SQUARE_EDGE_UNIT must be one of {list(UNIT_TO_FEET)}")
    return value * UNIT_TO_FEET[unit]


def canvas_size():
    return (int(round(CANVAS_WIDTH_FT * PIXELS_PER_FOOT)),
            int(round(CANVAS_LENGTH_FT * PIXELS_PER_FOOT)))


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------
def image_grid(corners, pattern):
    cols, rows = pattern
    return corners.reshape(rows, cols, 2)


def outer(grid2d):
    """4 outer corners of a (rows, cols, 2) grid: TL, TR, BR, BL."""
    return np.array([grid2d[0, 0], grid2d[0, -1], grid2d[-1, -1], grid2d[-1, 0]],
                    dtype=np.float32)


def screen_labels(handles):
    """TL/TR/BR/BL by actual on-screen position, for display only.

    cv2's checkerboard corner order does not start at a human "top-left"
    corner, so labeling the 4 outer handles by their fixed array order (as
    outer() returns them) can put "TL" on whichever corner happens to be
    bottom-right on screen. The homography itself is unaffected either way
    (both sides of the correspondence use the same array order) -- this is
    purely so on-screen text matches what a person sees when adjusting
    corners by hand.
    """
    h = np.asarray(handles, dtype=np.float32)
    cx, cy = h[:, 0].mean(), h[:, 1].mean()
    return [("T" if y < cy else "B") + ("L" if x < cx else "R") for x, y in h]


def assembly_extremal_corners(handles_list, obj_grids):
    """The whole multi-board assembly's own 4 outer corners, so a
    multi-board calibration can be hand-adjusted as a single rectangle
    instead of one quad per board. Works for any board layout (a row,
    2x2, ...): the corners are picked in object (top-down) space, where the
    assembly is a clean rectangle -- the (board, corner) pairs minimising /
    maximising x+y and x-y over every board's outer() points -- then
    labelled TL/TR/BR/BL by their actual on-screen position
    (screen_labels()), since outer()'s array order isn't reliably TL-first.
    Returns {"TL": (board_idx, corner_idx), ...}; boards whose handles are
    still None (not yet detected/clicked) are skipped, so the map can have
    fewer than 4 entries while clicking is in progress.

    Reduces to the single board's own 4 corners when there is only one.
    """
    cand = [(bi, ci, p) for bi, g in enumerate(obj_grids) if handles_list[bi] is not None
            for ci, p in enumerate(outer(g))]
    if not cand:
        return {}
    picks = [min(cand, key=lambda t: t[2][0] + t[2][1]),    # TL in object space
             max(cand, key=lambda t: t[2][0] - t[2][1]),    # TR
             max(cand, key=lambda t: t[2][0] + t[2][1]),    # BR
             min(cand, key=lambda t: t[2][0] - t[2][1])]    # BL
    keys = [(bi, ci) for bi, ci, _ in picks]
    if len(set(keys)) < 4:
        return {}
    labels = screen_labels([handles_list[bi][ci] for bi, ci in keys])
    if len(set(labels)) < 4:        # extreme perspective/rotation: keep object order
        labels = list(CORNER_LABELS)
    return dict(zip(labels, keys))


def canonicalize_grid(grid2d):
    """Flip a (rows, cols, 2) grid to a canonical direction per axis,
    independent of cv2's arbitrary starting corner: whichever of the two
    grid axes runs more horizontally on screen is flipped to point right,
    and whichever runs more vertically is flipped to point down.

    This does NOT assume "row" is the vertical axis and "col" the horizontal
    one -- for a non-square board that assumption breaks depending on how
    the board happens to be oriented relative to the camera (e.g. its long
    side can run left-right, putting its *short* axis near-vertical, as with
    the 36x48in boards). Testing each axis's own direction instead is what
    lets multiple boards' local axes agree with each other, so pooling their
    points into one homography fit is geometrically consistent -- unlike
    screen_labels() this DOES affect correctness for multi-board fits, not
    just the displayed text.
    """
    axis0 = grid2d[-1, :, :].mean(axis=0) - grid2d[0, :, :].mean(axis=0)
    axis1 = grid2d[:, -1, :].mean(axis=0) - grid2d[:, 0, :].mean(axis=0)

    def flip_needed(vec):
        return vec[0] < 0 if abs(vec[0]) >= abs(vec[1]) else vec[1] < 0

    if flip_needed(axis0):
        grid2d = grid2d[::-1, :, :]
    if flip_needed(axis1):
        grid2d = grid2d[:, ::-1, :]
    return grid2d


def quad_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def paper_quad(grid2d, k=1.1):
    """The physical board outline around a (rows, cols, 2) inner-corner grid:
    each outer inner-corner pushed ~k squares outward along both grid axes
    (the printed board extends one square past its outermost inner corners).
    Returned in outer()'s TL, TR, BR, BL array order."""
    g = np.asarray(grid2d, dtype=np.float32)

    def push(p, along_row, along_col):
        return p + k * ((p - along_row) + (p - along_col))

    return np.float32([push(g[0, 0], g[1, 0], g[0, 1]),
                       push(g[0, -1], g[1, -1], g[0, -2]),
                       push(g[-1, -1], g[-2, -1], g[-1, -2]),
                       push(g[-1, 0], g[-2, 0], g[-1, 1])])


def paint_seam_strips(work, grids):
    """Paint thin white lines along every found board's 4 paper edges,
    extended across the whole frame. Boards laid touching each other (e.g.
    two per row) merge into one continuous checker pattern that
    findChessboardCorners rejects; when the boards sit in a grid, their
    seams line up with already-found boards' edges, so these strips cut the
    merged pattern back into separate boards."""
    reach = float(sum(work.shape[:2]))
    for g in grids:
        q = paper_quad(g)
        pitch = float(np.linalg.norm(g[0, 1] - g[0, 0]) + np.linalg.norm(g[1, 0] - g[0, 0])) / 2
        width = max(6, int(round(0.15 * pitch)))
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            d = q[b] - q[a]
            d = d / (np.linalg.norm(d) + 1e-9)
            p0 = np.int32(np.round(q[a] - d * reach))
            p1 = np.int32(np.round(q[a] + d * reach))
            cv2.line(work, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 255, width)


def _find_boards(gray, pattern, max_boards, subpix):
    """Find up to max_boards instances of `pattern` in one frame: locate one,
    paint over its paper outline so it can't match again, repeat. If that
    stalls short of max_boards, paint seam strips (paint_seam_strips) along
    the boards found so far and keep going -- that separates boards laid
    touching each other. Returns a list of raw (N,2) float32 corner arrays in
    detection order (not yet canonicalized or sorted)."""
    work = gray.copy()
    found = []
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    for use_strips in (False, True):
        if use_strips:
            if not found or len(found) >= max_boards:
                break
            paint_seam_strips(work, [image_grid(c, pattern) for c in found])
        while len(found) < max_boards:
            ok, c = cv2.findChessboardCorners(
                work, pattern,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
            )
            if not ok:
                break
            c = c.reshape(-1, 1, 2).astype(np.float32)
            if subpix:
                c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), term)
            c = c.reshape(-1, 2)
            found.append(c)
            # so the next search skips this board
            cv2.fillPoly(work, [np.int32(np.round(paper_quad(image_grid(c, pattern))))], 255)
    return found


def find_boards_quick(gray, pattern, max_boards):
    """No sub-pixel refinement -- used while scanning many frames."""
    return _find_boards(gray, pattern, max_boards, subpix=False)


def find_boards_accurate(gray, pattern, max_boards):
    """Sub-pixel refined -- used once, on the chosen frame. Falls back to
    find_neighbor_boards for boards the whole-frame search missed."""
    found = _find_boards(gray, pattern, max_boards, subpix=True)
    if found and len(found) < max_boards:
        n = len(found)
        found = find_neighbor_boards(gray, found, pattern, max_boards)
        if len(found) > n:
            found = found[:n] + refine_corners(gray, found[n:])
    return found


def find_boards_scaled(gray, pattern, max_boards, scale):
    """find_boards_quick on a copy of `gray` resized by `scale`, with the
    corners mapped back to full-resolution pixel coordinates (unrefined)."""
    if scale >= 1.0:
        return find_boards_quick(gray, pattern, max_boards)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # pixel centers: full = (small + 0.5) / scale - 0.5
    return [((c + 0.5) / scale - 0.5).astype(np.float32)
            for c in find_boards_quick(small, pattern, max_boards)]


_DETECT_POOL = None


def scan_workers():
    return max(1, int(SCAN_WORKERS or min(os.cpu_count() or 1, 16)))


def detect_pool():
    """Shared thread pool for checkerboard searches. Only leaf tasks (single
    detector calls) are submitted to it -- never a task that itself waits
    on the pool -- so it can't deadlock."""
    global _DETECT_POOL
    if _DETECT_POOL is None:
        _DETECT_POOL = ThreadPoolExecutor(max_workers=scan_workers())
    return _DETECT_POOL


def _index_grid(cols, rows):
    """(rows*cols, 2) float32 (j, i) grid-index coords in cv2's corner order."""
    return np.float32([[j, i] for i in range(rows) for j in range(cols)])


def _corner_contrast(gray_blur, H_idx, pts_idx):
    """Mean checker-corner contrast at grid-index points: at a real inner
    corner the two diagonal pairs of quarter-square samples have opposite
    brightness, so |(a + c) - (b + d)| / 2 is large; off the paper it isn't."""
    pts = np.asarray(pts_idx, dtype=np.float32).reshape(-1, 2)
    d = np.float32([[-.3, -.3], [.3, -.3], [.3, .3], [-.3, .3]])
    q = (pts[:, None, :] + d[None]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(q, H_idx).reshape(-1, 1, 2)
    v = cv2.remap(gray_blur, p[..., 0], p[..., 1], cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE).reshape(-1, 4)
    return float(np.mean(np.abs((v[:, 0] + v[:, 2]) - (v[:, 1] + v[:, 3])) / 2))


def _complete_partial(gray, c, sub_pat, pattern):
    """Grow a detection of sub_pat -- `pattern` one column or one row short,
    as happens when glare washes out the board's last line of squares --
    back to the full pattern by extrapolating the missing line through the
    partial grid's own homography. The line is tried on both sides and
    kept on the side that actually shows checker corners; None if neither
    does (e.g. the partial grid is really the full board of a smaller
    pattern). Returns (N,2) float32 corners in `pattern`'s cv2 order."""
    cols, rows = pattern
    scols, srows = sub_pat
    sub_idx = _index_grid(scols, srows)
    H_idx, _ = cv2.findHomography(sub_idx, np.float32(c).reshape(-1, 2), 0)
    if H_idx is None:
        return None
    gb = cv2.GaussianBlur(gray, (0, 0), 2).astype(np.float32)
    ref = _corner_contrast(gb, H_idx, sub_idx)
    if scols == cols - 1:
        cands = [(np.array([1, 0]), [(-1, i) for i in range(rows)]),
                 (np.array([0, 0]), [(scols, i) for i in range(rows)])]
    else:
        cands = [(np.array([0, 1]), [(j, -1) for j in range(cols)]),
                 (np.array([0, 0]), [(j, srows) for j in range(cols)])]
    score, shift = max((_corner_contrast(gb, H_idx, line), shift) for shift, line in cands)
    if score < PARTIAL_MIN_CONTRAST * ref:
        return None
    full_idx = _index_grid(cols, rows) - shift.astype(np.float32)   # in sub coords
    out = cv2.perspectiveTransform(full_idx.reshape(-1, 1, 2), H_idx).reshape(-1, 2)
    known = ((full_idx[:, 0] >= 0) & (full_idx[:, 0] < scols)
             & (full_idx[:, 1] >= 0) & (full_idx[:, 1] < srows))
    out[known] = np.float32(c).reshape(-1, 2)     # keep detected corners exactly
    return out.astype(np.float32)


def _neighbor_rois(corners, pattern, frame_shape):
    """Crop windows around the 4 board-sized slots next to a found board,
    from its own grid-index homography, padded so an unknown gap still
    fits. Slots that project behind the camera / past the horizon are
    skipped."""
    cols, rows = pattern
    H_idx, _ = cv2.findHomography(_index_grid(cols, rows), np.float32(corners), 0)
    if H_idx is None:
        return []
    fh, fw = frame_shape[:2]
    out = []
    for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        sx, sy = dj * (cols + 1), di * (rows + 1)
        q = np.float32([[-1.5 + sx, -1.5 + sy], [cols + .5 + sx, -1.5 + sy],
                        [cols + .5 + sx, rows + .5 + sy], [-1.5 + sx, rows + .5 + sy]])
        ctr = q.mean(axis=0)
        q = (q - ctr) * NEIGHBOR_ROI_PAD + ctr
        w = (H_idx[2, :2] @ q.T) + H_idx[2, 2]
        if np.any(w <= 0):
            continue
        p = cv2.perspectiveTransform(q.reshape(-1, 1, 2), H_idx).reshape(-1, 2)
        x0, y0 = np.floor(np.maximum(p.min(axis=0), 0)).astype(int)
        x1, y1 = np.ceil(np.minimum(p.max(axis=0), [fw, fh])).astype(int)
        if x1 - x0 >= 64 and y1 - y0 >= 64:
            out.append((x0, y0, x1, y1))
    return out


def find_neighbor_boards(gray, found, pattern, max_boards):
    """Look for boards the whole-frame search missed in crop windows next to
    the boards already found (_neighbor_rois), first as the full pattern,
    then one column / row short (_complete_partial). findChessboardCorners
    sizes its adaptive threshold from the image dimensions, so a board it
    rejects in the full frame -- e.g. one half washed out by glare -- is
    often found in a board-sized crop. Searches a copy of `gray` with only
    the found boards' paper masked (not seam strips, which can run straight
    across a neighbour). Returns `found` plus any new (N,2) corner arrays,
    unrefined."""
    cols, rows = pattern
    found = list(found)
    work = gray.copy()
    for c in found:
        cv2.fillPoly(work, [np.int32(np.round(paper_quad(image_grid(c, pattern))))], 255)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    subs = (pattern, (cols - 1, rows), (cols, rows - 1))

    def search(snap, roi, sub):
        x0, y0, x1, y1 = roi
        ok, c = cv2.findChessboardCorners(snap[y0:y1, x0:x1], sub, flags=flags)
        return c.reshape(-1, 2) + np.float32([x0, y0]) if ok else None

    def overlaps_found(c):
        ctr = tuple(float(v) for v in np.float32(c).reshape(-1, 2).mean(axis=0))
        return any(cv2.pointPolygonTest(paper_quad(image_grid(f, pattern)), ctr, False) >= 0
                   for f in found)

    k = 0
    while k < len(found) and len(found) < max_boards:
        # every (crop window, grid size) search around board k runs at once,
        # on a snapshot so masking accepted boards can't race the workers;
        # results are then taken in priority order (window order, full
        # pattern before partial ones), one board per window at most
        snap = work.copy()
        jobs = [(roi, sub) for roi in _neighbor_rois(found[k], pattern, gray.shape)
                for sub in subs]
        futs = [detect_pool().submit(search, snap, roi, sub) for roi, sub in jobs]
        done_rois = set()
        for (roi, sub), fut in zip(jobs, futs):
            c = fut.result()
            if c is None or roi in done_rois or len(found) >= max_boards or overlaps_found(c):
                continue
            if sub != pattern:
                c = _complete_partial(gray, c, sub, pattern)
                if c is None:
                    continue
                print(f"    board recovered from a partial {sub[0]}x{sub[1]} "
                      f"grid (+1 extrapolated {'column' if sub[0] < cols else 'row'})")
            found.append(c)
            done_rois.add(roi)
            cv2.fillPoly(work, [np.int32(np.round(paper_quad(image_grid(c, pattern))))], 255)
        k += 1
    return found


def refine_corners(gray, raw_corner_list):
    """Sub-pixel refine already-located corners on the full-resolution frame."""
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return [cv2.cornerSubPix(gray, c.reshape(-1, 1, 2).astype(np.float32),
                             (11, 11), (-1, -1), term).reshape(-1, 2)
            for c in raw_corner_list]


def detect_all_boards(raw_corner_list, pattern):
    """Turn raw per-board corner arrays into canonicalized (rows,cols,2)
    grids, ordered row-major as laid out on the ground: farthest row first
    (top of screen), each row left to right -- the same order
    default_board_offsets() places boards in. Rows are found from each
    board's offset in the first board's own metric frame, so perspective
    (far rows look narrower and shifted) doesn't scramble the order."""
    grids = [canonicalize_grid(image_grid(c, pattern)) for c in raw_corner_list]
    if len(grids) < 2:
        return grids
    width_axis = detect_width_axis(grids[0])
    offs = reference_offsets(pattern, grids, width_axis)
    y_span = float(local_board_grid(pattern, width_axis)[..., 1].max())
    by_y = sorted(range(len(grids)), key=lambda i: offs[i][1])
    rows, row_y = [], None
    for i in by_y:
        if row_y is None or offs[i][1] - row_y > 0.5 * y_span:
            rows.append([])
            row_y = offs[i][1]
        rows[-1].append(i)
    order = [i for row in rows for i in sorted(row, key=lambda j: offs[j][0])]
    return [grids[i] for i in order]


def scan_video(cap, pattern, step):
    """Return (idx, frame_bgr, raw_corners_list) for the best frame, or None.

    Prefers a frame where all NUM_BOARDS boards are found (largest combined
    quad area among those); falls back to the frame with the most boards
    found if none show them all. Stops scanning early once SCAN_MAX_HITS
    full hits are seen.
    """
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if SCAN_MAX_FRAMES is not None:
        n = min(n, int(SCAN_MAX_FRAMES))
    best_full, full_hits = None, 0
    partials = []    # (n_boards, area, idx, frame, raw), best SCAN_NEIGHBOR_TRIES kept

    def consume(idx, frame, raw):
        """Fold one frame's detections into the running best; True = stop."""
        nonlocal best_full, full_hits
        if not raw:
            return False
        area = sum(quad_area(outer(image_grid(c, pattern))) for c in raw)
        if len(raw) >= NUM_BOARDS:
            if best_full is None or area > best_full[0]:
                best_full = (area, idx, frame, raw)
            full_hits += 1
            print(f"    frame {idx}: {len(raw)}/{NUM_BOARDS} board(s) "
                  f"(area {area:,.0f})")
            return full_hits >= SCAN_MAX_HITS
        partials.append((len(raw), area, idx, frame, raw))
        partials.sort(key=lambda t: (t[0], t[1]), reverse=True)
        del partials[max(1, SCAN_NEIGHBOR_TRIES):]
        return False

    # read sequentially from frame 0 (cheaper than seeking) and only decode
    # the frames that are scanned; detection runs on worker threads while
    # the next frames decode. Results are consumed in frame order, so the
    # outcome (and the SCAN_MAX_HITS early stop) matches a serial scan.
    in_flight = deque()
    stop = False
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for idx in range(n):
        if idx % max(1, step):
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        in_flight.append((idx, frame, detect_pool().submit(
            find_boards_scaled, gray, pattern, NUM_BOARDS, SCAN_SCALE)))
        if len(in_flight) >= scan_workers():
            i, f, fut = in_flight.popleft()
            if consume(i, f, fut.result()):
                stop = True
                break
    while in_flight and not stop:
        i, f, fut = in_flight.popleft()
        stop = consume(i, f, fut.result())
    for _, _, fut in in_flight:
        fut.cancel()
    if best_full is not None:
        return best_full[1], best_full[2], best_full[3]
    if not partials:
        return None
    chosen = partials[0]
    print(f"  no scanned frame showed all {NUM_BOARDS} board(s); searching "
          f"beside the found board(s) at full resolution ...")
    for n, area, idx, frame, raw in partials[:SCAN_NEIGHBOR_TRIES]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        raw = find_neighbor_boards(gray, raw, pattern, NUM_BOARDS)
        print(f"    frame {idx}: {len(raw)}/{NUM_BOARDS} board(s)")
        if len(raw) > chosen[0]:
            chosen = (len(raw), area, idx, frame, raw)
        if len(raw) >= NUM_BOARDS:
            break
    if chosen[0] < NUM_BOARDS:
        print(f"  no frame showed all {NUM_BOARDS} board(s); using the best "
              f"partial hit ({chosen[0]} board(s) at frame {chosen[2]}).")
    return chosen[2], chosen[3], chosen[4]


def read_frame(cap, idx, video_path=None):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"could not read frame {idx} of {video_path or Cali_VIDEO_PATH}")
    return frame


def warn_board_span(handles_list, frame_shape):
    """Print how much of the frame the board(s) cover and warn if small."""
    fh, fw = frame_shape[:2]
    h = np.concatenate([np.asarray(x, dtype=np.float32) for x in handles_list], axis=0)
    span_w = (h[:, 0].max() - h[:, 0].min()) / fw
    span_h = (h[:, 1].max() - h[:, 1].min()) / fh
    print(f"  board(s) span {span_w * 100:.0f}% of frame width, "
          f"{span_h * 100:.0f}% of height")
    if span_w < 0.35:
        print("  [warn] the checkerboard(s) cover a small part of the frame.")
        print("         The homography will be accurate near them but degrade")
        print("         fast with distance - the top-down view fans out and is")
        print("         not usable for wide-area road rectification. Use a")
        print("         physically larger board, or more of them spread wider.")


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def rotate_points(pts, degrees):
    """Rotate an (..., 2) array of points by `degrees` about their own
    centroid. Used instead of np.rot90 so it works for any point layout
    (single board, multiple boards side by side, any pattern shape) with no
    "needs a square grid" special case."""
    theta = np.deg2rad(degrees)
    ct, st = np.cos(theta), np.sin(theta)
    R = np.array([[ct, -st], [st, ct]], dtype=np.float64)
    flat = pts.reshape(-1, 2).astype(np.float64)
    c = flat.mean(axis=0)
    out = (flat - c) @ R.T + c
    return out.reshape(pts.shape).astype(np.float32)


def detect_width_axis(grid2d):
    """Return 0 if a canonicalized grid's array axis 0 (its "row" count) is
    the one running more horizontally on screen, else 1.

    Which physical board dimension ends up horizontal depends on how the
    board happens to be laid on the ground relative to the camera -- not on
    the order CHECKERBOARD_INNER's (cols, rows) were given in -- so this has
    to be read off the actual detection rather than assumed. It decides
    which array axis local_board_grid()/object_grids() spread multiple
    boards along (BOARD_GAP_FT apart) so the assembly's board-to-board
    offsets land in the same real-world direction the boards are actually
    spread in the image.
    """
    axis0 = grid2d[-1, :, :].mean(axis=0) - grid2d[0, :, :].mean(axis=0)
    axis1 = grid2d[:, -1, :].mean(axis=0) - grid2d[:, 0, :].mean(axis=0)
    return 0 if abs(axis0[0]) > abs(axis1[0]) else 1


def local_board_grid(pattern, width_axis):
    """One board's ideal inner-corner grid in local pitch-spaced px units,
    (rows, cols, 2), origin at its own corner index (0, 0). `width_axis`
    (0 or 1, from detect_width_axis) says which array axis is local +x
    (the direction multiple boards are spread along) vs +y."""
    cols, rows = pattern
    pitch = to_feet(SQUARE_EDGE, SQUARE_EDGE_UNIT) * PIXELS_PER_FOOT
    base = np.zeros((rows, cols, 2), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            base[r, c] = (r * pitch, c * pitch) if width_axis == 0 else (c * pitch, r * pitch)
    return base


def board_grid_shape(num_boards):
    """(rows, cols) of the board layout for num_boards (BOARD_LAYOUTS), else
    a single side-by-side row."""
    return BOARD_LAYOUTS.get(num_boards, (1, num_boards))


def board_slot_label(i, num_boards):
    """Where board i sits in the board layout, for prompts: 'row r/R, col c/C'
    (row 1 = farthest from the camera, col 1 = leftmost)."""
    rows, cols = board_grid_shape(num_boards)
    return f"row {i // cols + 1}/{rows}, col {i % cols + 1}/{cols}"


def assign_grid_slots(pattern, grids, num_boards, width_axis):
    """Place a partial set of detections (fewer than num_boards) into their
    board-layout slots, so the boards left for clicking are the ones actually
    missing rather than always the last ones. Slots come from each board's
    offset from the first detection (reference_offsets) rounded to the
    fallback board pitch, shifted so the smallest row/col is 0 -- a guess
    when a whole row or column is missing, so the GUI prompt names the slot
    it wants clicked. Returns a num_boards-long list of grids / None, or
    falls back to detections-first-then-None if the slots don't fit."""
    fallback = list(grids) + [None] * (num_boards - len(grids))
    rows, cols = board_grid_shape(num_boards)
    if not grids or rows * cols == 1:
        return fallback
    step_x, step_y = board_steps(pattern, width_axis)
    offs = reference_offsets(pattern, grids, width_axis) if len(grids) > 1 else [np.zeros(2)]
    rc = [(int(round(o[1] / step_y)), int(round(o[0] / step_x))) for o in offs]
    r0, c0 = min(r for r, _ in rc), min(c for _, c in rc)
    rc = [(r - r0, c - c0) for r, c in rc]
    if (len(set(rc)) != len(rc)
            or any(r >= rows or c >= cols for r, c in rc)):
        return fallback
    out = [None] * num_boards
    for g, (r, c) in zip(grids, rc):
        out[r * cols + c] = g
    return out


def board_paper_size(pattern, width_axis):
    """(width, height) of one physical board in local px units: its
    inner-corner span plus one square on each side."""
    local = local_board_grid(pattern, width_axis)
    pitch = to_feet(SQUARE_EDGE, SQUARE_EDGE_UNIT) * PIXELS_PER_FOOT
    return (float(local[..., 0].max()) + 2 * pitch,
            float(local[..., 1].max()) + 2 * pitch)


def board_steps(pattern, width_axis):
    """Fallback origin-to-origin spacing (px) between neighbouring boards:
    (within a row, between rows), from BOARD_GAP_FT / BOARD_ROW_GAP_FT."""
    board_w, board_h = board_paper_size(pattern, width_axis)
    return (board_w + BOARD_GAP_FT * PIXELS_PER_FOOT,
            board_h + BOARD_ROW_GAP_FT * PIXELS_PER_FOOT)


def default_board_offsets(pattern, num_boards, width_axis):
    """Board-to-board offsets (px, board 0 at the origin), row-major over
    the board layout, from the configured BOARD_GAP_FT (within a row) and
    BOARD_ROW_GAP_FT (between rows) -- the fallback when they can't be
    measured from the data (see estimate_board_offsets). Boards are one
    square wider/taller than their inner-corner span."""
    step_x, step_y = board_steps(pattern, width_axis)
    _, cols = board_grid_shape(num_boards)
    return [np.array([(i % cols) * step_x, (i // cols) * step_y], dtype=np.float32)
           for i in range(num_boards)]


def reference_offsets(pattern, board_img_grids, width_axis):
    """Each board's (dx, dy) offset from board 0, in local px units, read
    straight off board 0's own homography: board 0's detections alone pin
    down a homography (tens of corners, known pitch), so projecting another
    board's corners through it and comparing with the ideal local grid gives
    that board's position -- for any layout, with no assumption about where
    the boards were placed."""
    local_flat = local_board_grid(pattern, width_axis).reshape(-1, 2).astype(np.float32)
    H0, _ = cv2.findHomography(
        np.float32(board_img_grids[0]).reshape(-1, 2), local_flat, 0)
    out = []
    for g in board_img_grids:
        pred = cv2.perspectiveTransform(np.float32(g).reshape(-1, 1, 2), H0).reshape(-1, 2)
        out.append((pred - local_flat).mean(axis=0).astype(np.float64))
    out[0] = np.zeros(2)
    return out


def estimate_board_offsets(pattern, board_img_grids, width_axis, iterations=50):
    """Refine each board's (dx, dy) offset from board 0 directly from the
    detections, instead of trusting BOARD_GAP_FT to exactly match how far
    apart the boards were actually placed -- a physical measurement with its
    own error, when the boards themselves are already known precisely.

    Starts from reference_offsets() (board 0's own homography), which already
    lands near the answer for any layout -- rows, a 2x2 grid, ... -- then
    alternates: fit a homography (all boards' inner corners -> the current
    offset assumption), then re-estimate each board's offset as the
    translation that best matches its own detections under that homography.
    Converges linearly, a few px per iteration, so it runs tens of
    iterations, not a handful. Only meaningful when every board was
    auto-detected (a rich point set per board) -- callers should fall back
    to default_board_offsets() otherwise.

    Returns a list of (dx, dy) offsets in local px units, board 0 = (0, 0).
    """
    local_flat = local_board_grid(pattern, width_axis).reshape(-1, 2).astype(np.float64)
    img_flats = [g.reshape(-1, 2).astype(np.float64) for g in board_img_grids]
    offsets = reference_offsets(pattern, board_img_grids, width_axis)

    for _ in range(iterations):
        ip = np.concatenate(img_flats, axis=0).astype(np.float32)
        op = np.concatenate([local_flat + offsets[i] for i in range(len(img_flats))],
                            axis=0).astype(np.float32)
        H, _ = cv2.findHomography(ip, op, 0)   # plain least squares, no RANSAC
        if H is None:
            break
        for i in range(1, len(img_flats)):     # board 0 stays the reference
            pred = cv2.perspectiveTransform(
                img_flats[i].reshape(-1, 1, 2).astype(np.float32), H
            ).reshape(-1, 2).astype(np.float64)
            offsets[i] = offsets[i] + (pred - (local_flat + offsets[i])).mean(axis=0)
    return offsets


def object_grids(pattern, num_boards, rotation, width_axis=1, offsets_px=None):
    """Ideal inner-corner positions for `num_boards` identical boards placed
    at `offsets_px` (default: the board-layout fallback) on the
    top-down canvas, as one rigid assembly rotated by `rotation` degrees and
    centred on the canvas. Returns a list of (rows, cols, 2) arrays, one per
    board, in the same row/col layout as the corresponding
    canonicalize_grid()'d detection so the two pair element-wise."""
    local = local_board_grid(pattern, width_axis)
    if offsets_px is None:
        offsets_px = default_board_offsets(pattern, num_boards, width_axis)
    boards = [local + np.asarray(offsets_px[i], dtype=np.float32)
             for i in range(num_boards)]

    sizes = [b.reshape(-1, 2).shape[0] for b in boards]
    all_pts = np.concatenate([b.reshape(-1, 2) for b in boards], axis=0)
    all_pts = rotate_points(all_pts, rotation)
    all_pts -= all_pts.min(axis=0)

    W, H = canvas_size()
    assembly_w = float(all_pts[:, 0].max())
    assembly_h = float(all_pts[:, 1].max())
    x0 = (W - assembly_w) / 2.0
    y0 = (H - BOARD_BOTTOM_OFFSET_FT * PIXELS_PER_FOOT) - assembly_h
    all_pts += np.array([x0, y0], dtype=np.float32)

    out, off = [], 0
    for i, n in enumerate(sizes):
        out.append(all_pts[off:off + n].reshape(boards[i].shape))
        off += n
    return out


def compute_homography_multi(board_img_grids, board_obj_grids, handles_list, manual):
    """Fit one homography from N boards. Returns (H, mean_reprojection_error_px).

    board_img_grids: list of (rows,cols,2) detections or None per board.
    handles_list: list of (4,2) outer-corner arrays, one per board.
    Pools all boards' inner-corner grids via RANSAC when none were touched
    and every board was auto-detected; otherwise pools all boards' 4 outer
    corners (their current handle positions, auto or adjusted).
    """
    obj_outers = [outer(g) for g in board_obj_grids]
    if manual or any(g is None for g in board_img_grids):
        ip = np.concatenate([np.float32(h) for h in handles_list], axis=0)
        op = np.concatenate(obj_outers, axis=0).astype(np.float32)
    else:
        ip = np.concatenate([g.reshape(-1, 2) for g in board_img_grids], axis=0).astype(np.float32)
        op = np.concatenate([g.reshape(-1, 2) for g in board_obj_grids], axis=0).astype(np.float32)
    if len(ip) == 4:
        H = cv2.getPerspectiveTransform(ip, op)
    else:
        H, _ = cv2.findHomography(ip, op, cv2.RANSAC, 3.0)
    proj = cv2.perspectiveTransform(ip.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.mean(np.linalg.norm(proj - op, axis=1)))
    return H, err


def compute_homography_assembly(handles_list, board_obj_grids, ext):
    """Fit the homography from just the multi-board assembly's own 4 outer
    corners (ext, from assembly_extremal_corners()) instead of pooling every
    board's own 4 corners. An exact 4-point solve, so a hand-nudge to one of
    these corners directly moves the fit -- unlike compute_homography_multi's
    manual mode, which pools all boards' corners through RANSAC and can let
    untouched inner corners outvote (or outlier-reject) a deliberate edit
    meant to counter a small rotation error. The un-selected inner corners
    (where two boards meet) are simply not used once any assembly corner has
    been hand-adjusted.
    """
    order = ("TL", "TR", "BR", "BL")
    ip = np.float32([handles_list[ext[l][0]][ext[l][1]] for l in order])
    op = np.float32([outer(board_obj_grids[ext[l][0]])[ext[l][1]] for l in order])
    H = cv2.getPerspectiveTransform(ip, op)
    proj = cv2.perspectiveTransform(ip.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.mean(np.linalg.norm(proj - op, axis=1)))
    return H, err


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
def make_resizable_window(name, w, h):
    """Create a window the user can freely drag-resize, with the image
    stretched to fill it rather than letterboxed to a fixed aspect ratio
    (cv2.WINDOW_NORMAL alone still keeps the aspect ratio locked under the
    Qt backend). Falls back quietly on backends without WND_PROP_ASPECT_RATIO
    (e.g. GTK) -- the window is still resizable there via WINDOW_NORMAL."""
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(name, cv2.WND_PROP_ASPECT_RATIO, cv2.WINDOW_FREERATIO)
    except cv2.error:
        pass
    cv2.resizeWindow(name, w, h)
def run_gui(frame, board_img_grids, pattern, num_boards, width_axis, offsets_px):
    rotation = int(BOARD_ROTATION)
    show_grid = True
    manual = False
    state = {"active": None,   # (board_idx, corner_idx) selected, waiting for placement
             "ext": {}}        # latest assembly_extremal_corners(), for on_mouse
    cmp_roi = {"pt": None}   # last click in the comparison window, canvas px

    handles_list = [outer(g).astype(np.float32) if g is not None else None
                    for g in board_img_grids]
    if MANUAL_CORNERS is not None:
        for i, mc in enumerate(MANUAL_CORNERS):
            if mc is not None and i < len(handles_list):
                handles_list[i] = np.float32(mc)
                manual = True

    click_board = next((i for i, h in enumerate(handles_list) if h is None), None)
    click_pts = []

    def on_mouse(event, x, y, flags, param):
        nonlocal click_board, click_pts, manual
        if click_board is not None:
            if event == cv2.EVENT_LBUTTONDOWN:
                click_pts.append((float(x), float(y)))
                print(f"    board {click_board + 1}/{num_boards} "
                      f"({board_slot_label(click_board, num_boards)}): "
                      f"{CORNER_LABELS[len(click_pts) - 1]} = ({x}, {y})")
                if len(click_pts) == 4:
                    handles_list[click_board] = np.float32(click_pts)
                    manual = True
                    click_pts.clear()
                    click_board = next((i for i, h in enumerate(handles_list)
                                        if h is None), None)
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            if state["active"] is not None:
                bi, ci = state["active"]
                handles_list[bi][ci] = (float(x), float(y))
                manual = True
                return
            best_d, best_i = 1e9, None
            for bi, ci in state["ext"].values():
                d = np.linalg.norm(handles_list[bi][ci] - np.array([x, y], np.float32))
                if d < best_d:
                    best_d, best_i = d, (bi, ci)
            if best_d < 60:
                state["active"] = best_i
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["active"] = None

    win = ("checkerboard calib   click a rectangle corner to select, click="
           "move (stays active)  right-click=release  r=redetect  t=rotate  "
           "g=grid  s=save  q=quit")
    make_resizable_window(win, GUI_MAIN_W, GUI_MAIN_H)
    cv2.setMouseCallback(win, on_mouse)
    make_resizable_window("top-down preview", GUI_PREVIEW_H // 2, GUI_PREVIEW_H)

    cmp_win = ("comparison top-down   e=forward  d=backward  "
               "click=ROI  right-click=clear")
    cmp_cap = cmp_n = cmp_idx = cmp_frame = None
    if Comparison_Video_PATH:
        cmp_cap = cv2.VideoCapture(Comparison_Video_PATH)
        if not cmp_cap.isOpened():
            print(f"  [warn] could not open comparison video: "
                  f"{Comparison_Video_PATH} -- skipping comparison window.")
            cmp_cap = None
        else:
            cmp_n = int(cmp_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cmp_idx = cmp_n // 2
            cmp_frame = read_frame(cmp_cap, cmp_idx, Comparison_Video_PATH)
            make_resizable_window(cmp_win, GUI_PREVIEW_H // 2, GUI_PREVIEW_H)

            def on_cmp_mouse(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    cmp_roi["pt"] = (x, y)
                elif event == cv2.EVENT_RBUTTONDOWN:
                    cmp_roi["pt"] = None

            cv2.setMouseCallback(cmp_win, on_cmp_mouse)

    while True:
        obj_grids = object_grids(pattern, num_boards, rotation, width_axis, offsets_px)
        ext = assembly_extremal_corners(handles_list, obj_grids)
        state["ext"] = ext
        H, err = None, float("nan")
        if click_board is None:
            if manual and len(ext) == 4:
                H, err = compute_homography_assembly(handles_list, obj_grids, ext)
            else:
                H, err = compute_homography_multi(board_img_grids, obj_grids,
                                                  handles_list, manual)

        disp = frame.copy()
        if show_grid:
            for g in board_img_grids:
                if g is None:
                    continue
                for p in g.reshape(-1, 2):
                    cv2.circle(disp, (int(p[0]), int(p[1])), 6, (0, 200, 0), -1)
        ext_rev = {v: k for k, v in ext.items()}   # (board_idx, corner_idx) -> "TL"/...
        if len(ext) == 4:
            quad = np.array([handles_list[ext[l][0]][ext[l][1]]
                             for l in ("TL", "TR", "BR", "BL")], dtype=np.float32)
            cv2.polylines(disp, [np.int32(np.round(quad)).reshape(-1, 1, 2)],
                         True, (0, 255, 255), 3)
        for (bi, ci), label in ext_rev.items():
            p = np.int32(np.round(handles_list[bi][ci]))
            active = state["active"] == (bi, ci)
            color = (255, 0, 255) if active else (0, 0, 255)
            cv2.circle(disp, tuple(p), 16, color, 3)
            cv2.putText(disp, label, (p[0] + 20, p[1] + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
        if click_board is not None:
            cv2.putText(disp,
                        f"click 4 outer corners for board {click_board + 1}/"
                        f"{num_boards} ({board_slot_label(click_board, num_boards)})"
                        f"  TL, TR, BR, BL   ({len(click_pts)}/4)",
                        (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        elif state["active"] is not None:
            label = ext_rev.get(state["active"], "?")
            cv2.putText(disp,
                        f"{label} selected - click to move it, again to "
                        f"move it more; right-click to release",
                        (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 0, 255), 3)

        if click_board is not None:
            mode = "4pt/manual"
        elif manual and len(ext) == 4:
            mode = "assembly-rect"
        elif manual:
            mode = "4pt/manual"
        else:
            mode = "full-grid RANSAC"
        found = sum(h is not None for h in handles_list)
        msg = f"rot={rotation}  mode={mode}  boards={found}/{num_boards}"
        if H is not None:
            msg += (f"  reproj err={err:.2f}px "
                    f"({err / PIXELS_PER_FOOT * 12:.2f} in)")
        cv2.putText(disp, msg, (40, disp.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 0), 3)

        cv2.imshow(win, disp)
        if H is not None:
            cv2.imshow("top-down preview",
                       cv2.warpPerspective(frame, H, canvas_size()))
        if cmp_cap is not None and H is not None:
            cmp_disp = cv2.warpPerspective(cmp_frame, H, canvas_size())
            cv2.putText(cmp_disp, f"frame {cmp_idx}/{cmp_n - 1}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
            if cmp_roi["pt"] is not None:
                quad, roi_w_ft, roi_h_ft = roi_click_quad(cmp_roi["pt"])
                x0, y0 = np.int32(np.round(quad[0]))
                x1, y1 = np.int32(np.round(quad[2]))
                cv2.rectangle(cmp_disp, (x0, y0), (x1, y1), (0, 255, 0), 3)
                cv2.putText(cmp_disp, f"{roi_w_ft:.0f}x{roi_h_ft:.0f} ft "
                            f"(will be saved as ROI)",
                            (x0 + 10, y0 + 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow(cmp_win, cmp_disp)

        k = cv2.waitKey(20) & 0xFF
        if k in (ord('s'), 13) and H is not None:
            if cmp_cap is not None:
                cmp_cap.release()
            cv2.destroyAllWindows()
            return H, err, rotation, handles_list, (
                manual or any(g is None for g in board_img_grids)), cmp_roi["pt"]
        if k in (ord('q'), 27):
            if cmp_cap is not None:
                cmp_cap.release()
            cv2.destroyAllWindows()
            return None
        if k == ord('g'):
            show_grid = not show_grid
        if k == ord('t'):
            rotation = (rotation + 90) % 360
        if k == ord('r'):
            manual = False
            state["active"] = None
            for bi, g in enumerate(board_img_grids):
                if g is not None:
                    handles_list[bi] = outer(g).astype(np.float32)
            click_board = next((i for i, h in enumerate(handles_list)
                                if h is None), None)
            click_pts.clear()
        if cmp_cap is not None and k == ord('e') and cmp_idx < cmp_n - 1:
            cmp_idx += 1
            cmp_frame = read_frame(cmp_cap, cmp_idx, Comparison_Video_PATH)
        if cmp_cap is not None and k == ord('d') and cmp_idx > 0:
            cmp_idx -= 1
            cmp_frame = read_frame(cmp_cap, cmp_idx, Comparison_Video_PATH)


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def draw_overlay(frame, board_img_grids, handles_list):
    out = frame.copy()
    for g in board_img_grids:
        if g is None:
            continue
        for p in g.reshape(-1, 2):
            cv2.circle(out, (int(p[0]), int(p[1])), 6, (0, 200, 0), -1)
    for bi, h in enumerate(handles_list):
        hs = np.int32(np.round(h))
        labels = screen_labels(h)
        cv2.polylines(out, [hs.reshape(-1, 1, 2)], True, (0, 255, 255), 3)
        for i, p in enumerate(hs):
            cv2.circle(out, tuple(p), 16, (0, 0, 255), 3)
            tag = labels[i] if len(handles_list) == 1 else f"{bi + 1}:{labels[i]}"
            cv2.putText(out, tag, (p[0] + 20, p[1] + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
    return out


def _finish_para(frame, pts1_f, pts2_f, frame_w, crop_size=None):
    """Shared tail of build_para() / build_para_from_roi(): fit M from
    pts1_f (oblique px, TL/TR/BR/BL) to pts2_f (canvas px, already sized by
    the caller at the fixed PIXELS_PER_FOOT scale), replicate
    image_pro_sh_v3.perspective_to_topdown() exactly, and derive roi_list.

    crop_size=None: roi_list is pts2_f's own bounding box in the trimmed
    canvas -- use when pts2_f already IS the confirmed crop (ROI-click),
    so the saved crop matches the clicked rectangle exactly (M is fit to
    map pts1_f onto pts2_f exactly for those 4 points).
    crop_size=(w_px, h_px): roi_list is a fixed-size window of that size,
    centered on the calibration target's own centroid as it truly lands in
    canvas space (found via the real forward transform through M, since a
    perspective transform does not preserve centroids) -- use when pts2_f's
    size reflects only the calibration target's own footprint, which may
    differ from the desired output crop size (the virtual-square workflow).
    """
    M = cv2.getPerspectiveTransform(pts1_f.astype(np.float32), pts2_f.astype(np.float32))
    out_w = int(np.hypot(pts2_f[0, 0] - pts2_f[1, 0], pts2_f[0, 1] - pts2_f[1, 1])) * 6
    out_h = int(np.hypot(pts2_f[1, 0] - pts2_f[2, 0], pts2_f[1, 1] - pts2_f[2, 1])) * 6
    warp = cv2.warpPerspective(frame, M, (out_w, out_h))
    mask = cv2.threshold(cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY), 1, 255,
                         cv2.THRESH_BINARY)[1]
    bx, by, bw, bh = cv2.boundingRect(cv2.findNonZero(mask))
    trimmed = warp[by:by + bh, bx:bx + bw]

    if crop_size is None:
        px, py = pts2_f[:, 0] - bx, pts2_f[:, 1] - by
        x1_trim = int(round(px.min()))
        width = int(round(px.max() - px.min()))
        height = int(round(py.max()))
    else:
        w_px, h_px = crop_size
        c = pts1_f.mean(axis=0)
        cc = cv2.perspectiveTransform(np.float32([[[c[0], c[1]]]]), M).reshape(2)
        tx, ty = cc[0] - bx, cc[1] - by
        x1_trim = int(round(tx - w_px / 2))
        width = int(round(w_px))
        height = int(round(ty + h_px / 2))

    x1_trim = max(0, min(x1_trim, max(0, bw - width)))
    height = max(1, min(height, bh))
    roi_list = [int(x1_trim + frame_w), int(ROI_TOP), int(width), int(height)]

    pts1 = [(int(round(x)), int(round(y))) for x, y in pts1_f]
    pts2 = [(int(round(x)), int(round(y))) for x, y in pts2_f]

    prev = np.ascontiguousarray(trimmed)
    cv2.rectangle(prev, (x1_trim, 0), (x1_trim + width, height), (0, 255, 255), 4)
    return pts1, pts2, roi_list, prev


def build_para(frame, H, obj_grids, frame_w):
    """Derive a calibrate3.py-style (pts1, pts2, roi_list) from the metric
    homography H by placing a virtual ground square under the board
    assembly's centre and projecting it back into the oblique frame.  The
    square is shrunk to the largest size that stays in the frame. Returns
    those plus a preview of what image_pro_sh_v3.perspective_to_topdown()
    would produce and the square's side length in feet.
    """
    all_obj = np.concatenate([g.reshape(-1, 2) for g in obj_grids], axis=0)
    bcx = float(all_obj[:, 0].mean())
    bcy = float(all_obj[:, 1].mean())
    Hinv = np.linalg.inv(np.asarray(H, dtype=np.float64))
    fh, fw = frame.shape[:2]
    mx, my = 0.15 * fw, 0.15 * fh          # allow corners a little outside the frame

    side_ft, pts1_f = None, None
    step = 0.5
    n_steps = int(round((PARA_SQUARE_FT_MAX - PARA_SQUARE_FT_MIN) / step))
    for i in range(n_steps + 1):
        s = PARA_SQUARE_FT_MAX - i * step
        half = s * PIXELS_PER_FOOT / 2.0
        sq = np.float32([[bcx - half, bcy - half], [bcx + half, bcy - half],
                         [bcx + half, bcy + half], [bcx - half, bcy + half]])
        p = cv2.perspectiveTransform(sq.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        if (p[:, 0].min() > -mx and p[:, 0].max() < fw + mx
                and p[:, 1].min() > -my and p[:, 1].max() < fh + my):
            side_ft, pts1_f = s, p
            break
    if pts1_f is None:
        side_ft = PARA_SQUARE_FT_MIN
        half = side_ft * PIXELS_PER_FOOT / 2.0
        sq = np.float32([[bcx - half, bcy - half], [bcx + half, bcy - half],
                         [bcx + half, bcy + half], [bcx - half, bcy + half]])
        pts1_f = cv2.perspectiveTransform(sq.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        print(f"  [warn] even a {PARA_SQUARE_FT_MIN:g} ft virtual square leaves "
              f"the frame; calibration_para.txt will be rough. Consider "
              f"calibrating with the large ruler square (calibrate3.py).")
    print(f"  calibration_para.txt virtual ground square: {side_ft:g} ft")

    s_px = side_ft * PIXELS_PER_FOOT
    c = pts1_f.mean(axis=0)
    pts2_f = np.float32([[c[0] - s_px / 2, c[1] - s_px / 2],
                         [c[0] + s_px / 2, c[1] - s_px / 2],
                         [c[0] + s_px / 2, c[1] + s_px / 2],
                         [c[0] - s_px / 2, c[1] + s_px / 2]])
    pts1, pts2, roi_list, prev = _finish_para(
        frame, pts1_f, pts2_f, frame_w, crop_size=(ROAD_WIDTH_PX, ROAD_WIDTH_PX))
    return pts1, pts2, roi_list, prev, side_ft


def roi_click_quad(cmp_roi_pt):
    """The 4 canvas-px corners (TL, TR, BR, BL) of the comparison-window ROI
    rectangle for a given bottom-right click point. Its width is
    ROAD_WIDTH_PX -- the same input road width (in canvas/pts2 px, e.g. 1200
    px == 12 ft) used for the saved roi_list -- so the box always shows
    exactly the width that will be cropped; its height grows upward from
    ROI_CLICK_HEIGHT_MIN_FT toward ROI_CLICK_HEIGHT_MAX_FT, as far as the
    canvas above the click allows. Returns (quad, width_ft, height_ft).
    """
    rx, ry = cmp_roi_pt
    w_px = float(ROAD_WIDTH_PX)
    h_px = min(ROI_CLICK_HEIGHT_MAX_FT * PIXELS_PER_FOOT,
               max(ROI_CLICK_HEIGHT_MIN_FT * PIXELS_PER_FOOT, ry))
    x0, y0 = rx - w_px, ry - h_px
    quad = np.float32([[x0, y0], [rx, y0], [rx, ry], [x0, ry]])
    return quad, w_px / PIXELS_PER_FOOT, h_px / PIXELS_PER_FOOT


def build_para_from_roi(frame, H, cmp_roi_pt, frame_w):
    """Like build_para(), but pts1 comes from the comparison window's clicked
    ROI rectangle (projected back into the calibration frame via H) instead
    of a virtual square centred on the board assembly -- so the saved ROI is
    exactly the region visually verified in the comparison window.

    Returns None if the projected rectangle falls too far outside the
    calibration frame (the caller should fall back to build_para() and warn).
    """
    quad, width_ft, height_ft = roi_click_quad(cmp_roi_pt)
    Hinv = np.linalg.inv(np.asarray(H, dtype=np.float64))
    pts1_f = cv2.perspectiveTransform(quad.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
    fh, fw = frame.shape[:2]
    mx, my = 0.15 * fw, 0.15 * fh
    if not (pts1_f[:, 0].min() > -mx and pts1_f[:, 0].max() < fw + mx
            and pts1_f[:, 1].min() > -my and pts1_f[:, 1].max() < fh + my):
        return None
    c = pts1_f.mean(axis=0)
    w_px, h_px = width_ft * PIXELS_PER_FOOT, height_ft * PIXELS_PER_FOOT
    pts2_f = np.float32([[c[0] - w_px / 2, c[1] - h_px / 2],
                         [c[0] + w_px / 2, c[1] - h_px / 2],
                         [c[0] + w_px / 2, c[1] + h_px / 2],
                         [c[0] - w_px / 2, c[1] + h_px / 2]])
    pts1, pts2, roi_list, prev = _finish_para(frame, pts1_f, pts2_f, frame_w, crop_size=None)
    return pts1, pts2, roi_list, prev, width_ft, height_ft


def prepend_calibration_entry(path, new_lines):
    """Prepend new_lines to the calibration_para.txt at `path`, creating its
    directory and the file itself if needed -- matches calibrate3.py's
    convention of keeping the newest calibration entry first."""
    old = []
    if os.path.exists(path):
        with open(path) as f:
            old = f.readlines()
        if old and not old[-1].endswith("\n"):
            old[-1] += "\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.writelines(new_lines + old)


def save_all(frame, cap, pattern, idx, H, err, rotation, handles_list, manual,
            board_img_grids, width_axis, offsets_px, roi_click_pt=None):
    out_dir = OUTPUT_DIR or os.path.dirname(os.path.abspath(Cali_VIDEO_PATH))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(Cali_VIDEO_PATH))[0]
    W, Hc = canvas_size()
    num_boards = len(handles_list)
    obj_grids = object_grids(pattern, num_boards, rotation, width_axis, offsets_px)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    board_outer_oblique = [[(int(round(x)), int(round(y))) for x, y in np.asarray(h)]
                           for h in handles_list]
    board_outer_topdown = [[(int(round(x)), int(round(y))) for x, y in outer(g)]
                           for g in obj_grids]

    para_side_ft, roi_source = None, "auto (virtual square on the board assembly)"
    result = None
    if roi_click_pt is not None:
        result = build_para_from_roi(frame, H, roi_click_pt, frame_w)
        if result is None:
            print("  [warn] the comparison-window ROI box projects outside "
                  "the calibration frame -- falling back to the auto "
                  "virtual square instead.")
        else:
            pts1, pts2, roi_list, para_prev, roi_w_ft, roi_h_ft = result
            roi_source = f"comparison-window click ({roi_w_ft:g}x{roi_h_ft:g} ft)"
    if result is None:
        pts1, pts2, roi_list, para_prev, para_side_ft = build_para(
            frame, H, obj_grids, frame_w)

    npy_path = os.path.join(out_dir, f"{stem}_checkerboard_H.npy")
    json_path = os.path.join(out_dir, f"{stem}_checkerboard_H.json")
    td_path = os.path.join(out_dir, f"{stem}_topdown_preview.jpg")
    ov_path = os.path.join(out_dir, f"{stem}_overlay_preview.jpg")
    para_path = os.path.join(out_dir, f"{stem}_para_topdown_preview.jpg")
    cal_path = os.path.join(out_dir, "calibration_para.txt")

    np.save(npy_path, H)

    meta = {
        "video": Cali_VIDEO_PATH,
        "frame_index": int(idx),
        "checkerboard_inner": [int(pattern[0]), int(pattern[1])],
        "num_boards": num_boards,
        "board_grid": list(board_grid_shape(num_boards)),
        "board_gap_ft": BOARD_GAP_FT if num_boards > 1 else None,
        "board_row_gap_ft": BOARD_ROW_GAP_FT if board_grid_shape(num_boards)[0] > 1 else None,
        "board_offsets_ft": [[round(float(v) / PIXELS_PER_FOOT, 3) for v in o]
                             for o in offsets_px],
        "square_edge": SQUARE_EDGE,
        "square_edge_unit": SQUARE_EDGE_UNIT,
        "pixels_per_foot": PIXELS_PER_FOOT,
        "canvas_size_px": [W, Hc],
        "board_rotation": int(rotation),
        "manual_adjusted": bool(manual),
        "reprojection_error_px": err,
        "reprojection_error_in": err / PIXELS_PER_FOOT * 12.0,
        "H": np.asarray(H).tolist(),
        "board_outer_oblique": board_outer_oblique,
        "board_outer_topdown": board_outer_topdown,
        "para_square_ft": para_side_ft,
        "roi_source": roi_source,
        "pts1": pts1,
        "pts2": pts2,
        "roi_list": roi_list,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)

    cv2.imwrite(td_path, cv2.warpPerspective(frame, H, (W, Hc)))
    cv2.imwrite(ov_path, draw_overlay(
        frame, [None if manual else g for g in board_img_grids], handles_list))
    cv2.imwrite(para_path, para_prev)

    header = (f"Calibration Video: {Cali_VIDEO_PATH} frame {idx} "
              f"({num_boards}x checkerboard {pattern[0]}x{pattern[1]}, "
              f"ROI: {roi_source})")
    new_lines = [header + "\n",
                 f"pts1: {pts1}\n",
                 f"pts2: {pts2}\n",
                 f"roi_list: {roi_list}\n"]
    prepend_calibration_entry(cal_path, new_lines)

    project_folder = PROJECT_FOLDER or os.path.basename(
        os.path.dirname(os.path.abspath(Cali_VIDEO_PATH)))
    project_cal_path = os.path.join("outputimages", project_folder,
                                    "calibration_para.txt")
    prepend_calibration_entry(project_cal_path, new_lines)

    print(f"\n  ROI source: {roi_source}")
    print("\n  wrote:")
    for p in (npy_path, json_path, td_path, ov_path, para_path, cal_path):
        print(f"    {p}")
    print(f"\n  reprojection error: {err:.2f} px "
          f"({err / PIXELS_PER_FOOT * 12:.2f} in)")
    if err > 3.0:
        print("  [warn] reprojection error is high - re-check the corners, "
              "BOARD_ROTATION, BOARD_GAP_FT, or CHECKERBOARD_INNER.")
    print(f"\n  also copied into: {project_cal_path}")
    print("        (image_pro_sh_v3.py reads calibration_para.txt from there)")


def print_board_layout(pattern, offsets_px, width_axis):
    """Print each board's measured offset from board 0 and the edge-to-edge
    gaps to its right-hand and next-row neighbours in the board layout, next to
    the configured BOARD_GAP_FT / BOARD_ROW_GAP_FT."""
    n = len(offsets_px)
    rows, cols = board_grid_shape(n)
    board_w, board_h = board_paper_size(pattern, width_axis)
    for i, o in enumerate(offsets_px):
        print(f"  board {i + 1} ({board_slot_label(i, n)}): offset "
              f"({o[0] / PIXELS_PER_FOOT:+.2f}, {o[1] / PIXELS_PER_FOOT:+.2f}) ft")
    for i in range(n):
        r, c = divmod(i, cols)
        if c + 1 < cols:
            gap = (offsets_px[i + 1][0] - offsets_px[i][0] - board_w) / PIXELS_PER_FOOT
            print(f"  measured gap, board {i + 1}<->{i + 2} (in row): {gap:.2f} ft "
                  f"(BOARD_GAP_FT is configured as {BOARD_GAP_FT:g} ft)")
        if r + 1 < rows:
            j = i + cols
            gap = (offsets_px[j][1] - offsets_px[i][1] - board_h) / PIXELS_PER_FOOT
            print(f"  measured gap, board {i + 1}<->{j + 1} (between rows): {gap:.2f} ft "
                  f"(BOARD_ROW_GAP_FT is configured as {BOARD_ROW_GAP_FT:g} ft)")


# ---------------------------------------------------------------------------
def main():
    if not os.path.exists(Cali_VIDEO_PATH):
        raise SystemExit(f"video not found: {Cali_VIDEO_PATH}")

    patterns = [tuple(CHECKERBOARD_INNER)]
    for p in CHECKERBOARD_FALLBACKS:
        if tuple(p) not in patterns:
            patterns.append(tuple(p))

    cap = cv2.VideoCapture(Cali_VIDEO_PATH)
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {Cali_VIDEO_PATH}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"video: {Cali_VIDEO_PATH}  ({n} frames, "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})"
          f"  looking for {NUM_BOARDS} board(s)")

    frame = None
    board_grids = []
    pattern = patterns[0]
    idx = None

    if FRAME_INDEX is not None:
        idx = int(FRAME_INDEX)
        frame = read_frame(cap, idx)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for pat in patterns:
            raw = find_boards_accurate(gray, pat, NUM_BOARDS)
            if raw:
                board_grids, pattern = detect_all_boards(raw, pat), pat
                break
        print(f"fixed frame {idx}: found {len(board_grids)}/{NUM_BOARDS} board(s)"
              + (f" ({pattern[0]}x{pattern[1]})" if board_grids else ""))
    else:
        for pat in patterns:
            print(f"auto-scan with checkerboard {pat[0]}x{pat[1]} "
                  f"({'whole clip' if SCAN_MAX_FRAMES is None else f'first {SCAN_MAX_FRAMES} frames'}) ...")
            hit = scan_video(cap, pat, SCAN_STEP)
            if hit is not None:
                idx, frame, raw = hit
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                raw = refine_corners(gray, raw)
                board_grids = detect_all_boards(raw, pat)
                pattern = pat
                print(f"  best frame: {idx}  "
                      f"({len(board_grids)}/{NUM_BOARDS} board(s))")
                if pat != patterns[0]:
                    print(f"  NOTE: detected with {pat[0]}x{pat[1]} - "
                          f"update CHECKERBOARD_INNER to match.")
                break

    if frame is None:
        idx = int(FRAME_INDEX) if FRAME_INDEX is not None else n // 2
        frame = read_frame(cap, idx)

    if len(board_grids) < NUM_BOARDS:
        print(f"  only {len(board_grids)}/{NUM_BOARDS} board(s) auto-detected.")
        if not USE_GUI:
            ok_manual = (MANUAL_CORNERS is not None
                        and len(MANUAL_CORNERS) == NUM_BOARDS)
            if not ok_manual:
                raise SystemExit(
                    "set MANUAL_CORNERS to a list of NUM_BOARDS entries "
                    "(None for boards that did auto-detect, a 4-point list "
                    "for the rest) or use USE_GUI=True.")

    if board_grids:
        warn_board_span([outer(g) for g in board_grids], frame.shape)
        width_axis = detect_width_axis(board_grids[0])
        board_img_grids = assign_grid_slots(pattern, board_grids, NUM_BOARDS, width_axis)
        if len(board_grids) < NUM_BOARDS:
            missing = [board_slot_label(i, NUM_BOARDS)
                       for i, g in enumerate(board_img_grids) if g is None]
            print(f"  missing board slot(s): {'; '.join(missing)}")
    else:
        board_img_grids = [None] * NUM_BOARDS
        width_axis = 1
        print("  [warn] no board detected at all; can't tell which way "
              "boards are spread, assuming BOARD_GAP_FT runs along the "
              "board's short (col) axis. Check the top-down preview.")

    if len(board_grids) == NUM_BOARDS and NUM_BOARDS > 1:
        # boards are rigid and precisely known internally -- trust their
        # detections over a hand-measured BOARD_GAP_FT for how far apart
        # they actually are.
        offsets_px = estimate_board_offsets(pattern, board_img_grids, width_axis)
        print_board_layout(pattern, offsets_px, width_axis)
    else:
        offsets_px = default_board_offsets(pattern, NUM_BOARDS, width_axis)

    roi_click_pt = None
    if USE_GUI:
        res = run_gui(frame, board_img_grids, pattern, NUM_BOARDS, width_axis,
                     offsets_px)
        if res is None:
            print("aborted - nothing saved.")
            return
        H, err, rotation, handles_list, manual, roi_click_pt = res
    else:
        rotation = int(BOARD_ROTATION)
        handles_list = []
        for i, g in enumerate(board_img_grids):
            mc = MANUAL_CORNERS[i] if MANUAL_CORNERS is not None else None
            if mc is not None:
                handles_list.append(np.float32(mc))
            elif g is not None:
                handles_list.append(outer(g).astype(np.float32))
            else:
                raise SystemExit(f"board {i + 1} has no detection and no "
                                 f"MANUAL_CORNERS entry.")
        manual = MANUAL_CORNERS is not None and any(
            m is not None for m in MANUAL_CORNERS)
        obj_grids = object_grids(pattern, NUM_BOARDS, rotation, width_axis, offsets_px)
        H, err = compute_homography_multi(board_img_grids, obj_grids,
                                          handles_list, manual)
        print(f"headless fit: reproj err {err:.2f} px "
              f"({err / PIXELS_PER_FOOT * 12:.2f} in)")

    save_all(frame, cap, pattern, idx, H, err, rotation, handles_list, manual,
             board_img_grids, width_axis, offsets_px, roi_click_pt)
    cap.release()


# ---------------------------------------------------------------------------
# startup GUI
# ---------------------------------------------------------------------------
def prompt_for_inputs():
    """Tkinter startup dialog (mirrors calibrate3.py's) asking for the
    comparison/calibration video paths, the project folder, the number of
    checkerboards (a 2 / 4 dropdown), and the road width in pixels, so those
    don't need to be hand-edited in this file's CONFIG block every run. Each
    field is pre-filled from CONFIG as its default. Returns a dict with keys
    "cmp", "cal", "project", "boards", "road_width" (each the trimmed text
    entered, possibly ""), or {} if the window was closed without
    submitting.
    """
    default_project = PROJECT_FOLDER or os.path.basename(
        os.path.dirname(os.path.abspath(Cali_VIDEO_PATH)))
    result = {}

    def submit():
        result["cmp"] = entry_cmp.get().strip()
        result["cal"] = entry_cal.get().strip()
        result["project"] = entry_project.get().strip()
        result["boards"] = boards_var.get()
        result["road_width"] = entry_width.get().strip()
        root.destroy()

    root = tk.Tk()
    root.title("Input video file paths")

    tk.Label(root, text="Comparison Video Path:").pack(pady=5)
    entry_cmp = tk.Entry(root, width=100)
    entry_cmp.insert(0, Comparison_Video_PATH or "")
    entry_cmp.pack(pady=5)

    tk.Label(root, text="Calibration Video Path:").pack(pady=5)
    entry_cal = tk.Entry(root, width=100)
    entry_cal.insert(0, Cali_VIDEO_PATH or "")
    entry_cal.pack(pady=5)

    tk.Label(root, text="Project folder:").pack(pady=5)
    entry_project = tk.Entry(root, width=100)
    entry_project.insert(0, default_project)
    entry_project.pack(pady=5)

    tk.Label(root, text="Number of checkerboards (2 side by side, 4 as 2x2):").pack(pady=5)
    boards_var = tk.StringVar(root, value=str(NUM_BOARDS if NUM_BOARDS in (2, 4) else 2))
    tk.OptionMenu(root, boards_var, "2", "4").pack(pady=5)

    tk.Label(root, text="Input Road Width in pixels.").pack(pady=5)
    entry_width = tk.Entry(root, width=20, justify="center")
    entry_width.insert(0, str(int(round(ROAD_WIDTH_PX))))
    entry_width.pack(pady=5)

    tk.Button(root, text="Submit", command=submit).pack(pady=10)
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
    return result


if __name__ == "__main__":
    _inputs = prompt_for_inputs()
    if not _inputs:
        raise SystemExit("cancelled - no input submitted.")
    if not _inputs["cal"]:
        raise SystemExit("Calibration Video Path is required.")
    Cali_VIDEO_PATH = _inputs["cal"]
    Comparison_Video_PATH = _inputs["cmp"] or None
    PROJECT_FOLDER = _inputs["project"] or None
    NUM_BOARDS = int(_inputs["boards"])
    if _inputs["road_width"]:
        ROAD_WIDTH_PX = float(_inputs["road_width"])
    main()
