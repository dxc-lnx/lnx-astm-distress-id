# Checkerboard Calibration — `calibrate_checkerboard.py`

Builds the oblique → top-down homography for a road video from one or more
printed checkerboards visible in the shot, instead of the large ruler-square
target `calibrate3.py` uses. Standalone script — it does not import or modify
`calibrate3.py` or `image_pro_sh_v3.py`, but writes a `calibration_para.txt`
entry in the exact `pts1` / `pts2` / `roi_list` format `image_pro_sh_v3.py`
expects, so its output is a drop-in replacement.

## Why a checkerboard needs to be reasonably large

A homography has 8 degrees of freedom. A small board (a sheet of paper) only
constrains the fit *near the board* — a few feet away the top-down warp fans
out into nonsense. Two things fix this, and can be combined:

- **A bigger board.** A 36×48 in board with 4 in squares works well.
- **Multiple identical boards spread apart.** Two boards placed a couple of
  feet apart, side by side across the lane, condition the fit almost as well
  as one large ground target, because the assembly's footprint — not any one
  board's — is what constrains the homography's harder-to-pin-down terms.

Rule of thumb: after calibrating, the script prints what percentage of the
frame width the board(s) span. Under ~35% and the fit is going to be shaky
far from the board(s) — use a bigger board, or add more of them.

## One-time setup per video

Open `calibrate_checkerboard.py` and edit the `CONFIG` block at the top:

| Setting | Meaning |
|---|---|
| `VIDEO_PATH` | Path to the calibration video. |
| `CHECKERBOARD_INNER` | **Interior** corners of one board = `(squares_across − 1, squares_down − 1)`. A 9×12-square board (36×48 in at 4 in squares) is `(8, 11)`. Doesn't matter which order you list the two counts in — the script figures out orientation from the image, not from this tuple's order. |
| `SQUARE_EDGE`, `SQUARE_EDGE_UNIT` | Real edge length of one checker square (e.g. `4.0`, `"in"`). This sets the metric scale of everything downstream — get it right. |
| `NUM_BOARDS` | How many identical boards are in the shot (`1` or more). |
| `BOARD_GAP_FT` | Edge-to-edge gap between adjacent boards, **only used as a starting guess** — see "Board spacing is measured, not trusted" below. |
| `FRAME_INDEX` | `None` to auto-scan the whole clip for the best frame, or a specific frame number. |
| `USE_GUI` | `True` to review/adjust corners interactively (recommended); `False` for a fully automatic headless run. |
| `MANUAL_CORNERS` | Leave `None` unless you need to hand-specify corners (see below). |

Everything else (`PIXELS_PER_FOOT`, `CANVAS_WIDTH_FT`, `BOARD_ROTATION`,
`PARA_SQUARE_FT_MAX/MIN`, `ROI_TOP`, …) has a working default; only touch it
if a later section here tells you to.

## Running it

```bash
python3 calibrate_checkerboard.py
```

With `USE_GUI = True`, a window opens on the auto-detected best frame:

| Key / action | Effect |
|---|---|
| drag a corner handle | manually correct that board's outer corner |
| `r` | re-run auto-detection (discards manual adjustments) |
| `t` | rotate the whole board assembly's orientation 90° (fixes which way ends up "forward" in the top-down view) |
| `g` | toggle the detected inner-corner overlay |
| `s` / Enter | save and exit |
| `q` / Esc | quit without saving |

A second window shows a live top-down preview so you can see the effect of
any adjustment immediately. If a board fails to auto-detect, the window
prompts you to click its 4 outer corners instead, in order: top-left,
top-right, bottom-right, bottom-left, as seen looking straight down.

With `USE_GUI = False`, it detects, fits, and saves with no interaction —
useful for scripting or re-running with a config you've already dialed in.

## Board spacing is measured, not trusted

With `NUM_BOARDS > 1`, don't worry about placing the boards at exactly
`BOARD_GAP_FT` apart. Because each board's own internal grid is known far
more precisely than a tape measurement, the script re-derives the *actual*
gap directly from the detected corners (`estimate_board_offsets`) and uses
that instead. It prints what it found, e.g.:

```
measured gap, board 1<->2: 1.10 ft (BOARD_GAP_FT is configured as 2 ft)
```

`BOARD_GAP_FT` only matters as the initial guess the refinement starts from
and as the fallback if a board couldn't be auto-detected in that frame.

## Output

Written into `VIDEO_PATH`'s own folder (override with `OUTPUT_DIR`):

| File | Contents |
|---|---|
| `<stem>_checkerboard_H.npy` | The fitted 3×3 homography matrix. |
| `<stem>_checkerboard_H.json` | Matrix + metadata: frame index, board grid, square size, reprojection error, measured board offsets, `pts1`/`pts2`/`roi_list`. |
| `<stem>_topdown_preview.jpg` | The frame warped through the fitted homography — check this looks like a flat, rectangular road, not a fan. |
| `<stem>_overlay_preview.jpg` | The oblique frame with detected corners and outer-corner handles drawn on it. |
| `<stem>_para_topdown_preview.jpg` | What `image_pro_sh_v3.perspective_to_topdown()` will actually produce from the `calibration_para.txt` entry (see below) — this is a different crop/scale than the metric preview above. |
| `calibration_para.txt` | A `Calibration Video: / pts1: / pts2: / roi_list:` block, prepended (same convention as `calibrate3.py`). |

`image_pro_sh_v3.py` reads `calibration_para.txt` from
`outputimages/<project_folder>/`, not from the video's folder, so copy it
over when you're ready to use it there:

```bash
mkdir -p outputimages/<project_folder>
cp <video folder>/calibration_para.txt outputimages/<project_folder>/
```

(`pts1`/`pts2` in that file are **not** the raw checkerboard corners — they're
a virtual ground square, sized to fit the frame, projected back through the
fitted homography. This is because `image_pro_sh_v3.py`'s output sizing is
tuned to `calibrate3.py`'s convention of a large physical ground square, not
a small checkerboard quad; see the script's module docstring for the full
reasoning.)

## Reading the result

After it saves, check the printed **reprojection error**:

- **Under ~2 px (a few tenths of an inch):** a good fit — matches what a
  single well-placed board achieves.
- **Several px or more:** something's off. Re-check, in order:
  1. `CHECKERBOARD_INNER` actually matches the board (see "board not
     detected" below if it never matched at all).
  2. `BOARD_ROTATION` / press `t` in the GUI — did a board's orientation get
     mixed up?
  3. `SQUARE_EDGE` / `SQUARE_EDGE_UNIT` are correct.
  4. Multi-board only: did any board get a poor/partial detection (motion
     blur, shadow, occlusion)? Check `<stem>_overlay_preview.jpg`.

Then look at `<stem>_topdown_preview.jpg`: it should look like a flat,
rectangular strip of pavement with parallel edges. If it fans out or looks
skewed despite a low reprojection error, the board(s) likely span too little
of the frame (check the printed span percentage) — add a bigger board or
more of them, per the "Why a checkerboard needs to be reasonably large"
section.

## If a board doesn't auto-detect

- Try `FRAME_INDEX` set to a specific frame where the board is clearly
  visible and unoccluded, rather than relying on auto-scan.
- Double check `CHECKERBOARD_INNER`. If detection succeeds under a different
  size from `CHECKERBOARD_FALLBACKS`, the script tells you and prints a
  reminder to update the config.
- With `USE_GUI = True`, click the board's 4 outer corners when prompted —
  no need to abort and fix the config first.
- For a fully headless/scripted run where a board won't auto-detect, set
  `MANUAL_CORNERS` to a list of `NUM_BOARDS` entries (left to right), using
  `None` for boards that do auto-detect and a
  `[[x,y],[x,y],[x,y],[x,y]]` (TL, TR, BR, BL) list for the ones that don't.

## Known limitations

- Assumes every board lies flat on the pavement, in the same orientation as
  the others (none individually rotated), at the same depth from the
  camera — only side-by-side layouts are auto-placed.
- No GoPro fisheye/lens undistortion (same as `calibrate3.py`) — the
  homography only absorbs mild distortion near the board(s).
- The GUI relies on OpenCV mapping mouse clicks back to image pixels for a
  resizable window; if corner dragging seems offset from the cursor, this is
  an OpenCV/display quirk, not a calibration bug.
