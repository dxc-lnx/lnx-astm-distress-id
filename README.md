# ASTM Distress ID

## ASTM Distress Review app

[cpp/astm_review_app](cpp/astm_review_app) is a native C++ (Qt 6) desktop app for reviewing and correcting
the pipeline's distress predictions. It runs on Windows, macOS (Apple Silicon) and Linux/WSL. For build
steps, SAM model export, expiry settings and tests, see [cpp/astm_review_app/README.md](cpp/astm_review_app/README.md).

The app opens a pipeline `Results_*` folder, or a project folder that holds several of them. It writes
its output into the same folder: `labels_reviewed/`, `review_status.json`, and the exports
(`predict_reviewed.csv/.json`, `qa_report.csv`, `qa_summary.csv`). Quantities are computed the same way
as in `predict_v5_merge.py`.

### Distress classes (ASTM D6433)

- Label ids 0–17 are the ids the prediction pipeline writes. Id 17 is the single Pothole class.
- Ids 18–26 are Bleeding-H/L/M (reported in ft²), Edge-H/L/M (edge cracking, in ft) and Reflect-H/L/M
  (reflective cracking, in ft).
- Potholes are labeled without a severity. The CSV reports their total area and counts them by each
  polygon's own area: `Pothole-L` (< 1 ft²), `Pothole-M` (1 to 5.5 ft²) and `Pothole-H` (≥ 5.5 ft²).

### Features

**Reviewing frames**
- Frames panel with a Show filter (All / Unreviewed / Reviewed / Edited / Unedited / Flagged) and a user
  filter, which shows frames edited, reviewed or flagged by a given reviewer. Right-click a frame to delete it.
- Review › Filter by Distress: show only frames whose labels contain the checked classes.
- Mark reviewed and go to the next frame (R), mark unreviewed (U), flag with a comment (F; the comment
  shows on the status bar), go to a frame number (Ctrl+G).
- Edits save automatically when you change frames. Every edit records the reviewer's name (Switch User,
  Ctrl+Shift+U).

**Display**
- Three modes: AI only (F1, read only), AI vs Human side by side (F2), and Human only (F3). The side-by-side
  view syncs zoom, pan and crosshair between both sides, and marks added, edited and deleted polygons.
- Show or hide class labels (L) and all distresses (H). The View menu can hide classes.
- **Clear Weathering**: draw weathering as a 3 px outline, so the pavement under it stays visible.
- **Hide Selected (Shift+H) / Show Hidden (Ctrl+Shift+H)**, plus a 👁 button on each row of the distress
  list. These hide single polygons on the current frame so you can reach the polygons under a large one,
  such as Weather-M. View only: nothing is deleted.
- Zoom and pan with the mouse wheel, keys, middle-drag or Space+drag, or a trackpad. Fit to window, fit
  width (for tall stitched images) and 100% size are also available.

**Editing tools**
- **Select** (S), **Add polygon** (A), **Edit vertices** (E), **Delete** (Del), **Change class** (C, 0–9,
  or the toolbar class list for ids 10–26).
- **SAM** (M): click a distress and Segment Anything 2.1 outlines it. SAM runs on the GPU through ONNX
  Runtime when available (DirectML on Windows, CUDA on Linux) and falls back to the CPU otherwise.
  Use [ and ] for a rougher or finer outline.
- **SAM Region** (G): draw a region and SAM finds the distresses inside it.
- **To SAM** (T): reshape an existing polygon with SAM.
- **Polygon Delete** (X): draw an area to clear. Every visible distress except weathering loses the part
  inside it. Hidden polygons are left untouched.
- **Distance** (D): click two points to measure in feet and inches (100 px = 1 ft). It changes no labels.
- **Merge**: join selected polygons of the same class that overlap.
- **Reduce Vertices** (V), **Undo / Redo** (Ctrl+Z / Ctrl+Y), **Select All** (Ctrl+A).
- Copy, cut and paste polygons, including at the cursor, on another frame, or on the next N frames.
  Duplicate with Ctrl+D.

**Batch clean-up (on a range of frames)**
- **Patch Clean**: trim distresses that overlap patches.
- **Alligator Clean**: trim Alligator-M under Alligator-H, and Block cracking under any Alligator.
- **Pothole Clean**: cut potholes out of Alligator and Block cracking.
- **Update Weathering**: set one weathering severity on a range of frames. Areas without a label count
  as Weather-L.
- **Restore AI**: discard the edits and go back to the AI predictions. **Reset Frame to AI Labels** does
  the same for the current frame only.

**Output**
- **Export Reviewed Results**: CSV/JSON for every `Results_*` folder under the folder you pick.
- **Export Training Set**: images and reviewed labels from all `Results_*` folders, written to a folder
  you choose.
- **Update Prediction Images**: redraw the `res_*.jpg` overlays and keep their GPS/EXIF data and file
  times. Choose **Reviewed only** or **All frames**. All frames uses each frame's reviewed labels if it
  has them, otherwise the AI labels.
- **QA Summary** (F9): precision, recall, edits and quantities, AI against the reviewed labels.

The full list of shortcuts is in the app under Help › Keyboard Shortcuts (F11).
