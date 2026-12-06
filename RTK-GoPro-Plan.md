# RTK GPS in place of GoPro GPS: image_pro_sh_v3_para.py

## Context
The user has an RTK GPS receiver that exports CSV. Its cm-level positions should geotag the 12×12 ft stitched tiles, and from those the `res_*.jpg` delivery images, `predict.csv` and the KMLs, in place of the GoPro's meter-level GPS.

Rule: **use the RTK CSV only if one is available and its times match the video; otherwise use GoPro GPS exactly as today.**

Target file: `image_pro_sh_v3_para.py`. It is run by `run_para_video_pro.sh:59` with positional args, and that command line must keep working unchanged.

How GPS works in the script today:
- `get_gps_coords()` (`:133-160`) returns a time-based track `[(t_sec, lon, lat)]` from `exiftool -ee3 -n -G3 -s -GPSLatitude -GPSLongitude`. Here `t = (DocK-1) + j/rate`.
- `gps_at_frame()` (`:168`) bisects `coord_times` at `frame_idx/fps` and interpolates linearly.
- `tag_gps()` (`:182`) writes the EXIF, called from `stitch_frames` (`:763`, `:771`).

The swap therefore only needs to replace `coords` and `coord_times` with an RTK track in the same `(t_video, lon, lat)` form. `gps_at_frame`, `tag_gps` and everything downstream stay unchanged.

## Real data (checked)
- **Location:** the video folder `data/2026-10-18Alameda/` contains the CSV `path_export_2026-10-18T17-49-55.300Z.csv`. The CSV sits next to the videos, one per drive.
- **Header:** `timestamp,longitude,latitude,altitude,heading,speed,fix_quality,hdop,geoid_separation,satellites,accuracy`
- **Timestamps:** ISO UTC with `Z`, for example `2026-10-18T17:49:55.300Z`.
- **Rate and span:** 10 Hz, 18,101 rows, covering 17:49:55–18:20:05 UTC.
- **Fix quality:** `fix_quality` is **2 on every row** (DGPS/SBAS, not RTK fixed = 4 or float = 5). `accuracy` is empty.
- **GoPro times:** `GPSDateTime` per sample at 10 Hz (GPS9). Examples:
  - GX010292: 17:30:55–17:31:06 UTC, before the CSV starts, so it must fall back to GoPro.
  - GX010300: 17:57:19–17:57:34 UTC, inside the CSV.
- **Sync test on GX010300** (GoPro sample time compared with RTK time, median distance between the two positions):

  | RTK time shift | median distance |
  |---|---|
  | −1 s | 5.8 m |
  | −0.5 s | 2.3 m |
  | **0 s** | **1.47 m** |
  | +0.5 s | 4.7 m |
  | +1 s | 8.3 m |

  So the clocks agree with zero offset, and GoPro `GPSDateTime` plus RTK `timestamp` syncs correctly.

## Changes (all in `image_pro_sh_v3_para.py`)

### 1. GoPro UTC times: extend `get_gps_coords`
- Add `-GPSDateTime` to the exiftool call and extend the regex to capture it.
- Parse each `GPSDateTime` (exiftool `-n` gives `YYYY:MM:DD HH:MM:SS.sss`, UTC) to an epoch float.
- Return `coords` unchanged, plus `utc_offset = median(utc_epoch − t)` over the samples that have both values, or `None` if there are none.
- Keep the return compatible: `coords, gopro_utc_offset = get_gps_coords(video_path)` at the single call site (`:161`).

### 2. New `load_rtk_csv(path)`, returning `[(utc_epoch, lon, lat)]` or `None`
- Read with `csv.DictReader` and require the columns `timestamp`, `latitude` and `longitude`. If they are missing, the file is not an RTK export and the function returns `None`. This also makes it safe to scan every `*.csv` in the folder.
- **Time:** `datetime.fromisoformat(ts.replace('Z', '+00:00')).timestamp()`.
- **Fix filter:** if `fix_quality` is present, drop rows with 0 (no fix). Keep everything else, because this unit currently reports 2 everywhere. Print a count of each fix value, for example `fix_quality: {2: 18101}`, so it is visible whether a run was RTK fixed (4), float (5) or not RTK at all.
- Skip unparseable rows, sort by time, and return `None` if fewer than 2 usable rows.

### 3. New `find_rtk_coords(video_path, gopro_coords, gopro_utc_offset, video_length)`
1. **Requirements.** If `gopro_utc_offset is None`, return `None` and print "no GoPro GPS time; using GoPro GPS".
2. **Candidates.** Every `*.csv` in `os.path.dirname(video_path)`. This is the place to change once the CSV location is decided.
3. **Per candidate, convert to video time.** Load it and compute `t_video = utc − gopro_utc_offset + RTK_TIME_OFFSET`, where `RTK_TIME_OFFSET = 0.0` is a module constant for small latency tweaks.
4. **Coverage check.** Accept only if the samples cover at least 90% of `[0, video_length]` and no gap inside the video exceeds 1.0 s.
5. **Sanity check.** The median distance between RTK and GoPro positions at about 10 matched times must be under 15 m. This rejects the wrong day, time-zone or clock errors, and a CSV from another camera's run. Use a local haversine helper. `util/gps_pt_distances.py` has one, but copying 5 lines inline avoids an import-path dependency.
6. **Result.** Return the first passing track, trimmed to `[-1 s, video_length + 1 s]`, as `[(t_video, lon, lat)]`. Print why each candidate was rejected, and log the chosen source with `logging.info`.

### 3b. Lever arm: new `apply_lever_arm(track, LEVER_ARM_FT)`
- **Constant:** `LEVER_ARM_FT = 10.0` (module constant). Positive means the tagged road patch is **ahead** of the RTK antenna along the direction of travel.
- **When it runs:** on the accepted RTK track only, after the sanity check. The sanity check compares raw antenna positions against GoPro, so it is not affected. GoPro positions are never shifted.
- **Heading from the track:** for each sample, the bearing from the RTK position at `t−1 s` to `t+1 s` (interpolated), using a local equirectangular approximation.
  - If that displacement is under 0.5 m (stopped or creeping), reuse the last good heading.
  - Before the first good heading, use the first one found later in the track.
- **Shift:** move the point forward by `d = LEVER_ARM_FT × 0.3048` m:
  - `dlat = d·cos(h)/R`
  - `dlon = d·sin(h)/(R·cos(lat))`
- Print `Lever arm: 10.0 ft ahead`.

### 3c. Altitude
- **Track tuples:** become `(t, lon, lat, alt)`.
  - GoPro: `alt = None`.
  - RTK: the CSV `altitude`, written as-is. It is ellipsoid-like (about −29 m here), so a code comment notes this.
- **`gps_at_frame`:** returns `[lon, lat, alt]`. `alt` is interpolated when both neighbors have it; otherwise it is `None`.
- **`tag_gps`:** appends `-GPSAltitude={abs(alt)} -GPSAltitudeRef={1 if alt < 0 else 0}` when `alt` is not `None`. Existing callers use `[0]`/`[1]` only, so they are unaffected.
- **`get_gps_coords`:** gives GoPro tuples a 4th element `None`, so both sources have the same shape.

### 4. Wire-up
After `video_length` is known (`:211-212`), add:
```python
rtk_coords = find_rtk_coords(video_path, coords, gopro_utc_offset, video_length)
if rtk_coords:
    coords = rtk_coords
    print(f"GPS source: RTK ({len(coords)} samples)")
else:
    print("GPS source: GoPro")
coord_times = [c[0] for c in coords]
```
- Move the existing `coord_times = ...` line (`:166`) here.
- `gps_at_frame` / `tag_gps` stay unchanged.
- `tag_gps`'s exiftool call writes lat/lon to 7+ decimals. Check that exiftool keeps full precision; the `-n` default is fine for cm-level.

### Not changed
- The CLI args and `run_para_video_pro.sh`.
- The C++ `image_pro` and `review_app`, since they consume EXIF / `predict.csv` unchanged.

## Verification (using real data in `data/2026-10-18Alameda`)
1. **RTK used.** Run `python image_pro_sh_v3_para.py -a X -v data/2026-10-18Alameda/GX010300.MP4 -p rtktest True False`.
   - The log should say `GPS source: RTK (path_export_...csv)` and show `fix_quality: {2: …}`.
   - Check the tile EXIF with `exiftool -n -GPSLatitude -GPSLongitude outputimages/rtktest/GX010300.MP4/...`. Values should be within about 1–3 m of the GoPro track and match the RTK track at the same frame times.
2. **Fallback.** Run on `GX010292.MP4`, which was recorded before the CSV starts. It should print the rejection reason (coverage 0%) and `GPS source: GoPro`.
3. **No CSV.** Run on `data/2026-9-18Chico/GX010381.MP4`. It should print `GPS source: GoPro`, with tile EXIF identical to the current behavior.
4. **Wrong time.** Temporarily copy the CSV to a scratch folder with timestamps shifted by +1 h, together with a symlink to the video. It should be rejected (coverage or distance check), and GoPro should be used.

5. **Lever arm.** In run 1, compare each tile's tag against the raw RTK position at the same frame time. The distance should be 3.05 m ± 0.05 along the direction of travel. With `LEVER_ARM_FT = 0`, the tags should match raw RTK.
6. **Altitude.** In run 1, `exiftool -n -GPSAltitude -GPSAltitudeRef` on the tiles should show about 29 with Ref = 1 (below). Check that the `res_*.jpg` overlays carry it too, since EXIF is copied over. Tiles from the GoPro fallback should have no GPSAltitude.

## Timing note
Both sources take time from GNSS satellite UTC: GoPro per-sample `GPSDateTime` and the RTK `timestamp`. On GX010300 they agree at zero shift.

The remaining uncertainty is about 0.1 s in GoPro's placement of samples on the video timeline. `RTK_TIME_OFFSET` is available to adjust for it.
