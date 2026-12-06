# ASTM Distress Review (C++) on Windows: install guide

ASTM Distress Review is the desktop app for reviewing and correcting the pavement distresses that
`predict_v5_merge.py` finds. The C++ version runs on any 64-bit Windows 10 or 11 PC with **no Python
installed**. Its Segment Anything (SAM) tool uses the GPU when one is available and otherwise the CPU.

There are two parts:

- **Part A — build the package.** Done once, on one developer PC. It produces a `ASTMDistressReview` folder.
- **Part B — install on any PC.** Copy that folder and run it. Most people only need this part.

---

## Part B — install on any Windows PC

### Requirements

| | |
|---|---|
| Windows | 10 (version 1903 or newer) or 11, 64-bit |
| Disk | about 500 MB |
| RAM | 8 GB or more recommended (tall stitched frames are large) |
| GPU | optional. Any DirectX 12 GPU (NVIDIA, AMD or Intel) speeds up SAM. Without one, SAM runs on the CPU. |
| Admin rights | not needed |

### Steps

1. Get the zip (`ASTMDistressReview_<date>_<time>.zip`, for example `ASTMDistressReview_2026-10-8_1630.zip`) from whoever built
   it (Part A).
2. Right-click the zip, choose **Properties**, tick **Unblock** if it is shown, and click **OK**. Windows
   otherwise marks every file in it as downloaded from the internet.
3. Extract it to a folder you can write to, for example `C:\Tools\ASTMDistressReview`. Avoid
   `C:\Program Files`, which needs admin rights.
4. Double-click `ASTMDistressReview.exe`. If Windows SmartScreen says "Windows protected your PC", click
   **More info**, then **Run anyway**. This shows because the exe is not code-signed.
5. Optional: right-click `ASTMDistressReview.exe`, choose **Send to › Desktop (create shortcut)**.

Each time the app starts it asks **Who is reviewing?** Pick your name from the list or type it. Several
people can share one PC or Windows account; use *File › Switch User* (Ctrl+Shift+U) to hand over without
restarting. The name is stored with every review, and the **User** column of the *Distresses* panel shows
who last added or changed each polygon (first 4 letters; `AI` = not changed). Then use
*File › Open* to pick a `Results_<date>` folder, or a folder that contains several of them.

### New in this version

- **Hide single polygons (view only):** select polygons and press **Shift+H** to hide them on the current
  frame, for example a large Weather-M that covers the distresses you want to click. **Ctrl+Shift+H**
  shows them again; so does the 👁 button on each row of the *Distresses* panel. Nothing is deleted:
  labels, quantities and exports do not change. Select All and Polygon Delete skip hidden polygons, and
  every polygon shows again when you change frames.
- ***File › Update Prediction Images*** asks for **Reviewed only** or **All frames**. All frames redraws
  every `res_*.jpg` overlay from the reviewed labels, or the AI labels when a frame has none, so the
  overlays match the labels again. Frames with no AI label file are skipped and listed at the end.
- **Merge** (toolbar, right of *Restore AI*): select polygons of the same class that overlap
  (Ctrl+click adds to the selection) and click *Merge* to join them into one. One merge is one undo step.
- **Distance (D):** click two points to measure between them in feet and inches (100 px = 1 ft).
  Right-click or Esc clears it. It changes no labels.

*Help › Keyboard Shortcuts* (F11) lists every shortcut.

### Check that SAM works

1. Open a Results folder, press **M** (SAM tool), and click on a distress.
2. The bottom-right of the status bar shows which device SAM is using:
   - `SAM 2.1 base+ • GPU • 25 ms`: running on the graphics card.
   - `SAM 2.1 base+ • CPU • 60 ms`: running on the processor. It works, but each new view takes a few
     seconds to prepare. Hover over the text to see why the GPU was not used.
3. *File › Settings › Segment Anything* lets you pick:
   - **Model:** *SAM 2.1 tiny* is about twice as fast on a CPU, with slightly rougher outlines.
   - **Device:** *Auto* (default), *GPU*, or *CPU only*.

### What's in the folder

| | |
|---|---|
| `ASTMDistressReview.exe` | the app |
| `*.dll`, `platforms\`, `styles\`, `imageformats\` | Qt, OpenCV, ONNX Runtime, DirectML and Microsoft C++ runtime libraries. Keep them next to the exe. |
| `models\sam2.1_*.onnx`, `.json` | the SAM model files |
| `sam_probe.exe` | a command-line SAM test, for troubleshooting only |

### Where your data goes

- Reviews are written **into each Results folder**: `labels_reviewed\`, `review_status.json`, and
  `predict_reviewed.csv/.json` when you export. The AI results (`images\`, `labels\`, `predict.csv`) are never changed.
- Personal settings (reviewer name, window layout, options) are stored in the registry under
  `HKEY_CURRENT_USER\Software\ASTM\ASTMDistressReview`. On its first start the app copies the settings of the earlier
  "Distress Review" (`HKEY_CURRENT_USER\Software\MTC\DistressReview`) if it finds them.
- The Python and C++ apps read and write the same files, so a team can use either one on the same folders.

### Update or uninstall

- **Update:** close the app, delete the old folder, and extract the new zip in its place. Your reviews
  are in the Results folders and your settings are in the registry, so neither is lost.
- **Uninstall:** delete the folder. To also remove the settings, delete the registry key above, or run
  `reg delete HKCU\Software\ASTM\ASTMDistressReview /f`.

### Troubleshooting

| Problem | Fix |
|---|---|
| "The code execution cannot proceed because *something*.dll was not found" | The folder is incomplete, or the exe was copied without its DLLs. Extract the whole zip again and start the exe from inside that folder. |
| "This application failed to start because no Qt platform plugin could be initialized" | The `platforms\` subfolder is missing. Extract the whole zip again. |
| SAM always runs on the CPU although the PC has a GPU | Update the graphics driver from NVIDIA, AMD or Intel. Remote desktop sessions and some virtual machines have no DirectX 12 GPU, so the CPU is expected there. Hover over the SAM status text for the exact reason. |
| The SAM button is greyed out, or "SAM model not found" | The `models\` folder is missing or incomplete. It needs `sam2.1_b.encoder.onnx`, `sam2.1_b.decoder_multi.onnx`, `sam2.1_b.decoder_single.onnx` (or the `sam2.1_t` set). You can also point *File › Settings › Model folder* at a folder that has them. |
| SAM outlines have too many points, ragged edges or holes | Move the *SAM detail* slider on the toolbar toward *Rough* (or press **[**); the preview updates immediately. **]** or moving it toward *Fine* follows the mask more closely. Holes are always filled. |
| SAM is slow | On a CPU, preparing a new view takes a few seconds; clicks after that are fast. Choose *SAM 2.1 tiny* in Settings, or zoom in so a smaller region is prepared. |
| "This version of ASTM Distress Review expired on …" | The package has reached its expiry date. Get a new package from the person named in the message, and extract it over the old folder (see *Update or uninstall*). |
| "The date on this PC (…) is earlier than the date ASTM Distress Review was last used …" | The Windows clock is wrong. Open *Settings › Time & language › Date & time*, turn on *Set time automatically* (or set the correct date), then start the app again. |
| "ASTM Distress Review's license data on this PC was modified" | Contact the person who gave you the app. |
| The window opens off-screen or is huge | *Window › Normal Size (fit screen)*, or **Ctrl+Shift+0**. |
| Test SAM without the UI | Open a Command Prompt in the app folder and run `sam_probe.exe D:\path\to\image.jpg 600,600 --device gpu`. It prints the device used, timings, and the result. |

---

## Part A — build the package (once, on a developer PC)

This needs a PC with internet access and about 30 GB free (vcpkg builds Qt and OpenCV from source; the
first build takes 1–2 hours).

### 1. Install the tools

1. **Visual Studio 2022**, the Microsoft C++ compiler. Its installer also provides CMake and Git.

   **Which edition.** The build is set up for **Visual Studio 2022** specifically (the `windows` preset
   names the "Visual Studio 17 2022" generator). Do not pick a newer Visual Studio unless you also change
   `generator` in `CMakePresets.json`. Any edition works:
   - *Community* (free): for individuals, and for organizations with up to 250 PCs or $1 million a year in revenue.
   - *Professional* / *Enterprise*: if your organization is larger than that.
   - *Build Tools for Visual Studio 2022*: compiler only, no editor, and the same license terms. Use it
     on a dedicated build PC. The steps below are the same; the workload is called *Desktop development
     with C++* there too.

   **Download.** Go to <https://visualstudio.microsoft.com/vs/older-downloads/>, expand *2022*, and
   download the edition you chose. That page needs a free Microsoft account. Current links are also on
   <https://visualstudio.microsoft.com/downloads/>.

   **Install.**
   1. Run the downloaded `vs_BuildTools.exe`and accept the prompts. It
      downloads the *Visual Studio Installer* first.
   2. On the **Workloads** tab, tick **Desktop development with C++**.
   3. In the **Installation details** panel on the right, under *Desktop development with C++*, make
      sure these are ticked. Most are ticked by default; the last two usually are not:

      | Component | Why |
      |---|---|
      | MSVC v143 – VS 2022 C++ x64/x86 build tools (Latest) | the compiler |
      | Windows 11 SDK (10.0.22621.0 or newer) | Windows headers, including `DirectML.h` for the GPU |
      | C++ CMake tools for Windows | provides `cmake` and `ninja` |
      | vcpkg package manager | builds Qt and OpenCV (see step 2) |

   4. On the **Individual components** tab, search for and tick **Git for Windows**. Skip it if Git is
      already installed; check with `git --version` in a Command Prompt.
   5. On the **Language packs** tab, make sure **English** is ticked, even if you also use another
      language. vcpkg reads the compiler's English messages and fails without this pack.
   6. Click **Install** (bottom right). It needs about 8–10 GB and takes 15–45 minutes, depending on the
      connection. Restart Windows if the installer asks you to.

   **Already have Visual Studio 2022?** Open the *Visual Studio Installer* from the Start menu, click
   **Modify** next to *Visual Studio 2022*, and check steps 2–5 above. Click **Update** first if an
   update is offered: vcpkg's Qt needs a recent 17.x version (17.10 or newer).

   **Check the install.** From the Start menu, open **x64 Native Tools Command Prompt for VS 2022**
   (type "x64 native" in the Start menu search). Use this prompt, not the ordinary Command Prompt, for
   every command in this guide; it puts the compiler, CMake and Git on the `PATH`. Then run:

   ```bat
   cl
   cmake --version
   git --version
   ```

   - `cl` prints `Microsoft (R) C/C++ Optimizing Compiler Version 19.4x ... for x64`. If it says x86,
     you opened the plain *Developer Command Prompt*. Open the *x64 Native Tools* one instead.
   - `cmake` should be version 3.21 or newer.
   - If a command is "not recognized", the matching component in step 3 or 4 was not installed. Go back
     to *Modify* in the Visual Studio Installer.
2. **vcpkg** (the C++ package manager). Visual Studio 2022 17.6 and newer bundles it; the component is
   *vcpkg package manager* in the component table above, and it is usually already ticked. The x64 Native Tools prompt
   sets `VCPKG_ROOT` to that copy (`...\VC\vcpkg`), and the build uses it. Check it with:
   ```bat
   echo %VCPKG_ROOT%
   ```
   It should print a folder ending in `\VC\vcpkg`. `vcpkg.json` pins the package versions (its
   `builtin-baseline`), so every build PC gets the same Qt and OpenCV.

   Only if `%VCPKG_ROOT%` is empty (an older Visual Studio without the component), install vcpkg separately:
   ```bat
   git clone https://github.com/microsoft/vcpkg C:\vcpkg
   C:\vcpkg\bootstrap-vcpkg.bat
   setx VCPKG_ROOT C:\vcpkg
   ```
   Close and reopen the prompt so `VCPKG_ROOT` is set.
3. The needed parts of the repository `lnx-astm-distress-id`, copied to a short path without spaces such
   as `C:\lnx-astm-distress-id`. vcpkg builds in deep subfolders and fails on long paths. Keep this layout:

   ```
   C:\lnx-astm-distress-id\
   ├─ cpp\astm_review_app\        required: the app sources (skip its build\ and third_party\, which are Linux-only)
   ├─ cpp\astm_review_app\models\ required: sam2.1_b.* SAM files (.onnx + .json); sam2.1_t.* optional
   └─ outputimages\2026-9-18Chico\GX010382.MP4\processed_frames\Results_09-22-2026\   optional: sample data for ctest
   ```

   The rest of the repository (pipeline scripts, notebooks, venvs, `cpp\third_party`) is not needed.
   From the WSL machine, a Windows Command Prompt can copy exactly this:
   To pick up the change on the Windows PC, copy cpp\astm_review_app over again (the first robocopy line), then configure and build.
   ```bat
   set SRC=\\wsl$\Ubuntu\home\dxcheng\lnx-astm-distress-id
   set DST=C:\lnx-astm-distress-id
   robocopy %SRC%\cpp\astm_review_app %DST%\cpp\astm_review_app /E /XD build third_party dist models
   robocopy %SRC%\cpp\astm_review_app\models %DST%\cpp\astm_review_app\models sam2.1_b.* sam2.1_t.* /XF *.pt *.npz
   robocopy %SRC%\outputimages\2026-9-18Chico\GX010382.MP4\processed_frames\Results_09-22-2026 %DST%\outputimages\2026-9-18Chico\GX010382.MP4\processed_frames\Results_09-22-2026 /E /XD labels_reviewed /XF review_status.json predict_reviewed.*
   ```

   For a different build PC, set `DST` to a USB drive or network share and copy that folder to `C:\` there.

### 2. Get the SAM model files

The app needs the ONNX files made by `cpp/tools/export_sam2_to_onnx.py`. They were already exported on
the Linux machine into `cpp/astm_review_app/models/`:

```
sam2.1_b.encoder.onnx  sam2.1_b.decoder_multi.onnx  sam2.1_b.decoder_single.onnx  sam2.1_b.json
sam2.1_t.encoder.onnx  sam2.1_t.decoder_multi.onnx  sam2.1_t.decoder_single.onnx  sam2.1_t.json   (optional)
```

They are not in git (about 300 MB for base+, 140 MB for tiny). Copy them into `cpp\astm_review_app\models\` of the
repository on the Windows PC. To create them again instead, see "SAM: models and devices" in
[README.md](README.md).

### 3. Build

In the *x64 Native Tools Command Prompt for VS 2022*:
```bat
cd lnx-astm-distress-id\cpp\astm_review_app
powershell -ExecutionPolicy Bypass -File tools\fetch_windows_deps.ps1
cmake --preset windows
cmake --build --preset windows
```

- `fetch_windows_deps.ps1` downloads ONNX Runtime (DirectML build) and DirectML into `third_party\`.
- `cmake --preset windows` lets vcpkg build Qt 6 and OpenCV. This is the slow step, and only the first time.

Optional check before packaging (runs the unit tests and a scripted UI test on the sample data, if
`outputimages\` is present):

```bat
ctest --test-dir build\windows -C Release --output-on-failure
```

The UI test opens the app window for about a minute and clicks through it by itself (SAM, adding
polygons, export). Don't use the mouse or keyboard until it closes.

### Expiry date

Each package stops working **after 2027-05-31** (the `windows` preset in `CMakePresets.json` sets
`DR_EXPIRES_ON`). After that, the
app shows "This version of ASTM Distress Review expired on …" and closes. Reviews already saved are not affected.
The configure output shows the setting, and *Help › About* in the app shows the exact date:

```
-- ASTM Distress Review expires on 2027-05-31
```

To change it, add options to the configure command:

| Command | Effect |
|---|---|
| `cmake --preset windows -DDR_EXPIRES_ON=2027-12-31` | expires after a different date |
| `cmake --preset windows -DDR_EXPIRES_ON= -DDR_VALID_DAYS=180` | expires 180 days after today |
| `cmake --preset windows -DDR_VALID_DAYS=0 -DDR_EXPIRES_ON=` | never expires |
| `cmake --preset windows -DDR_EXPIRY_CONTACT="Ding Cheng (ding.cheng@...)"` | who the expiry message tells people to contact |

These values are remembered in `build\windows`, except `DR_EXPIRES_ON`: the preset sets it back to
2027-05-31 on every `cmake --preset windows`, so pass `-DDR_EXPIRES_ON=...` each time you want a different date.
To change the default date for everyone, edit `DR_EXPIRES_ON` in `CMakePresets.json`.
**The build date is taken when cmake configures**, so always re-run `cmake --preset windows` before
building a package to hand out. Otherwise a rebuild keeps the old date.

Users cannot extend the period by setting the PC clock back. The app remembers the latest date it has
seen, in a signed record in the registry and in `%LOCALAPPDATA%\ASTM\ASTM Distress Review\`, and it also
reads the review dates in the Results folders. If the clock is more than 2 days behind that date, it
refuses to start and asks for the clock to be corrected. This deters casual workarounds, but it is not
copy protection: a determined person could still modify the exe.

If an administrator ever needs to reset this on a PC (for example after the clock was accidentally set
far into the future), close the app and delete the `cpp_lic` values under
`HKEY_CURRENT_USER\Software\ASTM\ASTMDistressReview` and the `state-*.dat` file in
`%LOCALAPPDATA%\ASTM\ASTM Distress Review\`.

### 4. Package

```bat
cmake --install build\windows --config Release --prefix dist\ASTMDistressReview
powershell -NoProfile "Compress-Archive -Path dist\ASTMDistressReview -DestinationPath ('dist\ASTMDistressReview_' + (Get-Date -Format 'yyyy-M-d_HHmm') + '.zip') -Force"
```

`dist\ASTMDistressReview\` now holds the exe, all DLLs (including the Microsoft C++ runtime), and `models\`.

Before sending out the zip, test it on a **different** PC, or at least from a different folder: extract
it and run through "Check that SAM works" above. `ASTMDistressReview_<date>_<time>.zip` (the build date and
24-hour time, for example `ASTMDistressReview_2026-10-8_1630.zip`) is what you hand to people for Part B. Older
zips stay next to it, including earlier builds from the same day, so you can tell versions apart.

### Rebuild summary (after code changes, or for a new expiry period)

1. **Copy the updated sources** from WSL. In a Windows Command Prompt:
   ```bat
   set SRC=\\wsl$\Ubuntu\home\dxcheng\lnx-astm-distress-id
   set DST=C:\lnx-astm-distress-id
   robocopy %SRC%\cpp\astm_review_app %DST%\cpp\astm_review_app /E /XD build third_party dist models
   robocopy %SRC%\cpp\astm_review_app\models %DST%\cpp\astm_review_app\models sam2.1_b.* sam2.1_t.* /XF *.pt *.npz
   ```
   `/XD` leaves the Windows `build`, `third_party` and `dist` folders alone. The second line copies only
   the SAM `.onnx` and `.json` files the package needs (it skips the large `.pt` weights), so the zip
   always has the current models. Without it, `models\` stays empty and the zip ships without SAM.

2. **Configure and build.** In the *x64 Native Tools Command Prompt for VS 2022*:
   ```bat
   cd C:\lnx-astm-distress-id\cpp\astm_review_app
   cmake --preset windows
   cmake --build --preset windows
   ```
   Always run `cmake --preset windows`: it sets the build date that the expiry period counts from.
   Qt and OpenCV are cached by vcpkg, so this takes a minute or two.

3. **Package**, in the same prompt:
   ```bat
   rmdir /s /q dist\ASTMDistressReview
   cmake --install build\windows --config Release --prefix dist\ASTMDistressReview
   powershell -NoProfile "Compress-Archive -Path dist\ASTMDistressReview -DestinationPath ('dist\ASTMDistressReview_' + (Get-Date -Format 'yyyy-M-d_HHmm') + '.zip') -Force"
   ```
   Hand out `dist\ASTMDistressReview_<date>_<time>.zip` (Part B). Deleting the old folder first keeps leftover files from
   earlier builds out of the zip. `rmdir` reports "cannot find" the first time; that's fine.
