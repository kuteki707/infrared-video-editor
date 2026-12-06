# 03 — Desktop Editor UI, Export & CLI Spec

## 1. Architecture Overview
Keep the UI strictly decoupled from CV processing and export:
- `ir_editor.decoder` — `.mcraw` reader + LRU frame cache
- `ir_editor.pipeline` — `GradeConfig` + `process_frame()`
- `ir_editor.export` — FFmpeg MP4 exporter + audio muxer
- `ir_editor.cli` — Headless CLI (`inspect`, `render-frame`, `export`)
- `ir_editor.ui` — PySide6 desktop application consuming the above modules via worker threads

---

## 2. Desktop GUI Layout & Features (`PySide6`)

### 2.1 Main Window Regions
1. **Top Toolbar:**
   - `Open .mcraw...`, `Load Preset...`, `Save Preset...`, `Export MP4...`
   - **Before/After Toggle & Split-View Slider:**
     - Modes: `Processed`, `Before (Calibrated Linear)`, `Split Vertical (Draggable Divider)`.
   - **Preview Scale Indicator:** `1/2 Res (Fast)` during playback / `Full Res` toggle when paused.
2. **Center Viewport:**
   - Aspect-ratio-preserving image canvas with mouse-drag split divider (when Split-View is active) and zoom/pan or fit-to-window.
   - Displays current frame index, timestamp (`mm:ss.fff`), and render time (`ms`).
3. **Bottom Transport & Trim Timeline:**
   - Play / Pause (`Space`), Step Back/Forward (`Left` / `Right`), Jump to In/Out.
   - Scrub slider across `[0, frame_count - 1]`.
   - **Set In (`I`)** and **Set Out (`O`)** trim handles visually highlighted on the timeline bar (`trim_start_frame`, `trim_end_frame`), plus Reset Trim.
4. **Right Inspector Panel (Scrollable Tabs/Accordions):**
   - **Live Histogram / Channel Scopes:**
     - Real-time 256-bin R, G, B + Luminance overlay histogram computed from the current preview frame.
   - **Preset Picker:** Dropdown of built-in + user JSON presets.
   - **IR Filter Selector:** Dropdown/segmented selector for **`590nm`**, **`720nm`**, **`850nm`**, **`950nm`**. When opening a clip without an existing `.irproj.json` sidecar, the editor automatically inherits the filter wavelength from the parent folder path (e.g. `videos/950nm/clip.mcraw` -> `950nm`). Switching filters adapts pipeline defaults (color mode, luminance weights, channel mix/contrast) to the physical passband; selecting **`950nm`** enforces pure monochrome output and disables color-grading controls (Color Mode, Channel Mix, Hue, Saturation, White Balance).
   - **Collapsible Parameter Groups** matching `GradeConfig`:
     1. *Calibration & Repair:* Hot Pixel Threshold, Vignette Correction, White Balance (`As Shot` / `Gray World` / `Manual R, G, B`).
     2. *IR Color & LUTs:* Color Mode (`Channel Mix` / `Monochrome` / `False-Color LUT`), quick channel-swap button, 3×3 matrix / preset selector, Hue, Saturation, LUT selector.
     3. *Tone & Enhancement:* Exposure (EV), Highlights, Shadows, IR Dehaze, CLAHE Local Contrast.
     4. *Denoise & Detail:* Spatial Denoise, Temporal Denoise, Sharpening.
   - Reset button per group + global Reset.

### 2.2 Responsiveness & Threading Rules
- **Never decode or run CV filters on the Qt GUI thread.**
- Use a background `QThread` / `ThreadPoolExecutor` render worker with **latest-request-wins cancellation** (if the user drags a slider rapidly, drop stale queued slider updates and render only the latest state).
- Playback timer schedules frames at clip `fps` (or best-effort real-time with frame-drop if CPU lags), automatically updating the viewport and histogram.

---

## 3. Preset & Sidecar Persistence
- Presets saved as human-readable `.irgrade.json` files (`GradeConfig` serialized with `indent=2`).
- Optional per-clip sidecar file `<clip_name>.irproj.json` storing:
  - `clip_path`
  - `trim_start_frame`, `trim_end_frame`
  - `grade_config`
- Auto-detect sidecar on opening a `.mcraw` file (with prompt or automatic load).

---

## 4. MP4 Export Pipeline (`ir_editor.export`)
- **Format:** MP4 container (`H.264` via `libx264`, `yuv420p`, configurable `crf` default `18`, preset `medium`, `+faststart` for web/player compatibility).
- **Audio Muxing:**
  - Extract PCM audio from `.mcraw` strictly aligned to `[trim_start_frame, trim_end_frame]` timestamps.
  - Pipe or write temporary WAV (`48 kHz`, stereo, `int16`) and mux with FFmpeg (`-c:a aac -b:a 192k`) using `-shortest` / exact trim duration.
  - Handle clips with zero audio chunks gracefully (export video-only MP4 without crashing).
- **Streaming Pipe Architecture:**
  - Evaluate `process_frame(..., scale=1.0)` frame-by-frame over `[trim_start_frame, trim_end_frame]` and stream raw RGB24 bytes directly to `ffmpeg`'s `stdin` (`-f rawvideo -pix_fmt rgb24 -s WxH -r fps -i -`).
  - Report progress (`current_frame / total_frames`, ETA) to GUI progress dialog (with Cancel button) and CLI progress bar.

---

## 5. Headless CLI (`ir-editor`)
Expose a clean CLI entrypoint (via `pyproject.toml` `[project.scripts]`):
- `ir-editor inspect <file.mcraw>` — Print resolution, frame count, FPS, duration, audio info, and metadata summary.
- `ir-editor render-frame <file.mcraw> --frame 0 --preset <preset.json> --out frame.png` — Render a single full-res PNG for quick inspection/tests.
- `ir-editor export <file.mcraw> --out out.mp4 [--preset <preset.json>] [--start 0] [--end 150] [--crf 18]` — Full trimmed H.264 + audio export without launching Qt.
- `ir-editor gui [<file.mcraw>]` — Launch the PySide6 desktop app.

---

## 6. Acceptance Criteria
- Opening a `.mcraw` file in GUI displays frame 0, histogram, and timeline without blocking UI event loop.
- Dragging any CV slider updates preview + histogram smoothly (`< 100 ms` latency at `scale=0.5`) with Before/After split-view working interactively.
- Setting In/Out trim markers and exporting produces a playable `.mp4` verified by `ffprobe` (correct trimmed width/height, `h264`, `aac` 48 kHz audio stream, matching trimmed duration).
- Saving a `.irgrade.json` preset and applying it via `ir-editor export` produces identical frame output to the GUI export.
