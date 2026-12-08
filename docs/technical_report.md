# Infrared Video Editor — Technical Report & Presentation Guide

> **Note:** All architecture details, symbol names, test results, and benchmarks below reflect the implemented codebase (`ir-editor`) and measurements recorded on real MotionCam RAW (`.mcraw`) infrared footage.

---

## 1. Executive Summary

**`ir-editor`** is a spec-driven desktop and CLI infrared video editor built for raw MotionCam v3 (`.mcraw`) footage captured on a OnePlus 8 Pro (`in2023`, `cameraId: "4"`, 5 MP `2592×1944` 10-bit RGGB photochrom/IR sensor).

Key engineering highlights:
- **Zero-RAM-bloat random access:** Native C++17 `pybind11` decoder opens 2.3 GB `.mcraw` containers in **0.74 ms** and decodes frames at **221+ fps** sequential / **286+ fps** random access.
- **Linear `float32` 9-stage CV pipeline:** Physically ordered calibration, Bayer-domain repair, edge-aware or superpixel demosaicing, IR channel mixing / thermal LUTs, spatial/temporal denoising, dark-channel dehazing, and luminance-only Lab CLAHE.
- **Wavelength-aware IR adaptation (`590nm`, `720nm`, `850nm`, `950nm`):** Automatically inherited from folder structure (`videos/<wavelength>/*.mcraw`), with strict achromatic enforcement at `950nm`.
- **Non-blocking PySide6 GUI & FFmpeg exporter:** Latest-request-wins render worker, draggable Before/After split-view, live 256-bin R/G/B/Luma histogram, In/Out trim markers, `.irproj.json` sidecar persistence, and trimmed H.264 + 48 kHz AAC MP4 export.

---

## 2. System Architecture

```mermaid
flowchart LR
    Disk["mcraw File on Disk (1-2.3 GB)"] --> Cpp["C++ NativeDecoder (motioncam-decoder + pybind11)"]
    Cpp --> Cache["McrawClip + LRU Cache (16 RawFrames + 48 kHz Audio)"]
    Cache --> Pipe["9-Stage IR CV Pipeline (float32 NumPy + OpenCV)"]
    Config["GradeConfig + IR Filter Profile (590/720/850/950nm)"] --> Pipe
    Pipe --> RenderW["RenderWorker QThread (Latest-Request-Wins)"]
    RenderW --> GUI["PySide6 MainWindow (Viewport, Split-View, Histogram, Trim Bar)"]
    Pipe --> Export["FFmpeg MP4 Exporter (stdin rgb24 + padded WAV -> H.264 + AAC)"]
    CLI["Headless CLI (inspect, render-frame, export, gui)"] --> Cache
    CLI --> Export
```

### Module Responsibilities
| Layer | Module | Role |
| :--- | :--- | :--- |
| Native Decoder | [`cpp/mcraw_native.cpp`](../cpp/mcraw_native.cpp) | Thread-safe `motioncam::Decoder` wrapper with GIL release |
| Python Decoder | [`decoder.py`](../src/ir_editor/decoder.py) | `ClipInfo`, `RawFrame`, `McrawClip`, LRU cache, trimmed PCM audio |
| Filter & Config | [`config.py`](../src/ir_editor/pipeline/config.py) | `GradeConfig`, `IR_FILTER_PROFILES`, `infer_ir_filter_from_path()` |
| False-Color LUTs | [`luts.py`](../src/ir_editor/pipeline/luts.py) | 256-entry `ironbow`, `inferno`, `viridis`, `plasma`, `hot` colormaps |
| CV Pipeline | [`processor.py`](../src/ir_editor/pipeline/processor.py) | Deterministic 9-stage `process_frame()` + `compute_histogram()` |
| MP4 Exporter | [`mp4.py`](../src/ir_editor/export/mp4.py) | Trimmed RGB24 pipe + duration-matched WAV muxing via `ffmpeg` |
| Desktop UI | [`main_window.py`](../src/ir_editor/ui/main_window.py) | PySide6 window, filter locking, presets, shortcuts, export dialog |
| UI Widgets & Workers | [`widgets.py`](../src/ir_editor/ui/widgets.py), [`workers.py`](../src/ir_editor/ui/workers.py) | `VideoViewport`, `HistogramWidget`, `TrimRangeBar`, `RenderWorker`, `ExportWorker` |
| Sidecar Persistence | [`project_io.py`](../src/ir_editor/ui/project_io.py) | `.irproj.json` clip trim & grade state serialization |
| CLI Entrypoint | [`cli.py`](../src/ir_editor/cli.py) | `inspect`, `render-frame`, `export`, `gui` |

---

## 3. 9-Stage Infrared Computer Vision Pipeline

All pixel math stays in **linear `float32`** until final sRGB encoding, separating **RAW Bayer-domain** corrections from **RGB-domain** enhancements:

```mermaid
flowchart TD
    In["RawFrame uint16 RGGB (2592x1944)"] --> S1["1. Black/White Level Normalization (64..1023 -> float32)"]
    S1 --> S2["2. Per-Plane 3x3 Median Hot-Pixel Repair"]
    S2 --> S3["3. Bilinear 17x13 Lens Shading Correction"]
    S3 --> S4["4. Bayer Demosaic (2x2 Binning Preview / Edge-Aware Full-Res)"]
    S4 --> S5["5. IR White Balance (As-Shot / Gray World / Manual)"]
    S5 --> S6["6. Color Mode (3x3 Matrix + YIQ Hue/Sat / Monochrome / Thermal LUT)"]
    S6 --> S7["7. Motion-Aware Temporal + Bilateral Spatial Denoise"]
    S7 --> S8["8. Exposure, Highlights/Shadows, Downscaled Dark-Channel Dehaze, Lab CLAHE"]
    S8 --> S9["9. Unsharp Mask, Orientation, 4096-Entry sRGB uint8 Encode"]
```

### Key Algorithmic Details
- **Why per-plane RAW repair & vignetting?** Running median spike removal and `17×13` lens-shading gains on `[R, Gr, Gb, B]` sub-planes *before* demosaicing prevents hot pixels from bleeding into `3×3` neighbor demosaic halos and corrects sensor falloff linearly.
- **Dual-resolution demosaicing:** Preview (`scale=0.5`) bins each `2×2` RGGB quad directly into `(1296, 972, 3)` RGB (`3.8 ms`), eliminating false color moiré during scrubbing, while export (`scale=1.0`) uses OpenCV edge-aware demosaicing (`COLOR_BayerBG2RGB_EA`).
- **Fast Dark-Channel Prior Dehaze:** Estimates atmospheric veil and transmission on a `≤320 px` downscaled proxy before bilinear upsampling, cutting dehaze cost from `62.3 ms` to `17.1 ms` at preview resolution while producing smoother halo-free transitions.
- **Luminance-only CLAHE:** Enhances local contrast strictly on the `L` channel in CIE Lab (or directly on grayscale when `monochrome`/`950nm` is active), preventing color shifts.

---

## 4. Sensor Physics & IR Filter Adaptation

Empirical measurements on `VIDEO_20261130_115036.0.mcraw` (frame 112 under `gray_world` WB) revealed how the OnePlus 8 Pro Photochrom sensor responds across channels:

| Region | Linear Mean `(R, G, B)` | Gray-World Mean `(R, G, B)` | Spectral Interpretation |
| :--- | :--- | :--- | :--- |
| Sky | `(0.126, 0.069, 0.053)` | `(0.074, 0.069, 0.064)` | `R > B` (sky scatter dominates `R`) |
| Grass / Foliage | `(0.065, 0.042, 0.037)` | `(0.038, 0.042, 0.045)` | `B > R` (NIR reflectance leaks strongly into `B`) |

Because the sensor's linear `(R - B)` channel separation is subtle (`std ≈ 0.008–0.014`), a naive channel swap produces muted tints. The tuned `590nm` **Aerochrome** matrix (`[[-2.2, -0.3, 3.5], [0.85, 0.75, -0.60], [2.4, 0.25, -1.65]]`) amplifies `(B - R)` into crimson-red foliage and `(R - B)` into cyan-blue skies.

### Filter Profiles & Automatic Inheritance
| Filter | Physical Regime | Default Mode | UI & Pipeline Behavior |
| :--- | :--- | :--- | :--- |
| **`590nm`** | Visible red + NIR | `channel_mix` (`gray_world`) | Full color enabled; tuned Aerochrome defaults |
| **`720nm`** | Deep red edge + NIR | `channel_mix` (`as_shot`) | Full color enabled; channel swap & higher contrast/dehaze |
| **`850nm`** | Pure NIR (weak chroma) | `monochrome` | Equal Bayer photosite weights `(0.25, 0.50, 0.25)` for higher SNR |
| **`950nm`** | Deep NIR (no color) | `monochrome` (locked) | Skips chromatic WB, enforces `R == G == B` byte-for-byte, locks color controls in UI |

Clips organized under `videos/590nm/`, `videos/720nm/`, `videos/850nm/`, or `videos/950nm/` automatically inherit their filter in both the GUI and CLI unless overridden by a `.irproj.json` sidecar or explicit flags.

---

## 5. Verification & Benchmark Results

### Automated Test Suite
`uv run --offline pytest` — **28 passed in 19.41s**:
- Decoder open speed, random-access repeatability, LRU eviction, and trimmed 48 kHz PCM audio ([`test_decoder.py`](../tests/test_decoder.py))
- Calibration, hot-pixel spike/edge preservation, `17×13` vignetting, demosaic channel order, temporal denoising, LUT bounds, `950nm` zero-color guarantee, and folder inference ([`test_pipeline.py`](../tests/test_pipeline.py))
- Full-res 30-frame H.264 + AAC export verified via `ffprobe` and cooperative cancellation ([`test_export.py`](../tests/test_export.py))
- Offscreen PySide6 GUI preset switching, `950nm` control locking, Before/Split/Processed modes, trim markers, and sidecar persistence ([`test_ui.py`](../tests/test_ui.py))
- CLI `inspect` and `benchmark.py` smoke tests ([`test_cli_inspect.py`](../tests/test_cli_inspect.py), [`test_benchmark.py`](../tests/test_benchmark.py))

### CPU Performance Benchmark (`VIDEO_20261130_120030.0.mcraw` — 2351.7 MB, `2592×1944`, 802 frames)

| Metric | Measured Result |
| :--- | :--- |
| Container Index Open Time | **0.74 ms** |
| Uncached Sequential Decode | **4.52 ms/frame** (**221.29 fps**) |
| Uncached Random-Access Decode | **3.49 ms/frame** (**286.80 fps**) |
| Preview Pipeline (`aerochrome_foliage`, `scale=0.5`) | **86.73 ms/frame** (**11.53 fps**) |
| Full-Res Pipeline (`aerochrome_foliage`, `scale=1.0`) | **343.15 ms/frame** (**2.91 fps**) |
| Full-Res MP4 Export (100 frames, H.264 + AAC) | **43.24 s** (**2.31 fps**) |

```mermaid
xychart-beta
    title "Per-Stage Latency at 1/2 Res Preview vs Full Res (ms)"
    x-axis ["norm", "hotpx", "vign", "demos", "wb", "color", "spat", "tone", "dehaze", "clahe", "sharp", "enc"]
    y-axis "Latency (ms)" 0 --> 65
    bar [5.2, 5.6, 2.8, 3.8, 4.7, 1.7, 9.9, 10.4, 17.1, 9.2, 6.1, 10.2]
    line [5.5, 5.7, 2.5, 20.4, 17.5, 9.5, 35.0, 53.0, 61.1, 50.4, 33.3, 49.2]
```

> **Legend:** Bars show `scale=0.5` preview timings (`1296×972`) and the line shows `scale=1.0` full-resolution timings (`2592×1944`).

---

## 6. Presentation Slide Outline (7 Slides)

1. **Problem & Motivation:** Standard video editors cannot open `.mcraw` sensor containers or preserve linear near-IR dynamic range; goal is a spec-driven, CPU-first interactive IR editor.
2. **Dataset & Container Challenge:** 1–2.3 GB MotionCam v3 `.mcraw` clips (`2592×1944` 10-bit RGGB + `17×13` lens-shading maps + 48 kHz audio); solved via C++ tail-index seeking (`0.74 ms` open) + 16-frame LRU cache.
3. **System Architecture:** Clean separation across `decoder`, `pipeline`, `export`, `ui`, and `cli` using background `RenderWorker` (latest-request-wins) and `ExportWorker` threads.
4. **9-Stage IR CV Pipeline:** Walk through RAW-domain calibration (black level, per-plane median hot-pixel repair, lens shading) → dual-res demosaic → linear-light color/denoising/dehaze/CLAHE → sRGB LUT encode.
5. **IR Filter Physics (`590nm`–`950nm`):** Show sky vs. vegetation channel ratios on the OnePlus 8 Pro sensor, how `(B - R)` matrix amplification creates Kodak Aerochrome foliage, and why `950nm` enforces monochrome.
6. **Live Demo / UI & CLI:** Showcase Before/After split-view, live histogram, folder-inherited filter detection, trim markers, and `ir-editor export` + `ffprobe` verification.
7. **Evaluation & Benchmarks:** Present the 28-test verification suite and 2.3 GB clip CPU benchmark numbers (`221 fps` decode, `86.7 ms` preview, `43.2 s` for 100-frame full-res MP4 export).
