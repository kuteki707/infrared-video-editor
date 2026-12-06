# 00 — Project Overview & Scope

## 1. Purpose
Build an **Interactive Infrared Video Editor** for a university Computer Vision project, tailored to MotionCam RAW (`.mcraw`) infrared footage captured on a OnePlus 8 Pro (`in2023`, `cameraId: "4"`, 5 MP RGGB photochrom/IR sensor).

The system is developed strictly **spec-first** in modular vertical slices, prioritizing:
- Accurate 10-bit/16-bit RAW decoding and radiometric/colorimetric calibration.
- Interpretable, classic Computer Vision algorithms for infrared enhancement and false-color rendering.
- Responsive single-clip scrubbing and grading on CPU hardware.
- Reproducible headless CLI execution and automated verification against real `.mcraw` clips.

---

## 2. Dataset Baseline (Observed)
Sample footage in `videos/` consists of 9 `.mcraw` files (880 MB – 2.3 GB each, ~12 GB total) with the following observed container properties:
- **Container:** MotionCam v3 (`magic = b"MOTION \x03"`)
- **Sensor / Resolution:** `2592 × 1944`, `pixelFormat = raw16`, `sensorArrangment = "rggb"` (note MotionCam spelling)
- **Bit Depth & Levels:** 10-bit effective (`blackLevel = [64, 64, 64, 64]`, `whiteLevel = 1023`)
- **Compression:** `isCompressed = True`, `compressionType = 6`
- **Metadata:** Per-frame `timestamp` (ns), `iso`, `exposureTime`, `orientation`, `asShotNeutral`, and `17 × 13` 4-channel `lensShadingMap`
- **Audio:** Interleaved stereo 16-bit PCM (`48000 Hz`, `2 channels`)

---

## 3. Tech Stack
- **Package & Environment Manager:** `uv` (Python 3.12+)
- **Desktop GUI:** `PySide6` (Qt 6)
- **CV & Numerical Engine:** `numpy`, `opencv-python` (CPU multithreaded), `scipy` (where helpful)
- **Native Decoder Extension:** C++17 (`CMake` + `pybind11` or `nanobind`) for `.mcraw` container indexing, `compressionType = 6` RAW decompression, and audio extraction
- **Video/Audio Muxing & Export:** `ffmpeg` (subprocess pipe for H.264 + AAC/MP4)
- **Testing:** `pytest`

---

## 4. Scope Boundaries

### In Scope
- Single-clip workflow: open one `.mcraw` file at a time.
- Random-access frame decoding with LRU cache + downscaled preview proxy for smooth scrubbing.
- Non-destructive IR Computer Vision pipeline (calibration, demosaicing, white balance, channel mixing/LUTs, denoising, tone mapping/dehazing, sharpening).
- Desktop GUI with video viewport, play/pause/scrub, **In/Out trim markers**, **Before/After split-view**, **live R/G/B/Luma histogram**, parameter controls, and **preset/sidecar JSON save & load**.
- Export trimmed segment with applied pipeline to **MP4 (H.264 + muxed 48 kHz audio)**.
- **Headless CLI** (`ir-editor export ...`, `ir-editor inspect ...`) for reproducible batch processing and grading evaluation.

### Out of Scope (Non-Goals)
- Multi-clip or multi-track NLE timelines, crossfades, and parameter keyframe animation curves.
- Deep-learning/neural colorization or super-resolution models.
- GPU/CUDA/OpenGL shader pipelines (CPU-first; Qt/OpenCV handle display blitting).
- Still-image DNG/TIFF sequence export or standalone audio-track editing.

---

## 5. Development Milestones (Vertical Slices)
1. **Milestone 1 — `.mcraw` Decoder & Inspector:** Native C++ indexer/decoder + Python bindings + CLI `inspect` command.
2. **Milestone 2 — Core IR CV Pipeline:** Deterministic float32 frame pipeline + unit tests + CLI single-frame/video render.
3. **Milestone 3 — FFmpeg MP4 Exporter:** Frame-accurate trim range + audio sync + H.264 MP4 output.
4. **Milestone 4 — PySide6 Desktop Editor:** Player, trim bar, live controls, Before/After split-view, histogram, and JSON presets.
5. **Milestone 5 — Hardening & Benchmarks:** Regression tests, performance profiling on 2 GB clips, and documentation.
