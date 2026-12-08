# Infrared Video Editor (`ir-editor`)

Spec-driven desktop and CLI infrared video editor for MotionCam RAW (`.mcraw`) footage.

## Specifications
See `specs/` for the architecture and milestone contracts:
- [00-overview.md](specs/00-overview.md) — Scope, tech stack, milestones
- [01-mcraw-decoder.md](specs/01-mcraw-decoder.md) — Native C++ `.mcraw` decoder & Python cache API
- [02-ir-cv-pipeline.md](specs/02-ir-cv-pipeline.md) — Non-destructive 9-stage IR Computer Vision pipeline
- [03-editor-ui-and-export.md](specs/03-editor-ui-and-export.md) — PySide6 GUI, FFmpeg MP4 export & CLI
- [04-testing-and-verification.md](specs/04-testing-and-verification.md) — Test pyramid & benchmarks
- [technical_report.md](docs/technical_report.md) — Architecture diagrams, CV pipeline breakdown, IR filter physics & presentation guide

## Features
- **Fast Native `.mcraw` Decoding:** C++17 `pybind11` wrapper around `motioncam-decoder` with random-access frame indexing, LRU frame cache, and 48 kHz stereo PCM audio extraction.
- **9-Stage `float32` IR Computer Vision Pipeline:**
  1. Per-channel black/white normalization
  2. Bayer-plane `3×3` median hot-pixel repair
  3. `17×13` bilinear lens-shading / vignette correction
  4. `2×2` preview binning / full-res edge-aware Bayer demosaicing
  5. IR white balance (`as_shot`, `gray_world`, `manual`)
  6. Color modes: `channel_mix` (editable `3×3` matrix + hue/saturation), `monochrome`, and `false_color_lut` (`ironbow`, `inferno`, `viridis`, `plasma`, `hot`)
  7. Spatial bilateral + motion-aware temporal denoising
  8. Exposure, highlights/shadows, dark-channel IR dehazing, and Lab luminance CLAHE
  9. Unsharp masking, orientation handling, and 4096-entry sRGB encoding
- **IR Filter Adaptation (`590nm`, `720nm`, `850nm`, `950nm`):**
  - Automatically inherits the filter wavelength when clips are organized into filter folders (e.g. `videos/590nm/*.mcraw`, `videos/950nm/*.mcraw`), unless overridden by a saved `.irproj.json` sidecar or explicit CLI `--ir-filter` / `--preset`.
  - Adapts pipeline defaults to the mounted IR passband filter.
  - **`950nm`** enforces pure monochrome output (equal Bayer photosite averaging) and disables color-grading controls in the GUI.
- **Desktop GUI (`PySide6`):** Before/After/Split viewport, live R/G/B/Luma histogram, In/Out trim markers, `.irgrade.json` presets & `.irproj.json` sidecar persistence, non-blocking render/export worker threads.
- **Headless CLI & FFmpeg Export:** Trimmed full-res H.264 + AAC MP4 export.

## Setup
```bash
uv sync --dev
```

## Usage

### Desktop GUI
```bash
uv run ir-editor gui videos/590nm/VIDEO_20261130_115036.0.mcraw
```
Keyboard shortcuts: `Space` (Play/Pause), `Left`/`Right` (Step frame), `I` (Set In), `O` (Set Out).

### Headless CLI
```bash
# Inspect clip metadata
uv run ir-editor inspect videos/590nm/VIDEO_20261130_115036.0.mcraw

# Render a single frame to PNG
uv run ir-editor render-frame videos/590nm/VIDEO_20261130_115036.0.mcraw --frame 0 --preset aerochrome_foliage --out out.png

# Automatically inherits 950nm monochrome adaptation from folder name
uv run ir-editor render-frame videos/950nm/VIDEO_20261130_120131.0.mcraw --frame 0 --out out_950.png

# Export trimmed segment to H.264 MP4 + AAC audio
uv run ir-editor export videos/590nm/VIDEO_20261130_115036.0.mcraw --out trimmed.mp4 --preset aerochrome_foliage --start 0 --end 120
```

## Testing & Benchmarks
```bash
# Run unit & integration test suite
uv run pytest

# Run CPU decoder, pipeline, and 100-frame MP4 export benchmark
uv run python scripts/benchmark.py --json benchmark_report.json
```
