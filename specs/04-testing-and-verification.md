# 04 — Testing, Verification & Benchmarking Spec

## 1. Test Pyramid (`pytest`)

### 1.1 Unit Tests (Synthetic Data — Fast, Always Run)
- **Bayer & Calibration:** Verify black/white level normalization, clamp behavior, and `17×13` lens shading map upsampling against known synthetic ramps.
- **Hot Pixel Repair:** Inject synthetic single-pixel spikes (`1.0` in a `0.1` neighborhood) on one Bayer plane; assert spike suppression while preserving step edges.
- **White Balance & Channel Matrix:** Verify identity matrix = no-op, R/B swap swaps channels exactly, monochrome weights sum properly, and LUT mapping handles `0.0` and `1.0` bounds without NaNs.
- **Dehaze, CLAHE & Denoising:** Assert output shapes, `uint8` bounds, determinism, and zero NaN/Inf on synthetic noisy/hazy test images (including constant/flat black and white edge cases).
- **Config Serialization:** Round-trip `GradeConfig` -> JSON -> `GradeConfig` preserves all fields and defaults.

### 1.2 Integration Tests (Real `.mcraw` Clips in `videos/`)
Mark slow/media-dependent tests cleanly or auto-skip only if `videos/` is absent (in this workspace they should run and pass):
- **Decoder Smoke Test:** Open `videos/VIDEO_20261130_115036.0.mcraw`, assert `width == 2592`, `height == 1944`, `frame_count > 10`, `fps > 0`, valid `int16` stereo audio.
- **Random Access Consistency:** Decode frame `0`, frame `N//2`, frame `0` again; assert byte-exact repeatability.
- **CLI Export Integration Test:** Run `ir-editor export` on a short 30-frame slice (`--start 0 --end 30`) to a temp `.mp4`, then inspect the output with `ffprobe -v error -show_streams -show_format` to assert:
  - Video stream: `codec_name == "h264"`, expected dimensions (accounting for orientation), frame count `== 30` (or `nb_read_frames == 30`).
  - Audio stream: `codec_name == "aac"`, `sample_rate == "48000"`, `channels == 2`.
- **GUI Smoke Test:** Instantiate main window offscreen (`QT_QPA_PLATFORM=offscreen`), load a `.mcraw` clip, apply each built-in preset, toggle split-view, and verify no exceptions occur.

---

## 2. Performance Benchmarks (`scripts/benchmark.py`)
Measure and report (with reproducible JSON/table output for the uni project report):
1. **Index Open Time:** Target `< 300 ms` on a ~1.2–2.3 GB `.mcraw` file.
2. **Decode Throughput:** Frames/sec for sequential and random-access `McrawClip.get_frame()`.
3. **Pipeline Latency (`scale=0.5` vs `scale=1.0`):** Per-stage timing breakdown (Demosaic, Vignette, Hot-Pixel, Color Mix, Denoise, Dehaze, CLAHE, Sharpen) so bottlenecks are observable.
4. **End-to-End Export Speed:** Effective fps for exporting 100 full-res frames to H.264 MP4.

---

## 3. Definition of Done (Per Milestone)
A milestone is complete only when:
1. Code matches the contracts in `specs/01`–`specs/03`.
2. All `pytest` unit & integration tests pass after the final edit without relaxed assertions or skipped checks.
3. Any CLI/GUI changes are verified directly against real footage in `videos/`.
