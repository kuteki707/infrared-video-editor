# 01 — `.mcraw` Decoder & Media Indexing Spec

## 1. Goals
Provide fast, memory-safe random access to video frames, per-frame metadata, and stereo PCM audio from multi-gigabyte MotionCam v3 `.mcraw` files without loading the entire file into RAM.

---

## 2. Container Format Summary (Observed in `videos/`)
Every `.mcraw` file starts with an 8-byte magic header followed by length-prefixed records:
- **File Header:** `8 bytes` — `b"MOTION \x03"`
- **Record Header:** `<II` (little-endian `uint32 item_type`, `uint32 item_size`), followed by `item_size` bytes of payload.
- **Observed `item_type` values:**
  - `3`: UTF-8 JSON metadata. First record (`offset = 8`) is **container metadata** (`deviceSpecificProfile`, `sensorArrangment`, `blackLevel`, `whiteLevel`, `colorMatrix*`, `forwardMatrix*`, `extraData`). Subsequent type-`3` records are **per-frame metadata** (`width`, `height`, `compressionType`, `timestamp`, `lensShadingMap`, `dynamicBlackLevel`, `dynamicWhiteLevel`, `asShotNeutral`, `orientation`, etc.).
  - `2`: Compressed raw frame payload corresponding to the preceding frame metadata.
  - `5`: Interleaved 16-bit signed PCM audio chunk (`48000 Hz`, stereo).
  - `4` + tail index: Offset index block near EOF (`BUFFER_INDEX` / `OFFSET_MAP`).

> **Note:** On open, the decoder should first try reading the tail offset index if present, and fall back to a fast linear header-seek scan (`fseek` skipping `item_size` bytes—never reading frame payloads during indexing) to build the frame offset table in `< 150 ms` for a 2 GB file.

---

## 3. Native C++ Module (`mcraw_native`)

### 3.1 Responsibilities
1. **Container Indexing (`open`):**
   - Parse container JSON metadata.
   - Build a sorted vector of `FrameIndexEntry { frame_idx, meta_offset, meta_size, data_offset, data_size, timestamp_ns }` and `AudioChunkEntry { offset, size }`.
   - Compute frame rate statistics: nominal FPS from median `delta(timestamp_ns)`, total duration, and total frame count.
2. **Frame Decoding (`decode_frame`):**
   - Seek to `meta_offset` + `data_offset`, read only that single frame.
   - Decompress `compressionType == 6` (MotionCam's lossless/bitpacked Bayer compression—reference MotionCam's open-source `motioncam-decoder` bit-unpacking/predictor logic; also support uncompressed `raw16` fallback).
   - Output a contiguous `uint16` NumPy array of shape `(height, width)` (e.g., `(1944, 2592)`) in row-major order, along with parsed frame metadata.
3. **Audio Extraction (`read_audio_pcm`):**
   - Extract PCM chunks covering `[start_ns, end_ns]` (or full clip) as `int16` array of shape `(N, 2)` at `48000 Hz`.

### 3.2 Python Binding Interface (`ir_editor.decoder`)
```python
@dataclass(frozen=True)
class ClipInfo:
    path: Path
    width: int
    height: int
    frame_count: int
    fps: float
    duration_s: float
    bayer_pattern: str          # e.g. "RGGB"
    black_level: tuple[int, int, int, int]
    white_level: int
    audio_sample_rate: int      # 48000
    audio_channels: int         # 2
    orientation: int

@dataclass
class RawFrame:
    index: int
    timestamp_ns: int
    bayer: np.ndarray           # uint16, shape (H, W)
    black_level: tuple[float, float, float, float]
    white_level: float
    as_shot_neutral: tuple[float, float, float]
    lens_shading_map: np.ndarray | None  # float32, shape (4, 13, 17)
    iso: int
    exposure_time_ns: int
    orientation: int

class McrawClip:
    def __init__(self, path: Path) -> None: ...
    @property
    def info(self) -> ClipInfo: ...
    def get_frame(self, index: int) -> RawFrame: ...
    def get_audio_pcm(self, start_frame: int = 0, end_frame: int | None = None) -> np.ndarray: ...
    def close(self) -> None: ...
```

---

## 4. Caching & Proxy Strategy
- **Raw Frame LRU Cache:** Cache up to `N` decoded `RawFrame`s (default `N = 16`, ~160 MB) keyed by `frame_index` so interactive slider tweaking re-runs the CV pipeline without re-reading disk or re-decompressing.
- **Preview Downscale Mode:** Support `preview_scale` (`0.5` -> `1296 × 972`, or `0.25` -> `648 × 486` via `2×2` Bayer binning / downscale) for smooth playback scrubbing, while export and paused inspection can evaluate at `1.0` full resolution.

---

## 5. Acceptance Criteria
- Opening any `.mcraw` file in `videos/` succeeds in `< 300 ms` and uses `< 100 MB` RAM prior to decoding frames.
- `get_frame(0)` and `get_frame(frame_count - 1)` return valid `(1944, 2592)` `uint16` arrays with pixel values within `[0, 1023]` (or dynamic white level) and non-zero image variance.
- Random-access decode of a single frame takes `< 40 ms` on CPU.
- `get_audio_pcm()` returns valid `int16` stereo samples matching clip duration within `±1` frame period.
