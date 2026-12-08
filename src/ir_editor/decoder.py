"""MotionCam RAW (.mcraw) decoder, metadata parser, and LRU frame cache."""

from __future__ import annotations

import json
import statistics
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ir_editor import _mcraw_native


@dataclass(frozen=True)
class ClipInfo:
    """Container-level metadata and timing summary for an .mcraw clip."""

    path: Path
    width: int
    height: int
    frame_count: int
    fps: float
    duration_s: float
    bayer_pattern: str
    black_level: tuple[int, int, int, int]
    white_level: int
    audio_sample_rate: int
    audio_channels: int
    orientation: int
    device_model: str = ""
    camera_id: str = ""


@dataclass
class RawFrame:
    """Single decoded 16-bit Bayer RAW frame and its per-frame calibration metadata."""

    index: int
    timestamp_ns: int
    bayer: np.ndarray
    black_level: tuple[float, float, float, float]
    white_level: float
    as_shot_neutral: tuple[float, float, float]
    lens_shading_map: np.ndarray | None
    iso: int
    exposure_time_ns: int
    orientation: int


def _normalize_bayer_pattern(raw_pattern: str) -> str:
    pattern = raw_pattern.strip().upper()
    if pattern not in {"RGGB", "BGGR", "GRBG", "GBRG"}:
        return "RGGB"
    return pattern


def _to_four_tuple_int(values: list[int | float] | None, default: int = 0) -> tuple[int, int, int, int]:
    if not values or len(values) < 4:
        return (default, default, default, default)
    return (int(values[0]), int(values[1]), int(values[2]), int(values[3]))


def _to_four_tuple_float(values: list[int | float] | None, default: float = 0.0) -> tuple[float, float, float, float]:
    if not values or len(values) < 4:
        return (default, default, default, default)
    return (float(values[0]), float(values[1]), float(values[2]), float(values[3]))


def _to_three_tuple_float(values: list[int | float] | None, default: float = 1.0) -> tuple[float, float, float]:
    if not values or len(values) < 3:
        return (default, default, default)
    return (float(values[0]), float(values[1]), float(values[2]))


class McrawClip:
    """Random-access MotionCam RAW (.mcraw) clip reader with LRU frame caching."""

    def __init__(self, path: str | Path, cache_size: int = 16) -> None:
        self._path = Path(path)
        if not self._path.is_file():
            raise FileNotFoundError(f".mcraw file not found: {self._path}")
        if cache_size < 0:
            raise ValueError("cache_size must be >= 0")

        self._native = _mcraw_native.NativeDecoder(str(self._path))
        self._container_meta: dict = json.loads(self._native.container_metadata_json())
        self._timestamps: list[int] = list(self._native.frame_timestamps())
        self._cache_size = cache_size
        self._cache: OrderedDict[int, RawFrame] = OrderedDict()
        self._lock = threading.Lock()
        self._info = self._build_clip_info()

    def __enter__(self) -> McrawClip:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _build_clip_info(self) -> ClipInfo:
        frame_count = len(self._timestamps)
        if frame_count == 0:
            raise ValueError(f"No video frames found in {self._path}")

        first_frame_meta = json.loads(self._native.load_frame_metadata_json(0))
        width = int(first_frame_meta["width"])
        height = int(first_frame_meta["height"])
        orientation = int(first_frame_meta.get("orientation", 0))

        if frame_count >= 2:
            deltas = [
                self._timestamps[i + 1] - self._timestamps[i]
                for i in range(frame_count - 1)
                if self._timestamps[i + 1] > self._timestamps[i]
            ]
            median_delta_ns = statistics.median(deltas) if deltas else 33_333_333
            fps = 1_000_000_000.0 / float(median_delta_ns)
            duration_ns = max(0, self._timestamps[-1] - self._timestamps[0]) + int(median_delta_ns)
            duration_s = duration_ns / 1_000_000_000.0
        else:
            fps = 30.0
            duration_s = 1.0 / fps

        # MotionCam spells the key "sensorArrangment" in v3 metadata.
        raw_pattern = self._container_meta.get(
            "sensorArrangment",
            self._container_meta.get("sensorArrangement", "rggb"),
        )
        black_level = _to_four_tuple_int(self._container_meta.get("blackLevel"), default=0)
        white_level = int(self._container_meta.get("whiteLevel", 1023))

        profile = self._container_meta.get("deviceSpecificProfile", {})
        device_model = str(profile.get("deviceModel", ""))
        camera_id = str(profile.get("cameraId", ""))

        return ClipInfo(
            path=self._path,
            width=width,
            height=height,
            frame_count=frame_count,
            fps=fps,
            duration_s=duration_s,
            bayer_pattern=_normalize_bayer_pattern(str(raw_pattern)),
            black_level=black_level,
            white_level=white_level,
            audio_sample_rate=int(self._native.audio_sample_rate()),
            audio_channels=int(self._native.audio_channels()),
            orientation=orientation,
            device_model=device_model,
            camera_id=camera_id,
        )

    @property
    def info(self) -> ClipInfo:
        """Return container-level clip information."""
        return self._info

    @property
    def timestamps_ns(self) -> list[int]:
        """Return sorted per-frame timestamps in nanoseconds."""
        return list(self._timestamps)

    def get_frame(self, index: int) -> RawFrame:
        """Decode (or fetch from LRU cache) a single RAW frame by zero-based index."""
        if index < 0 or index >= self._info.frame_count:
            raise IndexError(f"Frame index {index} out of range [0, {self._info.frame_count})")

        with self._lock:
            if index in self._cache:
                self._cache.move_to_end(index)
                return self._cache[index]

        bayer, meta_json = self._native.load_frame(index)
        meta = json.loads(meta_json)

        lsm_data = meta.get("lensShadingMap")
        lsm_w = int(meta.get("lensShadingMapWidth", 0))
        lsm_h = int(meta.get("lensShadingMapHeight", 0))
        lens_shading_map: np.ndarray | None = None
        if isinstance(lsm_data, list) and len(lsm_data) == 4 and lsm_w > 0 and lsm_h > 0:
            arr = np.asarray(lsm_data, dtype=np.float32)
            if arr.shape == (4, lsm_h * lsm_w):
                lens_shading_map = arr.reshape((4, lsm_h, lsm_w))

        black_level = _to_four_tuple_float(
            meta.get("dynamicBlackLevel", list(self._info.black_level)),
            default=float(self._info.black_level[0]),
        )
        white_level = float(meta.get("dynamicWhiteLevel", self._info.white_level))
        as_shot_neutral = _to_three_tuple_float(meta.get("asShotNeutral"), default=1.0)

        frame = RawFrame(
            index=index,
            timestamp_ns=int(meta.get("timestamp", self._timestamps[index])),
            bayer=bayer,
            black_level=black_level,
            white_level=white_level,
            as_shot_neutral=as_shot_neutral,
            lens_shading_map=lens_shading_map,
            iso=int(meta.get("iso", 0)),
            exposure_time_ns=int(meta.get("exposureTime", 0)),
            orientation=int(meta.get("orientation", self._info.orientation)),
        )

        if self._cache_size > 0:
            with self._lock:
                self._cache[index] = frame
                self._cache.move_to_end(index)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)

        return frame

    def get_audio_pcm(self, start_frame: int = 0, end_frame: int | None = None) -> np.ndarray:
        """Return interleaved int16 PCM audio (N, channels) aligned to [start_frame, end_frame]."""
        if start_frame < 0 or start_frame >= self._info.frame_count:
            raise IndexError(f"start_frame {start_frame} out of range")
        if end_frame is None:
            end_frame = self._info.frame_count - 1
        if end_frame < start_frame or end_frame >= self._info.frame_count:
            raise IndexError(f"end_frame {end_frame} out of range [{start_frame}, {self._info.frame_count})")

        channels = max(1, self._info.audio_channels)
        sample_rate = self._info.audio_sample_rate
        if sample_rate <= 0 or self._info.audio_channels <= 0:
            return np.zeros((0, channels), dtype=np.int16)

        chunks = self._native.load_audio_chunks()
        non_empty = [c[1] for c in chunks if c[1].shape[0] > 0]
        if not non_empty:
            return np.zeros((0, channels), dtype=np.int16)

        full_audio = np.concatenate(non_empty, axis=0)
        if start_frame == 0 and end_frame == self._info.frame_count - 1:
            return full_audio

        # Audio chunks start near video frame 0; trim by sample offset relative to clip timeline.
        frame_period_s = 1.0 / self._info.fps
        start_s = (self._timestamps[start_frame] - self._timestamps[0]) / 1_000_000_000.0
        end_s = (self._timestamps[end_frame] - self._timestamps[0]) / 1_000_000_000.0 + frame_period_s

        # Account for any audio offset relative to first frame timestamp when audio timestamps are valid.
        first_audio_ts = chunks[0][0]
        audio_offset_s = 0.0
        if first_audio_ts > 0 and abs(first_audio_ts - self._timestamps[0]) < 10_000_000_000:
            audio_offset_s = (first_audio_ts - self._timestamps[0]) / 1_000_000_000.0

        start_idx = max(0, int(round((start_s - audio_offset_s) * sample_rate)))
        end_idx = min(full_audio.shape[0], int(round((end_s - audio_offset_s) * sample_rate)))
        if end_idx <= start_idx:
            return np.zeros((0, channels), dtype=np.int16)
        return np.ascontiguousarray(full_audio[start_idx:end_idx])

    def close(self) -> None:
        """Release underlying native decoder and clear frame cache."""
        with self._lock:
            self._cache.clear()
        self._native.close()
