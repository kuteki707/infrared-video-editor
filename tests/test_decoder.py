"""Unit and integration tests for the .mcraw decoder (Milestone 1)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from ir_editor.decoder import McrawClip

VIDEOS_DIR = Path(__file__).resolve().parent.parent / "videos"
SAMPLE_CLIP = next(VIDEOS_DIR.rglob("VIDEO_20261130_115036.0.mcraw"), VIDEOS_DIR / "VIDEO_20261130_115036.0.mcraw")


def test_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        McrawClip(VIDEOS_DIR / "does_not_exist.mcraw")


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_open_speed_and_clip_info() -> None:
    t0 = time.perf_counter()
    with McrawClip(SAMPLE_CLIP) as clip:
        open_s = time.perf_counter() - t0
        info = clip.info

        assert open_s < 0.5, f"Opening clip took too long: {open_s:.3f}s"
        assert info.width == 2592
        assert info.height == 1944
        assert info.frame_count > 10
        assert info.fps > 1.0
        assert info.duration_s > 0.5
        assert info.bayer_pattern == "RGGB"
        assert info.white_level == 1023
        assert info.audio_sample_rate == 48000
        assert info.audio_channels == 2


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_decode_first_and_last_frame() -> None:
    with McrawClip(SAMPLE_CLIP) as clip:
        info = clip.info
        for idx in (0, info.frame_count - 1):
            t0 = time.perf_counter()
            frame = clip.get_frame(idx)
            decode_ms = (time.perf_counter() - t0) * 1000.0

            assert frame.index == idx
            assert frame.bayer.shape == (info.height, info.width)
            assert frame.bayer.dtype == np.uint16
            assert int(frame.bayer.min()) >= 0
            assert int(frame.bayer.max()) <= int(frame.white_level)
            assert float(frame.bayer.var()) > 0.0
            assert frame.lens_shading_map is not None
            assert frame.lens_shading_map.shape == (4, 13, 17)
            assert frame.lens_shading_map.dtype == np.float32
            assert decode_ms < 250.0, f"Single frame decode too slow: {decode_ms:.1f}ms"


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_random_access_repeatability_without_cache() -> None:
    with McrawClip(SAMPLE_CLIP, cache_size=0) as clip:
        mid = clip.info.frame_count // 2
        f0_a = clip.get_frame(0)
        f_mid = clip.get_frame(mid)
        f0_b = clip.get_frame(0)

        assert f_mid.timestamp_ns > f0_a.timestamp_ns
        assert np.array_equal(f0_a.bayer, f0_b.bayer)
        assert f0_a.timestamp_ns == f0_b.timestamp_ns


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_lru_cache_and_bounds() -> None:
    with McrawClip(SAMPLE_CLIP, cache_size=2) as clip:
        f0 = clip.get_frame(0)
        f0_cached = clip.get_frame(0)
        assert f0 is f0_cached

        _ = clip.get_frame(1)
        _ = clip.get_frame(2)
        assert 0 not in clip._cache
        assert list(clip._cache.keys()) == [1, 2]

        with pytest.raises(IndexError):
            clip.get_frame(-1)
        with pytest.raises(IndexError):
            clip.get_frame(clip.info.frame_count)


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_audio_extraction_and_trimming() -> None:
    with McrawClip(SAMPLE_CLIP) as clip:
        info = clip.info
        full_pcm = clip.get_audio_pcm()
        assert full_pcm.dtype == np.int16
        assert full_pcm.ndim == 2
        assert full_pcm.shape[1] == info.audio_channels
        assert full_pcm.shape[0] > 0

        audio_dur_s = full_pcm.shape[0] / info.audio_sample_rate
        assert abs(audio_dur_s - info.duration_s) < 1.0

        end_idx = min(30, info.frame_count - 1)
        trimmed_pcm = clip.get_audio_pcm(start_frame=0, end_frame=end_idx)
        assert trimmed_pcm.dtype == np.int16
        assert 0 < trimmed_pcm.shape[0] < full_pcm.shape[0]
