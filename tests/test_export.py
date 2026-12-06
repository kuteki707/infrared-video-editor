"""Unit and integration tests for MP4 export and audio muxing (Milestone 3)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ir_editor.cli import main as cli_main
from ir_editor.decoder import McrawClip
from ir_editor.export import ExportCancelledError, ExportOptions, export_clip
from ir_editor.pipeline import GradeConfig

VIDEOS_DIR = Path(__file__).resolve().parent.parent / "videos"
SAMPLE_CLIP = next(VIDEOS_DIR.rglob("VIDEO_20261130_115036.0.mcraw"), VIDEOS_DIR / "VIDEO_20261130_115036.0.mcraw")


def _ffprobe_json(path: Path) -> dict:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ],
        text=True,
    )
    return json.loads(out)


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_export_bounds_and_cancellation(tmp_path: Path) -> None:
    out_mp4 = tmp_path / "cancelled.mp4"
    with McrawClip(SAMPLE_CLIP) as clip:
        with pytest.raises(IndexError):
            export_clip(
                clip,
                GradeConfig(),
                ExportOptions(output_path=out_mp4, start_frame=0, end_frame=clip.info.frame_count),
            )
        with pytest.raises(ValueError):
            export_clip(clip, GradeConfig(), ExportOptions(output_path=out_mp4, crf=99))

        def _cancel_after_first(done: int, _total: int) -> bool:
            return done < 2

        with pytest.raises(ExportCancelledError):
            export_clip(
                clip,
                GradeConfig(),
                ExportOptions(output_path=out_mp4, start_frame=0, end_frame=10, preset="ultrafast"),
                progress_callback=_cancel_after_first,
            )
        assert not out_mp4.exists()


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_cli_export_full_res_with_audio_ffprobe(tmp_path: Path) -> None:
    out_mp4 = tmp_path / "trimmed_30.mp4"
    rc = cli_main(
        [
            "export",
            str(SAMPLE_CLIP),
            "--out",
            str(out_mp4),
            "--preset",
            "aerochrome_foliage",
            "--start",
            "0",
            "--end",
            "29",
            "--crf",
            "20",
            "--ffmpeg-preset",
            "ultrafast",
        ]
    )
    assert rc == 0
    assert out_mp4.is_file()

    probe = _ffprobe_json(out_mp4)
    streams = probe["streams"]
    video_streams = [s for s in streams if s["codec_type"] == "video"]
    audio_streams = [s for s in streams if s["codec_type"] == "audio"]

    assert len(video_streams) == 1
    assert len(audio_streams) == 1

    vs = video_streams[0]
    assert vs["codec_name"] == "h264"
    assert int(vs["width"]) == 2592
    assert int(vs["height"]) == 1944
    assert int(vs["nb_frames"]) == 30

    aus = audio_streams[0]
    assert aus["codec_name"] == "aac"
    assert int(aus["sample_rate"]) == 48000
    assert int(aus["channels"]) == 2

    dur = float(probe["format"]["duration"])
    assert 0.85 <= dur <= 1.25


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_cli_export_video_only_950nm(tmp_path: Path) -> None:
    out_mp4 = tmp_path / "trimmed_950nm_noaudio.mp4"
    rc = cli_main(
        [
            "export",
            str(SAMPLE_CLIP),
            "--out",
            str(out_mp4),
            "--ir-filter",
            "950nm",
            "--start",
            "5",
            "--end",
            "14",
            "--scale",
            "0.5",
            "--ffmpeg-preset",
            "ultrafast",
            "--no-audio",
        ]
    )
    assert rc == 0
    assert out_mp4.is_file()

    probe = _ffprobe_json(out_mp4)
    streams = probe["streams"]
    video_streams = [s for s in streams if s["codec_type"] == "video"]
    audio_streams = [s for s in streams if s["codec_type"] == "audio"]

    assert len(video_streams) == 1
    assert len(audio_streams) == 0
    assert int(video_streams[0]["width"]) == 1296
    assert int(video_streams[0]["height"]) == 972
    assert int(video_streams[0]["nb_frames"]) == 10
