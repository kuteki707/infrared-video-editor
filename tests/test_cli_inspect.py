"""Tests for the headless `ir-editor inspect` CLI command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ir_editor.cli import main

VIDEOS_DIR = Path(__file__).resolve().parent.parent / "videos"
SAMPLE_CLIP = next(VIDEOS_DIR.rglob("VIDEO_20261130_115036.0.mcraw"), VIDEOS_DIR / "VIDEO_20261130_115036.0.mcraw")


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_cli_inspect_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["inspect", str(SAMPLE_CLIP), "--json"])
    assert rc == 0

    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["width"] == 2592
    assert data["height"] == 1944
    assert data["bayer_pattern"] == "RGGB"
    assert data["frame_count"] > 10
    assert data["audio_sample_rate"] == 48000
    assert data["audio_channels"] == 2
    assert data["audio_samples"] > 0


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_cli_inspect_human(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["inspect", str(SAMPLE_CLIP)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "2592 x 1944" in out
    assert "RGGB" in out
    assert "48000 Hz" in out
