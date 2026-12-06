"""Smoke test for the Milestone 5 benchmark runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
BENCH_SCRIPT = ROOT_DIR / "scripts" / "benchmark.py"
VIDEOS_DIR = ROOT_DIR / "videos"
SAMPLE_CLIP = next(VIDEOS_DIR.rglob("VIDEO_20261130_115036.0.mcraw"), VIDEOS_DIR / "VIDEO_20261130_115036.0.mcraw")


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_benchmark_script_smoke(tmp_path: Path) -> None:
    report_json = tmp_path / "bench.json"
    subprocess.check_call(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--clip",
            str(SAMPLE_CLIP),
            "--decode-frames",
            "5",
            "--pipeline-frames",
            "2",
            "--export-frames",
            "5",
            "--json",
            str(report_json),
        ]
    )
    assert report_json.is_file()
    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["open_ms"] < 500.0
    assert data["decode_sequential"]["fps"] > 1.0
    assert "scale_0.5" in data["pipeline"]
    assert "scale_1.0" in data["pipeline"]
    assert data["export_full_res_mp4"]["frames"] == 5
