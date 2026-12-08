"""Offscreen PySide6 UI smoke tests and sidecar persistence tests (Milestone 4)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from ir_editor.pipeline import GradeConfig, list_builtin_presets
from ir_editor.ui import (
    ClipProject,
    MainWindow,
    load_project_sidecar,
    save_project_sidecar,
    sidecar_path_for,
)

VIDEOS_DIR = Path(__file__).resolve().parent.parent / "videos"
SAMPLE_CLIP = next(VIDEOS_DIR.rglob("VIDEO_20261130_115036.0.mcraw"), VIDEOS_DIR / "VIDEO_20261130_115036.0.mcraw")
SAMPLE_950_CLIP = next((VIDEOS_DIR / "950nm").glob("*.mcraw"), VIDEOS_DIR / "950nm" / "missing.mcraw")


def _pump_events(app: QApplication, predicate, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)


def test_project_sidecar_round_trip(tmp_path: Path) -> None:
    clip_p = tmp_path / "sample.mcraw"
    sc = sidecar_path_for(clip_p)
    assert sc.name == "sample.irproj.json"

    proj = ClipProject(
        clip_path=str(clip_p),
        trim_start_frame=12,
        trim_end_frame=120,
        grade_config=GradeConfig(ir_filter="590nm", exposure_ev=0.8, saturation=1.4),
    )
    save_project_sidecar(sc, proj)
    loaded = load_project_sidecar(sc)
    assert loaded.clip_path == str(clip_p)
    assert loaded.trim_start_frame == 12
    assert loaded.trim_end_frame == 120
    assert loaded.grade_config == proj.grade_config.clamped()


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_gui_offscreen_smoke_presets_filters_split_and_trims() -> None:
    app = QApplication.instance() or QApplication([])
    win = MainWindow(initial_clip=SAMPLE_CLIP)
    try:
        _pump_events(app, lambda: win.viewport._after_img is not None and not win._render_in_flight)
        assert win.viewport._after_img is not None
        assert win.viewport._after_img.width() == 1296
        assert win.viewport._after_img.height() == 972
        assert win.histogram_widget._hist is not None
        assert win._config.ir_filter == "590nm"

        # Selecting a preset must preserve the active physical IR filter (e.g. 720nm -> aerochrome keeps 720nm)
        idx_720 = win.ir_filter_combo.findData("720nm")
        assert idx_720 >= 0
        win.ir_filter_combo.setCurrentIndex(idx_720)
        _pump_events(app, lambda: not win._render_in_flight)
        idx_aero = win.preset_combo.findData("aerochrome_foliage")
        assert idx_aero >= 0
        win.preset_combo.setCurrentIndex(idx_aero)
        _pump_events(app, lambda: not win._render_in_flight)
        assert win._config.ir_filter == "720nm"
        assert win.ir_filter_combo.currentData() == "720nm"
        assert win._config.exposure_ev > 0.95  # adapted for 720nm filter passband

        # LUT Palette must be selectable directly and auto-switch Color Mode to false_color_lut
        assert win.lut_combo.isEnabled()
        idx_inf = win.lut_combo.findData("inferno")
        assert idx_inf >= 0
        win.lut_combo.setCurrentIndex(idx_inf)
        _pump_events(app, lambda: not win._render_in_flight)
        assert win._config.color_mode == "false_color_lut"
        assert win._config.lut_name == "inferno"

        # Resetting grade must return Preset dropdown to "-- Custom --"
        win._reset_grade()
        _pump_events(app, lambda: not win._render_in_flight)
        assert win.preset_combo.currentIndex() == 0

        # Cycle through all built-in presets
        for pname in list_builtin_presets():
            idx = win.preset_combo.findData(pname)
            assert idx >= 0
            win.preset_combo.setCurrentIndex(idx)
            _pump_events(app, lambda: not win._render_in_flight)

        # Select 950nm -> strictly monochrome and color controls disabled
        idx_950 = win.ir_filter_combo.findData("950nm")
        assert idx_950 >= 0
        win.ir_filter_combo.setCurrentIndex(idx_950)
        _pump_events(app, lambda: not win._render_in_flight)
        assert win._config.ir_filter == "950nm"
        assert win._config.color_mode == "monochrome"
        assert not win.color_mode_combo.isEnabled()
        assert not win.wb_mode_combo.isEnabled()
        assert not win.hue_slider.isEnabled()
        assert not win.sat_slider.isEnabled()
        assert not win.rb_swap_btn.isEnabled()
        assert not win.matrix_combo.isEnabled()
        assert not win.lut_combo.isEnabled()
        assert win.preset_combo.findData("aerochrome_foliage") == -1
        assert win.preset_combo.findData("ironbow_false_color") == -1
        assert win.preset_combo.findData("bw_high_contrast") >= 0
        assert win.preset_combo.findData("clean_night_ir") >= 0

        # Verify displayed QImage pixel is strictly gray at 950nm
        qimg = win.viewport._after_img
        assert qimg is not None
        c = qimg.pixelColor(qimg.width() // 2, qimg.height() // 2)
        assert c.red() == c.green() == c.blue()

        # Switch back to 590nm -> color controls re-enabled
        idx_590 = win.ir_filter_combo.findData("590nm")
        win.ir_filter_combo.setCurrentIndex(idx_590)
        _pump_events(app, lambda: not win._render_in_flight)
        assert win.color_mode_combo.isEnabled()
        assert win.wb_mode_combo.isEnabled()
        assert win.hue_slider.isEnabled()
        assert win.sat_slider.isEnabled()

        # Test Before / Split / Processed view modes
        for mode in ("before", "split", "processed"):
            v_idx = win.view_mode_combo.findData(mode)
            win.view_mode_combo.setCurrentIndex(v_idx)
            _pump_events(app, lambda: not win._render_in_flight)
            assert win.viewport.view_mode() == mode
            if mode in ("before", "split"):
                assert win.viewport._before_img is not None

        # Test seek and trim In/Out markers
        win.seek_frame(10)
        win.set_trim_in()
        win.seek_frame(25)
        win.set_trim_out()
        assert win._trim_start == 10
        assert win._trim_end == 25
        _pump_events(app, lambda: not win._render_in_flight)

        # Verify initial clip in videos/590nm/ automatically inherited 590nm
        # Opening a clip in videos/950nm/ must automatically inherit 950nm and lock color controls
        if SAMPLE_950_CLIP.is_file():
            win.open_clip(SAMPLE_950_CLIP)
            _pump_events(app, lambda: not win._render_in_flight)
            assert win._config.ir_filter == "950nm"
            assert win._config.color_mode == "monochrome"
            assert not win.color_mode_combo.isEnabled()
            assert win.preset_combo.findData("aerochrome_foliage") == -1
            assert win.preset_combo.findData("bw_high_contrast") >= 0
    finally:
        win.close()
        app.processEvents()
