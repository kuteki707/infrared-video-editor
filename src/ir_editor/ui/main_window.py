"""Main PySide6 desktop window for the Infrared Video Editor."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ir_editor.decoder import McrawClip
from ir_editor.export import ExportOptions
from ir_editor.pipeline import (
    AVAILABLE_IR_FILTERS,
    AVAILABLE_LUTS,
    GradeConfig,
    get_ir_filter_profile,
    infer_ir_filter_from_path,
    list_builtin_presets,
    load_preset,
)
from ir_editor.ui.project_io import (
    ClipProject,
    load_project_sidecar,
    save_project_sidecar,
    sidecar_path_for,
)
from ir_editor.ui.widgets import HistogramWidget, SliderRow, TrimRangeBar, VideoViewport
from ir_editor.ui.workers import ExportWorker, RenderWorker

_MATRIX_PRESETS: dict[str, list[list[float]]] = {
    "Natural Identity": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "R/B Channel Swap": [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    "Aerochrome Foliage": [[-2.2, -0.3, 3.5], [0.85, 0.75, -0.6], [2.4, 0.25, -1.65]],
}


def _format_timecode(frame_idx: int, fps: float) -> str:
    sec = frame_idx / max(fps, 1e-3)
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:06.3f}"


class MainWindow(QMainWindow):
    """Single-clip Infrared Video Editor desktop application."""

    def __init__(self, initial_clip: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Infrared Video Editor (.mcraw)")
        self.resize(1600, 960)
        screen = self.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.resize(min(1600, int(avail.width() * 0.92)), min(960, int(avail.height() * 0.92)))

        self._clip: McrawClip | None = None
        self._config: GradeConfig = GradeConfig()
        self._current_frame: int = 0
        self._trim_start: int = 0
        self._trim_end: int = 0
        self._playing: bool = False
        self._render_in_flight: bool = False
        self._latest_req_id: int = 0
        self._syncing_controls: bool = False
        self._export_worker: ExportWorker | None = None
        self._progress_dialog: QProgressDialog | None = None

        self._render_worker = RenderWorker(self)
        self._render_worker.frame_rendered.connect(self._on_frame_rendered)
        self._render_worker.render_failed.connect(self._on_render_failed)
        self._render_worker.start()

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_playback_tick)

        self._build_ui()
        self._bind_shortcuts()
        self._sync_controls_from_config()

        if initial_clip is not None:
            self.open_clip(initial_clip)

    def _build_ui(self) -> None:
        toolbar = QToolBar("Main Toolbar", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        act_open = QAction("Open .mcraw...", self)
        act_open.triggered.connect(self._action_open_clip)
        toolbar.addAction(act_open)

        act_load_preset = QAction("Load Preset...", self)
        act_load_preset.triggered.connect(self._action_load_preset)
        toolbar.addAction(act_load_preset)

        act_save_preset = QAction("Save Preset...", self)
        act_save_preset.triggered.connect(self._action_save_preset)
        toolbar.addAction(act_save_preset)

        act_save_sidecar = QAction("Save Sidecar", self)
        act_save_sidecar.triggered.connect(self._action_save_sidecar)
        toolbar.addAction(act_save_sidecar)

        act_export = QAction("Export MP4...", self)
        act_export.triggered.connect(self._action_export_mp4)
        toolbar.addAction(act_export)

        toolbar.addSeparator()
        toolbar.addWidget(QLabel("  View: "))
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItem("Processed", "processed")
        self.view_mode_combo.addItem("Before (Linear)", "before")
        self.view_mode_combo.addItem("Split View", "split")
        self.view_mode_combo.currentIndexChanged.connect(self._on_view_mode_changed)
        toolbar.addWidget(self.view_mode_combo)

        toolbar.addWidget(QLabel("  Preview: "))
        self.preview_scale_combo = QComboBox()
        self.preview_scale_combo.addItem("1/2 Res (Fast)", 0.5)
        self.preview_scale_combo.addItem("Full Res (1:1)", 1.0)
        self.preview_scale_combo.currentIndexChanged.connect(self._request_current_frame)
        toolbar.addWidget(self.preview_scale_combo)

        # Central splitter: Left (Viewport + Timeline), Right (Inspector)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.setCentralWidget(splitter)

        left_pane = QWidget()
        left_layout = QVBoxLayout(left_pane)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(6)

        self.viewport = VideoViewport()
        left_layout.addWidget(self.viewport, 1)

        self.status_label = QLabel("No clip loaded")
        self.status_label.setStyleSheet("color: #b7c0cc; padding: 2px 4px;")
        left_layout.addWidget(self.status_label)

        self.trim_bar = TrimRangeBar()
        left_layout.addWidget(self.trim_bar)

        self.scrub_slider = QSlider(Qt.Orientation.Horizontal)
        self.scrub_slider.setRange(0, 0)
        self.scrub_slider.valueChanged.connect(self._on_scrub_changed)
        left_layout.addWidget(self.scrub_slider)

        transport = QHBoxLayout()
        transport.setSpacing(6)
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self.toggle_playback)
        self.prev_btn = QPushButton("< -1")
        self.prev_btn.clicked.connect(lambda: self.step_frame(-1))
        self.next_btn = QPushButton("+1 >")
        self.next_btn.clicked.connect(lambda: self.step_frame(1))
        self.set_in_btn = QPushButton("Set In (I)")
        self.set_in_btn.clicked.connect(self.set_trim_in)
        self.set_out_btn = QPushButton("Set Out (O)")
        self.set_out_btn.clicked.connect(self.set_trim_out)
        self.jump_in_btn = QPushButton("Go In")
        self.jump_in_btn.clicked.connect(lambda: self.seek_frame(self._trim_start))
        self.jump_out_btn = QPushButton("Go Out")
        self.jump_out_btn.clicked.connect(lambda: self.seek_frame(self._trim_end))
        self.reset_trim_btn = QPushButton("Reset Trim")
        self.reset_trim_btn.clicked.connect(self.reset_trim)

        for btn in (
            self.play_btn,
            self.prev_btn,
            self.next_btn,
            self.set_in_btn,
            self.set_out_btn,
            self.jump_in_btn,
            self.jump_out_btn,
            self.reset_trim_btn,
        ):
            transport.addWidget(btn)
        transport.addStretch(1)
        left_layout.addLayout(transport)

        splitter.addWidget(left_pane)

        # Right Inspector Panel inside QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(420)
        scroll.setMaximumWidth(520)
        inspector = QWidget()
        insp_layout = QVBoxLayout(inspector)
        insp_layout.setContentsMargins(8, 8, 8, 8)
        insp_layout.setSpacing(8)

        self.histogram_widget = HistogramWidget()
        insp_layout.addWidget(self.histogram_widget)

        # IR Filter & Preset Card
        top_group = QGroupBox("IR Filter && Presets")
        top_layout = QVBoxLayout(top_group)
        top_layout.setSpacing(6)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("IR Filter:"))
        self.ir_filter_combo = QComboBox()
        self.ir_filter_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.ir_filter_combo.setMinimumContentsLength(18)
        for f_name in AVAILABLE_IR_FILTERS:
            prof = get_ir_filter_profile(f_name)
            self.ir_filter_combo.addItem(prof.label, f_name)
        self.ir_filter_combo.currentIndexChanged.connect(self._on_ir_filter_changed)
        filter_row.addWidget(self.ir_filter_combo, 1)
        top_layout.addLayout(filter_row)

        self.ir_filter_note = QLabel("")
        self.ir_filter_note.setWordWrap(True)
        self.ir_filter_note.setStyleSheet("color: #f0b35c; font-size: 11px;")
        top_layout.addWidget(self.ir_filter_note)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("-- Custom --", "")
        for pname in list_builtin_presets():
            self.preset_combo.addItem(pname, pname)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self.preset_combo, 1)
        self.reset_all_btn = QPushButton("Reset")
        self.reset_all_btn.clicked.connect(self._reset_grade)
        preset_row.addWidget(self.reset_all_btn)
        top_layout.addLayout(preset_row)
        insp_layout.addWidget(top_group)

        # Group 1: Calibration & Repair
        cal_group = QGroupBox("Calibration && White Balance")
        cal_layout = QVBoxLayout(cal_group)
        self.hot_pixel_slider = SliderRow("Hot Pixel", 0.0, 1.0, 0.01, 0.15)
        self.vignette_slider = SliderRow("Vignette", 0.0, 1.5, 0.05, 1.0)
        cal_layout.addWidget(self.hot_pixel_slider)
        cal_layout.addWidget(self.vignette_slider)

        wb_row = QHBoxLayout()
        wb_row.addWidget(QLabel("WB Mode:"))
        self.wb_mode_combo = QComboBox()
        self.wb_mode_combo.addItem("As Shot", "as_shot")
        self.wb_mode_combo.addItem("Gray World", "gray_world")
        self.wb_mode_combo.addItem("Manual", "manual")
        self.wb_mode_combo.currentIndexChanged.connect(self._on_control_edited)
        wb_row.addWidget(self.wb_mode_combo, 1)
        cal_layout.addLayout(wb_row)

        self.wb_r_slider = SliderRow("WB Red", 0.1, 4.0, 0.02, 1.0)
        self.wb_g_slider = SliderRow("WB Green", 0.1, 4.0, 0.02, 1.0)
        self.wb_b_slider = SliderRow("WB Blue", 0.1, 4.0, 0.02, 1.0)
        cal_layout.addWidget(self.wb_r_slider)
        cal_layout.addWidget(self.wb_g_slider)
        cal_layout.addWidget(self.wb_b_slider)
        insp_layout.addWidget(cal_group)

        # Group 2: IR Color & LUTs
        self.color_group = QGroupBox("IR Color && False-Color LUT")
        col_layout = QVBoxLayout(self.color_group)

        cm_row = QHBoxLayout()
        cm_row.addWidget(QLabel("Color Mode:"))
        self.color_mode_combo = QComboBox()
        self.color_mode_combo.addItem("Channel Mix", "channel_mix")
        self.color_mode_combo.addItem("Monochrome", "monochrome")
        self.color_mode_combo.addItem("False-Color LUT", "false_color_lut")
        self.color_mode_combo.currentIndexChanged.connect(self._on_control_edited)
        cm_row.addWidget(self.color_mode_combo, 1)
        col_layout.addLayout(cm_row)

        mat_row = QHBoxLayout()
        mat_row.addWidget(QLabel("Matrix:"))
        self.matrix_combo = QComboBox()
        self.matrix_combo.addItem("Custom Matrix", "")
        for mname in _MATRIX_PRESETS:
            self.matrix_combo.addItem(mname, mname)
        self.matrix_combo.currentIndexChanged.connect(self._on_matrix_preset_changed)
        mat_row.addWidget(self.matrix_combo, 1)
        self.rb_swap_btn = QPushButton("Swap R/B")
        self.rb_swap_btn.clicked.connect(self._swap_rb_channels)
        mat_row.addWidget(self.rb_swap_btn)
        col_layout.addLayout(mat_row)

        lut_row = QHBoxLayout()
        lut_row.addWidget(QLabel("LUT Palette:"))
        self.lut_combo = QComboBox()
        for lname in AVAILABLE_LUTS:
            self.lut_combo.addItem(lname.title(), lname)
        self.lut_combo.currentIndexChanged.connect(self._on_lut_changed)
        lut_row.addWidget(self.lut_combo, 1)
        col_layout.addLayout(lut_row)

        self.hue_slider = SliderRow("Hue Shift", -180.0, 180.0, 1.0, 0.0, decimals=0)
        self.sat_slider = SliderRow("Saturation", 0.0, 2.0, 0.02, 1.0)
        col_layout.addWidget(self.hue_slider)
        col_layout.addWidget(self.sat_slider)
        insp_layout.addWidget(self.color_group)

        # Group 3: Tone & Enhancement
        tone_group = QGroupBox("Tone && IR Enhancement")
        tone_layout = QVBoxLayout(tone_group)
        self.exposure_slider = SliderRow("Exposure (EV)", -4.0, 4.0, 0.05, 0.0)
        self.highlights_slider = SliderRow("Highlights", -1.0, 1.0, 0.02, 0.0)
        self.shadows_slider = SliderRow("Shadows", -1.0, 1.0, 0.02, 0.0)
        self.dehaze_slider = SliderRow("IR Dehaze", 0.0, 1.0, 0.02, 0.0)
        self.clahe_slider = SliderRow("CLAHE", 0.0, 1.0, 0.02, 0.0)
        for s in (
            self.exposure_slider,
            self.highlights_slider,
            self.shadows_slider,
            self.dehaze_slider,
            self.clahe_slider,
        ):
            tone_layout.addWidget(s)
        insp_layout.addWidget(tone_group)

        # Group 4: Denoise & Detail
        det_group = QGroupBox("Denoise && Detail")
        det_layout = QVBoxLayout(det_group)
        self.denoise_spatial_slider = SliderRow("Spatial Denoise", 0.0, 1.0, 0.02, 0.0)
        self.denoise_temporal_slider = SliderRow("Temporal Denoise", 0.0, 1.0, 0.02, 0.0)
        self.sharpen_slider = SliderRow("Sharpen", 0.0, 2.0, 0.02, 0.0)
        for s in (self.denoise_spatial_slider, self.denoise_temporal_slider, self.sharpen_slider):
            det_layout.addWidget(s)
        insp_layout.addWidget(det_group)

        insp_layout.addStretch(1)
        scroll.setWidget(inspector)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([1140, 440])

        # Wire all slider signals
        for slider in (
            self.hot_pixel_slider,
            self.vignette_slider,
            self.wb_r_slider,
            self.wb_g_slider,
            self.wb_b_slider,
            self.hue_slider,
            self.sat_slider,
            self.exposure_slider,
            self.highlights_slider,
            self.shadows_slider,
            self.dehaze_slider,
            self.clahe_slider,
            self.denoise_spatial_slider,
            self.denoise_temporal_slider,
            self.sharpen_slider,
        ):
            slider.value_changed.connect(self._on_control_edited)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.toggle_playback)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self.step_frame(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self.step_frame(1))
        QShortcut(QKeySequence(Qt.Key.Key_I), self, activated=self.set_trim_in)
        QShortcut(QKeySequence(Qt.Key.Key_O), self, activated=self.set_trim_out)

    # ------------------------------------------------------------------ Clip & Timeline
    def open_clip(self, path: str | Path) -> None:
        self.stop_playback()
        clip_path = Path(path)
        new_clip = McrawClip(clip_path)

        if self._clip is not None:
            self._render_worker.set_clip(None)
            self._clip.close()

        self._clip = new_clip
        self._render_worker.set_clip(new_clip)
        self._current_frame = 0
        self._trim_start = 0
        self._trim_end = new_clip.info.frame_count - 1

        sidecar = sidecar_path_for(clip_path)
        if sidecar.is_file():
            try:
                proj = load_project_sidecar(sidecar)
                self._trim_start = max(0, min(proj.trim_start_frame, new_clip.info.frame_count - 1))
                self._trim_end = max(
                    self._trim_start,
                    min(proj.trim_end_frame, new_clip.info.frame_count - 1),
                )
                self._config = proj.grade_config.clamped()
            except Exception:
                detected = infer_ir_filter_from_path(clip_path)
                self._config = (
                    GradeConfig().adapted_for_filter(detected) if detected else GradeConfig()
                )
        else:
            detected = infer_ir_filter_from_path(clip_path)
            self._config = (
                GradeConfig().adapted_for_filter(detected) if detected else GradeConfig()
            )

        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(0)
        self.preset_combo.blockSignals(False)

        self.setWindowTitle(f"Infrared Video Editor — {clip_path.name}")
        self.scrub_slider.blockSignals(True)
        self.scrub_slider.setRange(0, new_clip.info.frame_count - 1)
        self.scrub_slider.setValue(0)
        self.scrub_slider.blockSignals(False)

        self._sync_controls_from_config()
        self._update_trim_bar()
        self._request_current_frame()

    def seek_frame(self, frame_idx: int) -> None:
        if self._clip is None:
            return
        clamped = max(0, min(self._clip.info.frame_count - 1, int(frame_idx)))
        self._current_frame = clamped
        self.scrub_slider.blockSignals(True)
        self.scrub_slider.setValue(clamped)
        self.scrub_slider.blockSignals(False)
        self._update_trim_bar()
        self._request_current_frame()

    def step_frame(self, delta: int) -> None:
        self.stop_playback()
        self.seek_frame(self._current_frame + delta)

    def toggle_playback(self) -> None:
        if self._clip is None:
            return
        if self._playing:
            self.stop_playback()
        else:
            self._playing = True
            self.play_btn.setText("Pause")
            interval_ms = max(15, int(round(1000.0 / max(self._clip.info.fps, 1.0))))
            self._play_timer.start(interval_ms)

    def stop_playback(self) -> None:
        self._playing = False
        self._play_timer.stop()
        self.play_btn.setText("Play")

    def _on_playback_tick(self) -> None:
        if self._clip is None or not self._playing:
            return
        if self._render_in_flight:
            return
        nxt = self._current_frame + 1
        if nxt > self._trim_end:
            nxt = self._trim_start
        self.seek_frame(nxt)

    def set_trim_in(self) -> None:
        if self._clip is None:
            return
        self._trim_start = self._current_frame
        if self._trim_end < self._trim_start:
            self._trim_end = self._trim_start
        self._update_trim_bar()

    def set_trim_out(self) -> None:
        if self._clip is None:
            return
        self._trim_end = self._current_frame
        if self._trim_start > self._trim_end:
            self._trim_start = self._trim_end
        self._update_trim_bar()

    def reset_trim(self) -> None:
        if self._clip is None:
            return
        self._trim_start = 0
        self._trim_end = self._clip.info.frame_count - 1
        self._update_trim_bar()

    def _update_trim_bar(self) -> None:
        total = self._clip.info.frame_count if self._clip is not None else 1
        self.trim_bar.set_state(total, self._trim_start, self._trim_end, self._current_frame)

    def _on_scrub_changed(self, value: int) -> None:
        self._current_frame = int(value)
        self._update_trim_bar()
        self._request_current_frame()

    # ------------------------------------------------------------------ Config & IR Filter Controls
    def _sync_controls_from_config(self) -> None:
        self._syncing_controls = True
        cfg = self._config.clamped()
        self._config = cfg

        idx_f = self.ir_filter_combo.findData(cfg.ir_filter)
        if idx_f >= 0:
            self.ir_filter_combo.setCurrentIndex(idx_f)

        idx_wb = self.wb_mode_combo.findData(cfg.wb_mode)
        if idx_wb >= 0:
            self.wb_mode_combo.setCurrentIndex(idx_wb)

        idx_cm = self.color_mode_combo.findData(cfg.color_mode)
        if idx_cm >= 0:
            self.color_mode_combo.setCurrentIndex(idx_cm)

        idx_lut = self.lut_combo.findData(cfg.lut_name)
        if idx_lut >= 0:
            self.lut_combo.setCurrentIndex(idx_lut)

        matched_mat = ""
        for mname, mvals in _MATRIX_PRESETS.items():
            if all(
                abs(cfg.mix_matrix[r][c] - mvals[r][c]) < 1e-3
                for r in range(3)
                for c in range(3)
            ):
                matched_mat = mname
                break
        idx_mat = self.matrix_combo.findData(matched_mat)
        if idx_mat >= 0:
            self.matrix_combo.setCurrentIndex(idx_mat)

        self.hot_pixel_slider.set_value(cfg.hot_pixel_threshold)
        self.vignette_slider.set_value(cfg.vignette_strength)
        self.wb_r_slider.set_value(cfg.wb_gains[0])
        self.wb_g_slider.set_value(cfg.wb_gains[1])
        self.wb_b_slider.set_value(cfg.wb_gains[2])
        self.hue_slider.set_value(cfg.hue_shift)
        self.sat_slider.set_value(cfg.saturation)
        self.exposure_slider.set_value(cfg.exposure_ev)
        self.highlights_slider.set_value(cfg.highlights)
        self.shadows_slider.set_value(cfg.shadows)
        self.dehaze_slider.set_value(cfg.dehaze_strength)
        self.clahe_slider.set_value(cfg.clahe_strength)
        self.denoise_spatial_slider.set_value(cfg.denoise_spatial)
        self.denoise_temporal_slider.set_value(cfg.denoise_temporal)
        self.sharpen_slider.set_value(cfg.sharpen_amount)

        self._apply_filter_ui_constraints()
        self._syncing_controls = False

    def _apply_filter_ui_constraints(self) -> None:
        """Disable color controls for 950nm (strict monochrome) and show filter adaptation note."""
        ir_filter = self._config.ir_filter
        prof = get_ir_filter_profile(ir_filter)
        is_950 = prof.strict_monochrome

        if is_950:
            self.ir_filter_note.setText("950nm: No visible color — monochrome only (color controls locked).")
        elif ir_filter == "850nm":
            self.ir_filter_note.setText("850nm: Pure NIR — adapted for high-SNR monochrome / false-color LUT.")
        elif ir_filter == "720nm":
            self.ir_filter_note.setText("720nm: Subtle red edge + NIR — channel swap & contrast active.")
        else:
            self.ir_filter_note.setText("590nm: Super-color IR — full Aerochrome & channel separation active.")

        # 950nm locks out all color controls.
        color_enabled = not is_950
        self.wb_mode_combo.setEnabled(color_enabled)
        manual_wb = color_enabled and (self.wb_mode_combo.currentData() == "manual")
        self.wb_r_slider.setEnabled(manual_wb)
        self.wb_g_slider.setEnabled(manual_wb)
        self.wb_b_slider.setEnabled(manual_wb)

        self.color_mode_combo.setEnabled(color_enabled)
        mode = self.color_mode_combo.currentData()
        self.matrix_combo.setEnabled(color_enabled and mode == "channel_mix")
        self.rb_swap_btn.setEnabled(color_enabled and mode == "channel_mix")
        self.hue_slider.setEnabled(color_enabled and mode == "channel_mix")
        self.sat_slider.setEnabled(color_enabled and mode == "channel_mix")
        self.lut_combo.setEnabled(color_enabled)
        self._refresh_preset_combo()

    def _refresh_preset_combo(self) -> None:
        """Show only built-in presets compatible with the active IR filter."""
        prev = self.preset_combo.currentData()
        was_blocked = self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("-- Custom --", "")
        for pname in list_builtin_presets(ir_filter=self._config.ir_filter):
            self.preset_combo.addItem(pname, pname)
        idx = self.preset_combo.findData(prev) if prev else 0
        self.preset_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.preset_combo.blockSignals(was_blocked)

    def _read_controls_to_config(self) -> GradeConfig:
        return GradeConfig(
            version=1,
            ir_filter=self.ir_filter_combo.currentData(),
            hot_pixel_threshold=self.hot_pixel_slider.value(),
            vignette_strength=self.vignette_slider.value(),
            wb_mode=self.wb_mode_combo.currentData(),
            wb_gains=(self.wb_r_slider.value(), self.wb_g_slider.value(), self.wb_b_slider.value()),
            color_mode=self.color_mode_combo.currentData(),
            mix_matrix=[list(r) for r in self._config.mix_matrix],
            mono_weights=self._config.mono_weights,
            lut_name=self.lut_combo.currentData(),
            hue_shift=self.hue_slider.value(),
            saturation=self.sat_slider.value(),
            denoise_spatial=self.denoise_spatial_slider.value(),
            denoise_temporal=self.denoise_temporal_slider.value(),
            exposure_ev=self.exposure_slider.value(),
            highlights=self.highlights_slider.value(),
            shadows=self.shadows_slider.value(),
            dehaze_strength=self.dehaze_slider.value(),
            clahe_strength=self.clahe_slider.value(),
            sharpen_amount=self.sharpen_slider.value(),
        ).clamped()

    def _on_control_edited(self) -> None:
        if self._syncing_controls:
            return
        self._config = self._read_controls_to_config()
        self._apply_filter_ui_constraints()
        self._request_current_frame()

    def _on_lut_changed(self) -> None:
        if self._syncing_controls:
            return
        # Selecting a LUT palette automatically activates False-Color LUT mode.
        idx_cm = self.color_mode_combo.findData("false_color_lut")
        if idx_cm >= 0 and self.color_mode_combo.currentData() != "false_color_lut":
            self._syncing_controls = True
            self.color_mode_combo.setCurrentIndex(idx_cm)
            self._syncing_controls = False
        self._on_control_edited()

    def _on_ir_filter_changed(self) -> None:
        if self._syncing_controls:
            return
        selected = self.ir_filter_combo.currentData()
        self._config = self._config.adapted_for_filter(selected)
        self._sync_controls_from_config()
        self._request_current_frame()

    def _apply_preset_config(self, preset_cfg: GradeConfig) -> None:
        if not preset_cfg.is_compatible_with_filter(self._config.ir_filter):
            QMessageBox.information(
                self,
                "Incompatible Preset",
                f"This preset requires color capabilities not available on {self._config.ir_filter}.",
            )
            return
        # Presets are filter-agnostic looks; adapt them to the clip's active IR filter.
        self._config = preset_cfg.for_ir_filter(self._config.ir_filter)
        self._sync_controls_from_config()
        self._request_current_frame()

    def _on_preset_selected(self) -> None:
        if self._syncing_controls:
            return
        pname = self.preset_combo.currentData()
        if not pname:
            return
        self._apply_preset_config(load_preset(pname))

    def _on_matrix_preset_changed(self) -> None:
        if self._syncing_controls:
            return
        mname = self.matrix_combo.currentData()
        if mname in _MATRIX_PRESETS:
            self._config.mix_matrix = [list(r) for r in _MATRIX_PRESETS[mname]]
            self._config = self._config.clamped()
            self._request_current_frame()

    def _swap_rb_channels(self) -> None:
        m = self._config.mix_matrix
        self._config.mix_matrix = [list(m[2]), list(m[1]), list(m[0])]
        self._config = self._config.clamped()
        self._sync_controls_from_config()
        self._request_current_frame()

    def _reset_grade(self) -> None:
        self._config = GradeConfig().adapted_for_filter(self._config.ir_filter)
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(0)
        self.preset_combo.blockSignals(False)
        self._sync_controls_from_config()
        self._request_current_frame()

    def _on_view_mode_changed(self) -> None:
        mode = self.view_mode_combo.currentData()
        self.viewport.set_view_mode(mode)
        self._request_current_frame()

    # ------------------------------------------------------------------ Render Worker Callbacks
    def _request_current_frame(self) -> None:
        if self._clip is None:
            return
        scale = float(self.preview_scale_combo.currentData() or 0.5)
        need_before = self.viewport.view_mode() in ("before", "split")
        self._render_in_flight = True
        self._latest_req_id = self._render_worker.request_render(
            frame_index=self._current_frame,
            config=self._config,
            scale=scale,
            need_before=need_before,
        )

    def _on_frame_rendered(
        self,
        req_id: int,
        frame_idx: int,
        after_rgb,
        before_rgb,
        hist,
        render_ms: float,
    ) -> None:
        if req_id < self._latest_req_id:
            return
        self._render_in_flight = False
        self.viewport.set_frames(after_rgb, before_rgb)
        self.histogram_widget.set_histogram(hist)
        if self._clip is not None:
            info = self._clip.info
            tc = _format_timecode(frame_idx, info.fps)
            self.status_label.setText(
                f"Frame {frame_idx}/{info.frame_count - 1} ({tc})  |  "
                f"Trim [{self._trim_start}..{self._trim_end}]  |  "
                f"Filter: {self._config.ir_filter}  |  Render: {render_ms:.1f} ms"
            )

    def _on_render_failed(self, msg: str) -> None:
        self._render_in_flight = False
        self.stop_playback()
        self.status_label.setText(f"Render error: {msg}")

    # ------------------------------------------------------------------ Actions (Open/Save/Export)
    def _action_open_clip(self) -> None:
        start_dir = Path.cwd() / "videos"
        if not start_dir.is_dir():
            start_dir = Path.cwd()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open MotionCam RAW (.mcraw)",
            str(start_dir),
            "MotionCam RAW (*.mcraw);;All Files (*)",
        )
        if path:
            try:
                self.open_clip(path)
            except Exception as exc:
                QMessageBox.critical(self, "Open Failed", str(exc))

    def _action_load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load IR Grade Preset",
            str(Path.cwd() / "presets"),
            "IR Grade Preset (*.irgrade.json *.json)",
        )
        if path:
            try:
                self._apply_preset_config(GradeConfig.load_json(path))
            except Exception as exc:
                QMessageBox.critical(self, "Load Preset Failed", str(exc))

    def _action_save_preset(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save IR Grade Preset",
            str(Path.cwd() / "presets" / "custom.irgrade.json"),
            "IR Grade Preset (*.irgrade.json *.json)",
        )
        if path:
            self._config.save_json(path)

    def _action_save_sidecar(self) -> None:
        if self._clip is None:
            return
        sc = sidecar_path_for(self._clip.info.path)
        proj = ClipProject(
            clip_path=str(self._clip.info.path),
            trim_start_frame=self._trim_start,
            trim_end_frame=self._trim_end,
            grade_config=self._config,
        )
        save_project_sidecar(sc, proj)
        self.status_label.setText(f"Saved sidecar: {sc.name}")

    def _action_export_mp4(self) -> None:
        if self._clip is None:
            QMessageBox.information(self, "Export MP4", "Open an .mcraw clip first.")
            return
        if self._export_worker is not None and self._export_worker.isRunning():
            return
        self.stop_playback()
        default_out = self._clip.info.path.with_suffix(".mp4")
        out_path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Export Trimmed MP4 (H.264)",
            str(default_out),
            "MP4 Video (*.mp4)",
        )
        if not out_path_str:
            return
        out_path = Path(out_path_str)
        if out_path.suffix.lower() != ".mp4":
            out_path = out_path.with_suffix(".mp4")

        total = self._trim_end - self._trim_start + 1
        dlg = QProgressDialog("Exporting MP4...", "Cancel", 0, total, self)
        dlg.setWindowTitle("Exporting MP4")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setAutoClose(False)
        dlg.setMinimumDuration(0)
        self._progress_dialog = dlg

        opts = ExportOptions(
            output_path=out_path,
            start_frame=self._trim_start,
            end_frame=self._trim_end,
            crf=18,
            preset="medium",
            scale=1.0,
            include_audio=True,
        )
        worker = ExportWorker(self._clip, self._config, opts, self)
        self._export_worker = worker
        dlg.canceled.connect(worker.request_cancel)
        worker.progress.connect(lambda done, _tot: dlg.setValue(done))
        worker.finished_ok.connect(self._on_export_done)
        worker.cancelled.connect(self._on_export_cancelled)
        worker.failed.connect(self._on_export_failed)
        worker.start()

    def _close_progress_dialog(self) -> None:
        if self._progress_dialog is not None:
            self._progress_dialog.blockSignals(True)
            self._progress_dialog.close()
            self._progress_dialog.deleteLater()
            self._progress_dialog = None

    def _on_export_done(self, result) -> None:
        self._close_progress_dialog()
        self._export_worker = None
        QMessageBox.information(
            self,
            "Export Complete",
            f"Exported {result.frame_count} frames ({result.width}x{result.height}) "
            f"in {result.elapsed_s:.2f}s -> {result.output_path}",
        )

    def _on_export_cancelled(self) -> None:
        self._close_progress_dialog()
        self._export_worker = None
        self.status_label.setText("Export cancelled.")

    def _on_export_failed(self, msg: str) -> None:
        self._close_progress_dialog()
        self._export_worker = None
        QMessageBox.critical(self, "Export Failed", msg)

    def closeEvent(self, event) -> None:
        self.stop_playback()
        if self._export_worker is not None and self._export_worker.isRunning():
            self._export_worker.request_cancel()
            self._export_worker.wait(3000)
        self._render_worker.stop()
        if self._clip is not None:
            self._clip.close()
            self._clip = None
        super().closeEvent(event)
