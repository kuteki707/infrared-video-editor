"""Background Qt worker threads for non-blocking frame rendering and MP4 export."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from PySide6.QtCore import QThread, Signal

from ir_editor.decoder import McrawClip
from ir_editor.export import ExportCancelledError, ExportOptions, export_clip
from ir_editor.pipeline import GradeConfig, compute_histogram, process_frame

_BEFORE_CONFIG = GradeConfig(
    hot_pixel_threshold=0.0,
    vignette_strength=1.0,
    wb_mode="as_shot",
    color_mode="channel_mix",
)


@dataclass(frozen=True)
class RenderRequest:
    request_id: int
    frame_index: int
    config: GradeConfig
    scale: float
    need_before: bool


class RenderWorker(QThread):
    """Latest-request-wins background frame decoder + IR CV pipeline worker."""

    frame_rendered = Signal(int, int, object, object, object, float)
    render_failed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cond = threading.Condition()
        self._exec_lock = threading.Lock()
        self._clip: McrawClip | None = None
        self._pending: RenderRequest | None = None
        self._stopping = False
        self._next_id = 0

    def set_clip(self, clip: McrawClip | None) -> None:
        # Wait for any active frame render to finish before swapping/closing the clip.
        with self._exec_lock:
            with self._cond:
                self._clip = clip
                self._pending = None
                self._cond.notify_all()

    def request_render(
        self,
        frame_index: int,
        config: GradeConfig,
        scale: float,
        need_before: bool,
    ) -> int:
        with self._cond:
            self._next_id += 1
            req_id = self._next_id
            self._pending = RenderRequest(
                request_id=req_id,
                frame_index=frame_index,
                config=config,
                scale=scale,
                need_before=need_before,
            )
            self._cond.notify_all()
            return req_id

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            self._pending = None
            self._cond.notify_all()
        self.wait(3000)

    def run(self) -> None:
        while True:
            with self._cond:
                while not self._stopping and (self._pending is None or self._clip is None):
                    self._cond.wait(timeout=0.25)
                if self._stopping:
                    return
                req = self._pending
                clip = self._clip
                self._pending = None

            if req is None or clip is None:
                continue

            try:
                with self._exec_lock:
                    with self._cond:
                        if self._stopping or self._clip is not clip:
                            continue
                    raw = clip.get_frame(req.frame_index)
                    neighbors = None
                    if req.config.denoise_temporal > 0.0:
                        neighbors = []
                        if req.frame_index > 0:
                            neighbors.append(clip.get_frame(req.frame_index - 1))
                        if req.frame_index + 1 < clip.info.frame_count:
                            neighbors.append(clip.get_frame(req.frame_index + 1))

                processed = process_frame(
                    raw,
                    req.config,
                    bayer_pattern=clip.info.bayer_pattern,
                    scale=req.scale,
                    neighbor_frames=neighbors,
                )

                before_rgb = None
                if req.need_before:
                    before_res = process_frame(
                        raw,
                        _BEFORE_CONFIG,
                        bayer_pattern=clip.info.bayer_pattern,
                        scale=req.scale,
                    )
                    before_rgb = before_res.rgb_u8

                hist = compute_histogram(processed.rgb_u8)
                self.frame_rendered.emit(
                    req.request_id,
                    req.frame_index,
                    processed.rgb_u8,
                    before_rgb,
                    hist,
                    processed.render_time_ms,
                )
            except Exception as exc:
                self.render_failed.emit(str(exc))


class ExportWorker(QThread):
    """Background FFmpeg MP4 export worker with progress and cancellation."""

    progress = Signal(int, int)
    finished_ok = Signal(object)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, clip: McrawClip, config: GradeConfig, options: ExportOptions, parent=None) -> None:
        super().__init__(parent)
        self._clip = clip
        self._config = config
        self._options = options
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        def _on_progress(done: int, total: int) -> bool:
            self.progress.emit(done, total)
            return not self._cancel_requested

        try:
            result = export_clip(
                self._clip,
                self._config,
                self._options,
                progress_callback=_on_progress,
            )
            self.finished_ok.emit(result)
        except ExportCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))
