"""Custom PySide6 widgets: Before/After viewport, live histogram, trim bar, and slider row."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSlider,
    QWidget,
)


def _numpy_rgb_to_qimage(rgb: np.ndarray) -> QImage:
    contig = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = contig.shape
    bytes_per_line = w * 3
    img = QImage(contig.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
    return img.copy()


class VideoViewport(QWidget):
    """Aspect-preserving preview canvas supporting Processed, Before, and Split modes."""

    split_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 320)
        self.setMouseTracking(True)

        self._after_img: QImage | None = None
        self._before_img: QImage | None = None
        self._view_mode: str = "processed"  # "processed" | "before" | "split"
        self._split_pos: float = 0.5
        self._dragging_split: bool = False

    def set_frames(self, after_rgb: np.ndarray | None, before_rgb: np.ndarray | None = None) -> None:
        self._after_img = _numpy_rgb_to_qimage(after_rgb) if after_rgb is not None else None
        self._before_img = _numpy_rgb_to_qimage(before_rgb) if before_rgb is not None else None
        self.update()

    def set_view_mode(self, mode: str) -> None:
        if mode in ("processed", "before", "split"):
            self._view_mode = mode
            self.update()

    def view_mode(self) -> str:
        return self._view_mode

    def split_pos(self) -> float:
        return self._split_pos

    def _target_rect(self, img: QImage) -> QRectF:
        w = float(self.width())
        h = float(self.height())
        iw = float(img.width())
        ih = float(img.height())
        if iw <= 0 or ih <= 0 or w <= 0 or h <= 0:
            return QRectF()
        scale = min(w / iw, h / ih)
        tw = iw * scale
        th = ih * scale
        x = (w - tw) * 0.5
        y = (h - th) * 0.5
        return QRectF(x, y, tw, th)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor(18, 20, 24))

        primary = self._after_img or self._before_img
        if primary is None:
            painter.setPen(QColor(135, 145, 160))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open an .mcraw file to begin")
            return

        dst = self._target_rect(primary)
        if self._view_mode == "before" and self._before_img is not None:
            painter.drawImage(dst, self._before_img)
            self._draw_badge(painter, dst.topLeft() + QPointF(10, 10), "BEFORE (Linear)")
            return

        if self._view_mode == "split" and self._before_img is not None and self._after_img is not None:
            split_x = dst.left() + dst.width() * self._split_pos
            painter.save()
            painter.setClipRect(QRectF(dst.left(), dst.top(), split_x - dst.left(), dst.height()))
            painter.drawImage(dst, self._before_img)
            painter.restore()

            painter.save()
            painter.setClipRect(QRectF(split_x, dst.top(), dst.right() - split_x, dst.height()))
            painter.drawImage(dst, self._after_img)
            painter.restore()

            # Divider line + handle
            pen = QPen(QColor(255, 180, 70), 2)
            painter.setPen(pen)
            painter.drawLine(QPointF(split_x, dst.top()), QPointF(split_x, dst.bottom()))
            handle_y = dst.center().y()
            painter.setBrush(QColor(255, 180, 70))
            painter.drawEllipse(QPointF(split_x, handle_y), 7, 7)

            self._draw_badge(painter, dst.topLeft() + QPointF(10, 10), "BEFORE")
            self._draw_badge(painter, QPointF(max(dst.left() + 80, dst.right() - 75), dst.top() + 10), "AFTER")
            return

        painter.drawImage(dst, self._after_img if self._after_img is not None else primary)

    @staticmethod
    def _draw_badge(painter: QPainter, pos: QPointF, text: str) -> None:
        rect = QRectF(pos.x(), pos.y(), 110 if len(text) > 8 else 64, 22)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 155))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QColor(235, 240, 245))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _update_split_from_x(self, x: float) -> None:
        img = self._after_img or self._before_img
        if img is None:
            return
        dst = self._target_rect(img)
        if dst.width() <= 1:
            return
        self._split_pos = max(0.02, min(0.98, (x - dst.left()) / dst.width()))
        self.split_changed.emit(self._split_pos)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._view_mode == "split" and event.button() == Qt.MouseButton.LeftButton:
            self._dragging_split = True
            self._update_split_from_x(event.position().x())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging_split and self._view_mode == "split":
            self._update_split_from_x(event.position().x())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging_split = False
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._view_mode == "split":
            self._split_pos = 0.5
            self.split_changed.emit(0.5)
            self.update()
        super().mouseDoubleClickEvent(event)


class HistogramWidget(QWidget):
    """Real-time 256-bin R, G, B, and Luma scope."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(110)
        self.setMaximumHeight(130)
        self._hist: dict[str, np.ndarray] | None = None

    def set_histogram(self, hist: dict[str, np.ndarray] | None) -> None:
        self._hist = hist
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.fillRect(rect, QColor(22, 24, 29))
        painter.setPen(QColor(52, 58, 68))
        painter.drawRect(rect)

        if not self._hist:
            return

        # Normalize using 99th percentile bin count (ignoring clipped endpoints if spiky)
        peak = max(
            1.0,
            float(
                max(
                    np.percentile(self._hist["r"], 99),
                    np.percentile(self._hist["g"], 99),
                    np.percentile(self._hist["b"], 99),
                    np.percentile(self._hist["luma"], 99),
                )
            )
            * 1.15,
        )

        w = float(rect.width())
        h = float(rect.height())
        x0 = float(rect.left())
        y0 = float(rect.bottom())

        channels = [
            ("r", QColor(235, 75, 75, 160), QColor(235, 75, 75, 55)),
            ("g", QColor(85, 210, 110, 160), QColor(85, 210, 110, 55)),
            ("b", QColor(80, 145, 245, 160), QColor(80, 145, 245, 55)),
            ("luma", QColor(230, 232, 238, 210), QColor(230, 232, 238, 35)),
        ]

        for key, stroke, fill in channels:
            bins = self._hist.get(key)
            if bins is None or len(bins) != 256:
                continue
            path = QPainterPath()
            path.moveTo(x0, y0)
            for i in range(256):
                px = x0 + (i / 255.0) * w
                norm = min(1.0, float(bins[i]) / peak)
                py = y0 - norm * (h - 6.0)
                path.lineTo(px, py)
            path.lineTo(x0 + w, y0)
            path.closeSubpath()
            painter.fillPath(path, fill)
            painter.setPen(QPen(stroke, 1.2))
            painter.drawPath(path)


class TrimRangeBar(QWidget):
    """Visual highlight strip showing [trim_start, trim_end] and current playhead."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(14)
        self._total: int = 1
        self._in_frame: int = 0
        self._out_frame: int = 0
        self._cur_frame: int = 0

    def set_state(self, total: int, in_frame: int, out_frame: int, cur_frame: int) -> None:
        self._total = max(1, total)
        self._in_frame = max(0, in_frame)
        self._out_frame = max(self._in_frame, out_frame)
        self._cur_frame = max(0, cur_frame)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        w = self.width()
        h = self.height()
        painter.fillRect(QRect(0, 4, w, h - 8), QColor(42, 46, 54))

        denom = max(1, self._total - 1)
        x_in = int(round((self._in_frame / denom) * w))
        x_out = int(round((self._out_frame / denom) * w))
        x_cur = int(round((self._cur_frame / denom) * w))

        span_w = max(2, x_out - x_in)
        painter.fillRect(QRect(x_in, 3, span_w, h - 6), QColor(65, 145, 225, 190))

        painter.setPen(QPen(QColor(255, 190, 75), 2))
        painter.drawLine(x_in, 1, x_in, h - 1)
        painter.drawLine(x_out, 1, x_out, h - 1)

        painter.setPen(QPen(QColor(245, 248, 252), 2))
        painter.drawLine(x_cur, 0, x_cur, h)


class SliderRow(QWidget):
    """Reusable labeled float slider with numeric readout and reset-on-double-click."""

    value_changed = Signal(float)

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        step: float,
        default_val: float,
        decimals: int = 2,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = float(min_val)
        self._max = float(max_val)
        self._step = float(step)
        self._default = float(default_val)
        self._decimals = decimals
        self._scale = int(round(1.0 / self._step)) if self._step > 0 else 100
        self._blocking = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        layout.setSpacing(6)

        self._label = QLabel(label)
        self._label.setFixedWidth(108)
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(int(round(self._min * self._scale)), int(round(self._max * self._scale)))
        self._val_label = QLabel()
        self._val_label.setFixedWidth(48)
        self._val_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        layout.addWidget(self._label)
        layout.addWidget(self._slider, 1)
        layout.addWidget(self._val_label)

        self._slider.valueChanged.connect(self._on_slider_changed)
        self.set_value(default_val)

    def _on_slider_changed(self, raw: int) -> None:
        val = raw / float(self._scale)
        self._val_label.setText(f"{val:.{self._decimals}f}")
        if not self._blocking:
            self.value_changed.emit(val)

    def value(self) -> float:
        return self._slider.value() / float(self._scale)

    def set_value(self, val: float) -> None:
        self._blocking = True
        clamped = max(self._min, min(self._max, float(val)))
        self._slider.setValue(int(round(clamped * self._scale)))
        self._val_label.setText(f"{clamped:.{self._decimals}f}")
        self._blocking = False

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self.isEnabled():
            self.set_value(self._default)
            self.value_changed.emit(self._default)
        super().mouseDoubleClickEvent(event)
