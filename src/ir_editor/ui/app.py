"""PySide6 application bootstrap with dark Fusion theme."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from ir_editor.ui.main_window import MainWindow


def _apply_dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(28, 31, 36))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(232, 236, 242))
    palette.setColor(QPalette.ColorRole.Base, QColor(20, 22, 26))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(34, 38, 44))
    palette.setColor(QPalette.ColorRole.Text, QColor(232, 236, 242))
    palette.setColor(QPalette.ColorRole.Button, QColor(44, 49, 58))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(232, 236, 242))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(68, 138, 220))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)


def launch_gui(initial_clip: Path | None = None) -> int:
    """Create QApplication, show MainWindow, and enter Qt event loop."""
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv[:1])
    _apply_dark_palette(app)  # type: ignore[arg-type]

    win = MainWindow(initial_clip=initial_clip)
    win.showMaximized()
    if owns_app:
        return int(app.exec())
    return 0
