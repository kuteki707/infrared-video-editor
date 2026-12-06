"""Built-in false-color 256-entry RGB colormaps for infrared visualization."""

from __future__ import annotations

import cv2
import numpy as np

AVAILABLE_LUTS: tuple[str, ...] = ("ironbow", "inferno", "viridis", "plasma", "hot")


def _build_ironbow_lut() -> np.ndarray:
    """Construct a classic 256-entry Ironbow thermal false-color LUT (float32 [0, 1])."""
    stops = np.array(
        [
            [0.00, 0.00, 0.00, 0.00],
            [0.15, 0.14, 0.02, 0.35],
            [0.35, 0.50, 0.05, 0.55],
            [0.55, 0.85, 0.22, 0.20],
            [0.75, 0.98, 0.62, 0.05],
            [0.90, 1.00, 0.92, 0.38],
            [1.00, 1.00, 1.00, 1.00],
        ],
        dtype=np.float32,
    )
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty((256, 3), dtype=np.float32)
    for ch in range(3):
        lut[:, ch] = np.interp(x, stops[:, 0], stops[:, ch + 1])
    return lut


def _build_cv_lut(colormap_id: int) -> np.ndarray:
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    bgr = cv2.applyColorMap(ramp, colormap_id).reshape(256, 3)
    rgb = bgr[:, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb)


_LUTS: dict[str, np.ndarray] = {
    "ironbow": _build_ironbow_lut(),
    "inferno": _build_cv_lut(cv2.COLORMAP_INFERNO),
    "viridis": _build_cv_lut(cv2.COLORMAP_VIRIDIS),
    "plasma": _build_cv_lut(cv2.COLORMAP_PLASMA),
    "hot": _build_cv_lut(cv2.COLORMAP_HOT),
}


def get_lut(name: str) -> np.ndarray:
    """Return a (256, 3) float32 RGB LUT for the given palette name."""
    key = name.strip().lower()
    if key not in _LUTS:
        return _LUTS["ironbow"]
    return _LUTS[key]
