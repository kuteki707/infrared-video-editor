"""GradeConfig schema, IR filter profiles, validation, and preset helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

WBMode = Literal["as_shot", "gray_world", "manual"]
ColorMode = Literal["channel_mix", "monochrome", "false_color_lut"]
IRFilter = Literal["590nm", "720nm", "850nm", "950nm"]

AVAILABLE_IR_FILTERS: tuple[IRFilter, ...] = ("590nm", "720nm", "850nm", "950nm")

_DEFAULT_IDENTITY_MATRIX = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
]

BUILTIN_PRESETS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "presets"


@dataclass(frozen=True)
class IRFilterProfile:
    """Physical passband profile and adaptation defaults for an IR cut-on filter."""

    name: IRFilter
    label: str
    has_color: bool
    strict_monochrome: bool
    default_color_mode: ColorMode
    default_wb_mode: WBMode
    default_mix_matrix: tuple[tuple[float, float, float], ...]
    default_mono_weights: tuple[float, float, float]
    default_saturation: float
    default_dehaze_strength: float
    default_clahe_strength: float


IR_FILTER_PROFILES: dict[IRFilter, IRFilterProfile] = {
    "590nm": IRFilterProfile(
        name="590nm",
        label="590nm (Super-Color IR)",
        has_color=True,
        strict_monochrome=False,
        default_color_mode="channel_mix",
        default_wb_mode="gray_world",
        default_mix_matrix=(
            (-2.20, -0.30, 3.50),
            (0.85, 0.75, -0.60),
            (2.40, 0.25, -1.65),
        ),
        default_mono_weights=(0.55, 0.30, 0.15),
        default_saturation=1.75,
        default_dehaze_strength=0.20,
        default_clahe_strength=0.20,
    ),
    "720nm": IRFilterProfile(
        name="720nm",
        label="720nm (Standard Deep Red + NIR)",
        has_color=True,
        strict_monochrome=False,
        default_color_mode="channel_mix",
        default_wb_mode="as_shot",
        default_mix_matrix=(
            (0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
        ),
        default_mono_weights=(0.45, 0.35, 0.20),
        default_saturation=1.20,
        default_dehaze_strength=0.25,
        default_clahe_strength=0.30,
    ),
    "850nm": IRFilterProfile(
        name="850nm",
        label="850nm (Pure NIR — High Contrast B&W)",
        has_color=False,
        strict_monochrome=False,
        default_color_mode="monochrome",
        default_wb_mode="manual",
        default_mix_matrix=(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        default_mono_weights=(0.25, 0.50, 0.25),
        default_saturation=1.0,
        default_dehaze_strength=0.25,
        default_clahe_strength=0.40,
    ),
    "950nm": IRFilterProfile(
        name="950nm",
        label="950nm (Deep Pure NIR — Monochrome Only)",
        has_color=False,
        strict_monochrome=True,
        default_color_mode="monochrome",
        default_wb_mode="manual",
        default_mix_matrix=(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        default_mono_weights=(0.25, 0.50, 0.25),
        default_saturation=0.0,
        default_dehaze_strength=0.30,
        default_clahe_strength=0.50,
    ),
}


def get_ir_filter_profile(ir_filter: str) -> IRFilterProfile:
    """Return the IRFilterProfile for a filter key, defaulting to 720nm."""
    key = ir_filter.strip().lower()
    if key in IR_FILTER_PROFILES:
        return IR_FILTER_PROFILES[key]  # type: ignore[index]
    return IR_FILTER_PROFILES["720nm"]


def infer_ir_filter_from_path(path: str | Path) -> IRFilter | None:
    """Infer IR filter wavelength from parent directory names (e.g. videos/950nm/clip.mcraw)."""
    p = Path(path)
    # Check closest parent directories first, then filename stem tokens.
    candidates = [part.strip().lower() for part in reversed(p.parent.parts)]
    candidates.append(p.stem.strip().lower())
    for token in candidates:
        for f_name in AVAILABLE_IR_FILTERS:
            num = f_name.removesuffix("nm")
            if token == f_name or token == num or f_name in token:
                return f_name
    return None


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


@dataclass
class GradeConfig:
    """Non-destructive configuration for the 9-stage IR Computer Vision pipeline."""

    version: int = 1
    ir_filter: IRFilter = "720nm"
    hot_pixel_threshold: float = 0.15
    vignette_strength: float = 1.0
    wb_mode: WBMode = "as_shot"
    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    color_mode: ColorMode = "channel_mix"
    mix_matrix: list[list[float]] = field(
        default_factory=lambda: [list(row) for row in _DEFAULT_IDENTITY_MATRIX]
    )
    mono_weights: tuple[float, float, float] = (0.5, 0.35, 0.15)
    lut_name: str = "ironbow"
    hue_shift: float = 0.0
    saturation: float = 1.0
    denoise_spatial: float = 0.0
    denoise_temporal: float = 0.0
    exposure_ev: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    dehaze_strength: float = 0.0
    clahe_strength: float = 0.0
    sharpen_amount: float = 0.0

    def clamped(self) -> GradeConfig:
        """Return a copy with all numeric fields clamped and filter invariants enforced."""
        ir_filter: IRFilter = (
            self.ir_filter if self.ir_filter in AVAILABLE_IR_FILTERS else "720nm"
        )
        wb_mode: WBMode = self.wb_mode if self.wb_mode in ("as_shot", "gray_world", "manual") else "as_shot"
        color_mode: ColorMode = (
            self.color_mode
            if self.color_mode in ("channel_mix", "monochrome", "false_color_lut")
            else "channel_mix"
        )
        matrix = [
            [_clamp(v, -4.0, 4.0) for v in row[:3]]
            for row in self.mix_matrix[:3]
        ]
        while len(matrix) < 3:
            matrix.append(list(_DEFAULT_IDENTITY_MATRIX[len(matrix)]))
        for i, row in enumerate(matrix):
            while len(row) < 3:
                row.append(_DEFAULT_IDENTITY_MATRIX[i][len(row)])

        mono_weights = (
            _clamp(self.mono_weights[0], 0.0, 2.0),
            _clamp(self.mono_weights[1], 0.0, 2.0),
            _clamp(self.mono_weights[2], 0.0, 2.0),
        )
        hue_shift = _clamp(self.hue_shift, -180.0, 180.0)
        saturation = _clamp(self.saturation, 0.0, 2.0)

        # 950nm passes zero visible light and Bayer dyes are transparent -> strictly monochrome.
        if ir_filter == "950nm":
            color_mode = "monochrome"
            wb_mode = "manual"
            mono_weights = (0.25, 0.50, 0.25)
            hue_shift = 0.0
            saturation = 0.0

        return GradeConfig(
            version=int(self.version),
            ir_filter=ir_filter,
            hot_pixel_threshold=_clamp(self.hot_pixel_threshold, 0.0, 1.0),
            vignette_strength=_clamp(self.vignette_strength, 0.0, 1.5),
            wb_mode=wb_mode,
            wb_gains=(
                _clamp(self.wb_gains[0], 0.1, 8.0),
                _clamp(self.wb_gains[1], 0.1, 8.0),
                _clamp(self.wb_gains[2], 0.1, 8.0),
            ),
            color_mode=color_mode,
            mix_matrix=matrix,
            mono_weights=mono_weights,
            lut_name=str(self.lut_name),
            hue_shift=hue_shift,
            saturation=saturation,
            denoise_spatial=_clamp(self.denoise_spatial, 0.0, 1.0),
            denoise_temporal=_clamp(self.denoise_temporal, 0.0, 1.0),
            exposure_ev=_clamp(self.exposure_ev, -4.0, 4.0),
            highlights=_clamp(self.highlights, -1.0, 1.0),
            shadows=_clamp(self.shadows, -1.0, 1.0),
            dehaze_strength=_clamp(self.dehaze_strength, 0.0, 1.0),
            clahe_strength=_clamp(self.clahe_strength, 0.0, 1.0),
            sharpen_amount=_clamp(self.sharpen_amount, 0.0, 2.0),
        )

    def adapted_for_filter(self, ir_filter: IRFilter) -> GradeConfig:
        """Return a new GradeConfig adapted to the selected IR filter passband."""
        prof = get_ir_filter_profile(ir_filter)
        return GradeConfig(
            version=self.version,
            ir_filter=prof.name,
            hot_pixel_threshold=self.hot_pixel_threshold,
            vignette_strength=self.vignette_strength,
            wb_mode=prof.default_wb_mode,
            wb_gains=(1.0, 1.0, 1.0) if prof.strict_monochrome else self.wb_gains,
            color_mode=prof.default_color_mode,
            mix_matrix=[list(r) for r in prof.default_mix_matrix],
            mono_weights=prof.default_mono_weights,
            lut_name=self.lut_name,
            hue_shift=0.0 if prof.strict_monochrome else self.hue_shift,
            saturation=prof.default_saturation,
            denoise_spatial=self.denoise_spatial,
            denoise_temporal=self.denoise_temporal,
            exposure_ev=self.exposure_ev,
            highlights=self.highlights,
            shadows=self.shadows,
            dehaze_strength=prof.default_dehaze_strength,
            clahe_strength=prof.default_clahe_strength,
            sharpen_amount=self.sharpen_amount,
        ).clamped()

    def _is_neutral_baseline(self) -> bool:
        return (
            self.hot_pixel_threshold == 0.0
            and self.exposure_ev == 0.0
            and self.dehaze_strength == 0.0
            and self.clahe_strength == 0.0
            and self.color_mode == "channel_mix"
            and self.mix_matrix == _DEFAULT_IDENTITY_MATRIX
        )

    def _has_spectral_color_grade(self) -> bool:
        """True when this preset depends on RGB/visible-edge color separation."""
        if self.color_mode != "channel_mix":
            return False
        return (
            self.mix_matrix != _DEFAULT_IDENTITY_MATRIX
            or abs(self.hue_shift) > 1e-3
            or self.saturation > 1.0 + 1e-3
        )

    def is_compatible_with_filter(self, ir_filter: IRFilter) -> bool:
        """Return whether applying this preset physically makes sense for ir_filter."""
        prof = get_ir_filter_profile(ir_filter)
        if prof.strict_monochrome:
            # 950nm has zero color: disallow color-separation presets and color LUTs.
            if self.color_mode == "false_color_lut" or self._has_spectral_color_grade():
                return False
            return True
        if not prof.has_color and self._has_spectral_color_grade():
            # 850nm has no visible color separation: disallow Aerochrome / channel-mix color looks.
            return False
        return True

    def for_ir_filter(self, ir_filter: IRFilter) -> GradeConfig:
        """Adapt this preset/look to fit a specific physical IR filter wavelength."""
        prof = get_ir_filter_profile(ir_filter)
        is_neutral = self._is_neutral_baseline()

        color_mode = self.color_mode
        mono_weights = self.mono_weights
        hue_shift = self.hue_shift
        saturation = self.saturation
        exposure_ev = self.exposure_ev
        dehaze_strength = self.dehaze_strength
        clahe_strength = self.clahe_strength

        if prof.name == "590nm":
            if color_mode == "monochrome":
                mono_weights = prof.default_mono_weights
        elif prof.name == "720nm":
            if color_mode == "monochrome":
                mono_weights = prof.default_mono_weights
            elif color_mode == "channel_mix" and not is_neutral:
                # 720nm has weaker visible-edge chroma than 590nm; compensate slightly.
                if saturation > 1.0:
                    saturation = min(2.0, saturation * 1.15)
                exposure_ev = min(4.0, exposure_ev + 0.15)
                if dehaze_strength > 0.0:
                    dehaze_strength = min(1.0, dehaze_strength + 0.05)
        elif prof.name == "850nm":
            mono_weights = prof.default_mono_weights
            if color_mode == "channel_mix" and not is_neutral:
                color_mode = "monochrome"
                hue_shift = 0.0
                saturation = 1.0
                clahe_strength = max(clahe_strength, 0.35)
            if not is_neutral:
                exposure_ev = min(4.0, exposure_ev + 0.20)
        elif prof.name == "950nm":
            mono_weights = prof.default_mono_weights
            if not is_neutral:
                exposure_ev = min(4.0, exposure_ev + 0.35)
                if clahe_strength > 0.0:
                    clahe_strength = max(clahe_strength, 0.40)

        return GradeConfig(
            version=self.version,
            ir_filter=prof.name,
            hot_pixel_threshold=self.hot_pixel_threshold,
            vignette_strength=self.vignette_strength,
            wb_mode=self.wb_mode,
            wb_gains=self.wb_gains,
            color_mode=color_mode,
            mix_matrix=[list(r) for r in self.mix_matrix],
            mono_weights=mono_weights,
            lut_name=self.lut_name,
            hue_shift=hue_shift,
            saturation=saturation,
            denoise_spatial=self.denoise_spatial,
            denoise_temporal=self.denoise_temporal,
            exposure_ev=exposure_ev,
            highlights=self.highlights,
            shadows=self.shadows,
            dehaze_strength=dehaze_strength,
            clahe_strength=clahe_strength,
            sharpen_amount=self.sharpen_amount,
        ).clamped()

    def to_dict(self, include_ir_filter: bool = True) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        data = asdict(self)
        data["wb_gains"] = list(self.wb_gains)
        data["mono_weights"] = list(self.mono_weights)
        if not include_ir_filter:
            data.pop("ir_filter", None)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GradeConfig:
        """Construct a GradeConfig from a dictionary, filling missing defaults."""
        defaults = cls()
        wb_gains_raw = data.get("wb_gains", defaults.wb_gains)
        mono_raw = data.get("mono_weights", defaults.mono_weights)
        matrix_raw = data.get("mix_matrix", defaults.mix_matrix)
        return cls(
            version=int(data.get("version", defaults.version)),
            ir_filter=data.get("ir_filter", defaults.ir_filter),
            hot_pixel_threshold=float(data.get("hot_pixel_threshold", defaults.hot_pixel_threshold)),
            vignette_strength=float(data.get("vignette_strength", defaults.vignette_strength)),
            wb_mode=data.get("wb_mode", defaults.wb_mode),
            wb_gains=(float(wb_gains_raw[0]), float(wb_gains_raw[1]), float(wb_gains_raw[2])),
            color_mode=data.get("color_mode", defaults.color_mode),
            mix_matrix=[[float(x) for x in row] for row in matrix_raw],
            mono_weights=(float(mono_raw[0]), float(mono_raw[1]), float(mono_raw[2])),
            lut_name=str(data.get("lut_name", defaults.lut_name)),
            hue_shift=float(data.get("hue_shift", defaults.hue_shift)),
            saturation=float(data.get("saturation", defaults.saturation)),
            denoise_spatial=float(data.get("denoise_spatial", defaults.denoise_spatial)),
            denoise_temporal=float(data.get("denoise_temporal", defaults.denoise_temporal)),
            exposure_ev=float(data.get("exposure_ev", defaults.exposure_ev)),
            highlights=float(data.get("highlights", defaults.highlights)),
            shadows=float(data.get("shadows", defaults.shadows)),
            dehaze_strength=float(data.get("dehaze_strength", defaults.dehaze_strength)),
            clahe_strength=float(data.get("clahe_strength", defaults.clahe_strength)),
            sharpen_amount=float(data.get("sharpen_amount", defaults.sharpen_amount)),
        ).clamped()

    def save_json(self, path: str | Path, include_ir_filter: bool = False) -> None:
        """Write GradeConfig to a human-readable .irgrade.json preset file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(include_ir_filter=include_ir_filter), indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: str | Path) -> GradeConfig:
        """Load GradeConfig from a JSON preset file."""
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def list_builtin_presets(
    presets_dir: Path | None = None,
    ir_filter: IRFilter | None = None,
) -> dict[str, Path]:
    """Return mapping of preset stem -> Path, optionally filtered for ir_filter compatibility."""
    root = presets_dir or BUILTIN_PRESETS_DIR
    if not root.is_dir():
        return {}
    out: dict[str, Path] = {}
    for p in sorted(root.glob("*.irgrade.json")):
        name = p.name.removesuffix(".irgrade.json")
        if ir_filter is not None:
            try:
                cfg = GradeConfig.load_json(p)
            except Exception:
                continue
            if not cfg.is_compatible_with_filter(ir_filter):
                continue
        out[name] = p
    return out


def load_preset(
    name_or_path: str | Path,
    presets_dir: Path | None = None,
    ir_filter: IRFilter | None = None,
) -> GradeConfig:
    """Load a GradeConfig preset and optionally adapt it to a physical IR filter."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        cfg = GradeConfig.load_json(candidate)
    else:
        builtins = list_builtin_presets(presets_dir)
        key = str(name_or_path).removesuffix(".irgrade.json")
        if key not in builtins:
            raise FileNotFoundError(f"Preset not found: {name_or_path}")
        cfg = GradeConfig.load_json(builtins[key])
    return cfg.for_ir_filter(ir_filter) if ir_filter is not None else cfg
