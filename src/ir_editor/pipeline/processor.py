"""Deterministic 9-stage float32 Infrared Computer Vision processing pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from ir_editor.decoder import RawFrame
from ir_editor.pipeline.config import GradeConfig
from ir_editor.pipeline.luts import get_lut

# Mapping from Bayer pattern name to (row, col) indices of (R, Gr, Gb, B) in a 2x2 quad,
# plus the corresponding OpenCV demosaicing code that produces RGB output.
_BAYER_SPEC: dict[str, tuple[tuple[int, int, int, int], int]] = {
    # (r_idx, gr_idx, gb_idx, b_idx) over [00, 01, 10, 11], OpenCV EA demosaic code -> RGB
    "RGGB": ((0, 1, 2, 3), cv2.COLOR_BayerBG2RGB_EA),
    "BGGR": ((3, 2, 1, 0), cv2.COLOR_BayerRG2RGB_EA),
    "GRBG": ((1, 0, 3, 2), cv2.COLOR_BayerGB2RGB_EA),
    "GBRG": ((2, 3, 0, 1), cv2.COLOR_BayerGR2RGB_EA),
}

_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# 4096-entry linear [0, 1] -> sRGB uint8 lookup table (exceeds 8-bit precision by 16x).
_SRGB_X = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
_SRGB_LUT_U8 = np.clip(
    np.where(
        _SRGB_X <= 0.0031308,
        12.92 * _SRGB_X,
        1.055 * np.power(np.maximum(_SRGB_X, 0.0031308), 1.0 / 2.4) - 0.055,
    )
    * 255.0
    + 0.5,
    0.0,
    255.0,
).astype(np.uint8)


@dataclass
class ProcessedFrame:
    """Output of the IR CV pipeline for display, histogram analysis, or export."""

    rgb_u8: np.ndarray
    width: int
    height: int
    render_time_ms: float
    stage_timings_ms: dict[str, float] = field(default_factory=dict)


def _extract_planes(bayer: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the 4 sub-sampled 2x2 Bayer planes (00, 01, 10, 11)."""
    return (
        bayer[0::2, 0::2],
        bayer[0::2, 1::2],
        bayer[1::2, 0::2],
        bayer[1::2, 1::2],
    )


def _assemble_planes(
    planes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    dtype: np.dtype,
) -> np.ndarray:
    """Reinterleave 4 sub-planes back into a full-resolution Bayer mosaic."""
    p00, p01, p10, p11 = planes
    h2, w2 = p00.shape
    out = np.empty((h2 * 2, w2 * 2), dtype=dtype)
    out[0::2, 0::2] = p00
    out[0::2, 1::2] = p01
    out[1::2, 0::2] = p10
    out[1::2, 1::2] = p11
    return out


def normalize_bayer_planes(
    frame: RawFrame,
    bayer_pattern: str = "RGGB",
) -> list[np.ndarray]:
    """Stage 1: Subtract per-channel black level and normalize by (white - black)."""
    pattern = bayer_pattern.upper()
    if pattern not in _BAYER_SPEC:
        pattern = "RGGB"
    quad_map, _ = _BAYER_SPEC[pattern]

    raw_planes = _extract_planes(frame.bayer)
    # Return planes ordered as [R, Gr, Gb, B] in float32.
    ordered: list[np.ndarray] = []
    for ch_idx, raw_pos in enumerate(quad_map):
        bl = float(frame.black_level[ch_idx])
        denom = max(1.0, float(frame.white_level) - bl)
        plane = (raw_planes[raw_pos].astype(np.float32) - bl) / denom
        np.maximum(plane, 0.0, out=plane)
        ordered.append(plane)
    return ordered


def repair_hot_pixels(planes: list[np.ndarray], threshold: float) -> list[np.ndarray]:
    """Stage 2: Per-Bayer-plane 3x3 median spike repair."""
    if threshold <= 0.0:
        return planes
    repaired: list[np.ndarray] = []
    for plane in planes:
        med = cv2.medianBlur(plane, 3)
        mask = np.abs(plane - med) > threshold
        if np.any(mask):
            fixed = plane.copy()
            fixed[mask] = med[mask]
            repaired.append(fixed)
        else:
            repaired.append(plane)
    return repaired


def apply_lens_shading(
    planes: list[np.ndarray],
    lens_shading_map: np.ndarray | None,
    strength: float,
) -> list[np.ndarray]:
    """Stage 3: Bilinearly upsample 4-channel lens shading map and apply vignette gain."""
    if lens_shading_map is None or strength <= 0.0 or lens_shading_map.shape[0] != 4:
        return planes
    h2, w2 = planes[0].shape
    out: list[np.ndarray] = []
    for idx, plane in enumerate(planes):
        gain_map = cv2.resize(
            lens_shading_map[idx].astype(np.float32, copy=False),
            (w2, h2),
            interpolation=cv2.INTER_LINEAR,
        )
        if strength != 1.0:
            gain_map = 1.0 + strength * (gain_map - 1.0)
        out.append(plane * gain_map)
    return out


def demosaic_planes(
    planes_rggb: list[np.ndarray],
    bayer_pattern: str,
    scale: float,
) -> np.ndarray:
    """Stage 4: Fast 2x2 superpixel binning for preview (<1.0) or edge-aware demosaic at 1.0."""
    pattern = bayer_pattern.upper()
    if pattern not in _BAYER_SPEC:
        pattern = "RGGB"
    quad_map, cv_code = _BAYER_SPEC[pattern]

    r_plane, gr_plane, gb_plane, b_plane = planes_rggb
    if scale < 1.0:
        g_plane = 0.5 * (gr_plane + gb_plane)
        rgb = np.stack([r_plane, g_plane, b_plane], axis=-1)
        if abs(scale - 0.5) > 1e-3:
            h2, w2 = r_plane.shape
            target_w = max(2, int(round(w2 * 2 * scale)))
            target_h = max(2, int(round(h2 * 2 * scale)))
            interp = cv2.INTER_AREA if scale < 0.5 else cv2.INTER_LINEAR
            rgb = cv2.resize(rgb, (target_w, target_h), interpolation=interp)
        return np.ascontiguousarray(rgb, dtype=np.float32)

    # Reorder [R, Gr, Gb, B] back into physical quad positions [00, 01, 10, 11].
    physical: list[np.ndarray | None] = [None, None, None, None]
    for ch_idx, raw_pos in enumerate(quad_map):
        physical[raw_pos] = planes_rggb[ch_idx]

    bayer_f32 = _assemble_planes(
        (physical[0], physical[1], physical[2], physical[3]),  # type: ignore[arg-type]
        dtype=np.float32,
    )
    peak = max(1.0, float(np.max(bayer_f32)))
    bayer_u16 = np.clip(bayer_f32 / peak * 65535.0, 0.0, 65535.0).astype(np.uint16)
    rgb_u16 = cv2.demosaicing(bayer_u16, cv_code)
    return rgb_u16.astype(np.float32) * (peak / 65535.0)


def apply_white_balance(
    rgb: np.ndarray,
    cfg: GradeConfig,
    as_shot_neutral: tuple[float, float, float],
) -> np.ndarray:
    """Stage 5: Apply as-shot, gray-world, or manual RGB white-balance gains."""
    # 950nm has no visible color; avoid amplifying individual Bayer channels via WB gains.
    if cfg.ir_filter == "950nm":
        return rgb

    if cfg.wb_mode == "as_shot":
        nr, ng, nb = (max(float(v), 1e-4) for v in as_shot_neutral)
        # Scale relative to green neutral so overall luminance stays stable.
        gains = np.array([ng / nr, 1.0, ng / nb], dtype=np.float32)
    elif cfg.wb_mode == "gray_world":
        mr, mg, mb = cv2.mean(rgb)[:3]
        mr, mg, mb = max(float(mr), 1e-4), max(float(mg), 1e-4), max(float(mb), 1e-4)
        gains = np.array(
            [np.clip(mg / mr, 0.1, 8.0), 1.0, np.clip(mg / mb, 0.1, 8.0)],
            dtype=np.float32,
        )
    else:
        gains = np.array(cfg.wb_gains, dtype=np.float32)

    return rgb * gains.reshape((1, 1, 3))


def _hue_sat_matrix(hue_deg: float, sat: float) -> np.ndarray:
    """Build a 3x3 linear RGB matrix combining YIQ hue rotation and luma-preserving saturation."""
    rad = np.deg2rad(hue_deg)
    c = float(np.cos(rad))
    s = float(np.sin(rad))
    # Standard RGB <-> YIQ matrices
    rgb_to_yiq = np.array(
        [
            [0.299, 0.587, 0.114],
            [0.5959, -0.2746, -0.3213],
            [0.2115, -0.5227, 0.3112],
        ],
        dtype=np.float32,
    )
    yiq_to_rgb = np.array(
        [
            [1.0, 0.956, 0.619],
            [1.0, -0.272, -0.647],
            [1.0, -1.106, 1.703],
        ],
        dtype=np.float32,
    )
    rot_sat = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, sat * c, -sat * s],
            [0.0, sat * s, sat * c],
        ],
        dtype=np.float32,
    )
    return (yiq_to_rgb @ rot_sat @ rgb_to_yiq).astype(np.float32)


def apply_color_mode(rgb: np.ndarray, cfg: GradeConfig) -> np.ndarray:
    """Stage 6: Apply IR channel mix + hue/saturation, or collapse to IR luminance."""
    if cfg.ir_filter == "950nm" or cfg.color_mode in ("monochrome", "false_color_lut"):
        if cfg.ir_filter == "950nm":
            w = np.array((0.25, 0.50, 0.25), dtype=np.float32)
        else:
            w = np.array(cfg.mono_weights, dtype=np.float32)
            w_sum = float(np.sum(np.abs(w)))
            w = (w / w_sum) if w_sum > 1e-6 else _LUMA_WEIGHTS
        # For false_color_lut, keep linear scalar intensity through denoise/tone/dehaze/CLAHE
        # and apply the sRGB display LUT once at final encoding to avoid double-gamma distortion.
        y = np.clip(rgb @ w, 0.0, None)
        return np.repeat(y[:, :, None], 3, axis=2)

    # channel_mix: fuse 3x3 mix_matrix with hue/saturation in a single cv2.transform pass.
    mat = np.asarray(cfg.mix_matrix, dtype=np.float32)
    if abs(cfg.hue_shift) > 1e-3 or abs(cfg.saturation - 1.0) > 1e-3:
        mat = _hue_sat_matrix(cfg.hue_shift, cfg.saturation) @ mat
    mixed = cv2.transform(rgb, mat)
    np.maximum(mixed, 0.0, out=mixed)
    return mixed


def apply_spatial_denoise(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Stage 7a: Edge-preserving bilateral spatial denoising."""
    if strength <= 0.0:
        return rgb
    clipped = np.clip(rgb, 0.0, 1.0)
    sigma_color = 0.03 + 0.14 * strength
    sigma_space = 2.0 + 4.0 * strength
    denoised = cv2.bilateralFilter(clipped, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    if strength < 1.0:
        return clipped * (1.0 - strength) + denoised * strength
    return denoised


def _prepare_pre_denoise_rgb(
    frame: RawFrame,
    cfg: GradeConfig,
    bayer_pattern: str,
    scale: float,
) -> np.ndarray:
    planes = normalize_bayer_planes(frame, bayer_pattern)
    planes = repair_hot_pixels(planes, cfg.hot_pixel_threshold)
    planes = apply_lens_shading(planes, frame.lens_shading_map, cfg.vignette_strength)
    rgb = demosaic_planes(planes, bayer_pattern, scale)
    rgb = apply_white_balance(rgb, cfg, frame.as_shot_neutral)
    return apply_color_mode(rgb, cfg)


def apply_temporal_denoise(
    current_rgb: np.ndarray,
    neighbor_frames: list[RawFrame] | None,
    cfg: GradeConfig,
    bayer_pattern: str,
    scale: float,
) -> np.ndarray:
    """Stage 7b: Motion-aware temporal blending across neighboring frames."""
    if cfg.denoise_temporal <= 0.0 or not neighbor_frames:
        return current_rgb

    sigma_t = 0.04 + 0.14 * cfg.denoise_temporal
    inv_two_var = 1.0 / (2.0 * sigma_t * sigma_t)

    acc = current_rgb.copy()
    weight_sum = np.ones((*current_rgb.shape[:2], 1), dtype=np.float32)

    for nframe in neighbor_frames:
        nrgb = _prepare_pre_denoise_rgb(nframe, cfg, bayer_pattern, scale)
        if nrgb.shape != current_rgb.shape:
            continue
        diff2 = np.mean((nrgb - current_rgb) ** 2, axis=2, keepdims=True)
        w = cfg.denoise_temporal * np.exp(-diff2 * inv_two_var)
        acc += nrgb * w
        weight_sum += w

    return acc / weight_sum


def apply_exposure_highlights_shadows(rgb: np.ndarray, cfg: GradeConfig) -> np.ndarray:
    """Stage 8a: Linear exposure EV and smooth highlight/shadow luminance curve."""
    img = rgb
    if abs(cfg.exposure_ev) > 1e-4:
        img = img * float(2.0 ** cfg.exposure_ev)

    if abs(cfg.highlights) > 1e-4 or abs(cfg.shadows) > 1e-4:
        luma = np.clip(img @ _LUMA_WEIGHTS, 0.0, None)
        luma_clamped = np.clip(luma, 0.0, 1.0)
        shadow_weight = (1.0 - luma_clamped) ** 2
        highlight_weight = luma_clamped ** 2
        delta = cfg.shadows * 0.45 * shadow_weight + cfg.highlights * 0.45 * highlight_weight
        new_luma = np.maximum(luma + delta, 0.0)
        ratio = np.where(luma > 1e-5, new_luma / np.maximum(luma, 1e-5), 1.0)
        img = img * ratio[:, :, None]

    return np.clip(img, 0.0, 1.0)


def apply_dehaze(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Stage 8b: Fast Dark-Channel Prior IR dehazing using low-res transmission estimation."""
    if strength <= 0.0:
        return rgb
    img = np.clip(rgb, 0.0, 1.0)
    h, w = img.shape[:2]

    # Atmospheric veil varies smoothly across the scene; estimating dark channel &
    # transmission at <=320px width avoids expensive full-res morphological passes.
    ds_w = min(w, 320)
    ds_h = max(16, int(round(h * (ds_w / float(w)))))
    small = cv2.resize(img, (ds_w, ds_h), interpolation=cv2.INTER_AREA) if w > ds_w else img

    k = max(3, int(round(15 * (ds_w / max(w, 1)))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    dark = cv2.erode(np.min(small, axis=2), kernel)

    flat_dark = dark.ravel()
    top_k = max(1, flat_dark.size // 1000)
    top_indices = np.argpartition(flat_dark, -top_k)[-top_k:]
    atmo = np.mean(small.reshape(-1, 3)[top_indices], axis=0)
    atmo = np.clip(atmo, 0.2, 0.98).astype(np.float32)

    norm_dark = cv2.erode(np.min(small / atmo.reshape((1, 1, 3)), axis=2), kernel)
    omega = 0.85 * strength
    trans_small = np.clip(1.0 - omega * norm_dark, 0.15, 1.0)
    blur_k = max(5, (k + 2) | 1)
    trans_small = cv2.blur(trans_small, (blur_k, blur_k))
    transmission = (
        cv2.resize(trans_small, (w, h), interpolation=cv2.INTER_LINEAR)
        if (ds_w != w or ds_h != h)
        else trans_small
    )
    inv_t = (1.0 / np.clip(transmission, 0.15, 1.0))[:, :, None]
    atmo_vec = atmo.reshape((1, 1, 3))
    out = img - atmo_vec
    out *= inv_t
    out += atmo_vec
    return np.clip(out, 0.0, 1.0, out=out)


def apply_clahe(rgb: np.ndarray, strength: float, monochrome: bool = False) -> np.ndarray:
    """Stage 8c: Luminance-only CLAHE (direct on gray when monochrome, else CIE Lab)."""
    if strength <= 0.0:
        return rgb
    clahe = cv2.createCLAHE(clipLimit=1.0 + 3.5 * strength, tileGridSize=(8, 8))
    if monochrome:
        l_u8 = np.clip(rgb[:, :, 0] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        l_eq = clahe.apply(l_u8)
        l_blend = np.clip(
            l_u8.astype(np.float32) * (1.0 - strength) + l_eq.astype(np.float32) * strength,
            0.0,
            255.0,
        ) / 255.0
        return np.repeat(l_blend[:, :, None], 3, axis=2)

    img_u8 = np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    l_eq = clahe.apply(l_chan)
    l_blend = np.clip(
        l_chan.astype(np.float32) * (1.0 - strength) + l_eq.astype(np.float32) * strength,
        0.0,
        255.0,
    ).astype(np.uint8)
    lab_out = cv2.merge([l_blend, a_chan, b_chan])
    return cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0


def apply_sharpen(rgb: np.ndarray, amount: float) -> np.ndarray:
    """Stage 9a: Luminance-weighted Gaussian unsharp mask."""
    if amount <= 0.0:
        return rgb
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=1.2)
    return np.clip(rgb + amount * (rgb - blurred), 0.0, 1.0)


def apply_orientation(img: np.ndarray, orientation: int) -> np.ndarray:
    """Rotate image according to MotionCam ScreenOrientation (0=90CW, 1=270CW, 2=0, 3=180)."""
    rot = int(orientation) % 4
    if rot == 0:
        return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
    if rot == 1:
        return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE))
    if rot == 3:
        return np.ascontiguousarray(cv2.rotate(img, cv2.ROTATE_180))
    return np.ascontiguousarray(img)


def linear_to_srgb_u8(rgb: np.ndarray) -> np.ndarray:
    """Convert linear [0, 1] float32 RGB to sRGB gamma-encoded uint8 via 4096-entry LUT."""
    idx = np.clip(rgb * 4095.0 + 0.5, 0.0, 4095.0).astype(np.uint16)
    return _SRGB_LUT_U8[idx]


def compute_histogram(rgb_u8: np.ndarray) -> dict[str, np.ndarray]:
    """Compute 256-bin histograms for R, G, B, and perceptual luminance."""
    r_hist = np.bincount(rgb_u8[:, :, 0].ravel(), minlength=256)
    g_hist = np.bincount(rgb_u8[:, :, 1].ravel(), minlength=256)
    b_hist = np.bincount(rgb_u8[:, :, 2].ravel(), minlength=256)
    luma = (
        0.2126 * rgb_u8[:, :, 0].astype(np.float32)
        + 0.7152 * rgb_u8[:, :, 1].astype(np.float32)
        + 0.0722 * rgb_u8[:, :, 2].astype(np.float32)
    )
    luma_u8 = np.clip(luma + 0.5, 0, 255).astype(np.uint8)
    y_hist = np.bincount(luma_u8.ravel(), minlength=256)
    return {"r": r_hist, "g": g_hist, "b": b_hist, "luma": y_hist}


def process_frame(
    frame: RawFrame,
    config: GradeConfig,
    bayer_pattern: str = "RGGB",
    scale: float = 1.0,
    neighbor_frames: list[RawFrame] | None = None,
    profile_stages: bool = False,
) -> ProcessedFrame:
    """Execute the full deterministic 9-stage IR CV pipeline on a single RawFrame."""
    t_start = time.perf_counter()
    cfg = config.clamped()
    timings: dict[str, float] = {}

    def _tick(name: str, t0: float) -> float:
        now = time.perf_counter()
        if profile_stages:
            timings[name] = (now - t0) * 1000.0
        return now

    t0 = t_start
    planes = normalize_bayer_planes(frame, bayer_pattern)
    t0 = _tick("normalize", t0)

    planes = repair_hot_pixels(planes, cfg.hot_pixel_threshold)
    t0 = _tick("hot_pixel", t0)

    planes = apply_lens_shading(planes, frame.lens_shading_map, cfg.vignette_strength)
    t0 = _tick("vignette", t0)

    rgb = demosaic_planes(planes, bayer_pattern, scale)
    t0 = _tick("demosaic", t0)

    rgb = apply_white_balance(rgb, cfg, frame.as_shot_neutral)
    t0 = _tick("white_balance", t0)

    rgb = apply_color_mode(rgb, cfg)
    t0 = _tick("color_mode", t0)

    rgb = apply_temporal_denoise(rgb, neighbor_frames, cfg, bayer_pattern, scale)
    t0 = _tick("denoise_temporal", t0)

    rgb = apply_spatial_denoise(rgb, cfg.denoise_spatial)
    t0 = _tick("denoise_spatial", t0)

    rgb = apply_exposure_highlights_shadows(rgb, cfg)
    t0 = _tick("tone", t0)

    rgb = apply_dehaze(rgb, cfg.dehaze_strength)
    t0 = _tick("dehaze", t0)

    is_mono = cfg.ir_filter == "950nm" or cfg.color_mode in ("monochrome", "false_color_lut")
    rgb = apply_clahe(rgb, cfg.clahe_strength, monochrome=is_mono)
    t0 = _tick("clahe", t0)

    rgb = apply_sharpen(rgb, cfg.sharpen_amount)
    if is_mono:
        # Guarantee zero channel drift when monochrome/950nm/LUT intensity is active.
        rgb = np.repeat(rgb[:, :, :1], 3, axis=2)
    t0 = _tick("sharpen", t0)

    rgb = apply_orientation(rgb, frame.orientation)
    rgb_u8 = linear_to_srgb_u8(rgb)
    if cfg.ir_filter != "950nm" and cfg.color_mode == "false_color_lut":
        lut_u8 = np.clip(get_lut(cfg.lut_name) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        rgb_u8 = lut_u8[rgb_u8[:, :, 0]]
    _tick("encode", t0)

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return ProcessedFrame(
        rgb_u8=np.ascontiguousarray(rgb_u8),
        width=int(rgb_u8.shape[1]),
        height=int(rgb_u8.shape[0]),
        render_time_ms=total_ms,
        stage_timings_ms=timings,
    )
