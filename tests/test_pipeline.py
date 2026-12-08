"""Unit and integration tests for the IR Computer Vision pipeline (Milestone 2)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ir_editor.cli import main as cli_main
from ir_editor.decoder import McrawClip, RawFrame
from ir_editor.pipeline import (
    AVAILABLE_IR_FILTERS,
    AVAILABLE_LUTS,
    GradeConfig,
    compute_histogram,
    get_ir_filter_profile,
    get_lut,
    infer_ir_filter_from_path,
    list_builtin_presets,
    load_preset,
    process_frame,
)
from ir_editor.pipeline.processor import (
    apply_lens_shading,
    demosaic_planes,
    normalize_bayer_planes,
    repair_hot_pixels,
)

VIDEOS_DIR = Path(__file__).resolve().parent.parent / "videos"
SAMPLE_CLIP = next(VIDEOS_DIR.rglob("VIDEO_20261130_115036.0.mcraw"), VIDEOS_DIR / "VIDEO_20261130_115036.0.mcraw")
SAMPLE_950_CLIP = next((VIDEOS_DIR / "950nm").glob("*.mcraw"), VIDEOS_DIR / "950nm" / "missing.mcraw")


def _make_synthetic_frame(
    height: int = 64,
    width: int = 64,
    fill_r: int = 400,
    fill_g: int = 200,
    fill_b: int = 100,
    orientation: int = 2,
) -> RawFrame:
    bayer = np.empty((height, width), dtype=np.uint16)
    bayer[0::2, 0::2] = fill_r
    bayer[0::2, 1::2] = fill_g
    bayer[1::2, 0::2] = fill_g
    bayer[1::2, 1::2] = fill_b
    return RawFrame(
        index=0,
        timestamp_ns=1_000_000,
        bayer=bayer,
        black_level=(64.0, 64.0, 64.0, 64.0),
        white_level=1023.0,
        as_shot_neutral=(1.5, 1.0, 0.8),
        lens_shading_map=np.ones((4, 13, 17), dtype=np.float32),
        iso=100,
        exposure_time_ns=500_000,
        orientation=orientation,
    )


def test_grade_config_round_trip_and_clamp(tmp_path: Path) -> None:
    cfg = GradeConfig(
        hot_pixel_threshold=2.5,
        vignette_strength=-1.0,
        exposure_ev=10.0,
        saturation=5.0,
        wb_mode="manual",
        wb_gains=(1.2, 1.0, 0.9),
        color_mode="false_color_lut",
        lut_name="inferno",
    )
    clamped = cfg.clamped()
    assert clamped.hot_pixel_threshold == 1.0
    assert clamped.vignette_strength == 0.0
    assert clamped.exposure_ev == 4.0
    assert clamped.saturation == 2.0

    out = tmp_path / "test.irgrade.json"
    clamped.save_json(out)
    reloaded = GradeConfig.load_json(out)
    assert reloaded == clamped


def test_builtin_presets_exist_and_load() -> None:
    presets = list_builtin_presets()
    expected = {
        "aerochrome_foliage",
        "bw_high_contrast",
        "raw_linear_neutral",
        "ironbow_false_color",
        "clean_night_ir",
    }
    assert expected.issubset(presets.keys())
    for name in expected:
        cfg = load_preset(name)
        assert isinstance(cfg, GradeConfig)


def test_preset_adapts_to_active_ir_filter() -> None:
    aero = load_preset("aerochrome_foliage")
    a590 = aero.for_ir_filter("590nm")
    a720 = aero.for_ir_filter("720nm")
    a850 = aero.for_ir_filter("850nm")
    a950 = aero.for_ir_filter("950nm")

    assert a590.ir_filter == "590nm"
    assert a590.color_mode == "channel_mix"
    assert a720.ir_filter == "720nm"
    assert a720.color_mode == "channel_mix"
    assert a720.saturation > a590.saturation
    assert a720.exposure_ev > a590.exposure_ev
    assert a850.ir_filter == "850nm"
    assert a850.color_mode == "monochrome"
    assert a850.mono_weights == (0.25, 0.50, 0.25)
    assert a950.ir_filter == "950nm"
    assert a950.color_mode == "monochrome"
    assert a950.saturation == 0.0
    assert a950.exposure_ev > a590.exposure_ev

    bw = load_preset("bw_high_contrast")
    assert bw.for_ir_filter("590nm").mono_weights == (0.55, 0.30, 0.15)
    assert bw.for_ir_filter("720nm").mono_weights == (0.45, 0.35, 0.20)
    assert bw.for_ir_filter("850nm").mono_weights == (0.25, 0.50, 0.25)
    assert bw.for_ir_filter("950nm").mono_weights == (0.25, 0.50, 0.25)

    p590 = set(list_builtin_presets(ir_filter="590nm").keys())
    p720 = set(list_builtin_presets(ir_filter="720nm").keys())
    p850 = set(list_builtin_presets(ir_filter="850nm").keys())
    p950 = set(list_builtin_presets(ir_filter="950nm").keys())
    assert "aerochrome_foliage" in p590 and "aerochrome_foliage" in p720
    assert "aerochrome_foliage" not in p850 and "ironbow_false_color" in p850
    assert "aerochrome_foliage" not in p950 and "ironbow_false_color" not in p950
    assert {"bw_high_contrast", "clean_night_ir", "raw_linear_neutral"}.issubset(p950)


def test_normalization_and_demosaic_channel_order() -> None:
    # Pure red signal in RGGB Bayer -> R must dominate in both preview and full-res demosaic.
    frame = _make_synthetic_frame(fill_r=800, fill_g=64, fill_b=64)
    planes = normalize_bayer_planes(frame, "RGGB")
    assert len(planes) == 4
    assert np.allclose(planes[1], 0.0)
    assert np.allclose(planes[3], 0.0)
    assert planes[0].mean() > 0.7

    rgb_half = demosaic_planes(planes, "RGGB", scale=0.5)
    assert rgb_half.shape == (32, 32, 3)
    assert rgb_half[:, :, 0].mean() > 0.7
    assert rgb_half[:, :, 1].mean() < 1e-4
    assert rgb_half[:, :, 2].mean() < 1e-4

    rgb_full = demosaic_planes(planes, "RGGB", scale=1.0)
    assert rgb_full.shape == (64, 64, 3)
    assert rgb_full[8:-8, 8:-8, 0].mean() > 0.7
    assert rgb_full[8:-8, 8:-8, 2].mean() < 0.05


def test_hot_pixel_repair_suppresses_spike_preserves_edge() -> None:
    plane = np.full((32, 32), 0.1, dtype=np.float32)
    plane[:, 16:] = 0.6  # sharp vertical step edge
    plane[5, 5] = 1.0  # hot pixel spike

    fixed = repair_hot_pixels([plane], threshold=0.15)[0]
    assert fixed[5, 5] == pytest.approx(0.1, abs=1e-4)
    assert fixed[10, 15] == pytest.approx(0.1, abs=1e-4)
    assert fixed[10, 16] == pytest.approx(0.6, abs=1e-4)


def test_lens_shading_upsampling() -> None:
    plane = np.full((26, 34), 0.5, dtype=np.float32)
    lsm = np.ones((4, 13, 17), dtype=np.float32)
    lsm[:, 0, 0] = 2.0
    out = apply_lens_shading([plane] * 4, lsm, strength=1.0)
    assert out[0][0, 0] == pytest.approx(1.0, abs=0.05)
    assert out[0][-1, -1] == pytest.approx(0.5, abs=1e-4)


def test_luts_and_extreme_bounds_no_nans() -> None:
    for lut_name in AVAILABLE_LUTS:
        lut = get_lut(lut_name)
        assert lut.shape == (256, 3)
        assert np.all(np.isfinite(lut))

    for fill in (0, 64, 1023):
        frame = _make_synthetic_frame(fill_r=fill, fill_g=fill, fill_b=fill)
        for mode in ("channel_mix", "monochrome", "false_color_lut"):
            cfg = GradeConfig(
                color_mode=mode,  # type: ignore[arg-type]
                wb_mode="gray_world",
                hue_shift=45.0,
                saturation=1.8,
                denoise_spatial=0.8,
                exposure_ev=2.0,
                highlights=-0.8,
                shadows=0.8,
                dehaze_strength=0.9,
                clahe_strength=0.9,
                sharpen_amount=1.5,
            )
            res = process_frame(frame, cfg, scale=0.5)
            assert res.rgb_u8.dtype == np.uint8
            assert res.rgb_u8.min() >= 0
            assert res.rgb_u8.max() <= 255


def test_channel_swap_and_determinism() -> None:
    frame = _make_synthetic_frame(fill_r=700, fill_g=200, fill_b=100)
    cfg = GradeConfig(
        wb_mode="manual",
        wb_gains=(1.0, 1.0, 1.0),
        mix_matrix=[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    )
    a = process_frame(frame, cfg, scale=0.5)
    b = process_frame(frame, cfg, scale=0.5)
    assert np.array_equal(a.rgb_u8, b.rgb_u8)
    # Red and Blue channels were swapped.
    assert a.rgb_u8[8, 8, 2] > a.rgb_u8[8, 8, 0]


def test_temporal_denoise_reduces_synthetic_noise() -> None:
    rng = np.random.default_rng(42)
    frames: list[RawFrame] = []
    for idx in range(3):
        base = np.full((64, 64), 400.0, dtype=np.float32)
        noisy = np.clip(base + rng.normal(0.0, 25.0, size=(64, 64)), 0, 1023).astype(np.uint16)
        frames.append(
            RawFrame(
                index=idx,
                timestamp_ns=idx * 33_000_000,
                bayer=noisy,
                black_level=(64.0, 64.0, 64.0, 64.0),
                white_level=1023.0,
                as_shot_neutral=(1.0, 1.0, 1.0),
                lens_shading_map=None,
                iso=800,
                exposure_time_ns=500_000,
                orientation=2,
            )
        )
    no_td = process_frame(frames[1], GradeConfig(wb_mode="manual", denoise_temporal=0.0), scale=0.5)
    with_td = process_frame(
        frames[1],
        GradeConfig(wb_mode="manual", denoise_temporal=0.9),
        scale=0.5,
        neighbor_frames=[frames[0], frames[2]],
    )
    assert float(with_td.rgb_u8.std()) < float(no_td.rgb_u8.std())


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_real_mcraw_presets_and_preview_latency() -> None:
    with McrawClip(SAMPLE_CLIP) as clip:
        raw = clip.get_frame(0)
        bayer_pattern = clip.info.bayer_pattern

        # Warm-up run for OpenCV internal init, then measure steady-state preview latency.
        neutral_cfg = load_preset("raw_linear_neutral")
        _ = process_frame(raw, neutral_cfg, bayer_pattern=bayer_pattern, scale=0.5)

        hists: dict[str, np.ndarray] = {}
        for name in ("raw_linear_neutral", "aerochrome_foliage", "bw_high_contrast", "ironbow_false_color"):
            cfg = load_preset(name)
            res = process_frame(raw, cfg, bayer_pattern=bayer_pattern, scale=0.5, profile_stages=True)
            assert res.rgb_u8.shape == (972, 1296, 3)
            assert res.render_time_ms < 120.0, f"{name} preview too slow: {res.render_time_ms:.1f}ms"
            hists[name] = compute_histogram(res.rgb_u8)["luma"]

        assert not np.array_equal(hists["raw_linear_neutral"], hists["aerochrome_foliage"])
        assert not np.array_equal(hists["raw_linear_neutral"], hists["bw_high_contrast"])
        assert not np.array_equal(hists["raw_linear_neutral"], hists["ironbow_false_color"])


def test_false_color_lut_no_double_gamma() -> None:
    # A flat frame processed in false_color_lut mode must match the exact sRGB LUT entry
    # for its sRGB luminance without double-gamma shifting.
    frame = _make_synthetic_frame(fill_r=300, fill_g=300, fill_b=300)
    mono_cfg = GradeConfig(wb_mode="manual", color_mode="monochrome", hot_pixel_threshold=0.0)
    lut_cfg = GradeConfig(wb_mode="manual", color_mode="false_color_lut", lut_name="ironbow", hot_pixel_threshold=0.0)

    mono_out = process_frame(frame, mono_cfg, scale=0.5)
    lut_out = process_frame(frame, lut_cfg, scale=0.5)

    gray_idx = int(mono_out.rgb_u8[8, 8, 0])
    expected_rgb = np.clip(get_lut("ironbow")[gray_idx] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    assert np.array_equal(lut_out.rgb_u8[8, 8], expected_rgb)


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_cli_render_frame(tmp_path: Path) -> None:
    out_png = tmp_path / "frame0.png"
    rc = cli_main(
        [
            "render-frame",
            str(SAMPLE_CLIP),
            "--frame",
            "0",
            "--preset",
            "aerochrome_foliage",
            "--scale",
            "0.5",
            "--out",
            str(out_png),
        ]
    )
    assert rc == 0
    assert out_png.is_file()
    img = cv2.imread(str(out_png))
    assert img is not None
    assert img.shape == (972, 1296, 3)


def test_ir_filter_profiles_and_950nm_no_color() -> None:
    assert AVAILABLE_IR_FILTERS == ("590nm", "720nm", "850nm", "950nm")
    assert get_ir_filter_profile("590nm").has_color is True
    assert get_ir_filter_profile("720nm").has_color is True
    assert get_ir_filter_profile("850nm").has_color is False
    assert get_ir_filter_profile("950nm").strict_monochrome is True

    # Strongly colored synthetic Bayer input (R >> G >> B) with aggressive color settings:
    # 950nm must still output strictly neutral grayscale (R == G == B everywhere).
    frame = _make_synthetic_frame(fill_r=850, fill_g=350, fill_b=120)
    cfg = GradeConfig(
        ir_filter="950nm",
        color_mode="channel_mix",
        mix_matrix=[[0.0, 0.0, 2.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]],
        hue_shift=90.0,
        saturation=1.8,
        clahe_strength=0.5,
        sharpen_amount=0.6,
    )
    clamped = cfg.clamped()
    assert clamped.color_mode == "monochrome"
    assert clamped.saturation == 0.0
    assert clamped.hue_shift == 0.0

    out = process_frame(frame, cfg, scale=0.5)
    assert np.array_equal(out.rgb_u8[:, :, 0], out.rgb_u8[:, :, 1])
    assert np.array_equal(out.rgb_u8[:, :, 1], out.rgb_u8[:, :, 2])

    adapted_590 = GradeConfig().adapted_for_filter("590nm")
    assert adapted_590.ir_filter == "590nm"
    assert adapted_590.color_mode == "channel_mix"
    adapted_950 = adapted_590.adapted_for_filter("950nm")
    assert adapted_950.color_mode == "monochrome"
    assert adapted_950.saturation == 0.0


@pytest.mark.skipif(not SAMPLE_CLIP.is_file(), reason="Sample .mcraw clip not present")
def test_cli_render_frame_950nm_no_color(tmp_path: Path) -> None:
    out_png = tmp_path / "frame0_950nm.png"
    rc = cli_main(
        [
            "render-frame",
            str(SAMPLE_CLIP),
            "--frame",
            "0",
            "--ir-filter",
            "950nm",
            "--scale",
            "0.5",
            "--out",
            str(out_png),
        ]
    )
    assert rc == 0
    img = cv2.imread(str(out_png))
    assert img is not None
    assert np.array_equal(img[:, :, 0], img[:, :, 1])
    assert np.array_equal(img[:, :, 1], img[:, :, 2])


def test_infer_ir_filter_from_path() -> None:
    assert infer_ir_filter_from_path("videos/590nm/clip.mcraw") == "590nm"
    assert infer_ir_filter_from_path("videos/720nm/clip.mcraw") == "720nm"
    assert infer_ir_filter_from_path("videos/850nm/clip.mcraw") == "850nm"
    assert infer_ir_filter_from_path("videos/950nm/clip.mcraw") == "950nm"
    assert infer_ir_filter_from_path("videos/950/clip.mcraw") == "950nm"
    assert infer_ir_filter_from_path("videos/clip.mcraw") is None


@pytest.mark.skipif(not SAMPLE_950_CLIP.is_file(), reason="Sample 950nm .mcraw clip not present")
def test_cli_render_frame_inherits_950nm_from_folder(tmp_path: Path) -> None:
    out_png = tmp_path / "auto_950nm.png"
    rc = cli_main(
        [
            "render-frame",
            str(SAMPLE_950_CLIP),
            "--frame",
            "0",
            "--scale",
            "0.5",
            "--out",
            str(out_png),
        ]
    )
    assert rc == 0
    img = cv2.imread(str(out_png))
    assert img is not None
    assert np.array_equal(img[:, :, 0], img[:, :, 1])
    assert np.array_equal(img[:, :, 1], img[:, :, 2])

