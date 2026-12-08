# 02 — Infrared Computer Vision Pipeline Spec

## 1. Design Principles
- **Non-destructive & deterministic:** Given `(RawFrame, GradeConfig, scale)`, output is a pure function `process_frame(...) -> ProcessedFrame`.
- **Linear floating-point precision:** All intermediate stages operate in `float32` `[0.0, 1.0+]` to preserve IR dynamic range and avoid quantization banding before final 8-bit display/export encoding.
- **Stage order invariance:** Stages execute in a fixed, physically meaningful order; disabled stages act as identity no-ops.

---

## 2. Pipeline Stages (Ordered)

### Stage 1 — Black/White Normalization & Orientation
1. Subtract per-Bayer-quad `black_level` (`R, Gr, Gb, B`) and divide by `(white_level - black_level)`, clamping negatives to `0.0` (optionally preserving highlights > `1.0` until tone mapping).
2. Apply `orientation` rotation/flip if needed (or rotate after demosaic for speed/correctness—rotate after demosaic so Bayer phase stays `RGGB`).

### Stage 2 — Hot / Dead Pixel Repair (RAW Domain)
- **Goal:** Suppress stuck/hot pixels common in long-exposure or high-ISO IR captures.
- **Algorithm:** For each Bayer sub-plane (`R`, `Gr`, `Gb`, `B` independently so cross-channel edges aren't blurred), compute a `3×3` local median (or 4-neighbor same-phase median). Replace pixels whose absolute deviation from the neighbor median exceeds `hot_pixel_threshold` (default `0.15`, range `[0.0, 1.0]`, `0.0` = off).

### Stage 3 — Lens Shading / Vignetting Correction (RAW Domain)
- **Inputs:** Per-frame `lensShadingMap` of shape `(4, 13, 17)` (`R, Gr, Gb, B` gain maps) + scalar `vignette_strength` `[0.0, 1.5]` (default `1.0`).
- **Algorithm:** Bilinearly upsample each `13×17` map to `(H/2, W/2)` and multiply into the corresponding Bayer sub-channel using `gain = 1.0 + strength * (map_gain - 1.0)`.

### Stage 4 — Bayer Demosaicing
- **Fast Preview (`scale < 1.0`):** `2×2` superpixel binning (`R`, `(Gr+Gb)/2`, `B`) directly producing half-res RGB `(H/2, W/2, 3)`—zero demosaic artifacts and ~4× faster!
- **Full Resolution (`scale == 1.0`):** Edge-aware / VNG / Malvar-He-Cutler demosaicing (`cv2.demosaicing` with `COLOR_BayerRG2RGB_EA` or `VNG`) on scaled 16-bit input, converted back to `float32`.

### Stage 5 — IR Filter Adaptation & White Balance
- **Filter Selection (`ir_filter`):** `"590nm"` | `"720nm"` | `"850nm"` | `"950nm"` (default `"720nm"`):
  - **`590nm` (Goldie / Super-Color IR):** Full visible-red + NIR color separation; color modes (`channel_mix`, `monochrome`, `false_color_lut`) and full white balance enabled.
  - **`720nm` (Deep Red + NIR):** Subtle visible edge + strong NIR; full color modes enabled with stronger contrast/dehaze tolerance.
  - **`850nm` (Pure NIR):** Near-zero visible transmission; adapts toward high-SNR balanced luminance (`mono_weights = (0.25, 0.50, 0.25)` across Bayer photosites) and suppresses chromatic noise while optionally allowing `false_color_lut`.
  - **`950nm` (Deep Pure NIR — No Color):** Zero visible light and transparent Bayer dyes; **strictly monochrome (no color)**: forces equal-photosite Bayer averaging (`(R + Gr + Gb + B) / 4` -> RGB weights `(0.25, 0.50, 0.25)`), bypasses chromatic white balance / channel mixing / hue / saturation / false-color, and disables color controls in the UI.
- **Controls:**
  - `wb_mode`: `"as_shot"` | `"gray_world"` | `"manual"` (bypassed when `ir_filter == "950nm"`)
  - `wb_gains`: `(r_gain, g_gain, b_gain)` multipliers (default `(1.0, 1.0, 1.0)` when manual; initialized from `asShotNeutral` inverse when `"as_shot"`; computed per-frame for `"gray_world"`).
  - `temperature_shift` / `tint_shift`: optional fine adjustment applied cleanly on top of channel gains.

### Stage 6 — IR False-Color, Channel Mixing & Palettes
Supports three render modes controlled by `color_mode`:
1. **`"channel_mix"` (Full-Spectrum / IR-Chrome / Aerochrome):**
   - `3×3` editable color matrix `mix_matrix` applied to `[R, G, B]`:
     - *Natural/As-Shot IR:* identity `[[1,0,0],[0,1,0],[0,0,1]]`
     - *Channel Swap (Red/Blue Swap for blue skies & golden/cyan foliage):* `[[0,0,1],[0,1,0],[1,0,0]]`
     - *IR-Chrome / Aerochrome-inspired:* weighted matrix emphasizing NIR-to-Red foliage shift + sky separation.
   - Optional `hue_shift` (`[-180°, +180°]`) & `saturation` (`[0.0, 2.0]`) in HSV/OKLab-like space.
2. **`"monochrome"` (Classic 720nm/850nm B&W IR):**
   - Weighted luminance mix `Y = w_r*R + w_g*G + w_b*B` (normalized to sum `1.0`, e.g., `(0.5, 0.35, 0.15)` or R-channel dominant) replicated to 3 channels.
3. **`"false_color_lut"` (Thermal-Style Pseudocolor):**
   - Collapses to scalar IR intensity through Stages 7–9a (denoising, tone mapping, dehazing, Lab-free grayscale CLAHE, sharpening) and maps the final sRGB-scaled `[0..255]` intensity directly through built-in 256-entry sRGB colormaps (`"inferno"`, `"ironbow"`, `"viridis"`, `"plasma"`, `"hot"`) without double-gamma distortion.

### Stage 7 — Spatial & Temporal Denoising
- **Spatial Denoising (`denoise_spatial` `[0.0, 1.0]`):**
  - Edge-preserving bilateral filter (`cv2.bilateralFilter`) or fast chroma-heavy NLM/guided filter in YCrCb/Lab so fine foliage/architectural edges stay sharp while chroma noise is suppressed.
- **Temporal Denoising (`denoise_temporal` `[0.0, 1.0]`):**
  - Motion-aware 3-frame temporal averaging (`[t-1, t, t+1]`): compute per-pixel absolute difference; blend neighbor frames with exponential weights `exp(-diff^2 / (2 * sigma_t^2))` so static regions denoise cleanly without ghosting moving subjects. (`0.0` = disabled, avoids extra frame fetches).

### Stage 8 — Tone Mapping, Contrast & IR Dehazing
- **Exposure:** `img * (2.0 ** exposure_ev)` (`exposure_ev` in `[-4.0, +4.0]`).
- **Highlights / Shadows:** Smooth curve adjustment on luminance (`highlights` `[-1.0, +1.0]`, `shadows` `[-1.0, +1.0]`) preserving color ratios.
- **IR Dehazing (`dehaze_strength` `[0.0, 1.0]`):**
  - Dark-channel prior / local atmospheric veil removal (useful for hazy IR landscapes where near-IR scatter reduces shadow contrast).
- **Local Contrast (`clahe_strength` `[0.0, 1.0]`):**
  - CLAHE applied strictly to the **Luminance (`L`) channel** in CIE Lab space, blended by `clahe_strength` with original `L` to prevent color shifting.

### Stage 9 — Sharpening & Display Encoding
- **Unsharp Mask (`sharpen_amount` `[0.0, 2.0]`):** Gaussian unsharp mask on luminance channel with threshold/halo clamp.
- **Orientation & Gamma:** Apply metadata `orientation`, convert linear `[0, 1]` → sRGB (or Rec.709 gamma) and clamp to `uint8` `(H_out, W_out, 3)` RGB.

---

## 3. Built-In Presets (Filter-Agnostic Looks)
Presets define look/effect parameters independent of physical lens filters and are dynamically adapted to the active or folder-inherited `ir_filter` via `GradeConfig.for_ir_filter(ir_filter)`:
1. `aerochrome_foliage.irgrade.json` (False-color crimson foliage & cyan sky matrix + mild dehaze)
2. `bw_high_contrast.irgrade.json` (Monochrome IR + strong CLAHE + unsharp mask)
3. `raw_linear_neutral.irgrade.json` (Minimal calibration only—useful as "Before" baseline)
4. `ironbow_false_color.irgrade.json` (Normalized IR luminance + Ironbow LUT)
5. `clean_night_ir.irgrade.json` (Hot-pixel repair + spatial/temporal denoise + shadow lift)

---

## 4. `GradeConfig` Schema (JSON-Serializable)
```python
@dataclass
class GradeConfig:
    version: int = 1
    ir_filter: Literal["590nm", "720nm", "850nm", "950nm"] = "720nm"
    hot_pixel_threshold: float = 0.15
    vignette_strength: float = 1.0
    wb_mode: Literal["as_shot", "gray_world", "manual"] = "as_shot"
    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    color_mode: Literal["channel_mix", "monochrome", "false_color_lut"] = "channel_mix"
    mix_matrix: list[list[float]] = ...   # 3x3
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
```

---

## 5. Acceptance Criteria
- Pipeline produces deterministic byte-identical `uint8` output for identical `(RawFrame, GradeConfig, scale)`.
- `scale=0.5` full pipeline (excluding temporal denoise) completes in `< 35 ms` per frame on CPU so preview playback targets ≥ 24 fps.
- All stages preserve valid finite outputs (`no NaN/Inf`, range `[0, 255]`) even under extreme slider bounds.
- `raw_linear_neutral` vs. processed presets produce measurably distinct histograms and visual output on real `.mcraw` frames.
