"""Command-line entrypoint for ir-editor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from ir_editor.decoder import McrawClip
from ir_editor.pipeline import (
    AVAILABLE_IR_FILTERS,
    GradeConfig,
    list_builtin_presets,
    load_preset,
    process_frame,
)


def _cmd_inspect(args: argparse.Namespace) -> int:
    with McrawClip(args.input) as clip:
        info = clip.info
        audio = clip.get_audio_pcm()
        payload = {
            "path": str(info.path),
            "device_model": info.device_model,
            "camera_id": info.camera_id,
            "width": info.width,
            "height": info.height,
            "frame_count": info.frame_count,
            "fps": round(info.fps, 3),
            "duration_s": round(info.duration_s, 3),
            "bayer_pattern": info.bayer_pattern,
            "black_level": list(info.black_level),
            "white_level": info.white_level,
            "orientation": info.orientation,
            "audio_sample_rate": info.audio_sample_rate,
            "audio_channels": info.audio_channels,
            "audio_samples": int(audio.shape[0]),
        }

        if args.json:
            print(json.dumps(payload, indent=2))
            return 0

        print(f"File:          {payload['path']}")
        if info.device_model or info.camera_id:
            print(f"Device:        {info.device_model} (cameraId={info.camera_id})")
        print(f"Resolution:    {info.width} x {info.height} ({info.bayer_pattern})")
        print(f"Frames / FPS:  {info.frame_count} frames @ {payload['fps']} fps ({payload['duration_s']} s)")
        print(f"RAW Levels:    black={list(info.black_level)}, white={info.white_level}")
        print(f"Orientation:   {info.orientation}")
        print(
            f"Audio:         {info.audio_sample_rate} Hz, {info.audio_channels} ch "
            f"({payload['audio_samples']} samples)"
        )
    return 0


def _cmd_render_frame(args: argparse.Namespace) -> int:
    cfg = load_preset(args.preset) if args.preset else GradeConfig()
    if args.ir_filter:
        cfg = cfg.adapted_for_filter(args.ir_filter) if not args.preset else GradeConfig.from_dict(
            {**cfg.to_dict(), "ir_filter": args.ir_filter}
        )
    with McrawClip(args.input) as clip:
        frame_idx = int(args.frame)
        raw = clip.get_frame(frame_idx)
        neighbors = None
        if cfg.denoise_temporal > 0.0:
            neighbors = []
            if frame_idx > 0:
                neighbors.append(clip.get_frame(frame_idx - 1))
            if frame_idx + 1 < clip.info.frame_count:
                neighbors.append(clip.get_frame(frame_idx + 1))

        processed = process_frame(
            raw,
            cfg,
            bayer_pattern=clip.info.bayer_pattern,
            scale=float(args.scale),
            neighbor_frames=neighbors,
            profile_stages=args.profile,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), processed.rgb_u8[:, :, ::-1])
    if not ok:
        raise RuntimeError(f"Failed to write output image: {out_path}")

    print(
        f"Rendered frame {args.frame} ({processed.width}x{processed.height}) "
        f"in {processed.render_time_ms:.1f} ms -> {out_path}"
    )
    if args.profile and processed.stage_timings_ms:
        for stage, ms in processed.stage_timings_ms.items():
            print(f"  {stage:18s}: {ms:6.2f} ms")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ir-editor", description="Infrared Video Editor CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect .mcraw clip metadata")
    inspect_parser.add_argument("input", type=Path, help="Path to .mcraw file")
    inspect_parser.add_argument("--json", action="store_true", help="Output metadata as JSON")
    inspect_parser.set_defaults(func=_cmd_inspect)

    builtin_names = ", ".join(list_builtin_presets().keys())
    render_parser = subparsers.add_parser("render-frame", help="Render a single .mcraw frame to PNG")
    render_parser.add_argument("input", type=Path, help="Path to .mcraw file")
    render_parser.add_argument("--frame", type=int, default=0, help="Zero-based frame index")
    render_parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help=f"Path to .irgrade.json or built-in preset ({builtin_names})",
    )
    render_parser.add_argument(
        "--ir-filter",
        choices=AVAILABLE_IR_FILTERS,
        default=None,
        help="Adapt pipeline to IR filter wavelength (590nm, 720nm, 850nm, 950nm)",
    )
    render_parser.add_argument("--scale", type=float, default=1.0, help="Preview scale (e.g. 0.5 or 1.0)")
    render_parser.add_argument("--out", type=Path, required=True, help="Output PNG path")
    render_parser.add_argument("--profile", action="store_true", help="Print per-stage timings")
    render_parser.set_defaults(func=_cmd_render_frame)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
