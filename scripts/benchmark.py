"""Reproducible CPU benchmark suite for Milestone 5 (decoder, CV pipeline, MP4 export)."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any

from ir_editor.decoder import McrawClip
from ir_editor.export import ExportOptions, export_clip
from ir_editor.pipeline import load_preset, process_frame

VIDEOS_DIR = Path(__file__).resolve().parent.parent / "videos"
DEFAULT_CLIP = next(VIDEOS_DIR.rglob("VIDEO_20261130_120030.0.mcraw"), VIDEOS_DIR / "VIDEO_20261130_120030.0.mcraw")
FALLBACK_CLIP = next(VIDEOS_DIR.rglob("VIDEO_20261130_115036.0.mcraw"), VIDEOS_DIR / "VIDEO_20261130_115036.0.mcraw")


def run_benchmark(
    clip_path: Path,
    preset_name: str = "aerochrome_foliage",
    decode_frames: int = 30,
    pipeline_frames: int = 10,
    export_frames: int = 100,
) -> dict[str, Any]:
    """Run open, sequential/random decode, per-stage pipeline, and MP4 export benchmarks."""
    if not clip_path.is_file():
        raise FileNotFoundError(f"Clip not found: {clip_path}")

    file_size_mb = clip_path.stat().st_size / (1024.0 * 1024.0)

    # 1. Index open time
    t0 = time.perf_counter()
    with McrawClip(clip_path, cache_size=0) as clip:
        open_ms = (time.perf_counter() - t0) * 1000.0
        info = clip.info
        n_dec = min(decode_frames, info.frame_count)

        # 2a. Sequential decode throughput (uncached)
        t_seq0 = time.perf_counter()
        for i in range(n_dec):
            _ = clip.get_frame(i)
        seq_s = time.perf_counter() - t_seq0
        seq_fps = n_dec / max(seq_s, 1e-9)

        # 2b. Random-access decode throughput (uncached)
        rng = random.Random(42)
        rand_indices = [rng.randrange(info.frame_count) for _ in range(n_dec)]
        t_rand0 = time.perf_counter()
        for idx in rand_indices:
            _ = clip.get_frame(idx)
        rand_s = time.perf_counter() - t_rand0
        rand_fps = n_dec / max(rand_s, 1e-9)

        # 3. Pipeline latency & per-stage breakdown (warm steady-state)
        cfg = load_preset(preset_name)
        sample_frames = [clip.get_frame(i) for i in range(min(pipeline_frames, info.frame_count))]

        pipeline_results: dict[str, Any] = {}
        for scale in (0.5, 1.0):
            # Warmup
            _ = process_frame(
                sample_frames[0],
                cfg,
                bayer_pattern=info.bayer_pattern,
                scale=scale,
                profile_stages=True,
            )
            stage_sums: dict[str, float] = {}
            total_ms_sum = 0.0
            for raw in sample_frames:
                res = process_frame(
                    raw,
                    cfg,
                    bayer_pattern=info.bayer_pattern,
                    scale=scale,
                    profile_stages=True,
                )
                total_ms_sum += res.render_time_ms
                for k, v in res.stage_timings_ms.items():
                    stage_sums[k] = stage_sums.get(k, 0.0) + v

            count = float(len(sample_frames))
            avg_ms = total_ms_sum / count
            pipeline_results[f"scale_{scale}"] = {
                "mean_ms": round(avg_ms, 2),
                "fps": round(1000.0 / max(avg_ms, 1e-6), 2),
                "stages_ms": {k: round(v / count, 2) for k, v in stage_sums.items()},
            }

        # 4. End-to-end full-res H.264 + AAC MP4 export benchmark
        n_exp = min(export_frames, info.frame_count)
        with tempfile.TemporaryDirectory(prefix="ir_bench_") as tmp_dir:
            out_mp4 = Path(tmp_dir) / "bench.mp4"
            exp_res = export_clip(
                clip,
                cfg,
                ExportOptions(
                    output_path=out_mp4,
                    start_frame=0,
                    end_frame=n_exp - 1,
                    crf=18,
                    preset="medium",
                    scale=1.0,
                    include_audio=True,
                ),
            )
            export_fps = exp_res.frame_count / max(exp_res.elapsed_s, 1e-9)

    return {
        "clip": str(clip_path),
        "file_size_mb": round(file_size_mb, 1),
        "resolution": f"{info.width}x{info.height}",
        "total_frames": info.frame_count,
        "preset": preset_name,
        "open_ms": round(open_ms, 2),
        "decode_sequential": {
            "frames": n_dec,
            "ms_per_frame": round((seq_s * 1000.0) / n_dec, 2),
            "fps": round(seq_fps, 2),
        },
        "decode_random": {
            "frames": n_dec,
            "ms_per_frame": round((rand_s * 1000.0) / n_dec, 2),
            "fps": round(rand_fps, 2),
        },
        "pipeline": pipeline_results,
        "export_full_res_mp4": {
            "frames": exp_res.frame_count,
            "elapsed_s": round(exp_res.elapsed_s, 2),
            "fps": round(export_fps, 2),
            "has_audio": exp_res.has_audio,
        },
    }


def _print_report(report: dict[str, Any]) -> None:
    print(f"=== Benchmark: {Path(report['clip']).name} ({report['file_size_mb']} MB, {report['resolution']}, {report['total_frames']} frames) ===")
    print(f"Index Open Time   : {report['open_ms']:.2f} ms")
    seq = report["decode_sequential"]
    rnd = report["decode_random"]
    print(f"Decode Sequential : {seq['ms_per_frame']:.2f} ms/frame ({seq['fps']:.2f} fps over {seq['frames']} frames)")
    print(f"Decode Random     : {rnd['ms_per_frame']:.2f} ms/frame ({rnd['fps']:.2f} fps over {rnd['frames']} frames)")
    print(f"\nPipeline ({report['preset']}):")
    for key, pdata in report["pipeline"].items():
        print(f"  {key:10s} -> {pdata['mean_ms']:6.2f} ms/frame ({pdata['fps']:5.2f} fps)")
        stages = ", ".join(f"{k}={v:.1f}" for k, v in pdata["stages_ms"].items())
        print(f"    stages (ms): {stages}")
    exp = report["export_full_res_mp4"]
    print(
        f"\nExport Full-Res MP4: {exp['frames']} frames in {exp['elapsed_s']:.2f}s "
        f"({exp['fps']:.2f} fps, audio={exp['has_audio']})"
    )


def main(argv: list[str] | None = None) -> int:
    default_path = DEFAULT_CLIP if DEFAULT_CLIP.is_file() else FALLBACK_CLIP
    parser = argparse.ArgumentParser(description="Benchmark ir-editor decoder, CV pipeline, and MP4 export")
    parser.add_argument("--clip", type=Path, default=default_path, help="Path to .mcraw clip")
    parser.add_argument("--preset", type=str, default="aerochrome_foliage", help="Preset name or path")
    parser.add_argument("--decode-frames", type=int, default=30, help="Frames for decode benchmark")
    parser.add_argument("--pipeline-frames", type=int, default=10, help="Frames for pipeline benchmark")
    parser.add_argument("--export-frames", type=int, default=100, help="Frames for MP4 export benchmark")
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    report = run_benchmark(
        clip_path=args.clip,
        preset_name=args.preset,
        decode_frames=args.decode_frames,
        pipeline_frames=args.pipeline_frames,
        export_frames=args.export_frames,
    )
    _print_report(report)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
