"""FFmpeg MP4 (H.264 + AAC) streaming video and audio exporter."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ir_editor.decoder import McrawClip
from ir_editor.pipeline import GradeConfig, process_frame


class ExportCancelledError(RuntimeError):
    """Raised when an export job is cancelled via its progress callback."""


@dataclass(frozen=True)
class ExportOptions:
    """Configuration for exporting a trimmed .mcraw segment to MP4."""

    output_path: Path
    start_frame: int = 0
    end_frame: int | None = None
    crf: int = 18
    preset: str = "medium"
    scale: float = 1.0
    include_audio: bool = True


@dataclass(frozen=True)
class ExportResult:
    """Summary of a completed MP4 export."""

    output_path: Path
    frame_count: int
    width: int
    height: int
    fps: float
    has_audio: bool
    elapsed_s: float


def _write_wav(path: Path, pcm: np.ndarray, sample_rate: int, channels: int) -> None:
    pcm_contig = np.ascontiguousarray(pcm, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_contig.tobytes())


def export_clip(
    clip: McrawClip,
    config: GradeConfig,
    options: ExportOptions,
    progress_callback: Callable[[int, int], bool | None] | None = None,
) -> ExportResult:
    """Render [start_frame, end_frame] through the IR pipeline and encode H.264 MP4 via FFmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found in PATH")

    info = clip.info
    start_frame = int(options.start_frame)
    end_frame = (info.frame_count - 1) if options.end_frame is None else int(options.end_frame)

    if start_frame < 0 or start_frame >= info.frame_count:
        raise IndexError(f"start_frame {start_frame} out of range [0, {info.frame_count})")
    if end_frame < start_frame or end_frame >= info.frame_count:
        raise IndexError(f"end_frame {end_frame} out of range [{start_frame}, {info.frame_count})")
    if not (0 <= options.crf <= 51):
        raise ValueError(f"crf must be in [0, 51], got {options.crf}")

    total_frames = end_frame - start_frame + 1
    out_path = Path(options.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    # Render the first frame up front to determine exact post-orientation dimensions.
    def _neighbors(idx: int) -> list | None:
        if config.denoise_temporal <= 0.0:
            return None
        nb = []
        if idx > 0:
            nb.append(clip.get_frame(idx - 1))
        if idx + 1 < info.frame_count:
            nb.append(clip.get_frame(idx + 1))
        return nb

    first_processed = process_frame(
        clip.get_frame(start_frame),
        config,
        bayer_pattern=info.bayer_pattern,
        scale=float(options.scale),
        neighbor_frames=_neighbors(start_frame),
    )
    width = first_processed.width
    height = first_processed.height

    with tempfile.TemporaryDirectory(prefix="ir_editor_export_") as tmp_dir:
        wav_path: Path | None = None
        target_duration_s = total_frames / info.fps
        if options.include_audio and info.audio_channels > 0 and info.audio_sample_rate > 0:
            pcm = clip.get_audio_pcm(start_frame=start_frame, end_frame=end_frame)
            if pcm.shape[0] > 0:
                target_samples = max(1, int(round(target_duration_s * info.audio_sample_rate)))
                if pcm.shape[0] < target_samples:
                    pad = np.zeros((target_samples - pcm.shape[0], pcm.shape[1]), dtype=np.int16)
                    pcm = np.concatenate([pcm, pad], axis=0)
                elif pcm.shape[0] > target_samples:
                    pcm = pcm[:target_samples]
                wav_path = Path(tmp_dir) / "audio.wav"
                _write_wav(wav_path, pcm, info.audio_sample_rate, info.audio_channels)

        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{info.fps:.6f}",
            "-i",
            "pipe:0",
        ]
        if wav_path is not None:
            cmd.extend(["-i", str(wav_path)])

        # Pad by at most 1px if odd dimension so libx264 yuv420p always succeeds.
        if (width % 2 != 0) or (height % 2 != 0):
            cmd.extend(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                str(int(options.crf)),
                "-preset",
                options.preset,
            ]
        )
        if wav_path is not None:
            cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"])

        cmd.extend(["-movflags", "+faststart", str(out_path)])

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        cancelled = False
        broken_pipe = False
        try:
            assert proc.stdin is not None
            try:
                proc.stdin.write(first_processed.rgb_u8.tobytes())
            except BrokenPipeError:
                broken_pipe = True

            if not broken_pipe and progress_callback is not None:
                if progress_callback(1, total_frames) is False:
                    cancelled = True

            for offset in range(1, total_frames):
                if cancelled or broken_pipe:
                    break
                frame_idx = start_frame + offset
                processed = process_frame(
                    clip.get_frame(frame_idx),
                    config,
                    bayer_pattern=info.bayer_pattern,
                    scale=float(options.scale),
                    neighbor_frames=_neighbors(frame_idx),
                )
                try:
                    proc.stdin.write(processed.rgb_u8.tobytes())
                except BrokenPipeError:
                    broken_pipe = True
                    break
                if progress_callback is not None:
                    if progress_callback(offset + 1, total_frames) is False:
                        cancelled = True
                        break

            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            returncode = proc.wait()

            if cancelled:
                if out_path.exists():
                    out_path.unlink()
                raise ExportCancelledError("Export cancelled")

            if returncode != 0:
                err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                if out_path.exists():
                    out_path.unlink()
                raise RuntimeError(f"ffmpeg failed (exit {returncode}): {err_msg}")
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise

    elapsed_s = time.perf_counter() - t_start
    return ExportResult(
        output_path=out_path,
        frame_count=total_frames,
        width=width,
        height=height,
        fps=info.fps,
        has_audio=wav_path is not None,
        elapsed_s=elapsed_s,
    )
