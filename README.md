# Infrared Video Editor (`ir-editor`)

Spec-driven desktop and CLI infrared video editor for MotionCam RAW (`.mcraw`) footage.

## Specifications
See `specs/` for the architecture and milestone contracts:
- `specs/00-overview.md` — Scope, tech stack, milestones
- `specs/01-mcraw-decoder.md` — Native C++ `.mcraw` decoder & Python cache API
- `specs/02-ir-cv-pipeline.md` — Non-destructive IR Computer Vision pipeline
- `specs/03-editor-ui-and-export.md` — PySide6 GUI, FFmpeg MP4 export & CLI
- `specs/04-testing-and-verification.md` — Test pyramid & benchmarks

## Development Setup
```bash
uv sync
uv run ir-editor inspect videos/VIDEO_20261130_115036.0.mcraw
uv run pytest
```
