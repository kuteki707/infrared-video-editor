"""Per-clip .irproj.json sidecar project persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ir_editor.pipeline import GradeConfig


@dataclass
class ClipProject:
    """Saved editing state for a single .mcraw clip."""

    clip_path: str
    trim_start_frame: int
    trim_end_frame: int
    grade_config: GradeConfig
    version: int = 1


def sidecar_path_for(clip_path: str | Path) -> Path:
    """Return the sidecar .irproj.json path adjacent to a .mcraw clip."""
    p = Path(clip_path)
    return p.with_suffix(".irproj.json")


def save_project_sidecar(path: str | Path, project: ClipProject) -> None:
    """Serialize ClipProject to JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": int(project.version),
        "clip_path": project.clip_path,
        "trim_start_frame": int(project.trim_start_frame),
        "trim_end_frame": int(project.trim_end_frame),
        "grade_config": project.grade_config.to_dict(),
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_project_sidecar(path: str | Path) -> ClipProject:
    """Deserialize ClipProject from a .irproj.json file."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return ClipProject(
        version=int(data.get("version", 1)),
        clip_path=str(data.get("clip_path", "")),
        trim_start_frame=int(data.get("trim_start_frame", 0)),
        trim_end_frame=int(data.get("trim_end_frame", 0)),
        grade_config=GradeConfig.from_dict(data.get("grade_config", {})),
    )
