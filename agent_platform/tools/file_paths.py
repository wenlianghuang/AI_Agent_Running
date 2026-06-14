"""Project-scoped path helpers for built-in file tools."""
from __future__ import annotations

from pathlib import Path

from agent_platform.config import PROJECT_ROOT


def resolve_project_path(user_path: str) -> Path:
    if not user_path or not str(user_path).strip():
        raise ValueError("path is required")

    p = Path(str(user_path).strip()).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p

    resolved = p.resolve()
    root = PROJECT_ROOT.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path must be under project root: {root}") from exc
    return resolved


def relative_project_path(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
