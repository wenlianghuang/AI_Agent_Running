"""Task progress and verification spec persistence."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_PROGRESS = """## Goal
（尚未設定目標）

## Done
- [ ] 待開始

## Blockers
（無）
"""

DEFAULT_TASK: dict[str, Any] = {"goal": "", "verify": []}


class ProgressManager:
    def progress_path(self, session_dir: Path) -> Path:
        return session_dir / "progress.md"

    def task_path(self, session_dir: Path) -> Path:
        return session_dir / "task.json"

    def read(self, session_dir: Path) -> str:
        path = self.progress_path(session_dir)
        if not path.exists():
            return DEFAULT_PROGRESS
        return path.read_text(encoding="utf-8")

    def write(self, session_dir: Path, content: str) -> None:
        session_dir.mkdir(parents=True, exist_ok=True)
        self.progress_path(session_dir).write_text(content, encoding="utf-8")

    def init_from_goal(self, session_dir: Path, goal: str) -> str:
        content = f"""## Goal
{goal.strip()}

## Done
- [ ] 分析需求
- [ ] 執行變更
- [ ] 驗證完成

## Blockers
（無）
"""
        self.write(session_dir, content)
        return content

    def update_goal_section(self, session_dir: Path, goal: str) -> str:
        content = self.read(session_dir)
        if "## Goal" in content:
            parts = content.split("## Done", 1)
            content = f"## Goal\n{goal.strip()}\n\n## Done{parts[1]}" if len(parts) == 2 else self.init_from_goal(session_dir, goal)
        else:
            content = self.init_from_goal(session_dir, goal)
        self.write(session_dir, content)
        return content

    def read_task(self, session_dir: Path) -> dict[str, Any]:
        path = self.task_path(session_dir)
        if not path.exists():
            return dict(DEFAULT_TASK)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return dict(DEFAULT_TASK)

    def write_task(self, session_dir: Path, task: dict[str, Any]) -> None:
        session_dir.mkdir(parents=True, exist_ok=True)
        self.task_path(session_dir).write_text(
            json.dumps(task, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def set_goal_and_verify(
        self,
        session_dir: Path,
        goal: str,
        verify_specs: list[dict[str, Any]] | None = None,
    ) -> None:
        self.init_from_goal(session_dir, goal)
        task = self.read_task(session_dir)
        task["goal"] = goal
        if verify_specs is not None:
            task["verify"] = verify_specs
        self.write_task(session_dir, task)
