"""Session persistence: meta, messages, directory layout."""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_platform.config import SESSIONS_DIR


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SessionMeta:
    id: str
    created_at: str
    updated_at: str
    mode: str = "agent"
    goal_summary: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionMeta:
        return cls(
            id=data["id"],
            created_at=data["created_at"],
            updated_at=data["updated_at"],
            mode=data.get("mode", "agent"),
            goal_summary=data.get("goal_summary", ""),
        )


@dataclass
class Session:
    meta: SessionMeta
    messages: list[dict[str, str]] = field(default_factory=list)

    @property
    def dir(self) -> Path:
        return SESSIONS_DIR / self.meta.id


class SessionStore:
    def __init__(self, base_dir: Path | None = None):
        self.base_dir = base_dir or SESSIONS_DIR
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _session_dir(self, session_id: str) -> Path:
        return self.base_dir / session_id

    def _meta_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "meta.json"

    def _messages_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "messages.jsonl"

    def create(self, *, mode: str = "agent", goal_summary: str = "") -> Session:
        session_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        meta = SessionMeta(
            id=session_id,
            created_at=now,
            updated_at=now,
            mode=mode,
            goal_summary=goal_summary,
        )
        session_dir = self._session_dir(session_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / "artifacts").mkdir(exist_ok=True)
        self._meta_path(session_id).write_text(
            json.dumps(asdict(meta), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._messages_path(session_id).write_text("", encoding="utf-8")
        return Session(meta=meta, messages=[])

    def list_sessions(self) -> list[SessionMeta]:
        sessions: list[SessionMeta] = []
        if not self.base_dir.exists():
            return sessions
        for path in sorted(self.base_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not path.is_dir():
                continue
            meta_path = path / "meta.json"
            if not meta_path.exists():
                continue
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                sessions.append(SessionMeta.from_dict(data))
            except (json.JSONDecodeError, KeyError):
                continue
        return sessions

    def load(self, session_id: str) -> Session | None:
        meta_path = self._meta_path(session_id)
        if not meta_path.exists():
            return None
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = SessionMeta.from_dict(data)
        messages = self._load_messages(session_id)
        return Session(meta=meta, messages=messages)

    def _load_messages(self, session_id: str) -> list[dict[str, str]]:
        path = self._messages_path(session_id)
        if not path.exists():
            return []
        messages: list[dict[str, str]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict) and "role" in item:
                    messages.append(
                        {"role": str(item["role"]), "content": str(item.get("content", ""))}
                    )
            except json.JSONDecodeError:
                continue
        return messages

    def append_message(self, session_id: str, role: str, content: str) -> None:
        path = self._messages_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"role": role, "content": content, "ts": _utc_now()}
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._touch_meta(session_id)

    def save_messages(self, session_id: str, messages: list[dict[str, str]]) -> None:
        path = self._messages_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for item in messages:
                record = {
                    "role": item.get("role", ""),
                    "content": item.get("content", ""),
                    "ts": _utc_now(),
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._touch_meta(session_id)

    def update_meta(
        self,
        session_id: str,
        *,
        mode: str | None = None,
        goal_summary: str | None = None,
    ) -> SessionMeta | None:
        meta_path = self._meta_path(session_id)
        if not meta_path.exists():
            return None
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if mode is not None:
            data["mode"] = mode
        if goal_summary is not None:
            data["goal_summary"] = goal_summary
        data["updated_at"] = _utc_now()
        meta_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return SessionMeta.from_dict(data)

    def _touch_meta(self, session_id: str) -> None:
        meta_path = self._meta_path(session_id)
        if not meta_path.exists():
            return
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        data["updated_at"] = _utc_now()
        meta_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def session_label(self, meta: SessionMeta) -> str:
        summary = (meta.goal_summary or "untitled")[:40]
        ts = meta.updated_at[:16].replace("T", " ")
        return f"{meta.id[:8]} | {summary} | {ts}"
