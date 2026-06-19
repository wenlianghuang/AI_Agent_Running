"""Structured trace logging and failure classification."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class FailureType(str, Enum):
    MALFORMED_TOOL_CALL = "MALFORMED_TOOL_CALL"
    EDIT_TEXT_NOT_FOUND = "EDIT_TEXT_NOT_FOUND"
    POLICY_VIOLATION = "POLICY_VIOLATION"
    VERIFY_FAILED = "VERIFY_FAILED"
    MCP_ERROR = "MCP_ERROR"
    LLM_ERROR = "LLM_ERROR"
    UNKNOWN = "UNKNOWN"


@dataclass
class TraceEvent:
    event_type: str
    session_id: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    data: dict[str, Any] = field(default_factory=dict)
    failure_type: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class TraceLogger:
    def __init__(self, session_dir: Path, session_id: str):
        self.session_dir = session_dir
        self.session_id = session_id
        self.path = session_dir / "trace.jsonl"
        self.events: list[TraceEvent] = []

    def log(
        self,
        event_type: str,
        data: dict[str, Any] | None = None,
        *,
        failure_type: FailureType | str | None = None,
    ) -> TraceEvent:
        event = TraceEvent(
            event_type=event_type,
            session_id=self.session_id,
            data=data or {},
            failure_type=str(failure_type) if failure_type else None,
        )
        self.events.append(event)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(event.to_json() + "\n")
        return event

    def log_llm_invoke(self, step: int) -> None:
        self.log("llm_invoke", {"step": step})

    def log_tool_call(self, name: str, args: dict) -> None:
        self.log("tool_call", {"name": name, "args": args})

    def log_tool_result(self, name: str, preview: str) -> None:
        self.log("tool_result", {"name": name, "preview": preview[:500]})

    def log_policy_block(self, name: str, reason: str) -> None:
        self.log(
            "policy_block",
            {"name": name, "reason": reason},
            failure_type=FailureType.POLICY_VIOLATION,
        )

    def log_verify(self, passed: bool, details: list[str]) -> None:
        self.log(
            "verify_pass" if passed else "verify_fail",
            {"details": details},
            failure_type=None if passed else FailureType.VERIFY_FAILED,
        )

    def log_malformed_tool_call(self, content: str) -> None:
        self.log(
            "malformed_tool_call",
            {"content_preview": content[:300]},
            failure_type=FailureType.MALFORMED_TOOL_CALL,
        )

    def log_llm_fallback(self, from_type: str, to_type: str) -> None:
        self.log("llm_fallback", {"from": from_type, "to": to_type})

    def log_llm_error(self, error: str) -> None:
        self.log("llm_error", {"error": error}, failure_type=FailureType.LLM_ERROR)

    def classify_tool_error(self, tool_name: str, result: str) -> FailureType | None:
        if result.startswith("POLICY_BLOCKED"):
            return FailureType.POLICY_VIOLATION
        if tool_name == "edit_file" and (
            "Could not find exact match" in result or "text not found" in result
        ):
            return FailureType.EDIT_TEXT_NOT_FOUND
        if result.startswith("Error running") and "mcp" in result.lower():
            return FailureType.MCP_ERROR
        if result.startswith("Error"):
            return FailureType.UNKNOWN
        return None

    def failure_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for event in self.events:
            if event.failure_type:
                counts[event.failure_type] = counts.get(event.failure_type, 0) + 1
        return counts

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows

    def format_for_ui(self, limit: int = 50) -> str:
        rows = self.read_all()[-limit:]
        if not rows:
            return "（尚無 trace 紀錄）"
        lines = []
        for row in rows:
            ft = row.get("failure_type")
            prefix = f"[{ft}] " if ft else ""
            data = row.get("data", {})
            detail = data.get("name") or data.get("error") or data.get("reason") or ""
            lines.append(f"{row.get('timestamp', '')[:19]} {row.get('event_type')}: {prefix}{detail}")
        counts = self.failure_counts()
        if counts:
            lines.append("")
            lines.append("Failure counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
        return "\n".join(lines)
