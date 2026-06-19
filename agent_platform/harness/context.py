"""Context window management and message compaction."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent_platform.config import CONTEXT_WINDOW_TURNS
from agent_platform.harness.prompts import (
    PROGRESS_PROMPT,
    SYSTEM_PROMPT,
    file_edit_prompt,
)
from agent_platform.tools.registry import is_local_file_intent

ARTIFACT_MAX_CHARS = 2000


class ContextManager:
    def __init__(self, window_turns: int | None = None):
        self.window_turns = window_turns or CONTEXT_WINDOW_TURNS

    def history_to_messages(self, history: list) -> list:
        messages = []
        for item in history or []:
            if isinstance(item, dict):
                role = item.get("role", "")
                content = item.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                user_msg, assistant_msg = item
                if user_msg:
                    messages.append(HumanMessage(content=str(user_msg)))
                if assistant_msg:
                    messages.append(AIMessage(content=str(assistant_msg)))
        return messages

    def build_messages(
        self,
        message: str,
        history: list,
        *,
        progress: str = "",
        artifacts_dir: Path | None = None,
    ) -> list:
        messages: list[Any] = [SystemMessage(content=SYSTEM_PROMPT)]

        if progress and progress.strip():
            messages.append(
                SystemMessage(content=PROGRESS_PROMPT.format(progress=progress.strip()))
            )

        if is_local_file_intent(message):
            messages.append(SystemMessage(content=file_edit_prompt()))

        compact_history = self._compact_history(history, artifacts_dir)
        messages.extend(self.history_to_messages(compact_history))
        messages.append(HumanMessage(content=message.strip()))
        return messages

    def _compact_history(
        self,
        history: list,
        artifacts_dir: Path | None,
    ) -> list:
        if not history:
            return []

        normalized = self._normalize_history(history)
        max_messages = self.window_turns * 2
        if len(normalized) <= max_messages:
            return normalized

        older = normalized[:-max_messages]
        recent = normalized[-max_messages:]

        if artifacts_dir:
            self._archive_older_turns(older, artifacts_dir)

        summary_items = []
        for item in older:
            role = item.get("role", "")
            content = str(item.get("content", ""))
            if len(content) > 120:
                content = content[:117] + "..."
            summary_items.append(f"{role}: {content}")

        summary = {
            "role": "assistant",
            "content": "[Earlier conversation compressed]\n" + "\n".join(summary_items[-6:]),
        }
        return [summary] + recent

    @staticmethod
    def _normalize_history(history: list) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for item in history or []:
            if isinstance(item, dict) and "role" in item:
                out.append({"role": str(item["role"]), "content": str(item.get("content", ""))})
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                user_msg, assistant_msg = item
                if user_msg:
                    out.append({"role": "user", "content": str(user_msg)})
                if assistant_msg:
                    out.append({"role": "assistant", "content": str(assistant_msg)})
        return out

    def _archive_older_turns(self, older: list[dict[str, str]], artifacts_dir: Path) -> None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        blob = "\n".join(f"{i['role']}: {i['content']}" for i in older)
        digest = hashlib.sha256(blob.encode()).hexdigest()[:12]
        path = artifacts_dir / f"history_{digest}.txt"
        if not path.exists():
            text = blob if len(blob) <= ARTIFACT_MAX_CHARS else blob[:ARTIFACT_MAX_CHARS] + "\n...[truncated]"
            path.write_text(text, encoding="utf-8")

    def max_iterations_notice(self, progress_manager, session_dir: Path) -> str:
        progress_manager.write(
            session_dir,
            progress_manager.read(session_dir).rstrip()
            + "\n\n## Blockers\n- Max iterations reached; resume session to continue.",
        )
        return (
            "\n\n(Max iterations reached — progress saved. Resume this session to continue.)"
        )
