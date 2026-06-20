"""Mechanical task verification."""
from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_platform.config import PROJECT_ROOT
from agent_platform.tools.file_edit import verify_file_content
from agent_platform.tools.file_paths import resolve_project_path


@dataclass
class VerifyResult:
    passed: bool
    message: str
    spec_type: str = ""

    @property
    def failure_message(self) -> str:
        return f"VERIFICATION_FAILED: {self.message}"


class VerifierRegistry:
    def __init__(self):
        self._handlers = {
            "file_contains": self._file_contains,
            "file_not_contains": self._file_not_contains,
            "command_exit_zero": self._command_exit_zero,
            "grep_pattern": self._grep_pattern,
        }

    def run_all(self, specs: list[dict[str, Any]]) -> list[VerifyResult]:
        if not specs:
            return [VerifyResult(passed=True, message="no verify specs", spec_type="none")]
        return [self.run_one(spec) for spec in specs]

    def run_one(self, spec: dict[str, Any]) -> VerifyResult:
        spec_type = str(spec.get("type", ""))
        handler = self._handlers.get(spec_type)
        if handler is None:
            return VerifyResult(
                passed=False,
                message=f"unknown verifier type: {spec_type}",
                spec_type=spec_type,
            )
        return handler(spec)

    def all_passed(self, specs: list[dict[str, Any]]) -> tuple[bool, list[str]]:
        results = self.run_all(specs)
        messages = [r.message for r in results]
        return all(r.passed for r in results), messages

    def _file_contains(self, spec: dict[str, Any]) -> VerifyResult:
        path = str(spec.get("path", ""))
        text = str(spec.get("text", ""))
        ok, msg = verify_file_content(path, must_contain=[text] if text else None)
        return VerifyResult(passed=ok, message=msg, spec_type="file_contains")

    def _file_not_contains(self, spec: dict[str, Any]) -> VerifyResult:
        path = str(spec.get("path", ""))
        text = str(spec.get("text", ""))
        ok, msg = verify_file_content(path, must_not_contain=[text] if text else None)
        return VerifyResult(passed=ok, message=msg, spec_type="file_not_contains")

    def _command_exit_zero(self, spec: dict[str, Any]) -> VerifyResult:
        cmd = spec.get("command")
        if isinstance(cmd, str):
            cmd_parts = cmd.split()
        elif isinstance(cmd, list):
            cmd_parts = [str(c) for c in cmd]
        else:
            return VerifyResult(passed=False, message="command required", spec_type="command_exit_zero")
        if cmd_parts and cmd_parts[0] == "python":
            cmd_parts[0] = sys.executable
        try:
            result = subprocess.run(
                cmd_parts,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=int(spec.get("timeout", 30)),
            )
            if result.returncode == 0:
                return VerifyResult(passed=True, message="command succeeded", spec_type="command_exit_zero")
            stderr = (result.stderr or result.stdout or "").strip()[:200]
            return VerifyResult(
                passed=False,
                message=f"exit {result.returncode}: {stderr}",
                spec_type="command_exit_zero",
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(passed=False, message="command timed out", spec_type="command_exit_zero")
        except OSError as exc:
            return VerifyResult(passed=False, message=str(exc), spec_type="command_exit_zero")

    def _grep_pattern(self, spec: dict[str, Any]) -> VerifyResult:
        path = str(spec.get("path", ""))
        pattern = str(spec.get("pattern", ""))
        try:
            file_path = resolve_project_path(path)
            content = file_path.read_text(encoding="utf-8")
            if re.search(pattern, content):
                return VerifyResult(passed=True, message=f"pattern found in {path}", spec_type="grep_pattern")
            return VerifyResult(passed=False, message=f"pattern not found in {path}", spec_type="grep_pattern")
        except (OSError, ValueError) as exc:
            return VerifyResult(passed=False, message=str(exc), spec_type="grep_pattern")

    def infer_verify_specs_from_message(self, message: str) -> list[dict[str, Any]]:
        """Heuristic: extract verification checks from user message."""
        specs: list[dict[str, Any]] = []
        path_match = re.search(r"(agent_platform/[\w./-]+\.py)", message or "")
        target_path = path_match.group(1) if path_match else "agent_platform/agent/tool_loop.py"

        if "clear_btn" in message.lower() or "Clear" in message:
            specs.append(
                {
                    "type": "file_contains",
                    "path": "agent_platform/ui/agent_chat.py",
                    "text": 'clear_btn = gr.Button("Clear")',
                }
            )
        if "# start" in message or ("開頭" in message and "start" in message.lower()):
            specs.append(
                {
                    "type": "grep_pattern",
                    "path": target_path,
                    "pattern": r"^# start",
                }
            )
        return specs
