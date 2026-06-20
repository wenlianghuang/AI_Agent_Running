"""Tool argument normalization and result formatting for the agent loop."""
from __future__ import annotations

import json
import re
from typing import Any

from agent_platform.tools.file_edit import (
    platform_edit_file_fallback,
    read_project_text,
    verification_checks_for_tool,
    verify_file_content,
)

_PREVIEW_INTENT_RE = re.compile(r"preview|預覽|dry\s*run", re.IGNORECASE)
_CLEAR_BUTTON_RE = re.compile(
    r"清除|clear\s*(chat|conversation|對話|聊天)?\s*(按鈕|button)?",
    re.IGNORECASE,
)
_CLEAR_BTN_IN_FILE_RE = re.compile(
    r'clear_btn\s*=\s*gr\.Button\(\s*["\']Clear["\']\s*\)',
    re.IGNORECASE,
)

_WRITE_TOOL_NAMES = frozenset(
    {"patch_file", "prepend_lines", "append_lines", "write_file", "edit_file"}
)


def as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return None


def normalize_tool_args(name: str, args: dict, *, user_message: str = "") -> dict:
    normalized = dict(args or {})
    if name == "edit_file":
        if isinstance(normalized.get("edits"), str):
            try:
                normalized["edits"] = json.loads(normalized["edits"])
            except json.JSONDecodeError:
                pass
        dry_run = as_bool(normalized.get("dryRun"))
        if dry_run is None and "dryRun" in normalized:
            normalized.pop("dryRun", None)
        elif not _PREVIEW_INTENT_RE.search(user_message or ""):
            normalized["dryRun"] = False
        elif dry_run is not None:
            normalized["dryRun"] = dry_run
    return normalized


def extract_text_from_tool_result(result: Any) -> str:
    if isinstance(result, list):
        parts: list[str] = []
        for item in result:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(parts)

    if isinstance(result, str):
        stripped = result.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return result
            return extract_text_from_tool_result(parsed)
        return result

    if isinstance(result, dict):
        if result.get("type") == "text":
            return str(result.get("text", ""))
        return json.dumps(result, ensure_ascii=False)

    return str(result)


def redundant_edit_notice(user_message: str, file_content: str) -> str | None:
    if _CLEAR_BUTTON_RE.search(user_message or "") and _CLEAR_BTN_IN_FILE_RE.search(file_content):
        return (
            'ALREADY EXISTS: clear_btn = gr.Button("Clear") is already in this file. '
            "Do NOT call edit_file or write_file. Tell the user the Clear button is present."
        )
    return None


def blocked_edit_reason(user_message: str, args: dict, ctx: dict[str, Any]) -> str | None:
    path = str(args.get("path", ""))
    content = ctx.get("last_reads", {}).get(path, "")
    if not content:
        return None
    return redundant_edit_notice(user_message, content)


def format_tool_message(
    tool_name: str,
    args: dict,
    result: Any,
    *,
    ctx: dict[str, Any],
    user_message: str = "",
) -> str:
    text = extract_text_from_tool_result(result).strip()
    is_error = text.startswith("Error") or "Could not find exact match" in text

    if tool_name in {"read_text_file", "read_file"} and not is_error:
        path = str(args.get("path", ""))
        if path:
            ctx["last_reads"][path] = text
        notice = redundant_edit_notice(user_message, text)
        body = (
            f"FILE: {path}\n"
            f"--- BEGIN FILE CONTENT ---\n{text}\n--- END FILE CONTENT ---\n"
            "Use this exact text when choosing oldText for edit_file."
        )
        if notice:
            return f"{notice}\n\n{body}"
        return body

    if tool_name in {"patch_file", "append_lines", "prepend_lines"} and not is_error:
        path = str(args.get("path", ""))
        if path and "verified" in text:
            try:
                content, _ = read_project_text(path)
                ctx["last_reads"][path] = content
            except (OSError, ValueError):
                pass

    if tool_name == "edit_file" and is_error:
        ctx["edit_failures"] = int(ctx.get("edit_failures", 0)) + 1
        return f"{text}\n\nHINT: use patch_file or append_lines instead of edit_file."

    return text


def format_tool_args(args: dict) -> str:
    if not args:
        return ""
    parts = []
    for key, value in args.items():
        text = str(value)
        if len(text) > 80:
            text = text[:77] + "..."
        parts.append(f"{key}={text!r}")
    return ", ".join(parts)


def is_edit_file_failure(result: Any) -> bool:
    text = str(result)
    return "Could not find exact match" in text or text.startswith("Error running edit_file")


def post_process_tool_result(
    tool_name: str,
    args: dict,
    result: Any,
    *,
    tool_ctx: dict[str, Any],
) -> str:
    text = extract_text_from_tool_result(result).strip()

    if tool_name == "edit_file" and is_edit_file_failure(text):
        path = str(args.get("path", ""))
        edits = args.get("edits") or []
        if path and edits:
            text = platform_edit_file_fallback(path, edits)

    path = str(args.get("path", ""))
    if tool_name in _WRITE_TOOL_NAMES and path and not text.startswith("Error"):
        if "verified" in text or "OK: wrote" in text or "Platform fallback succeeded" in text:
            try:
                content, _ = read_project_text(path)
                tool_ctx["last_reads"][path] = content
            except (OSError, ValueError):
                pass
        elif tool_name == "write_file" and args.get("content") is not None:
            checks = verification_checks_for_tool(tool_name, args)
            if checks["must_contain"]:
                ok, verify_msg = verify_file_content(path, must_contain=checks["must_contain"])
                text = f"{text}\n{verify_msg}" if ok else f"{text}\n{verify_msg}"

    return text


def preview_tool_result(result: Any, max_len: int = 300) -> str:
    text = str(result).strip().replace("\n", " ")
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text
