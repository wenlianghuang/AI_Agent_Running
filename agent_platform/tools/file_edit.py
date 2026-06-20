"""Built-in project file edit tools (platform-executed, not MCP edit_file)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from agent_platform.tools.file_paths import relative_project_path, resolve_project_path


def read_project_text(path: str, *, encoding: str = "utf-8") -> tuple[str, Path]:
    file_path = resolve_project_path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"path not found: {file_path}")
    if not file_path.is_file():
        raise IsADirectoryError(f"not a file: {file_path}")
    return file_path.read_text(encoding=encoding), file_path


def write_project_text(path: str, content: str, *, encoding: str = "utf-8") -> str:
    file_path = resolve_project_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding=encoding)
    rel = relative_project_path(file_path)
    return f"OK: wrote {len(content)} chars to {rel}"


def apply_edits_to_content(
    content: str,
    edits: list[dict[str, Any]],
    *,
    replace_all: bool = False,
) -> tuple[str | None, str]:
    """Apply edit_file-style edits in Python. Returns (new_content, error)."""
    current = content
    for index, edit in enumerate(edits, 1):
        if not isinstance(edit, dict):
            return None, f"edit #{index} is not an object"
        old = edit.get("oldText")
        if old is None:
            old = edit.get("old_text", "")
        new = edit.get("newText")
        if new is None:
            new = edit.get("new_text", "")
        old = str(old)
        new = str(new)
        if not old:
            return None, f"edit #{index} missing oldText"
        count = current.count(old)
        if count == 0:
            preview = old.replace("\n", "\\n")
            if len(preview) > 120:
                preview = preview[:117] + "..."
            return None, f"edit #{index}: text not found: {preview}"
        if not replace_all and count > 1:
            current = current.replace(old, new, 1)
        else:
            current = current.replace(old, new)
    return current, ""


def verify_file_content(
    path: str,
    *,
    must_contain: list[str] | None = None,
    must_not_contain: list[str] | None = None,
) -> tuple[bool, str]:
    try:
        content, file_path = read_project_text(path)
    except (OSError, ValueError) as exc:
        return False, f"verify read failed: {exc}"

    rel = relative_project_path(file_path)
    for needle in must_contain or []:
        if needle and needle not in content:
            preview = needle.replace("\n", "\\n")
            if len(preview) > 80:
                preview = preview[:77] + "..."
            return False, f"verify failed: {rel} does not contain {preview!r}"

    for needle in must_not_contain or []:
        if needle and needle in content:
            return False, f"verify failed: {rel} still contains removed text"

    return True, f"verified: {rel}"


def verification_checks_for_tool(tool_name: str, args: dict[str, Any]) -> dict[str, list[str]]:
    checks: dict[str, list[str]] = {"must_contain": [], "must_not_contain": []}

    if tool_name in {"append_lines", "prepend_lines"}:
        lines = str(args.get("lines", ""))
        if lines.strip():
            checks["must_contain"].append(lines.rstrip("\n"))
    elif tool_name == "patch_file":
        new_text = str(args.get("new_text", ""))
        old_text = str(args.get("old_text", ""))
        if new_text:
            checks["must_contain"].append(new_text)
        if old_text and not args.get("replace_all"):
            checks["must_not_contain"].append(old_text)
    elif tool_name == "write_file":
        content = str(args.get("content", ""))
        if content and len(content) <= 500:
            checks["must_contain"].append(content)
    elif tool_name == "edit_file":
        edits = args.get("edits") or []
        if isinstance(edits, list):
            for edit in edits:
                if isinstance(edit, dict):
                    new_text = edit.get("newText") or edit.get("new_text")
                    if new_text:
                        checks["must_contain"].append(str(new_text))

    return checks


@tool
def patch_file(
    path: str,
    old_text: str,
    new_text: str,
    replace_all: bool = False,
) -> str:
    """Replace text in a project file. Platform-applied; prefer over MCP edit_file."""
    try:
        content, file_path = read_project_text(path)
        updated, error = apply_edits_to_content(
            content,
            [{"oldText": old_text, "newText": new_text}],
            replace_all=replace_all,
        )
        if updated is None:
            return f"Error: {error}"
        write_msg = write_project_text(str(file_path), updated)
        ok, verify_msg = verify_file_content(
            str(file_path),
            must_contain=[new_text] if new_text else None,
            must_not_contain=[old_text] if old_text and not replace_all else None,
        )
        if not ok:
            return f"{write_msg}\n{verify_msg}"
        return f"{write_msg}\n{verify_msg}"
    except (OSError, ValueError) as exc:
        return f"Error: {exc}"


@tool
def prepend_lines(path: str, lines: str) -> str:
    """Prepend lines to the beginning of a project file. Use for header comments at file start."""
    try:
        content, file_path = read_project_text(path)
        needle = lines.rstrip("\n")
        if content.startswith(needle):
            rel = relative_project_path(file_path)
            return f"ALREADY EXISTS: {needle!r} is already at the start of {rel}"
        addition = lines if lines.endswith("\n") else f"{lines}\n"
        updated = addition + content
        write_msg = write_project_text(str(file_path), updated)
        ok, verify_msg = verify_file_content(str(file_path), must_contain=[needle])
        if not ok:
            return f"{write_msg}\n{verify_msg}"
        if not updated.startswith(needle):
            return f"{write_msg}\nverify failed: content does not start with prepended lines"
        return f"{write_msg}\n{verify_msg}"
    except (OSError, ValueError) as exc:
        return f"Error: {exc}"


@tool
def append_lines(path: str, lines: str) -> str:
    """Append lines to the end of a project file. Use for comments or trailing code."""
    try:
        content, file_path = read_project_text(path)
        addition = lines if lines.endswith("\n") else f"{lines}\n"
        if content and not content.endswith("\n"):
            content += "\n"
        updated = content + addition
        write_msg = write_project_text(str(file_path), updated)
        ok, verify_msg = verify_file_content(str(file_path), must_contain=[lines.rstrip("\n")])
        if not ok:
            return f"{write_msg}\n{verify_msg}"
        return f"{write_msg}\n{verify_msg}"
    except (OSError, ValueError) as exc:
        return f"Error: {exc}"


def platform_edit_file_fallback(path: str, edits: list[dict[str, Any]]) -> str:
    """Apply edit_file edits via Python when MCP edit_file fails."""
    try:
        content, file_path = read_project_text(path)
        updated, error = apply_edits_to_content(content, edits)
        if updated is None:
            return f"Error: platform fallback failed: {error}"
        write_msg = write_project_text(str(file_path), updated)
        checks = verification_checks_for_tool("edit_file", {"edits": edits})
        ok, verify_msg = verify_file_content(
            str(file_path),
            must_contain=checks["must_contain"] or None,
            must_not_contain=checks["must_not_contain"] or None,
        )
        if not ok:
            return f"Platform fallback wrote file but verification failed: {verify_msg}"
        return f"Platform fallback succeeded. {write_msg}\n{verify_msg}"
    except (OSError, ValueError) as exc:
        return f"Error: platform fallback failed: {exc}"


def get_file_edit_tools() -> list:
    return [patch_file, prepend_lines, append_lines]
