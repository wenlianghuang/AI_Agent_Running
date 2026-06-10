"""Merge MCP tools with built-in tools; select subsets by user intent."""
from __future__ import annotations

import re
from typing import Any

from agent_platform.mcp.manager import MCPManager
from agent_platform.tools import get_builtin_tools

FILESYSTEM_TOOL_NAMES = frozenset(
    {
        "read_text_file",
        "read_file",
        "read_media_file",
        "read_multiple_files",
        "write_file",
        "edit_file",
        "create_directory",
        "list_directory",
        "list_directory_with_sizes",
        "move_file",
        "search_files",
        "directory_tree",
        "get_file_info",
        "list_allowed_directories",
    }
)

GITHUB_TOOL_PREFIXES = (
    "get_file_contents",
    "list_branches",
    "search_repositories",
    "issue_",
    "pull_request_",
    "list_commits",
    "create_",
    "search_code",
    "fork_",
    "get_",
)

LOCAL_FILE_INTENT_RE = re.compile(
    r"\.(py|js|ts|tsx|jsx|json|md|yaml|yml|toml|txt|html|css|sh)\b"
    r"|agent_platform/|scripts/"
    r"|write_file|edit_file|read_text_file"
    r"|修改|改檔|寫入|存檔|新增|加一個|加個|創建|建立|保存|本機|本地|專案|檔案|文件",
    re.IGNORECASE,
)

GITHUB_INTENT_RE = re.compile(
    r"github\.com|pull request|pull_request|/issues/|repository|repo:",
    re.IGNORECASE,
)


def _tool_name(tool: Any) -> str:
    return getattr(tool, "name", "") or ""


def _dedupe_tools(tools: list[Any]) -> list[Any]:
    seen: set[str] = set()
    out: list[Any] = []
    for tool in tools:
        name = _tool_name(tool)
        if name and name in seen:
            continue
        if name:
            seen.add(name)
        out.append(tool)
    return out


def get_all_tools(mcp_manager: MCPManager) -> list[Any]:
    """Return MCP tools plus built-in tools (e.g. search_web)."""
    tools: list[Any] = list(mcp_manager.list_tools())
    builtin = get_builtin_tools()
    existing_names = {_tool_name(t) for t in tools}
    for tool in builtin:
        name = _tool_name(tool)
        if name and name not in existing_names:
            tools.append(tool)
    return tools


def _filesystem_tools(all_tools: list[Any]) -> list[Any]:
    return [t for t in all_tools if _tool_name(t) in FILESYSTEM_TOOL_NAMES]


def _github_tools(all_tools: list[Any]) -> list[Any]:
    selected: list[Any] = []
    for tool in all_tools:
        name = _tool_name(tool)
        if any(name.startswith(prefix) for prefix in GITHUB_TOOL_PREFIXES):
            selected.append(tool)
    return selected


def _builtin_search_tools(all_tools: list[Any]) -> list[Any]:
    return [t for t in all_tools if _tool_name(t) == "search_web"]


def is_local_file_intent(message: str) -> bool:
    return bool(LOCAL_FILE_INTENT_RE.search(message or ""))


def is_github_intent(message: str) -> bool:
    return bool(GITHUB_INTENT_RE.search(message or ""))


def get_tools_for_agent(message: str, mcp_manager: MCPManager) -> list[Any]:
    """
    Return a focused tool set so the model is less likely to skip tool calls.

    Local file tasks → filesystem + search_web only.
    GitHub tasks → github + search_web (+ filesystem for reference).
    Otherwise → all tools.
    """
    all_tools = get_all_tools(mcp_manager)
    if not message or not message.strip():
        return all_tools

    search = _builtin_search_tools(all_tools)

    if is_local_file_intent(message):
        fs_tools = _filesystem_tools(all_tools)
        if fs_tools:
            return _dedupe_tools(fs_tools + search)

    if is_github_intent(message):
        gh_tools = _github_tools(all_tools)
        if gh_tools:
            return _dedupe_tools(gh_tools + search)

    return all_tools
