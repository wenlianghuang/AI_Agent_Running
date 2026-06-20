"""Tool access policy: ask vs agent mode, intent-based selection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_platform.mcp.manager import MCPManager
from agent_platform.tools.file_paths import resolve_project_path
from agent_platform.tools.registry import (
    GITHUB_TOOL_PREFIXES,
    LOCAL_FILE_BUILTIN_TOOL_NAMES,
    LOCAL_FILE_MCP_TOOL_NAMES,
    _builtin_search_tools,
    _dedupe_tools,
    _github_tools,
    _local_file_tools,
    _tool_name,
    get_all_tools,
    is_github_intent,
    is_local_file_intent,
)

WRITE_TOOLS = frozenset(
    {
        "patch_file",
        "prepend_lines",
        "append_lines",
        "write_file",
        "edit_file",
        "create_directory",
    }
)

READ_TOOLS = frozenset(
    {
        "read_text_file",
        "read_file",
        "read_multiple_files",
        "list_directory",
        "search_files",
        "get_file_info",
        "list_allowed_directories",
        "search_web",
    }
)

GITHUB_WRITE_PREFIXES = ("create_", "fork_")


@dataclass
class PolicyDecision:
    allowed: bool
    reason: str = ""
    requires_approval: bool = False

    @property
    def blocked_message(self) -> str:
        return f"POLICY_BLOCKED: {self.reason}"


class PolicyEngine:
    def __init__(self, mode: str = "agent"):
        self.mode = mode

    def select_tools(self, message: str, mcp_manager: MCPManager) -> list[Any]:
        all_tools = get_all_tools(mcp_manager)
        if not message or not message.strip():
            return self._filter_by_mode(all_tools)

        selected: list[Any] = []
        if is_local_file_intent(message):
            local_tools = _local_file_tools(all_tools)
            if local_tools:
                selected = local_tools
        elif is_github_intent(message):
            gh_tools = _github_tools(all_tools)
            search = _builtin_search_tools(all_tools)
            if gh_tools:
                selected = gh_tools + search

        if not selected:
            selected = all_tools

        return self._filter_by_mode(_dedupe_tools(selected))

    def _filter_by_mode(self, tools: list[Any]) -> list[Any]:
        if self.mode == "agent":
            return tools
        filtered: list[Any] = []
        for tool in tools:
            name = _tool_name(tool)
            if self._is_write_tool(name):
                continue
            if any(name.startswith(p) for p in GITHUB_WRITE_PREFIXES):
                continue
            filtered.append(tool)
        return filtered

    @staticmethod
    def _is_write_tool(name: str) -> bool:
        return name in WRITE_TOOLS

    def check(self, tool_name: str, args: dict[str, Any]) -> PolicyDecision:
        if self.mode == "agent":
            path_decision = self._check_path(tool_name, args)
            if not path_decision.allowed:
                return path_decision
            return PolicyDecision(allowed=True)

        if self._is_write_tool(tool_name):
            return PolicyDecision(
                allowed=False,
                reason=f"tool '{tool_name}' requires agent mode (current: ask)",
            )
        if any(tool_name.startswith(p) for p in GITHUB_WRITE_PREFIXES):
            return PolicyDecision(
                allowed=False,
                reason=f"tool '{tool_name}' is a write operation; switch to agent mode",
            )
        return self._check_path(tool_name, args)

    def _check_path(self, tool_name: str, args: dict[str, Any]) -> PolicyDecision:
        path = args.get("path")
        if not path or tool_name not in WRITE_TOOLS and tool_name not in READ_TOOLS:
            return PolicyDecision(allowed=True)
        try:
            resolve_project_path(str(path))
        except ValueError as exc:
            return PolicyDecision(allowed=False, reason=str(exc))
        return PolicyDecision(allowed=True)

    @staticmethod
    def is_read_only_tool(name: str) -> bool:
        return name in READ_TOOLS or (
            any(name.startswith(p) for p in GITHUB_TOOL_PREFIXES)
            and not any(name.startswith(p) for p in GITHUB_WRITE_PREFIXES)
        )

    @staticmethod
    def allowed_tool_names_for_mode(mode: str) -> frozenset[str]:
        if mode == "agent":
            return LOCAL_FILE_MCP_TOOL_NAMES | LOCAL_FILE_BUILTIN_TOOL_NAMES
        return READ_TOOLS
