"""Merge MCP tools with built-in tools."""
from __future__ import annotations

from typing import Any

from agent_platform.mcp.manager import MCPManager
from agent_platform.tools import get_builtin_tools


def get_all_tools(mcp_manager: MCPManager) -> list[Any]:
    """Return MCP tools plus built-in tools (e.g. search_web)."""
    tools: list[Any] = list(mcp_manager.list_tools())
    builtin = get_builtin_tools()
    existing_names = {getattr(t, "name", "") for t in tools}
    for tool in builtin:
        name = getattr(tool, "name", "")
        if name and name not in existing_names:
            tools.append(tool)
    return tools
