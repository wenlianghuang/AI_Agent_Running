"""Preset MCP server definitions."""
import sys
from copy import deepcopy
from typing import Any

from agent_platform.config import (
    DEEP_AGENTIC_ROOT,
    GITHUB_MCP_URL,
    GITHUB_PAT,
    PROJECT_ROOT,
)
DEEPWIKI_URL = "https://mcp.deepwiki.com/mcp"

# GitHub remote MCP toolset URL options (append /readonly for read-only)
GITHUB_MCP_URL_OPTIONS = {
    "repos_readonly": "https://api.githubcopilot.com/mcp/x/repos/readonly",
    "repos_issues_readonly": "https://api.githubcopilot.com/mcp/x/issues/readonly",
    "repos_prs_readonly": "https://api.githubcopilot.com/mcp/x/pull_requests/readonly",
    "default_readonly": "https://api.githubcopilot.com/mcp/readonly",
    "default": "https://api.githubcopilot.com/mcp/",
}

PRESET_NAMES = frozenset(
    {"filesystem", "deepwiki", "github", "research", "calendar", "image"}
)


def _python_command() -> str:
    return sys.executable


def _script_args(script_path: str, transport: str = "stdio") -> list[str]:
    return [script_path, "--transport", transport]


def get_default_presets() -> dict[str, dict[str, Any]]:
    """Return default MCP server templates keyed by name."""
    deep_agentic = str(DEEP_AGENTIC_ROOT)

    return {
        "filesystem": {
            "enabled": True,
            "transport": "stdio",
            "command": "npx",
            "args": [
                "-y",
                "@modelcontextprotocol/server-filesystem",
                str(PROJECT_ROOT),
            ],
            "preset": True,
            "description": "Official MCP filesystem with read/write (project-scoped)",
        },
        "deepwiki": {
            "enabled": False,
            "transport": "streamable_http",
            "url": DEEPWIKI_URL,
            "preset": True,
            "description": "GitHub repo documentation via DeepWiki",
        },
        "github": {
            "enabled": bool(GITHUB_PAT),
            "transport": "streamable_http",
            "url": GITHUB_MCP_URL,
            "auth_env": "GITHUB_PAT",
            "preset": True,
            "description": "GitHub API via official MCP (read-only repos; set GITHUB_PAT in .env)",
        },
        "research": {
            "enabled": False,
            "transport": "stdio",
            "command": _python_command(),
            "args": _script_args(f"{deep_agentic}/scripts/research_mcp_server.py"),
            "preset": True,
            "description": "Research tools (requires Deep_Agentic_AI_Tool)",
        },
        "calendar": {
            "enabled": False,
            "transport": "stdio",
            "command": _python_command(),
            "args": _script_args(f"{deep_agentic}/scripts/calendar_mcp_server.py"),
            "preset": True,
            "description": "Google Calendar (requires credentials in Deep_Agentic)",
        },
        "image": {
            "enabled": False,
            "transport": "stdio",
            "command": _python_command(),
            "args": _script_args(f"{deep_agentic}/scripts/image_analysis_mcp_server.py"),
            "preset": True,
            "description": "Image analysis (requires vision API keys)",
        },
    }


def build_default_config() -> dict[str, Any]:
    return {"mcpServers": deepcopy(get_default_presets())}


def is_preset_name(name: str) -> bool:
    return name in PRESET_NAMES


def preset_summary() -> list[dict[str, Any]]:
    presets = get_default_presets()
    return [
        {
            "name": name,
            "description": cfg.get("description", ""),
            "transport": cfg.get("transport", ""),
            "enabled_default": cfg.get("enabled", False),
        }
        for name, cfg in presets.items()
    ]
