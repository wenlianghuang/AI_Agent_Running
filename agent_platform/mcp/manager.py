"""MCP client lifecycle: connect, reload, test, list tools."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from agent_platform.mcp.config_resolver import build_client_entry
from agent_platform.mcp.config_store import MCPConfigStore


@dataclass
class ServerTestResult:
    name: str
    success: bool
    tool_count: int = 0
    tools: list[str] = field(default_factory=list)
    error: str = ""


@dataclass
class MCPStatus:
    connected: bool
    server_count: int
    tool_count: int
    servers: list[str]
    errors: list[str] = field(default_factory=list)


class MCPManager:
    def __init__(self, config_store: MCPConfigStore | None = None):
        self.config_store = config_store or MCPConfigStore()
        self._client: Any = None
        self._tools: list[Any] = []
        self._connected_servers: list[str] = []
        self._last_errors: list[str] = []

    @property
    def tools(self) -> list[Any]:
        return list(self._tools)

    @property
    def connected_servers(self) -> list[str]:
        return list(self._connected_servers)

    def get_status(self) -> MCPStatus:
        return MCPStatus(
            connected=bool(self._tools),
            server_count=len(self._connected_servers),
            tool_count=len(self._tools),
            servers=self._connected_servers,
            errors=self._last_errors,
        )

    def _build_client_config(self) -> dict[str, dict[str, Any]]:
        servers = self.config_store.get_servers()
        client_config: dict[str, dict[str, Any]] = {}
        self._last_errors = []

        for name, cfg in servers.items():
            if not cfg.get("enabled", False):
                continue

            entry, err = build_client_entry(name, cfg)
            if err:
                self._last_errors.append(err)
                continue
            if entry:
                client_config[name] = entry

        return client_config

    def _client_cfg_for_server(self, name: str, cfg: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
        entry, err = build_client_entry(name, cfg)
        if err or not entry:
            return None
        return {name: entry}

    async def _connect_async(self) -> tuple[list[Any], list[str], list[str]]:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        client_config = self._build_client_config()

        if not client_config:
            return [], [], list(self._last_errors)

        errors: list[str] = list(self._last_errors)
        all_tools: list[Any] = []
        connected: list[str] = []

        for name, cfg in client_config.items():
            try:
                client = MultiServerMCPClient({name: cfg})
                tools = await client.get_tools()
                all_tools.extend(tools)
                connected.append(name)
            except Exception as exc:
                errors.append(f"{name}: {exc}")

        return all_tools, connected, errors

    async def _test_server_async(self, name: str) -> ServerTestResult:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        servers = self.config_store.get_servers()
        cfg = servers.get(name)
        if not cfg:
            return ServerTestResult(name=name, success=False, error="Server not found in config")

        client_cfg = self._client_cfg_for_server(name, cfg)
        if not client_cfg:
            _, err = build_client_entry(name, cfg)
            return ServerTestResult(name=name, success=False, error=err or "Invalid config")

        try:
            client = MultiServerMCPClient(client_cfg)
            tools = await client.get_tools()
            tool_names = [getattr(t, "name", str(t)) for t in tools]
            return ServerTestResult(
                name=name,
                success=True,
                tool_count=len(tools),
                tools=tool_names,
            )
        except Exception as exc:
            return ServerTestResult(name=name, success=False, error=str(exc))

    def connect(self) -> MCPStatus:
        self._tools = []
        self._connected_servers = []
        self._client = None

        try:
            tools, connected, errors = asyncio.run(self._connect_async())
            self._tools = tools
            self._connected_servers = connected
            self._last_errors = errors
        except Exception as exc:
            self._last_errors = [str(exc)]

        return self.get_status()

    def reload(self) -> MCPStatus:
        return self.connect()

    def disconnect(self) -> None:
        self._client = None
        self._tools = []
        self._connected_servers = []
        self._last_errors = []

    def list_tools(self) -> list[Any]:
        return list(self._tools)

    def list_tool_names(self) -> list[str]:
        return [getattr(t, "name", str(t)) for t in self._tools]

    def test_server(self, name: str) -> ServerTestResult:
        return asyncio.run(self._test_server_async(name))
