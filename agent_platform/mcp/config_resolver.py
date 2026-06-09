"""Resolve MCP server config: env vars, auth headers, client transport."""
from __future__ import annotations

import os
import re
from typing import Any

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _substitute_env(value: str) -> str:
    def repl(match: re.Match) -> str:
        key = match.group(1)
        return os.getenv(key, "")

    return _ENV_PATTERN.sub(repl, value)


def _substitute_env_dict(data: dict[str, str]) -> dict[str, str]:
    return {k: _substitute_env(v) for k, v in data.items()}


def resolve_auth_token(cfg: dict[str, Any]) -> str | None:
    """Return bearer token from auth_env or Authorization header template."""
    auth_env = cfg.get("auth_env")
    if auth_env:
        token = os.getenv(auth_env, "").strip()
        return token or None

    headers = cfg.get("headers") or {}
    auth = headers.get("Authorization", "")
    if auth:
        resolved = _substitute_env(auth)
        if resolved.startswith("Bearer "):
            token = resolved[7:].strip()
            return token or None
        return resolved.strip() or None
    return None


def build_client_entry(
    name: str,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """
    Build a MultiServerMCPClient entry for one server.
    Returns (entry, error_message). error_message is set when entry is None.
    """
    transport = cfg.get("transport", "stdio")

    if transport == "streamable_http":
        url = (cfg.get("url") or "").strip()
        if not url:
            return None, f"{name}: missing url"

        entry: dict[str, Any] = {"url": url, "transport": "streamable_http"}

        headers = dict(cfg.get("headers") or {})
        auth_env = cfg.get("auth_env")
        if auth_env:
            token = os.getenv(auth_env, "").strip()
            if not token:
                return None, f"{name}: set {auth_env} in .env (GitHub PAT required)"
            headers["Authorization"] = f"Bearer {token}"
        elif headers:
            headers = _substitute_env_dict(headers)
            if "${" in str(headers.values()):
                return None, f"{name}: unresolved env var in headers"

        if headers:
            entry["headers"] = headers

        return entry, None

    command = cfg.get("command") or "python"
    args = cfg.get("args") or []
    if not args:
        return None, f"{name}: missing args for stdio transport"

    entry = {"command": command, "args": args, "transport": "stdio"}

    raw_env = cfg.get("env") or {}
    if raw_env:
        env = _substitute_env_dict({str(k): str(v) for k, v in raw_env.items()})
        missing = [v for v in env.values() if not v]
        if missing:
            return None, f"{name}: missing env values for stdio server"
        entry["env"] = env

    return entry, None
