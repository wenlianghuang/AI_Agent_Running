"""Load and save mcp_config.json."""
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from agent_platform.config import MCP_CONFIG_PATH
from agent_platform.mcp.presets import build_default_config, get_default_presets


class MCPConfigStore:
    def __init__(self, path: Path | None = None):
        self.path = path or MCP_CONFIG_PATH

    def exists(self) -> bool:
        return self.path.exists()

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            config = build_default_config()
            self.save(config)
            return config

        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)

        if "mcpServers" not in data:
            data = {"mcpServers": data}

        return self._merge_with_presets(data)

    def save(self, config: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def _merge_with_presets(self, config: dict[str, Any]) -> dict[str, Any]:
        """Ensure preset servers exist with up-to-date defaults for missing fields."""
        presets = get_default_presets()
        servers = config.setdefault("mcpServers", {})

        for name, preset in presets.items():
            if name not in servers:
                servers[name] = deepcopy(preset)
            else:
                merged = deepcopy(preset)
                merged.update(servers[name])
                servers[name] = merged

        return config

    def get_servers(self) -> dict[str, dict[str, Any]]:
        return self.load().get("mcpServers", {})

    def update_server(self, name: str, server_cfg: dict[str, Any]) -> dict[str, Any]:
        config = self.load()
        config["mcpServers"][name] = server_cfg
        self.save(config)
        return config

    def delete_server(self, name: str) -> dict[str, Any]:
        config = self.load()
        config["mcpServers"].pop(name, None)
        self.save(config)
        return config

    def set_enabled(self, name: str, enabled: bool) -> dict[str, Any]:
        config = self.load()
        if name in config["mcpServers"]:
            config["mcpServers"][name]["enabled"] = enabled
            self.save(config)
        return config

    def reset_to_defaults(self) -> dict[str, Any]:
        config = build_default_config()
        self.save(config)
        return config

    def to_json_string(self) -> str:
        return json.dumps(self.load(), indent=2, ensure_ascii=False)

    def from_json_string(self, text: str) -> dict[str, Any]:
        data = json.loads(text)
        if "mcpServers" not in data:
            data = {"mcpServers": data}
        self.save(data)
        return data
