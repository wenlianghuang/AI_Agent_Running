"""Gradio MCP Settings tab."""
from __future__ import annotations

import json
import os

import gradio as gr

from agent_platform.config import GITHUB_PAT
from agent_platform.mcp.config_store import MCPConfigStore
from agent_platform.mcp.manager import MCPManager
from agent_platform.mcp.presets import GITHUB_MCP_URL_OPTIONS, PRESET_NAMES, preset_summary


def _format_status(manager: MCPManager) -> str:
    status = manager.get_status()
    lines = [
        f"Connected servers: {status.server_count}",
        f"Available tools: {status.tool_count}",
    ]
    if status.servers:
        lines.append("Servers: " + ", ".join(status.servers))
    if status.errors:
        lines.append("Errors:")
        lines.extend(f"  - {e}" for e in status.errors)
    pat_status = "set" if GITHUB_PAT or os.getenv("GITHUB_PAT") else "missing — add GITHUB_PAT to .env"
    lines.append(f"GitHub PAT: {pat_status}")
    return "\n".join(lines)


def _servers_table(config_store: MCPConfigStore) -> list[list]:
    servers = config_store.get_servers()
    rows = []
    for name, cfg in sorted(servers.items()):
        transport = cfg.get("transport", "")
        enabled = "yes" if cfg.get("enabled") else "no"
        preset = "preset" if cfg.get("preset") or name in PRESET_NAMES else "custom"
        desc = cfg.get("description", "")
        rows.append([name, transport, enabled, preset, desc])
    return rows


def _parse_headers(text: str) -> dict[str, str]:
    text = (text or "").strip()
    if not text:
        return {}
    if text.startswith("{"):
        data = json.loads(text)
        return {str(k): str(v) for k, v in data.items()}
    headers = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        headers[key.strip()] = value.strip()
    return headers


def create_mcp_settings_tab(
    manager: MCPManager,
    config_store: MCPConfigStore,
) -> None:
    presets = preset_summary()
    preset_names = [p["name"] for p in presets]
    servers = config_store.get_servers()
    all_server_names = sorted(servers.keys())

    github_url_choices = list(GITHUB_MCP_URL_OPTIONS.keys())
    current_github_url = servers.get("github", {}).get("url", GITHUB_MCP_URL_OPTIONS["repos_readonly"])
    current_github_key = next(
        (k for k, v in GITHUB_MCP_URL_OPTIONS.items() if v == current_github_url),
        "repos_readonly",
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Preset Servers")
            preset_checks = {}
            for p in presets:
                name = p["name"]
                enabled = servers.get(name, {}).get("enabled", False)
                preset_checks[name] = gr.Checkbox(
                    label=f"{name} — {p['description']}",
                    value=enabled,
                )

            gr.Markdown(
                "**GitHub MCP**: set `GITHUB_PAT` in `.env`, enable **github** preset, "
                "then choose toolset below."
            )
            github_toolset = gr.Dropdown(
                label="GitHub MCP toolset",
                choices=github_url_choices,
                value=current_github_key,
            )
            apply_github_btn = gr.Button("Apply GitHub toolset URL", size="sm")

            load_defaults_btn = gr.Button("Load Default Presets", variant="secondary")
            save_presets_btn = gr.Button("Save Preset Toggles", variant="primary")

        with gr.Column(scale=1):
            gr.Markdown("### Custom Server")
            custom_name = gr.Textbox(label="Server name", placeholder="my_server")
            custom_transport = gr.Dropdown(
                label="Transport",
                choices=["stdio", "streamable_http"],
                value="stdio",
            )
            custom_command = gr.Textbox(
                label="Command (stdio only)",
                placeholder="python or docker",
            )
            custom_args = gr.Textbox(
                label="Args (stdio, one per line)",
                placeholder="scripts/my_server.py\n--transport\nstdio",
                lines=4,
            )
            custom_url = gr.Textbox(
                label="URL (HTTP only)",
                placeholder="https://api.githubcopilot.com/mcp/x/repos/readonly",
            )
            custom_headers = gr.Textbox(
                label="Headers (HTTP, one per line or JSON)",
                placeholder='Authorization: Bearer ${GITHUB_PAT}\nX-MCP-Readonly: true',
                lines=3,
            )
            custom_env = gr.Textbox(
                label="Env (stdio, KEY=VALUE per line)",
                placeholder="GITHUB_PERSONAL_ACCESS_TOKEN=${GITHUB_PAT}",
                lines=2,
            )
            custom_enabled = gr.Checkbox(label="Enabled", value=True)
            add_custom_btn = gr.Button("Add / Update Custom Server", variant="primary")
            delete_custom_btn = gr.Button("Delete Custom Server", variant="stop")

    with gr.Row():
        reload_btn = gr.Button("Reload MCP Connections", variant="primary")
        test_server = gr.Dropdown(
            label="Test server",
            choices=all_server_names,
            value=all_server_names[0] if all_server_names else None,
        )
        test_btn = gr.Button("Test Selected Server")

    status_box = gr.Textbox(
        label="MCP Status",
        value=_format_status(manager),
        lines=10,
        interactive=False,
    )
    test_result = gr.Textbox(label="Test Result", lines=8, interactive=False)
    config_json = gr.Code(
        label="mcp_config.json",
        value=config_store.to_json_string(),
        language="json",
        lines=18,
    )

    servers_df = gr.Dataframe(
        headers=["Name", "Transport", "Enabled", "Type", "Description"],
        value=_servers_table(config_store),
        interactive=False,
        label="Configured Servers",
    )

    def refresh_ui():
        return (
            _format_status(manager),
            config_store.to_json_string(),
            _servers_table(config_store),
        )

    def save_preset_toggles(*enabled_values):
        for name, enabled in zip(preset_names, enabled_values):
            config_store.set_enabled(name, bool(enabled))
        manager.reload()
        return refresh_ui()

    def load_defaults():
        config_store.reset_to_defaults()
        manager.reload()
        toggles = []
        servers_now = config_store.get_servers()
        for name in preset_names:
            toggles.append(servers_now.get(name, {}).get("enabled", False))
        return (*toggles, *refresh_ui())

    def apply_github_toolset(toolset_key):
        url = GITHUB_MCP_URL_OPTIONS.get(toolset_key, GITHUB_MCP_URL_OPTIONS["repos_readonly"])
        servers_now = config_store.get_servers()
        cfg = dict(servers_now.get("github", {}))
        cfg["url"] = url
        cfg.setdefault("transport", "streamable_http")
        cfg.setdefault("auth_env", "GITHUB_PAT")
        cfg.setdefault("preset", True)
        config_store.update_server("github", cfg)
        manager.reload()
        status, cfg_json, table = refresh_ui()
        return f"GitHub URL set to {url}", cfg_json, table, status

    def add_custom_server(
        name, transport, command, args_text, url, headers_text, env_text, enabled
    ):
        name = (name or "").strip()
        if not name:
            status, cfg_json, table = refresh_ui()
            return "Error: server name required", cfg_json, table, status

        cfg = {
            "enabled": bool(enabled),
            "transport": transport,
            "preset": False,
            "description": "Custom server",
        }
        try:
            if transport == "streamable_http":
                cfg["url"] = (url or "").strip()
                headers = _parse_headers(headers_text)
                if headers:
                    cfg["headers"] = headers
            else:
                cfg["command"] = (command or "python").strip()
                args = [line.strip() for line in (args_text or "").splitlines() if line.strip()]
                cfg["args"] = args
                env = {}
                for line in (env_text or "").splitlines():
                    line = line.strip()
                    if not line or "=" not in line:
                        continue
                    k, _, v = line.partition("=")
                    env[k.strip()] = v.strip()
                if env:
                    cfg["env"] = env
        except json.JSONDecodeError as exc:
            status, cfg_json, table = refresh_ui()
            return f"Invalid headers JSON: {exc}", cfg_json, table, status

        config_store.update_server(name, cfg)
        manager.reload()
        status, cfg_json, table = refresh_ui()
        return f"Saved server '{name}'", cfg_json, table, status

    def delete_custom_server(name):
        name = (name or "").strip()
        status, cfg_json, table = refresh_ui()
        if not name:
            return "Error: server name required", cfg_json, table, status
        if name in PRESET_NAMES:
            return f"Cannot delete preset '{name}'. Disable it instead.", cfg_json, table, status
        config_store.delete_server(name)
        manager.reload()
        status, cfg_json, table = refresh_ui()
        return f"Deleted server '{name}'", cfg_json, table, status

    def reload_mcp():
        manager.reload()
        return refresh_ui()

    def test_selected(name):
        if not name:
            return "Select a server to test"
        result = manager.test_server(name)
        if result.success:
            tools = "\n".join(f"  - {t}" for t in result.tools) or "  (none)"
            return f"OK: {result.tool_count} tools\n{tools}"
        return f"FAILED: {result.error}"

    apply_github_btn.click(
        apply_github_toolset,
        inputs=[github_toolset],
        outputs=[test_result, config_json, servers_df, status_box],
    )
    save_presets_btn.click(
        save_preset_toggles,
        inputs=list(preset_checks.values()),
        outputs=[status_box, config_json, servers_df],
    )
    load_defaults_btn.click(
        load_defaults,
        outputs=list(preset_checks.values()) + [status_box, config_json, servers_df],
    )
    add_custom_btn.click(
        add_custom_server,
        inputs=[
            custom_name,
            custom_transport,
            custom_command,
            custom_args,
            custom_url,
            custom_headers,
            custom_env,
            custom_enabled,
        ],
        outputs=[test_result, config_json, servers_df, status_box],
    )
    delete_custom_btn.click(
        delete_custom_server,
        inputs=[custom_name],
        outputs=[test_result, config_json, servers_df, status_box],
    )
    reload_btn.click(reload_mcp, outputs=[status_box, config_json, servers_df])
    test_btn.click(test_selected, inputs=[test_server], outputs=[test_result])
