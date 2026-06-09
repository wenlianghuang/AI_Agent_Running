"""
MCP Agent Platform - entry point.

Usage:
    python main.py
"""
import gradio as gr

from agent_platform.agent.tool_loop import ToolCallingAgent
from agent_platform.mcp.config_store import MCPConfigStore
from agent_platform.mcp.manager import MCPManager
from agent_platform.ui import create_app


def main():
    print("\nMCP Agent Platform starting...\n")

    config_store = MCPConfigStore()
    if not config_store.exists():
        print("Creating default mcp_config.json from presets...")
        config_store.reset_to_defaults()

    manager = MCPManager(config_store)
    status = manager.connect()
    from agent_platform.tools.registry import get_all_tools

    all_tools = get_all_tools(manager)
    print(f"MCP: {status.server_count} servers, {status.tool_count} MCP tools")
    print(f"Built-in tools: {len(all_tools) - status.tool_count} (total {len(all_tools)})")
    if status.errors:
        for err in status.errors:
            print(f"  warning: {err}")

    agent = ToolCallingAgent()
    demo = create_app(manager=manager, agent=agent, config_store=config_store)

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
