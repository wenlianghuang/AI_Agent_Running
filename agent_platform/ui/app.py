"""Main Gradio application."""
import gradio as gr

from agent_platform.agent.tool_loop import ToolCallingAgent
from agent_platform.mcp.config_store import MCPConfigStore
from agent_platform.mcp.manager import MCPManager
from agent_platform.ui.agent_chat import create_agent_chat_tab
from agent_platform.ui.mcp_settings import create_mcp_settings_tab


def create_app(
    manager: MCPManager | None = None,
    agent: ToolCallingAgent | None = None,
    config_store: MCPConfigStore | None = None,
) -> gr.Blocks:
    manager = manager or MCPManager()
    config_store = config_store or MCPConfigStore()
    agent = agent or ToolCallingAgent()

    if not manager.tools:
        manager.connect()

    with gr.Blocks(title="MCP Agent Platform") as demo:
        gr.Markdown(
            """
            # MCP Agent Platform
            Configure MCP servers and chat with a tool-calling agent.
            """
        )

        with gr.Tabs():
            with gr.Tab("Agent Chat"):
                create_agent_chat_tab(manager, agent)
            with gr.Tab("MCP Settings"):
                create_mcp_settings_tab(manager, config_store)

    return demo
