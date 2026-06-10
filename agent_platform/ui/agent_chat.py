"""Gradio Agent Chat tab."""
from __future__ import annotations

from collections.abc import Iterator

import gradio as gr

from agent_platform.agent.tool_loop import ToolCallingAgent
from agent_platform.mcp.manager import MCPManager
from agent_platform.tools.registry import get_all_tools, get_tools_for_agent

def _agent_info(
    manager: MCPManager,
    agent: ToolCallingAgent,
    active_tool_count: int | None = None,
) -> str:
    status = manager.get_status()
    total_tools = len(get_all_tools(manager))
    active = active_tool_count if active_tool_count is not None else total_tools
    return (
        f"LLM: {agent.llm_type} | "
        f"Tools: {active}/{total_tools} | "
        f"MCP servers: {', '.join(status.servers) or 'none'}"
    )

def create_agent_chat_tab(manager: MCPManager, agent: ToolCallingAgent) -> None:
    info = gr.Textbox(
        label="Agent Status",
        value=_agent_info(manager, agent),
        interactive=False,
    )
    refresh_info_btn = gr.Button("Refresh Status", size="sm")

    chatbot = gr.Chatbot(label="Agent Chat", height=480)
    msg = gr.Textbox(
        label="Message",
        placeholder="Ask the agent... (search_web + MCP tools)",
        lines=2,
    )
    with gr.Row():
        submit_btn = gr.Button("Send", variant="primary")
        clear_btn = gr.Button("Clear")

    def refresh_status():
        return _agent_info(manager, agent)

    def respond(user_message: str, history: list) -> Iterator[tuple[list, str]]:
        history = history or []
        if not user_message or not user_message.strip():
            yield history, _agent_info(manager, agent)
            return

        tools = get_tools_for_agent(user_message, manager)
        tool_count = len(tools)
        partial = ""
        for chunk in agent.stream(user_message, history, tools):
            partial = chunk
            new_history = history + [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": chunk},
            ]
            yield new_history, _agent_info(manager, agent, tool_count)

        if not partial:
            partial = "(No response)"
        yield history + [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": partial},
        ], _agent_info(manager, agent, tool_count)

    def clear_chat():
        chatbot.value = []
        info.value = _agent_info(manager, agent)

    refresh_info_btn.click(refresh_status, outputs=[info])
    submit_btn.click(respond, inputs=[msg, chatbot], outputs=[chatbot, info]).then(
        lambda: "", outputs=[msg]
    )
    msg.submit(respond, inputs=[msg, chatbot], outputs=[chatbot, info]).then(
        lambda: "", outputs=[msg]
    )
    clear_btn.click(clear_chat, outputs=[chatbot, info])