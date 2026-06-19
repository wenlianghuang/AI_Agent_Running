"""Gradio Agent Chat tab with harness session management."""
from __future__ import annotations

from collections.abc import Iterator

import gradio as gr

from agent_platform.agent.tool_loop import ToolCallingAgent
from agent_platform.harness.policy import PolicyEngine
from agent_platform.harness.runtime import HarnessRuntime
from agent_platform.mcp.manager import MCPManager


def _session_choices(runtime: HarnessRuntime) -> list[tuple[str, str]]:
    choices = runtime.list_session_labels()
    if not choices:
        return [("（無 session — 點 New Session）", "")]
    return choices


def create_agent_chat_tab(manager: MCPManager, agent: ToolCallingAgent) -> None:
    runtime = HarnessRuntime(agent, manager)

    with gr.Row():
        session_dropdown = gr.Dropdown(
            label="Session",
            choices=_session_choices(runtime),
            value="",
            interactive=True,
            scale=3,
        )
        new_session_btn = gr.Button("New Session", size="sm", scale=1)
        refresh_sessions_btn = gr.Button("Refresh", size="sm", scale=1)

    mode_radio = gr.Radio(
        choices=["agent", "ask"],
        value="agent",
        label="Mode",
        info="ask = read-only; agent = read/write",
    )

    info = gr.Textbox(
        label="Agent Status",
        value=runtime.status_line(None),
        interactive=False,
    )
    refresh_info_btn = gr.Button("Refresh Status", size="sm")

    with gr.Accordion("Progress & Trace", open=False):
        progress_box = gr.Textbox(label="Progress (progress.md)", lines=8, interactive=False)
        trace_box = gr.Textbox(label="Trace (trace.jsonl)", lines=10, interactive=False)
        refresh_trace_btn = gr.Button("Refresh Progress/Trace", size="sm")

    chatbot = gr.Chatbot(label="Agent Chat", height=420)
    msg = gr.Textbox(
        label="Message",
        placeholder="Ask the agent... (search_web + MCP tools)",
        lines=2,
    )
    with gr.Row():
        submit_btn = gr.Button("Send", variant="primary")
        clear_btn = gr.Button("Clear Chat View")

    session_state = gr.State("")

    def _ensure_session(session_id: str, mode: str) -> str:
        if session_id:
            return session_id
        session = runtime.create_session(mode=mode)
        return session.meta.id

    def on_new_session(mode: str):
        session = runtime.create_session(mode=mode)
        choices = _session_choices(runtime)
        return (
            session.meta.id,
            gr.Dropdown(choices=choices, value=session.meta.id),
            [],
            runtime.status_line(session.meta.id, mode=mode),
            "",
            "",
        )

    def on_refresh_sessions(current_id: str):
        choices = _session_choices(runtime)
        value = current_id if any(c[1] == current_id for c in choices) else (choices[0][1] if choices else "")
        return gr.Dropdown(choices=choices, value=value)

    def on_session_select(session_id: str, mode: str):
        if not session_id:
            return [], runtime.status_line(None, mode=mode), "", ""
        history = runtime.get_chat_history(session_id)
        chat = [
            {"role": item["role"], "content": item["content"]}
            for item in history
        ]
        return (
            chat,
            runtime.status_line(session_id, mode=mode),
            runtime.get_progress_text(session_id),
            runtime.get_trace_text(session_id),
        )

    def refresh_status(session_id: str, mode: str):
        return runtime.status_line(session_id or None, mode=mode)

    def refresh_progress_trace(session_id: str):
        if not session_id:
            return "", ""
        return runtime.get_progress_text(session_id), runtime.get_trace_text(session_id)

    def respond(
        user_message: str,
        history: list,
        session_id: str,
        mode: str,
    ) -> Iterator[tuple[str, list, str, str, str]]:
        history = history or []
        if not user_message or not user_message.strip():
            sid = _ensure_session(session_id, mode)
            yield sid, history, runtime.status_line(sid, mode=mode), "", ""
            return

        sid = _ensure_session(session_id, mode)
        tools_from_policy = len(
            PolicyEngine(mode=mode).select_tools(user_message, manager)
        )
        partial = ""
        for chunk in runtime.stream(sid, user_message, mode=mode):
            partial = chunk
            new_history = history + [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": chunk},
            ]
            yield (
                sid,
                new_history,
                runtime.status_line(sid, active_tool_count=tools_from_policy, mode=mode),
                runtime.get_progress_text(sid),
                runtime.get_trace_text(sid),
            )

        if not partial:
            partial = "(No response)"
        yield (
            sid,
            history + [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": partial},
            ],
            runtime.status_line(sid, active_tool_count=tools_from_policy, mode=mode),
            runtime.get_progress_text(sid),
            runtime.get_trace_text(sid),
        )

    def clear_chat_view(session_id: str, mode: str):
        return [], runtime.status_line(session_id or None, mode=mode)

    new_session_btn.click(
        on_new_session,
        inputs=[mode_radio],
        outputs=[session_state, session_dropdown, chatbot, info, progress_box, trace_box],
    )
    refresh_sessions_btn.click(
        on_refresh_sessions,
        inputs=[session_state],
        outputs=[session_dropdown],
    )
    session_dropdown.change(
        on_session_select,
        inputs=[session_dropdown, mode_radio],
        outputs=[chatbot, info, progress_box, trace_box],
    ).then(lambda x: x, inputs=[session_dropdown], outputs=[session_state])

    refresh_info_btn.click(refresh_status, inputs=[session_state, mode_radio], outputs=[info])
    refresh_trace_btn.click(
        refresh_progress_trace,
        inputs=[session_state],
        outputs=[progress_box, trace_box],
    )

    submit_btn.click(
        respond,
        inputs=[msg, chatbot, session_state, mode_radio],
        outputs=[session_state, chatbot, info, progress_box, trace_box],
    ).then(lambda: "", outputs=[msg])
    msg.submit(
        respond,
        inputs=[msg, chatbot, session_state, mode_radio],
        outputs=[session_state, chatbot, info, progress_box, trace_box],
    ).then(lambda: "", outputs=[msg])
    clear_btn.click(
        clear_chat_view,
        inputs=[session_state, mode_radio],
        outputs=[chatbot, info],
    )
