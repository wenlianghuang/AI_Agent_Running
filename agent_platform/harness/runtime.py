"""Harness runtime orchestrator: session, policy, trace, verify, context."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from agent_platform.agent.tool_loop import ToolCallingAgent
from agent_platform.config import USE_HARNESS
from agent_platform.harness.context import ContextManager
from agent_platform.harness.evaluator import TaskEvaluator
from agent_platform.harness.hooks import run_hooks
from agent_platform.harness.policy import PolicyEngine
from agent_platform.harness.progress import ProgressManager
from agent_platform.harness.session import Session, SessionStore
from agent_platform.harness.trace import TraceLogger
from agent_platform.harness.verifier import VerifierRegistry
from agent_platform.harness.types import HarnessRunContext
from agent_platform.mcp.manager import MCPManager


class HarnessRuntime:
    def __init__(
        self,
        agent: ToolCallingAgent,
        mcp_manager: MCPManager,
        session_store: SessionStore | None = None,
        progress_manager: ProgressManager | None = None,
    ):
        self.agent = agent
        self.mcp_manager = mcp_manager
        self.session_store = session_store or SessionStore()
        self.progress_manager = progress_manager or ProgressManager()
        self.context_manager = ContextManager()
        self.evaluator = TaskEvaluator(VerifierRegistry())

    def create_session(self, *, mode: str = "agent", goal_summary: str = "") -> Session:
        return self.session_store.create(mode=mode, goal_summary=goal_summary)

    def list_session_labels(self) -> list[tuple[str, str]]:
        return [
            (self.session_store.session_label(meta), meta.id)
            for meta in self.session_store.list_sessions()
        ]

    def load_session(self, session_id: str) -> Session | None:
        return self.session_store.load(session_id)

    def get_chat_history(self, session_id: str) -> list[dict[str, str]]:
        session = self.session_store.load(session_id)
        return session.messages if session else []

    def get_trace_text(self, session_id: str, limit: int = 50) -> str:
        session = self.session_store.load(session_id)
        if not session:
            return "（session 不存在）"
        trace = TraceLogger(session.dir, session_id)
        return trace.format_for_ui(limit=limit)

    def get_progress_text(self, session_id: str) -> str:
        session = self.session_store.load(session_id)
        if not session:
            return ""
        return self.progress_manager.read(session.dir)

    def stream(
        self,
        session_id: str,
        message: str,
        *,
        mode: str | None = None,
    ) -> Iterator[str]:
        if not USE_HARNESS:
            yield from self._legacy_stream(message)
            return

        session = self.session_store.load(session_id)
        if not session:
            yield "Error: session not found."
            return

        if not message or not message.strip():
            yield "Please enter a message."
            return

        effective_mode = mode or session.meta.mode
        if mode and mode != session.meta.mode:
            updated = self.session_store.update_meta(session_id, mode=mode)
            if updated:
                session.meta = updated

        session_dir = session.dir
        history = session.messages

        if not session.meta.goal_summary:
            self.session_store.update_meta(session_id, goal_summary=message[:80])
            self.progress_manager.init_from_goal(session_dir, message[:200])

        progress = self.progress_manager.read(session_dir)
        policy = PolicyEngine(mode=effective_mode)
        trace = TraceLogger(session_dir, session_id)
        harness_ctx = HarnessRunContext(
            policy=policy,
            trace=trace,
            progress=progress,
            artifacts_dir=session_dir / "artifacts",
            context_manager=self.context_manager,
            session_id=session_id,
        )

        tools = policy.select_tools(message, self.mcp_manager)
        trace.log("session_turn", {"message_preview": message[:100], "mode": effective_mode, "tools": len(tools)})

        partial = ""
        for chunk in self.agent.stream(message, history, tools, harness_ctx=harness_ctx):
            partial = chunk
            yield chunk

        if partial:
            self.session_store.append_message(session_id, "user", message)
            self.session_store.append_message(session_id, "assistant", partial)

        self._run_post_turn_verification(session_id, session_dir, message, partial, trace)

    def _run_post_turn_verification(
        self,
        session_id: str,
        session_dir: Path,
        message: str,
        agent_output: str,
        trace: TraceLogger,
    ) -> None:
        task = self.progress_manager.read_task(session_dir)
        if not task.get("verify"):
            inferred = VerifierRegistry().infer_verify_specs_from_message(message)
            if inferred:
                task["verify"] = inferred
                task["goal"] = task.get("goal") or message[:200]
                self.progress_manager.write_task(session_dir, task)

        if not task.get("verify"):
            return

        result = self.evaluator.evaluate(task, agent_claimed_done=True)
        trace.log_verify(result.complete, result.verify_details)

        if not result.complete:
            for hint in run_hooks("on_verify_fail", {}, result.message):
                if hint:
                    trace.log("verify_hint", {"hint": hint})

    def _legacy_stream(self, message: str) -> Iterator[str]:
        from agent_platform.tools.registry import get_tools_for_agent

        tools = get_tools_for_agent(message, self.mcp_manager)
        yield from self.agent.stream(message, [], tools)

    def status_line(
        self,
        session_id: str | None,
        active_tool_count: int | None = None,
        mode: str = "agent",
    ) -> str:
        status = self.mcp_manager.get_status()
        from agent_platform.tools.registry import get_all_tools

        total_tools = len(get_all_tools(self.mcp_manager))
        active = active_tool_count if active_tool_count is not None else total_tools
        session_part = f"Session: {session_id[:8]}..." if session_id else "Session: none"
        return (
            f"LLM: {self.agent.llm_type} | Mode: {mode} | "
            f"Tools: {active}/{total_tools} | "
            f"MCP: {', '.join(status.servers) or 'none'} | {session_part}"
        )
