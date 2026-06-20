# start
"""Minimal LangChain tool-calling agent loop (harness-integrated)."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from agent_platform.config import MAX_ITERATIONS, OLLAMA_MODEL
from agent_platform.harness.loop_helpers import (
    build_messages,
    check_policy,
    extract_tool_calls,
    invoke_llm,
    invoke_tool_sync,
)
from agent_platform.harness.tool_parser import recover_tool_calls_from_text
from agent_platform.harness.tool_formatting import (
    blocked_edit_reason,
    format_tool_args,
    format_tool_message,
    normalize_tool_args,
    post_process_tool_result,
    preview_tool_result,
)
from agent_platform.harness.types import HarnessRunContext
from agent_platform.llm.provider import get_agent_llm, get_llm_type


class ToolCallingAgent:
    def __init__(self, max_iterations: int | None = None):
        self.max_iterations = max_iterations or MAX_ITERATIONS
        self._llm = None

    @property
    def llm_type(self) -> str:
        llm_type = get_llm_type()
        if llm_type == "ollama":
            return f"ollama ({OLLAMA_MODEL})"
        return llm_type

    def _get_llm_with_tools(self, tools: list[Any], force_refresh: bool = False):
        if self._llm is None or force_refresh:
            self._llm = get_agent_llm()
        return self._llm.bind_tools(tools) if tools else self._llm

    def stream(
        self,
        message: str,
        history: list,
        tools: list[Any],
        *,
        harness_ctx: HarnessRunContext | None = None,
    ) -> Iterator[str]:
        if not message or not message.strip():
            yield "Please enter a message."
            return

        tool_map = {getattr(t, "name", str(i)): t for i, t in enumerate(tools)}
        llm = self._get_llm_with_tools(tools)
        messages = build_messages(message, history, harness_ctx)
        status_lines: list[str] = []
        tool_ctx: dict[str, Any] = {"last_reads": {}, "edit_failures": 0}

        for step in range(self.max_iterations):
            if harness_ctx:
                harness_ctx.trace.log_llm_invoke(step)
            try:
                response = invoke_llm(self, llm, messages, tools, harness_ctx)
                llm = self._get_llm_with_tools(tools)
            except Exception as exc:
                yield f"Error: {exc}"
                return

            if not isinstance(response, AIMessage):
                response = AIMessage(content=str(response))

            tool_calls = extract_tool_calls(response, harness_ctx)
            if not tool_calls:
                final = response.content or ""
                if isinstance(final, list):
                    final = " ".join(str(part) for part in final)
                final = str(final).strip()
                recovered = recover_tool_calls_from_text(final)
                if recovered:
                    tool_calls = recovered
                    if harness_ctx:
                        harness_ctx.trace.log_malformed_tool_call(final[:500])
                else:
                    yield (
                        "\n".join(status_lines) + ("\n\n" + final if final else "")
                        if status_lines
                        else (final or "(No response)")
                    )
                    return

            messages.append(response)
            for call in tool_calls:
                name = call.get("name", "")
                args = normalize_tool_args(name, call.get("args", {}), user_message=message)
                call_id = call.get("id", name)
                status_lines.append(f"🔧 {name}({format_tool_args(args)})")
                yield "\n".join(status_lines)

                if harness_ctx:
                    harness_ctx.trace.log_tool_call(name, args)

                decision = check_policy(name, args, harness_ctx)
                if decision and not decision.allowed:
                    result = decision.blocked_message
                else:
                    from agent_platform.harness.hooks import run_hooks

                    run_hooks("before_tool", tool_ctx, name, args)
                    tool = tool_map.get(name)
                    if tool is None:
                        result = f"Error: unknown tool '{name}'"
                    elif name == "edit_file" and (blocked := blocked_edit_reason(message, args, tool_ctx)):
                        result = blocked
                    else:
                        try:
                            result = invoke_tool_sync(tool, args)
                        except Exception as exc:
                            result = f"Error running {name}: {exc}"

                result = post_process_tool_result(name, args, result, tool_ctx=tool_ctx)
                run_hooks("after_tool", tool_ctx, name, result)
                if harness_ctx:
                    ft = harness_ctx.trace.classify_tool_error(name, str(result))
                    if ft:
                        harness_ctx.trace.log(
                            "tool_error", {"name": name, "result": str(result)[:300]}, failure_type=ft
                        )

                llm_result = format_tool_message(name, args, result, ctx=tool_ctx, user_message=message)
                status_lines.append(f"   → {preview_tool_result(llm_result)}")
                yield "\n".join(status_lines)
                if harness_ctx:
                    harness_ctx.trace.log_tool_result(name, llm_result)
                messages.append(ToolMessage(content=llm_result, tool_call_id=call_id, name=name))

        suffix = ""
        if harness_ctx and harness_ctx.context_manager and harness_ctx.artifacts_dir:
            from agent_platform.harness.progress import ProgressManager

            suffix = harness_ctx.context_manager.max_iterations_notice(
                ProgressManager(), harness_ctx.artifacts_dir.parent
            )
        yield ("\n".join(status_lines) if status_lines else "(Max iterations reached)") + suffix
