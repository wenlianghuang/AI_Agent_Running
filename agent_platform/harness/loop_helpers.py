"""Agent loop helpers extracted from tool_loop."""
from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import AIMessage

from agent_platform.harness.context import ContextManager
from agent_platform.harness.hooks import run_hooks
from agent_platform.harness.policy import PolicyDecision
from agent_platform.harness.tool_parser import parse_malformed_tool_calls, recover_tool_calls_from_text
from agent_platform.harness.types import HarnessRunContext
from agent_platform.llm.provider import handle_llm_error


def invoke_llm(agent, llm, messages: list, tools: list[Any], harness_ctx: HarnessRunContext | None):
    try:
        return llm.invoke(messages)
    except Exception as exc:
        if harness_ctx:
            harness_ctx.trace.log_llm_error(str(exc))
        fallback = handle_llm_error(exc, allow_mlx=False)
        if fallback is None:
            raise
        agent._llm = fallback
        llm = agent._get_llm_with_tools(tools, force_refresh=True)
        if harness_ctx:
            harness_ctx.trace.log_llm_fallback("cloud", "ollama")
        return llm.invoke(messages)


def invoke_tool_sync(tool: Any, args: dict) -> Any:
    try:
        return tool.invoke(args)
    except Exception as exc:
        if "sync invocation" not in str(exc).lower():
            raise
    if not hasattr(tool, "ainvoke"):
        raise RuntimeError(
            f"Tool {getattr(tool, 'name', '?')} does not support sync or async invoke"
        )
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(tool.ainvoke(args))
    finally:
        loop.close()


def extract_tool_calls(response: AIMessage, harness_ctx: HarnessRunContext | None) -> list[dict]:
    tool_calls = getattr(response, "tool_calls", None) or []
    if tool_calls:
        return tool_calls
    content = response.content or ""
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", part)))
            else:
                parts.append(str(part))
        content = " ".join(parts)
    text = str(content)
    parsed = recover_tool_calls_from_text(text)
    if not parsed:
        parsed = parse_malformed_tool_calls(text)
    if parsed and harness_ctx:
        harness_ctx.trace.log_malformed_tool_call(text[:500])
    return parsed


def build_messages(message: str, history: list, harness_ctx: HarnessRunContext | None) -> list:
    if harness_ctx and harness_ctx.context_manager:
        return harness_ctx.context_manager.build_messages(
            message,
            history,
            progress=harness_ctx.progress,
            artifacts_dir=harness_ctx.artifacts_dir,
        )
    return ContextManager().build_messages(message, history)


def check_policy(name: str, args: dict, harness_ctx: HarnessRunContext | None) -> PolicyDecision | None:
    if not harness_ctx:
        return None
    decision = harness_ctx.policy.check(name, args)
    if not decision.allowed:
        harness_ctx.trace.log_policy_block(name, decision.reason)
        run_hooks("on_policy_block", name, decision.reason)
    return decision
