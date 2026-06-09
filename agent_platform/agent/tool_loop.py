"""Minimal LangChain tool-calling agent loop."""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_platform.config import MAX_ITERATIONS
from agent_platform.llm.provider import get_llm, get_llm_type, handle_llm_error

SYSTEM_PROMPT = """You are a helpful AI assistant with access to tools.

Guidelines:
- For current events, news, or general facts you are unsure about, use search_web.
- For project files on disk, use filesystem MCP tools (read_text_file, write_file,
  edit_file, list_directory, search_files, create_directory).
- When modifying existing files, prefer edit_file; use write_file only for new files
  or full rewrites.
- For GitHub repositories (files, branches, issues, PRs, commits), use GitHub MCP tools
  (e.g. get_file_contents, list_branches, issue_read, pull_request_read, search_repositories).
  Always provide owner and repo when calling GitHub tools.
- For public repo documentation summaries only, DeepWiki tools (ask_question, read_wiki_*) may be used.
- Answer directly when you already know the answer confidently.
- Always use the provided tool-calling API; do not write pseudo function tags in plain text.
- Be concise and summarize tool results clearly for the user."""

_MALFORMED_TOOL_RE = re.compile(
    r"<function\s*=\s*(\w+)\s*(\{.*?\})\s*(?:/>|></function>|>)",
    re.DOTALL,
)


class ToolCallingAgent:
    def __init__(self, max_iterations: int | None = None):
        self.max_iterations = max_iterations or MAX_ITERATIONS
        self._llm = None

    @property
    def llm_type(self) -> str:
        return get_llm_type()

    def _get_llm_with_tools(self, tools: list[Any], force_refresh: bool = False):
        if self._llm is None or force_refresh:
            self._llm = get_llm()
        if tools:
            return self._llm.bind_tools(tools)
        return self._llm

    def _invoke_llm(self, llm, messages: list, tools: list[Any]):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            fallback = handle_llm_error(exc)
            if fallback is None:
                raise
            self._llm = fallback
            llm = self._get_llm_with_tools(tools, force_refresh=True)
            return llm.invoke(messages)

    def _history_to_messages(self, history: list) -> list:
        messages = []
        for item in history or []:
            if isinstance(item, dict):
                role = item.get("role", "")
                content = item.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                user_msg, assistant_msg = item
                if user_msg:
                    messages.append(HumanMessage(content=str(user_msg)))
                if assistant_msg:
                    messages.append(AIMessage(content=str(assistant_msg)))
        return messages

    @staticmethod
    def _invoke_tool_sync(tool: Any, args: dict) -> Any:
        """Invoke LangChain tool; MCP adapters are async-only and need ainvoke."""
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

    @staticmethod
    def _parse_malformed_tool_calls(content: str) -> list[dict]:
        """Recover tool calls when a model emits legacy <function=...> text."""
        calls = []
        for match in _MALFORMED_TOOL_RE.finditer(content or ""):
            name = match.group(1)
            raw_args = match.group(2)
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                continue
            calls.append({"name": name, "args": args, "id": name})
        return calls

    def _extract_tool_calls(self, response: AIMessage) -> list[dict]:
        tool_calls = getattr(response, "tool_calls", None) or []
        if tool_calls:
            return tool_calls
        content = response.content or ""
        if isinstance(content, list):
            content = " ".join(str(part) for part in content)
        return self._parse_malformed_tool_calls(str(content))

    def stream(
        self,
        message: str,
        history: list,
        tools: list[Any],
    ) -> Iterator[str]:
        if not message or not message.strip():
            yield "Please enter a message."
            return

        tool_map = {getattr(t, "name", str(i)): t for i, t in enumerate(tools)}
        self._last_tools = tools
        llm = self._get_llm_with_tools(tools)

        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        messages.extend(self._history_to_messages(history))
        messages.append(HumanMessage(content=message.strip()))

        for step in range(self.max_iterations):
            try:
                response = self._invoke_llm(llm, messages, tools)
                llm = self._get_llm_with_tools(tools)
            except Exception as exc:
                yield f"Error: {exc}"
                return

            if not isinstance(response, AIMessage):
                response = AIMessage(content=str(response))

            tool_calls = self._extract_tool_calls(response)
            if not tool_calls:
                final = response.content or ""
                if isinstance(final, list):
                    final = " ".join(str(part) for part in final)
                yield final
                return

            messages.append(response)
            for call in tool_calls:
                name = call.get("name", "")
                args = call.get("args", {})
                call_id = call.get("id", name)

                yield "..."

                tool = tool_map.get(name)
                if tool is None:
                    result = f"Error: unknown tool '{name}'"
                else:
                    try:
                        result = self._invoke_tool_sync(tool, args)
                    except Exception as exc:
                        result = f"Error running {name}: {exc}"

                messages.append(
                    ToolMessage(content=str(result), tool_call_id=call_id, name=name)
                )

        yield "(Max iterations reached)"
