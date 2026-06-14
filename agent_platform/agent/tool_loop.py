"""Minimal LangChain tool-calling agent loop."""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_platform.config import MAX_ITERATIONS, PROJECT_ROOT, OLLAMA_MODEL
from agent_platform.llm.provider import get_agent_llm, get_llm_type, handle_llm_error
from agent_platform.tools.file_edit import (
    platform_edit_file_fallback,
    read_project_text,
    verification_checks_for_tool,
    verify_file_content,
)
from agent_platform.tools.registry import is_local_file_intent

SYSTEM_PROMPT = """You are a helpful AI assistant with access to tools.

Guidelines:
- For current events, news, or general facts you are unsure about, use search_web.
- For project files on disk, use read_text_file to read, then:
  * append_lines to add lines at end of a file (comments, trailing code)
  * patch_file to replace exact text (platform-applied, preferred for edits)
  * write_file only for new files or full rewrites
- Do NOT use MCP edit_file; use patch_file or append_lines instead.
- For GitHub repositories (files, branches, issues, PRs, commits), use GitHub MCP tools
  (e.g. get_file_contents, list_branches, issue_read, pull_request_read, search_repositories).
  Always provide owner and repo when calling GitHub tools.
- For public repo documentation summaries only, DeepWiki tools (ask_question, read_wiki_*) may be used.
- Answer directly when you already know the answer confidently.
- Always use the provided tool-calling API; do not write pseudo function tags in plain text.
- Be concise and summarize tool results clearly for the user."""

FILE_EDIT_PROMPT = """CRITICAL — local file edit task:
- Project root: {project_root}
- Step 1: read_text_file with the full absolute path.
- Step 2: if the requested change already exists, tell the user and STOP.
- Step 3: apply the change with the right tool:
  * append_lines — add comment(s) or line(s) at end of file
  * patch_file — replace a specific old_text snippet copied from the read output
  * write_file — new files only
- For patch_file, copy old_text exactly from the read output (indentation matters).
- Tools auto-verify disk writes. Only say "done" after a tool returns "verified".
- Never paste code in chat instead of calling tools.
- Example path: {project_root}/agent_platform/agent/tool_loop.py"""

_MALFORMED_TOOL_RE = re.compile(
    r"<function\s*=\s*(\w+)\s*(\{.*?\})\s*(?:/>|></function>|>)",
    re.DOTALL,
)
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _find_json_objects(text: str) -> list[str]:
    """Extract top-level JSON object substrings using balanced braces."""
    objects: list[str] = []
    i = 0
    while i < len(text):
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        start = i
        for j in range(i, len(text)):
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    objects.append(text[start : j + 1])
                    i = j + 1
                    break
        else:
            i += 1
    return objects


_PREVIEW_INTENT_RE = re.compile(r"preview|預覽|dry\s*run", re.IGNORECASE)
_CLEAR_BUTTON_RE = re.compile(
    r"清除|clear\s*(chat|conversation|對話|聊天)?\s*(按鈕|button)?",
    re.IGNORECASE,
)
_CLEAR_BTN_IN_FILE_RE = re.compile(
    r'clear_btn\s*=\s*gr\.Button\(\s*["\']Clear["\']\s*\)',
    re.IGNORECASE,
)


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return None


def _normalize_tool_args(name: str, args: dict, *, user_message: str = "") -> dict:
    """Coerce common model mistakes before invoking MCP tools."""
    normalized = dict(args or {})
    if name == "edit_file":
        if isinstance(normalized.get("edits"), str):
            try:
                normalized["edits"] = json.loads(normalized["edits"])
            except json.JSONDecodeError:
                pass
        dry_run = _as_bool(normalized.get("dryRun"))
        if dry_run is None and "dryRun" in normalized:
            normalized.pop("dryRun", None)
        elif not _PREVIEW_INTENT_RE.search(user_message or ""):
            normalized["dryRun"] = False
        elif dry_run is not None:
            normalized["dryRun"] = dry_run
    return normalized


def _extract_text_from_tool_result(result: Any) -> str:
    """Flatten MCP/LangChain tool output to plain text for the LLM."""
    if isinstance(result, list):
        parts: list[str] = []
        for item in result:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(parts)

    if isinstance(result, str):
        stripped = result.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return result
            return _extract_text_from_tool_result(parsed)
        return result

    if isinstance(result, dict):
        if result.get("type") == "text":
            return str(result.get("text", ""))
        return json.dumps(result, ensure_ascii=False)

    return str(result)


def _redundant_edit_notice(user_message: str, file_content: str) -> str | None:
    """Return a stop notice when the requested UI change already exists."""
    if _CLEAR_BUTTON_RE.search(user_message or "") and _CLEAR_BTN_IN_FILE_RE.search(
        file_content
    ):
        return (
            "ALREADY EXISTS: clear_btn = gr.Button(\"Clear\") is already in this file. "
            "Do NOT call edit_file or write_file. Tell the user the Clear button is present."
        )
    return None


def _blocked_edit_reason(user_message: str, args: dict, ctx: dict[str, Any]) -> str | None:
    path = str(args.get("path", ""))
    content = ctx.get("last_reads", {}).get(path, "")
    if not content:
        return None
    return _redundant_edit_notice(user_message, content)


def _format_tool_message(
    tool_name: str,
    args: dict,
    result: Any,
    *,
    ctx: dict[str, Any],
    user_message: str = "",
) -> str:
    """Build LLM-facing tool output with file-edit hints."""
    text = _extract_text_from_tool_result(result).strip()
    is_error = text.startswith("Error") or "Could not find exact match" in text

    if tool_name in {"read_text_file", "read_file"} and not is_error:
        path = str(args.get("path", ""))
        if path:
            ctx["last_reads"][path] = text
        notice = _redundant_edit_notice(user_message, text)
        body = (
            f"FILE: {path}\n"
            f"--- BEGIN FILE CONTENT ---\n{text}\n--- END FILE CONTENT ---\n"
            "Use this exact text when choosing oldText for edit_file."
        )
        if notice:
            return f"{notice}\n\n{body}"
        return body

    if tool_name in {"patch_file", "append_lines"} and not is_error:
        path = str(args.get("path", ""))
        if path and "verified" in text:
            try:
                content, _ = read_project_text(path)
                ctx["last_reads"][path] = content
            except (OSError, ValueError):
                pass

    if tool_name == "edit_file" and is_error:
        ctx["edit_failures"] = int(ctx.get("edit_failures", 0)) + 1
        hint = (
            f"{text}\n\n"
            "HINT: use patch_file or append_lines instead of edit_file."
        )
        return hint

    return text


def _format_tool_args(args: dict) -> str:
    if not args:
        return ""
    parts = []
    for key, value in args.items():
        text = str(value)
        if len(text) > 80:
            text = text[:77] + "..."
        parts.append(f"{key}={text!r}")
    return ", ".join(parts)


_WRITE_TOOL_NAMES = frozenset(
    {"patch_file", "append_lines", "write_file", "edit_file"}
)


def _is_edit_file_failure(result: Any) -> bool:
    text = str(result)
    return "Could not find exact match" in text or text.startswith("Error running edit_file")


def _post_process_tool_result(
    tool_name: str,
    args: dict,
    result: Any,
    *,
    tool_ctx: dict[str, Any],
) -> str:
    text = _extract_text_from_tool_result(result).strip()

    if tool_name == "edit_file" and _is_edit_file_failure(text):
        path = str(args.get("path", ""))
        edits = args.get("edits") or []
        if path and edits:
            text = platform_edit_file_fallback(path, edits)

    path = str(args.get("path", ""))
    if tool_name in _WRITE_TOOL_NAMES and path and not text.startswith("Error"):
        if "verified" in text or "OK: wrote" in text or "Platform fallback succeeded" in text:
            try:
                content, _ = read_project_text(path)
                tool_ctx["last_reads"][path] = content
            except (OSError, ValueError):
                pass
        elif tool_name == "write_file" and args.get("content") is not None:
            checks = verification_checks_for_tool(tool_name, args)
            if checks["must_contain"]:
                ok, verify_msg = verify_file_content(
                    path,
                    must_contain=checks["must_contain"],
                )
                text = f"{text}\n{verify_msg}" if ok else f"{text}\n{verify_msg}"

    return text


def _preview_tool_result(result: Any, max_len: int = 300) -> str:
    text = str(result).strip().replace("\n", " ")
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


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
        if tools:
            return self._llm.bind_tools(tools)
        return self._llm

    def _invoke_llm(self, llm, messages: list, tools: list[Any]):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            fallback = handle_llm_error(exc, allow_mlx=False)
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
    def _normalize_tool_call(name: str, args: Any, call_id: str | None = None) -> dict:
        if not isinstance(args, dict):
            args = {}
        tool_id = call_id or name
        return {"name": name, "args": args, "id": tool_id}

    @classmethod
    def _tool_call_from_json_obj(cls, obj: dict) -> dict | None:
        name = obj.get("name") or obj.get("tool")
        if not name or not isinstance(name, str):
            return None
        args = obj.get("arguments")
        if args is None:
            args = obj.get("parameters")
        if args is None:
            args = obj.get("args")
        if args is None:
            args = obj.get("input")
        return cls._normalize_tool_call(name, args or {}, obj.get("id"))

    @classmethod
    def _parse_json_tool_calls(cls, content: str) -> list[dict]:
        """Recover tool calls when a model emits JSON in plain text (e.g. Qwen via Ollama)."""
        text = _JSON_FENCE_RE.sub("", (content or "").strip())
        if not text:
            return []

        calls: list[dict] = []
        seen: set[str] = set()

        def add_call(call: dict | None) -> None:
            if not call:
                return
            key = json.dumps(call, sort_keys=True, default=str)
            if key in seen:
                return
            seen.add(key)
            calls.append(call)

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None

        if isinstance(parsed, dict):
            add_call(cls._tool_call_from_json_obj(parsed))
        elif isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    add_call(cls._tool_call_from_json_obj(item))

        if calls:
            return calls

        for blob in _find_json_objects(text):
            try:
                obj = json.loads(blob)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                add_call(cls._tool_call_from_json_obj(obj))

        return calls

    @classmethod
    def _parse_malformed_tool_calls(cls, content: str) -> list[dict]:
        """Recover tool calls from legacy <function=...> text or JSON blobs."""
        json_calls = cls._parse_json_tool_calls(content)
        if json_calls:
            return json_calls

        calls = []
        for match in _MALFORMED_TOOL_RE.finditer(content or ""):
            name = match.group(1)
            raw_args = match.group(2)
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                continue
            calls.append(cls._normalize_tool_call(name, args))
        return calls

    def _extract_tool_calls(self, response: AIMessage) -> list[dict]:
        tool_calls = getattr(response, "tool_calls", None) or []
        if tool_calls:
            return tool_calls
        content = response.content or ""
        if isinstance(content, list):
            content = " ".join(str(part) for part in content)
        return self._parse_malformed_tool_calls(str(content))

    def _build_messages(self, message: str, history: list) -> list:
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        if is_local_file_intent(message):
            messages.append(
                SystemMessage(
                    content=FILE_EDIT_PROMPT.format(project_root=PROJECT_ROOT.resolve())
                )
            )
        messages.extend(self._history_to_messages(history))
        messages.append(HumanMessage(content=message.strip()))
        return messages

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
        messages = self._build_messages(message, history)
        status_lines: list[str] = []
        tool_ctx: dict[str, Any] = {"last_reads": {}, "edit_failures": 0}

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
                final = str(final).strip()
                if status_lines:
                    yield "\n".join(status_lines) + ("\n\n" + final if final else "")
                else:
                    yield final or "(No response)"
                return

            messages.append(response)
            for call in tool_calls:
                name = call.get("name", "")
                args = _normalize_tool_args(
                    name, call.get("args", {}), user_message=message
                )
                call_id = call.get("id", name)

                status_lines.append(f"🔧 {name}({_format_tool_args(args)})")
                yield "\n".join(status_lines)

                tool = tool_map.get(name)
                if tool is None:
                    result = f"Error: unknown tool '{name}'"
                elif name == "edit_file" and (
                    blocked := _blocked_edit_reason(message, args, tool_ctx)
                ):
                    result = blocked
                else:
                    try:
                        result = self._invoke_tool_sync(tool, args)
                    except Exception as exc:
                        result = f"Error running {name}: {exc}"

                result = _post_process_tool_result(
                    name, args, result, tool_ctx=tool_ctx
                )
                llm_result = _format_tool_message(
                    name, args, result, ctx=tool_ctx, user_message=message
                )
                status_lines.append(f"   → {_preview_tool_result(llm_result)}")
                yield "\n".join(status_lines)

                messages.append(
                    ToolMessage(content=llm_result, tool_call_id=call_id, name=name)
                )

        yield "\n".join(status_lines) + "\n\n(Max iterations reached)"
