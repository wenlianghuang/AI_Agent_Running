"""Recover tool calls from malformed model output."""
from __future__ import annotations

import json
import re

_MALFORMED_TOOL_RE = re.compile(
    r"<function\s*=\s*(\w+)\s*(\{.*?\})\s*(?:/>|></function>|>)",
    re.DOTALL,
)
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def find_json_objects(text: str) -> list[str]:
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


def normalize_tool_call(name: str, args: object, call_id: str | None = None) -> dict:
    if not isinstance(args, dict):
        args = {}
    tool_id = call_id or name
    return {"name": name, "args": args, "id": tool_id}


def tool_call_from_json_obj(obj: dict) -> dict | None:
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
    return normalize_tool_call(name, args or {}, obj.get("id"))


def parse_json_tool_calls(content: str) -> list[dict]:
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
        add_call(tool_call_from_json_obj(parsed))
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                add_call(tool_call_from_json_obj(item))

    if calls:
        return calls

    for blob in find_json_objects(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            add_call(tool_call_from_json_obj(obj))

    return calls


def parse_malformed_tool_calls(content: str) -> list[dict]:
    json_calls = parse_json_tool_calls(content)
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
        calls.append(normalize_tool_call(name, args))
    return calls


def recover_tool_calls_from_text(text: str) -> list[dict]:
    """Try harder to find tool calls embedded in assistant prose or status output."""
    if not text or not str(text).strip():
        return []

    content = str(text).strip()
    candidates = [content, content.split("\n\n")[-1].strip()]
    for line in reversed(content.splitlines()):
        line = line.strip()
        if line.startswith("{") and '"name"' in line:
            candidates.append(line)

    seen: set[str] = set()
    for candidate in candidates:
        if not candidate:
            continue
        for parser in (parse_malformed_tool_calls,):
            calls = parser(candidate)
            for call in calls:
                key = json.dumps(call, sort_keys=True, default=str)
                if key not in seen:
                    seen.add(key)
                    return [call]

    for blob in reversed(find_json_objects(content)):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            call = tool_call_from_json_obj(obj)
            if call:
                return [call]
    return []
