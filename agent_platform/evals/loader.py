"""Eval case loader."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

EVALS_DIR = Path(__file__).resolve().parent.parent.parent / "evals" / "cases"


def load_cases(cases_dir: Path | None = None) -> list[dict[str, Any]]:
    root = cases_dir or EVALS_DIR
    cases: list[dict[str, Any]] = []
    if not root.exists():
        return cases
    paths = sorted(root.glob("*.yaml")) + sorted(root.glob("*.yml")) + sorted(root.glob("*.json"))
    for path in paths:
        cases.append(load_case(path))
    return cases


def load_case(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
    else:
        data = _parse_yaml(text)
    data["id"] = data.get("id", path.stem)
    data["_path"] = str(path)
    return data


def _parse_yaml(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    return _parse_block(lines, 0, 0)[0]


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _parse_block(lines: list[str], start: int, base_indent: int) -> tuple[Any, int]:
    result: dict[str, Any] = {}
    i = start
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        ind = _indent(line)
        if ind < base_indent:
            break
        if stripped.startswith("- "):
            break
        if ":" not in line:
            i += 1
            continue
        key, _, rest = line.strip().partition(":")
        key = key.strip()
        rest = rest.strip()
        if not rest:
            i += 1
            if i < len(lines) and lines[i].strip().startswith("- "):
                items, i = _parse_list(lines, i, ind + 2)
                result[key] = items
            elif i < len(lines) and _indent(lines[i]) > ind:
                nested, i = _parse_block(lines, i, ind + 2)
                result[key] = nested
            else:
                result[key] = []
        else:
            result[key] = _coerce_scalar(_strip_quotes(rest))
            i += 1
    return result, i


def _parse_list(lines: list[str], start: int, base_indent: int) -> tuple[list[Any], int]:
    items: list[Any] = []
    i = start
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if not stripped.startswith("- "):
            break
        ind = _indent(line)
        if ind < base_indent - 2:
            break
        content = stripped[2:].strip()
        if content.startswith("{") and content.endswith("}"):
            items.append(_parse_inline_dict(content))
            i += 1
            continue
        if ":" in content:
            item_dict: dict[str, Any] = {}
            key, _, val = content.partition(":")
            item_dict[key.strip()] = _coerce_scalar(_strip_quotes(val.strip()))
            i += 1
            while i < len(lines):
                next_line = lines[i]
                next_stripped = next_line.strip()
                if not next_stripped or next_stripped.startswith("#"):
                    i += 1
                    continue
                if next_stripped.startswith("- ") or _indent(next_line) <= ind:
                    break
                if ":" in next_line:
                    k, _, v = next_line.strip().partition(":")
                    item_dict[k.strip()] = _coerce_scalar(_strip_quotes(v.strip()))
                i += 1
            items.append(item_dict)
            continue
        items.append(_coerce_scalar(_strip_quotes(content)))
        i += 1
    return items, i


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _coerce_scalar(value: str) -> Any:
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    return value


def _parse_inline_dict(text: str) -> dict[str, Any]:
    inner = text.strip("{} ")
    result: dict[str, Any] = {}
    for part in inner.split(","):
        if ":" not in part:
            continue
        k, _, v = part.partition(":")
        result[k.strip()] = _coerce_scalar(_strip_quotes(v.strip()))
    return result
