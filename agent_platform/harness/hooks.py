"""Harness hook system for tool lifecycle events."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

HookFn = Callable[..., Any]

_registry: dict[str, list[HookFn]] = {
    "before_tool": [],
    "after_tool": [],
    "on_verify_fail": [],
    "on_policy_block": [],
}


def hook(event: str) -> Callable[[HookFn], HookFn]:
    def decorator(fn: HookFn) -> HookFn:
        _registry.setdefault(event, []).append(fn)
        return fn

    return decorator


def register_hook(event: str, fn: HookFn) -> None:
    _registry.setdefault(event, []).append(fn)


def clear_hooks(event: str | None = None) -> None:
    if event is None:
        for key in _registry:
            _registry[key] = []
    else:
        _registry[event] = []


def run_hooks(event: str, *args: Any, **kwargs: Any) -> list[Any]:
    results: list[Any] = []
    for fn in _registry.get(event, []):
        results.append(fn(*args, **kwargs))
    return results


@hook("on_verify_fail")
def _default_verify_fail_hint(ctx: dict[str, Any], failure_message: str) -> str | None:
    if "does not contain" in failure_message or "pattern not found" in failure_message:
        return (
            "HINT: use prepend_lines for START-of-file changes, "
            "append_lines for end-of-file, or patch_file for in-place replacements."
        )
    return None


@hook("on_policy_block")
def _default_policy_hint(tool_name: str, reason: str) -> str:
    return f"Switch to agent mode to use '{tool_name}'. Reason: {reason}"


@hook("after_tool")
def _track_edit_failures(ctx: dict[str, Any], tool_name: str, result: str) -> None:
    if tool_name == "edit_file" and "Could not find exact match" in result:
        ctx["edit_failures"] = int(ctx.get("edit_failures", 0)) + 1
