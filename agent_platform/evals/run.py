"""Harness eval runner (unit + integration checks)."""
from __future__ import annotations

import argparse
import sys
from typing import Any

from agent_platform.evals.loader import load_cases
from agent_platform.harness.context import ContextManager
from agent_platform.harness.policy import PolicyEngine
from agent_platform.harness.session import SessionStore
from agent_platform.harness.tool_parser import parse_malformed_tool_calls, recover_tool_calls_from_text
from agent_platform.harness.verifier import VerifierRegistry
from agent_platform.mcp.manager import MCPManager


def run_case(case: dict[str, Any], manager: MCPManager | None = None) -> tuple[bool, str]:
    case_id = case.get("id", "unknown")
    case_type = case.get("type", "policy")

    if case_type == "policy":
        return _run_policy_case(case, manager)
    if case_type == "parser":
        return _run_parser_case(case)
    if case_type == "verifier":
        return _run_verifier_case(case)
    if case_type == "session":
        return _run_session_case(case)
    if case_type == "context":
        return _run_context_case(case)
    if case_type == "prepend":
        return _run_prepend_case(case)
    if case_type == "parser_recovery":
        return _run_parser_recovery_case(case)
    return False, f"{case_id}: unknown case type {case_type}"


def _run_policy_case(case: dict[str, Any], manager: MCPManager | None) -> tuple[bool, str]:
    mode = case.get("mode", "ask")
    message = case.get("message", "")
    blocked_tool = case.get("blocked_tool")
    allowed_tool = case.get("allowed_tool")

    engine = PolicyEngine(mode=mode)
    if blocked_tool:
        decision = engine.check(blocked_tool, case.get("args", {}))
        if decision.allowed:
            return False, f"{case['id']}: expected {blocked_tool} blocked in {mode}"
        return True, f"{case['id']}: policy blocked {blocked_tool}"

    if allowed_tool and manager and manager.tools:
        tools = engine.select_tools(message, manager)
        names = {getattr(t, "name", "") for t in tools}
        if allowed_tool not in names and case.get("must_include"):
            return False, f"{case['id']}: {allowed_tool} not in tool set {names}"
        return True, f"{case['id']}: tools selected ({len(tools)})"

    if allowed_tool and case.get("must_include") and not manager:
        return True, f"{case['id']}: skipped (MCP unavailable)"

    return True, f"{case['id']}: policy ok"


def _run_parser_case(case: dict[str, Any]) -> tuple[bool, str]:
    content = case.get("content", "")
    expected = case.get("expected_tool")
    calls = parse_malformed_tool_calls(content)
    if not calls:
        return False, f"{case['id']}: no tool calls parsed"
    if expected and calls[0].get("name") != expected:
        return False, f"{case['id']}: got {calls[0].get('name')}, want {expected}"
    return True, f"{case['id']}: parsed {calls[0].get('name')}"


def _run_verifier_case(case: dict[str, Any]) -> tuple[bool, str]:
    specs = case.get("verify", [])
    registry = VerifierRegistry()
    passed, details = registry.all_passed(specs)
    expect_pass = case.get("expect_pass", True)
    if passed != expect_pass:
        return False, f"{case['id']}: verify={passed}, expected {expect_pass}: {details}"
    return True, f"{case['id']}: verifier ok"


def _run_session_case(case: dict[str, Any]) -> tuple[bool, str]:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        store = SessionStore(base_dir=Path(tmp))
        session = store.create(mode="agent", goal_summary="eval test")
        store.append_message(session.meta.id, "user", "hello")
        store.append_message(session.meta.id, "assistant", "world")
        loaded = store.load(session.meta.id)
        if not loaded or len(loaded.messages) != 2:
            return False, f"{case['id']}: session messages not persisted"
        listed = store.list_sessions()
        if not listed:
            return False, f"{case['id']}: session list empty"
    return True, f"{case['id']}: session ok"


def _run_context_case(case: dict[str, Any]) -> tuple[bool, str]:
    cm = ContextManager(window_turns=2)
    history = [{"role": "user", "content": f"msg{i}"} for i in range(10)]
    compact = cm._compact_history(history, None)
    if len(compact) > 6:
        return False, f"{case['id']}: history not compacted ({len(compact)})"
    return True, f"{case['id']}: context compacted to {len(compact)}"


def _run_prepend_case(case: dict[str, Any]) -> tuple[bool, str]:
    from pathlib import Path

    from agent_platform.config import PROJECT_ROOT
    from agent_platform.tools.file_edit import prepend_lines, read_project_text

    test_dir = PROJECT_ROOT / "sessions" / "_eval_tmp"
    test_dir.mkdir(parents=True, exist_ok=True)
    target = test_dir / "prepend_sample.py"
    rel = str(target.relative_to(PROJECT_ROOT))
    try:
        target.write_text('print("hello")\n', encoding="utf-8")
        lines = str(case.get("lines", "# test"))
        result = prepend_lines.invoke({"path": rel, "lines": lines})
        if "verified" not in str(result):
            return False, f"{case['id']}: prepend failed: {result}"
        content, _ = read_project_text(rel)
        if case.get("expect_prefix") and not content.startswith(lines.rstrip("\n")):
            return False, f"{case['id']}: content does not start with prepended lines"
    finally:
        if target.exists():
            target.unlink()
    return True, f"{case['id']}: prepend_lines ok"


def _run_parser_recovery_case(case: dict[str, Any]) -> tuple[bool, str]:
    content = case.get("content", "")
    expected = case.get("expected_tool")
    calls = recover_tool_calls_from_text(content)
    if not calls:
        return False, f"{case['id']}: no tool calls recovered"
    if expected and calls[0].get("name") != expected:
        return False, f"{case['id']}: got {calls[0].get('name')}, want {expected}"
    return True, f"{case['id']}: recovered {calls[0].get('name')}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run harness eval cases")
    parser.add_argument("--all", action="store_true", help="Run all cases")
    parser.add_argument("--case", type=str, help="Run single case id")
    args = parser.parse_args(argv)

    cases = load_cases()
    if args.case:
        cases = [c for c in cases if c.get("id") == args.case]

    if not cases:
        print("No eval cases found.")
        return 1

    manager = None
    if any(c.get("type") == "policy" and c.get("must_include") for c in cases):
        try:
            manager = MCPManager()
            manager.connect()
        except Exception:
            manager = None

    passed = 0
    failed = 0
    for case in cases:
        ok, msg = run_case(case, manager)
        print(("PASS" if ok else "FAIL") + f" — {msg}")
        if ok:
            passed += 1
        else:
            failed += 1

    print(f"\n{passed} passed, {failed} failed, {len(cases)} total")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
