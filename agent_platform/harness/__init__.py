"""Harness runtime: session state, policy, verification, trace, context."""

__all__ = ["HarnessRuntime", "SessionMeta", "SessionStore"]


def __getattr__(name: str):
    if name == "HarnessRuntime":
        from agent_platform.harness.runtime import HarnessRuntime

        return HarnessRuntime
    if name in {"SessionMeta", "SessionStore"}:
        from agent_platform.harness.session import SessionMeta, SessionStore

        return SessionMeta if name == "SessionMeta" else SessionStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
