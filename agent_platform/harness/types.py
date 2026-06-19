"""Shared harness datatypes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_platform.harness.context import ContextManager
    from agent_platform.harness.policy import PolicyEngine
    from agent_platform.harness.trace import TraceLogger


@dataclass
class HarnessRunContext:
    policy: PolicyEngine
    trace: TraceLogger
    progress: str = ""
    artifacts_dir: Path | None = None
    context_manager: ContextManager | None = None
    session_id: str = ""
