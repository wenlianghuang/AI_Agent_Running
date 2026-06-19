"""Lightweight task completion evaluator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_platform.harness.verifier import VerifierRegistry


@dataclass
class EvaluationResult:
    complete: bool
    message: str
    verify_details: list[str]

    @property
    def retry_prompt(self) -> str:
        return (
            "VERIFICATION_FAILED — task not complete.\n"
            f"{self.message}\n"
            "Fix the issue and try again. Do not claim done until verification passes."
        )


class TaskEvaluator:
    def __init__(self, verifier: VerifierRegistry | None = None):
        self.verifier = verifier or VerifierRegistry()

    def evaluate(
        self,
        task: dict[str, Any],
        *,
        agent_claimed_done: bool = False,
    ) -> EvaluationResult:
        specs = task.get("verify") or []
        if not specs:
            if agent_claimed_done:
                return EvaluationResult(
                    complete=True,
                    message="no verify specs; accepted agent completion",
                    verify_details=[],
                )
            return EvaluationResult(
                complete=True,
                message="no verification required",
                verify_details=[],
            )

        passed, details = self.verifier.all_passed(specs)
        if passed:
            return EvaluationResult(
                complete=True,
                message="all verification checks passed",
                verify_details=details,
            )
        return EvaluationResult(
            complete=False,
            message="; ".join(details),
            verify_details=details,
        )

    def should_retry(self, result: EvaluationResult, retry_count: int, limit: int) -> bool:
        return not result.complete and retry_count < limit
