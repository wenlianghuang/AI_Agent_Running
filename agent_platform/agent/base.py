"""Agent runtime protocol."""
from collections.abc import Iterator
from typing import Any, Protocol


class AgentProtocol(Protocol):
    def stream(
        self,
        message: str,
        history: list,
        tools: list[Any],
    ) -> Iterator[str]:
        """Stream agent output chunks for Gradio."""
        ...
