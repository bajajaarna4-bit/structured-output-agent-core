"""Protocol interface defining the provider-agnostic LLM contract."""

from typing import Any, Protocol, runtime_checkable

from structured_agent.llm.types import ChatMessage, LLMResponse


@runtime_checkable
class LLMClient(Protocol):
    """Provider-agnostic interface for executing completion requests."""

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Submit a conversation history to the model and return a normalized LLMResponse."""
        ...
