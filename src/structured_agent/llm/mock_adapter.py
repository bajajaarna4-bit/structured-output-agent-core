"""Deterministic Mock LLM adapter for testing validation retry loops and error handling."""

from collections.abc import Callable
from typing import Any

from structured_agent.llm.protocol import LLMClient
from structured_agent.llm.types import ChatMessage, LLMResponse, TokenUsage


class MockLLM(LLMClient):
    """Deterministic, scriptable LLM adapter for testing."""

    def __init__(
        self,
        responses: list[str | Exception | LLMResponse] | None = None,
        *,
        default_model: str = "mock-v1",
        default_tokens_per_call: int = 100,
        response_fn: Callable[[list[ChatMessage], dict[str, Any]], str | Exception | LLMResponse] | None = None,
    ) -> None:
        self._responses: list[str | Exception | LLMResponse] = list(responses) if responses else []
        self._current_index = 0
        self.default_model = default_model
        self.default_tokens_per_call = default_tokens_per_call
        self.response_fn = response_fn
        self.history: list[dict[str, Any]] = []

    def add_response(self, response: str | Exception | LLMResponse) -> None:
        """Enqueue an additional response or exception to the scripted sequence."""
        self._responses.append(response)

    def set_responses(self, responses: list[str | Exception | LLMResponse]) -> None:
        """Replace the response queue and reset index."""
        self._responses = list(responses)
        self._current_index = 0

    @property
    def call_count(self) -> int:
        """Total number of generate calls received."""
        return len(self.history)

    @property
    def last_call(self) -> dict[str, Any] | None:
        """Most recent call arguments dictionary."""
        return self.history[-1] if self.history else None

    @property
    def last_messages(self) -> list[ChatMessage]:
        """Messages passed in the most recent generate call."""
        if not self.history:
            return []
        return self.history[-1]["messages"]  # type: ignore[no-any-return]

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
        """Execute a scripted or dynamic mocked completion."""
        effective_model = model or self.default_model

        # Record call telemetry
        call_record = {
            "messages": list(messages),
            "model": effective_model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "tools": tools,
            "response_format": response_format,
            "call_index": len(self.history),
        }
        self.history.append(call_record)

        # 1. Check if dynamic response function is defined
        if self.response_fn is not None:
            raw_outcome = self.response_fn(messages, call_record)
        else:
            # 2. Pop next scripted item from queue
            if self._current_index >= len(self._responses):
                raise RuntimeError(
                    f"MockLLM: Exhausted scripted responses (called {len(self.history)} times, "
                    f"only {len(self._responses)} scripted)."
                )

            raw_outcome = self._responses[self._current_index]
            self._current_index += 1

        # 3. Handle outcome type
        if isinstance(raw_outcome, Exception):
            raise raw_outcome

        if isinstance(raw_outcome, LLMResponse):
            return raw_outcome

        # String response -> construct LLMResponse
        prompt_tok = max(10, len(messages) * 20)
        compl_tok = max(10, len(raw_outcome) // 4)
        usage = TokenUsage.calculate(prompt_tok, compl_tok)

        return LLMResponse(
            content=raw_outcome,
            model=effective_model,
            usage=usage,
            finish_reason="stop",
        )
