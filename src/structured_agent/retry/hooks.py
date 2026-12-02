"""Lifecycle hooks for monitoring and telemetry during the retry loop."""

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from structured_agent.schemas.validation import ValidationOutcome

AttemptStartHook = Callable[[int, str, float], Awaitable[None] | None]
ValidationFailureHook = Callable[[int, ValidationOutcome[Any]], Awaitable[None] | None]
RetryHook = Callable[[int, Exception | ValidationOutcome[Any], float], Awaitable[None] | None]
SuccessHook = Callable[[int, Any, int], Awaitable[None] | None]


@dataclass
class RetryHooks:
    """Callback hooks triggered during distinct phases of the retry execution loop."""

    on_attempt_start: AttemptStartHook | None = None
    on_validation_failure: ValidationFailureHook | None = None
    on_retry: RetryHook | None = None
    on_success: SuccessHook | None = None

    async def trigger_attempt_start(self, attempt: int, model: str, temperature: float) -> None:
        """Invoke on_attempt_start callback if provided."""
        if self.on_attempt_start is not None:
            res = self.on_attempt_start(attempt, model, temperature)
            if inspect.isawaitable(res):
                await res

    async def trigger_validation_failure(
        self, attempt: int, outcome: ValidationOutcome[Any]
    ) -> None:
        """Invoke on_validation_failure callback if provided."""
        if self.on_validation_failure is not None:
            res = self.on_validation_failure(attempt, outcome)
            if inspect.isawaitable(res):
                await res

    async def trigger_retry(
        self, attempt: int, error_or_outcome: Exception | ValidationOutcome[Any], delay: float
    ) -> None:
        """Invoke on_retry callback if provided."""
        if self.on_retry is not None:
            res = self.on_retry(attempt, error_or_outcome, delay)
            if inspect.isawaitable(res):
                await res

    async def trigger_success(self, attempt: int, result: Any, total_tokens: int) -> None:
        """Invoke on_success callback if provided."""
        if self.on_success is not None:
            res = self.on_success(attempt, result, total_tokens)
            if inspect.isawaitable(res):
                await res
