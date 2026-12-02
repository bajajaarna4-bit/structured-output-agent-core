"""Configurable retry policy with temperature scheduling, backoff, and escalation."""

import random

from pydantic import Field

from structured_agent.schemas.base import BaseSchema


class RetryPolicy(BaseSchema):
    """Configuration governing self-healing validation retry loops.

    Attributes:
        max_attempts: Total allowable model generation attempts (>= 1).
        initial_delay: Starting delay in seconds for provider backoff.
        max_delay: Upper cap on backoff delay.
        backoff_factor: Multiplier for exponential backoff.
        jitter: Whether to apply random jitter to provider retry delays.
        initial_temperature: Starting sampling temperature on attempt 1.
        temperature_floor: Minimum allowable temperature across retries.
        temperature_step: Temperature reduction applied per retry.
        escalate_after_attempts: Threshold attempt count after which escalation triggers.
        fallback_model: Stronger model identifier to switch to upon escalation.
        simplify_schema_on_escalation: Whether to prune optional fields when escalating.
        max_total_tokens: Cumulative token ceiling across all attempts in the loop.
    """

    max_attempts: int = Field(default=3, ge=1, description="Maximum total attempts")
    initial_delay: float = Field(default=0.5, ge=0.0)
    max_delay: float = Field(default=30.0, ge=0.1)
    backoff_factor: float = Field(default=2.0, ge=1.0)
    jitter: bool = Field(default=True)

    initial_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    temperature_floor: float = Field(default=0.0, ge=0.0, le=2.0)
    temperature_step: float = Field(default=0.2, ge=0.0, le=1.0)

    escalate_after_attempts: int | None = Field(default=None, ge=1)
    fallback_model: str | None = Field(default=None)
    simplify_schema_on_escalation: bool = Field(default=False)

    max_total_tokens: int | None = Field(default=None, gt=0)

    def get_temperature(self, attempt: int) -> float:
        """Calculate the scheduled temperature for a given 1-based attempt index."""
        if attempt <= 1:
            return self.initial_temperature

        reduction = (attempt - 1) * self.temperature_step
        scheduled = round(self.initial_temperature - reduction, 3)
        return max(self.temperature_floor, scheduled)

    def compute_backoff_delay(self, attempt: int, *, rng: random.Random | None = None) -> float:
        """Compute exponential backoff delay with optional jitter for network/provider errors.

        Note: Validation errors use 0.0s delay; this method is invoked exclusively
        for provider rate-limits, timeouts, and connection errors.
        """
        if attempt <= 1:
            base_delay = self.initial_delay
        else:
            base_delay = self.initial_delay * (self.backoff_factor ** (attempt - 1))

        capped_delay = min(self.max_delay, base_delay)

        if not self.jitter:
            return round(capped_delay, 4)

        generator = rng or random
        # Full jitter: random uniform between 0.5 * delay and delay
        jittered = generator.uniform(0.5 * capped_delay, capped_delay)
        return round(jittered, 4)
