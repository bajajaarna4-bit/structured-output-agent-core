"""Exceptions and audit telemetry records for the retry engine."""

from dataclasses import dataclass, field

from structured_agent.llm.types import TokenUsage
from structured_agent.schemas.validation import StructuredValidationError


@dataclass(frozen=True)
class AttemptRecord:
    """Audit record capturing the full context and outcome of a single generation attempt."""

    attempt_number: int
    model: str
    temperature: float
    raw_output: str
    errors: list[StructuredValidationError] = field(default_factory=list)
    tokens: TokenUsage = field(default_factory=TokenUsage)
    duration_seconds: float = 0.0


class RetryEngineError(Exception):
    """Base exception for all retry engine failures."""


class TokenBudgetExceededError(RetryEngineError):
    """Raised when cumulative token usage across attempts exceeds the configured ceiling."""

    def __init__(self, cumulative_tokens: int, max_tokens: int, attempts: list[AttemptRecord]) -> None:
        super().__init__(
            f"Token budget exceeded: consumed {cumulative_tokens} tokens across "
            f"{len(attempts)} attempt(s), exceeding limit of {max_tokens}."
        )
        self.cumulative_tokens = cumulative_tokens
        self.max_tokens = max_tokens
        self.attempts = attempts


class StructuredOutputError(RetryEngineError):
    """Raised when the agent fails to produce a valid schema after exhausting all retry attempts."""

    def __init__(
        self,
        schema_name: str,
        attempts: list[AttemptRecord],
        cumulative_tokens: int,
    ) -> None:
        self.schema_name = schema_name
        self.attempts = attempts
        self.cumulative_tokens = cumulative_tokens

        # Format a comprehensive diagnostic message
        summary_lines = [
            f"Failed to produce schema '{schema_name}' after {len(attempts)} attempt(s).",
            f"Cumulative tokens consumed: {cumulative_tokens}.",
            "",
            "ATTEMPT AUDIT LOG:",
        ]

        for att in attempts:
            summary_lines.append(
                f"- Attempt {att.attempt_number} [Model: {att.model}, Temp: {att.temperature}, "
                f"Duration: {att.duration_seconds:.2f}s, Tokens: {att.tokens.total_tokens}]:"
            )
            if att.errors:
                for err in att.errors:
                    summary_lines.append(f"    * {err.to_diagnostic_string()}")
            else:
                summary_lines.append("    * No validation diagnostics recorded.")

            # Append snippet of raw output
            snippet = att.raw_output.strip().replace("\n", " ")
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            summary_lines.append(f"    Raw snippet: '{snippet}'")

        super().__init__("\n".join(summary_lines))
