"""Intelligent self-healing retry engine for structured LLM outputs."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

from pydantic import BaseModel

from structured_agent.core.enforcer import OutputEnforcer
from structured_agent.llm.protocol import LLMClient
from structured_agent.llm.types import ChatMessage, LLMResponse, Role, TokenUsage
from structured_agent.retry.classifier import is_retryable_error
from structured_agent.retry.exceptions import (
    AttemptRecord,
    StructuredOutputError,
    TokenBudgetExceededError,
)
from structured_agent.retry.feedback import generate_reflection_prompt
from structured_agent.retry.hooks import RetryHooks
from structured_agent.retry.policy import RetryPolicy
from structured_agent.schemas.validation import StructuredValidationError

T = TypeVar("T", bound=BaseModel)


class RetryEngine:
    """Orchestrates error-aware self-healing retries with temperature scheduling and escalation."""

    @classmethod
    async def execute(
        cls,
        client: LLMClient,
        messages: list[ChatMessage],
        schema_cls: type[T],
        *,
        policy: RetryPolicy | None = None,
        hooks: RetryHooks | None = None,
        model: str | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
        initial_response: LLMResponse | None = None,
    ) -> T:
        """Execute model generation with self-healing retry guarantees.

        Args:
            client: The LLMClient adapter to execute completions.
            messages: Conversation prompt history.
            schema_cls: Target Pydantic BaseModel to enforce.
            policy: Configuration for retries, backoff, temperatures, and escalation.
            hooks: Lifecycle callback hooks for monitoring and tracing.
            model: Initial model identifier.
            sleeper: Async sleep callable for backoff delays (allows fake clock in tests).

        Returns:
            Strongly-typed, strictly validated instance of schema_cls.

        Raises:
            StructuredOutputError: If all retry attempts are exhausted without success.
            TokenBudgetExceededError: If cumulative token usage exceeds the configured ceiling.
            Exception: Any non-retryable exception (auth, client bugs) raised immediately.
        """
        active_policy = policy or RetryPolicy()
        active_hooks = hooks or RetryHooks()
        sleep_fn = sleeper or asyncio.sleep

        # Working conversation history (will be appended with bad outputs and diagnostics)
        working_messages = list(messages)
        attempts_history: list[AttemptRecord] = []
        cumulative_tokens = 0
        client_default = getattr(client, "default_model", None)
        current_model: str = model or (str(client_default) if client_default is not None else "gpt-4o")

        for attempt in range(1, active_policy.max_attempts + 1):
            # -------------------------------------------------------------
            # 1. Budget Guard Check (Pre-Generation)
            # -------------------------------------------------------------
            if (
                active_policy.max_total_tokens is not None
                and cumulative_tokens >= active_policy.max_total_tokens
            ):
                raise TokenBudgetExceededError(
                    cumulative_tokens=cumulative_tokens,
                    max_tokens=active_policy.max_total_tokens,
                    attempts=attempts_history,
                )

            # -------------------------------------------------------------
            # 2. Escalation Strategy Check
            # -------------------------------------------------------------
            is_simplified = False
            if (
                active_policy.escalate_after_attempts is not None
                and attempt > active_policy.escalate_after_attempts
            ):
                if active_policy.fallback_model is not None:
                    current_model = active_policy.fallback_model
                if active_policy.simplify_schema_on_escalation:
                    is_simplified = True

            # -------------------------------------------------------------
            # 3. Scheduled Temperature Calculation
            # -------------------------------------------------------------
            temperature = active_policy.get_temperature(attempt)

            # -------------------------------------------------------------
            # 4. Trigger Hook: on_attempt_start
            # -------------------------------------------------------------
            await active_hooks.trigger_attempt_start(attempt, current_model, temperature)

            # -------------------------------------------------------------
            # 5. Model Invocation (with Provider Error Handling)
            # -------------------------------------------------------------
            start_wall_time = time.perf_counter()
            response_format = OutputEnforcer.build_native_response_format(schema_cls)

            try:
                if attempt == 1 and initial_response is not None:
                    llm_response = initial_response
                else:
                    llm_response = await client.generate(
                        working_messages,
                        model=current_model,
                        temperature=temperature,
                        response_format=response_format,
                    )
            except Exception as provider_err:
                duration = time.perf_counter() - start_wall_time
                record = AttemptRecord(
                    attempt_number=attempt,
                    model=current_model,
                    temperature=temperature,
                    raw_output="",
                    errors=[
                        StructuredValidationError(
                            field_path="__provider__",
                            error_type=type(provider_err).__name__,
                            message=str(provider_err),
                        )
                    ],
                    tokens=TokenUsage(),
                    duration_seconds=duration,
                )
                attempts_history.append(record)

                # Check if error is retryable (rate-limits, timeouts, 5xx)
                if not is_retryable_error(provider_err):
                    raise provider_err

                # If attempts exhausted, fail
                if attempt >= active_policy.max_attempts:
                    raise StructuredOutputError(
                        schema_name=schema_cls.__name__,
                        attempts=attempts_history,
                        cumulative_tokens=cumulative_tokens,
                    ) from provider_err

                # Provider errors use exponential backoff with jitter
                delay = active_policy.compute_backoff_delay(attempt)
                await active_hooks.trigger_retry(attempt, provider_err, delay)
                await sleep_fn(delay)
                continue

            duration = time.perf_counter() - start_wall_time
            cumulative_tokens += llm_response.usage.total_tokens

            # Budget guard check post-generation
            if (
                active_policy.max_total_tokens is not None
                and cumulative_tokens > active_policy.max_total_tokens
            ):
                record = AttemptRecord(
                    attempt_number=attempt,
                    model=current_model,
                    temperature=temperature,
                    raw_output=llm_response.content,
                    errors=[
                        StructuredValidationError(
                            field_path="__budget__",
                            error_type="token_budget_exceeded",
                            message=f"Exceeded {active_policy.max_total_tokens} tokens",
                        )
                    ],
                    tokens=llm_response.usage,
                    duration_seconds=duration,
                )
                attempts_history.append(record)
                raise TokenBudgetExceededError(
                    cumulative_tokens=cumulative_tokens,
                    max_tokens=active_policy.max_total_tokens,
                    attempts=attempts_history,
                )

            # -------------------------------------------------------------
            # 6. Schema Enforcement & Strict Validation
            # -------------------------------------------------------------
            outcome = OutputEnforcer.enforce(
                raw_output=llm_response.content,
                model_cls=schema_cls,
                attempt=attempt,
            )

            # Audit record for this attempt
            record = AttemptRecord(
                attempt_number=attempt,
                model=current_model,
                temperature=temperature,
                raw_output=llm_response.content,
                errors=list(outcome.errors),
                tokens=llm_response.usage,
                duration_seconds=duration,
            )
            attempts_history.append(record)

            # -------------------------------------------------------------
            # 7. Success Case
            # -------------------------------------------------------------
            if outcome.success and outcome.parsed_model is not None:
                await active_hooks.trigger_success(
                    attempt=attempt,
                    result=outcome.parsed_model,
                    total_tokens=cumulative_tokens,
                )
                return outcome.parsed_model

            # -------------------------------------------------------------
            # 8. Failure & Error-Aware Re-Prompting
            # -------------------------------------------------------------
            await active_hooks.trigger_validation_failure(attempt, outcome)

            if attempt >= active_policy.max_attempts:
                # Retries exhausted
                raise StructuredOutputError(
                    schema_name=schema_cls.__name__,
                    attempts=attempts_history,
                    cumulative_tokens=cumulative_tokens,
                )

            # Validation error retry: zero backoff delay (reasoning issue, not network)
            await active_hooks.trigger_retry(attempt, outcome, 0.0)

            # Construct targeted reflection feedback prompt
            correction_prompt = generate_reflection_prompt(
                outcome=outcome,
                schema_cls=schema_cls,
                is_simplified=is_simplified,
            )

            # Append the previous bad output as assistant turn
            working_messages.append(
                ChatMessage(
                    role=Role.ASSISTANT,
                    content=llm_response.content,
                )
            )

            # Append the diagnostic correction instructions as user turn
            working_messages.append(
                ChatMessage(
                    role=Role.USER,
                    content=correction_prompt,
                )
            )

        # Fallback raise in case loop boundary is ever bypassed
        raise StructuredOutputError(
            schema_name=schema_cls.__name__,
            attempts=attempts_history,
            cumulative_tokens=cumulative_tokens,
        )
