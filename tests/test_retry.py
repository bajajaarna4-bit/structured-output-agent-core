"""Comprehensive unit tests for the error-aware RetryEngine, MockLLM, and backoff."""

import copy
import json
from typing import Any

import pytest

from structured_agent.llm.mock_adapter import MockLLM
from structured_agent.llm.types import ChatMessage, Role
from structured_agent.retry.engine import RetryEngine
from structured_agent.retry.exceptions import (
    StructuredOutputError,
    TokenBudgetExceededError,
)
from structured_agent.retry.hooks import RetryHooks
from structured_agent.retry.policy import RetryPolicy
from structured_agent.schemas.base import BaseSchema
from structured_agent.schemas.examples import ExtractedInvoice
from structured_agent.schemas.validation import ValidationOutcome


class SimpleUser(BaseSchema):
    username: str
    age: int


# -------------------------------------------------------------------------
# Test Group 1: Bad-then-Good Recovery & Correction Prompt Verification
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bad_then_good_recovery_and_correction_prompt(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 3-turn recovery:

    Turn 1: Syntax error (unclosed JSON)
    Turn 2: Schema validation error (financial math mismatch)
    Turn 3: Valid, complete invoice
    """
    turn_1_syntax_error = '{"invoice_number": "INV-2024-001", "document_type": "tax_invoice"'

    turn_2_bad_math = copy.deepcopy(valid_invoice_dict)
    turn_2_bad_math["total_amount"] = 99999.0  # Mathematical inconsistency
    turn_2_math_error = json.dumps(turn_2_bad_math)

    turn_3_valid = json.dumps(valid_invoice_dict)

    mock_llm = MockLLM(
        responses=[turn_1_syntax_error, turn_2_math_error, turn_3_valid],
        default_model="gpt-4o-mini",
    )

    policy = RetryPolicy(max_attempts=3, initial_temperature=0.8, temperature_step=0.2)
    initial_messages = [ChatMessage(role=Role.USER, content="Please extract invoice.")]

    result = await RetryEngine.execute(
        client=mock_llm,
        messages=initial_messages,
        schema_cls=ExtractedInvoice,
        policy=policy,
        model="gpt-4o-mini",
    )

    # 1. Output verification
    assert isinstance(result, ExtractedInvoice)
    assert result.invoice_number == "INV-2024-001"
    assert result.total_amount == 1375.0
    assert mock_llm.call_count == 3

    # 2. Verify re-prompting message structure on Turn 3
    final_messages = mock_llm.last_messages
    assert len(final_messages) == 5  # user -> assistant(bad1) -> user(diag1) -> assistant(bad2) -> user(diag2)

    # Turn 2 assistant was turn_1_syntax_error
    assert final_messages[1].role == Role.ASSISTANT
    assert final_messages[1].content == turn_1_syntax_error

    # Turn 2 user was the diagnostic correction prompt for turn 1
    assert final_messages[2].role == Role.USER
    assert "CRITICAL CORRECTION REQUIRED" in final_messages[2].content

    # Turn 4 user was the diagnostic correction prompt for turn 2 math mismatch
    assert final_messages[4].role == Role.USER
    assert "Total amount mismatch" in final_messages[4].content
    assert "CORRECTION GUIDELINES" in final_messages[4].content


# -------------------------------------------------------------------------
# Test Group 2: Backoff Behavior with Fake Clock
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backoff_delays_provider_error_vs_validation_error(valid_invoice_dict: dict[str, Any]) -> None:
    """Test fake clock verifying that provider errors trigger exponential backoff,

    while validation errors use 0.0s delay.
    """
    recorded_delays: list[float] = []

    async def fake_sleeper(delay: float) -> None:
        recorded_delays.append(delay)

    # Setup: Call 1 triggers rate-limit (provider error)
    #        Call 2 triggers validation error (syntax error)
    #        Call 3 succeeds
    call_1_rate_limit = RuntimeError("Rate limit exceeded 429 Too Many Requests")
    call_2_bad_json = "not a json string"
    call_3_success = json.dumps(valid_invoice_dict)

    mock_llm = MockLLM(
        responses=[call_1_rate_limit, call_2_bad_json, call_3_success],
    )

    policy = RetryPolicy(
        max_attempts=3,
        initial_delay=1.0,
        backoff_factor=2.0,
        jitter=False,  # Disable jitter for exact deterministic delay verification
    )

    result = await RetryEngine.execute(
        client=mock_llm,
        messages=[ChatMessage(role=Role.USER, content="Extract")],
        schema_cls=ExtractedInvoice,
        policy=policy,
        sleeper=fake_sleeper,
    )

    assert result.invoice_number == "INV-2024-001"
    assert mock_llm.call_count == 3

    # fake_sleeper must only be called for the provider error, NOT the validation error!
    assert len(recorded_delays) == 1
    assert recorded_delays[0] == 1.0  # initial_delay = 1.0


# -------------------------------------------------------------------------
# Test Group 3: Temperature Schedule
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_temperature_schedule_lowers_per_attempt() -> None:
    """Verify that temperature decreases monotonically on successive retries."""
    mock_llm = MockLLM(
        responses=['{"username": "Alice"}', '{"username": "Alice", "age": "INVALID"}', '{"username": "Alice", "age": 30}'],
    )

    policy = RetryPolicy(
        max_attempts=3,
        initial_temperature=0.8,
        temperature_step=0.25,
        temperature_floor=0.1,
    )

    result = await RetryEngine.execute(
        client=mock_llm,
        messages=[ChatMessage(role=Role.USER, content="User info")],
        schema_cls=SimpleUser,
        policy=policy,
    )

    assert result.age == 30
    assert mock_llm.call_count == 3

    # Inspect recorded temperatures in call history
    t1 = mock_llm.history[0]["temperature"]
    t2 = mock_llm.history[1]["temperature"]
    t3 = mock_llm.history[2]["temperature"]

    assert t1 == 0.8
    assert t2 == 0.55  # 0.8 - 0.25
    assert t3 == 0.30  # 0.8 - 0.50


# -------------------------------------------------------------------------
# Test Group 4: Model Escalation Strategy
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_escalation_after_n_attempts() -> None:
    """Test switching to a stronger model after N failed attempts."""
    mock_llm = MockLLM(
        responses=['{"invalid": 1}', '{"invalid": 2}', '{"username": "Alice", "age": 28}'],
    )

    policy = RetryPolicy(
        max_attempts=3,
        escalate_after_attempts=1,  # Escalate starting on attempt 2
        fallback_model="gpt-4o-advanced",
    )

    result = await RetryEngine.execute(
        client=mock_llm,
        messages=[ChatMessage(role=Role.USER, content="User info")],
        schema_cls=SimpleUser,
        policy=policy,
        model="gpt-4o-mini",
    )

    assert result.username == "Alice"
    assert mock_llm.call_count == 3

    # Attempt 1 used gpt-4o-mini
    assert mock_llm.history[0]["model"] == "gpt-4o-mini"
    # Attempt 2 & 3 escalated to fallback_model gpt-4o-advanced
    assert mock_llm.history[1]["model"] == "gpt-4o-advanced"
    assert mock_llm.history[2]["model"] == "gpt-4o-advanced"


# -------------------------------------------------------------------------
# Test Group 5: Token Budget Guard
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_token_budget_guard_aborts_loop() -> None:
    """Test loop aborts and raises TokenBudgetExceededError when token ceiling is breached."""
    # Each call produces 100 tokens in MockLLM
    mock_llm = MockLLM(
        responses=['{"bad": 1}', '{"bad": 2}', '{"bad": 3}'],
    )

    policy = RetryPolicy(
        max_attempts=5,
        max_total_tokens=150,  # Ceiling will be breached on attempt 2
    )

    with pytest.raises(TokenBudgetExceededError) as exc_info:
        await RetryEngine.execute(
            client=mock_llm,
            messages=[ChatMessage(role=Role.USER, content="User info")],
            schema_cls=SimpleUser,
            policy=policy,
        )

    assert "Token budget exceeded" in str(exc_info.value)
    assert exc_info.value.cumulative_tokens >= 150
    assert len(exc_info.value.attempts) >= 2


# -------------------------------------------------------------------------
# Test Group 6: Non-Retryable Error Immediately Aborts
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_non_retryable_auth_error_aborts_immediately() -> None:
    """Test authentication errors abort immediately without looping or retrying."""
    mock_llm = MockLLM(
        responses=[RuntimeError("HTTP 401: Unauthorized - invalid api key")],
    )

    policy = RetryPolicy(max_attempts=3)

    with pytest.raises(RuntimeError, match="Unauthorized"):
        await RetryEngine.execute(
            client=mock_llm,
            messages=[ChatMessage(role=Role.USER, content="Prompt")],
            schema_cls=SimpleUser,
            policy=policy,
        )

    # Call count must be exactly 1; zero retries attempted
    assert mock_llm.call_count == 1


# -------------------------------------------------------------------------
# Test Group 7: Final Failure Raises StructuredOutputError with Audit History
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_final_failure_raises_structured_output_error() -> None:
    """Test exhausting max attempts raises StructuredOutputError with full attempt history."""
    mock_llm = MockLLM(
        responses=[
            '{"wrong_field": "a"}',
            '{"username": "Bob"}',  # missing age
            '{"username": "Bob", "age": "not-an-int"}',  # type error
        ]
    )

    policy = RetryPolicy(max_attempts=3)

    with pytest.raises(StructuredOutputError) as exc_info:
        await RetryEngine.execute(
            client=mock_llm,
            messages=[ChatMessage(role=Role.USER, content="Prompt")],
            schema_cls=SimpleUser,
            policy=policy,
        )

    err = exc_info.value
    assert err.schema_name == "SimpleUser"
    assert len(err.attempts) == 3

    # Check attempt audit details
    err_str = str(err)
    assert "ATTEMPT AUDIT LOG:" in err_str
    assert "Attempt 1" in err_str
    assert "Attempt 2" in err_str
    assert "Attempt 3" in err_str
    assert "Raw snippet" in err_str


# -------------------------------------------------------------------------
# Test Group 8: Lifecycle Hooks
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lifecycle_hooks_invoked() -> None:
    """Test on_attempt_start, on_validation_failure, on_retry, on_success hooks."""
    started_attempts: list[int] = []
    validation_failures: list[int] = []
    retry_events: list[int] = []
    success_events: list[dict[str, Any]] = []

    def handle_start(att: int, mod: str, temp: float) -> None:
        started_attempts.append(att)

    def handle_val_fail(att: int, out: ValidationOutcome[Any]) -> None:
        validation_failures.append(att)

    def handle_retry(att: int, err: Any, delay: float) -> None:
        retry_events.append(att)

    def handle_success(att: int, result: Any, tokens: int) -> None:
        success_events.append({"attempt": att, "result": result, "tokens": tokens})

    hooks = RetryHooks(
        on_attempt_start=handle_start,
        on_validation_failure=handle_val_fail,
        on_retry=handle_retry,
        on_success=handle_success,
    )

    mock_llm = MockLLM(
        responses=['{"wrong": 1}', '{"username": "Charlie", "age": 35}'],
    )

    policy = RetryPolicy(max_attempts=2)

    result = await RetryEngine.execute(
        client=mock_llm,
        messages=[ChatMessage(role=Role.USER, content="Prompt")],
        schema_cls=SimpleUser,
        policy=policy,
        hooks=hooks,
    )

    assert result.username == "Charlie"
    assert started_attempts == [1, 2]
    assert validation_failures == [1]
    assert retry_events == [1]
    assert len(success_events) == 1
    assert success_events[0]["attempt"] == 2
