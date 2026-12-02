"""End-to-end tests for StructuredAgent multi-step tool loops, streaming, and persistence."""

import json
from typing import Any

import pytest

from structured_agent.core.agent import MaxStepsExceededError, StructuredAgent
from structured_agent.llm.mock_adapter import MockLLM
from structured_agent.llm.types import LLMResponse, TokenUsage, ToolCallPayload
from structured_agent.logging.store import SQLAlchemyValidationFailureStore
from structured_agent.retry.policy import RetryPolicy
from structured_agent.schemas.base import BaseSchema
from structured_agent.schemas.examples import ExtractedInvoice
from structured_agent.tools.builtin import calculate, flaky_service


class MathReport(BaseSchema):
    expression: str
    computed_value: float


@pytest.mark.asyncio
async def test_agent_run_direct_with_retry_and_persistence(
    valid_invoice_dict: dict[str, Any],
) -> None:
    """Test StructuredAgent.run recovers from bad JSON, logs failure, and marks eventual success."""
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")
    mock_llm = MockLLM(
        responses=[
            '{"invoice_number": "BAD-FORMAT"}',  # Fails validation on attempt 1
            json.dumps(valid_invoice_dict),  # Succeeds on attempt 2
        ],
        default_model="mock-v1",
    )

    agent = StructuredAgent(
        client=mock_llm,
        policy=RetryPolicy(max_attempts=3),
        store=store,
    )

    result: ExtractedInvoice = await agent.run(
        prompt="Extract invoice from receipt",
        output_schema="invoice@v2",
        tools=[],
        request_id="REQ-E2E-1",
    )

    assert isinstance(result, ExtractedInvoice)
    assert result.invoice_number == "INV-2024-001"
    assert mock_llm.call_count == 2

    # Failure from attempt 1 should be recorded and marked eventual_success=True
    top_fields = await store.get_top_failing_fields()
    assert len(top_fields) > 0
    recovery_rate = await store.get_retry_success_rate()
    assert recovery_rate == 100.0

    await store.close()


@pytest.mark.asyncio
async def test_agent_multi_step_tool_loop() -> None:
    """Test StructuredAgent.run executing a native tool call before returning final schema."""
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")

    step_1_tool_call = LLMResponse(
        content="",
        model="mock-v1",
        usage=TokenUsage.calculate(20, 15),
        tool_calls=[
            ToolCallPayload(
                id="call_1",
                name="calculator",
                arguments=json.dumps({"operation": "multiply", "x": 12.0, "y": 5.0}),
            )
        ],
    )
    step_2_final_answer = json.dumps({"expression": "12 * 5", "computed_value": 60.0})

    mock_llm = MockLLM(responses=[step_1_tool_call, step_2_final_answer])
    agent = StructuredAgent(client=mock_llm, store=store, max_steps=5)

    result = await agent.run(
        prompt="What is 12 multiplied by 5?",
        output_schema=MathReport,
        tools=[calculate],
    )

    assert isinstance(result, MathReport)
    assert result.computed_value == 60.0
    assert mock_llm.call_count == 2

    # Verify tool output was appended to message history for step 2
    step_2_messages = mock_llm.history[1]["messages"]
    tool_msgs = [m for m in step_2_messages if m.role.value == "tool"]
    assert len(tool_msgs) == 1
    assert "60.0" in tool_msgs[0].content

    await store.close()


@pytest.mark.asyncio
async def test_agent_tool_response_error_does_not_leak_malformed_data() -> None:
    """Test that a tool returning malformed output is blocked and agent still recovers."""
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")

    step_1_bad_tool = LLMResponse(
        content="",
        model="mock-v1",
        tool_calls=[
            ToolCallPayload(
                id="call_flaky",
                name="flaky_service",
                arguments=json.dumps({"request_id": "REQ-FLAKY", "behavior": "return_malformed"}),
            )
        ],
    )
    step_2_final = json.dumps({"expression": "fallback", "computed_value": 0.0})

    mock_llm = MockLLM(responses=[step_1_bad_tool, step_2_final])
    agent = StructuredAgent(client=mock_llm, store=store, max_steps=5)

    result = await agent.run(
        prompt="Check service",
        output_schema=MathReport,
        tools=[flaky_service],
    )

    assert result.computed_value == 0.0
    step_2_messages = mock_llm.history[1]["messages"]
    tool_msgs = [m for m in step_2_messages if m.role.value == "tool"]
    assert "internal contract error" in tool_msgs[0].content
    assert "MALFORMED_UNAUTHORIZED_STATUS" not in tool_msgs[0].content

    await store.close()


@pytest.mark.asyncio
async def test_agent_max_steps_guard() -> None:
    """Test MaxStepsExceededError is raised if tool loop exceeds max_steps."""
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")

    infinite_tool_call = LLMResponse(
        content="",
        model="mock-v1",
        tool_calls=[
            ToolCallPayload(
                id="call_loop",
                name="calculator",
                arguments=json.dumps({"operation": "add", "x": 1.0, "y": 1.0}),
            )
        ],
    )

    mock_llm = MockLLM(responses=[infinite_tool_call, infinite_tool_call, infinite_tool_call])
    agent = StructuredAgent(client=mock_llm, store=store, max_steps=2)

    with pytest.raises(MaxStepsExceededError):
        await agent.run(
            prompt="Loop forever",
            output_schema=MathReport,
            tools=[calculate],
        )

    assert mock_llm.call_count == 2
    await store.close()


@pytest.mark.asyncio
async def test_agent_stream_run_emits_tokens_and_validated_object(
    valid_invoice_dict: dict[str, Any],
) -> None:
    """Test stream_run streams raw string chunks and emits validated model only at the end."""
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")
    mock_llm = MockLLM(responses=[json.dumps(valid_invoice_dict)])
    agent = StructuredAgent(client=mock_llm, store=store)

    tokens_seen: list[str] = []
    streamed_items: list[str | ExtractedInvoice] = []

    async for item in agent.stream_run(
        prompt="Stream invoice",
        output_schema=ExtractedInvoice,
        tools=[],
        on_token=lambda tok: tokens_seen.append(tok),
    ):
        streamed_items.append(item)

    assert len(tokens_seen) > 0
    assert all(isinstance(x, str) for x in streamed_items[:-1])
    final_item = streamed_items[-1]
    assert isinstance(final_item, ExtractedInvoice)
    assert final_item.invoice_number == "INV-2024-001"

    await store.close()
