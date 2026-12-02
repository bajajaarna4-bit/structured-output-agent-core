"""Comprehensive unit tests for validated tool execution, failure classes, and registry."""

import json

import pytest

from structured_agent.tools.builtin import (
    calculate,
    flaky_service,
    web_fetch,
)
from structured_agent.tools.exceptions import (
    ToolArgumentError,
    ToolExecutionError,
    ToolResponseError,
)
from structured_agent.tools.registry import ToolNotFoundError, ToolRegistry

# -------------------------------------------------------------------------
# Test Group 1: Happy Paths (Valid Argument -> Valid Execution -> Valid Return)
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_fetch_tool_success() -> None:
    """Test valid async web_fetch tool execution."""
    result = await web_fetch.execute(
        {"url": "https://example.com/docs", "max_length": 500, "extract_mode": "text"}
    )

    assert result.success is True
    assert result.output is not None
    assert result.output.url == "https://example.com/docs"
    assert result.output.status_code == 200
    assert result.error is None
    assert result.execution_time_seconds > 0

    # Test LLM formatting
    llm_output = result.format_for_llm()
    assert "https://example.com/docs" in llm_output
    assert "status_code" in llm_output


@pytest.mark.asyncio
async def test_calculator_tool_success() -> None:
    """Test valid synchronous calculator tool execution (wrapped as async)."""
    # Addition
    res_add = await calculate.execute({"operation": "add", "x": 15.5, "y": 4.5})
    assert res_add.success is True
    assert res_add.output is not None
    assert res_add.output.result == 20.0
    assert res_add.output.formatted_expression == "15.5 + 4.5 = 20.0"

    # Square root
    res_sqrt = await calculate.execute({"operation": "sqrt", "x": 144.0})
    assert res_sqrt.success is True
    assert res_sqrt.output is not None
    assert res_sqrt.output.result == 12.0


@pytest.mark.asyncio
async def test_flaky_service_healthy_mode() -> None:
    """Test flaky tool running in healthy mode returns valid contract output."""
    result = await flaky_service.execute({"request_id": "REQ-1001", "behavior": "healthy"})
    assert result.success is True
    assert result.output is not None
    assert result.output.status == "HEALTHY"
    assert result.output.request_id == "REQ-1001"


# -------------------------------------------------------------------------
# Test Group 2: Failure Class 1 - ToolArgumentError (LLM's Fault)
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_argument_error_regex_pattern_violation() -> None:
    """Test LLM supplying invalid URL pattern triggers ToolArgumentError."""
    result = await web_fetch.execute({"url": "ftp://not-an-http-url"})

    assert result.success is False
    assert result.output is None
    assert isinstance(result.error, ToolArgumentError)
    assert len(result.error.structured_errors) > 0
    assert any(err.field_path == "url" for err in result.error.structured_errors)

    # Verify reflection feedback for LLM
    feedback = result.format_for_llm()
    assert "argument validation failed" in feedback
    assert "Field 'url'" in feedback


@pytest.mark.asyncio
async def test_argument_error_cross_field_validation() -> None:
    """Test division by zero caught during input validation."""
    result = await calculate.execute({"operation": "divide", "x": 10.0, "y": 0.0})

    assert result.success is False
    assert isinstance(result.error, ToolArgumentError)
    assert any("Division by zero is undefined" in err.message for err in result.error.structured_errors)


@pytest.mark.asyncio
async def test_argument_error_missing_required_operand() -> None:
    """Test binary operation missing required operand y."""
    result = await calculate.execute({"operation": "multiply", "x": 10.0})

    assert result.success is False
    assert isinstance(result.error, ToolArgumentError)
    assert any("requires operand 'y'" in err.message for err in result.error.structured_errors)


@pytest.mark.asyncio
async def test_argument_error_with_json_string_input() -> None:
    """Test parsing and validating arguments supplied as a JSON string."""
    raw_str = json.dumps({"operation": "add", "x": "INVALID_FLOAT", "y": 5.0})
    result = await calculate.execute(raw_str)

    assert result.success is False
    assert isinstance(result.error, ToolArgumentError)


@pytest.mark.asyncio
async def test_argument_error_raise_on_error() -> None:
    """Test raise_on_error=True raises ToolArgumentError directly."""
    with pytest.raises(ToolArgumentError, match="invalid arguments"):
        await calculate.execute({"operation": "sqrt", "x": -25.0}, raise_on_error=True)


# -------------------------------------------------------------------------
# Test Group 3: Failure Class 2 - ToolExecutionError (Runtime Fault / Timeout)
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execution_error_runtime_crash() -> None:
    """Test runtime exception inside tool is caught and classified as ToolExecutionError."""
    result = await flaky_service.execute({"request_id": "REQ-1002", "behavior": "runtime_crash"})

    assert result.success is False
    assert result.output is None
    assert isinstance(result.error, ToolExecutionError)
    assert result.error.is_timeout is False
    assert "Unhandled runtime exception" in result.error.message

    # Verify LLM gets safe sanitized error
    llm_msg = result.format_for_llm()
    assert "encountered a runtime error" in llm_msg
    assert "REQ-1002" not in llm_msg  # Does not leak raw unformatted payload


@pytest.mark.asyncio
async def test_execution_error_timeout_enforcement() -> None:
    """Test per-tool timeout enforcement triggers ToolExecutionError with is_timeout=True."""
    # flaky_service has timeout_seconds=0.25; we ask it to sleep for 1.0s
    result = await flaky_service.execute(
        {"request_id": "REQ-1003", "behavior": "simulate_timeout", "timeout_sleep": 1.0}
    )

    assert result.success is False
    assert isinstance(result.error, ToolExecutionError)
    assert result.error.is_timeout is True
    assert "timed out" in result.error.message

    llm_msg = result.format_for_llm()
    assert "timed out before completion" in llm_msg


# -------------------------------------------------------------------------
# Test Group 4: Failure Class 3 - ToolResponseError (Contract Violation)
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_response_error_malformed_return_value() -> None:
    """Test that a tool returning data violating its output contract is blocked."""
    result = await flaky_service.execute({"request_id": "REQ-1004", "behavior": "return_malformed"})

    assert result.success is False
    assert result.output is None  # CRITICAL: malformed data is NEVER passed to the caller/LLM
    assert isinstance(result.error, ToolResponseError)
    assert "violated output schema" in result.error.message
    assert len(result.error.structured_errors) > 0

    # Ensure structured error object can be logged / serialized
    err_dict = result.error.to_dict()
    assert err_dict["error_type"] == "ToolResponseError"
    assert err_dict["tool_name"] == "flaky_service"
    assert len(err_dict["diagnostics"]) > 0

    # Ensure LLM receives a structured error notification without malformed payload
    llm_msg = result.format_for_llm()
    assert "internal contract error" in llm_msg
    assert "MALFORMED_UNAUTHORIZED_STATUS" not in llm_msg


@pytest.mark.asyncio
async def test_response_error_raise_on_error() -> None:
    """Test raise_on_error=True raises ToolResponseError directly."""
    with pytest.raises(ToolResponseError, match="violated output schema"):
        await flaky_service.execute(
            {"request_id": "REQ-1005", "behavior": "return_malformed"},
            raise_on_error=True,
        )


# -------------------------------------------------------------------------
# Test Group 5: ToolRegistry & Schema Generation
# -------------------------------------------------------------------------


def test_tool_registry_registration_and_discovery() -> None:
    """Test registering tools and generating LLM tool definitions."""
    registry = ToolRegistry()
    registry.register(web_fetch)
    registry.register(calculate)
    registry.register(flaky_service)

    assert registry.has("web_fetch")
    assert registry.has("calculator")
    assert registry.has("flaky_service")
    assert registry.list_tools() == ["calculator", "flaky_service", "web_fetch"]

    # Verify auto-generated tool definitions for LLM
    definitions = registry.get_definitions()
    assert len(definitions) == 3

    calc_def = next(d for d in definitions if d["function"]["name"] == "calculator")
    assert calc_def["type"] == "function"
    assert calc_def["function"]["strict"] is True
    assert "operation" in calc_def["function"]["parameters"]["properties"]
    assert "x" in calc_def["function"]["parameters"]["properties"]


@pytest.mark.asyncio
async def test_tool_registry_execute() -> None:
    """Test executing tools via registry interface."""
    registry = ToolRegistry()
    registry.register(calculate)

    result = await registry.execute("calculator", {"operation": "multiply", "x": 6.0, "y": 7.0})
    assert result.success is True
    assert result.output is not None
    assert result.output.result == 42.0

    with pytest.raises(ToolNotFoundError, match="not found in registry"):
        await registry.execute("nonexistent_tool", {})
