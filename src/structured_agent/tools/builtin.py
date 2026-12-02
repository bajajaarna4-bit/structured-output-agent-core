"""Built-in demo tools: web-fetch, calculator, and a deliberately flaky tool."""

import asyncio
import math
from typing import Any, Literal

from pydantic import Field, model_validator

from structured_agent.schemas.base import BaseSchema
from structured_agent.tools.base import ValidatedTool, validated_tool

# -------------------------------------------------------------------------
# Tool 1: Web Fetch Tool
# -------------------------------------------------------------------------


class WebFetchInput(BaseSchema):
    """Input parameters for fetching web resources."""

    url: str = Field(
        pattern=r"^https?://[^\s]+$",
        description="Target HTTP or HTTPS URL to retrieve",
    )
    max_length: int = Field(
        default=2000,
        gt=0,
        le=50000,
        description="Maximum characters of extracted content to return",
    )
    extract_mode: Literal["text", "summary"] = Field(
        default="text",
        description="Extraction processing format",
    )


class WebFetchOutput(BaseSchema):
    """Validated response from web fetch operation."""

    url: str
    status_code: int = Field(ge=100, le=599)
    title: str | None = None
    content: str
    truncated: bool
    content_length: int


@validated_tool(
    args_schema=WebFetchInput,
    return_schema=WebFetchOutput,
    name="web_fetch",
    description="Retrieve and extract clean text content from a web URL.",
    timeout_seconds=10.0,
)
async def web_fetch(
    url: str,
    max_length: int = 2000,
    extract_mode: Literal["text", "summary"] = "text",
) -> WebFetchOutput:
    """Fetch URL and return structured content."""
    # Deterministic simulation for common domains or testing
    content_text = f"Content retrieved from {url}. Mode: {extract_mode}. Simulation content."
    truncated = len(content_text) > max_length
    final_content = content_text[:max_length]

    return WebFetchOutput(
        url=url,
        status_code=200,
        title="Simulated Document",
        content=final_content,
        truncated=truncated,
        content_length=len(final_content),
    )


# -------------------------------------------------------------------------
# Tool 2: Calculator Tool
# -------------------------------------------------------------------------


class CalculatorInput(BaseSchema):
    """Input parameters for arithmetic calculations."""

    operation: Literal["add", "subtract", "multiply", "divide", "power", "sqrt"]
    x: float
    y: float | None = None

    @model_validator(mode="after")
    def validate_operands(self) -> "CalculatorInput":
        """Cross-operand validation for specific mathematical operators."""
        binary_ops = ("add", "subtract", "multiply", "divide", "power")
        if self.operation in binary_ops and self.y is None:
            raise ValueError(f"Operation '{self.operation}' requires operand 'y'")

        if self.operation == "divide" and self.y == 0.0:
            raise ValueError("Division by zero is undefined")

        if self.operation == "sqrt":
            if self.x < 0.0:
                raise ValueError("Square root of negative number is undefined in real numbers")
            if self.y is not None:
                raise ValueError("Unary operation 'sqrt' does not accept operand 'y'")

        return self


class CalculatorOutput(BaseSchema):
    """Validated arithmetic calculation result."""

    operation: str
    x: float
    y: float | None = None
    result: float
    formatted_expression: str


@validated_tool(
    args_schema=CalculatorInput,
    return_schema=CalculatorOutput,
    name="calculator",
    description="Execute precision mathematical arithmetic calculations.",
    timeout_seconds=2.0,
)
def calculate(
    operation: Literal["add", "subtract", "multiply", "divide", "power", "sqrt"],
    x: float,
    y: float | None = None,
) -> CalculatorOutput:
    """Perform mathematical calculation synchronously."""
    match operation:
        case "add":
            assert y is not None
            res = x + y
            expr = f"{x} + {y} = {res}"
        case "subtract":
            assert y is not None
            res = x - y
            expr = f"{x} - {y} = {res}"
        case "multiply":
            assert y is not None
            res = x * y
            expr = f"{x} * {y} = {res}"
        case "divide":
            assert y is not None
            res = x / y
            expr = f"{x} / {y} = {res}"
        case "power":
            assert y is not None
            res = math.pow(x, y)
            expr = f"{x} ^ {y} = {res}"
        case "sqrt":
            res = math.sqrt(x)
            expr = f"sqrt({x}) = {res}"

    return CalculatorOutput(
        operation=operation,
        x=x,
        y=y,
        result=res,
        formatted_expression=expr,
    )


# -------------------------------------------------------------------------
# Tool 3: Deliberately Flaky Service Tool (for contract & failure testing)
# -------------------------------------------------------------------------


class FlakyServiceInput(BaseSchema):
    """Input parameters for testing tool error classification."""

    request_id: str = Field(min_length=3, max_length=50)
    behavior: Literal["healthy", "return_malformed", "runtime_crash", "simulate_timeout"] = "healthy"
    timeout_sleep: float = Field(default=1.0, ge=0.0)


class FlakyServiceOutput(BaseSchema):
    """Strict contract for flaky service output."""

    request_id: str
    status: Literal["HEALTHY", "DEGRADED"]
    processed_at: str
    metrics: dict[str, float]


@validated_tool(
    args_schema=FlakyServiceInput,
    return_schema=FlakyServiceOutput,
    name="flaky_service",
    description="Simulates downstream service conditions (healthy, malformed return, crash, timeout).",
    timeout_seconds=0.25,
)
async def flaky_service(
    request_id: str,
    behavior: Literal["healthy", "return_malformed", "runtime_crash", "simulate_timeout"] = "healthy",
    timeout_sleep: float = 1.0,
) -> Any:
    """Tool that exhibits controlled faults to verify failure class segregation."""
    if behavior == "simulate_timeout":
        await asyncio.sleep(timeout_sleep)
        return {"request_id": request_id, "status": "HEALTHY"}

    if behavior == "runtime_crash":
        raise RuntimeError("Simulated unhandled database connection crash")

    if behavior == "return_malformed":
        # Deliberately violate contract: return int for request_id, bad status, missing processed_at
        return {
            "request_id": 99999,  # Type violation under strict mode
            "status": "MALFORMED_UNAUTHORIZED_STATUS",  # Literal violation
            "extraneous_unregistered_field": True,  # Extra forbidden violation
        }

    # Healthy behavior
    return FlakyServiceOutput(
        request_id=request_id,
        status="HEALTHY",
        processed_at="2026-12-01T00:00:00Z",
        metrics={"latency_ms": 12.4, "uptime": 0.999},
    )


__all__ = [
    "CalculatorInput",
    "CalculatorOutput",
    "FlakyServiceInput",
    "FlakyServiceOutput",
    "ValidatedTool",
    "WebFetchInput",
    "WebFetchOutput",
    "calculate",
    "flaky_service",
    "web_fetch",
]
