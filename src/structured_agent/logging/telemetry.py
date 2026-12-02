"""Optional OpenTelemetry tracing integration for validation attempts."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

try:
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    _HAS_OTEL = True
except ImportError:
    _HAS_OTEL = False


@asynccontextmanager
async def trace_validation_attempt(
    schema_name: str,
    attempt: int,
    model: str,
    request_id: str,
) -> AsyncIterator[dict[str, Any]]:
    """Context manager wrapping a validation attempt in an OpenTelemetry span if available."""
    span_attributes: dict[str, Any] = {
        "agent.schema": schema_name,
        "agent.attempt": attempt,
        "agent.model": model,
        "agent.request_id": request_id,
    }

    if not _HAS_OTEL:
        yield span_attributes
        return

    tracer = trace.get_tracer("structured_agent", "0.1.0")
    with tracer.start_as_current_span(
        f"structured_agent.validation_attempt.{schema_name}",
        attributes=span_attributes,
    ) as span:
        try:
            yield span_attributes
            # Transfer attributes set during the attempt
            for k, v in span_attributes.items():
                if isinstance(v, (str, bool, int, float)) or (isinstance(v, list) and all(isinstance(i, str) for i in v)):
                    span.set_attribute(k, v)

            if span_attributes.get("validation.success"):
                span.set_status(Status(StatusCode.OK))
            else:
                span.set_status(Status(StatusCode.ERROR, description="Validation failed"))
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, description=str(exc)))
            raise
