"""FastAPI HTTP gateway for the Structured Output Agent."""

from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

import structured_agent.schemas.examples  # noqa: F401 - registers built-in schemas
from structured_agent.core.agent import StructuredAgent
from structured_agent.core.config import get_settings
from structured_agent.evals.dataset import _base_invoice, _base_research, _base_ticket
from structured_agent.llm.mock_adapter import MockLLM
from structured_agent.logging.context import get_correlation_id
from structured_agent.logging.store import SQLAlchemyValidationFailureStore
from structured_agent.retry.exceptions import StructuredOutputError
from structured_agent.schemas.base import BaseSchema
from structured_agent.schemas.registry import SchemaNotFoundError
from structured_agent.ui import STUDIO_HTML


class RunRequest(BaseModel):
    """Request payload for POST /run."""

    prompt: str = Field(min_length=1, description="User prompt or unstructured input text")
    schema_id: str = Field(
        default="invoice@v2",
        description="Registered schema identifier (e.g. 'invoice@v2', 'ticket@v1')",
    )
    model: str | None = Field(default=None, description="Optional model override")
    request_id: str | None = Field(default=None, description="Optional correlation ID")
    demo_mode: bool = Field(
        default=False,
        description="Run with a scripted MockLLM demonstrating self-healing validation",
    )


class RunSuccessResponse(BaseSchema):
    """Structured success response returned by POST /run."""

    status: str = "success"
    request_id: str
    schema_name: str
    data: dict[str, Any]


class AttemptErrorDetail(BaseSchema):
    """Serializable representation of a single validation error in an attempt."""

    field_path: str
    error_type: str
    message: str


class AttemptHistoryItem(BaseSchema):
    """Serializable representation of a single retry attempt."""

    attempt_number: int
    model: str
    temperature: float
    raw_output: str
    duration_seconds: float
    total_tokens: int
    errors: list[AttemptErrorDetail]


class RunErrorResponse(BaseSchema):
    """Structured error body returned when validation fails after all retries."""

    status: str = "error"
    error_type: str
    request_id: str
    schema_name: str
    cumulative_tokens: int
    message: str
    attempts: list[AttemptHistoryItem]


def create_app(agent: StructuredAgent | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Structured Output Agent API",
        version="0.1.0",
        description="Production-grade LLM agent guaranteeing Pydantic v2 schema adherence.",
    )
    application.state.agent = agent

    @application.get("/", response_class=HTMLResponse)
    async def root() -> HTMLResponse:
        """Serve the interactive Structured Output Agent Studio Web UI."""
        return HTMLResponse(content=STUDIO_HTML)

    @application.get("/api/info")
    async def api_info() -> dict[str, Any]:
        """Service metadata JSON endpoint."""
        return {
            "service": "Structured Output Agent API",
            "version": "0.1.0",
            "status": "ok",
            "endpoints": {
                "ui": "/",
                "health": "/health",
                "run": "/run",
                "failures": "/failures",
                "docs": "/docs",
            },
        }

    @application.get("/failures")
    async def get_failures(request: Request) -> dict[str, Any]:
        """Return validation failure and retry recovery analytics."""
        injected_agent: StructuredAgent | None = getattr(request.app.state, "agent", None)
        store = (
            injected_agent.store
            if injected_agent
            else SQLAlchemyValidationFailureStore(db_url=get_settings().db_url)
        )
        await store.initialize()
        try:
            return {
                "retry_success_rate": await store.get_retry_success_rate(),
                "per_model_failures": await store.get_per_model_failure_rates(),
                "top_failing_fields": await store.get_top_failing_fields(limit=5),
                "top_error_types": await store.get_top_error_types(limit=5),
            }
        finally:
            if injected_agent is None:
                await store.close()

    @application.get("/health")
    async def health() -> dict[str, str]:
        """Liveness check endpoint."""
        return {"status": "ok"}

    @application.post("/run", response_model=RunSuccessResponse)
    async def run_agent(payload: RunRequest, request: Request) -> JSONResponse:
        """Execute the Structured Output Agent and return validated output or attempt history."""
        import json

        injected_agent: StructuredAgent | None = getattr(request.app.state, "agent", None)
        if injected_agent is not None:
            active_agent = injected_agent
        elif payload.demo_mode:
            demo_payload_map = {
                "invoice@v2": _base_invoice(),
                "ticket@v1": _base_ticket(),
                "research@v1": _base_research(),
            }
            valid_dict = demo_payload_map.get(payload.schema_id, _base_invoice())
            demo_llm = MockLLM(
                responses=[
                    '{"invalid_demo_field": "triggers_self_healing_retry"}',
                    json.dumps(valid_dict),
                ],
                default_model="mock-demo-v1",
            )
            active_agent = StructuredAgent(client=demo_llm)
        else:
            active_agent = StructuredAgent()
        req_id = payload.request_id or get_correlation_id()

        try:
            target_schema: type[BaseModel] = active_agent.resolve_schema(payload.schema_id)
        except SchemaNotFoundError as err:
            if injected_agent is None:
                await active_agent.store.close()
            raise HTTPException(status_code=404, detail=str(err)) from err

        try:
            result = await active_agent.run(
                prompt=payload.prompt,
                output_schema=target_schema,
                request_id=req_id,
                model=payload.model,
            )
            success_body = RunSuccessResponse(
                request_id=req_id,
                schema_name=target_schema.__name__,
                data=result.model_dump(mode="json"),
            )
            return JSONResponse(status_code=200, content=success_body.model_dump(mode="json"))

        except StructuredOutputError as err:
            attempt_items = [
                AttemptHistoryItem(
                    attempt_number=att.attempt_number,
                    model=att.model,
                    temperature=att.temperature,
                    raw_output=att.raw_output,
                    duration_seconds=att.duration_seconds,
                    total_tokens=att.tokens.total_tokens,
                    errors=[
                        AttemptErrorDetail(
                            field_path=e.field_path,
                            error_type=e.error_type,
                            message=e.message,
                        )
                        for e in att.errors
                    ],
                )
                for att in err.attempts
            ]
            error_body = RunErrorResponse(
                error_type="StructuredOutputError",
                request_id=req_id,
                schema_name=err.schema_name,
                cumulative_tokens=err.cumulative_tokens,
                message=str(err),
                attempts=attempt_items,
            )
            return JSONResponse(status_code=422, content=error_body.model_dump(mode="json"))

        except Exception as err:
            status_code = 503 if "MockLLM" in str(err) or "api_key" in str(err).lower() else 500
            error_body = RunErrorResponse(
                error_type=type(err).__name__,
                request_id=req_id,
                schema_name=target_schema.__name__,
                cumulative_tokens=0,
                message=(
                    f"{err} (Configure AGENT_PROVIDER=openai|anthropic and API key in environment variables.)"
                    if status_code == 503
                    else str(err)
                ),
                attempts=[],
            )
            return JSONResponse(status_code=status_code, content=error_body.model_dump(mode="json"))

        finally:
            if injected_agent is None:
                await active_agent.store.close()

    return application


app = create_app()
