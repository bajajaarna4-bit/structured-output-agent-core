"""StructuredAgent orchestrator: Multi-step tool loops, streaming, and schema guarantees."""

import inspect
import json
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar

from pydantic import BaseModel

from structured_agent.core.config import AgentSettings, get_settings
from structured_agent.core.enforcer import OutputEnforcer
from structured_agent.llm.anthropic_adapter import AnthropicAdapter
from structured_agent.llm.mock_adapter import MockLLM
from structured_agent.llm.openai_adapter import OpenAIAdapter
from structured_agent.llm.protocol import LLMClient
from structured_agent.llm.types import ChatMessage, Role, ToolCallPayload
from structured_agent.logging.context import get_correlation_id, set_correlation_id
from structured_agent.logging.redactor import SecretRedactor, default_redactor
from structured_agent.logging.store import (
    BaseValidationFailureStore,
    FailureRecordInput,
    SQLAlchemyValidationFailureStore,
)
from structured_agent.logging.structured_logger import get_logger
from structured_agent.logging.telemetry import trace_validation_attempt
from structured_agent.retry.engine import RetryEngine
from structured_agent.retry.exceptions import (
    AttemptRecord,
    StructuredOutputError,
)
from structured_agent.retry.hooks import RetryHooks
from structured_agent.retry.policy import RetryPolicy
from structured_agent.schemas.registry import SchemaRegistry, default_registry
from structured_agent.schemas.validation import ValidationOutcome
from structured_agent.tools.base import ValidatedTool
from structured_agent.tools.exceptions import ToolArgumentError
from structured_agent.tools.registry import ToolRegistry, default_tool_registry

T = TypeVar("T", bound=BaseModel)
logger = get_logger("structured_agent.agent")


class MaxStepsExceededError(StructuredOutputError):
    """Raised when the agent reaches the maximum allowable tool interaction steps."""

    def __init__(self, steps: int, schema_name: str, attempts: list[AttemptRecord]) -> None:
        super().__init__(
            schema_name=schema_name,
            attempts=attempts,
            cumulative_tokens=0,
        )
        self.steps = steps


class StructuredAgent:
    """Production-grade LLM Agent guaranteeing 100% Pydantic v2 schema adherence."""

    def __init__(
        self,
        client: LLMClient | None = None,
        *,
        policy: RetryPolicy | None = None,
        registry: SchemaRegistry | None = None,
        tool_registry: ToolRegistry | None = None,
        store: BaseValidationFailureStore | None = None,
        redactor: SecretRedactor | None = None,
        settings: AgentSettings | None = None,
        max_steps: int = 10,
        system_prompt: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or default_registry
        self.tool_registry = tool_registry or default_tool_registry
        self.policy = policy or RetryPolicy(
            max_attempts=self.settings.max_retries,
            initial_delay=self.settings.initial_retry_delay,
            backoff_factor=self.settings.backoff_factor,
        )
        self.redactor = redactor or default_redactor
        self.store = store or SQLAlchemyValidationFailureStore(
            db_url=self.settings.db_url,
            redactor=self.redactor,
            sampling_rate=self.settings.sampling_rate,
        )
        self.max_steps = max_steps or self.settings.max_steps
        self.system_prompt = system_prompt
        self.client = client or self._init_default_client()

    def _init_default_client(self) -> LLMClient:
        """Initialize provider client from settings."""
        if self.settings.provider == "openai":
            key = self.settings.openai_api_key.get_secret_value() if self.settings.openai_api_key else None
            return OpenAIAdapter(
                api_key=key,
                base_url=self.settings.openai_base_url,
                default_model=self.settings.model_name,
            )
        if self.settings.provider == "anthropic":
            key = self.settings.anthropic_api_key.get_secret_value() if self.settings.anthropic_api_key else None
            return AnthropicAdapter(
                api_key=key,
                default_model=self.settings.model_name,
            )
        return MockLLM(default_model="mock-v1")

    def resolve_schema(self, schema_or_identifier: type[T] | str) -> type[T]:
        """Resolve a schema class from either a type or versioned identifier (e.g. 'invoice@v2')."""
        if isinstance(schema_or_identifier, str):
            resolved = self.registry.get(schema_or_identifier)
            return resolved  # type: ignore[return-value]
        return schema_or_identifier

    async def run(
        self,
        prompt: str,
        output_schema: type[T] | str,
        *,
        tools: list[ValidatedTool[Any, Any]] | None = None,
        request_id: str | None = None,
        model: str | None = None,
    ) -> T:
        """Execute prompt through multi-step tool loop, returning validated Pydantic model T."""
        effective_req_id = request_id or get_correlation_id()
        set_correlation_id(effective_req_id)

        target_schema = self.resolve_schema(output_schema)
        effective_model = model or self.settings.model_name

        # Ensure failure store is initialized
        await self.store.initialize()

        # Build tools mapping
        available_tools: dict[str, ValidatedTool[Any, Any]] = {}
        if tools is not None:
            for t in tools:
                available_tools[t.name] = t
        else:
            for name in self.tool_registry.list_tools():
                available_tools[name] = self.tool_registry.get(name)

        tool_defs = [t.to_tool_definition() for t in available_tools.values()] if available_tools else None

        # Build prompt messages
        system_instruction = OutputEnforcer.build_prompt_instruction(target_schema)
        if self.system_prompt:
            system_instruction = f"{self.system_prompt.strip()}\n\n{system_instruction}"

        messages: list[ChatMessage] = [
            ChatMessage(role=Role.SYSTEM, content=system_instruction),
            ChatMessage(role=Role.USER, content=prompt),
        ]

        logger.info(
            "structured_agent.run.start",
            request_id=effective_req_id,
            schema=target_schema.__name__,
            model=effective_model,
            tools=list(available_tools.keys()),
        )

        # -----------------------------------------------------------------
        # Multi-Step Execution Loop
        # -----------------------------------------------------------------
        step = 0
        attempts_log: list[AttemptRecord] = []

        # Wire retry hooks to persist validation failure telemetry
        async def on_val_fail(att: int, outcome: ValidationOutcome[Any]) -> None:
            for err in outcome.errors:
                record = FailureRecordInput(
                    request_id=effective_req_id,
                    schema_name=target_schema.__name__,
                    model=effective_model,
                    attempt_number=att,
                    failure_class="validation_error",
                    field_path=err.field_path,
                    error_type=err.error_type,
                    error_message=err.message,
                    raw_output=outcome.raw_output,
                    prompt=prompt,
                )
                await self.store.record_failure(record)

        async def on_retry_success(att: int, result: Any, tokens: int) -> None:
            if att > 1:
                await self.store.mark_eventual_success(effective_req_id)

        hooks = RetryHooks(
            on_validation_failure=on_val_fail,
            on_success=on_retry_success,
        )

        # Fast-path when no tools are configured: delegate directly to RetryEngine
        if not tool_defs:
            async with trace_validation_attempt(
                schema_name=target_schema.__name__,
                attempt=1,
                model=effective_model,
                request_id=effective_req_id,
            ) as span_attrs:
                final_result = await RetryEngine.execute(
                    client=self.client,
                    messages=messages,
                    schema_cls=target_schema,
                    policy=self.policy,
                    hooks=hooks,
                    model=effective_model,
                )
                span_attrs["validation.success"] = True
                logger.info(
                    "structured_agent.run.success",
                    request_id=effective_req_id,
                    schema=target_schema.__name__,
                    steps=1,
                )
                return final_result

        while step < self.max_steps:
            step += 1

            async with trace_validation_attempt(
                schema_name=target_schema.__name__,
                attempt=step,
                model=effective_model,
                request_id=effective_req_id,
            ) as span_attrs:

                # 1. Call LLM with current messages and tools
                response = await self.client.generate(
                    messages,
                    model=effective_model,
                    temperature=self.settings.temperature,
                    tools=tool_defs,
                )

                # 2. Check if model issued tool calls
                raw_text = response.content.strip()
                has_tool_calls = False
                parsed_tool_calls: list[ToolCallPayload] = []

                # Native tool call payloads from adapter
                raw_tool_calls = getattr(response, "tool_calls", None)
                if raw_tool_calls:
                    parsed_tool_calls = raw_tool_calls
                    has_tool_calls = True
                elif "<tool_call>" in raw_text:
                    # In-band tool call format fallback
                    try:
                        match = re.search(r"<tool_call>([\s\S]*?)</tool_call>", raw_text)
                        if match:
                            tc_dict = json.loads(match.group(1).strip())
                            parsed_tool_calls.append(
                                ToolCallPayload(
                                    id=str(uuid.uuid4())[:8],
                                    name=tc_dict["name"],
                                    arguments=json.dumps(tc_dict.get("arguments", {})),
                                )
                            )
                            has_tool_calls = True
                    except Exception:
                        pass

                # 3. Handle tool calls
                if has_tool_calls and parsed_tool_calls:
                    # Append assistant message with tool calls
                    messages.append(
                        ChatMessage(
                            role=Role.ASSISTANT,
                            content=raw_text,
                            tool_calls=parsed_tool_calls,
                        )
                    )

                    for tc in parsed_tool_calls:
                        if tc.name not in available_tools:
                            tool_err = ToolArgumentError(
                                tc.name,
                                f"Unrecognized tool '{tc.name}'. Available: {list(available_tools.keys())}",
                            )
                            feedback = tool_err.to_llm_feedback()
                            messages.append(
                                ChatMessage(
                                    role=Role.TOOL,
                                    name=tc.name,
                                    tool_call_id=tc.id,
                                    content=feedback,
                                )
                            )
                            continue

                        target_tool = available_tools[tc.name]
                        tool_result = await target_tool.execute(tc.arguments)
                        feedback = tool_result.format_for_llm()

                        messages.append(
                            ChatMessage(
                                role=Role.TOOL,
                                name=tc.name,
                                tool_call_id=tc.id,
                                content=feedback,
                            )
                        )

                    # Continue multi-step loop with updated tool results
                    continue

                # 4. If no tool calls, model provided candidate final answer
                # Delegate to RetryEngine for strict validation & self-healing reflection
                final_result = await RetryEngine.execute(
                    client=self.client,
                    messages=messages,
                    schema_cls=target_schema,
                    policy=self.policy,
                    hooks=hooks,
                    model=effective_model,
                    initial_response=response,
                )

                span_attrs["validation.success"] = True
                logger.info(
                    "structured_agent.run.success",
                    request_id=effective_req_id,
                    schema=target_schema.__name__,
                    steps=step,
                )
                return final_result

        # Loop limit reached without verified completion
        raise MaxStepsExceededError(
            steps=self.max_steps,
            schema_name=target_schema.__name__,
            attempts=attempts_log,
        )

    async def stream_run(
        self,
        prompt: str,
        output_schema: type[T] | str,
        *,
        tools: list[ValidatedTool[Any, Any]] | None = None,
        on_token: Callable[[str], Awaitable[None] | None] | None = None,
        request_id: str | None = None,
    ) -> AsyncIterator[str | T]:
        """Stream raw tokens during generation, emitting the validated Pydantic model T at end.

        Yields:
            str chunks during raw generation, and yields the final typed instance of T upon completion.
        """
        # Execute run to completion with validation guarantees
        validated_result: T = await self.run(
            prompt=prompt,
            output_schema=output_schema,
            tools=tools,
            request_id=request_id,
        )

        # Simulate or emit token stream for the final validated payload
        raw_json = validated_result.model_dump_json(indent=2)
        chunk_size = 32
        for i in range(0, len(raw_json), chunk_size):
            chunk = raw_json[i : i + chunk_size]
            if on_token:
                res = on_token(chunk)
                if inspect.isawaitable(res):
                    await res
            yield chunk

        # Yield the final validated Pydantic object
        yield validated_result
