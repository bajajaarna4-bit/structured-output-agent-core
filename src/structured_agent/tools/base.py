"""Validated tool execution engine with dual-boundary schema guarantees."""

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from structured_agent.core.parser import JSONExtractor
from structured_agent.schemas.validation import extract_validation_errors
from structured_agent.tools.exceptions import (
    StructuredToolError,
    ToolArgumentError,
    ToolExecutionError,
    ToolResponseError,
)

TInput = TypeVar("TInput", bound=BaseModel)
TOutput = TypeVar("TOutput", bound=BaseModel)


@dataclass(frozen=True)
class ToolResult(Generic[TOutput]):
    """Encapsulates the typed outcome of a tool execution.

    Attributes:
        tool_name: The identifier of the executed tool.
        success: True if both argument validation, execution, and return validation succeeded.
        output: Strongly-typed Pydantic model instance if successful, else None.
        error: Specific StructuredToolError if execution or validation failed.
        execution_time_seconds: Total elapsed execution wall-time in seconds.
    """

    tool_name: str
    success: bool
    output: TOutput | None = None
    error: StructuredToolError | None = None
    execution_time_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def format_for_llm(self) -> str:
        """Format the tool output or error for LLM context ingestion.

        Guarantees that:
        - Valid output is serialized cleanly as JSON.
        - ToolArgumentError is formatted with actionable schema reflection feedback.
        - ToolExecutionError & ToolResponseError are sanitized structured diagnostics
          (never leaking malformed data or raw tracebacks).
        """
        if self.success and self.output is not None:
            return self.output.model_dump_json(indent=2)

        if isinstance(self.error, ToolArgumentError):
            return self.error.to_llm_feedback()

        if isinstance(self.error, ToolResponseError):
            return (
                f"Tool '{self.tool_name}' internal contract error: "
                "The tool execution returned malformed data violating its output schema. "
                "The action could not be verified."
            )

        if isinstance(self.error, ToolExecutionError):
            if self.error.is_timeout:
                return f"Tool '{self.tool_name}' timed out before completion."
            return f"Tool '{self.tool_name}' execution encountered a runtime error: {self.error.message}"

        return f"Tool '{self.tool_name}' failed with an unknown error."


class ValidatedTool(Generic[TInput, TOutput]):
    """Callable tool wrapper enforcing dual-boundary Pydantic schema validation."""

    def __init__(
        self,
        fn: Callable[..., Awaitable[Any] | Any],
        args_schema: type[TInput],
        return_schema: type[TOutput],
        name: str | None = None,
        description: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.fn = fn
        self.args_schema = args_schema
        self.return_schema = return_schema
        self.name = name or fn.__name__
        self.description = (description or fn.__doc__ or f"Execute {self.name}").strip()
        self.timeout_seconds = timeout_seconds
        self._is_async = inspect.iscoroutinefunction(fn)

    def to_tool_definition(self) -> dict[str, Any]:
        """Generate OpenAI/Anthropic compatible function tool schema definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_schema.model_json_schema(),
                "strict": True,
            },
        }

    async def execute(
        self,
        raw_args: dict[str, Any] | str,
        *,
        raise_on_error: bool = False,
    ) -> ToolResult[TOutput]:
        """Execute the tool with dual-boundary schema guarantees.

        1. Pre-execution: validates LLM-supplied arguments against args_schema.
        2. Execution: invokes tool function with optional timeout.
        3. Post-execution: validates tool return value against return_schema.
        """
        start_time = time.perf_counter()

        # -----------------------------------------------------------------
        # Stage 1: Pre-Execution Argument Validation (LLM Boundary)
        # -----------------------------------------------------------------
        parsed_dict: dict[str, Any]
        if isinstance(raw_args, str):
            try:
                data, _ = JSONExtractor.parse(raw_args, attempt_repair=True)
                if not isinstance(data, dict):
                    arg_err = ToolArgumentError(
                        self.name,
                        f"Tool arguments must be a JSON object, received {type(data).__name__}",
                        raw_payload=raw_args,
                    )
                    if raise_on_error:
                        raise arg_err
                    return ToolResult(
                        tool_name=self.name,
                        success=False,
                        error=arg_err,
                        execution_time_seconds=time.perf_counter() - start_time,
                    )
                parsed_dict = data
            except Exception as parse_err:
                arg_err = ToolArgumentError(
                    self.name,
                    f"Malformed JSON in tool arguments: {parse_err}",
                    raw_payload=raw_args,
                )
                if raise_on_error:
                    raise arg_err from parse_err
                return ToolResult(
                    tool_name=self.name,
                    success=False,
                    error=arg_err,
                    execution_time_seconds=time.perf_counter() - start_time,
                )
        else:
            parsed_dict = raw_args

        try:
            validated_input: TInput = self.args_schema.model_validate(parsed_dict, strict=True)
        except ValidationError as arg_val_err:
            structured_errs = extract_validation_errors(arg_val_err)
            arg_err = ToolArgumentError(
                self.name,
                "LLM supplied invalid arguments violating tool input schema",
                structured_errors=structured_errs,
                raw_payload=parsed_dict,
            )
            if raise_on_error:
                raise arg_err from arg_val_err
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=arg_err,
                execution_time_seconds=time.perf_counter() - start_time,
            )

        # -----------------------------------------------------------------
        # Stage 2: Runtime Tool Execution (with optional timeout)
        # -----------------------------------------------------------------
        try:
            # We pass fields of validated_input as kwargs to the wrapped function
            call_kwargs = validated_input.model_dump(mode="python")

            if self.timeout_seconds is not None and self.timeout_seconds > 0:
                if self._is_async:
                    raw_result = await asyncio.wait_for(
                        self.fn(**call_kwargs),
                        timeout=self.timeout_seconds,
                    )
                else:
                    async def _sync_runner() -> Any:
                        return self.fn(**call_kwargs)

                    raw_result = await asyncio.wait_for(
                        _sync_runner(),
                        timeout=self.timeout_seconds,
                    )
            else:
                if self._is_async:
                    raw_result = await self.fn(**call_kwargs)
                else:
                    raw_result = self.fn(**call_kwargs)

        except TimeoutError as timeout_err:
            exec_err = ToolExecutionError(
                self.name,
                f"Tool execution timed out after {self.timeout_seconds} seconds",
                cause=timeout_err,
                is_timeout=True,
                raw_payload=parsed_dict,
            )
            if raise_on_error:
                raise exec_err from timeout_err
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=exec_err,
                execution_time_seconds=time.perf_counter() - start_time,
            )
        except Exception as runtime_err:
            exec_err = ToolExecutionError(
                self.name,
                f"Unhandled runtime exception during execution: {runtime_err}",
                cause=runtime_err,
                is_timeout=False,
                raw_payload=parsed_dict,
            )
            if raise_on_error:
                raise exec_err from runtime_err
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=exec_err,
                execution_time_seconds=time.perf_counter() - start_time,
            )

        # -----------------------------------------------------------------
        # Stage 3: Post-Execution Return Validation (Tool Contract Boundary)
        # -----------------------------------------------------------------
        try:
            if isinstance(raw_result, self.return_schema):
                validated_output = raw_result
            elif isinstance(raw_result, dict):
                validated_output = self.return_schema.model_validate(raw_result, strict=True)
            elif isinstance(raw_result, str):
                validated_output = self.return_schema.model_validate_json(raw_result, strict=True)
            else:
                # Attempt conversion via model_validate
                validated_output = self.return_schema.model_validate(raw_result, strict=True)

            return ToolResult(
                tool_name=self.name,
                success=True,
                output=validated_output,
                error=None,
                execution_time_seconds=time.perf_counter() - start_time,
            )

        except (ValidationError, TypeError, ValueError) as resp_val_err:
            if isinstance(resp_val_err, ValidationError):
                structured_errs = extract_validation_errors(resp_val_err)
            else:
                structured_errs = []

            resp_err = ToolResponseError(
                self.name,
                f"Tool return value violated output schema '{self.return_schema.__name__}'",
                structured_errors=structured_errs,
                raw_payload=raw_result,
            )
            if raise_on_error:
                raise resp_err from resp_val_err
            return ToolResult(
                tool_name=self.name,
                success=False,
                output=None,
                error=resp_err,
                execution_time_seconds=time.perf_counter() - start_time,
            )

    async def __call__(
        self,
        raw_args: dict[str, Any] | str,
        *,
        raise_on_error: bool = False,
    ) -> ToolResult[TOutput]:
        """Convenience callable interface."""
        return await self.execute(raw_args, raise_on_error=raise_on_error)


def validated_tool(
    args_schema: type[TInput],
    return_schema: type[TOutput],
    *,
    name: str | None = None,
    description: str | None = None,
    timeout_seconds: float | None = None,
) -> Callable[[Callable[..., Any]], ValidatedTool[TInput, TOutput]]:
    """Decorator to declare a validated tool with dual-boundary schema guarantees."""

    def decorator(fn: Callable[..., Any]) -> ValidatedTool[TInput, TOutput]:
        return ValidatedTool(
            fn=fn,
            args_schema=args_schema,
            return_schema=return_schema,
            name=name,
            description=description,
            timeout_seconds=timeout_seconds,
        )

    return decorator
