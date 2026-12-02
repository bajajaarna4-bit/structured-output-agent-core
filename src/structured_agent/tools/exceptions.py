"""Exception hierarchy for validated tool execution."""

from typing import Any

from structured_agent.schemas.validation import StructuredValidationError


class StructuredToolError(Exception):
    """Base exception for all tool validation and execution errors."""

    def __init__(
        self,
        tool_name: str,
        message: str,
        *,
        structured_errors: list[StructuredValidationError] | None = None,
        raw_payload: Any = None,
    ) -> None:
        super().__init__(f"Tool '{tool_name}': {message}")
        self.tool_name = tool_name
        self.message = message
        self.structured_errors: list[StructuredValidationError] = structured_errors or []
        self.raw_payload = raw_payload

    def to_dict(self) -> dict[str, Any]:
        """Convert error metadata into a structured dictionary."""
        return {
            "error_type": self.__class__.__name__,
            "tool_name": self.tool_name,
            "message": self.message,
            "diagnostics": [
                {
                    "field_path": err.field_path,
                    "error_type": err.error_type,
                    "message": err.message,
                    "input_value": err.input_value,
                }
                for err in self.structured_errors
            ],
            "raw_payload": repr(self.raw_payload) if self.raw_payload is not None else None,
        }

    def to_llm_feedback(self) -> str:
        """Format an actionable feedback message for model self-healing."""
        if not self.structured_errors:
            return f"Error executing tool '{self.tool_name}': {self.message}"

        lines = [f"Tool '{self.tool_name}' argument validation failed:"]
        for err in self.structured_errors:
            lines.append(f"- {err.to_diagnostic_string()}")
        lines.append("Please correct the arguments matching the tool schema and try again.")
        return "\n".join(lines)


class ToolArgumentError(StructuredToolError):
    """Failure Class 1: The LLM supplied invalid arguments violating the tool's input schema.

    Responsibility: LLM fault.
    Handling: Fed directly back to the LLM context so it can correct its call.
    """


class ToolExecutionError(StructuredToolError):
    """Failure Class 2: Runtime fault during tool execution (e.g. network failure, timeout).

    Responsibility: Runtime / Infrastructure fault.
    Handling: Surfaced as execution error with timeout or exception diagnostics.
    """

    def __init__(
        self,
        tool_name: str,
        message: str,
        *,
        cause: Exception | None = None,
        is_timeout: bool = False,
        raw_payload: Any = None,
    ) -> None:
        super().__init__(tool_name, message, raw_payload=raw_payload)
        self.cause = cause
        self.is_timeout = is_timeout

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["is_timeout"] = self.is_timeout
        data["cause"] = repr(self.cause) if self.cause else None
        return data


class ToolResponseError(StructuredToolError):
    """Failure Class 3: The tool's execution returned data violating its declared return schema.

    Responsibility: Tool contract violation.
    Handling: Logged as a contract incident and returned as a structured error object,
              NEVER passed to the LLM or caller unvalidated.
    """
