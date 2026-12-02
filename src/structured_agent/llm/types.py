"""Message, usage, and response data structures for LLM provider adapters."""

from enum import StrEnum
from typing import Any

from pydantic import Field

from structured_agent.schemas.base import BaseSchema


class Role(StrEnum):
    """Conversation participant role."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolCallPayload(BaseSchema):
    """A tool invocation requested by the model."""

    id: str
    name: str
    arguments: str  # JSON-encoded arguments string


class ChatMessage(BaseSchema):
    """Normalized chat message."""

    role: Role
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCallPayload] | None = None


class TokenUsage(BaseSchema):
    """Token consumption accounting."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @classmethod
    def calculate(cls, prompt_tokens: int, completion_tokens: int) -> "TokenUsage":
        """Convenience factory calculating total tokens."""
        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )


class LLMResponse(BaseSchema):
    """Normalized response returned by any LLM provider adapter."""

    content: str
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: str = "stop"
    tool_calls: list[ToolCallPayload] = Field(default_factory=list)
    raw_response: dict[str, Any] = Field(default_factory=dict)
