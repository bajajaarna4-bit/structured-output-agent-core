"""Structured Output Agent public API."""

from structured_agent.core.agent import MaxStepsExceededError, StructuredAgent
from structured_agent.core.config import AgentSettings, get_settings
from structured_agent.core.enforcer import OutputEnforcer
from structured_agent.core.parser import JSONExtractionError, JSONExtractor
from structured_agent.llm.anthropic_adapter import AnthropicAdapter
from structured_agent.llm.mock_adapter import MockLLM
from structured_agent.llm.openai_adapter import OpenAIAdapter
from structured_agent.llm.protocol import LLMClient
from structured_agent.llm.types import ChatMessage, LLMResponse, Role, TokenUsage, ToolCallPayload
from structured_agent.retry.engine import RetryEngine
from structured_agent.retry.exceptions import (
    AttemptRecord,
    RetryEngineError,
    StructuredOutputError,
    TokenBudgetExceededError,
)
from structured_agent.retry.hooks import RetryHooks
from structured_agent.retry.policy import RetryPolicy
from structured_agent.schemas.base import BaseSchema
from structured_agent.schemas.examples import (
    ExtractedInvoice,
    ResearchSummary,
    SupportTicketTriage,
)
from structured_agent.schemas.registry import (
    DuplicateSchemaError,
    SchemaNotFoundError,
    SchemaRegistry,
    SchemaRegistryError,
    default_registry,
)
from structured_agent.schemas.validation import (
    StructuredValidationError,
    ValidationOutcome,
    extract_validation_errors,
)
from structured_agent.tools.base import ToolResult, ValidatedTool, validated_tool
from structured_agent.tools.builtin import calculate, flaky_service, web_fetch
from structured_agent.tools.exceptions import (
    StructuredToolError,
    ToolArgumentError,
    ToolExecutionError,
    ToolResponseError,
)
from structured_agent.tools.registry import ToolNotFoundError, ToolRegistry, default_tool_registry

__version__ = "0.1.0"

__all__ = [
    "AgentSettings",
    "AnthropicAdapter",
    "AttemptRecord",
    "BaseSchema",
    "ChatMessage",
    "DuplicateSchemaError",
    "ExtractedInvoice",
    "JSONExtractionError",
    "JSONExtractor",
    "LLMClient",
    "LLMResponse",
    "MaxStepsExceededError",
    "MockLLM",
    "OpenAIAdapter",
    "OutputEnforcer",
    "ResearchSummary",
    "RetryEngine",
    "RetryEngineError",
    "RetryHooks",
    "RetryPolicy",
    "Role",
    "SchemaNotFoundError",
    "SchemaRegistry",
    "SchemaRegistryError",
    "StructuredAgent",
    "StructuredOutputError",
    "StructuredToolError",
    "StructuredValidationError",
    "SupportTicketTriage",
    "TokenBudgetExceededError",
    "TokenUsage",
    "ToolArgumentError",
    "ToolCallPayload",
    "ToolExecutionError",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolResponseError",
    "ToolResult",
    "ValidatedTool",
    "ValidationOutcome",
    "calculate",
    "default_registry",
    "default_tool_registry",
    "extract_validation_errors",
    "flaky_service",
    "get_settings",
    "validated_tool",
    "web_fetch",
]
