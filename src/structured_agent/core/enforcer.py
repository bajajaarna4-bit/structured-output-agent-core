"""OutputEnforcer: Schema injection, JSON extraction, and strict validation."""

import json
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from structured_agent.core.parser import JSONExtractionError, JSONExtractor
from structured_agent.schemas.validation import (
    StructuredValidationError,
    ValidationOutcome,
    extract_validation_errors,
)

T = TypeVar("T", bound=BaseModel)


class OutputEnforcer:
    """Enforces strict Pydantic v2 schema compliance on model and tool outputs.

    Responsibilities:
    1. Generates JSON Schema payloads for native structured outputs (OpenAI/Anthropic).
    2. Generates system prompt instructions for prompt-based fallback schemas.
    3. Extracts and repairs JSON from messy, fenced, or truncated LLM outputs.
    4. Validates payloads strictly with `model_validate_json(strict=True)`.
    5. Returns typed `ValidationOutcome[T]` with structured diagnostic error traces.
    """

    @staticmethod
    def to_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
        """Convert a Pydantic model class to its OpenAPI/JSON Schema representation."""
        return model_cls.model_json_schema()

    @classmethod
    def build_native_tool_definition(
        cls,
        model_cls: type[BaseModel],
        tool_name: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Generate a native function/tool-calling definition with strict schema."""
        name = tool_name or model_cls.__name__
        desc = description or model_cls.__doc__ or f"Structured output schema for {name}"
        schema = cls.to_json_schema(model_cls)

        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc.strip(),
                "parameters": schema,
                "strict": True,
            },
        }

    @classmethod
    def build_native_response_format(
        cls,
        model_cls: type[BaseModel],
        schema_name: str | None = None,
    ) -> dict[str, Any]:
        """Generate OpenAI-compatible response_format payload for structured outputs."""
        name = schema_name or model_cls.__name__
        schema = cls.to_json_schema(model_cls)

        return {
            "type": "json_schema",
            "json_schema": {
                "name": name,
                "strict": True,
                "schema": schema,
            },
        }

    @classmethod
    def build_prompt_instruction(
        cls,
        model_cls: type[BaseModel],
        *,
        include_schema: bool = True,
    ) -> str:
        """Generate prompt instructions injecting JSON schema and strict formatting rules."""
        schema_json = json.dumps(cls.to_json_schema(model_cls), indent=2)

        instruction = (
            "CRITICAL OUTPUT SPECIFICATION:\n"
            "You must respond ONLY with a single valid JSON object that strictly conforms to the JSON Schema below.\n"
            "- Output raw JSON only: do NOT wrap in conversational commentary or additional explanations.\n"
            "- Adhere strictly to types: numbers must be numbers, booleans must be true/false, strings must be strings.\n"
            "- All required fields must be present. Do NOT omit any required fields.\n"
            "- Extra unexpected fields are strictly forbidden.\n"
        )

        if include_schema:
            instruction += f"\nREQUIRED JSON SCHEMA:\n```json\n{schema_json}\n```\n"

        return instruction

    @classmethod
    def enforce(
        cls,
        raw_output: str,
        model_cls: type[T],
        *,
        attempt: int = 1,
        attempt_repair: bool = True,
    ) -> ValidationOutcome[T]:
        """Extract JSON from raw LLM output and strictly validate against model_cls.

        Args:
            raw_output: Raw text produced by LLM (may have fences, prose, or truncation).
            model_cls: Target Pydantic BaseModel subclass.
            attempt: Current iteration/attempt counter (1-based).
            attempt_repair: Whether to attempt heuristic repair on truncated JSON.

        Returns:
            ValidationOutcome[T] containing parsed model or structured errors.
        """
        # Step 1: Extract JSON candidate
        try:
            _, clean_json_str = JSONExtractor.parse(raw_output, attempt_repair=attempt_repair)
        except JSONExtractionError as err:
            error_diagnostic = StructuredValidationError(
                field_path="__root__",
                error_type="json_extraction_error",
                message=str(err),
                input_value=err.raw_snippet if err.raw_snippet is not None else raw_output,
            )
            return ValidationOutcome(
                success=False,
                parsed_model=None,
                raw_output=raw_output,
                errors=[error_diagnostic],
                attempt=attempt,
            )

        # Step 2: Strict validation against model schema
        try:
            # model_validate_json with strict=True guarantees type adherence without coercion
            validated_instance = model_cls.model_validate_json(clean_json_str, strict=True)
            return ValidationOutcome(
                success=True,
                parsed_model=validated_instance,
                raw_output=raw_output,
                errors=[],
                attempt=attempt,
            )
        except ValidationError as val_err:
            structured_errors = extract_validation_errors(val_err)
            return ValidationOutcome(
                success=False,
                parsed_model=None,
                raw_output=raw_output,
                errors=structured_errors,
                attempt=attempt,
            )

    @classmethod
    def enforce_dict(
        cls,
        data: dict[str, Any],
        model_cls: type[T],
        *,
        attempt: int = 1,
        raw_output: str = "",
    ) -> ValidationOutcome[T]:
        """Strictly validate a pre-parsed dictionary against model_cls."""
        raw_str = raw_output or json.dumps(data)
        try:
            validated_instance = model_cls.model_validate(data, strict=True)
            return ValidationOutcome(
                success=True,
                parsed_model=validated_instance,
                raw_output=raw_str,
                errors=[],
                attempt=attempt,
            )
        except ValidationError as val_err:
            structured_errors = extract_validation_errors(val_err)
            return ValidationOutcome(
                success=False,
                parsed_model=None,
                raw_output=raw_str,
                errors=structured_errors,
                attempt=attempt,
            )
