"""Validation outcome models and structured error reporting."""

from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class StructuredValidationError:
    """Represents a single, machine-actionable validation diagnostic.

    Attributes:
        field_path: Clean dot-delimited path to the invalid field (e.g. 'items.0.unit_price').
        error_type: Canonical Pydantic error type code (e.g. 'greater_than', 'string_type').
        message: Human-readable explanation of why validation failed.
        input_value: The raw offending value received from the model.
    """

    field_path: str
    error_type: str
    message: str
    input_value: Any = None

    def to_diagnostic_string(self) -> str:
        """Render a concise diagnostic string for reflection prompts."""
        val_repr = repr(self.input_value)
        if len(val_repr) > 100:
            val_repr = val_repr[:97] + "..."
        return f"Field '{self.field_path}' [{self.error_type}]: {self.message} (received: {val_repr})"


@dataclass(frozen=True)
class ValidationOutcome(Generic[T]):
    """The result of enforcing a schema against raw LLM output.

    Attributes:
        success: True if output successfully parsed and validated against schema T.
        parsed_model: Strongly-typed Pydantic model instance if successful, else None.
        raw_output: Original raw string produced by the LLM or tool.
        errors: List of structured validation errors if validation failed.
        attempt: The 1-based attempt index for this validation check.
    """

    success: bool
    parsed_model: T | None
    raw_output: str
    errors: list[StructuredValidationError] = field(default_factory=list)
    attempt: int = 1

    @property
    def has_errors(self) -> bool:
        """Return True if any validation errors are present."""
        return len(self.errors) > 0

    def get_error_summary(self) -> str:
        """Compile all validation diagnostics into a single formatted string."""
        if not self.errors:
            return "No validation errors."
        return "\n".join(f"- {err.to_diagnostic_string()}" for err in self.errors)


def format_error_loc(loc: tuple[int | str, ...]) -> str:
    """Convert Pydantic error location tuple into a clean dot-delimited string.

    Example:
        ('items', 0, 'unit_price') -> 'items.0.unit_price'
        ('__root__',) -> '__root__'
    """
    if not loc:
        return "__root__"
    return ".".join(str(part) for part in loc)


def extract_validation_errors(exc: ValidationError) -> list[StructuredValidationError]:
    """Transform a Pydantic ValidationError into structured diagnostics."""
    structured_errors: list[StructuredValidationError] = []
    for err in exc.errors():
        field_path = format_error_loc(err.get("loc", ()))
        err_type = str(err.get("type", "validation_error"))
        message = str(err.get("msg", "Validation failed"))
        input_val = err.get("input")

        structured_errors.append(
            StructuredValidationError(
                field_path=field_path,
                error_type=err_type,
                message=message,
                input_value=input_val,
            )
        )
    return structured_errors
