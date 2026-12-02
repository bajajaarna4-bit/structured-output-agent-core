"""Base Pydantic v2 schemas for the structured agent system."""

from typing import Any

from pydantic import BaseModel, ConfigDict


class BaseSchema(BaseModel):
    """Base model enforcing strict Pydantic v2 validation and immutability.

    Characteristics:
    - strict=True: rejects implicit type coercion (e.g. str -> int)
    - extra="forbid": strictly prohibits unrecognized payload fields
    - frozen=True: guarantees thread safety and hashable immutability
    - validate_assignment=True: validates any post-initialization mutations
    - str_strip_whitespace=True: trims unintended leading/trailing whitespaces
    """

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    def to_compact_dict(self) -> dict[str, Any]:
        """Convert model to clean Python dictionary excluding None values."""
        return self.model_dump(exclude_none=True, mode="python")
