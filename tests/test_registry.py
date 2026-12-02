"""Tests for versioned SchemaRegistry."""

import pytest
from pydantic import Field

from structured_agent.schemas.base import BaseSchema
from structured_agent.schemas.examples import ExtractedInvoice, SupportTicketTriage
from structured_agent.schemas.registry import (
    DuplicateSchemaError,
    SchemaNotFoundError,
    SchemaRegistry,
)


class SimpleUserV1(BaseSchema):
    username: str
    age: int


class SimpleUserV2(BaseSchema):
    username: str
    age: int
    email: str = Field(default="user@example.com")


def test_register_and_retrieve_versioned(fresh_registry: SchemaRegistry) -> None:
    """Test registering multiple versions under the same schema name."""
    v1_id = fresh_registry.register(SimpleUserV1, name="user", version="v1")
    v2_id = fresh_registry.register(SimpleUserV2, name="user", version="v2")

    assert v1_id == "user@v1"
    assert v2_id == "user@v2"

    # Retrieve explicit versions
    assert fresh_registry.get("user@v1") is SimpleUserV1
    assert fresh_registry.get("user@v2") is SimpleUserV2


def test_retrieve_latest_by_default(fresh_registry: SchemaRegistry) -> None:
    """Test retrieving schema without version tag resolves to latest registered."""
    fresh_registry.register(SimpleUserV1, name="user", version="v1")
    assert fresh_registry.get("user") is SimpleUserV1

    # Registering v2 as latest
    fresh_registry.register(SimpleUserV2, name="user", version="v2", is_latest=True)
    assert fresh_registry.get("user") is SimpleUserV2
    assert fresh_registry.get("user@latest") is SimpleUserV2


def test_register_with_at_syntax(fresh_registry: SchemaRegistry) -> None:
    """Test registering directly with 'invoice@v2' identifier string."""
    fresh_registry.register(ExtractedInvoice, name="invoice@v2")
    assert fresh_registry.get("invoice@v2") is ExtractedInvoice
    assert fresh_registry.get("invoice") is ExtractedInvoice


def test_duplicate_registration_guards(fresh_registry: SchemaRegistry) -> None:
    """Test that registering duplicate versions raises DuplicateSchemaError."""
    fresh_registry.register(SimpleUserV1, name="user", version="v1")

    with pytest.raises(DuplicateSchemaError, match="already registered"):
        fresh_registry.register(SimpleUserV1, name="user", version="v1", allow_overwrite=False)

    # Overwrite allowed when requested
    fresh_registry.register(SimpleUserV2, name="user", version="v1", allow_overwrite=True)
    assert fresh_registry.get("user@v1") is SimpleUserV2


def test_schema_not_found(fresh_registry: SchemaRegistry) -> None:
    """Test that missing schema or version raises SchemaNotFoundError."""
    with pytest.raises(SchemaNotFoundError, match="not found in registry"):
        fresh_registry.get("nonexistent")

    fresh_registry.register(SimpleUserV1, name="user", version="v1")
    with pytest.raises(SchemaNotFoundError, match="Version 'v99' for schema 'user' not found"):
        fresh_registry.get("user@v99")


def test_has_and_list_schemas(fresh_registry: SchemaRegistry) -> None:
    """Test has() and list_schemas() behavior."""
    assert not fresh_registry.has("ticket")

    fresh_registry.register(SupportTicketTriage, name="ticket", version="v1")
    assert fresh_registry.has("ticket")
    assert fresh_registry.has("ticket@v1")
    assert not fresh_registry.has("ticket@v2")

    schemas = fresh_registry.list_schemas()
    assert "ticket" in schemas
    assert schemas["ticket"] == ["v1"]


def test_json_schema_export(fresh_registry: SchemaRegistry) -> None:
    """Test generating JSON Schema from registry identifier."""
    fresh_registry.register(SimpleUserV1, name="user", version="v1")
    json_schema = fresh_registry.get_json_schema("user@v1")

    assert "properties" in json_schema
    assert "username" in json_schema["properties"]
    assert "age" in json_schema["properties"]
    assert json_schema["properties"]["age"]["type"] == "integer"


def test_register_decorator(fresh_registry: SchemaRegistry) -> None:
    """Test the @register_schema decorator syntax."""

    @fresh_registry.register_schema(name="decorated", version="v1")
    class DecoratedModel(BaseSchema):
        value: str

    assert fresh_registry.get("decorated@v1") is DecoratedModel
    assert fresh_registry.get("decorated") is DecoratedModel
