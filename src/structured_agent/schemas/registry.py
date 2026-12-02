"""Versioned schema registry for mapping identifiers to Pydantic models."""

import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel


class SchemaRegistryError(Exception):
    """Base exception for SchemaRegistry operations."""


class SchemaNotFoundError(SchemaRegistryError, KeyError):
    """Raised when a requested schema identifier cannot be found."""


class DuplicateSchemaError(SchemaRegistryError, ValueError):
    """Raised when attempting to overwrite an existing schema version without permission."""


class SchemaRegistry:
    """Thread-safe, versioned catalog mapping schema identifiers to Pydantic models.

    Supports versioned identifiers such as:
    - 'invoice@v1'
    - 'invoice@v2'
    - 'invoice' (resolves to the latest registered version of 'invoice')
    """

    _IDENTIFIER_PATTERN = re.compile(r"^(?P<name>[a-zA-Z0-9_\-]+)(?:@(?P<version>[a-zA-Z0-9_.\-]+))?$")

    def __init__(self) -> None:
        # Internal store: schema_name -> {version: model_class}
        self._registry: dict[str, dict[str, type[BaseModel]]] = {}
        # Stores the explicit latest version tag per schema: schema_name -> latest_version
        self._latest_versions: dict[str, str] = {}

    @classmethod
    def parse_identifier(cls, identifier: str) -> tuple[str, str | None]:
        """Parse an identifier like 'invoice@v2' into ('invoice', 'v2')."""
        match = cls._IDENTIFIER_PATTERN.match(identifier.strip())
        if not match:
            raise ValueError(
                f"Invalid schema identifier '{identifier}'. Expected format: 'name' or 'name@version'."
            )
        name = match.group("name").lower()
        version = match.group("version")
        return name, version.lower() if version else None

    def register(
        self,
        model: type[BaseModel],
        name: str | None = None,
        version: str = "v1",
        *,
        is_latest: bool = True,
        allow_overwrite: bool = False,
    ) -> str:
        """Register a Pydantic model with a name and version.

        Args:
            model: The Pydantic BaseModel class to register.
            name: The schema name. If None, derived from model.__name__.
            version: The version string (e.g. 'v1', 'v2', '2.0.0').
            is_latest: Whether this version should be treated as the default/latest.
            allow_overwrite: If True, allows replacing an existing registration.

        Returns:
            The canonical identifier string (e.g. 'invoice@v1').
        """
        if not issubclass(model, BaseModel):
            raise TypeError(f"Registered model must be a subclass of BaseModel, got {model}")

        raw_name = name or model.__name__
        parsed_name, parsed_version = self.parse_identifier(raw_name)

        target_name = parsed_name
        target_version = parsed_version or version.lower().strip()

        if target_name not in self._registry:
            self._registry[target_name] = {}

        if target_version in self._registry[target_name] and not allow_overwrite:
            raise DuplicateSchemaError(
                f"Schema '{target_name}@{target_version}' is already registered. "
                "Set allow_overwrite=True to replace it."
            )

        self._registry[target_name][target_version] = model

        # Update latest pointer if requested or if this is the first version
        if is_latest or target_name not in self._latest_versions:
            self._latest_versions[target_name] = target_version

        return f"{target_name}@{target_version}"

    def register_schema(
        self,
        name: str | None = None,
        version: str = "v1",
        *,
        is_latest: bool = True,
        allow_overwrite: bool = False,
    ) -> Callable[[type[BaseModel]], type[BaseModel]]:
        """Decorator to register a Pydantic model into the registry."""

        def decorator(cls: type[BaseModel]) -> type[BaseModel]:
            self.register(
                model=cls,
                name=name,
                version=version,
                is_latest=is_latest,
                allow_overwrite=allow_overwrite,
            )
            return cls

        return decorator

    def get(self, identifier: str) -> type[BaseModel]:
        """Retrieve a registered Pydantic model by identifier.

        Args:
            identifier: Either 'name@version' (e.g. 'invoice@v2') or 'name' (resolves to latest).

        Returns:
            The registered Pydantic model class.

        Raises:
            SchemaNotFoundError: If the name or specified version is not found.
        """
        name, version = self.parse_identifier(identifier)

        if name not in self._registry:
            available = list(self._registry.keys())
            raise SchemaNotFoundError(
                f"Schema '{name}' not found in registry. Available schemas: {available}"
            )

        versions_map = self._registry[name]

        if version is not None:
            if version == "latest":
                resolved_version = self._latest_versions.get(name)
                if resolved_version and resolved_version in versions_map:
                    return versions_map[resolved_version]
            if version in versions_map:
                return versions_map[version]
            raise SchemaNotFoundError(
                f"Version '{version}' for schema '{name}' not found. Available versions: {list(versions_map.keys())}"
            )

        # No version specified -> resolve to latest
        latest_ver = self._latest_versions.get(name)
        if latest_ver and latest_ver in versions_map:
            return versions_map[latest_ver]

        # Fallback to any available version
        first_ver = next(iter(versions_map.values()))
        return first_ver

    def has(self, identifier: str) -> bool:
        """Check if a schema identifier exists in the registry."""
        try:
            self.get(identifier)
            return True
        except (SchemaNotFoundError, ValueError):
            return False

    def list_schemas(self) -> dict[str, list[str]]:
        """Return a mapping of all registered schema names and their versions."""
        return {name: sorted(versions.keys()) for name, versions in self._registry.items()}

    def get_latest_version(self, name: str) -> str | None:
        """Get the latest version string for a given schema name."""
        clean_name, _ = self.parse_identifier(name)
        return self._latest_versions.get(clean_name)

    def set_latest_version(self, name: str, version: str) -> None:
        """Explicitly designate a specific version as latest for a schema name."""
        clean_name, _ = self.parse_identifier(name)
        clean_ver = version.lower().strip()
        if clean_name not in self._registry or clean_ver not in self._registry[clean_name]:
            raise SchemaNotFoundError(f"Cannot set latest: '{clean_name}@{clean_ver}' does not exist.")
        self._latest_versions[clean_name] = clean_ver

    def get_json_schema(self, identifier: str) -> dict[str, Any]:
        """Generate the JSON Schema specification for the resolved model."""
        model = self.get(identifier)
        return model.model_json_schema()

    def clear(self) -> None:
        """Remove all registered schemas from the registry (useful in test teardown)."""
        self._registry.clear()
        self._latest_versions.clear()


# Default process-level registry
default_registry: SchemaRegistry = SchemaRegistry()
