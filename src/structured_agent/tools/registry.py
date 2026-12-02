"""Tool registry for discovering, inspecting, and executing validated tools."""

from typing import Any

from structured_agent.tools.base import ToolResult, ValidatedTool


class ToolNotFoundError(KeyError):
    """Raised when an unregistered tool is requested."""


class ToolRegistry:
    """Central catalog of validated tools with auto-generated LLM definitions."""

    def __init__(self) -> None:
        self._tools: dict[str, ValidatedTool[Any, Any]] = {}

    def register(self, tool: ValidatedTool[Any, Any]) -> None:
        """Register a ValidatedTool instance in the registry."""
        if not isinstance(tool, ValidatedTool):
            raise TypeError(f"Expected ValidatedTool instance, got {type(tool).__name__}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ValidatedTool[Any, Any]:
        """Retrieve a registered tool by its name."""
        if name not in self._tools:
            available = list(self._tools.keys())
            raise ToolNotFoundError(
                f"Tool '{name}' not found in registry. Available tools: {available}"
            )
        return self._tools[name]

    def has(self, name: str) -> bool:
        """Check if a tool is registered."""
        return name in self._tools

    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return sorted(self._tools.keys())

    def get_definitions(self) -> list[dict[str, Any]]:
        """Auto-generate tool definitions for LLMs from all registered tools."""
        return [tool.to_tool_definition() for tool in self._tools.values()]

    async def execute(
        self,
        name: str,
        raw_args: dict[str, Any] | str,
        *,
        raise_on_error: bool = False,
    ) -> ToolResult[Any]:
        """Execute a tool by name with arguments and schema validation."""
        tool = self.get(name)
        return await tool.execute(raw_args, raise_on_error=raise_on_error)

    def clear(self) -> None:
        """Clear all registered tools (useful in testing)."""
        self._tools.clear()


# Default process-level tool registry
default_tool_registry: ToolRegistry = ToolRegistry()
