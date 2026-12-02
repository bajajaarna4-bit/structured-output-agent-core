"""Request correlation context propagation via ContextVars."""

import uuid
from contextvars import ContextVar

# Thread/Task-local context tracking current request correlation ID
_request_id_ctx: ContextVar[str | None] = ContextVar("request_id_ctx", default=None)


def get_correlation_id() -> str:
    """Retrieve the current request correlation ID, or generate a new UUID4 if unset."""
    current = _request_id_ctx.get()
    if current is None:
        new_id = str(uuid.uuid4())
        _request_id_ctx.set(new_id)
        return new_id
    return current


def set_correlation_id(request_id: str) -> None:
    """Explicitly set the correlation ID for the current async execution context."""
    _request_id_ctx.set(request_id)


def clear_correlation_id() -> None:
    """Reset the current correlation ID context."""
    _request_id_ctx.set(None)
