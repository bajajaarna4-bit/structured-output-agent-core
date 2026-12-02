"""Classification of retryable vs non-retryable errors."""

import asyncio


def is_retryable_error(exc: Exception) -> bool:
    """Determine whether an exception should be retried by the retry engine.

    Retryable errors:
    - Rate limit errors (HTTP 429)
    - Timeout errors (asyncio.TimeoutError, TimeoutError)
    - Ephemeral provider errors (HTTP 500, 502, 503, 504, connection drops)

    Non-retryable errors:
    - Authentication/Permission errors (HTTP 401, 403, invalid API keys)
    - Schema configuration errors or program bugs
    - Cancellation (asyncio.CancelledError)
    - Token budget exhaustion
    """
    if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)):
        return False

    # Check exception type name and message content
    name = type(exc).__name__.lower()
    msg = str(exc).lower()

    # Explicit non-retryable signals
    non_retryable_signatures = (
        "unauthorized",
        "authentication",
        "permission_denied",
        "forbidden",
        "invalid_api_key",
        "invalid api key",
        "budget exceeded",
        "not found",
    )
    if any(sig in msg or sig in name for sig in non_retryable_signatures):
        return False

    # Check status code if attached
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in (401, 403, 404):
        return False

    # Retryable signals
    retryable_signatures = (
        "timeout",
        "rate limit",
        "ratelimit",
        "429",
        "overloaded",
        "connection",
        "server error",
        "500",
        "502",
        "503",
        "504",
    )

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return True

    if status_code in (429, 500, 502, 503, 504):
        return True

    return any(sig in msg or sig in name for sig in retryable_signatures)
