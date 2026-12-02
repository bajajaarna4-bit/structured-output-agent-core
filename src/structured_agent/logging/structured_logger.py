"""Structured JSON logging with request correlation ID propagation."""

import logging
import sys

import structlog

from structured_agent.logging.context import get_correlation_id


def add_correlation_id(
    logger: structlog.types.WrappedLogger,
    method_name: str,
    event_dict: structlog.types.EventDict,
) -> structlog.types.EventDict:
    """Structlog processor to inject active request_id from async context."""
    if "request_id" not in event_dict:
        event_dict["request_id"] = get_correlation_id()
    return event_dict


def configure_structured_logging(log_level: str = "INFO", json_format: bool = True) -> None:
    """Configure structlog and standard logging to render structured JSON events."""
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stderr,
        level=getattr(logging, log_level.upper(), logging.INFO),
    )

    processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        add_correlation_id,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if json_format:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())

    structlog.configure(
        processors=processors,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str = "structured_agent") -> structlog.BoundLogger:
    """Retrieve a bound structlog logger instance."""
    return structlog.get_logger(name)  # type: ignore[no-any-return]


# Initialize default structured logger
configure_structured_logging()
logger = get_logger()
