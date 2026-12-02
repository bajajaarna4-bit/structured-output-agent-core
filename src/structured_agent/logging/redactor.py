"""Configurable redaction of secrets, tokens, and PII before persistence or logging."""

import re
from typing import Any, ClassVar


class SecretRedactor:
    """Detects and redacts sensitive credentials, API keys, and PII patterns.

    Enforces data sanitization before writing to log sinks or failure databases.
    """

    # Common credential and PII patterns
    DEFAULT_PATTERNS: ClassVar[dict[str, tuple[re.Pattern[str], str]]] = {
        "anthropic_key": (
            re.compile(r"sk-ant-[a-zA-Z0-9_\-]{20,}", re.ASCII),
            "[REDACTED_ANTHROPIC_KEY]",
        ),
        "openai_key": (
            re.compile(r"sk-(?!ant-)(?:proj-)?[a-zA-Z0-9_\-]{20,}", re.ASCII),
            "[REDACTED_OPENAI_KEY]",
        ),
        "bearer_token": (
            re.compile(r"Bearer\s+[a-zA-Z0-9_\-\.]{20,}", re.IGNORECASE),
            "Bearer [REDACTED_TOKEN]",
        ),
        "email": (
            re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
            "[REDACTED_EMAIL]",
        ),
        "json_secret_fields": (
            re.compile(
                r'("(?i:password|secret|api_key|token|auth_token|client_secret)"\s*:\s*")[^"]+(")',
            ),
            r"\1[REDACTED_SECRET]\2",
        ),
        "credit_card": (
            re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
            "[REDACTED_CREDIT_CARD]",
        ),
    }

    def __init__(
        self,
        custom_patterns: dict[str, tuple[re.Pattern[str], str]] | None = None,
        max_snippet_length: int = 500,
    ) -> None:
        self.patterns = dict(self.DEFAULT_PATTERNS)
        if custom_patterns:
            self.patterns.update(custom_patterns)
        self.max_snippet_length = max_snippet_length

    def add_pattern(self, name: str, regex: str | re.Pattern[str], replacement: str) -> None:
        """Register an additional redaction pattern."""
        compiled = re.compile(regex) if isinstance(regex, str) else regex
        self.patterns[name] = (compiled, replacement)

    def redact_text(self, text: str) -> str:
        """Scan and replace all sensitive substrings in text."""
        if not text:
            return text

        sanitized = text
        for _, (pattern, replacement) in self.patterns.items():
            sanitized = pattern.sub(replacement, sanitized)

        return sanitized

    def truncate(self, text: str, max_length: int | None = None) -> str:
        """Bound the length of the string to prevent unbounded storage growth."""
        limit = max_length or self.max_snippet_length
        if len(text) <= limit:
            return text
        return text[: limit - 3] + "..."

    def redact_and_truncate(self, text: str, max_length: int | None = None) -> str:
        """Redact sensitive patterns and truncate string to bounded length."""
        redacted = self.redact_text(text)
        return self.truncate(redacted, max_length=max_length)

    def redact_data(self, data: Any) -> Any:
        """Recursively redact dictionaries, lists, or primitive values."""
        if isinstance(data, str):
            return self.redact_text(data)
        if isinstance(data, dict):
            redacted_dict: dict[str, Any] = {}
            for k, v in data.items():
                if any(sec in k.lower() for sec in ("password", "secret", "token", "api_key")):
                    redacted_dict[k] = "[REDACTED_SECRET]"
                else:
                    redacted_dict[k] = self.redact_data(v)
            return redacted_dict
        if isinstance(data, list):
            return [self.redact_data(item) for item in data]
        return data


# Default process-level redactor
default_redactor: SecretRedactor = SecretRedactor()
