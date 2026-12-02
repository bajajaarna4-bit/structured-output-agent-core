"""Robust JSON extraction and repair engine for LLM outputs."""

import json
import re
from typing import Any


class JSONExtractionError(ValueError):
    """Raised when JSON cannot be extracted or parsed from text."""

    def __init__(self, message: str, raw_snippet: str | None = None) -> None:
        super().__init__(message)
        self.raw_snippet = raw_snippet


class JSONExtractor:
    """Extracts, repairs, and parses JSON structures from non-deterministic LLM text."""

    # Matches markdown code blocks with or without language tags
    _MARKDOWN_BLOCK_PATTERN = re.compile(
        r"```(?:json|JSON)?\s*\n?([\s\S]*?)\n?```",
        re.DOTALL,
    )

    @classmethod
    def extract_raw_json_str(cls, text: str) -> str:
        """Locate and isolate the JSON substring from raw text.

        Handles:
        - Markdown fenced code blocks (```json ... ``` or ``` ... ```)
        - Leading and trailing conversational prose
        - Raw JSON objects ({...}) or arrays ([...])
        - Truncated payloads with unclosed brackets
        """
        stripped = text.strip()
        if not stripped:
            raise JSONExtractionError("Empty or whitespace-only response received.", raw_snippet=text)

        # 1. Try markdown code block extraction
        matches = cls._MARKDOWN_BLOCK_PATTERN.findall(stripped)
        if matches:
            candidate = str(max(matches, key=len)).strip()
            if candidate:
                return candidate

        # 2. Look for explicit JSON object or array bounds
        first_brace = stripped.find("{")
        first_bracket = stripped.find("[")

        start_idx = -1
        if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):
            start_idx = first_brace
        elif first_bracket != -1:
            start_idx = first_bracket

        if start_idx == -1:
            snippet = stripped[:150] + ("..." if len(stripped) > 150 else "")
            raise JSONExtractionError(
                f"No JSON object ('{{') or array ('[') delimiter found in response: '{snippet}'",
                raw_snippet=stripped,
            )

        # 3. Scan from start_idx using bracket-depth tracking
        in_string = False
        escape = False
        stack: list[str] = []
        end_idx = -1

        for idx in range(start_idx, len(stripped)):
            char = stripped[idx]
            if escape:
                escape = False
                continue
            if char == "\\":
                if in_string:
                    escape = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if not in_string:
                if char in ("{", "["):
                    stack.append(char)
                elif char in ("}", "]") and stack:
                    top = stack[-1]
                    if (char == "}" and top == "{") or (char == "]" and top == "["):
                        stack.pop()
                        if len(stack) == 0:
                            # Found the clean boundary of the root JSON structure!
                            end_idx = idx
                            break

        if end_idx != -1:
            return stripped[start_idx : end_idx + 1].strip()

        # If stack never emptied, the JSON was truncated before root closed!
        return stripped[start_idx:].strip()

    @classmethod
    def repair_truncated_json(cls, candidate: str) -> str:
        """Attempt heuristic repair on truncated or unbalanced JSON string.

        Repairs:
        - Unclosed string quotes
        - Trailing commas before closing brackets/braces (e.g. `{"a": 1,}` -> `{"a": 1}`)
        - Unclosed structural delimiters: braces `{` and brackets `[`
        - Truncated keys without values (e.g. `{"key": 1, "dangl`)
        """
        # First test if already valid
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

        # Clean trailing commas before closing tokens
        cleaned = re.sub(r",\s*([\]}])", r"\1", candidate)

        # Track bracket stack and string state
        in_string = False
        escape = False
        stack: list[str] = []

        for char in cleaned:
            if escape:
                escape = False
                continue
            if char == "\\":
                if in_string:
                    escape = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if not in_string:
                if char in ("{", "["):
                    stack.append(char)
                elif char in ("}", "]") and stack:
                    top = stack[-1]
                    if (char == "}" and top == "{") or (char == "]" and top == "["):
                        stack.pop()

        repaired = cleaned.strip()

        # If ended inside an open string, close the quote
        if in_string:
            repaired += '"'

        # Remove dangling comma or colon after closing string
        repaired = re.sub(r",\s*$", "", repaired).strip()
        repaired = re.sub(r":\s*$", ": null", repaired).strip()

        # If it ends with an incomplete key e.g. `{"a": 1, "incomplete_key"`
        if repaired.endswith('"'):
            dangling_key_match = re.search(r",\s*\"[^\"]+\"\s*$", repaired)
            if dangling_key_match:
                repaired = repaired[: dangling_key_match.start()].strip()

        # Remove trailing comma again if left
        repaired = re.sub(r",\s*$", "", repaired).strip()

        # Append missing closing delimiters in reverse order
        matching_map = {"{": "}", "[": "]"}
        for opener in reversed(stack):
            repaired += matching_map[opener]

        # Verify whether the repaired string is now valid JSON
        try:
            json.loads(repaired)
            return repaired
        except (json.JSONDecodeError, RecursionError):
            return candidate

    @classmethod
    def parse(cls, text: str, *, attempt_repair: bool = True) -> tuple[dict[str, Any] | list[Any], str]:
        """Extract and parse JSON from text.

        Returns:
            A tuple of (parsed_json_data, extracted_raw_json_str).

        Raises:
            JSONExtractionError: If extraction or JSON decoding fails.
        """
        raw_json_str = cls.extract_raw_json_str(text)

        try:
            parsed = json.loads(raw_json_str)
            if not isinstance(parsed, (dict, list)):
                raise JSONExtractionError(
                    f"Parsed JSON must be an object or array, got {type(parsed).__name__}",
                    raw_snippet=raw_json_str,
                )
            return parsed, raw_json_str
        except (RecursionError, MemoryError) as sys_err:
            snippet = raw_json_str[:120] + ("..." if len(raw_json_str) > 120 else "")
            raise JSONExtractionError(
                f"JSON structure exceeded nesting or memory limits: {type(sys_err).__name__} (snippet: '{snippet}')",
                raw_snippet=snippet,
            ) from sys_err
        except json.JSONDecodeError as err:
            if attempt_repair:
                repaired = cls.repair_truncated_json(raw_json_str)
                try:
                    parsed = json.loads(repaired)
                    if isinstance(parsed, (dict, list)):
                        return parsed, repaired
                except (json.JSONDecodeError, RecursionError):
                    pass

            snippet = raw_json_str[:120] + ("..." if len(raw_json_str) > 120 else "")
            raise JSONExtractionError(
                f"Invalid JSON at line {err.lineno}, col {err.colno}: {err.msg} (snippet: '{snippet}')",
                raw_snippet=raw_json_str,
            ) from err
