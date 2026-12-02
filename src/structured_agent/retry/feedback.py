"""Diagnostic reflection feedback generator for error-aware model re-prompting."""

from typing import Any

from pydantic import BaseModel

from structured_agent.schemas.validation import ValidationOutcome


def generate_reflection_prompt(
    outcome: ValidationOutcome[Any],
    schema_cls: type[BaseModel],
    *,
    is_simplified: bool = False,
) -> str:
    """Generate a targeted, structured correction prompt based on Pydantic validation errors.

    Guarantees:
    - Lists every failing field dot-path.
    - Specifies the error category and reason.
    - Highlights the received value that caused the violation.
    - Instructs the model to output ONLY the corrected JSON object.
    """
    error_count = len(outcome.errors)
    schema_name = schema_cls.__name__

    lines = [
        f"CRITICAL CORRECTION REQUIRED: Your previous response failed validation against schema '{schema_name}'.",
        f"Validation produced {error_count} error(s):",
        "",
        "FIELD DIAGNOSTICS:",
    ]

    for idx, err in enumerate(outcome.errors, start=1):
        lines.append(f"{idx}. {err.to_diagnostic_string()}")

    lines.extend(
        [
            "",
            "CORRECTION GUIDELINES:",
            "- Inspect each failed field and correct only the identified errors.",
            "- Adhere strictly to types (e.g. numeric types must be numbers, not strings).",
            "- Do not include any extra fields not defined in the schema.",
            "- Respond ONLY with the complete, corrected valid JSON object.",
            "- Do NOT include conversational explanations, apologies, or markdown text outside the JSON.",
        ]
    )

    if is_simplified:
        lines.append("- Note: Optional or secondary fields may be omitted if ambiguous.")

    return "\n".join(lines)
