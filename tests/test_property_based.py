"""Property-based fuzzing tests using Hypothesis against all registered schemas."""

import json
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel

import structured_agent.schemas.examples  # noqa: F401 - ensures built-in schemas are registered
from structured_agent.core.enforcer import OutputEnforcer
from structured_agent.schemas.registry import default_registry
from structured_agent.schemas.validation import ValidationOutcome


def _all_registered_schemas() -> list[type[BaseModel]]:
    """Retrieve all latest registered schema classes from default_registry."""
    return [default_registry.get(name) for name in default_registry.list_schemas()]


# Recursive JSON-like value strategy
_json_primitives = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-10**9, max_value=10**9),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=60),
)

_json_values: st.SearchStrategy[Any] = st.recursive(
    _json_primitives,
    lambda children: st.one_of(
        st.lists(children, max_size=6),
        st.dictionaries(st.text(max_size=25), children, max_size=8),
    ),
    max_leaves=25,
)


@settings(max_examples=120, deadline=None)
@given(raw_text=st.text(max_size=500))
def test_enforcer_never_crashes_on_arbitrary_text(raw_text: str) -> None:
    """Property: Arbitrary text / malformed JSON never crashes OutputEnforcer for any schema."""
    for schema_cls in _all_registered_schemas():
        outcome = OutputEnforcer.enforce(raw_text, schema_cls)
        assert isinstance(outcome, ValidationOutcome)
        if outcome.success:
            assert isinstance(outcome.parsed_model, schema_cls)
            assert len(outcome.errors) == 0
        else:
            assert outcome.parsed_model is None
            assert len(outcome.errors) > 0


@settings(max_examples=120, deadline=None)
@given(payload=st.dictionaries(st.text(max_size=30), _json_values, max_size=12))
def test_enforcer_never_crashes_on_random_json_objects(payload: dict[str, Any]) -> None:
    """Property: Arbitrary valid-syntax JSON dicts never crash OutputEnforcer."""
    raw_json = json.dumps(payload)
    for schema_cls in _all_registered_schemas():
        outcome = OutputEnforcer.enforce(raw_json, schema_cls)
        assert isinstance(outcome, ValidationOutcome)
        if outcome.success:
            assert isinstance(outcome.parsed_model, schema_cls)
        else:
            assert outcome.parsed_model is None
            assert len(outcome.errors) > 0


@settings(max_examples=100, deadline=None)
@given(
    prefix=st.text(max_size=40),
    payload=st.dictionaries(st.text(max_size=20), _json_values, max_size=8),
    cut_ratio=st.floats(min_value=0.1, max_value=1.0),
    fenced=st.booleans(),
)
def test_enforcer_never_crashes_on_truncated_or_fenced_json(
    prefix: str,
    payload: dict[str, Any],
    cut_ratio: float,
    fenced: bool,
) -> None:
    """Property: Truncated, fenced, and prose-wrapped JSON never crashes OutputEnforcer."""
    serialized = json.dumps(payload)
    cut_idx = max(1, int(len(serialized) * cut_ratio))
    truncated = serialized[:cut_idx]
    raw_output = f"{prefix}\n```json\n{truncated}\n```" if fenced else f"{prefix} {truncated}"

    for schema_cls in _all_registered_schemas():
        outcome = OutputEnforcer.enforce(raw_output, schema_cls, attempt_repair=True)
        assert isinstance(outcome, ValidationOutcome)
        if outcome.success:
            assert isinstance(outcome.parsed_model, schema_cls)
        else:
            assert outcome.parsed_model is None
            assert len(outcome.errors) > 0
