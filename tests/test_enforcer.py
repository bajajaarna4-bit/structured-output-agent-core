"""Comprehensive unit tests for OutputEnforcer covering all required validation scenarios."""

import copy
import json
from typing import Any

from structured_agent.core.enforcer import OutputEnforcer
from structured_agent.schemas.examples import ExtractedInvoice


def test_valid_output(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 1: Clean, valid JSON output parses and validates successfully."""
    raw_json = json.dumps(valid_invoice_dict)

    outcome = OutputEnforcer.enforce(raw_json, ExtractedInvoice)

    assert outcome.success is True
    assert outcome.parsed_model is not None
    assert isinstance(outcome.parsed_model, ExtractedInvoice)
    assert outcome.parsed_model.invoice_number == "INV-2024-001"
    assert outcome.parsed_model.total_amount == 1375.0
    assert len(outcome.errors) == 0


def test_fenced_json_with_surrounding_prose(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 2: Markdown fences (```json ... ```) with leading prose and trailing commentary."""
    json_body = json.dumps(valid_invoice_dict, indent=2)
    messy_llm_output = (
        "Hello! I processed the document and extracted the requested invoice.\n\n"
        f"```json\n{json_body}\n```\n\n"
        "Please let me know if you need to submit this to Accounts Payable."
    )

    outcome = OutputEnforcer.enforce(messy_llm_output, ExtractedInvoice)

    assert outcome.success is True
    assert outcome.parsed_model is not None
    assert outcome.parsed_model.vendor.name == "Acme Systems Inc."
    assert len(outcome.errors) == 0


def test_fenced_json_without_language_tag(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 2b: Plain code fences (``` ... ```) without 'json' tag."""
    json_body = json.dumps(valid_invoice_dict)
    fenced_output = f"```\n{json_body}\n```"

    outcome = OutputEnforcer.enforce(fenced_output, ExtractedInvoice)

    assert outcome.success is True
    assert outcome.parsed_model is not None
    assert outcome.parsed_model.invoice_number == "INV-2024-001"


def test_extra_fields_forbidden(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 3: Extra unexpected fields must fail validation under strict extra='forbid'."""
    data = copy.deepcopy(valid_invoice_dict)
    data["unexpected_external_field"] = "hallucinated_data"
    data["vendor"]["hallucinated_vendor_field"] = 12345

    outcome = OutputEnforcer.enforce(json.dumps(data), ExtractedInvoice)

    assert outcome.success is False
    assert outcome.parsed_model is None
    assert outcome.has_errors is True

    error_paths = {err.field_path for err in outcome.errors}
    error_types = {err.error_type for err in outcome.errors}

    assert "unexpected_external_field" in error_paths
    assert "vendor.hallucinated_vendor_field" in error_paths
    assert "extra_forbidden" in error_types


def test_wrong_types_strict_rejection(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 4: Strict mode must reject coerced types (e.g. string for int or float)."""
    data = copy.deepcopy(valid_invoice_dict)
    # Pass string "2" instead of integer 2 in strict mode
    data["items"][0]["quantity"] = "2"
    # Pass integer 30 instead of float 30.0 / string instead of float
    data["items"][0]["unit_price"] = "500.0"

    outcome = OutputEnforcer.enforce(json.dumps(data), ExtractedInvoice)

    assert outcome.success is False
    assert outcome.parsed_model is None
    assert outcome.has_errors is True

    # Check that strict type errors are caught
    paths = [err.field_path for err in outcome.errors]
    assert "items.0.quantity" in paths
    assert "items.0.unit_price" in paths

    quantity_err = next(e for e in outcome.errors if e.field_path == "items.0.quantity")
    assert "int" in quantity_err.error_type or "int" in quantity_err.message.lower()


def test_missing_required_fields(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 5: Omitting required top-level or nested fields fails with 'missing' error."""
    data = copy.deepcopy(valid_invoice_dict)
    del data["invoice_number"]
    del data["vendor"]["tax_id"]

    outcome = OutputEnforcer.enforce(json.dumps(data), ExtractedInvoice)

    assert outcome.success is False
    assert outcome.parsed_model is None

    missing_paths = {err.field_path: err for err in outcome.errors if err.error_type == "missing"}
    assert "invoice_number" in missing_paths
    assert "vendor.tax_id" in missing_paths
    assert "Field required" in missing_paths["invoice_number"].message


def test_truncated_json_repairable(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 6a: Truncated JSON with unclosed delimiters is repaired and validated."""
    full_json = json.dumps(valid_invoice_dict)
    # Cut off the closing brackets: `]}}`
    truncated = full_json.rstrip(" }]\n")

    outcome = OutputEnforcer.enforce(truncated, ExtractedInvoice, attempt_repair=True)

    assert outcome.success is True
    assert outcome.parsed_model is not None
    assert outcome.parsed_model.invoice_number == "INV-2024-001"


def test_truncated_json_severely_cut_off() -> None:
    """Test 6b: Severely truncated JSON fails gracefully with structured diagnostics."""
    severely_cut_off = '{"invoice_number": "INV-2024-001", "vendor": {"name": "Acme'

    outcome = OutputEnforcer.enforce(severely_cut_off, ExtractedInvoice)

    assert outcome.success is False
    assert outcome.parsed_model is None
    assert outcome.has_errors is True
    # Should catch either missing required fields or extraction/parse errors
    assert len(outcome.errors) > 0


def test_nested_errors_and_deep_path_navigation(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 7: Nested model validation failures properly format deep field paths."""
    data = copy.deepcopy(valid_invoice_dict)
    # Invalid email pattern in nested vendor
    data["vendor"]["email"] = "not-an-email"
    # Negative quantity in second line item
    data["items"][1]["quantity"] = -3

    outcome = OutputEnforcer.enforce(json.dumps(data), ExtractedInvoice)

    assert outcome.success is False
    assert outcome.parsed_model is None

    paths = {err.field_path for err in outcome.errors}
    assert "vendor.email" in paths
    assert "items.1.quantity" in paths

    item_err = next(e for e in outcome.errors if e.field_path == "items.1.quantity")
    assert item_err.error_type == "greater_than"
    assert item_err.input_value == -3


def test_cross_field_model_validator_nested_math(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 8: Cross-field math mismatch on line item triggers clear custom error."""
    data = copy.deepcopy(valid_invoice_dict)
    # quantity is 2, unit_price is 500.0, but total is set to 800.0 instead of 1000.0
    data["items"][0]["total"] = 800.0

    outcome = OutputEnforcer.enforce(json.dumps(data), ExtractedInvoice)

    assert outcome.success is False
    assert outcome.parsed_model is None

    # Error raised from InvoiceItem's model_validator
    error_summary = outcome.get_error_summary()
    assert "Line item 'ITEM-1' total mismatch" in error_summary


def test_cross_field_model_validator_root_math(valid_invoice_dict: dict[str, Any]) -> None:
    """Test 9: Cross-field financial arithmetic mismatch on root ExtractedInvoice."""
    data = copy.deepcopy(valid_invoice_dict)
    # Deliberately falsify final total_amount
    data["total_amount"] = 9999.99

    outcome = OutputEnforcer.enforce(json.dumps(data), ExtractedInvoice)

    assert outcome.success is False
    assert outcome.parsed_model is None
    assert any("Total amount mismatch" in err.message for err in outcome.errors)


def test_prompt_and_schema_injection_generators() -> None:
    """Test 10: Verify JSON Schema, native tool definition, and prompt instruction formats."""
    # Native tool definition
    tool_def = OutputEnforcer.build_native_tool_definition(ExtractedInvoice)
    assert tool_def["type"] == "function"
    assert tool_def["function"]["name"] == "ExtractedInvoice"
    assert tool_def["function"]["strict"] is True
    assert "properties" in tool_def["function"]["parameters"]

    # Native response format
    resp_fmt = OutputEnforcer.build_native_response_format(ExtractedInvoice)
    assert resp_fmt["type"] == "json_schema"
    assert resp_fmt["json_schema"]["strict"] is True

    # Prompt instruction
    prompt_instr = OutputEnforcer.build_prompt_instruction(ExtractedInvoice)
    assert "CRITICAL OUTPUT SPECIFICATION" in prompt_instr
    assert "REQUIRED JSON SCHEMA" in prompt_instr
    assert "INV-" in prompt_instr
