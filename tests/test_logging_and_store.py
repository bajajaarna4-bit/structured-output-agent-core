"""Unit tests for secret redaction, SQLite failure persistence, and analytics queries."""

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from structured_agent.cli import main
from structured_agent.logging.redactor import SecretRedactor
from structured_agent.logging.store import (
    FailureRecordInput,
    SQLAlchemyValidationFailureStore,
)

# -------------------------------------------------------------------------
# Test Group 1: Secret and PII Redaction
# -------------------------------------------------------------------------


def test_redactor_secrets_and_pii() -> None:
    """Test redaction of API keys, bearer tokens, emails, and JSON credentials."""
    redactor = SecretRedactor(max_snippet_length=200)

    raw_text = (
        "Encountered error for user alice.smith@enterprise-corp.com using key "
        "sk-proj-abc12345678901234567890 and Anthropic key sk-ant-api03-abcdef12345678901234. "
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9. Header contained "
        '{"api_key": "super_secret_token_12345", "password": "my_hidden_password"}.'
    )

    sanitized = redactor.redact_text(raw_text)

    # 1. Emails
    assert "alice.smith@enterprise-corp.com" not in sanitized
    assert "[REDACTED_EMAIL]" in sanitized

    # 2. OpenAI Key
    assert "sk-proj-abc12345678901234567890" not in sanitized
    assert "[REDACTED_OPENAI_KEY]" in sanitized

    # 3. Anthropic Key
    assert "sk-ant-api03-abcdef12345678901234" not in sanitized
    assert "[REDACTED_ANTHROPIC_KEY]" in sanitized

    # 4. Bearer Token
    assert "Bearer [REDACTED_TOKEN]" in sanitized

    # 5. JSON Secrets
    assert "super_secret_token_12345" not in sanitized
    assert "my_hidden_password" not in sanitized
    assert "[REDACTED_SECRET]" in sanitized


def test_redactor_truncation_limits() -> None:
    """Test truncation limit so logs and database entries do not grow unbounded."""
    redactor = SecretRedactor(max_snippet_length=50)
    long_string = "A" * 150

    truncated = redactor.truncate(long_string, max_length=50)
    assert len(truncated) == 50
    assert truncated.endswith("...")


def test_redactor_custom_patterns() -> None:
    """Test registering custom domain-specific redaction patterns."""
    redactor = SecretRedactor()
    redactor.add_pattern("internal_id", re.compile(r"SECRET-ID-\d+"), "[REDACTED_INTERNAL_ID]")

    text = "Querying internal ID: SECRET-ID-99281 for vendor."
    sanitized = redactor.redact_text(text)

    assert "SECRET-ID-99281" not in sanitized
    assert "[REDACTED_INTERNAL_ID]" in sanitized


# -------------------------------------------------------------------------
# Test Group 2: Failure Store Persistence and Eventual Success
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_failure_store_persistence_and_eventual_success() -> None:
    """Test recording failure records in SQLite, redaction upon write, and eventual success update."""
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")
    await store.initialize()

    record_1 = FailureRecordInput(
        request_id="REQ-001",
        schema_name="ExtractedInvoice",
        schema_version="v2",
        model="gpt-4o-mini",
        attempt_number=1,
        failure_class="validation_error",
        field_path="vendor.email",
        error_type="string_pattern_mismatch",
        error_message="Invalid email for admin@corp-internal.com",
        raw_output='{"vendor": {"email": "admin@corp-internal.com", "key": "sk-12345678901234567890"}}',
        prompt="Extract invoice from document.",
        latency_ms=150.0,
        tokens_used=120,
    )

    persisted = await store.record_failure(record_1)
    assert persisted is True

    # Check top failing fields
    fields = await store.get_top_failing_fields()
    assert len(fields) == 1
    assert fields[0] == ("vendor.email", 1)

    # Initial recovery rate is 0.0%
    rate_initial = await store.get_retry_success_rate()
    assert rate_initial == 0.0

    # Mark eventual success for REQ-001
    updated_count = await store.mark_eventual_success("REQ-001")
    assert updated_count == 1

    # Recovery rate is now 100.0%
    rate_after = await store.get_retry_success_rate()
    assert rate_after == 100.0

    await store.close()


# -------------------------------------------------------------------------
# Test Group 3: Analytics Aggregations
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_failure_store_analytics_aggregates() -> None:
    """Test top failing fields, error types, per-model rates, and recovery rates."""
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")
    await store.initialize()

    # Seed 4 failure incidents across 3 requests
    now = datetime.now(UTC)

    # Request 1 (Model: gpt-4o, fails items.0.total)
    await store.record_failure(
        FailureRecordInput(
            request_id="REQ-A",
            schema_name="ExtractedInvoice",
            schema_version="v2",
            model="gpt-4o",
            attempt_number=1,
            failure_class="validation_error",
            field_path="items.0.total",
            error_type="greater_than",
            error_message="Must be greater than 0",
            raw_output="{}",
            prompt="p",
            timestamp=now,
        )
    )

    # Request 2 (Model: gpt-4o-mini, fails items.0.total and vendor.tax_id)
    await store.record_failure(
        FailureRecordInput(
            request_id="REQ-B",
            schema_name="ExtractedInvoice",
            schema_version="v2",
            model="gpt-4o-mini",
            attempt_number=1,
            failure_class="validation_error",
            field_path="items.0.total",
            error_type="greater_than",
            error_message="Must be greater than 0",
            raw_output="{}",
            prompt="p",
            timestamp=now,
        )
    )
    await store.record_failure(
        FailureRecordInput(
            request_id="REQ-B",
            schema_name="ExtractedInvoice",
            schema_version="v2",
            model="gpt-4o-mini",
            attempt_number=2,
            failure_class="validation_error",
            field_path="vendor.tax_id",
            error_type="string_pattern_mismatch",
            error_message="Pattern failed",
            raw_output="{}",
            prompt="p",
            timestamp=now,
        )
    )

    # Request 3 (Model: claude-3-5-sonnet, fails document_type)
    await store.record_failure(
        FailureRecordInput(
            request_id="REQ-C",
            schema_name="ExtractedInvoice",
            schema_version="v1",
            model="claude-3-5-sonnet",
            attempt_number=1,
            failure_class="validation_error",
            field_path="document_type",
            error_type="literal_error",
            error_message="Not in literal set",
            raw_output="{}",
            prompt="p",
            timestamp=now,
        )
    )

    # Mark REQ-A and REQ-B as recovered (2 out of 3 requests recovered)
    await store.mark_eventual_success("REQ-A")
    await store.mark_eventual_success("REQ-B")

    # 1. Top failing fields
    top_fields = await store.get_top_failing_fields(limit=5)
    assert top_fields[0] == ("items.0.total", 2)
    field_names = [f[0] for f in top_fields]
    assert "vendor.tax_id" in field_names
    assert "document_type" in field_names

    # 2. Top error types
    top_types = await store.get_top_error_types(limit=5)
    assert top_types[0] == ("greater_than", 2)

    # 3. Per-model failure counts
    model_rates = await store.get_per_model_failure_rates()
    assert model_rates["gpt-4o-mini"] == 2
    assert model_rates["gpt-4o"] == 1
    assert model_rates["claude-3-5-sonnet"] == 1

    # 4. Recovery rate: 2 recovered out of 3 total requests = 66.67%
    success_rate = await store.get_retry_success_rate()
    assert success_rate == 66.67

    # Filtered by schema_version="v2"
    v2_fields = await store.get_top_failing_fields(schema_version="v2")
    assert all(f[0] != "document_type" for f in v2_fields)

    await store.close()


# -------------------------------------------------------------------------
# Test Group 4: Sampling Configuration
# -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sampling_rate_zero_drops_all() -> None:
    """Test sampling_rate=0.0 drops all failure writes."""
    store = SQLAlchemyValidationFailureStore(
        db_url="sqlite+aiosqlite:///:memory:",
        sampling_rate=0.0,
    )
    await store.initialize()

    persisted = await store.record_failure(
        FailureRecordInput(
            request_id="REQ-SAMPLED",
            schema_name="Test",
            model="gpt-4o",
            attempt_number=1,
            failure_class="validation_error",
            field_path="field",
            error_type="type",
            error_message="msg",
            raw_output="{}",
            prompt="p",
        )
    )

    assert persisted is False
    fields = await store.get_top_failing_fields()
    assert len(fields) == 0

    await store.close()


# -------------------------------------------------------------------------
# Test Group 5: CLI Analytics Command
# -------------------------------------------------------------------------


def test_cli_failures_command_execution(tmp_path: Path) -> None:
    """Test CLI `structured-agent failures` execution against a temporary SQLite database."""
    db_file = tmp_path / "test_failures.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["failures", "--since", "24h", "--db-url", db_url, "--top-errors"],
    )

    assert result.exit_code == 0
    assert "VALIDATION FAILURE AUDIT & RECOVERY REPORT" in result.output
    assert "Retry Success Rate" in result.output
    assert "PER-MODEL FAILURE BREAKDOWN" in result.output
    assert "MOST COMMON FAILING FIELDS" in result.output
