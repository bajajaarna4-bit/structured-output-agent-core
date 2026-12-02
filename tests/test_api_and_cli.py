"""Tests for the FastAPI POST /run endpoint and CLI `structured-agent run` command."""

import asyncio
import json
from pathlib import Path
from typing import Any

from click.testing import CliRunner
from fastapi.testclient import TestClient

from structured_agent.api import create_app
from structured_agent.cli import main
from structured_agent.core.agent import StructuredAgent
from structured_agent.llm.mock_adapter import MockLLM
from structured_agent.logging.store import SQLAlchemyValidationFailureStore
from structured_agent.retry.policy import RetryPolicy


def test_cli_run_command_with_input_file_and_json_flag(
    tmp_path: Path,
    valid_invoice_dict: dict[str, Any],
) -> None:
    """Test `structured-agent run --schema invoice@v2 --input file.txt --json`."""
    input_file = tmp_path / "invoice.txt"
    input_file.write_text("Invoice INV-2024-001 from Acme Systems Inc.", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "run",
            "--schema",
            "invoice@v2",
            "--input",
            str(input_file),
            "--provider",
            "mock",
            "--mock-response",
            json.dumps(valid_invoice_dict),
            "--json",
        ],
    )

    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert parsed["invoice_number"] == "INV-2024-001"
    assert parsed["total_amount"] == 1375.0


def test_api_run_success(valid_invoice_dict: dict[str, Any]) -> None:
    """Test POST /run returns 200 and validated payload on success."""
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")
    mock_llm = MockLLM(responses=[json.dumps(valid_invoice_dict)])
    agent = StructuredAgent(client=mock_llm, store=store)
    app = create_app(agent=agent)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/run",
                json={
                    "prompt": "Extract invoice",
                    "schema_id": "invoice@v2",
                    "request_id": "REQ-API-200",
                },
            )

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "success"
        assert body["request_id"] == "REQ-API-200"
        assert body["schema_name"] == "ExtractedInvoice"
        assert body["data"]["invoice_number"] == "INV-2024-001"
    finally:
        asyncio.run(store.close())


def test_api_run_validation_failure_returns_attempt_history() -> None:
    """Test POST /run returns 422 with structured error body and full attempt history."""
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")
    mock_llm = MockLLM(
        responses=[
            '{"bad": 1}',
            '{"invoice_number": "INVALID"}',
        ]
    )
    agent = StructuredAgent(
        client=mock_llm,
        policy=RetryPolicy(max_attempts=2),
        store=store,
    )
    app = create_app(agent=agent)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/run",
                json={
                    "prompt": "Extract invoice",
                    "schema_id": "invoice@v2",
                    "request_id": "REQ-API-422",
                },
            )

        assert response.status_code == 422
        body = response.json()
        assert body["status"] == "error"
        assert body["error_type"] == "StructuredOutputError"
        assert body["request_id"] == "REQ-API-422"
        assert len(body["attempts"]) == 2
        assert body["attempts"][0]["attempt_number"] == 1
        assert body["attempts"][1]["attempt_number"] == 2
        assert len(body["attempts"][0]["errors"]) > 0
    finally:
        asyncio.run(store.close())


def test_api_run_unknown_schema_returns_404() -> None:
    """Test POST /run returns 404 when requested schema_id is not registered."""
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")
    agent = StructuredAgent(client=MockLLM(), store=store)
    app = create_app(agent=agent)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/run",
                json={"prompt": "Hello", "schema_id": "does_not_exist@v99"},
            )

        assert response.status_code == 404
    finally:
        asyncio.run(store.close())
