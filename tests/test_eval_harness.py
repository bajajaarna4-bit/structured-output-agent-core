"""Unit tests for the evaluation dataset and benchmark runner."""

import pytest

from structured_agent.evals.dataset import build_eval_dataset
from structured_agent.evals.runner import (
    DEFAULT_PROVIDER_PROFILES,
    evaluate_provider,
    format_markdown_report,
)


def test_eval_dataset_size_and_coverage() -> None:
    """Dataset must contain 50+ messy inputs per schema across all 3 schemas."""
    dataset = build_eval_dataset(cases_per_schema=55)
    assert len(dataset) == 165

    by_schema: dict[str, int] = {}
    for case in dataset:
        by_schema[case.schema_id] = by_schema.get(case.schema_id, 0) + 1

    assert by_schema["invoice@v2"] == 55
    assert by_schema["ticket@v1"] == 55
    assert by_schema["research@v1"] == 55


@pytest.mark.asyncio
async def test_eval_runner_produces_metrics_and_markdown() -> None:
    """Evaluation runner computes success rates, attempts, cost, latency, and failure analytics."""
    dataset = build_eval_dataset(cases_per_schema=16)  # 48 total cases for fast unit test
    report = await evaluate_provider(DEFAULT_PROVIDER_PROFILES[0], dataset, max_attempts=3)

    assert report.total_cases == 48
    assert report.first_attempt_success_rate >= 0.0
    assert report.overall_success_rate >= report.first_attempt_success_rate
    assert report.avg_attempts >= 1.0
    assert report.estimated_cost_usd > 0.0
    assert report.avg_latency_ms > 0.0
    assert len(report.top_failing_fields) > 0
    assert len(report.top_error_types) > 0

    md = format_markdown_report([report])
    assert "Evaluation Harness Benchmark Report" in md
    assert report.provider_name in md
