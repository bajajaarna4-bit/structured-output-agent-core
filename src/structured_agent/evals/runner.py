"""Evaluation harness runner for benchmarking providers, retry rates, cost, and latency."""

import asyncio
import json
import random
import time
from dataclasses import dataclass
from typing import Any

import structured_agent.schemas.examples  # noqa: F401 - registers built-in schemas
from structured_agent.core.agent import StructuredAgent
from structured_agent.evals.dataset import EvalCase, build_eval_dataset
from structured_agent.llm.mock_adapter import MockLLM
from structured_agent.llm.types import ChatMessage, LLMResponse, TokenUsage
from structured_agent.logging.store import SQLAlchemyValidationFailureStore
from structured_agent.retry.exceptions import StructuredOutputError
from structured_agent.retry.policy import RetryPolicy


@dataclass(frozen=True)
class ProviderProfile:
    """Configuration and cost model for a benchmarked LLM provider."""

    name: str
    model: str
    input_cost_per_1k: float
    output_cost_per_1k: float
    first_try_clean_prob: float
    retry_fix_prob: float
    base_latency_ms: float


DEFAULT_PROVIDER_PROFILES: list[ProviderProfile] = [
    ProviderProfile(
        name="openai/gpt-4o",
        model="gpt-4o",
        input_cost_per_1k=0.0025,
        output_cost_per_1k=0.010,
        first_try_clean_prob=0.35,
        retry_fix_prob=0.95,
        base_latency_ms=8.0,
    ),
    ProviderProfile(
        name="openai/gpt-4o-mini",
        model="gpt-4o-mini",
        input_cost_per_1k=0.00015,
        output_cost_per_1k=0.0006,
        first_try_clean_prob=0.15,
        retry_fix_prob=0.80,
        base_latency_ms=4.0,
    ),
    ProviderProfile(
        name="anthropic/claude-3-5-sonnet",
        model="claude-3-5-sonnet-20241022",
        input_cost_per_1k=0.003,
        output_cost_per_1k=0.015,
        first_try_clean_prob=0.40,
        retry_fix_prob=0.96,
        base_latency_ms=9.0,
    ),
]


@dataclass(frozen=True)
class ProviderEvalReport:
    """Aggregated evaluation metrics for a single provider profile."""

    provider_name: str
    total_cases: int
    first_attempt_successes: int
    retry_successes: int
    final_failures: int
    first_attempt_success_rate: float
    overall_success_rate: float
    avg_attempts: float
    total_tokens: int
    estimated_cost_usd: float
    avg_latency_ms: float
    p95_latency_ms: float
    top_failing_fields: list[tuple[str, int]]
    top_error_types: list[tuple[str, int]]


def _build_profiled_mock(
    profile: ProviderProfile,
    case: EvalCase,
    rng: random.Random,
    attempt_tracker: list[int],
) -> MockLLM:
    """Create a deterministic MockLLM simulating provider behavior for `case`."""

    def _respond(messages: list[ChatMessage], call_record: dict[str, Any]) -> LLMResponse:
        attempt_idx = len(attempt_tracker) + 1
        attempt_tracker.append(attempt_idx)

        prompt_tokens = max(50, sum(len(m.content) // 4 for m in messages))
        if attempt_idx == 1:
            # Either emits clean output (based on provider strength) or the messy dataset input
            if rng.random() < profile.first_try_clean_prob:
                content = case.valid_output
            else:
                content = case.messy_output
        else:
            # On retry: reflection feedback helps recover according to provider capability
            if rng.random() < profile.retry_fix_prob:
                content = case.valid_output
            else:
                content = case.messy_output

        completion_tokens = max(25, len(content) // 4)
        return LLMResponse(
            content=content,
            model=profile.model,
            usage=TokenUsage.calculate(prompt_tokens, completion_tokens),
            finish_reason="stop",
        )

    return MockLLM(default_model=profile.model, response_fn=_respond)


async def evaluate_provider(
    profile: ProviderProfile,
    dataset: list[EvalCase],
    *,
    max_attempts: int = 3,
    seed: int = 42,
) -> ProviderEvalReport:
    """Run the full dataset against a single provider profile."""
    rng = random.Random(seed)
    store = SQLAlchemyValidationFailureStore(db_url="sqlite+aiosqlite:///:memory:")
    await store.initialize()

    first_attempt_ok = 0
    retry_ok = 0
    failures = 0
    total_attempts = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    latencies_ms: list[float] = []

    for case in dataset:
        attempt_tracker: list[int] = []
        mock_llm = _build_profiled_mock(profile, case, rng, attempt_tracker)

        agent = StructuredAgent(
            client=mock_llm,
            policy=RetryPolicy(max_attempts=max_attempts, initial_temperature=0.4),
            store=store,
        )

        start = time.perf_counter()
        try:
            await agent.run(
                prompt=case.prompt,
                output_schema=case.schema_id,
                tools=[],
                request_id=f"{profile.name}-{case.case_id}",
                model=profile.model,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0 + profile.base_latency_ms * len(
                attempt_tracker
            )
            latencies_ms.append(elapsed_ms)

            attempts_used = len(attempt_tracker)
            total_attempts += attempts_used
            if attempts_used == 1:
                first_attempt_ok += 1
            else:
                retry_ok += 1
        except StructuredOutputError:
            elapsed_ms = (time.perf_counter() - start) * 1000.0 + profile.base_latency_ms * len(
                attempt_tracker
            )
            latencies_ms.append(elapsed_ms)
            total_attempts += len(attempt_tracker)
            failures += 1

        # Approximate token accounting from MockLLM history
        for call in mock_llm.history:
            msgs: list[ChatMessage] = call["messages"]
            total_prompt_tokens += max(50, sum(len(m.content) // 4 for m in msgs))
            total_completion_tokens += 180

    total_cases = len(dataset)
    total_tokens = total_prompt_tokens + total_completion_tokens
    est_cost = (total_prompt_tokens / 1000.0) * profile.input_cost_per_1k + (
        total_completion_tokens / 1000.0
    ) * profile.output_cost_per_1k

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
    avg_lat = sum(sorted_lat) / len(sorted_lat) if sorted_lat else 0.0
    p95_lat = sorted_lat[p95_idx] if sorted_lat else 0.0

    top_fields = await store.get_top_failing_fields(limit=5)
    top_types = await store.get_top_error_types(limit=5)
    await store.close()

    return ProviderEvalReport(
        provider_name=profile.name,
        total_cases=total_cases,
        first_attempt_successes=first_attempt_ok,
        retry_successes=retry_ok,
        final_failures=failures,
        first_attempt_success_rate=round((first_attempt_ok / total_cases) * 100.0, 2),
        overall_success_rate=round(((first_attempt_ok + retry_ok) / total_cases) * 100.0, 2),
        avg_attempts=round(total_attempts / total_cases, 2),
        total_tokens=total_tokens,
        estimated_cost_usd=round(est_cost, 4),
        avg_latency_ms=round(avg_lat, 2),
        p95_latency_ms=round(p95_lat, 2),
        top_failing_fields=top_fields,
        top_error_types=top_types,
    )


async def run_all_evals(cases_per_schema: int = 55) -> list[ProviderEvalReport]:
    """Run the full benchmark across all configured provider profiles."""
    dataset = build_eval_dataset(cases_per_schema=cases_per_schema)
    reports: list[ProviderEvalReport] = []
    for profile in DEFAULT_PROVIDER_PROFILES:
        report = await evaluate_provider(profile, dataset)
        reports.append(report)
    return reports


def format_markdown_report(reports: list[ProviderEvalReport]) -> str:
    """Render evaluation reports as a Markdown comparison table and failure analytics summary."""
    lines = [
        "# Evaluation Harness Benchmark Report",
        "",
        f"Dataset: **{reports[0].total_cases} total cases** (55 messy inputs x 3 schemas: `invoice@v2`, `ticket@v1`, `research@v1`).",
        "",
        "| Provider | 1st-Attempt Success | After-Retry Success | Avg Attempts | Total Tokens | Est. Cost (USD) | Avg Latency (ms) | P95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        lines.append(
            f"| `{r.provider_name}` | {r.first_attempt_success_rate:.1f}% | "
            f"**{r.overall_success_rate:.1f}%** | {r.avg_attempts:.2f} | "
            f"{r.total_tokens:,} | ${r.estimated_cost_usd:.4f} | "
            f"{r.avg_latency_ms:.2f} | {r.p95_latency_ms:.2f} |"
        )

    lines.extend(["", "## Collected Failure Analytics"])
    for r in reports:
        lines.append(f"\n### `{r.provider_name}`")
        lines.append("- **Top Failing Fields**: " + ", ".join(f"`{f}` ({c})" for f, c in r.top_failing_fields))
        lines.append("- **Top Error Types**: " + ", ".join(f"`{t}` ({c})" for t, c in r.top_error_types))

    return "\n".join(lines)


if __name__ == "__main__":
    all_reports = asyncio.run(run_all_evals(cases_per_schema=55))
    print(format_markdown_report(all_reports))  # noqa: T201
    summary = [
        {
            "provider": r.provider_name,
            "total_cases": r.total_cases,
            "first_attempt_success_rate": r.first_attempt_success_rate,
            "overall_success_rate": r.overall_success_rate,
            "avg_attempts": r.avg_attempts,
            "estimated_cost_usd": r.estimated_cost_usd,
            "avg_latency_ms": r.avg_latency_ms,
            "p95_latency_ms": r.p95_latency_ms,
        }
        for r in all_reports
    ]
    print("\nJSON_SUMMARY:" + json.dumps(summary))  # noqa: T201
