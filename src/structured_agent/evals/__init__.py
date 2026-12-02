"""Evaluation dataset and benchmark runner."""

from structured_agent.evals.dataset import EvalCase, build_eval_dataset
from structured_agent.evals.runner import (
    DEFAULT_PROVIDER_PROFILES,
    ProviderEvalReport,
    ProviderProfile,
    evaluate_provider,
    format_markdown_report,
    run_all_evals,
)

__all__ = [
    "DEFAULT_PROVIDER_PROFILES",
    "EvalCase",
    "ProviderEvalReport",
    "ProviderProfile",
    "build_eval_dataset",
    "evaluate_provider",
    "format_markdown_report",
    "run_all_evals",
]
