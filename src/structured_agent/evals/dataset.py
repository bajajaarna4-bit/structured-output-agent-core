"""Evaluation dataset generator: 55 messy inputs per schema (165 total cases)."""

import copy
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvalCase:
    """A single evaluation test case with messy first-attempt output and expected schema."""

    case_id: str
    schema_id: str
    category: str
    prompt: str
    messy_output: str
    valid_output: str
    repairable_by_enforcer: bool


def _base_invoice() -> dict[str, Any]:
    return {
        "invoice_number": "INV-2024-001",
        "document_type": "tax_invoice",
        "vendor": {
            "name": "Acme Systems Inc.",
            "tax_id": "US-TAX-98765",
            "email": "billing@acmesystems.com",
            "address": "100 Tech Blvd, San Jose, CA",
        },
        "status": "ISSUED",
        "currency": "USD",
        "items": [
            {
                "item_id": "ITEM-1",
                "description": "Cloud Compute Cluster",
                "quantity": 2,
                "unit_price": 500.0,
                "total": 1000.0,
            }
        ],
        "subtotal": 1000.0,
        "tax_rate": 0.1,
        "tax_amount": 100.0,
        "total_amount": 1100.0,
        "payment_terms": {"net_days": 30, "early_discount_percent": 2.0},
    }


def _base_ticket() -> dict[str, Any]:
    return {
        "ticket_id": "TCK-10492",
        "customer_id": "CUST-8821",
        "category": "SECURITY",
        "priority": "CRITICAL",
        "sentiment": "FRUSTRATED",
        "sentiment_score": -0.85,
        "issue_summary": "Unauthorized API token usage detected in production gateway logs.",
        "root_cause_hypothesis": "Leaked CI/CD secret in public build log.",
        "tags": ["security", "urgent", "api"],
        "requires_escalation": True,
        "escalation_tier": "tier_3",
    }


def _base_research() -> dict[str, Any]:
    return {
        "study_id": "RES-AI2026",
        "domain": "LLM Reliability",
        "executive_summary": (
            "Empirical evaluation of strict schema enforcement and error-aware reflection "
            "across multi-step agentic workflows."
        ),
        "key_findings": [
            "Strict Pydantic validation eliminates downstream type errors.",
            "Error-aware reflection resolves over 90% of schema violations.",
        ],
        "confidence_score": 0.91,
        "methodology": "systematic_review",
        "citations": [
            {
                "title": "Structured Agentic Systems at Scale",
                "authors": ["Dr. Jane Doe"],
                "publication_year": 2025,
                "doi_or_url": "https://doi.org/10.1145/3372278.3390678",
                "credibility": "TIER_1_PEER_REVIEWED",
            },
            {
                "title": "Self-Healing Validation Loops in Practice",
                "authors": ["Prof. Alan Smith"],
                "publication_year": 2024,
                "doi_or_url": "https://arxiv.org/abs/2401.12345",
                "credibility": "TIER_2_PREPRINT",
            },
        ],
    }


def _build_cases_for_schema(
    schema_id: str,
    base_dict: dict[str, Any],
    count: int = 55,
) -> list[EvalCase]:
    """Generate `count` diverse messy inputs for a given schema."""
    cases: list[EvalCase] = []
    valid_json = json.dumps(base_dict)

    for i in range(count):
        case_id = f"{schema_id}-{i + 1:03d}"
        mod = i % 8

        if mod == 0:
            # Clean valid JSON
            category = "clean_valid"
            messy = valid_json
            repairable = True
        elif mod == 1:
            # Markdown fenced JSON with leading/trailing prose
            category = "fenced_prose"
            messy = (
                f"Sure! Here is the extracted {schema_id} payload:\n"
                f"```json\n{json.dumps(base_dict, indent=2)}\n```\n"
                "Let me know if you need anything else."
            )
            repairable = True
        elif mod == 2:
            # Truncated JSON (repairable)
            category = "truncated_json"
            messy = valid_json.rstrip(" }]\n")
            repairable = True
        elif mod == 3:
            # Wrong types (stringified numbers/booleans)
            category = "type_coercion_error"
            bad = copy.deepcopy(base_dict)
            if schema_id == "invoice@v2":
                bad["items"][0]["quantity"] = "2"
                bad["subtotal"] = "1000.0"
            elif schema_id == "ticket@v1":
                bad["sentiment_score"] = "-0.85"
                bad["requires_escalation"] = "true"
            else:
                bad["confidence_score"] = "0.91"
                bad["citations"][0]["publication_year"] = "2025"
            messy = json.dumps(bad)
            repairable = False
        elif mod == 4:
            # Extra hallucinated fields
            category = "extra_fields"
            bad = copy.deepcopy(base_dict)
            bad["hallucinated_notes"] = f"extra note #{i}"
            bad["internal_confidence"] = 0.99
            messy = json.dumps(bad)
            repairable = False
        elif mod == 5:
            # Missing required fields
            category = "missing_required"
            bad = copy.deepcopy(base_dict)
            if schema_id == "invoice@v2":
                del bad["invoice_number"]
                del bad["vendor"]["tax_id"]
            elif schema_id == "ticket@v1":
                del bad["ticket_id"]
                del bad["issue_summary"]
            else:
                del bad["study_id"]
                del bad["executive_summary"]
            messy = json.dumps(bad)
            repairable = False
        elif mod == 6:
            # Cross-field model_validator violation
            category = "cross_field_violation"
            bad = copy.deepcopy(base_dict)
            if schema_id == "invoice@v2":
                bad["total_amount"] = 9999.99
            elif schema_id == "ticket@v1":
                bad["priority"] = "CRITICAL"
                bad["requires_escalation"] = False
                bad["escalation_tier"] = None
            else:
                bad["confidence_score"] = 0.95
                bad["citations"] = [bad["citations"][1]]  # Only 1 Tier-2 preprint
            messy = json.dumps(bad)
            repairable = False
        else:
            # Unparseable conversational prose
            category = "unparseable_prose"
            messy = f"I apologize, I could not find the {schema_id} fields in document #{i}."
            repairable = False

        cases.append(
            EvalCase(
                case_id=case_id,
                schema_id=schema_id,
                category=category,
                prompt=f"Process input #{i + 1} for {schema_id}.",
                messy_output=messy,
                valid_output=valid_json,
                repairable_by_enforcer=repairable,
            )
        )

    return cases


def build_eval_dataset(cases_per_schema: int = 55) -> list[EvalCase]:
    """Build the full evaluation dataset (55 cases per schema = 165 total by default)."""
    dataset: list[EvalCase] = []
    dataset.extend(_build_cases_for_schema("invoice@v2", _base_invoice(), count=cases_per_schema))
    dataset.extend(_build_cases_for_schema("ticket@v1", _base_ticket(), count=cases_per_schema))
    dataset.extend(_build_cases_for_schema("research@v1", _base_research(), count=cases_per_schema))
    return dataset
