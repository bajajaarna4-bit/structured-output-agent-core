"""Tests for example production schemas: SupportTicketTriage and ResearchSummary."""

import json

from structured_agent.core.enforcer import OutputEnforcer
from structured_agent.schemas.examples import (
    ResearchSummary,
    SupportTicketTriage,
    TicketPriority,
)

# -------------------------------------------------------------------------
# SupportTicketTriage Tests
# -------------------------------------------------------------------------


def test_support_ticket_triage_valid() -> None:
    """Test valid support ticket triage payload."""
    payload = {
        "ticket_id": "TCK-10948",
        "customer_id": "CUST-992",
        "category": "SECURITY",
        "priority": "CRITICAL",
        "sentiment": "FRUSTRATED",
        "sentiment_score": -0.85,
        "issue_summary": "Potential unauthorized access attempt detected on production API gateway.",
        "root_cause_hypothesis": "API key leak or compromised credential in automated CI job.",
        "tags": ["security", "api_gateway", "urgent"],
        "requires_escalation": True,
        "escalation_tier": "tier_3",
    }

    outcome = OutputEnforcer.enforce(json.dumps(payload), SupportTicketTriage)
    assert outcome.success is True
    assert outcome.parsed_model is not None
    assert outcome.parsed_model.priority == TicketPriority.CRITICAL


def test_support_ticket_critical_escalation_violation() -> None:
    """Critical ticket must have requires_escalation=True and tier_3/engineering_lead."""
    payload = {
        "ticket_id": "TCK-10948",
        "customer_id": "CUST-992",
        "category": "SECURITY",
        "priority": "CRITICAL",
        "sentiment": "FRUSTRATED",
        "sentiment_score": -0.85,
        "issue_summary": "Potential unauthorized access attempt detected on production API gateway.",
        "tags": ["security"],
        "requires_escalation": False,  # VIOLATION: Critical cannot be False
        "escalation_tier": None,
    }

    outcome = OutputEnforcer.enforce(json.dumps(payload), SupportTicketTriage)
    assert outcome.success is False
    assert any("CRITICAL priority must have requires_escalation=True" in err.message for err in outcome.errors)


def test_support_ticket_sentiment_inconsistency() -> None:
    """Severe negative sentiment score (-0.8) cannot be labeled as SATISFIED."""
    payload = {
        "ticket_id": "TCK-10948",
        "customer_id": "CUST-992",
        "category": "BILLING",
        "priority": "LOW",
        "sentiment": "SATISFIED",  # VIOLATION with score -0.8
        "sentiment_score": -0.8,
        "issue_summary": "Invoice discount was not applied during the checkout process.",
        "tags": ["billing"],
        "requires_escalation": False,
        "escalation_tier": None,
    }

    outcome = OutputEnforcer.enforce(json.dumps(payload), SupportTicketTriage)
    assert outcome.success is False
    assert any("Inconsistent sentiment" in err.message for err in outcome.errors)


# -------------------------------------------------------------------------
# ResearchSummary Tests
# -------------------------------------------------------------------------


def test_research_summary_valid() -> None:
    """Test valid research summary with rigorous citations."""
    payload = {
        "study_id": "RES-AI892",
        "domain": "Machine Learning Safety",
        "executive_summary": (
            "This empirical study evaluates the failure modes of autonomous LLM tool calling "
            "under adversarial perturbation and schema drift conditions."
        ),
        "key_findings": [
            "Strict schema enforcement reduces downstream crashes by 99.4%",
            "Self-healing reflection loops resolve 92% of syntax errors on attempt 1",
        ],
        "confidence_score": 0.92,
        "methodology": "systematic_review",
        "citations": [
            {
                "title": "Verifiable Multi-Agent Systems in Production",
                "authors": ["Dr. Jane Doe", "Dr. Alan Smith"],
                "publication_year": 2024,
                "doi_or_url": "https://doi.org/10.1145/3372278.3390678",
                "credibility": "TIER_1_PEER_REVIEWED",
            },
            {
                "title": "Formal Methods for Autonomous Software Agents",
                "authors": ["Prof. Robert Taylor"],
                "publication_year": 2023,
                "doi_or_url": "https://arxiv.org/abs/2301.00001",
                "credibility": "TIER_2_PREPRINT",
            },
        ],
    }

    outcome = OutputEnforcer.enforce(json.dumps(payload), ResearchSummary)
    assert outcome.success is True
    assert outcome.parsed_model is not None
    assert len(outcome.parsed_model.citations) == 2


def test_research_summary_high_confidence_lacks_peer_reviewed() -> None:
    """High confidence (>=0.85) without any peer-reviewed citation fails cross-validation."""
    payload = {
        "study_id": "RES-AI892",
        "domain": "AI Governance",
        "executive_summary": "Comprehensive analysis of global regulatory frameworks for agentic systems.",
        "key_findings": ["Regulatory compliance requires immutable audit logs."],
        "confidence_score": 0.95,  # High confidence
        "methodology": "systematic_review",
        "citations": [
            {
                "title": "Tech Blog on AI Governance",
                "authors": ["Blogger Bob"],
                "publication_year": 2024,
                "doi_or_url": "https://example.com/blog/governance",
                "credibility": "TIER_4_INDUSTRY_BLOG",  # Only Tier 4
            },
            {
                "title": "Preprint on Global Rules",
                "authors": ["Researcher Alice"],
                "publication_year": 2024,
                "doi_or_url": "https://arxiv.org/abs/2401.99999",
                "credibility": "TIER_2_PREPRINT",  # No Tier 1
            },
        ],
    }

    outcome = OutputEnforcer.enforce(json.dumps(payload), ResearchSummary)
    assert outcome.success is False
    assert any("requires at least one TIER_1_PEER_REVIEWED citation" in err.message for err in outcome.errors)


def test_research_summary_meta_analysis_insufficient_citations() -> None:
    """Meta-analysis methodology requires at least 3 citations."""
    payload = {
        "study_id": "RES-AI892",
        "domain": "AI Governance",
        "executive_summary": "Meta-analytic synthesis of multi-agent alignment papers from 2020 to 2024.",
        "key_findings": ["Coordination failure is the primary failure mode."],
        "confidence_score": 0.70,
        "methodology": "meta_analysis",  # Requires 3 citations
        "citations": [
            {
                "title": "Paper 1",
                "authors": ["Author A"],
                "publication_year": 2023,
                "doi_or_url": "https://doi.org/10.1000/182",
                "credibility": "TIER_1_PEER_REVIEWED",
            }
        ],
    }

    outcome = OutputEnforcer.enforce(json.dumps(payload), ResearchSummary)
    assert outcome.success is False
    assert any("methodology 'meta_analysis' requires at least 3 citations" in err.message for err in outcome.errors)
