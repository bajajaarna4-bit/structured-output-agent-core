"""Pytest fixtures and test helpers for structured_agent tests."""

from typing import Any

import pytest

from structured_agent.schemas.registry import SchemaRegistry


@pytest.fixture
def fresh_registry() -> SchemaRegistry:
    """Provide an isolated, empty SchemaRegistry instance."""
    return SchemaRegistry()


@pytest.fixture
def valid_invoice_dict() -> dict[str, Any]:
    """Provide a valid dictionary payload for ExtractedInvoice."""
    return {
        "invoice_number": "INV-2024-001",
        "document_type": "tax_invoice",
        "vendor": {
            "name": "Acme Systems Inc.",
            "tax_id": "US-TAX-98765",
            "email": "billing@acmesystems.com",
            "address": "100 Tech Blvd, Silicon Valley, CA",
        },
        "status": "ISSUED",
        "currency": "USD",
        "items": [
            {
                "item_id": "ITEM-1",
                "description": "Cloud Hosting Enterprise Tier",
                "quantity": 2,
                "unit_price": 500.0,
                "total": 1000.0,
            },
            {
                "item_id": "ITEM-2",
                "description": "Dedicated Support Retainer",
                "quantity": 1,
                "unit_price": 250.0,
                "total": 250.0,
            },
        ],
        "subtotal": 1250.0,
        "tax_rate": 0.10,
        "tax_amount": 125.0,
        "total_amount": 1375.0,
        "payment_terms": {
            "net_days": 30,
            "early_discount_percent": 2.0,
        },
    }
