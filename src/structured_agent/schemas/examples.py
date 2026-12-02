"""Production example schemas demonstrating nested models, enums, literals, and validators."""

from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from structured_agent.schemas.base import BaseSchema
from structured_agent.schemas.registry import default_registry

# -------------------------------------------------------------------------
# Example 1: ExtractedInvoice (Nested models, Enums, Literals, Cross-field Math)
# -------------------------------------------------------------------------


class Currency(StrEnum):
    """Supported transaction currencies."""

    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    JPY = "JPY"
    CAD = "CAD"


class InvoiceStatus(StrEnum):
    """Lifecycle status of the invoice."""

    DRAFT = "DRAFT"
    ISSUED = "ISSUED"
    PAID = "PAID"
    OVERDUE = "OVERDUE"
    CANCELLED = "CANCELLED"


class VendorInfo(BaseSchema):
    """Details of the selling vendor entity."""

    name: str = Field(min_length=2, max_length=120, description="Legal entity name")
    tax_id: str = Field(
        pattern=r"^[A-Z0-9\-]{5,20}$",
        description="Official VAT/EIN/Tax identifier",
    )
    email: str = Field(
        pattern=r"^[\w\.\-]+@[\w\.\-]+\.[a-zA-Z]{2,}$",
        description="Vendor billing email",
    )
    address: str | None = Field(default=None, max_length=250)


class PaymentTerms(BaseSchema):
    """Payment conditions and discount terms."""

    net_days: int = Field(ge=0, le=365, description="Net payment window in days")
    early_discount_percent: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Discount percentage for prompt payment",
    )


class InvoiceItem(BaseSchema):
    """Single line-item entry on an invoice."""

    item_id: str = Field(min_length=1, max_length=50)
    description: str = Field(min_length=2, max_length=200)
    quantity: int = Field(gt=0, description="Quantity delivered or billed")
    unit_price: float = Field(gt=0.0, description="Unit cost in specified currency")
    total: float = Field(gt=0.0, description="Total cost for this line item")

    @model_validator(mode="after")
    def validate_line_total(self) -> "InvoiceItem":
        """Verify that line total matches quantity * unit_price within 0.01 tolerance."""
        expected = round(self.quantity * self.unit_price, 2)
        if abs(self.total - expected) > 0.01:
            raise ValueError(
                f"Line item '{self.item_id}' total mismatch: expected {expected} "
                f"({self.quantity} * {self.unit_price}), but received {self.total}"
            )
        return self


class ExtractedInvoice(BaseSchema):
    """Comprehensive invoice representation extracted from documents or images."""

    invoice_number: str = Field(
        pattern=r"^INV-\d{4}-\d{3,}$",
        description="Strict invoice number pattern (e.g. INV-2024-001)",
    )
    document_type: Literal["tax_invoice", "proforma_invoice", "commercial_invoice"]
    vendor: VendorInfo
    status: InvoiceStatus
    currency: Currency
    items: list[InvoiceItem] = Field(min_length=1, description="At least one line item required")
    subtotal: float = Field(gt=0.0)
    tax_rate: float = Field(ge=0.0, le=1.0, description="Fractional tax rate (e.g. 0.20 for 20%)")
    tax_amount: float = Field(ge=0.0)
    total_amount: float = Field(gt=0.0)
    payment_terms: PaymentTerms

    @model_validator(mode="after")
    def validate_financial_consistency(self) -> "ExtractedInvoice":
        """Cross-field validation for item sums, tax calculations, and final total."""
        # 1. Sum of items must match subtotal
        items_sum = round(sum(item.total for item in self.items), 2)
        if abs(self.subtotal - items_sum) > 0.02:
            raise ValueError(
                f"Subtotal mismatch: declared subtotal={self.subtotal}, "
                f"but sum of line items is {items_sum}"
            )

        # 2. Tax calculation consistency
        expected_tax = round(self.subtotal * self.tax_rate, 2)
        if abs(self.tax_amount - expected_tax) > 0.02:
            raise ValueError(
                f"Tax amount mismatch: expected {expected_tax} "
                f"({self.subtotal} * {self.tax_rate}), but received {self.tax_amount}"
            )

        # 3. Final total consistency
        expected_total = round(self.subtotal + self.tax_amount, 2)
        if abs(self.total_amount - expected_total) > 0.02:
            raise ValueError(
                f"Total amount mismatch: expected {expected_total} "
                f"({self.subtotal} + {self.tax_amount}), but received {self.total_amount}"
            )

        return self


# -------------------------------------------------------------------------
# Example 2: SupportTicketTriage (Classification, Sentiment & Escalation)
# -------------------------------------------------------------------------


class TicketPriority(StrEnum):
    """Ticket urgency classification."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class TicketCategory(StrEnum):
    """Problem domain category."""

    BILLING = "BILLING"
    SECURITY = "SECURITY"
    AUTHENTICATION = "AUTHENTICATION"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    BUG_REPORT = "BUG_REPORT"
    FEATURE_REQUEST = "FEATURE_REQUEST"


class CustomerSentiment(StrEnum):
    """Inferred sentiment of customer communication."""

    FRUSTRATED = "FRUSTRATED"
    DISSATISFIED = "DISSATISFIED"
    NEUTRAL = "NEUTRAL"
    SATISFIED = "SATISFIED"
    ENTHUSIASTIC = "ENTHUSIASTIC"


class SupportTicketTriage(BaseSchema):
    """Automated classification, sentiment scoring, and routing for incoming support tickets."""

    ticket_id: str = Field(
        pattern=r"^TCK-[0-9]{4,8}$",
        description="Standard ticket identifier (e.g. TCK-10492)",
    )
    customer_id: str = Field(min_length=3, max_length=64)
    category: TicketCategory
    priority: TicketPriority
    sentiment: CustomerSentiment
    sentiment_score: float = Field(
        ge=-1.0,
        le=1.0,
        description="Sentiment intensity from -1.0 (most negative) to +1.0 (most positive)",
    )
    issue_summary: str = Field(min_length=15, max_length=500)
    root_cause_hypothesis: str | None = Field(default=None, max_length=500)
    tags: list[str] = Field(min_length=1, max_length=10)
    requires_escalation: bool
    escalation_tier: Literal["tier_1", "tier_2", "tier_3", "engineering_lead"] | None = None

    @model_validator(mode="after")
    def validate_triage_policy(self) -> "SupportTicketTriage":
        """Cross-field validation enforcing organizational escalation policies."""
        # 1. Critical tickets MUST be escalated to tier_3 or engineering_lead
        if self.priority == TicketPriority.CRITICAL:
            if not self.requires_escalation:
                raise ValueError("Tickets marked with CRITICAL priority must have requires_escalation=True")
            if self.escalation_tier not in ("tier_3", "engineering_lead"):
                raise ValueError(
                    f"CRITICAL tickets must be escalated to 'tier_3' or 'engineering_lead', "
                    f"got: {self.escalation_tier}"
                )

        # 2. Sentiment score and sentiment category correlation
        if self.sentiment_score < -0.4 and self.sentiment in (
            CustomerSentiment.SATISFIED,
            CustomerSentiment.ENTHUSIASTIC,
        ):
            raise ValueError(
                f"Inconsistent sentiment: sentiment_score is {self.sentiment_score} "
                f"but sentiment was labeled as {self.sentiment.value}"
            )

        # 3. Escalation tier presence
        if self.requires_escalation and self.escalation_tier is None:
            raise ValueError("escalation_tier must be specified when requires_escalation is True")

        return self


# -------------------------------------------------------------------------
# Example 3: ResearchSummary (Academic Synthesis, Citations & Rigor)
# -------------------------------------------------------------------------


class SourceCredibility(StrEnum):
    """Rigorous classification of academic or industry evidence."""

    TIER_1_PEER_REVIEWED = "TIER_1_PEER_REVIEWED"
    TIER_2_PREPRINT = "TIER_2_PREPRINT"
    TIER_3_INSTITUTIONAL_REPORT = "TIER_3_INSTITUTIONAL_REPORT"
    TIER_4_INDUSTRY_BLOG = "TIER_4_INDUSTRY_BLOG"


class Citation(BaseSchema):
    """Referenced academic or empirical evidence source."""

    title: str = Field(min_length=5, max_length=300)
    authors: list[str] = Field(min_length=1, max_length=20)
    publication_year: int = Field(ge=1900, le=2030)
    doi_or_url: str = Field(
        pattern=r"^(https?://|10\.\d{4,9}/)[^\s]+$",
        description="Valid DOI or web URL",
    )
    credibility: SourceCredibility


class ResearchSummary(BaseSchema):
    """Structured research synthesis with verifiable citation requirements."""

    study_id: str = Field(pattern=r"^RES-[A-Z0-9]{4,8}$")
    domain: str = Field(min_length=2, max_length=100)
    executive_summary: str = Field(min_length=30, max_length=2000)
    key_findings: list[str] = Field(min_length=1, max_length=20)
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Epistemic confidence score between 0.0 and 1.0",
    )
    methodology: Literal["systematic_review", "meta_analysis", "observational_cohort", "randomized_control_trial"]
    citations: list[Citation] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_methodological_rigor(self) -> "ResearchSummary":
        """Cross-field validation enforcing evidentiary standards."""
        # High confidence requires at least 2 citations and at least one peer-reviewed source
        if self.confidence_score >= 0.85:
            if len(self.citations) < 2:
                raise ValueError(
                    f"confidence_score of {self.confidence_score} requires at least 2 citations, "
                    f"found {len(self.citations)}"
                )
            has_tier_1 = any(c.credibility == SourceCredibility.TIER_1_PEER_REVIEWED for c in self.citations)
            if not has_tier_1:
                raise ValueError(
                    f"confidence_score of {self.confidence_score} requires at least one "
                    f"TIER_1_PEER_REVIEWED citation"
                )

        # Meta-analysis requires at least 3 citations
        if self.methodology == "meta_analysis" and len(self.citations) < 3:
            raise ValueError(
                f"methodology 'meta_analysis' requires at least 3 citations, found {len(self.citations)}"
            )

        return self


# Register built-in example schemas in the default registry
default_registry.register(ExtractedInvoice, name="invoice", version="v2", is_latest=True)
default_registry.register(SupportTicketTriage, name="ticket", version="v1", is_latest=True)
default_registry.register(ResearchSummary, name="research", version="v1", is_latest=True)
