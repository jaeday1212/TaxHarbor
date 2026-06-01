from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StudentProfile(BaseModel):
    """Structured student profile used by demo evaluation and deterministic routing.

    This model is intentionally permissive enough for classroom/demo profiles,
    but explicit enough for rules.py to make stable routing decisions before
    retrieval. It supports the fields used by the three demo cases and the
    deterministic flags in rules.py.
    """

    model_config = ConfigDict(extra="ignore")

    tax_year: int = 2025

    # Immigration / residency basics
    visa_status: str = Field(default="F-1")
    citizenship_country: str | None = None
    first_year_in_us: int | None = None
    prior_f1_calendar_years: int | None = None

    # Household / filing complexity
    marital_status: Literal["single", "married", "unknown"] = "unknown"
    has_dependents: bool = False

    # Income indicators
    income_types: list[str] = Field(default_factory=list)
    received_w2: bool = False
    received_1042s: bool = False
    received_1099: bool = False
    scholarship_or_fellowship: bool = False

    # Treaty / withholding workflow
    treaty_claim_interest: bool = False
    filed_8233_with_employer: bool = False
    employer_applied_treaty_exemption: bool = False
    wants_to_claim_treaty_without_8233: bool = False
    treaty_article: str | None = None
    prior_treaty_months_claimed: int | None = None
    current_year_treaty_exempt_amount: float | None = None

    # Administrative / edge cases
    has_itin_or_ssn: Literal["SSN", "ITIN", "none", "unknown"] = "unknown"
    digital_assets: Literal["yes", "no", "unknown"] = "unknown"
    state: str | None = None

    # Free-text notes
    notes: str | None = None


# Version 3.0 output contract.
#
# 3B-model design choices:
# - Flat JSON only.
# - No nested tax_status object.
# - No model-triggered search action.
# - reasoning comes first in required order to reduce placeholder mimicry.
# - source_chunk_ids must be exact retrieved chunk IDs.
RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "action",
        "reasoning",
        "summary",
        "tax_status",
        "forms_needed",
        "source_chunk_ids",
        "missing_information",
    ],
    "properties": {
        "action": {
            "type": "string",
            "enum": ["answer"],
            "description": "Must always be 'answer'. Retrieval is handled before the LLM call.",
        },
        "reasoning": {
            "type": "string",
            "minLength": 20,
            "description": "Brief source-grounded reasoning using only the provided IRS context.",
        },
        "summary": {
            "type": "string",
            "minLength": 10,
            "description": "User-facing answer summary.",
        },
        "tax_status": {
            "type": "string",
            "description": "Tax residency/status conclusion or conservative uncertainty statement.",
        },
        "forms_needed": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Forms or information documents likely relevant to the user.",
        },
        "source_chunk_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Exact chunk IDs copied from the retrieved [Chunk ID: ...] tags.",
        },
        "missing_information": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Information still needed before final filing decisions.",
        },
    },
}