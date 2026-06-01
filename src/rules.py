from __future__ import annotations

from typing import Any

from .schemas import StudentProfile


def _clean_string(value: Any) -> str:
    return str(value or "").strip()


def _lower_string(value: Any) -> str:
    return _clean_string(value).lower()


def _income_set(profile: StudentProfile) -> set[str]:
    """Normalize income types from the user profile.

    Demo profiles and real users may write income labels in slightly different
    ways: "W-2", "w2", "TA", "teaching assistant", "1042-S", etc.
    This helper turns those into a stable lowercase set.
    """

    normalized: set[str] = set()

    for item in profile.income_types:
        raw = _lower_string(item)
        if not raw:
            continue

        normalized.add(raw)

        compact = raw.replace(" ", "").replace("_", "").replace("-", "")
        normalized.add(compact)

        if raw in {"teaching assistant", "teaching assistantship"}:
            normalized.add("ta")
        if raw in {"research assistant", "research assistantship"}:
            normalized.add("ra")
        if raw in {"no income", "none", "zero income"}:
            normalized.add("no_income")

    return normalized


def _has_any(income: set[str], labels: set[str]) -> bool:
    return any(label in income for label in labels)


def derive_case_flags(profile: StudentProfile) -> dict[str, Any]:
    """Derive deterministic routing flags from a student profile.

    This is conservative control logic. It does not make the final tax answer.
    Instead, it helps the system retrieve better IRS context and identify
    issues the LLM must explain using source evidence.

    It is especially useful for a small 3B local model because it reduces the
    burden on the model to infer every routing condition from free text alone.
    """

    income = _income_set(profile)
    visa_status = _lower_string(profile.visa_status)
    state = _clean_string(profile.state)

    income_w2 = (
        profile.received_w2
        or _has_any(
            income,
            {
                "w-2",
                "w2",
                "cpt",
                "opt",
                "ta",
                "ra",
                "wages",
                "campus employment",
                "on campus employment",
                "employment",
            },
        )
    )

    income_1042s = (
        profile.received_1042s
        or profile.scholarship_or_fellowship
        or _has_any(
            income,
            {
                "1042-s",
                "1042s",
                "scholarship",
                "fellowship",
                "stipend",
                "grant",
            },
        )
    )

    income_1099 = (
        profile.received_1099
        or _has_any(
            income,
            {
                "1099",
                "1099-nec",
                "1099nec",
                "1099-misc",
                "1099misc",
                "contractor",
                "self employment",
                "self-employment",
                "freelance",
            },
        )
    )

    has_explicit_no_income = "no_income" in income

    has_us_income = (
        income_w2
        or income_1042s
        or income_1099
        or profile.scholarship_or_fellowship
    )

    # If the profile explicitly says no income and no income flags exist, respect it.
    if has_explicit_no_income and not has_us_income:
        has_us_income = False

    treaty_withholding_workflow = (
        profile.treaty_claim_interest
        or profile.filed_8233_with_employer
        or profile.employer_applied_treaty_exemption
        or profile.wants_to_claim_treaty_without_8233
        or profile.received_1042s
    )

    flags: dict[str, Any] = {
        "visa_family": "student" if "f" in visa_status else "other",
        "likely_nonresident_path": "unknown",
        "needs_substantial_presence_review": False,
        "has_us_income": has_us_income,
        "has_explicit_no_income": has_explicit_no_income,
        "income_w2": income_w2,
        "income_1042s": income_1042s,
        "income_1099": income_1099,
        "scholarship_or_fellowship": profile.scholarship_or_fellowship,
        "treaty_possible": profile.treaty_claim_interest or profile.received_1042s,
        "filed_8233": profile.filed_8233_with_employer,
        "employer_applied_treaty_exemption": profile.employer_applied_treaty_exemption,
        "wants_to_claim_treaty_without_8233": profile.wants_to_claim_treaty_without_8233,
        "treaty_withholding_workflow": treaty_withholding_workflow,
        "schedule_oi_needed": treaty_withholding_workflow,
        "dependent_complexity": profile.has_dependents,
        "marriage_complexity": profile.marital_status == "married",
        "state_tax_reminder": bool(state),
        "state": state or None,
        "id_number_issue": profile.has_itin_or_ssn in {"none", "unknown"},
        "digital_assets_unknown": profile.digital_assets == "unknown",
    }

    if profile.prior_f1_calendar_years is None and profile.first_year_in_us is None:
        flags["needs_substantial_presence_review"] = True
        flags["likely_nonresident_path"] = "unknown"

    elif profile.prior_f1_calendar_years is not None:
        flags["likely_nonresident_path"] = (
            "likely_nonresident"
            if profile.prior_f1_calendar_years <= 5
            else "review_residency"
        )
        flags["needs_substantial_presence_review"] = profile.prior_f1_calendar_years > 5

    elif profile.first_year_in_us is not None:
        # Conservative classroom heuristic.
        # Final answer must still be grounded in Pub. 519 / Form 8843 context.
        years = profile.tax_year - profile.first_year_in_us + 1

        if years <= 0:
            flags["likely_nonresident_path"] = "unknown"
            flags["needs_substantial_presence_review"] = True
        else:
            flags["likely_nonresident_path"] = (
                "likely_nonresident" if years <= 5 else "review_residency"
            )
            flags["needs_substantial_presence_review"] = years > 5

    return flags


def retrieval_queries(profile: StudentProfile, flags: dict[str, Any]) -> list[dict[str, Any]]:
    """Build IRS retrieval queries from deterministic flags.

    These queries are deliberately short and form-focused. Long legal questions
    tend to dilute embedding retrieval for a small local pipeline.
    """

    queries: list[dict[str, Any]] = [
        {
            "query": "Publication 519 F-1 student exempt individual substantial presence test nonresident alien Form 8843",
            "boosts": ["Publication 519", "8843"],
            "reason": "Baseline F-1 residency and exempt-individual analysis.",
        },
        {
            "query": "Form 8843 F-1 student exempt individual no income attach to Form 1040-NR",
            "boosts": ["8843", "Publication 519"],
            "reason": "Baseline Form 8843 requirement, including no-income path.",
        },
    ]

    if flags.get("has_us_income"):
        queries.append(
            {
                "query": "Instructions Form 1040-NR nonresident alien student wages scholarship fellowship 1042-S Schedule OI",
                "boosts": ["1040-NR", "Instruction 1040-NR", "Schedule OI", "Publication 519"],
                "reason": "Income-return path for nonresident alien students.",
            }
        )
    else:
        queries.append(
            {
                "query": "Form 8843 F-1 student no income filing address nonresident alien",
                "boosts": ["8843", "Publication 519"],
                "reason": "No-income F-1 path.",
            }
        )

    if flags.get("income_w2"):
        queries.append(
            {
                "query": "Form 1040-NR wages salaries tips Form W-2 nonresident alien student line 1a",
                "boosts": ["1040-NR", "Instruction 1040-NR", "W-2"],
                "reason": "W-2 wage reporting path.",
            }
        )

    if flags.get("income_1042s"):
        queries.append(
            {
                "query": "Form 1042-S scholarship fellowship withholding nonresident alien student Form 1040-NR",
                "boosts": ["Publication 519", "1042-S", "1040-NR"],
                "reason": "1042-S scholarship/fellowship/withholding path.",
            }
        )

    if flags.get("treaty_withholding_workflow"):
        queries.extend(
            [
                {
                    "query": "Form 8233 tax treaty withholding exemption nonresident alien compensation personal services",
                    "boosts": ["8233", "Instruction 8233", "Publication 519"],
                    "reason": "Treaty withholding workflow.",
                },
                {
                    "query": "Form 1040-NR treaty exempt income Schedule OI item L line 1k Form 8233 statement",
                    "boosts": ["Instruction 1040-NR", "Schedule OI", "8233", "1040-NR"],
                    "reason": "Treaty-exempt income reporting on return.",
                },
            ]
        )

    if flags.get("income_1099"):
        queries.append(
            {
                "query": "nonresident alien 1099 self-employment income Schedule C Schedule SE Form 1040-NR",
                "boosts": ["Schedule C", "Schedule SE", "Publication 519", "1040-NR"],
                "reason": "1099/self-employment complexity path.",
            }
        )

    if flags.get("dependent_complexity"):
        queries.append(
            {
                "query": "Form 1040-NR nonresident alien dependents credits child tax credit education credits",
                "boosts": ["2441", "8863", "8812", "1040-NR"],
                "reason": "Dependent and credit complexity.",
            }
        )

    if flags.get("id_number_issue"):
        queries.append(
            {
                "query": "nonresident alien taxpayer identification number SSN ITIN Form W-7 Form 1040-NR",
                "boosts": ["Publication 519", "1040-NR", "W-7"],
                "reason": "Taxpayer identification number issue.",
            }
        )

    # Deduplicate by query text while preserving order.
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []

    for item in queries:
        q = item["query"]
        if q not in seen:
            deduped.append(item)
            seen.add(q)

    return deduped


def deterministic_findings(profile: StudentProfile, flags: dict[str, Any]) -> dict[str, Any]:
    """Return preliminary findings for the LLM to ground in IRS context.

    These findings should be treated as routing hypotheses, not final tax advice.
    The final answer must still cite retrieved IRS chunks.
    """

    forms: list[dict[str, Any]] = []
    red_flags: list[str] = []
    missing: list[str] = []
    line_guidance: list[dict[str, Any]] = []

    if flags.get("likely_nonresident_path") == "likely_nonresident":
        forms.append(
            {
                "form": "Form 8843",
                "action": (
                    "Prepare Form 8843 for exempt-individual/student presence reporting; "
                    "attach it to Form 1040-NR if filing a return."
                ),
                "why": "The profile suggests an F-1 student path within the common five-calendar-year review window.",
                "confidence": 0.75,
            }
        )
    else:
        missing.append(
            "Confirm first year in the U.S. and prior F/J/M/Q exempt-individual years to determine tax residency."
        )
        red_flags.append(
            "Tax residency is uncertain; review the substantial presence/exempt-individual analysis before final filing."
        )

    if flags.get("has_us_income"):
        forms.append(
            {
                "form": "Form 1040-NR",
                "action": (
                    "Likely federal nonresident income tax return path if the student is a "
                    "nonresident alien with U.S.-source income."
                ),
                "why": "The profile indicates wages, scholarship/fellowship, 1042-S, 1099, CPT/OPT, TA, or RA income.",
                "confidence": 0.75,
            }
        )
    else:
        forms.append(
            {
                "form": "Form 8843",
                "action": "Likely minimum federal filing path if nonresident F-1 with no U.S. income.",
                "why": "No U.S. income was indicated, but exempt-individual presence reporting may still apply.",
                "confidence": 0.65,
            }
        )

    if flags.get("income_w2"):
        forms.append(
            {
                "form": "Form W-2 information",
                "action": "Use Form W-2 wage and withholding information when preparing Form 1040-NR.",
                "why": "The profile indicates wages from employment such as TA/RA/CPT/OPT/campus work.",
                "confidence": 0.85,
            }
        )
        line_guidance.append(
            {
                "form": "Form 1040-NR",
                "line": "wage reporting area / line 1a context",
                "what_to_enter": (
                    "Start from W-2 wages, then adjust only if source-backed treaty-exempt wage "
                    "treatment applies under the 1040-NR instructions."
                ),
                "condition": "W-2 wage income present.",
            }
        )

    if flags.get("income_1042s"):
        forms.append(
            {
                "form": "Form 1042-S information",
                "action": (
                    "Use issued Form 1042-S information when preparing the federal return if "
                    "scholarship/fellowship, treaty-exempt income, or withholding was reported."
                ),
                "why": "The profile indicates 1042-S, scholarship, fellowship, or treaty-related reporting.",
                "confidence": 0.85,
            }
        )

    if flags.get("treaty_withholding_workflow"):
        forms.append(
            {
                "form": "Form 8233",
                "action": (
                    "Pre-filing withholding certificate generally handled with the university/employer "
                    "when claiming treaty exemption on compensation/personal services income."
                ),
                "why": "The profile indicates treaty interest, Form 8233 activity, employer-applied treaty exemption, or 1042-S reporting.",
                "confidence": 0.8,
            }
        )
        forms.append(
            {
                "form": "Schedule OI (Form 1040-NR)",
                "action": (
                    "Complete treaty-benefit information when claiming treaty-exempt income on Form 1040-NR."
                ),
                "why": "Treaty workflow is indicated; Schedule OI item L supports treaty claim details.",
                "confidence": 0.85,
            }
        )
        line_guidance.append(
            {
                "form": "Schedule OI (Form 1040-NR)",
                "line": "item L",
                "what_to_enter": (
                    "Treaty country, applicable treaty article, number of months claimed in prior "
                    "tax years, and amount of exempt income in the current tax year."
                ),
                "condition": "Claiming treaty-exempt income on Form 1040-NR.",
            }
        )
        line_guidance.append(
            {
                "form": "Form 1040-NR",
                "line": "line 1k context",
                "what_to_enter": (
                    "Current-year treaty-exempt income from Schedule OI item L, when treaty-exempt "
                    "compensation is claimed."
                ),
                "condition": "Treaty-exempt compensation is claimed.",
            }
        )

    if flags.get("wants_to_claim_treaty_without_8233") and not flags.get("filed_8233"):
        red_flags.append(
            "The student did not submit Form 8233 but wants to claim a treaty exemption on the return. "
            "This needs careful source-backed review, Schedule OI treaty details, and possibly an attached statement."
        )
        missing.extend(
            [
                "Confirm exact treaty article.",
                "Confirm prior months claimed under the treaty in earlier tax years.",
                "Confirm exact current-year treaty-exempt amount.",
            ]
        )

    if profile.treaty_article is None and flags.get("treaty_withholding_workflow"):
        missing.append("Treaty article is needed for Schedule OI treaty reporting.")

    if profile.prior_treaty_months_claimed is None and flags.get("treaty_withholding_workflow"):
        missing.append("Prior months claimed under the treaty are needed for Schedule OI.")

    if profile.current_year_treaty_exempt_amount is None and flags.get("treaty_withholding_workflow"):
        missing.append(
            "Current-year treaty-exempt income amount is needed for Schedule OI and Form 1040-NR treaty analysis."
        )

    if flags.get("income_1099"):
        red_flags.append(
            "1099/self-employment income can be complex for F-1 students because immigration authorization and tax treatment may diverge; review with the university international office or a qualified tax professional."
        )

    if flags.get("marriage_complexity"):
        red_flags.append(
            "Marriage/spouse status can change filing status and residency/treaty analysis; review carefully."
        )

    if flags.get("dependent_complexity"):
        red_flags.append(
            "Dependents and credits are high-risk for nonresident students; require source-backed eligibility checks."
        )

    if flags.get("state_tax_reminder"):
        red_flags.append(
            f"This system is federal-only. {flags.get('state')} state tax filing may also be required."
        )

    if flags.get("digital_assets_unknown"):
        missing.append(
            "Confirm whether the student received, sold, exchanged, or otherwise disposed of digital assets during the tax year."
        )

    if flags.get("id_number_issue"):
        missing.append(
            "Confirm whether the student has an SSN or ITIN, because filing may require a taxpayer identification number."
        )

    return {
        "forms": forms,
        "line_guidance": line_guidance,
        "red_flags": red_flags,
        "missing_information": _dedupe_strings(missing),
    }


def _dedupe_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []

    for item in items:
        clean = _clean_string(item)
        if clean and clean not in seen:
            out.append(clean)
            seen.add(clean)

    return out


def profile_control_summary(profile: StudentProfile) -> dict[str, Any]:
    """Convenience wrapper for tests and future ChatAgent integration.

    Returns all deterministic control artifacts in one object:
    - flags
    - retrieval queries
    - preliminary findings
    """

    flags = derive_case_flags(profile)
    queries = retrieval_queries(profile, flags)
    findings = deterministic_findings(profile, flags)

    return {
        "flags": flags,
        "retrieval_queries": queries,
        "deterministic_findings": findings,
    }