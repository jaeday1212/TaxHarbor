from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft202012Validator

from .schemas import RESPONSE_SCHEMA


validator = Draft202012Validator(RESPONSE_SCHEMA)


def clean_json_text(text: str) -> str:
    """Clean common formatting artifacts around model JSON output.

    Ollama JSON mode usually returns raw JSON, but small local models may still
    occasionally wrap the object in markdown fences. This cleaner is intentionally
    conservative: it removes fences and trims leading/trailing text only when a
    complete JSON object can be located.
    """

    text = (text or "").strip()

    # Remove common markdown fences.
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Conservative recovery for small-model outputs like:
    # "Here is the JSON: {...}"
    first_brace = text.find("{")
    last_brace = text.rfind("}")

    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1].strip()

    return text


def _format_schema_errors(errors: list[Any]) -> str:
    """Format schema errors in a compact way for the retry loop."""

    messages: list[str] = []

    for err in errors[:5]:
        path = ".".join(str(p) for p in err.path)
        if path:
            messages.append(f"{path}: {err.message}")
        else:
            messages.append(err.message)

    return "; ".join(messages)


def _has_empty_string(values: list[str]) -> bool:
    return any(not str(v).strip() for v in values)


def validate_response(text: str, retrieved_chunk_ids: set[str]) -> dict[str, Any]:
    """Validate one model response.

    Validation has two layers:

    1. JSON Schema validation:
       - flat object
       - required keys
       - action must be "answer"

    2. Project-specific RAG validation:
       - no model-triggered search action
       - source_chunk_ids must be copied from retrieved chunk IDs
       - no empty or placeholder citation IDs
       - if context was retrieved, at least one source_chunk_id is required
    """

    cleaned = clean_json_text(text)

    try:
        obj = json.loads(cleaned)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Invalid JSON: {exc}",
            "parsed": None,
        }

    if not isinstance(obj, dict):
        return {
            "ok": False,
            "error": "Response must be a single JSON object.",
            "parsed": obj,
        }

    # Layer 1: Draft 2020-12 JSON Schema validation.
    errors = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
    if errors:
        return {
            "ok": False,
            "error": _format_schema_errors(errors),
            "parsed": obj,
        }

    # Layer 2: Version 3.0 project-specific validation.
    action = obj.get("action")
    if action != "answer":
        return {
            "ok": False,
            "error": "Unsupported action. Version 3.0 requires action='answer' because retrieval is forced before the LLM call.",
            "parsed": obj,
        }

    source_ids = obj.get("source_chunk_ids", [])

    if not isinstance(source_ids, list):
        return {
            "ok": False,
            "error": "source_chunk_ids must be a list.",
            "parsed": obj,
        }

    if _has_empty_string(source_ids):
        return {
            "ok": False,
            "error": "source_chunk_ids contains an empty string. Use exact retrieved chunk IDs only.",
            "parsed": obj,
        }

    placeholder_like = [
        cid
        for cid in source_ids
        if str(cid).strip().lower()
        in {
            "<copy_exact_id_from_context>",
            "copy_exact_id_from_context",
            "<chunk_id>",
            "chunk_id",
            "unknown",
            "n/a",
            "none",
        }
    ]

    if placeholder_like:
        return {
            "ok": False,
            "error": f"Placeholder source_chunk_ids detected: {placeholder_like}. Copy exact IDs from [Chunk ID: ...] tags.",
            "parsed": obj,
        }

    # If the retriever returned context, the answer must cite at least one chunk.
    if retrieved_chunk_ids and len(source_ids) == 0:
        return {
            "ok": False,
            "error": "At least one source_chunk_id is required because IRS context was retrieved.",
            "parsed": obj,
        }

    unsupported = [cid for cid in source_ids if cid not in retrieved_chunk_ids]
    if unsupported:
        allowed = sorted(retrieved_chunk_ids)
        return {
            "ok": False,
            "error": (
                f"Hallucinated chunk IDs detected: {unsupported}. "
                f"Only use retrieved IDs: {allowed}"
            ),
            "parsed": obj,
        }

    # Keep the user-facing fields stable for downstream CLI/evaluation/dashboard use.
    if not obj.get("reasoning", "").strip():
        return {
            "ok": False,
            "error": "reasoning must be a non-empty source-grounded explanation.",
            "parsed": obj,
        }

    if not obj.get("summary", "").strip():
        return {
            "ok": False,
            "error": "summary must be a non-empty user-facing answer.",
            "parsed": obj,
        }

    return {
        "ok": True,
        "error": None,
        "parsed": obj,
    }