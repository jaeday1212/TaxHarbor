"""Lookup tables: chunk_id -> doc_id -> document title.

Build two dicts at import time:
  - DOC_ID_TO_TITLE: from config/sources_2025_tax.yaml
  - CHUNK_ID_TO_DOC_ID: from data/chunks/irs_2025_chunks.jsonl

Used by the chat agent to render the trailing "Sources:" line as readable
document titles instead of opaque chunk IDs.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.v3_0_settings import REPO_ROOT, settings


_SOURCES_YAML: Path = REPO_ROOT / "config" / "sources_2025_tax.yaml"


def _load_doc_titles() -> dict[str, str]:
    """doc_id -> human-readable title from the sources YAML."""
    try:
        with _SOURCES_YAML.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return {}
    out: dict[str, str] = {}
    for entry in data.get("sources", []) or []:
        doc_id = entry.get("doc_id")
        title = entry.get("title") or entry.get("product_number") or doc_id
        if doc_id:
            out[str(doc_id)] = str(title)
    return out


def _load_chunk_to_doc() -> dict[str, str]:
    """chunk_id -> doc_id from the chunks JSONL."""
    out: dict[str, str] = {}
    try:
        with settings.CHUNKS_PATH.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                chunk_id = rec.get("chunk_id")
                doc_id = rec.get("doc_id")
                if chunk_id and doc_id:
                    out[str(chunk_id)] = str(doc_id)
    except FileNotFoundError:
        pass
    return out


DOC_ID_TO_TITLE: dict[str, str] = _load_doc_titles()
CHUNK_ID_TO_DOC_ID: dict[str, str] = _load_chunk_to_doc()


def chunk_ids_to_doc_titles(chunk_ids: list[str]) -> list[str]:
    """Map an ordered list of chunk_ids to a deduplicated list of doc titles.

    Order preserved by first appearance. Anything we can't resolve falls
    back to the raw chunk_id so we never silently drop a citation.
    """
    seen: set[str] = set()
    out: list[str] = []
    for cid in chunk_ids:
        doc_id = CHUNK_ID_TO_DOC_ID.get(cid)
        # If chunk_id not in the index, try interpreting the input as a
        # doc_id directly (some callers may already pass doc_ids).
        if doc_id is None and cid in DOC_ID_TO_TITLE:
            doc_id = cid
        title = DOC_ID_TO_TITLE.get(doc_id) if doc_id else None
        label = title or doc_id or cid
        if label not in seen:
            seen.add(label)
            out.append(label)
    return out
