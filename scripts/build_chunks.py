from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

def find_repo_root() -> Path:
    """Find the project root from common script locations.

    This lets the script work whether it is run from:
    - project root
    - scripts/
    - src/
    """

    here = Path(__file__).resolve()

    candidates = [
        here.parent,
        here.parent.parent,
        Path.cwd(),
    ]

    for candidate in candidates:
        if (candidate / "data").exists() or (candidate / "config").exists():
            return candidate

    # Fallback: original classroom assumption.
    return Path.cwd()


REPO_ROOT = find_repo_root()

NORM_ROOT = REPO_ROOT / "data" / "normalized" / "irs" / "2025"
OUT_PATH = REPO_ROOT / "data" / "chunks" / "irs_2025_chunks.jsonl"

MAX_CHARS = 1800
OVERLAP_CHARS = 200


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def normalize_chunk_text(text: str) -> str:
    """Normalize whitespace without changing meaning."""

    text = text.replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def iter_docs() -> list[Path]:
    """Return normalized IRS markdown documents in stable order."""

    if not NORM_ROOT.exists():
        raise FileNotFoundError(
            f"Normalized IRS directory not found: {NORM_ROOT}\n"
            "Run ingest_irs_sources.py before build_chunks.py."
        )

    docs = sorted(NORM_ROOT.rglob("document.md"))

    if not docs:
        raise FileNotFoundError(
            f"No normalized document.md files found under: {NORM_ROOT}\n"
            "Run ingest_irs_sources.py first."
        )

    return docs


def parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Parse simple JSON-valued markdown front matter.

    ingest_irs_sources.py writes metadata as:

    ---
    key: json_value
    ---
    body
    """

    if not text.startswith("---\n"):
        return {}, text

    parts = text.split("---\n", 2)

    if len(parts) < 3:
        return {}, text

    meta_raw = parts[1]
    body = parts[2]

    meta: dict[str, Any] = {}

    for line in meta_raw.splitlines():
        if ":" not in line:
            continue

        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()

        try:
            meta[key] = json.loads(value)
        except Exception:
            meta[key] = value

    return meta, body


def require_meta(meta: dict[str, Any], key: str, doc_path: Path) -> Any:
    value = meta.get(key)

    if value is None or str(value).strip() == "":
        raise ValueError(f"Missing required metadata key '{key}' in {doc_path}")

    return value


def split_pages(body: str) -> list[tuple[int, str]]:
    """Split normalized markdown into page-level sections."""

    pattern = r"^## Page (\d+)\s*$"
    matches = list(re.finditer(pattern, body, flags=re.MULTILINE))

    if not matches:
        return []

    pages: list[tuple[int, str]] = []

    for i, match in enumerate(matches):
        page_no = int(match.group(1))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)

        page_text = normalize_chunk_text(body[start:end])

        if page_text:
            pages.append((page_no, page_text))

    return pages


def chunk_text(
    text: str,
    max_chars: int = MAX_CHARS,
    overlap: int = OVERLAP_CHARS,
) -> list[str]:
    """Split page text into overlapping character chunks.

    Character chunking is intentionally simple and transparent for this project.
    It keeps chunks compact enough for a local 3B model while preserving page
    metadata for traceability.
    """

    text = normalize_chunk_text(text)

    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = max(0, end - overlap)

    return chunks


def build_chunk_record(
    *,
    meta: dict[str, Any],
    page_no: int,
    page_chunk_no: int,
    global_chunk_no: int,
    chunk: str,
    doc_path: Path,
) -> dict[str, Any]:
    """Create one chunk record with stable traceability metadata."""

    doc_id = str(require_meta(meta, "doc_id", doc_path))
    title = str(require_meta(meta, "title", doc_path))

    chunk_id = f"{doc_id}_p{page_no:03d}_c{page_chunk_no:03d}"

    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "title": title,
        "product_number": meta.get("product_number"),
        "publisher": meta.get("publisher"),
        "document_type": meta.get("document_type"),
        "tax_year": meta.get("tax_year"),
        "status": meta.get("status"),
        "is_primary_authority": meta.get("is_primary_authority"),
        "source_file_url": meta.get("source_file_url"),
        "source_page_url": meta.get("source_page_url"),
        "page_start": page_no,
        "page_end": page_no,
        "page_chunk_no": page_chunk_no,
        "global_chunk_no": global_chunk_no,
        "text": chunk,
        "char_len": len(chunk),
        "text_sha1": sha1_text(chunk),
    }


def validate_records(records: list[dict[str, Any]]) -> None:
    """Fail early if chunk records would break retrieval/citation validation."""

    if not records:
        raise ValueError("No chunk records were produced.")

    seen: set[str] = set()

    for rec in records:
        chunk_id = rec.get("chunk_id")

        if not chunk_id:
            raise ValueError("A chunk record is missing chunk_id.")

        if chunk_id in seen:
            raise ValueError(f"Duplicate chunk_id produced: {chunk_id}")

        seen.add(str(chunk_id))

        if not str(rec.get("text", "")).strip():
            raise ValueError(f"Chunk {chunk_id} has empty text.")

        if rec.get("page_start") is None:
            raise ValueError(f"Chunk {chunk_id} is missing page_start.")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    global_chunk_no = 0

    docs = iter_docs()

    print(f"[chunks] Reading normalized IRS docs from: {NORM_ROOT}")
    print(f"[chunks] Found {len(docs)} normalized document(s).")

    for doc_path in docs:
        raw = doc_path.read_text(encoding="utf-8")
        meta, body = parse_front_matter(raw)

        require_meta(meta, "doc_id", doc_path)
        require_meta(meta, "title", doc_path)

        pages = split_pages(body)

        if not pages:
            print(f"[chunks] Warning: no page sections found in {doc_path}")
            continue

        for page_no, page_text in pages:
            page_chunks = chunk_text(page_text)

            for page_chunk_no, chunk in enumerate(page_chunks, start=1):
                global_chunk_no += 1

                rec = build_chunk_record(
                    meta=meta,
                    page_no=page_no,
                    page_chunk_no=page_chunk_no,
                    global_chunk_no=global_chunk_no,
                    chunk=chunk,
                    doc_path=doc_path,
                )

                records.append(rec)

    validate_records(records)

    with OUT_PATH.open("w", encoding="utf-8") as out:
        for rec in records:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[chunks] Wrote {len(records)} chunks to: {OUT_PATH}")


if __name__ == "__main__":
    main()