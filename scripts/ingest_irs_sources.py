from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import requests
import yaml
from tqdm import tqdm


# ---------------------------------------------------------------------
# Path discovery
# ---------------------------------------------------------------------

def find_repo_root() -> Path:
    """Find project root from common script locations."""

    here = Path(__file__).resolve()

    candidates = [
        here.parent,
        here.parent.parent,
        Path.cwd(),
    ]

    for candidate in candidates:
        if (candidate / "src").exists() or (candidate / "data").exists() or (candidate / "config").exists():
            return candidate

    return Path.cwd()


REPO_ROOT = find_repo_root()


def find_config_path() -> Path:
    """Locate sources_2025_tax.yaml from common layouts.

    Preferred layout:
        config/sources_2025_tax.yaml

    Also supports:
        sources_2025_tax.yaml
    """

    candidates = [
        REPO_ROOT / "config" / "sources_2025_tax.yaml",
        REPO_ROOT / "sources_2025_tax.yaml",
        Path.cwd() / "config" / "sources_2025_tax.yaml",
        Path.cwd() / "sources_2025_tax.yaml",
    ]

    for path in candidates:
        if path.exists():
            return path

    checked = "\n".join(f"- {p}" for p in candidates)
    raise FileNotFoundError(
        "Could not find sources_2025_tax.yaml. Checked:\n"
        f"{checked}"
    )


CONFIG_PATH = find_config_path()

RAW_ROOT = REPO_ROOT / "data" / "raw" / "irs" / "2025"
NORM_ROOT = REPO_ROOT / "data" / "normalized" / "irs" / "2025"
MANIFEST_ROOT = REPO_ROOT / "data" / "manifests"
SOURCE_MANIFEST_PATH = MANIFEST_ROOT / "source_manifest.jsonl"
INGEST_LOG_PATH = MANIFEST_ROOT / "ingest_log.jsonl"

REQUEST_TIMEOUT = 60
USER_AGENT = "taxharbor/0.1 (educational local RAG project)"


# ---------------------------------------------------------------------
# Source model
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class SourceRecord:
    doc_id: str
    slug: str
    title: str
    product_number: str
    document_type: str
    tax_year: int
    publisher: str
    author: str
    source_page_url: str
    source_file_url: str
    revision_date_label: str
    posted_date: str
    is_primary_authority: bool
    language: str = "en"
    source_type: str = "official_government"
    jurisdiction: str = "US-Federal"
    status: str = "final"


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ensure_dirs() -> None:
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    NORM_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)


def reset_manifest_files() -> None:
    """Reset manifest files for reproducible ingestion runs.

    This avoids accumulating duplicate manifest/log rows every time the script
    is rerun during testing.
    """

    SOURCE_MANIFEST_PATH.write_text("", encoding="utf-8")
    INGEST_LOG_PATH.write_text("", encoding="utf-8")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def slugify_filename(text: str) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "document"


def normalize_text(text: str) -> str:
    text = text or ""
    text = text.replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------
# Source loading and validation
# ---------------------------------------------------------------------

def _require_source_field(item: dict[str, Any], field: str, index: int) -> Any:
    value = item.get(field)

    if value is None or str(value).strip() == "":
        raise ValueError(f"Source #{index} is missing required field: {field}")

    return value


def load_sources(config_path: Path) -> list[SourceRecord]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict) or "sources" not in cfg:
        raise ValueError(f"{config_path} must contain a top-level 'sources' list.")

    if not isinstance(cfg["sources"], list):
        raise ValueError(f"{config_path} field 'sources' must be a list.")

    required_fields = [
        "doc_id",
        "slug",
        "title",
        "product_number",
        "document_type",
        "tax_year",
        "publisher",
        "author",
        "source_page_url",
        "source_file_url",
        "revision_date_label",
        "posted_date",
        "is_primary_authority",
    ]

    records: list[SourceRecord] = []
    seen_doc_ids: set[str] = set()

    for index, item in enumerate(cfg["sources"], start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Source #{index} must be a mapping/object.")

        for field in required_fields:
            _require_source_field(item, field, index)

        source = SourceRecord(**item)

        if source.doc_id in seen_doc_ids:
            raise ValueError(f"Duplicate doc_id in source config: {source.doc_id}")

        seen_doc_ids.add(source.doc_id)
        records.append(source)

    return records


# ---------------------------------------------------------------------
# Download and PDF extraction
# ---------------------------------------------------------------------

def download_file(url: str, dest: Path) -> None:
    headers = {"User-Agent": USER_AGENT}

    with requests.get(
        url,
        stream=True,
        timeout=REQUEST_TIMEOUT,
        headers=headers,
    ) as response:
        response.raise_for_status()

        with dest.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)


def extract_pdf_text_with_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract page text from a PDF.

    Page numbers are 1-based so they match ordinary PDF page references.
    """

    doc = fitz.open(pdf_path)

    pages: list[tuple[int, str]] = []

    try:
        for i in range(len(doc)):
            page = doc.load_page(i)
            text = page.get_text("text")
            pages.append((i + 1, normalize_text(text)))
    finally:
        doc.close()

    return pages


# ---------------------------------------------------------------------
# Metadata and normalized markdown
# ---------------------------------------------------------------------

def infer_topics(source: SourceRecord) -> list[str]:
    text = f"{source.title} {source.product_number}".lower()
    topics: list[str] = []

    if "1040-nr" in text or "1040nr" in text:
        topics.extend(["1040-NR", "nonresident alien return"])

    elif "1040" in text:
        topics.extend(["1040", "individual income tax"])

    if "8843" in text:
        topics.extend(["8843", "exempt individual", "student presence"])

    if "8233" in text:
        topics.extend(["8233", "tax treaty withholding"])

    if "519" in text:
        topics.extend(["Publication 519", "alien tax status", "substantial presence test"])

    if "1042" in text:
        topics.extend(["1042-S", "withholding", "scholarship fellowship"])

    if source.document_type == "instructions":
        topics.append("filing instructions")

    if source.document_type == "form":
        topics.append("tax form")

    if source.document_type == "publication":
        topics.append("tax publication")

    # Preserve order while deduplicating.
    seen: set[str] = set()
    out: list[str] = []

    for topic in topics:
        if topic not in seen:
            out.append(topic)
            seen.add(topic)

    return out


def build_metadata_dict(source: SourceRecord, raw_path: Path, norm_path: Path) -> dict[str, Any]:
    checksum = sha256_file(raw_path)

    return {
        "doc_id": source.doc_id,
        "slug": source.slug,
        "title": source.title,
        "product_number": source.product_number,
        "publisher": source.publisher,
        "author": source.author,
        "source_type": source.source_type,
        "jurisdiction": source.jurisdiction,
        "tax_year": source.tax_year,
        "document_type": source.document_type,
        "status": source.status,
        "language": source.language,
        "revision_date_label": source.revision_date_label,
        "posted_date": source.posted_date,
        "source_page_url": source.source_page_url,
        "source_file_url": source.source_file_url,
        "local_raw_path": str(raw_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "local_normalized_path": str(norm_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "downloaded_at": now_iso(),
        "file_format": raw_path.suffix.lower().lstrip("."),
        "mime_type": "application/pdf",
        "checksum_sha256": checksum,
        "is_primary_authority": source.is_primary_authority,
        "topics": infer_topics(source),
        "notes": "2025-only corpus. Official IRS source.",
    }


def build_markdown_document(meta: dict[str, Any], pages: list[tuple[int, str]]) -> str:
    """Build normalized markdown with JSON-valued front matter."""

    front_matter = [
        "---",
        *[f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in meta.items()],
        "---",
        "",
        f"# {meta['title']}",
        "",
        "## Source note",
        "Official IRS document for tax year 2025.",
        "",
    ]

    body_lines: list[str] = []

    for page_num, page_text in pages:
        body_lines.append(f"## Page {page_num}")
        body_lines.append("")
        body_lines.append(page_text if page_text else "[No text extracted from this page]")
        body_lines.append("")

    return "\n".join(front_matter + body_lines).strip() + "\n"


# ---------------------------------------------------------------------
# Ingest one source
# ---------------------------------------------------------------------

def ingest_one(source: SourceRecord) -> dict[str, Any]:
    doc_raw_dir = RAW_ROOT / source.slug
    doc_norm_dir = NORM_ROOT / source.slug

    doc_raw_dir.mkdir(parents=True, exist_ok=True)
    doc_norm_dir.mkdir(parents=True, exist_ok=True)

    raw_filename = f"{slugify_filename(source.product_number)}_{source.tax_year}.pdf"
    raw_path = doc_raw_dir / raw_filename
    norm_path = doc_norm_dir / "document.md"
    meta_path = doc_raw_dir / "metadata.json"

    downloaded = False

    if not raw_path.exists():
        download_file(source.source_file_url, raw_path)
        downloaded = True

    if raw_path.stat().st_size == 0:
        raise ValueError(f"Downloaded file is empty: {raw_path}")

    pages = extract_pdf_text_with_pages(raw_path)

    if not pages:
        raise ValueError(f"No pages extracted from PDF: {raw_path}")

    meta = build_metadata_dict(source, raw_path=raw_path, norm_path=norm_path)

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    md = build_markdown_document(meta, pages)

    with norm_path.open("w", encoding="utf-8") as f:
        f.write(md)

    manifest_record = {
        **meta,
        "page_count": len(pages),
    }

    append_jsonl(SOURCE_MANIFEST_PATH, manifest_record)

    log_record = {
        "event": "ingest_success",
        "doc_id": source.doc_id,
        "title": source.title,
        "timestamp": now_iso(),
        "downloaded": downloaded,
        "raw_path": str(raw_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "normalized_path": str(norm_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "page_count": len(pages),
        "checksum_sha256": meta["checksum_sha256"],
    }

    append_jsonl(INGEST_LOG_PATH, log_record)

    return log_record


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    ensure_dirs()
    reset_manifest_files()

    print(f"[ingest] Repo root: {REPO_ROOT}")
    print(f"[ingest] Source config: {CONFIG_PATH}")

    sources = load_sources(CONFIG_PATH)

    # Strict 2025-only corpus.
    sources_2025 = [source for source in sources if int(source.tax_year) == 2025]

    skipped = len(sources) - len(sources_2025)

    print(f"[ingest] Loaded {len(sources)} source definition(s).")
    print(f"[ingest] Using {len(sources_2025)} source definition(s) for tax year 2025.")
    if skipped:
        print(f"[ingest] Skipped {skipped} non-2025 source definition(s).")

    success_count = 0
    failure_count = 0

    for source in tqdm(sources_2025, desc="Ingesting IRS sources"):
        try:
            record = ingest_one(source)
            success_count += 1
            print(f"[OK] {source.doc_id} -> {record['raw_path']}")

        except Exception as exc:
            failure_count += 1

            append_jsonl(
                INGEST_LOG_PATH,
                {
                    "event": "ingest_failure",
                    "doc_id": source.doc_id,
                    "title": source.title,
                    "timestamp": now_iso(),
                    "error": str(exc),
                },
            )

            print(f"[FAIL] {source.doc_id}: {exc}")

    print()
    print("[ingest] Complete.")
    print(f"[ingest] Successes: {success_count}")
    print(f"[ingest] Failures: {failure_count}")
    print(f"[ingest] Manifest: {SOURCE_MANIFEST_PATH}")
    print(f"[ingest] Log: {INGEST_LOG_PATH}")

    if failure_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()