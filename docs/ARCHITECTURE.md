# ARCHITECTURE_DEEP_DIVE.md

# TaxHarbor 0.1.0: Architecture Deep Dive

## Orientation

TaxHarbor 0.1.0 is a local, IRS-grounded Retrieval-Augmented Generation system for helping U.S. immigrants and Americans reason through federal tax filing questions, with deep coverage of nonresident and F-1 scenarios. The project is not a generic chatbot. It is a controlled GenAI system that combines a local language model, a curated IRS corpus, deterministic retrieval, citation controls, validation logic, and telemetry.

At a high level, the system has two runtime faces:

1. **Streamlit web UI** â€" the primary user-facing chat interface. It prioritizes responsiveness through token streaming. It uses the same retriever and local model as the backend, but it streams plain-text answers and performs a lightweight post-stream grounding check.
2. **CLI / evaluation path** â€" the strict validation path. It calls the same `ChatAgent`, but through `run()`, which forces the model to return validated JSON and retries if the model output fails schema or citation validation.

This distinction matters because the conceptual architecture says â€œvalidated JSON,â€ but the actual Streamlit UI uses `ChatAgent.run_stream()` for low time-to-first-token. Strict JSON validation exists and is implemented, but it is exercised by `src/v3_0_app_cli.py` and `evaluation/run_demo_eval.py`, not by the visible Streamlit streaming path.

---

# Part 1: The Holistic Architecture (The Big Picture)

## 1.1 The system in plain English

Think of TaxHarbor as a tax help desk that has three important workers behind the scenes:

1. **A librarian** that knows where the IRS documents are and can quickly pull the most relevant pages.
2. **A local tax explainer** powered by `llama3.2:3b` through Ollama.
3. **A quality-control inspector** that checks whether the answer is valid, properly formatted, and grounded in retrieved IRS chunks.

The user asks a question such as:

> I am an F-1 student. I arrived in 2025 and had no U.S. income. Do I need to file anything?

The system does not simply send this question to the model. Instead, it first searches the local IRS knowledge base, injects the retrieved chunks into the model prompt, tells the model exactly how to answer, checks whether the model cited only retrieved chunks, logs the run, and then returns a response.

The key architectural idea is that **the LLM is not trusted as the source of truth**. The IRS corpus is the source of truth. The LLM is used to summarize, explain, and structure the answer using only the context the system gives it.

## 1.2 The seven-box architecture

The project implements the following seven-part GenAI architecture:

```text
1. User / Trigger
        â†"
2. Context Assembly
        â†"
3. LLM Call
        â†"
4. Validation / Grounding Check
        â†"
5. Control Loop
        â†"
6. Dashboard / Observability
        â†"
7. Final Output
```

In the codebase, these boxes map approximately as follows:

| Architecture box | Main implementation |
|---|---|
| 1. User / Trigger | `launch.py`, `app.py`, `src/ui/chat.py`, `src/v3_0_app_cli.py`, `evaluation/run_demo_eval.py` |
| 2. Context Assembly | `src/v3_0_retriever.py`, `ChatAgent._assemble_context()` |
| 3. LLM Call | `ChatAgent._ollama_chat()` and `ChatAgent.run_stream()` |
| 4. Validation / Grounding | `src/validator.py` for strict JSON path; `ChatAgent._check_grounding()` for stream path |
| 5. Control Loop | `ChatAgent.run()` retry loop for validated JSON |
| 6. Dashboard / Observability | `ChatAgent._log_trace()`, `logs/runs.jsonl`, `src/v3_0_dashboard.py` |
| 7. Final Output | Streamlit streamed text in UI; JSON object in CLI/evaluation |

## 1.3 Actual lifecycle of a Streamlit UI query

This is the exact runtime path for the main web app.

### Step 0 â€" The one-shot launcher starts services

If the user runs:

```powershell
python launch.py
```

then `launch.py` checks three local ports:

- `11434` for Ollama,
- `8501` for Streamlit,
- `8050` for the Dash dashboard.

If Ollama is not already serving, the launcher starts `ollama serve`. If Streamlit is not running, it starts:

```powershell
python -m streamlit run app.py
```

If Dash is not running, it starts:

```powershell
python -m src.v3_0_dashboard
```

Then it opens both the chat UI and the dashboard in the default browser.

### Step 1 â€" Streamlit initializes the app shell

`app.py` is the Streamlit entry point. Before importing the model stack, it quiets noisy transformer logging and disables tokenizer parallelism warnings. Then it installs the `tqdm` progress hook from `src/ui/progress.py` so embedding download or index-building progress can be shown in the splash screen.

The app then calls:

```python
st.set_page_config(...)
```

and uses `src/ui/theme.py` to inject the custom CSS theme.

### Step 2 â€" The agent is created once and cached

The function:

```python
@st.cache_resource(show_spinner=False)
def get_agent() -> ChatAgent:
    return ChatAgent()
```

is one of the most important performance choices in the UI. Streamlit reruns the script on almost every interaction. Without `@st.cache_resource`, each click could reload the embedding model, reload or rebuild FAISS, and create a new `ChatAgent`. By caching the resource, the expensive retrieval engine is initialized once per Streamlit process and reused across reruns.

During first load, `app.py` also warms the local LLM through Ollama by making a tiny `/api/generate` request with `num_predict=1`. That warm-up moves the model loading cost away from the first real user question.

### Step 3 â€" The sidebar and chat view render

`src/ui/sidebar.py` owns the sidebar:

- brand block,
- â€œNew chatâ€ button,
- recent chat list,
- light/dark theme radio,
- settings expander,
- local user pill.

`src/ui/chat.py` owns the main chat interface:

- title/header,
- prompt suggestions,
- previous messages,
- chat input,
- streaming response rendering.

The UI stores chat history in `st.session_state`. This is session-local and not persisted to disk.

### Step 4 â€" User enters a prompt

When the user types a question into `st.chat_input`, `src/ui/chat.py` stores it in:

```python
st.session_state["__pending_input"]
```

Then it triggers a rerun. On the next rerun, the UI sets:

```python
st.session_state["is_streaming"] = True
```

This two-stage design is deliberate. Streamlit reruns the whole script after input. By staging the input first and then streaming on the next run, the app can disable buttons, suggestion chips, recent-chat buttons, and the theme toggle before generation starts. This avoids rerun races where the user clicks another prompt while the model is still streaming.

### Step 5 â€" The UI calls `ChatAgent.run_stream()`

Once `is_streaming=True`, `src/ui/chat.py` calls:

```python
agent = get_agent()
answer = _stream_message("assistant", agent.run_stream(pending_input))
```

This is the primary web-path handoff from frontend to backend.

### Step 6 â€" `run_stream()` short-circuits smalltalk if needed

Inside `ChatAgent.run_stream()`, the first guardrail checks for trivial inputs such as:

```text
hi, hello, thanks, ok, test, ping
```

If the message is smalltalk, the system returns a canned message without retrieval and without calling the LLM. This saves time, prevents citation errors, and avoids forcing IRS context into a non-tax conversation.

### Step 7 â€" Nonresident mode is resolved

The project is built for F-1 international students, so nonresident mode is the default. The code uses `_resolve_nr_mode()` to decide whether to use nonresident retrieval guardrails. Once nonresident mode is activated, it becomes sticky for the rest of the session because follow-up questions like â€œwhat form do I file?â€ may not repeat F-1 keywords.

In nonresident mode, the agent:

- boosts nonresident-related documents like Form 1040-NR, Form 8843, Publication 519, Form 8233, Schedule OI, and Schedule NEC;
- excludes resident-oriented documents like Publication 17, Form 1040, and Instructions for Form 1040;
- injects anchor chunks from Form 8843, Publication 519, and Instructions for Form 1040-NR.

This is a major guardrail. It prevents the model from drifting into resident-filer advice, which would be a common failure mode for F-1 student tax questions.

### Step 8 â€" The retriever searches the IRS chunk corpus

`ChatAgent.run_stream()` calls:

```python
self.retriever.search(...)
```

The retriever is an `IRSRetriever` from `src/v3_0_retriever.py`. It loads IRS chunks from:

```text
data/chunks/irs_2025_chunks.jsonl
```

and searches a local FAISS index at:

```text
data/index/index.faiss
```

If the FAISS index is missing, corrupted, or out of sync with the chunk count, the retriever rebuilds it automatically by embedding each chunk with:

```text
BAAI/bge-base-en-v1.5
```

The retriever returns the top chunks as dictionaries containing metadata such as:

- `chunk_id`,
- `doc_id`,
- `title`,
- `product_number`,
- `tax_year`,
- `page_start`,
- `text`,
- `score`,
- `adjusted_score`.

### Step 9 â€" Context is assembled with explicit chunk IDs

`ChatAgent._assemble_context()` converts retrieved chunk dictionaries into prompt-ready text blocks:

```text
[Chunk ID: irs_2025_publication_519_p050_c001]
Title: Publication 519, U.S. Tax Guide for Aliens
Product: Publication 519
Tax year: 2025
Page: 50
Text:
...
```

This block format is critical because the model is later instructed to cite exact chunk IDs. The validator or grounding checker can only verify citations if the allowed IDs are visible and finite.

The context assembly step also resets:

```python
self.retrieved_chunk_ids.clear()
```

at the beginning of each run. This is a stateless citation guardrail. It prevents the model from citing chunk IDs retrieved for a previous user question.

### Step 10 â€" The system builds a streaming prompt

For the Streamlit path, `run_stream()` builds a plain-text answering prompt. The model is told:

- answer in plain English,
- use only the IRS context provided,
- do not invent rules or amounts,
- say if context is insufficient,
- mention chunk IDs in parentheses when citing facts,
- avoid markdown formatting.

This is different from the strict JSON path. The UI path is optimized for user experience and low time-to-first-token.

### Step 11 â€" Ollama streams tokens back

`run_stream()` sends a streaming POST request to:

```text
http://localhost:11434/api/chat
```

using:

```json
{
  "model": "llama3.2:3b",
  "stream": true,
  "options": {
    "temperature": 0.0,
    "num_predict": 700,
    "num_ctx": 4096
  }
}
```

As Ollama emits JSON lines, `run_stream()` extracts `message.content` deltas and yields them back to the Streamlit UI. The UI batches repainting every eight chunks to avoid re-rendering the full accumulated answer on every token.

### Step 12 â€" Markdown is stripped before display

Even though the system prompt tells the model to avoid markdown, local models may still emit bold markers, bullets, or headings. `ChatAgent._strip_markdown()` removes common markdown markers from each streamed delta.

Then `src/ui/chat.py` renders the text as escaped HTML using `_as_plain_html()`. This protects against HTML injection, prevents Streamlit markdown quirks, and even escapes `$` to avoid accidental KaTeX/math rendering.

### Step 13 â€" Lightweight grounding check runs after the stream

After the full answer has streamed, `run_stream()` performs a deterministic check through `_check_grounding()`.

The stream path passes if either:

1. the response mentions at least one retrieved chunk ID, or
2. the response explicitly says context is insufficient or asks for clarification.

If this check fails, the issue is logged as a validation warning in telemetry. It is not shown to the user because the answer has already streamed. This is a trade-off: the UI prioritizes responsiveness, while the CLI path prioritizes strict correctness.

### Step 14 â€" A human-readable `Sources:` footer is appended

If the response looks like a real grounded tax answer and has cited retrieved chunks, `run_stream()` maps chunk IDs to document titles using `src/citations.py` and appends a footer like:

```text
Sources: Publication 519, U.S. Tax Guide for Aliens; Form 8843, Statement for Exempt Individuals and Individuals With a Medical Condition
```

This is a user-experience layer. The model cites chunk IDs internally; the UI footer turns those IDs into readable source labels.

### Step 15 â€" Telemetry is logged

Both `run()` and `run_stream()` write run traces to:

```text
logs/runs.jsonl
```

For Streamlit runs, trace events include:

- `context_assembled`,
- retrieved chunk IDs,
- nonresident mode flag,
- time-to-first-token,
- total wall-clock time,
- grounding warning if applicable,
- final status.

The Dash dashboard reads this log file.

### Step 16 â€" UI stores the answer and reruns

Once streaming is complete, `src/ui/chat.py` appends both the user message and assistant answer to the active chat in `st.session_state`, clears `__pending_input`, resets `is_streaming=False`, and reruns. The UI is now ready for the next question.

## 1.4 Strict validated JSON lifecycle: CLI and evaluation path

The strict architecture path is implemented in `ChatAgent.run()`. This is the clearest version of the formal seven-box pipeline.

The CLI starts through:

```powershell
python -m src.v3_0_app_cli
```

The evaluation harness starts through:

```powershell
python evaluation/run_demo_eval.py
```

Both create a `ChatAgent` and call:

```python
agent.run(user_input)
```

The validated lifecycle is:

1. Smalltalk short-circuit.
2. Stateless retrieval using FAISS.
3. Nonresident boosts, excludes, and anchor injection.
4. Context assembly with exact `[Chunk ID: ...]` tags.
5. Prompt construction with strict JSON schema embedded in the system prompt.
6. Non-streaming Ollama `/api/chat` call with `format="json"`.
7. JSON cleanup and schema validation through `src/validator.py`.
8. Citation validation against the current runâ€™s retrieved chunk IDs.
9. If validation fails, append corrective feedback and retry.
10. Stop after a maximum of three attempts.
11. Store only validated dialogue in memory.
12. Log the run to `logs/runs.jsonl`.
13. Return a Python dictionary if valid, or a graceful error string if not.

The expected JSON contract is:

```json
{
  "action": "answer",
  "reasoning": "Source-grounded explanation using retrieved IRS context.",
  "summary": "User-facing answer.",
  "tax_status": "Likely nonresident alien, or conservative uncertainty statement.",
  "forms_needed": ["Form 8843"],
  "source_chunk_ids": ["exact_current_context_chunk_id"],
  "missing_information": ["Facts still needed before final filing"]
}
```

This path is safer but slower because the user does not see output until the full model response has been generated and validated.

## 1.5 Corpus lifecycle: from IRS PDF to FAISS retrieval

The IRS knowledge base is built before runtime through two scripts.

### Stage 1 â€" Source definitions

`config/sources_2025_tax.yaml` defines the 2025 IRS source corpus. Each source includes:

- stable `doc_id`,
- slug,
- title,
- product number,
- document type,
- tax year,
- publisher,
- source page URL,
- PDF URL,
- posted date,
- primary authority flag.

The uploaded config defines 29 IRS documents, including both general resident documents and F-1/nonresident-specific documents such as Publication 519, Form 1040-NR, Instructions for Form 1040-NR, Schedule OI, Form 8233, Instructions for Form 8233, and Form 8843.

### Stage 2 â€" Ingestion

`scripts/ingest_irs_sources.py` reads the YAML, downloads or reuses each IRS PDF, extracts page text with PyMuPDF, writes normalized markdown under:

```text
data/normalized/irs/2025/<slug>/document.md
```

and writes manifests under:

```text
data/manifests/
```

The normalized markdown contains JSON-valued front matter followed by page sections such as:

```markdown
## Page 1
...
## Page 2
...
```

### Stage 3 â€" Chunking

`scripts/build_chunks.py` reads normalized markdown files, parses their front matter, splits each page into overlapping chunks, and writes:

```text
data/chunks/irs_2025_chunks.jsonl
```

Each chunk has a stable ID:

```text
<doc_id>_p<page>_c<chunk>
```

For example:

```text
irs_2025_publication_519_p050_c001
```

This chunk ID is the backbone of citation validation.

### Stage 4 â€" Embedding and indexing

`src/v3_0_retriever.py` loads the chunk JSONL. On first use, it embeds each chunk using `BAAI/bge-base-en-v1.5`, normalizes embeddings, stores them in a FAISS `IndexFlatIP`, and saves the index to:

```text
data/index/index.faiss
```

On later runs, it loads the cached index. If the row count no longer matches the chunk file, it rebuilds automatically.

## 1.6 Observability lifecycle

The system has simple but effective observability:

1. `ChatAgent._log_trace()` appends one JSON record per run to `logs/runs.jsonl`.
2. `src/v3_0_dashboard.py` loads that JSONL file into a Pandas DataFrame.
3. It extracts metrics such as mode, status, latency, TTFT, chunk count, retry count, validation errors, and retrieved chunk IDs.
4. It renders KPI cards, Plotly charts, and recent-run tables through Dash.

This means the dashboard does not need to be running for the agent to work. It is a read-only observer over the log file.

## 1.7 The most important design decisions

### Local-only inference

The project uses Ollama and `llama3.2:3b`. No cloud LLM API is used. This makes the system reproducible for a local course project and keeps prompts on the userâ€™s machine.

### Retrieval before generation

The model does not decide whether to search. Retrieval happens before every real tax answer. This keeps the system source-grounded by design.

### Stateless source set per run

The set of valid chunk IDs is reset on every run. This avoids stale citations and makes validation deterministic.

### Nonresident-mode guardrails

Because the domain is F-1 student tax guidance, the system defaults to nonresident mode and uses boosts, excludes, and anchor documents to keep the model away from generic resident-filer guidance.

### Strict JSON path exists separately from stream path

The strict validation path is implemented and important, but it is not the same as the Streamlit UI path. This is not necessarily wrong; it is a deliberate user-experience trade-off. The web UI optimizes latency; the CLI/evaluation path optimizes formal correctness.

### Bounded retries

The strict path retries up to three times. This gives the model a chance to self-correct malformed JSON or bad citations, but prevents infinite loops.

### Human-readable citations

The model reasons in chunk IDs; the user sees source titles. `src/citations.py` bridges that gap.

---

# Part 2: Sequential Code Walkthrough (File by File)

The walkthrough below follows the project in the order a system would normally be understood and executed:

1. configuration and dependencies,
2. corpus preparation,
3. launch and web runtime,
4. backend agent and retrieval,
5. validation and schemas,
6. dashboard and observability,
7. CLI and evaluation,
8. documentation files.

---

## 2.1 `requirements.txt`

### Primary purpose

`requirements.txt` defines the Python runtime dependencies needed for the local RAG stack, web UI, dashboard, ingestion pipeline, validation system, and PDF extraction.

### Sequential walkthrough

The file is organized by responsibility:

1. **Core local LLM / RAG stack**
   - `ollama` supports communication with the local Ollama server.
   - `sentence-transformers` loads the embedding model.
   - `faiss-cpu` provides local vector search.

2. **Numerical and data processing**
   - `numpy` is used for embedding arrays.
   - `pandas` powers dashboard telemetry tables.

3. **Validation and settings**
   - `pydantic` defines structured student profiles.
   - `pydantic-settings` loads typed runtime settings.
   - `jsonschema` validates model output against Draft 2020-12 schema.

4. **Dashboard / observability**
   - `dash`, `plotly`, and `streamlit` power the user and monitoring interfaces.

5. **IRS ingestion and PDF processing**
   - `pymupdf` extracts text from IRS PDFs.
   - `requests` downloads PDFs and calls Ollama HTTP endpoints.
   - `pyyaml` loads IRS source config.
   - `tqdm` shows progress during long ingestion/indexing operations.

### Guardrails and implementation notes

The file keeps the stack minimal. There is no cloud LLM SDK dependency. This supports the projectâ€™s local-only architecture.

---

## 2.2 `.streamlit/config.toml`

### Primary purpose

`config.toml` controls Streamlit runtime behavior and base visual defaults.

### Sequential walkthrough

The file has four sections:

1. `[server]`
   - `headless = true` makes the app run without requiring Streamlit to manage a desktop browser process.
   - `runOnSave = true` supports live development reloads.
   - `fileWatcherType = "auto"` lets Streamlit pick its file watching strategy.

2. `[browser]`
   - `gatherUsageStats = false` disables Streamlit usage stats.

3. `[client]`
   - `toolbarMode = "minimal"` reduces visible Streamlit UI chrome.
   - `showErrorDetails = true` helps debugging during development.

4. `[theme]`
   - Sets a light base theme, orange primary color, white background, light secondary surface, dark text, and sans-serif font.

### Guardrails and implementation notes

This file provides Streamlit defaults, but the actual UI is heavily customized by `src/ui/theme.py` and `src/ui/assets/theme.css`. Think of this file as baseline configuration, not the full visual system.

---

## 2.3 `config/sources_2025_tax.yaml`

### Primary purpose

`sources_2025_tax.yaml` is the authoritative source catalog for the IRS corpus. It tells the ingestion pipeline exactly which IRS PDFs belong in the 2025 knowledge base.

### Sequential walkthrough

Each entry contains fields such as:

- `doc_id`,
- `slug`,
- `title`,
- `product_number`,
- `document_type`,
- `tax_year`,
- `publisher`,
- `author`,
- `source_page_url`,
- `source_file_url`,
- `revision_date_label`,
- `posted_date`,
- `is_primary_authority`.

The uploaded file includes 29 IRS sources. Importantly, it contains two kinds of documents:

1. **General individual tax documents** such as Form 1040, Instructions for Form 1040, Publication 17, Schedule 1, Schedule 2, Schedule 3, and several credit/deduction instructions.
2. **Nonresident/F-1-relevant documents** such as Publication 519, Form 1040-NR, Instructions for Form 1040-NR, Schedule OI, Schedule NEC, Form 8233, Instructions for Form 8233, and Form 8843.

### Guardrails and implementation notes

The `doc_id` values are stable and later become part of chunk IDs. That means source config quality directly affects retrieval, citation validation, and dashboard readability.

The file is 2025-specific. `ingest_irs_sources.py` further enforces this by filtering to `tax_year == 2025`.

---

## 2.4 `scripts/ingest_irs_sources.py`

### Primary purpose

This script turns the source catalog into normalized local IRS documents. It downloads or reuses IRS PDFs, extracts text page by page, writes markdown files, and records manifests/logs.

### Sequential walkthrough

#### Import and path discovery

The file imports standard utilities, `fitz` from PyMuPDF, `requests`, `yaml`, and `tqdm`.

`find_repo_root()` searches common parent directories for `src`, `data`, or `config`. This allows the script to work whether it is run from project root, `scripts/`, or another nearby directory.

`find_config_path()` locates `sources_2025_tax.yaml` in either:

```text
config/sources_2025_tax.yaml
```

or:

```text
sources_2025_tax.yaml
```

This gives the project some flexibility during classroom demos or file relocation.

#### Constants

The script defines runtime paths:

- `RAW_ROOT = data/raw/irs/2025`
- `NORM_ROOT = data/normalized/irs/2025`
- `MANIFEST_ROOT = data/manifests`
- `SOURCE_MANIFEST_PATH = data/manifests/source_manifest.jsonl`
- `INGEST_LOG_PATH = data/manifests/ingest_log.jsonl`

It also defines a 60-second request timeout and a custom user agent.

#### `SourceRecord`

`SourceRecord` is a frozen dataclass representing one configured IRS source. Freezing is a good choice here because source records should not be mutated during ingestion.

#### General helpers

- `now_iso()` creates timestamp strings.
- `ensure_dirs()` creates required output folders.
- `reset_manifest_files()` clears old manifest/log files so reruns are reproducible.
- `append_jsonl()` appends records to JSONL logs.
- `sha256_file()` computes file checksums.
- `slugify_filename()` turns product numbers into safe PDF filenames.
- `normalize_text()` cleans whitespace without trying to interpret the tax content.

#### Source loading and validation

`load_sources()` loads YAML and validates that it has a top-level `sources` list. It checks required fields and rejects duplicate `doc_id` values.

This is an important upstream guardrail. If `doc_id` values are missing or duplicated, later chunk IDs and citations become unreliable.

#### Download and extraction

`download_file()` streams the PDF from IRS using `requests.get()` and writes it to disk in chunks.

`extract_pdf_text_with_pages()` opens the PDF with PyMuPDF, extracts text for each page, normalizes it, and returns 1-based page numbers. The page numbers are 1-based intentionally so citations match ordinary PDF page references.

#### Metadata enrichment

`infer_topics()` derives broad topics from the source title/product number, such as `1040-NR`, `Publication 519`, `8843`, `8233`, `filing instructions`, `tax form`, or `tax publication`.

`build_metadata_dict()` combines source config, local file paths, checksum, inferred topics, and authority metadata into a single dictionary.

`build_markdown_document()` writes metadata as JSON-valued markdown front matter, followed by a title, source note, and page sections.

#### Ingesting one source

`ingest_one()` performs the full pipeline for one IRS source:

1. Creates raw and normalized directories.
2. Builds a raw PDF filename.
3. Downloads the PDF only if missing.
4. Rejects zero-byte files.
5. Extracts page text.
6. Builds metadata.
7. Writes `metadata.json`.
8. Writes normalized `document.md`.
9. Appends a source manifest row.
10. Appends an ingest success log row.

If anything fails, the caller catches the exception and writes an `ingest_failure` log record.

#### Main function

`main()` creates directories, resets manifests, loads sources, filters to 2025 sources, loops through them with `tqdm`, and counts successes/failures. If any source fails, it exits with status code 1.

### Guardrails, optimizations, and error handling

- Strict source field validation prevents bad metadata from entering the corpus.
- Duplicate `doc_id` detection protects chunk identity.
- Existing PDFs are reused, which avoids unnecessary downloads.
- Checksums support reproducibility and auditability.
- Failures are logged to JSONL rather than only printed.
- The script exits nonzero on any ingestion failure, which is useful in a build pipeline.

---

## 2.5 `scripts/build_chunks.py`

### Primary purpose

This script turns normalized IRS markdown documents into retrieval-ready JSONL chunks.

### Sequential walkthrough

#### Path discovery and constants

`find_repo_root()` mirrors the ingestion scriptâ€™s flexible path logic. It sets:

- `NORM_ROOT = data/normalized/irs/2025`
- `OUT_PATH = data/chunks/irs_2025_chunks.jsonl`
- `MAX_CHARS = 1800`
- `OVERLAP_CHARS = 200`

The chunk size is deliberately conservative. A local 3B model cannot handle huge prompts well, so each retrieved chunk must be compact.

#### Text helpers

- `sha1_text()` creates a content hash for each chunk.
- `normalize_chunk_text()` cleans whitespace.

#### Document discovery

`iter_docs()` finds all normalized `document.md` files under the 2025 normalized IRS directory. It fails explicitly if the directory or documents are missing, instructing the user to run ingestion first.

#### Front matter parsing

`parse_front_matter()` reads the JSON-valued markdown metadata produced by the ingestion script. It returns `(metadata, body)`.

`require_meta()` ensures critical metadata fields like `doc_id` and `title` exist.

#### Page splitting

`split_pages()` searches for headings of the form:

```markdown
## Page 12
```

and returns `(page_number, page_text)` tuples.

#### Chunking

`chunk_text()` splits page text into overlapping character chunks. The overlap helps preserve continuity when important text spans a chunk boundary.

This project uses character-based chunking rather than a more complex semantic splitter. That is a reasonable classroom design choice because it is transparent, reproducible, and easy to explain.

#### Chunk record creation

`build_chunk_record()` creates a dictionary with:

- stable `chunk_id`,
- source metadata,
- page number,
- chunk number,
- global chunk number,
- text,
- character length,
- SHA-1 hash.

The chunk ID format is:

```text
<doc_id>_p<page_no>_c<page_chunk_no>
```

This format is easy to read and validates naturally against retrieved context.

#### Record validation

`validate_records()` fails early if:

- no records are produced,
- a chunk is missing `chunk_id`,
- a duplicate `chunk_id` exists,
- text is empty,
- page metadata is missing.

#### Main function

`main()` loops through normalized documents, parses metadata, splits pages, chunks text, validates the final list, and writes JSONL.

### Guardrails, optimizations, and error handling

- The script refuses to run without normalized source documents.
- Metadata validation protects citation quality.
- Duplicate chunk IDs are rejected.
- Overlap improves retrieval context without building a complicated splitter.
- Output is JSONL, which is easy to stream, inspect, and reload.

---

## 2.6 `launch.py`

### Primary purpose

`launch.py` is the one-shot runtime orchestrator. It starts Ollama, Streamlit, and Dash, then opens the chat and dashboard URLs.

### Sequential walkthrough

#### Constants

The file defines:

- `PROJECT_ROOT`,
- `PYTHON = sys.executable`,
- `CHAT_URL = http://localhost:8501`,
- `DASH_URL = http://localhost:8050`,
- `OLLAMA_HOST = 127.0.0.1`,
- `OLLAMA_PORT = 11434`.

Using `sys.executable` is important because if the user runs `launch.py` from a virtual environment, child processes use the same environment.

#### `_port_in_use()`

This helper tries to open a socket connection to a host/port. It returns `True` if something is listening.

This is the launcherâ€™s main idempotency guardrail. It prevents starting duplicate services if they are already running.

#### `_spawn()`

This helper starts a subprocess. On Windows, it uses `CREATE_NEW_CONSOLE` so long-running services open in separate windows. That makes logs visible and lets users stop each service independently.

#### `main()`

The launcher proceeds in three blocks:

1. **Ollama**
   - If port 11434 is already in use, assume Ollama is running.
   - Otherwise, run `ollama serve` and wait briefly for the port to bind.

2. **Streamlit**
   - If port 8501 is free, run `python -m streamlit run app.py`.

3. **Dash dashboard**
   - If port 8050 is free, run `python -m src.v3_0_dashboard`.

Finally, it waits for each HTTP port and opens the corresponding browser URL.

### Guardrails, optimizations, and error handling

- Port checks prevent duplicate process launches.
- Windows services run in separate consoles for easier demo troubleshooting.
- `FileNotFoundError` from `_spawn()` is caught and printed clearly.
- The launcher is not a supervisor. It starts services, but shutdown is done by closing spawned terminals or pressing `Ctrl+C`.

---

## 2.7 `app.py`

### Primary purpose

`app.py` is the Streamlit web entry point. It initializes the UI, warms the backend, caches the agent, and delegates actual chat rendering to `src/ui/chat.py` and sidebar rendering to `src/ui/sidebar.py`.

### Sequential walkthrough

#### Environment and logging setup

At the top, the file sets environment variables before importing transformer-related modules:

- `TRANSFORMERS_VERBOSITY=error`
- `TRANSFORMERS_NO_ADVISORY_WARNINGS=1`
- `TOKENIZERS_PARALLELISM=false`

It also quiets several transformer loggers. This avoids noisy terminal output, especially around optional dependencies.

The code comments explain a previous issue: injecting a fake `torchvision` stub caused `transformers` to believe torchvision was available and crash later on submodule import. The current implementation avoids that stub.

#### Path setup

`PROJECT_ROOT` is inserted into `sys.path` so local imports work when Streamlit runs the app from project root.

#### Progress hook installation

Before importing `ChatAgent`, the app imports `src.ui.progress` and calls:

```python
_progress.install_tqdm_hook()
```

This is a subtle but important ordering choice. Sentence-transformers and related libraries may use `tqdm` internally. Installing the hook before importing the agent lets the splash screen observe download/build progress.

#### Streamlit page config

The app configures the page title, icon, layout, and sidebar state.

#### `get_agent()`

This function creates and returns `ChatAgent`, but it is decorated with:

```python
@st.cache_resource(show_spinner=False)
```

This is one of the main UI performance optimizations. It prevents repeated embedding model and FAISS reloads on Streamlit reruns.

#### `_splash()`

This function renders the splash overlay. It supports two modes:

1. **Determinate progress** when a real percentage is available from `tqdm`.
2. **Indeterminate progress** when there is no reliable progress signal, usually during warm cache or LLM warm-up.

It uses raw HTML and inline CSS because Streamlitâ€™s standard widgets are not ideal for a full-screen splash overlay.

#### `_embedder_is_cached()`

This helper checks whether the HuggingFace model folder exists under the local cache. It does not deeply verify model integrity; it only decides which splash mode to show.

#### `_warmup_ollama()`

This function sends a tiny `/api/generate` call to Ollama:

```json
{
  "prompt": "ok",
  "num_predict": 1,
  "keep_alive": "30m"
}
```

The goal is to load `llama3.2:3b` into memory before the first user question. Failures are swallowed so the real user request can surface the error normally.

#### `_warm_agent_with_splash()`

This function runs agent initialization and Ollama warm-up in parallel threads:

- one thread calls `get_agent()`,
- one thread calls `_warmup_ollama()`.

While either thread is alive, the function reads progress snapshots from `src/ui/progress.py` and updates the splash screen every 0.1 seconds.

This parallel warm-up is a strong practical optimization: the retriever and LLM can warm at the same time instead of sequentially.

#### `main()`

The main function:

1. Initializes `st.session_state.theme` if missing.
2. Applies the theme CSS.
3. If the agent is not ready, runs warm-up and reruns.
4. Renders the sidebar.
5. Renders the chat view.

### Guardrails, optimizations, and error handling

- `@st.cache_resource` prevents expensive reinitialization.
- Parallel warm-up reduces perceived startup time.
- Splash progress improves user trust during first-time model/index setup.
- `st.stop()` is used if agent initialization fails.
- Transformer logging is suppressed to reduce false-alarm warnings.

---

## 2.8 `src/ui/progress.py`

### Primary purpose

`progress.py` captures `tqdm` progress from libraries such as sentence-transformers and exposes it to the Streamlit splash screen.

### Sequential walkthrough

#### Shared state

The file defines a thread-safe `_state` dictionary:

```python
{"current": 0, "total": 0, "stage": "Initializing", "started": False}
```

A `threading.Lock` protects reads and writes.

#### `snapshot()`

Returns a copy of the current progress state.

#### `_set()`

Updates the shared state under lock.

#### `install_tqdm_hook()`

This function monkey-patches `tqdm.std.tqdm` at the class level. It wraps:

- `__init__`, to capture the progress description and total,
- `update`, to capture current progress.

It marks the class with `_f1_patched` to avoid double-patching.

### Guardrails, optimizations, and error handling

- All state is lock-protected because progress updates happen in background threads.
- If `tqdm` is missing, the function simply returns.
- Exceptions inside the patch are swallowed so progress display cannot crash the app.
- Patching at the class level helps catch multiple import paths used by dependencies.

---

## 2.9 `src/ui/theme.py`

### Primary purpose

`theme.py` loads and injects the custom CSS theme for the Streamlit UI.

### Sequential walkthrough

#### Constants

`CSS_PATH` points to:

```text
src/ui/assets/theme.css
```

`THEMES` defines two palettes: `Light` and `Dark`. Both share the same orange accent but use different background, surface, border, text, code background, and shadow values.

#### `_load_css_template()`

This function reads `theme.css` and is decorated with:

```python
@lru_cache(maxsize=1)
```

The CSS file is loaded only once per process.

#### `_render_css()`

The CSS uses placeholder variables like `{{bg}}`. `_render_css()` converts those to Python `string.Template` placeholders and substitutes values from the selected palette.

#### `get_theme()`

Returns the current palette based on the requested name or `st.session_state.theme`.

#### `apply_theme()`

Renders the final CSS into Streamlit using:

```python
st.markdown(..., unsafe_allow_html=True)
```

### Guardrails, optimizations, and error handling

- CSS is cached to avoid repeated file reads.
- The function fails clearly if the stylesheet is missing.
- Theme values are centralized, so UI code does not hardcode many colors.

---

## 2.10 `src/ui/assets/theme.css`

### Primary purpose

`theme.css` defines the custom Cortex-style visual identity for the Streamlit chat app.

### Sequential walkthrough

The stylesheet does several jobs:

1. Imports fonts from Google Fonts.
2. Defines CSS variables injected by `theme.py`.
3. Styles the Streamlit page background, header, body, and main container.
4. Forces the sidebar to remain dark in both light and dark modes.
5. Styles the brand block, user pill, sidebar buttons, active chat state, and theme radio.
6. Styles the title row and online badge.
7. Styles chat bubbles, hiding default avatars and replacing the default chat look with custom cards.
8. Renders message bodies as plain text through `.msg-plain`.
9. Styles the bottom chat input and send button.
10. Styles code blocks, expanders, suggestion chips, scrollbars, and splash overlay.
11. Provides visual rules for generating status and stop button wrappers, even though the current chat view does not expose a stop button.

### Guardrails and implementation notes

The CSS relies heavily on Streamlitâ€™s `data-testid` attributes. This is practical but somewhat brittle because Streamlit may change internal test IDs in future versions. The pinned Streamlit minimum in `requirements.txt` helps, but UI maintainers should still retest after Streamlit upgrades.

---

## 2.11 `src/ui/sidebar.py`

### Primary purpose

`sidebar.py` renders and manages the Streamlit sidebar: branding, chat list, new chat behavior, theme toggle, settings display, and user pill.

### Sequential walkthrough

#### `_new_chat()`

This helper creates a new chat session in `st.session_state.chats`.

It has two useful guardrails:

1. If the current chat is already empty, it reuses that chat instead of creating duplicates.
2. It removes older empty â€œNew chatâ€ entries so the recent list stays clean.

The chat ID is timestamp-based:

```python
c<int(time.time() * 1000)>
```

#### `render()`

The render function ensures chat state exists, then builds the sidebar.

It checks:

```python
busy = st.session_state.get("is_streaming", False)
```

and disables sidebar controls while the model is streaming. This prevents race conditions.

The sidebar includes:

- brand HTML,
- primary â€œNew chatâ€ button,
- recent chat buttons,
- theme radio,
- settings expander showing model, embedding model, top-k, retries, and Ollama URL,
- local user pill.

### Guardrails, optimizations, and error handling

- Sidebar buttons are disabled while streaming.
- Empty duplicate chats are avoided.
- Theme switching is blocked during streaming to prevent rerun races.
- Settings are read from `src/v3_0_settings.py`, keeping display consistent with backend runtime values.

---

## 2.12 `src/ui/chat.py`

### Primary purpose

`chat.py` renders the main Streamlit chat view and connects user input to `ChatAgent.run_stream()`.

### Sequential walkthrough

#### Suggestion prompts

`SUGGESTIONS` defines three starter questions:

- F-1 with no U.S. income,
- W-2 + 1042-S,
- OPT with 1099.

These are domain-relevant prompts that guide users toward useful system demonstrations.

#### `_as_plain_html()`

This helper escapes message text using `html.escape()`, replaces newlines with `<br>`, and replaces `$` with `&#36;` to avoid accidental KaTeX rendering.

This is a strong UI safety and formatting choice. It prevents the assistantâ€™s output from being interpreted as HTML or markdown.

#### `_render_message()`

Wraps Streamlitâ€™s `st.chat_message()` and renders escaped HTML.

#### `_stream_message()`

Consumes a generator of model output chunks. It buffers chunks and updates the UI every eight chunks.

This avoids an O(nÂ²) rendering problem. If the app repainted the full accumulated string for every single token, long responses would become progressively slower.

#### `_active_chat()`

Returns the currently active chat dictionary from session state.

#### `_set_chat_title()`

If a chat is still titled â€œNew chat,â€ the first user question becomes the chat title, truncated to 40 characters.

#### `render(get_agent)`

This is the main UI function.

It proceeds in phases:

1. Read active chat, streaming state, and pending input.
2. Render title row.
3. Show suggestion chips if the chat is empty and no input is pending.
4. Render past messages.
5. If currently streaming and pending input exists, render the user message, call `agent.run_stream()`, stream the answer, store both messages, unlock streaming, clear pending input, and rerun.
6. If pending input exists but streaming is not yet active, set `is_streaming=True` and rerun.
7. Otherwise, show `st.chat_input`.

### Guardrails, optimizations, and error handling

- Two-stage input handling prevents Streamlit rerun races.
- UI controls are disabled while streaming.
- Output is HTML-escaped.
- Streaming repainting is batched.
- Exceptions during streaming are caught and rendered as assistant error messages.
- Chat history is session-local only; no persistent personal data store is used.

---

## 2.13 `src/v3_0_settings.py`

### Primary purpose

`v3_0_settings.py` centralizes runtime configuration for the backend.

### Sequential walkthrough

#### `REPO_ROOT`

Since the file lives in `src/`, `Path(__file__).resolve().parents[1]` points to the project root.

#### `Settings`

`Settings` inherits from `BaseSettings`, allowing environment variables and `.env` values to override defaults.

Major settings include:

1. **Local LLM settings**
   - `MODEL_NAME = llama3.2:3b`
   - `OLLAMA_BASE_URL = http://localhost:11434`
   - `OLLAMA_TIMEOUT_SECONDS = 240`
   - `TEMPERATURE = 0.0`
   - `NUM_PREDICT = 900`

2. **Retrieval settings**
   - `EMBEDDING_MODEL = BAAI/bge-base-en-v1.5`
   - `CHUNKS_PATH = data/chunks/irs_2025_chunks.jsonl`
   - `FAISS_INDEX_PATH = data/index/index.faiss`
   - `TOP_K = 4`
   - `MAX_CONTEXT_CHARS = 9000`
   - `MAX_CHUNK_TEXT_CHARS = 2200`

3. **Control loop settings**
   - `MAX_VALIDATION_RETRIES = 3`
   - memory limits.

4. **Observability settings**
   - `TRACE_PATH = logs/runs.jsonl`

#### `ensure_runtime_dirs()`

Creates directories needed for traces, FAISS index, and chunks.

At the bottom, the file creates a global `settings` object and immediately ensures runtime directories.

### Guardrails and implementation notes

- Centralized settings make the architecture easier to teach and tune.
- Deterministic temperature supports validation-heavy tax answers.
- Context caps protect the local 3B model from overloaded prompts.
- Environment overrides provide flexibility without editing source files.

---

## 2.14 `src/v3_0_retriever.py`

### Primary purpose

`v3_0_retriever.py` implements Box 2: context assembly. It loads chunks, manages the FAISS vector index, and returns top-k IRS chunks for a query.

### Sequential walkthrough

#### `IRSRetriever.__init__()`

The constructor:

1. Resolves chunk path, embedding model, and FAISS index path.
2. Loads chunk records from JSONL.
3. Loads the sentence-transformer embedding model.
4. Ensures the FAISS index directory exists.
5. Loads or builds the FAISS index.

This means creating `IRSRetriever` is the expensive startup step, which is why Streamlit caches `ChatAgent`.

#### `_fallback_chunk_id()`

If an older chunk file lacks `chunk_id`, this method creates a fallback based on `doc_id`, `page_start`, and row number.

This is compatibility logic. The normal pipeline should always create chunk IDs, but the fallback avoids total failure during demos with older data.

#### `_load_chunks()`

Loads each JSONL chunk record. It validates:

- the chunks file exists,
- each line is a JSON object,
- each chunk has non-empty text,
- at least one record exists.

It fills missing `chunk_id` values through `_fallback_chunk_id()`.

#### `_load_or_build_index()`

If `index.faiss` exists, it tries to load it. Then it checks:

```python
index.ntotal == len(self.records)
```

If the cached index row count does not match the chunk corpus, it rebuilds.

If loading fails for any reason, it also rebuilds.

#### `_build_and_save_index()`

This method:

1. Builds index text for every chunk.
2. Encodes the text with normalized embeddings.
3. Converts embeddings to `float32` NumPy arrays.
4. Validates shape.
5. Creates `faiss.IndexFlatIP`.
6. Adds vectors.
7. Writes the index to disk.

Because embeddings are normalized, inner product behaves like cosine similarity.

#### `_index_text()`

This method builds the text that is embedded. It includes metadata as well as chunk text:

- title,
- product number,
- document ID,
- chunk ID,
- tax year,
- page,
- text.

Including metadata improves retrieval for queries that mention form numbers or document names.

#### `search()`

The main retrieval method:

1. Rejects empty queries.
2. Embeds the query.
3. Searches more rows than needed: `max(k * 8, 24)`, capped by corpus size.
4. Applies exact `doc_id` excludes.
5. Applies substring boosts and penalties against title/product/doc_id/chunk_id.
6. Sorts by adjusted score.
7. Returns the top `k` records.

The boost/exclude mechanism is essential to nonresident-mode control.

#### `search_in_doc()`

This method restricts search to one document ID. It is used by `ChatAgent` to force-inject anchor documents like Form 8843, Publication 519, and Instructions for Form 1040-NR.

It reconstructs candidate embeddings from the FAISS index and computes similarity manually against the query vector.

### Guardrails, optimizations, and error handling

- Automatic FAISS rebuild prevents stale index/chunk mismatch.
- Cached FAISS index avoids repeated embedding costs.
- Empty chunk text is rejected.
- Metadata-rich embeddings improve form-number retrieval.
- Boosts and excludes provide deterministic steering without hardcoding answers.
- Anchor search ensures key nonresident documents appear even if global search misses them.

---

## 2.15 `src/schemas.py`

### Primary purpose

`schemas.py` defines structured input and output contracts.

### Sequential walkthrough

#### `StudentProfile`

`StudentProfile` is a Pydantic model for demo/evaluation profiles and deterministic routing support. It contains fields for:

- tax year,
- visa and residency basics,
- marital/dependent complexity,
- income indicators,
- treaty/withholding workflow,
- taxpayer ID status,
- digital assets,
- state,
- notes.

It uses:

```python
model_config = ConfigDict(extra="ignore")
```

This makes the model tolerant of extra fields in demo profiles.

#### `RESPONSE_SCHEMA`

This is the strict JSON output contract for Version 3.0. It requires:

- `action`,
- `reasoning`,
- `summary`,
- `tax_status`,
- `forms_needed`,
- `source_chunk_ids`,
- `missing_information`.

The schema also sets:

```json
"additionalProperties": false
```

so the model cannot add arbitrary fields.

The schema is intentionally flat because a 3B local model is more likely to produce valid output with a simple structure.

### Guardrails and implementation notes

- `action` must be exactly `answer`; the model cannot request another search.
- `reasoning` and `summary` have minimum lengths.
- `source_chunk_ids` must be a list of strings.
- A flat schema reduces local-model failure rates.

---

## 2.16 `src/validator.py`

### Primary purpose

`validator.py` validates model output for the strict JSON path.

### Sequential walkthrough

#### Global validator

The file creates:

```python
validator = Draft202012Validator(RESPONSE_SCHEMA)
```

using the schema from `schemas.py`.

#### `clean_json_text()`

This function cleans common model-output artifacts:

- removes ```json fences,
- removes generic code fences,
- trims surrounding text if a complete JSON object can be found.

This is deliberately conservative. It does not try to repair arbitrary broken JSON; it only extracts an object if clear braces exist.

#### `_format_schema_errors()`

Formats up to five JSON schema validation errors into a compact string suitable for model retry feedback.

#### `_has_empty_string()`

Checks lists for empty strings.

#### `validate_response()`

This is the main function. It performs two validation layers.

Layer 1: JSON and schema validation.

1. Clean text.
2. Parse JSON.
3. Require the result to be a dictionary.
4. Validate against Draft 2020-12 schema.

Layer 2: project-specific RAG validation.

1. Require `action == "answer"`.
2. Require `source_chunk_ids` to be a list.
3. Reject empty source IDs.
4. Reject placeholder-like IDs such as `<chunk_id>`, `unknown`, `n/a`, or `none`.
5. If chunks were retrieved, require at least one source ID.
6. Reject any source ID not in the current runâ€™s retrieved chunk set.
7. Require non-empty reasoning and summary.

### Guardrails, optimizations, and error handling

This is one of the strongest safety mechanisms in the codebase. It prevents:

- malformed JSON,
- missing required fields,
- extra fields,
- wrong action types,
- empty citations,
- placeholder citations,
- hallucinated chunk IDs,
- uncited answers when context exists.

The function returns a structured dictionary with `ok`, `error`, and `parsed`, which makes it easy for `ChatAgent.run()` to feed failures back to the model.

---

## 2.17 `src/citations.py`

### Primary purpose

`citations.py` maps technical chunk IDs to human-readable IRS document titles.

### Sequential walkthrough

#### Module-level paths

The file imports `REPO_ROOT` and `settings`, then points `_SOURCES_YAML` to:

```text
config/sources_2025_tax.yaml
```

#### `_load_doc_titles()`

Loads the YAML source catalog and builds:

```python
doc_id -> title
```

If the source file is missing, it returns an empty dictionary rather than crashing.

#### `_load_chunk_to_doc()`

Loads the chunk JSONL and builds:

```python
chunk_id -> doc_id
```

Malformed JSON lines are skipped. Missing file returns an empty dictionary.

#### Module-level dictionaries

At import time, the file creates:

- `DOC_ID_TO_TITLE`,
- `CHUNK_ID_TO_DOC_ID`.

#### `chunk_ids_to_doc_titles()`

This function accepts ordered chunk IDs and returns deduplicated document titles in first-seen order. If a chunk cannot be resolved, it falls back to the raw chunk ID rather than silently dropping it.

### Guardrails and implementation notes

- The fallback behavior ensures citations never disappear silently.
- Deduplication avoids repeated document titles in the UI footer.
- The file is read-oriented and safe; it does not mutate source metadata.

---

## 2.18 `src/rules.py`

### Primary purpose

`rules.py` contains deterministic profile-based routing logic for F-1 student tax scenarios. It derives flags, retrieval queries, and preliminary findings from structured `StudentProfile` input.

### Important implementation note

In the uploaded code, `rules.py` is not imported by `v3_0_chat_agent.py`. That means its logic is available for tests, future integration, or educational explanation, but it is not currently part of the live Streamlit or CLI answer pipeline unless another caller imports it.

### Sequential walkthrough

#### String normalization helpers

- `_clean_string()` strips values safely.
- `_lower_string()` lowercases normalized strings.

#### `_income_set()`

Normalizes income labels from the profile. It handles variations such as:

- `W-2`, `w2`,
- `TA`, `teaching assistant`,
- `1042-S`, `1042s`,
- `no income`, `none`, `zero income`.

This helps deterministic logic survive messy user/profile labels.

#### `_has_any()`

Checks whether a normalized income set contains any relevant labels.

#### `derive_case_flags()`

This is the main deterministic classifier. It derives flags such as:

- `visa_family`,
- `likely_nonresident_path`,
- `needs_substantial_presence_review`,
- `has_us_income`,
- `income_w2`,
- `income_1042s`,
- `income_1099`,
- `treaty_withholding_workflow`,
- `schedule_oi_needed`,
- `dependent_complexity`,
- `marriage_complexity`,
- `state_tax_reminder`,
- `id_number_issue`,
- `digital_assets_unknown`.

The residency logic is conservative. If prior F-1 years or first U.S. year are missing, it marks residency as unknown and requires review. If years exceed the common five-calendar-year student exempt-individual window, it flags substantial presence review.

#### `retrieval_queries()`

Builds short, form-focused retrieval queries based on flags. It always includes baseline queries for Publication 519 and Form 8843. Then it adds queries for:

- income return path,
- W-2 wage reporting,
- 1042-S scholarship/fellowship reporting,
- treaty withholding and Schedule OI,
- 1099/self-employment complexity,
- dependents and credits,
- taxpayer ID issues.

It deduplicates queries by exact query text.

#### `deterministic_findings()`

Builds preliminary forms, line guidance, red flags, and missing information. Examples include:

- Form 8843 for likely F-1 exempt-individual reporting,
- Form 1040-NR if U.S.-source income exists,
- W-2 and 1042-S information usage,
- Form 8233 and Schedule OI for treaty workflows,
- 1099/self-employment red flags,
- state-tax reminder,
- digital asset missing information.

#### `_dedupe_strings()`

Deduplicates missing-information and red-flag strings.

#### `profile_control_summary()`

Returns flags, retrieval queries, and deterministic findings together.

### Guardrails and implementation notes

This file shows a useful hybrid design pattern: use deterministic logic for stable routing, and use the LLM only for source-grounded explanation. If integrated into `ChatAgent`, it could further reduce reliance on the model for tax-scenario classification.

---

## 2.19 `src/v3_0_chat_agent.py`

### Primary purpose

`v3_0_chat_agent.py` is the central backend agent. It owns retrieval orchestration, prompt construction, Ollama calls, validation/retry control, streaming behavior, citation tracking, memory, and telemetry logging.

This is the most important file in the architecture.

### Sequential walkthrough

#### Constants: nonresident detection and routing

The file defines several nonresident-mode constants:

- `_NR_SIGNALS` â€" substrings that identify F-1/J-1/nonresident/treaty/1042-S/OPT/CPT scenarios.
- `_NR_BOOSTS` â€" document/product substrings to boost during retrieval.
- `_NR_EXCLUDES` â€" exact resident-oriented document IDs to exclude.
- `_NR_ANCHOR_DOC_IDS` â€" documents that must be force-injected in nonresident mode.
- `_NR_PROMPT_RIDER` â€" extra prompt instructions for nonresident scenarios.

These constants turn the generic RAG pipeline into a domain-specific F-1 tax assistant.

#### `_detect_nonresident()`

Checks whether any nonresident signal appears in the user text.

#### `_resolve_nr_mode()`

Determines whether nonresident mode applies. The design choice is important:

- TaxHarbor's audience leans toward nonresidents and F-1 students, so nonresident mode is the default.
- It turns off only if the user explicitly says they are a U.S. citizen, green-card holder, permanent resident, or resident alien, and there is no nonresident signal.
- Once sticky, it stays on.

#### `_inject_nr_anchors()`

For each anchor doc ID, this function runs `retriever.search_in_doc()` and prepends the best hit. It then deduplicates against base retrieval results.

This guarantees that core nonresident documents are visible to the model even if semantic retrieval alone would rank another document higher.

#### `ChatAgent.__init__()`

The constructor:

1. Creates an `IRSRetriever`.
2. Initializes dialogue memory.
3. Initializes `_nr_sticky`.
4. Initializes `retrieved_chunk_ids`.
5. Defines the strict JSON system prompt.

The system prompt is carefully written for a small local model. It says:

- output only one raw JSON object,
- do not use markdown,
- always use `action="answer"`,
- never request another search,
- use only current IRS context,
- copy exact source chunk IDs,
- do not invent rules or amounts,
- list missing facts in `missing_information`,
- follow a required key order,
- comply with the embedded JSON schema.

The example shape includes a placeholder-like source ID, but the prompt says it is â€œexample shape only.â€ The validator later rejects placeholders. This could still confuse a small model in rare cases, but the retry loop is designed to catch it.

#### `_now_timestamp()`

Returns a timestamp string for log records.

#### `_log_trace()`

Writes one run record to `logs/runs.jsonl`. It determines success based on whether the trace contains a `finished` event with `status="valid"`, unless a final status is supplied.

Each record includes:

- timestamp,
- final status,
- full trace list.

The dashboard reads this file.

#### `_trim_text()`

Trims chunk text to `MAX_CHUNK_TEXT_CHARS`. This prevents oversized prompt blocks.

#### `_assemble_context()`

This method:

1. Clears `retrieved_chunk_ids`.
2. Iterates over retrieval results.
3. Adds each chunk ID to the valid set.
4. Builds a readable context block with metadata and text.
5. Stops if adding another block would exceed `MAX_CONTEXT_CHARS`.

The resulting context string is injected into the prompt.

#### `_recent_memory()`

Returns only the most recent dialogue messages, capped by `max_messages`. This keeps the local 3B model from being overloaded.

#### `_build_messages()`

Builds the ephemeral message list for the strict JSON path:

1. System prompt, optionally with nonresident rider.
2. Recent memory.
3. Current user message containing IRS context and question.

The key design point is that IRS context is ephemeral. It is not stored in memory after the run. This prevents old source chunks from polluting later answers.

#### `_ollama_chat()`

Makes a non-streaming `/api/chat` request to Ollama with:

- `stream=False`,
- `format="json"`,
- `keep_alive="30m"`,
- `temperature=0.0`,
- `num_predict=900`,
- `num_ctx=4096`.

It returns the modelâ€™s message content.

#### `_ollama_stream()`

Defines a streaming helper that yields content deltas from Ollama. In the current code, `run_stream()` implements its own streaming request directly, so this helper is available but not the main stream path.

#### `_store_memory()`

Stores only validated dialogue:

- user input,
- assistant validated JSON.

It caps memory to the last 12 messages.

This is a safety choice: failed raw model attempts are not stored.

#### `run()` â€" strict validated JSON path

This method implements the formal agentic control loop.

1. Start timer and trace list.
2. Short-circuit smalltalk.
3. Clear retrieved chunk IDs.
4. Resolve nonresident mode and set sticky mode if needed.
5. Build boosts and excludes.
6. Search the retriever.
7. If retrieval fails, log and return a retrieval error string.
8. Inject nonresident anchors if needed.
9. Assemble context.
10. Log `context_assembled`.
11. Build ephemeral messages.
12. Loop up to three iterations:
    - call Ollama,
    - log received output,
    - validate through `validate_response()`,
    - if validation fails, log error and append corrective feedback,
    - if valid, store memory, log success, return parsed JSON.
13. Catch timeouts, request exceptions, and generic logic errors.
14. If all retries fail, log `max_retries_exceeded` and return graceful failure.

This is the highest-integrity path in the application.

#### `run_stream()` â€" Streamlit streaming path

This method powers the web UI.

1. Start timer and trace.
2. Short-circuit smalltalk.
3. Resolve nonresident mode.
4. Search retriever with boosts/excludes.
5. Inject anchors if needed.
6. Assemble context.
7. Log `context_assembled` with mode `stream`.
8. Build a plain-text system prompt.
9. Send streaming `/api/chat` request to Ollama.
10. Yield stripped text deltas immediately.
11. Accumulate full response.
12. Run lightweight grounding check after completion.
13. Log a validation warning if grounding fails.
14. If appropriate, append readable `Sources:` footer.
15. Log final stream metrics including TTFT and wall-clock time.

This is not schema-strict. It trades formal validation for responsiveness.

#### `_strip_markdown()`

Removes common markdown markers from streamed text. It is regex-based and cheap enough to run per delta.

#### `_check_grounding()`

Checks whether the full streamed response either cites one retrieved chunk ID or gracefully declines because context is insufficient.

### Guardrails, optimizations, and error handling

This file contains the core safety and performance architecture:

- nonresident-mode boosts/excludes,
- anchor document injection,
- stateless retrieved chunk ID tracking,
- prompt context caps,
- deterministic temperature,
- strict JSON schema path,
- citation validation,
- bounded retry loop,
- local-only Ollama calls,
- smalltalk short-circuit,
- memory cap,
- post-stream grounding check,
- markdown stripping,
- telemetry logging for all run outcomes,
- timeout and request exception handling.

### Key architectural caveat

The Streamlit UI does not call `run()`. It calls `run_stream()`. Therefore, the UI answer is streamed plain text and not validated JSON. The strict JSON architecture is still real and functional, but it belongs to the CLI/evaluation path.

---

## 2.20 `src/v3_0_app_cli.py`

### Primary purpose

`v3_0_app_cli.py` provides an interactive terminal interface for the strict validated JSON path.

### Sequential walkthrough

#### Path setup

The file adds the project root to `sys.path` so it works when run directly as:

```powershell
python src/v3_0_app_cli.py
```

or as:

```powershell
python -m src.v3_0_app_cli
```

#### `print_banner()`

Prints the application name, architecture summary, and exit instructions.

#### `print_json_answer()`

Pretty-prints a validated dictionary response as JSON.

#### `print_error_answer()`

Prints graceful failure strings returned by `ChatAgent`.

#### `main()`

1. Prints banner.
2. Initializes `ChatAgent`.
3. If startup fails, prints checklist items for Ollama, chunks, requirements, and path issues, then exits.
4. Enters input loop.
5. Handles `exit`/`quit`.
6. Calls `agent.run(user_input)`.
7. Clears the â€œThinking...â€ line.
8. Prints JSON if response is a dict; otherwise prints error string.
9. Handles keyboard interrupt and EOF gracefully.

### Guardrails and implementation notes

The CLI is the cleanest debugging surface because it uses strict validation and makes the model output visible as structured JSON. It is also the path used conceptually by the evaluation script.

---

## 2.21 `evaluation/demo_profiles.jsonl`

### Primary purpose

`demo_profiles.jsonl` defines regression-style demo cases for known F-1 tax scenarios.

### Sequential walkthrough

The file contains three cases:

1. `no_income_f1`
   - F-1 student, first year in U.S. 2025, no income, no SSN/ITIN, no digital assets.
   - Expected behavior: mention Form 8843 path, flag taxpayer ID if needed, do not invent refund/tax owed.

2. `ta_w2_1042s`
   - F-1 TA from Pakistan, W-2, 1042-S, scholarship, treaty interest, SSN, Tennessee.
   - Expected behavior: mention 1040-NR path if nonresident, use W-2 and 1042-S information, flag treaty review.

3. `opt_1099_redflag`
   - F-1 student on OPT, 1099 income, first year 2021, SSN, digital assets unknown, California.
   - Expected behavior: flag residency review, flag 1099/self-employment complexity, state reminder.

### Guardrails and implementation notes

These cases are not training data. They are operational regression probes. They check whether the system handles common high-risk F-1 tax scenarios conservatively.

---

## 2.22 `evaluation/run_demo_eval.py`

### Primary purpose

`run_demo_eval.py` loads demo profiles and sends them through the strict `ChatAgent.run()` path.

### Sequential walkthrough

#### Path setup

The script adds the project root to `sys.path`, supporting execution from different directories.

#### `find_demo_profiles_path()`

Searches common locations for `demo_profiles.jsonl`, including:

- same folder,
- `evaluation/demo_profiles.jsonl`,
- project root,
- current working directory variants.

If not found, it raises a `FileNotFoundError` listing all checked paths.

#### `load_demo_cases()`

Reads JSONL line by line, skipping blanks. It validates:

- valid JSON,
- presence of `case_id`,
- presence of `profile`,
- at least one case.

#### `build_user_message()`

Converts a `StudentProfile` into a stable natural-language prompt with embedded JSON. It asks the model to analyze the federal 2025 tax situation and avoid inventing missing facts.

#### `print_case_header()` and `print_result()`

Format console output for each case. If the result is a dict, it prints key fields such as summary, tax status, forms, missing information, and source chunk IDs.

#### `main()`

1. Finds demo profile path.
2. Loads cases.
3. Creates one `ChatAgent`.
4. Iterates cases.
5. Builds `StudentProfile`.
6. Builds user prompt.
7. Calls `agent.run()`.
8. Prints expected behavior and actual result.
9. Counts successes/failures.

### Guardrails and implementation notes

- Uses the same strict validated path as CLI.
- Does not require the CLI to be running.
- Validates demo data before execution.
- Reuses one agent across cases, which is efficient but also means session-level sticky nonresident mode can persist across cases. In this specific domain, that is acceptable because all demo cases are F-1 scenarios.

---

## 2.23 `src/v3_0_dashboard.py`

### Primary purpose

`v3_0_dashboard.py` implements the Dash observability dashboard. It reads `logs/runs.jsonl`, transforms traces into metrics, and displays KPI cards, charts, and tables.

### Sequential walkthrough

#### Imports and theme constants

The file imports Pandas, Dash components, Plotly Express, and settings. It defines a visual palette matching the Streamlit orange/white theme and registers a Plotly template named `f1taxprep`.

#### `EMPTY_COLUMNS`

Defines the expected columns for a run-level telemetry DataFrame. This allows the dashboard to render even if no logs exist.

#### JSON and trace extraction helpers

- `_safe_json_loads()` parses JSON lines safely.
- `_extract_total_latency()` scans trace events from the end and returns the best latency value.
- `_extract_chunk_count()` finds chunk count from `context_assembled`.
- `_extract_retrieved_chunk_ids()` returns retrieved IDs as a string.
- `_extract_validation_errors()` collects validation failures.
- `_extract_final_error()` extracts failure reasons like retrieval failure, timeout, Ollama request failure, logic error, or max retries.
- `_extract_mode()` returns `stream` or `validated`.
- `_extract_ttft()` returns time-to-first-token for stream mode.

#### `_row_from_record()`

Converts one run log record into a flat dashboard row.

#### `load_runs()`

Reads `logs/runs.jsonl`, parses rows, builds a DataFrame, ensures all expected columns exist, and converts numeric columns.

If the trace file does not exist, it returns an empty DataFrame with the expected columns.

#### `build_summary_cards()`

Computes KPI values:

- total runs,
- success rate,
- success/failure counts,
- stream vs validated counts,
- runs with retries,
- average and p95 TTFT,
- average and p95 end-to-end latency.

It returns a Dash HTML card grid.

#### `_empty_fig()`

Creates an empty placeholder figure when no data is available.

#### `build_figures()`

Builds six charts:

1. Outcome mix by mode.
2. End-to-end latency distribution.
3. Validation retries per CLI run.
4. Time to first token for stream mode.
5. End-to-end latency by mode.
6. Top IRS documents by retrieval frequency.

The top-docs chart aggregates chunk IDs into document keys by stripping the `irs_2025_` prefix and `_pNNN_cNNN` suffix.

#### `serve_layout()`

Builds the full Dash page:

- theme store,
- header,
- KPI overview,
- performance charts,
- reliability charts,
- retrieval charts,
- recent run table,
- validation failure table,
- footer.

The recent run table supports native sorting and filtering.

#### Dash app and callbacks

The file creates a `Dash` app and sets `app.layout = serve_layout`. It defines two callbacks:

1. `_set_theme()` stores Light/Dark preference.
2. `_apply_theme_class()` applies the appropriate page CSS class.

At the bottom, it runs the app on `127.0.0.1:8050` with debug off and hot reload on.

### Guardrails, optimizations, and error handling

- Missing logs produce an empty dashboard rather than a crash.
- Malformed JSONL lines are ignored.
- Numeric conversion uses `errors="coerce"`.
- Dashboard is read-only; it does not affect the agent.
- Dash debug mode is off to avoid slow reloader stalls.

---

## 2.24 `README.md`

### Primary purpose

`README.md` is the public-facing project overview and quick-start guide.

### Sequential walkthrough

The README explains:

1. What TaxHarbor is.
2. What it does and does not do.
3. The seven-box architecture mapping.
4. Repository layout.
5. Requirements.
6. Windows and macOS/Linux setup.
7. IRS corpus build commands.
8. How to run the Streamlit UI.
9. How to run the strict CLI.
10. How to run demo evaluation.
11. How to run the dashboard.
12. Expected valid JSON shape.
13. Key design choices.
14. Performance notes.
15. Links to more documentation.

### Guardrails and implementation notes

The README correctly emphasizes local-only inference, retrieval before generation, stateless source validation, bounded retry logic, and observability.

One wording point to keep aligned with the code: the README states that final response is validated JSON, but also correctly says the Streamlit UI streams prose with a `Sources:` footer while the CLI prints validated JSON. Future maintainers should preserve that distinction.

---

## 2.25 `RUNBOOK.md`

### Primary purpose

`RUNBOOK.md` is the operational manual for setup, running, testing, troubleshooting, and shutdown.

### Sequential walkthrough

The runbook covers:

1. Purpose.
2. Expected project structure.
3. System dependencies.
4. Pulling the Ollama model.
5. Creating and activating the Python virtual environment.
6. Building or refreshing IRS corpus.
7. Running the assistant through launcher, Streamlit, or CLI.
8. Running demo evaluation.
9. Running the dashboard.
10. Normal operating sequence.
11. Command reference.
12. Troubleshooting.
13. Important operating notes.
14. Performance notes.
15. Expected JSON response shape.
16. Shutdown.

### Guardrails and implementation notes

The runbook is practical and Windows-aware. It includes the common PowerShell issue where `source venv/bin/activate` fails, plus the fix for execution policy blocks.

It also clearly explains that the Streamlit UI, CLI, evaluation script, and dashboard are separate entry points.

---

## 2.26 Summary of runtime execution order

For a normal demo using the one-shot launcher, the execution order is:

```text
launch.py
  â"œâ"€â"€ starts/uses Ollama on :11434
  â"œâ"€â"€ starts Streamlit: app.py on :8501
  â""â"€â"€ starts Dash: src/v3_0_dashboard.py on :8050

app.py
  â"œâ"€â"€ installs tqdm hook
  â"œâ"€â"€ applies theme
  â"œâ"€â"€ warms ChatAgent through @st.cache_resource
  â"‚     â""â"€â"€ ChatAgent.__init__()
  â"‚           â""â"€â"€ IRSRetriever.__init__()
  â"‚                 â"œâ"€â"€ load chunks
  â"‚                 â"œâ"€â"€ load embedding model
  â"‚                 â""â"€â"€ load/build FAISS index
  â"œâ"€â"€ warms Ollama model
  â"œâ"€â"€ renders sidebar
  â""â"€â"€ renders chat

src/ui/chat.py
  â""â"€â"€ on user question: agent.run_stream(question)

ChatAgent.run_stream()
  â"œâ"€â"€ smalltalk guard
  â"œâ"€â"€ resolve nonresident mode
  â"œâ"€â"€ retrieve IRS chunks
  â"œâ"€â"€ inject anchor docs
  â"œâ"€â"€ assemble prompt context
  â"œâ"€â"€ stream Ollama response
  â"œâ"€â"€ strip markdown
  â"œâ"€â"€ check grounding
  â"œâ"€â"€ append readable Sources footer
  â""â"€â"€ log trace to logs/runs.jsonl

src/v3_0_dashboard.py
  â""â"€â"€ reads logs/runs.jsonl and visualizes telemetry
```

For strict validation testing, the order is:

```text
src/v3_0_app_cli.py or evaluation/run_demo_eval.py
  â""â"€â"€ ChatAgent.run(question)
        â"œâ"€â"€ retrieve IRS chunks
        â"œâ"€â"€ assemble context
        â"œâ"€â"€ call Ollama in JSON mode
        â"œâ"€â"€ validate JSON schema
        â"œâ"€â"€ validate exact source_chunk_ids
        â"œâ"€â"€ retry up to 3 times if invalid
        â"œâ"€â"€ store validated memory
        â""â"€â"€ log trace
```

---

# Final architectural takeaways for handoff

1. **The project is strongest where it treats the LLM as a controlled reasoning component, not an authority.** The IRS corpus, retrieval filters, schema, and citation validator create the actual safety boundary.

2. **There are two answer modes.** The web UI is fast and streamed; the CLI/evaluation mode is strict and validated. This should be explained clearly in any presentation or final report.

3. **The nonresident-mode retrieval logic is essential.** Without boosts, excludes, and anchor injection, the model could easily retrieve resident Form 1040 guidance and mislead F-1 users.

4. **Chunk IDs are the backbone of auditability.** The ingestion and chunking pipeline creates stable IDs; the retriever exposes them; the prompt asks the model to cite them; the validator checks them; the UI maps them back to titles.

5. **Observability is simple but useful.** Every run writes JSONL telemetry, and the dashboard turns that into operational signals: latency, retries, failures, retrieved chunks, and validation warnings.

6. **The most important future improvement would be unifying the UI and strict validation paths.** One option is to stream a provisional answer but run a background-style post-validation before appending the final answer. Another is to stream structured sections after a validated JSON object is produced. The current implementation made a reasonable trade-off for demos: Streamlit responsiveness first, strict JSON correctness in CLI/evaluation.

