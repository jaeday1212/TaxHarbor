# TaxHarbor

> **A safe harbor for hard tax questions.**
> Local AI. Real IRS sources. No guesswork.

TaxHarbor is a private, IRS-grounded AI tax assistant for U.S. immigrants and
Americans navigating complex federal filings. It runs entirely on your
machine, retrieves answers from a curated 2025 corpus of IRS publications and
form instructions, and refuses to make things up when the source text does
not support a clean answer.

It pairs a small local LLM (`llama3.2:3b` via Ollama) with a FAISS vector
index over real IRS PDFs, a strict JSON output schema, and a citation
validator that rejects any chunk ID the retriever did not actually return.
The result is a chat experience that looks like ChatGPT and behaves like a
careful research assistant: every claim is grounded in a numbered IRS chunk,
or the model is required to say it does not know.

> **Status:** v0.1.0, alpha. See [DISCLAIMER.md](DISCLAIMER.md). TaxHarbor is
> a research and decision-support tool, not professional tax advice and not a
> filing service.

---

## Highlights

- **Fully local.** Ollama, FAISS, and the embedding model all run on your
  machine. No external API calls. No data leaves your laptop.
- **Grounded in 2025 IRS sources.** Publication 17, Publication 519, Form
  1040 and 1040-NR instructions, Form 8843, Form 8233, Schedules A through D,
  Schedule 8812, Schedule SE, and more.
- **Strict JSON validation.** The CLI mode enforces a JSON Schema, with up to
  three self-correction retries. Citation IDs are checked against the actual
  retrieved chunk set, so the model cannot fabricate sources.
- **Nonresident-aware retrieval.** A built-in NR mode boosts 1040-NR, Pub
  519, and Form 8843, and demotes resident-only docs (Pub 17, Form 1040)
  whenever the user mentions F-1, J-1, OPT, CPT, treaty, 1042-S, or similar.
- **Streaming chat UI.** A Streamlit single-page chat with theme toggle,
  splash warmup, and plain-text rendering that survives dollar signs,
  asterisks, and other Markdown landmines that show up in tax content.
- **Telemetry dashboard.** A Plotly Dash app reads the trace log and
  visualizes retrieval mix, latency, validation outcomes, and time to first
  token.

---

## Architecture at a glance

```text
                     +--------------------------+
                     |   2025 IRS PDF corpus    |
                     +-----------+--------------+
                                 |  ingest + normalize + chunk
                                 v
+-------------------+   +--------+--------+   +----------------------+
|   Streamlit UI    |-->|  ChatAgent      |-->|  FAISS index over    |
|   (app.py)        |   |  retrieval +    |   |  bge-base-en-v1.5    |
|                   |<--|  validation     |<--|  embeddings          |
+-------------------+   +--------+--------+   +----------------------+
        |                        |
        |    Ollama (llama3.2:3b, local)
        v
+-------------------+
|   Plotly Dash     |   logs/runs.jsonl <-- every turn traced
|   dashboard       |
+-------------------+
```

For a deep dive, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Quick start

### Prerequisites

- Python 3.10 or newer
- [Ollama](https://ollama.com/) installed and on your PATH
- ~6 GB of free RAM (the 3B model plus retrieval overhead)
- ~2 GB of free disk for the model and embedder weights

### Install

```powershell
# clone
git clone https://github.com/jaydentillery/TaxHarbor.git
cd TaxHarbor

# create a venv
python -m venv venv
.\venv\Scripts\Activate.ps1

# install the project (editable) plus its dependencies
pip install -e .

# pull the local LLM
ollama pull llama3.2:3b
```

The first launch downloads the embedder weights
(`BAAI/bge-base-en-v1.5`, ~440 MB) once. The splash screen will show real
progress.

### Build the IRS index

The repository ships with the IRS source manifest under `config/` but not the
heavy `data/raw/`, `data/normalized/`, `data/chunks/`, or `data/index/`
folders. Build them locally:

```powershell
python scripts\ingest_irs_sources.py
python scripts\build_chunks.py
```

### Run

The simplest path is the launcher, which starts Ollama, the chat UI, and the
telemetry dashboard, then opens both in your browser:

```powershell
python launch.py
```

Or run each surface manually:

```powershell
streamlit run app.py            # chat UI on http://localhost:8501
python -m src.v3_0_dashboard    # dashboard on http://localhost:8050
python -m src.v3_0_app_cli      # CLI with strict JSON output
```

After `pip install -e .`, the CLI is also available as a console script:

```powershell
taxharbor
```

---

## What TaxHarbor will and will not do

**It will:**

- Walk through residency, filing thresholds, and form selection using IRS
  text from 2025 publications.
- Surface form-specific guidance for common nonresident scenarios (F-1, J-1,
  OPT/CPT, treaty positions, 1042-S, 8843).
- Cite the exact IRS chunk behind every claim.
- Tell you when the retrieved context is not enough to answer.

**It will not:**

- File or transmit anything to the IRS.
- Compute final tax owed or refund amounts.
- Give state, local, or non-U.S. tax guidance.
- Replace a CPA, EA, attorney, or your university's international student
  office.

See [DISCLAIMER.md](DISCLAIMER.md) for the full statement.

---

## Configuration

Runtime settings live in `src/v3_0_settings.py` and are read from environment
variables when present. Common knobs:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `MODEL_NAME` | `llama3.2:3b` | Local LLM tag |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | Embedder for FAISS |
| `TOP_K` | `5` | Chunks per retrieval call |
| `MAX_VALIDATION_RETRIES` | `3` | CLI self-correction loop cap |

The IRS sources to ingest are defined in
`config/sources_2025_tax.yaml`.

---

## Evaluation

A demo evaluation harness lives in `evaluation/`:

```powershell
python evaluation\run_demo_eval.py evaluation\demo_profiles.jsonl
```

This runs each profile through the agent and writes results to the trace
log, where the dashboard picks them up.

---

## Project layout

```text
.
├── app.py                        # Streamlit chat entry point
├── launch.py                     # Multi-process launcher
├── pyproject.toml                # Project metadata + deps
├── requirements.txt              # Pinned fallback for pip installs
├── README.md
├── CHANGELOG.md
├── DISCLAIMER.md
├── LICENSE                       # MIT
├── RUNBOOK.md                    # Operator runbook
├── docs/
│   └── ARCHITECTURE.md
├── config/
│   └── sources_2025_tax.yaml
├── data/                         # gitignored heavy artifacts
│   ├── chunks/, index/, manifests/, normalized/, raw/
├── evaluation/
│   ├── demo_profiles.jsonl
│   └── run_demo_eval.py
├── scripts/
│   ├── ingest_irs_sources.py
│   └── build_chunks.py
└── src/
    ├── citations.py, rules.py, schemas.py, validator.py
    ├── v3_0_settings.py
    ├── v3_0_retriever.py
    ├── v3_0_chat_agent.py
    ├── v3_0_app_cli.py
    ├── v3_0_dashboard.py
    └── ui/
        ├── chat.py, sidebar.py, theme.py, progress.py
```

---

## Development

```powershell
pip install -e ".[dev]"
ruff check .
pytest
```

Line length is 100, Python target is 3.10.

---

## Authors

- Jayden Tillery
- Bilal Channa
- Will Hopman

Built for BZAN 558 (Spring 2026) and released as an open educational tool.

---

## License

MIT. See [LICENSE](LICENSE).
