# TaxHarbor 0.1.0 - Runbook

## Purpose

This runbook explains how to set up, run, test, and troubleshoot **TaxHarbor**, a fully local IRS-grounded RAG assistant for U.S. federal tax questions, with deep coverage of nonresident and F-1 scenarios.

The system uses:

- **Ollama** for local model serving
- **llama3.2:3b** as the local LLM
- **FAISS** for vector retrieval
- **BAAI/bge-base-en-v1.5** for embeddings
- **JSON Schema validation** for strict output control
- **Plotly Dash** for observability

Run all commands from the **project root**.

---

## 1. Expected project structure

```text
project_root/
  config/
    sources_2025_tax.yaml

  data/
    raw/
    normalized/
    chunks/
      irs_2025_chunks.jsonl
    index/
      index.faiss
    manifests/

  evaluation/
    demo_profiles.jsonl
    run_demo_eval.py

  logs/
    runs.jsonl

  scripts/
    ingest_irs_sources.py
    build_chunks.py

  src/
    __init__.py
    citations.py
    schemas.py
    validator.py
    rules.py
    v3_0_settings.py
    v3_0_retriever.py
    v3_0_chat_agent.py
    v3_0_app_cli.py
    v3_0_dashboard.py
    assets/
      dashboard.css
    ui/
      __init__.py
      chat.py
      sidebar.py
      theme.py
      progress.py

  .streamlit/
    config.toml

  app.py
  launch.py
  requirements.txt
  README.md
  RUNBOOK.md
```

---

## 2. Install system dependencies

Install:

1. Python 3.12+
2. Ollama
3. VS Code or another terminal environment

Confirm Python:

```powershell
python --version
```

Confirm Ollama:

```powershell
ollama --version
```

---

## 3. Pull the local Ollama model

The project uses:

```text
llama3.2:3b
```

Pull the model:

```powershell
ollama pull llama3.2:3b
```

Confirm it is installed:

```powershell
ollama list
```

Optional direct test:

```powershell
ollama run llama3.2:3b
```

Exit the model shell with `Ctrl+C` or `Ctrl+D`.

---

## 4. Create and activate the Python environment

### Windows PowerShell

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

You should see `(venv)` at the start of your terminal line.

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 5. Build or refresh the IRS corpus

The IRS corpus is built in three stages:

```text
IRS source config
    ↓
ingest IRS PDFs
    ↓
build chunks
    ↓
build FAISS index
```

### Step 1 - Ingest IRS sources

```powershell
python scripts/ingest_irs_sources.py
```

This creates or refreshes:

```text
data/raw/irs/2025/
data/normalized/irs/2025/
data/manifests/source_manifest.jsonl
data/manifests/ingest_log.jsonl
```

The script reuses existing raw PDFs if they already exist.

### Step 2 - Build chunks

```powershell
python scripts/build_chunks.py
```

This creates or overwrites:

```text
data/chunks/irs_2025_chunks.jsonl
```

### Step 3 - Force FAISS rebuild after chunk changes

If chunks were rebuilt, delete the old FAISS index:

```powershell
Remove-Item data/index/index.faiss -ErrorAction SilentlyContinue
```

On macOS/Linux:

```bash
rm -f data/index/index.faiss
```

The retriever will rebuild the index automatically the next time the CLI or evaluation script starts.

---

## 6. Run the interactive assistant

Three entry points are available:

1. **One-shot launcher** (`launch.py`) - starts Ollama, Streamlit, and the Dash dashboard together. Recommended for demos.
2. **Streamlit web UI** (`app.py`) - the interactive chat. Recommended for individual use.
3. **Extra CLI for strict-JSON validation** (`src.v3_0_app_cli`) - validated-JSON output, used as the debug surface and by the evaluation harness for regression testing.

### 6a. One-shot launcher (recommended for demos)

Make sure the virtual environment is activated and `llama3.2:3b` has been pulled.

Run:

```powershell
python launch.py
```

or with the venv interpreter explicitly:

```powershell
.\venv\Scripts\python.exe launch.py
```

This will:

- start `ollama serve` if it is not already running on port 11434,
- start the Streamlit chat on port 8501,
- start the Dash dashboard on port 8050,
- open `http://localhost:8501` and `http://localhost:8050` in the default browser.

Each service runs in its own console window on Windows. To stop everything, close the spawned windows or press `Ctrl+C` in each.

If a port is already in use, the launcher detects this and reuses the existing service instead of starting a duplicate.

### 6b. Streamlit web UI

Make sure:

- the virtual environment is activated,
- Ollama is running (`ollama serve` or the desktop app),
- `llama3.2:3b` has been pulled,
- IRS chunks exist,
- the FAISS index exists or can be rebuilt.

Run:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py --server.headless=true --server.port=8501
```

Open:

```text
http://localhost:8501
```

Notes:

- First launch shows a splash bar while the embedding model + FAISS index warm up. Future launches are nearly instant because the FAISS index is cached on disk and the agent is cached via `@st.cache_resource`.
- The first answer after a fresh `ollama serve` pays the cost of loading `llama3.2:3b` into memory. Subsequent answers stream almost immediately while the model stays resident.
- Answers stream token-by-token through `ChatAgent.run_stream`. Suggestion chips and the input box are disabled while a stream is in flight, so clicking a different prompt mid-answer cannot corrupt state.
- Sources are appended to the bottom of every answer as IRS chunk IDs.
- Chats are kept in `st.session_state` only - no persistent dialogue memory.

To stop the UI, press `Ctrl+C` in its terminal.

### 6c. Extra: CLI for strict-JSON validation

The CLI is the debug surface. It exercises the full schema validator and the bounded retry loop end-to-end and is the same code path used by the evaluation harness for regression testing.

Run:

```powershell
python -m src.v3_0_app_cli
```

Example question:

```text
I am an F-1 student. I arrived in the U.S. in 2025 and had no U.S. income. Do I need to file anything?
```

Exit with:

```text
exit
```

or:

```text
quit
```

---

## 7. Run demo evaluation

The demo evaluation is a separate entry point. You do **not** need the CLI running.

Run:

```powershell
python evaluation/run_demo_eval.py
```

This reads:

```text
evaluation/demo_profiles.jsonl
```

and sends each predefined profile through the same `ChatAgent` pipeline used by the CLI.

The demo profiles are not training data. They are regression tests for high-risk cases:

1. F-1 student with no U.S. income
2. F-1 TA with W-2, 1042-S, scholarship, and treaty interest
3. F-1 OPT student with 1099/self-employment complexity

---

## 8. Run the dashboard

The dashboard reads telemetry from:

```text
logs/runs.jsonl
```

Start it with:

```powershell
python -m src.v3_0_dashboard
```

Open the local URL printed in the terminal, usually:

```text
http://127.0.0.1:8050/
```

The dashboard shows:

- total runs,
- success rate,
- failed runs,
- average latency,
- validation retry counts,
- retrieved chunk counts,
- recent run traces,
- validation errors,
- retrieved source chunk IDs.

If the dashboard is empty, run the CLI or demo evaluation first.

---

## 9. Normal operating sequence

For a clean full run from scratch on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1

ollama list

python scripts/ingest_irs_sources.py
python scripts/build_chunks.py

Remove-Item data/index/index.faiss -ErrorAction SilentlyContinue

python -m src.v3_0_app_cli
```

In a second terminal, run the dashboard if needed:

```powershell
.\venv\Scripts\Activate.ps1
python -m src.v3_0_dashboard
```

---

## 10. Command reference

| Command | Purpose |
|---|---|
| `ollama pull llama3.2:3b` | Downloads the local LLM |
| `python scripts/ingest_irs_sources.py` | Downloads/reuses IRS PDFs and creates normalized markdown |
| `python scripts/build_chunks.py` | Builds chunked IRS JSONL corpus |
| `Remove-Item data/index/index.faiss -ErrorAction SilentlyContinue` | Forces FAISS index rebuild |
| `python launch.py` | One-shot launcher: Ollama + Streamlit + Dash |
| `.\venv\Scripts\python.exe -m streamlit run app.py --server.headless=true --server.port=8501` | Starts the Streamlit web UI |
| `python -m src.v3_0_app_cli` | Starts the extra interactive CLI for strict-JSON validation |
| `python evaluation/run_demo_eval.py` | Runs predefined evaluation profiles |
| `python -m src.v3_0_dashboard` | Starts the telemetry dashboard |

---

## 11. Troubleshooting

### `source is not recognized`

You are using a macOS/Linux command in Windows PowerShell.

Wrong on Windows:

```powershell
source venv/bin/activate
```

Correct on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

---

### PowerShell blocks activation

Run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

---

### `ModuleNotFoundError`

Make sure the virtual environment is activated and dependencies are installed:

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Also confirm you are running commands from the project root.

---

### `ModuleNotFoundError: No module named 'fitz'`

`fitz` comes from PyMuPDF.

Install:

```powershell
pip install pymupdf
```

or reinstall all requirements:

```powershell
pip install -r requirements.txt
```

---

### Ollama connection error

Check Ollama:

```powershell
ollama --version
ollama list
```

If the model is missing:

```powershell
ollama pull llama3.2:3b
```

If Ollama is not running, start the Ollama desktop app or run:

```powershell
ollama serve
```

Then retry:

```powershell
python -m src.v3_0_app_cli
```

---

### FAISS index is slow to build

This is normal the first time. The retriever embeds the IRS chunk corpus and writes:

```text
data/index/index.faiss
```

After this file exists, later startups should be faster.

---

### Retrieval seems stale after rebuilding chunks

Delete the old index:

```powershell
Remove-Item data/index/index.faiss -ErrorAction SilentlyContinue
```

Then rerun the CLI or evaluation script.

---

### Dashboard is blank

The dashboard only visualizes existing runs.

Generate logs first:

```powershell
python -m src.v3_0_app_cli
```

or:

```powershell
python evaluation/run_demo_eval.py
```

Then run:

```powershell
python -m src.v3_0_dashboard
```

---

### JSON validation failure

This is expected sometimes with a small local model. The agent retries automatically.

Validation failures are logged in:

```text
logs/runs.jsonl
```

The dashboard also shows validation retry counts and first validation errors.

Common causes:

- malformed JSON,
- missing required key,
- placeholder source ID,
- hallucinated source chunk ID,
- insufficient retrieved context.

---

### Maximum retry failure

Message:

```text
Graceful failure: Maximum self-correction loops reached.
```

Meaning:

The model failed validation three times.

Next steps:

1. Check `logs/runs.jsonl`.
2. Open the dashboard.
3. Inspect the validation error.
4. Try a simpler question.
5. Confirm chunks and FAISS index are current.
6. Confirm the model is `llama3.2:3b`.

---

### Streamlit UI: first answer feels slow, later ones are fast

Expected behavior. The first message after `ollama serve` starts pays for loading the 3B model into memory. Once Ollama has the model resident, subsequent answers begin streaming almost immediately. The Streamlit splash bar covers the embedding-model + FAISS warm-up, but the first call to Ollama after that is still the one that pays the model-load cost.

### Streamlit UI: clicking a suggestion mid-stream does nothing

This is intentional. While `is_streaming=True` is set, all suggestion chips, the chat input, the New Chat button, recent chat buttons, and the theme radio are disabled. This prevents the rerun race that previously left the app in a broken state.

### Streamlit UI: torchvision import errors in the terminal

Harmless. Streamlit's local-sources watcher introspects `transformers` submodules, and a few image-processing modules import `torchvision` which is not in this project's requirements. The errors do not affect the running app.

---

## 12. Important operating notes

### Streamlit UI and CLI are separate

Web UI:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py --server.headless=true --server.port=8501
```

Extra CLI for strict-JSON validation:

```powershell
python -m src.v3_0_app_cli
```

The Streamlit UI uses `ChatAgent.run_stream` (plain-prose streaming, sources appended at the end). The CLI uses `ChatAgent.run` (validated JSON with bounded retries). Both share the same retriever, FAISS index, and Ollama model. Telemetry from both paths is appended to `logs/runs.jsonl`; trace events from `run_stream` are tagged with `mode="stream"` and trace events from `run` are tagged with `mode="validated"`.

### CLI and demo evaluation are separate

Interactive use:

```powershell
python -m src.v3_0_app_cli
```

Evaluation use:

```powershell
python evaluation/run_demo_eval.py
```

You do not need one running to use the other.

### Dashboard is separate

The dashboard is not required for the agent to work. It only reads run logs.

### Federal-only scope

The assistant is scoped to U.S. federal IRS guidance. State tax issues should be flagged as outside the main system scope.

### The system does not file taxes

TaxHarbor provides source-grounded guidance, missing-information checks, and red flags. It does not submit forms, calculate final tax owed, guarantee treaty eligibility, or replace professional advice.

---

## 13. Performance notes

The local 3B model is the dominant cost. Runtime is held down with the following measures, all of which are already wired in - no flags or env vars needed:

- **Streaming via `st.write_stream`.** The Streamlit UI consumes `ChatAgent.run_stream` as a generator, displaying tokens as Ollama produces them. This minimizes time-to-first-token even when the full answer takes longer.
- **Tight `num_predict` budget.** Streaming caps generation at 700 tokens (`run_stream`); the validated JSON path caps at 900 tokens (`_ollama_chat`). Both are well above what typical answers need.
- **Cached FAISS index on disk.** `data/index/index.faiss` is rebuilt only if the chunk count changes. Normal launches load it directly.
- **Cached agent in Streamlit.** `@st.cache_resource(show_spinner=False)` keeps the embedding model and FAISS index loaded for the lifetime of the Streamlit process.
- **Smalltalk short-circuit.** Both `run` and `run_stream` return a canned message for greetings (`hi`, `hello`, etc.) and very short inputs, skipping retrieval and the LLM entirely.
- **Stream + suggestion lock.** `is_streaming` flag in `st.session_state` disables all sidebar buttons, suggestion chips, the chat input, and the theme radio while a response streams, preventing rerun races.
- **Bounded context window.** `MAX_CONTEXT_CHARS` (9000) and `MAX_CHUNK_TEXT_CHARS` (2200) cap prompt size so the 3B model is not asked to attend over a too-long context. `num_ctx=4096` is set on every Ollama call.

If you need to tune further, the dials live in `src/v3_0_settings.py` (`TOP_K`, `MAX_CONTEXT_CHARS`, `MAX_CHUNK_TEXT_CHARS`, `NUM_PREDICT`) and in the `options` dict inside `ChatAgent.run_stream` / `_ollama_chat`.

---

## 14. Expected valid response shape

A valid response should be JSON like:

```json
{
  "action": "answer",
  "reasoning": "The retrieved IRS context says...",
  "summary": "Based on the retrieved IRS context...",
  "tax_status": "Likely nonresident alien, subject to review...",
  "forms_needed": ["Form 8843"],
  "source_chunk_ids": ["exact_chunk_id_from_context"],
  "missing_information": []
}
```

Raw prose without JSON is not a valid final output.

Fake or placeholder source IDs are not valid.

---

## 15. Shutdown

To stop the Streamlit UI or CLI, press `Ctrl+C` in its terminal (CLI also accepts `exit` / `quit`).

To stop the dashboard:

```text
Ctrl + C
```

To deactivate the virtual environment:

```powershell
deactivate
```
