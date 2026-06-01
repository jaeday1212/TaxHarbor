# Changelog

All notable changes to TaxHarbor are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-06-01

Initial public release.

### Added
* Local Retrieval-Augmented Generation pipeline backed by Ollama
  (`llama3.2:3b`) and `BAAI/bge-base-en-v1.5` embeddings.
* FAISS vector index over a curated corpus of 2025 IRS publications and form
  instructions (Publication 17, Publication 519, Form 1040 and 1040-NR
  instructions, Schedules A through D, Form 8843, Form 8233, and others).
* Strict JSON schema validation of every model response, with citation
  verification against retrieved source chunks.
* Streamlit chat interface (`app.py`) and CLI entry point
  (`src/v3_0_app_cli.py`).
* Plotly Dash telemetry dashboard for retrieval, validation, and latency
  observability.
* Nonresident-mode retrieval guardrails for F-1, J-1, and other nonresident
  scenarios.
* Demo evaluation harness (`evaluation/run_demo_eval.py`) covering common
  filing profiles.
* Project metadata in `pyproject.toml`, MIT license, contributor disclaimer.
