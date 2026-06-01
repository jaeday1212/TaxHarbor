from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# Expected project layout:
#
# project_root/
#   src/
#     v3_0_settings.py
#     v3_0_chat_agent.py
#     ...
#   data/
#     chunks/
#       irs_2025_chunks.jsonl
#     index/
#       index.faiss
#   logs/
#     runs.jsonl
#
# Since this file lives in src/, parents[1] points to project_root.
REPO_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Central configuration for TaxHarbor.

    Settings are intentionally explicit so the system can be explained cleanly
    against the seven-box architecture.

    Environment variables can override these values if needed.
    Example:
        MODEL_NAME=llama3.2:3b
        TOP_K=5
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------
    # Box 3: Local LLM call through Ollama
    # ------------------------------------------------------------
    MODEL_NAME: str = "llama3.2:3b"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_TIMEOUT_SECONDS: int = 240

    # 3B-model-friendly generation settings.
    # Keep deterministic for validation-heavy tax answers.
    TEMPERATURE: float = 0.0
    NUM_PREDICT: int = 900

    # ------------------------------------------------------------
    # Box 2: Retrieval / context assembly
    # ------------------------------------------------------------
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"

    CHUNKS_PATH: Path = REPO_ROOT / "data" / "chunks" / "irs_2025_chunks.jsonl"
    INDEX_DIR: Path = REPO_ROOT / "data" / "index"
    FAISS_INDEX_PATH: str = str(INDEX_DIR / "index.faiss")

    TOP_K: int = 4

    # Overall prompt context cap and per-chunk text cap.
    # These keep prompts manageable for a local 3B model.
    # MAX_CHUNK_TEXT_CHARS must be >= scripts/build_chunks.py MAX_CHARS (1800)
    # so retrieved chunks are never silently truncated before injection.
    # MAX_CONTEXT_CHARS sized to admit all TOP_K=4 chunks at full size
    # (4 * (1800 chunk + ~140 metadata) ~= 7800, with headroom).
    MAX_CONTEXT_CHARS: int = 9000
    MAX_CHUNK_TEXT_CHARS: int = 2200

    # ------------------------------------------------------------
    # Box 5: Control loop
    # ------------------------------------------------------------
    MAX_VALIDATION_RETRIES: int = 3

    # Permanent dialogue memory cap.
    # IRS context is never stored permanently; it is injected per run.
    MEMORY_MAX_MESSAGES: int = 12
    MEMORY_VISIBLE_MESSAGES: int = 6

    # ------------------------------------------------------------
    # Box 6: Observability / dashboard
    # ------------------------------------------------------------
    TRACE_PATH: str = str(REPO_ROOT / "logs" / "runs.jsonl")

    def ensure_runtime_dirs(self) -> None:
        """Create runtime directories needed by the agent and dashboard."""

        Path(self.TRACE_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(self.FAISS_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
        self.CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_runtime_dirs()