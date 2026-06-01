"""TaxHarbor Streamlit entry point. Single chat view."""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

# Suppress noisy HF / transformers logging before those modules import.
# We do not use vision models, so transformers warnings about torchvision
# are irrelevant.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import logging  # noqa: E402

for _name in ("transformers", "transformers.utils", "transformers.modeling_utils"):
    logging.getLogger(_name).setLevel(logging.ERROR)

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Install tqdm hook BEFORE the agent / its deps are imported
from src.ui import progress as _progress  # noqa: E402
_progress.install_tqdm_hook()

import requests  # noqa: E402

from src.ui import chat, sidebar  # noqa: E402
from src.ui.theme import DEFAULT_THEME, apply_theme  # noqa: E402
from src.v3_0_chat_agent import ChatAgent  # noqa: E402
from src.v3_0_settings import settings  # noqa: E402


st.set_page_config(
    page_title="TaxHarbor",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_agent() -> ChatAgent:
    return ChatAgent()


def _splash(pct: float | None, stage: str, sub: str, elapsed: float | None = None) -> None:
    """Render the warmup splash card.

    Determinate mode (pct is set) shows a real progress bar driven by tqdm,
    used on the first-time embedder download. Indeterminate mode shows an
    animated bar plus an elapsed-time readout when no progress signal is
    available (e.g. warm-cache LLM load).
    """
    if pct is not None:
        pct_html = f'<div class="splash-pct">{pct:0.0f}%</div>'
        bar_inner = (
            f'<div class="splash-bar-fill" '
            f'style="width:{max(0, min(100, pct)):.1f}%"></div>'
        )
    else:
        elapsed_label = f"{elapsed:0.1f}s" if elapsed is not None else ""
        pct_html = f'<div class="splash-pct">{elapsed_label}</div>' if elapsed_label else ""
        bar_inner = (
            '<div class="splash-bar-fill" '
            'style="width:35%; animation: splash-indeterminate 1.4s ease-in-out infinite;"></div>'
        )
    st.markdown(
        f"""
        <style>
          @keyframes splash-indeterminate {{
            0%   {{ transform: translateX(-120%); }}
            100% {{ transform: translateX(320%); }}
          }}
        </style>
        <div class="splash">
          <div class="splash-card">
            <div class="splash-mark">TAX<span>HARBOR</span></div>
            <div class="splash-bar">{bar_inner}</div>
            {pct_html}
            <div class="splash-text">{stage}</div>
            <div class="splash-sub">{sub}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _embedder_is_cached() -> bool:
    """True if the bge embedder weights are already cached on disk.

    HuggingFace caches under ~/.cache/huggingface/hub/models--<org>--<name>.
    When the directory exists, no download will fire and the splash should
    use the indeterminate path.
    """
    try:
        model_id = settings.EMBEDDING_MODEL.replace("/", "--")
        cache_root = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
        candidate = Path(cache_root) / "hub" / f"models--{model_id}"
        return candidate.exists()
    except Exception:  # noqa: BLE001
        return False


def _warmup_ollama() -> None:
    """Pre-load the LLM into RAM during the splash.

    One /api/generate call with num_predict=1 mmaps the weights, allocates
    the KV cache, and warms the prompt-eval path. keep_alive is pinned to
    30 minutes so the model stays resident across user idle periods. Errors
    are swallowed; the first real user message surfaces them normally.
    """
    try:
        requests.post(
            f"{settings.OLLAMA_BASE_URL}/api/generate",
            json={
                "model": settings.MODEL_NAME,
                "prompt": "ok",
                "stream": False,
                "keep_alive": "30m",
                "options": {"num_predict": 1, "temperature": 0.0},
            },
            timeout=300,
        )
    except Exception:  # noqa: BLE001
        pass


def _warm_agent_with_splash() -> None:
    """Build the agent and warm Ollama in parallel behind a splash card.

    First launch (embedder not yet cached) shows a determinate progress bar
    driven by tqdm download events. Warm launch shows an indeterminate bar
    plus elapsed seconds so the user sees the app is working, not frozen.
    """
    placeholder = st.empty()
    holder: dict = {}

    first_launch = not _embedder_is_cached()

    def build_agent():
        try:
            get_agent()
            holder["agent_ok"] = True
        except Exception as exc:  # noqa: BLE001
            holder["error"] = str(exc)

    def warm_llm():
        _warmup_ollama()
        holder["llm_ok"] = True

    agent_thread = threading.Thread(target=build_agent, daemon=True)
    llm_thread = threading.Thread(target=warm_llm, daemon=True)
    agent_thread.start()
    llm_thread.start()

    started_at = time.time()

    while agent_thread.is_alive() or llm_thread.is_alive():
        snap = _progress.snapshot()
        total = snap["total"]
        current = snap["current"]
        elapsed = time.time() - started_at

        # Only treat tqdm as a real progress signal on a true first launch.
        # On a warm cache, tqdm bars come from local file loading that
        # completes nearly instantly and would otherwise render as a stuck
        # 0% bar.
        if first_launch and total and current > 0:
            pct: float | None = current / total * 100
            stage = snap["stage"] or "Downloading embedding model..."
            sub = "First-time setup. Future launches will be instant."
        else:
            pct = None
            if agent_thread.is_alive() and llm_thread.is_alive():
                stage = "Warming retrieval engine and local LLM..."
                sub = "One-time cost per app launch."
            elif llm_thread.is_alive():
                stage = "Loading llama3.2:3b into memory..."
                sub = "One-time cost per app launch."
            elif agent_thread.is_alive():
                stage = "Building retrieval engine..."
                sub = "Almost there."
            else:
                stage = "Finishing up..."
                sub = ""

        with placeholder.container():
            _splash(pct, stage, sub, elapsed=elapsed if pct is None else None)
        time.sleep(0.1)

    agent_thread.join()
    llm_thread.join()
    placeholder.empty()
    if "error" in holder:
        st.error(f"Failed to initialize agent: {holder['error']}")
        st.stop()


def main() -> None:
    if "theme" not in st.session_state:
        st.session_state.theme = DEFAULT_THEME
    apply_theme()

    if "agent_ready" not in st.session_state:
        _warm_agent_with_splash()
        st.session_state["agent_ready"] = True
        st.rerun()

    sidebar.render()
    chat.render(get_agent)


if __name__ == "__main__":
    main()
