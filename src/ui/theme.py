"""TaxHarbor Streamlit theming. Black sidebar, orange accent."""
from __future__ import annotations

import string
from functools import lru_cache
from pathlib import Path

import streamlit as st


CSS_PATH = Path(__file__).resolve().parent / "assets" / "theme.css"


THEMES: dict[str, dict[str, str]] = {
    "Light": {
        "bg":              "#ffffff",
        "surface":         "#ffffff",
        "surface_2":       "#f7f7f8",
        "border":          "#e5e7eb",
        "text":            "#0a0a0a",
        "text_soft":       "#374151",
        "text_mute":       "#6b7280",
        "code_bg":         "#0a0a0a",
        "shadow":          "0 1px 2px rgba(0,0,0,0.04), 0 6px 18px -10px rgba(0,0,0,0.10)",
    },
    "Dark": {
        "bg":              "#0a0a0a",
        "surface":         "#141414",
        "surface_2":       "#1c1c1c",
        "border":          "#262626",
        "text":            "#f5f5f5",
        "text_soft":       "#d1d5db",
        "text_mute":       "#9ca3af",
        "code_bg":         "#000000",
        "shadow":          "0 1px 2px rgba(0,0,0,0.4), 0 8px 22px -12px rgba(0,0,0,0.6)",
    },
}

DEFAULT_THEME = "Light"


@lru_cache(maxsize=1)
def _load_css_template() -> str:
    if not CSS_PATH.exists():
        raise FileNotFoundError(f"Theme stylesheet missing at {CSS_PATH}.")
    return CSS_PATH.read_text(encoding="utf-8")


def _render_css(palette: dict[str, str]) -> str:
    template = string.Template(_load_css_template().replace("{{", "${").replace("}}", "}"))
    return template.safe_substitute(palette)


def get_theme(name: str | None = None) -> dict[str, str]:
    return THEMES[name or st.session_state.get("theme", DEFAULT_THEME)]


def apply_theme(name: str | None = None) -> dict[str, str]:
    palette = get_theme(name)
    st.markdown(f"<style>{_render_css(palette)}</style>", unsafe_allow_html=True)
    return palette
