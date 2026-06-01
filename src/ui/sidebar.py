"""Sidebar: brand, new chat, recent chats list, theme toggle, settings, user pill."""
from __future__ import annotations

import streamlit as st


def _new_chat() -> str:
    # If the current chat is already empty, just stay on it - no need to create a duplicate.
    chats = st.session_state.get("chats", {})
    active_id = st.session_state.get("active_chat_id")
    if active_id and active_id in chats and not chats[active_id].get("messages"):
        return active_id
    # Drop any older empty "New chat" entries so the recent list stays clean.
    for cid in list(chats.keys()):
        if cid != active_id and chats[cid].get("title") == "New chat" and not chats[cid].get("messages"):
            chats.pop(cid, None)
    cid = f"c{int(__import__('time').time() * 1000)}"
    st.session_state.chats[cid] = {"title": "New chat", "messages": []}
    st.session_state.active_chat_id = cid
    return cid


def render() -> None:
    if "chats" not in st.session_state:
        st.session_state.chats = {}
    if (
        "active_chat_id" not in st.session_state
        or st.session_state.active_chat_id not in st.session_state.chats
    ):
        _new_chat()

    with st.sidebar:
        busy = st.session_state.get("is_streaming", False)

        st.markdown(
            '<div class="brand">'
            '<div class="brand-name">TAXHARBOR</div>'
            '<div class="brand-sub">IRS-grounded · Llama 3.2:3B</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        if st.button(
            "＋  New chat",
            type="primary",
            use_container_width=True,
            key="new_chat_btn",
            disabled=busy,
        ):
            cid = _new_chat()
            st.toast("New chat started", icon="✨")
            st.rerun()

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.caption("Recent")

        active = st.session_state.active_chat_id
        for cid, chat in list(st.session_state.chats.items())[::-1]:
            wrapper_class = "active-chat" if cid == active else ""
            st.markdown(f'<div class="{wrapper_class}">', unsafe_allow_html=True)
            full_title = chat["title"] or "Untitled"
            label = full_title if len(full_title) <= 25 else full_title[:25].rstrip() + "..."
            if st.button(
                label,
                key=f"chat_{cid}",
                use_container_width=True,
                disabled=busy,
            ):
                st.session_state.active_chat_id = cid
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("---")

        busy = st.session_state.get("is_streaming", False)
        theme = st.radio(
            "Theme",
            options=["Light", "Dark"],
            index=0 if st.session_state.get("theme", "Light") == "Light" else 1,
            horizontal=True,
            label_visibility="collapsed",
            key="theme_radio",
            disabled=busy,
            help="Wait for the current answer to finish before switching themes." if busy else None,
        )
        if not busy and theme != st.session_state.get("theme"):
            st.session_state.theme = theme
            st.rerun()

        with st.expander("Settings"):
            from src.v3_0_settings import settings
            st.write(f"**Model:** `{settings.MODEL_NAME}`")
            st.write(f"**Embeddings:** `{settings.EMBEDDING_MODEL}`")
            st.write(f"**Top-K:** {settings.TOP_K}")
            st.write(f"**Max retries:** {settings.MAX_VALIDATION_RETRIES}")
            st.write(f"**Ollama:** `{settings.OLLAMA_BASE_URL}`")

        st.markdown(
            '<div class="user-pill">'
            '<div class="avatar">TH</div>'
            '<div>'
            '<div class="name">Filer</div>'
            '<div class="meta">Local session</div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
