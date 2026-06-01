"""Single-page Cortex-style chat view. Streaming, no memory, no stop button."""
from __future__ import annotations

import html

import streamlit as st


SUGGESTIONS = [
    ("F-1, no U.S. income", "Do I need to file anything for 2025 if I had no U.S. income?"),
    ("W-2 + 1042-S", "I'm an F-1 TA who got a W-2 and a 1042-S. Which form do I file?"),
    ("OPT with 1099", "I'm on OPT in year 4 and got a 1099-NEC. Am I still a nonresident?"),
]


def _as_plain_html(text: str) -> str:
    """HTML-escape message text and wrap it so it renders as plain text.

    We only HTML-escape the *content* of a chat bubble; the chat_message
    container, theme CSS, and surrounding markdown still flow through
    Streamlit normally. This sidesteps the markdown parser entirely for
    message bodies, so '$', '(', '*', '#', etc. all render verbatim.
    """

    if not text:
        return ""
    escaped = html.escape(text, quote=False).replace("\n", "<br>")
    # Defeat KaTeX which scans HTML inside st.markdown for $...$ pairs.
    escaped = escaped.replace("$", "&#36;")
    return f'<div class="msg-plain">{escaped}</div>'


def _render_message(role: str, text: str) -> None:
    with st.chat_message(role):
        st.markdown(_as_plain_html(text), unsafe_allow_html=True)


def _stream_message(role: str, generator) -> str:
    """Render an incoming token stream as plain HTML with batched updates.

    We buffer chunks and only re-paint the slot every ~8 chunks. Painting on
    every single token is O(n^2) in total HTML size since we re-emit the full
    accumulated string each time; batching keeps the UI snappy without making
    streaming feel chunky.
    """

    buffer: list[str] = []
    pending = 0
    BATCH = 8
    with st.chat_message(role):
        slot = st.empty()
        for chunk in generator:
            if not isinstance(chunk, str):
                continue
            buffer.append(chunk)
            pending += 1
            if pending >= BATCH:
                slot.markdown(_as_plain_html("".join(buffer)), unsafe_allow_html=True)
                pending = 0
        # Final paint flushes the tail.
        slot.markdown(_as_plain_html("".join(buffer)), unsafe_allow_html=True)
    return "".join(buffer)


def _active_chat() -> dict:
    return st.session_state.chats[st.session_state.active_chat_id]


def _set_chat_title(question: str) -> None:
    chat = _active_chat()
    if chat["title"] == "New chat":
        chat["title"] = question.strip().split("\n")[0][:40] or "New chat"


def render(get_agent) -> None:
    chat = _active_chat()
    is_streaming = st.session_state.get("is_streaming", False)
    pending_input = st.session_state.get("__pending_input")

    st.markdown(
        '<div class="title-row">'
        '<div class="title-block">'
        '<h1>TaxHarbor</h1>'
        '<div class="subtitle">IRS-grounded federal tax assistant for immigrants and Americans. 2025 sources.</div>'
        '</div>'
        '<span class="online-badge"><span class="dot"></span>Online</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    if not chat["messages"] and not pending_input:
        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
        st.markdown("##### Try one of these")
        with st.container(key="suggestion_chips"):
            for title, prompt in SUGGESTIONS:
                if st.button(
                    f"{title}  -  {prompt}",
                    key=f"sug_{title}",
                    use_container_width=True,
                    disabled=is_streaming,
                ):
                    if not is_streaming:
                        st.session_state["__pending_input"] = prompt
                        st.rerun()

    # Render past messages.
    for msg in chat["messages"]:
        _render_message(msg["role"], msg["content"])

    # Stage 2: streaming flag is set and we have input - actually stream.
    if is_streaming and pending_input:
        _render_message("user", pending_input)
        agent = get_agent()
        try:
            answer = _stream_message("assistant", agent.run_stream(pending_input))
        except Exception as exc:
            answer = f"Error: {exc}"
            _render_message("assistant", answer)
        chat["messages"].append({"role": "user", "content": pending_input})
        chat["messages"].append({"role": "assistant", "content": answer})
        st.session_state["is_streaming"] = False
        st.session_state.pop("__pending_input", None)
        st.rerun()
        return

    # Stage 1: input just submitted - record, lock UI, rerun so buttons render disabled.
    if pending_input and not is_streaming:
        _set_chat_title(pending_input)
        st.session_state["is_streaming"] = True
        st.rerun()
        return

    # Normal input box (disabled while streaming).
    user_input = st.chat_input(
        "Ask a federal tax question...",
        disabled=is_streaming,
    )
    if user_input and not is_streaming:
        st.session_state["__pending_input"] = user_input
        st.rerun()

