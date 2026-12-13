from __future__ import annotations
import streamlit as st
MAX_ANSWER_LENGTH = 5000


def render_answer_input(max_length: int = MAX_ANSWER_LENGTH) -> str:
    """Render the answer box and return the trimmed text ("" when empty).

    There is no separate submit button: the single "Check answer" button in
    main.py validates and uses this text.
    """
    st.subheader("1. AI-Generated Answer")
    answer_text = st.text_area(
        label="Paste the AI-generated answer you want to check:",
        placeholder="Paste response text here...",
        height=220,
        max_chars=max_length,
        key="answer_text",
        help=f"Maximum allowed length: {max_length:,} characters.",
    )
    st.caption(f"Character count: {len(answer_text):,} / {max_length:,}")
    return answer_text.strip()