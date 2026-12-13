"""Claim-by-claim verification report: summary counts, annotated answer, claim list."""
from __future__ import annotations

import html
import re

LABEL_STYLE = {
    "Supported": {"color": "#2e7d32", "bg": "#c8e6c9", "icon": "🟢"},
    "Contradicted": {"color": "#c62828", "bg": "#ffcdd2", "icon": "🔴"},
    "Not Found": {"color": "#757575", "bg": "#e0e0e0", "icon": "⚪"},
}
ERROR_STYLE = {"color": "#b26a00", "bg": "#ffe0b2", "icon": "🟠"}
LABELS = tuple(LABEL_STYLE)
SEVERITY = {"Contradicted": 3, "Not Found": 2, "Supported": 1}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "has", "have", "had",
    "of", "in", "on", "at", "to", "for", "and", "or", "its", "it", "by", "as", "with",
    "that", "this", "which", "from",
}


def _label(item: dict) -> str | None:
    display = item.get("display")
    return display["verdict"] if display else None


def count_verdicts(results: list[dict]) -> dict[str, int]:
    """Count claims per verdict; claims that failed to verify are counted as Error."""
    counts = {label: 0 for label in LABELS}
    counts["Error"] = 0
    for item in results:
        label = _label(item)
        if label in counts:
            counts[label] += 1
        else:
            counts["Error"] += 1
    return counts


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9][a-z0-9'-]*", text.lower())) - STOPWORDS


def _split_sentences(text: str) -> list[tuple[str, str]]:
    """Split into (sentence, trailing whitespace) pairs, keeping the original spacing."""
    parts = re.split(r"(?<=[.!?])(\s+)", text)
    pairs = []
    for index in range(0, len(parts), 2):
        sentence = parts[index]
        spacing = parts[index + 1] if index + 1 < len(parts) else ""
        if sentence or spacing:
            pairs.append((sentence, spacing))
    return pairs


def annotate_answer(answer: str, results: list[dict], threshold: float = 0.6) -> list[dict]:
    """Colour each answer sentence by the verdict of the claims it contains.

    Each claim is matched to the answer sentence that shares the most of its
    content words (claims are rewritten by the extractor, so exact text
    matching is not reliable). If a sentence holds several claims, the worst
    verdict wins (Contradicted > Not Found > Supported).
    Returns segments: {"text", "spacing", "label", "claims"}.
    """
    pairs = _split_sentences(answer)
    sentence_tokens = [_tokens(sentence) for sentence, _ in pairs]
    segments = [
        {"text": s, "spacing": sp, "label": None, "claims": []} for s, sp in pairs
    ]

    for item in results:
        label = _label(item)
        claim_tokens = _tokens(item["claim_text"])
        if label not in SEVERITY or not claim_tokens:
            continue
        scores = [len(claim_tokens & tokens) / len(claim_tokens) for tokens in sentence_tokens]
        if not scores or max(scores) < threshold:
            continue
        segment = segments[scores.index(max(scores))]
        segment["claims"].append(f"{label}: {item['claim_text']}")
        if segment["label"] is None or SEVERITY[label] > SEVERITY[segment["label"]]:
            segment["label"] = label
    return segments


def annotated_answer_html(answer: str, results: list[dict]) -> str:
    chunks = []
    for segment in annotate_answer(answer, results):
        text = html.escape(segment["text"])
        if segment["label"]:
            style = LABEL_STYLE[segment["label"]]
            tooltip = html.escape("\n".join(segment["claims"]), quote=True)
            text = (
                f'<mark title="{tooltip}" style="background:{style["bg"]};color:#111;'
                f'padding:2px 4px;border-radius:4px">{text}</mark>'
            )
        chunks.append(text + html.escape(segment["spacing"]))
    return (
        '<div style="line-height:2;white-space:pre-wrap;padding:12px;'
        'border:1px solid #8884;border-radius:8px">' + "".join(chunks) + "</div>"
    )


def _legend_html() -> str:
    chips = "".join(
        f'<span style="background:{s["bg"]};color:#111;padding:2px 10px;border-radius:12px;'
        f'margin-right:8px;font-size:13px">{label}</span>'
        for label, s in LABEL_STYLE.items()
    )
    return f"<div style='margin-bottom:8px'>{chips}</div>"


# ---------------------------------------------------------------------------
# Streamlit rendering
# ---------------------------------------------------------------------------

def render_summary(results: list[dict]) -> None:
    import streamlit as st

    counts = count_verdicts(results)
    entries = [(label, LABEL_STYLE[label]) for label in LABELS]
    if counts["Error"]:
        entries.append(("Error", ERROR_STYLE))

    for column, (label, style) in zip(st.columns(len(entries)), entries):
        column.markdown(
            f'<div style="background:{style["color"]};color:white;padding:12px;'
            f'border-radius:8px;text-align:center">'
            f'<div style="font-size:30px;font-weight:700">{counts[label]}</div>'
            f"<div>{label}</div></div>",
            unsafe_allow_html=True,
        )


def render_report(answer: str, results: list[dict]) -> None:
    import streamlit as st

    from src.ui.evidence_display import show_evidence

    st.subheader("Verification Report")
    st.write(f"**{len(results)}** claim(s) checked.")
    render_summary(results)

    st.markdown("#### Original answer, annotated")
    st.markdown(_legend_html(), unsafe_allow_html=True)
    st.markdown(annotated_answer_html(answer, results), unsafe_allow_html=True)

    st.markdown("#### Claim-by-claim breakdown")
    for number, item in enumerate(results, start=1):
        label = _label(item)
        icon = LABEL_STYLE[label]["icon"] if label in LABEL_STYLE else ERROR_STYLE["icon"]
        with st.expander(f"{icon} Claim {number}: {item['claim_text']}", expanded=True):
            if item["error"]:
                st.warning(f"This claim could not be verified. {item['error']}")
            else:
                show_evidence(item["display"])

            if item["passages"]:
                with st.expander("Retrieved passages"):
                    for passage in item["passages"]:
                        st.caption(
                            f"Source: {passage['source']} | similarity: {passage['score']:.3f}"
                        )
                        text = passage["text"]
                        st.write(text[:400] + ("..." if len(text) > 400 else ""))