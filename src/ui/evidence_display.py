"""SCRUM-39: build the evidence view shown under each classified claim."""

import html
import re

NO_EVIDENCE_MESSAGE = "No matching evidence found in the provided sources"
MAX_QUOTE_CHARS = 400

VERDICT_LABELS = {
    "supported": "Supported",
    "contradicted": "Contradicted",
    "unverifiable": "Not Found",
    "not_found": "Not Found",
    "not found": "Not Found",
    "nei": "Not Found",
}


def _as_dict(claim):
    """Normalise a claim (dict or object) to text / verdict / evidence / explanation.

    Accepts both the display field names (text, verdict, explanation) and the
    pipeline field names (claim_text, label, justification).
    """
    if isinstance(claim, dict):
        get = claim.get
    else:
        def get(name, default=None):
            return getattr(claim, name, default)

    return {
        "text": get("text") or get("claim_text") or "",
        "verdict": get("verdict") or get("label") or "",
        "evidence": get("evidence") or [],
        "explanation": get("explanation") or get("justification") or "",
    }


def _label_for(verdict) -> str:
    verdict = str(verdict or "")
    return VERDICT_LABELS.get(verdict.lower(), verdict)


def truncate_quote(text, limit: int = MAX_QUOTE_CHARS) -> str:
    """Shorten long passages and mark the cut with '...'."""
    text = str(text)
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def build_evidence_view(claim) -> dict:
    """What the UI shows under one claim."""
    c = _as_dict(claim)
    if not c["evidence"]:
        return {"type": "none", "message": NO_EVIDENCE_MESSAGE}

    items = []
    for i, ev in enumerate(c["evidence"], start=1):
        ev = ev if isinstance(ev, dict) else {
            "quote": getattr(ev, "quote", ""),
            "source": getattr(ev, "source", f"Source {i}"),
            "relevance": getattr(ev, "relevance", ""),
        }
        items.append({
            "quote": ev.get("quote", ""),
            "source_name": ev.get("source", f"Source {i}"),
            "relevance": ev.get("relevance", ""),
        })
    return {"type": "evidence", "items": items, "explanation": c["explanation"]}


def format_evidence_block(claim) -> str:
    """Plain-text rendering of one claim plus its evidence."""
    c = _as_dict(claim)
    label = _label_for(c["verdict"])
    lines = [f"[{label}] {c['text']}"]
    view = build_evidence_view(claim)
    if view["type"] == "none":
        lines.append(f"    {view['message']}")
    else:
        for item in view["items"]:
            lines.append(f'    "{item["quote"]}"')
            lines.append(f"    Source: {item['source_name']}")
        if view["explanation"]:
            lines.append(f"    Why: {view['explanation']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Adapter: verifier output + retrieved passages -> the dict shown by this module
# ---------------------------------------------------------------------------

def _passage_source(passage) -> str:
    metadata = passage.get("metadata") or {}
    return str(passage.get("source") or metadata.get("source") or "unknown")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def to_display_claim(claim_text, result, passages) -> dict:
    """Turn a VerificationResult and its retrieved passages into a displayable claim.

    result:   object with .label, .justification and .evidence_quote
    passages: list of dicts with "text" and "source" or "metadata": {"source": ...}
    """
    label = getattr(result, "label", "")
    explanation = getattr(result, "justification", "")
    quote = getattr(result, "evidence_quote", None)
    passages = [p for p in (passages or []) if isinstance(p, dict) and p.get("text")]

    evidence = []
    if _label_for(label) != "Not Found":
        if quote:
            needle = _normalize(quote)
            source = next(
                (_passage_source(p) for p in passages if needle in _normalize(p["text"])),
                "unknown",
            )
            evidence.append({"quote": quote, "source": source})
        elif passages:
            # The verifier dropped its quote, so show the top retrieved passage instead.
            top = passages[0]
            evidence.append({"quote": top["text"], "source": _passage_source(top)})

    return {
        "text": claim_text,
        "verdict": label,
        "evidence": evidence,
        "explanation": explanation,
    }


# ---------------------------------------------------------------------------
# Streamlit rendering
# ---------------------------------------------------------------------------

def show_evidence(claim) -> None:
    """Render one claim's verdict label and its evidence in the Streamlit UI."""
    import streamlit as st

    c = _as_dict(claim)
    label = _label_for(c["verdict"]) or "Pending"
    view = build_evidence_view(claim)

    color = {
        "Supported": "#2e7d32",
        "Contradicted": "#c62828",
        "Not Found": "#757575",
    }.get(label, "#1565c0")
    st.markdown(
        f'<span style="background:{color};color:white;padding:2px 10px;'
        f'border-radius:12px;font-size:14px">{html.escape(label)}</span>',
        unsafe_allow_html=True,
    )

    if view["type"] == "none":
        st.info(view["message"])
        if c["explanation"]:
            st.caption(f"Why: {c['explanation']}")
        return

    for item in view["items"]:
        st.text(f'"{truncate_quote(item["quote"])}"')
        st.caption(f"Source: {item['source_name']}")
    if view["explanation"]:
        st.markdown(f"**Why:** {view['explanation']}")