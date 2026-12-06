"""SCRUM-39: build the evidence view shown under each classified claim."""

NO_EVIDENCE_MESSAGE = "No matching evidence found in the provided sources"

VERDICT_LABELS = {
    "supported": "Supported",
    "contradicted": "Contradicted",
    "unverifiable": "Not Found",
    "not_found": "Not Found",
    "nei": "Not Found",
}

NOT_FOUND_VERDICTS = {"unverifiable", "not_found", "nei"}


def _as_dict(claim):
    """Accept the repo's claim dicts (claim_text/status/justification), simple dicts, or objects."""
    if isinstance(claim, dict):
        return {
            "text": claim.get("text", claim.get("claim_text", "")),
            "verdict": claim.get("verdict", claim.get("status", "")),
            "evidence": claim.get("evidence") or [],
            "explanation": claim.get("explanation", claim.get("justification", "")),
        }
    return {
        "text": getattr(claim, "text", getattr(claim, "claim_text", "")),
        "verdict": getattr(claim, "verdict", getattr(claim, "status", "")),
        "evidence": getattr(claim, "evidence", []) or [],
        "explanation": getattr(claim, "explanation", getattr(claim, "justification", "")),
    }


def build_evidence_view(claim) -> dict:
    """What the UI shows under one claim."""
    c = _as_dict(claim)
    if not c["evidence"] or str(c["verdict"]).lower() in NOT_FOUND_VERDICTS:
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
    label = VERDICT_LABELS.get(str(c["verdict"]).lower(), str(c["verdict"]))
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


def show_evidence(claim) -> None:
    """Render one claim's verdict label and its evidence in the Streamlit UI."""
    import streamlit as st

    c = _as_dict(claim)
    label = VERDICT_LABELS.get(str(c["verdict"]).lower(), str(c["verdict"]) or "Pending")
    view = build_evidence_view(claim)

    color = {"Supported": "#2e7d32", "Contradicted": "#c62828", "Not Found": "#757575"}.get(label, "#1565c0")
    st.markdown(
        f'<span style="background:{color};color:white;padding:2px 10px;'
        f'border-radius:12px;font-size:14px">{label}</span>',
        unsafe_allow_html=True,
    )

    if view["type"] == "none":
        st.info(view["message"])
        return

    for item in view["items"]:
        quote = str(item["quote"])[:400]
        st.markdown(f'> "{quote}"')
        st.caption(f"Source: {item['source_name']}")
    if view["explanation"]:
        st.markdown(f"**Why:** {view['explanation']}")