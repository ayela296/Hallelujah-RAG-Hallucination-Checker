from types import SimpleNamespace

from src.ui.evidence_display import (
    NO_EVIDENCE_MESSAGE,
    build_evidence_view,
    format_evidence_block,
    to_display_claim,
    truncate_quote,
)

SUPPORTED = {
    "text": "The tower is 330 m tall",
    "verdict": "supported",
    "evidence": [{"quote": "the tower stands 330 m", "source": "Source 1", "relevance": "gives the height"}],
    "explanation": "",
}

CONTRADICTED = {
    "text": "The tower is 500 m tall",
    "verdict": "contradicted",
    "evidence": [{"quote": "the tower stands 330 m", "source": "Source 1", "relevance": "contradicts the height"}],
    "explanation": "Source says 330 m, not 500 m",
}

NOT_FOUND = {
    "text": "The tower has 9 floors",
    "verdict": "unverifiable",
    "evidence": [],
    "explanation": "",
}

PASSAGES = [
    {"text": "Pakistan has four provinces: Punjab, Sindh, Khyber Pakhtunkhwa and Balochistan.",
     "metadata": {"source": "brief.pdf"}},
    {"text": "Urdu is the national language.", "metadata": {"source": "other.pdf"}},
]


def _result(label, justification="because", quote=None):
    return SimpleNamespace(label=label, justification=justification, evidence_quote=quote)


# --- original tests ---------------------------------------------------------

def test_supported_shows_quote_and_source_name():
    view = build_evidence_view(SUPPORTED)
    assert view["type"] == "evidence"
    assert view["items"][0]["quote"] == "the tower stands 330 m"
    assert view["items"][0]["source_name"] == "Source 1"


def test_contradicted_shows_explanation():
    view = build_evidence_view(CONTRADICTED)
    assert view["items"][0]["quote"]
    assert view["explanation"] == "Source says 330 m, not 500 m"


def test_not_found_shows_exact_message():
    assert build_evidence_view(NOT_FOUND) == {"type": "none", "message": NO_EVIDENCE_MESSAGE}
    assert NO_EVIDENCE_MESSAGE in format_evidence_block(NOT_FOUND)


def test_object_claim_also_works():
    class Obj:
        text, verdict, evidence, explanation = "c", "supported", [], ""
    assert build_evidence_view(Obj())["type"] == "none"


def test_empty_evidence_item_does_not_crash():
    broken = {"text": "c", "verdict": "supported", "evidence": [{}], "explanation": ""}
    view = build_evidence_view(broken)
    assert view["items"][0]["source_name"] == "Source 1"


# --- new tests --------------------------------------------------------------

def test_pipeline_shaped_record_does_not_crash():
    record = {"claim_text": "Pakistan has five provinces.", "label": "Contradicted",
              "justification": "Passage 1 says four."}
    view = build_evidence_view(record)
    assert view["type"] == "none"
    assert "Contradicted" in format_evidence_block(record)


def test_adapter_supported_finds_source_of_quote():
    claim = to_display_claim(
        "Urdu is the national language.",
        _result("Supported", "Passage 2 states it.", "Urdu is the national language"),
        PASSAGES,
    )
    view = build_evidence_view(claim)
    assert view["items"][0]["source_name"] == "other.pdf"
    assert view["explanation"] == "Passage 2 states it."


def test_adapter_contradicted_keeps_quote_and_explanation():
    claim = to_display_claim(
        "Pakistan has five provinces.",
        _result("Contradicted", "Passage 1 says four.", "Pakistan has four provinces"),
        PASSAGES,
    )
    view = build_evidence_view(claim)
    assert view["items"][0]["quote"] == "Pakistan has four provinces"
    assert view["items"][0]["source_name"] == "brief.pdf"
    assert view["explanation"] == "Passage 1 says four."


def test_adapter_not_found_has_no_evidence():
    claim = to_display_claim("K2 is the highest mountain.", _result("Not Found", "Not covered."), PASSAGES)
    assert claim["evidence"] == []
    assert build_evidence_view(claim) == {"type": "none", "message": NO_EVIDENCE_MESSAGE}


def test_adapter_falls_back_to_top_passage_when_quote_missing():
    claim = to_display_claim("Pakistan has five provinces.", _result("Contradicted", "x", None), PASSAGES)
    view = build_evidence_view(claim)
    assert view["items"][0]["quote"] == PASSAGES[0]["text"]
    assert view["items"][0]["source_name"] == "brief.pdf"


def test_long_quote_is_truncated_with_marker():
    shortened = truncate_quote("a" * 500)
    assert shortened.endswith("...")
    assert len(shortened) <= 403
    assert truncate_quote("short") == "short"


def test_not_found_label_variants_display_the_same():
    for verdict in ("not_found", "nei", "unverifiable", "Not Found"):
        block = format_evidence_block({"text": "c", "verdict": verdict, "evidence": []})
        assert block.startswith("[Not Found]")


def test_unknown_verdict_shows_raw_string():
    block = format_evidence_block({"text": "c", "verdict": "weird", "evidence": []})
    assert block.startswith("[weird]")