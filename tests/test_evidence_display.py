from src.ui.evidence_display import (
    build_evidence_view, format_evidence_block, NO_EVIDENCE_MESSAGE,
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


def test_repo_claim_shape_with_justification():
    claim = {
        "claim_text": "Tower is 330 m",
        "status": "supported",
        "evidence": [{"quote": "stands 330 m", "source": "Eiffel facts"}],
        "justification": "matches the source passage",
    }
    view = build_evidence_view(claim)
    assert view["items"][0]["source_name"] == "Eiffel facts"
    assert view["explanation"] == "matches the source passage"


def test_not_found_verdict_wins_even_with_stray_evidence():
    claim = {
        "claim_text": "Tower has 9 floors",
        "status": "unverifiable",
        "evidence": [{"quote": "an unrelated passage", "source": "Eiffel facts"}],
        "justification": "",
    }
    assert build_evidence_view(claim) == {"type": "none", "message": NO_EVIDENCE_MESSAGE}