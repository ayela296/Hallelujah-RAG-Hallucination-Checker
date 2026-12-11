import pytest

from src.agents import verifier
from src.agents.verifier import parse_verification_response, verify_claim

PASSAGES = [
    {
        "text": "Pakistan has four provinces: Punjab, Sindh, Khyber Pakhtunkhwa and Balochistan.",
        "metadata": {"source": "brief.pdf"},
    }
]


def test_contradicted_keeps_quote_found_in_passage():
    result = parse_verification_response(
        '{"label":"Contradicted","justification":"Passage 1 says four.",'
        '"evidence_quote":"Pakistan has four provinces"}',
        PASSAGES,
    )
    assert result.label == "Contradicted"
    assert result.evidence_quote == "Pakistan has four provinces"


def test_quote_not_in_passages_is_dropped():
    result = parse_verification_response(
        '{"label":"Supported","justification":"x",'
        '"evidence_quote":"Pakistan has nine provinces"}',
        PASSAGES,
    )
    assert result.label == "Supported"
    assert result.evidence_quote is None


def test_not_found_clears_quote():
    result = parse_verification_response(
        '{"label":"Not Found","justification":"No passage covers it.",'
        '"evidence_quote":"Pakistan has four provinces"}',
        PASSAGES,
    )
    assert result.label == "Not Found"
    assert result.evidence_quote is None


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "",
        "not json",
        '{"label":"Maybe","justification":"x"}',
        '{"label":"Supported","justification":""}',
    ],
)
def test_invalid_response_raises_value_error(bad):
    with pytest.raises(ValueError):
        parse_verification_response(bad, PASSAGES)


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.setattr(verifier, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API Key"):
        verify_claim("Some claim", PASSAGES)


def test_empty_claim_is_rejected():
    with pytest.raises(ValueError):
        verify_claim("   ", PASSAGES)