from src.agents import verifier


def test_verify_claim_returns_not_found_without_calling_gemini(monkeypatch):
    def unexpected_client(api_key):
        raise AssertionError("Gemini should not be called without passages")

    monkeypatch.setattr(verifier, "create_client", unexpected_client)

    result = verifier.verify_claim("The claim has no evidence", [])

    assert result.label == "Not Found"
    assert result.justification
    assert result.evidence_quote is None
