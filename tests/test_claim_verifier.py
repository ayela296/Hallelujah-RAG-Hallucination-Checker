from types import SimpleNamespace

from src.agents import verifier


def test_verify_claim_returns_not_found_without_calling_gemini(monkeypatch):
    def unexpected_client(api_key):
        raise AssertionError("Gemini should not be called without passages")

    monkeypatch.setattr(verifier, "create_client", unexpected_client)

    result = verifier.verify_claim("The claim has no evidence", [])

    assert result.label == "Not Found"
    assert result.justification
    assert result.evidence_quote is None


def test_verify_claim_uses_retrieved_passages(monkeypatch):
    class FakeModels:
        def generate_content(self, **kwargs):
            assert "The tower stands 330 m" in kwargs["contents"]
            return SimpleNamespace(
                text=(
                    '{"label":"Supported",'
                    '"justification":"Passage 1 gives the tower height.",'
                    '"evidence_quote":"The tower stands 330 m"}'
                )
            )

    class FakeClient:
        models = FakeModels()

    monkeypatch.setattr(verifier, "load_dotenv", lambda: None)
    monkeypatch.setattr(verifier, "create_client", lambda api_key: FakeClient())
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    result = verifier.verify_claim(
        "The tower is 330 m tall",
        [
            {
                "text": "The tower stands 330 m",
                "metadata": {"source": "facts.txt"},
            }
        ],
    )

    assert result.label == "Supported"
    assert result.evidence_quote == "The tower stands 330 m"
