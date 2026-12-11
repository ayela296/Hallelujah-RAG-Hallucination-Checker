import pytest

from src.rag.claims import extract_and_store_claims


def test_extraction_failure_preserves_existing_claims():
    existing_claims = [{"claim_id": "claim-1", "claim_text": "Existing claim"}]
    state = {
        "claims": existing_claims,
        "claims_source_answer": "Previous answer",
    }

    def failed_extractor(answer_text):
        raise RuntimeError("AI service unavailable")

    with pytest.raises(RuntimeError, match="AI service unavailable"):
        extract_and_store_claims("New answer", state, failed_extractor)

    assert state["claims"] is existing_claims
    assert state["claims_source_answer"] == "Previous answer"
