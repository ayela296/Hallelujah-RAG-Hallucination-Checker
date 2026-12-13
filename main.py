import logging
import shutil

import streamlit as st

from src.agents.verifier import verify_claims
from src.rag.chunking import chunk_documents
from src.rag.claims import extract_and_store_claims
from src.rag.embeddings import GeminiEmbedder
from src.rag.vector_store import FaissVectorStore
from src.ui.answer_input import render_answer_input
from src.ui.evidence_display import to_display_claim
from src.ui.report import render_report
from src.ui.source_input import render_source_input
from src.utils.errors import friendly_error

logger = logging.getLogger(__name__)

TOP_K = 3

# 1. Page configuration
st.set_page_config(
    page_title="Hallelujah - RAG Hallucination Checker",
    page_icon="🔍",
    layout="wide",
)

st.title("Hallelujah: RAG Hallucination Checker")
st.markdown(
    "Paste an AI-generated answer, add your trusted sources, and click **Check answer** "
    "to see which statements are supported, contradicted, or not found in your sources."
)
st.divider()


def run_check(answer: str, documents: list[dict]):
    """Run the whole pipeline. Returns (results, error_message); never raises."""
    with st.status("Checking your answer...", expanded=True) as status:
        try:
            st.write("- Splitting sources into passages...")
            chunks = chunk_documents(documents, chunk_size=60, overlap=10)
            st.session_state["source_chunks"] = chunks

            st.write(f"- Building the search index ({len(chunks)} passages)...")
            shutil.rmtree("vector_db", ignore_errors=True)
            store = FaissVectorStore()
            embedder = GeminiEmbedder()
            store.add_chunks(chunks, embedder)

            st.write("- Extracting claims from the answer...")
            claims = extract_and_store_claims(answer, st.session_state)
            if not claims:
                status.update(label="No factual claims found", state="complete")
                return [], None

            st.write(f"- Found {len(claims)} claim(s). Finding evidence for each one...")
            claim_passages = []
            for claim in claims:
                passages = store.search(claim["claim_text"], embedder, top_k=TOP_K)
                claim_passages.append(
                    [
                        {
                            "text": p["text"],
                            "source": p["metadata"].get("source", "unknown"),
                            "score": p["score"],
                        }
                        for p in passages
                    ]
                )

            st.write("- Verifying all claims against the evidence...")
            verdicts = verify_claims([c["claim_text"] for c in claims], claim_passages)

            results = []
            for claim, flat, verdict in zip(claims, claim_passages, verdicts):
                error_message, display = None, None
                if verdict is None:
                    claim["status"] = "error"
                    error_message = (
                        "No verdict was returned for this claim. Please click Check answer again."
                    )
                else:
                    claim["status"] = verdict.label
                    display = to_display_claim(claim["claim_text"], verdict, flat)
                results.append(
                    {
                        "claim_text": claim["claim_text"],
                        "passages": flat,
                        "display": display,
                        "error": error_message,
                    }
                )

            status.update(label="Check complete", state="complete", expanded=False)
            return results, None

        except Exception as error:  # noqa: BLE001 - show a friendly message, never a stack trace
            logger.exception("Check failed")
            status.update(label="The check could not be completed", state="error")
            return None, friendly_error(error)


# 2. Input panel: answer (left) and sources (right)
col_answer, col_sources = st.columns([1, 1], gap="large")
with col_answer:
    submitted_answer = render_answer_input()
with col_sources:
    source_documents = render_source_input()

st.divider()

# 3. Check button -> validation -> pipeline -> results on the same page
if st.button("Check answer", type="primary", use_container_width=True):
    st.session_state.pop("report", None)

    missing = []
    if not submitted_answer:
        missing.append("an AI-generated answer")
    if not source_documents:
        missing.append("at least one valid source document (upload a .txt/.pdf file or paste text)")

    if missing:
        st.error("Please add " + " and ".join(missing) + " before checking.")
    else:
        results, error = run_check(submitted_answer, source_documents)
        if error:
            st.error(error)
        elif not results:
            st.warning(
                "No factual claims were found in the answer. "
                "Try an answer that states specific facts."
            )
        else:
            st.session_state["report"] = {"answer": submitted_answer, "results": results}

report = st.session_state.get("report")
if report:
    render_report(report["answer"], report["results"])