import logging
import shutil

import streamlit as st
from google.genai.errors import APIError

from src.agents.verifier import verify_claim
from src.rag.chunking import chunk_documents
from src.rag.claims import extract_and_store_claims
from src.rag.embeddings import GeminiEmbedder
from src.rag.vector_store import FaissVectorStore
from src.ui.answer_input import render_answer_input
from src.ui.evidence_display import show_evidence, to_display_claim
from src.ui.source_input import render_source_input, validate_sources

logger = logging.getLogger(__name__)

TOP_K = 3

# 1. Page Configuration
st.set_page_config(
    page_title="Hallelujah - RAG Hallucination Checker",
    page_icon="🔍",
    layout="wide",
)

st.title("Hallelujah: RAG Hallucination Checker")
st.markdown(
    "Verify the factual accuracy of AI-generated responses against trusted source evidence."
)
st.divider()

# 2. Main Layout (Two-column interface)
col_answer, col_sources = st.columns([1, 1], gap="large")

# Left Column: AI Answer Input (SCRUM-34)
with col_answer:
    submitted_answer = render_answer_input()

# Right Column: Source Documents Input (SCRUM-35)
with col_sources:
    source_documents = render_source_input()

st.divider()

# 3. Overall Verification Trigger
if st.button("Run Hallucination Verification", type="primary", use_container_width=True):
    # Validate AI Answer Input
    if not submitted_answer:
        st.error("Please enter an AI-generated answer to check.")
        st.stop()

    # Validate Source Documents
    if not validate_sources():
        st.stop()

    source_chunks = chunk_documents(source_documents, chunk_size=60, overlap=10)
    st.session_state["source_chunks"] = source_chunks
    st.session_state.pop("verification_results", None)  # new run -> clear old results

    st.success(
        f"Ready for Claim Extraction! Processing 1 AI Answer "
        f"({len(submitted_answer):,} chars) against {len(source_documents)} source document(s) "
        f"split into {len(source_chunks)} passage(s)."
    )

# 4. Semantic Search Index (SCRUM-37)
if st.session_state.get("source_chunks"):
    st.subheader("Semantic Search Index")
    if st.button("Build / update semantic search index"):
        try:
            shutil.rmtree("vector_db", ignore_errors=True)
            vector_store = FaissVectorStore()
            indexed_count = vector_store.add_chunks(
                st.session_state["source_chunks"], GeminiEmbedder()
            )
            st.success(
                f"Embedded and stored {indexed_count} new chunk(s); "
                f"the index now contains {vector_store.count} vector(s)."
            )
        except (APIError, OSError, RuntimeError, ValueError) as error:
            logger.exception("Could not build the semantic search index")
            st.error(f"Could not build the semantic search index: {error}")


def run_pipeline(answer: str) -> list[dict]:
    """Extract claims, retrieve evidence for each, and verify each claim (SCRUM-36/37/38)."""
    with st.spinner("Extracting claims..."):
        claims = extract_and_store_claims(answer, st.session_state)

    if not claims:
        return []

    store = FaissVectorStore()
    embedder = GeminiEmbedder()
    results: list[dict] = []

    progress = st.progress(0.0, text="Verifying claims...")
    for number, claim in enumerate(claims, start=1):
        passages = store.search(claim["claim_text"], embedder, top_k=TOP_K)
        flat_passages = [
            {
                "text": p["text"],
                "source": p["metadata"].get("source", "unknown"),
                "score": p["score"],
            }
            for p in passages
        ]

        error_message = None
        try:
            verdict = verify_claim(claim["claim_text"], flat_passages)
            claim["status"] = verdict.label
            display = to_display_claim(claim["claim_text"], verdict, flat_passages)
        except (APIError, OSError, RuntimeError, ValueError, TypeError) as error:
            # One failed claim should not abort the rest of the run.
            logger.exception("Verification failed for claim %s", claim["claim_id"])
            claim["status"] = "error"
            error_message = str(error)
            display = None

        results.append(
            {
                "claim_text": claim["claim_text"],
                "passages": flat_passages,
                "display": display,
                "error": error_message,
            }
        )
        progress.progress(number / len(claims), text=f"Verified {number}/{len(claims)} claims")

    progress.empty()
    return results


def render_results(results: list[dict]) -> None:
    labels = [r["display"]["verdict"] for r in results if r["display"]]
    errors = sum(1 for r in results if r["error"])

    st.write(f"Found **{len(results)}** claim(s).")
    col_s, col_c, col_n, col_e = st.columns(4)
    col_s.metric("Supported", labels.count("Supported"))
    col_c.metric("Contradicted", labels.count("Contradicted"))
    col_n.metric("Not Found", labels.count("Not Found"))
    col_e.metric("Errors", errors)

    for number, item in enumerate(results, start=1):
        with st.expander(f"Claim {number}: {item['claim_text']}", expanded=True):
            if item["error"]:
                st.error(f"Could not verify this claim: {item['error']}")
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


# 5. Claim Extraction + Evidence Retrieval + Verification (SCRUM-36 / 37 / 38)
if st.session_state.get("source_chunks") and submitted_answer:
    st.subheader("Claims, Evidence and Verdicts")
    if st.button("Extract claims, find evidence and verify"):
        try:
            if FaissVectorStore().count == 0:
                st.warning(
                    "The semantic search index is empty. "
                    "Click 'Build / update semantic search index' first."
                )
            else:
                results = run_pipeline(submitted_answer)
                if not results:
                    st.warning("No factual claims were found in the answer.")
                st.session_state["verification_results"] = results
        except (APIError, OSError, RuntimeError, ValueError, TypeError) as error:
            logger.exception("Claim extraction or retrieval failed")
            st.error(f"Could not complete claim extraction or retrieval: {error}")

    if st.session_state.get("verification_results"):
        render_results(st.session_state["verification_results"])