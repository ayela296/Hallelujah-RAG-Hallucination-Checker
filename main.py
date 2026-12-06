import streamlit as st
import logging
import shutil
from google.genai.errors import APIError
from src.ui.answer_input import render_answer_input
from src.ui.evidence_display import show_evidence
from src.ui.source_input import render_source_input, validate_sources
from src.rag.chunking import chunk_documents
from src.rag.embeddings import GeminiEmbedder
from src.rag.vector_store import FaissVectorStore
from src.rag.claims import extract_and_store_claims

logger = logging.getLogger(__name__)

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

# 5. Claim Extraction + Evidence Retrieval (SCRUM-36 + SCRUM-37)
if st.session_state.get("source_chunks") and submitted_answer:
    st.subheader("Claims and Retrieved Evidence")
    if st.button("Extract claims and find evidence"):
        try:
            with st.spinner("Extracting claims..."):
                claims = extract_and_store_claims(submitted_answer, st.session_state)

            if not claims:
                st.warning("No factual claims were found in the answer.")
            else:
                store = FaissVectorStore()
                embedder = GeminiEmbedder()
                st.write(f"Found **{len(claims)}** claim(s).")

                for number, claim in enumerate(claims, start=1):
                    with st.expander(f"Claim {number}: {claim['claim_text']}", expanded=True):
                        results = store.search(claim["claim_text"], embedder, top_k=3)
                        if not results:
                            st.info("No matching evidence found in the provided sources.")
                        for result in results:
                            st.caption(
                                f"Source: {result['metadata'].get('source', 'unknown')} "
                                f"| similarity: {result['score']:.3f}"
                            )
                            text = result["text"]
                            st.write(text[:400] + ("..." if len(text) > 400 else ""))
                            show_evidence(
                            {
                                "text": claim["claim_text"],
                                "verdict": claim["status"],
                                "evidence": [
                                    {
                                        "quote": result["text"],
                                        "source": result["metadata"].get("source", "unknown"),
                                    }
                                    for result in results
                                ],
                            }
                        )
        except (APIError, OSError, RuntimeError, ValueError, TypeError) as error:
            logger.exception("Claim extraction or retrieval failed")
            st.error(f"Could not complete claim extraction or retrieval: {error}")