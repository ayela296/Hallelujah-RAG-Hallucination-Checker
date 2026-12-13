from __future__ import annotations

import io
import logging

import pypdf
import streamlit as st

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = (".txt", ".pdf")
MAX_FILE_MB = 5
UNSUPPORTED_MESSAGE = "Unsupported file type. Please upload .txt or .pdf"


@st.cache_data(show_spinner=False)
def _extract_text(name: str, data: bytes) -> str:
    """Extract raw text from the bytes of a .txt or .pdf file."""
    if name.lower().endswith(".pdf"):
        reader = pypdf.PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return data.decode("utf-8", errors="ignore")


def _load_uploaded_file(file) -> dict | None:
    """Validate one uploaded file; show a clear message and return None if it is rejected."""
    name = file.name

    if not name.lower().endswith(ALLOWED_EXTENSIONS):
        st.error(f"{UNSUPPORTED_MESSAGE} (rejected: {name})")
        return None

    if file.size > MAX_FILE_MB * 1024 * 1024:
        st.error(f"'{name}' is too large. The maximum file size is {MAX_FILE_MB} MB.")
        return None

    try:
        content = _extract_text(name, file.getvalue()).strip()
    except Exception:  # noqa: BLE001 - never show a raw error for a bad file
        logger.exception("Could not read uploaded file %s", name)
        st.error(f"'{name}' could not be read. The file may be damaged or password-protected.")
        return None

    if not content:
        st.error(
            f"No text could be found in '{name}'. "
            "If it is a scanned PDF, please upload a text-based version."
        )
        return None

    return {"name": name, "content": content}


def render_source_input() -> list[dict]:
    """Render the upload / paste panel and return the valid source documents."""
    st.subheader("2. Source Documents")
    st.caption("Upload the trusted documents the answer should be checked against.")

    documents: list[dict] = []
    tab_upload, tab_paste = st.tabs(["Upload files (.txt, .pdf)", "Paste text"])

    with tab_upload:
        uploaded_files = st.file_uploader(
            "Upload reference documents",
            accept_multiple_files=True,
            help=f"One or more .txt or .pdf files, up to {MAX_FILE_MB} MB each.",
        )
        for file in uploaded_files or []:
            document = _load_uploaded_file(file)
            if document:
                documents.append(document)

    with tab_paste:
        doc_name = st.text_input("Document name", value="Pasted Source")
        pasted_text = st.text_area("Paste source reference text:", height=150)
        if pasted_text.strip():
            documents.append(
                {"name": doc_name.strip() or "Pasted Source", "content": pasted_text.strip()}
            )

    if documents:
        names = ", ".join(f"{d['name']} ({len(d['content']):,} chars)" for d in documents)
        st.success(f"{len(documents)} source document(s) ready: {names}")

    return documents