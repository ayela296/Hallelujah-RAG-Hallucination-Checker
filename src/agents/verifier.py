import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from src.agents.schemas import VerificationResult
from src.config import Config

try:  # available once SCRUM-42 (retry wrapper) is merged
    from src.utils.api_client import call_with_retry, create_client
except ModuleNotFoundError:  # until then, call Gemini directly
    def call_with_retry(func, *args, **kwargs):
        return func(*args, **kwargs)

    def create_client(api_key):
        return genai.Client(api_key=api_key)

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "verification_prompt.txt"
NO_EVIDENCE_JUSTIFICATION = "No relevant passages were retrieved from the sources for this claim."


def _load_system_instruction() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def _passage_source(passage: Mapping) -> str:
    metadata = passage.get("metadata") or {}
    return str(passage.get("source") or metadata.get("source") or "unknown")


def _format_passages(passages: Sequence[Mapping]) -> str:
    return "\n\n".join(
        f"[{number}] (source: {_passage_source(p)})\n{p['text'].strip()}"
        for number, p in enumerate(passages, start=1)
    )


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _quote_is_in_passages(quote: str, passages: Sequence[Mapping]) -> bool:
    needle = _normalize(quote)
    return bool(needle) and any(needle in _normalize(p["text"]) for p in passages)


def parse_verification_response(
    response_text: str | None, passages: Sequence[Mapping]
) -> VerificationResult:
    """Validate Gemini's JSON and drop an evidence quote that is not in any passage."""
    if not response_text:
        raise ValueError("Gemini returned an empty verification response.")
    try:
        result = VerificationResult.model_validate_json(response_text)
    except ValidationError as error:
        raise ValueError("Gemini returned an invalid verification response.") from error

    if result.label == "Not Found":
        result.evidence_quote = None
    elif result.evidence_quote and not _quote_is_in_passages(result.evidence_quote, passages):
        result.evidence_quote = None
    return result


def verify_claim(claim: str, passages: Sequence[Mapping]) -> VerificationResult:
    """Label one claim as Supported / Contradicted / Not Found using its retrieved passages.

    Each passage is a mapping with a "text" key and either "source" or
    "metadata": {"source": ...} (both retrieval formats in this project work).
    """
    if not isinstance(claim, str):
        raise TypeError("claim must be a string")
    if not claim.strip():
        raise ValueError("claim must not be empty")
    if isinstance(passages, (str, bytes, Mapping)) or not isinstance(passages, Sequence):
        raise TypeError("passages must be a list of passage mappings")

    usable = [
        p for p in passages
        if isinstance(p, Mapping) and isinstance(p.get("text"), str) and p["text"].strip()
    ]
    if not usable:  # nothing retrieved -> Not Found, no API call needed
        return VerificationResult(
            label="Not Found", justification=NO_EVIDENCE_JUSTIFICATION, evidence_quote=None
        )

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Missing API Key! Please ensure GEMINI_API_KEY is set in your environment.")

    client = create_client(api_key)
    prompt = f"Claim:\n{claim.strip()}\n\nPassages:\n{_format_passages(usable)}"

    response = call_with_retry(
        client.models.generate_content,
        model=Config.VERIFY_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=_load_system_instruction(),
            response_mime_type="application/json",
            response_schema=VerificationResult,
            temperature=0,
        ),
    )
    return parse_verification_response(response.text, usable)