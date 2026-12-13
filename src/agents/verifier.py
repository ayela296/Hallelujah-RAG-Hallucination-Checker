import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from src.agents.schemas import VerificationLabel, VerificationResult
from src.config import Config

try:  # available once SCRUM-42 (retry wrapper) is merged
    from src.utils.api_client import call_with_retry, create_client
except ModuleNotFoundError:  # until then, call Gemini directly
    def call_with_retry(func, *args, **kwargs):
        return func(*args, **kwargs)

    def create_client(api_key):
        return genai.Client(api_key=api_key)

logger = logging.getLogger(__name__)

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

    return _apply_quote_rule(result, passages)


def _apply_quote_rule(result: VerificationResult, passages: Sequence[Mapping]) -> VerificationResult:
    """Not Found has no quote; any other quote must really appear in a passage."""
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


# ---------------------------------------------------------------------------
# Batch verification: ONE Gemini call for all claims (keeps free-tier usage low)
# ---------------------------------------------------------------------------

BATCH_SYSTEM_INSTRUCTION = """You are a strict fact-checking assistant. You receive SEVERAL numbered claims. Under each claim is its own numbered list of source passages that were retrieved for it. Decide, for EACH claim separately, whether ITS passages support it.

Use ONLY the passages listed under that claim. Never use outside knowledge, never guess, and never use the passages of a different claim.

Choose exactly one label per claim:

Supported
- A passage clearly states, or directly implies, the whole claim.
- Every detail in the claim (names, numbers, dates, places) matches the passage.

Contradicted
- A passage states something that directly conflicts with the claim (a different number, date, name, or the opposite statement).
- A partly matching passage with one conflicting detail is Contradicted.

Not Found
- No passage speaks to the claim, or the passages are only loosely related.
- The passages neither confirm nor deny the claim.
- When unsure between Supported and Not Found, choose Not Found.

Rules:
1. Judge each claim only against its own passages, never against what you believe is true.
2. A claim that is only partly confirmed is NOT Supported.
3. justification: one or two short sentences explaining the label, referring to the passage number (for example "Passage 2 states ...").
4. evidence_quote: for Supported or Contradicted, copy ONE exact, word-for-word quote from the single most relevant passage of that claim. Do not paraphrase or change it. For Not Found, use null.
5. Return exactly one result for every claim number you were given.

Return JSON only, in this shape:
{"results": [{"claim_number": 1, "label": "Supported" | "Contradicted" | "Not Found", "justification": "...", "evidence_quote": "..." or null}]}"""

# Free-tier quotas are counted per model, so if one model is used up, overloaded
# or unavailable, the next one is tried automatically.
FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.7-flash", "gemini-3-flash-preview")


class BatchItem(BaseModel):
    claim_number: int
    label: VerificationLabel
    justification: str = Field(min_length=1)
    evidence_quote: Optional[str] = None


class BatchVerification(BaseModel):
    results: list[BatchItem]


def _error_code(error: Exception):
    return getattr(error, "code", None) if isinstance(error, genai_errors.APIError) else None


def generate_with_fallback(client, models: Sequence[str], contents, config, sleep=time.sleep):
    """Return the first successful response, moving quickly to the next model on failure.

    - daily quota used up / unknown model / bad request -> next model at once
    - timeout or 504 (deadline)                          -> next model at once (no waiting)
    - 429 per-minute or 503 (busy)                       -> one short retry, then next model
    - anything else (a real bug)                         -> raised immediately
    """
    from src.utils.api_client import AIServiceUnavailableError

    last_error: Exception | None = None
    for model in dict.fromkeys(models):
        for attempt in (1, 2):
            try:
                return client.models.generate_content(model=model, contents=contents, config=config)
            except Exception as error:  # noqa: BLE001
                last_error = error
                code = _error_code(error)
                text = str(error).lower().replace(" ", "")
                logger.warning("Model %s failed (%s)", model, str(error)[:100])

                if (code == 429 and ("perday" in text or "daily" in text)) or code in (400, 404):
                    break
                if code == 504 or isinstance(error, (httpx.TimeoutException, TimeoutError)):
                    break
                busy = code == 429 or (isinstance(code, int) and code >= 500) or isinstance(
                    error, (httpx.TransportError, ConnectionError)
                )
                if not busy:
                    raise
                if attempt == 2:
                    break
                hint = re.search(r"retry in ([\d.]+)(ms|s)", str(error))
                wait = float(hint.group(1)) / (1000 if hint.group(2) == "ms" else 1) + 1 if hint else 2.0
                sleep(min(wait, 10))
    raise AIServiceUnavailableError() from last_error


def _usable_passages(passages: Sequence[Mapping]) -> list[Mapping]:
    return [
        p for p in passages
        if isinstance(p, Mapping) and isinstance(p.get("text"), str) and p["text"].strip()
    ]


def parse_batch_response(
    response_text: str | None, passages_by_index: Mapping[int, Sequence[Mapping]]
) -> dict[int, VerificationResult]:
    """Validate the batch JSON. Returns {claim_index: result}; unknown or repeated numbers are ignored."""
    if not response_text:
        raise ValueError("Gemini returned an empty verification response.")
    try:
        batch = BatchVerification.model_validate_json(response_text)
    except ValidationError as error:
        raise ValueError("Gemini returned an invalid verification response.") from error

    parsed: dict[int, VerificationResult] = {}
    for item in batch.results:
        index = item.claim_number - 1
        if index not in passages_by_index or index in parsed:
            continue
        result = VerificationResult(
            label=item.label, justification=item.justification, evidence_quote=item.evidence_quote
        )
        parsed[index] = _apply_quote_rule(result, passages_by_index[index])
    return parsed


def verify_claims(
    claims: Sequence[str], passages_per_claim: Sequence[Sequence[Mapping]]
) -> list[VerificationResult | None]:
    """Verify many claims with a single Gemini call.

    Returns one result per claim, in order. A claim with no retrieved passages
    is Not Found without asking Gemini; a claim Gemini forgot to answer is None.
    """
    if len(claims) != len(passages_per_claim):
        raise ValueError("claims and passages_per_claim must have the same length")
    if any(not isinstance(c, str) or not c.strip() for c in claims):
        raise ValueError("every claim must be a non-empty string")

    usable = [_usable_passages(p) for p in passages_per_claim]
    results: list[VerificationResult | None] = [None] * len(claims)
    to_ask: list[int] = []
    for index, passages in enumerate(usable):
        if passages:
            to_ask.append(index)
        else:
            results[index] = VerificationResult(
                label="Not Found", justification=NO_EVIDENCE_JUSTIFICATION, evidence_quote=None
            )
    if not to_ask:
        return results

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Missing API Key! Please ensure GEMINI_API_KEY is set in your environment.")

    prompt = "\n\n=====\n\n".join(
        f"Claim {i + 1}:\n{claims[i].strip()}\n\nPassages for claim {i + 1}:\n{_format_passages(usable[i])}"
        for i in to_ask
    )
    response = generate_with_fallback(
        create_client(api_key),
        [Config.VERIFY_MODEL, Config.GEMINI_MODEL, *FALLBACK_MODELS],
        prompt,
        types.GenerateContentConfig(
            system_instruction=BATCH_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=BatchVerification,
            temperature=0,
        ),
    )
    parsed = parse_batch_response(response.text, {i: usable[i] for i in to_ask})
    for index, result in parsed.items():
        results[index] = result
    return results