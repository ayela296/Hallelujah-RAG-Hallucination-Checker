"""Retry / timeout wrapper for Gemini API calls (SCRUM-42)."""
import logging
import time
import re
from collections.abc import Callable
from typing import TypeVar

import httpx
from google.genai import errors as genai_errors

from src.config import Config

logger = logging.getLogger(__name__)
T = TypeVar("T")

MAX_ATTEMPTS = 4
BASE_DELAY_SECONDS = 4.0 
FRIENDLY_MESSAGE = "The AI service is temporarily unavailable. Please try again later"


class AIServiceUnavailableError(RuntimeError):
    """Raised when every retry attempt has failed.
    Subclasses RuntimeError so main.py's existing except blocks show the
    friendly message instead of crashing the app."""

    def __init__(self, message: str = FRIENDLY_MESSAGE) -> None:
        super().__init__(message)


def create_client(api_key: str):
    """Gemini client whose HTTP requests time out (Config.DEFAULT_TIMEOUT seconds)."""
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=Config.DEFAULT_TIMEOUT * 1000),  # ms
    )


def is_retryable(error: Exception) -> bool:
    if isinstance(error, genai_errors.APIError):
        code = getattr(error, "code", None)
        return code == 429 or (isinstance(code, int) and 500 <= code < 600)
    return isinstance(error, (httpx.TransportError, TimeoutError, ConnectionError))

def _retry_after_seconds(error: Exception) -> float | None:
    match = re.search(r"retry in ([\d.]+)(ms|s)", str(error))
    if not match:
        return None
    value = float(match.group(1))
    return value / 1000 if match.group(2) == "ms" else value

def call_with_retry(func: Callable[..., T], *args, max_attempts: int = MAX_ATTEMPTS,
                    base_delay: float = BASE_DELAY_SECONDS,
                    sleep: Callable[[float], None] = time.sleep, **kwargs) -> T:
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return func(*args, **kwargs)
        except Exception as error:  # noqa: BLE001
            if not is_retryable(error):
                raise
            last_error = error
            if attempt == max_attempts:
                break
            delay = base_delay * (2 ** (attempt - 1))
            hinted = _retry_after_seconds(error)
            if hinted is not None:
                delay = max(delay, min(hinted + 1, 65))
            logger.warning("Gemini call failed (%s); retry %s/%s in %.1fs",
                           error, attempt, max_attempts - 1, delay)
            sleep(delay)
    logger.error("Gemini call failed after %s attempts: %s", max_attempts, last_error)
    raise AIServiceUnavailableError() from last_error