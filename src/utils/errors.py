"""Turn technical exceptions into short, actionable messages (no stack traces)."""
from google.genai.errors import APIError

from src.utils.api_client import AIServiceUnavailableError

GENERIC_MESSAGE = (
    "Something went wrong while checking your answer. "
    "Please try again. If it keeps happening, try a shorter answer or smaller sources."
)
RATE_LIMIT_MESSAGE = (
    "The AI service usage limit was reached. Please wait about a minute and try again."
)
UNAVAILABLE_MESSAGE = "The AI service is temporarily unavailable. Please try again later."
API_KEY_MESSAGE = (
    "The Gemini API key is missing or invalid. "
    "Add a valid GEMINI_API_KEY to the .env file and restart the app."
)
NETWORK_MESSAGE = "Could not reach the AI service. Please check your internet connection and try again."
MODEL_MESSAGE = "The configured AI model is not available. Please contact the project team."


def friendly_error(error: BaseException) -> str:
    """Return a user-friendly message for any error raised during processing."""
    root = error
    if isinstance(error, AIServiceUnavailableError) and error.__cause__ is not None:
        root = error.__cause__  # classify by what actually failed

    if "api key" in str(root).lower() or "api_key" in str(root).lower():
        return API_KEY_MESSAGE

    if isinstance(root, APIError):
        code = getattr(root, "code", None)
        if code == 429:
            return RATE_LIMIT_MESSAGE
        if code in (401, 403):
            return API_KEY_MESSAGE
        if code == 404:
            return MODEL_MESSAGE
        if isinstance(code, int) and code >= 500:
            return UNAVAILABLE_MESSAGE

    if isinstance(error, AIServiceUnavailableError):
        return UNAVAILABLE_MESSAGE
    if isinstance(root, (TimeoutError, ConnectionError)):
        return NETWORK_MESSAGE
    return GENERIC_MESSAGE