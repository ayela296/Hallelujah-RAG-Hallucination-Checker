from google.genai import errors

from src.utils import errors as msgs
from src.utils.api_client import AIServiceUnavailableError


def _wrapped(cause):
    error = AIServiceUnavailableError()
    error.__cause__ = cause
    return error


def test_rate_limit_is_explained():
    cause = errors.ClientError(429, {"error": {"message": "quota"}})
    assert msgs.friendly_error(_wrapped(cause)) == msgs.RATE_LIMIT_MESSAGE


def test_overload_is_explained():
    cause = errors.ServerError(503, {"error": {"message": "busy"}})
    assert msgs.friendly_error(_wrapped(cause)) == msgs.UNAVAILABLE_MESSAGE


def test_missing_key_is_explained():
    assert msgs.friendly_error(ValueError("Missing API Key! set it")) == msgs.API_KEY_MESSAGE


def test_unknown_error_is_generic_and_has_no_trace():
    message = msgs.friendly_error(RuntimeError("boom Traceback"))
    assert message == msgs.GENERIC_MESSAGE and "Traceback" not in message