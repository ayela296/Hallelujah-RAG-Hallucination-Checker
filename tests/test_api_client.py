import httpx
import pytest
from google.genai.errors import APIError

from src.utils.api_client import (
    AIServiceUnavailableError,
    FRIENDLY_MESSAGE,
    call_with_retry,
)


@pytest.mark.parametrize("status_code", [429, 503])
def test_retry_succeeds_after_temporary_api_error(status_code):
    attempts = 0
    delays = []

    def request():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise APIError(status_code, {"error": {"message": "temporary"}})
        return "success"

    result = call_with_retry(request, sleep=delays.append)

    assert result == "success"
    assert attempts == 2
    assert delays == [1.0]


def test_retry_exhaustion_raises_friendly_service_error():
    attempts = 0
    delays = []

    def request():
        nonlocal attempts
        attempts += 1
        raise APIError(503, {"error": {"message": "unavailable"}})

    with pytest.raises(AIServiceUnavailableError, match=FRIENDLY_MESSAGE):
        call_with_retry(request, sleep=delays.append)

    assert attempts == 3
    assert delays == [1.0, 2.0]


def test_timeout_is_retried_and_fails_after_three_attempts():
    attempts = 0
    delays = []

    def request():
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("request timed out")

    with pytest.raises(AIServiceUnavailableError, match=FRIENDLY_MESSAGE):
        call_with_retry(request, sleep=delays.append)

    assert attempts == 3
    assert delays == [1.0, 2.0]


def test_timeout_retry_can_recover():
    attempts = 0
    delays = []

    def request():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("request timed out")
        return "success"

    result = call_with_retry(request, sleep=delays.append)

    assert result == "success"
    assert attempts == 2
    assert delays == [1.0]


def test_non_retryable_error_fails_immediately_without_retries():
    attempts = 0
    delays = []

    def request():
        nonlocal attempts
        attempts += 1
        raise ValueError("bad request payload")

    with pytest.raises(ValueError, match="bad request payload"):
        call_with_retry(request, sleep=delays.append)

    assert attempts == 1
    assert delays == []
