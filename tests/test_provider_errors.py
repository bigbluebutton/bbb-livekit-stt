import asyncio
from unittest.mock import MagicMock

import aiohttp
import pytest
from livekit.agents import APIConnectionError
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from metrics import (
    PROVIDER_ERROR_AUTH,
    PROVIDER_ERROR_CONNECTION,
    PROVIDER_ERROR_HTTP_4XX,
    PROVIDER_ERROR_PHASE_CONNECT,
    PROVIDER_ERROR_PHASE_STREAM,
    PROVIDER_ERROR_RATE_LIMITED,
    PROVIDER_ERROR_TIMEOUT,
    PROVIDER_ERROR_UNKNOWN,
)
from providers.errors import classify_provider_error, describe_error

WS_URL = "wss://api.us-west-1.gladia.io/v2/live?token=secret-token&data=secret-blob"
INIT_URL = "https://api.gladia.io/v2/live?region=us-west"


def _request_info(url):
    return aiohttp.RequestInfo(
        URL(url), "GET", CIMultiDictProxy(CIMultiDict()), URL(url)
    )


def _handshake_error(status=503):
    """What aiohttp raises when Gladia's WebSocket upgrade gets a non-101."""
    return aiohttp.WSServerHandshakeError(
        _request_info(WS_URL), (), status=status, message="Invalid response status"
    )


def _wrapped(inner, *outer_messages):
    """Wrap `inner` in APIConnectionErrors, as the plugin (init failure) and
    then the SDK (last retry) do."""
    exc = inner
    for message in outer_messages:
        try:
            raise APIConnectionError(message) from exc
        except APIConnectionError as wrapper:
            exc = wrapper
    return exc


def _raised_from(error, cause):
    try:
        raise error from cause
    except type(error) as raised:
        return raised


def _refused():
    """How aiohttp's connector reports a refused connection."""
    cause = ConnectionRefusedError(111, "Connection refused")
    key = MagicMock(host="api.gladia.io", port=443, ssl=True)
    return _raised_from(aiohttp.ClientConnectorError(key, cause), cause)


def _reset():
    """How aiohttp reports a connection reset while it sends a request."""
    cause = ConnectionResetError(104, "Connection reset by peer")
    return _raised_from(aiohttp.ClientOSError(*cause.args), cause)


def _init_failure(status):
    """Gladia's session-init POST answered with `status`, after the SDK retries."""
    response_error = aiohttp.ClientResponseError(
        _request_info(INIT_URL), (), status=status, message="Rejected"
    )
    return _wrapped(
        response_error,
        f"Failed to initialize Gladia session: {response_error}",
        "failed to recognize speech after 3 attempts",
    )


class TestClassifyProviderError:
    @pytest.mark.parametrize(
        "status, reason",
        [
            (403, PROVIDER_ERROR_AUTH),
            (429, PROVIDER_ERROR_RATE_LIMITED),
            (400, PROVIDER_ERROR_HTTP_4XX),
        ],
        ids=["rejected_key", "rate_limited", "unsupported_language"],
    )
    def test_a_session_request_status_maps_to_its_reason(self, status, reason):
        assert classify_provider_error(_init_failure(status)) == (
            PROVIDER_ERROR_PHASE_CONNECT,
            reason,
        )

    def test_a_connect_timed_out_by_the_os_is_a_connect_timeout(self):
        cause = OSError(110, "Connection timed out")
        key = MagicMock(host="api.gladia.io", port=443, ssl=True)
        error = _raised_from(aiohttp.ClientConnectorError(key, cause), cause)

        assert classify_provider_error(error) == (
            PROVIDER_ERROR_PHASE_CONNECT,
            PROVIDER_ERROR_TIMEOUT,
        )

    @pytest.mark.parametrize(
        "exc, phase",
        [
            (
                _wrapped(
                    aiohttp.ClientPayloadError("Response payload is not completed"),
                    "Failed to initialize Gladia session",
                ),
                PROVIDER_ERROR_PHASE_CONNECT,
            ),
            (
                _wrapped(
                    aiohttp.ClientConnectionResetError(
                        "Cannot write to closing transport"
                    ),
                    "Failed to initialize Gladia session",
                ),
                PROVIDER_ERROR_PHASE_CONNECT,
            ),
            (_refused(), PROVIDER_ERROR_PHASE_CONNECT),
            (_reset(), PROVIDER_ERROR_PHASE_CONNECT),
            (
                aiohttp.ClientConnectionResetError("Cannot write to closing transport"),
                PROVIDER_ERROR_PHASE_STREAM,
            ),
        ],
        ids=[
            "session_response_cut_short",
            "reset_during_session_request",
            "host_refused",
            "reset_during_upgrade",
            "reset_on_open_stream",
        ],
    )
    def test_a_lost_connection_is_a_connection_error(self, exc, phase):
        assert classify_provider_error(exc) == (
            phase,
            PROVIDER_ERROR_CONNECTION,
        )

    @pytest.mark.parametrize(
        "exc, phase",
        [
            (
                _wrapped(
                    ValueError("Expecting value: line 1 column 1 (char 0)"),
                    "Failed to initialize Gladia session",
                ),
                PROVIDER_ERROR_PHASE_CONNECT,
            ),
            (RuntimeError("boom"), PROVIDER_ERROR_PHASE_STREAM),
        ],
        ids=["malformed_session_response", "anything_else"],
    )
    def test_anything_else_is_unknown(self, exc, phase):
        assert classify_provider_error(exc) == (phase, PROVIDER_ERROR_UNKNOWN)


class TestDescribeError:
    def test_ignores_the_exception_being_handled_when_it_was_raised(self):
        error = _handshake_error(503)
        try:
            try:
                raise StopAsyncIteration
            except StopAsyncIteration:
                raise error
        except aiohttp.WSServerHandshakeError as raised:
            text = describe_error(raised)

        assert "caused by" not in text

    def test_a_timeout_is_the_root_cause_not_the_cancellation_behind_it(self):
        timeout = _raised_from(asyncio.TimeoutError(), asyncio.CancelledError())
        text = describe_error(_wrapped(timeout, "Failed to initialize Gladia session"))

        assert text.endswith("caused by TimeoutError")

    def test_appends_the_root_cause_of_a_wrapped_error(self):
        text = describe_error(_init_failure(401))

        assert text.startswith(
            "APIConnectionError: failed to recognize speech after 3 attempts"
        )
        assert text.endswith(
            "caused by ClientResponseError: 401, message='Rejected', "
            "url='https://api.gladia.io/v2/live'"
        )
