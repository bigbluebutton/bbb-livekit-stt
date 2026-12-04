"""Classify and describe provider stream errors.

Classification uses the exception types in the cause chain, never message
text: the SDK and plugins wrap the error that matters, and their wording
changes between releases.
"""

import asyncio
import re
import traceback

import aiohttp
from livekit.agents import APIError

from metrics import (
    PROVIDER_ERROR_AUTH,
    PROVIDER_ERROR_CONNECTION,
    PROVIDER_ERROR_HTTP_4XX,
    PROVIDER_ERROR_HTTP_5XX,
    PROVIDER_ERROR_PHASE_CONNECT,
    PROVIDER_ERROR_PHASE_STREAM,
    PROVIDER_ERROR_RATE_LIMITED,
    PROVIDER_ERROR_TIMEOUT,
    PROVIDER_ERROR_UNKNOWN,
)

# Gladia's WebSocket URL carries the session's token and data in its query.
_URL_QUERY = re.compile(r"""(\b[a-z][a-z0-9+.-]*://[^\s'"?#]+)\?[^\s'"#]*""", re.I)


def _chain(exc: BaseException) -> list[BaseException]:
    """`exc` and its `__cause__` chain, outermost first.

    Skips `__context__`: RecognizeStream re-raises its task's error while
    handling an unrelated StopAsyncIteration.
    """
    chain = []
    while exc is not None and exc not in chain:
        chain.append(exc)
        exc = exc.__cause__
    return chain


def _status_reason(status: int) -> str:
    if status in (401, 403):
        return PROVIDER_ERROR_AUTH
    if status == 429:
        return PROVIDER_ERROR_RATE_LIMITED
    if 400 <= status < 500:
        return PROVIDER_ERROR_HTTP_4XX
    if status >= 500:
        return PROVIDER_ERROR_HTTP_5XX
    return PROVIDER_ERROR_UNKNOWN


def classify_provider_error(exc: BaseException) -> tuple[str, str]:
    """The (phase, reason) metric labels for a provider stream's error.

    A timeout anywhere in the chain wins. Otherwise the outermost matching
    error decides: aiohttp raises from the OS error, and the SDK and plugin
    wrap that in an APIError.

    Phase is connect for a timeout, an HTTP response (a failed handshake
    included), any other aiohttp connection error, or anything the plugin
    wrapped in an APIError (it wraps every session-request failure). A failed
    write on a closing transport, or a bare OS connection error, is connect
    only when wrapped: an open WebSocket raises it too. Anything else is
    stream.
    """
    chain = _chain(exc)
    opening = any(isinstance(error, APIError) for error in chain)
    phase = PROVIDER_ERROR_PHASE_CONNECT if opening else PROVIDER_ERROR_PHASE_STREAM

    # Before the loop: aiohttp timeouts are also ClientConnectionErrors, and an
    # OS timeout arrives wrapped in one.
    if any(isinstance(error, asyncio.TimeoutError) for error in chain):
        return PROVIDER_ERROR_PHASE_CONNECT, PROVIDER_ERROR_TIMEOUT

    for error in chain:
        if isinstance(error, aiohttp.ClientResponseError):
            return PROVIDER_ERROR_PHASE_CONNECT, _status_reason(error.status)
        if isinstance(error, (aiohttp.ClientConnectionResetError, ConnectionError)):
            return phase, PROVIDER_ERROR_CONNECTION
        # A payload error is a response cut short.
        if isinstance(
            error, (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError)
        ):
            return PROVIDER_ERROR_PHASE_CONNECT, PROVIDER_ERROR_CONNECTION

    return phase, PROVIDER_ERROR_UNKNOWN


def _redact(text: str) -> str:
    return _URL_QUERY.sub(r"\1", text)


def _one(exc: BaseException) -> str:
    message = str(exc)
    name = type(exc).__name__
    return _redact(f"{name}: {message}" if message else name)


def format_traceback(exc: BaseException) -> str:
    """`exc`'s traceback, with URL queries removed."""
    return _redact("".join(traceback.format_exception(exc)).rstrip())


def describe_error(exc: BaseException) -> str:
    """`exc` and its root cause, for a log line, with URL queries removed."""
    # Exception only: aiohttp raises its timeout from its timer's
    # CancelledError, which would otherwise be the root.
    root = [error for error in _chain(exc) if isinstance(error, Exception)][-1]
    if root is exc:
        return _one(exc)
    return f"{_one(exc)}; caused by {_one(root)}"
