"""Retrying, modeled on tenacity, with only the standard library."""

import dataclasses
import email.utils
import functools
import http.client
import logging
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .logs import log


class IncompleteDownload(Exception):
    """A response ended before its length, failed its checksum, or wasn't whole."""


# Retrying, modeled on tenacity (https://tenacity.readthedocs.io) with only the
# standard library, to keep the pod's image small:
#
#     @retry(stop=stop_after_attempt(5), wait=wait_exponential(max=60),
#            retry=retry_if_exception_type(OSError),
#            before_sleep=before_sleep_log(log, logging.WARNING))
#     def get(url): ...
#
# As in tenacity, stop conditions and retry conditions combine with | and &, waits
# add with +, a decorated function's .retry is its Retrying and .retry_with(...)
# returns a copy with some of the policy changed, and a call whose attempts all
# fail raises RetryError, with the last attempt's exception as its cause. An
# exception the retry condition rejects is raised at once. The defaults are
# tenacity's too: retry on any exception, forever, without waiting; every policy
# below sets all three.


@dataclasses.dataclass
class RetryCallState:
    """One decorated call's progress, which every strategy reads."""

    fn: object
    args: tuple
    kwargs: dict
    start: float = dataclasses.field(default_factory=time.monotonic)
    attempt_number: int = 0
    outcome: BaseException | None = None
    idle_for: float = 0.0
    next_sleep: float = 0.0

    @property
    def seconds_since_start(self) -> float:
        return time.monotonic() - self.start

    @property
    def name(self) -> str:
        """The call, for messages: the function and its first argument."""
        first = str(self.args[0])[:160] if self.args else ""
        return f"{getattr(self.fn, '__name__', 'call')}({first})"


class RetryError(Exception):
    """Every attempt failed; the last attempt's exception is the __cause__."""

    def __init__(self, state: RetryCallState):
        super().__init__(
            f"{state.name}: gave up after {state.attempt_number} attempts in "
            f"{state.seconds_since_start:.0f} s: {state.outcome!r}"
        )
        self.state, self.last_attempt = state, state.outcome


class _Strategy:
    """A strategy: a callable with a readable name, combinable with others."""

    def __init__(self, fn, name: str):
        self.fn, self.name = fn, name

    def __call__(self, value):
        return self.fn(value)

    def __repr__(self) -> str:
        return self.name


class stop_base(_Strategy):
    """Whether to stop retrying, given the call's state."""

    def __or__(self, other):
        return stop_base(lambda s: self(s) or other(s), f"({self} | {other})")

    def __and__(self, other):
        return stop_base(lambda s: self(s) and other(s), f"({self} & {other})")


def stop_after_attempt(attempts: int) -> stop_base:
    return stop_base(lambda s: s.attempt_number >= attempts, f"stop_after_attempt({attempts})")


def stop_after_delay(seconds: float) -> stop_base:
    """Stop once this long has passed since the first attempt began."""
    return stop_base(lambda s: s.seconds_since_start >= seconds, f"stop_after_delay({seconds})")


stop_never = stop_base(lambda s: False, "stop_never")


class wait_base(_Strategy):
    """How long to sleep before the next attempt, given the call's state."""

    def __add__(self, other):
        return wait_base(lambda s: self(s) + other(s), f"({self} + {other})")


def wait_fixed(seconds: float) -> wait_base:
    return wait_base(lambda s: seconds, f"wait_fixed({seconds})")


wait_none = wait_fixed(0)


def wait_random(min: float = 0, max: float = 1) -> wait_base:  # noqa: A002
    """A uniform random wait, for jitter: workers that failed together part ways."""
    return wait_base(lambda s: random.uniform(min, max), f"wait_random({min}, {max})")  # noqa: S311


def wait_exponential(
    multiplier: float = 1, min: float = 0, max: float = 60, exp_base: float = 2  # noqa: A002
) -> wait_base:
    """multiplier x exp_base^(attempt - 1) seconds, kept between min and max."""
    lo, hi = min, max
    return wait_base(
        lambda s: _clamp(multiplier * exp_base ** (s.attempt_number - 1), lo, hi),
        f"wait_exponential(multiplier={multiplier}, min={lo}, max={hi})",
    )


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


def _retry_after_seconds(error: BaseException) -> float | None:
    """An HTTP error's Retry-After, in seconds or as a date; None if it has none."""
    headers = getattr(error, "headers", None)
    value = (headers.get("Retry-After") or "").strip() if headers else ""
    if not value:
        return None
    if value.isdigit():
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return when.timestamp() - time.time()


def wait_retry_after(fallback: wait_base, max: float = 3600) -> wait_base:  # noqa: A002
    """As long as the server's Retry-After asks, up to max; otherwise the fallback."""

    def wait(s):
        asked = _retry_after_seconds(s.outcome)
        return _clamp(asked, 0, max) if asked is not None else fallback(s)

    return wait_base(wait, f"wait_retry_after({fallback}, max={max})")


class retry_base(_Strategy):
    """Whether an exception is worth another attempt."""

    def __or__(self, other):
        return retry_base(lambda e: self(e) or other(e), f"({self} | {other})")

    def __and__(self, other):
        return retry_base(lambda e: self(e) and other(e), f"({self} & {other})")


def retry_if_exception_type(*types: type) -> retry_base:
    types = types or (Exception,)
    return retry_base(lambda e: isinstance(e, types), f"retry_if_exception_type{types}")


# tenacity's default: retry on any exception
retry_if_any_exception = retry_if_exception_type(Exception)


def retry_if_not_exception_type(*types: type) -> retry_base:
    return retry_base(lambda e: not isinstance(e, types), f"retry_if_not_exception_type{types}")


def retry_if_exception(predicate) -> retry_base:
    return retry_base(predicate, f"retry_if_exception({predicate.__name__})")


def retry_if_http_status(*codes: int) -> retry_base:
    """An urllib HTTPError with one of these status codes."""
    wanted = frozenset(codes)
    return retry_base(
        lambda e: isinstance(e, urllib.error.HTTPError) and e.code in wanted,
        f"retry_if_http_status({len(wanted)} codes)",
    )


# Retries seen, by function, for status.json
RETRY_COUNTS: dict[str, int] = {}
_RETRY_LOCK = threading.Lock()


def before_sleep_log(logger: logging.Logger, level: int):
    """A before_sleep hook, as tenacity's: log the failed attempt and the wait
    before the next, and count the retry in RETRY_COUNTS."""

    def hook(state: RetryCallState) -> None:
        with _RETRY_LOCK:
            name = getattr(state.fn, "__name__", "call")
            RETRY_COUNTS[name] = RETRY_COUNTS.get(name, 0) + 1
        logger.log(
            level,
            "retrying %s: attempt %d failed (%r); next in %.1f s",
            state.name,
            state.attempt_number,
            state.outcome,
            state.next_sleep,
        )

    return hook


class Retrying:
    """A retry policy: call a function until it succeeds or the policy stops it."""

    def __init__(
        self,
        stop: stop_base = stop_never,
        wait: wait_base = wait_none,
        retry: retry_base = retry_if_any_exception,
        before_sleep=None,
        reraise: bool = False,
        sleep=time.sleep,
    ):
        self.policy = {
            "stop": stop,
            "wait": wait,
            "retry": retry,
            "before_sleep": before_sleep,
            "reraise": reraise,
            "sleep": sleep,
        }

    def copy(self, **changes) -> "Retrying":
        return Retrying(**{**self.policy, **changes})

    def call(self, fn, *args, **kwargs):
        """Call fn until it returns, raising RetryError (or, with reraise, the last
        exception) when the stop condition ends the attempts.

        Raises:
            RetryError: When the stop condition is met.
        """
        p = self.policy
        state = RetryCallState(fn, args, kwargs)
        while True:
            state.attempt_number += 1
            try:
                return fn(*args, **kwargs)
            except Exception as error:  # the retry condition decides
                state.outcome = error
                if not p["retry"](error):
                    raise
                if p["stop"](state):
                    if p["reraise"]:
                        raise
                    raise RetryError(state) from error
                state.next_sleep = max(0.0, float(p["wait"](state)))
                if p["before_sleep"]:
                    p["before_sleep"](state)
                state.idle_for += state.next_sleep
                p["sleep"](state.next_sleep)

    def __call__(self, fn):
        """Decorate fn with this policy."""

        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            return self.call(fn, *args, **kwargs)

        wrapped.retry = self
        wrapped.retry_with = lambda **changes: self.copy(**changes)(fn)
        return wrapped


def retry(**policy):
    """Decorate a function with a Retrying policy, as tenacity's @retry does."""
    return Retrying(**policy)


# The policies. Worth another attempt: a dropped, reset or refused connection, a
# timeout, a truncated or corrupted body, a rate limit or a server error. A 404 or
# another client error is raised at once.
TRANSIENT = retry_if_http_status(408, 425, 429, *range(500, 600)) | (
    retry_if_exception_type(OSError, http.client.HTTPException, IncompleteDownload)
    & retry_if_not_exception_type(urllib.error.HTTPError)
)
# 2, 4, 8, ... seconds up to 5 minutes, plus up to a second of jitter, unless the
# server's Retry-After says how long
BACKOFF = wait_retry_after(wait_exponential(multiplier=2, max=300) + wait_random(0, 1))
# A download: 8 attempts (about 4 minutes of waiting), or 2 hours, whichever is first
DOWNLOAD = Retrying(
    stop=stop_after_attempt(8) | stop_after_delay(2 * 3600),
    wait=BACKOFF,
    retry=TRANSIENT,
    before_sleep=before_sleep_log(log, logging.WARNING),
)
# A size probe: a few quick attempts, since HEAD falls back to a ranged GET
PROBE = DOWNLOAD.copy(stop=stop_after_attempt(3))
