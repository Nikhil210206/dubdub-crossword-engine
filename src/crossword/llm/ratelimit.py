"""Client-side limiter that keeps calls inside a provider's per-minute limits."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

WINDOW_SECONDS = 60.0


class RateLimiter:
    def __init__(
        self,
        requests_per_minute: int | None,
        tokens_per_minute: int | None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.rpm = requests_per_minute
        self.tpm = tokens_per_minute
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def acquire(self, tokens: int) -> None:
        """Wait until a call reserving `tokens` fits in the last minute's budget."""
        if self.tpm is not None and tokens > self.tpm:
            raise ValueError(f"one call needs about {tokens} tokens but the limit is {self.tpm} a minute; split it")
        with self._lock:
            while (wait := self._wait_time(tokens)) > 0:
                self._sleep(wait)
            self._calls.append((self._clock(), tokens))

    def settle(self, tokens: int) -> None:
        """Replaces the last call's reservation with what it really used, so the next call waits less."""
        with self._lock:
            if self._calls:
                self._calls[-1] = (self._calls[-1][0], tokens)

    def _wait_time(self, tokens: int) -> float:
        now = self._clock()
        while self._calls and now - self._calls[0][0] >= WINDOW_SECONDS:
            self._calls.popleft()
        calls = list(self._calls)
        # Find how many of the oldest calls must leave the window before this one fits.
        for expired in range(len(calls) + 1):
            remaining = calls[expired:]
            requests_ok = self.rpm is None or len(remaining) < self.rpm
            tokens_ok = self.tpm is None or sum(t for _, t in remaining) + tokens <= self.tpm
            if requests_ok and tokens_ok:
                return calls[expired - 1][0] + WINDOW_SECONDS - now if expired else 0.0
        raise ValueError("requests_per_minute must be at least 1")
