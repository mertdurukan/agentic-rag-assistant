"""Limits on the public endpoint: every question costs several LLM calls."""
from __future__ import annotations

import time
from collections import deque
from threading import Lock

MAX_QUESTION_CHARS = 1000


class RateLimiter:
    """At most `per_minute` calls in any 60 seconds.

    shortcut: one shared budget in this process, not per client; move it to the proxy
    or a shared store when the app runs in several processes or has real users.
    """

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._calls: deque[float] = deque()
        self._lock = Lock()

    def allow(self) -> bool:
        with self._lock:
            now = time.monotonic()
            while self._calls and now - self._calls[0] >= 60:
                self._calls.popleft()
            if len(self._calls) >= self.per_minute:
                return False
            self._calls.append(now)
            return True
