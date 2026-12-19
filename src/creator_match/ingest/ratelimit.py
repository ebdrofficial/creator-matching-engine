"""Rate limiting and quota accounting for the YouTube Data API.

Two separate limits apply:
* a request *rate* (we stay polite and avoid 429s) -> token bucket
* a daily *quota* of units (10,000/day free; search.list costs 100) -> QuotaBudget
"""

import asyncio
import time
from dataclasses import dataclass, field

# Unit costs from https://developers.google.com/youtube/v3/determine_quota_cost
QUOTA_COST = {
    "channels.list": 1,
    "playlistItems.list": 1,
    "videos.list": 1,
    "search.list": 100,
    "commentThreads.list": 1,
}


class QuotaExceeded(RuntimeError):
    pass


@dataclass
class QuotaBudget:
    daily_limit: int
    used: int = 0
    by_method: dict[str, int] = field(default_factory=dict)

    @property
    def remaining(self) -> int:
        return self.daily_limit - self.used

    def charge(self, method: str) -> None:
        cost = QUOTA_COST[method]
        if cost > self.remaining:
            raise QuotaExceeded(f"{method} needs {cost} units, only {self.remaining} left")
        self.used += cost
        self.by_method[method] = self.by_method.get(method, 0) + cost


class TokenBucket:
    """Allows `rate` requests/second on average with bursts up to `capacity`."""

    def __init__(self, rate: float, capacity: int, clock=time.monotonic):
        self.rate = rate
        self.capacity = capacity
        self.tokens = float(capacity)
        self.clock = clock
        self.updated = clock()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                self._refill()
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                await asyncio.sleep((1 - self.tokens) / self.rate)
