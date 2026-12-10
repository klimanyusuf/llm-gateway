"""Gateway core: rate limit -> budget -> cache -> provider chain with breakers -> metering."""
from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

from .providers import Completion, Provider, ProviderError
from .resilience import CircuitBreaker


class RateLimited(Exception):
    pass


class BudgetExceeded(Exception):
    pass


class AllProvidersDown(Exception):
    pass


class TokenBucket:
    """Per-tenant rate limit: `capacity` burst, refilled at `rate` tokens per second."""

    def __init__(self, capacity: float, rate: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.capacity, self.rate, self.clock = capacity, rate, clock
        self.level: dict[str, float] = {}
        self.stamp: dict[str, float] = {}

    def take(self, tenant: str) -> bool:
        now = self.clock()
        level = min(self.capacity, self.level.get(tenant, self.capacity)
                    + (now - self.stamp.get(tenant, now)) * self.rate)
        self.stamp[tenant] = now
        if level < 1:
            self.level[tenant] = level
            return False
        self.level[tenant] = level - 1
        return True


class TTLCache:
    def __init__(self, max_items: int = 1000, ttl: float = 300.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_items, self.ttl, self.clock = max_items, ttl, clock
        self._data: OrderedDict[str, tuple[float, Completion]] = OrderedDict()

    def get(self, key: str) -> Completion | None:
        item = self._data.get(key)
        if item is None or self.clock() - item[0] > self.ttl:
            self._data.pop(key, None)
            return None
        self._data.move_to_end(key)
        return item[1]

    def put(self, key: str, value: Completion) -> None:
        self._data[key] = (self.clock(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)


@dataclass
class Usage:
    requests: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class Gateway:
    providers: list[Provider]
    rate_limiter: TokenBucket
    budgets_usd: dict[str, float]
    price_per_1k_tokens: float = 0.002
    cache: TTLCache = field(default_factory=TTLCache)
    breaker_threshold: int = 3
    breaker_reset: float = 30.0
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        self.breakers = {p.name: CircuitBreaker(self.breaker_threshold, self.breaker_reset, self.clock)
                         for p in self.providers}
        self.usage: dict[str, Usage] = {}

    def _spend(self, tenant: str) -> float:
        return self.usage.get(tenant, Usage()).cost_usd

    def complete(self, tenant: str, prompt: str, model: str = "default", max_tokens: int = 256) -> dict:
        if not self.rate_limiter.take(tenant):
            raise RateLimited(tenant)
        budget = self.budgets_usd.get(tenant, 0.0)
        if self._spend(tenant) >= budget:
            raise BudgetExceeded(tenant)

        usage = self.usage.setdefault(tenant, Usage())
        usage.requests += 1
        key = hashlib.sha256(f"{model}|{max_tokens}|{prompt}".encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            usage.cache_hits += 1
            return {"text": hit.text, "provider": "cache", "cached": True}

        for p in self.providers:
            breaker = self.breakers[p.name]
            if not breaker.allow():
                continue
            try:
                result = p.complete(prompt, model, max_tokens)
            except ProviderError as e:
                breaker.record_failure()
                if not e.transient:
                    raise
                continue
            breaker.record_success()
            self.cache.put(key, result)
            cost = (result.input_tokens + result.output_tokens) / 1000 * self.price_per_1k_tokens
            usage.input_tokens += result.input_tokens
            usage.output_tokens += result.output_tokens
            usage.cost_usd += cost
            return {"text": result.text, "provider": p.name, "cached": False, "cost_usd": round(cost, 8)}
        raise AllProvidersDown(tenant)
