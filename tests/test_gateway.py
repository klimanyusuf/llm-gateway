import pytest
from fastapi.testclient import TestClient

from gateway.api import app
from gateway.providers import EchoProvider, FlakyProvider, ProviderError
from gateway.service import AllProvidersDown, BudgetExceeded, Gateway, RateLimited, TokenBucket, TTLCache


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(clock, providers=None, budget=1.0, capacity=100, rate=100):
    return Gateway(
        providers=providers or [EchoProvider()],
        rate_limiter=TokenBucket(capacity, rate, clock),
        budgets_usd={"t": budget},
        cache=TTLCache(clock=clock),
        clock=clock,
    )


def test_rate_limit_rejects_burst_then_refills():
    c = Clock()
    gw = make(c, capacity=2, rate=1)
    gw.complete("t", "a")
    gw.complete("t", "b")
    with pytest.raises(RateLimited):
        gw.complete("t", "c")
    c.t = 1.0
    gw.complete("t", "d")  # one token refilled


def test_budget_blocks_once_spent():
    c = Clock()
    gw = make(c, budget=0.0000001)
    gw.complete("t", "first long prompt " * 10)
    with pytest.raises(BudgetExceeded):
        gw.complete("t", "second")


def test_cache_hit_costs_nothing():
    c = Clock()
    gw = make(c)
    first = gw.complete("t", "same prompt")
    spent = gw.usage["t"].cost_usd
    second = gw.complete("t", "same prompt")
    assert first["cached"] is False and second["cached"] is True
    assert gw.usage["t"].cost_usd == spent


def test_failover_to_secondary_when_primary_is_down():
    c = Clock()
    flaky = FlakyProvider(EchoProvider(), failures=99)
    flaky.name = "primary"
    backup = EchoProvider()
    backup.name = "backup"
    gw = make(c, providers=[flaky, backup])
    out = gw.complete("t", "hello")
    assert out["provider"] == "backup"


def test_breaker_stops_hammering_a_dead_provider():
    c = Clock()
    calls = {"n": 0}

    class Dead:
        name = "dead"

        def complete(self, prompt, model, max_tokens):
            calls["n"] += 1
            raise ProviderError("down", transient=True)

    gw = make(c, providers=[Dead(), EchoProvider()])
    for i in range(10):
        gw.complete("t", f"p{i}")
    assert calls["n"] == 3  # breaker opened after threshold, then skipped


def test_all_providers_down_raises():
    c = Clock()

    class Dead:
        name = "dead"

        def complete(self, prompt, model, max_tokens):
            raise ProviderError("down", transient=True)

    with pytest.raises(AllProvidersDown):
        make(c, providers=[Dead()]).complete("t", "x")


def test_permanent_error_is_not_retried_elsewhere():
    c = Clock()

    class Bad:
        name = "bad"

        def complete(self, prompt, model, max_tokens):
            raise ProviderError("400", transient=False)

    with pytest.raises(ProviderError):
        make(c, providers=[Bad(), EchoProvider()]).complete("t", "x")


def test_api_requires_key_and_meters_usage():
    client = TestClient(app)
    assert client.post("/v1/completions", json={"prompt": "hi"}).status_code == 401
    r = client.post("/v1/completions", json={"prompt": "hello gateway"}, headers={"x-api-key": "dev-key-acme"})
    assert r.status_code == 200 and "echo" in r.json()["text"]
    u = client.get("/v1/usage", headers={"x-api-key": "dev-key-acme"}).json()
    assert u["requests"] >= 1 and u["budget_usd"] == 5.0


def test_api_budget_enforced_for_tiny_budget_tenant():
    client = TestClient(app)
    h = {"x-api-key": "dev-key-globex"}
    codes = [client.post("/v1/completions", json={"prompt": "spend " * 50 + str(i)}, headers=h).status_code
             for i in range(6)]
    assert codes[0] == 200 and 402 in codes
