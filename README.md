# llm-gateway

A gateway that sits between product code and LLM providers. It enforces per-tenant rate limits and budgets, caches identical requests, fails over between providers with circuit breakers, and meters cost per tenant.

## Why it exists

Teams that call model APIs directly end up with no per-team cost control, no shared failover, and retry logic copied into every service. A gateway centralizes those controls once.

## Request path

1. API key → tenant (`401` if unknown)
2. Token bucket per tenant (`429` when empty)
3. Budget check (`402` when spent)
4. Cache lookup keyed on model, max_tokens and prompt
5. Provider chain in order; each has a circuit breaker; only transient errors fail over
6. Usage metered in tokens and USD

## Run

```bash
pip install -r requirements.txt
pytest -q
uvicorn gateway.api:app --reload
curl -H "x-api-key: dev-key-acme" -H "content-type: application/json" \
     -d '{"prompt":"hello"}' localhost:8000/v1/completions
```

## Design decisions

- **Breakers per provider, not global.** One bad provider should not take down the rest.
- **Permanent errors (4xx) are not failed over.** Retrying a malformed request on another provider wastes money and hides the bug.
- **Cache before provider.** A cache hit costs nothing and skips rate-limit tokens for the provider, but still counts against the tenant's rate limit.
- **Injected clocks.** Every time-based behavior (breakers, buckets, TTL) is testable without sleeping.

## Known limits

- In-memory state. Rate limits, budgets and cache reset on restart and are not shared across replicas. Production would use Redis with atomic scripts.
- The Anthropic adapter is covered by mocked-transport tests only; the echo provider runs in tests.
- Prices are a single flat rate; real pricing is per model.
