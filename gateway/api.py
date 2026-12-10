import os
from dataclasses import asdict

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .providers import EchoProvider
from .service import AllProvidersDown, BudgetExceeded, Gateway, RateLimited, TokenBucket

# API keys map to tenant ids. In production these come from a secret store, not code.
API_KEYS = {"dev-key-acme": "acme", "dev-key-globex": "globex"}
BUDGETS = {"acme": 5.00, "globex": 0.001}


def build_gateway() -> Gateway:
    return Gateway(
        providers=[EchoProvider()],
        rate_limiter=TokenBucket(capacity=20, rate=5),
        budgets_usd=BUDGETS,
    )


gateway = build_gateway()
app = FastAPI(title="LLM gateway", version="0.1.0")


def tenant_from_key(x_api_key: str = Header(default="")) -> str:
    tenant = API_KEYS.get(x_api_key)
    if tenant is None:
        raise HTTPException(status_code=401, detail="unknown API key")
    return tenant


class CompletionIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=20_000)
    model: str = "default"
    max_tokens: int = Field(default=256, ge=1, le=4096)


@app.post("/v1/completions")
def create_completion(body: CompletionIn, tenant: str = Depends(tenant_from_key)) -> dict:
    try:
        return gateway.complete(tenant, body.prompt, body.model, body.max_tokens)
    except RateLimited:
        raise HTTPException(status_code=429, detail="rate limit exceeded")
    except BudgetExceeded:
        raise HTTPException(status_code=402, detail="budget exhausted for tenant")
    except AllProvidersDown:
        raise HTTPException(status_code=503, detail="all providers unavailable")


@app.get("/v1/usage")
def usage(tenant: str = Depends(tenant_from_key)) -> dict:
    u = gateway.usage.get(tenant)
    return {"tenant": tenant, "budget_usd": BUDGETS.get(tenant, 0.0), **(asdict(u) if u else {})}
