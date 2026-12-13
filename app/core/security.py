"""API-key auth and per-client rate limiting.

Auth: when API_KEYS is set (comma-separated), protected endpoints
require a matching ``X-API-Key`` header or ``Authorization: Bearer``
token. When unset, auth is disabled and a warning is logged at
startup — convenient locally, never for a public deployment.
Health and metrics stay open for probes and Prometheus scraping.

Rate limiting: a token bucket per client (API key when present,
otherwise client IP), sized by RATE_LIMIT_PER_MINUTE.
"""

from __future__ import annotations

import hmac
import os
import threading
import time

from fastapi import Request
from fastapi.responses import JSONResponse

from app.core.logging import get_logger

logger = get_logger(__name__)

OPEN_PATHS = {"/", "/health", "/metrics", "/docs", "/openapi.json", "/redoc"}


def _configured_keys() -> set[str]:
    raw = os.environ.get("API_KEYS", "")
    return {key.strip() for key in raw.split(",") if key.strip()}


def _presented_key(request: Request) -> str | None:
    header = request.headers.get("x-api-key")
    if header:
        return header
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


class TokenBucket:
    """Thread-safe token bucket refilling at a fixed per-minute rate."""

    def __init__(self, per_minute: int) -> None:
        self.capacity = float(per_minute)
        self.refill_per_second = per_minute / 60.0
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, updated = self._buckets.get(client, (self.capacity, now))
            tokens = min(
                self.capacity, tokens + (now - updated) * self.refill_per_second
            )
            if tokens < 1.0:
                self._buckets[client] = (tokens, now)
                return False
            self._buckets[client] = (tokens - 1.0, now)
            return True


def install_security(app) -> None:
    """Add auth + rate-limit middleware to the FastAPI app."""
    keys = _configured_keys()
    if not keys:
        logger.warning(
            "API_KEYS is not set: authentication is DISABLED. "
            "Set API_KEYS before exposing this service."
        )
    per_minute = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "60"))
    bucket = TokenBucket(per_minute)

    @app.middleware("http")
    async def _security(request: Request, call_next):
        if request.url.path in OPEN_PATHS:
            return await call_next(request)

        presented = _presented_key(request)
        if keys and not (
            presented and any(hmac.compare_digest(presented, key) for key in keys)
        ):
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "code": "unauthorized",
                        "message": "Missing or invalid API key",
                    }
                },
            )

        client = presented or (
            request.client.host if request.client else "unknown"
        )
        if per_minute > 0 and not bucket.allow(client):
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "code": "rate_limited",
                        "message": "Rate limit exceeded, slow down",
                    }
                },
                headers={"Retry-After": "60"},
            )
        return await call_next(request)
