"""Rate limiting middleware"""

import ipaddress
import logging
import time
from collections import defaultdict
from typing import Optional

import jwt
from config import settings
from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)

# Hard cap on per-client buckets. Each bucket is tiny, but keying by an
# attacker-controlled value (the old implementation used the raw
# Authorization header) let a caller mint unlimited keys and grow this dict
# without bound. The cap bounds memory; the window prune below keeps it small
# in normal use.
MAX_TRACKED_CLIENTS = 10_000


def _verified_user_id(request: Request) -> Optional[str]:
    """The JWT subject, but only when the token actually verifies.

    The old middleware used the raw `Authorization: Bearer ...` string as the
    bucket key. Any caller could rotate a random token per request to get a
    fresh bucket, a complete rate-limit bypass, and every distinct header
    was retained forever. Verification is cheap (HS256) and the unverified
    path fails back to the client IP, which the caller cannot rotate as
    easily.
    """
    header = request.headers.get("Authorization")
    if not header or not header.startswith("Bearer "):
        return None
    token = header[7:].strip()
    if not token:
        return None
    try:
        payload = jwt.decode(token, settings.JWT_SECRET, algorithms=[settings.JWT_ALGORITHM])
    except Exception:
        return None
    subject = payload.get("user_id") or payload.get("sub")
    return str(subject) if subject else None


def _forwarded_ip(request: Request) -> Optional[str]:
    """The real client IP Caddy appended to X-Forwarded-For.

    Caddy is the only ingress in production (the api service publishes no
    host port), so the last entry is the peer Caddy saw. Earlier entries are
    client-supplied and spoofable. Reject non-IPs so a garbage header falls
    back to request.client.host instead of becoming an unbounded key.
    """
    raw = request.headers.get("X-Forwarded-For")
    if not raw:
        return None
    try:
        return str(ipaddress.ip_address(raw.split(",")[-1].strip()))
    except ValueError:
        return None


def client_identity(request: Request) -> str:
    """A stable rate-limit bucket key: verified user, else client IP."""
    user_id = _verified_user_id(request)
    if user_id:
        return f"user:{user_id}"
    host = _forwarded_ip(request) or (request.client.host if request.client else "unknown")
    return f"ip:{host}"


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limiting middleware"""

    def __init__(self, app):
        super().__init__(app)
        self.requests: dict[str, list[float]] = defaultdict(list)
        self._last_prune = 0.0

    def _prune(self, now: float) -> None:
        """Drop buckets whose newest request is outside the window.

        Called at most once per window. The old code only cleaned the bucket
        of a client that happened to return, so every IP/token ever seen
        stayed in memory.
        """
        if now - self._last_prune < settings.RATE_LIMIT_WINDOW:
            return
        self._last_prune = now
        cutoff = now - settings.RATE_LIMIT_WINDOW
        for key in [k for k, times in self.requests.items() if not times or times[-1] <= cutoff]:
            self.requests.pop(key, None)
        if len(self.requests) > MAX_TRACKED_CLIENTS:
            newest = sorted(self.requests, key=lambda k: self.requests[k][-1], reverse=True)[:MAX_TRACKED_CLIENTS]
            keep = set(newest)
            for key in [k for k in self.requests if k not in keep]:
                self.requests.pop(key, None)

    async def dispatch(self, request: Request, call_next):
        """Check rate limit before processing request"""

        client_id = client_identity(request)

        now = time.time()
        self._prune(now)
        window_start = now - settings.RATE_LIMIT_WINDOW

        # Clean old requests for this client.
        recent = [req_time for req_time in self.requests.get(client_id, []) if req_time > window_start]
        self.requests[client_id] = recent

        if len(recent) >= settings.RATE_LIMIT_REQUESTS:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": "Rate limit exceeded",
                    "detail": (
                        f"Maximum {settings.RATE_LIMIT_REQUESTS} requests " f"per {settings.RATE_LIMIT_WINDOW} seconds"
                    ),
                },
            )

        recent.append(now)
        self.requests[client_id] = recent
        # Bound memory even inside a single window: an attacker fanning out
        # across many IPs can add keys faster than the once-per-window prune.
        # Evicting one arbitrary key is cheap and only touches over-cap state.
        while len(self.requests) > MAX_TRACKED_CLIENTS:
            self.requests.pop(next(iter(self.requests)), None)

        response = await call_next(request)

        response.headers["X-RateLimit-Limit"] = str(settings.RATE_LIMIT_REQUESTS)
        response.headers["X-RateLimit-Remaining"] = str(max(0, settings.RATE_LIMIT_REQUESTS - len(recent)))
        response.headers["X-RateLimit-Reset"] = str(int(window_start + settings.RATE_LIMIT_WINDOW))

        return response
