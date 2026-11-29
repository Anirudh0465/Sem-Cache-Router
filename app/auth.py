# Who is calling: the bearer token that identifies a caller, and whether it is allowed.
#
# Shared by every route that needs a caller, so the rule is written once: a missing
# key is 401 MISSING_API_KEY, and when an allowlist is configured any other key is 401
# INVALID_API_KEY, compared in constant time.

from __future__ import annotations

import hmac

from fastapi import Request

from app.errors import GatewayError
from app.models import ErrorCode


def require_api_key(request: Request) -> str:
    """Return the caller's key, or refuse the request.

    The key is the identity a token budget is charged against. With an
    allowlist configured only those keys are accepted, compared in constant
    time, and any other is a 401 before the request does any work; without one
    any non-empty bearer token is accepted.
    """
    settings = request.app.state.settings
    header = request.headers.get("authorization", "")
    token = header.removeprefix("Bearer ").strip() if header.startswith("Bearer ") else ""

    allowed = settings.api_key_allowlist
    # An allowlist always requires a key, whatever require_api_key says.
    if not token and (settings.require_api_key or allowed):
        raise GatewayError(
            ErrorCode.MISSING_API_KEY,
            "No caller API key supplied. Send an Authorization: Bearer header.",
            status_code=401,
        )
    if allowed and not any(
        hmac.compare_digest(token.encode(), key.encode()) for key in allowed
    ):
        raise GatewayError(
            ErrorCode.INVALID_API_KEY,
            "That API key is not recognised.",
            status_code=401,
        )
    return token or "anonymous"
