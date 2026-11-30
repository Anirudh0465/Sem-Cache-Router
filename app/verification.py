# Checking that a stored answer fits a new question.
#
# Holds:
#   Verdict, whether two questions are the same and what asking cost in tokens
#   same_question(), the check: one short call to a model that answers YES or NO
#
# Why a check at all: a similarity score says how alike two sentences are, not whether
# they have the same answer. "whi jeff bezos" scores below the threshold against "who is
# jeff bezos", and "5 mg" scores above it against "50 mg". A model that reads both
# questions can tell them apart, for about forty tokens against the hundreds a fresh
# answer costs, and its cost is reported so the saving is never overstated. The check is
# worth its tokens when the stored answer is longer than the check; the receipt shows both.
#
# Why every failure means no: serving the wrong answer is worse than paying for the right
# one, so a check that raises, times out, or does not say YES is a refusal, and the
# question is answered afresh.

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from app.models import ChatCompletionRequest, Message

log = logging.getLogger("semcache.verification")

INSTRUCTIONS = (
    "Would one answer serve both questions? A different number, name, negation, direction "
    "or unit means NO; typos and wording do not. Reply YES or NO."
)

# Enough for the word and some room for a model that adds a full stop or a space.
REPLY_TOKENS = 8


@dataclass(frozen=True)
class Verdict:
    """Whether the two questions have one answer, and the tokens the asking cost."""

    same: bool
    tokens: int = 0


async def same_question(state: Any, model: str, stored: str, asked: str) -> Verdict:
    """Ask a model whether the stored question and the new one have the same answer."""
    request = ChatCompletionRequest(
        model=model,
        max_tokens=REPLY_TOKENS,
        messages=[
            Message(role="system", content=INSTRUCTIONS),
            Message(role="user", content=f"Question A: {stored}\nQuestion B: {asked}"),
        ],
    )
    try:
        completion = await asyncio.wait_for(
            state.router.complete(request), timeout=state.settings.provider_timeout_seconds
        )
    except Exception:
        log.warning("the match check could not be made; treating it as a no", exc_info=True)
        return Verdict(same=False)
    response = completion.response
    reply = (response.message.content or "").strip().upper()
    return Verdict(same=reply.startswith("YES"), tokens=response.usage.total_tokens)
