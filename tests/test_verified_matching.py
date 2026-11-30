"""A similar stored question is checked before its answer is served, and the check is billed."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fakeredis import aioredis
from fastapi.testclient import TestClient

from app.cache.exact_cache import ExactCache
from app.cache.semantic_cache import SemanticCache
from app.config import Settings
from app.main import create_app
from app.models import ChatCompletionRequest, Message, ProviderResponse
from app.providers.stub import StubProvider
from app.verification import INSTRUCTIONS
from tests.conftest import FakeClock, MappingEmbedder, base_vector, unit_vector_at

AUTH = {"Authorization": "Bearer caller-key"}
STORED = "who is jeff bezos"
TYPO = "whi jeff bezos"                  # inside the band: below the threshold, above the floor
LOOKALIKE = "who is jeff bozos"          # above the threshold, and a different person
FAR = "who is elon musk"                 # below the floor
IDENTICAL = "who is Jeff Bezos"          # the same words, cased differently
SWAPPED = "who is bezos jeff"            # the same words in another order: scores like a copy


class Checker(StubProvider):
    """Answers questions like the stub, and answers the match check from a script."""

    def __init__(self) -> None:
        super().__init__()
        self.replies: list[str] = []
        self.checks: list[ChatCompletionRequest] = []
        self.answers = 0
        self.fail_checks = False

    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse:
        if request.messages[0].content != INSTRUCTIONS:
            self.answers += 1
            return await super().complete(request)
        self.checks.append(request)
        if self.fail_checks:
            raise RuntimeError("the verifier is down")
        reply = self.replies.pop(0) if self.replies else "NO"
        response = await super().complete(request)
        return response.model_copy(update={"message": Message(role="assistant", content=reply)})


@pytest.fixture
def provider() -> Checker:
    return Checker()


def build(
    settings: Settings, redis: aioredis.FakeRedis, provider: Checker, semantic: SemanticCache,
    **overrides: Any,
) -> TestClient:
    app = create_app()
    app.state.settings = settings.model_copy(update={"semantic_verify": True, **overrides})
    app.state.redis = redis
    app.state.provider = provider
    app.state.cache = ExactCache(redis, settings.cache_ttl_seconds)
    app.state.limiter = None
    app.state.semantic_cache = semantic
    return TestClient(app)


@pytest.fixture
def semantic(
    chroma_factory: Callable[[], Any], mapping_embedder: MappingEmbedder, collection_name: str,
    fake_clock: FakeClock,
) -> SemanticCache:
    for text, cosine in ((STORED, None), (TYPO, 0.82), (LOOKALIKE, 0.94), (FAR, 0.5),
                         (IDENTICAL, 0.999), (SWAPPED, 0.998)):
        mapping_embedder.register(text, base_vector() if cosine is None else unit_vector_at(cosine))
    return SemanticCache(chroma_factory, mapping_embedder, collection_name=collection_name,
                         ttl_seconds=60, threshold=0.90, verify_floor=0.75, clock=fake_clock)


@pytest.fixture
def client(settings: Settings, fake_redis: aioredis.FakeRedis, provider: Checker,
           semantic: SemanticCache) -> Iterator[TestClient]:
    with build(settings, fake_redis, provider, semantic) as test_client:
        yield test_client


def ask(client: TestClient, content: str, *, system: str | None = None) -> Any:
    messages = [{"role": "user", "content": content}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    response = client.post("/v1/chat/completions", headers=AUTH,
                           json={"model": "gpt-4o-mini", "messages": messages})
    assert response.status_code == 200, response.text
    return response.json()


# --- a match in the band is checked ------------------------------------------------


def test_a_confirmed_typo_is_served_the_stored_answer_and_billed_only_the_check(
    client: TestClient, provider: Checker
) -> None:
    first = ask(client, STORED)
    provider.replies = ["YES"]
    hit = ask(client, TYPO)
    assert hit["semcache_status"] == "semantic_hit" and hit["semcache_check"] == "confirmed"
    report = hit["semcache_tokens"]
    assert report["verification"] > 0 and report["billed"] == report["verification"]
    assert report["saved"] == first["semcache_tokens"]["total"]
    assert provider.answers == 1 and len(provider.checks) == 1
    assert hit["choices"] == first["choices"]


def test_the_check_is_shown_both_questions(client: TestClient, provider: Checker) -> None:
    ask(client, STORED)
    provider.replies = ["YES"]
    ask(client, TYPO)
    sent = provider.checks[0].messages[1].content
    assert STORED in sent and TYPO in sent


def test_a_refused_match_is_answered_afresh_and_the_check_is_billed(
    client: TestClient, provider: Checker
) -> None:
    ask(client, STORED)
    provider.replies = ["NO"]
    fresh = ask(client, TYPO)
    assert fresh["semcache_status"] == "miss" and fresh["semcache_check"] == "rejected"
    report = fresh["semcache_tokens"]
    assert report["verification"] > 0
    assert report["billed"] == report["total"] + report["verification"]
    assert provider.answers == 2


def test_a_match_below_the_floor_is_not_checked(client: TestClient, provider: Checker) -> None:
    ask(client, STORED)
    other = ask(client, FAR)
    assert other["semcache_status"] == "miss" and other["semcache_check"] is None
    assert provider.checks == []


def test_the_same_words_need_no_check(
    client: TestClient, provider: Checker
) -> None:
    ask(client, STORED)
    hit = ask(client, IDENTICAL)
    assert hit["semcache_status"] == "semantic_hit" and hit["semcache_check"] is None
    assert hit["semcache_tokens"]["verification"] == 0 and provider.checks == []


def test_a_look_alike_above_the_threshold_is_caught_when_the_check_says_no(
    client: TestClient, provider: Checker
) -> None:
    ask(client, STORED)
    provider.replies = ["NO"]
    caught = ask(client, LOOKALIKE)
    assert caught["semcache_status"] == "miss" and caught["semcache_check"] == "rejected"


def test_without_verification_the_band_is_a_plain_miss_and_the_look_alike_slips_through(
    settings: Settings, fake_redis: aioredis.FakeRedis, provider: Checker,
    chroma_factory: Callable[[], Any], mapping_embedder: MappingEmbedder,
    collection_name: str, fake_clock: FakeClock,
) -> None:
    for text, cosine in ((STORED, None), (TYPO, 0.82), (LOOKALIKE, 0.94)):
        mapping_embedder.register(text, base_vector() if cosine is None else unit_vector_at(cosine))
    plain = SemanticCache(chroma_factory, mapping_embedder, collection_name=collection_name,
                          ttl_seconds=60, threshold=0.90, clock=fake_clock)
    with build(settings, fake_redis, provider, plain, semantic_verify=False) as client:
        ask(client, STORED)
        assert ask(client, TYPO)["semcache_status"] == "miss"
        assert ask(client, LOOKALIKE)["semcache_status"] == "semantic_hit"
        assert provider.checks == []


# --- a check that cannot be made counts as no ---------------------------------------


def test_a_verifier_that_fails_means_no_and_the_request_still_succeeds(
    client: TestClient, provider: Checker
) -> None:
    ask(client, STORED)
    provider.fail_checks = True
    result = ask(client, TYPO)
    assert result["semcache_status"] == "miss" and result["semcache_check"] == "rejected"
    assert result["semcache_tokens"]["verification"] == 0


@pytest.mark.parametrize("reply", ["maybe", "", "No, they differ", "Probably yes"])
def test_a_reply_that_is_not_yes_means_no(client: TestClient, provider: Checker,
                                          reply: str) -> None:
    ask(client, STORED)
    provider.replies = [reply]
    assert ask(client, TYPO)["semcache_status"] == "miss"


def test_the_verifier_model_can_be_named(
    settings: Settings, fake_redis: aioredis.FakeRedis, provider: Checker, semantic: SemanticCache
) -> None:
    with build(settings, fake_redis, provider, semantic,
               semantic_verifier_model="checker-model") as client:
        ask(client, STORED)
        ask(client, TYPO)
        assert provider.checks[0].model == "checker-model"


def test_the_asked_model_does_the_check_when_none_is_named(
    client: TestClient, provider: Checker
) -> None:
    ask(client, STORED)
    ask(client, TYPO)
    assert provider.checks[0].model == "gpt-4o-mini"


# --- a confirmed wording is remembered ----------------------------------------------


def test_a_confirmed_wording_is_remembered_so_asking_it_again_needs_no_check(
    client: TestClient, provider: Checker
) -> None:
    ask(client, STORED)
    provider.replies = ["YES"]
    ask(client, TYPO)
    again = ask(client, TYPO)
    assert again["semcache_status"] == "semantic_hit"
    assert again["semcache_tokens"]["verification"] == 0
    assert len(provider.checks) == 1 and provider.answers == 1


def test_a_refused_wording_is_not_remembered(client: TestClient, provider: Checker) -> None:
    ask(client, STORED)
    provider.replies = ["NO", "NO"]
    ask(client, TYPO)
    ask(client, LOOKALIKE)
    assert len(provider.checks) == 2


# --- instructions are scope, not meaning --------------------------------------------


def test_instructions_are_kept_out_of_what_is_compared(
    client: TestClient, mapping_embedder: MappingEmbedder
) -> None:
    ask(client, STORED, system="Answer concisely, in at most four sentences.")
    assert all("Answer concisely" not in text for text in mapping_embedder.calls)
    assert STORED in mapping_embedder.calls


def test_a_similar_question_under_the_same_instructions_is_a_candidate(
    client: TestClient, provider: Checker
) -> None:
    note = "Answer concisely."
    ask(client, STORED, system=note)
    provider.replies = ["YES"]
    assert ask(client, TYPO, system=note)["semcache_status"] == "semantic_hit"


def test_different_instructions_never_share_an_answer(
    client: TestClient, provider: Checker
) -> None:
    ask(client, STORED, system="Answer concisely.")
    other = ask(client, TYPO, system="Answer like a pirate.")
    assert other["semcache_status"] == "miss" and other["semcache_check"] is None
    assert ask(client, TYPO)["semcache_status"] == "miss"
    assert provider.checks == []


# --- the guard and the counters -------------------------------------------------------


def test_the_negation_guard_still_refuses_a_candidate_before_any_check(
    settings: Settings, fake_redis: aioredis.FakeRedis, provider: Checker,
    chroma_factory: Callable[[], Any], mapping_embedder: MappingEmbedder,
    collection_name: str, fake_clock: FakeClock,
) -> None:
    mapping_embedder.register("is the store open", base_vector())
    mapping_embedder.register("is the store not open", unit_vector_at(0.85))
    guarded = SemanticCache(chroma_factory, mapping_embedder, collection_name=collection_name,
                            ttl_seconds=60, threshold=0.90, negation_guard=True,
                            verify_floor=0.75, clock=fake_clock)
    with build(settings, fake_redis, provider, guarded) as client:
        ask(client, "is the store open")
        provider.replies = ["YES"]
        assert ask(client, "is the store not open")["semcache_status"] == "miss"
        assert provider.checks == []


def test_the_counters_say_how_many_checks_agreed_and_how_many_refused(
    client: TestClient, provider: Checker
) -> None:
    ask(client, STORED)
    provider.replies = ["YES", "NO"]
    ask(client, TYPO)
    ask(client, LOOKALIKE)
    snapshot = client.app.state.metrics.snapshot()  # type: ignore[attr-defined]
    assert snapshot["tier2_verified"] == 1 and snapshot["tier2_rejected"] == 1
    assert "semcache_tier2_verified_total 1" in client.get("/metrics/prometheus").text


def test_the_floor_must_sit_below_the_threshold() -> None:
    with pytest.raises(ValueError, match="semantic_verify_floor"):
        Settings(semantic_verify=True, semantic_verify_floor=0.95, similarity_threshold=0.90)


# --- the cache and the pipeline, one piece at a time ------------------------------------


async def test_the_cache_returns_a_match_in_the_band_as_a_candidate_not_a_hit(
    semantic: SemanticCache,
) -> None:
    await semantic.add("m", [Message(role="user", content=STORED)], "entry-1", {"id": "x"})
    result = await semantic.search_with_status("m", [Message(role="user", content=TYPO)])
    assert result.hit is None and result.candidate is not None
    assert 0.75 <= result.candidate.similarity < 0.90
    assert result.candidate.stored_question == STORED
    above = await semantic.search_with_status("m", [Message(role="user", content=LOOKALIKE)])
    assert above.hit is not None and above.candidate is None
    far = await semantic.search_with_status("m", [Message(role="user", content=FAR)])
    assert far.hit is None and far.candidate is None


async def test_a_cache_without_a_floor_has_no_candidates(
    chroma_factory: Callable[[], Any], mapping_embedder: MappingEmbedder,
    collection_name: str, fake_clock: FakeClock,
) -> None:
    mapping_embedder.register(STORED, base_vector())
    mapping_embedder.register(TYPO, unit_vector_at(0.82))
    plain = SemanticCache(chroma_factory, mapping_embedder, collection_name=collection_name,
                          ttl_seconds=60, threshold=0.90, clock=fake_clock)
    await plain.add("m", [Message(role="user", content=STORED)], "entry-1", {"id": "x"})
    result = await plain.search_with_status("m", [Message(role="user", content=TYPO)])
    assert result.hit is None and result.candidate is None


async def test_a_refusal_stands_when_the_same_request_looks_again(
    client: TestClient, provider: Checker
) -> None:
    from app.api.chat import _checked
    from app.attachments import Attached
    from app.cache.semantic_cache import SemanticHit
    from app.models import ChatCompletionRequest
    from app.telemetry.request_record import RequestOutcome

    message = Message(role="user", content=TYPO)
    payload = ChatCompletionRequest(model="gpt-4o-mini", messages=[message])
    attached = Attached(files=[], question=[message], scope="")
    match = SemanticHit(response_body={}, similarity=0.82, entry_id="e", stored_question=STORED)
    outcome = RequestOutcome(request_id="r", provider="stub", model="gpt-4o-mini")
    outcome.check = "rejected"
    state = client.app.state  # type: ignore[attr-defined]
    assert await _checked(state, payload, attached, outcome, match) is None
    assert provider.checks == []


def test_the_same_words_in_another_order_are_still_checked_however_alike_they_score(
    client: TestClient, provider: Checker
) -> None:
    ask(client, STORED)
    provider.replies = ["NO"]
    swapped = ask(client, SWAPPED)
    assert swapped["semcache_status"] == "miss" and swapped["semcache_check"] == "rejected"
    assert len(provider.checks) == 1
