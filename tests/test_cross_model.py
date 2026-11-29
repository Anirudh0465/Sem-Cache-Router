"""One answer, whichever model is asked, and one provider call for identical requests at once."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fakeredis import aioredis
from fastapi.testclient import TestClient

from app.cache.exact_cache import ExactCache
from app.cache.semantic_cache import SemanticCache
from app.config import Settings
from app.main import create_app
from app.providers.stub import StubProvider
from tests.conftest import FakeClock, MappingEmbedder, base_vector, unit_vector_at

AUTH = {"Authorization": "Bearer caller-key"}
STORED = "What is the capital of France?"
REWORDED = "Which city is the capital of France?"


def ask(client: TestClient, content: str, model: str = "model-a", *, no_cache: bool = False,
        expect: int = 200) -> Any:
    headers = {**AUTH, **({"Cache-Control": "no-cache"} if no_cache else {})}
    response = client.post(
        "/v1/chat/completions", headers=headers,
        json={"model": model, "messages": [{"role": "user", "content": content}]},
    )
    assert response.status_code == expect, response.text
    return response.json()


def rig(
    settings: Settings, redis: aioredis.FakeRedis, provider: StubProvider,
    semantic: SemanticCache | None = None, **overrides: Any,
) -> TestClient:
    app = create_app()
    app.state.settings = settings.model_copy(update=overrides)
    app.state.redis = redis
    app.state.provider = provider
    app.state.cache = ExactCache(redis, settings.cache_ttl_seconds)
    app.state.limiter = None
    app.state.semantic_cache = semantic
    return TestClient(app)


@pytest.fixture
def provider() -> StubProvider:
    return StubProvider()


@pytest.fixture
def shared(settings: Settings, fake_redis: aioredis.FakeRedis,
           provider: StubProvider) -> Iterator[TestClient]:
    with rig(settings, fake_redis, provider) as client:
        yield client


# --- a second model is served the first model's answer ---------------------------


def test_a_second_model_is_served_the_first_models_answer_and_billed_nothing(
    shared: TestClient, provider: StubProvider
) -> None:
    first = ask(shared, "what is olama", "model-a")
    second = ask(shared, "what is olama", "model-b")
    assert second["semcache_status"] == "exact_hit"
    assert provider.call_count == 1
    assert second["semcache_tokens"]["billed"] == 0
    assert second["semcache_tokens"]["saved"] == first["semcache_tokens"]["total"] > 0
    assert second["choices"] == first["choices"]


def test_every_answer_says_which_model_produced_it(shared: TestClient) -> None:
    first = ask(shared, "a question", "model-a")
    again = ask(shared, "a question", "model-b")
    assert first["semcache_answered_by"] == "model-a"
    assert again["semcache_answered_by"] == "model-a"


def test_a_bypass_asks_the_model_that_was_named(shared: TestClient, provider: StubProvider) -> None:
    ask(shared, "a question", "model-a")
    direct = ask(shared, "a question", "model-b", no_cache=True)
    assert direct["semcache_status"] == "bypass"
    assert direct["semcache_answered_by"] == "model-b"
    assert provider.call_count == 2


def test_with_sharing_off_each_model_keeps_its_own_answers(
    settings: Settings, fake_redis: aioredis.FakeRedis, provider: StubProvider
) -> None:
    with rig(settings, fake_redis, provider, cache_across_models=False) as client:
        ask(client, "a question", "model-a")
        other = ask(client, "a question", "model-b")
        assert other["semcache_status"] == "miss"
        assert other["semcache_answered_by"] == "model-b"
        assert ask(client, "a question", "model-a")["semcache_status"] == "exact_hit"
        assert provider.call_count == 2


# --- the same through the semantic tier ---------------------------------------


@pytest.fixture
def semantic_client(
    settings: Settings, fake_redis: aioredis.FakeRedis, provider: StubProvider,
    mapping_embedder: MappingEmbedder, chroma_factory: Callable[[], Any],
    collection_name: str, fake_clock: FakeClock,
) -> Iterator[TestClient]:
    mapping_embedder.register(STORED, base_vector())
    mapping_embedder.register(REWORDED, unit_vector_at(0.95))
    semantic = SemanticCache(chroma_factory, mapping_embedder, collection_name=collection_name,
                             ttl_seconds=60, threshold=0.90, clock=fake_clock)
    with rig(settings, fake_redis, provider, semantic) as client:
        yield client


def test_a_reworded_question_on_another_model_is_a_semantic_hit(
    semantic_client: TestClient, provider: StubProvider
) -> None:
    ask(semantic_client, STORED, "model-a")
    hit = ask(semantic_client, REWORDED, "model-b")
    assert hit["semcache_status"] == "semantic_hit"
    assert hit["semcache_answered_by"] == "model-a"
    assert hit["semcache_tokens"]["billed"] == 0
    assert provider.call_count == 1


# --- identical requests at the same moment share one call ----------------------


def concurrent(client: TestClient, questions: list[tuple[str, str]]) -> list[Any]:
    with ThreadPoolExecutor(max_workers=len(questions)) as pool:
        futures = [pool.submit(ask, client, q, m) for q, m in questions]
        return [f.result() for f in futures]


def test_five_identical_requests_at_once_make_one_provider_call(
    settings: Settings, fake_redis: aioredis.FakeRedis
) -> None:
    slow = StubProvider(latency_ms=400)
    with rig(settings, fake_redis, slow) as client:
        results = concurrent(client, [("same question", "model-a")] * 5)
        assert slow.call_count == 1
        statuses = sorted(r["semcache_status"] for r in results)
        assert statuses == ["exact_hit"] * 4 + ["miss"]
        assert sum(r["semcache_tokens"]["billed"] for r in results) == max(
            r["semcache_tokens"]["total"] for r in results)
        assert len({r["choices"][0]["message"]["content"] for r in results}) == 1
        assert client.app.state.inflight == {}  # type: ignore[attr-defined]


def test_the_same_question_on_two_models_at_once_is_also_one_call(
    settings: Settings, fake_redis: aioredis.FakeRedis
) -> None:
    slow = StubProvider(latency_ms=400)
    with rig(settings, fake_redis, slow) as client:
        concurrent(client, [("same question", "model-a"), ("same question", "model-b")])
        assert slow.call_count == 1


def test_different_questions_at_once_do_not_wait_for_each_other(
    settings: Settings, fake_redis: aioredis.FakeRedis
) -> None:
    slow = StubProvider(latency_ms=300)
    with rig(settings, fake_redis, slow) as client:
        concurrent(client, [("first question", "model-a"), ("second question", "model-a")])
        assert slow.call_count == 2


def test_a_failed_leader_stores_nothing_so_a_waiting_request_asks_for_itself(
    settings: Settings, fake_redis: aioredis.FakeRedis
) -> None:
    flaky = StubProvider(latency_ms=300, fail_times=1)
    with rig(settings, fake_redis, flaky) as client:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(client.post, "/v1/chat/completions", headers=AUTH, json={
                "model": "model-a", "messages": [{"role": "user", "content": "same question"}]})
                for _ in range(2)]
            codes = sorted(f.result().status_code for f in futures)
        assert codes == [200, 502]
        assert flaky.call_count == 2
        assert client.app.state.inflight == {}  # type: ignore[attr-defined]
        assert ask(client, "same question")["semcache_status"] == "exact_hit"


# --- the model named in an answer is the one that produced it ------------------


def test_a_routed_request_names_the_model_that_actually_answered(
    settings: Settings, fake_redis: aioredis.FakeRedis, provider: StubProvider
) -> None:
    with rig(settings, fake_redis, provider, routing_enabled=True,
             routing_cheap_model="cheap-model") as client:
        first = ask(client, "a short question", "model-a")
        assert first["semcache_answered_by"] == "cheap-model"
        again = ask(client, "a short question", "model-b")
        assert again["semcache_status"] == "exact_hit"
        assert again["semcache_answered_by"] == "cheap-model"


def test_different_questions_at_once_really_run_side_by_side(
    settings: Settings, fake_redis: aioredis.FakeRedis
) -> None:
    import time

    slow = StubProvider(latency_ms=500)
    with rig(settings, fake_redis, slow) as client:
        started = time.monotonic()
        concurrent(client, [("first question", "model-a"), ("second question", "model-a")])
        assert time.monotonic() - started < 0.95      # one after the other would take 1 s
