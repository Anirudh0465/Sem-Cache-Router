"""Attachments in a chat request, and what each request cost in tokens.

A PDF becomes text after the question; an image becomes a description and an estimate.
Either way the same cache machinery applies, with one change: the semantic tier embeds
the question alone and only matches entries made with the same files.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fakeredis import aioredis
from fastapi.testclient import TestClient

from app.attachments import STORE_PREFIX, Processed, augment, scope_of
from app.cache.exact_cache import ExactCache
from app.cache.semantic_cache import SemanticCache
from app.config import Settings
from app.limiter.admission import Admission, Reservation
from app.limiter.bucket import ReserveStatus
from app.main import create_app
from app.models import Message
from app.providers.stub import StubProvider
from tests.attachment_samples import pdf, png
from tests.conftest import FakeClock, MappingEmbedder, base_vector, unit_vector_at

AUTH = {"Authorization": "Bearer caller-key"}
POLICY = pdf(["Refunds are allowed within 30 days of purchase."])
OTHER = pdf(["Shipping takes five to seven business days."])
QUESTION = "What is the refund window?"
REWORDED = "How long do I have to ask for a refund?"


class RecordingLimiter:
    """Admits everything and remembers what it was asked to reserve."""

    def __init__(self) -> None:
        self.estimates: list[int] = []

    async def reserve(self, api_key: str, estimate: int) -> Admission:
        self.estimates.append(estimate)
        return Admission(ReserveStatus.ADMITTED, Reservation(api_key, estimate), 1000, 0)

    async def release(self, reservation: Reservation) -> None: ...

    async def reconcile(self, reservation: Reservation, actual: int) -> None: ...


class Rig:
    """The real app over fakes, with Tier 2 on in-memory Chroma, and helpers for the tests."""

    def __init__(self, client: TestClient, provider: StubProvider, embedder: MappingEmbedder,
                 redis: aioredis.FakeRedis, limiter: RecordingLimiter) -> None:
        self.client, self.provider, self.embedder = client, provider, embedder
        self.redis, self.limiter = redis, limiter

    def upload(self, data: bytes, name: str = "file.bin") -> dict[str, Any]:
        response = self.client.post("/v1/attachments", content=data,
                                    headers={**AUTH, "X-Filename": name})
        assert response.status_code == 201, response.text
        return response.json()  # type: ignore[no-any-return]

    def ask(self, content: str, *ids: str, no_cache: bool = False, expect: int = 200) -> Any:
        headers = {**AUTH, **({"Cache-Control": "no-cache"} if no_cache else {})}
        body: dict[str, Any] = {"model": "gpt-4o-mini",
                                "messages": [{"role": "user", "content": content}]}
        if ids:
            body["attachments"] = list(ids)
        response = self.client.post("/v1/chat/completions", json=body, headers=headers)
        assert response.status_code == expect, response.text
        return response.json()


@pytest.fixture
def rig(
    settings: Settings, fake_redis: aioredis.FakeRedis, mapping_embedder: MappingEmbedder,
    chroma_factory: Callable[[], Any], collection_name: str, fake_clock: FakeClock,
) -> Iterator[Rig]:
    provider, limiter = StubProvider(), RecordingLimiter()
    semantic = SemanticCache(chroma_factory, mapping_embedder, collection_name=collection_name,
                             ttl_seconds=60, threshold=0.90, clock=fake_clock)
    app = create_app()
    app.state.settings = settings
    app.state.redis = fake_redis
    app.state.provider = provider
    app.state.cache = ExactCache(fake_redis, settings.cache_ttl_seconds)
    app.state.semantic_cache = semantic
    app.state.limiter = limiter
    mapping_embedder.register(QUESTION, base_vector())
    mapping_embedder.register(REWORDED, unit_vector_at(0.95))
    with TestClient(app) as client:
        yield Rig(client, provider, mapping_embedder, fake_redis, limiter)


# --- the token report -------------------------------------------------------


def test_a_miss_is_billed_in_full_and_saves_nothing(rig: Rig) -> None:
    report = rig.ask("a plain question")["semcache_tokens"]
    assert report["billed"] == report["total"] > 0
    assert report["saved"] == 0 and report["files"] == [] and report["images"] == 0
    assert report["total"] == report["prompt"] + report["completion"]


def test_an_exact_hit_is_billed_nothing_and_saves_what_the_answer_cost(rig: Rig) -> None:
    first = rig.ask("a plain question")["semcache_tokens"]
    second = rig.ask("a plain question")
    assert second["semcache_status"] == "exact_hit"
    assert second["semcache_tokens"]["billed"] == 0
    assert second["semcache_tokens"]["saved"] == first["total"]


def test_a_semantic_hit_saves_the_original_answers_tokens(rig: Rig) -> None:
    first = rig.ask(QUESTION)["semcache_tokens"]
    hit = rig.ask(REWORDED)
    assert hit["semcache_status"] == "semantic_hit"
    report = hit["semcache_tokens"]
    assert (report["billed"], report["saved"]) == (0, first["total"])


def test_a_bypass_is_billed_like_a_miss(rig: Rig) -> None:
    rig.ask("a plain question")
    report = rig.ask("a plain question", no_cache=True)["semcache_tokens"]
    assert report["billed"] == report["total"] and report["saved"] == 0


def test_the_gateway_counts_tokens_billed_and_saved(rig: Rig) -> None:
    first = rig.ask("a plain question")["semcache_tokens"]["total"]
    rig.ask("a plain question")
    rig.ask("a plain question")
    metrics = rig.client.get("/metrics").json()
    assert metrics["tokens_billed_total"] == first
    assert metrics["tokens_saved_total"] == 2 * first
    text = rig.client.get("/metrics/prometheus").text
    assert f'semcache_tokens_total{{kind="billed"}} {first}' in text
    assert f'semcache_tokens_total{{kind="saved"}} {2 * first}' in text


# --- a PDF ------------------------------------------------------------------


def test_a_pdf_adds_its_text_to_the_prompt_and_is_listed(rig: Rig) -> None:
    plain = rig.ask(QUESTION)["semcache_tokens"]["prompt"]
    uploaded = rig.upload(POLICY, "policy.pdf")
    answer = rig.ask(QUESTION + " ", uploaded["id"])
    report = answer["semcache_tokens"]
    assert report["prompt"] > plain
    assert report["files"] == [{"id": uploaded["id"], "name": "policy.pdf", "kind": "pdf",
                                "tokens": uploaded["tokens"], "estimated": uploaded["estimated"]}]
    reply = answer["choices"][0]["message"]["content"]
    assert reply.endswith("(with 1 attachment)") and "Refunds are allowed" not in reply


def test_the_same_question_about_the_same_pdf_is_an_exact_hit_that_saves_its_tokens(
    rig: Rig,
) -> None:
    pdf_id = rig.upload(POLICY)["id"]
    first = rig.ask(QUESTION, pdf_id)
    second = rig.ask(QUESTION, pdf_id)
    assert (first["semcache_status"], second["semcache_status"]) == ("miss", "exact_hit")
    assert second["semcache_tokens"]["billed"] == 0
    assert second["semcache_tokens"]["saved"] == first["semcache_tokens"]["total"]
    assert rig.provider.call_count == 1


def test_a_different_question_about_the_same_pdf_is_not_served_the_first_answer(
    rig: Rig,
) -> None:
    pdf_id = rig.upload(POLICY)["id"]
    rig.ask(QUESTION, pdf_id)
    other = rig.ask("Who wrote this policy?", pdf_id)
    assert other["semcache_status"] == "miss"


def test_a_reworded_question_about_the_same_pdf_is_a_semantic_hit(rig: Rig) -> None:
    pdf_id = rig.upload(POLICY)["id"]
    rig.ask(QUESTION, pdf_id)
    hit = rig.ask(REWORDED, pdf_id)
    assert hit["semcache_status"] == "semantic_hit"
    assert hit["semcache_tokens"]["saved"] > 0


def test_the_same_question_about_a_different_pdf_is_a_miss(rig: Rig) -> None:
    rig.ask(QUESTION, rig.upload(POLICY)["id"])
    assert rig.ask(REWORDED, rig.upload(OTHER)["id"])["semcache_status"] == "miss"


def test_a_question_without_files_never_matches_an_answer_made_with_files(rig: Rig) -> None:
    rig.ask(QUESTION, rig.upload(POLICY)["id"])
    assert rig.ask(REWORDED)["semcache_status"] == "miss"


def test_a_question_with_files_never_matches_an_answer_made_without_them(rig: Rig) -> None:
    rig.ask(QUESTION)
    assert rig.ask(REWORDED, rig.upload(POLICY)["id"])["semcache_status"] == "miss"


def test_the_order_files_are_attached_in_does_not_matter_to_the_semantic_tier(rig: Rig) -> None:
    first, second = rig.upload(POLICY)["id"], rig.upload(OTHER)["id"]
    rig.ask(QUESTION, first, second)
    assert rig.ask(REWORDED, second, first)["semcache_status"] == "semantic_hit"


# --- an image ---------------------------------------------------------------


def test_an_image_adds_its_estimated_tokens_to_the_report(rig: Rig) -> None:
    uploaded = rig.upload(png(1024, 1024), "photo.png")
    plain = rig.ask("a plain question")["semcache_tokens"]
    report = rig.ask("What is in this picture?", uploaded["id"])["semcache_tokens"]
    assert uploaded["tokens"] == 765 and report["images"] == 765
    assert report["total"] == report["prompt"] + report["completion"] + 765
    assert report["files"][0]["estimated"] is True and report["files"][0]["kind"] == "image"
    assert report["billed"] == report["total"] and plain["images"] == 0


def test_a_repeated_image_question_saves_the_image_tokens_too(rig: Rig) -> None:
    image_id = rig.upload(png(1024, 1024))["id"]
    first = rig.ask("What is in this picture?", image_id)["semcache_tokens"]
    again = rig.ask("What is in this picture?", image_id)["semcache_tokens"]
    assert again["billed"] == 0 and again["saved"] == first["total"] and again["images"] == 765


def test_the_same_question_about_two_different_images_is_two_requests(rig: Rig) -> None:
    rig.ask("What is this?", rig.upload(png(300, 200))["id"])
    other = rig.ask("What is this?", rig.upload(png(300, 201))["id"])
    assert other["semcache_status"] == "miss"


def test_the_rate_limit_estimate_includes_the_image(rig: Rig) -> None:
    rig.ask("What is this?")
    image_id = rig.upload(png(1024, 1024))["id"]
    rig.ask("What is this?", image_id)
    plain, with_image = rig.limiter.estimates
    assert with_image - plain >= 765


# --- refusals ---------------------------------------------------------------


def test_an_unknown_or_expired_attachment_is_a_400_that_says_to_upload_again(rig: Rig) -> None:
    body = rig.ask(QUESTION, "0" * 64, expect=400)
    assert body["error"]["code"] == "INVALID_REQUEST"
    assert "Upload it again" in body["error"]["message"]


async def test_an_attachment_that_expired_between_upload_and_chat_is_refused(rig: Rig) -> None:
    uploaded = rig.upload(POLICY)
    await rig.redis.delete(f"{STORE_PREFIX}{uploaded['id']}")
    assert "expired" in rig.ask(QUESTION, uploaded["id"], expect=400)["error"]["message"]


def test_more_than_five_attachments_is_refused(rig: Rig) -> None:
    rig.ask(QUESTION, *[str(n) * 64 for n in range(6)], expect=400)


def test_the_same_id_twice_counts_once(rig: Rig) -> None:
    pdf_id = rig.upload(POLICY)["id"]
    answer = rig.ask(QUESTION, pdf_id, pdf_id)
    assert len(answer["semcache_tokens"]["files"]) == 1


def test_a_refused_request_never_reaches_the_provider(rig: Rig) -> None:
    rig.ask(QUESTION, "f" * 64, expect=400)
    assert rig.provider.call_count == 0


# --- the pure parts ---------------------------------------------------------


def processed(kind: str, **fields: Any) -> Processed:
    defaults: dict[str, Any] = {"id": "ab" * 32, "kind": kind, "filename": "f", "bytes": 10,
                                "tokens": 5, "estimated": False}
    return Processed(**{**defaults, **fields})


def test_scope_is_empty_without_files_and_ignores_order_and_repeats() -> None:
    assert scope_of([]) == ""
    assert scope_of(["a", "b"]) == scope_of(["b", "a"]) == scope_of(["b", "a", "a"])
    assert scope_of(["a"]) != scope_of(["b"]) and len(scope_of(["a"])) == 16


def test_nothing_is_added_without_files() -> None:
    messages = [Message(role="user", content="hello")]
    assert augment(messages, []) is messages


def test_a_pdf_follows_the_question_and_an_image_is_described() -> None:
    messages = [Message(role="user", content="What does it say?")]
    files = [processed("pdf", filename="a.pdf", pages=2, text="Page text."),
             processed("image", filename="b.png", width=40, height=30)]
    content = augment(messages, files)[0].content
    header = "[Attachment 1: a.pdf, PDF, 2 pages]\nPage text."
    assert content.startswith(f"What does it say?\n\n{header}")
    assert "[Attachment 2: b.png, image 40x30, id abababababab]" in content
    assert messages[0].content == "What does it say?"      # the input is not changed


def test_files_go_into_the_last_user_message() -> None:
    messages = [Message(role="user", content="first"), Message(role="assistant", content="ok"),
                Message(role="user", content="second"), Message(role="assistant", content="ok")]
    result = augment(messages, [processed("pdf", text="T", pages=1)])
    assert result[0].content == "first" and "Attachment" in result[2].content
    assert result[3].content == "ok"


def test_a_pdf_with_no_text_says_so() -> None:
    result = augment([Message(role="user", content="q")], [processed("pdf", text="", pages=1)])
    assert "(no readable text)" in result[0].content


@pytest.mark.parametrize(("content", "answer"), [
    ("plain", "Stub answer to: plain"),
    ("q\n\n[Attachment 1: a.pdf, PDF, 1 pages]\ntext", "Stub answer to: q (with 1 attachment)"),
    ("q\n\n[Attachment 1: a]\nx\n\n[Attachment 2: b]\ny", "Stub answer to: q (with 2 attachments)"),
])
async def test_the_stub_answers_the_question_and_counts_the_files(
    content: str, answer: str
) -> None:
    from app.models import ChatCompletionRequest

    request = ChatCompletionRequest(model="m", messages=[Message(role="user", content=content)])
    assert (await StubProvider().complete(request)).message.content == answer


# --- the estimate made before the call --------------------------------------


def test_every_answer_reports_what_was_reserved_up_front(rig: Rig) -> None:
    miss = rig.ask("a plain question")["semcache_tokens"]
    hit = rig.ask("a plain question")["semcache_tokens"]
    bypass = rig.ask("a plain question", no_cache=True)["semcache_tokens"]
    assert rig.limiter.estimates == [miss["estimated"], hit["estimated"], bypass["estimated"]]
    assert all(isinstance(r["estimated"], int) and r["estimated"] > 0 for r in (miss, hit, bypass))


def test_the_estimate_counts_attached_images_too(rig: Rig) -> None:
    plain = rig.ask("a plain question")["semcache_tokens"]["estimated"]
    image_id = rig.upload(png(1024, 1024), "p.png")["id"]
    with_image = rig.ask("a plain question", image_id)
    assert with_image["semcache_tokens"]["estimated"] >= plain + 765
