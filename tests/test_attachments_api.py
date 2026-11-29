"""POST /v1/attachments: upload a file, learn what it is and costs, and have it kept."""

from __future__ import annotations

from typing import Any

import pytest
from fakeredis import aioredis
from fastapi.testclient import TestClient

from app.attachments import STORE_PREFIX, AttachmentStore
from app.config import Settings
from app.main import create_app
from tests.attachment_samples import pdf, png

AUTH = {"Authorization": "Bearer caller-key", "X-Filename": "policy.pdf"}


def upload(client: TestClient, data: bytes, **headers: str) -> Any:
    return client.post("/v1/attachments", content=data, headers={**AUTH, **headers})


def test_a_pdf_is_read_counted_and_kept(client: TestClient) -> None:
    response = upload(client, pdf(["Refunds are allowed within 30 days of purchase."]))
    body = response.json()
    assert response.status_code == 201
    assert (body["kind"], body["filename"], body["pages"]) == ("pdf", "policy.pdf", 1)
    assert body["tokens"] > 0 and len(body["id"]) == 64
    assert "text" not in body            # the text stays on the gateway


def test_an_image_is_sized_and_counted_as_an_estimate(client: TestClient) -> None:
    body = upload(client, png(1024, 1024), **{"X-Filename": "photo.png"}).json()
    assert (body["kind"], body["width"], body["height"]) == ("image", 1024, 1024)
    assert body["tokens"] == 765 and body["estimated"] is True


async def test_what_was_uploaded_can_be_loaded_again(
    client: TestClient, fake_redis: aioredis.FakeRedis, settings: Settings
) -> None:
    body = upload(client, pdf(["Warranty claims need a receipt."])).json()
    stored = await AttachmentStore(fake_redis, settings.cache_ttl_seconds).get(body["id"])
    assert stored is not None and "Warranty claims need a receipt." in stored.text
    assert await fake_redis.ttl(f"{STORE_PREFIX}{body['id']}") > 0


async def test_an_unknown_id_loads_as_nothing(
    fake_redis: aioredis.FakeRedis, settings: Settings
) -> None:
    assert await AttachmentStore(fake_redis, 60).get("0" * 64) is None


def test_the_same_file_twice_is_the_same_id(client: TestClient) -> None:
    first, second = upload(client, png(20, 20)), upload(client, png(20, 20))
    assert first.json()["id"] == second.json()["id"]
    assert upload(client, png(20, 21)).json()["id"] != first.json()["id"]


@pytest.mark.parametrize("data", [b"plain text", b"\x00\x01\x02\x03"])
def test_a_file_of_an_unknown_kind_is_415(client: TestClient, data: bytes) -> None:
    response = upload(client, data)
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_a_broken_pdf_is_400_with_a_reason(client: TestClient) -> None:
    response = upload(client, b"%PDF-1.4\nbroken")
    assert response.status_code == 400
    assert "PDF" in response.json()["error"]["message"]


def test_an_empty_upload_is_400(client: TestClient) -> None:
    assert upload(client, b"").status_code == 400


def test_without_a_key_the_upload_is_refused(client: TestClient) -> None:
    response = client.post("/v1/attachments", content=png(5, 5))
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "MISSING_API_KEY"


def test_a_key_off_the_allowlist_is_refused(client: TestClient, settings: Settings) -> None:
    client.app.state.settings = settings.model_copy(update={"allowed_api_keys": "team-a"})  # type: ignore[attr-defined]
    assert upload(client, png(5, 5)).status_code == 401


def test_an_upload_has_its_own_larger_size_cap(client: TestClient, settings: Settings) -> None:
    client.app.state.settings = settings.model_copy(  # type: ignore[attr-defined]
        update={"max_request_bytes": 1000, "max_attachment_bytes": 5000}
    )
    medium = png(60, 60)        # a few hundred bytes of header plus pixels
    assert 1000 < len(medium) + 2000
    big_but_allowed = medium + b"\x00" * 2500
    assert upload(client, big_but_allowed).status_code != 413
    too_big = upload(client, b"\x00" * 6000)
    assert too_big.status_code == 413 and too_big.json()["error"]["code"] == "REQUEST_TOO_LARGE"
    # The message gives the limit in megabytes too, so a person can compare it with their file.
    assert "5000 bytes (0.0 MB)" in too_big.json()["error"]["message"]


def test_the_too_large_message_names_the_limit_in_megabytes(
    client: TestClient, settings: Settings
) -> None:
    client.app.state.settings = settings.model_copy(  # type: ignore[attr-defined]
        update={"max_attachment_bytes": 3_145_728}
    )
    refused = upload(client, b"\x00" * 3_200_000)
    assert refused.status_code == 413
    assert "3145728 bytes (3.0 MB)" in refused.json()["error"]["message"]


def test_chat_requests_keep_the_smaller_cap(client: TestClient, settings: Settings) -> None:
    client.app.state.settings = settings.model_copy(  # type: ignore[attr-defined]
        update={"max_request_bytes": 1000, "max_attachment_bytes": 50_000}
    )
    body = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "x" * 3000}]}
    assert client.post("/v1/chat/completions", json=body, headers=AUTH).status_code == 413


def test_the_page_limits_apply_to_the_pdf_read(client: TestClient, settings: Settings) -> None:
    client.app.state.settings = settings.model_copy(update={"max_pdf_pages": 1})  # type: ignore[attr-defined]
    body = upload(client, pdf(["first page", "second page"])).json()
    assert body["truncated"] is True and body["pages"] == 2 and "first 1" in body["note"]


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("policy.pdf", "policy.pdf"),
        ("../../etc/passwd", "passwd"),
        ("C%3A%5Cusers%5Cme%5Cnotes.pdf", "notes.pdf"),
        ("evil\x00name\n.pdf", "evilname.pdf"),
        ("", "attachment"),
        ("a" * 500 + ".pdf", "a" * 120),
    ],
)
def test_file_names_are_cleaned(raw: str, clean: str) -> None:
    from app.api.attachments import clean_filename

    assert clean_filename(raw) == clean


def test_a_redis_outage_is_a_503_not_a_crash(settings: Settings) -> None:
    class DownRedis:
        async def set(self, *args: object, **kwargs: object) -> None:
            raise ConnectionError("down")

    app = create_app()
    app.state.settings = settings
    app.state.redis = DownRedis()
    app.state.limiter = None
    with TestClient(app) as client:
        response = upload(client, png(5, 5))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
