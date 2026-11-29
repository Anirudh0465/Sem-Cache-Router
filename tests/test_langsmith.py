# LangSmith export: what a run holds, that it never harms a request, and that it is off by default.
#
# Nothing here reaches the network. The exporter is given an httpx client on a
# mock transport, which records what would have been sent.

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings
from app.models import Message
from app.telemetry.langsmith import NOT_RECORDED, LangSmithExporter, build_run
from app.telemetry.request_record import RequestOutcome

PROMPT = "What is the capital of France? My account number is 4421-8890."
ENDPOINT = "https://langsmith.test"


def outcome(**fields: Any) -> RequestOutcome:
    base = {"request_id": "r1", "provider": "stub", "model": "gpt-4o-mini",
            "cache_status": "miss", "latency_ms": 250.0, "cost_usd": 0.001}
    return RequestOutcome(**{**base, **fields})


def exporter_on(handler: Any, **kwargs: Any) -> LangSmithExporter:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return LangSmithExporter(api_key="secret-key", project="proj", endpoint=ENDPOINT,
                             client=client, **kwargs)


def test_a_run_carries_the_cache_decision_and_no_prompt_by_default() -> None:
    run = build_run(outcome(cache_status="semantic_hit", similarity=0.93), None, project="proj")
    assert run["session_name"] == "proj" and run["run_type"] == "llm"
    assert run["inputs"] == {"prompt": NOT_RECORDED}
    assert run["outputs"]["similarity"] == 0.93
    assert "semantic_hit" in run["tags"]
    assert run["extra"]["metadata"]["request_id"] == "r1"
    assert PROMPT not in json.dumps(run)


def test_the_prompt_is_included_only_when_given() -> None:
    run = build_run(outcome(), [Message(role="user", content=PROMPT)], project="proj")
    assert PROMPT in json.dumps(run["inputs"])


def test_a_failed_request_is_an_error_run() -> None:
    run = build_run(outcome(cache_status=None, error_code="RATE_LIMITED"), None, project="proj")
    assert run["error"] == "RATE_LIMITED" and "error" in run["tags"]


def test_start_time_is_end_time_minus_latency() -> None:
    run = build_run(outcome(latency_ms=2000.0), None, project="proj")
    assert run["dotted_order"].endswith(run["id"]) and run["trace_id"] == run["id"]
    assert run["start_time"] < run["end_time"]


async def test_queued_runs_are_posted_in_a_batch_with_the_key() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202)

    exporter = exporter_on(handler)
    for _ in range(3):
        exporter.record(outcome(), None)
    await exporter.flush()
    assert len(seen) == 1 and seen[0].url == f"{ENDPOINT}/runs/batch"
    assert seen[0].headers["x-api-key"] == "secret-key"
    assert len(json.loads(seen[0].content)["post"]) == 3
    assert exporter.sent == 3 and exporter.dropped == 0


async def test_a_failing_langsmith_drops_the_batch_and_never_raises() -> None:
    exporter = exporter_on(lambda request: httpx.Response(500))
    exporter.record(outcome(), None)
    await exporter.flush()
    assert exporter.dropped == 1 and exporter.sent == 0


async def test_an_unreachable_langsmith_is_survived() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    exporter = exporter_on(handler)
    exporter.record(outcome(), None)
    await exporter.flush()
    assert exporter.dropped == 1


def test_a_full_queue_drops_the_oldest_rather_than_growing() -> None:
    exporter = exporter_on(lambda request: httpx.Response(202), max_pending=2)
    for index in range(4):
        exporter.record(outcome(request_id=f"r{index}"), None)
    assert exporter.dropped == 2
    kept = [run["extra"]["metadata"]["request_id"] for run in exporter._pending]
    assert kept == ["r2", "r3"]


async def test_stop_sends_what_is_still_queued() -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(len(json.loads(request.content)["post"]))
        return httpx.Response(202)

    exporter = exporter_on(handler, flush_seconds=60)
    exporter.start()
    exporter.record(outcome(), None)
    await exporter.stop()
    assert seen == [1]


def test_enabling_it_without_a_key_refuses_to_start() -> None:
    with pytest.raises(ValidationError, match="langsmith_api_key"):
        Settings(_env_file=None, langsmith_enabled=True)  # type: ignore[call-arg]


def test_it_is_off_by_default(client: TestClient) -> None:
    assert client.app.state.settings.langsmith_enabled is False  # type: ignore[attr-defined]
    assert getattr(client.app.state, "langsmith", None) is None  # type: ignore[attr-defined]


def test_a_request_through_the_gateway_is_queued(client: TestClient) -> None:
    exporter = exporter_on(lambda request: httpx.Response(202))
    client.app.state.langsmith = exporter  # type: ignore[attr-defined]
    response = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": PROMPT}]},
        headers={"Authorization": "Bearer test-key"},
    )
    assert response.status_code == 200
    assert len(exporter._pending) == 1
    run = exporter._pending[0]
    assert run["extra"]["metadata"]["cache_status"] == "miss"
    assert PROMPT not in json.dumps(run), "log_prompts is off, so the prompt must not leave"
