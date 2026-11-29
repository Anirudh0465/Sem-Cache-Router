# Send each chat request to LangSmith as a run, so live traffic can be browsed there.
#
# Holds:
#   LangSmithExporter, which queues runs and posts them in batches in the background
#   build_run(), which turns one RequestOutcome into LangSmith's run document
#
# The exporter is a viewer beside the gateway, never part of serving a request:
#   - record() only appends to a bounded queue and cannot raise, so a request is
#     never slowed or failed by LangSmith being slow, down or misconfigured
#   - a full queue drops the oldest runs, counted, rather than growing without bound
#   - a batch that cannot be sent is dropped after one warning rather than retried
#     forever; observability that can back up the gateway is worse than a gap
#
# It talks to LangSmith's REST API through httpx, which the gateway already
# depends on, so enabling it adds no package. It is off unless
# SEMCACHE_LANGSMITH_ENABLED is set, and then it needs an API key.
#
# Prompt text is caller data. A run carries it only when log_prompts is on,
# exactly as the log line does; otherwise the run holds metadata alone.

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from app.models import Message
from app.telemetry.request_record import RequestOutcome

log = logging.getLogger("semcache.langsmith")

MAX_PENDING = 1000
BATCH_SIZE = 50
FLUSH_SECONDS = 2.0
SEND_TIMEOUT_SECONDS = 5.0
NOT_RECORDED = "[prompt not recorded: log_prompts is off]"


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y%m%dT%H%M%S%fZ")


def build_run(
    outcome: RequestOutcome,
    messages: list[Message] | None,
    *,
    project: str,
    ended: datetime | None = None,
) -> dict[str, Any]:
    """One request as a LangSmith run, with the prompt only when messages is given."""
    ended = ended or datetime.now(UTC)
    started = ended - timedelta(milliseconds=outcome.latency_ms or 0.0)
    run_id = str(uuid.uuid4())
    cache = outcome.cache_status or "error"
    inputs: dict[str, Any] = (
        {"messages": [message.model_dump() for message in messages]}
        if messages is not None
        else {"prompt": NOT_RECORDED}
    )
    return {
        "id": run_id,
        "trace_id": run_id,
        "dotted_order": f"{_stamp(started)}{run_id}",
        "name": f"chat {outcome.model}",
        "run_type": "llm",
        "start_time": started.isoformat(),
        "end_time": ended.isoformat(),
        "session_name": project,
        "inputs": inputs,
        "outputs": {
            "cache_status": outcome.cache_status,
            "similarity": outcome.similarity,
            "input_tokens": outcome.input_tokens,
            "output_tokens": outcome.output_tokens,
            "cost_usd": outcome.cost_usd,
        },
        "error": outcome.error_code,
        "tags": [cache, outcome.provider, outcome.model],
        "extra": {"metadata": {
            "request_id": outcome.request_id,
            "provider": outcome.provider,
            "model": outcome.model,
            "routed_model": outcome.routed_model,
            "routing_reason": outcome.routing_reason,
            "cache_status": outcome.cache_status,
            "tier2_status": outcome.tier2_status,
            "similarity": outcome.similarity,
            "breaker_state": outcome.breaker_state,
            "latency_ms": outcome.latency_ms,
            "cost_usd": outcome.cost_usd,
        }},
    }


class LangSmithExporter:
    """Queues runs and posts them to LangSmith in batches, off the request path."""

    def __init__(
        self,
        *,
        api_key: str,
        project: str,
        endpoint: str,
        client: httpx.AsyncClient | None = None,
        flush_seconds: float = FLUSH_SECONDS,
        max_pending: int = MAX_PENDING,
    ) -> None:
        self.project = project
        self.dropped = 0
        self.sent = 0
        self._url = f"{endpoint.rstrip('/')}/runs/batch"
        self._headers = {"x-api-key": api_key}
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=SEND_TIMEOUT_SECONDS)
        self._flush_seconds = flush_seconds
        self._pending: deque[dict[str, Any]] = deque()
        self._max_pending = max_pending
        self._stopping = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._warned = False

    def record(self, outcome: RequestOutcome, messages: list[Message] | None) -> None:
        """Queue one request's run. Never raises and never waits."""
        try:
            if len(self._pending) >= self._max_pending:
                self._pending.popleft()
                self.dropped += 1
            self._pending.append(build_run(outcome, messages, project=self.project))
        except Exception:  # noqa: BLE001 - observability must not fail a request
            self.dropped += 1

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        """Send what is queued, stop the worker and close the client if it is ours."""
        self._stopping.set()
        if self._task is not None:
            await self._task
        await self.flush()
        if self._owns_client:
            await self._client.aclose()

    async def flush(self) -> None:
        """Send everything queued now, a batch at a time."""
        while self._pending:
            batch = [self._pending.popleft() for _ in range(min(BATCH_SIZE, len(self._pending)))]
            await self._send(batch)

    async def _loop(self) -> None:
        while not self._stopping.is_set():
            try:
                await asyncio.wait_for(self._stopping.wait(), self._flush_seconds)
            except TimeoutError:
                pass
            await self.flush()

    async def _send(self, batch: list[dict[str, Any]]) -> None:
        try:
            response = await self._client.post(
                self._url, headers=self._headers, json={"post": batch}
            )
            response.raise_for_status()
            self.sent += len(batch)
        except Exception as exc:  # noqa: BLE001 - a failed batch is dropped, not retried
            self.dropped += len(batch)
            if not self._warned:
                self._warned = True
                log.warning("langsmith export failed, dropping runs: %s", type(exc).__name__)
