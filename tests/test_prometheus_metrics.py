# The Prometheus view of the metrics: same numbers as /metrics, in the text format a scraper reads.

from __future__ import annotations

import re

from fastapi.testclient import TestClient

from app.telemetry.metrics import Metrics

SAMPLE = re.compile(r'^(?P<name>[a-z0-9_]+)(?P<labels>\{[^}]*\})? (?P<value>-?[0-9.e+-]+)$')


def samples(text: str) -> dict[str, float]:
    """name plus labels to value, for every sample line."""
    found: dict[str, float] = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            match = SAMPLE.match(line)
            assert match, f"not a valid sample line: {line!r}"
            found[match["name"] + (match["labels"] or "")] = float(match["value"])
    return found


def test_counters_match_the_json_snapshot() -> None:
    metrics = Metrics()
    metrics.record_tier1_hit()
    metrics.record_tier2_hit()
    metrics.record_tier2_hit()
    metrics.record_miss()
    metrics.add_spend(0.5)
    found = samples(metrics.prometheus())
    assert found['semcache_cache_hits_total{tier="1"}'] == 1
    assert found['semcache_cache_hits_total{tier="2"}'] == 2
    assert found["semcache_cache_misses_total"] == 1
    assert found["semcache_provider_spend_usd_total"] == 0.5
    assert found["semcache_hit_ratio"] == metrics.snapshot()["hit_ratio"]


def test_no_traffic_leaves_gaps_not_zeros() -> None:
    found = samples(Metrics().prometheus())
    assert "semcache_hit_ratio" not in found, "an empty counter is not a zero hit rate"
    assert not any(name.startswith("semcache_latency_ms") for name in found)
    assert found["semcache_cache_misses_total"] == 0


def test_latency_is_labelled_by_outcome_and_quantile() -> None:
    metrics = Metrics()
    metrics.record_latency(0.004, hit=True)
    metrics.record_latency(2.5, hit=False)
    found = samples(metrics.prometheus())
    assert found['semcache_latency_ms{outcome="hit",quantile="0.5"}'] == 4.0
    assert found['semcache_latency_ms{outcome="miss",quantile="0.95"}'] == 2500.0


def test_every_metric_has_help_and_type() -> None:
    text = Metrics().prometheus()
    names = {line.split()[2] for line in text.splitlines() if line.startswith("# HELP")}
    typed = {line.split()[2] for line in text.splitlines() if line.startswith("# TYPE")}
    assert names == typed and "semcache_cache_hits_total" in names


def test_the_route_serves_the_prometheus_content_type(client: TestClient) -> None:
    response = client.get("/metrics/prometheus")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "semcache_cache_misses_total" in response.text
