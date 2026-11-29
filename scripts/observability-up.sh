#!/usr/bin/env bash
# Start Prometheus and Grafana, so a running gateway has a live dashboard.
#
#   scripts/observability-up.sh   then open http://localhost:3000, dashboard "SemCache Router"
#
# They scrape the gateway at localhost:8000, so start one first: scripts/gateway-start.sh,
# or a model-backed run as in scripts/run-benchmark.sh. To fill the dashboard with a real
# workload, replay it through the gateway with python -m benchmarks.harness.
source "$(dirname "$0")/common.sh"

cd "$ROOT"
step "starting Prometheus and Grafana"
compose -f docker-compose.observability.yml up -d
gateway_up || warn "no gateway is answering on port $GATEWAY_PORT yet; the dashboard will be empty until one is"
ok "Grafana http://localhost:3000   Prometheus http://localhost:9090"
