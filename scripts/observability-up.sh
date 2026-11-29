#!/usr/bin/env bash
# Start Prometheus and Grafana, so a running gateway has a live dashboard.
#
#   scripts/observability-up.sh   then open http://localhost:3000, dashboard "SemCache Router"
#
# They scrape the gateway at localhost:8000, so start one first: scripts/gateway-start.sh,
# or scripts/demo-grafana.sh, which also replays the workload through a real model.
#
# Uses docker compose when the plugin is installed. When it is not, which is common
# on a fresh Fedora, it starts the same two images with the same mounts by hand, so a
# demo does not depend on installing anything first. docker-compose.observability.yml
# stays the reference for what runs; keep the two in step.
source "$(dirname "$0")/common.sh"

cd "$ROOT"
PROM_IMAGE=prom/prometheus:v2.55.1
GRAFANA_IMAGE=grafana/grafana:11.3.0

docker_cmd() {
  if docker info >/dev/null 2>&1; then docker "$@"; else sudo -n docker "$@"; fi
}

step "starting Prometheus and Grafana"
if docker compose version >/dev/null 2>&1; then
  compose -f docker-compose.observability.yml up -d
else
  warn "the docker compose plugin is missing; starting the two containers directly"
  docker_cmd rm -f semcache-prometheus semcache-grafana >/dev/null 2>&1 || true
  docker_cmd run -d --name semcache-prometheus --network host --restart unless-stopped \
    -v "$ROOT/observability/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
    "$PROM_IMAGE" >/dev/null
  docker_cmd run -d --name semcache-grafana --network host --restart unless-stopped \
    -e GF_AUTH_ANONYMOUS_ENABLED=true -e GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer \
    -e GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH=/var/lib/grafana/dashboards/semcache.json \
    -v "$ROOT/observability/grafana/provisioning:/etc/grafana/provisioning:ro" \
    -v "$ROOT/observability/grafana/dashboards:/var/lib/grafana/dashboards:ro" \
    "$GRAFANA_IMAGE" >/dev/null
fi
gateway_up || warn "no gateway is answering on port $GATEWAY_PORT yet; the dashboard will be empty until one is"
for _ in $(seq 1 30); do
  curl -sf http://localhost:3000/api/health >/dev/null && break
  sleep 1
done
ok "Grafana http://localhost:3000   Prometheus http://localhost:9090"
