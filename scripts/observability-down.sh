#!/usr/bin/env bash
# Stop Prometheus and Grafana, keeping the recorded metrics unless --wipe is given.
#
#   scripts/observability-down.sh          stop and remove the containers; history stays
#   scripts/observability-down.sh --wipe   also delete the recorded metrics and Grafana's data
#
# Handles both ways scripts/observability-up.sh may have started them.
source "$(dirname "$0")/common.sh"

cd "$ROOT"
docker_cmd() {
  if docker info >/dev/null 2>&1; then docker "$@"; else sudo -n docker "$@"; fi
}

case "${1:-}" in
  "") wipe=() ; step "stopping Prometheus and Grafana" ;;
  --wipe) wipe=(--volumes); step "stopping them and deleting their data" ;;
  *) die "unknown option '$1'; the only option is --wipe" ;;
esac
if docker compose version >/dev/null 2>&1; then
  compose -f docker-compose.observability.yml down "${wipe[@]}"
fi
docker_cmd rm -f semcache-prometheus semcache-grafana >/dev/null 2>&1 || true
ok "observability stack stopped"
