#!/usr/bin/env bash
# Stop Prometheus and Grafana, keeping the recorded metrics unless --wipe is given.
#
#   scripts/observability-down.sh          stop and remove the containers; history stays
#   scripts/observability-down.sh --wipe   also delete the recorded metrics and Grafana's data
source "$(dirname "$0")/common.sh"

cd "$ROOT"
case "${1:-}" in
  "") step "stopping Prometheus and Grafana"; compose -f docker-compose.observability.yml down ;;
  --wipe) step "stopping them and deleting their data"; compose -f docker-compose.observability.yml down --volumes ;;
  *) die "unknown option '$1'; the only option is --wipe" ;;
esac
ok "observability stack stopped"
