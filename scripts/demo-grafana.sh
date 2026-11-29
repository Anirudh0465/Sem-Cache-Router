#!/usr/bin/env bash
# The live demonstration: a real model behind the gateway, the workload replayed
# through it, and Grafana showing the cache working as it happens.
#
#   scripts/demo-grafana.sh                 gemma3:4b in Ollama, threshold 0.90
#   OLLAMA_MODEL=llama3.2:3b scripts/demo-grafana.sh
#   LANGSMITH=1 scripts/demo-grafana.sh     also send every request to LangSmith
#
# Open http://localhost:3000 first, then run this: the graphs move while it runs.
# It leaves the gateway and the dashboard up afterwards, so the numbers stay on
# screen; scripts/stop-all.sh and scripts/observability-down.sh put everything away.
#
# Settings, all optional:
#   OLLAMA_MODEL   gemma3:4b, a model that is already pulled
#   THRESHOLD      0.90, the similarity a semantic hit needs
#   REPEATS        1, exact repeats of the workload after the first pass
#   MAX_TOKENS     64, the cap on each answer, as in the published sweeps
#   LANGSMITH      unset; 1 sends each request to LangSmith, with the prompt, because
#                  the workload is public text. The key is read from
#                  $LANGSMITH_API_KEY or ~/.config/semcache/langsmith.env, never printed.
source "$(dirname "$0")/common.sh"
require_venv

OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
OLLAMA_MODEL="${OLLAMA_MODEL:-gemma3:4b}"
THRESHOLD="${THRESHOLD:-0.90}"
REPEATS="${REPEATS:-1}"
MAX_TOKENS="${MAX_TOKENS:-64}"
OUT="${OUT:-$RUN_DIR/demo-grafana-$(date +%Y%m%d-%H%M%S).json}"

curl -sf "$OLLAMA_URL/api/tags" >/dev/null \
  || die "Ollama is not answering at $OLLAMA_URL; start it with: sudo systemctl start ollama"
curl -sf "$OLLAMA_URL/api/tags" | jq -e --arg m "$OLLAMA_MODEL" 'any(.models[]; .name == $m)' >/dev/null \
  || die "model $OLLAMA_MODEL is not downloaded; run: ollama pull $OLLAMA_MODEL"
gateway_up && die "a gateway is already running on port $GATEWAY_PORT; stop it first with scripts/gateway-stop.sh"

if [ -n "${LANGSMITH:-}" ]; then
  if [ -z "${LANGSMITH_API_KEY:-}" ] && [ -f "$HOME/.config/semcache/langsmith.env" ]; then
    set -a; source "$HOME/.config/semcache/langsmith.env"; set +a
  fi
  [ -n "${LANGSMITH_API_KEY:-}" ] || die "LANGSMITH=1 needs LANGSMITH_API_KEY, or the key in ~/.config/semcache/langsmith.env"
  export SEMCACHE_LANGSMITH_ENABLED=true SEMCACHE_LOG_PROMPTS=true
  export SEMCACHE_LANGSMITH_PROJECT="${SEMCACHE_LANGSMITH_PROJECT:-semcache-demo-$OLLAMA_MODEL}"
  ok "LangSmith on: runs go to project $SEMCACHE_LANGSMITH_PROJECT, prompts included"
fi

"$ROOT/scripts/redis-start.sh"
"$ROOT/scripts/chroma-start.sh"

# The gateway's OpenAI adapter speaks to Ollama; Ollama ignores the key.
export SEMCACHE_PRIMARY_PROVIDER=openai OPENAI_API_KEY=demo
export SEMCACHE_OPENAI_BASE_URL="$OLLAMA_URL/v1"
export SEMCACHE_SEMANTIC_CACHE_ENABLED=true SEMCACHE_REQUIRE_API_KEY=false
export SEMCACHE_SIMILARITY_THRESHOLD="$THRESHOLD"
export SEMCACHE_PROVIDER_TIMEOUT_SECONDS="${SEMCACHE_PROVIDER_TIMEOUT_SECONDS:-300}"
"$ROOT/scripts/gateway-start.sh" >/dev/null
reset_cache >/dev/null
"$ROOT/scripts/observability-up.sh"

echo
echo "${BOLD}Dashboard:${RESET} http://localhost:3000   (dashboard \"SemCache Router\")"
echo "Replaying the workload through $OLLAMA_MODEL at threshold $THRESHOLD ..."
echo

step "replay"
"$PY" -m benchmarks.harness --label demo --threshold "$THRESHOLD" --repeats "$REPEATS" \
  --out "$OUT" --provider "ollama $OLLAMA_MODEL" --model "$OLLAMA_MODEL" \
  --max-tokens "$MAX_TOKENS" --timeout 330

echo
step "what the gateway reports"
curl -s "$GATEWAY_URL/metrics" | jq '{requests_total, tier1_hits, tier2_hits, misses, hit_ratio,
  latency_hit_p50_ms, latency_miss_p50_ms, total_provider_spend_usd}'
echo
ok "record of the run: $OUT"
ok "the gateway and the dashboard are still up; stop them with scripts/stop-all.sh and scripts/observability-down.sh"
