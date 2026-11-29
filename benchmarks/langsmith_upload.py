# Upload benchmark results to LangSmith so the sweeps can be browsed and compared.
#
# Holds:
#   load_env(), which reads LANGSMITH_API_KEY from a private file, never printing it
#   upload(), which sends one LangSmith project per model, a run per request
#
# This is a viewer, not part of the gateway: the langsmith package is installed
# on its own (python 3.12 or 3.13 wheels exist) and the project's requirements
# do not list it. Run it as
#
#   python -m benchmarks.langsmith_upload RESULTS_DIR [--dry-run]
#
# where RESULTS_DIR holds one folder per model, each with the harness records
# (direct.json, t0.75.json, ...). Each model becomes a project named
# semcache-<folder>, and every request in every run becomes a LangSmith run
# tagged with its sweep label, so "t0.90" can be filtered against "direct".
# The prompt comes from the workload file by item id; the answer, cache status,
# similarity and latency come from the record. A request that was served from
# the cache is tagged hit, and correctness is attached as feedback.

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

DEFAULT_ENV = Path.home() / ".config" / "semcache" / "langsmith.env"
WORKLOAD = Path(__file__).with_name("workload.json")


def load_env(path: Path = DEFAULT_ENV) -> None:
    """Put the key from a KEY=value file into the environment without echoing it."""
    if os.environ.get("LANGSMITH_API_KEY") or not path.exists():
        return
    for line in path.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "LANGSMITH_API_KEY" and value.strip():
            os.environ["LANGSMITH_API_KEY"] = value.strip()


def prompts() -> dict[str, str]:
    items = json.loads(WORKLOAD.read_text())["items"]
    return {item["id"]: item["prompt"] for item in items}


def records(folder: Path) -> list[dict]:
    paths = sorted(folder.glob("direct.json")) + sorted(folder.glob("t*.json"))
    return [json.loads(path.read_text()) for path in paths]


def upload(results: Path, dry_run: bool) -> int:
    text = prompts()
    folders = sorted(p for p in results.iterdir() if p.is_dir() and records(p))
    if not folders:
        sys.exit(f"no model folders with harness records under {results}")
    client = None
    if not dry_run:
        load_env()
        if not os.environ.get("LANGSMITH_API_KEY"):
            sys.exit(f"LANGSMITH_API_KEY is not set and {DEFAULT_ENV} does not hold it")
        from langsmith import Client
        client = Client()
    sent = 0
    for folder in folders:
        project = f"semcache-{folder.name}"
        for record in records(folder):
            when = datetime.now(UTC)
            for result in record["results"]:
                sent += 1
                if client is None:
                    continue
                cache = result.get("cache_status") or "none"
                tags = [record["label"], record["model"], cache]
                run_id = uuid.uuid4()
                end = when + timedelta(milliseconds=result["latency_ms"])
                client.create_run(
                    id=run_id,
                    name=f"{record['label']} {result['item_id']}",
                    run_type="llm",
                    project_name=project,
                    inputs={"prompt": text.get(result["item_id"], result["item_id"])},
                    outputs={"answer": result.get("answer", "")},
                    start_time=when,
                    end_time=end,
                    tags=tags,
                    extra={"metadata": {
                        "label": record["label"], "threshold": record.get("threshold"),
                        "model": record["model"], "max_tokens": record["max_tokens"],
                        "group": result["group"], "kind": result["kind"],
                        "cache_status": cache, "similarity": result.get("similarity"),
                        "latency_ms": result["latency_ms"], "cost_usd": result["cost_usd"],
                        "served_group": result.get("served_group"),
                    }},
                )
                if result.get("correct") is not None:
                    client.create_feedback(run_id, key="correct",
                                           score=1.0 if result["correct"] else 0.0)
    if client is not None:
        client.flush()
    print(f"{'would send' if dry_run else 'sent'} {sent} runs across {len(folders)} projects")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload benchmark results to LangSmith.")
    parser.add_argument("results", type=Path)
    parser.add_argument("--dry-run", action="store_true",
                        help="count what would be sent, send nothing")
    args = parser.parse_args()
    return upload(args.results, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
