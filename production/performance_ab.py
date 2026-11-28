"""Fixed local performance A/B for the DSpine production endpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def post(payload: dict[str, Any], port: int, timeout: int = 600) -> tuple[dict[str, Any], float]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode()), time.time() - started


def filler(seed: int, repetitions: int) -> str:
    rng = random.Random(seed)
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    return " ".join(rng.choice(words) for _ in range(repetitions))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--config", default=str(HERE / "dspine-production.json"))
    parser.add_argument("--out", default=str(HERE / "acceptance-results" / f"perf-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"))
    parser.add_argument("--skip-long", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    status_path = Path(config["paths"]["status_file"])
    status_before = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    cases: list[tuple[str, str, int]] = []
    short_prompts = [
        "用一句话解释 KV cache。",
        "Implement rle(s: str) -> str in Python. Return one code block.",
        "Reply with valid JSON only: {\"ok\":true}.",
        "List three causes of high p99 latency in an LLM server.",
        "Write a two-sentence product description for a local AI coding assistant.",
        "Explain why prefix caching helps agent workloads.",
        "Return the exact word: stable",
        "Summarize the difference between prefill and decode in one paragraph.",
    ]
    for index, prompt in enumerate(short_prompts):
        cases.append((f"short-{index + 1}", prompt, 512))
    for index in range(4):
        prompt = filler(1000 + index, 6000) + "\n\nIgnore the filler. Reply with the exact word: MIDDLE."
        cases.append((f"medium-{index + 1}", prompt, 512))
    for index in range(4):
        prompt = filler(2000 + index, 30000) + "\n\nIgnore the filler. Reply with the exact word: LONG."
        cases.append((f"long-{index + 1}", prompt, 512))

    if args.skip_long:
        cases = [case for case in cases if not case[0].startswith("long-")]
    results: list[dict[str, Any]] = []
    for name, prompt, max_tokens in cases:
        payload = {
            "model": "bonsai2.5-27b",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
            "reasoning_effort": "low",
        }
        body, elapsed = post(payload, args.port)
        choice = (body.get("choices") or [{}])[0]
        usage = body.get("usage") or {}
        timings = body.get("timings") or {}
        spec = (body.get("kvmem") or {}).get("speculative") or {}
        row = {
            "case": name,
            "elapsed_seconds": round(elapsed, 3),
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "prompt_tokens_per_second": timings.get("prompt_per_second"),
            "speculative_acceptance": spec.get("acceptance_rate"),
            "content": (choice.get("message") or {}).get("content"),
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    status_after = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    summary = {
        "name": args.name,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "production_status_before": status_before,
        "production_status_after": status_after,
        "cases": results,
        "overall": {
            "elapsed_seconds": round(sum(row["elapsed_seconds"] for row in results), 2),
            "mean_elapsed_seconds": round(sum(row["elapsed_seconds"] for row in results) / len(results), 3),
            "mean_speculative_acceptance": round(
                sum(row["speculative_acceptance"] for row in results if row["speculative_acceptance"] is not None)
                / len([row for row in results if row["speculative_acceptance"] is not None]),
                4,
            ),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
