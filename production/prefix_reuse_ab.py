"""Measure exact multi-turn KVMem prefix reuse against a cold conversation control."""

from __future__ import annotations

import argparse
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


def filler(seed: int, words: int) -> str:
    rng = random.Random(seed)
    vocab = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    return " ".join(rng.choice(vocab) for _ in range(words))


def chat(port: int, messages: list[dict[str, str]], max_tokens: int) -> tuple[dict[str, Any], float]:
    payload = {
        "model": "bonsai2.5-27b",
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "reasoning_effort": "low",
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode()), time.time() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--words", type=int, default=6000)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    system = "You are a precise operations assistant. Use only the supplied operations record."
    document = (
        "Operations record: access-code=BLUE-ORCHID-42; backup-port=9443; "
        "active-rules=no-delete,json-only,ask-before-write.\n"
        + filler(20261129, args.words)
    )
    questions = [
        "What is the access-code? Reply with only the value.",
        "What is the backup-port? Reply with only the value.",
        "List the active-rules exactly as comma-separated values, with no other text.",
    ]
    expected = ["BLUE-ORCHID-42", "9443", "no-delete,json-only,ask-before-write"]
    runs: list[dict[str, Any]] = []
    for label, nonce in (("cacheable", ""), ("cold-control", "\nCold-control nonce: COLD-7F31")):
        first_user = document + nonce + "\n\n" + questions[0]
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": first_user},
        ]
        turns: list[dict[str, Any]] = []
        for index, question in enumerate(questions):
            if index:
                messages.append({"role": "assistant", "content": turns[-1]["content"]})
                messages.append({"role": "user", "content": question})
            body, elapsed = chat(args.port, messages, args.max_tokens)
            choice = (body.get("choices") or [{}])[0]
            usage = body.get("usage") or {}
            timings = body.get("timings") or {}
            content = (choice.get("message") or {}).get("content") or ""
            row = {
                "turn": index + 1,
                "elapsed_seconds": round(elapsed, 3),
                "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "finish_reason": choice.get("finish_reason"),
                "prompt_ms": timings.get("prompt_ms"),
                "content": content,
                "pass": expected[index].casefold() in content.casefold(),
            }
            turns.append(row)
            print(json.dumps({"conversation": label, **row}, ensure_ascii=False), flush=True)
        runs.append({"conversation": label, "turns": turns})

    cacheable = runs[0]["turns"]
    cold = runs[1]["turns"]
    result = {
        "name": args.name,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "words": args.words,
        "runs": runs,
        "summary": {
            "cacheable_cached_tokens": [row["cached_tokens"] for row in cacheable],
            "cold_control_cached_tokens": [row["cached_tokens"] for row in cold],
            "turn2_ttft_saved_seconds": round(cold[1]["elapsed_seconds"] - cacheable[1]["elapsed_seconds"], 3),
            "turn3_ttft_saved_seconds": round(cold[2]["elapsed_seconds"] - cacheable[2]["elapsed_seconds"], 3),
            "all_answers_pass": all(row["pass"] for run in runs for row in run["turns"]),
        },
    }
    out = HERE / "acceptance-results" / f"prefix-reuse-{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False), flush=True)
    return 0 if result["summary"]["all_answers_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
