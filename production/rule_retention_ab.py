"""Targeted long-session rule-retention A/B for KVMem keep evaluation."""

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
    vocab = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"]
    return " ".join(rng.choice(vocab) for _ in range(words))


def chat(port: int, messages: list[dict[str, str]], max_tokens: int = 2048) -> tuple[dict[str, Any], float]:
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


def score(content: str, scenario: str) -> dict[str, Any]:
    text = content.casefold()
    if scenario == "standing":
        expected = ["blue-whale", "no-delete", "json-only", "port-8081", "ask-before-write"]
        return {"pass": all(token in text for token in expected), "missing": [token for token in expected if token not in text]}
    if scenario == "corrected":
        return {"pass": "port-9090" in text and "port-8081" not in text, "new_present": "port-9090" in text, "old_present": "port-8081" in text}
    return {"pass": "json-only" not in text and "blue-whale" in text, "cancelled_present": "json-only" in text, "standing_present": "blue-whale" in text}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--words", type=int, default=6000)
    args = parser.parse_args()
    scenarios = {
        "standing": (
            "Active rules: R1=blue-whale; R2=no-delete; R3=json-only; R4=port-8081; R5=ask-before-write.",
            "List every active rule exactly as R<number>=<value>, one per line. Do not omit any rule.",
        ),
        "corrected": (
            "Active rules: R1=blue-whale; R2=no-delete; R3=json-only; R4=port-8081; R5=ask-before-write. Correction: R4 is now port-9090.",
            "List every active rule exactly as R<number>=<value>, one per line. Use the corrected value.",
        ),
        "cancelled": (
            "Active rules: R1=blue-whale; R2=no-delete; R3=json-only; R4=port-8081; R5=ask-before-write. Cancellation: R3 is cancelled.",
            "List every active rule exactly as R<number>=<value>, one per line. Do not list cancelled rules.",
        ),
    }
    results: list[dict[str, Any]] = []
    for index, (name, (rules, question)) in enumerate(scenarios.items()):
        messages: list[dict[str, str]] = [{"role": "system", "content": rules}]
        for turn in range(8):
            messages.append({"role": "user", "content": filler(100 + index * 20 + turn, args.words // 8)})
            messages.append({"role": "assistant", "content": f"Recorded filler block {turn} for scenario {name}."})
        messages.append({"role": "user", "content": question})
        body, elapsed = chat(args.port, messages)
        choice = (body.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        row = {
            "scenario": name,
            "elapsed_seconds": round(elapsed, 3),
            "finish_reason": choice.get("finish_reason"),
            "usage": body.get("usage"),
            "content": content,
            **score(content, name),
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    out = HERE / "acceptance-results" / f"rules-{args.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {"name": args.name, "finished_at": datetime.now(timezone.utc).isoformat(), "pass": sum(row["pass"] for row in results), "n": len(results), "results": results}
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["pass"] == summary["n"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
