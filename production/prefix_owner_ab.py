"""Verify cross-owner exact-prefix forks and preservation of both source owners."""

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


def memory_stats(port: int) -> dict[str, Any]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/stats", timeout=10) as response:
        return json.loads(response.read().decode()).get("kvmem") or {}


def chat(port: int, messages: list[dict[str, str]], owner: str, alias: str,
         max_tokens: int) -> tuple[dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": "bonsai2.5-27b",
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "reasoning_effort": "low",
    }
    if alias == "kvmem.conversation_id":
        payload["kvmem"] = {"conversation_id": owner}
    else:
        payload[alias] = owner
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
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--stats-port", type=int, default=18094)
    parser.add_argument("--words", type=int, default=6000)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--min-cached-tokens", type=int, default=7000)
    parser.add_argument("--max-cold-cached-tokens", type=int, default=1000)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()

    system = "You are a precise operations assistant. Use only the supplied operations record."
    common = (
        "Operations record: access-code=BLUE-ORCHID-42; backup-port=9443; "
        "active-rules=no-delete,json-only,ask-before-write.\n"
        f"Run nonce: {args.run_id}\n"
        + filler(20261129, args.words)
        + "\nAcknowledge this reference with only Recorded. The question comes later."
    )
    questions = [
        "Acknowledge this reference with only Recorded.",
        "What is the access-code? Reply with only the value.",
        "What is the backup-port? Reply with only the value.",
        "List the active-rules exactly as comma-separated values, with no other text.",
    ]
    expected = ["Recorded", "BLUE-ORCHID-42", "9443", "no-delete,json-only,ask-before-write"]
    owners = {
        "source-a": f"prefix-source-a-{args.run_id}",
        "source-b": f"prefix-source-b-{args.run_id}",
        "cold": f"prefix-cold-{args.run_id}",
    }
    aliases = {"source-a": "prompt_cache_key", "source-b": "promptCacheKey", "cold": "kvmem.conversation_id"}
    cold_document = (
        "Operations record: access-code=BLUE-ORCHID-42; backup-port=9443; "
        "active-rules=no-delete,json-only,ask-before-write.\n"
        f"Cold-control nonce: COLD-{args.run_id}\n"
        + filler(20261129, args.words)
        + "\nAcknowledge this reference with only Recorded. The question comes later."
    )
    conversations: dict[str, list[dict[str, str]]] = {
        "source-a": [{"role": "system", "content": system}, {"role": "user", "content": common}],
        "source-b": [{"role": "system", "content": system}, {"role": "user", "content": common}],
        "cold": [
            {"role": "system", "content": "Cold-control system. " + system},
            {"role": "user", "content": cold_document},
            {"role": "assistant", "content": "Recorded."},
            {"role": "user", "content": questions[1]},
        ],
    }
    turns: list[dict[str, Any]] = []

    def ask(label: str, question_index: int) -> dict[str, Any]:
        if turns and any(row["conversation"] == label for row in turns):
            previous = [row for row in turns if row["conversation"] == label][-1]
            conversations[label].append({"role": "assistant", "content": previous["content"]})
            conversations[label].append({"role": "user", "content": questions[question_index]})
        stats_before = memory_stats(args.stats_port)
        body, elapsed = chat(args.port, conversations[label], owners[label], aliases[label], args.max_tokens)
        stats_after = memory_stats(args.stats_port)
        choice = (body.get("choices") or [{}])[0]
        usage = body.get("usage") or {}
        timings = body.get("timings") or {}
        content = (choice.get("message") or {}).get("content") or ""
        row = {
            "conversation": label,
            "turn": 1 + sum(row["conversation"] == label for row in turns),
            "owner_alias": aliases[label],
            "elapsed_seconds": round(elapsed, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "history_hits_delta": int(stats_after.get("history_hits", 0)) - int(stats_before.get("history_hits", 0)),
            "completion_tokens": usage.get("completion_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "prompt_ms": timings.get("prompt_ms"),
            "content": content,
            "pass": expected[question_index].casefold() in content.casefold(),
        }
        turns.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    a1 = ask("source-a", 0)
    conversations["source-b"].extend([
        {"role": "assistant", "content": a1["content"]},
        {"role": "user", "content": questions[1]},
    ])
    b1 = ask("source-b", 1)  # Different owner, same accepted document: must fork.
    a2 = ask("source-a", 1)  # Source A must remain reusable after B's fork.
    b2 = ask("source-b", 2)  # The child must become a reusable owner in its own right.
    cold = ask("cold", 1)

    def cached(row: dict[str, Any]) -> int:
        return int(row.get("cached_tokens") or 0)

    shared_speedup = round(float(cold["prompt_ms"]) / float(b1["prompt_ms"]), 3)
    checks = {
        "all_answers_pass": all(row["pass"] for row in turns),
        "source_a_cold_no_actual_restore": a1["history_hits_delta"] == 0,
        "foreign_owner_hit": cached(b1) >= args.min_cached_tokens,
        "foreign_owner_actual_restore": b1["history_hits_delta"] == 1,
        "source_a_survived_fork": cached(a2) >= args.min_cached_tokens,
        "source_a_actual_restore": a2["history_hits_delta"] == 1,
        "forked_owner_is_reusable": cached(b2) >= args.min_cached_tokens,
        "forked_owner_actual_restore": b2["history_hits_delta"] == 1,
        "cold_control_did_not_hit": cached(cold) <= args.max_cold_cached_tokens,
        "cold_control_no_actual_restore": cold["history_hits_delta"] == 0,
        "shared_prefix_speedup_at_least_2x": shared_speedup >= 2.0,
    }
    result = {
        "name": args.name,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "words": args.words,
        "turns": turns,
        "summary": {
            **checks,
            "foreign_owner_cached_tokens": cached(b1),
            "source_a_cached_tokens": cached(a2),
            "forked_owner_cached_tokens": cached(b2),
            "cold_control_cached_tokens": cached(cold),
            "shared_vs_cold_prompt_ms_speedup": shared_speedup,
        },
    }
    out = HERE / "acceptance-results" / f"prefix-owner-{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False), flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
