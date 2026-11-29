"""Measure KVMem retained-session capacity with unique owners and reverse revisits."""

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


def stats(port: int) -> dict[str, Any]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/stats", timeout=10) as response:
        return json.loads(response.read().decode()).get("kvmem") or {}


def chat(port: int, messages: list[dict[str, str]], owner: str, alias: str) -> tuple[dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": "bonsai2.5-27b",
        "messages": messages,
        "temperature": 0,
        "max_tokens": 96,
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
    parser.add_argument("--sessions", type=int, required=True)
    parser.add_argument("--owners", type=int, default=10)
    parser.add_argument("--words", type=int, default=2000)
    parser.add_argument("--run-id", default="retention-fixed")
    args = parser.parse_args()

    aliases = ["prompt_cache_key", "promptCacheKey", "kvmem.conversation_id"]
    conversations: list[list[dict[str, str]]] = []
    owners: list[str] = []
    expected: list[list[str]] = []
    for index in range(args.owners):
        owner = f"retention-{args.run_id}-{index}"
        owners.append(owner)
        system = f"You are operations assistant {args.run_id} owner {index}. Use only the supplied record."
        document = (
            f"Record {index}: access-code=CODE-{index}; backup-port={9000 + index}.\n"
            + filler(20261129 + index, args.words)
            + "\nAcknowledge with only Recorded. The question comes later."
        )
        conversations.append([
            {"role": "system", "content": system},
            {"role": "user", "content": document},
        ])
        expected.append(["Recorded", f"CODE-{index}"])

    rows: list[dict[str, Any]] = []

    def ask(index: int, phase: str, question_index: int) -> dict[str, Any]:
        if phase == "revisit":
            previous = [row for row in rows if row["owner"] == index and row["phase"] == "initial"][-1]
            conversations[index].append({"role": "assistant", "content": previous["content"]})
            conversations[index].append({"role": "user", "content": f"What is the access-code? Reply with only the value."})
        before = stats(args.stats_port)
        body, elapsed = chat(args.port, conversations[index], owners[index], aliases[index % len(aliases)])
        after = stats(args.stats_port)
        choice = (body.get("choices") or [{}])[0]
        usage = body.get("usage") or {}
        content = (choice.get("message") or {}).get("content") or ""
        row = {
            "phase": phase,
            "owner": index,
            "elapsed_seconds": round(elapsed, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "history_hits_delta": int(after.get("history_hits", 0)) - int(before.get("history_hits", 0)),
            "history_evictions_delta": int(after.get("history_evictions", 0)) - int(before.get("history_evictions", 0)),
            "retained_sessions": after.get("retained_sessions"),
            "host_payload_bytes": after.get("host_payload_bytes"),
            "content": content,
            "pass": expected[index][question_index].casefold() in content.casefold(),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    for index in range(args.owners):
        ask(index, "initial", 0)
    for index in reversed(range(args.owners)):
        ask(index, "revisit", 1)

    revisits = [row for row in rows if row["phase"] == "revisit"]
    hits = sum(row["history_hits_delta"] == 1 for row in revisits)
    expected_hits = min(args.sessions, args.owners)
    result = {
        "name": args.name,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "sessions": args.sessions,
        "owners": args.owners,
        "words": args.words,
        "rows": rows,
        "summary": {
            "all_answers_pass": all(row["pass"] for row in rows),
            "initial_cold": all(row["history_hits_delta"] == 0 for row in rows if row["phase"] == "initial"),
            "revisit_hits": hits,
            "expected_revisit_hits": expected_hits,
            "retention_capacity_exact": hits == expected_hits,
            "max_retained_sessions": max(int(row["retained_sessions"] or 0) for row in rows),
            "max_host_payload_bytes": max(int(row["host_payload_bytes"] or 0) for row in rows),
            "total_evictions": sum(int(row["history_evictions_delta"] or 0) for row in rows),
        },
    }
    out = HERE / "acceptance-results" / f"retention-sessions{args.sessions}-{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False), flush=True)
    return 0 if all(result["summary"][key] for key in ("all_answers_pass", "initial_cold", "retention_capacity_exact")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
