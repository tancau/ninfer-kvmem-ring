"""Verify transactional SSD-backed cross-owner KVMem prefix forks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prefix_owner_ab import chat, filler, memory_stats

HERE = Path(__file__).parent
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def request_reuse_path(path: Path, offset: int) -> str:
    deadline = time.time() + 2.0
    while time.time() < deadline:
        try:
            data = path.read_bytes()[offset:].decode("utf-8", "replace")
        except OSError:
            data = ""
        for line in reversed(data.splitlines()):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") == "request_done":
                return str((row.get("result") or {}).get("prefix_reuse_path") or "")
        time.sleep(0.05)
    return ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--stats-port", type=int, default=18094)
    parser.add_argument("--request-log", default=r"I:\Bonsai-Project\Bonsai-App\logs\requests-8084-ssd-fork.jsonl")
    parser.add_argument("--words", type=int, default=6000)
    parser.add_argument("--allow-unspilled", action="store_true", help="diagnostic only; acceptance still fails")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    request_log = Path(args.request_log)

    system = "You are a precise operations assistant. Use only the supplied operations record."
    document = (
        "Operations record: access-code=BLUE-ORCHID-42; backup-port=9443; "
        "active-rules=no-delete,json-only,ask-before-write.\n"
        f"Run nonce: {args.run_id}\n"
        + filler(20261129, args.words)
        + "\nAcknowledge this reference with only Recorded. The question comes later."
    )
    questions = [
        "What is the access-code? Reply with only the value.",
        "What is the backup-port? Reply with only the value.",
    ]
    expected = ["Recorded.", "BLUE-ORCHID-42", "9443"]
    owners = {key: f"ssd-{key}-{args.run_id}" for key in ("source-a", "source-b", "cold")}
    aliases = {"source-a": "prompt_cache_key", "source-b": "promptCacheKey", "cold": "kvmem.conversation_id"}
    conversations: dict[str, list[dict[str, str]]] = {
        "source-a": [{"role": "system", "content": system}, {"role": "user", "content": document}],
        "source-b": [{"role": "system", "content": system}, {"role": "user", "content": document}],
        "cold": [
            {"role": "system", "content": "Cold-control system. " + system},
            {"role": "user", "content": document.replace(args.run_id, "COLD-" + args.run_id)},
            {"role": "assistant", "content": "Recorded."},
            {"role": "user", "content": questions[0]},
        ],
    }
    rows: list[dict[str, Any]] = []

    def finish(checks: dict[str, bool]) -> int:
        result = {
            "name": args.name,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "run_id": args.run_id,
            "source_cold_stats": source_cold,
            "rows": rows,
            "summary": checks,
        }
        out = HERE / "acceptance-results" / f"prefix-owner-ssd-{args.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(checks, ensure_ascii=False), flush=True)
        return 0 if all(checks.values()) else 1

    def ask(label: str, question_index: int) -> dict[str, Any]:
        if question_index and any(row["conversation"] == label for row in rows):
            previous = [row for row in rows if row["conversation"] == label][-1]
            conversations[label].extend([
                {"role": "assistant", "content": previous["content"]},
                {"role": "user", "content": questions[question_index - 1]},
            ])
        before = memory_stats(args.stats_port)
        log_offset = request_log.stat().st_size if request_log.exists() else 0
        body, elapsed = chat(args.port, conversations[label], owners[label], aliases[label], 96)
        reuse_path = request_reuse_path(request_log, log_offset)
        after = memory_stats(args.stats_port)
        choice = (body.get("choices") or [{}])[0]
        usage = body.get("usage") or {}
        content = (choice.get("message") or {}).get("content") or ""
        row = {
            "conversation": label,
            "elapsed_seconds": round(elapsed, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "history_hits_delta": int(after.get("history_hits", 0)) - int(before.get("history_hits", 0)),
            "reuse_path": reuse_path,
            "disk_read_bytes_delta": int(after.get("disk_read_bytes", 0)) - int(before.get("disk_read_bytes", 0)),
            "disk_errors": after.get("disk_errors"),
            "retained_sessions": after.get("retained_sessions"),
            "host_payload_bytes": after.get("host_payload_bytes"),
            "disk_payload_bytes": after.get("disk_payload_bytes"),
            "prompt_ms": (body.get("timings") or {}).get("prompt_ms"),
            "content": content,
            "pass": content.strip().casefold() == expected[question_index].casefold(),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    a1 = ask("source-a", 0)
    conversations["source-b"].extend([
        {"role": "assistant", "content": a1["content"]},
        {"role": "user", "content": questions[0]},
    ])
    # Idle maintenance runs on an engine scheduling boundary, not from /stats.
    chat(args.port, [{"role": "user", "content": "Reply with only OK."}],
         f"ssd-maintenance-{args.run_id}", "kvmem.conversation_id", 8)
    deadline = time.time() + 30
    while time.time() < deadline:
        spilled = memory_stats(args.stats_port)
        if int(spilled.get("disk_payload_bytes", 0)) > 0 and not spilled.get("maintenance_pending", True):
            break
        time.sleep(0.25)
    source_cold = memory_stats(args.stats_port)
    if (int(source_cold.get("disk_payload_bytes", 0)) <= 0 or source_cold.get("maintenance_pending", True)) and not args.allow_unspilled:
        return finish({"source_spilled_to_disk": False, "source_spill_completed": False})
    b1 = ask("source-b", 1)
    a2 = ask("source-a", 1)
    b2 = ask("source-b", 2)
    cold = ask("cold", 1)

    checks = {
        "all_answers_pass": all(row["pass"] for row in rows),
        "source_spilled_to_disk": int(source_cold.get("disk_payload_bytes", 0)) > 0,
        "source_spill_completed": not source_cold.get("maintenance_pending", True),
        "foreign_owner_hit": int(b1["cached_tokens"] or 0) >= 7000 and b1["history_hits_delta"] == 1,
        "foreign_owner_shared_path": b1["reuse_path"] == "shared_stable_prefix",
        "foreign_owner_read_disk": b1["disk_read_bytes_delta"] > 0,
        "source_owner_survived": int(a2["cached_tokens"] or 0) >= 7000 and a2["history_hits_delta"] == 1,
        "source_owner_private_path": a2["reuse_path"].startswith("private_"),
        "forked_owner_reusable": int(b2["cached_tokens"] or 0) >= 7000 and b2["history_hits_delta"] == 1,
        "forked_owner_private_path": b2["reuse_path"].startswith("private_"),
        "cold_control_missed": int(cold["cached_tokens"] or 0) == 0 and cold["history_hits_delta"] == 0,
        "no_disk_errors": all(int(row["disk_errors"] or 0) == 0 for row in rows),
    }
    return finish(checks)


if __name__ == "__main__":
    raise SystemExit(main())
