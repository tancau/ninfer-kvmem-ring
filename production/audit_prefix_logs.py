"""Summarize prefix-reuse evidence from NInfer request logs and optional live stats."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def summarize(path: Path) -> dict[str, Any]:
    rows = load(path)
    startups = [row for row in rows if row.get("artifact_type") == "ninfer_serve_request_log" and "argv" in row]
    done = [row for row in rows if row.get("event") == "request_done"]
    starts = [row for row in rows if row.get("event") == "request_start"]
    paths = Counter(str((row.get("result") or {}).get("prefix_reuse_path", "unknown")) for row in done)
    prompt_tokens = sum(int((row.get("result") or {}).get("prompt_tokens") or 0) for row in done)
    cached_tokens = sum(int((row.get("result") or {}).get("prefix_cache_hit_tokens") or 0) for row in done)
    computed_tokens = sum(int((row.get("result") or {}).get("computed_prefill_tokens") or 0) for row in done)
    shared = [row for row in done if (row.get("result") or {}).get("prefix_reuse_path") == "shared_stable_prefix"]
    argv = startups[-1].get("argv", []) if startups else []

    def arg(name: str, default: Any = None) -> Any:
        try:
            return argv[argv.index(name) + 1]
        except (ValueError, IndexError):
            return default

    return {
        "path": str(path),
        "requests": len(done),
        "request_starts": len(starts),
        "reuse_paths": dict(sorted(paths.items())),
        "shared_stable_prefix_requests": len(shared),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "computed_prefill_tokens": computed_tokens,
        "cache_token_rate": round(cached_tokens / prompt_tokens, 6) if prompt_tokens else 0.0,
        "engine_exe": argv[0] if argv else None,
        "kvmem_sessions": arg("--kvmem-sessions"),
        "draft_tokens": arg("--draft-tokens"),
        "owner_key_coverage": "not_recorded",
        "owner_key_note": "Request logs do not include cache owner values; shared_stable_prefix hits prove owner-aware reuse occurred.",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", action="append", required=True)
    parser.add_argument("--stats-url")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result: dict[str, Any] = {"logs": [summarize(Path(path)) for path in args.log]}
    if args.stats_url:
        with urllib.request.urlopen(args.stats_url, timeout=10) as response:
            stats = json.loads(response.read().decode())
        result["live_stats"] = {
            "uptime_seconds": stats.get("uptime_seconds"),
            "requests": stats.get("requests"),
            "counters": stats.get("counters"),
            "kvmem": stats.get("kvmem"),
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
