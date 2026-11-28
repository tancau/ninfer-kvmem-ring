"""Smoke and optional crash-recovery acceptance for the DSpine production stack."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> tuple[int, dict[str, Any], float]:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
            return response.status, json.loads(body) if body else {}, time.time() - started
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return exc.code, parsed, time.time() - started


def terminate_pid(pid: int) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(0x0001, False, pid)
    if not handle:
        raise OSError(f"OpenProcess failed for PID {pid}")
    try:
        if not kernel32.TerminateProcess(handle, 1):
            raise OSError(f"TerminateProcess failed for PID {pid}")
    finally:
        kernel32.CloseHandle(handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "dspine-production.json"))
    parser.add_argument("--out", default=str(HERE / "acceptance-results" / f"p0-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"))
    parser.add_argument("--crash-test", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    proxy_port = config["proxy"]["listen_port"]
    stats_port = config["engine"]["stats_port"]
    status_path = Path(config["paths"]["status_file"])
    result: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": args.config,
        "checks": {},
    }

    status, body, elapsed = http_json(f"http://127.0.0.1:{stats_port}/health")
    result["checks"]["engine_health"] = {"status": status, "elapsed": elapsed, "body": body}
    status, body, elapsed = http_json(f"http://127.0.0.1:{proxy_port}/healthz")
    result["checks"]["proxy_health"] = {"status": status, "elapsed": elapsed, "body": body}
    status, body, elapsed = http_json(f"http://127.0.0.1:{proxy_port}/v1/models")
    result["checks"]["models"] = {"status": status, "elapsed": elapsed, "body": body}

    prompts = [
        ("short_chat", "用一句话说明 KV cache 的作用。", 128),
        ("code", "Implement rle(s: str) -> str. Run-length encode lowercase strings; return only one Python code block.", 4096),
        ("strict_json", "Reply with valid JSON only: {\"ok\":true,\"items\":[1,2,3]}. No markdown.", 128),
    ]
    for name, prompt, max_tokens in prompts:
        payload = {
            "model": "bonsai2.5-27b",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
        }
        status, body, elapsed = http_json(f"http://127.0.0.1:{proxy_port}/v1/chat/completions", payload, timeout=300)
        choice = (body.get("choices") or [{}])[0]
        result["checks"][name] = {
            "status": status,
            "elapsed": elapsed,
            "finish_reason": choice.get("finish_reason"),
            "content": (choice.get("message") or {}).get("content"),
            "usage": body.get("usage"),
        }

    # Protocol conflict regression: thinking=off must not be sent together with
    # an effort field. The proxy removes the conflicting effort.
    payload = {
        "model": "bonsai2.5-27b",
        "messages": [{"role": "user", "content": "Reply with OK only."}],
        "temperature": 0,
        "max_tokens": 64,
        "stream": False,
        "enable_thinking": False,
        "reasoning_effort": "low",
    }
    status, body, elapsed = http_json(f"http://127.0.0.1:{proxy_port}/v1/chat/completions", payload, timeout=120)
    result["checks"]["thinking_conflict_normalized"] = {"status": status, "elapsed": elapsed, "body": body}

    if args.crash_test:
        before = json.loads(status_path.read_text(encoding="utf-8"))
        engine_pid = int(before["engine_pid"])
        crash_started = time.time()
        terminate_pid(engine_pid)
        down_seen = False
        recovered = False
        samples: list[dict[str, Any]] = []
        deadline = time.time() + 180
        while time.time() < deadline:
            try:
                proxy_status, _, _ = http_json(f"http://127.0.0.1:{proxy_port}/healthz", timeout=2)
            except Exception:
                proxy_status = 0
            if proxy_status == 503:
                down_seen = True
            try:
                current = json.loads(status_path.read_text(encoding="utf-8"))
            except Exception:
                current = {}
            if current.get("engine_restarts", 0) > before.get("engine_restarts", 0) and current.get("engine_health") and current.get("proxy_health"):
                recovered = True
                samples.append({"elapsed": round(time.time() - crash_started, 3), "state": current.get("state"), "engine_restarts": current.get("engine_restarts")})
                break
            samples.append({"elapsed": round(time.time() - crash_started, 3), "proxy_status": proxy_status, "state": current.get("state")})
            time.sleep(0.5)
        result["checks"]["crash_recovery"] = {
            "engine_pid": engine_pid,
            "down_seen": down_seen,
            "recovered": recovered,
            "recovery_seconds": round(time.time() - crash_started, 3),
            "samples": samples,
        }

    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    ok = all(
        result["checks"][name].get("status") == 200
        for name in ("engine_health", "proxy_health", "models", "short_chat", "code", "strict_json", "thinking_conflict_normalized")
    )
    if args.crash_test:
        ok = ok and result["checks"]["crash_recovery"]["recovered"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
