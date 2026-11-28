"""Run the versioned 99-item public Netsphere quality suite against production."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return 200 <= response.status < 300
    except Exception:
        return False


def summarize(run_dir: Path, model_name: str) -> dict[str, Any]:
    categories: dict[str, list[bool]] = defaultdict(list)
    latencies: list[float] = []
    completion_tokens: list[int] = []
    finish_reasons: Counter[str] = Counter()
    failure_reasons: Counter[str] = Counter()
    for path in sorted((run_dir / model_name).glob("*.jsonl")):
        if path.stem in {"nonsense"}:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            categories[path.stem].append(bool(row.get("pass")))
            finish_reasons[str(row.get("finish"))] += 1
            if not row.get("pass"):
                failure_reasons[str(row.get("why"))] += 1
            if isinstance(row.get("latency"), (int, float)):
                latencies.append(float(row["latency"]))
            if isinstance(row.get("ct"), int):
                completion_tokens.append(row["ct"])
    def stats(values: list[bool]) -> dict[str, Any]:
        return {"pass": sum(values), "n": len(values), "rate": round(sum(values) / len(values), 4) if values else None}
    ordered = {key: stats(categories[key]) for key in sorted(categories)}
    all_values = [value for values in categories.values() for value in values]
    return {
        "categories": ordered,
        "overall": stats(all_values),
        "latency_seconds": {
            "mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "p50": round(sorted(latencies)[len(latencies) // 2], 3) if latencies else None,
            "p90": round(sorted(latencies)[int(0.9 * (len(latencies) - 1))], 3) if latencies else None,
            "max": round(max(latencies), 3) if latencies else None,
        },
        "completion_tokens": {
            "mean": round(sum(completion_tokens) / len(completion_tokens), 1) if completion_tokens else None,
            "max": max(completion_tokens) if completion_tokens else None,
        },
        "finish_reasons": dict(finish_reasons),
        "failure_reasons": dict(failure_reasons),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", default=str(HERE / "dspine-production.json"))
    parser.add_argument("--models", default=str(HERE / "evals" / "models.json"))
    parser.add_argument("--harness", default=str(HERE / "evals" / "netsphere-eval" / "harness.py"))
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    proxy_port = config["proxy"]["listen_port"]
    if not http_ok(f"http://127.0.0.1:{proxy_port}/healthz"):
        raise SystemExit("production proxy is not healthy")

    out = HERE / "evals" / "results" / args.name
    if out.exists():
        raise SystemExit(f"output already exists: {out}")
    out.mkdir(parents=True)
    models = json.loads(Path(args.models).read_text(encoding="utf-8"))
    model_name = models[0]["name"]
    command = [
        sys.executable,
        args.harness,
        "run",
        "--models-file",
        args.models,
        "--out",
        str(out),
        "--only",
        "math,code,json_tool,instruct,bizarre,grounded",
        "--seed",
        str(args.seed),
        "--max-tokens",
        str(args.max_tokens),
        "--timeout",
        str(args.timeout),
        "--concurrency",
        "1",
    ]
    started = time.time()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    with (out / "run.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    if process.returncode != 0:
        raise SystemExit(f"harness failed with {process.returncode}; see {out / 'run.log'}")
    with (out / "report.log").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, args.harness, "report", "--out", str(out)], stdout=log, stderr=subprocess.STDOUT, check=True, env=env)

    status_path = Path(config["paths"]["status_file"])
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    summary = {
        "name": args.name,
        "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - started, 1),
        "config": args.config,
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "production_status": status,
        "command": command,
        "model": model_name,
        "suite": "netsphere-public-v1-99",
        **summarize(out, model_name),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
