"""Compare two production quality runs with paired McNemar statistics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load_rows(run: Path, model: str) -> dict[str, dict[str, dict[str, Any]]]:
    data: dict[str, dict[str, dict[str, Any]]] = {}
    for path in sorted((run / model).glob("*.jsonl")):
        if path.stem == "nonsense":
            continue
        data[path.stem] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            data[path.stem][row["id"]] = row
    return data


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--model", default="bonsai25-dspine")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    baseline_dir = Path(args.baseline)
    candidate_dir = Path(args.candidate)
    baseline = load_rows(baseline_dir, args.model)
    candidate = load_rows(candidate_dir, args.model)
    categories: dict[str, Any] = {}
    total_b = total_c = total_a = total_d = total_n = 0
    for category in sorted(set(baseline) & set(candidate)):
        a = baseline[category]
        b = candidate[category]
        ids = sorted(set(a) & set(b))
        left_only = sum(1 for item in ids if a[item]["pass"] and not b[item]["pass"])
        right_only = sum(1 for item in ids if b[item]["pass"] and not a[item]["pass"])
        left_pass = sum(1 for item in ids if a[item]["pass"])
        right_pass = sum(1 for item in ids if b[item]["pass"])
        categories[category] = {
            "n": len(ids),
            "baseline_pass": left_pass,
            "candidate_pass": right_pass,
            "delta_pp": round((right_pass - left_pass) / len(ids) * 100, 2) if ids else None,
            "baseline_only": left_only,
            "candidate_only": right_only,
            "mcnemar_p": round(mcnemar(left_only, right_only), 6),
        }
        total_b += left_only
        total_c += right_only
        total_a += left_pass
        total_d += right_pass
        total_n += len(ids)
    baseline_summary = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    candidate_summary = json.loads((candidate_dir / "summary.json").read_text(encoding="utf-8"))
    result = {
        "baseline": str(baseline_dir),
        "candidate": str(candidate_dir),
        "categories": categories,
        "overall": {
            "n": total_n,
            "baseline_pass": total_a,
            "candidate_pass": total_d,
            "delta_pp": round((total_d - total_a) / total_n * 100, 2) if total_n else None,
            "baseline_only": total_b,
            "candidate_only": total_c,
            "mcnemar_p": round(mcnemar(total_b, total_c), 6),
        },
        "latency_delta_seconds": {
            "mean": round(candidate_summary["latency_seconds"]["mean"] - baseline_summary["latency_seconds"]["mean"], 3),
            "p50": round(candidate_summary["latency_seconds"]["p50"] - baseline_summary["latency_seconds"]["p50"], 3),
            "p90": round(candidate_summary["latency_seconds"]["p90"] - baseline_summary["latency_seconds"]["p90"], 3),
        },
        "completion_tokens_delta": {
            "mean": round(candidate_summary["completion_tokens"]["mean"] - baseline_summary["completion_tokens"]["mean"], 1),
        },
        "elapsed_seconds_delta": round(candidate_summary["elapsed_seconds"] - baseline_summary["elapsed_seconds"], 1),
    }
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
