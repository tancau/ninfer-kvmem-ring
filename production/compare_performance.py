"""Compare two runs from performance_ab.py with identical fixed cases."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

METRICS = (
    "elapsed_seconds",
    "prompt_tokens_per_second",
    "speculative_acceptance",
    "completion_tokens",
    "reasoning_tokens",
)


def load_run(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("cases") or []
    if not rows:
        raise ValueError(f"no cases in {path}")
    return data


def stats(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 4),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def change(baseline: float | None, candidate: float | None) -> dict[str, Any]:
    if baseline is None or candidate is None:
        return {"delta": None, "percent": None}
    delta = candidate - baseline
    percent = delta / baseline * 100 if baseline else None
    return {"delta": round(delta, 4), "percent": round(percent, 3) if percent is not None else None}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    baseline_path = Path(args.baseline).resolve()
    candidate_path = Path(args.candidate).resolve()
    baseline = load_run(baseline_path)
    candidate = load_run(candidate_path)
    baseline_rows = {row["case"]: row for row in baseline["cases"]}
    candidate_rows = {row["case"]: row for row in candidate["cases"]}
    if set(baseline_rows) != set(candidate_rows):
        raise ValueError(
            "case sets differ: "
            f"baseline-only={sorted(set(baseline_rows) - set(candidate_rows))}, "
            f"candidate-only={sorted(set(candidate_rows) - set(baseline_rows))}"
        )

    per_case: dict[str, Any] = {}
    for name in sorted(baseline_rows):
        left = baseline_rows[name]
        right = candidate_rows[name]
        per_case[name] = {
            metric: {
                "baseline": left.get(metric),
                "candidate": right.get(metric),
                **change(left.get(metric), right.get(metric)),
            }
            for metric in METRICS
        }

    groups: dict[str, Any] = {}
    for group in ("short", "medium", "long", "all"):
        names = sorted(baseline_rows) if group == "all" else sorted(
            name for name in baseline_rows if name.startswith(f"{group}-")
        )
        left_rows = [baseline_rows[name] for name in names]
        right_rows = [candidate_rows[name] for name in names]
        groups[group] = {
            "cases": len(names),
            "metrics": {
                metric: {
                    "baseline": stats(left_rows, metric),
                    "candidate": stats(right_rows, metric),
                    **change(
                        stats(left_rows, metric).get("mean"),
                        stats(right_rows, metric).get("mean"),
                    ),
                }
                for metric in METRICS
            },
        }

    result = {
        "baseline": str(baseline_path),
        "candidate": str(candidate_path),
        "baseline_name": baseline.get("name"),
        "candidate_name": candidate.get("name"),
        "baseline_config_sha256": baseline.get("config_sha256"),
        "candidate_config_sha256": candidate.get("config_sha256"),
        "per_case": per_case,
        "groups": groups,
        "suite_elapsed_seconds": {
            "baseline": baseline.get("overall", {}).get("elapsed_seconds"),
            "candidate": candidate.get("overall", {}).get("elapsed_seconds"),
            **change(
                baseline.get("overall", {}).get("elapsed_seconds"),
                candidate.get("overall", {}).get("elapsed_seconds"),
            ),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
