# Production quality gate

The versioned public Netsphere v1 suite contributes 99 objectively scored items:

- math: 20
- code: 16
- json/tool: 14
- instruction following: 14
- bizarre/trick questions: 20
- grounded hallucination resistance: 15

The P0 acceptance script adds a live protocol-conflict canary, giving 100 checked items across the production gate.

## Run

```bat
py -3 -u "I:\Bonsai-Project\ninfer-dspine-kvmem\production\run_quality_eval.py" --name baseline
```

Results are written under `production/evals/results/<name>/`:

- `summary.json` — pass counts, rates and latency/token summary;
- `report.log` — Netsphere report;
- `run.log` — per-item progress;
- `<model>/` — raw scored JSONL rows;
- `transcripts/` — raw model outputs.

Use the same `--seed`, model file, token budget and production config for every arm. The default 6,144-token budget is intentionally part of the gate: responses that exhaust it in reasoning are scored as failures, and `summary.json` records finish reasons so truncation is visible rather than hidden. Compare with:

```bat
py -3 "I:\Bonsai-Project\ninfer-dspine-kvmem\production\evals\netsphere-eval\harness.py" compare --runs <baseline> <candidate> --out <comparison> --baseline <baseline-model-name>
```

The code category executes generated Python in isolated temporary directories. Run the gate on a trusted local account/container.
