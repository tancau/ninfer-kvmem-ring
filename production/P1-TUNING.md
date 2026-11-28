# P1 performance tuning results

Date: 2026-11-29

Final decision: **retain the baseline configuration**. None of the three tested candidates produced a net speedup, and `ngram=15` also failed the code smoke check.

## Method

- Same RTX 3060, engine binary, model, proxy and fixed 16-case suite.
- Cases: 8 short, 4 medium (~8.4K prompt tokens), 4 long (~42K prompt tokens).
- Sequential runs, concurrency 1, no competing model process.
- The baseline was run again after all candidates. Candidate deltas below use this later `baseline-repeat` as the reference to reduce time/thermal drift.
- Raw results include config SHA256 and production status for runs produced after the instrumentation update.

## Paired performance

| Config | Suite elapsed | vs baseline | Medium prefill mean (range) | vs baseline | Long prefill mean (range) | vs baseline | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline repeat: prefill 256 / draft 7 / ngram 0 | 355.06s | — | 835.5 tok/s (817.2–849.5) | — | 640.8 tok/s (636.0–654.0) | — | **Keep** |
| prefill 512 | 361.98s | **+1.95%** | 860.4 tok/s (855.5–862.6) | +2.99% | 617.5 tok/s (602.0–623.1) | **−3.64%** | Reject: long-context regression |
| draft 5 | 388.31s | **+9.37%** | 754.7 tok/s (750.9–758.3) | **−9.67%** | 583.9 tok/s (579.5–592.2) | **−8.88%** | Reject: clear regression |
| ngram 15 | 366.54s | **+3.23%** | 783.1 tok/s (763.7–811.9) | **−6.27%** | 624.2 tok/s (614.9–632.5) | **−2.60%** | Reject: slower and code smoke failed |

The original baseline run was 351.32s. The repeat was 355.06s (+1.07%), while long-prompt mean prefill changed only −0.28%; this is the observed run-to-run variation. The candidate regressions above are larger than that variation.

Draft 5 raised mean speculative acceptance from 35.55% to 42.73%, but the fixed suite still took 9.37% longer. Acceptance rate alone is therefore not a valid speed proxy for this stack.

## Quality gate

- No candidate was promoted, so the validated production quality remains **92/99 (92.93%)** with **3/3** hard rule-retention passes.
- `ngram=15` returned HTTP 200 but the code smoke hit the 4,096-token limit with empty content; the fixed-suite code case also returned malformed/truncated code. It was rejected without spending another 99-item run.
- Baseline final smoke passed chat, code, strict JSON and thinking/effort normalization.

## `--kvmem-keep`

The source tree contains the option, but the deployed production binary rejects it. A full rebuild required 286 objects; after lowering build parallelism to 4, the first CUDA object still took about 6 minutes. The build was stopped rather than deploying an unverified engine. **No keep-related quality or speed gain is claimed.**

## Raw evidence

- `acceptance-results/perf-20261129-012615.json` — original baseline.
- `acceptance-results/perf-baseline-repeat.json` — final baseline repeat.
- `acceptance-results/perf-20261129-015131.json` — prefill 512.
- `acceptance-results/perf-draft5.json` — draft 5.
- `acceptance-results/perf-ngram15.json` — ngram 15.
- `acceptance-results/compare-repeat-*.json` — paired deltas against the repeat baseline.
- `acceptance-results/p0-final-v2.json` — final smoke and crash recovery.
- `evals/results/baseline/summary.json` — 99-item quality baseline.
