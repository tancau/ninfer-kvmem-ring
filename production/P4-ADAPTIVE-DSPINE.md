# P4 — Adaptive DSpine experiment

## Decision

Rejected for production. Keep fixed DSpine 7 with CUDA Graphs. The adaptive
implementation is opt-in (`--adaptive-dspine`) and defaults off; it is retained
only as an experimental path for future graph-family work.

## Fixed controls

All arms used the same Bonsai 2.5 27B DSpine artifact, RK4V4, prefill 256,
ngram 0, one lane and the fixed 16-case suite.

| Arm | Long-case mean | Suite total | Mean acceptance |
|---|---:|---:|---:|
| draft 1 | 79.156 s | 444.98 s | 0.7560 |
| draft 3 | 77.205 s | 417.25 s | 0.5280 |
| draft 5 (prior) | 73.087 s | 388.31 s | 0.4273 |
| draft 7 Graph | 59.534 s | 316.36 s | 0.3555 |
| draft 7 eager | 76.581 s | 409.06 s | 0.3522 |
| adaptive 1–7 eager | 79.096 s | 431.44 s | 0.6616 |

Higher acceptance did not imply lower wall time. DSpine's proposal, full-head,
refinement and verification work scales with the selected width; narrow rounds
lost more committed tokens per round than they saved in device work.

## Adaptive implementation

- CLI: `--adaptive-dspine`.
- Valid only for DSpine, draft 7, full head, ngram 0, one lane and
  `--no-cuda-graph`.
- Maximum frame/workspace remains 7; every selectable width 1–7 is included in
  workspace planning.
- First eight neural rounds execute fixed 7 while the controller observes
  survival and measured execution cost.
- Later rounds use `MtpAdaptiveBatchController::reset(7, 1)` batch-locally.
- `DFlashDecodeState::narrowed(k)`, proposal columns, neural proposal count,
  verification width and pending record width all use the same selected `k`.
- Fixed mode is unchanged when the option is absent.

The controller contracted too aggressively. Example late-request distributions
were 15 rounds at width 2, or a mix of widths 1–2, despite fixed-7 eager being
faster. Adaptive eager was 5.47% slower than fixed-7 eager and 36.38% slower than
the clean fixed-7 Graph measurement.

## Why Graph mode is deferred

Adaptive width changes DSpine kernel template rows, proposal/head shapes,
verification geometry and graph topology. Safe adaptive Graph execution requires
one captured family per width plus width-specific representative ingress and a
larger graph allowance. That is materially heavier on the 16 GB RTX3060 and is
not justified by the eager result.

## Evidence

- `acceptance-results/perf-dspine-draft1.json`
- `acceptance-results/perf-dspine-draft3.json`
- `acceptance-results/perf-draft5.json`
- `acceptance-results/perf-local-prefix.json`
- `acceptance-results/perf-dspine-fixed7-eager.json`
- `acceptance-results/perf-dspine-adaptive-eager.json`
- `acceptance-results/compare-fixed7-adaptive-eager.json`
- `acceptance-results/compare-graph7-adaptive-eager.json`
