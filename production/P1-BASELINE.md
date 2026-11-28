# P1 quality baseline

Config: `dspine-production.json` (`prefill-chunk=256`, DSpine draft 7, ngram 0, no `--kvmem-keep`)

## 99-item public suite

| Category | Pass |
|---|---:|
| Math | 19/20 |
| Code | 13/16 |
| JSON/tool | 13/14 |
| Instruction following | 14/14 |
| Bizarre/trick | 19/20 |
| Grounded hallucination resistance | 14/15 |
| **Overall** | **92/99 (92.93%)** |

- Elapsed: **1,414.4s**
- Mean latency: **14.276s**
- p50 latency: **4.311s**
- p90 latency: **30.606s**
- Max latency: **168.243s**
- Finish reasons: **94 stop, 5 length**
- Five failures were token-budget truncations; two were substantive logic/format errors.

## Targeted rule retention

Three 80K-token long-session scenarios:

- Standing rules: **PASS**
- Corrected rule: **PASS**
- Cancelled rule: **PASS**
- Overall: **3/3**

## Fixed performance suite

- 8 short prompts, 4 medium (~8.4K tokens), 4 long (~42K tokens).
- Medium cold prefill: **838–848 tok/s**
- Long cold prefill: **635–655 tok/s**
- Long prompt elapsed: **64.8–67.3s**
- Mean speculative acceptance across all cases: **33.1%**

Raw evidence: `evals/results/baseline/`, `acceptance-results/rules-baseline-hard-*.json`, and `acceptance-results/perf-20261129-012615.json`.

Follow-up candidate measurements and the final keep/reject decision are in `P1-TUNING.md`. The later official MTP experiment is documented in `P2-MTP-EXPERIMENT.md`.
