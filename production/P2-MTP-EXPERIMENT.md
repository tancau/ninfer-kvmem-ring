# P2 official MTP experiment

Date: 2026-11-29

Decision: **reject the official MTP artifact and restore the DSpine baseline**. The fixed performance suite showed a small MTP1 gain, but the paired 99-item quality suite showed a large regression.

## Artifacts tested

- Model: `WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-v3`
- File: `Ternary-Bonsai-2.5-27B-PQ2_0-ninfer-v3.ninfer`
- Size: 7,916,473,344 bytes
- SHA256: `476ed21eb4c0a99fee491eff111257d00514188c3e304a7b1fef7fd5941dc6b7`
- Engine fallback: `iamwavecut/ninfer-all` Windows CUDA 12.9 release `2026-11-28.4`
- Engine package SHA256: `62c64b9b1b301c85a294ce6b585d510d2d87bc8d2c46df7e7253640d379dada9`

The current KVMem engine loaded the official artifact successfully with `--spec mtp`, so no engine rebuild was needed for the first path.

## Fixed performance suite

Reference: `perf-baseline-repeat.json`, 355.06 seconds.

| Candidate | Suite elapsed | vs baseline | Medium prefill | Long prefill | Decision |
|---|---:|---:|---:|---:|---|
| Current engine, MTP1 | 347.89s | **−2.02%** | +2.87% | +3.54% | Rejected on quality |
| Current engine, MTP3 | 355.37s | +0.09% | −6.00% | −0.13% | Rejected |
| NInfer-all, MTP3/MTP1 | not completed | — | — | — | Rejected on code smoke |

MTP1's fixed-suite gain was concentrated in medium/long prompts. Short requests were 7.20% slower overall: the code case used its entire 512-token budget on reasoning and returned empty content, while the baseline returned a valid implementation.

## Paired 99-item quality suite

Same suite, seed `20261129`, 6,144-token budget, concurrency 1, `reasoning_effort=low`.

| Metric | Baseline | MTP1 | Change |
|---|---:|---:|---:|
| Overall | 92/99 | **74/99** | **−18.18 pp** |
| Math | 19/20 | **6/20** | −65.00 pp |
| Code | 13/16 | 12/16 | −6.25 pp |
| Instruction following | 14/14 | 12/14 | −14.29 pp |
| Bizarre/trick | 19/20 | 16/20 | −15.00 pp |
| Mean latency | 14.276s | **24.591s** | +10.315s |
| Suite elapsed | 1,414.4s | **2,436.8s** | +1,022.4s |

Paired McNemar: 19 baseline-only passes, 1 candidate-only pass, `p=0.00004`. The regression is decisive, not run noise.

## NInfer-all fallback

The Windows prebuilt engine started with the official artifact, but all three smoke variants returned empty code content after consuming the reasoning budget:

- MTP3 with invariant attention: 85.68s, 4,096 reasoning tokens, empty content.
- MTP1 with invariant attention: 77.21s, 3,767 reasoning tokens, empty content.
- MTP1 without invariant attention: 69.24s, 3,542 reasoning tokens, empty content.

The fallback also lacks the current active `--kvmem-*` retrieval interface on Windows; the test used a 64K physical context. It is not a drop-in replacement for the 262K virtual-context production stack.

## Final state

- Production is restored to `dspine-production.json` with DSpine draft 7, prefill 256 and ngram 0.
- Final smoke and crash recovery passed again: 503 after 1.122s, health restored in 61.423s.
- No MTP configuration was promoted.

Raw evidence:

- `acceptance-results/perf-mtp1.json`
- `acceptance-results/perf-mtp3.json`
- `acceptance-results/compare-repeat-mtp1.json`
- `acceptance-results/compare-repeat-mtp3.json`
- `acceptance-results/p0-mtp1-smoke.json`
- `acceptance-results/p0-mtp3-smoke.json`
- `acceptance-results/p0-ninferall-mtp3-smoke.json`
- `acceptance-results/p0-ninferall-mtp1-smoke.json`
- `acceptance-results/p0-ninferall-mtp1-fast-smoke.json`
- `evals/results/mtp1-current/`
- `evals/results/compare-baseline-mtp1-current.json`
- `acceptance-results/p0-final-v3.json`
