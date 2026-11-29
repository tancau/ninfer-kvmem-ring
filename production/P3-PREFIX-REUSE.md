# P3 — KVMem exact prefix reuse

## Production baseline and rollback

The validated rollback baseline is `dspine-production.json`:

- Ternary Bonsai 2.5 27B, DSpine `--spec dflash`, draft 7.
- `prefill-chunk=256`, ngram 0, no `--kvmem-keep`.
- Native context cache stays disabled/root-only; KVMem owns history.
- Rollback tag: `pre-prefix-cache-20261129` at `d9eb3fa`.

The existing engine already reuses an exact same-session continuation. In the
6,000-word baseline probe, turn 2 hit 8,582 tokens and reduced prompt time from
10,462.946 ms to 267.285 ms. Re-running with `--derive-session-keys` produced the
same 8,582-token hit and no additional gain. This is existing behavior, not a
new prefix-cache improvement.

## Candidate design

The local candidate adds a narrow cross-owner exact-prefix fork without enabling
the native context cache:

- Chat accepts `prompt_cache_key`, OpenCode's `promptCacheKey`, and explicit
  `kvmem.conversation_id`; the explicit conversation id wins.
- Own-session lookup remains first and unchanged.
- A different named owner is considered only for a current user Query, with
  automatic sharing enabled, at least two retained sessions, one active lane,
  and RAM-backed KVMem. SSD forks and multi-lane source pinning are deliberately
  deferred.
- A hit still requires complete token/media/position identity, native state,
  archive coverage, and Query-replay validation.
- The child receives a fresh session identity, independent mean/selector state,
  forked COW Host KV records, and copied immutable checkpoint payloads.
- The source history is not consumed. Both source and child must remain reusable.
- Failed fork preparation falls back to ordinary prefix replay. Public reuse
  counters retain the admitted frontier; `history_hits` records completed native
  restores and is used by the acceptance probe to distinguish actual hits.

## Rejected shortcut: official v0.19.1 package

Official KVMem `v0.19.1` contains the upstream `chat-cache-owner` and
`cross-owner-fork` patches. The RTX30/sm86 package was downloaded and verified:

- Archive SHA-256: `9dbfdcf1e893cd60ba05a7f8b5a60522a472c1a2a5772bcbcfcf6a2650c0ea9c`
- Worker SHA-256: `fcf7ec6bb272a7b17515c17a7545d170ab39fea6261fca555fdd51e55d1dfea9`
- NInfer tree: `bb98e6d4d106096627df42219d73807c3caba48e`

It is not a viable candidate for the current model. Its KVMem admission gate
rejects baseline `--spec dflash`; `--spec dflash2` then fails because the current
DSpine composite artifact has no `dflash2` component. No production binary was
replaced.

## Build notes

The independent `sm86` candidate is `dspine-sm86-prefix/ninfer-serve.exe` with
SHA-256 `b721b3bf2ebf65b06122dd8333e1fcccf0f1bc63961917fba1c6c05e23979a64`.
The original production binary and DLL checksums remained unchanged.

Two pre-existing source/header mismatches had to be repaired to build the
candidate: `Parameters` could not be passed to `attach_lora(Parameters&)` while
declared `const`, and `generation_service.cpp` referenced token-id outcome
fields that were absent from its headers. Both fixes preserve existing behavior.

## Acceptance results

| Gate | Baseline | Candidate | Result |
|---|---:|---:|---|
| Cross-owner exact hit | 0 | 8,604 tokens | pass |
| Source owner after fork | — | 8,604 tokens, actual hit | pass |
| Forked owner continuation | — | 8,633 tokens, actual hit | pass |
| Cold control | 0 | 0 tokens, no actual hit | pass |
| Production prompt time, cold → shared | 9,929.7 ms | 440.7 ms | 21.62× |
| 80K rule retention | 3/3 | 3/3 | pass |
| Quality suite | 92/99 | 92/99 | pass |
| Fixed suite total | 316.28 s | 316.36 s | +0.027% (noise) |
| Fixed suite throughput | 458.50 tok/s | 459.50 tok/s | +0.217% |
| Speculative acceptance | 0.3555 | 0.3555 | identical |
| Crash recovery | 61.4–74.0 s historical | 71.6 s | recovered |

Evidence:

- `acceptance-results/prefix-owner-production-prefix.json`
- `acceptance-results/rules-local-fork-hard-20261129-140225.json`
- `evals/results/local-prefix-v2/summary.json`
- `acceptance-results/perf-baseline-prefix-pair.json`
- `acceptance-results/perf-local-prefix.json`
- `acceptance-results/compare-prefix-paired.json`
- `acceptance-results/p0-prefix-final.json`

Production is configured on `dspine-production-prefix.json` (same loopback
ports, independent candidate binary, two retained sessions). Roll back with
`Switch-DSpine-Config.bat dspine-production.json`; the original binary remains
in `dspine-sm86`.
