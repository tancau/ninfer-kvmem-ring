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
  and RAM-backed KVMem in the validated production configuration. The separate
  transactional SSD-capable candidate is documented in `P5-SSD-FORK.md`;
  multi-lane source pinning remains deferred.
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
SHA-256 `d11197419e7e1db3e21ef7d8d842a9de0d9e7bd45da6dc178ffb9032603be7b3`.
It includes the default-off transactional SSD fork path documented in
`P5-SSD-FORK.md`; the validated production configuration remains RAM-only.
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
| Production prompt time, cold → shared | 11,593.7 ms | 485.0 ms | 23.91× |
| 80K rule retention | 3/3 | 3/3 | pass |
| Quality suite | 92/99 | 92/99 | pass |
| Fixed suite total | 316.28 s | 316.36 s | +0.027% (noise) |
| Fixed suite throughput | 458.50 tok/s | 459.50 tok/s | +0.217% |
| Speculative acceptance | 0.3555 | 0.3555 | identical |
| Crash recovery | 61.4–78.3 s observed | 78.3 s | recovered |

Evidence:

- `acceptance-results/prefix-owner-production-prefix-s4.json`
- `acceptance-results/rules-local-prefix-s4-hard-20261129-164011.json`
- `evals/results/local-prefix-v4/summary.json`
- `acceptance-results/perf-baseline-prefix-pair.json`
- `acceptance-results/perf-local-prefix.json`
- `acceptance-results/compare-prefix-paired.json`
- `acceptance-results/perf-baseline-current-check.json`
- `acceptance-results/perf-prefix-s4-current.json`
- `acceptance-results/compare-prefix-s4-current.json`
- `acceptance-results/p0-prefix-s4-final.json`

The original paired run remains the clean performance comparison (+0.027%
elapsed, noise). A later same-condition check under heavier GPU load had large
baseline outliers (491.74 s vs 421.31 s); token counts and acceptance remained
identical, so it is not used to claim a speedup.

Production is configured on `dspine-production-prefix.json` (same loopback
ports, independent candidate binary, four retained sessions). Roll back with
`Switch-DSpine-Config.bat dspine-production.json`; the original binary remains
in `dspine-sm86`.

## Retention tuning

A fixed workload created ten unique 2,913-token owners, then revisited them in
reverse order:

| `--kvmem-sessions` | Revisit hits | Max retained | Peak Host payload | Evictions |
|---:|---:|---:|---:|---:|
| 2 | 2/10 | 2 | 109 MiB | 16 |
| 4 | 4/10 | 4 | 217 MiB | 12 |
| 8 | 8/10 | 8 | 431 MiB | 4 |

Production uses four: it doubles independent-owner retention over the first
release while remaining well below the 12 GiB Host budget for long histories.
Evidence: `acceptance-results/retention-sessions{2,4,8}-*.json`.

## Log audit

The old baseline log contains 1,690 completed requests and zero
`shared_stable_prefix` hits. The new production log contains observed
`shared_stable_prefix` reuse. Owner values themselves are not written to request
logs, so real owner-key coverage cannot be calculated from logs alone; clients
should keep sending stable `promptCacheKey`/`prompt_cache_key` or
`kvmem.conversation_id`.

Evidence: `acceptance-results/prefix-log-audit.json`.

## Adaptive DSpine experiment

An opt-in eager adaptive controller was implemented and exercised, but rejected
for production: fixed-7 eager took 409.06 s, adaptive eager 431.44 s (+5.47%),
and fixed-7 Graph remained substantially faster. The default fixed-7 Graph path
is unchanged. See `P4-ADAPTIVE-DSPINE.md`.
