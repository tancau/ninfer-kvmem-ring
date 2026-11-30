# P5 — Transactional SSD-backed cross-owner KVMem forks

## Status

Candidate only. Production has not been promoted to the SSD configuration.
The validated RAM production candidate remains `dspine-production-prefix.json`;
rollback remains `dspine-production.json` / tag `pre-prefix-cache-20261129`.

An earlier SSD candidate was rejected after runtime AVs. It validated the
prepared child through a borrowed pointer but never moved that child into the
destination `SequenceState`, then dereferenced an empty checkpoint. The fix
transfers `prepared->fork` into the existing child owner before validation and
adds an explicit selected-checkpoint invariant. No crashing binary is retained
as a production candidate. A second independent static re-review found no
remaining concrete code blocker after the coverage-pinning, accounting,
suspension, and test-hardening fixes; runtime gates below remain mandatory.

## Scope

- Keep Ternary Bonsai 2.5 27B and fixed DSpine7 + CUDA Graph.
- Keep native context cache disabled/root-only; KVMem exclusively owns history.
- Keep the validated RAM fork path unchanged when `--kvmem-disk-mib=0`.
- Enable foreign exact-prefix forks only for named owners, one lane, at least
  two retained sessions, and complete token/media/position/state proof.
- Prepare cold StateImage/KV payloads and a transaction-owned child before any
  native publication. A failed read/cancellation falls back without consuming
  the source.

## Safety invariants

- The prepared child is moved into the destination `SequenceState`; validation
  of a borrowed pointer alone is not publication.
- Source Host KV records are COW. Child-only writes detach; source and child can
  remain reusable independently.
- Staging reservations, shared-payload deduplication, pending-fork accounting,
  source-generation rechecks, and post-preparation cancellation checks are part
  of the transaction.
- Whole-window replacement drains pending append/window work first.
- A selected coverage checkpoint is pinned through cold-state publication;
  restoring-source scans include coverage slots, not only the fixed catalog.
- In-flight idle and coverage spill extents are included in fork admission.
- Idle spill requests survive transaction boundaries and retry publication when
  a selected source is temporarily pinned. A suspended engine does not spin on
  maintenance-only work.
- `/stats` exposes `kvmem.maintenance_pending`; SSD acceptance waits for a real
  maintenance barrier rather than treating aggregate disk bytes as proof that a
  particular checkpoint is cold.

## Candidate configuration

`dspine-ssd-fork-test.json`:

- H=2048 MiB, D=4096 MiB, sessions=4, one lane.
- `--kvmem-verify-transfers`.
- Isolated spill directory `I:\Bonsai-Project\Bonsai-App\kvmem-spill-ssd-test`.
- Same model, DSpine7 Graph, RK4V4, prefill256 and ngram0 as RAM production.

Current candidate `dspine-sm86-prefix/ninfer-serve.exe`: 717,722,112 bytes,
SHA-256 `d11197419e7e1db3e21ef7d8d842a9de0d9e7bd45da6dc178ffb9032603be7b3`.
`Build-DSpine-Prefix.bat` now fails if the executable or runtime DLL copy fails,
so a stale binary cannot be reported as a successful build.

## Runtime evidence

Two clean runs on the same candidate binary passed every SSD gate:

| Gate | v15 | v16 |
|---|---:|---:|
| Foreign exact-prefix hit | 8,604 tokens | 8,604 tokens |
| Foreign actual restore | 1 | 1 |
| Foreign reuse path | `shared_stable_prefix` | `shared_stable_prefix` |
| Foreign SSD read | 246,228,992 B | 246,228,992 B |
| Source survived | 8,604 tokens, private hit | 8,604 tokens, private hit |
| Child reusable | 8,633 tokens, private hit | 8,633 tokens, private hit |
| Cold control | 0 tokens, no hit | 0 tokens, no hit |
| Disk errors | 0 | 0 |

Evidence:

- `acceptance-results/prefix-owner-ssd-ssd-fork-v15.json`
- `acceptance-results/prefix-owner-ssd-ssd-fork-v16.json`

Reproduce with `production_supervisor.py run --config dspine-ssd-fork-test.json`,
then `prefix_owner_ssd_ab.py --name <run>`. The probe waits for
`maintenance_pending=false`, checks exact answers and request-log reuse paths,
and requires a nonzero foreign SSD-read delta.

The RAM-path regression on the same binary also passed: 8,604-token foreign
hit, source and child reuse, zero-token cold control, and 23.515× shared-vs-cold
prompt speedup (`prefix-owner-ssd-candidate-ram-v2.json`).

The full `ninfer_ssd_failure` executable passed. The foreign-fork portion
injected a real StateImage `ReadFile` failure, compared fallback tokens exactly
with an independent no-SSD reference (`32/32`, exact), verified no history hit
was published, then blocked a second foreign cold read and confirmed cancellation
plus private source-owner survival. Evidence: `acceptance-results/ssd-failure-final.log`.
The 16 production proxy/supervisor unit tests also passed.

The fixed RAM-production performance pair completed with identical completion,
reasoning and speculative-acceptance counts. Total elapsed was 346.63 s baseline
vs 351.86 s candidate (+1.509%); long-case mean was +0.847%. Isolated short-1
and medium-1 outliers affected the means, while the other 14 cases were within
noise. Evidence: `acceptance-results/perf-ssd-code-{baseline,candidate}-final.json`
and `acceptance-results/compare-ssd-code-final.json`.

The 99-item quality suite matched the validated run exactly: 92/99 overall,
with identical category totals and zero paired pass/fail changes (McNemar
`p=1.0`). Evidence: `evals/results/ssd-code-ram-final/summary.json` and
`acceptance-results/compare-quality-ssd-code-final.json`.

The 80K rule-retention gate passed 3/3, including standing, corrected and
cancelled rules. Evidence:
`acceptance-results/rules-ssd-code-ram-final-20261130-145858.json`.

Production smoke and crash recovery passed on the final RAM configuration;
the engine recovered in 68.518 s with one supervised restart. Evidence:
`acceptance-results/p0-ssd-code-final.json`.

## Release status

All code, quality, retention, performance and recovery gates have passed.
The remaining release steps are commit, manifest regeneration and restoring the
scheduled production stack on `dspine-production-prefix.json`.
- Commit, regenerate `deployment-manifest.json`, then switch production.
