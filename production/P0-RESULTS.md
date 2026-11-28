# P0 production hardening results

Date: 2026-11-29

## Before

- Engine request log contained 1,275 completed requests, 2 client disconnects and 2 rejected requests over roughly 24 hours.
- One rejected request was `reasoning effort conflicts with enable_thinking`.
- Three engine instances appeared in the same log; the first two had no anti-loop penalties, while the latest had `presence=0.8` and `frequency=0.2`.
- The keepalive proxy could remain alive after the engine stopped. At inspection, port 8081 had a proxy but port 8082 had no engine and `/v1/models` returned an empty reply.
- A `netsh` portproxy exposed `192.168.2.184:8081` to the LAN without authentication.
- The proxy lived under the system Temp directory and was not versioned.

## Implemented

- Versioned single-config launcher and PID-scoped supervisor.
- Windows scheduled task `BonsaiDSpineProd` with `ONSTART` trigger.
- Independent stats/health port `18092`.
- Proxy `/healthz`, `/metrics`, bounded concurrency, structured JSONL logs and request IDs.
- OpenAI/Anthropic effort normalization, including removal of `reasoning_effort` when thinking is explicitly disabled.
- Automatic engine/proxy restart with backoff and status publication.
- LAN portproxy removed.
- Deployment manifest generator and rollback documentation.

## Measured acceptance

- Unit tests: **14/14 passed** (8 proxy protocol tests, 6 supervisor lifecycle/stop-safety tests).
- Live engine health: **200**.
- Live proxy health: **200**.
- Model discovery: **200**.
- Short Chinese chat: **200**, correct content.
- Code generation: **200**, `stop`, valid `rle` implementation.
- Strict JSON: **200**, exact JSON.
- Thinking/effort conflict canary: **200** (previously a 400 risk).
- Simulated engine crash, initial run:
  - proxy reported **503** after 1.123 seconds;
  - supervisor restarted the engine and proxy;
  - health restored in **74.013 seconds**;
  - status changed to `running` with `engine_restarts=1`.
- Simulated engine crash, final supervised code:
  - proxy reported **503** after 1.126 seconds;
  - health restored in **62.900 seconds**;
  - status changed to `running` with `engine_restarts=1`;
  - measured recovery improvement versus the initial run: **11.113 seconds / 15.0%**.
- Checked config-switch regression: the previous stop-order bug was reproduced, then the fixed stop path removed the old supervisor and its replacement engine; ports **8081/8082/18092** had no listeners before the next start.
- LAN portproxy entries after cleanup: **0**.
- Final proxy log audit: **239 completed requests, all HTTP 200**, with **0 errors after 00:31:47**. The 39 retained `request_error` events all occurred in the first 20 seconds of the old proxy run and were caused by the pre-fix request-id bug.

Raw evidence: `acceptance-results/p0-final-v2.json`, `acceptance-results/p0-final.json`, `acceptance-results/p0-draft5-smoke.json`, `acceptance-results/p0-ngram15-smoke.json`, `test_production_supervisor.py`, `Bonsai-App\logs\dspine-*.log`, and `Bonsai-App\run\dspine-production-status.json`.
