# DSpine production supervisor

Versioned production entrypoint for the local Bonsai 2.5 27B DSpine stack.

## Components

- `dspine-production-prefix.json` — current validated RAM production config for engine, proxy, policy and paths.
- `dspine-production.json` — original rollback baseline.
- `P3-PREFIX-REUSE.md` / `P5-SSD-FORK.md` — prefix-fork design, SSD candidate and acceptance evidence.
- `production_supervisor.py` — PID-scoped start/stop/status, bounded health wait, automatic restart and status publication.
- `keepalive_proxy.py` — SSE keepalive, OpenAI/Anthropic normalization, bounded concurrency, `/healthz`, `/metrics`, and JSONL request logs.
- `test_keepalive_proxy.py` — protocol rewrite regression tests.
- `test_production_supervisor.py` — PID-scoped stop ordering, replacement-race and failure-atomicity tests.
- `production_acceptance.py` — live smoke plus optional crash-recovery test.
- `run_quality_eval.py` — 99-item public quality gate.
- `performance_ab.py` / `compare_performance.py` — fixed performance suite and paired delta report.
- `generate_manifest.py` — hashes the deployed engine, model, profile and production code.

## Entrypoints

From `I:\Bonsai-Project\Bonsai-App`:

```bat
Start-DSpine-Prod.bat
Stop-DSpine-Prod.bat
Status-DSpine-Prod.bat
```

The production stack is registered as the Windows scheduled task `BonsaiDSpineProd` with an `ONSTART` trigger. `Start-DSpine-Prod.bat` runs the task and prints health; `Stop-DSpine-Prod.bat` stops only the PIDs recorded under `Bonsai-App\run` and ends the task. The supervisor can still be run in the foreground with `production_supervisor.py run` for debugging.

## Endpoints

- Client API: `http://127.0.0.1:8081/v1`
- Model id: `bonsai2.5-27b`
- Proxy health: `http://127.0.0.1:8081/healthz`
- Engine stats/health: `http://127.0.0.1:18092/health`
- Prometheus metrics: `http://127.0.0.1:18092/metrics`
- Supervisor status: `I:\Bonsai-Project\Bonsai-App\run\dspine-production-status.json`

The engine and proxy bind to loopback only. The former LAN portproxy on `192.168.2.184:8081` was removed in P0.

## Logs

- Engine request log: `Bonsai-App\logs\requests-8082-prefix.jsonl`
- Proxy structured log: `Bonsai-App\logs\proxy-8081-prefix.jsonl`
- Engine stdout/stderr: `Bonsai-App\logs\dspine-engine.*.log`
- Proxy stdout/stderr: `Bonsai-App\logs\dspine-proxy.*.log`

## Tests and measurements

```bat
py -3 -m unittest discover -s "I:\Bonsai-Project\ninfer-dspine-kvmem\production" -p "test_*.py" -v
py -3 -u "I:\Bonsai-Project\ninfer-dspine-kvmem\production\production_acceptance.py" --config "I:\Bonsai-Project\ninfer-dspine-kvmem\production\dspine-production-prefix.json" --crash-test
py -3 -u "I:\Bonsai-Project\ninfer-dspine-kvmem\production\run_quality_eval.py" --name candidate --config "I:\Bonsai-Project\ninfer-dspine-kvmem\production\dspine-production-prefix.json"
py -3 -u "I:\Bonsai-Project\ninfer-dspine-kvmem\production\performance_ab.py" --name candidate --config "I:\Bonsai-Project\ninfer-dspine-kvmem\production\dspine-production-prefix.json"
py -3 -u "I:\Bonsai-Project\ninfer-dspine-kvmem\production\compare_performance.py" --baseline baseline.json --candidate candidate.json --out comparison.json
py -3 -u "I:\Bonsai-Project\ninfer-dspine-kvmem\production\rule_retention_ab.py" --name baseline
```

Install or update the scheduled task after changing the production config:

```bat
I:\Bonsai-Project\ninfer-dspine-kvmem\production\Install-DSpine-ProdTask.bat [config-path]
```

For a checked live switch, use `Switch-DSpine-Config.bat [config-path]`. It stops and verifies the old supervisor before touching child processes, installs the selected task, then waits for the new config hash and PID identity to become healthy. A failed stop aborts the switch and preserves PID tracking.

Generate a deployment manifest:

```bat
py -3 -u "I:\Bonsai-Project\ninfer-dspine-kvmem\production\generate_manifest.py" --config "I:\Bonsai-Project\ninfer-dspine-kvmem\production\dspine-production-prefix.json"
```

## Rollback

The pre-P0 launchers and proxy are backed up under:

```text
I:\Bonsai-Project\backups\prod-20261129-pre-p0
```

Use the old launchers only after stopping the supervised stack. Do not run both stacks at the same time.
