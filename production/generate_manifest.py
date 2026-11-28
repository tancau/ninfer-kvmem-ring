"""Generate a reproducible deployment manifest for the DSpine production stack."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent


def sha256(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    return {"path": str(path), "bytes": size, "sha256": digest.hexdigest()}


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git.exe", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "dspine-production.json"))
    parser.add_argument("--out", default=str(HERE / "deployment-manifest.json"))
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    files = [
        config_path,
        Path(config["engine"]["exe"]),
        Path(config["engine"]["model"]),
        Path(config["engine"]["args"][config["engine"]["args"].index("--device-profile-path") + 1]),
        HERE / "keepalive_proxy.py",
        HERE / "production_supervisor.py",
    ]
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(HERE),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "files": [sha256(path) for path in files],
        "engine": config["engine"],
        "proxy": config["proxy"],
    }
    out = Path(args.out)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
