"""PID-scoped supervisor for the Bonsai 2.5 DSpine production stack."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_TERMINATE = 0x0001
SYNCHRONIZE = 0x100000
STILL_ACTIVE = 259
WAIT_OBJECT_0 = 0

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL
kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME)]
kernel32.GetProcessTimes.restype = wintypes.BOOL
kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
kernel32.GetExitCodeProcess.restype = wintypes.BOOL
kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
kernel32.TerminateProcess.restype = wintypes.BOOL
kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.WaitForSingleObject.restype = wintypes.DWORD


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    image: str
    command: str
    creation_time: int | None


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    base = path.parent
    for section in ("engine", "proxy", "paths"):
        for key, value in list(config.get(section, {}).items()):
            if isinstance(value, str) and value and key.endswith(("exe", "model", "cwd", "profile", "script", "dir", "file")):
                config[section][key] = str((base / value).resolve()) if not Path(value).is_absolute() else value
    return config


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_json(path: Path, value: dict[str, Any]) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="ascii").strip())
    except Exception:
        return None


def process_alive(pid: int | None) -> bool:
    if not pid:
        return False
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # Access denied is not proof that a process is gone.
        return ctypes.get_last_error() == 5
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return ctypes.get_last_error() == 5
        return exit_code.value == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def process_image(pid: int | None) -> str:
    if not pid:
        return ""
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buffer))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return buffer.value
    finally:
        kernel32.CloseHandle(handle)
    return ""


def process_creation_time(pid: int | None) -> int | None:
    if not pid:
        return None
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        creation = wintypes.FILETIME()
        exit_time = wintypes.FILETIME()
        kernel_time = wintypes.FILETIME()
        user_time = wintypes.FILETIME()
        if not kernel32.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_time), ctypes.byref(kernel_time), ctypes.byref(user_time)):
            return None
        return (creation.dwHighDateTime << 32) | creation.dwLowDateTime
    finally:
        kernel32.CloseHandle(handle)


def process_identity(pid: int | None) -> ProcessIdentity | None:
    if not pid or not process_alive(pid):
        return None
    return ProcessIdentity(
        pid=pid,
        image=process_image(pid),
        command=process_command(pid),
        creation_time=process_creation_time(pid),
    )


def find_supervisor_pids() -> list[int]:
    command = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*production_supervisor.py* run --config *' } | "
        "Select-Object -ExpandProperty ProcessId"
    )
    try:
        output = subprocess.check_output(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-Command", command],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception as exc:
        raise RuntimeError("cannot enumerate production supervisor processes") from exc
    script = str(Path(__file__).resolve()).lower().replace("/", "\\")
    pids: list[int] = []
    for line in output.splitlines():
        if not line.strip().isdigit():
            continue
        pid = int(line.strip())
        identity = process_identity(pid)
        if identity is not None and script in identity.command.lower().replace("/", "\\"):
            pids.append(pid)
    return pids


def basename(path: str) -> str:
    return Path(path).name.lower()


def process_command(pid: int | None) -> str:
    if not pid:
        return ""
    script = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}' -ErrorAction SilentlyContinue).CommandLine"
    try:
        return subprocess.check_output(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-Command", script],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
            creationflags=CREATE_NO_WINDOW,
        ).strip()
    except Exception:
        return ""


def stop_pid(
    pid: int | None,
    expected_image: str,
    expected_command: str = "",
    timeout: float = 8.0,
    expected_identity: ProcessIdentity | None = None,
) -> bool:
    if not pid or not process_alive(pid):
        return True
    identity = process_identity(pid)
    if identity is None:
        return False
    if expected_identity is not None and identity.creation_time != expected_identity.creation_time:
        return False
    if expected_image and basename(identity.image) != expected_image.lower():
        return False
    if expected_command and expected_command.lower() not in identity.command.lower():
        return False
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE | SYNCHRONIZE, False, pid)
    if not handle:
        return False
    try:
        # Re-check after opening the termination handle so a reused PID is not killed.
        current = process_identity(pid)
        if current is None or current.creation_time != identity.creation_time:
            return False
        if not kernel32.TerminateProcess(handle, 1):
            return False
        return kernel32.WaitForSingleObject(handle, max(1, int(timeout * 1000))) == WAIT_OBJECT_0
    finally:
        kernel32.CloseHandle(handle)


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex((host, port)) == 0


def http_ok(url: str, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 200 <= response.status < 300
    except Exception:
        return False


def wait_http(url: str, process: subprocess.Popen[Any], timeout: float, stderr_path: Path) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            tail = ""
            try:
                tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            except Exception:
                pass
            raise RuntimeError(f"process exited with {process.returncode}\n{tail}")
        if http_ok(url):
            return
        time.sleep(0.5)
    raise TimeoutError(f"health timeout: {url}")


def start_process(command: list[str], cwd: str, env: dict[str, str], stdout_path: Path, stderr_path: Path) -> subprocess.Popen[Any]:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    out = stdout_path.open("a", encoding="utf-8", errors="replace")
    err = stderr_path.open("a", encoding="utf-8", errors="replace")
    try:
        return subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=out,
            stderr=err,
            creationflags=CREATE_NEW_PROCESS_GROUP,
        )
    finally:
        out.close()
        err.close()


def config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class Supervisor:
    def __init__(self, config_path: Path):
        self.config_path = config_path.resolve()
        self.config = load_config(self.config_path)
        self.paths = self.config["paths"]
        self.log_dir = Path(self.paths["log_dir"])
        self.pid_dir = Path(self.paths["pid_dir"])
        self.status_file = Path(self.paths["status_file"])
        self.engine_pid_file = self.pid_dir / "dspine-engine.pid"
        self.proxy_pid_file = self.pid_dir / "dspine-proxy.pid"
        self.supervisor_pid_file = self.pid_dir / "dspine-supervisor.pid"
        self.engine: subprocess.Popen[Any] | None = None
        self.proxy: subprocess.Popen[Any] | None = None
        self.stop_event = threading.Event()
        self.started_at = time.time()
        self.engine_restarts = 0
        self.proxy_restarts = 0
        self.last_error = ""
        self.owns_process = False

    def _engine_command(self) -> list[str]:
        engine = self.config["engine"]
        return [engine["exe"], engine["model"], *engine["args"]]

    def _proxy_command(self) -> list[str]:
        proxy = self.config["proxy"]
        return [
            sys.executable,
            "-u",
            proxy["script"],
            str(proxy["listen_port"]),
            str(proxy["upstream_port"]),
            str(proxy["keepalive_seconds"]),
            "--log-jsonl",
            proxy["log_jsonl"],
            "--max-active",
            str(proxy["max_active"]),
        ]

    def _proxy_env(self) -> dict[str, str]:
        env = os.environ.copy()
        policy = self.config["proxy"]["policy"]
        env.update(
            {
                "NINFER_REASONING_EFFORT": str(policy.get("reasoning_effort", "")),
                "NINFER_THINK_BUDGET_CAP": str(policy.get("thinking_budget_cap", 0)),
                "NINFER_PRESENCE_PENALTY": str(policy.get("presence_penalty", 0.0)),
                "NINFER_FREQUENCY_PENALTY": str(policy.get("frequency_penalty", 0.0)),
            }
        )
        return env

    def _status(self, state: str) -> dict[str, Any]:
        engine_pid = self.engine.pid if self.engine else read_pid(self.engine_pid_file)
        proxy_pid = self.proxy.pid if self.proxy else read_pid(self.proxy_pid_file)
        return {
            "state": state,
            "supervisor_pid": os.getpid() if self.owns_process else read_pid(self.supervisor_pid_file),
            "engine_pid": engine_pid,
            "proxy_pid": proxy_pid,
            "engine_alive": process_alive(engine_pid),
            "proxy_alive": process_alive(proxy_pid),
            "engine_health": http_ok(f"http://127.0.0.1:{self.config['engine']['stats_port']}/health"),
            "proxy_health": http_ok(f"http://127.0.0.1:{self.config['proxy']['listen_port']}/healthz"),
            "engine_restarts": self.engine_restarts,
            "proxy_restarts": self.proxy_restarts,
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "config_sha256": config_hash(self.config),
            "last_error": self.last_error,
        }

    def _publish(self, state: str) -> None:
        write_json(self.status_file, self._status(state))

    def _tracked_pid(self, pid_file: Path, status_key: str) -> int | None:
        pid = read_pid(pid_file)
        if pid and process_alive(pid):
            return pid
        try:
            status = json.loads(self.status_file.read_text(encoding="utf-8"))
            fallback = int(status.get(status_key) or 0)
        except Exception:
            fallback = None
        return fallback if fallback and process_alive(fallback) else pid

    def _cleanup_stale(self) -> None:
        engine_image = basename(self.config["engine"]["exe"])
        proxy_image = basename(sys.executable)
        tracked = (
            (self.proxy_pid_file, "proxy_pid", proxy_image, "keepalive_proxy.py"),
            (self.engine_pid_file, "engine_pid", engine_image, Path(self.config["engine"]["model"]).name),
        )
        for pid_file, status_key, expected, command_marker in tracked:
            pid = self._tracked_pid(pid_file, status_key)
            if pid and process_alive(pid):
                identity = process_identity(pid)
                if identity is None:
                    raise RuntimeError(f"cannot verify tracked PID {pid}; refusing to stop it")
                if (expected and basename(identity.image) != expected.lower()) or command_marker.lower() not in identity.command.lower():
                    raise RuntimeError(
                        f"tracked PID {pid} now belongs to {identity.image or 'unknown'} ({identity.command[:200]}); refusing to kill it"
                    )
                if not stop_pid(pid, expected, command_marker, expected_identity=identity):
                    raise RuntimeError(f"failed to stop tracked PID {pid}")
        for pid_file, _, _, _ in tracked:
            pid_file.unlink(missing_ok=True)

    def _wait_ports_closed(self) -> None:
        deadline = time.time() + 5.0
        ports = (
            self.config["proxy"]["listen_port"],
            self.config["engine"]["port"],
            self.config["engine"]["stats_port"],
        )
        while time.time() < deadline:
            if not any(port_open(port) for port in ports):
                return
            time.sleep(0.2)
        occupied = [port for port in ports if port_open(port)]
        raise RuntimeError(f"production ports still occupied after stop: {occupied}")

    def start_engine(self) -> None:
        engine = self.config["engine"]
        for port in (engine["port"], engine["stats_port"]):
            if port_open(port):
                raise RuntimeError(f"engine port {port} is already occupied by an untracked process")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.engine = start_process(
            self._engine_command(),
            engine["cwd"],
            os.environ.copy(),
            self.log_dir / "dspine-engine.stdout.log",
            self.log_dir / "dspine-engine.stderr.log",
        )
        atomic_write(self.engine_pid_file, f"{self.engine.pid}\n")
        wait_http(
            f"http://127.0.0.1:{engine['stats_port']}/health",
            self.engine,
            float(engine.get("startup_timeout_seconds", 120)),
            self.log_dir / "dspine-engine.stderr.log",
        )

    def start_proxy(self) -> None:
        proxy = self.config["proxy"]
        if port_open(proxy["listen_port"]):
            raise RuntimeError(f"proxy port {proxy['listen_port']} is already occupied by an untracked process")
        self.proxy = start_process(
            self._proxy_command(),
            str(Path(proxy["script"]).parent),
            self._proxy_env(),
            self.log_dir / "dspine-proxy.stdout.log",
            self.log_dir / "dspine-proxy.stderr.log",
        )
        atomic_write(self.proxy_pid_file, f"{self.proxy.pid}\n")
        wait_http(
            f"http://127.0.0.1:{proxy['listen_port']}/healthz",
            self.proxy,
            20,
            self.log_dir / "dspine-proxy.stderr.log",
        )

    def stop_stack(self) -> None:
        self._cleanup_stale()
        self._wait_ports_closed()

    def run(self) -> int:
        existing = read_pid(self.supervisor_pid_file)
        existing_pids = sorted({pid for pid in [existing, *find_supervisor_pids()] if pid and pid != os.getpid() and process_alive(pid)})
        if existing_pids:
            raise RuntimeError(f"supervisor already running as PID {existing_pids}")
        self._cleanup_stale()
        self.pid_dir.mkdir(parents=True, exist_ok=True)
        atomic_write(self.supervisor_pid_file, f"{os.getpid()}\n")
        self.owns_process = True
        signal.signal(signal.SIGINT, lambda *_: self.stop_event.set())
        signal.signal(signal.SIGTERM, lambda *_: self.stop_event.set())
        backoff = 2.0
        health_failures = 0
        try:
            self.start_engine()
            self.start_proxy()
            self._publish("running")
            if self.config.get("open_webui", False):
                webbrowser.open(f"http://127.0.0.1:{self.config['proxy']['listen_port']}/")
            while not self.stop_event.is_set():
                time.sleep(1.0)
                if self.engine.poll() is not None:
                    self.last_error = f"engine exited with {self.engine.returncode}"
                    self.engine_restarts += 1
                    self._publish("engine_down")
                    if self.proxy and self.proxy.poll() is None:
                        stop_pid(self.proxy.pid, basename(sys.executable), "keepalive_proxy.py")
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
                    try:
                        self.start_engine()
                        self.start_proxy()
                        self.last_error = ""
                        backoff = 2.0
                        self._publish("running")
                    except Exception as exc:
                        self.last_error = repr(exc)
                        self._publish("restart_failed")
                    continue
                if self.proxy.poll() is not None:
                    self.last_error = f"proxy exited with {self.proxy.returncode}"
                    self.proxy_restarts += 1
                    try:
                        self.start_proxy()
                        self.last_error = ""
                    except Exception as exc:
                        self.last_error = repr(exc)
                    self._publish("running")
                    continue
                engine_url = f"http://127.0.0.1:{self.config['engine']['stats_port']}/health"
                proxy_url = f"http://127.0.0.1:{self.config['proxy']['listen_port']}/healthz"
                if not http_ok(engine_url) or not http_ok(proxy_url):
                    health_failures += 1
                else:
                    health_failures = 0
                if health_failures >= 3:
                    self.last_error = "health check failed three times"
                    self.engine_restarts += 1
                    self.stop_stack()
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
                    try:
                        self.start_engine()
                        self.start_proxy()
                        self.last_error = ""
                        backoff = 2.0
                    except Exception as exc:
                        self.last_error = repr(exc)
                    health_failures = 0
                self._publish("running")
        except Exception as exc:
            self.last_error = repr(exc)
            raise
        finally:
            self.stop_stack()
            self.supervisor_pid_file.unlink(missing_ok=True)
            self.owns_process = False
            self._publish("stopped")
        return 0

    def stop(self) -> int:
        try:
            tracked_supervisor = self._tracked_pid(self.supervisor_pid_file, "supervisor_pid")
            supervisor_pids = sorted({pid for pid in [tracked_supervisor, *find_supervisor_pids()] if pid and process_alive(pid)})
            identities: dict[int, ProcessIdentity] = {}
            for supervisor in supervisor_pids:
                identity = process_identity(supervisor)
                if identity is None:
                    raise RuntimeError(f"cannot verify supervisor PID {supervisor}; refusing to stop it")
                if (
                    basename(identity.image) != basename(sys.executable)
                    or "production_supervisor.py" not in identity.command.lower()
                    or " run --config " not in identity.command.lower()
                ):
                    raise RuntimeError(
                        f"supervisor PID {supervisor} now belongs to {identity.image or 'unknown'} ({identity.command[:200]}); refusing to kill it"
                    )
                identities[supervisor] = identity
            for supervisor in supervisor_pids:
                if not stop_pid(
                    supervisor,
                    basename(sys.executable),
                    "production_supervisor.py run --config",
                    timeout=15.0,
                    expected_identity=identities[supervisor],
                ):
                    raise RuntimeError(f"failed to stop supervisor PID {supervisor}")
            remaining = [pid for pid in find_supervisor_pids() if process_alive(pid)]
            if remaining:
                raise RuntimeError(f"production supervisors still running after stop: {remaining}")
            # Every supervisor is gone before children are touched, so none can restart them.
            self._cleanup_stale()
            self._wait_ports_closed()
            self.supervisor_pid_file.unlink(missing_ok=True)
            self.last_error = ""
            self._publish("stopped")
            return 0
        except Exception as exc:
            self.last_error = repr(exc)
            self._publish("stop_failed")
            raise

    def _status_file_verified(self) -> bool:
        try:
            status = json.loads(self.status_file.read_text(encoding="utf-8"))
            if status.get("config_sha256") != config_hash(self.config):
                return False
            identity = process_identity(int(status.get("supervisor_pid") or 0))
        except Exception:
            return False
        if identity is None or basename(identity.image) != basename(sys.executable):
            return False
        command = identity.command.lower().replace("/", "\\")
        config_path = str(self.config_path).lower().replace("/", "\\")
        return (
            "production_supervisor.py run --config" in command
            and config_path in command
        )

    def wait(self, timeout: float) -> int:
        deadline = time.time() + timeout
        while time.time() < deadline:
            value = self._status("status")
            if (
                value["engine_alive"]
                and value["proxy_alive"]
                and value["engine_health"]
                and value["proxy_health"]
                and self._status_file_verified()
            ):
                value = self._status("status")
                if value["engine_alive"] and value["proxy_alive"] and value["engine_health"] and value["proxy_health"]:
                    print(json.dumps(value, ensure_ascii=False, indent=2))
                    return 0
            time.sleep(0.5)
        print(json.dumps(self._status("timeout"), ensure_ascii=False, indent=2))
        return 1

    def status(self) -> int:
        value = self._status("status")
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 0 if value["engine_health"] and value["proxy_health"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "stop", "status", "wait"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--timeout", type=float, default=150.0)
    args = parser.parse_args()
    supervisor = Supervisor(Path(args.config))
    if args.command == "run":
        return supervisor.run()
    if args.command == "stop":
        return supervisor.stop()
    if args.command == "wait":
        return supervisor.wait(args.timeout)
    return supervisor.status()


if __name__ == "__main__":
    raise SystemExit(main())
