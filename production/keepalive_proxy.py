"""SSE keepalive and policy proxy for the local DSpine production stack.

The proxy keeps long silent prefills alive, normalizes OpenAI/Anthropic request
fields, bounds concurrency, exposes /healthz and /metrics, and writes structured
JSONL logs. It is intentionally standard-library only.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import select
import socket
import sys
import threading
import time
import uuid
import urllib.error
import urllib.request
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

LISTEN = 8081
UPSTREAM = 8082
KEEPALIVE = 15.0
UP_HOST = "127.0.0.1"
MAX_ACTIVE = 8
MAX_BODY_BYTES = 64 * 1024 * 1024
LOG_JSONL = ""

THINK_BUDGET_CAP = int(os.environ.get("NINFER_THINK_BUDGET_CAP", "0") or "0")
REASONING_EFFORT = os.environ.get("NINFER_REASONING_EFFORT", "") or ""
PRESENCE_PENALTY = float(os.environ.get("NINFER_PRESENCE_PENALTY", "0") or "0")
FREQUENCY_PENALTY = float(os.environ.get("NINFER_FREQUENCY_PENALTY", "0") or "0")
if not (-2.0 <= PRESENCE_PENALTY <= 2.0 and -2.0 <= FREQUENCY_PENALTY <= 2.0):
    raise ValueError("penalty defaults must be in [-2, 2]")

_active = threading.BoundedSemaphore(MAX_ACTIVE)
_metrics_lock = threading.Lock()
_metrics: collections.Counter[str] = collections.Counter()
_started_at = time.time()
_json_logger: logging.Logger | None = None


def configure_logging(path: str) -> None:
    global _json_logger
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    _json_logger = logging.getLogger("dspine.proxy")
    _json_logger.setLevel(logging.INFO)
    _json_logger.propagate = False
    handler = RotatingFileHandler(p, maxBytes=32 * 1024 * 1024, backupCount=4, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    _json_logger.addHandler(handler)


def _metric(name: str, value: int = 1) -> None:
    with _metrics_lock:
        _metrics[name] += value


def log(event: str, **fields: Any) -> None:
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **fields}
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    print(line, flush=True)
    if _json_logger is not None:
        _json_logger.info(line)


def _clean_path(path: str) -> str:
    return path.split("?", 1)[0].rstrip("/")


def _set_effort(obj: dict[str, Any], path: str, effort: str) -> list[str]:
    changed: list[str] = []
    if path.endswith("/v1/messages"):
        config = obj.get("output_config")
        if not isinstance(config, dict):
            config = {}
            obj["output_config"] = config
        if config.get("effort") != effort:
            config["effort"] = effort
            changed.append(f"output_config.effort={effort}")
        if "reasoning_effort" in obj:
            obj.pop("reasoning_effort", None)
            changed.append("removed duplicate reasoning_effort")
    else:
        if obj.get("reasoning_effort") != effort:
            obj["reasoning_effort"] = effort
            changed.append(f"reasoning_effort={effort}")
        config = obj.get("output_config")
        if isinstance(config, dict) and "effort" in config:
            config.pop("effort", None)
            changed.append("removed duplicate output_config.effort")
    return changed


def rewrite_body(body: bytes, path: str = "") -> tuple[bytes, str | None]:
    """Return (new_body, note). Note is None when nothing changed."""
    if not body:
        return body, None
    try:
        obj = json.loads(body.decode("utf-8"))
    except Exception:
        return body, None
    if not isinstance(obj, dict):
        return body, None

    changed: list[str] = []
    clean_path = _clean_path(path)
    config = obj.get("output_config")
    nested_effort = config.get("effort") if isinstance(config, dict) else None
    flat_effort = obj.get("reasoning_effort")
    request_named_effort = nested_effort is not None or flat_effort is not None
    thinking_obj = obj.get("thinking")
    thinking_disabled = obj.get("enable_thinking") is False or (
        isinstance(thinking_obj, dict) and thinking_obj.get("type") == "disabled"
    )

    # Never send an effort together with an explicit thinking=off flag. Some
    # clients send both; the engine correctly rejects that as a 400.
    if thinking_disabled:
        if flat_effort is not None:
            obj.pop("reasoning_effort", None)
            changed.append("removed reasoning_effort because thinking is disabled")
        if isinstance(config, dict) and "effort" in config:
            config.pop("effort", None)
            changed.append("removed output_config.effort because thinking is disabled")
        request_named_effort = False
    elif REASONING_EFFORT and not request_named_effort:
        changed.extend(_set_effort(obj, clean_path, REASONING_EFFORT))
        request_named_effort = True
    elif request_named_effort:
        # Canonicalize duplicate protocol fields even when the client chose the
        # effort. This prevents OpenAI/Anthropic adapters from fighting.
        effort = nested_effort if clean_path.endswith("/v1/messages") else flat_effort
        if effort is None:
            effort = flat_effort if clean_path.endswith("/v1/messages") else nested_effort
        if isinstance(effort, str) and effort:
            changed.extend(_set_effort(obj, clean_path, effort))

    # The budget cap only applies when the client did not name an effort. A
    # client that explicitly asks for max keeps its budget.
    if THINK_BUDGET_CAP > 0 and not request_named_effort and not thinking_disabled:
        if isinstance(thinking_obj, dict):
            value = thinking_obj.get("budget_tokens")
            if isinstance(value, int) and not isinstance(value, bool) and value > THINK_BUDGET_CAP:
                thinking_obj["budget_tokens"] = THINK_BUDGET_CAP
                changed.append(f"thinking.budget_tokens {value}->{THINK_BUDGET_CAP}")
        for key in ("thinking_budget", "thinkingBudget"):
            value = obj.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > THINK_BUDGET_CAP:
                obj[key] = THINK_BUDGET_CAP
                changed.append(f"{key} {value}->{THINK_BUDGET_CAP}")

    is_anthropic = clean_path.endswith("/v1/messages")
    is_openai = clean_path.endswith(("/v1/chat/completions", "/v1/completions", "/v1/responses"))
    if is_anthropic or is_openai:
        if is_anthropic:
            target = obj.get("post_thinking")
            if target is None:
                target = {}
                obj["post_thinking"] = target
            prefix = "post_thinking."
        else:
            target = obj
            prefix = ""
        if isinstance(target, dict):
            for key, default in (
                ("presence_penalty", PRESENCE_PENALTY),
                ("frequency_penalty", FREQUENCY_PENALTY),
            ):
                if default == 0.0:
                    continue
                value = target.get(key)
                if value is None or (
                    isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0
                ):
                    target[key] = default
                    changed.append(f"{prefix}{key} {value}->{default:g}")

    if not changed:
        return body, None
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), ", ".join(changed)


def read_headers(
    sock: socket.socket,
    client: socket.socket | None = None,
    allow_keepalive: bool = False,
    keepalive: float = 15.0,
    frame: bytes = b": keepalive\n\n",
) -> tuple[bytes, bytes]:
    buf = b""
    last_ka = time.time()
    while b"\r\n\r\n" not in buf:
        readable, _, _ = select.select([sock], [], [], 0.5)
        if readable:
            try:
                chunk = sock.recv(65536)
            except (socket.timeout, OSError):
                chunk = b""
            if not chunk:
                return buf, b""
            buf += chunk
            last_ka = time.time()
        elif allow_keepalive and client is not None and time.time() - last_ka >= keepalive:
            try:
                client.sendall(frame)
                _metric("keepalives")
            except OSError:
                return buf, b""
            last_ka = time.time()
        if len(buf) > 1024 * 1024:
            raise RuntimeError("header block too large")
    head, _, rest = buf.partition(b"\r\n\r\n")
    return head + b"\r\n\r\n", rest


def dechunk(sock: socket.socket, initial: bytes, on_data: Any, on_idle: Any) -> None:
    buf = initial
    sock.settimeout(KEEPALIVE)
    while True:
        while b"\r\n" not in buf:
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                on_idle()
                continue
            except OSError:
                return
            if not chunk:
                return
            buf += chunk
        line, _, rest = buf.partition(b"\r\n")
        buf = rest
        try:
            size = int(line.split(b";")[0].strip(), 16)
        except ValueError:
            return
        if size == 0:
            return
        while len(buf) < size + 2:
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                on_idle()
                continue
            except OSError:
                return
            if not chunk:
                return
            buf += chunk
        on_data(buf[:size])
        buf = buf[size + 2 :]


def upstream_healthy() -> tuple[bool, str]:
    for path in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(f"http://{UP_HOST}:{UPSTREAM}{path}", timeout=1.0) as response:
                if 200 <= response.status < 300:
                    return True, path
        except Exception:
            continue
    return False, "unreachable"


def _send_json(client: socket.socket, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    reason = {200: "OK", 429: "Too Many Requests", 503: "Service Unavailable"}.get(status, "OK")
    head = (
        f"HTTP/1.1 {status} {reason}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    client.sendall(head + body)


def _metrics_text() -> bytes:
    with _metrics_lock:
        values = dict(_metrics)
    values.setdefault("requests", 0)
    values.setdefault("active", 0)
    values.setdefault("rejected", 0)
    values.setdefault("errors", 0)
    values.setdefault("upstream_failures", 0)
    values.setdefault("keepalives", 0)
    values.setdefault("bytes", 0)
    lines = [f"dspine_proxy_{key} {value}" for key, value in sorted(values.items())]
    lines.append(f"dspine_proxy_uptime_seconds {time.time() - _started_at:.3f}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def handle(client: socket.socket) -> None:
    up: socket.socket | None = None
    request_id = uuid.uuid4().hex
    acquired = False
    started = time.time()
    try:
        head, rest = read_headers(client)
        if not head:
            return
        lines = head.split(b"\r\n")
        try:
            method, path, _ = lines[0].decode("latin-1").split(" ", 2)
        except ValueError:
            return
        path_only, query_sep, query = path.partition("?")
        if path_only.startswith("/v1/v1/"):
            path_only = "/v1/" + path_only[len("/v1/v1/") :]
            path = path_only + (query_sep + query if query_sep else "")

        headers: dict[bytes, bytes] = {}
        for line in lines[1:]:
            if b":" in line:
                key, value = line.split(b":", 1)
                headers[key.strip().lower()] = value.strip()
        raw_request_id = headers.get(b"x-request-id")
        if isinstance(raw_request_id, bytes):
            request_id = raw_request_id.decode("latin-1")[:128]
        elif isinstance(raw_request_id, str):
            request_id = raw_request_id[:128]

        if method == "GET" and path_only == "/healthz":
            healthy, detail = upstream_healthy()
            _metric("health_checks")
            if not healthy:
                _metric("upstream_failures")
            _send_json(
                client,
                200 if healthy else 503,
                {"status": "ok" if healthy else "down", "upstream": detail, "request_id": request_id},
            )
            return
        if method == "GET" and path_only == "/metrics":
            body = _metrics_text()
            client.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + body
            )
            return

        if not _active.acquire(blocking=False):
            _metric("rejected")
            log("rejected", request_id=request_id, reason="busy", path=path_only)
            _send_json(client, 429, {"error": "busy", "request_id": request_id})
            return
        acquired = True
        _metric("requests")
        _metric("active", 1)

        length = int(headers.get(b"content-length", b"0") or "0")
        if length < 0 or length > MAX_BODY_BYTES:
            _metric("rejected")
            _send_json(client, 429, {"error": "body_too_large", "request_id": request_id})
            return
        body = rest
        while len(body) < length:
            chunk = client.recv(min(65536, length - len(body)))
            if not chunk:
                break
            body += chunk
        if len(body) > MAX_BODY_BYTES:
            _metric("rejected")
            _send_json(client, 429, {"error": "body_too_large", "request_id": request_id})
            return

        try:
            up = socket.create_connection((UP_HOST, UPSTREAM), timeout=10)
        except OSError as exc:
            _metric("upstream_failures")
            log("upstream_unavailable", request_id=request_id, path=path_only, error=repr(exc))
            _send_json(client, 503, {"error": "upstream_unavailable", "request_id": request_id})
            return

        body, note = rewrite_body(body, path)
        if note:
            log("request_rewrite", request_id=request_id, note=note)
        fwd = [f"{method} {path} HTTP/1.1".encode()]
        fwd.append(f"Host: {UP_HOST}:{UPSTREAM}".encode())
        for key, value in headers.items():
            if key in (b"content-length", b"host", b"connection", b"accept-encoding", b"x-request-id"):
                continue
            fwd.append(key + b": " + value)
        fwd.append(f"X-Request-ID: {request_id}".encode())
        fwd.append(f"Content-Length: {len(body)}".encode())
        fwd.append(b"Connection: close")
        up.sendall(b"\r\n".join(fwd) + b"\r\n\r\n" + body)

        wants_stream = False
        if body:
            try:
                request_obj = json.loads(body.decode("utf-8", "replace"))
                explicit_stream = request_obj.get("stream")
                if path_only.endswith("/v1/messages"):
                    wants_stream = explicit_stream is not False
                else:
                    wants_stream = bool(explicit_stream)
            except Exception:
                wants_stream = False
        keepalive_frame = (
            b'event: ping\ndata: {"type":"ping"}\n\n'
            if path_only.endswith("/v1/messages")
            else b": keepalive\n\n"
        )

        up_head, up_rest = read_headers(
            up, client, allow_keepalive=wants_stream, keepalive=KEEPALIVE, frame=keepalive_frame
        )
        status = up_head.split(b"\r\n")[0]
        content_type = next(
            (
                line.split(b":", 1)[1].strip().decode("latin-1")
                for line in up_head.split(b"\r\n")[1:]
                if line.lower().startswith(b"content-type:")
            ),
            "unknown",
        )
        response_headers: list[bytes] = []
        for line in up_head.split(b"\r\n")[1:]:
            if not line or b":" not in line:
                continue
            key, value = line.split(b":", 1)
            lower = key.strip().lower()
            if lower in (b"transfer-encoding", b"content-length", b"connection", b"x-request-id"):
                continue
            response_headers.append(key.strip() + b": " + value.strip())
        response_headers.append(f"X-Request-ID: {request_id}".encode())
        client.sendall(
            b"HTTP/1.1 "
            + status.split(b" ", 1)[1]
            + b"\r\n"
            + b"\r\n".join(response_headers)
            + b"\r\nConnection: close\r\n\r\n"
        )

        stats = {"bytes": 0, "ka": 0}
        send_lock = threading.Lock()
        stop_heartbeat = threading.Event()
        sse_buffer = bytearray()
        heartbeat_thread: threading.Thread | None = None

        def send_raw(data: bytes) -> None:
            with send_lock:
                client.sendall(data)

        def heartbeat() -> None:
            while not stop_heartbeat.wait(KEEPALIVE):
                try:
                    send_raw(keepalive_frame)
                    stats["ka"] += 1
                    _metric("keepalives")
                except OSError:
                    stop_heartbeat.set()
                    return

        is_sse = b"event-stream" in content_type.lower().encode("latin-1")
        if is_sse:
            heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
            heartbeat_thread.start()

        def on_data(data: bytes) -> None:
            stats["bytes"] += len(data)
            _metric("bytes", len(data))
            if not is_sse:
                send_raw(data)
                return
            sse_buffer.extend(data)
            while sse_buffer:
                positions = [
                    (sse_buffer.find(marker), marker) for marker in (b"\r\n\r\n", b"\n\n")
                ]
                positions = [(pos, marker) for pos, marker in positions if pos >= 0]
                if not positions:
                    break
                pos, marker = min(positions, key=lambda item: item[0])
                end = pos + len(marker)
                frame = bytes(sse_buffer[:end])
                del sse_buffer[:end]
                send_raw(frame)

        try:
            if b"transfer-encoding" in up_head.lower() and b"chunked" in up_head.lower():
                dechunk(up, up_rest, on_data, lambda: None)
            else:
                if up_rest:
                    on_data(up_rest)
                up.settimeout(KEEPALIVE)
                while True:
                    try:
                        chunk = up.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    on_data(chunk)
        finally:
            stop_heartbeat.set()
            if heartbeat_thread:
                heartbeat_thread.join(timeout=1)
            if sse_buffer:
                send_raw(bytes(sse_buffer))
                sse_buffer.clear()

        log(
            "request_done",
            request_id=request_id,
            method=method,
            path=path_only,
            status=status.decode("latin-1"),
            content_type=content_type,
            stream=wants_stream,
            payload_bytes=stats["bytes"],
            keepalives=stats["ka"],
            elapsed_seconds=round(time.time() - started, 3),
        )
    except Exception as exc:
        _metric("errors")
        log("request_error", request_id=request_id, error=repr(exc), elapsed_seconds=round(time.time() - started, 3))
    finally:
        if acquired:
            _metric("active", -1)
            _active.release()
        for sock in (up, client):
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass


def main() -> None:
    global LISTEN, UPSTREAM, KEEPALIVE, MAX_ACTIVE, MAX_BODY_BYTES, LOG_JSONL, _active
    parser = argparse.ArgumentParser()
    parser.add_argument("listen_port", type=int, nargs="?", default=8081)
    parser.add_argument("upstream_port", type=int, nargs="?", default=8082)
    parser.add_argument("keepalive_seconds", type=float, nargs="?", default=15.0)
    parser.add_argument("--log-jsonl", default=os.environ.get("PROXY_LOG_JSONL", ""))
    parser.add_argument("--max-active", type=int, default=int(os.environ.get("PROXY_MAX_ACTIVE", "8")))
    parser.add_argument("--max-body-mib", type=int, default=int(os.environ.get("PROXY_MAX_BODY_MIB", "64")))
    args = parser.parse_args()
    LISTEN = args.listen_port
    UPSTREAM = args.upstream_port
    KEEPALIVE = args.keepalive_seconds
    MAX_ACTIVE = max(1, args.max_active)
    MAX_BODY_BYTES = max(1, args.max_body_mib) * 1024 * 1024
    LOG_JSONL = args.log_jsonl
    _active = threading.BoundedSemaphore(MAX_ACTIVE)
    configure_logging(LOG_JSONL)

    servers: list[socket.socket] = []
    ipv4 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ipv4.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ipv4.bind(("127.0.0.1", LISTEN))
    ipv4.listen(32)
    servers.append(ipv4)
    try:
        ipv6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        ipv6.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        ipv6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        ipv6.bind(("::1", LISTEN))
        ipv6.listen(32)
        servers.append(ipv6)
    except OSError:
        pass

    log(
        "proxy_start",
        listen=LISTEN,
        upstream=UPSTREAM,
        keepalive_seconds=KEEPALIVE,
        max_active=MAX_ACTIVE,
        max_body_bytes=MAX_BODY_BYTES,
        log_jsonl=LOG_JSONL,
    )
    try:
        while True:
            readable, _, _ = select.select(servers, [], [])
            for server in readable:
                client, _ = server.accept()
                threading.Thread(target=handle, args=(client,), daemon=True).start()
    except KeyboardInterrupt:
        log("proxy_stop")
    finally:
        for server in servers:
            server.close()


if __name__ == "__main__":
    main()
