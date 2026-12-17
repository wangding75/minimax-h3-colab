# -*- coding: utf-8 -*-
"""Remote Google Colab LLM deployer (GPU guard FIRST -> Ollama / vLLM / llama.cpp -> Cloudflared).

Designed to run either:
  1. Directly inside a Google Colab cell / SSH shell, OR
  2. Uploaded and driven by local `colab_llm.py` (`--background` + `--status` polling).

Key safety guarantees:
  - ALWAYS runs GPU verification (`check_gpu.py`) BEFORE installing packages or pulling weights.
    If Colab silently downgraded to Tesla T4 or wrong tier, exits immediately with code 2.
  - Protects ALL 3 engines with Bearer / X-API-Key authentication before exposing via cloudflared
    (vLLM & llama.cpp use native `--api-key`; Ollama gets a built-in stdlib streaming auth proxy).
  - Never pipes `cloudflared` stdout (writes `--logfile` instead) so tunnels never stall.
"""
from __future__ import annotations

import argparse
import hmac
import http.client
import http.server
import json
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check_gpu  # noqa: E402

try:
    import presets as preset_mod  # noqa: E402
except ImportError:
    preset_mod = None  # type: ignore[assignment]

DEFAULT_WORK_DIR = Path("/content/colab_llm")
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
    }
)
TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
BRAILLE_SPINNER_RE = re.compile(r"[\u2800-\u28ff]+")


def clean_log_line(raw: str) -> str:
    text = ANSI_ESCAPE_RE.sub("", str(raw or "")).replace("\r", "")
    text = BRAILLE_SPINNER_RE.sub(" ", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text


def normalize_hf_repo_arg(model: str) -> str:
    """Strip optional hf.co/ or https://huggingface.co/ prefix for llama-server -hf."""
    return re.sub(r"^(?:https?://)?(?:hf\.co|huggingface\.co)/", "", str(model or "").strip(), flags=re.I)


def mask_secret(value: str) -> str:
    clean = str(value or "").strip()
    if not clean:
        return ""
    if len(clean) <= 8:
        return "*" * len(clean)
    return f"{clean[:4]}...{clean[-4:]}"


def pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_pid(pid: int | None) -> None:
    if not pid or pid <= 0:
        return
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(10):
            if not pid_alive(pid):
                return
            time.sleep(0.2)
        if hasattr(signal, "SIGKILL"):
            os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


# ---------------------------------------------------------------- Built-in Auth Proxy (for Ollama)
def check_auth_headers(headers: Any, expected_key: str) -> bool:
    if not expected_key:
        return True
    auth = str(headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token and hmac.compare_digest(token, expected_key):
            return True
    x_key = str(headers.get("X-API-Key") or "").strip()
    if x_key and hmac.compare_digest(x_key, expected_key):
        return True
    return False


def _ensure_comfy_handoff(comfy_url: str, ollama_port: int = 11434, max_wait_sec: float = 600.0) -> None:
    """When co-hosting Ollama + ComfyUI on one 80G/96G GPU:
    If Ollama currently has no model loaded in VRAM (meaning H3 ran and unloaded it),
    wait for any active ComfyUI video/image job to finish, then ask ComfyUI /free
    to release cached BF16 weights before Ollama loads the LLM.
    """
    base = str(comfy_url or "").strip().rstrip("/")
    if not base:
        return
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    # Fast path: if Ollama already holds a loaded model in VRAM, skip ComfyUI check entirely
    try:
        with opener.open(f"http://127.0.0.1:{ollama_port}/api/ps", timeout=2) as resp:
            ps_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if ps_data.get("models"):
            return
    except Exception:
        return

    deadline = time.monotonic() + max_wait_sec
    while time.monotonic() < deadline:
        try:
            with opener.open(f"{base}/queue", timeout=3) as resp:
                q = json.loads(resp.read().decode("utf-8", errors="replace"))
            running = len(q.get("queue_running") or [])
            pending = len(q.get("queue_pending") or [])
            if running == 0 and pending == 0:
                break
            time.sleep(3.0)
        except Exception:
            # ComfyUI not up yet -> nothing to wait for
            return

    try:
        payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/free",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=15) as resp:
            resp.read()
        time.sleep(1.0)
    except Exception:
        pass


def _is_streaming_json_request(method: str, content_type: str, body: bytes | None) -> bool:
    if method.upper() != "POST" or not body or len(body) > 50 * 1024 * 1024:
        return False
    if content_type and "json" not in content_type.lower():
        return False
    try:
        obj = json.loads(body.decode("utf-8"))
        return isinstance(obj, dict) and obj.get("stream") is True
    except Exception:
        return False


def create_auth_proxy_server(
    listen_host: str,
    listen_port: int,
    upstream_host: str,
    upstream_port: int,
    api_key: str,
    *,
    comfy_handoff_url: str = "",
    upstream_api_key: str = "",
    sse_keepalive_sec: float = 15.0,
    sse_early_header_sec: float = 20.0,
) -> http.server.ThreadingHTTPServer:
    """Create a zero-dependency streaming HTTP/1.1 reverse proxy with API key auth & SSE prefill keepalive.

    For `"stream": true` JSON POST requests, if the upstream takes longer than `sse_early_header_sec`
    (e.g. 120K-256K cold prefill > Cloudflare's 100s HTTP 524 timeout), the proxy flushes HTTP 200
    `text/event-stream` headers early and emits standard SSE comment heartbeats (`: keepalive\\n\\n`)
    every `sse_keepalive_sec` seconds until upstream streaming begins (and on quiet event boundaries).
    """

    class _AuthProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
            self.end_headers()
            self.wfile.write(body)

        def _write_chunk(self, data: bytes) -> None:
            if not data:
                return
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

        def _send_early_sse_headers(self) -> None:
            self.send_response(200, "OK")
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

        def _forward_sse_with_keepalive(self, body: bytes | None, fwd_headers: dict[str, str]) -> None:
            ev_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=64)
            stop_evt = threading.Event()
            conn_box: list[http.client.HTTPConnection] = []

            def _reader() -> None:
                conn = http.client.HTTPConnection(upstream_host, upstream_port, timeout=1800)
                conn_box.append(conn)
                try:
                    conn.request(self.command, self.path, body=body, headers=fwd_headers)
                    resp = conn.getresponse()
                    ev_q.put(("headers", (resp.status, resp.reason, list(resp.getheaders()), resp.getheader("Content-Length"))))
                    while not stop_evt.is_set():
                        chunk = resp.read1(4096)
                        if not chunk:
                            break
                        ev_q.put(("chunk", chunk))
                    ev_q.put(("eof", None))
                except Exception as exc:
                    if not stop_evt.is_set():
                        ev_q.put(("error", str(exc)))
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass

            worker = threading.Thread(target=_reader, daemon=True)
            worker.start()

            headers_sent = False
            early_sse = False
            chunked_out = False
            upstream_status = 200
            can_emit_comment = True
            err_buf: list[bytes] = []
            keep_sec = max(0.05, float(sse_keepalive_sec))
            early_sec = max(0.05, float(sse_early_header_sec))

            try:
                first_wait = True
                while True:
                    wait_sec = early_sec if (first_wait and not headers_sent) else keep_sec
                    first_wait = False
                    try:
                        kind, payload = ev_q.get(timeout=wait_sec)
                    except queue.Empty:
                        if not headers_sent:
                            self._send_early_sse_headers()
                            headers_sent = True
                            early_sse = True
                            chunked_out = True
                        if chunked_out and can_emit_comment:
                            self._write_chunk(b": keepalive\n\n")
                        continue

                    if kind == "headers":
                        status, reason, resp_headers, content_len = payload
                        upstream_status = int(status)
                        if not headers_sent:
                            is_chunked = content_len is None
                            self.send_response(status, reason)
                            has_cors = False
                            for k, v in resp_headers:
                                lk = k.lower()
                                if lk in HOP_BY_HOP or lk == "content-length":
                                    continue
                                if lk == "access-control-allow-origin":
                                    has_cors = True
                                self.send_header(k, v)
                            if not has_cors:
                                self.send_header("Access-Control-Allow-Origin", "*")
                            if is_chunked:
                                self.send_header("Transfer-Encoding", "chunked")
                                self.end_headers()
                                headers_sent = True
                                chunked_out = True
                            else:
                                # Non-chunked (e.g. 400/500 JSON error): collect full body then write once
                                body_parts: list[bytes] = []
                                while True:
                                    k2, p2 = ev_q.get()
                                    if k2 == "chunk":
                                        body_parts.append(p2)
                                    else:
                                        break
                                full = b"".join(body_parts)
                                self.send_header("Content-Length", str(len(full)))
                                self.end_headers()
                                if full:
                                    self.wfile.write(full)
                                    self.wfile.flush()
                                return
                        elif upstream_status != 200:
                            # Early HTTP 200 SSE already sent; collect error body to emit SSE error event
                            continue

                    elif kind == "chunk":
                        if early_sse and upstream_status != 200:
                            err_buf.append(payload)
                            continue
                        if not headers_sent:
                            self._send_early_sse_headers()
                            headers_sent = True
                            chunked_out = True
                        self._write_chunk(payload)
                        can_emit_comment = payload.endswith(b"\n\n") or payload.endswith(b"\r\n\r\n")

                    elif kind == "error":
                        if not headers_sent:
                            self._send_json(
                                502,
                                {
                                    "error": {
                                        "message": f"Upstream LLM proxy error: {payload}",
                                        "type": "server_error",
                                        "code": "upstream_error",
                                    }
                                },
                            )
                        elif chunked_out:
                            err_evt = json.dumps({"error": {"message": f"Upstream LLM proxy error: {payload}"}}, ensure_ascii=False)
                            self._write_chunk(f"data: {err_evt}\n\n".encode("utf-8"))
                            self._write_chunk(b"data: [DONE]\n\n")
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        return

                    elif kind == "eof":
                        if early_sse and upstream_status != 200:
                            raw_err = b"".join(err_buf).decode("utf-8", errors="replace").strip()
                            try:
                                parsed_err = json.loads(raw_err)
                                if isinstance(parsed_err, dict) and "error" in parsed_err:
                                    sse_err = json.dumps(parsed_err, ensure_ascii=False)
                                else:
                                    sse_err = json.dumps({"error": {"message": raw_err or f"HTTP {upstream_status}", "status": upstream_status}}, ensure_ascii=False)
                            except Exception:
                                sse_err = json.dumps({"error": {"message": raw_err or f"HTTP {upstream_status}", "status": upstream_status}}, ensure_ascii=False)
                            self._write_chunk(f"data: {sse_err}\n\n".encode("utf-8"))
                            self._write_chunk(b"data: [DONE]\n\n")
                        if chunked_out:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        return
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            finally:
                stop_evt.set()
                for c in conn_box:
                    try:
                        c.close()
                    except Exception:
                        pass

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
            self.end_headers()

        def _forward(self) -> None:
            if api_key and not check_auth_headers(self.headers, api_key):
                self._send_json(
                    401,
                    {
                        "error": {
                            "message": "Unauthorized: missing or invalid API key (use Authorization: Bearer <key> or X-API-Key: <key>)",
                            "type": "authentication_error",
                            "code": "invalid_api_key",
                        }
                    },
                )
                return

            if (
                comfy_handoff_url
                and self.command.upper() == "POST"
                and self.path.split("?", 1)[0].rstrip("/")
                in ("/v1/chat/completions", "/v1/completions", "/api/chat", "/api/generate")
            ):
                _ensure_comfy_handoff(comfy_handoff_url, ollama_port=upstream_port)

            body: bytes | None = None
            raw_len = self.headers.get("Content-Length")
            if raw_len is not None:
                try:
                    length = int(raw_len)
                except ValueError:
                    length = 0
                body = self.rfile.read(max(0, length)) if length > 0 else b""
            elif "chunked" in str(self.headers.get("Transfer-Encoding") or "").lower():
                chunks: list[bytes] = []
                while True:
                    size_line = self.rfile.readline()
                    if not size_line:
                        break
                    chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
                    if chunk_size == 0:
                        self.rfile.readline()
                        break
                    chunks.append(self.rfile.read(chunk_size))
                    self.rfile.readline()
                body = b"".join(chunks)

            fwd_headers: dict[str, str] = {}
            for k, v in self.headers.items():
                lk = k.lower()
                if lk in HOP_BY_HOP or lk in ("authorization", "x-api-key", "content-length"):
                    continue
                fwd_headers[k] = v
            if upstream_api_key:
                fwd_headers["Authorization"] = f"Bearer {upstream_api_key}"
            if body is not None:
                fwd_headers["Content-Length"] = str(len(body))

            if sse_keepalive_sec > 0 and _is_streaming_json_request(
                self.command, str(self.headers.get("Content-Type") or ""), body
            ):
                self._forward_sse_with_keepalive(body, fwd_headers)
                return

            conn = http.client.HTTPConnection(upstream_host, upstream_port, timeout=1800)
            try:
                conn.request(self.command, self.path, body=body, headers=fwd_headers)
                resp = conn.getresponse()
                resp_headers = list(resp.getheaders())
                content_len = resp.getheader("Content-Length")
                is_chunked = content_len is None

                self.send_response(resp.status, resp.reason)
                has_cors = False
                for k, v in resp_headers:
                    lk = k.lower()
                    if lk in HOP_BY_HOP or lk == "content-length":
                        continue
                    if lk == "access-control-allow-origin":
                        has_cors = True
                    self.send_header(k, v)
                if not has_cors:
                    self.send_header("Access-Control-Allow-Origin", "*")
                if is_chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while True:
                        chunk = resp.read1(4096)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    if data:
                        self.wfile.write(data)
                        self.wfile.flush()
            except Exception as exc:
                self._send_json(
                    502,
                    {
                        "error": {
                            "message": f"Upstream LLM proxy error: {exc}",
                            "type": "server_error",
                            "code": "upstream_error",
                        }
                    },
                )
            finally:
                conn.close()

        do_GET = _forward  # noqa: N815
        do_POST = _forward  # noqa: N815
        do_PUT = _forward  # noqa: N815
        do_DELETE = _forward  # noqa: N815
        do_HEAD = _forward  # noqa: N815

    class _ReusableThreadingServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return _ReusableThreadingServer((listen_host, listen_port), _AuthProxyHandler)


# ---------------------------------------------------------------- State & Logging Helpers
class DeployState:
    def __init__(self, work_dir: Path, *, echo_stdout: bool = True) -> None:
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.echo_stdout = echo_stdout
        self._lock = threading.Lock()
        self.state_path = self.work_dir / "state.json"
        self.deploy_log = self.work_dir / "deploy.log"
        self.engine_log = self.work_dir / "engine.log"
        self.tunnel_log = self.work_dir / "tunnel.log"
        self.data: dict[str, Any] = self.load()

    def load(self) -> dict[str, Any]:
        if self.state_path.is_file():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def save(self, **updates: Any) -> dict[str, Any]:
        with self._lock:
            self.data.update(updates)
            self.data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            tmp = self.work_dir / "state.json.tmp"
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.state_path)
            return dict(self.data)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self._lock:
            if self.echo_stdout:
                print(line, flush=True)
            with self.deploy_log.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def tail(self, path: Path, lines: int = 12) -> list[str]:
        if not path.is_file():
            return []
        try:
            content = path.read_text(encoding="utf-8", errors="replace").splitlines()
            return content[-lines:]
        except Exception:
            return []


def _http_probe(url: str, headers: dict[str, str] | None = None, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, resp.read(2048).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(512).decode("utf-8", errors="replace")
    except Exception as exc:
        return 0, str(exc)


def _run_logged(
    cmd: list[str] | str,
    state: DeployState,
    *,
    shell: bool = False,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
) -> None:
    proc = subprocess.Popen(
        cmd,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert proc.stdout is not None
    t0 = time.monotonic()
    last_lines: list[str] = []
    last_written = ""
    for raw_line in proc.stdout:
        line = clean_log_line(raw_line)
        if line and line != last_written:
            last_written = line
            last_lines.append(line)
            if len(last_lines) > 30:
                last_lines.pop(0)
            with state.deploy_log.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        if timeout and (time.monotonic() - t0) > timeout:
            proc.kill()
            raise TimeoutError(f"Command timed out after {timeout}s: {cmd}")
    rc = proc.wait()
    if rc != 0:
        tail = "\n".join(last_lines[-12:])
        raise RuntimeError(f"Command failed (exit {rc}): {cmd}\n{tail}")


def _ollama_pull_model(
    model: str,
    state: DeployState,
    *,
    base_url: str = "http://127.0.0.1:11434",
    timeout: int = 1800,
) -> None:
    """Pull an Ollama model via /api/pull NDJSON with compact, spinner-free progress logs."""
    payload = json.dumps({"model": model, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/pull",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t_start = time.monotonic()
    last_status = ""
    layer_bucket: dict[str, int] = {}
    layer_start: dict[str, tuple[float, int]] = {}
    layer_last_log: dict[str, float] = {}
    saw_success = False

    with opener.open(req, timeout=timeout) as resp:
        for raw_line in resp:
            if (time.monotonic() - t_start) > timeout:
                raise TimeoutError(f"ollama pull {model} timed out after {timeout}s")
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if evt.get("error"):
                err_msg = str(evt["error"])
                if "sharded" in err_msg.lower():
                    raise RuntimeError(
                        f"ollama pull {model} 失败：{err_msg}（该 HF 量化 >50 GB 为分片 GGUF，Ollama 远端直拉不支持分片；"
                        "请将引擎切为 llamacpp，或改用 g4-gpt-oss-unc 预设原生直拉分片）"
                    )
                raise RuntimeError(f"ollama pull {model} 失败：{err_msg}")

            status = str(evt.get("status") or "").strip()
            total = int(evt.get("total") or 0)
            completed = int(evt.get("completed") or 0)
            digest = str(evt.get("digest") or "")

            if total > 0 and digest:
                short = digest.split(":", 1)[-1][:12]
                pct = min(100, int(completed * 100 // total))
                now = time.monotonic()
                if short not in layer_start:
                    layer_start[short] = (now, completed)
                    layer_bucket[short] = -1
                    layer_last_log[short] = 0.0

                # Skip intermediate spam for tiny metadata blobs (<10 MB); log only once at 100%
                if total < 10 * 1024 * 1024:
                    if pct >= 100 and layer_bucket[short] < 100:
                        layer_bucket[short] = 100
                        size_str = (
                            f"{total / (1024 ** 2):.1f} MB"
                            if total >= 1024 * 1024
                            else f"{total / 1024:.1f} KB" if total >= 1024 else f"{total} B"
                        )
                        state.log(f"拉取完成 {short} ({size_str})")
                    continue

                bucket = (pct // 10) * 10
                prev_bucket = layer_bucket[short]
                time_since = now - layer_last_log[short]
                should_log = (
                    (bucket >= 10 and bucket > prev_bucket)
                    or (pct >= 100 and prev_bucket < 100)
                    or (prev_bucket < 0 and completed > 0)
                    or (time_since >= 15.0 and pct < 100)
                )
                if should_log:
                    t0_l, c0_l = layer_start[short]
                    dt = max(0.1, now - t0_l)
                    mb_s = max(0.0, (completed - c0_l) / (1024 ** 2) / dt)
                    done_gb = completed / (1024 ** 3)
                    tot_gb = total / (1024 ** 3)
                    speed_part = f", {mb_s:.0f} MB/s" if mb_s >= 1.0 else ""
                    state.log(f"拉取 {short}: {pct:3d}% ({done_gb:.1f}/{tot_gb:.1f} GB{speed_part})")
                    layer_bucket[short] = max(prev_bucket, bucket if pct < 100 else 100)
                    layer_last_log[short] = now
                continue

            if status and status != last_status:
                last_status = status
                if status == "success":
                    saw_success = True
                state.log(f"ollama pull: {status}")

    if not saw_success:
        raise RuntimeError(f"ollama pull {model} 未收到 success 状态，请检查网络或磁盘空间")


def _ollama_warmup_model(
    model: str,
    state: DeployState,
    *,
    base_url: str = "http://127.0.0.1:11434",
    keep_alive: str = "60m",
    timeout: int = 300,
) -> None:
    """Pre-load model + full KV cache into GPU VRAM locally (prevents first-call Cloudflare 524)."""
    state.save(stage="warming_up_gpu")
    state.log(f"预热模型到显存：{model}（避免首次公网调用触发 Cloudflare 524 超时）...")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    payload = json.dumps(
        {
            "model": model,
            "prompt": "hi",
            "stream": False,
            "keep_alive": keep_alive or "60m",
            "options": {"num_predict": 1},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with opener.open(req, timeout=timeout) as resp:
            resp.read()
        dt = time.monotonic() - t0
        gpu_note = ""
        try:
            with opener.open(f"{base_url.rstrip('/')}/api/ps", timeout=10) as ps_resp:
                ps_data = json.loads(ps_resp.read().decode("utf-8", errors="replace"))
            for m in ps_data.get("models") or []:
                size = int(m.get("size") or 0)
                vram = int(m.get("size_vram") or 0)
                if size > 0:
                    pct = round(vram * 100.0 / size, 1)
                    gpu_note = f" | 显存占用 {vram / (1024 ** 3):.1f} GiB ({pct:.0f}% GPU)"
                    if pct < 99.0:
                        gpu_note += " ⚠️ 部分层落到 CPU，可适当调小 num_ctx"
                    break
        except Exception:
            pass
        state.log(f"✅ 模型预热完成（耗时 {dt:.1f}s{gpu_note}），首次外部调用将秒出！")
    except Exception as exc:
        state.log(f"⚠️ 模型预热失败（不影响启动，首次调用会冷加载）：{exc}")


def _mount_drive_if_requested(enabled: bool, state: DeployState) -> Path | None:
    if not enabled:
        return None
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.is_dir():
        state.log(f"Google Drive 已挂载：{drive_root}")
        return drive_root
    try:
        from google.colab import drive  # type: ignore

        state.log("正在挂载 Google Drive 缓存目录...")
        drive.mount("/content/drive")
        if drive_root.is_dir():
            return drive_root
    except Exception as exc:
        state.log(f"⚠️ 无法挂载 Google Drive（将改用本地临时存储）：{exc}")
    return None


def _ensure_cloudflared(state: DeployState) -> str:
    existing = shutil.which("cloudflared")
    if existing:
        return existing
    dst = Path("/usr/local/bin/cloudflared")
    if dst.is_file():
        dst.chmod(0o755)
        return str(dst)
    state.log("安装 cloudflared...")
    _run_logged(
        [
            "bash",
            "-lc",
            "curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            "-o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared",
        ],
        state,
        timeout=180,
    )
    return str(dst)


def _start_cloudflared(
    local_port: int,
    state: DeployState,
    *,
    cf_tunnel_token: str = "",
) -> tuple[int, str]:
    old_pid = state.data.get("tunnel_pid")
    if isinstance(old_pid, int):
        stop_pid(old_pid)

    bin_path = _ensure_cloudflared(state)
    if state.tunnel_log.is_file():
        state.tunnel_log.unlink()

    if cf_tunnel_token:
        state.log("启动 Cloudflare Named Tunnel（使用自定义固定域名 Token）...")
        proc = subprocess.Popen(
            [bin_path, "tunnel", "--logfile", str(state.tunnel_log), "run", "--token", cf_tunnel_token],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        time.sleep(3)
        if proc.poll() is not None:
            raise RuntimeError(f"cloudflared Named Tunnel 启动失败：\n" + "\n".join(state.tail(state.tunnel_log, 15)))
        return proc.pid, "(Cloudflare Named Tunnel - 请使用你绑定的自定义域名)"

    state.log(f"启动 Cloudflare Quick Tunnel -> http://127.0.0.1:{local_port} ...")
    proc = subprocess.Popen(
        [
            bin_path,
            "tunnel",
            "--url",
            f"http://127.0.0.1:{local_port}",
            "--logfile",
            str(state.tunnel_log),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 35.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                "cloudflared 异常退出：\n" + "\n".join(state.tail(state.tunnel_log, 15))
            )
        if state.tunnel_log.is_file():
            text = state.tunnel_log.read_text(encoding="utf-8", errors="replace")
            m = TRYCLOUDFLARE_RE.search(text)
            if m:
                return proc.pid, m.group(0)
        time.sleep(1.0)
    raise TimeoutError("等待 trycloudflare.com 隧道地址超时：\n" + "\n".join(state.tail(state.tunnel_log, 15)))


def _wait_for_http_ready(
    url: str,
    proc: subprocess.Popen[Any] | None,
    state: DeployState,
    *,
    headers: dict[str, str] | None = None,
    timeout_sec: int = 900,
    label: str = "LLM 服务",
) -> None:
    deadline = time.monotonic() + timeout_sec
    last_log_t = 0.0
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = "\n".join(state.tail(state.engine_log, 25))
            raise RuntimeError(f"{label} 进程提前退出 (code {proc.returncode})：\n{tail}")
        code, _ = _http_probe(url, headers=headers, timeout=5.0)
        if code == 200:
            return
        now = time.monotonic()
        if now - last_log_t >= 15.0:
            state.log(f"等待 {label} 就绪中（当前 HTTP={code}）...")
            last_log_t = now
        time.sleep(2.0)
    tail = "\n".join(state.tail(state.engine_log, 25))
    raise TimeoutError(f"等待 {label} 超时（{timeout_sec}s）：\n{tail}")


def _ensure_apt_packages(packages: list[str], state: DeployState) -> None:
    if not packages or not shutil.which("apt-get"):
        return
    prefix = ["sudo"] if (hasattr(os, "geteuid") and os.geteuid() != 0 and shutil.which("sudo")) else []
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    state.log(f"安装系统依赖：{' '.join(packages)} ...")
    _run_logged(prefix + ["apt-get", "update", "-qq"], state, env=env, timeout=180)
    _run_logged(prefix + ["apt-get", "install", "-y", "-qq", *packages], state, env=env, timeout=300)


# ---------------------------------------------------------------- Engine Deployers
def _deploy_ollama(args: argparse.Namespace, state: DeployState, drive_root: Path | None) -> tuple[int, str, int | None, int | None]:
    state.save(stage="installing_ollama")
    if not shutil.which("ollama"):
        missing_pkgs: list[str] = []
        if not shutil.which("zstd"):
            missing_pkgs.append("zstd")
        if not shutil.which("lspci"):
            missing_pkgs.append("pciutils")
        if missing_pkgs:
            _ensure_apt_packages(missing_pkgs, state)
        state.log("安装 Ollama...")
        _run_logged(["bash", "-lc", "curl -fsSL https://ollama.com/install.sh | sh"], state, timeout=300)

    old_eng = state.data.get("engine_pid")
    if isinstance(old_eng, int):
        stop_pid(old_eng)
    old_proxy = state.data.get("auth_proxy_pid")
    if isinstance(old_proxy, int):
        stop_pid(old_proxy)

    keep_alive = str(getattr(args, "keep_alive", "") or "60m").strip() or "60m"
    kv_type = str(getattr(args, "kv_cache_type", "") or "q8_0").strip().lower() or "q8_0"
    if kv_type not in ("f16", "q8_0", "q4_0"):
        kv_type = "q8_0"
    num_batch = int(getattr(args, "num_batch", 0) or 0)
    num_par = int(getattr(args, "num_parallel", 0) or 0)
    env = dict(os.environ)
    env.update(
        {
            "OLLAMA_HOST": "127.0.0.1:11434",
            "OLLAMA_ORIGINS": "*",
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": kv_type,
            "OLLAMA_KEEP_ALIVE": keep_alive,
            "OLLAMA_MAX_LOADED_MODELS": "1",
        }
    )
    if num_par > 0:
        env["OLLAMA_NUM_PARALLEL"] = str(num_par)
    else:
        env.pop("OLLAMA_NUM_PARALLEL", None)
    par_label = str(num_par) if num_par > 0 else "auto(不限制)"
    if drive_root is not None:
        models_dir = drive_root / "ollama_models"
        models_dir.mkdir(parents=True, exist_ok=True)
        env["OLLAMA_MODELS"] = str(models_dir)
        state.log(f"Ollama 模型缓存目录：{models_dir}")

    state.save(stage="starting_ollama")
    state.log(
        f"启动 Ollama 后台服务（FlashAttention=1 | KV Cache={kv_type} | parallel={par_label} | keep_alive={keep_alive}）..."
    )
    eng_fh = state.engine_log.open("a", encoding="utf-8")
    eng_proc = subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=eng_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _wait_for_http_ready(
        "http://127.0.0.1:11434/api/tags",
        eng_proc,
        state,
        timeout_sec=90,
        label="Ollama",
    )

    state.save(stage="pulling_model")
    state.log(f"拉取 Ollama 模型：{args.model}（首次可能需数分钟，按每 10% 精简输出进度）...")
    _ollama_pull_model(args.model, state, timeout=1800)

    served_model = args.alias or "my-llm"
    modelfile_lines = [
        f"FROM {args.model}",
        f"PARAMETER num_ctx {int(args.ctx)}",
        "PARAMETER num_predict -1",
        f"PARAMETER temperature {float(args.temperature)}",
    ]
    if num_batch > 0:
        modelfile_lines.append(f"PARAMETER num_batch {num_batch}")
    if getattr(args, "top_p", None) is not None:
        modelfile_lines.append(f"PARAMETER top_p {float(args.top_p)}")
    if getattr(args, "top_k", None) is not None:
        modelfile_lines.append(f"PARAMETER top_k {int(args.top_k)}")
    if getattr(args, "min_p", None) is not None:
        modelfile_lines.append(f"PARAMETER min_p {float(args.min_p)}")
    if args.repeat_penalty is not None:
        modelfile_lines.append(f"PARAMETER repeat_penalty {float(args.repeat_penalty)}")
    mf_path = state.work_dir / "Modelfile"
    mf_path.write_text("\n".join(modelfile_lines) + "\n", encoding="utf-8")
    state.save(stage="creating_alias")
    batch_note = f", num_batch={num_batch}" if num_batch > 0 else ""
    state.log(
        f"创建满血上下文衍生模型 {served_model} "
        f"(num_ctx={args.ctx}, num_predict=-1{batch_note}, kv={kv_type}, parallel={par_label}, temp={args.temperature})..."
    )
    _run_logged(["ollama", "create", served_model, "-f", str(mf_path)], state, env=env, timeout=300)
    if not getattr(args, "skip_warmup", False):
        _ollama_warmup_model(served_model, state, keep_alive=keep_alive)

    expose_port = 11434
    proxy_pid: int | None = None
    comfy_handoff = str(getattr(args, "comfy_handoff_url", "") or "").strip()
    if args.api_key or comfy_handoff:
        expose_port = 11435
        state.save(stage="starting_auth_proxy")
        state.log(
            f"启动内置 Bearer 鉴权反代 127.0.0.1:{expose_port} -> 127.0.0.1:11434"
            + (f" (含 ComfyUI 双向显存接力：{comfy_handoff})" if comfy_handoff else "")
            + " ..."
        )
        proxy_log = (state.work_dir / "auth_proxy.log").open("a", encoding="utf-8")
        proxy_env = dict(os.environ, LLM_API_KEY=args.api_key)
        sse_ka = float(getattr(args, "sse_keepalive_sec", 15.0))
        sse_early = float(getattr(args, "sse_early_header_sec", 20.0))
        proxy_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--auth-proxy",
            "--listen-port",
            str(expose_port),
            "--upstream-port",
            "11434",
            "--sse-keepalive-sec",
            str(sse_ka),
            "--sse-early-header-sec",
            str(sse_early),
        ]
        if comfy_handoff:
            proxy_cmd.extend(["--comfy-handoff-url", comfy_handoff])
        proxy_proc = subprocess.Popen(
            proxy_cmd,
            env=proxy_env,
            stdin=subprocess.DEVNULL,
            stdout=proxy_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        proxy_pid = proxy_proc.pid
        _wait_for_http_ready(
            f"http://127.0.0.1:{expose_port}/v1/models",
            proxy_proc,
            state,
            headers={"Authorization": f"Bearer {args.api_key}"},
            timeout_sec=30,
            label="Ollama Auth Proxy",
        )
    return expose_port, served_model, eng_proc.pid, proxy_pid


def _deploy_vllm(args: argparse.Namespace, state: DeployState, drive_root: Path | None) -> tuple[int, str, int | None, int | None]:
    state.save(stage="installing_vllm")
    if not shutil.which("vllm"):
        state.log("安装 vLLM（首次安装可能需 1–3 分钟）...")
        _run_logged([sys.executable, "-m", "pip", "install", "-q", "vllm"], state, timeout=900)

    old_eng = state.data.get("engine_pid")
    if isinstance(old_eng, int):
        stop_pid(old_eng)

    env = dict(os.environ)
    if args.hf_token:
        env["HF_TOKEN"] = args.hf_token
    if drive_root is not None:
        hf_cache = drive_root / "hf_cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        env["HF_HOME"] = str(hf_cache)
        state.log(f"Hugging Face 缓存目录：{hf_cache}")

    port = 8000
    cmd = [
        "vllm",
        "serve",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "auto",
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-model-len",
        str(int(args.ctx)),
        "--enable-prefix-caching",
    ]
    if args.api_key:
        cmd.extend(["--api-key", args.api_key])
    if args.quantization:
        cmd.extend(["--quantization", args.quantization])
    if args.tool_call_parser:
        cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", args.tool_call_parser])

    state.save(stage="starting_vllm")
    state.log(f"启动 vLLM：{args.model} (max_model_len={args.ctx}, prefix_caching=on)...")
    eng_fh = state.engine_log.open("a", encoding="utf-8")
    eng_proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=eng_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    hdrs = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    _wait_for_http_ready(
        f"http://127.0.0.1:{port}/v1/models",
        eng_proc,
        state,
        headers=hdrs,
        timeout_sec=args.ready_timeout,
        label="vLLM",
    )
    sse_ka = float(getattr(args, "sse_keepalive_sec", 15.0))
    sse_early = float(getattr(args, "sse_early_header_sec", 20.0))
    if sse_ka > 0:
        expose_port = 8001
        state.save(stage="starting_auth_proxy")
        state.log(
            f"启动 vLLM SSE 防 524 保活反代 127.0.0.1:{expose_port} -> 127.0.0.1:{port} "
            f"(每 {sse_ka:g}s 自动发 SSE 心跳，避免 Cloudflare 100s HTTP 524)..."
        )
        proxy_log = (state.work_dir / "auth_proxy.log").open("a", encoding="utf-8")
        proxy_env = dict(os.environ, LLM_API_KEY=args.api_key or "")
        proxy_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--auth-proxy",
            "--listen-port",
            str(expose_port),
            "--upstream-port",
            str(port),
            "--sse-keepalive-sec",
            str(sse_ka),
            "--sse-early-header-sec",
            str(sse_early),
        ]
        if args.api_key:
            proxy_cmd.extend(["--upstream-api-key", args.api_key])
        proxy_proc = subprocess.Popen(
            proxy_cmd,
            env=proxy_env,
            stdin=subprocess.DEVNULL,
            stdout=proxy_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        _wait_for_http_ready(
            f"http://127.0.0.1:{expose_port}/v1/models",
            proxy_proc,
            state,
            headers=hdrs,
            timeout_sec=30,
            label="vLLM SSE Keepalive Proxy",
        )
        return expose_port, args.model, eng_proc.pid, proxy_proc.pid
    return port, args.model, eng_proc.pid, None


def _detect_cuda_arch_tag() -> tuple[str, str]:
    """Return (cmake_cuda_arch, cache_tag), e.g. ('80', 'sm80') on A100 or ('native', 'native')."""
    try:
        probe = check_gpu.probe_gpu_and_system("/content")
        gpu = probe.get("gpu") or {}
        cc = gpu.get("compute_cap")
        if cc is not None:
            major_minor = f"{float(cc):.1f}".split(".")
            if len(major_minor) == 2 and major_minor[0].isdigit() and major_minor[1].isdigit():
                arch = f"{int(major_minor[0])}{int(major_minor[1])}"
                return arch, f"sm{arch}"
    except Exception:
        pass
    return "native", "native"


def _fast_download_llamacpp_gguf(
    hf_model: str,
    state: DeployState,
    env: dict[str, str],
    drive_root: Path | None,
) -> tuple[str | None, str | None]:
    """Fast-download matching GGUF shards (+ optional DeepSeek Engram shard symlink & mmproj) via `hf_xet`.

    Returns `(local_gguf_path, local_mmproj_path)` on success, or `(None, None)` to fall back to `-hf`.
    """
    if ":" not in hf_model:
        return None, None
    repo_id, quant = hf_model.rsplit(":", 1)
    repo_id = repo_id.strip()
    quant = quant.strip()
    if not repo_id or not quant:
        return None, None
    try:
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = str(2 * 1024**3)
        _run_logged([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "hf_xet"], state, env=env, timeout=180)
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore

        token = env.get("HF_TOKEN") or None
        api = HfApi(token=token)
        files = [f for f in api.list_repo_files(repo_id) if f.lower().endswith(".gguf")]
        q_low = quant.lower()
        exact = [f for f in files if f.lower().endswith(f".{q_low}.gguf") or f.lower().endswith(f"-{q_low}.gguf")]
        if not exact:
            # Handle sharded directory / filename patterns like Q5_K_M/model-00001-of-00002.gguf
            exact = [f for f in files if f"/{q_low}/" in f.lower() or f"-{q_low}-" in f.lower() or f".{q_low}-" in f.lower()]
        if not exact:
            return None, None
        exact.sort()
        engram_files = [f for f in files if "engram" in f.lower() and f not in exact]
        mmproj_files = sorted(f for f in files if "mmproj" in Path(f).name.lower())
        dl_list = list(exact) + engram_files[:1] + mmproj_files[:1]

        if drive_root is not None:
            dest_root = drive_root / "llama_cpp_models"
        else:
            dest_root = Path("/content/gguf_models")
            scratch = Path("/mnt/local-scratch")
            try:
                if scratch.is_dir() and os.access(scratch, os.W_OK):
                    if shutil.disk_usage(scratch).free > shutil.disk_usage("/content").free:
                        dest_root = scratch / "gguf_models"
            except OSError:
                pass
        dest_dir = dest_root / repo_id.replace("/", "__")
        dest_dir.mkdir(parents=True, exist_ok=True)
        state.save(stage="downloading_gguf")
        state.log(f"使用 hf_xet 高速下载 {repo_id} ({quant}, 共 {len(dl_list)} 个文件) -> {dest_dir} ...")
        t0 = time.monotonic()
        local_paths: list[str] = []
        for fn in dl_list:
            lp = hf_hub_download(repo_id=repo_id, filename=fn, local_dir=str(dest_dir), token=token)
            local_paths.append(lp)
        dt = max(0.1, time.monotonic() - t0)
        tot_gib = sum(os.path.getsize(p) for p in local_paths) / (1024**3)
        state.log(f"✅ hf_xet 下载完成：{tot_gib:.2f} GiB，耗时 {dt:.1f}s ({tot_gib * 1024 / dt:.0f} MiB/s)")

        shard1 = local_paths[0]
        if engram_files:
            m_sh = re.search(r"^(.*-)(\d{5})(-of-(\d{5})\.gguf)$", Path(shard1).name)
            if m_sh:
                prefix, _, suffix, total_str = m_sh.groups()
                last_shard = Path(shard1).parent / f"{prefix}{total_str}{suffix}"
                engram_local = Path(dest_dir) / engram_files[0]
                if not last_shard.exists() and engram_local.is_file():
                    os.symlink(os.path.relpath(engram_local, last_shard.parent), last_shard)
                    state.log(f"已创建 Engram 分片软链：{last_shard.name} -> {engram_local.name}")

        mmproj_local = str(Path(dest_dir) / mmproj_files[0]) if mmproj_files else None
        return shard1, mmproj_local
    except Exception as exc:
        state.log(f"⚠️ hf_xet 预下载未命中（回退 llama-server -hf 原生下载）：{exc}")
        return None, None


def _query_gpu_vram_mib() -> tuple[float, float, float] | None:
    """Return `(used_mib, total_mib, free_mib)` from nvidia-smi, or None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout.strip()
        if not out:
            return None
        parts = [float(x.strip()) for x in out.splitlines()[0].split(",")[:3]]
        if len(parts) == 3:
            return parts[0], parts[1], parts[2]
    except Exception:
        pass
    return None


def _build_llamacpp_vram_ladder(
    num_par: int,
    slot_ctx: int,
    kv_type: str,
    vram_gib: float,
    *,
    has_engram: bool = False,
) -> list[tuple[int, int, int, str]]:
    """Build an ordered VRAM-safety ladder `(num_parallel, total_ctx, per_slot_ctx, kv_type)`.

    Tries the requested configuration first, then steps down gracefully if the model OOMs or
    leaves less than `--min-free-vram-mib` headroom (e.g. multi-image vision mmproj buffers).
    """
    if num_par > 1:
        if has_engram or (kv_type == "q8_0" and slot_ctx >= 524288):
            # Shared unified pool sized to slot_ctx (proven optimal for 280B+Engram on G4 768K / A100 256K)
            primary_total = slot_ctx
        else:
            pool_mult = num_par if (vram_gib >= 88.0 or kv_type != "f16") else min(num_par, 2)
            primary_total = slot_ctx * pool_mult
            if kv_type == "auto":
                cap = 786432 if vram_gib >= 88.0 else 393216
                primary_total = max(slot_ctx, min(primary_total, cap))
    else:
        primary_total = slot_ctx

    candidates: list[tuple[int, int, int, str]] = [(num_par, primary_total, slot_ctx, kv_type)]

    if has_engram:
        if vram_gib >= 88.0:
            fallbacks = [
                (2, 786432, 786432, "q8_0"),
                (2, 524288, 524288, "q8_0"),
                (2, 393216, 393216, "q8_0"),
                (2, 262144, 262144, "auto"),
            ]
        else:
            fallbacks = [
                (2, 524288, 524288, "q8_0"),
                (2, 393216, 393216, "q8_0"),
                (2, 393216, 262144, "auto"),
                (2, 262144, 262144, "auto"),
                (2, 131072, 131072, "q8_0"),
            ]
    else:
        step_par = min(num_par, 2) if num_par > 1 else 1
        fallbacks = [
            (step_par, max(65536, primary_total // 2), min(slot_ctx, max(65536, primary_total // 2)), "q8_0"),
            (step_par, min(slot_ctx, 131072), min(slot_ctx, 131072), "q8_0"),
            (1, min(slot_ctx, 65536), min(slot_ctx, 65536), "q8_0"),
        ]

    seen: set[tuple[int, int, int, str]] = {candidates[0]}
    for rung in fallbacks:
        if rung not in seen:
            # Avoid stepping UP above the requested per-slot context unless we started with a smaller request on Engram
            if not has_engram and rung[1] > primary_total:
                continue
            candidates.append(rung)
            seen.add(rung)
    return candidates


def _evict_backbone_and_prewarm_engram(model_dir: Path, state: DeployState) -> None:
    """After GPU load of a DeepSeek Engram model:
    1) Evict GPU-resident backbone & mmproj shards from Linux CPU page cache (`POSIX_FADV_DONTNEED`)
       so they NEVER compete with or evict the 103 GiB Engram lookup table (fixes 0% GPU / disk thrash).
    2) Spawn a detached sequential pre-warm (`POSIX_FADV_SEQUENTIAL`) locking 100% of the Engram file
       into host RAM when sufficient MemAvailable headroom exists.
    """
    if not model_dir.is_dir():
        return
    engram_files = sorted(
        p for p in model_dir.glob("*.gguf") if "engram" in p.name.lower() and not p.is_symlink() and p.is_file()
    )
    if not engram_files:
        return
    engram_file = engram_files[0]

    try:
        evicted_bytes = 0
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        if fadvise is not None and dontneed is not None:
            for gf in sorted(model_dir.glob("*.gguf")):
                if gf.is_symlink() or "engram" in gf.name.lower():
                    continue
                # Also skip any final shard symlink target matching the Engram file
                try:
                    if gf.resolve() == engram_file.resolve():
                        continue
                except OSError:
                    pass
                fd = os.open(str(gf), os.O_RDONLY)
                try:
                    fadvise(fd, 0, 0, dontneed)
                    evicted_bytes += gf.stat().st_size
                finally:
                    os.close(fd)
        if evicted_bytes > 0:
            state.log(f"🧹 已从 CPU 页缓存逐出 {evicted_bytes / (1024 ** 3):.1f} GiB 显存骨干权重，确保 Engram 独占内存缓存。")

        engram_gib = engram_file.stat().st_size / (1024 ** 3)
        avail_gib = 0.0
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.startswith("MemAvailable:"):
                        avail_gib = int(ln.split()[1]) / (1024.0 * 1024.0)
                        break
        except Exception:
            pass

        if avail_gib > 0 and avail_gib < engram_gib + 15.0:
            state.log(
                f"⏭️ 跳过 Engram 内存全量预热（可用内存 {avail_gib:.1f} GiB < {engram_gib + 15.0:.1f} GiB，运行时按需缓存）。"
            )
            return

        warm_log = state.work_dir / "engram_warm.log"
        warm_log.unlink(missing_ok=True)
        warm_code = (
            "import os, time\n"
            f"p = {str(engram_file)!r}\n"
            f"out_log = {str(warm_log)!r}\n"
            "t0 = time.monotonic()\n"
            "fd = os.open(p, os.O_RDONLY)\n"
            "if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_SEQUENTIAL'):\n"
            "    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)\n"
            "tot = 0\n"
            "while True:\n"
            "    b = os.read(fd, 32 * 1024 * 1024)\n"
            "    if not b: break\n"
            "    tot += len(b)\n"
            "os.close(fd)\n"
            "dt = time.monotonic() - t0\n"
            "open(out_log, 'w', encoding='utf-8').write(f'WARMED {tot / 2**30:.2f} GiB in {dt:.1f}s ({tot / 2**20 / max(dt, 0.1):.0f} MiB/s)\\n')\n"
        )
        state.log(f"🔥 后台顺序预热 {engram_gib:.1f} GiB Engram 到主机内存（消除推理磁盘等待）...")
        subprocess.Popen(
            [sys.executable, "-c", warm_code],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )
    except Exception as exc:
        state.log(f"⚠️ Engram 内存预热启动警告（不影响服务运行）：{exc}")


def _ensure_llamacpp_binary(state: DeployState, drive_root: Path | None) -> str:
    cmake_arch, arch_tag = _detect_cuda_arch_tag()
    bin_path = shutil.which("llama-server")
    local_bin = Path("/content/llama.cpp/build/bin/llama-server")
    drive_bin = (
        (drive_root / "colab_llm_bin" / f"llama-server-{arch_tag}-fa")
        if drive_root is not None
        else None
    )

    if not bin_path and local_bin.is_file():
        bin_path = str(local_bin)
    if not bin_path and drive_bin is not None and drive_bin.is_file():
        state.log(f"从 Google Drive 缓存复用 GPU 特化 llama-server ({arch_tag})：{drive_bin}")
        local_bin.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(drive_bin, local_bin)
        local_bin.chmod(0o755)
        bin_path = str(local_bin)

    if not bin_path:
        state.log(
            f"克隆并编译 CUDA 特化版 llama.cpp (arch={cmake_arch}, cores={os.cpu_count() or 4}, FA_ALL_QUANTS=ON, CUDA_F16=ON)..."
        )
        _ensure_apt_packages(["libcurl4-openssl-dev"], state)
        if not Path("/content/llama.cpp").exists():
            _run_logged(
                ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "/content/llama.cpp"],
                state,
                timeout=300,
            )
        _run_logged(
            [
                "cmake",
                "-S",
                "/content/llama.cpp",
                "-B",
                "/content/llama.cpp/build",
                "-DGGML_CUDA=ON",
                "-DLLAMA_CURL=ON",
                f"-DCMAKE_CUDA_ARCHITECTURES={cmake_arch}",
                "-DGGML_CUDA_FA_ALL_QUANTS=ON",
                "-DGGML_CUDA_F16=ON",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_TOOLS=ON",
            ],
            state,
            timeout=300,
        )
        _run_logged(
            [
                "cmake",
                "--build",
                "/content/llama.cpp/build",
                "--target",
                "llama-server",
                f"-j{os.cpu_count() or 4}",
            ],
            state,
            timeout=1800,
        )
        bin_path = str(local_bin)
        state.log("✅ llama-server CUDA 原生编译完成！")
        if drive_bin is not None and local_bin.is_file():
            drive_bin.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_bin, drive_bin)
            state.log(f"已缓存 GPU 特化 llama-server 二进制到 Google Drive：{drive_bin}")
    return bin_path


def _deploy_llamacpp(args: argparse.Namespace, state: DeployState, drive_root: Path | None) -> tuple[int, str, int | None, int | None]:
    old_eng = state.data.get("engine_pid")
    if isinstance(old_eng, int):
        stop_pid(old_eng)
    old_proxy = state.data.get("auth_proxy_pid")
    if isinstance(old_proxy, int):
        stop_pid(old_proxy)

    env = dict(os.environ)
    if args.hf_token:
        env["HF_TOKEN"] = args.hf_token
    if drive_root is not None:
        llama_cache = drive_root / "llama_cpp_cache"
        llama_cache.mkdir(parents=True, exist_ok=True)
        env["LLAMA_CACHE"] = str(llama_cache)

    hf_model = normalize_hf_repo_arg(args.model)
    state.save(stage="build_and_download")
    state.log("⚡ 并行执行 llama.cpp 编译/检查 与 hf_xet 模型高速下载...")

    build_holder: list[str] = []
    dl_holder: list[tuple[str | None, str | None]] = []
    errors: list[Exception] = []

    def _t_build() -> None:
        try:
            build_holder.append(_ensure_llamacpp_binary(state, drive_root))
        except Exception as exc:
            errors.append(exc)

    def _t_dl() -> None:
        try:
            dl_holder.append(_fast_download_llamacpp_gguf(hf_model, state, env, drive_root))
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_t_build, daemon=True)
    t2 = threading.Thread(target=_t_dl, daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    if errors:
        raise errors[0]

    bin_path = build_holder[0]
    local_gguf, local_mmproj = dl_holder[0] if dl_holder else (None, None)

    help_txt = ""
    try:
        help_txt = subprocess.run([bin_path, "--help"], capture_output=True, text=True, timeout=15).stdout
    except Exception:
        pass

    # Avoid port 8080 (occupied by Colab's own runtime proxy) and 8188 (ComfyUI)
    port = 11436
    raw_par = int(getattr(args, "num_parallel", 0) or 0)
    num_par = raw_par if raw_par > 0 else 4
    kv_type = str(getattr(args, "kv_cache_type", "") or "q8_0").strip().lower() or "q8_0"
    if kv_type not in ("auto", "f16", "q8_0", "q4_0"):
        kv_type = "q8_0"
    num_batch = max(512, int(getattr(args, "num_batch", 0) or 4096))
    ubatch = max(512, min(num_batch, int(getattr(args, "ubatch_size", 0) or 2048)))
    slot_ctx = int(args.ctx)

    model_dir = Path(local_gguf).parent if local_gguf else None
    has_engram = bool(
        model_dir and model_dir.is_dir() and any("engram" in p.name.lower() for p in model_dir.glob("*.gguf"))
    )
    vram_info = _query_gpu_vram_mib()
    live_vram_gib = (vram_info[1] / 1024.0) if vram_info else float(args.min_vram_gb or 80.0)
    min_free_vram_mib = max(0.0, float(getattr(args, "min_free_vram_mib", 1400.0)))

    ladder = _build_llamacpp_vram_ladder(
        num_par,
        slot_ctx,
        kv_type,
        live_vram_gib,
        has_engram=has_engram,
    )

    model_flags = ["-m", local_gguf] if local_gguf else ["-hf", hf_model]
    if local_mmproj:
        model_flags.extend(["--mmproj", local_mmproj])

    hdrs = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    eng_proc: subprocess.Popen[Any] | None = None
    chosen_meta: tuple[int, int, int, str, int, int] | None = None
    last_err: Exception | None = None

    state.save(stage="starting_llamacpp")
    for idx, (r_par, r_total_ctx, r_slot_ctx, r_kv) in enumerate(ladder, 1):
        if eng_proc is not None and eng_proc.poll() is None:
            stop_pid(eng_proc.pid)
            time.sleep(1.5)

        cmd = [
            bin_path,
            *model_flags,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "999",
            "-c",
            str(r_total_ctx),
            "-n",
            "-1",
            "-np",
            str(r_par),
            "-b",
            str(num_batch),
            "-ub",
            str(ubatch),
            "-fa",
            "on",
            "--temp",
            str(float(args.temperature)),
            "--jinja",
        ]
        if r_kv != "auto":
            cmd.extend(["--cache-type-k", r_kv, "--cache-type-v", r_kv])
        if not help_txt or "--kv-unified" in help_txt:
            cmd.append("--kv-unified")
        if not help_txt or "--kv-unified-per-slot" in help_txt:
            cmd.extend(["--kv-unified-per-slot", str(r_slot_ctx)])
        if "--reasoning" in help_txt:
            cmd.extend(["--reasoning", "on"])
        if "--reasoning-effort" in help_txt:
            cmd.extend(["--reasoning-effort", "75"])
        if "--metrics" in help_txt:
            cmd.append("--metrics")
        if getattr(args, "top_p", None) is not None:
            cmd.extend(["--top-p", str(float(args.top_p))])
        if getattr(args, "top_k", None) is not None:
            cmd.extend(["--top-k", str(int(args.top_k))])
        if getattr(args, "min_p", None) is not None:
            cmd.extend(["--min-p", str(float(args.min_p))])
        if args.repeat_penalty is not None:
            cmd.extend(["--repeat-penalty", str(float(args.repeat_penalty))])
        if args.api_key:
            cmd.extend(["--api-key", args.api_key])
        if args.alias:
            cmd.extend(["--alias", args.alias])

        state.log(
            f"启动 llama-server [{idx}/{len(ladder)}]：pool_ctx={r_total_ctx}, per_slot={r_slot_ctx}, "
            f"parallel={r_par}, KV={r_kv}, b={num_batch}, ub={ubatch} ..."
        )
        eng_fh = state.engine_log.open("w" if idx > 1 else "a", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=eng_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        eng_fh.close()
        state.save(engine_pid=proc.pid)

        try:
            _wait_for_http_ready(
                f"http://127.0.0.1:{port}/health",
                proc,
                state,
                headers=hdrs,
                timeout_sec=max(int(args.ready_timeout), 2400) if idx == 1 else 420,
                label="llama-server",
            )
        except Exception as exc:
            last_err = exc
            stop_pid(proc.pid)
            state.log(f"⚠️ 显存阶梯第 {idx} 档启动失败（pool={r_total_ctx}, kv={r_kv}），自动降档重试...")
            time.sleep(2.0)
            continue

        cur_vram = _query_gpu_vram_mib()
        if cur_vram is not None:
            u_mib, t_mib, f_mib = cur_vram
            state.log(f"✅ llama-server 就绪！显存占用 {u_mib:.0f}/{t_mib:.0f} MiB（剩余 {f_mib:.0f} MiB）")
            if f_mib >= min_free_vram_mib or idx == len(ladder):
                eng_proc = proc
                chosen_meta = (r_par, r_total_ctx, r_slot_ctx, r_kv, int(u_mib), int(t_mib))
                break
            state.log(
                f"⚠️ 剩余显存 {f_mib:.0f} MiB < 安全余量 {min_free_vram_mib:.0f} MiB，自动降一档防止多图/长上下文 OOM..."
            )
            stop_pid(proc.pid)
            time.sleep(2.0)
        else:
            eng_proc = proc
            chosen_meta = (r_par, r_total_ctx, r_slot_ctx, r_kv, 0, 0)
            break

    if eng_proc is None or chosen_meta is None:
        raise RuntimeError(f"llama-server 所有显存阶梯均启动失败：{last_err}")

    c_par, c_tot, c_slot, c_kv, v_used, v_tot = chosen_meta
    state.save(
        num_parallel=c_par,
        total_ctx=c_tot,
        num_ctx=c_slot,
        kv_cache_type=c_kv,
        vram_used_mib=v_used,
        vram_total_mib=v_tot,
        model_dir=str(model_dir) if model_dir else "",
    )

    if model_dir and has_engram:
        _evict_backbone_and_prewarm_engram(model_dir, state)

    sse_ka = float(getattr(args, "sse_keepalive_sec", 15.0))
    sse_early = float(getattr(args, "sse_early_header_sec", 20.0))
    expose_port = 11437
    state.save(stage="starting_auth_proxy")
    state.log(
        f"启动 SSE 防 524 保活反代 127.0.0.1:{expose_port} -> 127.0.0.1:{port} "
        f"(长上下文预填充 {sse_early:g}s 提前回响应头 + 每 {sse_ka:g}s 自动发 SSE 心跳)..."
    )
    proxy_log = (state.work_dir / "auth_proxy.log").open("a", encoding="utf-8")
    proxy_env = dict(os.environ, LLM_API_KEY=args.api_key or "")
    proxy_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--auth-proxy",
        "--listen-port",
        str(expose_port),
        "--upstream-port",
        str(port),
        "--sse-keepalive-sec",
        str(sse_ka),
        "--sse-early-header-sec",
        str(sse_early),
    ]
    if args.api_key:
        proxy_cmd.extend(["--upstream-api-key", args.api_key])
    proxy_proc = subprocess.Popen(
        proxy_cmd,
        env=proxy_env,
        stdin=subprocess.DEVNULL,
        stdout=proxy_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _wait_for_http_ready(
        f"http://127.0.0.1:{expose_port}/health",
        proxy_proc,
        state,
        headers=hdrs,
        timeout_sec=30,
        label="llama-server SSE Keepalive Proxy",
    )
    return expose_port, (args.alias or args.model), eng_proc.pid, proxy_proc.pid


# ---------------------------------------------------------------- Orchestration
def _apply_preset_defaults(args: argparse.Namespace) -> None:
    if not args.preset:
        return
    if preset_mod is None:
        raise RuntimeError("presets.py not found next to remote_deploy.py; pass explicit --engine/--model instead")
    p = preset_mod.get_preset(args.preset)
    if not args.expect_gpu:
        args.expect_gpu = p["gpu"]
    if not args.engine:
        args.engine = p["engine"]
    if not args.model:
        args.model = p["model"]
    if not args.alias:
        args.alias = p.get("alias", "")
    if args.ctx is None:
        args.ctx = int(p["num_ctx"])
    if args.num_parallel is None and "num_parallel" in p:
        args.num_parallel = int(p["num_parallel"])
    if args.num_batch is None and "num_batch" in p:
        args.num_batch = int(p["num_batch"])
    if args.ubatch_size is None and "ubatch_size" in p:
        args.ubatch_size = int(p["ubatch_size"])
    if not args.kv_cache_type and p.get("kv_cache_type"):
        args.kv_cache_type = str(p["kv_cache_type"]).strip().lower()
    if args.temperature is None:
        args.temperature = float(p["temperature"])
    if args.top_p is None and "top_p" in p:
        args.top_p = float(p["top_p"])
    if args.top_k is None and "top_k" in p:
        args.top_k = int(p["top_k"])
    if args.min_p is None and "min_p" in p:
        args.min_p = float(p["min_p"])
    if args.repeat_penalty is None and "repeat_penalty" in p:
        args.repeat_penalty = float(p["repeat_penalty"])
    if args.min_vram_gb <= 0:
        args.min_vram_gb = float(p.get("min_vram_gb", 0.0))
    if getattr(args, "min_ram_gb", 0.0) <= 0:
        args.min_ram_gb = float(p.get("min_ram_gb", 0.0))
    if args.min_disk_gb <= 0:
        args.min_disk_gb = float(p.get("min_disk_gb", 0.0))
    if not args.tool_call_parser and p.get("tool_call_parser"):
        args.tool_call_parser = str(p["tool_call_parser"])
    if not args.quantization and p.get("quantization"):
        args.quantization = str(p["quantization"])


def _run_gpu_guard(args: argparse.Namespace, state: DeployState) -> dict[str, Any]:
    probe = check_gpu.probe_gpu_and_system(disk_path="/content")
    res = check_gpu.evaluate_gpu(
        probe,
        expect_gpu=args.expect_gpu or None,
        min_vram_gb=args.min_vram_gb,
        min_ram_gb=float(getattr(args, "min_ram_gb", 0.0) or 0.0),
        min_cc=args.min_cc,
        min_disk_gb=args.min_disk_gb,
        allow_t4=args.allow_t4,
        strict_disk=args.strict_disk,
    )
    print(check_gpu.format_report(res), flush=True)
    print("GPU_CHECK_JSON " + json.dumps(res, ensure_ascii=False), flush=True)
    state.save(
        stage="gpu_checked",
        status="running" if res["ok"] else "failed",
        ok=res["ok"],
        gpu_check=res,
        error="" if res["ok"] else "; ".join(res.get("reasons") or []),
    )
    return res


def _run_deploy_worker(args: argparse.Namespace, state: DeployState) -> int:
    try:
        state.save(
            status="running",
            ok=False,
            stage="starting",
            engine=args.engine,
            model=args.model,
            num_ctx=args.ctx,
            temperature=args.temperature,
            auth_enabled=bool(args.api_key),
            api_key_preview=mask_secret(args.api_key),
            error="",
        )
        drive_root = _mount_drive_if_requested(args.drive_cache, state)

        if args.engine == "ollama":
            expose_port, served_model, eng_pid, proxy_pid = _deploy_ollama(args, state, drive_root)
        elif args.engine == "vllm":
            expose_port, served_model, eng_pid, proxy_pid = _deploy_vllm(args, state, drive_root)
        elif args.engine == "llamacpp":
            expose_port, served_model, eng_pid, proxy_pid = _deploy_llamacpp(args, state, drive_root)
        else:
            raise ValueError(f"Unsupported engine: {args.engine}")

        state.save(
            stage="starting_tunnel",
            local_port=expose_port,
            served_model=served_model,
            engine_pid=eng_pid,
            auth_proxy_pid=proxy_pid,
        )
        tunnel_pid, public_url = _start_cloudflared(
            expose_port,
            state,
            cf_tunnel_token=args.cf_tunnel_token,
        )
        openai_base = f"{public_url}/v1" if public_url.startswith("https://") else public_url
        state.save(
            status="ready",
            ok=True,
            stage="ready",
            tunnel_pid=tunnel_pid,
            public_url=public_url,
            openai_base_url=openai_base,
            sse_keepalive_enabled=bool(proxy_pid and float(getattr(args, "sse_keepalive_sec", 15.0)) > 0),
            error="",
        )
        state.log(f"✅ 部署完成！OpenAI Base URL: {openai_base} | Model: {served_model}")
        print("LLM_DEPLOY_JSON " + json.dumps(state.data, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        state.log(f"❌ 部署失败：{exc}")
        state.save(status="failed", ok=False, stage="failed", error=str(exc))
        print("LLM_DEPLOY_JSON " + json.dumps(state.data, ensure_ascii=False), flush=True)
        return 1


def _cmd_status(state: DeployState) -> int:
    data = dict(state.load())
    eng_pid = data.get("engine_pid")
    tun_pid = data.get("tunnel_pid")
    proxy_pid = data.get("auth_proxy_pid")
    worker_pid = data.get("worker_pid")
    data["engine_alive"] = pid_alive(eng_pid) if isinstance(eng_pid, int) else False
    data["tunnel_alive"] = pid_alive(tun_pid) if isinstance(tun_pid, int) else False
    data["auth_proxy_alive"] = pid_alive(proxy_pid) if isinstance(proxy_pid, int) else None
    data["worker_alive"] = pid_alive(worker_pid) if isinstance(worker_pid, int) else False
    data["log_tail"] = state.tail(state.deploy_log, 10)
    data["engine_log_tail"] = state.tail(state.engine_log, 8)
    print("LLM_STATUS_JSON " + json.dumps(data, ensure_ascii=False), flush=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab remote LLM deployer (GPU guard first)")
    ap.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    ap.add_argument("--config", default="", help="Optional JSON config file with deploy options")
    ap.add_argument("--status", action="store_true", help="Print current deploy status JSON and exit")
    ap.add_argument("--auth-proxy", action="store_true", help="Internal mode: run streaming Bearer auth + SSE keepalive proxy")
    ap.add_argument("--listen-host", default="127.0.0.1")
    ap.add_argument("--listen-port", type=int, default=11435)
    ap.add_argument("--upstream-port", type=int, default=11434)
    ap.add_argument("--upstream-api-key", default="", help="Optional Bearer key to inject when forwarding to upstream engine")
    ap.add_argument("--sse-keepalive-sec", type=float, default=15.0, help="SSE prefill keepalive comment interval seconds (0=off)")
    ap.add_argument("--sse-early-header-sec", type=float, default=20.0, help="Seconds before flushing early HTTP 200 SSE headers during long prefill")
    ap.add_argument("--comfy-handoff-url", default="", help="Optional local ComfyUI URL for two-way VRAM handoff")
    ap.add_argument("--keep-alive", default="60m", help="OLLAMA_KEEP_ALIVE duration (default 60m)")
    ap.add_argument("--skip-warmup", action="store_true", help="Skip immediate VRAM pre-warmup after ollama create")

    ap.add_argument("--preset", default="", help="Preset name from presets.py (e.g. l4-re-code, a100-all, g4-re)")
    ap.add_argument("--engine", default="", choices=("", "ollama", "vllm", "llamacpp"))
    ap.add_argument("--model", default="", help="Model name (Ollama tag, HF repo for vLLM, or HF repo:quant for llama.cpp)")
    ap.add_argument("--alias", default="", help="Served model alias (used for Ollama Modelfile / llama.cpp)")
    ap.add_argument("--ctx", type=int, default=None, help="Context window (num_ctx / max-model-len)")
    ap.add_argument("--temperature", type=float, default=None, help="Default temperature for Ollama/llama-server")
    ap.add_argument("--top-p", type=float, default=None, help="Optional top_p sampling parameter")
    ap.add_argument("--top-k", type=int, default=None, help="Optional top_k sampling parameter")
    ap.add_argument("--min-p", type=float, default=None, help="Optional min_p sampling parameter")
    ap.add_argument("--repeat-penalty", type=float, default=None, help="Optional repeat_penalty for Ollama/llama-server")
    ap.add_argument("--num-parallel", type=int, default=None, help="Concurrency slots (0=auto/unrestricted; >0=explicit)")
    ap.add_argument("--num-batch", type=int, default=None, help="Prefill batch size (Ollama num_batch / llama-server -b)")
    ap.add_argument("--ubatch-size", type=int, default=None, help="Physical micro-batch size for llama-server (-ub)")
    ap.add_argument(
        "--kv-cache-type",
        default="",
        choices=("", "auto", "f16", "q8_0", "q4_0"),
        help="KV cache precision (auto/f16/q8_0/q4_0)",
    )
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="vLLM GPU memory utilization")
    ap.add_argument("--tool-call-parser", default="", help="vLLM --tool-call-parser (e.g. hermes, mistral)")
    ap.add_argument("--quantization", default="", help="vLLM --quantization (e.g. awq, fp8)")
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""), help="API key for Bearer / X-API-Key auth")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""), help="Optional Hugging Face read token")
    ap.add_argument("--cf-tunnel-token", default=os.environ.get("CF_TUNNEL_TOKEN", ""), help="Optional Cloudflare Named Tunnel token")
    ap.add_argument("--drive-cache", action="store_true", help="Mount Google Drive to cache weights/binaries")

    ap.add_argument("--expect-gpu", default="", help="Expected Colab GPU tier: L4, A100, H100, G4")
    ap.add_argument("--min-vram-gb", type=float, default=0.0)
    ap.add_argument("--min-ram-gb", type=float, default=0.0)
    ap.add_argument("--min-free-vram-mib", type=float, default=1400.0, help="Safety VRAM headroom MiB for llama-server ladder (default 1400)")
    ap.add_argument("--min-cc", type=float, default=8.0)
    ap.add_argument("--min-disk-gb", type=float, default=0.0)
    ap.add_argument("--strict-disk", action="store_true")
    ap.add_argument("--allow-t4", action="store_true")
    ap.add_argument("--ready-timeout", type=int, default=900, help="Seconds to wait for vLLM/llama-server startup")

    ap.add_argument("--background", action="store_true", help="Run GPU check synchronously, then deploy in background")
    ap.add_argument("--worker", action="store_true", help="Internal flag used by --background child process")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.auth_proxy:
        srv = create_auth_proxy_server(
            args.listen_host,
            args.listen_port,
            "127.0.0.1",
            args.upstream_port,
            args.api_key,
            comfy_handoff_url=args.comfy_handoff_url,
            upstream_api_key=args.upstream_api_key,
            sse_keepalive_sec=args.sse_keepalive_sec,
            sse_early_header_sec=args.sse_early_header_sec,
        )
        print(
            f"[auth_proxy] Listening on http://{args.listen_host}:{args.listen_port} "
            f"-> 127.0.0.1:{args.upstream_port} (auth={'on' if args.api_key else 'off'}, "
            f"sse_keepalive={args.sse_keepalive_sec}s/{args.sse_early_header_sec}s, "
            f"comfy_handoff={args.comfy_handoff_url or 'off'})",
            flush=True,
        )
        srv.serve_forever()
        return 0

    state = DeployState(Path(args.work_dir), echo_stdout=not args.worker)
    if args.status:
        return _cmd_status(state)

    if args.config:
        cfg_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if isinstance(cfg_data, dict):
            reserved = {"config", "status", "auth_proxy", "background", "worker"}
            for key, val in cfg_data.items():
                if key in reserved or not hasattr(args, key) or val is None:
                    continue
                setattr(args, key, val)

    _apply_preset_defaults(args)
    if not args.engine:
        args.engine = "ollama"
    if not args.model:
        ap.error("--model (or --preset) is required")
    if args.ctx is None:
        args.ctx = 32768
    if args.num_parallel is None:
        args.num_parallel = 0
    if args.temperature is None:
        args.temperature = 0.2

    # Always run GPU check FIRST unless we are the already-verified background worker
    if not args.worker:
        gpu_res = _run_gpu_guard(args, state)
        if not gpu_res["ok"]:
            return 2

    if args.background and not args.worker:
        if state.deploy_log.is_file():
            state.deploy_log.unlink()
        if state.engine_log.is_file():
            state.engine_log.unlink()
        worker_argv = [sys.executable, str(Path(__file__).resolve()), "--worker"]
        for tok in (argv if argv is not None else sys.argv[1:]):
            if tok != "--background":
                worker_argv.append(tok)
        worker_log = (state.work_dir / "worker.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(
            worker_argv,
            stdin=subprocess.DEVNULL,
            stdout=worker_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        state.save(
            status="running",
            stage="worker_spawned",
            worker_pid=proc.pid,
            engine=args.engine,
            model=args.model,
            num_ctx=args.ctx,
            temperature=args.temperature,
            auth_enabled=bool(args.api_key),
            api_key_preview=mask_secret(args.api_key),
        )
        print(f"LLM_WORKER_STARTED pid={proc.pid}", flush=True)
        return 0

    return _run_deploy_worker(args, state)


if __name__ == "__main__":
    sys.exit(main())
