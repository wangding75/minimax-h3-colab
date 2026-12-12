# -*- coding: utf-8 -*-
"""Fixed local reverse proxy for Colab ComfyUI + OpenAI Image API (zero domain / zero VPS).

Bind once on localhost / host.docker.internal (default 0.0.0.0:8189) so DramaClaw's
ComfyUI video channel AND Advanced Custom image channel ALWAYS point to:
    http://host.docker.internal:8189

Whenever Colab restarts and gets a new trycloudflare.com URL, hot-switch with one command:
    python tools/local_proxy.py set https://new-xxx.trycloudflare.com

Auth injection:
    When `api_key` is configured, this proxy automatically injects BOTH
    `Authorization: Bearer <api_key>` and `X-API-Key: <api_key>` on every upstream
    request (including /prompt, /v1/images/*, /view, and /ws), so Colab can keep
    100% full-site authentication enabled without breaking DramaClaw video downloads.
"""
from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / ".local_proxy.json"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8189
DEFAULT_TIMEOUT_SECONDS = 660.0

HOP_BY_HOP_HEADERS = frozenset(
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
        "content-length",
        "accept-encoding",
    }
)

RESP_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-encoding",
        "content-length",
    }
)


def mask_secret(value: str) -> str:
    clean = str(value or "").strip()
    if not clean:
        return ""
    if len(clean) <= 8:
        return "*" * len(clean)
    return f"{clean[:4]}...{clean[-4:]}"


def normalize_upstream_url(url: str) -> str:
    clean = str(url or "").strip().rstrip("/")
    if not clean:
        return ""
    parsed = urllib.parse.urlsplit(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid upstream URL (must be http:// or https://): {clean}")
    return clean


def is_loopback_ip(remote: str | None) -> bool:
    if not remote:
        return False
    try:
        return ipaddress.ip_address(remote).is_loopback
    except ValueError:
        return False


def is_private_or_loopback_ip(remote: str | None) -> bool:
    if not remote:
        return False
    try:
        ip = ipaddress.ip_address(remote)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, str]:
    default_http_proxy = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or ""
    ).strip()
    cfg = {
        "upstream_url": "",
        "api_key": "",
        "http_proxy": default_http_proxy,
    }
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if raw.get("upstream_url"):
                    cfg["upstream_url"] = normalize_upstream_url(raw["upstream_url"])
                if "api_key" in raw and raw["api_key"] is not None:
                    cfg["api_key"] = str(raw["api_key"]).strip()
                if "http_proxy" in raw and raw["http_proxy"] is not None:
                    cfg["http_proxy"] = str(raw["http_proxy"]).strip()
        except Exception as exc:
            print(f"[local_proxy] warning: failed reading {path}: {exc}", file=sys.stderr)
    return cfg


def save_config(cfg: dict[str, str], path: Path = DEFAULT_CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "upstream_url": cfg.get("upstream_url", ""),
        "api_key": cfg.get("api_key", ""),
        "http_proxy": cfg.get("http_proxy", ""),
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def create_proxy_app(
    initial_config: dict[str, str],
    *,
    config_path: Path | None = DEFAULT_CONFIG_PATH,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> Any:
    import aiohttp
    from aiohttp import web

    state = {
        "upstream_url": normalize_upstream_url(initial_config.get("upstream_url", ""))
        if initial_config.get("upstream_url")
        else "",
        "api_key": str(initial_config.get("api_key") or "").strip(),
        "http_proxy": str(initial_config.get("http_proxy") or "").strip(),
    }

    def _public_status() -> dict[str, Any]:
        return {
            "ok": True,
            "upstream_url": state["upstream_url"],
            "api_key_configured": bool(state["api_key"]),
            "api_key_preview": mask_secret(state["api_key"]),
            "http_proxy": state["http_proxy"],
        }

    def _build_upstream_headers(req_headers: Any) -> dict[str, str]:
        out: dict[str, str] = {}
        for k, v in req_headers.items():
            lk = k.lower()
            if lk in HOP_BY_HOP_HEADERS:
                continue
            if state["api_key"] and lk in ("authorization", "x-api-key"):
                continue
            out[k] = v
        if state["api_key"]:
            out["Authorization"] = f"Bearer {state['api_key']}"
            out["X-API-Key"] = state["api_key"]
        return out

    async def _admin_status(req: web.Request) -> web.Response:
        if not is_loopback_ip(req.remote):
            return web.json_response({"error": "admin endpoint is loopback-only"}, status=403)
        return web.json_response(_public_status())

    async def _admin_update(req: web.Request) -> web.Response:
        if not is_loopback_ip(req.remote):
            return web.json_response({"error": "admin endpoint is loopback-only"}, status=403)
        try:
            body = await req.json()
            if not isinstance(body, dict):
                raise ValueError("JSON object required")
            if "upstream_url" in body:
                state["upstream_url"] = (
                    normalize_upstream_url(body["upstream_url"])
                    if str(body["upstream_url"] or "").strip()
                    else ""
                )
            if "api_key" in body and body["api_key"] is not None:
                state["api_key"] = str(body["api_key"]).strip()
            if "http_proxy" in body and body["http_proxy"] is not None:
                state["http_proxy"] = str(body["http_proxy"]).strip()
            if config_path is not None:
                save_config(state, config_path)
            return web.json_response(_public_status())
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    client_session_key = web.AppKey("client_session", aiohttp.ClientSession)

    async def _proxy_ws(req: web.Request, target_url: str, headers: dict[str, str]) -> web.WebSocketResponse:
        ws_server = web.WebSocketResponse()
        await ws_server.prepare(req)
        ws_target = target_url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        proxy_arg = state["http_proxy"] or None
        session: aiohttp.ClientSession = req.app[client_session_key]
        try:
            async with session.ws_connect(ws_target, headers=headers, proxy=proxy_arg) as ws_client:
                async def _client_to_upstream() -> None:
                    async for msg in ws_server:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            await ws_client.send_str(msg.data)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            await ws_client.send_bytes(msg.data)
                        elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                            await ws_client.close()
                            break

                async def _upstream_to_client() -> None:
                    async for msg in ws_client:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            await ws_server.send_str(msg.data)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            await ws_server.send_bytes(msg.data)
                        elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                            await ws_server.close()
                            break

                t1 = asyncio.create_task(_client_to_upstream())
                t2 = asyncio.create_task(_upstream_to_client())
                done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                for task in done:
                    task.exception() if not task.cancelled() else None
        except Exception as exc:
            if not ws_server.closed:
                await ws_server.close(code=1011, message=str(exc).encode("utf-8")[:120])
        return ws_server

    async def _proxy_all(req: web.Request) -> web.StreamResponse:
        if not is_private_or_loopback_ip(req.remote):
            return web.json_response({"error": "forbidden remote peer"}, status=403)
        upstream = state["upstream_url"]
        if not upstream:
            return web.json_response(
                {
                    "error": {
                        "message": "Local proxy upstream_url is not set. Run: python tools/local_proxy.py set <colab_url>",
                        "type": "server_error",
                        "code": "upstream_not_configured",
                    }
                },
                status=503,
            )

        target_url = f"{upstream}{req.raw_path}"
        headers = _build_upstream_headers(req.headers)

        if req.headers.get("Upgrade", "").lower() == "websocket":
            return await _proxy_ws(req, target_url, headers)

        proxy_arg = state["http_proxy"] or None
        session: aiohttp.ClientSession = req.app[client_session_key]
        body_bytes = await req.read() if req.can_read_body else None

        try:
            async with session.request(
                req.method,
                target_url,
                headers=headers,
                data=body_bytes,
                proxy=proxy_arg,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=timeout_seconds),
            ) as upstream_resp:
                resp = web.StreamResponse(status=upstream_resp.status)
                for k, v in upstream_resp.headers.items():
                    if k.lower() in RESP_HOP_BY_HOP_HEADERS:
                        continue
                    resp.headers.add(k, v)
                await resp.prepare(req)
                async for chunk in upstream_resp.content.iter_chunked(65536):
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
        except Exception as exc:
            return web.json_response(
                {
                    "error": {
                        "message": f"Upstream proxy error ({upstream}): {exc}",
                        "type": "server_error",
                        "code": "upstream_proxy_error",
                    }
                },
                status=502,
            )

    async def _on_startup(app: web.Application) -> None:
        connector = aiohttp.TCPConnector(limit=64)
        app[client_session_key] = aiohttp.ClientSession(connector=connector, trust_env=False)

    async def _on_cleanup(app: web.Application) -> None:
        session = app.get(client_session_key)
        if session is not None:
            await session.close()

    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    app.router.add_get("/_proxy/status", _admin_status)
    app.router.add_post("/_proxy/config", _admin_update)
    app.router.add_route("*", "/{tail:.*}", _proxy_all)
    return app


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 10) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def cmd_serve(args: argparse.Namespace) -> None:
    from aiohttp import web

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    if args.upstream is not None:
        cfg["upstream_url"] = normalize_upstream_url(args.upstream) if args.upstream else ""
    if args.api_key is not None:
        cfg["api_key"] = args.api_key.strip()
    if args.http_proxy is not None:
        cfg["http_proxy"] = args.http_proxy.strip()
    save_config(cfg, cfg_path)

    print(f"[local_proxy] Listening on http://{args.host}:{args.port}", flush=True)
    print(f"[local_proxy] DramaClaw Base URL: http://host.docker.internal:{args.port}", flush=True)
    print(f"[local_proxy] Upstream URL:       {cfg['upstream_url'] or '(not set yet)'}", flush=True)
    print(
        f"[local_proxy] Auth injection:     {mask_secret(cfg['api_key']) or '(disabled)'}",
        flush=True,
    )
    print(f"[local_proxy] Outbound proxy:     {cfg['http_proxy'] or '(direct)'}", flush=True)
    app = create_proxy_app(cfg, config_path=cfg_path)
    web.run_app(app, host=args.host, port=args.port, print=None)


def cmd_set(args: argparse.Namespace) -> None:
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    new_url = normalize_upstream_url(args.upstream_url)
    payload: dict[str, Any] = {"upstream_url": new_url}
    cfg["upstream_url"] = new_url
    if args.api_key is not None:
        cfg["api_key"] = args.api_key.strip()
        payload["api_key"] = cfg["api_key"]
    if args.http_proxy is not None:
        cfg["http_proxy"] = args.http_proxy.strip()
        payload["http_proxy"] = cfg["http_proxy"]
    save_config(cfg, cfg_path)

    admin_url = f"http://127.0.0.1:{args.port}/_proxy/config"
    try:
        _, updated = _http_json(admin_url, payload, timeout=5)
        print("[local_proxy] Hot-updated running proxy:", json.dumps(updated, ensure_ascii=False))
    except Exception as exc:
        print(f"[local_proxy] Saved config to {cfg_path} (proxy not running on :{args.port}: {exc})")
        return

    if not args.no_check:
        try:
            _, health = _http_json(f"http://127.0.0.1:{args.port}/v1/h3-image/health", timeout=15)
            print(
                "[local_proxy] Live check OK | ready=",
                health.get("ready"),
                "| site_auth=",
                health.get("site_auth_enabled"),
                "| output_dir=",
                health.get("output_dir"),
            )
        except Exception as exc:
            print(f"[local_proxy] Warning: health check via proxy failed: {exc}", file=sys.stderr)
            sys.exit(1)


def cmd_status(args: argparse.Namespace) -> None:
    try:
        _, st = _http_json(f"http://127.0.0.1:{args.port}/_proxy/status", timeout=5)
        print(json.dumps(st, ensure_ascii=False, indent=2))
    except Exception as exc:
        print(f"[local_proxy] Proxy not reachable on 127.0.0.1:{args.port}: {exc}", file=sys.stderr)
        sys.exit(1)
    if st.get("upstream_url"):
        try:
            _, health = _http_json(f"http://127.0.0.1:{args.port}/v1/h3-image/health", timeout=15)
            print("=== Upstream /v1/h3-image/health ===")
            print(json.dumps(health, ensure_ascii=False, indent=2))
        except Exception as exc:
            print(f"[local_proxy] Upstream health check failed: {exc}", file=sys.stderr)
            sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed local reverse proxy for Colab H3 ComfyUI + OpenAI Image API")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to local proxy config JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the local reverse proxy server")
    p_serve.add_argument("--host", default=DEFAULT_HOST)
    p_serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_serve.add_argument("--upstream", default=None, help="Initial Colab URL")
    p_serve.add_argument("--api-key", default=None, help="H3_API_KEY to inject on upstream requests")
    p_serve.add_argument("--http-proxy", default=None, help="Outbound HTTP proxy (e.g. http://127.0.0.1:33210, '' for direct)")
    p_serve.set_defaults(func=cmd_serve)

    p_set = sub.add_parser("set", help="Hot-switch upstream Colab URL (and optional API key)")
    p_set.add_argument("upstream_url", help="New https://xxxx.trycloudflare.com or custom domain URL")
    p_set.add_argument("--api-key", default=None, help="Update H3_API_KEY")
    p_set.add_argument("--http-proxy", default=None, help="Update outbound HTTP proxy")
    p_set.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_set.add_argument("--no-check", action="store_true", help="Skip live health check after updating")
    p_set.set_defaults(func=cmd_set)

    p_st = sub.add_parser("status", help="Inspect running proxy config and upstream health")
    p_st.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_st.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
