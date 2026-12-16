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
import base64
import io
import ipaddress
import json
import mimetypes
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / ".local_proxy.json"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8189
DEFAULT_TIMEOUT_SECONDS = 660.0
DEFAULT_REF_MAX_EDGE = 1024
DEFAULT_LOCAL_INLINE_HOSTS = frozenset({"127.0.0.1", "localhost", "host.docker.internal", "api"})
BARE_IMAGE_REF_RE = re.compile(r"(?<!@)\bImage\s+([1-9]\d?)\b")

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


def get_local_inline_hosts() -> set[str]:
    hosts = set(DEFAULT_LOCAL_INLINE_HOSTS)
    extra = os.environ.get("H3_LOCAL_INLINE_HOSTS", "")
    for item in extra.split(","):
        cleaned = item.strip().lower()
        if cleaned:
            hosts.add(cleaned)
    return hosts


def resolve_relay_dir(configured_dir: str | Path | None = None) -> Path | None:
    raw = str(configured_dir or "").strip() or os.environ.get("H3_LOCAL_RELAY_DIR", "").strip()
    if not raw:
        return None
    return Path(raw).resolve()


def resolve_relay_file(base_dir: Path, rel_path: str) -> Path:
    rel = str(rel_path or "").lstrip("/")
    if not rel or "\\" in rel or ".." in Path(rel).parts:
        raise ValueError("invalid relay path")
    target = (base_dir / rel).resolve()
    try:
        target.relative_to(base_dir)
    except ValueError as exc:
        raise PermissionError("forbidden path") from exc
    return target


def shrink_ref_image(
    img_bytes: bytes,
    ctype: str,
    *,
    max_edge: int | None = None,
) -> tuple[bytes, str]:
    """Downscale oversized local reference images to <=max_edge JPEG to avoid tunnel timeouts."""
    if max_edge is None:
        raw_edge = os.environ.get("H3_REF_MAX_EDGE", str(DEFAULT_REF_MAX_EDGE)).strip()
        try:
            max_edge = int(raw_edge) if raw_edge else DEFAULT_REF_MAX_EDGE
        except ValueError:
            max_edge = DEFAULT_REF_MAX_EDGE
    if max_edge <= 0 or not img_bytes:
        return img_bytes, ctype
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(img_bytes)) as opened:
            im = ImageOps.exif_transpose(opened)
            w, h = im.size
            if max(w, h) <= max_edge and ctype == "image/jpeg" and len(img_bytes) <= 450_000:
                return img_bytes, ctype
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                resampling = getattr(Image, "Resampling", Image).LANCZOS
                im = im.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    resampling,
                )
            has_alpha = im.mode in ("RGBA", "LA") or (
                im.mode == "P" and "transparency" in im.info
            )
            if has_alpha:
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90, optimize=True)
            return buf.getvalue(), "image/jpeg"
    except Exception:
        return img_bytes, ctype


def normalize_bare_image_refs(prompt: str, ref_count: int) -> str:
    """Convert bare `Image N` mentions to `<Picture N>` when native tags are absent."""
    if not prompt or ref_count <= 0 or "<Picture " in prompt:
        return prompt

    def _repl(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        return f"<Picture {idx}>" if 1 <= idx <= ref_count else match.group(0)

    return BARE_IMAGE_REF_RE.sub(_repl, prompt)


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
        "relay_dir": os.environ.get("H3_LOCAL_RELAY_DIR", "").strip(),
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
                if "relay_dir" in raw and raw["relay_dir"] is not None:
                    cfg["relay_dir"] = str(raw["relay_dir"]).strip()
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
    if str(cfg.get("relay_dir") or "").strip():
        data["relay_dir"] = str(cfg["relay_dir"]).strip()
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
        "relay_dir": str(initial_config.get("relay_dir") or "").strip(),
    }

    def _public_status() -> dict[str, Any]:
        return {
            "ok": True,
            "upstream_url": state["upstream_url"],
            "api_key_configured": bool(state["api_key"]),
            "api_key_preview": mask_secret(state["api_key"]),
            "http_proxy": state["http_proxy"],
            "relay_enabled": resolve_relay_dir(state["relay_dir"]) is not None,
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

    async def _serve_local_relay(req: web.Request) -> web.StreamResponse:
        if not is_private_or_loopback_ip(req.remote):
            return web.json_response({"error": "forbidden remote peer"}, status=403)
        base_dir = resolve_relay_dir(state["relay_dir"])
        if base_dir is None:
            return web.json_response(
                {"error": "local relay dir not configured (set --relay-dir or H3_LOCAL_RELAY_DIR)"},
                status=404,
            )
        try:
            target = resolve_relay_file(base_dir, req.match_info.get("tail", ""))
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except PermissionError as exc:
            return web.json_response({"error": str(exc)}, status=403)
        if not target.is_file():
            return web.json_response({"error": "relay file not found"}, status=404)
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        return web.Response(body=target.read_bytes(), content_type=ctype)

    async def _preprocess_image_edits_json(
        raw_body: bytes, session: aiohttp.ClientSession
    ) -> bytes:
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            return raw_body
        if not isinstance(payload, dict):
            return raw_body

        local_hosts = get_local_inline_hosts()
        relay_base_dir = resolve_relay_dir(state["relay_dir"])

        async def _maybe_inline(val: Any) -> Any:
            if not isinstance(val, str):
                return val
            s = val.strip()
            if not s.startswith(("http://", "https://")):
                return val
            parsed = urllib.parse.urlsplit(s)
            host = (parsed.hostname or "").lower()
            if host not in local_hosts:
                return val
            if relay_base_dir is not None and parsed.path.startswith("/_relay/"):
                rel = urllib.parse.unquote(parsed.path[len("/_relay/") :])
                try:
                    target = resolve_relay_file(relay_base_dir, rel)
                except (ValueError, PermissionError) as exc:
                    raise RuntimeError(f"invalid local relay URL {s}: {exc}") from exc
                if not target.is_file():
                    raise RuntimeError(f"local relay file not found: {parsed.path}")
                ctype = mimetypes.guess_type(str(target))[0] or "image/jpeg"
                raw_b, ctype = shrink_ref_image(target.read_bytes(), ctype)
                b64 = base64.b64encode(raw_b).decode("ascii")
                return f"data:{ctype};base64,{b64}"

            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            local_fetch = urllib.parse.urlunsplit(
                (parsed.scheme, f"127.0.0.1:{port}", parsed.path, parsed.query, "")
            )
            async with session.get(
                local_fetch, proxy=None, timeout=aiohttp.ClientTimeout(total=30)
            ) as r:
                if r.status != 200:
                    raise RuntimeError(f"local image fetch {local_fetch} returned HTTP {r.status}")
                img_bytes = await r.read()
                ctype = (r.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if not ctype.startswith("image/"):
                    ctype = mimetypes.guess_type(parsed.path)[0] or "image/jpeg"
                img_bytes, ctype = shrink_ref_image(img_bytes, ctype)
                b64 = base64.b64encode(img_bytes).decode("ascii")
                return f"data:{ctype};base64,{b64}"

        changed = False
        img_count = 0

        async def _transform_item(item: Any) -> Any:
            nonlocal changed, img_count
            if isinstance(item, str):
                if item.strip():
                    img_count += 1
                new_item = await _maybe_inline(item)
                if new_item != item:
                    changed = True
                return new_item
            if isinstance(item, dict):
                out = item
                if isinstance(item.get("image_url"), str):
                    if item["image_url"].strip():
                        img_count += 1
                    new_u = await _maybe_inline(item["image_url"])
                    if new_u != item["image_url"]:
                        out = dict(out)
                        out["image_url"] = new_u
                        changed = True
                elif isinstance(item.get("image_url"), dict) and isinstance(
                    item["image_url"].get("url"), str
                ):
                    orig_u = item["image_url"]["url"]
                    if orig_u.strip():
                        img_count += 1
                    new_u = await _maybe_inline(orig_u)
                    if new_u != orig_u:
                        out = dict(out)
                        nested = dict(item["image_url"])
                        nested["url"] = new_u
                        out["image_url"] = nested
                        changed = True
                elif isinstance(item.get("url"), str):
                    if item["url"].strip():
                        img_count += 1
                    new_u = await _maybe_inline(item["url"])
                    if new_u != item["url"]:
                        out = dict(out)
                        out["url"] = new_u
                        changed = True
                elif isinstance(item.get("b64_json"), str) and item["b64_json"].strip():
                    img_count += 1
                return out
            return item

        for key in ("image", "images", "image_urls", "reference_images"):
            if key not in payload or payload[key] is None:
                continue
            raw_val = payload[key]
            if isinstance(raw_val, list):
                new_list = [await _transform_item(item) for item in raw_val]
                payload[key] = new_list
            else:
                payload[key] = await _transform_item(raw_val)

        prompt_val = payload.get("prompt")
        if img_count >= 1 and isinstance(prompt_val, str):
            new_prompt = normalize_bare_image_refs(prompt_val, img_count)
            if new_prompt != prompt_val:
                payload["prompt"] = new_prompt
                changed = True

        return json.dumps(payload, ensure_ascii=False).encode("utf-8") if changed else raw_body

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

        if (
            body_bytes
            and req.method.upper() == "POST"
            and req.path.rstrip("/").endswith("/images/edits")
            and "application/json" in req.headers.get("Content-Type", "").lower()
        ):
            try:
                body_bytes = await _preprocess_image_edits_json(body_bytes, session)
            except Exception as exc:
                return web.json_response(
                    {
                        "error": {
                            "message": f"Failed to inline local reference image: {exc}",
                            "type": "server_error",
                            "code": "local_image_inline_error",
                        }
                    },
                    status=502,
                )

        prepared = False
        try:
            # Do not cap total streaming wall-clock time (long 400K-768K cold prefills + deep reasoning
            # can legitimately exceed 660s); rely on connect + per-chunk sock_read timeouts instead.
            req_timeout = aiohttp.ClientTimeout(
                total=None,
                sock_connect=30.0,
                sock_read=max(300.0, float(timeout_seconds)),
            )
            async with session.request(
                req.method,
                target_url,
                headers=headers,
                data=body_bytes,
                proxy=proxy_arg,
                allow_redirects=False,
                timeout=req_timeout,
            ) as upstream_resp:
                resp = web.StreamResponse(status=upstream_resp.status)
                for k, v in upstream_resp.headers.items():
                    if k.lower() in RESP_HOP_BY_HOP_HEADERS:
                        continue
                    resp.headers.add(k, v)
                await resp.prepare(req)
                prepared = True
                async for chunk in upstream_resp.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
        except Exception as exc:
            if prepared:
                # Headers already flushed to client; never return a second HTTP 502 response on the same stream.
                print(f"[local_proxy] Mid-stream upstream error ({upstream}): {exc}", file=sys.stderr, flush=True)
                try:
                    await resp.write_eof()
                except Exception:
                    pass
                return resp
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
    app.router.add_get("/_relay/{tail:.*}", _serve_local_relay)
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
    if args.relay_dir is not None:
        cfg["relay_dir"] = args.relay_dir.strip()
    save_config(cfg, cfg_path)

    print(f"[local_proxy] Listening on http://{args.host}:{args.port}", flush=True)
    print(f"[local_proxy] DramaClaw Base URL: http://host.docker.internal:{args.port}", flush=True)
    print(f"[local_proxy] Upstream URL:       {cfg['upstream_url'] or '(not set yet)'}", flush=True)
    print(
        f"[local_proxy] Auth injection:     {mask_secret(cfg['api_key']) or '(disabled)'}",
        flush=True,
    )
    print(f"[local_proxy] Outbound proxy:     {cfg['http_proxy'] or '(direct)'}", flush=True)
    print(f"[local_proxy] Local relay dir:    {cfg.get('relay_dir') or '(disabled)'}", flush=True)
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
        except Exception as img_exc:
            try:
                _, models = _http_json(f"http://127.0.0.1:{args.port}/v1/models", timeout=15)
                ids = [m.get("id") for m in (models.get("data") or []) if isinstance(m, dict) and m.get("id")]
                print("[local_proxy] Live LLM check OK | /v1/models =", ", ".join(ids) or "(empty)")
            except Exception as llm_exc:
                print(
                    f"[local_proxy] Warning: health check via proxy failed (h3-image: {img_exc}; llm: {llm_exc})",
                    file=sys.stderr,
                )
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
        except Exception as img_exc:
            try:
                _, models = _http_json(f"http://127.0.0.1:{args.port}/v1/models", timeout=15)
                print("=== Upstream /v1/models ===")
                print(json.dumps(models, ensure_ascii=False, indent=2))
            except Exception as llm_exc:
                print(
                    f"[local_proxy] Upstream health check failed (h3-image: {img_exc}; llm: {llm_exc})",
                    file=sys.stderr,
                )
                sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed local reverse proxy for Colab H3 ComfyUI + OpenAI Image API")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to local proxy config JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the local reverse proxy server")
    p_serve.add_argument("--config", default=argparse.SUPPRESS, help="Path to local proxy config JSON")
    p_serve.add_argument("--host", default=DEFAULT_HOST)
    p_serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_serve.add_argument("--upstream", default=None, help="Initial Colab URL")
    p_serve.add_argument("--api-key", default=None, help="H3_API_KEY to inject on upstream requests")
    p_serve.add_argument("--http-proxy", default=None, help="Outbound HTTP proxy (e.g. http://127.0.0.1:33210, '' for direct)")
    p_serve.add_argument(
        "--relay-dir",
        default=None,
        help="Optional local directory served at /_relay/ for private-network clients (disabled by default; env: H3_LOCAL_RELAY_DIR)",
    )
    p_serve.set_defaults(func=cmd_serve)

    p_set = sub.add_parser("set", help="Hot-switch upstream Colab URL (and optional API key)")
    p_set.add_argument("upstream_url", help="New https://xxxx.trycloudflare.com or custom domain URL")
    p_set.add_argument("--config", default=argparse.SUPPRESS, help="Path to local proxy config JSON")
    p_set.add_argument("--api-key", default=None, help="Update H3_API_KEY")
    p_set.add_argument("--http-proxy", default=None, help="Update outbound HTTP proxy")
    p_set.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_set.add_argument("--no-check", action="store_true", help="Skip live health check after updating")
    p_set.set_defaults(func=cmd_set)

    p_st = sub.add_parser("status", help="Inspect running proxy config and upstream health")
    p_st.add_argument("--config", default=argparse.SUPPRESS, help="Path to local proxy config JSON")
    p_st.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_st.set_defaults(func=cmd_status)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
