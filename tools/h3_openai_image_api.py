# -*- coding: utf-8 -*-
"""ComfyUI custom node that adds:
  1. Full-site authentication middleware (when H3_API_KEY / H3_IMAGE_API_KEY is set),
     protecting ComfyUI UI/API (/prompt, /upload, /history, /view, /ws, ...) as well as /v1/*.
  2. OpenAI-compatible image endpoints on ComfyUI's own port (8188):
     GET  /v1/models
     GET  /v1/h3-image/health
     POST /v1/images/generations
     POST /v1/images/edits

Backed by P-H3-Image (PrunaAI LoRA + text encoder + VAE on top of the MiniMax H3 PRISM UNet).
Supports both JSON (including DramaClaw DC-Media `image: [URL]`, `images: [{image_url}]`,
`image_urls: [...]`, and base64 data URLs) and multipart/form-data (`image` / `image[]`).
"""
from __future__ import annotations

import asyncio
import base64
import hmac
import io
import json
import os
import random
import re
import subprocess
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

DEFAULT_UNET = "Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors"
DEFAULT_LORA = "p-h3-image_lora_bf16.safetensors"
DEFAULT_CLIP = "p-h3-image_text_encoder_int8_convrot.safetensors"
DEFAULT_VAE = "p-h3-image_vae_int8_convrot.safetensors"
DEFAULT_SIGMAS = (
    "1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0"
)
DEFAULT_FILENAME_PREFIX = "h3_api/img"
DEFAULT_MODELS = ("p-h3-image", "minimax-h3-image")
MAX_REF_IMAGES = 8
MAX_BATCH_N = 4
MAX_LONG_SIDE = 2720
MIN_SIDE = 256
MAX_DOWNLOAD_BYTES = 30 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 600.0

IMAGE_SIZES = {
    "1K": 1024,
    "1.3K": 1344,
    "1.6K": 1664,
    "2K": 2048,
    "2.7K": 2720,
    "4K": 2720,
}

ASPECTS = {
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
    "21:9": (21, 9),
    "9:21": (9, 21),
}

MENTION_RE = re.compile(r"@(?:圖片|图片|Image)\s?(\d+)", re.IGNORECASE)
BARE_IMAGE_REF_RE = re.compile(r"(?<!@)\bImage\s+([1-9]\d?)\b")
SIZE_RE = re.compile(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$")
RATIO_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)\s*$")
DATA_URL_RE = re.compile(r"^data:([^;,]+)?;base64,(.+)$", re.IGNORECASE | re.DOTALL)


def round32(value: float) -> int:
    return max(MIN_SIDE, int(round(value / 32.0)) * 32)


def clamp_dimensions(width: int, height: int, max_long_side: int = MAX_LONG_SIDE) -> tuple[int, int]:
    w = max(MIN_SIDE, int(width))
    h = max(MIN_SIDE, int(height))
    long_side = max(w, h)
    if long_side > max_long_side:
        scale = max_long_side / float(long_side)
        w = int(round(w * scale))
        h = int(round(h * scale))
    return round32(w), round32(h)


def parse_ratio(ratio_str: str | None) -> tuple[float, float] | None:
    if not ratio_str:
        return None
    clean = str(ratio_str).strip()
    if clean in ASPECTS:
        a, b = ASPECTS[clean]
        return float(a), float(b)
    match = RATIO_RE.match(clean)
    if not match:
        return None
    a, b = float(match.group(1)), float(match.group(2))
    if a <= 0 or b <= 0:
        return None
    return a, b


def resolve_dimensions(
    *,
    width: Any = None,
    height: Any = None,
    size: Any = None,
    ratio: Any = None,
    resolution: Any = None,
    ref_sizes: list[tuple[int, int]] | None = None,
    default_resolution: str = "2K",
) -> tuple[int, int]:
    """Resolve P-H3-Image output width/height aligned to 32px."""
    if width not in (None, "") and height not in (None, ""):
        try:
            w, h = int(float(width)), int(float(height))
            if w > 0 and h > 0:
                return clamp_dimensions(w, h)
        except (TypeError, ValueError):
            pass

    size_str = str(size or "").strip()
    if size_str:
        m = SIZE_RE.match(size_str)
        if m:
            return clamp_dimensions(int(m.group(1)), int(m.group(2)))

    res_key = str(resolution or "").strip().upper()
    if not res_key and size_str.upper() in IMAGE_SIZES:
        res_key = size_str.upper()
    if not res_key:
        res_key = default_resolution.upper()
    long_side = IMAGE_SIZES.get(res_key, IMAGE_SIZES["2K"])

    ratio_str = str(ratio or "").strip()
    if ratio_str.lower() in ("", "auto", "adaptive"):
        if ref_sizes and ref_sizes[0][0] > 0 and ref_sizes[0][1] > 0:
            a, b = float(ref_sizes[0][0]), float(ref_sizes[0][1])
        else:
            a, b = 1.0, 1.0
    else:
        parsed = parse_ratio(ratio_str)
        a, b = parsed if parsed else (1.0, 1.0)

    if a >= b:
        w, h = long_side, long_side * (b / a)
    else:
        w, h = long_side * (a / b), long_side
    return clamp_dimensions(int(round(w)), int(round(h)))


def normalize_prompt(prompt: str, ref_count: int) -> str:
    """Convert @图片N / @圖片N / @ImageN (and bare Image N when <Picture N> is absent) to <Picture N>."""
    text = str(prompt or "").strip()
    if not text or ref_count <= 0:
        return text

    had_native_tags = "<Picture " in text

    def _repl(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= ref_count:
            return f"<Picture {idx}>"
        return match.group(0)

    text = MENTION_RE.sub(_repl, text)
    if not had_native_tags:
        text = BARE_IMAGE_REF_RE.sub(_repl, text)
    return text


def pick_seed(raw_seed: Any, rng: random.Random | None = None) -> int:
    if raw_seed not in (None, "", -1, "-1"):
        try:
            val = int(raw_seed)
            if val >= 0:
                return val
        except (TypeError, ValueError):
            pass
    return (rng or random).randint(0, 2**48)


def get_weight_config() -> dict[str, str]:
    return {
        "unet": os.environ.get("H3_IMAGE_UNET", DEFAULT_UNET).strip() or DEFAULT_UNET,
        "lora": os.environ.get("H3_IMAGE_LORA", DEFAULT_LORA).strip() or DEFAULT_LORA,
        "clip": os.environ.get("H3_IMAGE_CLIP", DEFAULT_CLIP).strip() or DEFAULT_CLIP,
        "vae": os.environ.get("H3_IMAGE_VAE", DEFAULT_VAE).strip() or DEFAULT_VAE,
        "sigmas": os.environ.get("H3_IMAGE_SIGMAS", DEFAULT_SIGMAS).strip() or DEFAULT_SIGMAS,
        "filename_prefix": (
            os.environ.get("H3_IMAGE_PREFIX", DEFAULT_FILENAME_PREFIX).strip()
            or DEFAULT_FILENAME_PREFIX
        ),
    }


def check_required_weights(models_dir: Path, weights: dict[str, str] | None = None) -> dict[str, Any]:
    cfg = weights or get_weight_config()
    expected = {
        "unet": models_dir / "diffusion_models" / cfg["unet"],
        "lora": models_dir / "loras" / cfg["lora"],
        "clip": models_dir / "text_encoders" / cfg["clip"],
        "vae": models_dir / "vae" / cfg["vae"],
    }
    present = {}
    missing = []
    for role, path in expected.items():
        exists = path.is_file()
        present[role] = {
            "file": path.name,
            "path": str(path),
            "exists": exists,
            "size_gib": round(path.stat().st_size / (2**30), 2) if exists else 0.0,
        }
        if not exists:
            missing.append(f"{path.parent.name}/{path.name}")
    return {"ready": len(missing) == 0, "missing": missing, "weights": present}


def build_ph3_workflow(
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    ref_filenames: list[str] | None = None,
    weights: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the ComfyUI API-format graph for P-H3-Image T2I or multi-ref editing."""
    cfg = weights or get_weight_config()
    refs = list(ref_filenames or [])
    if len(refs) > MAX_REF_IMAGES:
        raise ValueError(f"P-H3-Image supports at most {MAX_REF_IMAGES} reference images")

    enc_inputs: dict[str, Any] = {
        "clip": ["il", 0],
        "vae": ["iv", 0],
        "prompt": prompt,
        "width": int(width),
        "height": int(height),
    }

    graph: dict[str, Any] = {
        "iu": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": cfg["unet"], "weight_dtype": "default"},
        },
        "ilo": {
            "class_type": "LoraLoaderBypassModelOnly",
            "inputs": {
                "model": ["iu", 0],
                "lora_name": cfg["lora"],
                "strength_model": 1.0,
            },
        },
        "ish": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {
                "model": ["ilo", 0],
                "shift_video": 1.0,
                "shift_audio": 1.0,
            },
        },
        "il": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": cfg["clip"],
                "type": "minimax",
                "device": "default",
            },
        },
        "iv": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": cfg["vae"]},
        },
        "ienc": {
            "class_type": "PH3ImageConditioning",
            "inputs": enc_inputs,
        },
        "ig": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["ish", 0], "conditioning": ["ienc", 0]},
        },
        "in": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": int(seed)},
        },
        "is": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "euler"},
        },
        "im": {
            "class_type": "ManualSigmas",
            "inputs": {"sigmas": cfg["sigmas"]},
        },
        "isamp": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["in", 0],
                "guider": ["ig", 0],
                "sampler": ["is", 0],
                "sigmas": ["im", 0],
                "latent_image": ["ienc", 1],
            },
        },
        "id": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["isamp", 0], "vae": ["iv", 0]},
        },
        "isave": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["id", 0],
                "filename_prefix": cfg["filename_prefix"],
            },
        },
    }

    for idx, filename in enumerate(refs, start=1):
        node_id = f"ir{idx}"
        graph[node_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": filename},
        }
        enc_inputs[f"images.image_{idx}"] = [node_id, 0]

    return graph


def extract_json_image_refs(payload: dict[str, Any]) -> list[str]:
    """Extract reference image URLs or data URLs from DramaClaw / OpenAI JSON payloads."""
    refs: list[str] = []

    def _add(item: Any) -> None:
        if isinstance(item, str):
            val = item.strip()
            if val:
                refs.append(val)
        elif isinstance(item, dict):
            val = item.get("image_url") or item.get("url") or item.get("b64_json")
            if isinstance(val, dict):
                val = val.get("url")
            if isinstance(val, str) and val.strip():
                s = val.strip()
                if "b64_json" in item and not s.startswith(("http://", "https://", "data:")):
                    s = f"data:image/png;base64,{s}"
                refs.append(s)

    for key in ("image", "images", "image_urls", "reference_images"):
        raw = payload.get(key)
        if raw is None:
            continue
        if isinstance(raw, list):
            for entry in raw:
                _add(entry)
        else:
            _add(raw)
    return refs


def decode_data_url(value: str) -> bytes | None:
    match = DATA_URL_RE.match(value.strip())
    if not match:
        return None
    return base64.b64decode(match.group(2))


def inspect_and_save_ref_image(data: bytes, input_dir: Path) -> tuple[str, tuple[int, int]]:
    """Save reference image bytes into ComfyUI input_dir as PNG and return (filename, (w, h))."""
    if not data:
        raise ValueError("Reference image is empty")
    input_dir.mkdir(parents=True, exist_ok=True)
    width, height = 0, 0
    out_bytes = data
    ext = "png"
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if img.mode not in ("RGB", "RGBA"):
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            out_bytes = buf.getvalue()
            ext = "png"
    except ImportError:
        pass
    except Exception as exc:
        raise ValueError(f"Invalid reference image bytes: {exc}") from exc

    filename = f"h3api_ref_{uuid.uuid4().hex}.{ext}"
    (input_dir / filename).write_bytes(out_bytes)
    return filename, (width, height)


def get_expected_api_key() -> str:
    return (
        os.environ.get("H3_API_KEY", "").strip()
        or os.environ.get("H3_IMAGE_API_KEY", "").strip()
    )


def allow_public_view_output() -> bool:
    return os.environ.get("H3_ALLOW_PUBLIC_VIEW_OUTPUT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def check_bearer_auth(auth_header: str | None, expected_key: str) -> bool:
    if not expected_key:
        return True
    header = str(auth_header or "").strip()
    if not header.lower().startswith("bearer "):
        return False
    token = header[7:].strip()
    return hmac.compare_digest(token, expected_key)


def check_request_auth(headers: Any, expected_key: str) -> bool:
    """Validate Authorization: Bearer <key> or X-API-Key: <key>."""
    if not expected_key:
        return True
    if check_bearer_auth(headers.get("Authorization"), expected_key):
        return True
    x_api_key = str(headers.get("X-API-Key") or "").strip()
    if x_api_key and hmac.compare_digest(x_api_key, expected_key):
        return True
    return False


def _is_colab_proxy_host(raw_host: str | None) -> bool:
    host_only = str(raw_host or "").split(",", 1)[0].split(":", 1)[0].strip().lower()
    return host_only.endswith(".colab.googleusercontent.com") or host_only.endswith(
        ".googleusercontent.com"
    )


def is_local_or_colab_proxy_request(remote: str | None, headers: Any) -> bool:
    """Return True only for pure loopback calls or Google-authenticated Colab proxy traffic.

    Cloudflare tunnels and external reverse proxies connect from 127.0.0.1 but always attach
    forwarding headers (CF-Ray, CF-Connecting-IP, X-Forwarded-For, etc.), so they return False.
    """
    if os.environ.get("H3_AUTH_REQUIRE_ALL", "").strip().lower() in ("1", "true", "yes"):
        return False
    if headers.get("CF-Ray") or headers.get("CF-Connecting-IP") or headers.get("True-Client-IP"):
        return False
    if remote not in ("127.0.0.1", "::1", None):
        return False
    has_fwd = bool(
        headers.get("X-Forwarded-For")
        or headers.get("X-Forwarded-Host")
        or headers.get("X-Real-IP")
    )
    if not has_fwd:
        return True
    if _is_colab_proxy_host(headers.get("Host")) or _is_colab_proxy_host(
        headers.get("X-Forwarded-Host")
    ):
        return True
    return False


def is_allowed_public_view(method: str, path: str, query: Any) -> bool:
    if not allow_public_view_output():
        return False
    if method.upper() != "GET" or path.rstrip("/") not in ("/view", "/api/view"):
        return False
    view_type = str(query.get("type") or "output").strip().lower()
    filename = str(query.get("filename") or "").strip()
    if view_type != "output" or not filename:
        return False
    if ".." in filename or "/" in filename or "\\" in filename:
        return False
    return True


def create_auth_middleware() -> Any:
    """Create an aiohttp middleware that protects all ComfyUI & /v1/* routes."""
    from aiohttp import web

    @web.middleware
    async def _h3_auth_middleware(req: Any, handler: Any) -> Any:
        expected_key = get_expected_api_key()
        if not expected_key:
            return await handler(req)
        if req.method.upper() == "OPTIONS":
            return await handler(req)
        if is_local_or_colab_proxy_request(req.remote, req.headers):
            return await handler(req)
        if check_request_auth(req.headers, expected_key):
            return await handler(req)
        if is_allowed_public_view(req.method, req.path, req.query):
            return await handler(req)
        return web.json_response(
            openai_error_payload(
                "Unauthorized: missing or invalid API key (use Authorization: Bearer <key> or X-API-Key: <key>)",
                error_type="authentication_error",
                code="invalid_api_key",
            ),
            status=401,
        )

    return _h3_auth_middleware


_GPU_GUARD_STATUS: dict[str, Any] = {
    "waiting": 0,
    "last_wait_seconds": 0.0,
    "total_waits": 0,
    "ollama_unloads": 0,
    "last_gpu_util": None,
}


def is_gpu_guard_enabled() -> bool:
    return os.environ.get("H3_GPU_GUARD_ENABLED", "").strip().lower() in ("1", "true", "yes", "on")


def get_gpu_guard_config() -> dict[str, Any]:
    def _num(name: str, default: float) -> float:
        try:
            return float(os.environ.get(name, str(default)).strip())
        except Exception:
            return default

    return {
        "enabled": is_gpu_guard_enabled(),
        "util_threshold": max(1.0, min(100.0, _num("H3_GPU_UTIL_THRESHOLD", 25.0))),
        "poll_seconds": max(0.05, _num("H3_GPU_GUARD_POLL_SECONDS", 3.0)),
        "max_wait_seconds": max(5.0, _num("H3_GPU_GUARD_MAX_WAIT_SECONDS", 600.0)),
        "unload_ollama": os.environ.get("H3_GPU_GUARD_UNLOAD_OLLAMA", "1").strip().lower()
        not in ("0", "false", "no", "off"),
        "ollama_url": os.environ.get("H3_GPU_GUARD_OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/"),
    }


def query_gpu_stats() -> dict[str, int] | None:
    """Query GPU utilization (%) and VRAM (MiB) via nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 3:
            return None
        return {
            "util_pct": int(round(float(parts[0]))),
            "vram_used_mib": int(round(float(parts[1]))),
            "vram_total_mib": int(round(float(parts[2]))),
        }
    except Exception:
        return None


def unload_ollama_models(ollama_url: str = "http://127.0.0.1:11434") -> int:
    """Unload any models currently held in VRAM by local Ollama so H3 gets full VRAM."""
    base = str(ollama_url or "").strip().rstrip("/")
    if not base:
        return 0
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base}/api/ps", timeout=5) as resp:
            ps_data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return 0
    models = [
        str(m.get("name") or m.get("model") or "").strip()
        for m in (ps_data.get("models") or [])
        if isinstance(m, dict)
    ]
    models = [m for m in models if m]
    if not models:
        return 0
    unloaded = 0
    for name in models:
        try:
            payload = json.dumps({"model": name, "keep_alive": 0, "stream": False}).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=20) as resp:
                resp.read()
            unloaded += 1
        except Exception:
            pass
    return unloaded


def create_gpu_guard_middleware(
    *,
    gpu_probe_fn: Any = None,
    unload_ollama_fn: Any = None,
) -> Any:
    """aiohttp middleware that queues POST /prompt when GPU utilization exceeds threshold,
    and optionally unloads idle local Ollama models to avoid VRAM OOM on shared 80G/96G GPUs.
    """
    from aiohttp import web

    probe = gpu_probe_fn or query_gpu_stats
    unloader = unload_ollama_fn or unload_ollama_models
    gate_lock = asyncio.Lock()

    @web.middleware
    async def _h3_gpu_guard_middleware(req: Any, handler: Any) -> Any:
        cfg = get_gpu_guard_config()
        if not cfg["enabled"]:
            return await handler(req)
        if req.method.upper() != "POST" or req.path.rstrip("/") not in ("/prompt", "/api/prompt"):
            return await handler(req)

        _GPU_GUARD_STATUS["waiting"] += 1
        t_start = time.monotonic()
        try:
            async with gate_lock:
                deadline = t_start + cfg["max_wait_seconds"]
                waited = False
                while True:
                    stats = await asyncio.to_thread(probe)
                    util = int(stats["util_pct"]) if isinstance(stats, dict) and "util_pct" in stats else 0
                    _GPU_GUARD_STATUS["last_gpu_util"] = util
                    if util <= cfg["util_threshold"]:
                        break
                    if time.monotonic() >= deadline:
                        return web.json_response(
                            openai_error_payload(
                                f"GPU utilization ({util}%) stayed above threshold ({cfg['util_threshold']}%) "
                                f"for >{int(cfg['max_wait_seconds'])}s; please retry after LLM finishes.",
                                error_type="server_error",
                                code="gpu_busy_timeout",
                            ),
                            status=503,
                        )
                    if not waited:
                        waited = True
                        _GPU_GUARD_STATUS["total_waits"] += 1
                        print(
                            f"[h3_gpu_guard] GPU busy ({util}% > {cfg['util_threshold']:.0f}%), queueing /prompt ...",
                            flush=True,
                        )
                    await asyncio.sleep(cfg["poll_seconds"])

                if cfg["unload_ollama"] and cfg["ollama_url"]:
                    unloaded = await asyncio.to_thread(unloader, cfg["ollama_url"])
                    if unloaded > 0:
                        _GPU_GUARD_STATUS["ollama_unloads"] += unloaded
                        print(
                            f"[h3_gpu_guard] Unloaded {unloaded} idle Ollama model(s) before H3 generation",
                            flush=True,
                        )
                        await asyncio.sleep(min(2.0, cfg["poll_seconds"]))

                _GPU_GUARD_STATUS["last_wait_seconds"] = round(time.monotonic() - t_start, 2)
                return await handler(req)
        finally:
            _GPU_GUARD_STATUS["waiting"] = max(0, _GPU_GUARD_STATUS["waiting"] - 1)

    return _h3_gpu_guard_middleware


def openai_error_payload(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
) -> dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": code,
        }
    }


def extract_history_error(history_entry: dict[str, Any]) -> str:
    status = history_entry.get("status") or {}
    for msg in status.get("messages") or []:
        if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
            detail = msg[1] if isinstance(msg[1], dict) else {}
            exc_msg = detail.get("exception_message") or str(detail)
            node_type = detail.get("node_type") or ""
            return f"ComfyUI execution error ({node_type}): {exc_msg}".strip()
    return f"ComfyUI prompt failed: {json.dumps(status, ensure_ascii=False)[:500]}"


def extract_saved_image_info(history_entry: dict[str, Any]) -> dict[str, str]:
    outputs = history_entry.get("outputs") or {}
    save_node = outputs.get("isave")
    candidates = []
    if isinstance(save_node, dict):
        candidates.extend(save_node.get("images") or [])
    if not candidates:
        for node_out in outputs.values():
            if isinstance(node_out, dict):
                candidates.extend(node_out.get("images") or [])
    if not candidates:
        raise RuntimeError("ComfyUI finished without producing an image output")
    first = candidates[0]
    return {
        "filename": str(first.get("filename") or ""),
        "subfolder": str(first.get("subfolder") or ""),
        "type": str(first.get("type") or "output"),
    }


def build_public_base_url(headers: Any, scheme: str = "http", host: str = "") -> str:
    proto = str(headers.get("X-Forwarded-Proto") or scheme or "http").split(",")[0].strip()
    req_host = str(headers.get("X-Forwarded-Host") or headers.get("Host") or host or "").split(",")[0].strip()
    if not req_host:
        return ""
    return f"{proto}://{req_host}"


def build_view_url(base_url: str, image_info: dict[str, str]) -> str:
    query = urllib.parse.urlencode(
        {
            "filename": image_info["filename"],
            "subfolder": image_info.get("subfolder", ""),
            "type": image_info.get("type", "output"),
        }
    )
    return f"{base_url.rstrip('/')}/view?{query}"


async def _fetch_url_bytes(session: Any, url: str) -> bytes:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported reference image URL scheme: {parsed.scheme}")
    async with session.get(url, timeout=60) as resp:
        if resp.status != 200:
            body = (await resp.text())[:300]
            raise ValueError(f"Failed to download reference image ({resp.status}): {body}")
        data = await resp.read()
        if len(data) > MAX_DOWNLOAD_BYTES:
            raise ValueError("Reference image exceeds 30 MiB limit")
        return data


async def _run_comfy_prompt(
    session: Any,
    local_comfy_url: str,
    graph: dict[str, Any],
    timeout_seconds: float,
    auth_headers: dict[str, str] | None = None,
) -> dict[str, str]:
    client_id = f"h3api-{uuid.uuid4().hex[:12]}"
    hdrs = dict(auth_headers or {})
    submit_timeout = 30
    if is_gpu_guard_enabled():
        submit_timeout = max(30, int(get_gpu_guard_config()["max_wait_seconds"]) + 30)
    async with session.post(
        f"{local_comfy_url}/prompt",
        json={"prompt": graph, "client_id": client_id},
        headers=hdrs,
        timeout=submit_timeout,
    ) as resp:
        raw_text = await resp.text()
        if resp.status != 200:
            raise RuntimeError(f"ComfyUI rejected prompt ({resp.status}): {raw_text[:800]}")
        data = json.loads(raw_text)
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI returned no prompt_id: {raw_text[:400]}")

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        await asyncio.sleep(0.5)
        async with session.get(
            f"{local_comfy_url}/history/{prompt_id}", headers=hdrs, timeout=20
        ) as resp:
            if resp.status != 200:
                continue
            hist = await resp.json()
            entry = hist.get(prompt_id)
            if not entry:
                continue
            status = entry.get("status") or {}
            status_str = str(status.get("status_str") or "").lower()
            if status_str == "error":
                raise RuntimeError(extract_history_error(entry))
            if status.get("completed") or status_str == "success" or entry.get("outputs"):
                return extract_saved_image_info(entry)
    raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {int(timeout_seconds)}s")


def register_routes(
    routes: Any,
    *,
    models_dir: Path,
    input_dir: Path,
    output_dir_fn: Any,
    local_comfy_url_fn: Any,
    clear_folder_cache_fn: Any = None,
) -> None:
    """Mount OpenAI-compatible image endpoints onto an aiohttp RouteTableDef."""
    import aiohttp
    from aiohttp import web

    def _expected_key() -> str:
        return get_expected_api_key()

    def _auth_failed(req: Any) -> Any | None:
        key = _expected_key()
        if not key:
            return None
        if is_local_or_colab_proxy_request(req.remote, req.headers):
            return None
        if not check_request_auth(req.headers, key):
            return web.json_response(
                openai_error_payload(
                    "Invalid API key",
                    error_type="authentication_error",
                    code="invalid_api_key",
                ),
                status=401,
            )
        return None

    @routes.get("/v1/h3-image/health")
    async def _health(req: Any) -> Any:
        denied = _auth_failed(req)
        if denied is not None:
            return denied
        status = check_required_weights(models_dir)
        status["auth_enabled"] = bool(_expected_key())
        status["site_auth_enabled"] = bool(_expected_key())
        status["allow_public_view_output"] = allow_public_view_output()
        status["output_dir"] = str(output_dir_fn())
        status["models"] = list(DEFAULT_MODELS)
        guard_cfg = get_gpu_guard_config()
        guard_cfg.update(_GPU_GUARD_STATUS)
        status["gpu_guard"] = guard_cfg
        return web.json_response(status, status=200)

    @routes.get("/v1/models")
    async def _list_models(req: Any) -> Any:
        denied = _auth_failed(req)
        if denied is not None:
            return denied
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": model_id,
                        "object": "model",
                        "created": 1735689600,
                        "owned_by": "prunaai",
                    }
                    for model_id in DEFAULT_MODELS
                ],
            }
        )

    async def _handle_image_request(req: Any, *, is_edit: bool) -> Any:
        denied = _auth_failed(req)
        if denied is not None:
            return denied

        weight_status = check_required_weights(models_dir)
        if not weight_status["ready"]:
            return web.json_response(
                openai_error_payload(
                    "P-H3-Image weights are missing: "
                    + ", ".join(weight_status["missing"])
                    + ". Please enable INSTALL_IMAGE=True and run the model download cell.",
                    error_type="server_error",
                    code="models_not_installed",
                ),
                status=503,
            )

        content_type = (req.content_type or "").lower()
        params: dict[str, Any] = {}
        raw_ref_sources: list[tuple[str, Any]] = []  # ("bytes", bytes) or ("url_or_data", str)

        try:
            if "multipart/form-data" in content_type:
                reader = await req.multipart()
                while True:
                    part = await reader.next()
                    if part is None:
                        break
                    name = str(part.name or "")
                    is_image_field = (
                        name in ("image", "image[]", "images", "images[]")
                        or name.startswith("image[")
                    )
                    if is_image_field and part.filename:
                        raw_ref_sources.append(("bytes", await part.read(decode=False)))
                    elif is_image_field:
                        txt = (await part.text()).strip()
                        if txt:
                            raw_ref_sources.append(("url_or_data", txt))
                    else:
                        txt = await part.text()
                        if name == "metadata":
                            try:
                                params["metadata"] = json.loads(txt)
                            except Exception:
                                params["metadata"] = {}
                        else:
                            params[name] = txt
            else:
                body = await req.json()
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object")
                params = body
                for ref in extract_json_image_refs(body):
                    raw_ref_sources.append(("url_or_data", ref))
        except Exception as exc:
            return web.json_response(
                openai_error_payload(f"Failed to parse request: {exc}"),
                status=400,
            )

        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            return web.json_response(
                openai_error_payload("prompt is required"),
                status=400,
            )

        if is_edit and not raw_ref_sources:
            return web.json_response(
                openai_error_payload("At least one reference image is required for /v1/images/edits"),
                status=400,
            )
        if len(raw_ref_sources) > MAX_REF_IMAGES:
            return web.json_response(
                openai_error_payload(
                    f"P-H3-Image supports at most {MAX_REF_IMAGES} reference images, got {len(raw_ref_sources)}"
                ),
                status=400,
            )

        try:
            n = max(1, min(MAX_BATCH_N, int(params.get("n") or 1)))
        except (TypeError, ValueError):
            n = 1

        response_format = str(params.get("response_format") or "url").strip().lower()
        if os.environ.get("H3_IMAGE_FORCE_B64", "").strip().lower() in ("1", "true", "yes"):
            response_format = "b64_json"
        if response_format not in ("url", "b64_json"):
            response_format = "url"

        metadata = params.get("metadata") if isinstance(params.get("metadata"), dict) else {}
        ratio = (
            params.get("aspect_ratio")
            or params.get("ratio")
            or metadata.get("ratio")
        )
        resolution = (
            params.get("resolution")
            or params.get("image_size")
            or metadata.get("resolution")
        )
        base_seed = pick_seed(params.get("seed"))

        saved_ref_names: list[str] = []
        ref_sizes: list[tuple[int, int]] = []
        timeout_seconds = float(
            os.environ.get("H3_IMAGE_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
        )

        try:
            async with aiohttp.ClientSession(trust_env=True) as ext_session:
                for kind, value in raw_ref_sources:
                    if kind == "bytes":
                        img_bytes = value
                    else:
                        decoded = decode_data_url(value)
                        if decoded is not None:
                            img_bytes = decoded
                        else:
                            img_bytes = await _fetch_url_bytes(ext_session, value)
                    fname, dims = inspect_and_save_ref_image(img_bytes, input_dir)
                    saved_ref_names.append(fname)
                    ref_sizes.append(dims)

            width, height = resolve_dimensions(
                width=params.get("width"),
                height=params.get("height"),
                size=params.get("size"),
                ratio=ratio,
                resolution=resolution,
                ref_sizes=ref_sizes,
            )
            final_prompt = normalize_prompt(prompt, len(saved_ref_names))

            if clear_folder_cache_fn is not None:
                try:
                    clear_folder_cache_fn()
                except Exception:
                    pass

            local_url = local_comfy_url_fn().rstrip("/")
            public_base = build_public_base_url(req.headers, req.scheme, req.host)
            results: list[dict[str, Any]] = []
            internal_headers = (
                {"Authorization": f"Bearer {_expected_key()}", "X-API-Key": _expected_key()}
                if _expected_key()
                else {}
            )

            async with aiohttp.ClientSession(trust_env=False) as local_session:
                for idx in range(n):
                    graph = build_ph3_workflow(
                        prompt=final_prompt,
                        width=width,
                        height=height,
                        seed=base_seed + idx,
                        ref_filenames=saved_ref_names,
                    )
                    image_info = await _run_comfy_prompt(
                        local_session,
                        local_url,
                        graph,
                        timeout_seconds,
                        auth_headers=internal_headers,
                    )
                    if response_format == "b64_json" or not public_base:
                        out_base = Path(output_dir_fn())
                        out_path = (
                            out_base / image_info["subfolder"] / image_info["filename"]
                            if image_info.get("subfolder")
                            else out_base / image_info["filename"]
                        )
                        if out_path.is_file():
                            raw_img = out_path.read_bytes()
                        else:
                            view_local = build_view_url(local_url, image_info)
                            async with local_session.get(
                                view_local, headers=internal_headers, timeout=30
                            ) as vresp:
                                raw_img = await vresp.read()
                        results.append(
                            {
                                "b64_json": base64.b64encode(raw_img).decode("ascii"),
                                "revised_prompt": final_prompt,
                            }
                        )
                    else:
                        results.append(
                            {
                                "url": build_view_url(public_base, image_info),
                                "revised_prompt": final_prompt,
                            }
                        )

            return web.json_response(
                {
                    "created": int(time.time()),
                    "data": results,
                }
            )
        except ValueError as exc:
            return web.json_response(openai_error_payload(str(exc)), status=400)
        except TimeoutError as exc:
            return web.json_response(
                openai_error_payload(str(exc), error_type="server_error", code="timeout"),
                status=504,
            )
        except Exception as exc:
            return web.json_response(
                openai_error_payload(str(exc), error_type="server_error"),
                status=500,
            )
        finally:
            for fname in saved_ref_names:
                try:
                    (input_dir / fname).unlink(missing_ok=True)
                except Exception:
                    pass

    @routes.post("/v1/images/generations")
    async def _generations(req: Any) -> Any:
        return await _handle_image_request(req, is_edit=False)

    @routes.post("/v1/images/edits")
    async def _edits(req: Any) -> Any:
        return await _handle_image_request(req, is_edit=True)


def _auto_register() -> None:
    try:
        import folder_paths
        from server import PromptServer
    except ImportError:
        return

    server_inst = getattr(PromptServer, "instance", None)
    if server_inst is None:
        return

    def _clear_cache() -> None:
        cache = getattr(folder_paths, "filename_list_cache", None)
        if isinstance(cache, dict):
            cache.clear()

    def _local_url() -> str:
        port = getattr(server_inst, "port", None)
        if not port:
            try:
                from comfy.cli_args import args as cli_args

                port = getattr(cli_args, "port", None)
            except Exception:
                port = None
        port = port or int(os.environ.get("H3_COMFY_PORT", "8188"))
        return f"http://127.0.0.1:{port}"

    app = getattr(server_inst, "app", None)
    if app is not None and not getattr(app, "_h3_auth_middleware_installed", False):
        try:
            app.middlewares.insert(0, create_gpu_guard_middleware())
            app.middlewares.insert(0, create_auth_middleware())
            app._h3_auth_middleware_installed = True
        except Exception as exc:
            print(f"[h3_openai_image_api] warning: failed to attach site auth/gpu-guard middleware: {exc}")

    register_routes(
        server_inst.routes,
        models_dir=Path(folder_paths.models_dir),
        input_dir=Path(folder_paths.get_input_directory()),
        output_dir_fn=lambda: Path(folder_paths.get_output_directory()),
        local_comfy_url_fn=_local_url,
        clear_folder_cache_fn=_clear_cache,
    )


_auto_register()

NODE_CLASS_MAPPINGS = {}
