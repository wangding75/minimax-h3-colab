# -*- coding: utf-8 -*-
"""Unit and mock-HTTP tests for tools/h3_openai_image_api.py."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import h3_openai_image_api as api  # noqa: E402
import local_proxy  # noqa: E402


def _make_png_bytes(width: int = 64, height: int = 48, color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (width, height), color).save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        # Minimal valid 1x1 PNG fallback
        return base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )


class PureLogicTests(unittest.TestCase):
    def test_resolve_dimensions_explicit_width_height(self) -> None:
        self.assertEqual(api.resolve_dimensions(width=1024, height=1024), (1024, 1024))
        self.assertEqual(api.resolve_dimensions(width=1440, height=2560), (1440, 2560))
        # Clamped to MAX_LONG_SIDE while preserving aspect ratio
        w, h = api.resolve_dimensions(width=4096, height=2048)
        self.assertLessEqual(max(w, h), api.MAX_LONG_SIDE)
        self.assertEqual(w % 32, 0)
        self.assertEqual(h % 32, 0)

    def test_resolve_dimensions_size_and_ratio_auto(self) -> None:
        self.assertEqual(api.resolve_dimensions(size="1024x576"), (1024, 576))
        self.assertEqual(
            api.resolve_dimensions(ratio="16:9", resolution="2K"),
            (2048, 1152),
        )
        self.assertEqual(
            api.resolve_dimensions(ratio="auto", resolution="1K", ref_sizes=[(800, 1600)]),
            (512, 1024),
        )

    def test_normalize_prompt_mentions(self) -> None:
        self.assertEqual(
            api.normalize_prompt("Keep face from @图片1 and outfit from @Image 2, keep @图片9", 2),
            "Keep face from <Picture 1> and outfit from <Picture 2>, keep @图片9",
        )

    def test_extract_json_image_refs_all_formats(self) -> None:
        self.assertEqual(
            api.extract_json_image_refs({"image": ["https://a/1.png", "data:image/png;base64,AAA"]}),
            ["https://a/1.png", "data:image/png;base64,AAA"],
        )
        self.assertEqual(
            api.extract_json_image_refs({"images": [{"image_url": "https://a/2.png"}, {"url": "https://a/3.png"}]}),
            ["https://a/2.png", "https://a/3.png"],
        )
        self.assertEqual(
            api.extract_json_image_refs({"image_urls": ["https://a/4.png"]}),
            ["https://a/4.png"],
        )

    def test_build_ph3_workflow_t2i_and_multi_edit(self) -> None:
        g_t2i = api.build_ph3_workflow(prompt="a cat", width=1024, height=1024, seed=42)
        self.assertEqual(g_t2i["ienc"]["class_type"], "PH3ImageConditioning")
        self.assertEqual(g_t2i["ilo"]["class_type"], "LoraLoaderBypassModelOnly")
        self.assertEqual(g_t2i["in"]["inputs"]["noise_seed"], 42)
        self.assertNotIn("images.image_1", g_t2i["ienc"]["inputs"])

        g_edit = api.build_ph3_workflow(
            prompt="edit <Picture 1> with <Picture 2>",
            width=1152,
            height=2048,
            seed=99,
            ref_filenames=["a.png", "b.png"],
        )
        self.assertEqual(g_edit["ir1"]["inputs"]["image"], "a.png")
        self.assertEqual(g_edit["ir2"]["inputs"]["image"], "b.png")
        self.assertEqual(g_edit["ienc"]["inputs"]["images.image_1"], ["ir1", 0])
        self.assertEqual(g_edit["ienc"]["inputs"]["images.image_2"], ["ir2", 0])

    def test_build_ph3_workflow_rejects_over_8_refs(self) -> None:
        with self.assertRaises(ValueError):
            api.build_ph3_workflow(
                prompt="too many",
                width=1024,
                height=1024,
                seed=1,
                ref_filenames=[f"{i}.png" for i in range(9)],
            )

    def test_check_required_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            res = api.check_required_weights(mdir)
            self.assertFalse(res["ready"])
            self.assertEqual(len(res["missing"]), 4)

            for sub, name in [
                ("diffusion_models", api.DEFAULT_UNET),
                ("loras", api.DEFAULT_LORA),
                ("text_encoders", api.DEFAULT_CLIP),
                ("vae", api.DEFAULT_VAE),
            ]:
                p = mdir / sub / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"ok")

            res2 = api.check_required_weights(mdir)
            self.assertTrue(res2["ready"])
            self.assertEqual(res2["missing"], [])


class AiohttpIntegrationTests(unittest.TestCase):
    def test_end_to_end_routes_against_mock_comfyui(self) -> None:
        try:
            import aiohttp
            from aiohttp import web
        except ImportError:
            self.skipTest("aiohttp not installed in this Python environment")

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                models_dir = root / "models"
                input_dir = root / "input"
                output_dir = root / "output"
                input_dir.mkdir()
                (output_dir / "h3_api").mkdir(parents=True)

                for sub, name in [
                    ("diffusion_models", api.DEFAULT_UNET),
                    ("loras", api.DEFAULT_LORA),
                    ("text_encoders", api.DEFAULT_CLIP),
                    ("vae", api.DEFAULT_VAE),
                ]:
                    p = models_dir / sub / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"stub")

                captured_prompts: list[dict] = []
                history_store: dict[str, dict] = {}
                sample_out = _make_png_bytes(32, 32, (255, 100, 50))
                (output_dir / "h3_api" / "img_00001_.png").write_bytes(sample_out)

                routes = web.RouteTableDef()

                @routes.post("/prompt")
                async def _mock_prompt(req: web.Request) -> web.Response:
                    body = await req.json()
                    captured_prompts.append(body["prompt"])
                    pid = f"pid-{len(captured_prompts)}"
                    history_store[pid] = {
                        "status": {"status_str": "success", "completed": True, "messages": []},
                        "outputs": {
                            "isave": {
                                "images": [
                                    {
                                        "filename": "img_00001_.png",
                                        "subfolder": "h3_api",
                                        "type": "output",
                                    }
                                ]
                            }
                        },
                    }
                    return web.json_response({"prompt_id": pid})

                @routes.get("/history/{pid}")
                async def _mock_history(req: web.Request) -> web.Response:
                    pid = req.match_info["pid"]
                    if pid in history_store:
                        return web.json_response({pid: history_store[pid]})
                    return web.json_response({})

                @routes.get("/view")
                async def _mock_view(req: web.Request) -> web.Response:
                    return web.Response(body=sample_out, content_type="image/png")

                app = web.Application()
                port_holder = {"port": 0}
                api.register_routes(
                    routes,
                    models_dir=models_dir,
                    input_dir=input_dir,
                    output_dir_fn=lambda: output_dir,
                    local_comfy_url_fn=lambda: f"http://127.0.0.1:{port_holder['port']}",
                )
                app.add_routes(routes)

                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, "127.0.0.1", 0)
                await site.start()
                port = site._server.sockets[0].getsockname()[1]
                port_holder["port"] = port
                base = f"http://127.0.0.1:{port}"

                old_key = os.environ.pop("H3_IMAGE_API_KEY", None)
                old_b64 = os.environ.pop("H3_IMAGE_FORCE_B64", None)
                try:
                    async with aiohttp.ClientSession(trust_env=False) as client:
                        # 1. Health & Models
                        async with client.get(f"{base}/v1/h3-image/health") as r:
                            self.assertEqual(r.status, 200)
                            h = await r.json()
                            self.assertTrue(h["ready"])

                        async with client.get(f"{base}/v1/models") as r:
                            self.assertEqual(r.status, 200)
                            m = await r.json()
                            self.assertEqual([x["id"] for x in m["data"]], ["p-h3-image", "minimax-h3-image"])

                        # 2. DramaClaw JSON T2I (url response)
                        t2i_payload = {
                            "model": "p-h3-image",
                            "prompt": "Cinematic portrait of a young swordsman in rain",
                            "n": 1,
                            "width": 1024,
                            "height": 1024,
                            "response_format": "url",
                            "metadata": {"resolution": "1K", "ratio": "1:1"},
                        }
                        async with client.post(
                            f"{base}/v1/images/generations",
                            json=t2i_payload,
                            headers={"X-Forwarded-Proto": "https", "Host": "demo.trycloudflare.com"},
                        ) as r:
                            self.assertEqual(r.status, 200)
                            res = await r.json()
                            self.assertEqual(
                                res["data"][0]["url"],
                                "https://demo.trycloudflare.com/view?filename=img_00001_.png&subfolder=h3_api&type=output",
                            )
                        self.assertEqual(captured_prompts[-1]["ienc"]["inputs"]["width"], 1024)
                        self.assertEqual(captured_prompts[-1]["ienc"]["inputs"]["height"], 1024)

                        # 3. DramaClaw DC-Media JSON /v1/images/edits with data URL + b64_json
                        ref_b64 = base64.b64encode(_make_png_bytes(64, 128)).decode("ascii")
                        edit_payload = {
                            "model": "p-h3-image",
                            "prompt": "Change @图片1 jacket to crimson silk, keep face identical",
                            "image": [f"data:image/png;base64,{ref_b64}"],
                            "response_format": "b64_json",
                            "metadata": {"resolution": "1K", "ratio": "auto"},
                        }
                        async with client.post(f"{base}/v1/images/edits", json=edit_payload) as r:
                            self.assertEqual(r.status, 200)
                            res = await r.json()
                            self.assertEqual(base64.b64decode(res["data"][0]["b64_json"]), sample_out)
                        last_g = captured_prompts[-1]
                        self.assertIn("<Picture 1>", last_g["ienc"]["inputs"]["prompt"])
                        self.assertEqual(last_g["ienc"]["inputs"]["images.image_1"], ["ir1", 0])
                        self.assertEqual(last_g["ienc"]["inputs"]["width"], 512)
                        self.assertEqual(last_g["ienc"]["inputs"]["height"], 1024)
                        # Temp ref file cleaned up after completion
                        self.assertEqual(list(input_dir.glob("h3api_ref_*")), [])

                        # 4. Multipart /v1/images/edits
                        form = aiohttp.FormData()
                        form.add_field("model", "p-h3-image")
                        form.add_field("prompt", "Put character from <Picture 1> in snow")
                        form.add_field("size", "1024x1024")
                        form.add_field("response_format", "b64_json")
                        form.add_field("image", _make_png_bytes(64, 64), filename="char.png", content_type="image/png")
                        async with client.post(f"{base}/v1/images/edits", data=form) as r:
                            self.assertEqual(r.status, 200)
                            res = await r.json()
                            self.assertTrue(res["data"][0]["b64_json"])

                        # 5. Force b64_json overrides response_format="url" (DramaClaw safe default)
                        os.environ["H3_IMAGE_FORCE_B64"] = "1"
                        async with client.post(
                            f"{base}/v1/images/generations",
                            json=t2i_payload,
                            headers={"X-Forwarded-Proto": "https", "Host": "demo.trycloudflare.com"},
                        ) as r:
                            self.assertEqual(r.status, 200)
                            res = await r.json()
                            self.assertNotIn("url", res["data"][0])
                            self.assertEqual(base64.b64decode(res["data"][0]["b64_json"]), sample_out)
                        os.environ.pop("H3_IMAGE_FORCE_B64", None)

                        # 6. HTTP URL reference download via DramaClaw `images: [{image_url}]` format
                        async with client.post(
                            f"{base}/v1/images/edits",
                            json={
                                "model": "p-h3-image",
                                "prompt": "Re-light <Picture 1> at golden hour",
                                "images": [{"image_url": f"{base}/view?filename=img_00001_.png"}],
                                "response_format": "b64_json",
                            },
                        ) as r:
                            self.assertEqual(r.status, 200)
                            res = await r.json()
                            self.assertTrue(res["data"][0]["b64_json"])

                        # 7. Auth check when H3_API_KEY is set (including Cloudflare header simulation)
                        os.environ["H3_API_KEY"] = "secret-key-123"
                        cf_headers = {"CF-Ray": "abc123", "CF-Connecting-IP": "1.2.3.4"}
                        async with client.get(f"{base}/v1/models", headers=cf_headers) as r:
                            self.assertEqual(r.status, 401)
                        async with client.get(
                            f"{base}/v1/models",
                            headers={**cf_headers, "Authorization": "Bearer secret-key-123"},
                        ) as r:
                            self.assertEqual(r.status, 200)
                        async with client.get(
                            f"{base}/v1/models",
                            headers={**cf_headers, "X-API-Key": "secret-key-123"},
                        ) as r:
                            self.assertEqual(r.status, 200)
                        os.environ.pop("H3_API_KEY", None)

                        # 8. Missing weight returns 503 with clear error message
                        (models_dir / "loras" / api.DEFAULT_LORA).unlink()
                        async with client.post(f"{base}/v1/images/generations", json=t2i_payload) as r:
                            self.assertEqual(r.status, 503)
                            err = await r.json()
                            self.assertEqual(err["error"]["code"], "models_not_installed")
                            self.assertIn(api.DEFAULT_LORA, err["error"]["message"])
                finally:
                    if old_key is not None:
                        os.environ["H3_IMAGE_API_KEY"] = old_key
                    else:
                        os.environ.pop("H3_IMAGE_API_KEY", None)
                    os.environ.pop("H3_API_KEY", None)
                    if old_b64 is not None:
                        os.environ["H3_IMAGE_FORCE_B64"] = old_b64
                    else:
                        os.environ.pop("H3_IMAGE_FORCE_B64", None)
                    await runner.cleanup()

        asyncio.run(_run())

    def test_full_site_auth_middleware_and_local_proxy_injection(self) -> None:
        try:
            import aiohttp
            from aiohttp import web
        except ImportError:
            self.skipTest("aiohttp not installed in this Python environment")

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                models_dir = root / "models"
                input_dir = root / "input"
                output_dir = root / "output"
                input_dir.mkdir()
                (output_dir / "h3_api").mkdir(parents=True)
                for sub, name in [
                    ("diffusion_models", api.DEFAULT_UNET),
                    ("loras", api.DEFAULT_LORA),
                    ("text_encoders", api.DEFAULT_CLIP),
                    ("vae", api.DEFAULT_VAE),
                ]:
                    p = models_dir / sub / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"stub")

                sample_out = _make_png_bytes(32, 32, (80, 200, 120))
                routes = web.RouteTableDef()

                @routes.get("/")
                async def _ui(req: web.Request) -> web.Response:
                    return web.Response(text="ComfyUI UI")

                @routes.get("/system_stats")
                async def _stats(req: web.Request) -> web.Response:
                    return web.json_response({"devices": [{"name": "NVIDIA L4"}]})

                @routes.get("/view")
                async def _view(req: web.Request) -> web.Response:
                    return web.Response(body=sample_out, content_type="image/png")

                @routes.post("/prompt")
                async def _prompt(req: web.Request) -> web.Response:
                    return web.json_response({"prompt_id": "p-1"})

                comfy_app = web.Application(middlewares=[api.create_auth_middleware()])
                port_holder = {"port": 0}
                api.register_routes(
                    routes,
                    models_dir=models_dir,
                    input_dir=input_dir,
                    output_dir_fn=lambda: output_dir,
                    local_comfy_url_fn=lambda: f"http://127.0.0.1:{port_holder['port']}",
                )
                comfy_app.add_routes(routes)

                comfy_runner = web.AppRunner(comfy_app)
                await comfy_runner.setup()
                comfy_site = web.TCPSite(comfy_runner, "127.0.0.1", 0)
                await comfy_site.start()
                comfy_port = comfy_site._server.sockets[0].getsockname()[1]
                port_holder["port"] = comfy_port
                comfy_base = f"http://127.0.0.1:{comfy_port}"

                # Start local fixed reverse proxy pointing at auth-protected mock ComfyUI
                proxy_cfg_path = root / "proxy.json"
                proxy_app = local_proxy.create_proxy_app(
                    {
                        "upstream_url": comfy_base,
                        "api_key": "top-secret-token",
                        "http_proxy": "",
                    },
                    config_path=proxy_cfg_path,
                )
                proxy_runner = web.AppRunner(proxy_app)
                await proxy_runner.setup()
                proxy_site = web.TCPSite(proxy_runner, "127.0.0.1", 0)
                await proxy_site.start()
                proxy_port = proxy_site._server.sockets[0].getsockname()[1]
                proxy_base = f"http://127.0.0.1:{proxy_port}"

                os.environ["H3_API_KEY"] = "top-secret-token"
                os.environ["H3_ALLOW_PUBLIC_VIEW_OUTPUT"] = "0"
                try:
                    async with aiohttp.ClientSession(trust_env=False) as client:
                        cf_hdr = {"CF-Ray": "ray-1", "CF-Connecting-IP": "8.8.8.8"}
                        # Direct public (Cloudflare) requests without key -> 401 on EVERY route
                        for path in ("/", "/system_stats", "/view?filename=a.mp4&type=output", "/v1/models", "/v1/h3-image/health"):
                            async with client.get(f"{comfy_base}{path}", headers=cf_hdr) as r:
                                self.assertEqual(r.status, 401, f"Expected 401 for public {path}")
                        async with client.post(f"{comfy_base}/prompt", json={}, headers=cf_hdr) as r:
                            self.assertEqual(r.status, 401)

                        # Pure loopback and Colab built-in proxy -> 200 without key
                        async with client.get(f"{comfy_base}/system_stats") as r:
                            self.assertEqual(r.status, 200)
                        async with client.get(
                            f"{comfy_base}/",
                            headers={
                                "X-Forwarded-For": "10.0.0.1",
                                "Host": "8188-m-s-abc.colab.googleusercontent.com",
                            },
                        ) as r:
                            self.assertEqual(r.status, 200)

                        # Public view toggle allows ONLY type=output with plain filename
                        os.environ["H3_ALLOW_PUBLIC_VIEW_OUTPUT"] = "1"
                        async with client.get(
                            f"{comfy_base}/view?filename=out.mp4&type=output", headers=cf_hdr
                        ) as r:
                            self.assertEqual(r.status, 200)
                        async with client.get(
                            f"{comfy_base}/view?filename=secret.png&type=input", headers=cf_hdr
                        ) as r:
                            self.assertEqual(r.status, 401)
                        async with client.get(
                            f"{comfy_base}/view?filename=../etc/passwd&type=output", headers=cf_hdr
                        ) as r:
                            self.assertEqual(r.status, 401)
                        os.environ["H3_ALLOW_PUBLIC_VIEW_OUTPUT"] = "0"

                        # Now enforce auth even on loopback so local_proxy MUST inject credentials
                        os.environ["H3_AUTH_REQUIRE_ALL"] = "1"
                        async with client.get(f"{comfy_base}/view?filename=out.mp4&type=output") as r:
                            self.assertEqual(r.status, 401)

                        # Through local_proxy WITHOUT caller headers -> 200 on UI, /prompt, /view, /v1/models!
                        async with client.get(f"{proxy_base}/view?filename=out.mp4&type=output") as r:
                            self.assertEqual(r.status, 200)
                            self.assertEqual(await r.read(), sample_out)
                        async with client.get(f"{proxy_base}/v1/models") as r:
                            self.assertEqual(r.status, 200)
                        async with client.post(f"{proxy_base}/prompt", json={"prompt": {}}) as r:
                            self.assertEqual(r.status, 200)

                        # Hot-switch upstream URL via admin endpoint
                        async with client.post(
                            f"{proxy_base}/_proxy/config",
                            json={"upstream_url": "https://new-demo.trycloudflare.com"},
                        ) as r:
                            self.assertEqual(r.status, 200)
                            st = await r.json()
                            self.assertEqual(st["upstream_url"], "https://new-demo.trycloudflare.com")
                            self.assertTrue(st["api_key_configured"])
                            self.assertNotIn("top-secret-token", json.dumps(st))
                finally:
                    for env_k in ("H3_API_KEY", "H3_ALLOW_PUBLIC_VIEW_OUTPUT", "H3_AUTH_REQUIRE_ALL"):
                        os.environ.pop(env_k, None)
                    await proxy_runner.cleanup()
                    await comfy_runner.cleanup()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
