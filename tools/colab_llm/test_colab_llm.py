# -*- coding: utf-8 -*-
"""Unit tests for tools/colab_llm (GPU guard, presets, Ollama streaming auth proxy, CLI safety)."""
from __future__ import annotations

import http.client
import http.server
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

DIR = Path(__file__).resolve().parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

import check_gpu  # noqa: E402
import colab_llm  # noqa: E402
import presets  # noqa: E402
import remote_deploy  # noqa: E402


class GpuGuardTests(unittest.TestCase):
    def _make_probe(self, smi_line: str, free_disk_gib: float = 120.0) -> dict:
        gpus = check_gpu.parse_nvidia_smi_output(smi_line)
        return {
            "gpus": gpus,
            "gpu": gpus[0] if gpus else None,
            "probe_error": "",
            "system": {"disk_path": "/content", "free_disk_gib": free_disk_gib, "ram_gib": 53.0},
        }

    def test_rejects_silent_t4_downgrade(self) -> None:
        probe = self._make_probe("Tesla T4, 15360, 7.5, 550.54.15")
        res = check_gpu.evaluate_gpu(probe, expect_gpu="L4")
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "t4_downgrade")
        self.assertEqual(res["gpu"]["tier"], "T4")

        # Even without --expect-gpu, T4 is rejected by default
        res_default = check_gpu.evaluate_gpu(probe)
        self.assertFalse(res_default["ok"])
        self.assertEqual(res_default["code"], "t4_downgrade")

    def test_accepts_l4_a100_h100_g4_and_enforces_ram_guard(self) -> None:
        cases = [
            ("NVIDIA L4, 23034, 8.9, 580.12.01", "L4"),
            ("NVIDIA A100-SXM4-40GB, 40960, 8.0, 580.12.01", "A100"),
            ("NVIDIA H100 80GB HBM3, 81559, 9.0, 580.12.01", "H100"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 12.0, 580.12.01", "G4"),
        ]
        for line, expected in cases:
            with self.subTest(expected=expected):
                res = check_gpu.evaluate_gpu(self._make_probe(line), expect_gpu=expected)
                self.assertTrue(res["ok"], res)
                self.assertEqual(res["gpu"]["tier"], expected)

        # Tier mismatch: H100 rejected when expecting G4
        h100_probe = self._make_probe("NVIDIA H100 80GB HBM3, 81559, 9.0, 580.12.01")
        res_mismatch = check_gpu.evaluate_gpu(h100_probe, expect_gpu="G4")
        self.assertFalse(res_mismatch["ok"])
        self.assertEqual(res_mismatch["code"], "gpu_tier_mismatch")
        self.assertEqual(res_mismatch["gpu"]["tier"], "H100")

        # Unknown GPU target rejected
        res_invalid = check_gpu.evaluate_gpu(h100_probe, expect_gpu="V100")
        self.assertFalse(res_invalid["ok"])
        self.assertEqual(res_invalid["code"], "invalid_expected_gpu")

        # RAM guard rejects Standard 53 GiB RAM when Engram requires >= 130 GiB
        res_low_ram = check_gpu.evaluate_gpu(h100_probe, expect_gpu="H100", min_ram_gb=130.0)
        self.assertFalse(res_low_ram["ok"])
        self.assertEqual(res_low_ram["code"], "insufficient_ram")

        h100_high_ram = dict(h100_probe, system={"disk_path": "/content", "free_disk_gib": 220.0, "ram_gib": 167.1})
        res_ok_ram = check_gpu.evaluate_gpu(h100_high_ram, expect_gpu="H100", min_ram_gb=130.0)
        self.assertTrue(res_ok_ram["ok"], res_ok_ram)

    def test_rejects_tier_mismatch_both_directions(self) -> None:
        # Asked for G4, got L4 -> OOM risk
        res_down = check_gpu.evaluate_gpu(
            self._make_probe("NVIDIA L4, 23034, 8.9, 580.12.01"), expect_gpu="G4"
        )
        self.assertFalse(res_down["ok"])
        self.assertEqual(res_down["code"], "gpu_tier_mismatch")

        # Asked for L4, got A100 -> unexpected 3x-5x billing risk
        res_up = check_gpu.evaluate_gpu(
            self._make_probe("NVIDIA A100-SXM4-40GB, 40960, 8.0, 580.12.01"), expect_gpu="L4"
        )
        self.assertFalse(res_up["ok"])
        self.assertEqual(res_up["code"], "gpu_tier_mismatch")

    def test_rejects_no_gpu_and_handles_disk_threshold(self) -> None:
        empty = {
            "gpus": [],
            "gpu": None,
            "probe_error": "nvidia-smi not found",
            "system": {"disk_path": "/content", "free_disk_gib": 80.0, "ram_gib": 12.7},
        }
        res_no = check_gpu.evaluate_gpu(empty, expect_gpu="L4")
        self.assertFalse(res_no["ok"])
        self.assertEqual(res_no["code"], "no_gpu")

        # Low disk warns by default, fails only under strict_disk=True
        probe_low_disk = self._make_probe("NVIDIA L4, 23034, 8.9, 580.12.01", free_disk_gib=12.0)
        res_warn = check_gpu.evaluate_gpu(probe_low_disk, expect_gpu="L4", min_disk_gb=30.0)
        self.assertTrue(res_warn["ok"])
        self.assertEqual(len(res_warn["warnings"]), 1)

        res_strict = check_gpu.evaluate_gpu(
            probe_low_disk, expect_gpu="L4", min_disk_gb=30.0, strict_disk=True
        )
        self.assertFalse(res_strict["ok"])
        self.assertEqual(res_strict["code"], "insufficient_disk")


class PresetAndSpecTests(unittest.TestCase):
    def test_all_presets_are_valid_minimal_and_deduplicated(self) -> None:
        self.assertEqual(presets.ALLOWED_GPUS, ("L4", "A100", "H100", "G4"))
        self.assertEqual(len(presets.PRESETS), 19)

        seen_gpu_model: set[tuple[str, str]] = set()
        for name, cfg in presets.PRESETS.items():
            with self.subTest(preset=name):
                self.assertTrue(cfg["scenarios"])
                for sc in cfg["scenarios"]:
                    self.assertIn(sc, presets.ALLOWED_SCENARIOS)
                self.assertIn(cfg["gpu"], presets.ALLOWED_GPUS)
                self.assertIn(cfg["engine"], presets.ALLOWED_ENGINES)
                self.assertTrue(cfg["model"])
                self.assertGreaterEqual(int(cfg["num_ctx"]), 40960)
                self.assertGreaterEqual(int(cfg["num_parallel"]), 0)
                self.assertNotEqual(int(cfg["num_parallel"]), 1, f"{name} should not hardcode num_parallel=1")
                self.assertGreaterEqual(int(cfg["num_batch"]), 1024)
                self.assertIn(cfg["kv_cache_type"], ("auto", "f16", "q8_0", "q4_0"))
                self.assertGreater(float(cfg["top_p"]), 0.0)
                self.assertLessEqual(float(cfg["top_p"]), 1.0)
                self.assertGreaterEqual(float(cfg["min_vram_gb"]), 20.0)
                pair = (cfg["gpu"], cfg["model"])
                self.assertNotIn(pair, seen_gpu_model, f"Duplicate (gpu, model) pair: {pair}")
                seen_gpu_model.add(pair)

        # Every (scenario, gpu) slot out of 3x3=9 must map to at least one preset
        for sc in presets.ALLOWED_SCENARIOS:
            for gpu in presets.ALLOWED_GPUS:
                matches = presets.list_presets(scenario=sc, gpu=gpu)
                self.assertGreaterEqual(len(matches), 1, f"Missing preset for ({sc}, {gpu})")

        # Verify key A100 80G RE/Code & Q4/Q8 Gemma4 presets enforce >=74 GiB and best quants/KV/sampling
        self.assertEqual(presets.get_preset("a100-gemma4-unc")["min_vram_gb"], 38.0)
        self.assertEqual(presets.get_preset("a100-gemma4-unc-q8")["min_vram_gb"], 74.0)
        self.assertEqual(presets.get_preset("a100-gemma4-unc-q8")["num_parallel"], 0)
        self.assertEqual(presets.get_preset("a100-80g-kimi-dev-72b-unc")["min_vram_gb"], 74.0)
        self.assertEqual(presets.get_preset("a100-80g-deepseek-70b-unc")["min_vram_gb"], 74.0)
        self.assertTrue(presets.get_preset("a100-80g-deepseek-70b-unc")["model"].endswith(":Q5_K_S"))
        self.assertAlmostEqual(presets.get_preset("a100-80g-deepseek-70b-unc")["temperature"], 0.6)
        self.assertEqual(presets.get_preset("a100-80g-llama-70b-unc")["min_vram_gb"], 74.0)
        self.assertTrue(presets.get_preset("a100-80g-llama-70b-unc")["model"].endswith(":Q5_K_S"))
        self.assertEqual(presets.get_preset("a100-80g-coder-unc")["min_vram_gb"], 74.0)
        self.assertTrue(presets.get_preset("a100-80g-coder-unc")["model"].endswith(":Q4_K_L"))
        self.assertEqual(presets.get_preset("a100-80g-devstral-unc")["min_vram_gb"], 74.0)
        self.assertEqual(
            presets.get_preset("a100-80g-devstral-unc")["model"],
            "hf.co/mradermacher/Devstral-Small-2-24B-Instruct-abliterated-GGUF:Q8_0",
        )
        self.assertEqual(presets.get_preset("a100-80g-devstral-unc")["num_parallel"], 2)
        self.assertEqual(presets.get_preset("a100-80g-gpt-oss-unc")["engine"], "llamacpp")
        self.assertTrue(presets.get_preset("a100-80g-gpt-oss-unc")["model"].endswith(":MXFP4_MOE"))
        self.assertEqual(presets.get_preset("a100-80g-gpt-oss-unc")["kv_cache_type"], "f16")
        self.assertEqual(presets.get_preset("a100-80g-gpt-oss-unc")["ubatch_size"], 2048)
        self.assertEqual(presets.get_preset("g4-gpt-oss-unc")["engine"], "llamacpp")
        self.assertTrue(presets.get_preset("g4-gpt-oss-unc")["model"].endswith(":MXFP4_MOE"))
        self.assertEqual(presets.get_preset("g4-qwen35-122b-unc")["engine"], "llamacpp")
        self.assertEqual(presets.get_preset("g4-qwen35-122b-unc")["num_ctx"], 262144)
        self.assertEqual(presets.get_preset("g4-qwen35-122b-unc")["num_parallel"], 2)
        self.assertEqual(presets.get_preset("g4-qwen35-122b-unc")["top_k"], 20)
        self.assertEqual(presets.get_preset("a100-80g-ds41-coder-unc")["engine"], "llamacpp")
        self.assertEqual(presets.get_preset("a100-80g-ds41-coder-unc")["kv_cache_type"], "auto")
        self.assertEqual(presets.get_preset("a100-80g-ds41-coder-unc")["min_ram_gb"], 130.0)
        self.assertEqual(presets.get_preset("h100-ds41-coder-unc")["gpu"], "H100")
        self.assertEqual(presets.get_preset("h100-ds41-coder-unc")["min_ram_gb"], 130.0)
        self.assertEqual(presets.get_preset("g4-ds41-coder-unc")["num_parallel"], 2)
        self.assertEqual(presets.get_preset("g4-ds41-coder-unc")["num_ctx"], 786432)
        self.assertEqual(presets.get_preset("g4-ds41-coder-unc")["kv_cache_type"], "q8_0")
        self.assertEqual(presets.get_preset("g4-ds41-coder-unc")["min_ram_gb"], 130.0)

    def test_resolve_deploy_spec_rejects_unknown_gpu_and_applies_overrides(self) -> None:
        parser = colab_llm.build_parser()
        args = parser.parse_args(["start", "--preset", "l4-re-code", "--ctx", "24576", "--temperature", "0.1"])
        spec = colab_llm.resolve_deploy_spec(args)
        self.assertEqual(spec["gpu"], "L4")
        self.assertEqual(spec["engine"], "ollama")
        self.assertEqual(spec["num_ctx"], 24576)
        self.assertEqual(spec["num_parallel"], 0)
        self.assertAlmostEqual(spec["temperature"], 0.1)

        override_par = parser.parse_args(["start", "--preset", "l4-re-code", "--num-parallel", "2"])
        self.assertEqual(colab_llm.resolve_deploy_spec(override_par)["num_parallel"], 2)

        for disallowed_gpu in ("T4", "V100"):
            bad_gpu_args = parser.parse_args(["start", "--preset", "l4-re-code", "--gpu", disallowed_gpu])
            with self.assertRaises(ValueError):
                colab_llm.resolve_deploy_spec(bad_gpu_args)

    def test_colab_llm_notebook_embeds_all_presets_and_compiles(self) -> None:
        for nb_name in ("Colab_LLM_API.ipynb", "Colab_A100_80G_LLM_H3_Ultra.ipynb"):
            nb_path = DIR.parent.parent / nb_name
            self.assertTrue(nb_path.is_file(), f"Missing generated notebook: {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
            self.assertGreaterEqual(len(code_cells), 5)
            for idx, cell in enumerate(code_cells):
                compile(cell["source"], f"{nb_name}:code{idx}", "exec")

        llm_nb = json.loads((DIR.parent.parent / "Colab_LLM_API.ipynb").read_text(encoding="utf-8"))
        llm_codes = [c["source"] for c in llm_nb["cells"] if c.get("cell_type") == "code"]
        c1_src = llm_codes[0]
        for preset_name, cfg in presets.PRESETS.items():
            gpu_tag = f"{cfg['gpu']}(80G)" if (cfg["gpu"] == "A100" and float(cfg.get("min_vram_gb", 0)) >= 70) else cfg["gpu"]
            self.assertIn(f'"{preset_name} | {gpu_tag} | {cfg["model"]} ', c1_src)
        self.assertIn("cuda_pulse_safe", llm_codes[3])
        self.assertIn("_refresh_ollama_keepalive", llm_codes[3])


class AuthProxyTests(unittest.TestCase):
    def test_ollama_auth_proxy_enforces_key_and_streams_sse(self) -> None:
        class _MockOllama(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                payload = json.dumps({"object": "list", "data": [{"id": "code-llm"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length") or "0")
                req_data = json.loads(self.rfile.read(n).decode("utf-8"))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for part in (
                    f"data: {{\"model\":\"{req_data['model']}\",\"delta\":\"hel\"}}\n\n",
                    "data: {\"delta\":\"lo\"}\n\n",
                    "data: [DONE]\n\n",
                ):
                    b = part.encode("utf-8")
                    self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOllama)
        up_port = upstream.server_address[1]
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()

        proxy = remote_deploy.create_auth_proxy_server(
            "127.0.0.1", 0, "127.0.0.1", up_port, "sk-test-secret"
        )
        proxy_port = proxy.server_address[1]
        proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        proxy_thread.start()

        try:
            # 1. Missing key -> 401
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
            conn.request("GET", "/v1/models")
            r = conn.getresponse()
            self.assertEqual(r.status, 401)
            err = json.loads(r.read().decode("utf-8"))
            self.assertEqual(err["error"]["code"], "invalid_api_key")
            conn.close()

            # 2. CORS OPTIONS -> 204 without auth
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
            conn.request("OPTIONS", "/v1/chat/completions")
            r = conn.getresponse()
            self.assertEqual(r.status, 204)
            r.read()
            conn.close()

            # 3. Valid Bearer token -> 200 JSON
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
            conn.request("GET", "/v1/models", headers={"Authorization": "Bearer sk-test-secret"})
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            body = json.loads(r.read().decode("utf-8"))
            self.assertEqual(body["data"][0]["id"], "code-llm")
            conn.close()

            # 4. Valid X-API-Key -> 200 chunked SSE stream preserved
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"model": "code-llm", "stream": True}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-API-Key": "sk-test-secret"},
            )
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            streamed = r.read().decode("utf-8")
            self.assertIn('"model":"code-llm"', streamed)
            self.assertIn("data: [DONE]", streamed)
            conn.close()
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()

    def test_sse_prefill_keepalive_prevents_cf_524_and_preserves_errors(self) -> None:
        import time

        seen_auth: list[str] = []

        class _SlowPrefillUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                seen_auth.append(str(self.headers.get("Authorization") or ""))
                n = int(self.headers.get("Content-Length") or "0")
                req_data = json.loads(self.rfile.read(n).decode("utf-8"))
                mode = req_data.get("mode", "slow_ok")
                if mode == "fast_err":
                    body = json.dumps({"error": {"message": "bad prompt"}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                # Simulate long cold prefill exceeding early header threshold
                time.sleep(0.55)
                if mode == "slow_err":
                    body = json.dumps({"error": {"message": "Context size has been exceeded."}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for part in (
                    'data: {"delta":"prefill_done"}\n\n',
                    "data: [DONE]\n\n",
                ):
                    b = part.encode("utf-8")
                    self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowPrefillUpstream)
        up_port = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        proxy = remote_deploy.create_auth_proxy_server(
            "127.0.0.1",
            0,
            "127.0.0.1",
            up_port,
            "sk-client",
            upstream_api_key="sk-upstream",
            sse_keepalive_sec=0.15,
            sse_early_header_sec=0.15,
        )
        proxy_port = proxy.server_address[1]
        threading.Thread(target=proxy.serve_forever, daemon=True).start()

        try:
            # 1. Slow prefill -> headers arrive early (<0.4s), includes ': keepalive' + real SSE data
            t0 = time.monotonic()
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"stream": True, "mode": "slow_ok"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer sk-client"},
            )
            r = conn.getresponse()
            hdr_elapsed = time.monotonic() - t0
            self.assertEqual(r.status, 200)
            self.assertLess(hdr_elapsed, 0.45, f"Headers should flush early before prefill finishes, got {hdr_elapsed:.2f}s")
            payload = r.read().decode("utf-8")
            self.assertIn(": keepalive\n\n", payload)
            self.assertIn('"delta":"prefill_done"', payload)
            self.assertIn("data: [DONE]", payload)
            conn.close()

            # 2. Fast 400 error (<0.15s) -> preserves exact HTTP 400 status
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"stream": True, "mode": "fast_err"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer sk-client"},
            )
            r = conn.getresponse()
            self.assertEqual(r.status, 400)
            self.assertIn("bad prompt", r.read().decode("utf-8"))
            conn.close()

            # 3. Slow 400 error after early 200 -> emits SSE error event cleanly
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"stream": True, "mode": "slow_err"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer sk-client"},
            )
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            err_stream = r.read().decode("utf-8")
            self.assertIn(": keepalive\n\n", err_stream)
            self.assertIn("Context size has been exceeded.", err_stream)
            self.assertIn("data: [DONE]", err_stream)
            conn.close()

            self.assertTrue(all(a == "Bearer sk-upstream" for a in seen_auth), seen_auth)
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()


class CompactLogTests(unittest.TestCase):
    def test_clean_log_line_strips_ansi_and_braille_spinners(self) -> None:
        raw = "\x1b[2K\x1b[1Gverifying sha256 digest ⠏   pulling manifest\r\n"
        self.assertEqual(remote_deploy.clean_log_line(raw), "verifying sha256 digest pulling manifest")

    def test_normalize_hf_repo_arg_strips_prefixes(self) -> None:
        self.assertEqual(
            remote_deploy.normalize_hf_repo_arg("hf.co/mradermacher/gpt-oss-120b-abliterated-GGUF:Q4_K_M"),
            "mradermacher/gpt-oss-120b-abliterated-GGUF:Q4_K_M",
        )
        self.assertEqual(
            remote_deploy.normalize_hf_repo_arg("https://huggingface.co/bartowski/foo:Q4_K_M"),
            "bartowski/foo:Q4_K_M",
        )
        self.assertEqual(
            remote_deploy.normalize_hf_repo_arg("mradermacher/foo:Q4_K_M"),
            "mradermacher/foo:Q4_K_M",
        )

    def test_ollama_pull_model_compresses_progress_stream(self) -> None:
        import tempfile

        total = 20 * 1024 ** 3  # 20 GiB

        class _MockPullServer(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length") or "0")
                self.rfile.read(n)
                events = [{"status": "pulling manifest"}]
                # 100 noisy progress updates for large blob + 20 updates for tiny blob
                for i in range(1, 101):
                    events.append(
                        {
                            "status": "pulling 3291abe70f16",
                            "digest": "sha256:3291abe70f16aaaa",
                            "total": total,
                            "completed": int(total * i / 100),
                        }
                    )
                for b in (100, 300, 488, 488):
                    events.append(
                        {
                            "status": "pulling afdf5c7585b3",
                            "digest": "sha256:afdf5c7585b3bbbb",
                            "total": 488,
                            "completed": b,
                        }
                    )
                # 30 duplicate verifying lines
                for _ in range(30):
                    events.append({"status": "verifying sha256 digest"})
                events.append({"status": "writing manifest"})
                events.append({"status": "success"})

                body = ("\n".join(json.dumps(e) for e in events) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockPullServer)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                st = remote_deploy.DeployState(Path(td), echo_stdout=False)
                remote_deploy._ollama_pull_model("qwen3:32b", st, base_url=f"http://127.0.0.1:{port}")
                lines = st.deploy_log.read_text(encoding="utf-8").splitlines()
            # 137 raw events must compress to ~15 concise lines
            self.assertLessEqual(len(lines), 18, lines)
            self.assertEqual(sum("verifying sha256 digest" in l for l in lines), 1)
            self.assertEqual(sum("afdf5c7585b3" in l for l in lines), 1)
            self.assertTrue(any("100%" in l and "3291abe70f16" in l for l in lines))
            self.assertTrue(any("success" in l for l in lines))
        finally:
            srv.shutdown()
            srv.server_close()


class CliSafetyFlowTests(unittest.TestCase):
    def test_start_immediately_stops_session_on_t4_downgrade(self) -> None:
        calls: list[tuple] = []

        def _fake_run_colab(*args, **kwargs):
            calls.append(args)
            return "ok"

        t4_fail = {
            "ok": False,
            "code": "t4_downgrade",
            "reasons": ["检测到被静默降级为 Tesla T4"],
            "warnings": [],
            "gpu": {"name": "Tesla T4", "tier": "T4", "vram_gib": 15.0, "compute_cap": 7.5},
            "system": {"free_disk_gib": 80.0},
        }

        with (
            mock.patch.object(colab_llm, "colab_token_exists", return_value=True),
            mock.patch.object(colab_llm, "query_usage", return_value=(100.0, "100 compute units")),
            mock.patch.object(colab_llm, "list_active_sessions", return_value=([], "")),
            mock.patch.object(colab_llm, "run_colab", side_effect=_fake_run_colab),
            mock.patch.object(colab_llm, "verify_remote_gpu", return_value=(t4_fail, "")) as mock_verify,
        ):
            rc = colab_llm.main(["start", "--preset", "l4-re-code", "-s", "llm-test-t4"])

        self.assertEqual(rc, 2)
        mock_verify.assert_called_once()
        # Must open session with L4 and immediately stop it without ever uploading remote_deploy.py
        self.assertIn(("new", "-s", "llm-test-t4", "--gpu", "L4"), calls)
        self.assertIn(("stop", "-s", "llm-test-t4"), calls)
        uploaded_files = [str(c) for c in calls if c and c[0] == "upload"]
        self.assertEqual(uploaded_files, [])

    def test_monitor_panel_and_session_resolution(self) -> None:
        self.assertEqual(colab_llm._format_bar(50, 100, width=10), "[█████░░░░░]  50.0%")
        self.assertEqual(colab_llm._format_bar(0, 0, width=10), "[░░░░░░░░░░]   0.0%")

        # Auto-selects unique active llm-* session; rejects 0 or >1 without -s
        with mock.patch.object(colab_llm, "list_active_sessions", return_value=(["llm-g4-1"], "llm-g4-1")):
            self.assertEqual(colab_llm._resolve_monitor_session(""), "llm-g4-1")
        with mock.patch.object(colab_llm, "list_active_sessions", return_value=([], "")):
            with self.assertRaises(RuntimeError):
                colab_llm._resolve_monitor_session("")
        with mock.patch.object(colab_llm, "list_active_sessions", return_value=(["llm-a", "llm-b"], "a\nb")):
            with self.assertRaises(RuntimeError):
                colab_llm._resolve_monitor_session("")
        self.assertEqual(colab_llm._resolve_monitor_session("custom-sess"), "custom-sess")

        # llama-server slots rendering
        llama_data = {
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "ram_used_gib": 11.0,
            "ram_total_gib": 176.9,
            "vram_used_gib": 79.6,
            "vram_total_gib": 95.6,
            "gpu_util": 42.0,
            "gpu_temp": 48.0,
            "power_w": 220.0,
            "power_limit_w": 600.0,
            "disk_used_gib": 59.8,
            "disk_total_gib": 235.7,
            "served_model": "g4-gpt-oss-unc",
            "openai_base_url": "https://example.trycloudflare.com/v1",
            "engine_alive": True,
            "tunnel_alive": True,
            "slots": [
                {"id": 0, "busy": True, "n_ctx": 131072},
                {"id": 1, "busy": False, "n_ctx": 131072},
            ],
        }
        panel = colab_llm._render_monitor_panel("llm-g4-1", llama_data, "Current balance: 2678 compute units\nUsage rate: 12.35/hr")
        self.assertIn("系统 RAM:", panel)
        self.assertIn("GPU RAM :", panel)
        self.assertIn("GPU 算力:", panel)
        self.assertIn("磁盘空间:", panel)
        self.assertIn("1/2 活跃", panel)
        self.assertIn("#0:🔥忙(128K)", panel)
        self.assertIn("g4-gpt-oss-unc", panel)
        self.assertIn("Usage rate: 12.35/hr", panel)

        # Ollama ps fallback rendering + CLI invocation
        ollama_data = dict(llama_data)
        ollama_data.pop("slots")
        ollama_data["ollama_ps"] = [{"name": "a100-all:latest", "vram_gib": 24.5}]
        panel_ol = colab_llm._render_monitor_panel("llm-a100-1", ollama_data, "")
        self.assertIn("显存驻留: a100-all:latest (24.5 GiB)", panel_ol)

        parser = colab_llm.build_parser()
        mon_args = parser.parse_args(["monitor", "-s", "llm-g4-1", "--watch", "5"])
        self.assertEqual(mon_args.session, "llm-g4-1")
        self.assertEqual(mon_args.watch, 5)

    def test_idle_stop_metrics_parsing_and_shutdown_trigger(self) -> None:
        raw = (
            "# HELP llamacpp:prompt_tokens_total Total prompt tokens\n"
            "llamacpp:prompt_tokens_total 731916\n"
            "llamacpp:tokens_predicted_total 104609\n"
            "llamacpp:requests_processing 0\n"
            "llamacpp:requests_deferred 0\n"
        )
        parsed = colab_llm._parse_prometheus_metrics(raw)
        self.assertEqual(parsed["llamacpp:prompt_tokens_total"], 731916.0)
        self.assertEqual(parsed["llamacpp:tokens_predicted_total"], 104609.0)
        self.assertEqual(parsed["llamacpp:requests_processing"], 0.0)

        # Simulate: tick 1 active -> tick 2 idle past threshold -> confirm still idle -> calls colab stop!
        probes = [
            {"ok": True, "busy": True, "requests_processing": 1, "requests_deferred": 0, "prompt_tokens": 100.0, "predicted_tokens": 50.0, "busy_slots": 1, "total_slots": 2},
            {"ok": True, "busy": False, "requests_processing": 0, "requests_deferred": 0, "prompt_tokens": 100.0, "predicted_tokens": 50.0, "busy_slots": 0, "total_slots": 2},
            {"ok": True, "busy": False, "requests_processing": 0, "requests_deferred": 0, "prompt_tokens": 100.0, "predicted_tokens": 50.0, "busy_slots": 0, "total_slots": 2},
        ]
        clock = iter([0.0, 0.0, 0.0, 610.0, 615.0])
        stop_calls: list[tuple] = []

        def _fake_run_colab(*args, **kwargs):
            stop_calls.append(args)
            return "stopped"

        with (
            mock.patch.object(colab_llm, "_probe_api_activity", side_effect=probes),
            mock.patch.object(colab_llm, "run_colab", side_effect=_fake_run_colab),
            mock.patch.object(colab_llm, "query_usage", return_value=(2600.0, "Usage rate: 0.00/hr")),
            mock.patch.object(colab_llm.time, "monotonic", side_effect=lambda: next(clock)),
            mock.patch.object(colab_llm.time, "sleep", return_value=None),
        ):
            rc = colab_llm.main(
                ["idle-stop", "-s", "llm-test-idle", "--idle-minutes", "10", "--check-seconds", "5", "--keepalive-seconds", "0"]
            )
        self.assertEqual(rc, 0)
        self.assertIn(("stop", "-s", "llm-test-idle"), stop_calls)

    def test_gpu_pool_vram_ladder_direct_net_keepalive_doh_and_opencode_sync(self) -> None:
        import os
        import tempfile

        # 1. GPU pool parsing (H100 & G4 omit --high-mem; A100-80G enables --high-mem + 74 GiB)
        pool = colab_llm._parse_gpu_pool("H100,G4,A100-80G", default_gpu="G4")
        self.assertEqual([t["label"] for t in pool], ["H100", "G4", "A100-80G"])
        self.assertFalse(pool[0]["high_mem"])
        self.assertFalse(pool[1]["high_mem"])
        self.assertTrue(pool[2]["high_mem"])
        self.assertEqual(pool[2]["gpu"], "A100")
        self.assertEqual(pool[2]["min_vram_gb"], 74.0)
        with self.assertRaises(ValueError):
            colab_llm._parse_gpu_pool("V100", default_gpu="G4")

        # 2. Direct-network-first env strips local proxies unless COLAB_LLM_USE_PROXY=1
        with mock.patch.dict(os.environ, {"HTTPS_PROXY": "http://127.0.0.1:33210", "http_proxy": "http://127.0.0.1:33210"}, clear=False):
            direct_env = colab_llm._colab_env(direct=True)
            self.assertNotIn("HTTPS_PROXY", direct_env)
            self.assertNotIn("http_proxy", direct_env)
            proxy_env = colab_llm._colab_env(direct=False)
            self.assertEqual(proxy_env["HTTPS_PROXY"], "http://127.0.0.1:33210")

        # 3. VRAM safety ladder for G4 96GB & A100 80GB Engram deployments
        g4_ladder = remote_deploy._build_llamacpp_vram_ladder(2, 786432, "q8_0", 95.6, has_engram=True)
        self.assertEqual(g4_ladder[0], (2, 786432, 786432, "q8_0"))
        self.assertIn((2, 524288, 524288, "q8_0"), g4_ladder)
        self.assertIn((2, 262144, 262144, "auto"), g4_ladder)

        a100_ladder = remote_deploy._build_llamacpp_vram_ladder(2, 524288, "q8_0", 80.0, has_engram=True)
        self.assertEqual(a100_ladder[0], (2, 524288, 524288, "q8_0"))
        self.assertIn((2, 262144, 262144, "auto"), a100_ladder)
        self.assertIn((2, 131072, 131072, "q8_0"), a100_ladder)

        # 4. OpenCode config auto-sync preserves unrelated providers and updates context + label
        with tempfile.TemporaryDirectory() as td:
            oc_path = Path(td) / "opencode.json"
            oc_path.write_text(
                json.dumps(
                    {
                        "provider": {
                            "other": {"options": {"apiKey": "keep-me"}},
                            "colab-llm": {
                                "models": {
                                    "ds41-coder-unc": {
                                        "name": "DeepSeek-V4.1 (G4 96G, 768K, Vision)",
                                        "limit": {"context": 786432, "output": 65536},
                                    }
                                }
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            ok = colab_llm._sync_opencode_model("ds41-coder-unc", 262144, config_path=oc_path, gpu_label="A100 80G")
            self.assertTrue(ok)
            updated = json.loads(oc_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["provider"]["other"]["options"]["apiKey"], "keep-me")
            m = updated["provider"]["colab-llm"]["models"]["ds41-coder-unc"]
            self.assertEqual(m["limit"]["context"], 262144)
            self.assertIn("256K", m["name"])
            self.assertIn("A100 80G", m["name"])

        # 5. CLI parser exposes keepalive, adopt, and start reliability flags
        parser = colab_llm.build_parser()
        ka_args = parser.parse_args(["keepalive", "-s", "llm-a100-1", "--interval", "300", "--retries", "3", "--daemon"])
        self.assertEqual(ka_args.session, "llm-a100-1")
        self.assertEqual(ka_args.interval, 300.0)
        self.assertEqual(ka_args.retries, 3)
        self.assertTrue(ka_args.daemon)

        ad_args = parser.parse_args(["adopt", "-s", "llm-web-1", "--endpoint", "gpu-a100-hm-abc"])
        self.assertEqual(ad_args.session, "llm-web-1")
        self.assertEqual(ad_args.endpoint, "gpu-a100-hm-abc")

        st_args = parser.parse_args(
            [
                "start",
                "--preset",
                "g4-ds41-coder-unc",
                "--gpu-pool",
                "H100,G4,A100-80G",
                "--retry-503",
                "-1",
                "--keepalive",
                "--local-proxy-port",
                "8191",
                "--sync-opencode",
            ]
        )
        self.assertEqual(st_args.gpu_pool, "H100,G4,A100-80G")
        self.assertEqual(st_args.retry_503, -1)
        self.assertTrue(st_args.keepalive)
        self.assertTrue(st_args.sync_opencode)

        # 6. Cloudflare DoH helper returns True immediately for non-trycloudflare URLs
        self.assertTrue(colab_llm._wait_for_cloudflare_doh("https://llm.example.com", timeout_sec=1.0))


if __name__ == "__main__":
    unittest.main()
