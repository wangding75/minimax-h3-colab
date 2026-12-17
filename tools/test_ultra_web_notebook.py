# -*- coding: utf-8 -*-
"""Verification tests for MiniMax_H3_Ultra_Web.ipynb (G4 96GB / H100 80GB uncensored BF16 + Basic features)."""
from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest
import urllib.request
import warnings
from pathlib import Path
from unittest import mock

from tools import h3_openai_image_api as img_api

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = REPO_ROOT / "MiniMax_H3_Ultra_Web.ipynb"


def _load_nb() -> dict:
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def _exec_defs_from_source(source: str, ns: dict) -> dict:
    """Execute imports, top-level constant assignments, and function defs without running side effects."""
    tree = ast.parse(source)
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            selected.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if targets and all(
                name.isupper()
                or name in ("VIDEO_PRESET", "INSTALL_IMAGE", "INSTALL_IMAGE_UPSAMPLER", "VRAM_PROFILE")
                for name in targets
            ):
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, "<ultra_web_defs>", "exec"), ns)
    return ns


class UltraWebNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nb = _load_nb()
        cls.code_cells = [c["source"] for c in cls.nb["cells"] if c["cell_type"] == "code"]
        cls.ns: dict = {}
        # Cell indices in code_cells: 0=C1, 1=C2, 2=C3, 3=C4, 4=C5, 5=C5B, 6=C6, 7=C7
        _exec_defs_from_source(cls.code_cells[0], cls.ns)
        _exec_defs_from_source(cls.code_cells[2], cls.ns)
        _exec_defs_from_source(cls.code_cells[5], cls.ns)

    def test_notebook_structure_metadata_and_clean_compile(self) -> None:
        self.assertEqual(self.nb["metadata"]["colab"]["gpuType"], "G4")
        self.assertEqual(len(self.nb["cells"]), 9)
        self.assertEqual(len(self.code_cells), 8)
        self.assertEqual(self.ns["VIDEO_PRESET"], "triprism_uncensored")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SyntaxWarning)
            for idx, src in enumerate(self.code_cells):
                compile(src, f"MiniMax_H3_Ultra_Web.ipynb:code{idx}", "exec")
        syntax_warnings = [w for w in caught if issubclass(w.category, SyntaxWarning)]
        self.assertEqual(syntax_warnings, [], f"Unexpected SyntaxWarnings: {syntax_warnings}")

    def test_selected_weights_uncensored_and_official_presets(self) -> None:
        selected_weights = self.ns["selected_weights"]
        resolve_download_dir = self.ns["resolve_download_dir"]
        models_dir = self.ns["MODELS"]
        gib = self.ns["GIB"]

        # Default preset: triprism_uncensored
        tri_video = selected_weights(include_image=False, include_upsampler=False, video_preset="triprism_uncensored")
        self.assertEqual(len(tri_video), 4)
        self.assertIn(
            "diffusion_models/Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_bf16.safetensors",
            tri_video,
        )
        self.assertIn(
            "text_encoders/qwen3vl_32b_minimax_h3_ultra_uncensored_heretic_int8_convrot.safetensors",
            tri_video,
        )
        self.assertNotIn("loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", tri_video)
        self.assertAlmostEqual(sum(s for _, _, _, s in tri_video.values()) / gib, 67.5, delta=0.1)

        tri_with_img = selected_weights(include_image=True, include_upsampler=False, video_preset="triprism_uncensored")
        self.assertEqual(len(tri_with_img), 8)
        self.assertIn("diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors", tri_with_img)
        self.assertIn("loras/p-h3-image_lora_bf16.safetensors", tri_with_img)
        self.assertIn("text_encoders/p-h3-image_text_encoder_bf16.safetensors", tri_with_img)
        self.assertIn("vae/p-h3-image_vae_bf16.safetensors", tri_with_img)
        self.assertAlmostEqual(sum(s for _, _, _, s in tri_with_img.values()) / gib, 120.5, delta=0.1)

        tri_with_up = selected_weights(include_image=True, include_upsampler=True, video_preset="triprism_uncensored")
        self.assertEqual(len(tri_with_up), 9)
        self.assertIn(
            "text_encoders/p-h3-image_prompt_upsampler_heretic_int8_convrot.safetensors",
            tri_with_up,
        )
        self.assertAlmostEqual(sum(s for _, _, _, s in tri_with_up.values()) / gib, 131.15, delta=0.1)

        # Fallback preset: official
        off_video = selected_weights(include_image=False, include_upsampler=False, video_preset="official")
        self.assertEqual(len(off_video), 5)
        self.assertAlmostEqual(sum(s for _, _, _, s in off_video.values()) / gib, 70.0, delta=0.1)

        off_with_img = selected_weights(include_image=True, include_upsampler=False, video_preset="official")
        self.assertEqual(len(off_with_img), 8)
        self.assertAlmostEqual(sum(s for _, _, _, s in off_with_img.values()) / gib, 85.5, delta=0.1)

        off_with_up = selected_weights(include_image=True, include_upsampler=True, video_preset="official")
        self.assertEqual(len(off_with_up), 9)
        self.assertIn("text_encoders/p-h3-image_prompt_upsampler_bf16.safetensors", off_with_up)
        self.assertAlmostEqual(sum(s for _, _, _, s in off_with_up.values()) / gib, 103.5, delta=0.1)

        # Remote filename -> local download dir resolution
        self.assertEqual(
            resolve_download_dir(
                "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
                "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
            ),
            models_dir,
        )
        self.assertEqual(
            resolve_download_dir(
                "diffusion_models/Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_bf16.safetensors",
                "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_bf16.safetensors",
            ),
            models_dir / "diffusion_models",
        )
        with self.assertRaises(ValueError):
            resolve_download_dir("diffusion_models/a.safetensors", "other/a.safetensors")

    def test_profile_args_and_gpu_driver_guard(self) -> None:
        profile_args = self.ns["profile_args"]
        check_gpu = self.ns["check_gpu"]

        self.assertEqual(profile_args("balanced"), ["--reserve-vram", "3"])
        self.assertEqual(profile_args("high_vram"), ["--reserve-vram", "3", "--highvram"])
        with self.assertRaises(ValueError):
            profile_args("low_vram")

        self.assertEqual(
            check_gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 12.0, 580.65.06"),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 97887, "12.0", "580.65.06"),
        )
        self.assertEqual(
            check_gpu("NVIDIA H100 80GB HBM3, 81559, 9.0, 590.12"),
            ("NVIDIA H100 80GB HBM3", 81559, "9.0", "590.12"),
        )

        with self.assertRaisesRegex(RuntimeError, "A100 仅 40GB"):
            check_gpu("NVIDIA A100-SXM4-40GB, 40960, 8.0, 580.65.06")
        with self.assertRaisesRegex(RuntimeError, "70 GiB"):
            check_gpu("NVIDIA L4, 23034, 8.9, 580.65.06")
        with self.assertRaisesRegex(RuntimeError, "70 GiB"):
            check_gpu("Tesla T4, 15360, 7.5, 580.65.06")
        with self.assertRaisesRegex(RuntimeError, "CUDA 13"):
            check_gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 12.0, 550.90.07")

    def test_tunnel_settings_and_rate_limit_detection(self) -> None:
        normalize_hostname = self.ns["normalize_hostname"]
        resolve_tunnel_settings = self.ns["resolve_tunnel_settings"]
        is_quick_rate_limited = self.ns["is_quick_rate_limited"]

        self.assertEqual(normalize_hostname("https://Comfy.Example.com/"), "comfy.example.com")
        self.assertEqual(normalize_hostname("h3.my-domain.io"), "h3.my-domain.io")
        for bad in ("", "localhost", "comfy.example.com:8188", "comfy.example.com/path", "bad_host.com"):
            with self.assertRaises(ValueError):
                normalize_hostname(bad)

        with self.assertRaises(RuntimeError):
            resolve_tunnel_settings("named", "comfy.example.com", form_token="", env_token="")
        with self.assertRaises(ValueError):
            resolve_tunnel_settings("named", "", form_token="tok-123")
        self.assertEqual(
            resolve_tunnel_settings("named", "https://comfy.example.com/", env_token="tok-123"),
            ("named", "https://comfy.example.com", "tok-123"),
        )

        self.assertEqual(resolve_tunnel_settings("auto", "", env_token=""), ("quick", "", ""))
        self.assertEqual(resolve_tunnel_settings("auto", "", env_token="tok-123"), ("named", "", "tok-123"))
        self.assertEqual(
            resolve_tunnel_settings("auto", "h3.example.com", form_token="tok-456"),
            ("named", "https://h3.example.com", "tok-456"),
        )
        self.assertEqual(resolve_tunnel_settings("quick", "h3.example.com", env_token="tok-123"), ("quick", "", ""))

        normal_log = (
            "2026-12-14T10:34:29Z INF Registered tunnel connection connIndex=0 "
            "connection=a1b429c3-1234-4567-89ab-cdef01234567 ip=198.41.192.47 port=42911\n"
            "https://fast-cat-429.trycloudflare.com\n"
        )
        self.assertFalse(is_quick_rate_limited(normal_log))
        self.assertTrue(is_quick_rate_limited("failed to request quick Tunnel: 429 Too Many Requests"))
        self.assertTrue(is_quick_rate_limited("ERR status_code=429 retrying"))
        self.assertTrue(is_quick_rate_limited("error code: 1015"))

    def test_launch_flags_bug_fixes_and_security(self) -> None:
        c1_src, c2_src, _, c4_src, _, c5b_src, c6_src, c7_src = self.code_cells

        # C1 bug fixes: uninstall old torch before cu130 install + hard assert CUDA 13 + RAM check + no deprecated xet env
        self.assertIn("uninstall", c1_src)
        self.assertIn("cu130", c1_src)
        self.assertIn("PyTorch CUDA 13 校验失败", c1_src)
        self.assertIn("get_system_ram_gib", c1_src)
        self.assertNotIn("HF_XET_CHUNK_CACHE_SIZE_BYTES", c1_src)
        self.assertIn("COMFY_PID_FILE", c1_src)
        self.assertIn("stop_pid_file", c1_src)

        # C2 bug fixes: copyfile for Drive FUSE + resolve_download_dir
        self.assertIn("shutil.copyfile", c2_src)
        self.assertNotIn("shutil.copy2", c2_src)
        self.assertIn("resolve_download_dir", c2_src)

        # C4 wires Scheme A official FL2VA BF16 to OpenAI API + PID file + CORS + compression + Drive output
        self.assertNotIn("--disable-all-custom-nodes", c4_src)
        self.assertIn("--enable-cors-header", c4_src)
        self.assertIn("--enable-compress-response-body", c4_src)
        self.assertIn("--output-directory", c4_src)
        self.assertIn("H3_IMAGE_UNET='minimax_h3_fl2va_pruned_bf16.safetensors'", c4_src)
        self.assertIn("H3_IMAGE_LORA='p-h3-image_lora_bf16.safetensors'", c4_src)
        self.assertIn("H3_IMAGE_CLIP='p-h3-image_text_encoder_bf16.safetensors'", c4_src)
        self.assertIn("H3_IMAGE_VAE='p-h3-image_vae_bf16.safetensors'", c4_src)
        self.assertIn("COMFY_PID_FILE.write_text", c4_src)
        self.assertIn("H3_API_KEY", c4_src)

        # C5B passes token via env['TUNNEL_TOKEN'], never CLI --token, records PID, warns on direct browser 401
        self.assertIn("env['TUNNEL_TOKEN'] = token", c5b_src)
        self.assertNotIn("'--token'", c5b_src)
        self.assertIn("TUNNEL_PID_FILE.write_text", c5b_src)
        self.assertIn("local_proxy.py set", c5b_src)
        self.assertIn("401", c5b_src)

        # C6 standalone imports & C7 PID-file orphan cleanup
        self.assertIn("import itertools, json, os, subprocess, time", c6_src)
        self.assertIn("_fallback_stop_pid_file", c7_src)

    def test_openai_image_api_accepts_scheme_a_bf16_env(self) -> None:
        env_overrides = {
            "H3_IMAGE_UNET": "minimax_h3_fl2va_pruned_bf16.safetensors",
            "H3_IMAGE_LORA": "p-h3-image_lora_bf16.safetensors",
            "H3_IMAGE_CLIP": "p-h3-image_text_encoder_bf16.safetensors",
            "H3_IMAGE_VAE": "p-h3-image_vae_bf16.safetensors",
        }
        with mock.patch.dict(os.environ, env_overrides, clear=False):
            with tempfile.TemporaryDirectory() as td:
                mdir = Path(td)
                for folder, fname in [
                    ("diffusion_models", env_overrides["H3_IMAGE_UNET"]),
                    ("loras", env_overrides["H3_IMAGE_LORA"]),
                    ("text_encoders", env_overrides["H3_IMAGE_CLIP"]),
                    ("vae", env_overrides["H3_IMAGE_VAE"]),
                ]:
                    p = mdir / folder / fname
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"ok")
                status = img_api.check_required_weights(mdir)
                self.assertTrue(status["ready"], status)
                graph = img_api.build_ph3_workflow(prompt="test", width=1024, height=1024, seed=42)
                self.assertEqual(graph["iu"]["inputs"]["unet_name"], env_overrides["H3_IMAGE_UNET"])
                self.assertEqual(graph["ilo"]["inputs"]["lora_name"], env_overrides["H3_IMAGE_LORA"])
                self.assertEqual(graph["il"]["inputs"]["clip_name"], env_overrides["H3_IMAGE_CLIP"])
                self.assertEqual(graph["iv"]["inputs"]["vae_name"], env_overrides["H3_IMAGE_VAE"])

    def test_live_pinned_video_and_image_workflow_preparation(self) -> None:
        prepare_video = self.ns["prepare_video_workflow"]
        prepare_image = self.ns["prepare_image_workflow"]
        template_rev = self.ns["TEMPLATE_REV"]
        ph3_repo = self.ns["PH3_REPO"]
        ph3_rev = self.ns["PH3_REV"]
        model_rev = self.ns["MODEL_REV"]
        triprism_rev = self.ns["TRIPRISM_REV"]
        heretic_te_rev = self.ns["HERETIC_TE_REV"]
        heretic_up_rev = self.ns["HERETIC_UP_REV"]

        try:
            for kind in ("t2v", "i2v"):
                url = f"https://raw.githubusercontent.com/Comfy-Org/workflow_templates/{template_rev}/templates/video_minimax_h3_{kind}.json"
                raw = json.loads(urllib.request.urlopen(url, timeout=30).read())

                # 1. Default preset: triprism_uncensored (baked 8-step TurboFusion, external Turbo LoRA disabled)
                g_tri = prepare_video(json.loads(json.dumps(raw)), kind, video_preset="triprism_uncensored")
                dumped_tri = json.dumps(g_tri)
                self.assertIn("Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_bf16.safetensors", dumped_tri)
                self.assertIn("qwen3vl_32b_minimax_h3_ultra_uncensored_heretic_int8_convrot.safetensors", dumped_tri)
                self.assertIn("minimax_h3_video_vae_fp16.safetensors", dumped_tri)
                self.assertIn(triprism_rev, dumped_tri)
                self.assertIn(heretic_te_rev, dumped_tri)
                self.assertIn(f"video/UltraWeb-{kind.upper()}", dumped_tri)

                sg, = g_tri["definitions"]["subgraphs"]
                root, = (n for n in g_tri["nodes"] if n["type"] == sg["id"])
                self.assertIs(root["widgets_values_named"]["value"], False)
                self.assertEqual(root["widgets_values_named"]["strength_model_1"], 0.0)
                self.assertEqual(root["widgets_values_named"]["value_2"], 8)

                lora_node, = (n for n in sg["nodes"] if n["type"] == "LoraLoaderModelOnly")
                unet_node, = (n for n in sg["nodes"] if n["type"] == "UNETLoader")
                sampler_node, = (n for n in sg["nodes"] if n["type"] == "KSamplerSelect")
                self.assertEqual(lora_node["mode"], 2)
                self.assertNotIn("models", lora_node.get("properties") or {})
                self.assertEqual(sampler_node["widgets_values"], ["euler"])
                # Verify no subgraph link comes from the muted LoraLoaderModelOnly and Steps on_false uses 8-step value_2
                self.assertFalse(any(lk["origin_id"] == lora_node["id"] for lk in sg["links"]))
                model_sw = next(
                    n for n in sg["nodes"]
                    if n["type"] == "ComfySwitchNode" and "Model" in str(n.get("title") or "")
                )
                for inp in model_sw["inputs"]:
                    if inp["name"] in ("on_false", "on_true"):
                        lk = next(x for x in sg["links"] if x["id"] == inp["link"])
                        self.assertEqual(lk["origin_id"], unet_node["id"])
                steps_sw = next(
                    n for n in sg["nodes"]
                    if n["type"] == "ComfySwitchNode" and "Steps" in str(n.get("title") or "")
                )
                steps_origins = {
                    next(x for x in sg["links"] if x["id"] == inp["link"])["origin_id"]
                    for inp in steps_sw["inputs"]
                    if inp["name"] in ("on_false", "on_true")
                }
                self.assertEqual(len(steps_origins), 1)

                # 2. Fallback preset: official
                g_off = prepare_video(json.loads(json.dumps(raw)), kind, video_preset="official")
                dumped_off = json.dumps(g_off)
                self.assertIn("minimax_h3_fl2va_pruned_bf16.safetensors", dumped_off)
                self.assertIn("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", dumped_off)
                self.assertIn("minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", dumped_off)
                sg_off, = g_off["definitions"]["subgraphs"]
                root_off, = (n for n in g_off["nodes"] if n["type"] == sg_off["id"])
                self.assertIs(root_off["widgets_values_named"]["value"], True)

            for kind, src_name in [
                ("t2i", "p-image-oss_lora_text_to_image.json"),
                ("edit", "p-image-oss_lora_edit.json"),
            ]:
                url = f"https://huggingface.co/{ph3_repo}/resolve/{ph3_rev}/workflows/{src_name}"
                raw = json.loads(urllib.request.urlopen(url, timeout=30).read())

                # Default: triprism_uncensored + has_upsampler=False -> still binds official FL2VA BF16!
                g_no_up = prepare_image(json.loads(json.dumps(raw)), kind, has_upsampler=False, video_preset="triprism_uncensored")
                dumped_no_up = json.dumps(g_no_up)
                self.assertIn("minimax_h3_fl2va_pruned_bf16.safetensors", dumped_no_up)
                self.assertNotIn("TriPRISM", dumped_no_up)
                self.assertNotIn("p-h3-image_prompt_upsampler", dumped_no_up)
                self.assertIn(model_rev, dumped_no_up)
                self.assertIn(ph3_rev, dumped_no_up)
                switches = [n for n in g_no_up["nodes"] if n.get("type") == "ComfySwitchNode"]
                self.assertTrue(switches and all(n["widgets_values"] == [False] for n in switches))

                # Optional Heretic Upsampler (10.7 GiB INT8 ConvRot)
                g_heretic_up = prepare_image(json.loads(json.dumps(raw)), kind, has_upsampler=True, video_preset="triprism_uncensored")
                dumped_hup = json.dumps(g_heretic_up)
                self.assertIn("p-h3-image_prompt_upsampler_heretic_int8_convrot.safetensors", dumped_hup)
                self.assertIn(heretic_up_rev, dumped_hup)
                switches_hup = [n for n in g_heretic_up["nodes"] if n.get("type") == "ComfySwitchNode"]
                self.assertTrue(switches_hup and all(n["widgets_values"] == [True] for n in switches_hup))

                # Official BF16 Upsampler under official preset
                g_off_up = prepare_image(json.loads(json.dumps(raw)), kind, has_upsampler=True, video_preset="official")
                dumped_oup = json.dumps(g_off_up)
                self.assertIn("p-h3-image_prompt_upsampler_bf16.safetensors", dumped_oup)
        except OSError as exc:
            self.skipTest(f"Network unavailable for live template verification: {exc}")


if __name__ == "__main__":
    unittest.main()
