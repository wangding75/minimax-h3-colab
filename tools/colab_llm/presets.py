# -*- coding: utf-8 -*-
"""GPU tier specs and scenario presets for Google Colab LLM deployment.

Covers three workflows across Colab Pro+/Ultra GPUs (L4 / A100 / G4):
  - re      : Reverse Engineering (IDA/Ghidra MCP + pseudo-C / assembly analysis)
  - code    : Software Engineering & IDE Agent (Cline / Roo Code / Aider / OpenCode)
  - writing : Chinese Creative Writing & DramaClaw Scriptwriting
"""
from __future__ import annotations

from typing import Any

ALLOWED_GPUS: tuple[str, ...] = ("L4", "A100", "G4")
ALLOWED_ENGINES: tuple[str, ...] = ("ollama", "vllm", "llamacpp")
ALLOWED_SCENARIOS: tuple[str, ...] = ("re", "code", "writing")

GPU_TIERS: dict[str, dict[str, Any]] = {
    "L4": {
        "label": "NVIDIA L4 (Ada Lovelace, 22.5 GB VRAM)",
        "min_vram_gb": 20.0,
        "min_cc": 8.0,
        "cu_per_hour": "1.5-2.7",
        "name_tokens": ("L4",),
    },
    "A100": {
        "label": "NVIDIA A100 (Ampere, 40/80 GB VRAM)",
        "min_vram_gb": 38.0,
        "min_cc": 8.0,
        "cu_per_hour": "5.0-8.0",
        "name_tokens": ("A100",),
    },
    "G4": {
        "label": "NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)",
        "min_vram_gb": 88.0,
        "min_cc": 8.0,
        "cu_per_hour": "6.7-10.0",
        "name_tokens": ("RTX PRO 6000", "BLACKWELL", "G4"),
    },
}

# Up to 9 curated presets across L4 / A100 / G4 (unique GPU+model pairs):
#   - All presets tuned to num_parallel=1 + maximum safe 100%-GPU context with Q8_0 KV Cache
#   - 6 merged base presets + 3 uncensored/abliterated non-Qwen presets
PRESETS: dict[str, dict[str, Any]] = {
    # ------------------------------------------------------------------ L4 (22.5 GiB)
    "l4-re-code": {
        "scenarios": ("re", "code"),
        "gpu": "L4",
        "engine": "ollama",
        "model": "qwen3-coder:30b",
        "alias": "l4-re-code",
        "num_ctx": 49152,
        "num_parallel": 1,
        "temperature": 0.15,
        "min_vram_gb": 20.0,
        "min_disk_gb": 28.0,
        "description": "L4 逆向 + Code 合并首选：Qwen3-Coder 30B-A3B MoE，单并发拉满 48K 上下文（~20.7/22.5 GiB 全显存）",
    },
    "l4-writing": {
        "scenarios": ("writing",),
        "gpu": "L4",
        "engine": "ollama",
        "model": "qwen3:30b-a3b",
        "alias": "l4-writing",
        "num_ctx": 40960,
        "num_parallel": 1,
        "temperature": 0.75,
        "repeat_penalty": 1.08,
        "min_vram_gb": 20.0,
        "min_disk_gb": 28.0,
        "description": "L4 写作首选：Qwen3 30B-A3B MoE，单并发拉满原生 40K 上下文（~20.3/22.5 GiB 全显存）",
    },
    # ------------------------------------------------------------------ A100 (40.0 GiB)
    "a100-all": {
        "scenarios": ("re", "code", "writing"),
        "gpu": "A100",
        "engine": "ollama",
        "model": "qwen3:32b",
        "alias": "a100-all",
        "num_ctx": 98304,
        "num_parallel": 1,
        "temperature": 0.2,
        "min_vram_gb": 38.0,
        "min_disk_gb": 35.0,
        "description": "A100 三合一主力：Qwen3 32B Dense，单并发拉满 96K 上下文（~34.1/40 GiB；写作可加 --temperature 0.75）",
    },
    "a100-gemma4-unc": {
        "scenarios": ("re", "code", "writing"),
        "gpu": "A100",
        "engine": "ollama",
        "model": "hf.co/mradermacher/gemma-4-31B-it-abliterated-GGUF:Q4_K_M",
        "alias": "a100-gemma4-unc",
        "num_ctx": 262144,
        "num_parallel": 1,
        "temperature": 0.3,
        "min_vram_gb": 38.0,
        "min_disk_gb": 30.0,
        "description": "A100 去审查全能（非千问）：Google Gemma 4 31B Dense (~18.7 GB)，单并发拉满原生 256K 上下文（~31/40 GiB）",
    },
    # ------------------------------------------------------------------ G4 (95.6 GiB Blackwell)
    "g4-re": {
        "scenarios": ("re",),
        "gpu": "G4",
        "engine": "ollama",
        "model": "gpt-oss:120b",
        "alias": "g4-re",
        "num_ctx": 131072,
        "num_parallel": 1,
        "temperature": 0.15,
        "min_vram_gb": 88.0,
        "min_disk_gb": 85.0,
        "description": "G4 96GB 逆向旗舰：OpenAI GPT-OSS 120B 原版，单并发拉满原生 128K 上下文 + 三档思考",
    },
    "g4-gpt-oss-unc": {
        "scenarios": ("re",),
        "gpu": "G4",
        "engine": "llamacpp",
        "model": "mradermacher/gpt-oss-120b-abliterated-GGUF:Q4_K_M",
        "alias": "g4-gpt-oss-unc",
        "num_ctx": 131072,
        "num_parallel": 1,
        "temperature": 0.15,
        "min_vram_gb": 88.0,
        "min_disk_gb": 105.0,
        "description": "G4 96GB 去审查逆向天花板：GPT-OSS 120B (~88 GB 分片走 llama.cpp)，单并发拉满原生 128K 上下文",
    },
    "g4-deepseek-unc": {
        "scenarios": ("re", "code"),
        "gpu": "G4",
        "engine": "ollama",
        "model": "hf.co/bartowski/huihui-ai_DeepSeek-R1-Distill-Llama-70B-abliterated-GGUF:Q4_K_M",
        "alias": "g4-deepseek-unc",
        "num_ctx": 131072,
        "num_parallel": 1,
        "temperature": 0.2,
        "min_vram_gb": 88.0,
        "min_disk_gb": 55.0,
        "description": "G4 96GB 去审查深度推理（Llama 3.3 底座非千问）：DeepSeek-R1 70B，单并发拉满原生 128K 上下文",
    },
    "g4-code": {
        "scenarios": ("code",),
        "gpu": "G4",
        "engine": "ollama",
        "model": "qwen3-coder-next",
        "alias": "g4-code",
        "num_ctx": 262144,
        "num_parallel": 1,
        "temperature": 0.15,
        "min_vram_gb": 88.0,
        "min_disk_gb": 70.0,
        "description": "G4 96GB Code 旗舰：Qwen3-Coder-Next 80B-A3B，单并发拉满原生 256K 仓库级上下文",
    },
    "g4-writing": {
        "scenarios": ("writing",),
        "gpu": "G4",
        "engine": "ollama",
        "model": "qwen3:32b-q8_0",
        "alias": "g4-writing",
        "num_ctx": 131072,
        "num_parallel": 1,
        "temperature": 0.75,
        "repeat_penalty": 1.08,
        "min_vram_gb": 88.0,
        "min_disk_gb": 50.0,
        "description": "G4 96GB 写作旗舰：近无损 Q8_0 Dense 32B，单并发拉满 128K 整季剧本设定集",
    },
}


def get_preset(name: str) -> dict[str, Any]:
    key = str(name or "").strip().lower()
    if key not in PRESETS:
        valid = ", ".join(PRESETS)
        raise KeyError(f"Unknown preset {name!r}. Available presets: {valid}")
    out = dict(PRESETS[key])
    out["name"] = key
    return out


def list_presets(
    *,
    scenario: str | None = None,
    gpu: str | None = None,
    engine: str | None = None,
) -> list[dict[str, Any]]:
    sc = str(scenario or "").strip().lower() or None
    gp = str(gpu or "").strip().upper() or None
    eng = str(engine or "").strip().lower() or None
    items: list[dict[str, Any]] = []
    for name, cfg in PRESETS.items():
        if sc and sc not in cfg["scenarios"]:
            continue
        if gp and cfg["gpu"] != gp:
            continue
        if eng and cfg["engine"] != eng:
            continue
        row = dict(cfg)
        row["name"] = name
        items.append(row)
    return items
