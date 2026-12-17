# -*- coding: utf-8 -*-
"""GPU tier specs and scenario presets for Google Colab LLM deployment.

Covers three workflows across Colab Pro+/Ultra GPUs (L4 / A100 / G4):
  - re      : Reverse Engineering (IDA/Ghidra MCP + pseudo-C / assembly analysis)
  - code    : Software Engineering & IDE Agent (Cline / Roo Code / Aider / OpenCode)
  - writing : Chinese Creative Writing & DramaClaw Scriptwriting
"""
from __future__ import annotations

from typing import Any

ALLOWED_GPUS: tuple[str, ...] = ("L4", "A100", "H100", "G4")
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
        "cu_per_hour": "9.6-13.1",
        "name_tokens": ("A100",),
    },
    "H100": {
        "label": "NVIDIA H100 (Hopper, 80 GB HBM3 VRAM)",
        "min_vram_gb": 74.0,
        "min_cc": 9.0,
        "cu_per_hour": "11.0-15.0",
        "name_tokens": ("H100",),
    },
    "G4": {
        "label": "NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM)",
        "min_vram_gb": 88.0,
        "min_cc": 8.0,
        "cu_per_hour": "12.35",
        "name_tokens": ("RTX PRO 6000", "BLACKWELL", "G4"),
    },
}

# Curated full-performance presets across L4 / A100 (40G & 80G) / G4 (96G):
#   - num_parallel=0 means AUTO / unrestricted (do NOT force OLLAMA_NUM_PARALLEL=1; Ollama auto-scales up to 4
#     concurrent slots when VRAM fits, and llama-server uses 4 unified-KV slots sharing the full context pool).
#     Only set explicit num_parallel (e.g. 2) where 2 slots fit 100% GPU but Ollama's 4->1 auto heuristic would drop to 1.
#   - High-throughput Prefill batching: num_batch=1024 (L4) / 2048 (A100/G4 Ollama) / 4096+ub2048 (llama.cpp)
#   - Best verified single-file quants per VRAM tier (Q5_K_S for 70B, Q4_K_L for 80B MoE, native MXFP4_MOE for GPT-OSS 120B, Q8_0 for 24B/31B)
#   - Official per-model sampling defaults (temperature / top_p / repeat_penalty)
#   - Every (gpu, model) pair is unique; A100 80G presets enforce min_vram_gb=74.0
PRESETS: dict[str, dict[str, Any]] = {
    # ------------------------------------------------------------------ L4 (22.5 GiB)
    "l4-re-code": {
        "scenarios": ("re", "code"),
        "gpu": "L4",
        "engine": "ollama",
        "model": "qwen3-coder:30b",
        "alias": "l4-re-code",
        "num_ctx": 49152,
        "num_parallel": 0,
        "num_batch": 1024,
        "kv_cache_type": "q8_0",
        "temperature": 0.2,
        "top_p": 0.95,
        "min_vram_gb": 20.0,
        "min_disk_gb": 28.0,
        "description": "L4 逆向 + Code 合并首选：Qwen3-Coder 30B-A3B MoE，48K + 并发自动（不限死单并发，num_batch=1024）",
    },
    "l4-writing": {
        "scenarios": ("writing",),
        "gpu": "L4",
        "engine": "ollama",
        "model": "qwen3:30b-a3b",
        "alias": "l4-writing",
        "num_ctx": 40960,
        "num_parallel": 0,
        "num_batch": 1024,
        "kv_cache_type": "q8_0",
        "temperature": 0.75,
        "top_p": 0.95,
        "repeat_penalty": 1.08,
        "min_vram_gb": 20.0,
        "min_disk_gb": 28.0,
        "description": "L4 写作首选：Qwen3 30B-A3B MoE，40K + 并发自动（num_batch=1024, KV=q8_0）",
    },
    # ------------------------------------------------------------------ A100 (40G & 80G Ultra)
    "a100-all": {
        "scenarios": ("re", "code", "writing"),
        "gpu": "A100",
        "engine": "ollama",
        "model": "qwen3:32b",
        "alias": "a100-all",
        "num_ctx": 98304,
        "num_parallel": 0,
        "num_batch": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.25,
        "top_p": 0.95,
        "min_vram_gb": 38.0,
        "min_disk_gb": 35.0,
        "description": "A100 40G/80G 常规三合一：Qwen3 32B Dense，96K + 并发自动（80G 自动多并发，num_batch=2048）",
    },
    "a100-gemma4-unc": {
        "scenarios": ("re", "code", "writing"),
        "gpu": "A100",
        "engine": "ollama",
        "model": "hf.co/mradermacher/gemma-4-31B-it-abliterated-GGUF:Q4_K_M",
        "alias": "a100-gemma4-unc",
        "num_ctx": 262144,
        "num_parallel": 0,
        "num_batch": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.3,
        "top_p": 0.95,
        "repeat_penalty": 1.05,
        "min_vram_gb": 38.0,
        "min_disk_gb": 30.0,
        "description": "A100 40G/80G 去审查 Gemma 4 31B（Q4_K_M 17.4 GiB），256K + 并发自动（80G 自动解锁 4 并发）",
    },
    "a100-gemma4-unc-q8": {
        "scenarios": ("re", "code", "writing"),
        "gpu": "A100",
        "engine": "ollama",
        "model": "hf.co/mradermacher/gemma-4-31B-it-abliterated-GGUF:Q8_0",
        "alias": "a100-gemma4-unc-q8",
        "num_ctx": 262144,
        "num_parallel": 0,
        "num_batch": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.3,
        "top_p": 0.95,
        "repeat_penalty": 1.05,
        "min_vram_gb": 74.0,
        "min_disk_gb": 42.0,
        "description": "A100 80G 满血去审查 Gemma 4 31B（Q8_0 近无损 30.4 GiB），256K + 并发自动（80G 自动 4 并发，~72/80 GiB）",
    },
    "a100-80g-coder-unc": {
        "scenarios": ("re", "code"),
        "gpu": "A100",
        "engine": "ollama",
        "model": "hf.co/bartowski/huihui-ai_Qwen3-Coder-Next-abliterated-GGUF:Q4_K_L",
        "alias": "a100-80g-coder-unc",
        "num_ctx": 262144,
        "num_parallel": 0,
        "num_batch": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.2,
        "top_p": 0.95,
        "min_vram_gb": 74.0,
        "min_disk_gb": 60.0,
        "description": "A100 80G 去审查 Code+逆向旗舰：Qwen3-Coder-Next 80B-A3B Q4_K_L（45.4 GiB），256K + 自动 4 并发（~58/80 GiB）+ 极速吐字",
    },
    "a100-80g-devstral-unc": {
        "scenarios": ("re", "code"),
        "gpu": "A100",
        "engine": "ollama",
        "model": "hf.co/mradermacher/Devstral-Small-2-24B-Instruct-abliterated-GGUF:Q8_0",
        "alias": "a100-80g-devstral-unc",
        "num_ctx": 262144,
        "num_parallel": 2,
        "num_batch": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.15,
        "top_p": 0.95,
        "min_vram_gb": 74.0,
        "min_disk_gb": 35.0,
        "description": "A100 80G 非千问去审查 Code+逆向：Mistral Devstral 24B Q8_0（23.3 GiB），256K × 2 并发全显存（~63/80 GiB）",
    },
    "a100-80g-ds41-coder-unc": {
        "scenarios": ("re", "code"),
        "gpu": "A100",
        "engine": "llamacpp",
        "model": "Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF:IQ2_XXS",
        "alias": "ds41-coder-unc",
        "num_ctx": 262144,
        "num_parallel": 2,
        "num_batch": 4096,
        "ubatch_size": 2048,
        "kv_cache_type": "auto",
        "temperature": 0.6,
        "top_p": 0.95,
        "min_vram_gb": 74.0,
        "min_ram_gb": 130.0,
        "min_disk_gb": 175.0,
        "description": "🏆 A100 80G 2026 逆向/Code 零损去审查旗舰：DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder（67.2G 骨干进显存 + 103G Engram 内存常驻 + 视觉 mmproj），2 并发共享 256K 池（实测 ~75.2/80G, 52 tok/s）",
    },
    "a100-80g-gpt-oss-unc": {
        "scenarios": ("re",),
        "gpu": "A100",
        "engine": "llamacpp",
        "model": "mradermacher/gpt-oss-120b-abliterated-GGUF:MXFP4_MOE",
        "alias": "a100-80g-gpt-oss-unc",
        "num_ctx": 131072,
        "num_parallel": 0,
        "num_batch": 4096,
        "ubatch_size": 2048,
        "kv_cache_type": "f16",
        "temperature": 0.3,
        "top_p": 0.95,
        "min_vram_gb": 74.0,
        "min_disk_gb": 75.0,
        "description": "A100 80G 非千问去审查逆向天花板：GPT-OSS 120B 原生 MXFP4_MOE（59.0 GiB），128K 无损 f16 共享池 × 4 并发 + b=4096/ub=2048",
    },
    "a100-80g-kimi-dev-72b-unc": {
        "scenarios": ("re", "code"),
        "gpu": "A100",
        "engine": "ollama",
        "model": "hf.co/mradermacher/Kimi-Dev-72B-abliterated-GGUF:Q4_K_M",
        "alias": "a100-80g-kimi-dev-72b-unc",
        "num_ctx": 131072,
        "num_parallel": 0,
        "num_batch": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.2,
        "top_p": 0.95,
        "repeat_penalty": 1.05,
        "min_vram_gb": 74.0,
        "min_disk_gb": 60.0,
        "description": "A100 80G 72B 代码/逆向专精去审查：Moonshot Kimi-Dev 72B Q4_K_M（44.2 GiB），128K + 并发自动 + num_batch=2048",
    },
    "a100-80g-deepseek-70b-unc": {
        "scenarios": ("re", "code"),
        "gpu": "A100",
        "engine": "ollama",
        "model": "hf.co/bartowski/huihui-ai_DeepSeek-R1-Distill-Llama-70B-abliterated-GGUF:Q5_K_S",
        "alias": "a100-80g-deepseek-70b-unc",
        "num_ctx": 131072,
        "num_parallel": 0,
        "num_batch": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.6,
        "top_p": 0.95,
        "repeat_penalty": 1.05,
        "min_vram_gb": 74.0,
        "min_disk_gb": 60.0,
        "description": "A100 80G 70B 非千问去审查深度推理：DeepSeek-R1 Llama 70B Q5_K_S（45.3 GiB），官方 temp=0.6/top_p=0.95 + 128K + 并发自动",
    },
    "a100-80g-llama-70b-unc": {
        "scenarios": ("re", "code"),
        "gpu": "A100",
        "engine": "ollama",
        "model": "hf.co/bartowski/Llama-3.3-70B-Instruct-abliterated-GGUF:Q5_K_S",
        "alias": "a100-80g-llama-70b-unc",
        "num_ctx": 131072,
        "num_parallel": 0,
        "num_batch": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.2,
        "top_p": 0.9,
        "repeat_penalty": 1.05,
        "min_vram_gb": 74.0,
        "min_disk_gb": 60.0,
        "description": "A100 80G 70B 非千问去审查工程主力：Meta Llama 3.3 70B Q5_K_S（45.3 GiB），128K + 并发自动 + num_batch=2048",
    },
    # ------------------------------------------------------------------ H100 (80 GiB Hopper HBM3)
    "h100-ds41-coder-unc": {
        "scenarios": ("re", "code", "writing"),
        "gpu": "H100",
        "engine": "llamacpp",
        "model": "Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF:IQ2_XXS",
        "alias": "ds41-coder-unc",
        "num_ctx": 262144,
        "num_parallel": 2,
        "num_batch": 4096,
        "ubatch_size": 2048,
        "kv_cache_type": "auto",
        "temperature": 0.6,
        "top_p": 0.95,
        "min_vram_gb": 74.0,
        "min_ram_gb": 130.0,
        "min_disk_gb": 175.0,
        "description": "🏆 H100 80G HBM3 旗舰：DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder（原生 sm_90 编译 + 103G Engram 内存常驻 + 视觉 mmproj），2 并发共享 256K 池（3.35 TB/s HBM3 极速吐字）",
    },
    # ------------------------------------------------------------------ G4 (95.6 GiB Blackwell)
    "g4-ds41-coder-unc": {
        "scenarios": ("re", "code"),
        "gpu": "G4",
        "engine": "llamacpp",
        "model": "Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF:IQ2_XXS",
        "alias": "ds41-coder-unc",
        "num_ctx": 786432,
        "num_parallel": 2,
        "num_batch": 4096,
        "ubatch_size": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.6,
        "top_p": 0.95,
        "min_vram_gb": 88.0,
        "min_ram_gb": 130.0,
        "min_disk_gb": 175.0,
        "description": "🏆 G4 96GB 2026 逆向/Code 零损去审查旗舰：DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder（67.2G 骨干进显存 + 103G Engram 内存常驻 + 视觉 mmproj），2 并发共享 768K 池 KV=q8_0（实测 ~88.8/95.6G, 70+ tok/s）",
    },
    "g4-qwen35-122b-unc": {
        "scenarios": ("re", "code", "writing"),
        "gpu": "G4",
        "engine": "llamacpp",
        "model": "mradermacher/Qwen3.5-122B-A10B-abliterated-i1-GGUF:i1-Q5_K_S",
        "alias": "g4-qwen35-122b-unc",
        "num_ctx": 262144,
        "num_parallel": 2,
        "num_batch": 4096,
        "ubatch_size": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "min_vram_gb": 88.0,
        "min_disk_gb": 95.0,
        "description": "G4 96GB 2026 智商天花板去审查：Qwen3.5-122B-A10B imatrix i1-Q5_K_S（78.4 GiB 5-bit / 10B 激活），2×256K 共享池 + 官方思考编码采样（~89/95.6 GiB）",
    },
    "g4-re": {
        "scenarios": ("re",),
        "gpu": "G4",
        "engine": "ollama",
        "model": "gpt-oss:120b",
        "alias": "g4-re",
        "num_ctx": 131072,
        "num_parallel": 0,
        "num_batch": 2048,
        "kv_cache_type": "f16",
        "temperature": 0.3,
        "top_p": 0.95,
        "min_vram_gb": 88.0,
        "min_disk_gb": 85.0,
        "description": "G4 96GB 逆向旗舰：OpenAI GPT-OSS 120B 原版，128K + 无损 f16 KV + 并发自动",
    },
    "g4-gpt-oss-unc": {
        "scenarios": ("re",),
        "gpu": "G4",
        "engine": "llamacpp",
        "model": "mradermacher/gpt-oss-120b-abliterated-GGUF:MXFP4_MOE",
        "alias": "g4-gpt-oss-unc",
        "num_ctx": 131072,
        "num_parallel": 0,
        "num_batch": 4096,
        "ubatch_size": 2048,
        "kv_cache_type": "f16",
        "temperature": 0.3,
        "top_p": 0.95,
        "min_vram_gb": 88.0,
        "min_disk_gb": 75.0,
        "description": "G4 96GB 去审查逆向天花板：GPT-OSS 120B 原生 MXFP4_MOE（Blackwell 加速），128K 共享池 × 4 并发",
    },
    "g4-code": {
        "scenarios": ("code",),
        "gpu": "G4",
        "engine": "ollama",
        "model": "qwen3-coder-next",
        "alias": "g4-code",
        "num_ctx": 262144,
        "num_parallel": 0,
        "num_batch": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.2,
        "top_p": 0.95,
        "min_vram_gb": 88.0,
        "min_disk_gb": 70.0,
        "description": "G4 96GB Code 旗舰：Qwen3-Coder-Next 80B-A3B，256K + 自动 4 并发 + num_batch=2048",
    },
    "g4-writing": {
        "scenarios": ("writing",),
        "gpu": "G4",
        "engine": "ollama",
        "model": "qwen3:32b-q8_0",
        "alias": "g4-writing",
        "num_ctx": 131072,
        "num_parallel": 0,
        "num_batch": 2048,
        "kv_cache_type": "q8_0",
        "temperature": 0.75,
        "top_p": 0.95,
        "repeat_penalty": 1.08,
        "min_vram_gb": 88.0,
        "min_disk_gb": 50.0,
        "description": "G4 96GB 写作旗舰：近无损 Q8_0 Dense 32B，128K + 自动多并发 + num_batch=2048",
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
