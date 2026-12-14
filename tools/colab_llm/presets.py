# -*- coding: utf-8 -*-
"""GPU tier specs and scenario presets for Google Colab LLM deployment.

Covers three workflows across Colab Pro+/Ultra GPUs (L4 / A100 / G4):
  - re      : Reverse Engineering (IDA/Ghidra MCP + pseudo-C / assembly analysis)
  - code    : Software Engineering & IDE Agent (Cline / Roo Code / Aider / OpenCode)
  - writing : Chinese Creative Writing & DramaClaw Scriptwriting
"""
from __future__ import annotations

from typing import Any

ALLOWED_GPUS: tuple[str, ...] = ("L4", "A100", "G4", "H100")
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
    "H100": {
        "label": "NVIDIA H100 (Hopper, 80 GB VRAM)",
        "min_vram_gb": 75.0,
        "min_cc": 9.0,
        "cu_per_hour": "18.0+",
        "name_tokens": ("H100",),
    },
}

PRESETS: dict[str, dict[str, Any]] = {
    # ------------------------------------------------------------------ Reverse Engineering (re)
    "re-l4": {
        "scenario": "re",
        "gpu": "L4",
        "engine": "ollama",
        "model": "devstral-small-2",
        "alias": "re-llm",
        "num_ctx": 24576,
        "temperature": 0.15,
        "min_vram_gb": 20.0,
        "min_disk_gb": 25.0,
        "description": "L4 轻量逆向 & ida-pro-mcp/GhidraMCP 工具调用首选 (24B Q4)",
    },
    "re-l4-coder": {
        "scenario": "re",
        "gpu": "L4",
        "engine": "ollama",
        "model": "qwen3-coder:30b",
        "alias": "re-llm",
        "num_ctx": 24576,
        "temperature": 0.15,
        "min_vram_gb": 20.0,
        "min_disk_gb": 28.0,
        "description": "L4 极速 MoE 逆向分析与脚本/JS 混淆还原 (30B-A3B Q4)",
    },
    "re-l4-decompile": {
        "scenario": "re",
        "gpu": "L4",
        "engine": "llamacpp",
        "model": "bartowski/llm4decompile-9b-v2-GGUF:Q8_0",
        "alias": "llm4decompile",
        "num_ctx": 16384,
        "temperature": 0.1,
        "min_vram_gb": 20.0,
        "min_disk_gb": 20.0,
        "description": "L4 专项汇编反编译预处理 (LLM4Decompile GGUF，可用 --model 替换 22B)",
    },
    "re-a100": {
        "scenario": "re",
        "gpu": "A100",
        "engine": "ollama",
        "model": "qwen3:32b",
        "alias": "re-llm",
        "num_ctx": 32768,
        "temperature": 0.15,
        "min_vram_gb": 38.0,
        "min_disk_gb": 35.0,
        "description": "A100 综合逆向主力：兼顾 MCP 工具链与长篇 IDA 伪 C 阅读",
    },
    "re-a100-r1": {
        "scenario": "re",
        "gpu": "A100",
        "engine": "ollama",
        "model": "deepseek-r1:32b",
        "alias": "re-r1",
        "num_ctx": 32768,
        "temperature": 0.2,
        "min_vram_gb": 38.0,
        "min_disk_gb": 35.0,
        "description": "A100 手工贴伪代码单轮深度推理 / 加密协议还原 (不推荐接 MCP)",
    },
    "re-g4": {
        "scenario": "re",
        "gpu": "G4",
        "engine": "ollama",
        "model": "gpt-oss:120b",
        "alias": "re-llm",
        "num_ctx": 65536,
        "temperature": 0.15,
        "min_vram_gb": 88.0,
        "min_disk_gb": 85.0,
        "description": "G4 96GB 单卡逆向天花板：Tools+Thinking 兼备，啃重度混淆与内核",
    },
    "re-g4-r1": {
        "scenario": "re",
        "gpu": "G4",
        "engine": "ollama",
        "model": "deepseek-r1:70b",
        "alias": "re-r1",
        "num_ctx": 65536,
        "temperature": 0.2,
        "min_vram_gb": 88.0,
        "min_disk_gb": 60.0,
        "description": "G4 96GB 手动深度推理备选：底层冷门汇编与大型调用链分析",
    },
    # ------------------------------------------------------------------ Code & IDE Agent (code)
    "code-l4": {
        "scenario": "code",
        "gpu": "L4",
        "engine": "ollama",
        "model": "qwen3-coder:30b",
        "alias": "code-llm",
        "num_ctx": 32768,
        "temperature": 0.15,
        "min_vram_gb": 20.0,
        "min_disk_gb": 28.0,
        "description": "L4 编程闭眼选：Qwen3-Coder 30B-A3B MoE，吐字极快 + 强 Tool Calling",
    },
    "code-l4-devstral": {
        "scenario": "code",
        "gpu": "L4",
        "engine": "ollama",
        "model": "devstral-small-2",
        "alias": "code-llm",
        "num_ctx": 32768,
        "temperature": 0.15,
        "min_vram_gb": 20.0,
        "min_disk_gb": 25.0,
        "description": "L4 英文工程 / 轻量 IDE Agent 低延迟备选 (24B Q4)",
    },
    "code-a100": {
        "scenario": "code",
        "gpu": "A100",
        "engine": "ollama",
        "model": "qwen2.5-coder:32b",
        "alias": "code-llm",
        "num_ctx": 32768,
        "temperature": 0.15,
        "min_vram_gb": 38.0,
        "min_disk_gb": 35.0,
        "description": "A100 严谨多文件重构与 Diff 编辑主力 (32B)",
    },
    "code-a100-vllm": {
        "scenario": "code",
        "gpu": "A100",
        "engine": "vllm",
        "model": "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ",
        "alias": "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ",
        "num_ctx": 32768,
        "temperature": 0.15,
        "tool_call_parser": "hermes",
        "quantization": "awq",
        "min_vram_gb": 38.0,
        "min_disk_gb": 30.0,
        "description": "A100 vLLM 高吞吐编程 Agent（Prefix Caching 多轮提速 + AWQ）",
    },
    "code-g4": {
        "scenario": "code",
        "gpu": "G4",
        "engine": "ollama",
        "model": "qwen3-coder-next",
        "alias": "code-llm",
        "num_ctx": 65536,
        "temperature": 0.15,
        "min_vram_gb": 88.0,
        "min_disk_gb": 70.0,
        "description": "G4 96GB 仓库级编程与长周期自主 Agent 王者",
    },
    "code-g4-vllm": {
        "scenario": "code",
        "gpu": "G4",
        "engine": "vllm",
        "model": "Qwen/Qwen3-32B",
        "alias": "Qwen/Qwen3-32B",
        "num_ctx": 65536,
        "temperature": 0.15,
        "tool_call_parser": "hermes",
        "min_vram_gb": 88.0,
        "min_disk_gb": 75.0,
        "description": "G4 96GB vLLM 原精 BF16 + 64K 上下文 + Prefix Caching",
    },
    # ------------------------------------------------------------------ Creative Writing / Script (writing)
    "writing-l4": {
        "scenario": "writing",
        "gpu": "L4",
        "engine": "ollama",
        "model": "qwen3:14b",
        "alias": "writing-llm",
        "num_ctx": 32768,
        "temperature": 0.75,
        "repeat_penalty": 1.08,
        "min_vram_gb": 20.0,
        "min_disk_gb": 22.0,
        "description": "L4 轻量起稿：单集短视频脚本 / 台词润色 / 分镜改写",
    },
    "writing-l4-moe": {
        "scenario": "writing",
        "gpu": "L4",
        "engine": "ollama",
        "model": "qwen3:30b-a3b",
        "alias": "writing-llm",
        "num_ctx": 32768,
        "temperature": 0.75,
        "repeat_penalty": 1.08,
        "min_vram_gb": 20.0,
        "min_disk_gb": 28.0,
        "description": "L4 MoE 极速改稿：DramaClaw 轻量并发改写",
    },
    "writing-a100": {
        "scenario": "writing",
        "gpu": "A100",
        "engine": "ollama",
        "model": "qwen3:32b",
        "alias": "writing-llm",
        "num_ctx": 32768,
        "temperature": 0.75,
        "repeat_penalty": 1.08,
        "min_vram_gb": 38.0,
        "min_disk_gb": 35.0,
        "description": "A100 中文写作与漫剧剧本综合首选 (32B)",
    },
    "writing-a100-llamacpp": {
        "scenario": "writing",
        "gpu": "A100",
        "engine": "llamacpp",
        "model": "unsloth/Qwen3-32B-GGUF:Q8_0",
        "alias": "writing-llm",
        "num_ctx": 32768,
        "temperature": 0.75,
        "repeat_penalty": 1.08,
        "min_vram_gb": 38.0,
        "min_disk_gb": 45.0,
        "description": "A100 llama.cpp 跑 Q8_0 GGUF（高细腻度中文写作 / 方便替换社区无审查 GGUF）",
    },
    "writing-g4": {
        "scenario": "writing",
        "gpu": "G4",
        "engine": "ollama",
        "model": "qwen3:32b",
        "alias": "writing-llm",
        "num_ctx": 65536,
        "temperature": 0.75,
        "repeat_penalty": 1.08,
        "min_vram_gb": 88.0,
        "min_disk_gb": 35.0,
        "description": "G4 96GB 长篇设定集 + 64K 上下文不吃设定",
    },
    "writing-g4-vllm": {
        "scenario": "writing",
        "gpu": "G4",
        "engine": "vllm",
        "model": "Qwen/Qwen3-32B",
        "alias": "Qwen/Qwen3-32B",
        "num_ctx": 65536,
        "temperature": 0.75,
        "tool_call_parser": "hermes",
        "min_vram_gb": 88.0,
        "min_disk_gb": 75.0,
        "description": "G4 96GB vLLM 原精 BF16 整季漫剧高并发洗稿",
    },
}


def get_preset(name: str) -> dict[str, Any]:
    key = str(name or "").strip().lower()
    if key not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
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
        if sc and cfg["scenario"] != sc:
            continue
        if gp and cfg["gpu"] != gp:
            continue
        if eng and cfg["engine"] != eng:
            continue
        row = dict(cfg)
        row["name"] = name
        items.append(row)
    return items
