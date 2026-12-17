# -*- coding: utf-8 -*-
"""Standalone GPU & environment guard for Google Colab LLM sessions.

Run this FIRST (before installing engines or downloading weights) to detect:
  - Missing GPU (CPU runtime)
  - Silent Colab downgrade to Tesla T4 (15 GB, CC 7.5)
  - GPU tier mismatch (e.g. requested G4/A100 but received L4 or unexpected pricier tier)
  - Insufficient VRAM / Compute Capability / disk space

Zero third-party dependencies: can be uploaded and executed standalone on Colab.
Exit code: 0 = pass, 2 = rejected (stop session immediately to save compute units).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any

# Duplicated minimal tier rules so this script stays 100% standalone when uploaded to Colab.
GPU_TIER_SPECS: dict[str, dict[str, Any]] = {
    "L4": {"min_vram_gb": 20.0, "min_cc": 8.0, "tokens": ("L4",)},
    "A100": {"min_vram_gb": 38.0, "min_cc": 8.0, "tokens": ("A100",)},
    "H100": {"min_vram_gb": 74.0, "min_cc": 9.0, "tokens": ("H100",)},
    "G4": {"min_vram_gb": 88.0, "min_cc": 8.0, "tokens": ("RTX PRO 6000", "BLACKWELL", "G4")},
}


def detect_gpu_tier(name: str, vram_gib: float = 0.0) -> str:
    upper = str(name or "").upper()
    if re.search(r"\bT4\b", upper) or "TESLA T4" in upper:
        return "T4"
    if "H100" in upper:
        return "H100"
    if "RTX PRO 6000" in upper or "BLACKWELL" in upper or re.search(r"\bG4\b", upper):
        return "G4"
    if "A100" in upper:
        return "A100"
    if re.search(r"\bL4\b", upper) or "NVIDIA L4" in upper:
        return "L4"
    if vram_gib >= 88.0:
        return "G4"
    return "UNKNOWN"


def parse_nvidia_smi_output(raw: str) -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    for line in str(raw or "").splitlines():
        clean = line.strip()
        if not clean:
            continue
        parts = [p.strip() for p in clean.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        try:
            mem_mib = float(parts[1])
        except ValueError:
            mem_mib = 0.0
        vram_gib = round(mem_mib / 1024.0, 2) if mem_mib > 0 else 0.0
        compute_cap: float | None = None
        if len(parts) >= 3:
            try:
                compute_cap = float(parts[2])
            except ValueError:
                compute_cap = None
        driver = parts[3] if len(parts) >= 4 else ""
        gpus.append(
            {
                "name": name,
                "vram_mib": int(round(mem_mib)),
                "vram_gib": vram_gib,
                "compute_cap": compute_cap,
                "driver": driver,
                "tier": detect_gpu_tier(name, vram_gib),
            }
        )
    return gpus


def _probe_ram_gib() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return None


def probe_gpu_and_system(disk_path: str = "/content") -> dict[str, Any]:
    gpus: list[dict[str, Any]] = []
    probe_error = ""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpus = parse_nvidia_smi_output(proc.stdout)
        else:
            probe_error = (proc.stderr or proc.stdout or f"nvidia-smi exit {proc.returncode}").strip()
    except FileNotFoundError:
        probe_error = "nvidia-smi not found"
    except Exception as exc:
        probe_error = str(exc)

    # Fallback to torch.cuda when nvidia-smi is unavailable or omits compute_cap
    if not gpus or gpus[0].get("compute_cap") is None:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                cap_major, cap_minor = torch.cuda.get_device_capability(0)
                cc_val = float(f"{cap_major}.{cap_minor}")
                vram_gib = round(props.total_memory / (1024.0**3), 2)
                if not gpus:
                    gpus.append(
                        {
                            "name": props.name,
                            "vram_mib": int(round(props.total_memory / (1024.0**2))),
                            "vram_gib": vram_gib,
                            "compute_cap": cc_val,
                            "driver": "",
                            "tier": detect_gpu_tier(props.name, vram_gib),
                        }
                    )
                else:
                    gpus[0]["compute_cap"] = cc_val
        except Exception:
            pass

    target_disk = disk_path if os.path.exists(disk_path) else "."
    free_disk_gib = round(shutil.disk_usage(target_disk).free / (1024.0**3), 1)
    return {
        "gpus": gpus,
        "gpu": gpus[0] if gpus else None,
        "probe_error": probe_error if not gpus else "",
        "system": {
            "disk_path": target_disk,
            "free_disk_gib": free_disk_gib,
            "ram_gib": _probe_ram_gib(),
        },
    }


def evaluate_gpu(
    probe: dict[str, Any],
    *,
    expect_gpu: str | None = None,
    min_vram_gb: float = 0.0,
    min_cc: float = 8.0,
    min_disk_gb: float = 0.0,
    min_ram_gb: float = 0.0,
    allow_t4: bool = False,
    strict_disk: bool = False,
) -> dict[str, Any]:
    reasons: list[str] = []
    warnings: list[str] = []
    code = "ok"

    gpu = probe.get("gpu")
    sys_info = probe.get("system") or {}
    free_disk = float(sys_info.get("free_disk_gib") or 0.0)
    ram_gib = sys_info.get("ram_gib")

    if not gpu:
        code = "no_gpu"
        detail = probe.get("probe_error") or "No CUDA GPU detected"
        reasons.append(f"未检测到可用 GPU（当前可能是 CPU 运行时）：{detail}")
        return {
            "ok": False,
            "code": code,
            "reasons": reasons,
            "warnings": warnings,
            "gpu": None,
            "system": sys_info,
        }

    tier = str(gpu.get("tier") or "UNKNOWN").upper()
    name = str(gpu.get("name") or "")
    vram_gib = float(gpu.get("vram_gib") or 0.0)
    cc = gpu.get("compute_cap")

    if tier == "T4" and not allow_t4:
        code = "t4_downgrade"
        reasons.append(
            f"检测到被静默降级为 {name}（{vram_gib:.1f} GiB, CC {cc}）：T4 不支持原生 BF16/FlashAttn2 且显存不足，请立即停止会话并重试！"
        )

    expected = str(expect_gpu or "").strip().upper()
    if expected:
        spec = GPU_TIER_SPECS.get(expected)
        if not spec:
            code = "invalid_expected_gpu"
            reasons.append(f"未知的目标卡型 {expected!r}，仅支持 {tuple(GPU_TIER_SPECS)}")
        else:
            if tier != expected:
                if code == "ok":
                    code = "gpu_tier_mismatch"
                reasons.append(
                    f"目标卡型为 {expected}，实际分到 {name}（识别为 {tier}, {vram_gib:.1f} GiB），避免 OOM 或异常扣点，已拦截。"
                )
            min_vram_gb = max(float(min_vram_gb or 0.0), float(spec["min_vram_gb"]))
            min_cc = max(float(min_cc or 0.0), float(spec["min_cc"]))

    if cc is not None and min_cc > 0 and float(cc) < min_cc:
        if code == "ok":
            code = "low_compute_cap"
        reasons.append(f"GPU 算力版本 Compute Capability {cc} 低于最低要求 {min_cc}")

    if min_vram_gb > 0 and vram_gib < min_vram_gb:
        if code == "ok":
            code = "insufficient_vram"
        reasons.append(f"可用显存 {vram_gib:.1f} GiB 低于最低要求 {min_vram_gb:.1f} GiB")

    if min_ram_gb > 0 and ram_gib is not None and float(ram_gib) < min_ram_gb:
        if code == "ok":
            code = "insufficient_ram"
        reasons.append(f"系统内存 {float(ram_gib):.1f} GiB 低于最低要求 {min_ram_gb:.1f} GiB（需 High-RAM 机型承载超大权重/Engram）")

    if min_disk_gb > 0 and free_disk < min_disk_gb:
        msg = f"可用磁盘仅 {free_disk:.1f} GiB，低于建议值 {min_disk_gb:.1f} GiB（拉取大模型可能空间不足）"
        if strict_disk:
            if code == "ok":
                code = "insufficient_disk"
            reasons.append(msg)
        else:
            warnings.append(msg)

    return {
        "ok": len(reasons) == 0,
        "code": code,
        "reasons": reasons,
        "warnings": warnings,
        "gpu": gpu,
        "system": sys_info,
    }


def format_report(result: dict[str, Any]) -> str:
    lines: list[str] = []
    gpu = result.get("gpu")
    sys_info = result.get("system") or {}
    if gpu:
        lines.append(
            f"[GPU Check] 显卡: {gpu['name']} | 识别档位: {gpu['tier']} | "
            f"显存: {gpu['vram_gib']:.1f} GiB | CC: {gpu.get('compute_cap')} | 驱动: {gpu.get('driver') or '-'}"
        )
    else:
        lines.append("[GPU Check] 显卡: 未检测到 GPU")
    ram = sys_info.get("ram_gib")
    ram_str = f"{ram:.1f} GiB" if ram is not None else "-"
    lines.append(
        f"[GPU Check] 磁盘({sys_info.get('disk_path', '.')}): 可用 {sys_info.get('free_disk_gib', 0):.1f} GiB | 内存: {ram_str}"
    )
    for w in result.get("warnings") or []:
        lines.append(f"[GPU Check] ⚠️ {w}")
    if result["ok"]:
        lines.append("[GPU Check] ✅ 验卡通过，可以继续安装与部署。")
    else:
        for r in result.get("reasons") or []:
            lines.append(f"[GPU Check] ❌ {r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Colab GPU before installing/downloading LLMs")
    ap.add_argument("--expect-gpu", default="", help="Expected Colab GPU tier: L4, A100, H100, G4")
    ap.add_argument("--min-vram-gb", type=float, default=0.0, help="Minimum required VRAM in GiB")
    ap.add_argument("--min-ram-gb", type=float, default=0.0, help="Minimum required system RAM in GiB")
    ap.add_argument("--min-cc", type=float, default=8.0, help="Minimum CUDA Compute Capability (default 8.0)")
    ap.add_argument("--min-disk-gb", type=float, default=0.0, help="Recommended minimum free disk in GiB")
    ap.add_argument("--strict-disk", action="store_true", help="Fail instead of warn when disk space is below --min-disk-gb")
    ap.add_argument("--allow-t4", action="store_true", help="Allow Tesla T4 (NOT recommended)")
    ap.add_argument("--disk-path", default="/content", help="Filesystem path to check free space on")
    ap.add_argument("--json", action="store_true", help="Print only JSON result")
    args = ap.parse_args(argv)

    probe = probe_gpu_and_system(disk_path=args.disk_path)
    result = evaluate_gpu(
        probe,
        expect_gpu=args.expect_gpu or None,
        min_vram_gb=args.min_vram_gb,
        min_ram_gb=args.min_ram_gb,
        min_cc=args.min_cc,
        min_disk_gb=args.min_disk_gb,
        allow_t4=args.allow_t4,
        strict_disk=args.strict_disk,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(format_report(result))
        print("GPU_CHECK_JSON " + json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
