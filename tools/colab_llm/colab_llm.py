# -*- coding: utf-8 -*-
"""Local orchestrator for Google Colab multi-scenario LLM deployment via google-colab-cli 0.7.4.

Workflow (GPU check FIRST):
  1. Validate GPU tier strictly (L4 / A100 / G4 — never let typos silently open A100).
  2. Check local colab-cli login & compute-unit balance.
  3. Open or reuse a Colab session, immediately upload & run `check_gpu.py`.
     - If silently downgraded to Tesla T4 or wrong tier/VRAM: IMMEDIATELY `colab stop` to avoid
       burning compute units (optional `--retry-downgrade N` to retry automatically).
  4. Upload `remote_deploy.py` + `deploy_config.json`, run deployment in background, and poll
     via short `colab exec` calls (immune to websocket timeouts during large model pulls).
  5. Print OpenAI Base URL, model name, API key, and one-line stop command.

Quick examples:
  python tools/colab_llm/colab_llm.py presets
  python tools/colab_llm/colab_llm.py check
  python tools/colab_llm/colab_llm.py check-gpu -s llm-dev --expect-gpu L4 --stop-on-fail
  python tools/colab_llm/colab_llm.py start --preset l4-re-code
  python tools/colab_llm/colab_llm.py start --preset a100-all --drive-cache
  python tools/colab_llm/colab_llm.py start --preset g4-re --auto-stop-minutes 120
  python tools/colab_llm/colab_llm.py stop -s llm-l4-re-code-...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import presets as preset_mod  # noqa: E402

REMOTE_DIR = "/content/colab_llm"
SESSION_PREFIX = "llm-"
WATCHDOG_DIR = Path.home() / ".config" / "colab_llm" / "watchdogs"
SUBPROC_ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")


def find_colab_exe() -> str:
    candidates = [
        shutil.which("colab"),
        Path.home() / "scoop" / "persist" / "uv" / "tools" / "shims" / "colab.exe",
        Path.home() / ".local" / "bin" / "colab.exe",
        Path.home() / ".local" / "bin" / "colab",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    raise FileNotFoundError(
        "找不到 `colab` 可执行文件，请先确认已安装 google-colab-cli==0.7.4 并加入 PATH。"
    )


def colab_token_exists() -> bool:
    return (Path.home() / ".config" / "colab-cli" / "token.json").is_file()


def run_colab(*args: Any, timeout: int = 300, check: bool = True) -> str:
    exe = find_colab_exe()
    cmd = [exe, *[str(a) for a in args]]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=SUBPROC_ENV,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        if check:
            raise RuntimeError(f"colab {' '.join(map(str, args))} 超时（>{timeout}s）") from exc
        return ""
    out = (proc.stdout or "") + (proc.stderr or "")
    if check and proc.returncode != 0:
        raise RuntimeError(f"colab {' '.join(map(str, args))} 失败（exit {proc.returncode}）：\n{out[-2000:]}")
    return out


def query_usage() -> tuple[float | None, str]:
    out = run_colab("usage", timeout=90, check=False)
    m = re.search(r"([\d.]+)\s*(?:compute units|運算單元|运算单元|units)", out, re.I)
    if not m:
        m = re.search(r"balance\s*[:=]\s*([\d.]+)", out, re.I)
    return (float(m.group(1)) if m else None), out.strip()


def list_active_sessions() -> tuple[list[str], str]:
    out = run_colab("sessions", timeout=90, check=False)
    # Capture session names in table/list output (matching llm-* or generic word-hyphen identifiers)
    llm_names = sorted(set(re.findall(rf"\b({SESSION_PREFIX}[A-Za-z0-9_-]+)\b", out)))
    return llm_names, out.strip()


def remote_exec(session: str, code: str, *, timeout: int = 120, tries: int = 3) -> str:
    marker = "COLAB_LLM_EXEC_OK"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(code.rstrip("\n") + f"\nprint({marker!r})\n")
        tmp_path = fh.name
    try:
        last_out = ""
        for attempt in range(tries):
            out = run_colab(
                "exec",
                "-s",
                session,
                "-f",
                tmp_path,
                "--timeout",
                timeout,
                timeout=timeout + 40,
                check=False,
            )
            last_out = out
            if marker in out:
                return out.replace(marker, "").strip()
            print(f"… colab exec 未返回完成标记，重试（{attempt + 1}/{tries}）", flush=True)
            time.sleep(2)
        raise RuntimeError(f"colab exec 连续 {tries} 次未响应：\n{last_out[-1200:]}")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def extract_json_marker(output: str, marker: str) -> dict[str, Any] | None:
    pattern = re.compile(rf"^{re.escape(marker)}\s+(\{{.*\}})\s*$", re.MULTILINE)
    matches = pattern.findall(output or "")
    if not matches:
        return None
    try:
        return json.loads(matches[-1])
    except Exception:
        return None


def verify_remote_gpu(
    session: str,
    *,
    expect_gpu: str | None = None,
    min_vram_gb: float = 0.0,
    min_cc: float = 8.0,
    min_disk_gb: float = 0.0,
    allow_t4: bool = False,
    strict_disk: bool = False,
) -> tuple[dict[str, Any], str]:
    """Upload check_gpu.py and verify GPU hardware BEFORE any engine install or model download."""
    remote_exec(session, f"import os; os.makedirs({REMOTE_DIR!r}, exist_ok=True)", timeout=60)
    run_colab("upload", "-s", session, HERE / "check_gpu.py", f"{REMOTE_DIR}/check_gpu.py", timeout=120)

    cli_args: list[str] = [f"--min-cc={min_cc}"]
    if expect_gpu:
        cli_args.append(f"--expect-gpu={expect_gpu}")
    if min_vram_gb > 0:
        cli_args.append(f"--min-vram-gb={min_vram_gb}")
    if min_disk_gb > 0:
        cli_args.append(f"--min-disk-gb={min_disk_gb}")
    if allow_t4:
        cli_args.append("--allow-t4")
    if strict_disk:
        cli_args.append("--strict-disk")

    runner_code = (
        "import subprocess, sys\n"
        f"cmd = [sys.executable, '{REMOTE_DIR}/check_gpu.py'] + {cli_args!r}\n"
        "p = subprocess.run(cmd, text=True, capture_output=True)\n"
        "print(p.stdout, end='')\n"
        "if p.stderr:\n"
        "    print(p.stderr, end='')\n"
        "print(f'GPU_CHECK_RC={p.returncode}')\n"
    )
    out = remote_exec(session, runner_code, timeout=90)
    parsed = extract_json_marker(out, "GPU_CHECK_JSON")
    if parsed is None:
        parsed = {
            "ok": False,
            "code": "probe_parse_error",
            "reasons": [f"无法解析远端验卡结果：\n{out[-800:]}"],
            "warnings": [],
            "gpu": None,
            "system": {},
        }
    return parsed, out


def resolve_deploy_spec(args: argparse.Namespace) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "preset": "",
        "scenarios": ("custom",),
        "gpu": "L4",
        "engine": "ollama",
        "model": "",
        "alias": "",
        "num_ctx": 32768,
        "num_parallel": 0,
        "num_batch": None,
        "ubatch_size": None,
        "kv_cache_type": "q8_0",
        "temperature": 0.2,
        "top_p": None,
        "top_k": None,
        "min_p": None,
        "repeat_penalty": None,
        "min_vram_gb": 0.0,
        "min_disk_gb": 0.0,
        "tool_call_parser": "",
        "quantization": "",
    }
    if getattr(args, "preset", ""):
        p = preset_mod.get_preset(args.preset)
        spec.update(
            {
                "preset": p["name"],
                "scenarios": tuple(p["scenarios"]),
                "gpu": p["gpu"],
                "engine": p["engine"],
                "model": p["model"],
                "alias": p.get("alias", ""),
                "num_ctx": int(p["num_ctx"]),
                "num_parallel": int(p.get("num_parallel", 0)),
                "num_batch": p.get("num_batch"),
                "ubatch_size": p.get("ubatch_size"),
                "kv_cache_type": str(p.get("kv_cache_type") or "q8_0"),
                "temperature": float(p["temperature"]),
                "top_p": p.get("top_p"),
                "top_k": p.get("top_k"),
                "min_p": p.get("min_p"),
                "repeat_penalty": p.get("repeat_penalty"),
                "min_vram_gb": float(p.get("min_vram_gb", 0.0)),
                "min_disk_gb": float(p.get("min_disk_gb", 0.0)),
                "tool_call_parser": p.get("tool_call_parser", ""),
                "quantization": p.get("quantization", ""),
            }
        )

    if getattr(args, "gpu", ""):
        spec["gpu"] = str(args.gpu).strip().upper()
    if getattr(args, "engine", ""):
        spec["engine"] = str(args.engine).strip().lower()
    if getattr(args, "model", ""):
        spec["model"] = str(args.model).strip()
    if getattr(args, "alias", ""):
        spec["alias"] = str(args.alias).strip()
    if getattr(args, "ctx", None) is not None:
        spec["num_ctx"] = int(args.ctx)
    if getattr(args, "num_parallel", None) is not None:
        spec["num_parallel"] = int(args.num_parallel)
    if getattr(args, "temperature", None) is not None:
        spec["temperature"] = float(args.temperature)
    if getattr(args, "repeat_penalty", None) is not None:
        spec["repeat_penalty"] = float(args.repeat_penalty)
    if getattr(args, "min_vram_gb", 0.0) > 0:
        spec["min_vram_gb"] = float(args.min_vram_gb)
    if getattr(args, "min_disk_gb", 0.0) > 0:
        spec["min_disk_gb"] = float(args.min_disk_gb)
    if getattr(args, "tool_call_parser", ""):
        spec["tool_call_parser"] = str(args.tool_call_parser).strip()
    if getattr(args, "quantization", ""):
        spec["quantization"] = str(args.quantization).strip()

    if spec["gpu"] not in preset_mod.ALLOWED_GPUS:
        raise ValueError(
            f"不支持的 GPU 型号 {spec['gpu']!r}（仅允许 {preset_mod.ALLOWED_GPUS}；防止 colab-cli 拼写错误静默开成 A100）"
        )
    if spec["engine"] not in preset_mod.ALLOWED_ENGINES:
        raise ValueError(f"不支持的引擎 {spec['engine']!r}（仅允许 {preset_mod.ALLOWED_ENGINES}）")
    if not spec["model"]:
        raise ValueError("必须指定 --preset 或 --model（运行 `presets` 子命令可查看全部预设）")

    tier_min = float(preset_mod.GPU_TIERS[spec["gpu"]]["min_vram_gb"])
    spec["min_vram_gb"] = max(float(spec["min_vram_gb"]), tier_min)
    return spec


# ---------------------------------------------------------------- Local Auto-Stop Watchdog
def _watchdog_path(session: str) -> Path:
    return WATCHDOG_DIR / f"{session}.json"


def _clear_watchdog(session: str) -> None:
    _watchdog_path(session).unlink(missing_ok=True)


def _start_auto_stop_watchdog(session: str, minutes: float) -> None:
    WATCHDOG_DIR.mkdir(parents=True, exist_ok=True)
    expires = time.time() + minutes * 60.0
    kw: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "_watchdog", "-s", session],
        env=SUBPROC_ENV,
        **kw,
    )
    _watchdog_path(session).write_text(
        json.dumps({"session": session, "expires": expires, "pid": proc.pid}, indent=2),
        encoding="utf-8",
    )


def _run_watchdog(session: str) -> int:
    path = _watchdog_path(session)
    while True:
        time.sleep(30)
        if not path.is_file():
            return 0
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return 0
        if time.time() >= float(info.get("expires") or 0):
            run_colab("stop", "-s", session, timeout=180, check=False)
            _clear_watchdog(session)
            return 0


def _wire_local_proxy(port: int, upstream_url: str, api_key: str) -> None:
    payload = {"upstream_url": upstream_url, "api_key": api_key}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/_proxy/config",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        print(f"🔗 已同步热切换本地反代 (:{port}) -> {data.get('upstream_url')}", flush=True)


# ---------------------------------------------------------------- Subcommands
def cmd_presets(args: argparse.Namespace) -> int:
    rows = preset_mod.list_presets(scenario=args.scenario, gpu=args.gpu, engine=args.engine)
    if not rows:
        print("没有匹配的预设。")
        return 0
    print(f"{'预设名':<18} {'适用场景':<18} {'卡型':<5} {'引擎':<9} {'上下文':<7} {'并发':<4} {'温度':<5} {'模型'}")
    print("-" * 108)
    for r in rows:
        sc_str = "+".join(r["scenarios"])
        print(
            f"{r['name']:<18} {sc_str:<18} {r['gpu']:<5} {r['engine']:<9} "
            f"{r['num_ctx']:<7} {r.get('num_parallel', 2):<4} {r['temperature']:<5} {r['model']}"
        )
        print(f"    └─ {r['description']}")
    return 0


def cmd_check(_args: argparse.Namespace) -> int:
    try:
        exe = find_colab_exe()
        print(f"colab CLI : {exe}")
    except FileNotFoundError as exc:
        print(f"colab CLI : ❌ {exc}")
        return 1
    ver = run_colab("version", timeout=30, check=False).strip()
    print(f"CLI 版本  : {ver or '(unknown)'}")
    logged_in = colab_token_exists()
    print(f"OAuth 登录: {'✅ 已就绪 (~/.config/colab-cli/token.json)' if logged_in else '❌ 未找到 token.json'}")
    if not logged_in:
        return 1
    units, raw_usage = query_usage()
    print(f"算力余额  : {units if units is not None else '(详见下方原始输出)'}")
    if raw_usage:
        for line in raw_usage.splitlines():
            if line.strip():
                print(f"  {line}")
    llm_sessions, raw_sess = list_active_sessions()
    print(f"活跃 LLM 会话: {llm_sessions or '无'}")
    if raw_sess:
        print("--- colab sessions ---")
        print(raw_sess)
    return 0


def cmd_check_gpu(args: argparse.Namespace) -> int:
    expect = args.expect_gpu.strip().upper() if args.expect_gpu else None
    if expect and expect not in preset_mod.ALLOWED_GPUS:
        print(f"❌ --expect-gpu 仅支持 {preset_mod.ALLOWED_GPUS}", file=sys.stderr)
        return 2
    res, _ = verify_remote_gpu(
        args.session,
        expect_gpu=expect,
        min_vram_gb=args.min_vram_gb,
        min_cc=args.min_cc,
        min_disk_gb=args.min_disk_gb,
        allow_t4=args.allow_t4,
        strict_disk=args.strict_disk,
    )
    gpu = res.get("gpu")
    if gpu:
        print(
            f"[验卡结果] session={args.session} | {gpu['name']} ({gpu['tier']}, "
            f"{gpu['vram_gib']:.1f} GiB, CC={gpu.get('compute_cap')})"
        )
    if res["ok"]:
        for w in res.get("warnings") or []:
            print(f"⚠️ {w}")
        print("✅ 验卡通过！")
        return 0

    for reason in res.get("reasons") or []:
        print(f"❌ {reason}", file=sys.stderr)
    if args.stop_on_fail:
        print(f"🛑 验卡未通过，立即停止会话以止损：{args.session}", flush=True)
        run_colab("stop", "-s", args.session, timeout=180, check=False)
        _clear_watchdog(args.session)
    return 2


def cmd_start(args: argparse.Namespace) -> int:
    try:
        spec = resolve_deploy_spec(args)
    except (ValueError, KeyError) as exc:
        print(f"❌ 参数错误：{exc}", file=sys.stderr)
        return 2

    if not colab_token_exists():
        print("❌ 未检测到 ~/.config/colab-cli/token.json，请先完成 colab-cli 登录。", file=sys.stderr)
        return 1

    if not args.skip_balance_check:
        units, _ = query_usage()
        print(
            f"💳 当前剩余计算单元：{units if units is not None else '(未解析出数字，建议跑 colab usage 核对)'}",
            flush=True,
        )
        if units is not None and units < args.min_units:
            print(
                f"❌ 剩余计算单元 {units} 低于安全阈值 {args.min_units}（可加 --skip-balance-check 跳过）。",
                file=sys.stderr,
            )
            return 1

    api_key = ""
    if not args.no_auth:
        api_key = (args.api_key or os.environ.get("LLM_API_KEY", "")).strip()
        if not api_key:
            api_key = f"sk-colab-{secrets.token_hex(16)}"

    hf_token = (args.hf_token or os.environ.get("HF_TOKEN", "")).strip()
    cf_token = (args.cf_tunnel_token or os.environ.get("CF_TUNNEL_TOKEN", "")).strip()

    tier_info = preset_mod.GPU_TIERS[spec["gpu"]]
    print(
        f"📋 部署计划：GPU={spec['gpu']} (参考 {tier_info['cu_per_hour']} CU/hr) | "
        f"引擎={spec['engine']} | 模型={spec['model']} | 上下文={spec['num_ctx']} | 温度={spec['temperature']}",
        flush=True,
    )

    _, raw_sessions = list_active_sessions()
    reusing = bool(
        args.session
        and re.search(rf"(?<![A-Za-z0-9_-]){re.escape(args.session)}(?![A-Za-z0-9_-])", raw_sessions)
    )
    max_attempts = 1 if reusing else (1 + max(0, int(args.retry_downgrade)))

    session = ""
    created = False
    gpu_res: dict[str, Any] = {}

    for attempt in range(1, max_attempts + 1):
        if reusing:
            session = args.session
            created = False
            print(f"♻️ 复用已有会话：{session}（先执行强制验卡）", flush=True)
        else:
            if args.session and attempt == 1:
                session = args.session
            else:
                tag = spec["preset"] or f"{spec['engine']}-{spec['gpu'].lower()}"
                tag = re.sub(r"[^a-zA-Z0-9-]+", "-", tag).strip("-")[:24]
                session = f"{SESSION_PREFIX}{tag}-{time.strftime('%m%d-%H%M%S')}"
            print(f"🚀 [{attempt}/{max_attempts}] 正在申请 {spec['gpu']} 会话：{session} ...", flush=True)
            new_args = ["new", "-s", session, "--gpu", spec["gpu"]]
            if args.high_mem:
                new_args.append("--high-mem")
            run_colab(*new_args, timeout=600)
            created = True

        print(f"🔍 第一步：强制验卡（检查是否被静默降级为 T4 或卡型不符）...", flush=True)
        gpu_res, _ = verify_remote_gpu(
            session,
            expect_gpu=spec["gpu"],
            min_vram_gb=spec["min_vram_gb"],
            min_cc=args.min_cc,
            min_disk_gb=spec["min_disk_gb"],
            allow_t4=args.allow_t4,
            strict_disk=args.strict_disk,
        )
        if gpu_res["ok"]:
            g = gpu_res["gpu"]
            print(
                f"✅ 验卡通过：{g['name']} | 档位 {g['tier']} | 显存 {g['vram_gib']:.1f} GiB | CC {g.get('compute_cap')}",
                flush=True,
            )
            for w in gpu_res.get("warnings") or []:
                print(f"⚠️ {w}", flush=True)
            break

        for reason in gpu_res.get("reasons") or []:
            print(f"❌ 验卡失败：{reason}", file=sys.stderr, flush=True)

        if not args.keep_on_fail:
            print(f"🛑 立即释放不合格会话止损：{session}", flush=True)
            run_colab("stop", "-s", session, timeout=180, check=False)
            _clear_watchdog(session)
        if attempt < max_attempts and gpu_res.get("code") in ("t4_downgrade", "gpu_tier_mismatch"):
            print("⏳ 等待 5 秒后重试申请新会话...", flush=True)
            time.sleep(5)
            continue
        return 2

    # Step 2: Upload deploy scripts & config (GPU already verified!)
    try:
        for fname in ("presets.py", "remote_deploy.py"):
            run_colab("upload", "-s", session, HERE / fname, f"{REMOTE_DIR}/{fname}", timeout=120)

        deploy_cfg = {
            "engine": spec["engine"],
            "model": spec["model"],
            "alias": spec["alias"],
            "ctx": spec["num_ctx"],
            "temperature": spec["temperature"],
            "top_p": spec["top_p"],
            "top_k": spec["top_k"],
            "min_p": spec["min_p"],
            "repeat_penalty": spec["repeat_penalty"],
            "num_parallel": spec["num_parallel"],
            "num_batch": spec["num_batch"],
            "ubatch_size": spec["ubatch_size"],
            "kv_cache_type": spec["kv_cache_type"],
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "tool_call_parser": spec["tool_call_parser"],
            "quantization": spec["quantization"],
            "api_key": api_key,
            "hf_token": hf_token,
            "cf_tunnel_token": cf_token,
            "drive_cache": bool(args.drive_cache),
            "expect_gpu": spec["gpu"],
            "min_vram_gb": spec["min_vram_gb"],
            "min_cc": args.min_cc,
            "min_disk_gb": spec["min_disk_gb"],
            "allow_t4": bool(args.allow_t4),
            "strict_disk": bool(args.strict_disk),
            "ready_timeout": int(args.ready_timeout),
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(deploy_cfg, fh, ensure_ascii=False, indent=2)
            cfg_local = fh.name
        try:
            run_colab("upload", "-s", session, cfg_local, f"{REMOTE_DIR}/deploy_config.json", timeout=120)
        finally:
            try:
                os.unlink(cfg_local)
            except OSError:
                pass

        print("⚙️ 启动远端部署后台任务（短轮询状态，避免下载大模型时断连）...", flush=True)
        kickoff = (
            "import subprocess, sys\n"
            f"p = subprocess.run([sys.executable, '{REMOTE_DIR}/remote_deploy.py', "
            f"'--config', '{REMOTE_DIR}/deploy_config.json', '--background'], text=True, capture_output=True)\n"
            "print(p.stdout, end='')\n"
            "if p.stderr:\n"
            "    print(p.stderr, end='')\n"
            "if p.returncode != 0:\n"
            "    raise SystemExit(p.returncode)\n"
        )
        remote_exec(session, kickoff, timeout=120)

        # Step 3: Poll remote status
        t0 = time.monotonic()
        seen_lines: set[str] = set()
        last_stage = ""
        poll_deadline = t0 + max(300, int(args.deploy_timeout))
        final_state: dict[str, Any] = {}

        while time.monotonic() < poll_deadline:
            time.sleep(10)
            st_out = remote_exec(
                session,
                (
                    "import subprocess, sys\n"
                    f"p = subprocess.run([sys.executable, '{REMOTE_DIR}/remote_deploy.py', '--status'], "
                    "text=True, capture_output=True)\n"
                    "print(p.stdout, end='')\n"
                ),
                timeout=60,
                tries=2,
            )
            st = extract_json_marker(st_out, "LLM_STATUS_JSON")
            if not st:
                continue
            stage = str(st.get("stage") or "")
            status = str(st.get("status") or "")
            elapsed_min = (time.monotonic() - t0) / 60.0
            if stage != last_stage:
                print(f"[{elapsed_min:4.1f} 分] 阶段：{stage} ({status})", flush=True)
                last_stage = stage
            for line in st.get("log_tail") or []:
                if line not in seen_lines:
                    print(f"    {line}", flush=True)
                    seen_lines.add(line)

            if status == "ready":
                final_state = st
                break
            if status == "failed":
                raise RuntimeError(st.get("error") or "远端部署失败（请用 logs 子命令查看详情）")
            if stage == "worker_spawned" and not st.get("worker_alive") and status == "running":
                raise RuntimeError("远端部署子进程异常终止（请检查 engine.log / deploy.log）")
        else:
            raise TimeoutError(f"等待部署就绪超时（>{args.deploy_timeout}s）")

        public_url = str(final_state.get("public_url") or "")
        openai_base = str(final_state.get("openai_base_url") or public_url)
        served_model = str(final_state.get("served_model") or spec["alias"] or spec["model"])

        if args.local_proxy_port and public_url.startswith("https://"):
            try:
                _wire_local_proxy(int(args.local_proxy_port), public_url, api_key)
            except Exception as exc:
                print(f"⚠️ 自动热切换本地反代失败（不影响公网隧道使用）：{exc}", flush=True)

        if args.auto_stop_minutes and args.auto_stop_minutes > 0:
            _start_auto_stop_watchdog(session, float(args.auto_stop_minutes))
            print(f"⏱️ 已开启本机自动停机看门狗：{args.auto_stop_minutes:g} 分钟后自动释放 {session}", flush=True)

        print("\n" + "=" * 68)
        print("🎉 Colab LLM 部署就绪！")
        print(f"  Session         : {session}")
        print(f"  GPU (已验卡)    : {gpu_res['gpu']['name']} ({gpu_res['gpu']['vram_gib']:.1f} GiB)")
        print(f"  Engine          : {spec['engine']}")
        print(f"  OpenAI Base URL : {openai_base}")
        print(f"  Model Name      : {served_model}")
        print(f"  Context / Temp  : {spec['num_ctx']} / {spec['temperature']}")
        print(f"  API Key         : {api_key or '(已显式关闭鉴权 --no-auth)'}")
        print("-" * 68)
        print("  🛑 用完务必停机止损：")
        print(f"     python tools/colab_llm/colab_llm.py stop -s {session}")
        print("=" * 68, flush=True)
        return 0
    except Exception as exc:
        print(f"❌ 部署过程出错：{exc}", file=sys.stderr, flush=True)
        if created and not args.keep_on_fail:
            print(f"🛑 部署失败，自动释放新建会话：{session}", flush=True)
            run_colab("stop", "-s", session, timeout=180, check=False)
            _clear_watchdog(session)
        return 1


def cmd_status(args: argparse.Namespace) -> int:
    out = remote_exec(
        args.session,
        (
            "import subprocess, sys\n"
            f"p = subprocess.run([sys.executable, '{REMOTE_DIR}/remote_deploy.py', '--status'], "
            "text=True, capture_output=True)\n"
            "print(p.stdout, end='')\n"
            "if p.stderr: print(p.stderr, end='')\n"
        ),
        timeout=60,
    )
    st = extract_json_marker(out, "LLM_STATUS_JSON")
    if not st:
        print(out)
        return 1
    print(json.dumps(st, ensure_ascii=False, indent=2))
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    file_map = {
        "deploy": f"{REMOTE_DIR}/deploy.log",
        "engine": f"{REMOTE_DIR}/engine.log",
        "tunnel": f"{REMOTE_DIR}/tunnel.log",
    }
    target = file_map[args.which]
    code = (
        "from pathlib import Path\n"
        f"p = Path({target!r})\n"
        "if not p.is_file():\n"
        "    print('(log file not found)')\n"
        "else:\n"
        f"    lines = p.read_text(encoding='utf-8', errors='replace').splitlines()[-{int(args.lines)}:]\n"
        "    print('\\n'.join(lines))\n"
    )
    print(remote_exec(args.session, code, timeout=60))
    return 0


def _format_bar(used: float, total: float, width: int = 24) -> str:
    pct = min(1.0, max(0.0, used / total)) if total > 0 else 0.0
    filled = int(round(pct * width))
    return f"[{'█' * filled}{'░' * (width - filled)}] {pct * 100:5.1f}%"


def _resolve_monitor_session(explicit: str) -> str:
    if explicit.strip():
        return explicit.strip()
    names, raw = list_active_sessions()
    if len(names) == 1:
        return names[0]
    if not names:
        raise RuntimeError("未检测到活跃的 `llm-*` 会话（请先开机或显式传入 -s <session>）。")
    raise RuntimeError(f"检测到多个活跃会话 {names}，请用 -s <session> 指定要查看的会话。\n{raw}")


def _collect_remote_resources(session: str) -> dict[str, Any]:
    code = (
        "import json, os, shutil, subprocess, urllib.request\n"
        "from pathlib import Path\n"
        "out = {}\n"
        "mem = {}\n"
        "try:\n"
        "    for ln in open('/proc/meminfo'):\n"
        "        k, v = ln.split(':', 1)\n"
        "        mem[k] = int(v.strip().split()[0]) / 1048576.0\n"
        "except Exception:\n"
        "    pass\n"
        "ram_tot = mem.get('MemTotal', 0.0)\n"
        "out['ram_total_gib'] = round(ram_tot, 1)\n"
        "out['ram_used_gib'] = round(max(0.0, ram_tot - mem.get('MemAvailable', 0.0)), 1)\n"
        "du = shutil.disk_usage('/content')\n"
        "out['disk_used_gib'] = round(du.used / 2**30, 1)\n"
        "out['disk_total_gib'] = round(du.total / 2**30, 1)\n"
        "try:\n"
        "    smi = subprocess.run(\n"
        "        ['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit',\n"
        "         '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10\n"
        "    ).stdout.strip().splitlines()[0].split(',')\n"
        "    out['gpu_name'] = smi[0].strip()\n"
        "    out['vram_used_gib'] = round(float(smi[1]) / 1024.0, 1)\n"
        "    out['vram_total_gib'] = round(float(smi[2]) / 1024.0, 1)\n"
        "    out['gpu_util'] = round(float(smi[3]), 1)\n"
        "    out['gpu_temp'] = round(float(smi[4]), 0)\n"
        "    out['power_w'] = round(float(smi[5]), 0)\n"
        "    out['power_limit_w'] = round(float(smi[6]), 0)\n"
        "except Exception as exc:\n"
        "    out['gpu_error'] = str(exc)\n"
        "sp = Path('/content/colab_llm/state.json')\n"
        "cp = Path('/content/colab_llm/deploy_config.json')\n"
        "st = json.loads(sp.read_text(encoding='utf-8')) if sp.is_file() else {}\n"
        "cfg = json.loads(cp.read_text(encoding='utf-8')) if cp.is_file() else {}\n"
        "def _alive(pid):\n"
        "    if not isinstance(pid, int) or pid <= 0: return False\n"
        "    try: os.kill(pid, 0); return True\n"
        "    except OSError: return False\n"
        "out['served_model'] = st.get('served_model') or ''\n"
        "out['openai_base_url'] = st.get('openai_base_url') or ''\n"
        "out['local_port'] = int(st.get('local_port') or 0)\n"
        "out['engine_alive'] = _alive(st.get('engine_pid'))\n"
        "out['tunnel_alive'] = _alive(st.get('tunnel_pid'))\n"
        "key = str(cfg.get('api_key') or '')\n"
        "hdrs = {'Authorization': f'Bearer {key}'} if key else {}\n"
        "if out['local_port']:\n"
        "    try:\n"
        "        req = urllib.request.Request(f'http://127.0.0.1:{out[\"local_port\"]}/slots', headers=hdrs)\n"
        "        sl = json.loads(urllib.request.urlopen(req, timeout=3).read().decode())\n"
        "        if isinstance(sl, list):\n"
        "            out['slots'] = [{'id': s.get('id'), 'busy': bool(s.get('is_processing')), 'n_ctx': s.get('n_ctx')} for s in sl]\n"
        "    except Exception:\n"
        "        pass\n"
        "if 'slots' not in out:\n"
        "    try:\n"
        "        ps = json.loads(urllib.request.urlopen('http://127.0.0.1:11434/api/ps', timeout=2).read().decode())\n"
        "        out['ollama_ps'] = [{'name': m.get('name'), 'vram_gib': round(int(m.get('size_vram') or 0)/2**30, 1)} for m in (ps.get('models') or [])]\n"
        "    except Exception:\n"
        "        pass\n"
        "print('MONITOR_JSON ' + json.dumps(out, ensure_ascii=False))\n"
    )
    raw = remote_exec(session, code, timeout=45, tries=3)
    parsed = extract_json_marker(raw, "MONITOR_JSON")
    if not parsed:
        raise RuntimeError(f"未能解析远端资源输出：\n{raw[-600:]}")
    return parsed


def _render_monitor_panel(session: str, data: dict[str, Any], usage_text: str) -> str:
    now_s = time.strftime("%H:%M:%S")
    lines = [
        f"=== 📊 Colab 资源实时面板 | {session} | {now_s} ===",
        f"GPU     : {data.get('gpu_name') or data.get('gpu_error') or '(unknown)'}",
        (
            f"系统 RAM: {_format_bar(data.get('ram_used_gib', 0), data.get('ram_total_gib', 0))}  "
            f"{data.get('ram_used_gib', 0):5.1f} / {data.get('ram_total_gib', 0):5.1f} GiB"
        ),
        (
            f"GPU RAM : {_format_bar(data.get('vram_used_gib', 0), data.get('vram_total_gib', 0))}  "
            f"{data.get('vram_used_gib', 0):5.1f} / {data.get('vram_total_gib', 0):5.1f} GiB"
        ),
        (
            f"GPU 算力: {_format_bar(data.get('gpu_util', 0), 100.0)}  "
            f"{data.get('gpu_util', 0):4.0f}% | {data.get('gpu_temp', 0):.0f}°C | "
            f"{data.get('power_w', 0):.0f}W / {data.get('power_limit_w', 0):.0f}W"
        ),
        (
            f"磁盘空间: {_format_bar(data.get('disk_used_gib', 0), data.get('disk_total_gib', 0))}  "
            f"{data.get('disk_used_gib', 0):5.1f} / {data.get('disk_total_gib', 0):5.1f} GiB (/content)"
        ),
    ]
    if data.get("served_model"):
        eng = "✅" if data.get("engine_alive") else "❌"
        tun = "✅" if data.get("tunnel_alive") else "❌"
        lines.append(
            f"LLM 服务: 引擎({eng}) | 隧道({tun}) | 模型={data['served_model']} | {data.get('openai_base_url', '')}"
        )
    if data.get("slots"):
        sl_parts = [
            f"#{s['id']}:{'🔥忙' if s['busy'] else '空'}({int(s.get('n_ctx') or 0)//1024}K)"
            for s in data["slots"]
        ]
        busy_cnt = sum(1 for s in data["slots"] if s["busy"])
        lines.append(f"并发槽位: {busy_cnt}/{len(data['slots'])} 活跃 | " + "  ".join(sl_parts))
    elif data.get("ollama_ps"):
        ps_parts = [f"{m['name']} ({m['vram_gib']:.1f} GiB)" for m in data["ollama_ps"]]
        lines.append(f"显存驻留: {', '.join(ps_parts)}")
    if usage_text:
        one_line = " | ".join(ln.strip() for ln in usage_text.splitlines() if ln.strip())
        lines.append(f"算力计费: {one_line}")
    return "\n".join(lines)


def cmd_monitor(args: argparse.Namespace) -> int:
    try:
        session = _resolve_monitor_session(args.session)
    except RuntimeError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    watch_sec = max(0, int(args.watch or 0))
    tick = 0
    usage_text = ""
    try:
        while True:
            tick += 1
            if tick == 1 or tick % 4 == 0:
                _, usage_text = query_usage()
            try:
                data = _collect_remote_resources(session)
            except Exception as exc:
                if watch_sec <= 0:
                    print(f"❌ 获取远端资源失败：{exc}", file=sys.stderr)
                    return 1
                print(f"\n⚠️ 刷新失败（{watch_sec}s 后重试）：{exc}", file=sys.stderr, flush=True)
                time.sleep(watch_sec)
                continue
            panel = _render_monitor_panel(session, data, usage_text)
            if watch_sec > 0:
                print("\x1b[2J\x1b[H" + panel + f"\n\n(每 {watch_sec} 秒自动刷新，Ctrl+C 退出)", flush=True)
                time.sleep(watch_sec)
            else:
                print(panel)
                return 0
    except KeyboardInterrupt:
        print("\n⏹ 已退出监控。")
        return 0


def _parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw in (text or "").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) >= 2:
            key = parts[0].split("{", 1)[0]
            try:
                out[key] = float(parts[-1])
            except ValueError:
                pass
    return out


def _probe_api_activity(base_url: str, api_key: str = "local-proxy", timeout: int = 10) -> dict[str, Any]:
    """Query llama-server /metrics and /slots (via local proxy or direct URL) to detect live API activity."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    base = base_url.rstrip("/")

    metrics: dict[str, float] = {}
    slots: list[dict[str, Any]] = []
    errors: list[str] = []

    try:
        req = urllib.request.Request(f"{base}/metrics", headers=headers)
        with opener.open(req, timeout=timeout) as r:
            metrics = _parse_prometheus_metrics(r.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        errors.append(f"/metrics: {exc}")

    try:
        req = urllib.request.Request(f"{base}/slots", headers=headers)
        with opener.open(req, timeout=timeout) as r:
            parsed = json.loads(r.read().decode("utf-8", errors="replace"))
            if isinstance(parsed, list):
                slots = parsed
    except Exception as exc:
        errors.append(f"/slots: {exc}")

    if not metrics and not slots:
        return {"ok": False, "error": "; ".join(errors) or "unreachable"}

    req_proc = int(metrics.get("llamacpp:requests_processing", 0.0))
    req_def = int(metrics.get("llamacpp:requests_deferred", 0.0))
    prompt_toks = float(metrics.get("llamacpp:prompt_tokens_total", 0.0))
    pred_toks = float(metrics.get("llamacpp:tokens_predicted_total", 0.0))
    busy_slots = sum(1 for s in slots if bool(s.get("is_processing")))
    busy = (req_proc > 0) or (req_def > 0) or (busy_slots > 0)
    return {
        "ok": True,
        "busy": busy,
        "requests_processing": req_proc,
        "requests_deferred": req_def,
        "prompt_tokens": prompt_toks,
        "predicted_tokens": pred_toks,
        "busy_slots": busy_slots,
        "total_slots": len(slots),
    }


def cmd_idle_stop(args: argparse.Namespace) -> int:
    try:
        session = _resolve_monitor_session(args.session)
    except RuntimeError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    base_url = str(args.base_url or "http://127.0.0.1:8191").rstrip("/")
    api_key = str(args.api_key or "local-proxy")
    idle_limit = max(60.0, float(args.idle_minutes) * 60.0)
    check_sec = max(5.0, float(args.check_seconds))
    keepalive_sec = max(0.0, float(args.keepalive_seconds))

    print(
        f"⏱️ 启动空闲自动停机看门狗 | session={session} | api={base_url} | "
        f"空闲阈值={idle_limit / 60.0:g} 分钟 | 巡检间隔={check_sec:g}s | 保活间隔={keepalive_sec:g}s",
        flush=True,
    )

    now = time.monotonic()
    last_active = now
    last_keepalive = now
    prev_prompt: float | None = None
    prev_pred: float | None = None
    consecutive_offline = 0
    tick = 0

    try:
        while True:
            tick += 1
            now = time.monotonic()
            probe = _probe_api_activity(base_url, api_key=api_key, timeout=12)

            if probe.get("ok"):
                consecutive_offline = 0
                cur_prompt = float(probe["prompt_tokens"])
                cur_pred = float(probe["predicted_tokens"])
                busy = bool(probe["busy"])

                delta_toks = 0.0
                if prev_prompt is None or prev_pred is None:
                    # First baseline read
                    prev_prompt, prev_pred = cur_prompt, cur_pred
                else:
                    if cur_prompt < prev_prompt or cur_pred < prev_pred:
                        # Server restarted; treat as fresh activity
                        delta_toks = 1.0
                    else:
                        delta_toks = (cur_prompt - prev_prompt) + (cur_pred - prev_pred)
                    prev_prompt, prev_pred = cur_prompt, cur_pred

                if busy or delta_toks > 0:
                    last_active = now
                    if tick == 1 or tick % 4 == 0 or delta_toks > 0:
                        print(
                            f"[{time.strftime('%H:%M:%S')}] 🔥 活跃中 | 槽位 {probe['busy_slots']}/{probe['total_slots']} | "
                            f"累计 prompt={int(cur_prompt)} gen={int(cur_pred)} (+{int(delta_toks)}) | 空闲计时归零",
                            flush=True,
                        )
                else:
                    idle_sec = now - last_active
                    print(
                        f"[{time.strftime('%H:%M:%S')}] 💤 空闲 {idle_sec / 60.0:.1f} / {idle_limit / 60.0:g} 分钟 "
                        f"| 累计 prompt={int(cur_prompt)} gen={int(cur_pred)}",
                        flush=True,
                    )
                    if idle_sec >= idle_limit:
                        print(
                            f"[{time.strftime('%H:%M:%S')}] 🔍 已达空闲阈值，5 秒后二次确认无新请求...",
                            flush=True,
                        )
                        time.sleep(5)
                        confirm = _probe_api_activity(base_url, api_key=api_key, timeout=12)
                        if confirm.get("ok") and (
                            confirm.get("busy")
                            or float(confirm["prompt_tokens"]) > cur_prompt
                            or float(confirm["predicted_tokens"]) > cur_pred
                        ):
                            last_active = time.monotonic()
                            prev_prompt = float(confirm["prompt_tokens"])
                            prev_pred = float(confirm["predicted_tokens"])
                            print(f"[{time.strftime('%H:%M:%S')}] ⚡ 二次确认检测到新请求，取消停机并归零计时！", flush=True)
                        else:
                            print(
                                f"[{time.strftime('%H:%M:%S')}] 🛑 确认连续 {idle_sec / 60.0:.1f} 分钟无 API 调用，"
                                f"正在自动关闭 Colab 运行时：{session} ...",
                                flush=True,
                            )
                            stop_out = run_colab("stop", "-s", session, timeout=180, check=False)
                            if stop_out.strip():
                                print(stop_out.strip(), flush=True)
                            _clear_watchdog(session)
                            _, raw_usage = query_usage()
                            print("=== 自动停机后算力核对 (colab usage) ===", flush=True)
                            print(raw_usage or "(unavailable)", flush=True)
                            return 0
            else:
                consecutive_offline += 1
                print(
                    f"[{time.strftime('%H:%M:%S')}] ⚠️ API 探活失败 ({consecutive_offline}/3): {probe.get('error')}",
                    flush=True,
                )
                if consecutive_offline >= 3:
                    active_names, _ = list_active_sessions()
                    if session not in active_names:
                        print(f"[{time.strftime('%H:%M:%S')}] ℹ️ 会话 {session} 已停止，看门狗自动退出。", flush=True)
                        return 0
                    consecutive_offline = 0

            # Keep Colab Jupyter Kernel alive ONLY while session is still within active window
            now2 = time.monotonic()
            if keepalive_sec > 0 and (now2 - last_keepalive) >= keepalive_sec and (now2 - last_active) < idle_limit:
                try:
                    remote_exec(session, "import time; print('KB_OK', int(time.time()))", timeout=30, tries=2)
                    print(f"[{time.strftime('%H:%M:%S')}] 💓 Jupyter Kernel 保活心跳 OK ({session})", flush=True)
                except Exception as exc:
                    print(f"[{time.strftime('%H:%M:%S')}] ⚠️ 保活心跳异常（忽略并继续巡检）: {exc}", flush=True)
                last_keepalive = time.monotonic()

            time.sleep(check_sec)
    except KeyboardInterrupt:
        print("\n⏹ 已手动停止空闲停机看门狗。")
        return 0


def cmd_sessions(_args: argparse.Namespace) -> int:
    _, raw_sess = list_active_sessions()
    print("=== colab sessions ===")
    print(raw_sess or "(none)")
    _, raw_usage = query_usage()
    print("\n=== colab usage ===")
    print(raw_usage or "(unavailable)")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    targets: list[str] = []
    if args.all_llm:
        targets, _ = list_active_sessions()
        if not targets:
            print("当前没有活跃的 `llm-*` 会话。")
            return 0
    elif args.session:
        targets = [args.session]
    else:
        print("❌ 请指定 -s <session> 或 --all-llm", file=sys.stderr)
        return 2

    for name in targets:
        print(f"🛑 正在停止会话：{name} ...", flush=True)
        out = run_colab("stop", "-s", name, timeout=180, check=False)
        if out.strip():
            print(out.strip())
        _clear_watchdog(name)

    print("\n=== 停机后算力核对 (colab usage) ===", flush=True)
    _, raw_usage = query_usage()
    print(raw_usage or "(请手动执行 colab usage 确认归零)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Google Colab LLM multi-scenario deployer via google-colab-cli (GPU check FIRST)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("presets", help="列出全部场景/显卡预设")
    p_pre.add_argument("--scenario", choices=preset_mod.ALLOWED_SCENARIOS, default=None)
    p_pre.add_argument("--gpu", choices=preset_mod.ALLOWED_GPUS, default=None)
    p_pre.add_argument("--engine", choices=preset_mod.ALLOWED_ENGINES, default=None)
    p_pre.set_defaults(func=cmd_presets)

    p_chk = sub.add_parser("check", help="检查本机 colab-cli、登录态、算力余额与活跃会话")
    p_chk.set_defaults(func=cmd_check)

    p_gpu = sub.add_parser("check-gpu", help="对指定 Colab 会话执行前置验卡（防静默降级 T4）")
    p_gpu.add_argument("-s", "--session", required=True, help="Colab session 名称")
    p_gpu.add_argument("--expect-gpu", default="", help="期望卡型：L4 / A100 / G4")
    p_gpu.add_argument("--min-vram-gb", type=float, default=0.0)
    p_gpu.add_argument("--min-cc", type=float, default=8.0)
    p_gpu.add_argument("--min-disk-gb", type=float, default=0.0)
    p_gpu.add_argument("--strict-disk", action="store_true")
    p_gpu.add_argument("--allow-t4", action="store_true")
    p_gpu.add_argument("--stop-on-fail", action="store_true", help="验卡不通过时立即 colab stop 止损")
    p_gpu.set_defaults(func=cmd_check_gpu)

    p_st = sub.add_parser("start", help="开卡 -> 强制先验卡 -> 部署 LLM 引擎 -> 暴露 OpenAI 接口")
    p_st.add_argument("--preset", default="", help="预设名（共 9 套，含 3 套非千问去审查版，运行 presets 查看）")
    p_st.add_argument("--gpu", default="", help="覆盖卡型：L4 / A100 / G4")
    p_st.add_argument("--engine", default="", choices=("", *preset_mod.ALLOWED_ENGINES))
    p_st.add_argument("--model", default="", help="覆盖模型名")
    p_st.add_argument("--alias", default="", help="服务暴露模型别名")
    p_st.add_argument("--ctx", type=int, default=None, help="上下文长度 num_ctx / max-model-len")
    p_st.add_argument("--temperature", type=float, default=None, help="默认温度（逆向/Code 0.1-0.3，写作 0.7-0.85）")
    p_st.add_argument("--repeat-penalty", type=float, default=None, help="Ollama repeat_penalty")
    p_st.add_argument("--num-parallel", type=int, default=None, help="Ollama 并发度（默认 1，把显存全让给最大上下文）")
    p_st.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="vLLM 显存占用上限")
    p_st.add_argument("--tool-call-parser", default="", help="vLLM tool-call-parser")
    p_st.add_argument("--quantization", default="", help="vLLM quantization (awq/fp8)")
    p_st.add_argument("-s", "--session", default="", help="指定/复用会话名（留空自动生成 llm-*）")
    p_st.add_argument("--high-mem", action="store_true", help="向 colab new 传 --high-mem")
    p_st.add_argument("--drive-cache", action="store_true", help="挂载 Google Drive 缓存模型/二进制")
    p_st.add_argument("--api-key", default="", help="自定义 API Key（留空自动生成随机 Bearer Key）")
    p_st.add_argument("--no-auth", action="store_true", help="关闭公网 API Key 鉴权（不推荐）")
    p_st.add_argument("--hf-token", default="", help="Hugging Face 唯读 Token（留空读 HF_TOKEN）")
    p_st.add_argument("--cf-tunnel-token", default="", help="Cloudflare Named Tunnel Token（固定域名用）")
    p_st.add_argument("--local-proxy-port", type=int, default=0, help="就绪后自动热切换本机 local_proxy.py 端口")
    p_st.add_argument("--min-vram-gb", type=float, default=0.0)
    p_st.add_argument("--min-cc", type=float, default=8.0)
    p_st.add_argument("--min-disk-gb", type=float, default=0.0)
    p_st.add_argument("--strict-disk", action="store_true")
    p_st.add_argument("--allow-t4", action="store_true")
    p_st.add_argument("--retry-downgrade", type=int, default=0, help="遇到 T4 降级/卡型不符时自动停机并重试次数（默认 0）")
    p_st.add_argument("--keep-on-fail", action="store_true", help="失败时不自动 colab stop（排查用）")
    p_st.add_argument("--min-units", type=float, default=2.0, help="最低算力余额安全线（默认 2.0）")
    p_st.add_argument("--skip-balance-check", action="store_true")
    p_st.add_argument("--ready-timeout", type=int, default=900, help="远端引擎启动等待超时（秒）")
    p_st.add_argument("--deploy-timeout", type=int, default=1800, help="整体部署轮询超时（秒）")
    p_st.add_argument("--auto-stop-minutes", type=float, default=0.0, help="可选：多少分钟后本机看门狗自动停机（0=关闭）")
    p_st.set_defaults(func=cmd_start)

    p_stat = sub.add_parser("status", help="查看远端部署与引擎运行状态")
    p_stat.add_argument("-s", "--session", required=True)
    p_stat.set_defaults(func=cmd_status)

    p_log = sub.add_parser("logs", help="查看远端部署/引擎/隧道日志尾部")
    p_log.add_argument("-s", "--session", required=True)
    p_log.add_argument("--which", choices=("deploy", "engine", "tunnel"), default="deploy")
    p_log.add_argument("--lines", type=int, default=60)
    p_log.set_defaults(func=cmd_logs)

    p_mon = sub.add_parser("monitor", help="显示 Colab 网页同款资源使用率面板（RAM / GPU显存 / 算力功耗 / 磁盘 / 槽位）")
    p_mon.add_argument("-s", "--session", default="", help="会话名（留空自动选中当前唯一 llm-* 会话）")
    p_mon.add_argument("--watch", "-w", type=int, default=0, help="每隔 N 秒持续刷新（0=打印一次后退出）")
    p_mon.set_defaults(func=cmd_monitor)

    p_idle = sub.add_parser("idle-stop", help="定时检测 API 调用活跃度；超过阈值无调用自动关闭 Colab 运行时（活跃期自动保活）")
    p_idle.add_argument("-s", "--session", default="", help="会话名（留空自动选中当前唯一 llm-* 会话）")
    p_idle.add_argument("--idle-minutes", type=float, default=10.0, help="连续无 API 调用多少分钟后自动停机（默认 10）")
    p_idle.add_argument("--check-seconds", type=float, default=30.0, help="巡检间隔秒数（默认 30）")
    p_idle.add_argument("--keepalive-seconds", type=float, default=420.0, help="活跃期间 Jupyter Kernel 保活心跳间隔秒数（0=关闭，默认 420）")
    p_idle.add_argument("--base-url", default="http://127.0.0.1:8191", help="检测目标 API 根地址（默认本机反代 http://127.0.0.1:8191）")
    p_idle.add_argument("--api-key", default="local-proxy", help="访问 API 根地址的 Bearer Key（默认 local-proxy）")
    p_idle.set_defaults(func=cmd_idle_stop)

    p_ls = sub.add_parser("sessions", help="查看活跃 Colab 会话与算力消耗")
    p_ls.set_defaults(func=cmd_sessions)

    p_stop = sub.add_parser("stop", help="停止会话并自动调用 colab usage 核对归零")
    p_stop.add_argument("-s", "--session", default="")
    p_stop.add_argument("--all-llm", action="store_true", help="停止所有 llm-* 前缀会话")
    p_stop.set_defaults(func=cmd_stop)

    p_wd = sub.add_parser("_watchdog", help=argparse.SUPPRESS)
    p_wd.add_argument("-s", "--session", required=True)
    p_wd.set_defaults(func=lambda a: _run_watchdog(a.session))

    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
