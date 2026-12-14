# Google Colab 多场景 LLM 部署脚本（强制先验卡）

覆盖 **逆向分析（`re`）**、**Code 开发（`code`）**、**中文写作与漫剧剧本（`writing`）** 三大场景，支持 **Ollama / vLLM / llama.cpp** 三引擎，面向本机已登录的 `google-colab-cli 0.7.4` 打造。

## 核心安全设计

1. **强制前置验卡（先查卡再装机）**：
   - 开机后第一步立刻运行 `check_gpu.py`，在安装任何依赖或拉取模型前校验真实显卡型号、显存与 Compute Capability。
   - **拦截静默降级 `T4`（15 GB / CC 7.5）**、**拦截卡型不符**（如要 `G4` 却分到 `L4`，或要 `L4` 却意外开了更贵的 `A100`）。
   - 验卡不通过默认**立即执行 `colab stop` 止损**（可加 `--retry-downgrade 2` 自动重抽）。
2. **全引擎默认 Bearer / X-API-Key 鉴权**：
   - `vLLM` 与 `llama-server` 启用原生 `--api-key`；
   - `Ollama` 自动前置一层零依赖流式鉴权反代（`11435 -> 11434`），避免 `trycloudflare.com` 裸奔。
3. **短轮询防断连 + 可选自动停机看门狗**：
   - 模型拉取与加载在远端后台运行，本机每 10 秒短轮询状态，不会因 `colab exec` 长连接断线而中断。
   - 支持 `--auto-stop-minutes 120` 防止忘关烧算力；`stop` 后自动跑 `colab usage` 核对费率归零。

## 文件清单

| 文件 | 作用 |
|---|---|
| `presets.py` | 显卡阶梯规格（`L4` / `A100` / `G4`）与三大场景合并去重后的 **6 套精简预设** |
| `check_gpu.py` | 独立零依赖验卡脚本（可直接传上 Colab 或在 Notebook Cell 1 运行） |
| `remote_deploy.py` | 远端三引擎（Ollama + 鉴权反代 / vLLM / llama.cpp）与 cloudflared 部署脚本 |
| `colab_llm.py` | 本机总控 CLI（封装 `google-colab-cli 0.7.4` 全生命周期） |
| `test_colab_llm.py` | 单元测试（验卡规则、T4 降级止损、Ollama 流式鉴权反代、预设去重与全覆盖校验） |

## 6 套合并精简预设（3 场景 × 3 卡型，同卡同模型已合并）

| 预设名 | 适用场景 | 卡型 | 模型（默认 Ollama） | 上下文 / 并发 | 说明 |
|---|---|---|---|---|---|
| `l4-re-code` | `re` + `code` | `L4` | `qwen3-coder:30b` | 32K / 1 | L4 逆向 + Code 合并首选（30B-A3B MoE，强 Tool Calling） |
| `l4-writing` | `writing` | `L4` | `qwen3:30b-a3b` | 32K / 1 | L4 中文写作与漫剧改稿首选 |
| `a100-all` | `re` + `code` + `writing` | `A100` | `qwen3:32b` | 32K / 2 | A100 三合一主力（写作可加 `--temperature 0.75 --repeat-penalty 1.08`） |
| `g4-re` | `re` | `G4` | `gpt-oss:120b` | 64K / 2 | G4 96GB 逆向旗舰（Tools + Thinking） |
| `g4-code` | `code` | `G4` | `qwen3-coder-next` | 64K / 2 | G4 96GB 仓库级编程与长周期 Agent 旗舰 |
| `g4-writing` | `writing` | `G4` | `qwen3:32b-q8_0` | 64K / 2 | G4 96GB 近无损 Q8_0 长篇设定集与高并发剧本洗稿 |

> 仍支持通过 `--engine vllm|llamacpp --model ...` 临时覆盖或自定义模型。

## 常用命令（Windows PowerShell）

```powershell
# 1. 查看全部 6 套精简预设（可按 --scenario re|code|writing 或 --gpu L4|A100|G4 过滤）
python tools/colab_llm/colab_llm.py presets
python tools/colab_llm/colab_llm.py presets --scenario re

# 2. 检查本机 colab-cli、登录态、算力余额与残留会话
python tools/colab_llm/colab_llm.py check

# 3. 单独对已有会话验卡（若被静默降级为 T4 立即停机）
python tools/colab_llm/colab_llm.py check-gpu -s llm-dev --expect-gpu L4 --stop-on-fail

# 4. 一键开卡 -> 先验卡 -> 部署 -> 打印 OpenAI Base URL & API Key
#   - L4 逆向/Code 合并首选 (Qwen3-Coder 30B MoE)
python tools/colab_llm/colab_llm.py start --preset l4-re-code --retry-downgrade 1

#   - A100 三合一主力 (Qwen3:32b，挂载 Drive 缓存；写作可覆盖温度)
python tools/colab_llm/colab_llm.py start --preset a100-all --drive-cache
python tools/colab_llm/colab_llm.py start --preset a100-all --temperature 0.75 --repeat-penalty 1.08

#   - G4 96GB 逆向旗舰 (gpt-oss:120b, 64K, 2 小时自动停机兜底)
python tools/colab_llm/colab_llm.py start --preset g4-re --auto-stop-minutes 120

#   - 自定义 vLLM / llama.cpp 模型或使用固定 Cloudflare Named Tunnel Token
python tools/colab_llm/colab_llm.py start --gpu G4 --engine vllm --model Qwen/Qwen3-32B --ctx 65536 --cf-tunnel-token "<token>"

# 5. 查看状态 / 日志
python tools/colab_llm/colab_llm.py status -s <session>
python tools/colab_llm/colab_llm.py logs -s <session> --which engine

# 6. 用完立即停表并核对算力归零！
python tools/colab_llm/colab_llm.py stop -s <session>
# 或停止所有 llm-* 会话：
python tools/colab_llm/colab_llm.py stop --all-llm
```

## 在 Colab 网页 Notebook 中直接使用

仓库根目录已提供由 `tools/build_notebooks.py` 生成的自包含笔记本 **[`Colab_LLM_API.ipynb`](../../Colab_LLM_API.ipynb)**：
- 在 Google Colab 中选择 **打开笔记本 → GitHub → `wangding75/minimax-h3-colab` → `Colab_LLM_API.ipynb`** 即可直接下拉选择 6 套预设一键部署（内置前置验卡、OpenAI 鉴权 API、Cloudflare 隧道、流式自检与 60 秒定时监控）。
- 修改 `tools/colab_llm/*.py` 后运行 `python tools/build_notebooks.py` 即可同步重建笔记本。

也可在自定义 Notebook 中直接运行独立脚本：

```bash
python check_gpu.py --expect-gpu L4 --min-disk-gb 28
python remote_deploy.py --preset l4-re-code --api-key "sk-colab-your-key"
```
