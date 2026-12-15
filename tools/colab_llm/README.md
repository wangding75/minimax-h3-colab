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
| `presets.py` | 显卡阶梯规格（`L4` / `A100 40G&80G` / `G4`）与 15 套满血 1 并发预设（含 A100 80G 逆向/Code 70B/72B/80B/120B 去审查旗舰） |
| `check_gpu.py` | 独立零依赖验卡脚本（可直接传上 Colab 或在 Notebook Cell 1 运行） |
| `remote_deploy.py` | 远端三引擎（Ollama + 鉴权反代 / vLLM / llama.cpp）与 cloudflared 部署脚本 |
| `colab_llm.py` | 本机总控 CLI（封装 `google-colab-cli 0.7.4` 全生命周期） |
| `test_colab_llm.py` | 单元测试（验卡规则、T4 降级止损、Ollama 流式鉴权反代、预设去重与全覆盖校验） |

## 18 套满血预设（取消人为单并发限制 · 自动多并发 / 共享 KV 池 · 高吞吐 `num_batch`）

| 预设名 | 适用场景 | 卡型（显存） | 引擎 | 模型（均经 HF 实测校验） | 上下文 / 并发 / KV / Batch | 说明 |
|---|---|---|---|---|---|---|
| `l4-re-code` | `re` + `code` | `L4` (20G) | ollama | `qwen3-coder:30b` | 48K / auto / `q8_0` / 1024 | L4 逆向 + Code 首选 |
| `l4-writing` | `writing` | `L4` (20G) | ollama | `qwen3:30b-a3b` | 40K / auto / `q8_0` / 1024 | L4 中文写作首选 |
| `a100-all` | `re` + `code` + `writing` | `A100` (38G) | ollama | `qwen3:32b` | 96K / auto / `q8_0` / 2048 | A100 40G/80G 常规三合一 |
| `a100-gemma4-unc` | `re` + `code` + `writing` | `A100` (38G) | ollama | `hf.co/mradermacher/gemma-4-31B-it-abliterated-GGUF:Q4_K_M` | 256K / auto / `q8_0` / 2048 | 去审查 Gemma 4 31B（Q4 17.4 GiB，80G 自动 4 并发） |
| `a100-gemma4-unc-q8` | `re` + `code` + `writing` | `A100 80G` (74G) | ollama | `hf.co/mradermacher/gemma-4-31B-it-abliterated-GGUF:Q8_0` | 256K / auto / `q8_0` / 2048 | **80G 去审查 Gemma 4 31B（Q8_0 30.4 GiB，自动 4 并发）** |
| `a100-80g-coder-unc` | `re` + `code` | `A100 80G` (74G) | ollama | `hf.co/bartowski/huihui-ai_Qwen3-Coder-Next-abliterated-GGUF:Q4_K_L` | 256K / auto / `q8_0` / 2048 | **🥇 80G 极速编程+逆向旗舰**：80B-A3B `Q4_K_L`（自动 4 并发 + 120–200+ tok/s） |
| `a100-80g-devstral-unc` | `re` + `code` | `A100 80G` (74G) | ollama | `hf.co/mradermacher/Devstral-Small-2-24B-Instruct-abliterated-GGUF:Q8_0` | 256K / 2 / `q8_0` / 2048 | **🥈 80G 非千问直出工程**：Mistral Devstral 24B `Q8_0`（256K × 2 并发） |
| `a100-80g-kimi-dev-72b-unc` | `re` + `code` | `A100 80G` (74G) | ollama | `hf.co/mradermacher/Kimi-Dev-72B-abliterated-GGUF:Q4_K_M` | 128K / auto / `q8_0` / 2048 | **80G 72B 去审查代码/逆向专精**：Kimi-Dev 72B（44.2 GiB） |
| `a100-80g-deepseek-70b-unc` | `re` + `code` | `A100 80G` (74G) | ollama | `hf.co/bartowski/huihui-ai_DeepSeek-R1-Distill-Llama-70B-abliterated-GGUF:Q5_K_S` | 128K / auto / `q8_0` / 2048 | **80G 70B 非千问深度逆向**：DeepSeek-R1 Llama 70B **`Q5_K_S`**（官方 temp=0.6/top_p=0.95） |
| `a100-80g-llama-70b-unc` | `re` + `code` | `A100 80G` (74G) | ollama | `hf.co/bartowski/Llama-3.3-70B-Instruct-abliterated-GGUF:Q5_K_S` | 128K / auto / `q8_0` / 2048 | **80G 70B 非千问直出主力**：Llama 3.3 70B **`Q5_K_S`**（45.3 GiB） |
| `a100-80g-ds41-coder-unc` | `re` + `code` | `A100 80G` (74G) | llamacpp | `Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF:IQ2_XXS` | 256K / 2 (384K 池) / `auto` / 4096 | **🏆 80G 2026 逆向/Code 零损去审查旗舰**：763B 定向剪枝 192 专家（67.2G 全进显存 + 103G Engram 内存查表 + 视觉 `mmproj`） |
| `a100-80g-gpt-oss-unc` | `re` | `A100 80G` (74G) | llamacpp | `mradermacher/gpt-oss-120b-abliterated-GGUF:MXFP4_MOE` | 128K / 4 (共享池) / **`f16`** / 4096 | **80G 120B 逆向天花板**：OpenAI 原生 **`MXFP4_MOE`** + 无损 `f16` 4 槽共享池 |
| `g4-ds41-coder-unc` | `re` + `code` | `G4` (88G) | llamacpp | `Abiray/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-Coder-GGUF:IQ2_XXS` | 256K / 4 (768K 池) / `auto` / 4096 | **🏆 G4 96GB 2026 逆向/Code 零损去审查旗舰**：67.2G 主干全进显存 + 103G Engram 内存查表 + 视觉，单槽 256K / 768K 池 |
| `g4-qwen35-122b-unc` | `re` + `code` + `writing` | `G4` (88G) | llamacpp | `mradermacher/Qwen3.5-122B-A10B-abliterated-i1-GGUF:i1-Q5_K_S` | 256K / 2 (共享池) / `q8_0` / 4096 | **🏆 G4 96GB 2026 智商天花板**：122B-A10B imatrix `i1-Q5_K_S`（78.4 GiB / 10B 激活），2×256K + 官方思考采样 |
| `g4-re` | `re` | `G4` (88G) | ollama | `gpt-oss:120b` | 128K / auto / **`f16`** / 2048 | G4 96GB OpenAI 原版 GPT-OSS 120B |
| `g4-gpt-oss-unc` | `re` | `G4` (88G) | llamacpp | `mradermacher/gpt-oss-120b-abliterated-GGUF:MXFP4_MOE` | 128K / 4 (共享池) / **`f16`** / 4096 | G4 96GB 去审查 GPT-OSS 120B 原生 **`MXFP4_MOE`** |
| `g4-code` | `code` | `G4` (88G) | ollama | `qwen3-coder-next` | 256K / auto / `q8_0` / 2048 | G4 96GB 原版 Qwen3-Coder-Next 80B-A3B，自动 4 并发 |
| `g4-writing` | `writing` | `G4` (88G) | ollama | `qwen3:32b-q8_0` | 128K / auto / `q8_0` / 2048 | G4 96GB 近无损 Q8_0 Dense 32B，自动多并发 |

> 仍支持通过 `--engine vllm|llamacpp --model ...` 临时覆盖或自定义模型。

## 常用命令（Windows PowerShell）

```powershell
# 1. 查看全部 9 套精选预设（可按 --scenario re|code|writing 或 --gpu L4|A100|G4 过滤）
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

# 5. 查看状态 / 资源使用率面板 / 空闲自动停机 / 日志
python tools/colab_llm/colab_llm.py monitor                  # 自动识别当前会话，打印 RAM/GPU/显存/磁盘/并发槽位进度条
python tools/colab_llm/colab_llm.py monitor --watch 5        # 每 5 秒原地刷新（类似 Colab 网页右侧资源面板）
python tools/colab_llm/colab_llm.py idle-stop --idle-minutes 10   # 巡检 API 调用活跃度，连续 10 分钟无调用自动停机（活跃期自动保活）
python tools/colab_llm/colab_llm.py status -s <session>
python tools/colab_llm/colab_llm.py logs -s <session> --which engine

# 6. 用完立即停表并核对算力归零！
python tools/colab_llm/colab_llm.py stop -s <session>
# 或停止所有 llm-* 会话：
python tools/colab_llm/colab_llm.py stop --all-llm
```

## 在 Colab 网页 Notebook 中直接使用

仓库根目录已提供由 `tools/build_notebooks.py` 生成的自包含笔记本 **[`Colab_LLM_API.ipynb`](../../Colab_LLM_API.ipynb)**：
- 在 Google Colab 中选择 **打开笔记本 → GitHub → `wangding75/minimax-h3-colab` → `Colab_LLM_API.ipynb`** 即可直接下拉选择 9 套预设一键部署（内置前置验卡、OpenAI 鉴权 API、Cloudflare 隧道、流式自检与 60 秒定时监控）。
- 修改 `tools/colab_llm/*.py` 后运行 `python tools/build_notebooks.py` 即可同步重建笔记本。

也可在自定义 Notebook 中直接运行独立脚本：

```bash
python check_gpu.py --expect-gpu L4 --min-disk-gb 28
python remote_deploy.py --preset l4-re-code --api-key "sk-colab-your-key"
```
