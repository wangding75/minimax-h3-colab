# -*- coding: utf-8 -*-
"""產生 Colab 筆記本（在 repo 根目錄執行：python tools/build_notebooks.py）
  H3_Basic_ComfyUI.ipynb   基礎：ComfyUI＋H3 模型組＋OpenAI 生圖 API
  H3_Digital_Human.ipynb   數字人：基礎＋工作流＋上傳照片／貼提示詞／生成
  H3_Toybox.ipynb          Toybox 網頁前端
  Colab_LLM_API.ipynb             多場景 LLM OpenAI API（L4/A100 40G&80G/G4 滿血預設＋強制驗卡＋鑑權隧道）
  MiniMax_H3_Ultra_Web.ipynb      G4 96GB / H100 80GB / A100 80GB 滿血版：官方 BF16 影片＋P-H3-Image 全 BF16 生圖
  Colab_A100_80G_LLM_H3_Ultra.ipynb  A100 80G / G4 96G 二合一滿血工作站：去審查逆向/Code LLM API ＋ H3 Ultra 全 BF16（GPU 利用率排隊＋雙向顯存接力）
筆記本是產物，要改請改這支再重新產生。"""
import json, io, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
api = json.load(io.open('workflows/H3_digital_human_api.json', encoding='utf-8'))
fix_src = io.open('tools/userdata_slash_fix.py', encoding='utf-8').read()
image_api_src = io.open('tools/h3_openai_image_api.py', encoding='utf-8').read()
llm_presets_src = io.open('tools/colab_llm/presets.py', encoding='utf-8').read()
llm_check_gpu_src = io.open('tools/colab_llm/check_gpu.py', encoding='utf-8').read()
llm_remote_deploy_src = io.open('tools/colab_llm/remote_deploy.py', encoding='utf-8').read()
import sys as _sys
_sys.path.insert(0, os.path.join(ROOT, 'tools', 'colab_llm'))
import presets as _llm_preset_mod
_sc_zh = {'re': '逆向', 'code': 'Code', 'writing': '写作'}
_llm_preset_options = [
    f"{k} | {v['gpu']}{'(80G)' if v['gpu'] == 'A100' and float(v.get('min_vram_gb', 0)) >= 70 else ''} | {v['model']} ({'+'.join(_sc_zh.get(s, s) for s in v['scenarios'])})"
    for k, v in _llm_preset_mod.PRESETS.items()
]
_llm_preset_default = _llm_preset_options[0]
_llm_preset_param_json = json.dumps(_llm_preset_options, ensure_ascii=False)
_llm_80g_preset_options = [
    f"{k} | {v['gpu']}{'(80G)' if v['gpu'] == 'A100' and float(v.get('min_vram_gb', 0)) >= 70 else ''} | {v['model']} ({'+'.join(_sc_zh.get(s, s) for s in v['scenarios'])})"
    for k, v in _llm_preset_mod.PRESETS.items()
    if v['gpu'] in ('A100', 'G4')
]
_llm_80g_preset_default = next(
    (opt for opt in _llm_80g_preset_options if opt.startswith('a100-gemma4-unc-q8 |')),
    _llm_80g_preset_options[0],
)
_llm_80g_preset_param_json = json.dumps(_llm_80g_preset_options, ensure_ascii=False)
ui_wf = io.open('workflows/H3_digital_human.json', encoding='utf-8').read()
sample_prompt = api['7']['inputs']['prompt']
api['7']['inputs']['prompt'] = ''


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s}


def code(s):
    return {'cell_type': 'code', 'metadata': {'cellView': 'form'}, 'execution_count': None, 'outputs': [], 'source': s}


TQ = '"' * 3
cells = [
    md("""# MiniMax H3 數字人｜Colab 版（一張照片＋一段提示詞 → 會說話的影片）

由上往下依序執行。**執行階段請選 L4 GPU**（A100 也可以但很耗點數；T4 跑不動）。

| 步驟 | 做什麼 | 時間（主人 L4 實測） |
|---|---|---|
| ① 檢查＋安裝 | GPU／驅動不符就停下，不安裝；通過才裝 ComfyUI＋節點 | 約 1 分鐘 |
| ② 啟動 | 背景啟動 ComfyUI，工作流放進清單 | 約 1 分鐘 |
| ③ 開介面 | Colab 內建代理（推薦）；③-b 是 cloudflare 備援 | 數秒 |
| ④ 下載模型 | 約 37 GB（ComfyUI 確定正常才下載） | 約 1 分鐘 |
| ⑤ 上傳照片 | 人物照一張 | — |
| ⑥ 貼提示詞 | 用 H3 提示詞 skill 產生後整段貼上 | — |
| ⑦ 生成 | 10 秒影片 | 約 4 分鐘 |

只想用介面操作節點：跑 ①②③④ 就好。只想用表單生成影片：③ 可以跳過。

**Hugging Face 權杖（建議）**：左側欄「🔑 密鑰」新增 `HF_TOKEN`（請用**唯讀**權杖），並開啟「筆記本存取權」。

**交給桌面版 AI 生成**：跑 ①②③-b④，把 ③-b 的網址交給裝了 `h3-colab-digital-human` skill 的 AI（skill 在 repo 的 `skills/`）。

模型：`Minimax-h3_Singularity_x_10Eros-Max_PRISM`（int8，加速已融合，6 步）＋官方 Qwen3-VL 文字編碼器與 VAE。授權依照各來源模型。

最新版：<https://github.com/dseditor/minimax-h3-colab>"""),
    code("#@title ① 檢查環境＋安裝 ComfyUI（GPU 或驅動不符就停下，不會安裝）\nFIX_SRC = " + repr(fix_src) + """
import torch, shutil, subprocess, sys, os
from pathlib import Path
if not torch.cuda.is_available():
    raise RuntimeError('沒有 GPU：請到「執行階段 → 變更執行階段類型」選 L4 GPU，再重跑這格')
cap = torch.cuda.get_device_capability(0)
drv = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
print('GPU:', torch.cuda.get_device_name(0), '| capability', cap, '| VRAM', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')
print('驅動:', drv, '| 目前 PyTorch CUDA:', torch.version.cuda, '| 可用磁碟', round(shutil.disk_usage('/content').free / 2**30, 1), 'GiB')
if cap < (8, 0):
    raise RuntimeError(f'這張卡（capability {cap}）跑不動 int8 模型，沒有安裝任何東西。請換 L4（或 A100）再重跑。')
if int(drv.split('.')[0]) < 580:
    raise RuntimeError(f'驅動 {drv} 不支援 CUDA 13（需要 580 以上），沒有安裝任何東西。請換一台執行階段（L4）再試。')
print('✅ 環境檢查通過，開始安裝')
# HF 權杖先放進環境變數：之後啟動的 ComfyUI（含 ListHelper 的模型下載節點）都會沿用
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN'); print('已讀到 HF_TOKEN')
except Exception:
    print('沒有設定 HF_TOKEN，之後改用匿名下載（人多時可能被限速）')
COMFY = Path('/content/ComfyUI')
if not COMFY.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Comfy-Org/ComfyUI.git', str(COMFY)], check=True)
if not (torch.version.cuda or '').startswith('13'):
    print('安裝 CUDA 13 版 PyTorch（int8 ConvRot 權重需要）…')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch', 'torchvision', 'torchaudio',
                    '--index-url', 'https://download.pytorch.org/whl/cu130'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'requirements.txt'), 'huggingface_hub', 'hf_xet'], check=True)
# 預裝 ListHelper 節點組（含 ModelDownloader：在介面裡從 Hugging Face 抓模型）
LH = COMFY / 'custom_nodes' / 'ComfyUI-ListHelper'
if not LH.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/dseditor/ComfyUI-ListHelper.git', str(LH)], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(LH / 'requirements.txt')], check=True)
# Colab 內建代理（③）會把網址的 %2F 解開，工作流清單點開會 404 → 裝一個補路由的小節點
FIX = COMFY / 'custom_nodes' / 'colab_userdata_slash_fix'
FIX.mkdir(parents=True, exist_ok=True)
(FIX / '__init__.py').write_text(FIX_SRC, encoding='utf-8')
# 節點管理器（ComfyUI-Manager 已併入官方，用 pip 套件＋啟動旗標 --enable-manager）
if (COMFY / 'manager_requirements.txt').exists():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'manager_requirements.txt')], check=True)
out = subprocess.run([sys.executable, '-c', 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'],
                     capture_output=True, text=True)
print('ComfyUI 會用的 PyTorch：', out.stdout.strip(), out.stderr[-300:])
"""),
    code("#@title ② 啟動 ComfyUI（背景執行）＋把 H3 數字人工作流放進清單\nUI_WORKFLOW = " + repr(ui_wf) + """
import subprocess, time, urllib.request, sys
# --enable-cors-header：經 cloudflare 通道開介面時，瀏覽器的 Origin（trycloudflare 網址）
# 跟轉進來的 Host（127.0.0.1）對不上，ComfyUI 預設會回 403「存取遭拒」；開這個旗標才放行。
if 'server' in globals() and server.poll() is None:
    server.terminate(); server.wait(); print('已關閉舊的 ComfyUI，重新啟動')
# --enable-compress-response-body：介面要抓一大包節點清單和前端檔案，壓縮後走通道快很多。
# 節點管理器安全等級：normal- ＝可從清單裝節點，也可用 Git 網址安裝（本機模式下）。
# 這台 Colab 用完即丟；但 HF_TOKEN 在環境變數裡，自訂節點讀得到 → HF 權杖請用「唯讀」的。
cfg = COMFY / 'user' / '__manager' / 'config.ini'
cfg.parent.mkdir(parents=True, exist_ok=True)
if not cfg.exists():
    cfg.write_text('[default]\\nsecurity_level = normal-\\n', encoding='utf-8')
# 工作流放進清單（③、③-b 都看得到）；檔名用英文，避免網址編碼在代理上出問題
wf_dir = COMFY / 'user' / 'default' / 'workflows'
wf_dir.mkdir(parents=True, exist_ok=True)
(wf_dir / 'H3_digital_human.json').write_text(UI_WORKFLOW, encoding='utf-8')
old_cn = wf_dir / 'H3數字人.json'
if old_cn.exists(): old_cn.unlink()
Path('/content/H3_digital_human.json').write_text(UI_WORKFLOW, encoding='utf-8')
log = open('/content/comfyui.log', 'w')
server = subprocess.Popen([sys.executable, 'main.py', '--listen', '127.0.0.1', '--port', '8188', '--enable-cors-header', '--enable-manager', '--enable-compress-response-body'],
                          cwd=str(COMFY), stdout=log, stderr=subprocess.STDOUT)
for i in range(180):
    try:
        urllib.request.urlopen('http://127.0.0.1:8188/system_stats', timeout=2)
        print('ComfyUI 已啟動'); break
    except Exception:
        time.sleep(2)
else:
    print(open('/content/comfyui.log').read()[-3000:])
    raise RuntimeError('ComfyUI 沒有啟動成功，看上面的紀錄')
"""),
    code("""#@title ③ 開啟 ComfyUI 介面（推薦：Colab 內建代理，快、穩、網址不外流）
# 執行後下面會出現一個連結；顯示成 localhost 也沒關係，直接點它就會開新分頁。
# ⚠️ 開分頁的瀏覽器必須登入「跟這本 Colab 同一個 Google 帳號」；帳號不同就改用下一格 ③-b。
from google.colab import output
output.serve_kernel_port_as_window(8188)
# 如果左側工作流清單打不開（404），按下面下載 JSON，直接拖進 ComfyUI 畫面就好
from google.colab import files
files.download('/content/H3_digital_human.json')
"""),
    code("""#@title ③-b（備援）用 cloudflare 網址開介面：瀏覽器登入的 Google 帳號和 Colab 不同時用這格
# 會產生一個 trycloudflare 網址，點開就是 ComfyUI；也是交給桌面版 AI 操作時要給的網址。
# ⚠️ 網址沒有密碼，拿到的人都能用你的 GPU —— 不要貼到公開的地方。
import subprocess, re, time, json, urllib.request
if not Path('/content/cloudflared').exists():
    subprocess.run(['wget', '-q', '-O', '/content/cloudflared',
                    'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'], check=True)
    subprocess.run(['chmod', '+x', '/content/cloudflared'], check=True)
# 通道的輸出寫進檔案，不要接 PIPE：PIPE 沒人讀會塞滿，通道就卡住，網頁停在載入畫面
if 'tun' in globals() and tun.poll() is None:
    tun.terminate(); tun.wait()
open('/content/cloudflared.log', 'w').close()
tun = subprocess.Popen(['/content/cloudflared', 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:8188'],
                       stdout=open('/content/cloudflared.log', 'a'), stderr=subprocess.STDOUT)
url = None
for i in range(60):
    time.sleep(1)
    m = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', open('/content/cloudflared.log').read())
    if m:
        url = m.group(0); break
print('👉 ComfyUI 介面：', url or '（沒拿到網址，看 /content/cloudflared.log）')
"""),
    code("""#@title ④ 下載模型（約 37 GB）
# 預設直接從 Hugging Face 下載（最快）。HF 權杖已在 ① 讀入。
# 只有在 Hugging Face 撞到流量上限時，才勾選 USE_DRIVE_CACHE：
#   勾選後會從「我的雲端硬碟/H3_models」複製（比 HF 慢），雲端硬碟沒有的檔案才去 HF 抓並順便存一份。
USE_DRIVE_CACHE = False  #@param {type:"boolean"}
from huggingface_hub import hf_hub_download
import shutil, os
CACHE = None
if USE_DRIVE_CACHE:
    from google.colab import drive
    drive.mount('/content/drive')
    CACHE = Path('/content/drive/MyDrive/H3_models'); CACHE.mkdir(parents=True, exist_ok=True)
files = [
    ('OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM', 'Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors', 'diffusion_models'),
    ('Comfy-Org/MiniMax-H3', 'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', 'text_encoders'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_video_vae_int8_convrot.safetensors', 'vae'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_audio_vae_fp32.safetensors', 'vae'),
]
for repo, name, folder in files:
    target = COMFY / 'models' / folder / Path(name).name
    target.parent.mkdir(parents=True, exist_ok=True)
    cached = CACHE / Path(name).name if CACHE else None
    if not target.is_file():
        if cached and cached.is_file():
            print('從雲端硬碟複製', cached.name); shutil.copy(str(cached), str(target))
        else:
            got = Path(hf_hub_download(repo_id=repo, filename=name, local_dir='/content/hf'))
            shutil.move(str(got), str(target))
    if cached and not cached.is_file():
        print('存一份到雲端硬碟', cached.name); shutil.copy(str(target), str(cached))
    print(folder, target.name, f'{target.stat().st_size / 2**30:.1f} GiB')
"""),
    code("""#@title ⑤ 上傳人物照（一張）
from google.colab import files
from IPython.display import Image as _Img, display
up = files.upload()
IMAGE_NAME = list(up)[0]
(COMFY / 'input').mkdir(exist_ok=True)
(COMFY / 'input' / IMAGE_NAME).write_bytes(up[IMAGE_NAME])
display(_Img(data=up[IMAGE_NAME], width=320))
"""),
    code("#@title ⑥ 貼上提示詞＋設定（執行後下方會出現輸入框）\n"
         "# 執行這格後，下面會出現一個大的輸入框：把 skill 產生的整段提示詞直接貼進去就好，\n"
         "# 不用管引號、換行。貼完不用再執行這格，直接執行 ⑦。\n"
         "import ipywidgets as W\n"
         "from IPython.display import display\n"
         "SAMPLE_PROMPT = " + repr(sample_prompt) + "\n"
         """_keep = prompt_box.value if 'prompt_box' in globals() else SAMPLE_PROMPT   # 重跑這格不會洗掉已貼的內容
prompt_box = W.Textarea(value=_keep, placeholder='把整段提示詞貼在這裡',
                        layout=W.Layout(width='100%', height='320px'))
dur_box = W.IntSlider(value=10, min=5, max=15, step=1, description='秒數')
mp_box = W.FloatText(value=0.4, description='百萬像素')
seed_box = W.IntText(value=-1, description='seed（-1 隨機）')
clear_btn = W.Button(description='清空輸入框')
clear_btn.on_click(lambda _: setattr(prompt_box, 'value', ''))
count = W.HTML()
def _count(change=None):
    n = len(prompt_box.value.split())
    count.value = f'<b>{n}</b> 個英文字（官方建議 350～500）'
prompt_box.observe(_count, names='value'); _count()
display(W.VBox([W.HBox([clear_btn, count]), prompt_box, dur_box, mp_box, seed_box]))
"""),
    code("#@title ⑦ 生成影片\n"
         "import json, random, time, urllib.request\n"
         "from IPython.display import Video, display\n"
         "WORKFLOW = json.loads(" + repr(json.dumps(api, ensure_ascii=False)) + ")\n"
         """p = json.loads(json.dumps(WORKFLOW))
PROMPT = prompt_box.value.strip()
assert PROMPT, '⑥ 的輸入框是空的，請先貼上提示詞'
print('這次送出的提示詞開頭：', PROMPT[:160].replace(chr(10), ' '), '…（共', len(PROMPT.split()), '字）')
DURATION_SECONDS, MEGAPIXELS, SEED = dur_box.value, mp_box.value, seed_box.value
p['7']['inputs']['prompt'] = PROMPT
p['5']['inputs']['image'] = IMAGE_NAME
p['56']['inputs']['value'] = int(DURATION_SECONDS)
p['61']['inputs']['megapixels'] = float(MEGAPIXELS)
p['54']['inputs']['seed'] = SEED if SEED >= 0 else random.randint(0, 2**50)
req = urllib.request.Request('http://127.0.0.1:8188/prompt', data=json.dumps({'prompt': p}).encode(),
                             headers={'Content-Type': 'application/json'})
try:
    pid = json.loads(urllib.request.urlopen(req).read())['prompt_id']
except urllib.error.HTTPError as e:
    raise RuntimeError(e.read().decode()[:2000])
t0 = time.time(); print('已送出，生成中…（seed', p['54']['inputs']['seed'], '）')
while True:
    time.sleep(10)
    h = json.loads(urllib.request.urlopen('http://127.0.0.1:8188/history/' + pid).read())
    if pid in h:
        st = h[pid]['status']
        if st.get('status_str') == 'error':
            print(json.dumps(st, ensure_ascii=False)[:3000]); raise RuntimeError('生成失敗')
        break
    print(f'  {int(time.time() - t0)} 秒', end='\\r')
vids = [v for o in h[pid]['outputs'].values() for v in o.get('images', []) + o.get('videos', []) if v['filename'].endswith('.mp4')]
out = COMFY / 'output' / vids[0]['subfolder'] / vids[0]['filename']
print(f'完成，{(time.time() - t0) / 60:.1f} 分鐘：', out)
display(Video(str(out), embed=True, width=640))
from google.colab import files; files.download(str(out))
"""),
    code("""#@title 🔍 出問題時跑這格：看 GPU 與 ComfyUI 紀錄
import subprocess
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
log = open('/content/comfyui.log', encoding='utf-8', errors='ignore').read()
keys = ('error', 'Error', 'int8', 'quant', 'fallback', 'out of memory', 'loaded', 'Prompt executed')
print('\\n'.join(l for l in log.splitlines() if any(k in l for k in keys))[-4000:])
"""),
]


def without(cell, *snippets):
    """從共用格子拿掉數字人專用的片段；片段找不到就報錯，避免改了上面卻靜默沒拿掉。"""
    src = cell['source']
    for s in snippets:
        assert s in src, '找不到要拿掉的片段：' + s[:60]
        src = src.replace(s, '')
    return dict(cell, source=src)


HEAD_BASIC = md("""# MiniMax H3｜ComfyUI 基礎版 + OpenAI 生圖 API（Colab）

在 Colab 上裝好 ComfyUI 與 MiniMax H3 模型組，內建 **P-H3-Image 生圖／多圖編輯權重**、**同埠 OpenAI 相容生圖 API**、**全站認證碼保護** 與 **Google Drive 產物轉存**。
由上往下依序執行。**執行階段請選 L4 GPU**（A100 也可以但很耗點數；T4 跑不動）。

| 步驟 | 做什麼 | 時間（L4 實測） |
|---|---|---|
| ① 檢查＋安裝 | GPU／驅動不符就停下；通過才裝 ComfyUI＋節點管理器＋ListHelper＋OpenAI 生圖 API 與全站鑑權擴充 | 約 1 分鐘 |
| ② 啟動 | 背景啟動 ComfyUI（含 `/v1/images/generations`、`/v1/images/edits`、全站 `H3_API_KEY` 認證碼、Drive 產物轉存） | 約 1 分鐘 |
| ③ 開介面 | Colab 內建代理（推薦，免密碼，走本人 Google 帳號）；③-b 是 cloudflare 隧道（供 DramaClaw / 本機反代接入） | 數秒 |
| ④ 下載模型 | H3 影片基礎組約 37 GB ＋ 預設勾選 `INSTALL_IMAGE`（P-H3-Image 生圖權重約 10 GB，共約 47 GB） | 約 1–2 分鐘 |
| ⑤ 定時監控（選用） | 預設不停止，每 60 秒原地刷新 GPU、背景進程、OpenAI 生圖 API 狀態與 ComfyUI 紀錄（維持 Kernel 活躍，減少閒置斷線） | 持續執行 |

**推薦 DramaClaw 固定地址接入（零網域、零伺服器）**：
1. 在本機啟動固定反代：`python tools/local_proxy.py serve --api-key "<你的H3_API_KEY>"`
2. DramaClaw 中 **Advanced Custom（生圖）** 與 **ComfyUI（影片）** 兩個渠道的 Base URL 永遠固定填 `http://host.docker.internal:8189`（不需重改配置）；
3. 每次 Colab 重啟跑完 ③-b 後，在本機執行一行熱切換即可：`python tools/local_proxy.py set https://新網址.trycloudflare.com`（若自有 Cloudflare 網域，也可在密鑰設 `CF_TUNNEL_TOKEN` 直接固定公網網域）。

**Colab 密鑰建議（左側欄 🔑）**：
- `HF_TOKEN`（唯讀）：避免 Hugging Face 下載限速
- `H3_API_KEY`（強烈建議）：全站公網認證碼，開啟後外網存取 ComfyUI 與生圖 API 均需攜帶 `Authorization: Bearer` 或 `X-API-Key`
- `CF_TUNNEL_TOKEN`（選用）：Cloudflare Named Tunnel Token；留空自動回退臨時 `trycloudflare.com`

想直接做「會說話的數字人」：改開同一個 repo 的 `H3_Digital_Human.ipynb`。

模型：`Minimax-h3_Singularity_x_10Eros-Max_PRISM`（int8，加速已融合，6 步）＋官方 Qwen3-VL 文字編碼器與 VAE＋[PrunaAI P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image-Comfy)（掛在同一顆 H3 模型上）。授權依照各來源模型。

最新版：<https://github.com/dseditor/minimax-h3-colab>""")

C1_BASIC = code("#@title ① 檢查環境＋安裝 ComfyUI、OpenAI 生圖 API 與全站認證擴充（GPU 或驅動不符就停下）\nFIX_SRC = " + repr(fix_src) + "\nIMAGE_API_SRC = " + repr(image_api_src) + """
import torch, shutil, subprocess, sys, os
from pathlib import Path
if not torch.cuda.is_available():
    raise RuntimeError('沒有 GPU：請到「執行階段 → 變更執行階段類型」選 L4 GPU，再重跑這格')
cap = torch.cuda.get_device_capability(0)
drv = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
free_gib = round(shutil.disk_usage('/content').free / 2**30, 1)
print('GPU:', torch.cuda.get_device_name(0), '| capability', cap, '| VRAM', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')
print('驅動:', drv, '| 目前 PyTorch CUDA:', torch.version.cuda, '| 可用磁碟', free_gib, 'GiB')
if cap < (8, 0):
    raise RuntimeError(f'這張卡（capability {cap}）跑不動 int8 模型，沒有安裝任何東西。請換 L4（或 A100）再重跑。')
if int(drv.split('.')[0]) < 580:
    raise RuntimeError(f'驅動 {drv} 不支援 CUDA 13（需要 580 以上），沒有安裝任何東西。請換一台執行階段（L4）再試。')
if free_gib < 55:
    print(f'⚠️ 可用磁碟僅 {free_gib} GiB，同時裝 H3 影片＋P-H3-Image 約需 47 GB，空間較緊')
print('✅ 環境檢查通過，開始安裝')
# 讀取 Colab 密鑰（HF_TOKEN / H3_API_KEY / CF_TUNNEL_TOKEN）
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN'); print('已讀到 HF_TOKEN')
except Exception:
    print('沒有設定 HF_TOKEN，之後改用匿名下載（人多時可能被限速）')
for _secret_name in ('H3_API_KEY', 'H3_IMAGE_API_KEY', 'CF_TUNNEL_TOKEN'):
    try:
        from google.colab import userdata
        _val = (userdata.get(_secret_name) or '').strip()
        if _val:
            os.environ[_secret_name] = _val
            print(f'已從密鑰讀到 {_secret_name}')
    except Exception:
        pass
COMFY = Path('/content/ComfyUI')
if not COMFY.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Comfy-Org/ComfyUI.git', str(COMFY)], check=True)
if not (torch.version.cuda or '').startswith('13'):
    print('安裝 CUDA 13 版 PyTorch（int8 ConvRot 權重需要）…')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch', 'torchvision', 'torchaudio',
                    '--index-url', 'https://download.pytorch.org/whl/cu130'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'requirements.txt'), 'huggingface_hub', 'hf_xet'], check=True)
# 預裝 ListHelper 節點組（含 ModelDownloader：在介面裡從 Hugging Face 抓模型）
LH = COMFY / 'custom_nodes' / 'ComfyUI-ListHelper'
if not LH.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/dseditor/ComfyUI-ListHelper.git', str(LH)], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(LH / 'requirements.txt')], check=True)
# Colab 內建代理（③）會把網址的 %2F 解開，工作流清單點開會 404 → 裝一個補路由的小節點
FIX = COMFY / 'custom_nodes' / 'colab_userdata_slash_fix'
FIX.mkdir(parents=True, exist_ok=True)
(FIX / '__init__.py').write_text(FIX_SRC, encoding='utf-8')
# 同埠 OpenAI 相容生圖／多圖編輯 API + 全站認證碼中介軟體（custom_nodes/h3_openai_image_api）
IMG_API = COMFY / 'custom_nodes' / 'h3_openai_image_api'
IMG_API.mkdir(parents=True, exist_ok=True)
(IMG_API / '__init__.py').write_text(IMAGE_API_SRC, encoding='utf-8')
print('✅ 已安裝同埠 OpenAI 生圖 API 與全站認證擴充（custom_nodes/h3_openai_image_api）')
# 節點管理器（ComfyUI-Manager 已併入官方，用 pip 套件＋啟動旗標 --enable-manager）
if (COMFY / 'manager_requirements.txt').exists():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'manager_requirements.txt')], check=True)
out = subprocess.run([sys.executable, '-c', 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'],
                     capture_output=True, text=True)
print('ComfyUI 會用的 PyTorch：', out.stdout.strip(), out.stderr[-300:])
""")

C2_BASIC = code("""#@title ② 啟動 ComfyUI（背景執行，含 OpenAI 生圖 API、全站認證碼與 Google Drive 產物轉存）
#@markdown **產物自動轉存 Google Drive**：勾選後 ComfyUI 產出的所有圖片與影片直接存到「我的雲端硬碟/`DRIVE_OUTPUT_DIR`」，Colab 關機也不會遺失。
SAVE_TO_DRIVE = True  #@param {type:"boolean"}
DRIVE_OUTPUT_DIR = "H3_output"  #@param {type:"string"}
#@markdown 🔐 **全站公網認證碼（強烈建議設定）**：留空則沿用 Colab 密鑰 `H3_API_KEY`（或舊名 `H3_IMAGE_API_KEY`）；設定後公網存取 ComfyUI 與 OpenAI 生圖 API 一律驗證 `Authorization: Bearer` / `X-API-Key`（Colab 內建代理 ③ 不受影響）。
API_KEY = ""  #@param {type:"string"}
#@markdown **公開放行成品 `/view`（使用本機反代 `local_proxy.py` 時保持關閉即可 100% 鎖死）**：僅在「開了認證碼＋不走本機反代＋DramaClaw 直連公網域名下載影片」時勾選。
ALLOW_PUBLIC_VIEW_OUTPUT = False  #@param {type:"boolean"}
#@markdown **強制回傳 base64（建議 DramaClaw 勾選）**：直接把圖片透過 JSON 回傳；取消則依請求 `response_format` 回傳 `url` 或 `b64_json`。
RETURN_B64 = True  #@param {type:"boolean"}
import subprocess, time, urllib.request, json, sys, os
# --enable-cors-header：經 cloudflare 通道開介面時，瀏覽器的 Origin（trycloudflare 網址）
# 跟轉進來的 Host（127.0.0.1）對不上，ComfyUI 預設會回 403「存取遭拒」；開這個旗標才放行。
if 'server' in globals() and server.poll() is None:
    server.terminate(); server.wait(); print('已關閉舊的 ComfyUI，重新啟動')
# --enable-compress-response-body：介面要抓一大包節點清單和前端檔案，壓縮後走通道快很多。
# 節點管理器安全等級：normal- ＝可從清單裝節點，也可用 Git 網址安裝（本機模式下）。
# 這台 Colab 用完即丟；但 HF_TOKEN 在環境變數裡，自訂節點讀得到 → HF 權杖請用「唯讀」的。
cfg = COMFY / 'user' / '__manager' / 'config.ini'
cfg.parent.mkdir(parents=True, exist_ok=True)
if not cfg.exists():
    cfg.write_text('[default]\\nsecurity_level = normal-\\n', encoding='utf-8')
# 直接使用 --output-directory 指向 Google Drive，不建符號連結，避免 ComfyUI 報 outside output folder
output_root = COMFY / 'output'
if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        rel = (DRIVE_OUTPUT_DIR or 'H3_output').strip().strip('/') or 'H3_output'
        output_root = Path('/content/drive/MyDrive') / rel
    except Exception as e:
        print('⚠️ 沒有掛上 Google Drive（', e, '）：這次的圖片／影片只會存在 Colab 暫存空間')
output_root.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT = output_root
effective_key = API_KEY.strip() or os.environ.get('H3_API_KEY', '').strip() or os.environ.get('H3_IMAGE_API_KEY', '').strip()
env = dict(
    os.environ,
    H3_COMFY_PORT='8188',
    H3_IMAGE_FORCE_B64='1' if RETURN_B64 else '0',
    H3_ALLOW_PUBLIC_VIEW_OUTPUT='1' if ALLOW_PUBLIC_VIEW_OUTPUT else '0',
)
if effective_key:
    env['H3_API_KEY'] = effective_key
    env['H3_IMAGE_API_KEY'] = effective_key
else:
    env.pop('H3_API_KEY', None)
    env.pop('H3_IMAGE_API_KEY', None)
log = open('/content/comfyui.log', 'w')
cmd = [
    sys.executable, 'main.py',
    '--listen', '127.0.0.1', '--port', '8188',
    '--output-directory', str(output_root),
    '--enable-cors-header', '--enable-manager', '--enable-compress-response-body',
]
server = subprocess.Popen(cmd, cwd=str(COMFY), env=env, stdout=log, stderr=subprocess.STDOUT)
for i in range(180):
    try:
        urllib.request.urlopen('http://127.0.0.1:8188/system_stats', timeout=2)
        print('✅ ComfyUI 已啟動 | 產物輸出目錄：', output_root); break
    except Exception:
        time.sleep(2)
else:
    print(open('/content/comfyui.log').read()[-3000:])
    raise RuntimeError('ComfyUI 沒有啟動成功，看上面的紀錄')
try:
    h = json.loads(urllib.request.urlopen('http://127.0.0.1:8188/v1/h3-image/health', timeout=5).read())
    print(
        '🖼 OpenAI 生圖 API 已掛載 | 權重就緒：', h.get('ready'),
        '| 🔐 全站公網認證：', '已開啟' if h.get('site_auth_enabled') else '未開啟（建議設定 H3_API_KEY）',
        '| /view 公開放行：', h.get('allow_public_view_output'),
    )
    if not h.get('ready'):
        print('   尚缺權重（跑完 ④ 即可生圖）：', ', '.join(h.get('missing') or []))
except Exception as e:
    print('⚠️ 無法讀取 /v1/h3-image/health，請檢查 /content/comfyui.log：', e)
""")

C3_BASIC = without(cells[3], """# 如果左側工作流清單打不開（404），按下面下載 JSON，直接拖進 ComfyUI 畫面就好
from google.colab import files
files.download('/content/H3_digital_human.json')
""")

C3B_BASIC = code("""#@title ③-b（對外隧道 / 本機固定反代接入）啟動 Cloudflare Tunnel
#@markdown **選用：Cloudflare Named Tunnel Token（固定公網網域用）**：留空則沿用 Colab 密鑰 `CF_TUNNEL_TOKEN`；皆留空時自動走免網域臨時 `trycloudflare.com`（搭配本機固定反代 `tools/local_proxy.py`）。
CF_TUNNEL_TOKEN = ""  #@param {type:"string"}
#@markdown 若使用 Named Tunnel，可填你的固定網域（如 `https://h3.example.com`）便於列印接入指令。
FIXED_PUBLIC_URL = ""  #@param {type:"string"}
import subprocess, re, time, json, os, urllib.request
if not Path('/content/cloudflared').exists():
    subprocess.run(['wget', '-q', '-O', '/content/cloudflared',
                    'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'], check=True)
    subprocess.run(['chmod', '+x', '/content/cloudflared'], check=True)
# 通道的輸出寫進檔案，不要接 PIPE：PIPE 沒人讀會塞滿，通道就卡住，網頁停在載入畫面
if 'tun' in globals() and tun.poll() is None:
    tun.terminate(); tun.wait()
open('/content/cloudflared.log', 'w').close()
token = CF_TUNNEL_TOKEN.strip() or os.environ.get('CF_TUNNEL_TOKEN', '').strip()
url = None
if token:
    tun = subprocess.Popen(
        ['/content/cloudflared', 'tunnel', '--no-autoupdate', 'run', '--token', token],
        stdout=open('/content/cloudflared.log', 'a'),
        stderr=subprocess.STDOUT,
    )
    time.sleep(4)
    url = FIXED_PUBLIC_URL.strip().rstrip('/') or '(已啟動 Cloudflare Named Tunnel，請使用你在 Zero Trust 設定的固定網域)'
    print('✅ Cloudflare Named Tunnel 已啟動（固定網域模式）')
    print('👉 固定網域：', url)
else:
    tun = subprocess.Popen(
        ['/content/cloudflared', 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:8188'],
        stdout=open('/content/cloudflared.log', 'a'),
        stderr=subprocess.STDOUT,
    )
    for i in range(60):
        time.sleep(1)
        m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', open('/content/cloudflared.log').read())
        if m:
            url = m.group(0); break
    if url:
        print('👉 本次臨時隧道網址：', url)
        print('👉 本機固定反代一行熱切換：')
        print(f'   python tools/local_proxy.py set {url}')
        print('👉 DramaClaw 永久固定填寫的 Base URL（透過本機反代）：http://host.docker.internal:8189')
    else:
        print('（沒拿到網址，看 /content/cloudflared.log）')
if url and url.startswith('https://') and 'OUTPUT_ROOT' in globals():
    try:
        (Path(OUTPUT_ROOT) / 'current_url.txt').write_text(url + '\\n', encoding='utf-8')
        print('📝 已記錄最新網址至：', Path(OUTPUT_ROOT) / 'current_url.txt')
    except Exception:
        pass
try:
    h = json.loads(urllib.request.urlopen('http://127.0.0.1:8188/v1/h3-image/health', timeout=5).read())
    print(
        '🖼 生圖權重狀態：', '✅ 已就緒' if h.get('ready') else '⏳ 尚未下載，請接著執行 ④',
        '| 🔐 全站公網認證：', '✅ 已開啟' if h.get('site_auth_enabled') else '⚠️ 未開啟（建議設定 H3_API_KEY）',
    )
except Exception:
    pass
""")

C4_BASIC = code("""#@title ④ 下載模型（H3 基礎約 37 GB；勾選生圖共約 47 GB）
# 預設直接從 Hugging Face 下載（最快）。HF 權杖已在 ① 讀入。
# 只有在 Hugging Face 撞到流量上限時，才勾選 USE_DRIVE_CACHE：
#   勾選後會從「我的雲端硬碟/H3_models」複製（比 HF 慢），雲端硬碟沒有的檔案才去 HF 抓並順便存一份。
USE_DRIVE_CACHE = False  #@param {type:"boolean"}
#@markdown 🖼 **加裝 P-H3-Image 生圖與多圖編輯權重（約 10 GB）**：掛在同一顆 H3 模型上，啟用 `/v1/images/generations` 與 `/v1/images/edits`。
INSTALL_IMAGE = True  #@param {type:"boolean"}
from huggingface_hub import hf_hub_download
import shutil, os, json, urllib.request
CACHE = None
if USE_DRIVE_CACHE:
    from google.colab import drive
    drive.mount('/content/drive')
    CACHE = Path('/content/drive/MyDrive/H3_models'); CACHE.mkdir(parents=True, exist_ok=True)
files = [
    ('OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM', 'Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors', 'diffusion_models'),
    ('Comfy-Org/MiniMax-H3', 'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', 'text_encoders'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_video_vae_int8_convrot.safetensors', 'vae'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_audio_vae_fp32.safetensors', 'vae'),
] + ([
    ('PrunaAI/P-H3-Image-Comfy', 'loras/p-h3-image_lora_bf16.safetensors', 'loras'),
    ('PrunaAI/P-H3-Image-Comfy', 'text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors', 'text_encoders'),
    ('PrunaAI/P-H3-Image-Comfy', 'vae/p-h3-image_vae_int8_convrot.safetensors', 'vae'),
] if INSTALL_IMAGE else [])
for repo, name, folder in files:
    target = COMFY / 'models' / folder / Path(name).name
    target.parent.mkdir(parents=True, exist_ok=True)
    cached = CACHE / Path(name).name if CACHE else None
    if not target.is_file():
        if cached and cached.is_file():
            print('從雲端硬碟複製', cached.name); shutil.copy(str(cached), str(target))
        else:
            got = Path(hf_hub_download(repo_id=repo, filename=name, local_dir='/content/hf'))
            shutil.move(str(got), str(target))
    if cached and not cached.is_file():
        print('存一份到雲端硬碟', cached.name); shutil.copy(str(target), str(cached))
    print(folder, target.name, f'{target.stat().st_size / 2**30:.1f} GiB')
try:
    h = json.loads(urllib.request.urlopen('http://127.0.0.1:8188/v1/h3-image/health', timeout=5).read())
    print('✅ OpenAI 生圖 API 權重狀態：', '已就緒（模型：' + ', '.join(h.get('models') or []) + '）' if h.get('ready') else '尚缺：' + ', '.join(h.get('missing') or []))
except Exception:
    pass
""")

C_WATCH_BASIC = code("""#@title ⑤（選用）定時監控：每 60 秒原地刷新 GPU、OpenAI 生圖 API 狀態與 ComfyUI 紀錄
#@markdown 預設不停止，每分鐘原地刷新一次狀態（有助於維持 Jupyter Kernel 活躍，減少閒置斷線）。
#@markdown ⚠️ 監控期間會持續佔用 Kernel 並消耗 GPU 運算單元；如需重跑上方儲存格，請先按本格左側的 ⏹ 停止（不會關閉背景 ComfyUI 與隧道）。
INTERVAL_SECONDS = 60  #@param {type:"integer"}
#@markdown 最長執行分鐘數：`0` 表示預設不停止；填正整數（如 `360`）可在時間到時自動停止監控，避免忘關持續消耗算力。
MAX_MINUTES = 0  #@param {type:"integer"}
#@markdown 原地刷新輸出（強烈建議開啟，避免長時間累積數百屏輸出導致瀏覽器卡死斷連）。
CLEAR_OUTPUT = True  #@param {type:"boolean"}
import itertools, json, os, subprocess, time, urllib.request
from pathlib import Path

try:
    from IPython.display import clear_output
except Exception:
    clear_output = None

_interval = max(5, int(INTERVAL_SECONDS))
_max_min = max(0, int(MAX_MINUTES))
_start = time.monotonic()
_log_keys = (
    'error', 'Error', 'Traceback', 'int8', 'quant', 'fallback',
    'out of memory', 'loaded', 'Prompt executed', 'h3_openai_image_api',
)


def _proc_status(var_name):
    proc = globals().get(var_name)
    if proc is None:
        return '未由此筆記本啟動'
    rc = proc.poll()
    return f'✅ 運行中 (PID {proc.pid})' if rc is None else f'❌ 已退出 (code={rc})'


def _local_get_json(url, timeout=5):
    api_key = (
        str(globals().get('effective_key') or '').strip()
        or os.environ.get('H3_API_KEY', '').strip()
        or os.environ.get('H3_IMAGE_API_KEY', '').strip()
    )
    headers = {'Authorization': f'Bearer {api_key}', 'X-API-Key': api_key} if api_key else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8', errors='ignore'))


def _render_once(tick):
    elapsed_min = (time.monotonic() - _start) / 60.0
    now_str = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    limit_str = '預設不停止' if _max_min == 0 else f'上限 {_max_min} 分鐘'
    if CLEAR_OUTPUT and clear_output is not None:
        clear_output(wait=True)
    print(f'=== ⏱ H3 定時監控｜第 {tick} 次刷新｜{now_str} ===')
    print(f'已運行：{elapsed_min:.1f} 分鐘 | 間隔：{_interval} 秒 | 模式：{limit_str}')
    print(f"背景進程：ComfyUI = {_proc_status('server')} | Cloudflare 隧道 = {_proc_status('tun')}")
    try:
        q = _local_get_json('http://127.0.0.1:8188/queue', timeout=3)
        print(f"ComfyUI 佇列：執行中 {len(q.get('queue_running') or [])} | 等待中 {len(q.get('queue_pending') or [])}")
    except Exception:
        pass
    print()
    print('=== GPU 狀態（nvidia-smi）===')
    try:
        gpu = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=15)
        print((gpu.stdout or gpu.stderr).strip())
    except Exception as e:
        print('nvidia-smi 執行失敗：', e)
    print()
    try:
        h = _local_get_json('http://127.0.0.1:8188/v1/h3-image/health', timeout=5)
        print('=== OpenAI 生圖 API 健康檢查 ===')
        print(json.dumps(h, ensure_ascii=False, indent=2))
    except Exception as e:
        print('=== OpenAI 生圖 API 未回應 ===', e)
    print()
    print('=== ComfyUI 關鍵紀錄 ===')
    log_path = Path('/content/comfyui.log')
    if log_path.is_file():
        with log_path.open('rb') as _fh:
            _fh.seek(0, os.SEEK_END)
            _fh.seek(max(0, _fh.tell() - 512 * 1024))
            log_text = _fh.read().decode('utf-8', errors='ignore')
        lines = log_text.splitlines()
        matched = [l for l in lines if any(k in l for k in _log_keys)]
        if matched:
            print('\\n'.join(matched)[-4000:])
        else:
            print('\\n'.join(lines[-20:])[-2000:] or '（尚無紀錄）')
    else:
        print('（尚未找到 /content/comfyui.log，請先執行 ② 啟動 ComfyUI）')


try:
    for _tick in itertools.count(1):
        _t0 = time.monotonic()
        _render_once(_tick)
        _now = time.monotonic()
        if _max_min > 0 and (_now - _start) >= _max_min * 60:
            print(f'\\n⏱ 已達設定上限（{_max_min} 分鐘），自動結束定時監控（ComfyUI 與隧道仍在背景運行）。', flush=True)
            break
        _sleep_s = max(1.0, _interval - (_now - _t0))
        if _max_min > 0:
            _sleep_s = min(_sleep_s, _max_min * 60 - (_now - _start))
        print(f'\\n下次刷新：約 {int(round(_sleep_s))} 秒後（按 ⏹ 可隨時停止監控，不會關閉 ComfyUI 與隧道）', flush=True)
        time.sleep(_sleep_s)
except KeyboardInterrupt:
    print('\\n⏹ 已停止定時監控（ComfyUI 與 Cloudflare 隧道仍在背景運行）。', flush=True)
""")

C_DIAG_BASIC = code("""#@title 🔍 出問題時跑這格：看 GPU、OpenAI 生圖 API 狀態與 ComfyUI 紀錄
import subprocess, urllib.request, json
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
try:
    h = json.loads(urllib.request.urlopen('http://127.0.0.1:8188/v1/h3-image/health', timeout=5).read())
    print('=== OpenAI 生圖 API 健康檢查 ===')
    print(json.dumps(h, ensure_ascii=False, indent=2))
except Exception as e:
    print('=== OpenAI 生圖 API 未回應 ===', e)
log = open('/content/comfyui.log', encoding='utf-8', errors='ignore').read()
keys = ('error', 'Error', 'Traceback', 'int8', 'quant', 'fallback', 'out of memory', 'loaded', 'Prompt executed', 'h3_openai_image_api')
print('\\n'.join(l for l in log.splitlines() if any(k in l for k in keys))[-4000:])
""")

# ---------------------------------------------------------------- H3 Toybox（網頁前端）
# ComfyUI 只當背景引擎、不開它的介面；瀏覽器只開 toybox/ 這個前端（Colab 內建代理）。
TOYBOX = [
    md("""# H3 Toybox｜Colab 版（可愛的 MiniMax H3 網頁前端）

把想像丟進玩具箱，搖一搖就變成影片 🧸 ComfyUI 只在背景當引擎，**不用開 ComfyUI 介面**，所有操作都在 H3 Toybox 網頁裡。

由上往下依序執行。**執行階段請選 L4 GPU**（A100 也可以但很耗點數；T4 跑不動）。

| 步驟 | 做什麼 |
|---|---|
| ① 檢查＋安裝 | GPU／驅動不符就停下；通過才裝 ComfyUI、3 個節點組、H3 Toybox |
| ② 下載模型 | 約 50 GB（含 7 GB 的提示詞改寫模型，可以不勾）；勾「加裝生圖」再多約 10 GB |
| ③ 啟動＋開網頁 | 背景啟動 ComfyUI 與 H3 Toybox，用 Colab 內建代理開網頁；作品預設存到雲端硬碟「H3Toybox」資料夾 |
| ③-b | 瀏覽器的 Google 帳號和 Colab 不同時，改用 cloudflare 網址 |

**網頁裡能做的事**
- 🖼 **圖片**（選用）：文生圖，或拿最多 8 張圖做編輯（換表情、換衣服、換風格、把人放進場景）。用 [P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image-Comfy) 掛在同一顆 H3 模型上，只多約 10 GB
- 🤖 **短片 Agent**：一句話規劃成多段短片（要先在 ⚙ 設定填 Gemini 金鑰）
- 🧸 **參考生成**：圖片 9 張／影片 3 支／聲音 3 段當參考，提示詞裡用 `@圖片1` 標記
- 🎞 **頭尾格**：只放首格、只放尾格、或兩張都放
- ✏️ **純文字**：只靠一段描述
- 🧵 **延伸影片**：參考影片勾「延伸這支影片」，新片段會從它的最後一格接下去，並自動接回原片
- ✨ **提示詞改寫**：把中文描述擴寫成 H3 規格的英文提示詞（改寫結果預設收起來）。預設用 H3 官方的 9B 改寫模型；也可以在 ⚙ 設定改用 **Gemini** 或 **OpenAI 相容端點**
- ⚡ **快速模式**（預設開）：8 步出片；關掉是 12 步
- 📁 **素材庫資料夾**：把圖片、影片、聲音拖進資料夾整理
- 每支影片都會顯示目前做到哪一步、還要多久

**Hugging Face 權杖（建議）**：左側欄「🔑 密鑰」新增 `HF_TOKEN`（請用**唯讀**權杖），並開啟「筆記本存取權」。

模型：`Minimax-h3_Singularity_x_10Eros-Max_PRISM`（int8）＋官方 Qwen3-VL 文字編碼器與 VAE；LoRA、語意橋、潛空間放大器與改寫模型鏡像在 [dseditor/minimax-h3-studio-assets](https://huggingface.co/dseditor/minimax-h3-studio-assets)（各檔來源見該頁）。授權依照各來源模型。

最新版：<https://github.com/dseditor/minimax-h3-colab>"""),
    code("""#@title ① 檢查環境＋安裝 ComfyUI、節點與 H3 Toybox（GPU 或驅動不符就停下，不會安裝）
import torch, shutil, subprocess, sys, os
from pathlib import Path
if not torch.cuda.is_available():
    raise RuntimeError('沒有 GPU：請到「執行階段 → 變更執行階段類型」選 L4 GPU，再重跑這格')
cap = torch.cuda.get_device_capability(0)
drv = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
print('GPU:', torch.cuda.get_device_name(0), '| capability', cap, '| VRAM', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')
print('驅動:', drv, '| 可用磁碟', round(shutil.disk_usage('/content').free / 2**30, 1), 'GiB')
if cap < (8, 0):
    raise RuntimeError(f'這張卡（capability {cap}）跑不動 int8 模型，沒有安裝任何東西。請換 L4（或 A100）再重跑。')
if int(drv.split('.')[0]) < 580:
    raise RuntimeError(f'驅動 {drv} 不支援 CUDA 13（需要 580 以上），沒有安裝任何東西。請換一台執行階段（L4）再試。')
if shutil.disk_usage('/content').free < 72 * 2**30:
    raise RuntimeError('磁碟剩不到 72 GiB，放不下約 60 GB 的模型。請換一台執行階段。')
print('✅ 環境檢查通過，開始安裝')
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN'); print('已讀到 HF_TOKEN')
except Exception:
    print('沒有設定 HF_TOKEN，之後改用匿名下載（人多時可能被限速）')

def clone(url, dest):
    if not Path(dest).exists():
        subprocess.run(['git', 'clone', '--depth', '1', url, str(dest)], check=True)
    else:
        subprocess.run(['git', '-C', str(dest), 'pull', '--ff-only'], check=False)

COMFY = Path('/content/ComfyUI')
clone('https://github.com/Comfy-Org/ComfyUI.git', COMFY)
if not (torch.version.cuda or '').startswith('13'):
    print('安裝 CUDA 13 版 PyTorch（int8 ConvRot 權重需要）…')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch', 'torchvision', 'torchaudio',
                    '--index-url', 'https://download.pytorch.org/whl/cu130'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'requirements.txt'), 'huggingface_hub', 'hf_xet'], check=True)
# 工作流用到的三個節點組（都不會動到 PyTorch）
NODES = {
    'minimax-h3-audio-t8': 'https://github.com/T8mars/comfyui-minimax-h3-audio-T8',        # 語意橋 Semantic Bridge
    'comfyui-SelfLift': 'https://github.com/facok/comfyui-SelfLift',                      # 低解析度→潛空間放大→高解析度
    'ComfyUI-H3-Motion-Context': 'https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context',  # 延伸影片（氣鎖）
}
for name, url in NODES.items():
    clone(url, COMFY / 'custom_nodes' / name)
# 導演 Skill 只是文字檔：放在 custom_nodes 外面，不載入它的節點
clone('https://github.com/T8mars/comfyui-minimax-h3-prompt-enhancer-T8', '/content/t8-enhancer')
# H3 Toybox 本體
clone('https://github.com/dseditor/minimax-h3-colab.git', '/content/minimax-h3-colab')
APP = Path('/content/minimax-h3-colab/toybox')
print('ffmpeg:', shutil.which('ffmpeg') or '沒有（延伸影片會失敗）')
out = subprocess.run([sys.executable, '-c', 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'],
                     capture_output=True, text=True)
print('ComfyUI 會用的 PyTorch：', out.stdout.strip(), out.stderr[-300:])
print('✅ 安裝完成')
"""),
    code("""#@title ② 下載模型（約 50 GB）
# 預設直接從 Hugging Face 下載（最快）。HF 權杖已在 ① 讀入。
# 只有在 Hugging Face 撞到流量上限時，才勾選 USE_DRIVE_CACHE：
#   勾選後會從「我的雲端硬碟/H3_models」複製（比 HF 慢），雲端硬碟沒有的檔案才去 HF 抓並順便存一份。
USE_DRIVE_CACHE = False  #@param {type:"boolean"}
#@markdown 不勾就少下載 7 GB：網頁的本地改寫會關掉，可以到 ⚙ 設定改用 Gemini 或 OpenAI 端點改寫。
INCLUDE_REWRITER = True  #@param {type:"boolean"}
#@markdown 🖼 加裝生圖（多約 10 GB）：網頁的「圖片」分頁可以文生圖、拿最多 8 張圖做編輯。掛在同一顆 H3 模型上。
INSTALL_IMAGE = True  #@param {type:"boolean"}
from huggingface_hub import hf_hub_download
import shutil, time
CACHE = None
if USE_DRIVE_CACHE:
    from google.colab import drive
    drive.mount('/content/drive')
    CACHE = Path('/content/drive/MyDrive/H3_models'); CACHE.mkdir(parents=True, exist_ok=True)
ASSETS = 'dseditor/minimax-h3-studio-assets'
files = [  # (repo, 檔案, 放到 models/ 底下的哪裡)
    ('OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM', 'Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors', 'diffusion_models'),
    ('Comfy-Org/MiniMax-H3', 'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', 'text_encoders'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_video_vae_int8_convrot.safetensors', 'vae'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_audio_vae_fp32.safetensors', 'vae'),
    # pika flex Ref2VA（2026-11-04 取代 dmad）：影片與 32×32 TTS 共用這一顆
    ('Comfy-Org/MiniMax-H3', 'loras/pika_h3_flex_ref2va_v1_bf16.safetensors', 'loras'),
] + [(ASSETS, f, str(Path(f).parent)) for f in [
    'loras/minimax_h3_turbo_v4_step600_ema_DasiwaREF2VAHybridV1_0_curveproj1025_compat_v001.safetensors',
    'loras/MysticXXX_MMH3-V2.safetensors',
    'loras/H3_Combat_V2.safetensors',
    'loras/Motion_Repair.safetensors',
    'loras/H3_SPEED_slider.safetensors',
    'semantic_bridge/t8_compat/BUNNY_H3_ActionLogic_Bridge_V1_T8_Compat.safetensors',
    'latent_upscale_models/minimax_h3_latent_upscaler_3d_fp16_V2.safetensors',
] + (['text_encoders/minimax_h3_rewriter_ref2va_qwen3.5_9b_w4a8.safetensors'] if INCLUDE_REWRITER else [])] + ([
    ('PrunaAI/P-H3-Image-Comfy', 'loras/p-h3-image_lora_bf16.safetensors', 'loras'),
    ('PrunaAI/P-H3-Image-Comfy', 'text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors', 'text_encoders'),
    ('PrunaAI/P-H3-Image-Comfy', 'vae/p-h3-image_vae_int8_convrot.safetensors', 'vae'),
] if INSTALL_IMAGE else [])
t0 = time.time()
for repo, name, folder in files:
    target = COMFY / 'models' / folder / Path(name).name
    target.parent.mkdir(parents=True, exist_ok=True)
    cached = CACHE / Path(name).name if CACHE else None
    if not target.is_file():
        if cached and cached.is_file():
            print('從雲端硬碟複製', cached.name); shutil.copy(str(cached), str(target))
        else:
            got = Path(hf_hub_download(repo_id=repo, filename=name, local_dir='/content/hf'))
            shutil.move(str(got), str(target))
    if cached and not cached.is_file():
        print('存一份到雲端硬碟', cached.name); shutil.copy(str(target), str(cached))
    print(f'{folder:<28} {target.name[:60]:<60} {target.stat().st_size / 2**30:5.1f} GiB')
# 官方提示詞寫作指南（改寫模型照它寫）
GUIDES = APP / 'guides'; GUIDES.mkdir(exist_ok=True)
for g in ('VIDEO_PROMPT_WRITING_GUIDE_ref_en.md', 'VIDEO_PROMPT_WRITING_GUIDE_base_en.md'):
    got = Path(hf_hub_download(repo_id='MiniMaxAI/MiniMax-H3', filename='docs/' + g, local_dir='/content/hf'))
    shutil.copy(str(got), str(GUIDES / g))
print(f'✅ 下載完成，{(time.time() - t0) / 60:.1f} 分鐘')
"""),
    code("""#@title ③ 啟動 ComfyUI（背景）＋ H3 Toybox，開網頁
# 執行後下面會出現一個連結；顯示成 localhost 也沒關係，直接點它就會開新分頁。
# ⚠️ 開分頁的瀏覽器必須登入「跟這本 Colab 同一個 Google 帳號」；帳號不同就改用下一格 ③-b。
#@markdown **作品存到雲端硬碟**：素材庫、資料夾、生成的影片、生成紀錄都放在「我的雲端硬碟/H3Toybox」，
#@markdown 斷線或不小心關掉執行階段，重開後再跑一次 ①②③ 東西都還在。第一次會跳出授權視窗，按同意即可。
SAVE_TO_DRIVE = True  #@param {type:"boolean"}
#@markdown API 金鑰也存到雲端硬碟（下次不用重貼；但雲端硬碟裡會有一份金鑰檔）
SAVE_API_KEYS = False  #@param {type:"boolean"}
import subprocess, time, urllib.request, json, sys, os, shutil
def wait_http(url, name, log, tries=180):
    for i in range(tries):
        try:
            urllib.request.urlopen(url, timeout=2); print(name, '已啟動'); return
        except Exception:
            time.sleep(2)
    print(open(log, encoding='utf-8', errors='ignore').read()[-3000:])
    raise RuntimeError(name + ' 沒有啟動成功，看上面的紀錄')

for proc in ('server', 'toybox'):
    if proc in globals() and globals()[proc].poll() is None:
        globals()[proc].terminate(); globals()[proc].wait()
# 作品放哪裡：雲端硬碟（授權成功）或這台執行階段的暫存空間
DATA = Path('/content/h3toybox_data')
if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        DATA = Path('/content/drive/MyDrive/H3Toybox')
    except Exception as e:
        print('⚠️ 沒有掛上雲端硬碟（', e, '）：這次的作品只存在暫存空間，關掉執行階段就會消失')
DATA.mkdir(parents=True, exist_ok=True)
# ComfyUI 的輸出資料夾直接設在 DATA/output。不能用連結把 output/H3Toybox 接過去：
# ComfyUI 存檔與 /view 都會解開連結檢查真實位置，指到 output 外面就報
# 「Saving image outside the output folder is not allowed」。
output_root = DATA / 'output'
videos, out_dir = output_root / 'H3Toybox', COMFY / 'output' / 'H3Toybox'
videos.mkdir(parents=True, exist_ok=True)
# 舊版留下的東西搬過來，以前生成的影片才看得到：DATA/videos、舊連結指向的資料夾、機器上的 output/H3Toybox
old_dirs = [DATA / 'videos']
if out_dir.is_symlink():
    old_dirs.append(out_dir.resolve())
    out_dir.unlink()
elif out_dir.is_dir():
    old_dirs.append(out_dir)
for old in old_dirs:
    if old.is_dir() and old.resolve() != videos.resolve():
        for f in old.iterdir():
            if f.is_file() and not (videos / f.name).exists():
                shutil.move(str(f), str(videos / f.name))
# ComfyUI 只當引擎：只聽 127.0.0.1，不對外開介面
server = subprocess.Popen([sys.executable, 'main.py', '--listen', '127.0.0.1', '--port', '8188',
                           '--output-directory', str(output_root)],
                          cwd=str(COMFY), stdout=open('/content/comfyui.log', 'w'), stderr=subprocess.STDOUT)
wait_http('http://127.0.0.1:8188/system_stats', 'ComfyUI', '/content/comfyui.log')
print('🎬 影片寫到：', videos)
# H3 Toybox 的 Colab 設定（保留使用者在網頁設定頁改過的內容，只覆寫這台機器的路徑）
(COMFY / 'input').mkdir(exist_ok=True)
cfg_path = DATA / 'config.json'
cfg = json.loads(cfg_path.read_text(encoding='utf-8')) if cfg_path.exists() else {}
cfg.update({
    'comfy_url': 'http://127.0.0.1:8188',
    'comfy_input_dir': str(COMFY / 'input'),
    'skills_dir': '/content/t8-enhancer/directional_skills',
    'free_after_rewrite': True,   # Colab 記憶體比較小：改寫完就把 9B 模型卸載
})
cfg.pop('guides', None)
# 🖼 圖片分頁：Colab 用 P-H3-Image（掛在 PRISM 上）；有沒有裝，看檔案是不是真的在
PH3 = ('loras/p-h3-image_lora_bf16.safetensors', 'text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors',
       'vae/p-h3-image_vae_int8_convrot.safetensors')
# 🤖 短片 Agent：Colab 上沒有本地大模型，預設改走 Gemini（金鑰在網頁 ⚙ 設定填）
cfg['agent'] = dict(cfg.get('agent') or {}, provider=(cfg.get('agent') or {}).get('provider', 'gemini'))
cfg['image'] = dict(cfg.get('image') or {}, engine='ph3',
                    installed=all((COMFY / 'models' / f).is_file() for f in PH3))
print('🖼 生圖：', '已安裝' if cfg['image']['installed'] else '沒有安裝（② 勾 INSTALL_IMAGE 才有）')
cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
secrets = DATA / 'secrets.json' if SAVE_API_KEYS else Path('/content/h3toybox_secrets.json')
toybox = subprocess.Popen([sys.executable, 'server.py'], cwd=str(APP),
                          env=dict(os.environ, H3TOYBOX_PORT='8190', H3TOYBOX_DATA=str(DATA), H3TOYBOX_SECRETS=str(secrets)),
                          stdout=open('/content/toybox.log', 'w'), stderr=subprocess.STDOUT)
wait_http('http://127.0.0.1:8190/api/config', 'H3 Toybox', '/content/toybox.log', tries=30)
print('📁 作品存放位置：', DATA)
from google.colab import output
output.serve_kernel_port_as_window(8190, anchor_text='🧸 打開 H3 Toybox')
"""),
    code("""#@title ③-b（備援）用 cloudflare 網址開 H3 Toybox：瀏覽器登入的 Google 帳號和 Colab 不同時用這格
# ⚠️ 網址沒有密碼，拿到的人都能用你的 GPU —— 不要貼到公開的地方。
import subprocess, re, time
if not Path('/content/cloudflared').exists():
    subprocess.run(['wget', '-q', '-O', '/content/cloudflared',
                    'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'], check=True)
    subprocess.run(['chmod', '+x', '/content/cloudflared'], check=True)
# 通道的輸出寫進檔案，不要接 PIPE：PIPE 沒人讀會塞滿，通道就卡住
if 'tun' in globals() and tun.poll() is None:
    tun.terminate(); tun.wait()
open('/content/cloudflared.log', 'w').close()
tun = subprocess.Popen(['/content/cloudflared', 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:8190'],
                       stdout=open('/content/cloudflared.log', 'a'), stderr=subprocess.STDOUT)
url = None
for i in range(60):
    time.sleep(1)
    m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', open('/content/cloudflared.log').read())
    if m:
        url = m.group(0); break
print('👉 H3 Toybox：', url or '（沒拿到網址，看 /content/cloudflared.log）')
"""),
    code("""#@title 🔍 出問題時跑這格：看 GPU、ComfyUI 與 H3 Toybox 的紀錄
import subprocess
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
print(subprocess.run(['free', '-g'], capture_output=True, text=True).stdout)
log = open('/content/comfyui.log', encoding='utf-8', errors='ignore').read()
keys = ('error', 'Error', 'Traceback', 'out of memory', 'SelfLift timing] high_resolution total', 'Prompt executed', 'IMPORT FAILED')
print('\\n'.join(l for l in log.splitlines() if any(k in l for k in keys))[-4000:])
print('---- H3 Toybox ----')
print(open('/content/toybox.log', encoding='utf-8', errors='ignore').read()[-2000:])
"""),
]

# ------------------------------------------------------------------ Colab_LLM_API.ipynb
HEAD_LLM = md("""# Google Colab 多场景 LLM OpenAI API（强制前置验卡 · 满血性能版）

在 Google Colab（`L4` / `A100 40G & 80G` / `G4 96G`）上一键部署 **OpenAI 兼容 LLM API**（`/v1/models`、`/v1/chat/completions` 流式 SSE + Tool Calling），全系默认 **不人为限死并发（自动按显存解锁多并发 / llama.cpp 4 槽共享池）+ 高吞吐 `num_batch` Prefill + 无上限单轮输出（`num_predict=-1`）+ 自动显存预热 + 无损不冲 KV 缓存的 GPU 保活**。

> 先在菜单 **「代码执行程序 → 更改运行时类型」** 选择对应 GPU（`L4` / `A100` / `G4`），再由上往下执行 ① → ② → ③。如需 **A100 80G 同机同时部署 LLM + MiniMax-H3 Ultra 视频/生图**，请改开同仓库的 **`Colab_A100_80G_LLM_H3_Ultra.ipynb`**。

### 满血预设清单（不限死并发 · 高吞吐 `num_batch` · FlashAttention）

| 预设名 | 适用场景 | 卡型（显存要求） | 引擎 | 模型（HF 实时校验最佳量化） | 上下文 / 并发 | 说明 |
|---|---|---|---|---|---|---|
| `l4-re-code` | 逆向 + Code | `L4` (≥20G) | ollama | `qwen3-coder:30b` | 48K / auto | L4 30B-A3B MoE，强 MCP / IDE Tool Calling |
| `l4-writing` | 写作 / 漫剧 | `L4` (≥20G) | ollama | `qwen3:30b-a3b` | 40K / auto | L4 中文写作首选，原生 40K |
| `a100-all` | 逆向 + Code + 写作 | `A100` (≥38G) | ollama | `qwen3:32b` | 96K / auto | A100 40G/80G 常规三合一 |
| `a100-gemma4-unc` | 逆向 + Code + 写作 | `A100` (≥38G) | ollama | `hf.co/mradermacher/gemma-4-31B-it-abliterated-GGUF:Q4_K_M` | 256K / auto | **去审查 Gemma 4 31B（Q4 17.4 GiB）**，80G 自动 4 并发 |
| `a100-gemma4-unc-q8` | 逆向 + Code + 写作 | `A100 80G` (≥74G) | ollama | `hf.co/mradermacher/gemma-4-31B-it-abliterated-GGUF:Q8_0` | 256K / auto | **去审查 Gemma 4 31B（Q8_0 30.4 GiB）**，80G 自动 4 并发 |
| `a100-80g-coder-unc` | 逆向 + Code | `A100 80G` (≥74G) | ollama | `hf.co/bartowski/huihui-ai_Qwen3-Coder-Next-abliterated-GGUF:Q4_K_L` | 256K / auto | **🥇 80G 极速编程+逆向旗舰**：80B-A3B `Q4_K_L`，自动 4 并发 + 120–200+ tok/s |
| `a100-80g-devstral-unc` | 逆向 + Code | `A100 80G` (≥74G) | ollama | `hf.co/mradermacher/Devstral-Small-2-24B-Instruct-abliterated-GGUF:Q8_0` | 256K / 2 | **🥈 80G 非千问直出工程**：Mistral Devstral 24B `Q8_0`，256K × 2 并发 |
| `a100-80g-kimi-dev-72b-unc` | 逆向 + Code | `A100 80G` (≥74G) | ollama | `hf.co/mradermacher/Kimi-Dev-72B-abliterated-GGUF:Q4_K_M` | 128K / auto | **80G 72B 代码/逆向专精**：Moonshot Kimi-Dev 72B（44.2 GiB） |
| `a100-80g-deepseek-70b-unc` | 逆向 + Code | `A100 80G` (≥74G) | ollama | `hf.co/bartowski/huihui-ai_DeepSeek-R1-Distill-Llama-70B-abliterated-GGUF:Q5_K_S` | 128K / auto | **80G 70B 深度推理**：DeepSeek-R1 Llama 70B **`Q5_K_S`**（45.3 GiB，官方 temp=0.6） |
| `a100-80g-llama-70b-unc` | 逆向 + Code | `A100 80G` (≥74G) | ollama | `hf.co/bartowski/Llama-3.3-70B-Instruct-abliterated-GGUF:Q5_K_S` | 128K / auto | **80G 70B 非思考直出主力**：Meta Llama 3.3 70B **`Q5_K_S`**（45.3 GiB） |
| `a100-80g-gpt-oss-unc` | 逆向分析 | `A100 80G` (≥74G) | llamacpp | `mradermacher/gpt-oss-120b-abliterated-GGUF:MXFP4_MOE` | 128K / 4 (共享池) | **80G 120B 逆向天花板**：OpenAI 原生 **`MXFP4_MOE`** + 无损 `f16` 4 槽共享池 |
| `g4-qwen35-122b-unc` | 逆向 + Code + 写作 | `G4` (≥88G) | llamacpp | `mradermacher/Qwen3.5-122B-A10B-abliterated-i1-GGUF:i1-Q5_K_S` | 256K / 2 (共享池) | **🏆 G4 96GB 2026 智商天花板**：122B-A10B imatrix 5-bit（78.4 GiB），2×256K 共享池 + 官方思考采样 |
| `g4-re` | 逆向分析 | `G4` (≥88G) | ollama | `gpt-oss:120b` | 128K / auto | G4 96GB OpenAI 原版 GPT-OSS 120B |
| `g4-gpt-oss-unc` | 逆向分析 | `G4` (≥88G) | llamacpp | `mradermacher/gpt-oss-120b-abliterated-GGUF:MXFP4_MOE` | 128K / 4 (共享池) | G4 96GB 去审查 GPT-OSS 120B 原生 **`MXFP4_MOE`** |
| `g4-code` | Code 开发 | `G4` (≥88G) | ollama | `qwen3-coder-next` | 256K / auto | G4 96GB 原版 Qwen3-Coder-Next 80B-A3B，自动 4 并发 |
| `g4-writing` | 写作 / 漫剧 | `G4` (≥88G) | ollama | `qwen3:32b-q8_0` | 128K / auto | G4 96GB 近无损 Q8_0 Dense 32B，自动多并发 |

### 执行步骤

| 步骤 | 做什么 |
|---|---|
| ① 选预设＋强制验卡 | 先检测真实 GPU / 显存 / Compute Capability（拦截 `T4` 降级与卡型不符，不通过直接停下不装任何东西），读取密鑰并生成配置 |
| ② 部署引擎＋内置 API＋隧道 | 安装启动引擎（Ollama 自动并发 + FlashAttention + `num_batch=2048` + 流式鉴权反代；`llama.cpp` 架构特化编译 + 4 槽共享 KV 池），拉取模型并暴露 `https://.../v1` |
| ③ 内置 API 自检 | 自动验证无 Key 返回 `401`、带 Key 拉取 `/v1/models` 并实测流式对话与首字延迟 |
| ④ 定时监控＋无损 GPU 保活（选用） | 每 60 秒原地刷新状态，采用 **Ollama 空载续期 ＋ 子进程 CUDA 脉冲（0 MB 残留显存、绝不冲毁 KV 缓存）** |
| ⑤ 诊断日志 / 停止服务 | 查看完整日志或一键停止后台引擎与隧道 |

**Colab 密鑰建议（左侧栏 🔑）**：
- `LLM_API_KEY`（推荐）：固定 API 鉴权 Key；留空则自动生成随机 `sk-colab-...`
- `HF_TOKEN`（选用，唯读）：切换 vLLM / llama.cpp 拉取 Hugging Face 模型时防限速
- `CF_TUNNEL_TOKEN`（选用）：Cloudflare Named Tunnel Token（固定域名用）；留空自动开临时 `trycloudflare.com`

**本机固定地址接入（可选，免每次改客户端 Base URL）**：
1. 本机启动独立端口反代（避开 ComfyUI 的 8189 与其他媒体桥接端口）：`python tools/local_proxy.py serve --port 8191 --config tools/.local_proxy_llm.json --api-key "<API_KEY>"`
2. Cline / Roo Code / Aider / OpenCode / DramaClaw / IDA MCP 永久填 `http://127.0.0.1:8191/v1`（Docker 内填 `http://host.docker.internal:8191/v1`）；
3. 每次 Colab 重启跑完 ② 后，复制打印的热切换命令执行即可。""")

C1_LLM = code(
    "#@title ① 选择预设＋强制前置验卡（拦截 T4 降级与卡型不符，不通过不装任何东西）\n"
    "LLM_PRESETS_SRC = " + repr(llm_presets_src) + "\n"
    "LLM_CHECK_GPU_SRC = " + repr(llm_check_gpu_src) + "\n"
    "LLM_REMOTE_DEPLOY_SRC = " + repr(llm_remote_deploy_src) + "\n"
    "#@markdown **选择预设（格式：`预设名 | 目标卡型 | 模型 (适用场景)`）**：\n"
    f"PRESET = {json.dumps(_llm_preset_default, ensure_ascii=False)}  #@param {_llm_preset_param_json}\n"
    """#@markdown ℹ️ 选完运行本格后，下方会**先打印所选预设的卡型、模型、上下文与定位说明**，再执行前置验卡。
#@markdown 🔐 **API 鉴权 Key（强烈建议保留鉴权）**：留空优先读 Colab 密鑰 `LLM_API_KEY`，仍空则自动生成随机 `sk-colab-...` Key。
API_KEY = ""  #@param {type:"string"}
#@markdown **挂载 Google Drive 缓存模型/二进制**：开启后模型存在 `我的云端硬盘/ollama_models` 等目录，重开 Colab 免重复下载。
USE_DRIVE_CACHE = False  #@param {type:"boolean"}
#@markdown **严格校验卡型一致（推荐开启）**：要求实际分到的 GPU 与预设卡型完全一致；取消勾选可允许用更强卡（如 A100/G4）跑低档预设，但仍强制拦截 T4。
STRICT_GPU_MATCH = True  #@param {type:"boolean"}
#@markdown ---
#@markdown **高级覆盖（留默认即按预设运行）**：
OVERRIDE_ENGINE = ""  #@param ["", "ollama", "vllm", "llamacpp"]
OVERRIDE_MODEL = ""  #@param {type:"string"}
OVERRIDE_CTX = 0  #@param {type:"integer"}
OVERRIDE_NUM_PARALLEL = 0  #@param {type:"integer"}
OVERRIDE_TEMPERATURE = -1.0  #@param {type:"number"}
OVERRIDE_REPEAT_PENALTY = 0.0  #@param {type:"number"}

import importlib, json, os, secrets, sys
from pathlib import Path

WORK_DIR = Path('/content/colab_llm')
WORK_DIR.mkdir(parents=True, exist_ok=True)
(WORK_DIR / 'presets.py').write_text(LLM_PRESETS_SRC, encoding='utf-8')
(WORK_DIR / 'check_gpu.py').write_text(LLM_CHECK_GPU_SRC, encoding='utf-8')
(WORK_DIR / 'remote_deploy.py').write_text(LLM_REMOTE_DEPLOY_SRC, encoding='utf-8')

if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))
import presets as _llm_presets
import check_gpu as _llm_check_gpu
_llm_presets = importlib.reload(_llm_presets)
_llm_check_gpu = importlib.reload(_llm_check_gpu)

preset_key = PRESET.split('|', 1)[0].strip()
cfg = _llm_presets.get_preset(preset_key)
tier_info = _llm_presets.GPU_TIERS[cfg['gpu']]
engine = OVERRIDE_ENGINE.strip().lower() or cfg['engine']
model = OVERRIDE_MODEL.strip() or cfg['model']
alias = cfg.get('alias') or preset_key
if OVERRIDE_MODEL.strip() and engine != 'ollama':
    alias = OVERRIDE_MODEL.strip()
num_ctx = int(OVERRIDE_CTX) if int(OVERRIDE_CTX) > 0 else int(cfg['num_ctx'])
num_parallel = int(OVERRIDE_NUM_PARALLEL) if int(OVERRIDE_NUM_PARALLEL) > 0 else int(cfg.get('num_parallel', 0))
num_batch = cfg.get('num_batch')
ubatch_size = cfg.get('ubatch_size')
kv_cache_type = str(cfg.get('kv_cache_type') or 'q8_0')
temperature = float(OVERRIDE_TEMPERATURE) if float(OVERRIDE_TEMPERATURE) >= 0 else float(cfg['temperature'])
top_p = cfg.get('top_p')
top_k = cfg.get('top_k')
min_p = cfg.get('min_p')
repeat_penalty = (
    float(OVERRIDE_REPEAT_PENALTY)
    if float(OVERRIDE_REPEAT_PENALTY) > 0
    else cfg.get('repeat_penalty')
)

print('=== 📋 当前所选预设信息 ===')
print(f"  预设名      : {preset_key} (适用场景：{'+'.join(cfg['scenarios'])})")
print(f"  目标卡型    : {cfg['gpu']} — {tier_info['label']} (参考 {tier_info['cu_per_hour']} CU/hr)")
print(f"  引擎 / 模型 : {engine} / {model} (对外模型名：{alias})")
batch_info = f"batch={num_batch}" + (f"/ub={ubatch_size}" if ubatch_size else "")
par_str = str(num_parallel) if num_parallel > 0 else ('4(共享池)' if engine == 'llamacpp' else 'auto(不限制)')
print(f"  上下文/性能 : ctx={num_ctx} | 并发={par_str} | {batch_info} | KV={kv_cache_type}")
print(f"  采样参数    : temp={temperature} | top_p={top_p} | repeat_penalty={repeat_penalty}")
print(f"  最低资源    : 显存 >= {cfg['min_vram_gb']:.0f} GiB | 建议磁盘 >= {cfg['min_disk_gb']:.0f} GiB")
print(f"  定位说明    : {cfg['description']}")
print()

probe = _llm_check_gpu.probe_gpu_and_system('/content')
gpu_res = _llm_check_gpu.evaluate_gpu(
    probe,
    expect_gpu=cfg['gpu'] if STRICT_GPU_MATCH else None,
    min_vram_gb=float(cfg.get('min_vram_gb', 20.0)),
    min_cc=8.0,
    min_disk_gb=float(cfg.get('min_disk_gb', 25.0)),
    allow_t4=False,
    strict_disk=False,
)
print(_llm_check_gpu.format_report(gpu_res))
if not gpu_res['ok']:
    raise RuntimeError(
        '前置验卡未通过（未安装任何组件）！当前预设 '
        + preset_key
        + ' 需要 '
        + cfg['gpu']
        + ' GPU，请到「代码执行程序 → 更改运行时类型」切换后重跑 ①。'
    )

# 读取 Colab 密鑰（LLM_API_KEY / HF_TOKEN / CF_TUNNEL_TOKEN）
for _sec_name in ('LLM_API_KEY', 'HF_TOKEN', 'CF_TUNNEL_TOKEN'):
    try:
        from google.colab import userdata
        _val = (userdata.get(_sec_name) or '').strip()
        if _val:
            os.environ[_sec_name] = _val
            print(f'🔑 已从 Colab 密鑰读到 {_sec_name}')
    except Exception:
        pass

if USE_DRIVE_CACHE and not Path('/content/drive/MyDrive').is_dir():
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        print('💾 已挂载 Google Drive 缓存目录：/content/drive/MyDrive')
    except Exception as _e:
        print('⚠️ 挂载 Google Drive 失败，将改用本地临时磁盘：', _e)

LLM_EFFECTIVE_KEY = (
    API_KEY.strip()
    or os.environ.get('LLM_API_KEY', '').strip()
    or str(globals().get('LLM_EFFECTIVE_KEY') or '').strip()
    or f'sk-colab-{secrets.token_hex(16)}'
)

LLM_DEPLOY_CFG = {
    'preset': preset_key,
    'engine': engine,
    'model': model,
    'alias': alias,
    'ctx': num_ctx,
    'num_parallel': num_parallel,
    'num_batch': num_batch,
    'ubatch_size': ubatch_size,
    'kv_cache_type': kv_cache_type,
    'temperature': temperature,
    'top_p': top_p,
    'top_k': top_k,
    'min_p': min_p,
    'repeat_penalty': repeat_penalty,
    'gpu_memory_utilization': 0.90,
    'tool_call_parser': cfg.get('tool_call_parser', ''),
    'quantization': cfg.get('quantization', ''),
    'api_key': LLM_EFFECTIVE_KEY,
    'hf_token': os.environ.get('HF_TOKEN', '').strip(),
    'cf_tunnel_token': os.environ.get('CF_TUNNEL_TOKEN', '').strip(),
    'drive_cache': bool(USE_DRIVE_CACHE),
    'expect_gpu': cfg['gpu'] if STRICT_GPU_MATCH else '',
    'min_vram_gb': float(cfg.get('min_vram_gb', 20.0)),
    'min_cc': 8.0,
    'min_disk_gb': float(cfg.get('min_disk_gb', 25.0)),
    'allow_t4': False,
    'strict_disk': False,
    'ready_timeout': 900,
}
(WORK_DIR / 'deploy_config.json').write_text(
    json.dumps(LLM_DEPLOY_CFG, ensure_ascii=False, indent=2), encoding='utf-8'
)

print('\\n=== ✅ 验卡通过，部署配置已就绪 ===')
print(f"  实际显卡    : {gpu_res['gpu']['name']} ({gpu_res['gpu']['vram_gib']:.1f} GiB)")
print(f"  API 鉴权    : ✅ 已开启 ({LLM_EFFECTIVE_KEY[:8]}...{LLM_EFFECTIVE_KEY[-4:]})")
print(f"  Drive 缓存  : {'✅ 已挂载' if (USE_DRIVE_CACHE and Path('/content/drive/MyDrive').is_dir()) else '未开启（使用本地临时盘）'}")
print('👉 请继续执行 ② 启动 LLM 引擎与内置 OpenAI API 隧道。')
"""
)

C2_LLM = code("""#@title ② 一键部署 LLM 引擎＋内置 OpenAI 鉴权 API＋Cloudflare 隧道
#@markdown **选用：Cloudflare Named Tunnel Token（固定域名用）**：留空沿用 Colab 密鑰 `CF_TUNNEL_TOKEN`；皆留空自动开临时 `trycloudflare.com`。
CF_TUNNEL_TOKEN = ""  #@param {type:"string"}
#@markdown 若使用 Named Tunnel，可填你的固定域名（如 `https://llm.example.com`）便于打印客户端配置。
FIXED_PUBLIC_URL = ""  #@param {type:"string"}
#@markdown 本机固定反代端口号（仅用于打印热切换命令；默认 `8191` 避开 ComfyUI 的 `8189` 与媒体桥接 `8190`）。
LOCAL_PROXY_PORT = 8191  #@param {type:"integer"}
#@markdown 引擎启动超时（秒；vLLM / llama.cpp 首次下载大模型可调大）。
READY_TIMEOUT = 900  #@param {type:"integer"}

import json, os, re, subprocess, sys, time
from pathlib import Path

WORK_DIR = Path('/content/colab_llm')
CFG_PATH = WORK_DIR / 'deploy_config.json'
STATE_PATH = WORK_DIR / 'state.json'
DEPLOY_LOG = WORK_DIR / 'deploy.log'

if not CFG_PATH.is_file():
    raise RuntimeError('尚未找到 deploy_config.json，请先执行 ① 完成选预设与强制验卡！')

cfg = json.loads(CFG_PATH.read_text(encoding='utf-8'))
cf_token = CF_TUNNEL_TOKEN.strip() or os.environ.get('CF_TUNNEL_TOKEN', '').strip() or str(cfg.get('cf_tunnel_token') or '').strip()
cfg['cf_tunnel_token'] = cf_token
cfg['ready_timeout'] = max(120, int(READY_TIMEOUT))
CFG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')

_par_val = int(cfg.get('num_parallel') or 0)
_par_disp = str(_par_val) if _par_val > 0 else ('4-unified' if cfg['engine'] == 'llamacpp' else 'auto')
print(f"🚀 开始部署：{cfg['engine']} | {cfg['model']} (ctx={cfg['ctx']}, parallel={_par_disp}) ...", flush=True)
kick = subprocess.run(
    [sys.executable, str(WORK_DIR / 'remote_deploy.py'), '--config', str(CFG_PATH), '--background'],
    text=True,
    capture_output=True,
)
if kick.stdout.strip():
    print(kick.stdout.strip(), flush=True)
if kick.stderr.strip():
    print(kick.stderr.strip(), flush=True)
if kick.returncode != 0:
    raise RuntimeError(f'启动部署失败（exit {kick.returncode}），请检查上方输出与 GPU 验卡结果。')

_ansi_re = re.compile(r'\\x1b\\[[0-9;?]*[A-Za-z]')
_printed_lines = 0
_last_stage = ''
_t0 = time.monotonic()
_deadline = _t0 + max(1800, int(READY_TIMEOUT) + 900)
_state = {}

def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

while time.monotonic() < _deadline:
    time.sleep(2)
    if DEPLOY_LOG.is_file():
        raw_lines = DEPLOY_LOG.read_text(encoding='utf-8', errors='replace').splitlines()
        if len(raw_lines) > _printed_lines:
            new_batch = raw_lines[_printed_lines:]
            _printed_lines = len(raw_lines)
            _last_clean = ''
            for ln in new_batch:
                clean = _ansi_re.sub('', ln).replace('\\r', '').strip()
                if not clean or clean == _last_clean:
                    continue
                _last_clean = clean
                print('  ', clean, flush=True)
    if not STATE_PATH.is_file():
        continue
    try:
        _state = json.loads(STATE_PATH.read_text(encoding='utf-8'))
    except Exception:
        continue
    stage = str(_state.get('stage') or '')
    status = str(_state.get('status') or '')
    if stage and stage != _last_stage:
        print(f"[{(time.monotonic() - _t0) / 60.0:4.1f} 分] 阶段：{stage} ({status})", flush=True)
        _last_stage = stage
    if status == 'ready':
        break
    if status == 'failed':
        raise RuntimeError('远端部署失败：' + str(_state.get('error') or '请跑 ⑤ 查看日志'))
    if status == 'running' and _state.get('worker_pid') and not _pid_alive(_state.get('worker_pid')):
        raise RuntimeError('部署后台进程异常退出，请跑 ⑤ 查看 deploy.log / engine.log')
else:
    raise TimeoutError('等待部署就绪超时，请跑 ⑤ 查看 deploy.log / engine.log')

raw_pub = str(_state.get('public_url') or '')
if FIXED_PUBLIC_URL.strip() and not raw_pub.startswith('https://'):
    LLM_PUBLIC_URL = FIXED_PUBLIC_URL.strip().rstrip('/')
else:
    LLM_PUBLIC_URL = raw_pub.rstrip('/')
LLM_OPENAI_BASE = f'{LLM_PUBLIC_URL}/v1' if LLM_PUBLIC_URL.startswith('https://') else LLM_PUBLIC_URL
LLM_SERVED_MODEL = str(_state.get('served_model') or cfg.get('alias') or cfg['model'])
LLM_LOCAL_PORT = int(_state.get('local_port') or 11435)
LLM_EFFECTIVE_KEY = str(cfg.get('api_key') or '')

if LLM_PUBLIC_URL.startswith('https://') and Path('/content/drive/MyDrive').is_dir():
    try:
        (Path('/content/drive/MyDrive') / 'colab_llm_current_url.txt').write_text(
            LLM_PUBLIC_URL + '\\n', encoding='utf-8'
        )
    except Exception:
        pass

print('\\n' + '=' * 72)
print('🎉 Colab LLM OpenAI API 已就绪！')
print(f'  OpenAI Base URL : {LLM_OPENAI_BASE}')
print(f'  Model Name      : {LLM_SERVED_MODEL}')
print(f'  API Key         : {LLM_EFFECTIVE_KEY}')
print(f'  本地鉴权端口    : http://127.0.0.1:{LLM_LOCAL_PORT}/v1 (引擎：{cfg["engine"]})')
print('-' * 72)
if LLM_PUBLIC_URL.startswith('https://'):
    print('🔗 本机固定反代一行热切换（先在本机启动 local_proxy.py serve --port ' + str(int(LOCAL_PROXY_PORT)) + '）：')
    print(
        f'   python tools/local_proxy.py set {LLM_PUBLIC_URL} '
        f'--port {int(LOCAL_PROXY_PORT)} --config tools/.local_proxy_llm.json --api-key "{LLM_EFFECTIVE_KEY}"'
    )
    print(f'   客户端永久固定 Base URL：http://127.0.0.1:{int(LOCAL_PROXY_PORT)}/v1')
    print('-' * 72)
print('👉 下一步：运行 ③ 做内置 API 连通性与流式速度自检；长时间挂机可运行 ④ 定时监控。')
print('🛑 用完务必在 Colab 菜单「代码执行程序 → 断开连接并删除运行时」停表止损！')
print('=' * 72)
""")

C3_LLM = code("""#@title ③ 内置 OpenAI API 连通性自检（鉴权拦截 401 + /v1/models + 流式对话测速）
TEST_PROMPT = "用两句话自我介绍，并说明当前模型最适合什么场景。"  #@param {type:"string"}
#@markdown 同时通过公网 Cloudflare 隧道测试外部连通性（验证端到端公网调用）。
TEST_PUBLIC_TUNNEL = True  #@param {type:"boolean"}
#@markdown 最大生成 token 数（思考模型建议 >= 1024，避免思考过程耗尽额度导致正文截断）。
MAX_TOKENS = 1024  #@param {type:"integer"}

import json, time, urllib.error, urllib.request
from pathlib import Path

WORK_DIR = Path('/content/colab_llm')
_cfg = json.loads((WORK_DIR / 'deploy_config.json').read_text(encoding='utf-8'))
_st = json.loads((WORK_DIR / 'state.json').read_text(encoding='utf-8'))

api_key = str(globals().get('LLM_EFFECTIVE_KEY') or _cfg.get('api_key') or '')
local_port = int(globals().get('LLM_LOCAL_PORT') or _st.get('local_port') or 11435)
served_model = str(globals().get('LLM_SERVED_MODEL') or _st.get('served_model') or _cfg.get('alias') or _cfg['model'])
public_url = str(globals().get('LLM_PUBLIC_URL') or _st.get('public_url') or '').rstrip('/')
local_base = f'http://127.0.0.1:{local_port}/v1'

def _req(url, *, headers=None, payload=None, timeout=60):
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8') if payload is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault('Content-Type', 'application/json')
    req = urllib.request.Request(url, data=data, headers=hdrs, method='POST' if data is not None else 'GET')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode('utf-8', errors='replace')
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode('utf-8', errors='replace')

# 1. 验证未带 Key 必须被 401 拦截
if api_key:
    unauth_code, _ = _req(f'{local_base}/models', timeout=10)
    print(f'1) 鉴权拦截校验（无 Key 访问本地代理）：HTTP {unauth_code}', '✅ 通过' if unauth_code == 401 else '⚠️ 异常（应为 401）')
else:
    print('1) 鉴权拦截校验：已关闭鉴权')

auth_hdrs = {'Authorization': f'Bearer {api_key}'} if api_key else {}

# 2. 验证本地 /v1/models
code, body = _req(f'{local_base}/models', headers=auth_hdrs, timeout=15)
if code != 200:
    raise RuntimeError(f'本地 /v1/models 失败 (HTTP {code}): {body[:500]}')
models_data = json.loads(body)
model_ids = [m.get('id') for m in (models_data.get('data') or []) if isinstance(m, dict)]
print(f'2) 本地 GET /v1/models：HTTP 200 ✅ | 模型列表：{model_ids}')

# 3. 验证公网隧道 /v1/models（端到端外部访问）
if TEST_PUBLIC_TUNNEL and public_url.startswith('https://'):
    p_unauth, _ = _req(f'{public_url}/v1/models', timeout=20)
    p_code, p_body = _req(f'{public_url}/v1/models', headers=auth_hdrs, timeout=20)
    print(
        f'3) 公网隧道校验 ({public_url}/v1/models)：'
        f'无 Key={p_unauth} | 带 Key={p_code}',
        '✅ 通过' if (p_code == 200 and (not api_key or p_unauth == 401)) else '⚠️ 请检查隧道日志'
    )

# 4. 流式对话测试（/v1/chat/completions）
target_base = f'{public_url}/v1' if (TEST_PUBLIC_TUNNEL and public_url.startswith('https://')) else local_base
print(f'\\n4) 流式对话实测 -> {target_base}/chat/completions (model={served_model})')
print('--- 模型输出 ---')
payload = {
    'model': served_model,
    'messages': [{'role': 'user', 'content': TEST_PROMPT}],
    'max_tokens': int(MAX_TOKENS),
    'stream': True,
}
req = urllib.request.Request(
    f'{target_base}/chat/completions',
    data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
    headers={**auth_hdrs, 'Content-Type': 'application/json'},
    method='POST',
)
t0 = time.monotonic()
ttft = None
chunks = 0
in_think = False
with urllib.request.urlopen(req, timeout=180) as resp:
    for raw_line in resp:
        line = raw_line.decode('utf-8', errors='replace').strip()
        if not line.startswith('data:'):
            continue
        data_str = line[5:].strip()
        if data_str == '[DONE]':
            break
        try:
            obj = json.loads(data_str)
            delta = ((obj.get('choices') or [{}])[0].get('delta') or {})
            think_piece = delta.get('reasoning') or delta.get('reasoning_content') or ''
            text_piece = delta.get('content') or ''
            if think_piece:
                if ttft is None:
                    ttft = time.monotonic() - t0
                if not in_think:
                    print('[思考] ', end='', flush=True)
                    in_think = True
                chunks += 1
                print(think_piece, end='', flush=True)
            if text_piece:
                if ttft is None:
                    ttft = time.monotonic() - t0
                if in_think:
                    print('\\n[正文] ', end='', flush=True)
                    in_think = False
                chunks += 1
                print(text_piece, end='', flush=True)
        except Exception:
            pass
total_s = time.monotonic() - t0
gen_s = max(0.01, total_s - (ttft if ttft is not None else total_s))
tps = chunks / gen_s if chunks > 0 else 0.0
print(f'\\n--- 测速结果：首字延迟 {ttft if ttft is not None else total_s:.2f}s | 总耗时 {total_s:.2f}s | {chunks} 分片 (~{tps:.1f} tok/s) ✅ ---')
""")

C4_LLM = code("""#@title ④（选用）定时监控＋无损 GPU 保活：每 60 秒刷新状态并保持 GPU 活跃（绝不冲毁 KV 缓存）
#@markdown 默认不停止，每分钟原地刷新状态并执行无损 GPU 保活（维持 Jupyter Kernel 与 GPU 活跃、防止权重卸载与闲置断线）。
#@markdown ⚠️ 监控期间会持续占用 Kernel 并消耗 GPU 计算单元；如需重跑上方单元格，请先按本格左侧 ⏹ 停止（不会关闭后台 LLM 与隧道）。
INTERVAL_SECONDS = 60  #@param {type:"integer"}
#@markdown 最长运行分钟数：`0` 表示默认不停止；填正整数（如 `120`）可在时间到时自动停止监控。
MAX_MINUTES = 0  #@param {type:"integer"}
#@markdown **GPU 无损保活（强烈推荐开启）**：
#@markdown - `cuda_pulse_safe`（默认，推荐）：Ollama 空载续期 `keep_alive` ＋ 独立子进程极轻量 CUDA 矩阵乘脉冲（0 残留显存、**绝不冲毁 OpenCode 的几十 K KV 前缀缓存**）；
#@markdown - `model_ping`：向模型发一条极短对话（会覆盖单并发 KV 缓存槽，仅测试模型响应时选）。
KEEP_GPU_WARM = True  #@param {type:"boolean"}
KEEP_WARM_MODE = "cuda_pulse_safe"  #@param ["cuda_pulse_safe", "model_ping"]
PING_PROMPT = "只回OK"  #@param {type:"string"}
#@markdown 原地刷新输出（强烈建议开启，避免长时间累积输出导致浏览器卡死）。
CLEAR_OUTPUT = True  #@param {type:"boolean"}

import itertools, json, os, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

try:
    from IPython.display import clear_output
except Exception:
    clear_output = None

WORK_DIR = Path('/content/colab_llm')
STATE_PATH = WORK_DIR / 'state.json'
CFG_PATH = WORK_DIR / 'deploy_config.json'
_interval = max(5, int(INTERVAL_SECONDS))
_max_min = max(0, int(MAX_MINUTES))
_start = time.monotonic()

def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def _query_gpu_stats():
    try:
        p = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10,
        )
        parts = [x.strip() for x in (p.stdout or '').strip().splitlines()[0].split(',')]
        return int(float(parts[0])), int(float(parts[1]))
    except Exception:
        return 0, 0

def _refresh_ollama_keepalive(model_name, keep_alive='60m'):
    # Empty prompt /api/generate ONLY refreshes keep_alive timer in Ollama without touching the KV prompt cache slot!
    req = urllib.request.Request(
        'http://127.0.0.1:11434/api/generate',
        data=json.dumps({'model': model_name, 'keep_alive': keep_alive}).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp.read()
        return True, (time.monotonic() - t0) * 1000.0, 'keep_alive 已续期（KV 缓存无损）'
    except Exception as exc:
        return False, (time.monotonic() - t0) * 1000.0, str(exc)

def _run_cuda_pulse_subprocess():
    # Isolated 1s subprocess so PyTorch CUDA context is 100% freed on exit (0 MB resident VRAM overhead).
    code_str = (
        "import torch; "
        "assert torch.cuda.is_available(); "
        "a=torch.randn((2048,2048),device='cuda',dtype=torch.float16); "
        "b=torch.randn((2048,2048),device='cuda',dtype=torch.float16); "
        "[a @ b for _ in range(6)]; "
        "torch.cuda.synchronize()"
    )
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, '-c', code_str],
            capture_output=True, text=True, timeout=25,
        )
        ms = (time.monotonic() - t0) * 1000.0
        if proc.returncode == 0:
            return True, ms, '独立子进程 TensorCore 脉冲完成（0 MB 残留显存 / KV 缓存 100% 保留）'
        return False, ms, (proc.stderr or proc.stdout).strip()[-120:]
    except Exception as exc:
        return False, (time.monotonic() - t0) * 1000.0, str(exc)

def _ping_model(local_port, model_name, api_key, prompt_text):
    url = f'http://127.0.0.1:{local_port}/v1/chat/completions'
    hdrs = {'Content-Type': 'application/json'}
    if api_key:
        hdrs['Authorization'] = f'Bearer {api_key}'
    base_payload = {
        'model': model_name,
        'messages': [{'role': 'user', 'content': (prompt_text or 'ping').strip() or 'ping'}],
        'max_tokens': 8,
        'temperature': 0,
        'stream': False,
    }
    for extra in ({'reasoning_effort': 'none'}, {}):
        payload = dict(base_payload, **extra)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            headers=hdrs,
            method='POST',
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                ms = (time.monotonic() - t0) * 1000.0
                data = json.loads(resp.read().decode('utf-8', errors='replace'))
                msg = ((data.get('choices') or [{}])[0].get('message') or {})
                reply = (msg.get('content') or msg.get('reasoning') or msg.get('reasoning_content') or '').strip()
                reply = reply.replace('\\n', ' ')[:40]
                return True, ms, reply
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and extra:
                continue
            return False, (time.monotonic() - t0) * 1000.0, f'HTTP {exc.code}'
        except Exception as exc:
            return False, (time.monotonic() - t0) * 1000.0, str(exc)
    return False, 0.0, 'unknown error'

def _render_once(tick):
    elapsed_min = (time.monotonic() - _start) / 60.0
    now_str = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    limit_str = '默认不停止' if _max_min == 0 else f'上限 {_max_min} 分钟'
    if CLEAR_OUTPUT and clear_output is not None:
        clear_output(wait=True)
    print(f'=== ⏱ Colab LLM 定时监控｜第 {tick} 次刷新｜{now_str} ===')
    warm_label = f'开({KEEP_WARM_MODE})' if KEEP_GPU_WARM else '关'
    print(f'已运行：{elapsed_min:.1f} 分钟 | 间隔：{_interval} 秒 | 模式：{limit_str} | GPU保活：{warm_label}')
    st = json.loads(STATE_PATH.read_text(encoding='utf-8')) if STATE_PATH.is_file() else {}
    cfg = json.loads(CFG_PATH.read_text(encoding='utf-8')) if CFG_PATH.is_file() else {}
    eng_ok = _pid_alive(st.get('engine_pid'))
    tun_ok = _pid_alive(st.get('tunnel_pid'))
    prx_pid = st.get('auth_proxy_pid')
    prx_str = ('✅' if _pid_alive(prx_pid) else '❌') if prx_pid else '原生鉴权'
    served_model = str(st.get('served_model') or cfg.get('alias') or cfg.get('model') or '')
    engine_name = str(st.get('engine') or cfg.get('engine') or 'ollama')
    print(f"后台进程：引擎({'✅' if eng_ok else '❌'}) | 鉴权反代({prx_str}) | Cloudflare 隧道({'✅' if tun_ok else '❌'})")
    print(f"OpenAI Base URL : {st.get('openai_base_url') or '(未就绪)'}")
    print(f"Served Model    : {served_model} (引擎={engine_name} | KV={cfg.get('kv_cache_type', 'q8_0')} | batch={cfg.get('num_batch', 512)})")

    local_port = int(st.get('local_port') or 11435)
    api_key = str(cfg.get('api_key') or '')
    hdrs = {'Authorization': f'Bearer {api_key}'} if api_key else {}
    api_ok = False
    try:
        t0 = time.monotonic()
        req = urllib.request.Request(f'http://127.0.0.1:{local_port}/v1/models', headers=hdrs)
        with urllib.request.urlopen(req, timeout=5) as resp:
            ms = (time.monotonic() - t0) * 1000.0
            data = json.loads(resp.read().decode('utf-8', errors='replace'))
            ids = [m.get('id') for m in (data.get('data') or []) if isinstance(m, dict)]
            print(f'本地 API 探活    : ✅ HTTP 200 ({ms:.0f} ms) | models={ids}')
            api_ok = True
    except Exception as exc:
        print(f'本地 API 探活    : ❌ 失败 ({exc})')

    if KEEP_GPU_WARM and api_ok and served_model:
        gpu_util, free_mib = _query_gpu_stats()
        if KEEP_WARM_MODE == 'cuda_pulse_safe':
            notes = []
            if engine_name == 'ollama':
                ok_ka, ms_ka, msg_ka = _refresh_ollama_keepalive(served_model, str(cfg.get('keep_alive') or '60m'))
                notes.append(f"Ollama续期({'✅' if ok_ka else '⚠️'} {ms_ka:.0f}ms)")
            if gpu_util >= 15:
                notes.append(f'GPU正忙({gpu_util}%)跳过脉冲')
            elif free_mib >= 1536:
                ok_p, ms_p, msg_p = _run_cuda_pulse_subprocess()
                notes.append(f"CUDA无损脉冲({'✅' if ok_p else '⚠️'} {ms_p:.0f}ms, 0MB残留/不冲KV)")
            else:
                notes.append(f'空闲显存{free_mib}MiB<1.5GiB跳过脉冲')
            print('GPU 无损保活     : ' + ' | '.join(notes))
        else:
            if gpu_util >= 15:
                print(f'GPU 保活推理     : ⚡ GPU 当前活跃 ({gpu_util}%)，本轮跳过避免抢占队列')
            else:
                ok, ms, info = _ping_model(local_port, served_model, api_key, PING_PROMPT)
                if ok:
                    print(f'GPU 保活推理     : ✅ HTTP 200 ({ms:.0f} ms) | 回复: {info!r}')
                else:
                    print(f'GPU 保活推理     : ⚠️ 失败 ({ms:.0f} ms): {info}')

    print('\\n=== GPU 状态（nvidia-smi）===')
    try:
        gpu = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=15)
        print((gpu.stdout or gpu.stderr).strip())
    except Exception as e:
        print('nvidia-smi 执行失败：', e)

    eng_log = WORK_DIR / 'engine.log'
    if eng_log.is_file():
        print('\\n=== 引擎最新日志（engine.log 尾 15 行）===')
        print('\\n'.join(eng_log.read_text(encoding='utf-8', errors='replace').splitlines()[-15:])[-2500:])

try:
    for _tick in itertools.count(1):
        _t0 = time.monotonic()
        _render_once(_tick)
        if _max_min > 0 and (time.monotonic() - _start) >= _max_min * 60:
            print(f'\\n⏱ 已达设定上限（{_max_min} 分钟），自动结束监控（LLM 与隧道仍在后台运行）。', flush=True)
            break
        _sleep_s = max(1.0, _interval - (time.monotonic() - _t0))
        time.sleep(_sleep_s)
except KeyboardInterrupt:
    print('\\n⏹ 已手动停止监控（后台 LLM 与隧道仍在运行）。')
""")

C5_LLM = code("""#@title ⑤ 诊断日志 / 手动停止后台 LLM 服务
#@markdown 勾选 `STOP_SERVICES` 后运行本格可立即停止后台引擎、鉴权反代与隧道进程（注意：彻底停表需在 Colab 菜单「断开连接并删除运行时」）。
STOP_SERVICES = False  #@param {type:"boolean"}
LOG_LINES = 40  #@param {type:"integer"}

import json, os, signal, subprocess, time
from pathlib import Path

WORK_DIR = Path('/content/colab_llm')
STATE_PATH = WORK_DIR / 'state.json'
st = json.loads(STATE_PATH.read_text(encoding='utf-8')) if STATE_PATH.is_file() else {}

if STOP_SERVICES:
    for k in ('tunnel_pid', 'auth_proxy_pid', 'engine_pid', 'worker_pid'):
        pid = st.get(k)
        if isinstance(pid, int) and pid > 0:
            try:
                os.kill(pid, signal.SIGTERM)
                print(f'🛑 已发送 SIGTERM -> {k} (PID {pid})')
            except OSError:
                pass
    time.sleep(1)
    print('✅ 后台服务已停止。若不再使用 GPU，请点击 Colab 菜单「代码执行程序 → 断开连接并删除运行时」彻底停表！\\n')

print('=== GPU 状态 ===')
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
print('=== state.json ===')
print(json.dumps(st, ensure_ascii=False, indent=2))
for fname in ('deploy.log', 'engine.log', 'tunnel.log'):
    p = WORK_DIR / fname
    if p.is_file():
        print(f'\\n=== {fname} (最后 {int(LOG_LINES)} 行) ===')
        print('\\n'.join(p.read_text(encoding='utf-8', errors='replace').splitlines()[-int(LOG_LINES):])[-3000:])
""")

# ---------------------------------------------------------------- MiniMax-H3 Ultra Web（G4 96GB / H100 80GB 全 BF16 去审核视频＋生图满血版）
HEAD_ULTRA_WEB = md("""# MiniMax-H3 Ultra Web｜G4 96GB / H100 80GB 全 BF16 去审核视频＋生图满血版（Colab）

在 Google Colab **G4 GPU（RTX PRO 6000 Blackwell 96GB，首选）或 H100 GPU（80GB）+ 高 RAM** 上运行原生 **ComfyUI（v0.48.0 固定版本）**，默认采用 **最强画质＋最强去审核双底模组合**（也可在第 ① 格一键切回 `official` 官方原版）：
- **视频组（~67.5 GiB，内置 8 步 TurboFusion，免外挂 Turbo LoRA）**：`Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_bf16.safetensors`（全 BF16，37.54 GiB）+ `qwen3vl_32b_minimax_h3_ultra_uncensored_heretic_int8_convrot.safetensors`（Ultra-Heretic 去审核文本编码器，24.55 GiB）+ 官方 FP16 Video VAE + FP32 Audio VAE；
- **方案 A 生图组（+53.0 GiB，默认开启）**：独立保留官方 `minimax_h3_fl2va_pruned_bf16.safetensors`（37.46 GiB，避免与视频融合模型的烘焙 Turbo 冲突）+ `PrunaAI/P-H3-Image-Comfy` 全 BF16 LoRA / Text Encoder / VAE（15.51 GiB），并可选 **去审核 Heretic Prompt Upsampler（+10.67 GiB INT8 ConvRot）**；
- 完整移植 `H3_Basic_ComfyUI` 能力：同端口 **OpenAI 兼容生图 API**、**`H3_API_KEY` 全站公网鉴权**、**Google Drive 产物直存**、**Colab 代理工作流 404 修复**、**Cloudflare Tunnel（Named / Quick + 本机固定反代）**、**PID 孤儿进程清理** 与 **60 秒实时状态监控**。

> **运行时选择（重要）**：请选 **`G4 GPU`（96 GB 显存，推荐）** 或 **`H100 GPU`（80 GB 显存）** 并务必开启 **高 RAM**。**不要选 Colab 的 `A100 GPU`**——Colab 默认分配的是 **40 GB 版 A100**，不满足本脚本 ≥ **70 GiB** 显存要求（同时需 Compute Capability ≥ 8、NVIDIA 驱动 ≥ 580）。默认去审核视频＋方案 A 生图共约 **120.5 GiB** 权重（含可选 10.7 GiB Heretic Upsampler 为 **131.1 GiB**；建议 `/content` 至少 **141–152 GiB** 可用空间；如磁盘紧张可在第 ① 格切为 `VIDEO_PRESET="official"` 降至 ~85.5 GiB，小显存 L4 请改用 `H3_Basic_ComfyUI.ipynb`）。

| 步骤 | 做什么 | 备注 |
|---|---|---|
| ① 验卡＋安装 | 选视频预设（`triprism_uncensored`/`official`）、显存策略与生图开关，验 GPU/驱动/内存/磁盘，装固定版 ComfyUI、**强制校验 CUDA 13 PyTorch**、ListHelper、ComfyUI-Manager、Colab 工作流路由修复、OpenAI 生图 API 与全站鉴权扩展 | 不符要求直接停下，不浪费时间 |
| ② 下载权重 | 下载固定 revision HF 权重并逐字节校验：默认去审核视频 ~67.5 GiB ＋ 方案 A 独立生图组 ~53.0 GiB（共 ~120.5 GiB；可选 +10.7 GiB Heretic Upsampler） | 支持可选 Google Drive 模型缓存复用 |
| ③ 生成工作流 | 自动绑定本地全 BF16 权重，生成 4 套工作流：`UltraWeb-T2V`、`UltraWeb-I2V`（自动关外部 Turbo LoRA、Euler 8 步）、`UltraWeb-T2I-BF16`、`UltraWeb-Edit-BF16` | 自动出现在 ComfyUI 左侧 Workflows |
| ④ 启动服务 | 后台启动 ComfyUI（`--enable-cors-header` + 响应压缩 + PID 记录），挂载 Google Drive 产物输出目录、`H3_API_KEY` 全站鉴权、OpenAI 生图 API（绑定官方 FL2VA BF16） | 等待 H3 视频＋生图原生节点均就绪 |
| ⑤ 打开界面 | Colab 内置代理全屏打开 ComfyUI（推荐：同 Google 账号免密码、已修复 `%2F` 工作流 404 与代理 Host/X-Forwarded-Host 放行） | 网址不外流 |
| ⑤-b 公网隧道 | 启动 Cloudflare Tunnel（`auto` / 严格 `named` 固定域名 / `quick` 临时网址），打印本机反代热切换命令并写入 `current_url.txt` | 供 DramaClaw / 本机反代接入 |
| ⑥ 定时监控 | 可选每 60 秒原地刷新 GPU、队列、OpenAI 生图 API 健康状态与 ComfyUI 关键日志 | 维持 Kernel 活跃，停止不影响后台服务 |
| ⑦ 诊断 / 停服 | 查看 GPU 与日志尾部；勾选 `STOP_SERVICES` 可一键优雅关闭后台 ComfyUI 与隧道进程组（即使 Kernel 重启后也能按 PID 文件清理孤儿进程） | 彻底停表需在 Colab 菜单断开并删除运行时 |

**推荐 DramaClaw / 外部浏览器接入方式（零域名、零服务器）**：
1. 本机启动固定反代：`python tools/local_proxy.py serve --api-key "<你的H3_API_KEY>"`
2. DramaClaw 中 **Advanced Custom（生图）** 与 **ComfyUI（视频）** 两个渠道的 Base URL 固定填 `http://host.docker.internal:8189`（本机浏览器看 ComfyUI 界面直接开 `http://127.0.0.1:8189`）；
3. 每次跑完 ⑤-b 后执行一行热切换：`python tools/local_proxy.py set https://新网址.trycloudflare.com`（若使用 Cloudflare Named Tunnel 固定域名，则在左侧 Secrets 配置 `CF_TUNNEL_TOKEN` 并在 ⑤-b 选择 `named` 或 `auto`）。

> **全站鉴权提示**：开启 `H3_API_KEY` 后，外部浏览器**不要直接打开** `trycloudflare.com` 网址（浏览器无法自动附带 Bearer/API-Key 请求头，会返回 401）。浏览器操作请用 **⑤ Colab 内置代理** 或走本机 `local_proxy.py`（`http://127.0.0.1:8189`）。

**Colab Secrets 建议（左侧栏 🔑 并开启笔记本访问权限）**：
- `HF_TOKEN`（只读，强烈建议）：下载 120+ GiB 权重免受 Hugging Face 匿名限速
- `H3_API_KEY`（强烈建议）：全站公网认证码，开启后外网访问 ComfyUI 与 `/v1/images/*` 均需 `Authorization: Bearer` 或 `X-API-Key`
- `CF_TUNNEL_TOKEN`（选用）：Cloudflare Named Tunnel Token（通过环境变量传入，不暴露在进程命令行）

- **显存策略（重要）**：双 37.5 GiB BF16 主模型组合请**务必使用默认 `balanced`（`--reserve-vram 3`）**，让 ComfyUI 在视频/生图模型切换时自动卸载到高 RAM；`high_vram` 会试图把两份主模型强留显存，切换任务时极易 OOM。

最新版：<https://github.com/wangding75/minimax-h3-colab>""")

C1_ULTRA_WEB = code("#@title ① 选视频去审核组合与显存策略 → 验卡、查内存与磁盘、装固定版 ComfyUI 与扩展\nFIX_SRC = " + repr(fix_src) + "\nIMAGE_API_SRC = " + repr(image_api_src) + """
#@markdown 🔥 **视频模型预设**：`triprism_uncensored`（默认，最强画质＋最强去审核：TriPRISM-TurboFusion 全 BF16 内置 8 步视频主模型 + Ultra-Heretic Qwen3-VL 32B INT8 文本编码器，搭配独立官方生图底模共 ~120.5 GiB）；`official`（官方原版单底模共用，共 ~85.5 GiB）。
VIDEO_PRESET = "triprism_uncensored"  # @param ["triprism_uncensored", "official"]
#@markdown ⚙️ **显存策略**：双 BF16 主模型请务必保持默认 `balanced`（切换视频/生图时自动卸载到高 RAM，避免 OOM）。
VRAM_PROFILE = "balanced"  # @param ["balanced", "high_vram"]
#@markdown 🖼 **方案 A：全 BF16 满血生图（推荐配 G4 96GB / H100 80GB）**：绑定官方 `minimax_h3_fl2va_pruned_bf16` 独立底模（避免与视频融合模型的烘焙 Turbo 冲突）+ `PrunaAI/P-H3-Image-Comfy` 全 BF16 LoRA / Text Encoder / VAE，同时启用网页生图工作流与同端口 OpenAI 生图/多图编辑 API。
INSTALL_IMAGE = True  # @param {type:"boolean"}
#@markdown ✨ **可选：生图 Prompt Upsampler**（`triprism_uncensored` 预设下为去审核 **Heretic INT8 ConvRot +10.7 GiB**；`official` 预设下为官方 BF16 +18.0 GiB）：勾选后生图工作流默认自动扩写短提示词；不勾选则直接将提示词发给生图模型。
INSTALL_IMAGE_UPSAMPLER = False  # @param {type:"boolean"}
#@markdown 🧩 **预装 ComfyUI-ListHelper 与 ComfyUI-Manager**（移植自 Basic，方便在网页里管理节点和模型）。
INSTALL_LIST_HELPER = True  # @param {type:"boolean"}
ENABLE_MANAGER = True  # @param {type:"boolean"}

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path('/content')
UI = ROOT / 'ComfyUI-H3-Ultra-Web'
MODELS = UI / 'models'
WORKFLOW_DIR = UI / 'user' / 'default' / 'workflows'
PORT = 8188
BASE = f'http://127.0.0.1:{PORT}'
GIB = 1024**3
LOG = ROOT / 'h3-ultra-web.log'
TUNNEL_LOG = ROOT / 'h3-ultra-web-cloudflared.log'
COMFY_PID_FILE = ROOT / 'h3-ultra-web-comfy.pid'
TUNNEL_PID_FILE = ROOT / 'h3-ultra-web-tunnel.pid'

COMFY_REV = 'e9046258e6b3b08f4b22e7b1cd6c99dca31b6d69'  # ComfyUI v0.48.0 (native H3 video + PH3ImageConditioning)
MODEL_REPO = 'Comfy-Org/MiniMax-H3'
MODEL_REV = '4b53a35191437de05370da548e59aeabe2a5a09a'
TEMPLATE_REV = '9c8a4c6118b70478780197f17be9685503c6d5c5'
PH3_REPO = 'PrunaAI/P-H3-Image-Comfy'
PH3_REV = '177745a635feb2f0adf3db3693297cb63fea3dda'
TRIPRISM_REPO = 'OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion'
TRIPRISM_REV = 'fed198c7d052ee63f531205a93da9c5d6819466e'
HERETIC_TE_REPO = 'OTMFLY/Qwen3-VL-32B-Ultra-Heretic-MiniMax-H3-ComfyUI-INT8-ConvRot'
HERETIC_TE_REV = 'a7fc7d013153adb0fa77af64f6e859986fce4ac8'
HERETIC_UP_REPO = 'DeepNeuralNerd/Minimax_H3_Image_Prompt_Upsampler_Uncensored_Heretic'
HERETIC_UP_REV = '5504a8602d6a88f67832f7d5d2b6b5e2e851fbdc'

# 格式：local_rel_path -> (repo, rev, remote_filename, exact_bytes)
OFFICIAL_VIDEO_WEIGHTS = {
    'diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors': (
        MODEL_REPO, MODEL_REV, 'diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors', 40225724176,
    ),
    'text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors': (
        MODEL_REPO, MODEL_REV, 'text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors', 27141342152,
    ),
    'vae/minimax_h3_video_vae_fp16.safetensors': (
        MODEL_REPO, MODEL_REV, 'vae/minimax_h3_video_vae_fp16.safetensors', 5207808496,
    ),
    'vae/minimax_h3_audio_vae_fp32.safetensors': (
        MODEL_REPO, MODEL_REV, 'vae/minimax_h3_audio_vae_fp32.safetensors', 605254808,
    ),
    'loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors': (
        MODEL_REPO, MODEL_REV, 'loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors', 1956193000,
    ),
}
TRIPRISM_VIDEO_WEIGHTS = {
    'diffusion_models/Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_bf16.safetensors': (
        TRIPRISM_REPO, TRIPRISM_REV,
        'Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_bf16.safetensors',
        40313009232,
    ),
    'text_encoders/qwen3vl_32b_minimax_h3_ultra_uncensored_heretic_int8_convrot.safetensors': (
        HERETIC_TE_REPO, HERETIC_TE_REV,
        'qwen3vl_32b_minimax_h3_ultra_uncensored_heretic_int8_convrot.safetensors',
        26363476151,
    ),
    'vae/minimax_h3_video_vae_fp16.safetensors': (
        MODEL_REPO, MODEL_REV, 'vae/minimax_h3_video_vae_fp16.safetensors', 5207808496,
    ),
    'vae/minimax_h3_audio_vae_fp32.safetensors': (
        MODEL_REPO, MODEL_REV, 'vae/minimax_h3_audio_vae_fp32.safetensors', 605254808,
    ),
}
IMAGE_BASE_WEIGHT = {
    'diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors': (
        MODEL_REPO, MODEL_REV, 'diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors', 40225724176,
    ),
}
IMAGE_WEIGHTS = {
    'loras/p-h3-image_lora_bf16.safetensors': (
        PH3_REPO, PH3_REV, 'loras/p-h3-image_lora_bf16.safetensors', 1956195360,
    ),
    'text_encoders/p-h3-image_text_encoder_bf16.safetensors': (
        PH3_REPO, PH3_REV, 'text_encoders/p-h3-image_text_encoder_bf16.safetensors', 9138027824,
    ),
    'vae/p-h3-image_vae_bf16.safetensors': (
        PH3_REPO, PH3_REV, 'vae/p-h3-image_vae_bf16.safetensors', 5559036680,
    ),
}
OFFICIAL_UPSAMPLER_WEIGHTS = {
    'text_encoders/p-h3-image_prompt_upsampler_bf16.safetensors': (
        PH3_REPO, PH3_REV, 'text_encoders/p-h3-image_prompt_upsampler_bf16.safetensors', 19306305552,
    ),
}
HERETIC_UPSAMPLER_WEIGHTS = {
    'text_encoders/p-h3-image_prompt_upsampler_heretic_int8_convrot.safetensors': (
        HERETIC_UP_REPO, HERETIC_UP_REV,
        'p-h3-image_prompt_upsampler_heretic_int8_convrot.safetensors',
        11457030484,
    ),
}


def video_weights_for(preset=None):
    p = VIDEO_PRESET if preset is None else str(preset).strip()
    if p == 'triprism_uncensored':
        return dict(TRIPRISM_VIDEO_WEIGHTS)
    if p == 'official':
        return dict(OFFICIAL_VIDEO_WEIGHTS)
    raise ValueError(f'未知视频预设: {p}（可选 triprism_uncensored / official）')


def upsampler_weights_for(preset=None):
    p = VIDEO_PRESET if preset is None else str(preset).strip()
    if p == 'triprism_uncensored':
        return dict(HERETIC_UPSAMPLER_WEIGHTS)
    if p == 'official':
        return dict(OFFICIAL_UPSAMPLER_WEIGHTS)
    raise ValueError(f'未知视频预设: {p}')


def selected_weights(include_image=None, include_upsampler=None, video_preset=None):
    p = VIDEO_PRESET if video_preset is None else str(video_preset).strip()
    inc_img = INSTALL_IMAGE if include_image is None else bool(include_image)
    inc_up = INSTALL_IMAGE_UPSAMPLER if include_upsampler is None else bool(include_upsampler)
    weights = video_weights_for(p)
    if inc_img:
        weights.update(IMAGE_BASE_WEIGHT)
        weights.update(IMAGE_WEIGHTS)
        if inc_up:
            weights.update(upsampler_weights_for(p))
    return weights


def resolve_download_dir(rel_path, remote_path):
    if remote_path == rel_path:
        return MODELS
    if '/' not in remote_path and Path(rel_path).name == remote_path:
        return (MODELS / rel_path).parent
    raise ValueError(f'无法映射远程文件路径: rel={rel_path}, remote={remote_path}')


def profile_args(profile):
    if profile not in ('balanced', 'high_vram'):
        raise ValueError(f'未知显存策略: {profile}')
    return ['--reserve-vram', '3'] + (['--highvram'] if profile == 'high_vram' else [])


def check_gpu(gpu_line):
    name, vram, capability, driver = (part.strip() for part in gpu_line.rsplit(',', 3))
    if int(vram) < 70 * 1024 or int(capability.split('.')[0]) < 8:
        raise RuntimeError(
            f'{name} 不满足 Ultra Web 要求：需至少 70 GiB 显存的 Ampere 或更新 GPU（推荐 Colab 选 G4 96GB 或 H100 80GB；Colab 的 A100 仅 40GB 不够用）。小显存请使用 H3_Basic_ComfyUI.ipynb。'
        )
    if int(driver.split('.')[0]) < 580:
        raise RuntimeError(
            f'驱动版本 {driver} 不支持 CUDA 13（需要 580 以上，供 Qwen3-VL / Heretic INT8 ConvRot 文本编码器使用），未安装任何文件。请换一台运行时再试。'
        )
    return name, int(vram), capability, driver


def get_system_ram_gib():
    try:
        meminfo = Path('/proc/meminfo')
        if meminfo.is_file():
            for line in meminfo.read_text(encoding='utf-8', errors='ignore').splitlines():
                if line.startswith('MemTotal:'):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return None


def check_port():
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex(('127.0.0.1', PORT)) == 0:
            raise RuntimeError(
                f'{PORT} 端口已占用；请先运行第 ④ 格重启或第 ⑦ 格勾选 STOP_SERVICES 停止旧服务（不会终止未知进程）。'
            )


def complete_weight(name, size):
    path = MODELS / name
    return path.is_file() and not path.is_symlink() and path.stat().st_size == size


def _read_managed_pid(pid_file, expected_substr):
    p = Path(pid_file)
    if not p.is_file():
        return None
    try:
        pid = int(p.read_text(encoding='utf-8').strip())
    except Exception:
        p.unlink(missing_ok=True)
        return None
    if pid <= 1:
        p.unlink(missing_ok=True)
        return None
    cmdline_path = Path(f'/proc/{pid}/cmdline')
    if cmdline_path.is_file():
        try:
            cmdline = cmdline_path.read_bytes().replace(b'\\x00', b' ').decode('utf-8', errors='ignore')
        except Exception:
            return None
        if expected_substr and expected_substr not in cmdline:
            p.unlink(missing_ok=True)
            return None
        return pid
    p.unlink(missing_ok=True)
    return None


def is_managed_pid_alive(pid_file, expected_substr):
    return _read_managed_pid(pid_file, expected_substr) is not None


def stop_pid_file(pid_file, expected_substr):
    pid = _read_managed_pid(pid_file, expected_substr)
    p = Path(pid_file)
    if pid is None:
        return False
    for sig, wait_s in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 3.0)):
        try:
            if hasattr(os, 'killpg'):
                os.killpg(os.getpgid(pid), sig)
            else:
                os.kill(pid, sig)
        except ProcessLookupError:
            p.unlink(missing_ok=True)
            return True
        except OSError:
            try:
                os.kill(pid, sig)
            except OSError:
                p.unlink(missing_ok=True)
                return True
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if not Path(f'/proc/{pid}').exists():
                p.unlink(missing_ok=True)
                return True
            time.sleep(0.3)
    p.unlink(missing_ok=True)
    return True


def stop_process(process, pid_file=None):
    if process is not None and process.poll() is None:
        try:
            if hasattr(os, 'killpg'):
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
        except ProcessLookupError:
            pass
        except OSError:
            process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                if hasattr(os, 'killpg'):
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            except OSError:
                process.kill()
            process.wait()
    if pid_file is not None:
        Path(pid_file).unlink(missing_ok=True)


def local_get_json(url, timeout=5):
    api_key = (
        str(globals().get('effective_key') or '').strip()
        or os.environ.get('H3_API_KEY', '').strip()
        or os.environ.get('H3_IMAGE_API_KEY', '').strip()
    )
    headers = {'Authorization': f'Bearer {api_key}', 'X-API-Key': api_key} if api_key else {}
    req = Request(url, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8', errors='ignore'))


def run(*args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True)


video_weights_for(VIDEO_PRESET)
profile_args(VRAM_PROFILE)
_has_live_server = (
    ('server' in globals() and server is not None and server.poll() is None)
    or is_managed_pid_alive(COMFY_PID_FILE, 'main.py')
)
if not _has_live_server:
    check_port()
try:
    gpu_lines = [
        line.strip()
        for line in subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,memory.total,compute_cap,driver_version', '--format=csv,noheader,nounits'],
            text=True, timeout=10,
        ).splitlines()
        if line.strip()
    ]
except (OSError, subprocess.SubprocessError) as error:
    raise RuntimeError('未检测到 GPU。请在 Colab 选择 G4（96GB，推荐）或 H100（80GB）+ 高 RAM 运行时。') from error
if len(gpu_lines) != 1:
    raise RuntimeError('该 notebook 只支持单 GPU 运行时。')
gpu_name, gpu_mib, gpu_cap, gpu_drv = check_gpu(gpu_lines[0])

weights_plan = selected_weights(INSTALL_IMAGE, INSTALL_IMAGE_UPSAMPLER, VIDEO_PRESET)
total_bytes = sum(size for _, _, _, size in weights_plan.values())
missing_bytes = sum(size for name, (_, _, _, size) in weights_plan.items() if not complete_weight(name, size))
free_bytes = shutil.disk_usage(ROOT).free
if free_bytes < missing_bytes + 20 * GIB:
    raise RuntimeError(
        f'/content 空间不足：剩余 {free_bytes/GIB:.1f} GiB，需要约 {(missing_bytes + 20*GIB)/GIB:.1f} GiB'
        f'（待下载 {missing_bytes/GIB:.1f} GiB + 20 GiB 缓冲）。'
        + (' 如空间有限，可把 VIDEO_PRESET 改为 "official" 节省 ~35 GiB。' if VIDEO_PRESET == 'triprism_uncensored' else '')
    )
print(f'✅ GPU 验卡通过：{gpu_name} · {gpu_mib/1024:.1f} GiB VRAM · CC {gpu_cap} · 驱动 {gpu_drv}')
print(f'📦 视频预设：{VIDEO_PRESET} · 显存策略：{VRAM_PROFILE} · 生图全 BF16={INSTALL_IMAGE} · Upsampler={INSTALL_IMAGE_UPSAMPLER}')
if VRAM_PROFILE == 'high_vram' and VIDEO_PRESET == 'triprism_uncensored' and INSTALL_IMAGE:
    print('⚠️ 警告：triprism_uncensored + 生图包含两份 37.5 GiB BF16 主模型，high_vram 在视频/生图切换时极易 OOM，强烈建议改为 balanced！')
ram_gib = get_system_ram_gib()
if ram_gib is not None:
    ram_note = '（⚠️ 偏低，建议在 Colab 开启「高 RAM」以防双 BF16 模型卸载时内存 OOM）' if ram_gib < 64 else '（高 RAM 充裕）'
    print(f'🧠 系统内存：{ram_gib:.1f} GiB {ram_note}')
print(f'💾 /content 可用 {free_bytes/GIB:.1f} GiB · 计划权重 {total_bytes/GIB:.1f} GiB（待下载 {missing_bytes/GIB:.1f} GiB）')

# 读取 Colab Secrets（HF_TOKEN / H3_API_KEY / H3_IMAGE_API_KEY / CF_TUNNEL_TOKEN）
try:
    from google.colab import userdata
    for _secret_name in ('HF_TOKEN', 'H3_API_KEY', 'H3_IMAGE_API_KEY', 'CF_TUNNEL_TOKEN'):
        try:
            _val = (userdata.get(_secret_name) or '').strip()
            if _val:
                os.environ[_secret_name] = _val
                print(f'🔑 已从 Colab Secrets 读到 {_secret_name}')
        except Exception:
            pass
except Exception:
    pass
if not os.environ.get('HF_TOKEN'):
    print('⚠️ 未设置 HF_TOKEN，将使用匿名下载（120+ GiB 模型高峰期可能限速，建议在左侧 🔑 添加只读 HF_TOKEN）')

# 安装固定版本原生 ComfyUI
UI.mkdir(exist_ok=True)
if not (UI / '.git').is_dir():
    run('git', 'init', '-q', cwd=UI)
head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=UI, text=True, capture_output=True).stdout.strip()
if head != COMFY_REV:
    run('git', 'fetch', '--depth', '1', 'https://github.com/Comfy-Org/ComfyUI.git', COMFY_REV, cwd=UI)
    run('git', 'checkout', '--detach', COMFY_REV, cwd=UI)

# 确保 PyTorch 为 CUDA 13（Qwen3-VL / Heretic INT8 ConvRot 权重需要；先卸载旧版避免 pip 静默跳过）
_probe_cmd = [
    sys.executable, '-c',
    'import torch; print((torch.version.cuda or "") + "|" + str(torch.cuda.is_available()) + "|" + torch.__version__)',
]
_probe = subprocess.run(_probe_cmd, capture_output=True, text=True)
_cuda_ver = _probe.stdout.strip().split('|', 1)[0] if _probe.returncode == 0 else ''
if not _cuda_ver.startswith('13'):
    print(f'⚙️ 当前 PyTorch CUDA={_cuda_ver or "unknown"}，先卸载旧版再安装 CUDA 13 版 PyTorch（cu130）…', flush=True)
    subprocess.run(
        [sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torch', 'torchvision', 'torchaudio'],
        check=False,
    )
    run(sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '-q',
        'torch', 'torchvision', 'torchaudio', '--index-url', 'https://download.pytorch.org/whl/cu130')

os.environ['HF_HOME'] = str(ROOT / 'h3-ultra-web-hf')
os.environ['TORCH_HOME'] = str(ROOT / 'h3-ultra-web-torch')
os.environ['HF_XET_HIGH_PERFORMANCE'] = '1'
run(sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '-q',
    '-r', str(UI / 'requirements.txt'), 'huggingface_hub', 'hf_xet')

if INSTALL_LIST_HELPER:
    lh = UI / 'custom_nodes' / 'ComfyUI-ListHelper'
    if not lh.exists():
        run('git', 'clone', '--depth', '1', 'https://github.com/dseditor/ComfyUI-ListHelper.git', str(lh))
    run(sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '-q', '-r', str(lh / 'requirements.txt'))

# Colab 内置代理（⑤）会把 %2F 解码成 /，导致工作流 404 → 安装补路由小节点
fix_dir = UI / 'custom_nodes' / 'colab_userdata_slash_fix'
fix_dir.mkdir(parents=True, exist_ok=True)
(fix_dir / '__init__.py').write_text(FIX_SRC, encoding='utf-8')

# 移植自 Basic：同端口 OpenAI 生图/多图编辑 API + 全站认证码中间件
img_api_dir = UI / 'custom_nodes' / 'h3_openai_image_api'
img_api_dir.mkdir(parents=True, exist_ok=True)
(img_api_dir / '__init__.py').write_text(IMAGE_API_SRC, encoding='utf-8')
print('✅ 已安装 Colab 工作流路由修复 + 同端口 OpenAI 生图 API 与全站认证扩展')

if ENABLE_MANAGER and (UI / 'manager_requirements.txt').exists():
    run(sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '-q', '-r', str(UI / 'manager_requirements.txt'))

out = subprocess.run(_probe_cmd, capture_output=True, text=True)
_parts = out.stdout.strip().split('|') if out.returncode == 0 else []
if len(_parts) != 3 or not _parts[0].startswith('13') or _parts[1] != 'True':
    raise RuntimeError(
        f'PyTorch CUDA 13 校验失败（stdout={out.stdout.strip()!r}, stderr={out.stderr[-400:]!r}）。'
        'Qwen3-VL / Heretic INT8 ConvRot 必须使用 CUDA 13 版 PyTorch，请检查网络或更换运行时。'
    )
print(f'✅ ComfyUI 将使用的 PyTorch：{_parts[2]} · CUDA {_parts[0]} · cuda_available={_parts[1]}')
""")

C2_ULTRA_WEB = code("""#@title ② 下载固定版本权重（默认去审核视频 ~67.5 GiB ＋ 方案 A 独立生图组 ~53.0 GiB）
#@markdown 默认直接从 Hugging Face 高速下载（已自动读取 `HF_TOKEN`）。⚠️ 仅在 HF 限速且 Google Drive 有 ≥150 GB 剩余配额时才勾选 `USE_DRIVE_CACHE`（单文件最大 37.5 GiB，云盘 FUSE 写入较慢）。
USE_DRIVE_CACHE = False  # @param {type:"boolean"}

CACHE = None
if USE_DRIVE_CACHE:
    from google.colab import drive
    drive.mount('/content/drive')
    CACHE = Path('/content/drive/MyDrive/H3_models')
    CACHE.mkdir(parents=True, exist_ok=True)


def copy_atomic(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + '.part')
    try:
        shutil.copyfile(str(src), str(tmp))
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


# 独立 Python 子进程执行下载，避免受当前 notebook 已导入的旧版 huggingface_hub 影响
download_code = '''
import sys
from huggingface_hub import hf_hub_download
repo, rev, filename, local_dir = sys.argv[1:]
hf_hub_download(repo_id=repo, revision=rev, filename=filename, local_dir=local_dir)
'''

weights = selected_weights(INSTALL_IMAGE, INSTALL_IMAGE_UPSAMPLER, VIDEO_PRESET)
print(f'📦 准备校验/下载 {len(weights)} 个权重（预设={VIDEO_PRESET}，合计 {sum(s for _, _, _, s in weights.values())/GIB:.2f} GiB）', flush=True)
for rel_path, (repo, rev, remote_path, size) in weights.items():
    target = MODELS / rel_path
    cached = (CACHE / Path(rel_path).name) if CACHE is not None else None
    if complete_weight(rel_path, size):
        print(f'✅ 已就绪（跳过）: {rel_path} ({size/GIB:.2f} GiB)', flush=True)
    elif cached is not None and cached.is_file() and cached.stat().st_size == size:
        print(f'📂 从 Google Drive 复用: {cached.name} ({size/GIB:.2f} GiB)', flush=True)
        copy_atomic(cached, target)
    else:
        dl_dir = resolve_download_dir(rel_path, remote_path)
        dl_dir.mkdir(parents=True, exist_ok=True)
        print(f'⬇️ 下载 {Path(rel_path).name} ({size/GIB:.2f} GiB) <- {repo}@{rev[:7]}', flush=True)
        run(sys.executable, '-c', download_code, repo, rev, remote_path, str(dl_dir))
    if not complete_weight(rel_path, size):
        raise RuntimeError(f'下载文件大小不匹配或为符号链接: {rel_path}')
    if cached is not None and not (cached.is_file() and cached.stat().st_size == size):
        print(f'💾 缓存一份到 Google Drive: {cached.name}', flush=True)
        copy_atomic(target, cached)

print(f'✅ 全部 {len(weights)} 个权重校验完成（同一实例重跑自动跳过已就绪文件）。', flush=True)
try:
    h = local_get_json(BASE + '/v1/h3-image/health', timeout=3)
    print('🖼 OpenAI 生图 API 权重状态：', '✅ 已就绪' if h.get('ready') else '尚缺：' + ', '.join(h.get('missing') or []))
except Exception:
    pass
""")

C3_ULTRA_WEB = code("""#@title ③ 准备已绑定本地全 BF16 权重的视频（T2V / I2V）与生图（T2I / 多图编辑）工作流
OFFICIAL_VIDEO_MODEL_CHANGES = {
    'minimax_h3_fl2va_pruned_int8_convrot.safetensors': 'minimax_h3_fl2va_pruned_bf16.safetensors',
    'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors': 'qwen3vl_32b_minimax_h3_int8_convrot.safetensors',
    'minimax_h3_video_vae_int8_convrot.safetensors': 'minimax_h3_video_vae_fp16.safetensors',
}
TRIPRISM_VIDEO_MODEL_CHANGES = {
    'minimax_h3_fl2va_pruned_int8_convrot.safetensors': 'Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_bf16.safetensors',
    'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors': 'qwen3vl_32b_minimax_h3_ultra_uncensored_heretic_int8_convrot.safetensors',
    'minimax_h3_video_vae_int8_convrot.safetensors': 'minimax_h3_video_vae_fp16.safetensors',
}


def _repoint_subgraph_link(subgraph, nodes_by_id, link_id, new_origin_id, new_origin_slot=0):
    link = next((lk for lk in subgraph['links'] if lk['id'] == link_id), None)
    if link is None:
        raise RuntimeError(f'工作流子图缺少预期连线 id={link_id}')
    old_origin = nodes_by_id.get(link['origin_id'])
    if old_origin and old_origin.get('outputs'):
        old_links = old_origin['outputs'][link['origin_slot']].get('links')
        if isinstance(old_links, list) and link_id in old_links:
            old_links.remove(link_id)
    link['origin_id'] = new_origin_id
    link['origin_slot'] = new_origin_slot
    new_origin = nodes_by_id[new_origin_id]
    new_links = new_origin['outputs'][new_origin_slot].setdefault('links', [])
    if link_id not in new_links:
        new_links.append(link_id)


def prepare_video_workflow(template, kind, video_preset=None):
    preset = VIDEO_PRESET if video_preset is None else str(video_preset).strip()
    v_weights = video_weights_for(preset)
    baked_turbo = preset == 'triprism_uncensored'
    model_changes = TRIPRISM_VIDEO_MODEL_CHANGES if baked_turbo else OFFICIAL_VIDEO_MODEL_CHANGES
    weight_urls = {
        Path(rel).name: f'https://huggingface.co/{repo}/resolve/{rev}/{remote}'
        for rel, (repo, rev, remote, _) in v_weights.items()
    }

    def remap(value):
        if isinstance(value, str):
            for old, new in model_changes.items():
                value = value.replace(old, new)
        elif isinstance(value, list):
            value = [remap(item) for item in value]
        elif isinstance(value, dict):
            value = {key: remap(item) for key, item in value.items()}
            name = value.get('name')
            if isinstance(name, str) and name in weight_urls and 'url' in value and 'directory' in value:
                value['url'] = weight_urls[name]
        return value

    graph = remap(template)
    subgraph, = graph['definitions']['subgraphs']
    root, = (node for node in graph['nodes'] if node['type'] == subgraph['id'])
    slots = [item['name'] for item in subgraph['inputs'] if item['type'] != 'IMAGE']
    widgets = root['widgets_values']
    named_widgets = root['widgets_values_named']
    if dict(zip(slots, widgets, strict=True)) != named_widgets:
        raise RuntimeError('官方视频工作流控件与固定模板不匹配。')

    check_keys = ('unet_name', 'clip_name', 'vae_name', 'vae_name_1') + (() if baked_turbo else ('lora_name',))
    if set(widgets[slots.index(key)] for key in check_keys) != set(weight_urls):
        raise RuntimeError('视频工作流引用了未准备的权重。')

    if baked_turbo:
        nodes_by_id = {n['id']: n for n in subgraph['nodes']}
        unet_node, = (n for n in subgraph['nodes'] if n.get('type') == 'UNETLoader')
        lora_node, = (n for n in subgraph['nodes'] if n.get('type') == 'LoraLoaderModelOnly')
        sampler_node, = (n for n in subgraph['nodes'] if n.get('type') == 'KSamplerSelect')
        sampler_node['widgets_values'] = ['euler']

        # 禁用外部 Turbo LoRA：静音节点、清理 models 元数据（避免 Missing Models 弹窗）并把 Switch.on_true 改直连 UNet
        lora_node['mode'] = 2
        if isinstance(lora_node.get('properties'), dict):
            lora_node['properties'].pop('models', None)
        for sw in (n for n in subgraph['nodes'] if n.get('type') == 'ComfySwitchNode'):
            in_map = {inp['name']: inp.get('link') for inp in sw.get('inputs', [])}
            on_false_lk = next((lk for lk in subgraph['links'] if lk['id'] == in_map.get('on_false')), None)
            on_true_lk = next((lk for lk in subgraph['links'] if lk['id'] == in_map.get('on_true')), None)
            if on_true_lk and on_true_lk['origin_id'] == lora_node['id']:
                _repoint_subgraph_link(subgraph, nodes_by_id, on_true_lk['id'], unet_node['id'], 0)
            elif on_false_lk and on_true_lk and nodes_by_id[on_false_lk['origin_id']].get('type') == 'PrimitiveInt':
                # 关闭外部 LoRA 时（value=False），Steps Switch 走 on_false；把它改连到受顶层 value_2 控制的 8 步节点
                non_turbo_int = nodes_by_id[on_false_lk['origin_id']]
                if isinstance(non_turbo_int.get('widgets_values'), list) and non_turbo_int['widgets_values']:
                    non_turbo_int['widgets_values'][0] = 8
                _repoint_subgraph_link(subgraph, nodes_by_id, on_false_lk['id'], on_true_lk['origin_id'], on_true_lk['origin_slot'])

    defaults = {
        'value': not baked_turbo,          # TriPRISM 已内置 8 步 TurboFusion，关闭外部 Turbo LoRA
        'strength_model_1': 0.0 if baked_turbo else 1.0,
        'value_2': 8,                      # steps（两种预设默认均 8 步）
        'value_1': 3.0,                    # duration
        'prompt': ('A ceramic cup on a wooden table in morning light. Slow push-in, soft room ambience.'
                   if kind == 't2v' else
                   'Keep the uploaded subject and any product packaging unchanged. Gentle camera push-in, soft room ambience.'),
    }
    for key, value in defaults.items():
        widgets[slots.index(key)] = value
        named_widgets[key] = value

    for node in graph['nodes']:
        if node['type'] == 'SaveVideo':
            prefix = f'video/UltraWeb-{kind.upper()}'
            node['widgets_values'][0] = prefix
            if 'widgets_values_named' in node:
                node['widgets_values_named']['filename_prefix'] = prefix
        if node['type'] == 'MarkdownNote' and node.get('widgets_values') and '## Model Links' in node['widgets_values'][0]:
            header = (
                '## Ultra Web 去审核满血视频权重（TriPRISM-TurboFusion BF16 + Ultra-Heretic INT8，已内置 8 步 Turbo / Euler，无需外挂 Turbo LoRA）\\n\\n'
                if baked_turbo else
                '## Ultra Web 官方视频权重（已由第 2 格下载到 models/）\\n\\n'
            )
            note = header + '\\n'.join(
                f'- [{rel}](https://huggingface.co/{repo}/resolve/{rev}/{remote})'
                for rel, (repo, rev, remote, _) in v_weights.items()
            )
            node['widgets_values'][0] = note
            if 'widgets_values_named' in node:
                node['widgets_values_named']['text'] = note
    return graph


def prepare_image_workflow(template, kind, has_upsampler=False, video_preset=None):
    preset = VIDEO_PRESET if video_preset is None else str(video_preset).strip()
    active_weights = selected_weights(include_image=True, include_upsampler=has_upsampler, video_preset=preset)
    active_urls = {
        Path(rel).name: f'https://huggingface.co/{repo}/resolve/{rev}/{remote}'
        for rel, (repo, rev, remote, _) in active_weights.items()
    }
    up_rel, (_, _, _, up_bytes) = next(iter(upsampler_weights_for(preset).items()))
    up_name = Path(up_rel).name
    replacements = {
        'minimax_h3_fl2va_bf16.safetensors': 'minimax_h3_fl2va_pruned_bf16.safetensors',
    }
    if has_upsampler:
        replacements['p-h3-image_prompt_upsampler_bf16.safetensors'] = up_name
    else:
        replacements['p-h3-image_prompt_upsampler_bf16.safetensors'] = 'p-h3-image_text_encoder_bf16.safetensors'

    def remap(value):
        if isinstance(value, str):
            for old, new in replacements.items():
                value = value.replace(old, new)
        elif isinstance(value, list):
            value = [remap(item) for item in value]
        elif isinstance(value, dict):
            value = {key: remap(item) for key, item in value.items()}
            name = value.get('name')
            if isinstance(name, str) and name in active_urls and 'url' in value and 'directory' in value:
                value['url'] = active_urls[name]
        return value

    graph = remap(template)
    tag = 'T2I' if kind == 't2i' else 'Edit'
    seen_models = set()
    for node in graph['nodes']:
        ntype = node.get('type')
        wvals = node.get('widgets_values')
        if ntype in ('UNETLoader', 'LoraLoaderBypassModelOnly', 'CLIPLoader', 'VAELoader') and isinstance(wvals, list) and wvals:
            seen_models.add(wvals[0])
        elif ntype == 'ComfySwitchNode' and not has_upsampler:
            node['widgets_values'] = [False]
        elif ntype == 'SaveImage' and isinstance(wvals, list) and wvals:
            wvals[0] = f'image/UltraWeb-{tag}'
        elif ntype == 'MarkdownNote' and isinstance(wvals, list) and wvals and isinstance(wvals[0], str):
            if not has_upsampler:
                up_label = f'{up_bytes / GIB:.1f} GiB Heretic 去审核 Prompt Upsampler' if preset == 'triprism_uncensored' else f'{up_bytes / GIB:.1f} GiB 官方 BF16 Prompt Upsampler'
                notice = (
                    f'> **Ultra Web 方案 A（全 BF16 生图 · 独立官方 FL2VA 底模）**：当前未安装 {up_label}，'
                    '已默认关闭 **Use prompt upsampler** 直接把 Request 发给生图模型；'
                    '如需自动扩写短提示词，请在第 1 格勾选 `INSTALL_IMAGE_UPSAMPLER` 后重跑 ①②③。\\n\\n'
                )
                wvals[0] = notice + wvals[0]

    expected = {
        'minimax_h3_fl2va_pruned_bf16.safetensors',
        'p-h3-image_lora_bf16.safetensors',
        'p-h3-image_text_encoder_bf16.safetensors',
        'p-h3-image_vae_bf16.safetensors',
    }
    if has_upsampler:
        expected.add(up_name)
    if seen_models != expected:
        raise RuntimeError(f'P-H3-Image 工作流模型引用不匹配: got={sorted(seen_models)}, expected={sorted(expected)}')
    return graph


def write_workflow_atomic(dest, graph):
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(graph, ensure_ascii=False), encoding='utf-8')
    temp.replace(dest)


WORKFLOW_DIR.mkdir(parents=True, exist_ok=True)
for kind in ('t2v', 'i2v'):
    url = f'https://raw.githubusercontent.com/Comfy-Org/workflow_templates/{TEMPLATE_REV}/templates/video_minimax_h3_{kind}.json'
    with urlopen(url, timeout=30) as response:
        graph = prepare_video_workflow(json.load(response), kind, video_preset=VIDEO_PRESET)
    dest = WORKFLOW_DIR / f'UltraWeb-{kind.upper()}.json'
    write_workflow_atomic(dest, graph)
    print(f'✅ 视频工作流（预设={VIDEO_PRESET}）：', dest)

if INSTALL_IMAGE:
    up_rel, (_, _, _, up_size) = next(iter(upsampler_weights_for(VIDEO_PRESET).items()))
    has_up = bool(INSTALL_IMAGE_UPSAMPLER and complete_weight(up_rel, up_size))
    img_templates = [
        ('t2i', 'p-image-oss_lora_text_to_image.json', 'UltraWeb-T2I-BF16.json'),
        ('edit', 'p-image-oss_lora_edit.json', 'UltraWeb-Edit-BF16.json'),
    ]
    for kind, src_name, out_name in img_templates:
        url = f'https://huggingface.co/{PH3_REPO}/resolve/{PH3_REV}/workflows/{src_name}'
        with urlopen(url, timeout=30) as response:
            graph = prepare_image_workflow(json.load(response), kind, has_upsampler=has_up, video_preset=VIDEO_PRESET)
        dest = WORKFLOW_DIR / out_name
        write_workflow_atomic(dest, graph)
        print(f'✅ 生图工作流（Upsampler={has_up}）：', dest)
""")

C4_ULTRA_WEB = code("""#@title ④ 后台启动 ComfyUI（含全 BF16 OpenAI 生图 API、全站认证码与 Google Drive 产物转存）
#@markdown **产物自动转存 Google Drive**：勾选后 ComfyUI 产出的所有视频与图片直接写入「我的云端硬盘/`DRIVE_OUTPUT_DIR`」，Colab 释放实例也不会丢失。
SAVE_TO_DRIVE = True  # @param {type:"boolean"}
DRIVE_OUTPUT_DIR = "H3_ultra_output"  # @param {type:"string"}
#@markdown 🔐 **全站公网认证码（强烈建议设置）**：留空自动沿用 Colab Secret `H3_API_KEY`（或 `H3_IMAGE_API_KEY`）；开启后公网访问 ComfyUI 与 OpenAI 生图 API 均需携带 `Authorization: Bearer` 或 `X-API-Key`（Colab 内置代理 ⑤ 与本机反代 `local_proxy.py` 不受影响）。
API_KEY = ""  # @param {type:"string"}
#@markdown **公开放行成品 `/view`（使用本机反代 `local_proxy.py` 时保持关闭即可 100% 锁死）**：仅在「开了认证码＋不走本机反代＋外部直接下载成品链接」时勾选。
ALLOW_PUBLIC_VIEW_OUTPUT = False  # @param {type:"boolean"}
#@markdown **强制回传 base64（建议 DramaClaw 勾选）**：生图 API 直接返回 `b64_json`；取消则按请求 `response_format` 返回 `url` 或 `b64_json`。
RETURN_B64 = True  # @param {type:"boolean"}
#@markdown **同机共存 GPU 排队守卫（与 LLM 同机部署时开启）**：提交视频/生图任务时先检查 GPU 利用率，高于阈值自动排队等待，空闲后自动卸载 Ollama 显存防止 OOM。
ENABLE_GPU_BUSY_QUEUE = False  # @param {type:"boolean"}
GPU_UTIL_THRESHOLD = 25  # @param {type:"integer"}
GPU_WAIT_MAX_SECONDS = 600  # @param {type:"integer"}
AUTO_UNLOAD_OLLAMA = True  # @param {type:"boolean"}

required_weights = selected_weights(INSTALL_IMAGE, INSTALL_IMAGE_UPSAMPLER, VIDEO_PRESET)
missing_files = [name for name, (_, _, _, size) in required_weights.items() if not complete_weight(name, size)]
if missing_files:
    raise RuntimeError('权重不完整，请先运行第 ② 格。缺失：' + ', '.join(missing_files))

expected_wfs = ['UltraWeb-T2V.json', 'UltraWeb-I2V.json'] + (
    ['UltraWeb-T2I-BF16.json', 'UltraWeb-Edit-BF16.json'] if INSTALL_IMAGE else []
)
missing_wfs = [name for name in expected_wfs if not (WORKFLOW_DIR / name).is_file()]
if missing_wfs:
    raise RuntimeError('工作流不完整，请先运行第 ③ 格。缺失：' + ', '.join(missing_wfs))

if 'server' in globals() and server is not None and server.poll() is None:
    print('🔄 关闭旧的 ComfyUI 进程并重新启动…', flush=True)
    stop_process(server, pid_file=COMFY_PID_FILE)
elif stop_pid_file(COMFY_PID_FILE, 'main.py'):
    print('🔄 已清理上一会话遗留的 ComfyUI 进程并重新启动…', flush=True)
check_port()

if ENABLE_MANAGER:
    mgr_cfg = UI / 'user' / '__manager' / 'config.ini'
    mgr_cfg.parent.mkdir(parents=True, exist_ok=True)
    if not mgr_cfg.exists():
        mgr_cfg.write_text('[default]\\nsecurity_level = normal-\\n', encoding='utf-8')

# 直接用 --output-directory 指向 Google Drive，不建软链接，避免 ComfyUI 报 outside output folder
output_root = UI / 'output'
if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        rel = (DRIVE_OUTPUT_DIR or 'H3_ultra_output').strip().strip('/') or 'H3_ultra_output'
        output_root = Path('/content/drive/MyDrive') / rel
    except Exception as exc:
        print('⚠️ 未能挂载 Google Drive（', exc, '）：产物将仅保存在 Colab 临时目录', output_root)
output_root.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT = output_root

effective_key = API_KEY.strip() or os.environ.get('H3_API_KEY', '').strip() or os.environ.get('H3_IMAGE_API_KEY', '').strip()
env = dict(
    os.environ,
    H3_COMFY_PORT=str(PORT),
    # 方案 A：OpenAI 生图 API 自动绑定官方全 BF16 独立底模 + 全 BF16 P-H3-Image 套件
    H3_IMAGE_UNET='minimax_h3_fl2va_pruned_bf16.safetensors',
    H3_IMAGE_LORA='p-h3-image_lora_bf16.safetensors',
    H3_IMAGE_CLIP='p-h3-image_text_encoder_bf16.safetensors',
    H3_IMAGE_VAE='p-h3-image_vae_bf16.safetensors',
    H3_IMAGE_PREFIX='image/UltraWeb-API',
    H3_IMAGE_FORCE_B64='1' if RETURN_B64 else '0',
    H3_ALLOW_PUBLIC_VIEW_OUTPUT='1' if ALLOW_PUBLIC_VIEW_OUTPUT else '0',
    H3_GPU_GUARD_ENABLED='1' if ENABLE_GPU_BUSY_QUEUE else '0',
    H3_GPU_UTIL_THRESHOLD=str(int(GPU_UTIL_THRESHOLD)),
    H3_GPU_GUARD_MAX_WAIT_SECONDS=str(int(GPU_WAIT_MAX_SECONDS)),
    H3_GPU_GUARD_UNLOAD_OLLAMA='1' if AUTO_UNLOAD_OLLAMA else '0',
    H3_GPU_GUARD_OLLAMA_URL='http://127.0.0.1:11434',
)
if effective_key:
    env['H3_API_KEY'] = effective_key
    env['H3_IMAGE_API_KEY'] = effective_key
else:
    env.pop('H3_API_KEY', None)
    env.pop('H3_IMAGE_API_KEY', None)

cmd = [
    sys.executable, '-u', 'main.py',
    '--listen', '127.0.0.1', '--port', str(PORT),
    '--output-directory', str(output_root),
    '--enable-cors-header',
    '--enable-compress-response-body',
] + (['--enable-manager'] if ENABLE_MANAGER else []) + profile_args(VRAM_PROFILE)

print(f'🚀 后台启动 ComfyUI（{VRAM_PROFILE} · 视频预设={VIDEO_PRESET}）| 日志：{LOG}', flush=True)
with LOG.open('w') as log_fh:
    server = subprocess.Popen(
        cmd, cwd=UI, env=env, stdout=log_fh, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
COMFY_PID_FILE.write_text(str(server.pid), encoding='utf-8')


def wait_comfy_ready(proc, check_image_node=False):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            COMFY_PID_FILE.unlink(missing_ok=True)
            tail = LOG.read_text(encoding='utf-8', errors='replace')[-3000:] if LOG.is_file() else ''
            print(tail)
            raise RuntimeError(f'ComfyUI 已退出 ({proc.returncode})，请查看 {LOG}')
        try:
            v_info = local_get_json(BASE + '/object_info/MiniMaxH3ImageToVideo', timeout=5)
            if 'MiniMaxH3ImageToVideo' in v_info:
                if not check_image_node:
                    return
                i_info = local_get_json(BASE + '/object_info/PH3ImageConditioning', timeout=5)
                if 'PH3ImageConditioning' in i_info:
                    return
        except (OSError, ValueError):
            pass
        time.sleep(2)
    tail = LOG.read_text(encoding='utf-8', errors='replace')[-3000:] if LOG.is_file() else ''
    print(tail)
    raise RuntimeError(f'H3 原生节点在 300 秒内未就绪，请查看 {LOG}')


wait_comfy_ready(server, check_image_node=INSTALL_IMAGE)
print(f'✅ ComfyUI 已就绪（PID {server.pid}）| 产物输出目录：{output_root}')
try:
    h = local_get_json(BASE + '/v1/h3-image/health', timeout=5)
    print(
        '🖼 OpenAI 全 BF16 生图 API 已挂载 | 权重就绪：', h.get('ready'),
        '| 🔐 全站公网认证：', '已开启' if h.get('site_auth_enabled') else '未开启（公网开放前建议设置 H3_API_KEY）',
        '| /view 公开放行：', h.get('allow_public_view_output'),
    )
    if INSTALL_IMAGE and not h.get('ready'):
        print('   ⚠️ 生图 API 尚缺权重：', ', '.join(h.get('missing') or []))
except Exception as exc:
    print('⚠️ 无法读取 /v1/h3-image/health，请检查日志：', exc)
""")

C5_ULTRA_WEB = code("""#@title ⑤ 打开 ComfyUI 界面（推荐：Colab 内置代理，全屏新标签页、免密码、网址不外流）
# 执行后点下方链接即可在新标签页打开 ComfyUI（显示 localhost 也直接点）。
# 浏览器需登录与本 Colab 相同的 Google 账号；已预装 colab_userdata_slash_fix，左侧 Workflows 可直接打开不会 404。
from google.colab import output as colab_output
colab_output.serve_kernel_port_as_window(PORT)
""")

C5B_ULTRA_WEB = code("""#@title ⑤-b（公网隧道 / DramaClaw 本机固定反代）启动 Cloudflare Tunnel
#@markdown **访问模式**：
#@markdown - `auto`（默认）：检测到 `CF_TUNNEL_TOKEN`（表单或 Colab Secret）则走固定域名 Named Tunnel，否则自动启动免域名临时 `trycloudflare.com`（适合搭配 `tools/local_proxy.py`）。
#@markdown - `named`（严格固定域名）：必须提供 `CF_TUNNEL_TOKEN` 与 `PUBLIC_HOSTNAME`，**绝不自动降级**到无鉴权临时链接。
#@markdown - `quick`（临时测试）：强制启动临时 `trycloudflare.com`（无 CF Access 保护，请务必配合 `H3_API_KEY`）。
ACCESS_MODE = "auto"  # @param ["auto", "named", "quick"]
PUBLIC_HOSTNAME = ""  # @param {type:"string"}
CF_TUNNEL_TOKEN = ""  # @param {type:"string"}

import platform


def normalize_hostname(hostname):
    h = (hostname or '').strip().lower()
    for prefix in ('https://', 'http://'):
        if h.startswith(prefix):
            h = h[len(prefix):]
    h = h.rstrip('/')
    label = r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?'
    if len(h) > 253 or not re.fullmatch(rf'(?:{label}\\.)+{label}', h):
        raise ValueError('请填写 Cloudflare 上已配置的 PUBLIC_HOSTNAME，例如 comfy.example.com（不含路径或端口）。')
    return h


def resolve_tunnel_settings(mode, hostname, form_token='', env_token=''):
    if mode not in ('auto', 'named', 'quick'):
        raise ValueError(f'未知访问模式: {mode}')
    token = (form_token or '').strip() or (env_token or '').strip()
    if mode == 'quick':
        return 'quick', '', ''
    if mode == 'named':
        if not token:
            raise RuntimeError('named 模式下必须提供 CF_TUNNEL_TOKEN（建议放在 Colab Secrets，不会自动降级到 quick）。')
        return 'named', f'https://{normalize_hostname(hostname)}', token
    # mode == 'auto'
    if token:
        named_url = f'https://{normalize_hostname(hostname)}' if (hostname or '').strip() else ''
        return 'named', named_url, token
    return 'quick', '', ''


def is_quick_rate_limited(log_text):
    lower = log_text.lower()
    return (
        'too many requests' in lower
        or 'status_code=429' in lower
        or '429 too many' in lower
        or 'error code: 1015' in lower
    )


def install_cloudflared():
    arch = {'x86_64': 'amd64', 'aarch64': 'arm64'}.get(platform.machine())
    if not arch:
        raise RuntimeError(f'不支持的 cloudflared 架构: {platform.machine()}')
    binary = ROOT / f'h3-ultra-web-cloudflared-{arch}'
    if not binary.is_file() or not os.access(binary, os.X_OK):
        release = f'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}'
        temp = binary.with_suffix('.part')
        try:
            subprocess.run(['curl', '-fsSL', '--retry', '2', '--max-time', '120',
                            '-o', str(temp), release], check=True)
            temp.chmod(0o755)
            subprocess.run([str(temp), '--version'], check=True, timeout=10)
            temp.replace(binary)
        finally:
            temp.unlink(missing_ok=True)
    return binary


def start_tunnel(binary, resolved_mode, token):
    cmd = [str(binary), 'tunnel', '--no-autoupdate']
    env = os.environ.copy()
    env.pop('TUNNEL_TOKEN', None)
    if resolved_mode == 'named':
        cmd += ['run']
        env['TUNNEL_TOKEN'] = token
    else:
        cmd += ['--url', BASE]
    with TUNNEL_LOG.open('w') as log_fh:
        return subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=log_fh,
            stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )


def wait_tunnel(tunnel, comfy_proc, resolved_mode, named_url):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        status = TUNNEL_LOG.read_text(encoding='utf-8', errors='replace') if TUNNEL_LOG.is_file() else ''
        if resolved_mode == 'quick' and is_quick_rate_limited(status):
            raise RuntimeError(f'Quick Tunnel 创建遭到限流，请改用 named 模式；日志：{TUNNEL_LOG}')
        if comfy_proc is not None and comfy_proc.poll() is not None:
            raise RuntimeError(f'ComfyUI 已退出 ({comfy_proc.returncode})，请查看 {LOG}')
        if tunnel.poll() is not None:
            raise RuntimeError(f'cloudflared 已退出 ({tunnel.returncode})，请查看 {TUNNEL_LOG}')
        if 'Registered tunnel connection' in status:
            if resolved_mode == 'named':
                return named_url
            match = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com\\b', status)
            if match:
                return match.group(0)
        time.sleep(2)
    raise RuntimeError(f'Cloudflare Tunnel 在 90 秒内未注册，请查看 {TUNNEL_LOG}')


_comfy_live = (
    ('server' in globals() and server is not None and server.poll() is None)
    or is_managed_pid_alive(COMFY_PID_FILE, 'main.py')
)
if not _comfy_live:
    raise RuntimeError('ComfyUI 尚未运行，请先执行第 ④ 格。')

_env_cf_token = os.environ.get('CF_TUNNEL_TOKEN', '').strip()
if not CF_TUNNEL_TOKEN.strip() and not _env_cf_token:
    try:
        from google.colab import userdata as _userdata
        _env_cf_token = (_userdata.get('CF_TUNNEL_TOKEN') or '').strip()
    except Exception:
        pass

resolved_mode, named_url, token = resolve_tunnel_settings(
    ACCESS_MODE, PUBLIC_HOSTNAME, form_token=CF_TUNNEL_TOKEN, env_token=_env_cf_token,
)
binary = install_cloudflared()
if 'tun' in globals() and tun is not None and tun.poll() is None:
    stop_process(tun, pid_file=TUNNEL_PID_FILE)
else:
    stop_pid_file(TUNNEL_PID_FILE, 'h3-ultra-web-cloudflared')

_has_api_key = bool(os.environ.get('H3_API_KEY') or str(globals().get('effective_key') or '').strip())
if resolved_mode == 'quick' and not _has_api_key:
    print('⚠️ 警告：当前为临时公网链接且未设置 H3_API_KEY，拿到链接的人都能使用你的 GPU！建议先在第 ④ 格或 Secrets 设置 H3_API_KEY。', flush=True)

tun = start_tunnel(binary, resolved_mode, token)
TUNNEL_PID_FILE.write_text(str(tun.pid), encoding='utf-8')
del token
try:
    TUNNEL_URL = wait_tunnel(tun, globals().get('server'), resolved_mode, named_url)
except Exception:
    stop_process(tun, pid_file=TUNNEL_PID_FILE)
    raise

if resolved_mode == 'named':
    print('✅ Cloudflare Named Tunnel 已注册（固定域名模式）')
    print('👉 固定域名：', TUNNEL_URL or '(已注册，请使用你在 Cloudflare Zero Trust 配置的固定域名)')
else:
    print('✅ Cloudflare Quick Tunnel 已注册')
    print('👉 本次临时隧道网址：', TUNNEL_URL)
    print('👉 本机固定反代一行热切换：')
    print(f'   python tools/local_proxy.py set {TUNNEL_URL}')
    print('👉 DramaClaw 永久固定填写的 Base URL（通过本机反代）：http://host.docker.internal:8189')
if _has_api_key:
    print('ℹ️ 已开启全站 H3_API_KEY：外部浏览器请勿直连此隧道网址（会返回 401）；请用第 ⑤ 格 Colab 代理或通过本机反代 http://127.0.0.1:8189 访问。')

if TUNNEL_URL and TUNNEL_URL.startswith('https://') and 'OUTPUT_ROOT' in globals():
    try:
        (Path(OUTPUT_ROOT) / 'current_url.txt').write_text(TUNNEL_URL + '\\n', encoding='utf-8')
        print('📝 已记录最新网址至：', Path(OUTPUT_ROOT) / 'current_url.txt')
    except Exception:
        pass

try:
    h = local_get_json(BASE + '/v1/h3-image/health', timeout=5)
    print(
        '🖼 生图全 BF16 权重：', '✅ 已就绪' if h.get('ready') else '⏳ 尚缺权重',
        '| 🔐 全站公网认证：', '✅ 已开启' if h.get('site_auth_enabled') else '⚠️ 未开启（建议设置 H3_API_KEY）',
    )
except Exception:
    pass
""")

C6_ULTRA_WEB = code("""#@title ⑥（选用）定时监控：每 60 秒原地刷新 GPU、队列、OpenAI 生图 API 状态与日志
#@markdown 默认不停止，每分钟原地刷新一次状态（有助维持 Jupyter Kernel 活跃，减少闲置断线）。
#@markdown ⚠️ 监控期间会持续占用 Kernel；如需重跑上方单元格，点本格左侧 ⏹ 停止即可（不会关闭后台 ComfyUI 与隧道）。
INTERVAL_SECONDS = 60  # @param {type:"integer"}
#@markdown 最长运行分钟数：`0` 表示默认不停止；填正整数（如 `360`）可在时间到时自动停止监控。
MAX_MINUTES = 0  # @param {type:"integer"}
CLEAR_OUTPUT = True  # @param {type:"boolean"}

import itertools, json, os, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen

try:
    from IPython.display import clear_output
except Exception:
    clear_output = None

_log = globals().get('LOG', Path('/content/h3-ultra-web.log'))
_base = globals().get('BASE', 'http://127.0.0.1:8188')
_vram_profile = globals().get('VRAM_PROFILE', 'unknown')
_video_preset = globals().get('VIDEO_PRESET', 'unknown')
_get_json = globals().get('local_get_json')
if _get_json is None:
    def _get_json(url, timeout=5):
        key = os.environ.get('H3_API_KEY', '').strip() or os.environ.get('H3_IMAGE_API_KEY', '').strip()
        hdrs = {'Authorization': f'Bearer {key}', 'X-API-Key': key} if key else {}
        with urlopen(Request(url, headers=hdrs), timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8', errors='ignore'))

_interval = max(5, int(INTERVAL_SECONDS))
_max_min = max(0, int(MAX_MINUTES))
_start = time.monotonic()
_log_keys = (
    'error', 'Error', 'Traceback', 'int8', 'bf16', 'quant', 'fallback',
    'out of memory', 'loaded', 'Prompt executed', 'h3_openai_image_api',
)


def _proc_status(var_name, pid_file_path, expected_substr):
    proc = globals().get(var_name)
    if proc is not None:
        rc = proc.poll()
        return f'✅ 运行中 (PID {proc.pid})' if rc is None else f'❌ 已退出 (code={rc})'
    pf = Path(pid_file_path)
    if pf.is_file():
        try:
            pid = int(pf.read_text(encoding='utf-8').strip())
            cm = Path(f'/proc/{pid}/cmdline')
            if cm.is_file() and expected_substr in cm.read_bytes().replace(b'\\x00', b' ').decode('utf-8', errors='ignore'):
                return f'✅ 运行中 (PID {pid}，来自上一会话)'
        except Exception:
            pass
    return '未由此笔记本启动'


def _render_once(tick):
    elapsed_min = (time.monotonic() - _start) / 60.0
    now_str = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    limit_str = '默认不停止' if _max_min == 0 else f'上限 {_max_min} 分钟'
    if CLEAR_OUTPUT and clear_output is not None:
        clear_output(wait=True)
    print(f'=== ⏱ H3 Ultra Web 定时监控｜第 {tick} 次刷新｜{now_str} ===')
    print(f'已运行：{elapsed_min:.1f} 分钟 | 间隔：{_interval} 秒 | 模式：{limit_str} | 预设：{_video_preset} | 显存策略：{_vram_profile}')
    print(
        f"后台进程：ComfyUI = {_proc_status('server', '/content/h3-ultra-web-comfy.pid', 'main.py')} "
        f"| Cloudflare 隧道 = {_proc_status('tun', '/content/h3-ultra-web-tunnel.pid', 'h3-ultra-web-cloudflared')}"
    )
    if globals().get('TUNNEL_URL'):
        print('当前公网地址：', globals().get('TUNNEL_URL'))
    try:
        q = _get_json(_base + '/queue', timeout=3)
        print(f"ComfyUI 队列：执行中 {len(q.get('queue_running') or [])} | 等待中 {len(q.get('queue_pending') or [])}")
    except Exception:
        pass
    print()
    print('=== GPU 状态（nvidia-smi）===')
    try:
        gpu = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=15)
        print((gpu.stdout or gpu.stderr).strip())
    except Exception as exc:
        print('nvidia-smi 执行失败：', exc)
    print()
    try:
        h = _get_json(_base + '/v1/h3-image/health', timeout=5)
        print('=== OpenAI 全 BF16 生图 API 健康检查 ===')
        print(json.dumps(h, ensure_ascii=False, indent=2))
    except Exception as exc:
        print('=== OpenAI 生图 API 未响应 ===', exc)
    print()
    print('=== ComfyUI 关键日志 ===')
    if _log.is_file():
        with _log.open('rb') as _fh:
            _fh.seek(0, os.SEEK_END)
            _fh.seek(max(0, _fh.tell() - 512 * 1024))
            log_text = _fh.read().decode('utf-8', errors='ignore')
        lines = log_text.splitlines()
        matched = [line for line in lines if any(k in line for k in _log_keys)]
        if matched:
            print('\\n'.join(matched)[-4000:])
        else:
            print('\\n'.join(lines[-20:])[-2000:] or '（尚无日志）')
    else:
        print(f'（尚未找到 {_log}，请先运行第 ④ 格）')


try:
    for _tick in itertools.count(1):
        _t0 = time.monotonic()
        _render_once(_tick)
        _now = time.monotonic()
        if _max_min > 0 and (_now - _start) >= _max_min * 60:
            print(f'\\n⏱ 已达设定上限（{_max_min} 分钟），自动结束监控（ComfyUI 与隧道仍在后台运行）。', flush=True)
            break
        _sleep_s = max(1.0, _interval - (_now - _t0))
        if _max_min > 0:
            _sleep_s = min(_sleep_s, _max_min * 60 - (_now - _start))
        print(f'\\n下次刷新：约 {int(round(_sleep_s))} 秒后（按 ⏹ 可随时停止监控，不会关闭 ComfyUI 与隧道）', flush=True)
        time.sleep(_sleep_s)
except KeyboardInterrupt:
    print('\\n⏹ 已停止定时监控（ComfyUI 与 Cloudflare 隧道仍在后台运行）。', flush=True)
""")

C7_ULTRA_WEB = code("""#@title ⑦ 诊断日志 / 手动停止后台 ComfyUI 与隧道
#@markdown 勾选 `STOP_SERVICES` 后运行本格会优雅停止后台 ComfyUI 与 Cloudflare Tunnel 进程组（即使 Kernel 重启过也可通过 PID 文件安全清理；彻底停表请在 Colab 菜单点击「代码执行程序 → 断开连接并删除运行时」）。
STOP_SERVICES = False  # @param {type:"boolean"}
LOG_LINES = 40  # @param {type:"integer"}

import json, os, signal, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen

_log = globals().get('LOG', Path('/content/h3-ultra-web.log'))
_tlog = globals().get('TUNNEL_LOG', Path('/content/h3-ultra-web-cloudflared.log'))
_comfy_pid_file = globals().get('COMFY_PID_FILE', Path('/content/h3-ultra-web-comfy.pid'))
_tun_pid_file = globals().get('TUNNEL_PID_FILE', Path('/content/h3-ultra-web-tunnel.pid'))
_base = globals().get('BASE', 'http://127.0.0.1:8188')
_get_json = globals().get('local_get_json')
if _get_json is None:
    def _get_json(url, timeout=5):
        key = os.environ.get('H3_API_KEY', '').strip() or os.environ.get('H3_IMAGE_API_KEY', '').strip()
        hdrs = {'Authorization': f'Bearer {key}', 'X-API-Key': key} if key else {}
        with urlopen(Request(url, headers=hdrs), timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8', errors='ignore'))


def _fallback_stop_pid_file(pid_file, expected_substr):
    fn = globals().get('stop_pid_file')
    if fn is not None:
        return fn(pid_file, expected_substr)
    p = Path(pid_file)
    if not p.is_file():
        return False
    try:
        pid = int(p.read_text(encoding='utf-8').strip())
    except Exception:
        p.unlink(missing_ok=True)
        return False
    cm = Path(f'/proc/{pid}/cmdline')
    if pid <= 1 or not cm.is_file():
        p.unlink(missing_ok=True)
        return False
    if expected_substr not in cm.read_bytes().replace(b'\\x00', b' ').decode('utf-8', errors='ignore'):
        p.unlink(missing_ok=True)
        return False
    for sig, wait_s in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 3.0)):
        try:
            os.killpg(os.getpgid(pid), sig) if hasattr(os, 'killpg') else os.kill(pid, sig)
        except OSError:
            try:
                os.kill(pid, sig)
            except OSError:
                break
        dl = time.monotonic() + wait_s
        while time.monotonic() < dl:
            if not Path(f'/proc/{pid}').exists():
                p.unlink(missing_ok=True)
                return True
            time.sleep(0.3)
    p.unlink(missing_ok=True)
    return True


if STOP_SERVICES:
    if 'tun' in globals() and tun is not None and 'stop_process' in globals():
        stop_process(tun, pid_file=_tun_pid_file)
        print('🛑 已停止 Cloudflare Tunnel')
    elif _fallback_stop_pid_file(_tun_pid_file, 'h3-ultra-web-cloudflared'):
        print('🛑 已按 PID 文件停止遗留 Cloudflare Tunnel')
    if 'server' in globals() and server is not None and 'stop_process' in globals():
        stop_process(server, pid_file=_comfy_pid_file)
        print('🛑 已停止 ComfyUI')
    elif _fallback_stop_pid_file(_comfy_pid_file, 'main.py'):
        print('🛑 已按 PID 文件停止遗留 ComfyUI')
    print('✅ 后台服务已停止。若不再使用 GPU，请务必在 Colab 菜单「断开连接并删除运行时」彻底停表！\\n')

print('=== GPU 状态 ===')
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
try:
    h = _get_json(_base + '/v1/h3-image/health', timeout=5)
    print('=== OpenAI 全 BF16 生图 API 健康检查 ===')
    print(json.dumps(h, ensure_ascii=False, indent=2))
except Exception as exc:
    print('=== OpenAI 生图 API 未响应 ===', exc)

_keys = ('error', 'Error', 'Traceback', 'int8', 'bf16', 'quant', 'fallback', 'out of memory', 'loaded', 'Prompt executed', 'h3_openai_image_api')
if _log.is_file():
    _lines = _log.read_text(encoding='utf-8', errors='replace').splitlines()
    _matched = [line for line in _lines if any(k in line for k in _keys)]
    print(f'\\n=== ComfyUI 关键日志（共 {len(_lines)} 行）===')
    print('\\n'.join(_matched[-int(LOG_LINES):])[-4000:] or '\\n'.join(_lines[-int(LOG_LINES):])[-4000:])
else:
    print(f'\\n（未找到 {_log}）')

if _tlog.is_file():
    _tlines = _tlog.read_text(encoding='utf-8', errors='replace').splitlines()
    print(f'\\n=== Cloudflare Tunnel 日志（最后 {int(LOG_LINES)} 行）===')
    print('\\n'.join(_tlines[-int(LOG_LINES):])[-2000:])
""")

# ---------------------------------------------------------------- A100 80G / G4 96G 二合一工作站（满血 LLM API + MiniMax-H3 Ultra 全 BF16）
HEAD_DUAL_80G = md("""# A100 80G / G4 96G 满血二合一工作站｜去审查逆向/Code LLM API ＋ MiniMax-H3 Ultra 全 BF16

在一台 **Google Colab A100 80GB（Google AI Ultra）** 或 **G4 96GB / H100 80GB** 上同时部署两套满血服务（**按方案 1：GPU 利用率检查排队 + 双向显存接力，零降质、零 OOM、只扣一份算力！**）：

1. **MiniMax-H3 Ultra 全 BF16 视频＋生图（端口 `8188` → 本机固定反代 `8189`）**
   - 官方全 BF16 主模型 + INT8 文本编码器 + FP16 Video VAE + 8 步 Turbo LoRA + 方案 A 全 BF16 生图/多图编辑 API。
   - **内置 GPU 利用率排队守卫（默认开启）**：提交视频/生图任务（`/prompt`、`/v1/images/*`）前自动检测 `nvidia-smi` 利用率；高于阈值（默认 `25%`，即 LLM 正在推理）就自动排队等待；空闲后自动向 Ollama 发 `keep_alive=0` 释放 LLM 显存，把完整 **80 GiB** 交给 H3 Ultra BF16！
2. **满血去审查逆向 / Code LLM API（端口 `11435` → 本机固定反代 `8191`）**
   - 下拉直接提供 **Gemma 4 31B（Q4 轻量 & Q8_0 近无损双选）**、**Kimi-Dev 72B**、**DeepSeek-R1 Llama 70B**、**Llama 3.3 70B**、**Qwen3-Coder-Next 80B**、**Devstral 24B Q8_0**、**GPT-OSS 120B** 等全部 80G+ 去审查旗舰。
   - 全系 **不人为限死并发（自动按显存解锁多并发 / llama.cpp 4 槽共享池）+ 128K~256K 原生满血上下文 + 无上限单轮输出（`num_predict=-1`）+ 反向 ComfyUI `/free` 显存接力**（在 H3 跑完后，下一次 OpenCode 提问前会自动等 H3 队列清空并释放 ComfyUI 缓存显存，确保 LLM 100% 满速驻留显存！）。

| 步骤 | 做什么 | 说明 |
|---|---|---|
| ① 验卡＋装 ComfyUI | 强制校验 ≥ 70 GiB 显存、驱动 ≥ 580，安装固定版 ComfyUI + GPU 排队守卫扩展 | 兼容 A100-80GB / G4-96GB / H100-80GB |
| ② 下载 H3 Ultra 权重 | 视频 ~70 GiB + 方案 A 生图 ~15.5 GiB（共 ~85.5 GiB） | 若暂时只想跑 LLM，可跳过 ②③④⑤ 直接跑 ⑥ |
| ③ 生成 H3 工作流 | 自动生成 4 套官方 BF16 工作流 | — |
| ④ 启动 ComfyUI（含排队守卫） | 默认开启 `ENABLE_GPU_BUSY_QUEUE=True`（阈值 `25%` + 自动卸载 Ollama） | 监听 `127.0.0.1:8188` |
| ⑤ / ⑤-b 开界面与 H3 隧道 | 打印本机 `8189` 反代热切换命令 | 供 DramaClaw / 浏览器接入 |
| ⑥ 一键部署 80G 满血 LLM ＋ 隧道 | 选预设（含 Gemma 4 Q4/Q8 及 70B/72B/80B/120B 旗舰），自动绑定 ComfyUI 反向显存接力并打印本机 `8191` 热切换命令 | 监听 `127.0.0.1:11435`，与 8188 互不冲突 |
| ⑦ 双向联合自检 | 验证 LLM 401 鉴权 + 流式测速，以及 H3 `/v1/h3-image/health` 中的 `gpu_guard` 配置 | — |
| ⑧ 统一 60 秒定时监控 | 同时监控 H3 + LLM 双服务进程、双隧道地址、GPU 显存与排队状态（默认关闭 LLM 保活以防抢占 H3） | — |
| ⑨ 一键手动释放显存 / 停服 | 支持一键卸载 LLM 或释放 ComfyUI 显存，或全部停止后台服务 | 彻底停表需在 Colab 菜单断开并删除运行时 |""")

C4_DUAL_H3 = dict(
    C4_ULTRA_WEB,
    source=C4_ULTRA_WEB['source'].replace(
        'ENABLE_GPU_BUSY_QUEUE = False  # @param {type:"boolean"}',
        'ENABLE_GPU_BUSY_QUEUE = True  # @param {type:"boolean"}',
    ),
)

C6_DUAL_LLM = code(
    "#@title ⑥ 一键部署 A100 80G / G4 96G 满血去审查 LLM API（自动绑定 H3 双向显存接力）＋ 公网隧道\n"
    "LLM_PRESETS_SRC = " + repr(llm_presets_src) + "\n"
    "LLM_CHECK_GPU_SRC = " + repr(llm_check_gpu_src) + "\n"
    "LLM_REMOTE_DEPLOY_SRC = " + repr(llm_remote_deploy_src) + "\n"
    "#@markdown **选择 A100 80G / G4 96G 满血预设（含 Gemma 4 Q4/Q8 双选 + 70B/72B/80B/120B 去审查逆向/Code 旗舰）**：\n"
    f"PRESET = {json.dumps(_llm_80g_preset_default, ensure_ascii=False)}  #@param {_llm_80g_preset_param_json}\n"
    """#@markdown 🔐 **LLM API 鉴权 Key**：留空优先读 Colab Secret `LLM_API_KEY`，仍空则自动生成随机 `sk-colab-...`。
LLM_API_KEY_FORM = ""  #@param {type:"string"}
#@markdown **Ollama 空闲保活时间（方案 1 推荐 `5m` 或 `10m`）**：空闲超时自动释放显存给 H3；期间 H3 发起生成时也会主动触发卸载无需等待。
OLLAMA_KEEP_ALIVE = "10m"  #@param ["2m", "5m", "10m", "30m", "60m"]
#@markdown **启用 H3 反向显存接力（推荐开启）**：H3 跑完后下次调用 OpenCode 时，自动等待 H3 队列空闲并释放 ComfyUI 缓存显存，确保 LLM 100% 驻留显存。
ENABLE_COMFY_HANDOFF = True  #@param {type:"boolean"}
#@markdown **部署后立即预热到显存**：若你准备先用 OpenCode 建议勾选；若准备马上先用 H3 跑视频可取消勾选节省加载时间。
PREWARM_LLM = True  #@param {type:"boolean"}
#@markdown **选用：LLM 专用 Cloudflare Named Tunnel Token**（留空自动开独立临时 `trycloudflare.com`；不要与 H3 共用同一个 Tunnel Token）。
LLM_CF_TUNNEL_TOKEN = ""  #@param {type:"string"}
LLM_FIXED_PUBLIC_URL = ""  #@param {type:"string"}
LLM_LOCAL_PROXY_PORT = 8191  #@param {type:"integer"}
USE_DRIVE_CACHE = False  #@param {type:"boolean"}
#@markdown ---
#@markdown **高级覆盖（留默认即按满血预设）**：
OVERRIDE_ENGINE = ""  #@param ["", "ollama", "vllm", "llamacpp"]
OVERRIDE_MODEL = ""  #@param {type:"string"}
OVERRIDE_CTX = 0  #@param {type:"integer"}
OVERRIDE_TEMPERATURE = -1.0  #@param {type:"number"}

import importlib, json, os, re, secrets, subprocess, sys, time
from pathlib import Path

WORK_DIR = Path('/content/colab_llm')
WORK_DIR.mkdir(parents=True, exist_ok=True)
(WORK_DIR / 'presets.py').write_text(LLM_PRESETS_SRC, encoding='utf-8')
(WORK_DIR / 'check_gpu.py').write_text(LLM_CHECK_GPU_SRC, encoding='utf-8')
(WORK_DIR / 'remote_deploy.py').write_text(LLM_REMOTE_DEPLOY_SRC, encoding='utf-8')

if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))
import presets as _llm_presets
import check_gpu as _llm_check_gpu
_llm_presets = importlib.reload(_llm_presets)
_llm_check_gpu = importlib.reload(_llm_check_gpu)

preset_key = PRESET.split('|', 1)[0].strip()
cfg = _llm_presets.get_preset(preset_key)
tier_info = _llm_presets.GPU_TIERS[cfg['gpu']]
engine = OVERRIDE_ENGINE.strip().lower() or cfg['engine']
model = OVERRIDE_MODEL.strip() or cfg['model']
alias = cfg.get('alias') or preset_key
if OVERRIDE_MODEL.strip() and engine != 'ollama':
    alias = OVERRIDE_MODEL.strip()
num_ctx = int(OVERRIDE_CTX) if int(OVERRIDE_CTX) > 0 else int(cfg['num_ctx'])
num_parallel = int(cfg.get('num_parallel', 0))
num_batch = cfg.get('num_batch')
ubatch_size = cfg.get('ubatch_size')
kv_cache_type = str(cfg.get('kv_cache_type') or 'q8_0')
temperature = float(OVERRIDE_TEMPERATURE) if float(OVERRIDE_TEMPERATURE) >= 0 else float(cfg['temperature'])
top_p = cfg.get('top_p')
top_k = cfg.get('top_k')
min_p = cfg.get('min_p')
repeat_penalty = cfg.get('repeat_penalty')

print('=== 📋 当前所选 80G 满血 LLM 预设 ===')
print(f"  预设名      : {preset_key} (适用场景：{'+'.join(cfg['scenarios'])})")
print(f"  引擎 / 模型 : {engine} / {model} (对外模型名：{alias})")
batch_info = f"batch={num_batch}" + (f"/ub={ubatch_size}" if ubatch_size else "")
par_str = str(num_parallel) if num_parallel > 0 else ('4(共享池)' if engine == 'llamacpp' else 'auto(不限制)')
print(f"  上下文/性能 : ctx={num_ctx} | 并发={par_str} | {batch_info} | KV={kv_cache_type} | 保活={OLLAMA_KEEP_ALIVE}")
print(f"  采样参数    : temp={temperature} | top_p={top_p} | repeat_penalty={repeat_penalty}")
print(f"  定位说明    : {cfg['description']}")
if engine == 'llamacpp':
    print('  ⚠️ 提示：该预设使用 llama.cpp（分片 GGUF），运行期间会常驻显存，跑 H3 视频前请在 ⑨ 勾选 STOP_LLM 释放显存。')
print()

# 二合一模式下只强校验显存与非 T4，允许 A100-80G / G4-96G / H100-80G 互跑 80G+ 预设
probe = _llm_check_gpu.probe_gpu_and_system('/content')
gpu_res = _llm_check_gpu.evaluate_gpu(
    probe,
    expect_gpu=None,
    min_vram_gb=float(cfg.get('min_vram_gb', 38.0)),
    min_cc=8.0,
    min_disk_gb=float(cfg.get('min_disk_gb', 30.0)),
    allow_t4=False,
    strict_disk=False,
)
print(_llm_check_gpu.format_report(gpu_res))
if not gpu_res['ok']:
    raise RuntimeError('显存/显卡校验未通过：' + '; '.join(gpu_res.get('reasons') or []))

for _sec_name in ('LLM_API_KEY', 'HF_TOKEN'):
    try:
        from google.colab import userdata
        _val = (userdata.get(_sec_name) or '').strip()
        if _val:
            os.environ[_sec_name] = _val
    except Exception:
        pass

if USE_DRIVE_CACHE and not Path('/content/drive/MyDrive').is_dir():
    try:
        from google.colab import drive
        drive.mount('/content/drive')
    except Exception as _e:
        print('⚠️ 挂载 Drive 失败，改用本地磁盘：', _e)

LLM_EFFECTIVE_KEY = (
    LLM_API_KEY_FORM.strip()
    or os.environ.get('LLM_API_KEY', '').strip()
    or str(globals().get('LLM_EFFECTIVE_KEY') or '').strip()
    or f'sk-colab-{secrets.token_hex(16)}'
)

LLM_DEPLOY_CFG = {
    'preset': preset_key,
    'engine': engine,
    'model': model,
    'alias': alias,
    'ctx': num_ctx,
    'num_parallel': num_parallel,
    'num_batch': num_batch,
    'ubatch_size': ubatch_size,
    'kv_cache_type': kv_cache_type,
    'temperature': temperature,
    'top_p': top_p,
    'top_k': top_k,
    'min_p': min_p,
    'repeat_penalty': repeat_penalty,
    'keep_alive': OLLAMA_KEEP_ALIVE,
    'skip_warmup': not bool(PREWARM_LLM),
    'comfy_handoff_url': 'http://127.0.0.1:8188' if ENABLE_COMFY_HANDOFF else '',
    'gpu_memory_utilization': 0.90,
    'tool_call_parser': cfg.get('tool_call_parser', ''),
    'quantization': cfg.get('quantization', ''),
    'api_key': LLM_EFFECTIVE_KEY,
    'hf_token': os.environ.get('HF_TOKEN', '').strip(),
    'cf_tunnel_token': LLM_CF_TUNNEL_TOKEN.strip(),
    'drive_cache': bool(USE_DRIVE_CACHE),
    'expect_gpu': '',
    'min_vram_gb': float(cfg.get('min_vram_gb', 38.0)),
    'min_cc': 8.0,
    'min_disk_gb': float(cfg.get('min_disk_gb', 30.0)),
    'allow_t4': False,
    'strict_disk': False,
    'ready_timeout': 1800,
}
CFG_PATH = WORK_DIR / 'deploy_config.json'
STATE_PATH = WORK_DIR / 'state.json'
DEPLOY_LOG = WORK_DIR / 'deploy.log'
CFG_PATH.write_text(json.dumps(LLM_DEPLOY_CFG, ensure_ascii=False, indent=2), encoding='utf-8')

# 如果 ComfyUI 正在缓存模型且开启了预热，先温和释放一下 ComfyUI 显存再预热 LLM
if PREWARM_LLM and ENABLE_COMFY_HANDOFF:
    try:
        import urllib.request as _ur
        _req = _ur.Request(
            'http://127.0.0.1:8188/free',
            data=json.dumps({'unload_models': True, 'free_memory': True}).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        _ur.urlopen(_req, timeout=5).read()
    except Exception:
        pass

kick = subprocess.run(
    [sys.executable, str(WORK_DIR / 'remote_deploy.py'), '--config', str(CFG_PATH), '--background'],
    text=True, capture_output=True,
)
if kick.stdout.strip():
    print(kick.stdout.strip(), flush=True)
if kick.stderr.strip():
    print(kick.stderr.strip(), flush=True)
if kick.returncode != 0:
    raise RuntimeError(f'启动 LLM 部署失败 (exit {kick.returncode})')

_ansi_re = re.compile(r'\\x1b\\[[0-9;?]*[A-Za-z]')
_printed = 0
_last_stage = ''
_t0 = time.monotonic()
_state = {}
while time.monotonic() - _t0 < 2400:
    time.sleep(2)
    if DEPLOY_LOG.is_file():
        lines = DEPLOY_LOG.read_text(encoding='utf-8', errors='replace').splitlines()
        if len(lines) > _printed:
            for ln in lines[_printed:]:
                clean = _ansi_re.sub('', ln).replace('\\r', '').strip()
                if clean:
                    print('  ', clean, flush=True)
            _printed = len(lines)
    if not STATE_PATH.is_file():
        continue
    try:
        _state = json.loads(STATE_PATH.read_text(encoding='utf-8'))
    except Exception:
        continue
    st_val = str(_state.get('status') or '')
    stage = str(_state.get('stage') or '')
    if stage and stage != _last_stage:
        print(f"[{(time.monotonic() - _t0)/60.0:4.1f} 分] 阶段：{stage} ({st_val})", flush=True)
        _last_stage = stage
    if st_val == 'ready':
        break
    if st_val == 'failed':
        raise RuntimeError('LLM 部署失败：' + str(_state.get('error') or '请运行 ⑨ 查看日志'))
else:
    raise TimeoutError('LLM 部署超时，请运行 ⑨ 查看日志')

raw_pub = str(_state.get('public_url') or '')
LLM_PUBLIC_URL = (LLM_FIXED_PUBLIC_URL.strip().rstrip('/') if (LLM_FIXED_PUBLIC_URL.strip() and not raw_pub.startswith('https://')) else raw_pub.rstrip('/'))
LLM_OPENAI_BASE = f'{LLM_PUBLIC_URL}/v1' if LLM_PUBLIC_URL.startswith('https://') else LLM_PUBLIC_URL
LLM_SERVED_MODEL = str(_state.get('served_model') or alias)
LLM_LOCAL_PORT = int(_state.get('local_port') or 11435)

print('\\n' + '=' * 74)
print('🎉 A100 80G 二合一工作站 — LLM OpenAI API 已就绪！')
print(f'  OpenAI Base URL : {LLM_OPENAI_BASE}')
print(f'  Model Name      : {LLM_SERVED_MODEL} (上下文 {num_ctx} | 并发={par_str} | num_predict=-1)')
print(f'  API Key         : {LLM_EFFECTIVE_KEY}')
print(f'  双向显存接力    : {"✅ 已开启 (LLM ↔ ComfyUI :8188)" if ENABLE_COMFY_HANDOFF else "未开启"}')
if LLM_PUBLIC_URL.startswith('https://'):
    print('-' * 74)
    print(f'🔗 本机固定反代（:{int(LLM_LOCAL_PROXY_PORT)}）一行热切换（OpenCode 永远固定 http://127.0.0.1:{int(LLM_LOCAL_PROXY_PORT)}/v1）：')
    print(
        f'   python tools/local_proxy.py set {LLM_PUBLIC_URL} '
        f'--port {int(LLM_LOCAL_PROXY_PORT)} --config tools/.local_proxy_llm.json --api-key "{LLM_EFFECTIVE_KEY}"'
    )
print('=' * 74)
"""
)

C7_DUAL_TEST = code("""#@title ⑦ 双向联合自检（LLM 鉴权＋流式测速 ＋ H3 GPU 排队守卫状态）
TEST_PROMPT = "用两句话自我介绍，并说明当前模型最适合逆向还是代码开发。"  #@param {type:"string"}
TEST_PUBLIC_TUNNEL = True  #@param {type:"boolean"}
MAX_TOKENS = 1024  #@param {type:"integer"}

import json, os, time, urllib.error, urllib.request
from pathlib import Path

# 1. 检查 H3 Ultra Web + GPU Guard 状态
print('=== 1) MiniMax-H3 Ultra Web 健康与 GPU 排队守卫 ===')
try:
    h3_key = os.environ.get('H3_API_KEY', '').strip() or os.environ.get('H3_IMAGE_API_KEY', '').strip()
    h3_hdrs = {'Authorization': f'Bearer {h3_key}', 'X-API-Key': h3_key} if h3_key else {}
    with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8188/v1/h3-image/health', headers=h3_hdrs), timeout=5) as r:
        h3 = json.loads(r.read().decode('utf-8', errors='replace'))
    print('  H3 生图/视频引擎 : ✅ 在线 | 权重就绪:', h3.get('ready'), '| 鉴权:', h3.get('site_auth_enabled'))
    print('  GPU 排队守卫     :', json.dumps(h3.get('gpu_guard') or {}, ensure_ascii=False))
except Exception as exc:
    print('  H3 尚未启动（如果只用 LLM 可忽略）：', exc)

# 2. 检查 LLM API + 流式测速
print('\\n=== 2) LLM OpenAI API 连通性与流式测速 ===')
WORK_DIR = Path('/content/colab_llm')
_cfg = json.loads((WORK_DIR / 'deploy_config.json').read_text(encoding='utf-8'))
_st = json.loads((WORK_DIR / 'state.json').read_text(encoding='utf-8'))
api_key = str(globals().get('LLM_EFFECTIVE_KEY') or _cfg.get('api_key') or '')
local_port = int(globals().get('LLM_LOCAL_PORT') or _st.get('local_port') or 11435)
served_model = str(globals().get('LLM_SERVED_MODEL') or _st.get('served_model') or _cfg.get('alias') or _cfg['model'])
public_url = str(globals().get('LLM_PUBLIC_URL') or _st.get('public_url') or '').rstrip('/')
local_base = f'http://127.0.0.1:{local_port}/v1'

def _req(url, *, headers=None, timeout=20):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as resp:
            return resp.status, resp.read().decode('utf-8', errors='replace')
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode('utf-8', errors='replace')

auth_hdrs = {'Authorization': f'Bearer {api_key}'} if api_key else {}
if api_key:
    c0, _ = _req(f'{local_base}/models', timeout=10)
    print(f'  鉴权拦截（无 Key）: HTTP {c0}', '✅' if c0 == 401 else '⚠️')
c1, b1 = _req(f'{local_base}/models', headers=auth_hdrs, timeout=15)
print(f'  本地 /v1/models   : HTTP {c1}', '✅' if c1 == 200 else f'❌ {b1[:200]}')

target_base = f'{public_url}/v1' if (TEST_PUBLIC_TUNNEL and public_url.startswith('https://')) else local_base
print(f'  流式实测 -> {target_base}/chat/completions (model={served_model})')
print('--- 输出 ---')
req = urllib.request.Request(
    f'{target_base}/chat/completions',
    data=json.dumps({
        'model': served_model,
        'messages': [{'role': 'user', 'content': TEST_PROMPT}],
        'max_tokens': int(MAX_TOKENS),
        'stream': True,
    }, ensure_ascii=False).encode('utf-8'),
    headers={**auth_hdrs, 'Content-Type': 'application/json'},
    method='POST',
)
t0 = time.monotonic()
ttft = None
chunks = 0
in_think = False
with urllib.request.urlopen(req, timeout=180) as resp:
    for raw_line in resp:
        line = raw_line.decode('utf-8', errors='replace').strip()
        if not line.startswith('data:'):
            continue
        ds = line[5:].strip()
        if ds == '[DONE]':
            break
        try:
            delta = ((json.loads(ds).get('choices') or [{}])[0].get('delta') or {})
            tp = delta.get('reasoning') or delta.get('reasoning_content') or ''
            cp = delta.get('content') or ''
            if tp:
                if ttft is None: ttft = time.monotonic() - t0
                if not in_think: print('[思考] ', end='', flush=True); in_think = True
                chunks += 1; print(tp, end='', flush=True)
            if cp:
                if ttft is None: ttft = time.monotonic() - t0
                if in_think: print('\\n[正文] ', end='', flush=True); in_think = False
                chunks += 1; print(cp, end='', flush=True)
        except Exception:
            pass
tot = time.monotonic() - t0
tps = chunks / max(0.01, tot - (ttft or tot)) if chunks else 0.0
print(f'\\n--- 首字 {ttft if ttft is not None else tot:.2f}s | 总耗时 {tot:.2f}s | {chunks} 分片 (~{tps:.1f} tok/s) ✅ ---')
""")

C8_DUAL_WATCH = code("""#@title ⑧ 统一 60 秒定时监控（双服务状态 + GPU 利用率/显存 + 排队守卫 + 无损保活）
#@markdown 默认关闭 `KEEP_LLM_WARM`（以免跑 H3 视频时每分钟把 LLM 顶回显存）；纯用 LLM 时可勾选开启，采用 **Ollama 空载续期 ＋ 子进程 CUDA 脉冲（绝不冲毁 KV 缓存）**，检测到 GPU ≥ 15% 或 ComfyUI 有任务会自动跳过。
INTERVAL_SECONDS = 60  #@param {type:"integer"}
MAX_MINUTES = 0  #@param {type:"integer"}
KEEP_LLM_WARM = False  #@param {type:"boolean"}
CLEAR_OUTPUT = True  #@param {type:"boolean"}

import itertools, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
try:
    from IPython.display import clear_output
except Exception:
    clear_output = None

WORK_DIR = Path('/content/colab_llm')
_interval = max(5, int(INTERVAL_SECONDS))
_max_min = max(0, int(MAX_MINUTES))
_start = time.monotonic()

def _pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def _render_once(tick):
    if CLEAR_OUTPUT and clear_output is not None:
        clear_output(wait=True)
    elapsed = (time.monotonic() - _start) / 60.0
    print(f"=== ⏱ A100 80G 二合一监控｜第 {tick} 次刷新｜{time.strftime('%Y-%m-%d %H:%M:%S %Z')}｜已运行 {elapsed:.1f} 分 ===")
    # H3 状态
    h3_busy = False
    try:
        q = json.loads(urllib.request.urlopen('http://127.0.0.1:8188/queue', timeout=3).read())
        r_cnt, p_cnt = len(q.get('queue_running') or []), len(q.get('queue_pending') or [])
        h3_busy = (r_cnt + p_cnt) > 0
        h3_h = json.loads(urllib.request.urlopen('http://127.0.0.1:8188/v1/h3-image/health', timeout=3).read())
        gg = h3_h.get('gpu_guard') or {}
        print(f"H3 Ultra (:8188) : ✅ 在线 | 队列 {r_cnt} 跑 / {p_cnt} 等 | 隧道: {globals().get('TUNNEL_URL') or '(见 ⑤-b)'}")
        print(f"   GPU 排队守卫  : {'开' if gg.get('enabled') else '关'} (阈值>{gg.get('util_threshold')}% | 当前排队={gg.get('waiting')} | 累计等待={gg.get('total_waits')} | 卸载LLM={gg.get('ollama_unloads')}次)")
    except Exception:
        print('H3 Ultra (:8188) : 未启动')
    # LLM 状态
    st_p, cfg_p = WORK_DIR / 'state.json', WORK_DIR / 'deploy_config.json'
    if st_p.is_file():
        st = json.loads(st_p.read_text(encoding='utf-8'))
        cfg = json.loads(cfg_p.read_text(encoding='utf-8')) if cfg_p.is_file() else {}
        print(
            f"LLM API  (:{st.get('local_port', 11435)}): 引擎({'✅' if _pid_alive(st.get('engine_pid')) else '❌'}) "
            f"| 隧道({'✅' if _pid_alive(st.get('tunnel_pid')) else '❌'}) | 模型: {st.get('served_model')} | URL: {st.get('openai_base_url')}"
        )
        try:
            ps = json.loads(urllib.request.urlopen('http://127.0.0.1:11434/api/ps', timeout=2).read())
            loaded = [f"{m.get('name')} ({int(m.get('size_vram') or 0)/1024**3:.1f} GiB)" for m in (ps.get('models') or [])]
            print(f"   Ollama 显存驻留: {loaded or '已自动释放（空载，H3 可满血使用 80 GiB）'}")
        except Exception:
            pass
        if KEEP_LLM_WARM and not h3_busy and st.get('served_model'):
            try:
                smi = subprocess.run(
                    ['nvidia-smi', '--query-gpu=utilization.gpu,memory.free', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip().splitlines()[0].split(',')
                u, free_mib = int(float(smi[0])), int(float(smi[1]))
                if u < 15:
                    notes = []
                    if (st.get('engine') or cfg.get('engine') or 'ollama') == 'ollama':
                        req = urllib.request.Request(
                            'http://127.0.0.1:11434/api/generate',
                            data=json.dumps({'model': st.get('served_model'), 'keep_alive': str(cfg.get('keep_alive') or '15m')}).encode(),
                            headers={'Content-Type': 'application/json'}, method='POST',
                        )
                        urllib.request.urlopen(req, timeout=15).read()
                        notes.append('Ollama空载续期✅(不冲KV)')
                    if free_mib >= 1536:
                        p = subprocess.run(
                            [sys.executable, '-c', "import torch; a=torch.randn((2048,2048),device='cuda',dtype=torch.float16); b=torch.randn((2048,2048),device='cuda',dtype=torch.float16); [a@b for _ in range(6)]; torch.cuda.synchronize()"],
                            capture_output=True, text=True, timeout=25,
                        )
                        notes.append('CUDA脉冲✅(0MB残留)' if p.returncode == 0 else 'CUDA脉冲⚠️')
                    print('   GPU 无损保活   : ' + ' | '.join(notes))
            except Exception as e:
                print('   GPU 无损保活   : ⚠️', e)
    else:
        print('LLM API          : 未启动')

    print('\\n=== GPU 状态（nvidia-smi）===')
    print(subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=15).stdout.strip())

try:
    for _tick in itertools.count(1):
        _t0 = time.monotonic()
        _render_once(_tick)
        if _max_min > 0 and (time.monotonic() - _start) >= _max_min * 60:
            break
        time.sleep(max(1.0, _interval - (time.monotonic() - _t0)))
except KeyboardInterrupt:
    print('\\n⏹ 已停止监控（双服务仍在后台运行）。')
""")

C9_DUAL_DIAG = code("""#@title ⑨ 手动切换释放显存 / 诊断日志 / 停止全部后台服务
#@markdown 需要马上切去跑 H3 视频时，可勾选 `UNLOAD_LLM_VRAM_NOW` 1 秒清空 Ollama 显存；切回跑 LLM 时可勾选 `FREE_COMFY_VRAM_NOW`。
UNLOAD_LLM_VRAM_NOW = False  #@param {type:"boolean"}
FREE_COMFY_VRAM_NOW = False  #@param {type:"boolean"}
STOP_LLM = False  #@param {type:"boolean"}
STOP_COMFY = False  #@param {type:"boolean"}

import json, os, signal, subprocess, time, urllib.request
from pathlib import Path

WORK_DIR = Path('/content/colab_llm')
st = json.loads((WORK_DIR / 'state.json').read_text(encoding='utf-8')) if (WORK_DIR / 'state.json').is_file() else {}

if UNLOAD_LLM_VRAM_NOW:
    try:
        ps = json.loads(urllib.request.urlopen('http://127.0.0.1:11434/api/ps', timeout=3).read())
        for m in ps.get('models') or []:
            name = m.get('name')
            if name:
                req = urllib.request.Request(
                    'http://127.0.0.1:11434/api/generate',
                    data=json.dumps({'model': name, 'keep_alive': 0, 'stream': False}).encode(),
                    headers={'Content-Type': 'application/json'}, method='POST',
                )
                urllib.request.urlopen(req, timeout=15).read()
                print(f'🧹 已卸载 Ollama 显存模型：{name}')
    except Exception as e:
        print('⚠️ 卸载 Ollama 失败：', e)

if FREE_COMFY_VRAM_NOW:
    try:
        req = urllib.request.Request(
            'http://127.0.0.1:8188/free',
            data=json.dumps({'unload_models': True, 'free_memory': True}).encode(),
            headers={'Content-Type': 'application/json'}, method='POST',
        )
        urllib.request.urlopen(req, timeout=15).read()
        print('🧹 已请求 ComfyUI 释放缓存显存')
    except Exception as e:
        print('⚠️ 释放 ComfyUI 显存失败：', e)

if STOP_LLM:
    for k in ('tunnel_pid', 'auth_proxy_pid', 'engine_pid', 'worker_pid'):
        pid = st.get(k)
        if isinstance(pid, int) and pid > 0:
            try:
                os.kill(pid, signal.SIGTERM)
                print(f'🛑 已停止 LLM {k} (PID {pid})')
            except OSError:
                pass

if STOP_COMFY:
    if 'tun' in globals() and tun is not None and 'stop_process' in globals():
        stop_process(tun); print('🛑 已停止 H3 隧道')
    if 'server' in globals() and server is not None and 'stop_process' in globals():
        stop_process(server); print('🛑 已停止 ComfyUI')

time.sleep(1)
print('\\n=== GPU 状态 ===')
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
""")

NOTEBOOKS = {
    'H3_Digital_Human.ipynb': cells,
    'H3_Basic_ComfyUI.ipynb': [HEAD_BASIC, C1_BASIC, C2_BASIC, C3_BASIC, C3B_BASIC, C4_BASIC, C_WATCH_BASIC, C_DIAG_BASIC],
    'H3_Toybox.ipynb': TOYBOX,
    'Colab_LLM_API.ipynb': [HEAD_LLM, C1_LLM, C2_LLM, C3_LLM, C4_LLM, C5_LLM],
    'MiniMax_H3_Ultra_Web.ipynb': [
        HEAD_ULTRA_WEB, C1_ULTRA_WEB, C2_ULTRA_WEB, C3_ULTRA_WEB,
        C4_ULTRA_WEB, C5_ULTRA_WEB, C5B_ULTRA_WEB, C6_ULTRA_WEB, C7_ULTRA_WEB,
    ],
    'Colab_A100_80G_LLM_H3_Ultra.ipynb': [
        HEAD_DUAL_80G, C1_ULTRA_WEB, C2_ULTRA_WEB, C3_ULTRA_WEB,
        C4_DUAL_H3, C5_ULTRA_WEB, C5B_ULTRA_WEB, C6_DUAL_LLM,
        C7_DUAL_TEST, C8_DUAL_WATCH, C9_DUAL_DIAG,
    ],
}
GPU_TYPES = {
    'MiniMax_H3_Ultra_Web.ipynb': 'G4',
    'Colab_A100_80G_LLM_H3_Ultra.ipynb': 'A100',
}
for fname, cs in NOTEBOOKS.items():
    nb = {'cells': cs,
          'metadata': {'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': GPU_TYPES.get(fname, 'L4')},
                       'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}},
          'nbformat': 4, 'nbformat_minor': 0}
    io.open(fname, 'w', encoding='utf-8', newline='\n').write(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    # 自檢：每個 code cell 都要能編譯
    for i, c in enumerate(cs):
        if c['cell_type'] == 'code':
            compile(c['source'], f'{fname}:cell{i}', 'exec')
    print('ok', fname, 'cells =', len(cs))
