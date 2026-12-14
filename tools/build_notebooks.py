# -*- coding: utf-8 -*-
"""產生兩本 Colab 筆記本（在 repo 根目錄執行：python tools/build_notebooks.py）
  H3_Basic_ComfyUI.ipynb   基礎：ComfyUI＋H3 模型組，不帶工作流
  H3_Digital_Human.ipynb   數字人：基礎＋工作流＋上傳照片／貼提示詞／生成
筆記本是產物，要改請改這支再重新產生。"""
import json, io, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
api = json.load(io.open('workflows/H3_digital_human_api.json', encoding='utf-8'))
fix_src = io.open('tools/userdata_slash_fix.py', encoding='utf-8').read()
image_api_src = io.open('tools/h3_openai_image_api.py', encoding='utf-8').read()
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

NOTEBOOKS = {
    'H3_Digital_Human.ipynb': cells,
    'H3_Basic_ComfyUI.ipynb': [HEAD_BASIC, C1_BASIC, C2_BASIC, C3_BASIC, C3B_BASIC, C4_BASIC, C_WATCH_BASIC, C_DIAG_BASIC],
    'H3_Toybox.ipynb': TOYBOX,
}
for fname, cs in NOTEBOOKS.items():
    nb = {'cells': cs,
          'metadata': {'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'L4'},
                       'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}},
          'nbformat': 4, 'nbformat_minor': 0}
    io.open(fname, 'w', encoding='utf-8', newline='\n').write(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    # 自檢：每個 code cell 都要能編譯
    for i, c in enumerate(cs):
        if c['cell_type'] == 'code':
            compile(c['source'], f'{fname}:cell{i}', 'exec')
    print('ok', fname, 'cells =', len(cs))
