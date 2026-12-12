# flight-replay

將飛行資料製成一眼即可讀懂的影片。

[English](https://github.com/rhyne1012/flight-replay/blob/main/README.md)

![模擬一對一纏鬥之導演剪輯：自攻擊方肩後以四分之一速度呈現其計分過程，攝影機連續上升至俯視，再下降回到攻擊方後方，最後凍結勝負瞬間，同時攝影機環繞並推近](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/duel-directed.webp)

*依一份簡短場景檔導演之模擬一對一纏鬥：A 肩後視角下以四分之一速度呈現其計分過程；
攝影機連續上升至俯視，再連續下降回到 A 後方；最後定格於勝負瞬間，攝影機同時環繞該機。*

`flight-replay` 依據 PX4 飛行紀錄，於機上影片疊加儀表；依據 ACMI 檔，以三維方式重播一對一纏鬥；
並可同時呈現數百架次模擬飛行。本工具為輕量之命令列程式，於無桌面環境之 Linux 即可執行。
本工具不提供互動式編輯器：場景為一份簡短之文字檔，由 AI 代理（或使用者）撰寫，
再以數個指令檢查、預覽並輸出。畫面風格取法航空顯示器，而非電子遊戲。

## 三種用途

### 1. 於機上影片疊加儀表

依據 PX4 紀錄檔，於同一次飛行之影片上繪製抬頭顯示器：與真實地平線對齊之俯仰梯、速度帶與高度帶、
航向，以及控制器命令值與實測值之對照。鏡頭參數、相機安裝角度及影片與紀錄檔之時間差，
皆由畫面本身推算。

![HUD 疊加於真實飛行之機上影片，向左壓坡度，下方為滾轉與俯仰之命令值對實際值圖表](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/real-flight.jpg)

*真實飛行，向左壓坡度 34°（紀錄檔 214 秒）。HUD 各部位之標示：[圖解](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/anatomy.jpg)。*

![HUD 繪於合成之天空與地面上，滾轉至左坡度 63° 後改出，下方為滾轉與俯仰之指令值及實際值曲線](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/hud.webp)

*無機上影片時，HUD 繪於合成之天空與地面上。此為倉庫所附範例紀錄檔
（`tests/anchors/stab-30s`）中 9 秒之片段，經過左坡度 63°。*

```bash
flight-replay hud calibrate flight.ulg a.mp4 b.mp4 -o camera.toml   # 每組相機與安裝方式一次
flight-replay hud render flight.ulg a.mp4 b.mp4 -c camera.toml --sync sync.toml \
    --from 210 --to 240 -o hud.mp4                                   # 時間為紀錄檔時間
```

`calibrate` 輸出相機檔與 `sync.toml`。無影片時，儀表繪於合成之天空與地面上。
原始碼庫附有一份 30 秒之範例紀錄檔 `tests/anchors/stab-30s/flight.ulg`（時間 0 至 30 秒），
可於複製之原始碼庫中試用：

```bash
uv run flight-replay hud frame tests/anchors/stab-30s/flight.ulg --at 12 -o hud.png
uv run flight-replay hud clip tests/anchors/stab-30s/flight.ulg --from 10 --to 15 -o hud.mp4
```

### 2. 一對一纏鬥之三維重播

輸入 ACMI 檔，輸出經過導演之影片：由選定之攝影機（側視、越肩、俯視）分鏡拍攝，
每架飛機附資料框，標示距離與接近率；目標進入計分錐時錐體變色，一方持續鎖定對方達規定時間即判定勝方。

![模擬一對一纏鬥之三維畫面：攻擊方之計分錐籠罩另一架飛機，各機旁有資料框，兩機之間標示距離與接近率](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/duel.jpg)

*模擬一對一纏鬥中 A 計分之瞬間：A 之計分錐（機鼻偏離 10° 以內、距離 20 至 40 公尺）涵蓋 B；
各機附有資料框，兩機之間之標牌顯示距離與接近率。*

![越過攻擊方肩後拍攝其首次進入計分，隨後攝影機連續上升至俯視畫面](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/duel-scoring.webp)

*A 計分前後 5.5 秒：越過 A 之肩後拍攝，隨後攝影機連續上升至俯視。*

![勝負判定瞬間之特寫：籠罩 B 之計分錐及其邊緣、受鎖定飛機周圍之方框、A 資料框中加框之 AIM 1.0 s、距離與接近率](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/duel-details.jpg)

*判定勝負時之細節：計分錐，以及受鎖定飛機周圍之方框；各資料框之 AIM（鎖定對方之時間）
與 HIT（遭對方鎖定之時間），決定勝負時加框標示；R 為距離，VC 為接近率。*

場景檔（`duel.toml`，置於 ACMI 檔旁；此例使用 [`scripts/make_duel_acmi.py`](https://github.com/rhyne1012/flight-replay/blob/main/scripts/make_duel_acmi.py) 產生之虛構纏鬥）：

```toml
input = "duel.acmi"

[[aircraft]]
object = "101"
name = "A"
color = "#0072B2"

[[aircraft]]
object = "102"
name = "B"
color = "#D55E00"

[[shot]]                       # 自同一側同時拍攝兩機
from = 0.0
camera = "fit"
bearing = 100
elevation = 20

[[shot]]                       # 越過 A 之肩後拍攝追擊與勝負
from = 12.0
camera = "chase"
target = "101"
range = 25
bearing = -30
elevation = 12
blend = 4.6

[overlay.title]
text = "Synthetic duel"

[cone]
look = "rim"
```

```bash
flight-replay scene clip --scene duel.toml -o duel.mp4
```

慢動作與定格僅需再加數行：下例將 A 之計分過程放慢為四分之一速度，並將勝負瞬間定格 2 秒，
期間攝影機環繞 A（見 [docs/SCENE.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/SCENE.md)「Slow motion and holds」，英文）：

```toml
[[tempo]]                      # A's scoring at a quarter speed
from = 17.95
to = 18.85
rate = 0.25

[[hold]]                       # the win frozen, the camera turning round A
at = 18.85
hold = 2.0
orbit = 40
caption = "A wins"
```

### 3. 同時呈現大量模擬飛行

蒙地卡羅模擬、訓練回合或參數掃描之結果，以局部公尺座標之軌跡檔輸入：每架次皆繪出飛機與尾跡，
依資料中之某一通道著色並於畫面上計數，且可排列為網格或分道，使每架次僅呈現其自身之偏差。

![一百架次模擬飛行排列於移動網格中，自動控制接手後由紅色（偏離配平）轉為綠色（接近配平）](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/fleet.webp)

![十組各十架次之飛行分道排列，每道下方計數接近配平之架次](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/fleet.jpg)

`[[panel]]` 可將多組結果於同一時刻並排呈現，並使用同一色階：

![同一批一百架機體以兩種方式飛行之並排比較：左側多為紅色，右側多為綠色](https://raw.githubusercontent.com/rhyne1012/flight-replay/main/docs/images/compare.jpg)

含有 `[tracks]` 表之場景檔即為機隊場景（`runs.npz` 由 [`scripts/make_fleet.py`](https://github.com/rhyne1012/flight-replay/blob/main/scripts/make_fleet.py) 產生）：

```toml
[tracks]
file = "runs.npz"

[environment]
ground_style = "grid"

[fleet.color]
by = "channel"
channel = "score"
range = [1.0, 3.0]

[fleet.show]
lost = "lost"

[[annotations.counter]]
label = "near trim"
channel = "score"
below = 1.0

[[shot]]
camera = "follow"
range = 90
bearing = 230
elevation = 18

[[panel]]
caption = "Controller A"
fleet = { show = { groups = ["A"] } }

[[panel]]
caption = "Controller B"
fleet = { show = { groups = ["B"] } }
```

```bash
flight-replay scene clip --scene fleet.toml -o fleet.mp4
```

各場景之飛機模型皆可替換：於 `[models.NAME]` 指定 GLB 或 OBJ 檔，或以
`flight-replay model convert plane.step`（需額外套件 `cad`）將 STEP 格式之 CAD 檔轉換一次。

## 給 AI 代理

請自 [docs/DIRECTING.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/DIRECTING.md)（英文）讀起：其中說明導演影片之流程、攝影機與各項警告。
各指令提供事實與畫面供代理判斷，不代為決定美感：

```bash
flight-replay scene events fight.acmi            # 時長、計分、勝方、交會、誰在誰後方
flight-replay scene check duel.toml              # 將輸出之內容與警告；不需 GPU
flight-replay scene preview --scene duel.toml -o sheet.png --at 7.2,12.9   # 供檢視之縮圖總覽
flight-replay scene cameras                      # 所有攝影機及其選項
flight-replay scene overlay                      # 所有疊加層表格及選項
flight-replay scene fleet                        # 所有機隊表格及選項
flight-replay hud elements                       # 所有 HUD 元件及選項
```

`scene clip --jobs N` 與 `hud clip --jobs N` 以 N 個行程並行產生畫格（`scene clip` 預設 4，
`hud clip` 約為 CPU 數之四分之三）。每個行程約占一個 CPU 核心，場景之行程另占 0.5 GB GPU 記憶體；
請先以 `uptime`、`nproc` 與 `nvidia-smi` 查看機器狀態，若平均負載接近本行程可用之 CPU 數
（即 `nproc` 所列者）或 GPU 忙碌，請減少行程數。兩者皆於開始時列出行程數、可用 CPU 數及負載。

速度：於桌上型 GPU 約與實際時間相當。一段 13 秒之 1080p 纏鬥影片，視機器當時之負載約需 10 至 20 秒；
預覽總覽僅需數秒。畫質優先於速度。

## 安裝

可自 PyPI 以 [uv](https://docs.astral.sh/uv/)（系統若無合適之 Python，uv 將自行取得）
或 pip 安裝；需要 Python 3.11 以上版本：

```bash
uv tool install "flight-replay[scene]"      # 安裝 flight-replay 指令，含三維場景
pip install "flight-replay[scene]"          # 或安裝至目前之環境
flight-replay --help
```

不加 `[scene]` 時，僅安裝 HUD 與紀錄檔工具。若自原始碼安裝，請於複製之原始碼庫中執行
（原始碼庫另附範例紀錄檔，以及產生範例資料之腳本）：

```bash
git clone https://github.com/rhyne1012/flight-replay
cd flight-replay
uv sync --extra scene
uv run flight-replay --help
```

三維場景（額外套件 `scene`）需要支援 Vulkan 之 GPU，或軟體 Vulkan 驅動程式；
`scene check`、`scene events` 與 `scene cameras` 則不需要。HUD 之繪圖需要 EGL 與 GL 函式庫
（Debian 與 Ubuntu 為 `libegl1`、`libgl1`）。輸出影片需要 `PATH` 中有 [ffmpeg](https://ffmpeg.org/)；
影片指令於機器具備 NVIDIA 編碼器時以 NVENC 編碼，否則以 x264 編碼，並列出所用之編碼器（亦可以
`--encoder x264` 或 `nvenc` 指定）。
額外套件 `cad`（約 440 MB）僅用於轉換 STEP 模型。工作檔案（快取、轉換後之模型）於設定
`FLIGHT_REPLAY_DATA` 時存放於其所指定之目錄；此變數並非必要，未設定時存放於
`~/.cache/flight-replay`（或 `$XDG_CACHE_HOME/flight-replay`）。
自 flight-hud（0.4.0 之前）升級者請注意：指令名稱為 `flight-replay`，HUD 相關指令位於
`flight-replay hud` 之下（如 `flight-replay hud frame`），且不再讀取 `FLIGHT_HUD_DATA`。

## 輸入

| 輸入 | 用途 | 格式說明 |
|---|---|---|
| PX4 ULog（`.ulg`） | `hud`、`inspect`、`export`、`channels` | [docs/ARCHITECTURE.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/ARCHITECTURE.md#4-channels)；可供試用之 30 秒紀錄檔：[`tests/anchors/stab-30s/`](https://github.com/rhyne1012/flight-replay/tree/main/tests/anchors/stab-30s/) |
| ACMI 2.2 文字檔（`.acmi`） | 一對一纏鬥場景 | [docs/ACMI.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/ACMI.md) |
| 局部公尺座標之軌跡（NPZ 或 CSV） | 機隊場景 | [docs/TRACKS.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/TRACKS.md) |

## 文件

以下文件皆為英文。

| 文件 | 內容 |
|---|---|
| [docs/DIRECTING.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/DIRECTING.md) | 纏鬥影片之導演：流程、攝影機、轉場、警告 |
| [docs/SCENE.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/SCENE.md) | 場景檔：所有表格、疊加層、機隊、計分 |
| [docs/ACMI.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/ACMI.md) | 自 ACMI 檔讀取之內容，以及建議寫入之內容 |
| [docs/TRACKS.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/TRACKS.md) | 機隊場景之軌跡檔 |
| [docs/ARCHITECTURE.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/ARCHITECTURE.md) | 程式架構；HUD 元件、版面、對照檔 |
| [docs/DESIGN.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/DESIGN.md)、[docs/ROADMAP.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/ROADMAP.md) | 設計決策與開發階段 |
| [docs/MAP_SOURCES.md](https://github.com/rhyne1012/flight-replay/blob/main/docs/MAP_SOURCES.md) | HUD 角落地圖之圖磚來源 |

## 現況

首次發布。機上影片之 HUD、三維一對一纏鬥及機隊場景皆已可如上所示使用。尚未實作：

- 子母畫面（畫面中之第二視角）
- 以真實地圖作為三維場景之地面
- 飛機模型之活動舵面
- 直接以 GPU 畫格編碼
- 比較兩機隨時間變化之對照條

## 授權

套件中繼資料所載之授權為 `BSD-3-Clause AND OFL-1.1`：

- 字型以外之全部內容：BSD 3-Clause，見
  [LICENSE](https://github.com/rhyne1012/flight-replay/blob/main/LICENSE)。
- `src/flight_replay/hud/fonts/` 中隨附之字型：依 SIL Open Font License 1.1 授權，
  各字型之授權條文置於其旁，套件中亦一併收錄：B612 Regular 與 Bold（HUD 與資料框；`OFL.txt`）、
  Barlow Semi Condensed Medium（場景標題與時鐘；`OFL-Barlow.txt`），以及 Noto Sans TC Medium
  之子集（標題中之繁體中文；`OFL-NotoSansTC.txt`）。來源與修改之處見
  [字型說明](https://github.com/rhyne1012/flight-replay/blob/main/src/flight_replay/hud/fonts/README.md)（英文）。

以上圖片皆來自模擬飛行，唯機上影片之靜態畫面及 HUD 動畫取自真實飛行中之短暫片段，
不含地圖與座標。
