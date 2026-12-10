# flight-hud

把 PX4 ULog 飛行紀錄做成 HUD，疊在飛行影片上。

[English](README.md)

> **狀態：開發初期。** 紀錄檔讀取已經完成，HUD 畫面可以先疊在合成背景上預覽；
> 疊到影片上是之後的事。
> 請看 [docs/DESIGN.md](docs/DESIGN.md) 和 [docs/ROADMAP.md](docs/ROADMAP.md)（英文）。

`flight-hud` 讀取 PX4 的 `.ulg` 飛行紀錄檔和同一次飛行的機上影片，把兩者的時間對齊，
再把航空儀表樣式的抬頭顯示器畫在影片上：對齊地平線的俯仰梯、速度帶、高度帶、航向、
命令值與實際值的標記，以及角落的地圖。

它是用設定檔操作的指令工具，沒有圖形編輯介面，由人或 AI 在終端機裡操作。

![35° 轉彎中的 HUD，下方是滾轉和俯仰的命令對實際響應圖](docs/images/demo.jpg)

## 畫面上有什麼

![HUD 每個部分的說明](docs/images/anatomy.jpg)

白色是飛機實際量到的值，青色是控制器下的命令。速度和高度同時用兩種單位顯示，
懂航空和不懂航空的人都看得懂：節和英尺是大字，公里/時和公尺是下面的小字（也可以反過來）。

每個元件都可以不要。版面設定檔列出要畫哪些元件、畫在哪裡，拿掉一個就不顯示。
同一個時刻用四種版面：

![同一個時刻的精簡版面、預設版面、加上命令響應圖的版面，以及公制單位在前的版面](docs/images/layouts.jpg)

每條線、每個字都有深色外框，所以不管背景是亮的天空、雲、田地還是黃昏，都看得清楚：

![同一個畫面疊在四種合成背景上](docs/images/backgrounds.jpg)

這裡的圖都是用模擬的飛行資料畫在合成背景上（`scripts/make_demo.py`）。

## 規劃中的功能

- 讀取 PX4 ULog：姿態、航向、位置、高度、空速、G 值、飛行模式、控制器命令
  （攻角與側滑角先保留位置）
- 俯仰梯對齊影片裡真正的地平線（需要相機校正）
- 命令值和實際值一起顯示
- 角落地圖：飛過的航跡和目前位置
- 影片和紀錄檔的時間自動對齊
- 輸出成完成的影片，或透明圖層（給剪輯軟體用）

## 試用

需要先安裝 [uv](https://docs.astral.sh/uv/)。在 Linux 上，繪圖函式庫還需要系統的
EGL 和 GL 函式庫（Debian、Ubuntu 的 `libegl1`、`libgl1`），一般桌面系統都已經有。

```bash
uv sync
uv run flight-hud inspect flight.ulg            # 紀錄檔裡有什麼
uv run flight-hud export flight.ulg --channels roll,pitch,heading --degrees -o att.csv
uv run flight-hud channels                      # 所有數值和它們在 PX4 裡的來源
uv run flight-hud frame flight.ulg --at 120 -o hud.png          # 畫一張 HUD
uv run flight-hud sheet flight.ulg --times 60,120,180 -o sheet.png  # 幾個時刻並排
uv run flight-hud clip flight.ulg --from 100 --to 130 -o clip.mp4    # 一小段影片
uv run flight-hud elements                      # 所有 HUD 元件和它們的選項
uv run flight-hud tiles flight.ulg -l my-map.toml   # 先下載一次地圖圖磚
```

`clip` 需要先安裝 [ffmpeg](https://ffmpeg.org/)，而且要能在 `PATH` 裡找到。

疊影片的功能完成前，HUD 會畫在合成的天空和地面上。加上
`--layout command-chart` 會在下方多一張命令對實際響應的時間圖；
`--layout aoa-chart` 則是攻角和側滑角的時間圖（profile 裡要先指定這兩個值的來源）。

`--layout map` 會在角落加上這趟飛行的地圖。要在航跡下面放地圖時，在版面設定檔裡設定 `background`（內建的來源用 `flight-hud tiles --sources` 列出），再用 `flight-hud tiles` 為這趟飛行下載一次圖磚；之後繪製都不用網路。各來源的使用條款整理在 [docs/MAP_SOURCES.md](docs/MAP_SOURCES.md)（英文）。

![map 版面，以及地圖的三種選項](docs/images/map.jpg)

*模擬飛行用 `--layout map` 畫出的畫面，下面是地圖的三種選項。只畫航跡：這個 repository 裡的圖都不會出現真實地點。*

每個元件和選項都可以在版面設定檔裡選；也可以用一個 Python 檔加入新的元件，不用改 `flight-hud` 本身。
請看 [`examples/`](examples/) 和 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 的 “Adding an element”（英文）。

`inspect` 會列出每個數值是從哪個 topic 讀來的、頻率多少、涵蓋多少時間，
也會標出來自自訂韌體的紀錄檔。原生 PX4 沒有的 topic，可以用 `--profile`
指定一份對照檔來對應；寫法請看
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#mapping-profiles)（英文）。

## 授權

BSD 3-Clause，見 [LICENSE](LICENSE)。
