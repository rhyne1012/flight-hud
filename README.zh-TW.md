# flight-hud

把 PX4 ULog 飛行紀錄做成 HUD，疊在飛行影片上。

[English](README.md)

> **狀態：0.2.0 版。** 讀紀錄檔、畫 HUD、對齊影片、輸出影片都可以用了。
> 可以拿來試用的 30 秒真實飛行紀錄檔在
> [`tests/anchors/stab-30s/`](tests/anchors/stab-30s/)（沒有位置資料）。
> 請看 [docs/DESIGN.md](docs/DESIGN.md) 和 [docs/ROADMAP.md](docs/ROADMAP.md)（英文）。

`flight-hud` 讀取 PX4 的 `.ulg` 飛行紀錄檔和同一次飛行的機上影片，把兩者的時間對齊，
再把航空儀表樣式的抬頭顯示器畫在影片上：對齊地平線的俯仰梯、速度帶、高度帶、航向、
命令值與實際值的標記，以及角落的地圖。

它是用設定檔操作的指令工具，沒有圖形編輯介面，由人或 AI 在終端機裡操作。

![真實飛行：HUD 疊在機上影片，向左壓坡度](docs/images/real-flight.jpg)

*真實飛行：HUD 疊在機上的魚眼影片上，向左壓 34° 坡度（紀錄檔 214 秒）。*

![同一趟飛行的資料，從左坡度轉到右坡度，畫在合成的天空和地面上](docs/images/real-flight-data.gif)

*同一趟飛行的資料（紀錄檔 218–230 秒，從左坡度轉到右坡度），畫在合成的天空和地面上。*

![35° 轉彎中的 HUD，下方是滾轉和俯仰的命令對實際響應圖](docs/images/demo.jpg)

*同樣的版面，用模擬的飛行資料畫在合成背景上。*

## 畫面上有什麼

![HUD 每個部分的說明](docs/images/anatomy.jpg)

白色是飛機實際量到的值，青色是控制器下的命令。速度和高度同時用兩種單位顯示，
懂航空和不懂航空的人都看得懂：節和英尺是大字，公里/時和公尺是下面的小字（也可以反過來）。

每個元件都可以不要。版面設定檔列出要畫哪些元件、畫在哪裡，拿掉一個就不顯示。
同一個時刻用四種版面：

![同一個時刻的精簡版面、預設版面、加上命令響應圖的版面，以及公制單位在前的版面](docs/images/layouts.jpg)

每條線、每個字都有深色外框，所以不管背景是亮的天空、雲、田地還是黃昏，都看得清楚：

![同一個畫面疊在四種合成背景上](docs/images/backgrounds.jpg)

除了前兩張來自真實飛行，這裡的圖都是用模擬的飛行資料畫在合成背景上（`scripts/make_demo.py`）。

## 功能

- 讀取 PX4 ULog：姿態、航向、位置、高度、空速、G 值、飛行模式、控制器命令
  （攻角與側滑角先保留位置）
- 俯仰梯對齊影片裡真正的地平線：鏡頭（魚眼或一般鏡頭）和相機的安裝角度，
  直接從這趟飛行估出來
- 命令值和實際值一起顯示
- 角落地圖：飛過的航跡和目前位置
- 影片和紀錄檔的時間自動對齊，只靠畫面
- 輸出成完成的影片，可以指定畫質或目標檔案大小
  （給剪輯軟體用的透明圖層之後再做）

## 試用

需要先安裝 [uv](https://docs.astral.sh/uv/)。在 Linux 上，繪圖函式庫還需要系統的
EGL 和 GL 函式庫（Debian、Ubuntu 的 `libegl1`、`libgl1`），一般桌面系統都已經有。

```bash
uv sync                                         # 在這個 repository 的複本裡執行
uv run flight-hud --version
uv run flight-hud inspect flight.ulg            # 紀錄檔裡有什麼
uv run flight-hud export flight.ulg --channels roll,pitch,heading --degrees -o att.csv
uv run flight-hud channels                      # 所有數值和它們在 PX4 裡的來源
uv run flight-hud frame flight.ulg --at 120 -o hud.png          # 畫一張 HUD
uv run flight-hud sheet flight.ulg --times 60,120,180 -o sheet.png  # 幾個時刻並排
uv run flight-hud clip flight.ulg --from 100 --to 130 -o clip.mp4    # 一小段影片
uv run flight-hud elements                      # 所有 HUD 元件和它們的選項
uv run flight-hud tiles flight.ulg -l my-map.toml   # 先下載一次地圖圖磚
```

`clip` 和下面疊影片的指令都需要先安裝 [ffmpeg](https://ffmpeg.org/)，而且要能在 `PATH` 裡找到。

沒有影片時，HUD 會畫在合成的天空和地面上。加上
`--layout command-chart` 會在下方多一張命令對實際響應的時間圖；
`--layout aoa-chart` 則是攻角和側滑角的時間圖（profile 裡要先指定這兩個值的來源）。

`--layout map` 會在角落加上這趟飛行的地圖。要在航跡下面放地圖時，在版面設定檔裡設定 `background`（內建的來源用 `flight-hud tiles --sources` 列出），再用 `flight-hud tiles` 為這趟飛行下載一次圖磚；之後繪製都不用網路。各來源的使用條款整理在 [docs/MAP_SOURCES.md](docs/MAP_SOURCES.md)（英文）。

![map 版面，以及地圖的三種選項](docs/images/map.jpg)

*模擬飛行用 `--layout map` 畫出的畫面，下面是地圖的三種選項。只畫航跡：這個 repository 裡的圖都不會出現真實飛行的地圖或座標。*

每個元件和選項都可以在版面設定檔裡選；也可以用一個 Python 檔加入新的元件，不用改 `flight-hud` 本身。
請看 [`examples/`](examples/) 和 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 的 “Adding an element”（英文）。

### 疊到機上影片

給這趟飛行的紀錄檔和影片檔，影片照錄影順序排（相機常把一趟飛行切成好幾個檔）：

```bash
uv run flight-hud calibrate flight.ulg a.mp4 b.mp4 -o camera.toml   # 同一台相機、同樣裝法只要做一次
uv run flight-hud check flight.ulg a.mp4 b.mp4 -c camera.toml --sync sync.toml -o check.png
uv run flight-hud render flight.ulg a.mp4 b.mp4 -c camera.toml --sync sync.toml \
    --from 210 --to 240 -o hud.mp4                                  # 時間用紀錄檔的時間
```

`calibrate` 會在畫面裡找地平線，拿來和紀錄檔的姿態比對。它寫出相機檔（鏡頭、視角、
安裝角度，以及遮掉機翼和機身的遮罩）和時間同步檔；同步檔記錄影片和紀錄檔差多少時間，
是比對地平線的滾轉和紀錄檔的滾轉找出來的，不需要相機另外存的感測器檔。
同一台相機的其他趟飛行，用 `flight-hud sync ... -c camera.toml -o sync.toml` 只找時間差就好。

`check` 會把 HUD 畫在幾張真實畫面上，確認結果對不對；`--offsets` 會挑滾轉最快的那一刻，
並排顯示紀錄檔提早、延後一格和兩格的樣子。在同步檔裡加上 `manual_offset`，或用 `--offset`，
可以蓋過自動找到的時間差。`render` 會保留聲音；輸出大小用 `--width` 和
`--quality high|good|small` 指定，或用 `--size-mb` 指定檔案大小；加
`--preset veryfast` 編碼時間大約減半，畫面看起來一樣。有 NVIDIA 顯示卡的電腦可以加
`--encoder nvenc` 改用顯示卡編碼，速度大約是預設的三倍，檔案大約大四分之一。

`inspect` 會列出每個數值是從哪個 topic 讀來的、頻率多少、涵蓋多少時間，
也會標出來自自訂韌體的紀錄檔。原生 PX4 沒有的 topic，可以用 `--profile`
指定一份對照檔來對應；寫法請看
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#mapping-profiles)（英文）。

## 授權

BSD 3-Clause，見 [LICENSE](LICENSE)。
