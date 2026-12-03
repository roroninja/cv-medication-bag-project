# 影像校正與改善（Module A 輪廓偵測 + Module B 透視校正）

## 檔案

| 檔案 | 用途 |
|---|---|
| `module_a.py` | 藥袋輪廓偵測＋拍照品質判斷（已修正：藥袋上有陰影時輪廓被切掉） |
| `module_b.py` | Homography 透視校正、真實長寬比估計、光線均勻化＋CLAHE |
| `test_module_a.py` | 把 Module A 框出來的結果畫在每張照片上，存到 `results/module_a/` |
| `test_module_b.py` | 批次產生校正圖（給 OCR 用），存到 `results/module_b/` |
| `evaluate_rectification.py` | 評估校正前後差異，輸出 CSV、圖表、對照圖，存到 `results/real/` |

`test_module_a.py`、`test_module_b.py`、`evaluate_rectification.py`
都會呼叫 `module_a.py`、`module_b.py`，所以**全部檔案要放在同一個資料夾**，
`module_a.py`、`module_b.py` 不需要單獨執行。

## 安裝

```bash
pip install opencv-python numpy pillow matplotlib pytesseract
sudo apt install tesseract-ocr tesseract-ocr-chi-tra
```

## 資料夾結構

照片資料夾 `test_images/` 放在程式旁邊：

```
rectification/              ← 指令都在這裡執行
├── module_a.py
├── module_b.py
├── test_module_a.py
├── test_module_b.py
├── evaluate_rectification.py
├── test_images/            ← 藥袋照片
│   ├── 001.png
│   └── ...
└── results/                ← 執行後自動產生
    ├── module_a/
    ├── module_b/
    └── real/
```

以下指令都用相對路徑，**執行前要先進到 `rectification/` 資料夾**，例如：

```bash
cd ~/Downloads/rectification
```

相對路徑是從目前所在的資料夾算起，不確定目前位置時，打 `pwd` 查看。

## 用法

```bash
# 1. 看 Module A 框得對不對（結果存在 results/module_a/）
python test_module_a.py

# 2. 產生校正圖給 OCR 組（結果存在 results/module_b/）
python test_module_b.py
python test_module_b.py --only-ok        # 只輸出品質通過的照片

# 3. 快速看校正效果（不跑 OCR，約 1 分鐘，結果存在 results/real/）
python evaluate_rectification.py --images test_images --out results/real --ocr none

# 4. 完整評估（含 OCR，27 張約 5～15 分鐘，執行中不要按 Ctrl+C）
python evaluate_rectification.py --images test_images --out results/real

# 單張：校正 + 改善
python module_b.py test_images/001.png out/
```

## 照片與正確答案

照片要放在**同一個資料夾**，不能放在子資料夾。支援 jpg、jpeg、png、bmp、webp（iPhone 的 HEIC 要先轉成 jpg）。

每張照片旁邊可以放同檔名的答案檔（沒有也能跑，只是少了對應的數字）：

```
test_images/
├── 001.png
├── 001.txt             ← 藥袋上的文字，一行一行打（算 OCR 字元錯誤率）
├── 001.corners.json    ← annotate_corners.py 自動產生（算輪廓偵測誤差）
├── 002.png
└── ...
```

- 用尺量藥袋後，把「高÷寬」填進 `.corners.json` 的 `"aspect"`，可以評估長寬比估計。
- 不想讓 `.txt`、`.corners.json` 進到 git，就先把照片複製到別的資料夾再標註。

## 輸出結果

### `results/module_a/`（`test_module_a.py`）

| 檔案 | 內容 |
|---|---|
| `<照片名>.jpg` | 框線綠色＝OK、紅色＝要重拍；左上角寫判斷結果和偵測方法；四角標 TL/TR/BR/BL |
| `overview.jpg` | 所有照片的縮圖總覽，一眼看出哪幾張框錯 |
| `module_a.csv` | 每張的判斷結果、重拍原因、四角座標與所有品質數值 |

### `results/module_b/`（`test_module_b.py`）

| 檔案 | 內容 |
|---|---|
| `enhanced/<照片名>.jpg` | 校正＋去陰影＋增強對比，**交給 OCR 組用這個** |
| `rectified/<照片名>.jpg` | 只做透視校正 |
| `failed/<照片名>.jpg` | 找不到藥袋的照片（原圖，方便檢查） |
| `manifest.csv` | 每張的處理狀態：`ok`、`retake_but_rectified`（品質未通過但有校正）、`no_bag` |

### `results/real/`（`evaluate_rectification.py`）

| 檔案 | 內容 |
|---|---|
| `results.csv` | 每張照片、每種版本的所有數字 |
| `summary.csv` | 各版本的平均值 |
| `summary.png` | 長條圖，可直接放進報告 |
| `vis/<照片名>.jpg` | 原圖（綠框＝偵測結果、紫框＝正確答案）、校正、改善三張並排，**是給報告看的，不能拿去給 OCR** |

對照圖裡的 `original` 有畫框線、有縮小，也會依手機的 EXIF 方向轉正，所以看起來會和原檔略有不同。

## 比較的四種版本

| 版本 | 內容 |
|---|---|
| `original` | 原圖 |
| `rect_naive` | 透視校正，長寬比用對邊平均長度（同學範例 `example_for_module_b.py` 的做法） |
| `rectified` | 透視校正，長寬比用 Zhang & He (2007) 由四角估計焦距後求真實長寬比 |
| `enhanced` | `rectified` + 光線均勻化（形態學閉運算估計紙張背景後相除）+ CLAHE |

## 評估指標

| 指標 | 意義 | 需要的答案檔 |
|---|---|---|
| `corner_err_pct`、`iou` | 輪廓偵測誤差、和正確範圍的重疊率 | `.corners.json` |
| `aspect_err_pct` | 長寬比誤差 | `.corners.json` 的 `"aspect"` |
| `skew_mean`、`skew_std` | 文字行平均傾斜角度、角度分散程度 | 不需要 |
| `n_chars`、`conf` | OCR 讀到的字數、平均信心分數 | 不需要 |
| `cer`、`line_recall` | OCR 字元錯誤率、正確讀到的行數比例 | `.txt` |

## 常見錯誤

| 錯誤訊息 | 原因與解法 |
|---|---|
| `No such file or directory: '...test_images'` | 路徑錯了：先 `cd` 到 `rectification/`，照片路徑寫 `test_images` |
| `No module named 'module_a'`（或 `module_b`） | `module_a.py`、`module_b.py` 沒有和執行的程式放在同一個資料夾 |
| 執行很久沒結束 | 含 OCR 的評估本來就慢（每張要做 4 次 OCR），等它跑完，或加 `--ocr none` |
| 某張照片顯示 `ERROR` | 程式會跳過那張繼續跑，把那行錯誤訊息貼給負責的人 |

## 介面（給 Module C / OCR）

```python
from module_a import load_image
from module_b import process
res = process(load_image("test_images/001.png"))
res["enhanced"]        # 給 OCR 的影像（找不到藥袋時為 None）
res["module_a"]        # Module A 的結果（quality_ok, retake_reason, corners, metrics）
res["info"]            # 長寬比、估計方法、輸出大小
```

注意：`module_a` 的 `detect_method` 多了 `"paper+lines"`、`"blob+lines"`
（輪廓由直線邊緣重建），若有其他程式用字串比對 `== "paper"` 要一起改。
