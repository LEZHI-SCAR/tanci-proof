# 彈詞古籍 · 對照閱讀

明清彈詞刻本智能校訂與數字化傳播 —— 示範站（靜態，零後端）。

《玉釧緣》道光刻本掃描件上的每個字都與現代閱讀版（1987 整理本 · 人工標點）
**逐字對位**：懸停即聯動、校記即展開、說書式朗讀配古箏底樂；
另設「現場辨識」——拖入任意掃描頁，瀏覽器本地跑 PP-OCRv4（onnxruntime-web）。

## 本地預覽

```bash
cd danci-atlas
python -m http.server 8000
# 打開 http://localhost:8000
```

（必須用 http 服務打開，直接雙擊 index.html 會因 fetch 跨域失敗。）

## 發佈到 GitHub Pages

```bash
cd danci-atlas
git init && git add -A && git commit -m "init: 玉釧緣對照閱讀示範"
# 建一個空倉庫（如 danci-atlas），然後：
git remote add origin https://github.com/<用戶名>/danci-atlas.git
git push -u origin main
```

然後在倉庫 **Settings → Pages → Source 選 "GitHub Actions"**，之後每次 push
自動部署到 `https://<用戶名>.github.io/danci-atlas/`。
（工作流 `.github/workflows/deploy.yml` 已備好，部署根 = 倉庫根。）

## 目錄

| 路徑 | 說明 |
|---|---|
| `index.html` + `assets/*.js` | 站點（無框架、免構建） |
| `data/yuchuanyuan/manifest.json` | 書目元數據 + 校記（16 頁 · 639 條） |
| `data/yuchuanyuan/pages/*.json` | 每頁字格坐標 + 現代文本 token |
| `data/yuchuanyuan/img/*.jpg` | 壓縮頁圖 |
| `assets/models/*.onnx` | PP-OCRv4 det/rec（現場辨識用） |
| `assets/audio/bg_loop.wav` | 古箏風配樂 loop（Karplus-Strong 合成，無版權） |
| `assets/audio/chang_pilot.wav` | 唱段示範（《再生緣》開篇 · 蔣調） |
| `tools/`, `data/*/tools/` | 數據構建腳本（源於 bshtmp 工程管線） |

## 數據管線（再生成）

數據由彈詞工程（`bshtmp`）管線導出，核心腳本 `data/yuchuanyuan/tools/build_data.py`：

1. 字格坐標：刻本 OCR 產物的 `_cells` (y0,y1) 字格區間 + 欄幾何；
2. 文字對齊：新識別流 ↔ 1987 整理本流（雙側唯一 4-gram + LIS + difflib）；
3. 現代文本 = 整理本原文（**含人工標點**），沿對齊位置插回；未對齊字以
   opencc s2t 兜底並標記（頁面以淡色虛線區分）；
4. 校記 = 兩側 s2t 歸一後仍不同的 replace 對（本示範 16 頁共 639 條）。

擴頁：改 `build_data.py --pages a:b`（需 bshtmp 工程環境）後重跑。
