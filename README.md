# tanci-proof

**明清弹词刻本智能校对与还原流水线** · An intelligent proofreading and restoration pipeline for Ming-Qing woodblock-printed *tanci* texts.

> 取像 → 制底 → 章目 → 定字 → 加标（五阶段流水线）＋ **人工裁决层**（异文校记 + 字形还原）

---

## 一、这是什么 / What this is

一条把**明清刻本（弹词）扫描件**变成**可校订正文 + 异文校记**的端到端流水线，
外加一层把「机器定不了真值」的部分**显式交给人**的裁决机制。

已跑通并交付的底本：**《榴花梦》**（清·李桂玉，360 卷）。另有《再生缘》《笔生花》
《天雨花》《再造天》《玉钏缘》《金鱼缘》等书的底稿与校记。

- 工程主线文档：[`docs/榴花梦校订工程-交接手册.md`](docs/榴花梦校订工程-交接手册.md)
- 方法与架构（对外）：[`docs/明清刻本智能校对系统-产品说明.md`](docs/明清刻本智能校对系统-产品说明.md)
- 工具链抽象设计：[`docs/通用校对工具链.md`](docs/通用校对工具链.md)

---

## 二、五阶段流水线

| 阶段 | 内容 | 输出 |
|---|---|---|
| **0 取像** | PDF / DjVu → 页面位图 | 29,995 页位图（双通路：DjVu 直渲 + PDF 光栅化） |
| **1 制底** | 页面位图 → 每页「单元序列」（无标点） | 563,403 单元 |
| **2 章目** | 页级元数据 → 回目 / 卷次边界 | 32/32 回目收口，册序已纠正 |
| **3 定字** | 异体字 / 简繁 / 噪声规范化 | 可复用的底稿，换模型分钟级重跑 |
| **4 加标** | 无标点单元 → 带标点成品 | 《榴花梦-機械校對版.txt》607,642 行 |
| **★ 5 裁决** | 双源差异 + 字形歧义 → **真值 A/B/U** | 异文校记 22,012 条裁决包 + 字形 3,443 处批次 |

★ 阶段 5 与前四阶段**完全解耦**，可逐本书复制。

---

## 三、核心方法论结论

这些结论都是**实测否证**出来的，不是设计假设。

### 3.1 版心三元组：本项目最重要的发现

每页版心含「**书名款 + 卷次 + 回号**」三元素，位置不固定（页首/页中/页尾皆有），
必须**以书名款为锚点**定位；再以**三源交叉**（正文回目行 / 目录联句 / 版心回号）互证。

### 3.2 誊印影印本不能作底本，只能作异文证据

对《榴花梦》全书实测：**誊印 OCR 丢了 22% 的汉字**（3,706,489 vs 1998 排印本的 4,769,583），
缺字**散布在行内**（行中占 70.3%）⇒ 是真丢字、不可恢复。
⇒ **校订本正文 = 1998 排印本；誊印异文入校记。**

### 3.3 「产物内部自洽 ≠ 产物正确」

最贵的一次教训：字典 `pending_dn[idx]` 用**行内下标**作键却**跨行累积**
⇒ 后一行的「下句」覆盖前一行 ⇒ **《再生缘》31,488 联几乎全错（99.1%）**，
而**常规验收全部漏过**（联形只查长度、标点只查标点、引用只查存在、文本一致性也照样通过）。

⇒ 由此定下两条铁律：
1. **跨行累积的字典，键必须含行号**；
2. **验收必须有一项「回到源文独立复核」**——不能只验管道自洽。

### 3.4 对齐架构的三次失败

`对角线投票` → `册级全局单调 DP` → **`卷结构先验 + 实测锚点`**（定稿）。
判据一致性铁律：**refit（重定位）判据必须与初次拟合同口径**
——用不保序的 `multiset_score` 配 LCS 的 DP 会造成 **10,602 行整体右移 +1**。

---

## 四、人工裁决层（本仓库最不一样的部分）

当「模型的准确率」不是瓶颈时，继续训模型是错的方向。

| 待裁决的量 | 规模 | 机器能给 | 机器**给不了** |
|---|---|---|---|
| **异文**（刻本 ≠ 整理本） | 22,012 条 | 候选 + 可疑度排序 | 「刻本上原本刻的是哪个字」 |
| **字形定性**（歧义字） | 3,443 处 | 定位到字 + 证据图 | 「刻的是俗体（云）还是繁体（雲）」 |

两者都是**视觉判断**，不是统计问题 ⇒ 正确投入是**证据呈现 + 判定流程**。

### 4.1 按字形分批

同一字形聚成一批，**一批一个判断口径** ⇒ 可分派、可并行、可复核。
《玉钏缘》780 处 + 《金鱼缘》2,663 处**跨书合并**成 **122 批 / 3,443 处**。

### 4.2 证据图分两种形态（由版面决定）

| 底本 | 证据图 | 定位方式 |
|---|---|---|
| 逐字可切（排印本、单源整理本） | **单字放大** | 按字数比例切 x/y，等分线已目视验证逐字对齐 |
| 栏内字距≈0、墨迹连片（刻本） | **整栏窗口**（目标字居中，上下各 7 字） | 栏 OCR 文本 → 字序 → **墨迹范围内均分** |

★ 两条铁律：均分必须在**真实墨迹上下界**内做（OCR 检测框含空白 ⇒ 累积偏 1 字）；
栏文本**含标点**且**每个字符（含标点）都占一格** ⇒ 均分按**总字符数**算。

### 4.3 可疑度排序

用 **748 条人工判定**当独立标签反推权重 ⇒ **AUC 0.644**。
★ **「模型答 A」几乎是个反向指标**（与人工不一致率 **84.1%**，答 B 仅 22.1%）——
因为候选 A 本身就是 OCR 那个字，模型被它锚定 ⇒ 系统性答 A ⇒ 系统性错。

### 4.4 交付形态：单文件离线工作台

`work/d_adjudicate/workbench.html` —— 单文件 HTML，数据以 `<script>` 挂载（**无 fetch**）
⇒ **无 CORS、`file://` 双击即可用、不联网**。

- 判定口径：[`work/d_adjudicate/MANUAL.md`](work/d_adjudicate/MANUAL.md)
- 使用说明：[`work/d_adjudicate/使用说明.md`](work/d_adjudicate/使用说明.md)
- 交付报告：[`work/d_adjudicate/WORKBENCH_D18_REPORT.md`](work/d_adjudicate/WORKBENCH_D18_REPORT.md)

---

## 五、已交付结果（以《榴花梦》为例）

| 指标 | 数值 |
|---|---|
| 校订本正文 | 684,792 行 / 17.7 MB，**逐行恒等于底本（零污染）** |
| 机械校对版（带标点） | 607,642 行 / 607,053 句，七言率 46.98% |
| 卷标序列 | 3,273 / 3,273 **逐条一致** |
| 底本标点直取率 | **87.86%**（段级） |
| 行级对齐率 | **94.08%**；内容顺序单调违例 **0** |
| 校记强锚定异文 | 30,263 条；全量差异表 441,215 行 |
| 人工抽检讹字率 | **92%**（26 例中 24 例为 OCR 讹字，非版本异文） |

> ★ **每一项质检都不依赖「抽样目测」**——都是「1998 侧 ↔ 成品」的逐条全量比对，
> 可随时复跑验证。

---

## 六、目录结构

```
.
├── README.md                本文件
├── requirements.txt         第三方依赖声明
├── config_paths.py          ★ 路径配置层——所有脚本的唯一路径真源（clone 后可复现的关键）
├── *.py                     98 个核心脚本（核心最终产物，见下）
├── submission/              ★ 自包含算法演示包——复制走即可运行，不需 clone 本仓库
│   ├── demo.py                 一键演示（LCS / 列序 / 级联校验）
│   ├── lhm_sim2.py / ocr_reorder.py / couplet_source_check.py
│   ├── sample_source.txt       合成样例
│   └── README.md
├── docs/                    7 篇手册与设计文档
│   ├── 榴花梦校订工程-交接手册.md        ← 工程主线（自包含）
│   ├── 明清刻本智能校对系统-产品说明.md   ← 对外方法与评测
│   ├── 通用校对工具链.md                 ← 五阶段抽象 + 人工裁决层（§十）
│   └── 训练材料选型决策.md / 回目重建技术文档.md / LLM通道接入指南.md / 交接提示词.md
├── work/d_adjudicate/       ★ 人工校字工作台（单文件 HTML + 数据 + 3443 张证据图 + 回归脚本）
└── (本机专有，不入库)        books/ models/ djvu_work/ pdata*/ ...
```

### 根目录 98 个核心脚本（按阶段）

| 阶段 | 脚本 |
|---|---|
| 公共库 | `bookkit.py` `book_registry.py` `paths.py` `zhconv.py` `huifix.py` `hui_global.py` `couplet_source_check.py` `tanci_rules.py` … |
| 取像/制底 | `djvu_render.py` `djvu_split.py` `rebuild_scans.py` `bsocr_run.py` `ocr_reorder.py` `ocr_rerun_reorder.py` `ocr_tyh_jie_mp.py` `jie_grid.py` … |
| 章目/回目 | `build_hui_patch.py` `hui_patch_apply.py` `banxin_meta.py` `hui_authority.py` `tyh_toc.py` `tyh_chapters.py` `lhm_vol_anchor.py` … |
| 对齐主线 | `lhm_align_row7.py` `lhm_align_dp11.py` `lhm_align_mono11.py` `lhm_align_reloc.py` `lhm_split_longrows.py` `lhm_split_rescue.py` … |
| 定字/加标 | `prep_punct_data6.py` `train_punct_bert.py` `bert_fast.py` `punct_decide.py` `verse_layer.py` `trad_scan.py` `trad_diff.py` … |
| 成品生成 | `build_lhm_teng3.py` `build_lhm_fill_table2.py` `lhm_make_product6.py` `build_final.py` `build_d_llm_adjudicate.py` … |
| 质检/验收 | `qc_all_books.py` `qc_lhm_product.py` `verify_teng3_delivery.py` `verify_couplets_from_source.py` … |

> 另有 652 个 `probe_*` / `diag_*` / `test_*` / 迭代版脚本**保留在本机但不入库**——
> 它们是过程性探针与一次性实验，不是最终产物（本地一份没删，git 历史 `e5ac833` 中可随时取回）。

### 六·一、复现指南：本机可用 → 别机可复现

根目录的 98 个脚本**已全部去掉硬编码的本机路径**（原 84 个脚本里的 `D:\...`），
统一走 `config_paths.py`。因此 clone 到任意机器后，脚本会自动适应新位置。

```bash
# 1) 装依赖
pip install -r requirements.txt

# 2) 配置数据根（扫描件/OCR原文/成品不入库，见 §七）
#    别机把数据放到任意目录后，设环境变量即可，无需改任何脚本：
export TANCI_DATA="/path/to/your/books"      # Windows: set TANCI_DATA=...
# 仓库根一般不设——脚本用 __file__ 自动定位；确需迁移才设 TANCI_BASE

# 3) 验证路径解析（不访问数据，纯打印）
python config_paths.py

# 4) 全量流水线 / 质检按各脚本 main() 的 argparse 运行
```

**想在别的机器上看算法跑通、又不想准备 15.9 GB 数据？** 用自包含演示包：

```bash
cd submission && python demo.py       # ⇒ ALL DEMOS PASSED
```

`submission/` 复制走即可，**不依赖本仓库**——它是根目录算法的独立切片，
三个演示（位并行 LCS / OCR 列序纠正 / 源文级联校验）均带断言，可验证、可交作业。

---

## 七、仓库不含什么 / What is NOT in this repo

以下内容**全部留在本机**，按 `.gitignore` 排除（合计约 15.9 GB）：

| 类别 | 目录 | 为什么排除 |
|---|---|---|
| 扫描件与 OCR 原文 | `books/` `djvu_work/` `pages/` | 体积 + 数字化版权 |
| 正文文本产物 | `pdata*/` `ft_out/` `trad_corpus/` | 书籍正文（版权） |
| 模型权重 | `models/` `*.pt` `*.onnx` `*.pkl` | 体积（6.5 GB） |
| 页面图 / 旧版全量证据 | `work/d_adjudicate/zoom_all/` `crops/` `glyph_crops/` | 可由脚本重建；★ **工作台所需的 3443 张证据图已入库** |
| 第三方库 | `paddleocr_repo/` `unihan/` | 外部项目 |
| 缓存与日志 | `__pycache__/` `logs/` `*.npz` | 可再生 |

⇒ **本仓库 ≈ 4348 个文件 / 58 MB**（含 3443 张证据图），全是代码、文档与工作台资产。

★ **clone 下来即可离线校字**：`workbench.html` 双击打开，证据图、批次数据、判定脚本全在其中，无需任何数据重建。

重建扫描件：`python rebuild_scans.py`（含 `--check` 自检）；
证据图重建（仅在本机证据图丢失时需要）：`python work/d_adjudicate/build_yuchuanyuan_zoom.py` / `build_jinyuan_pack.py`。

---

## 八、复现自检

工作台有固化版回归脚本（真实 Chrome + CDP，**全走 DOM 断言**）：

```bash
cd work/d_adjudicate
"/c/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --disable-gpu \
  --no-sandbox --user-data-dir="$PWD/_fv2" --remote-debugging-port=9376 \
  --window-size=1600,1050 "file:///$PWD/workbench.html" &
node verify_workbench.js 9376 wbcheck
# ⇒ 22/22 通过，0 控制台错误
```

★ 两个前置条件（否则会验到旧状态）：先 `about:blank` 再导航目标页；
并开 `Network.setCacheDisabled`（Chrome 会缓存 file:// 的 HTML）。

---

## 九、许可 / License

**未声明开源许可（No license）**——保留所有权利。
仓库内含第三方组件与受版权保护的底本衍生材料，仅供个人研究与备份使用。
