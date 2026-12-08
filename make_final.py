"""《繡像筆生花-機械校對版》生成管線（主線）。

輸入：
  - ocr_cht/pXXXX.json   繁體模型 OCR（每欄：文本 + 框 + 分數）
  - 幾何留白分析（同一欄框內做墨跡投影）
  - punct_multi.npz      標點判別模型（多語料訓練）

處理階段：
  A. 欄級重組      —— 上下欄、右起順序
  B. 噪聲清理      —— 去拉丁字母/符號/誤識標點
  C. 異體字規範    —— Unihan kSemanticVariant/kZVariant
  D. 繁簡統一      —— 統一為繁體（原書面貌）
  E. 幾何斷句      —— 墨跡留白切分出句讀單元
  F. 標點重建      —— 標點模型 + 韻文交替規則
  G. 韻散分離排版  —— 韻文獨行成句、散文成段、全角縮排

輸出：D:\\文稿夹\\新书\\繡像筆生花-機械校對版.txt
"""
import os
import config_paths as _cfg
import os, sys, json, re, time, math
from collections import Counter, defaultdict
import pagekind
import huifix
import punctfeat
import longsplit

BASE = _cfg.BASE
OUTDIR = _cfg.NEWBOOK
OCR_DIR = os.path.join(BASE, "ocr_cht")
PDF = os.path.join(_cfg.NEWBOOK, r"繡像筆生花-邱心如.pdf")

HAN_RE = re.compile(r"[\u3400-\u9fff]")
CONF_SCALE = 2.4
WORK_SCALE = 4.0


# ============ 阶段 B: 噪声清理 ============
NOISE_CHARS = set("_~－-⊥|/\\<>[]{}*#@^`'\"|")
LATIN_NOISE = set("YHRCTpdifgjklmwzqvu")
PUNCT_NOISE = set("·．.～…﹏＿—～")


def clean_text(s, aggressive=True):
    out = []
    for ch in s:
        if ch in NOISE_CHARS or ch in PUNCT_NOISE:
            continue
        if aggressive and ch in LATIN_NOISE:
            continue
        if ch == " ":
            continue
        out.append(ch)
    return "".join(out)


# ============ 阶段 E: 几何留白断句 ============
def ink_runs(prof):
    runs = []
    inrun = False
    for i, v in enumerate(prof):
        if v > 0 and not inrun:
            s = i; inrun = True
        elif v == 0 and inrun:
            runs.append((s, i)); inrun = False
    if inrun:
        runs.append((s, len(prof)))
    return runs


def bimodal_threshold(gaps, min_gap=10):
    """用 Otsu 在间隙分布上找双峰分界。

    原公式（中位数 × 倍率）在间隙分布单一时会失效，
    导致所有间隙都不达标 -> 整栏被当成一个单元。
    """
    g = np.array([x for x in gaps if x > 0], dtype=float)
    if len(g) == 0:
        return min_gap
    if len(g) < 6:
        # 样本太少：用相对当前栏的字间距估计
        return max(min_gap, float(np.median(g)) * 1.6)
    # Otsu
    hist, edges = np.histogram(g, bins=32)
    centers = (edges[:-1] + edges[1:]) / 2
    w = hist.astype(np.float64); tot = w.sum()
    if tot == 0:
        return min_gap
    cs = np.cumsum(w); cm = np.cumsum(w * centers)
    mT = cm[-1]
    denom = cs * (tot - cs)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = np.where(denom > 0, (mT * cs / tot - cm) ** 2 / denom, 0.0)
    k = int(np.argmax(sigma))
    thr = float(centers[k])
    # 兜底：阈值不应超过 P90
    thr = min(thr, float(np.percentile(g, 90)))
    # 若阈值 <= 中位数，说明没有明显双峰 -> 退回中位数×1.8
    med = float(np.median(g))
    if thr <= med:
        thr = med * 1.8
    return max(min_gap, thr)


import numpy as np


def split_units(strip, text):
    """把栏条带按留白切成句读单元，返回 [(文本, 字数)]。"""
    if strip.shape[1] >= strip.shape[0]:
        prof = (strip < 150).sum(axis=0)
    else:
        prof = (strip < 150).sum(axis=1)
    runs = ink_runs(prof)
    if len(runs) < 2:
        return [(text, len(text))]
    gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
    thr = bimodal_threshold(gaps)
    bounds = []
    st = 0
    for i, g in enumerate(gaps):
        if g >= thr:
            bounds.append((st, i + 1))
            st = i + 1
    bounds.append((st, len(runs)))
    chars = [c for c in text if not c.isspace()]
    n = len(chars)
    if n == 0:
        return []
    # DP 对齐：字符 -> 墨迹段
    total_w = runs[-1][1] - runs[0][0]
    pitch = total_w / n
    n_run = len(runs)
    INF = float("inf")
    f = np.full((n + 1, n_run + 1), INF)
    bk = np.zeros((n + 1, n_run + 1), dtype=np.int32)
    f[0, 0] = 0.0
    for i in range(n):
        for j in range(n_run):
            if f[i, j] == INF:
                continue
            for k in range(1, 4):
                jj = j + k
                if jj > n_run:
                    break
                w = runs[jj - 1][1] - runs[j][0]
                cost = f[i, j] + (w / pitch - 1.0) ** 2
                if cost < f[i + 1, jj]:
                    f[i + 1, jj] = cost
                    bk[i + 1, jj] = j
    best_j, best_v = n_run, INF
    for j in range(n_run + 1):
        if f[n, j] < best_v:
            best_v, best_j = f[n, j], j
    if best_v == INF:
        # 退化：按段数比例分配
        sizes = [b - a for a, b in bounds]
        tot = sum(sizes) or 1
        out, pos = [], 0
        for i, s in enumerate(sizes):
            if i == len(bounds) - 1:
                out.append("".join(chars[pos:])); pos = n
            else:
                cnt = max(1, int(round(n * s / tot)))
                out.append("".join(chars[pos:pos + cnt])); pos += cnt
        return [(u, len(u)) for u in out if u]
    seg_of_char = [None] * n
    j = best_j
    for i in range(n, 0, -1):
        pj = int(bk[i, j])
        seg_of_char[i - 1] = (pj, j)
        j = pj
    out = []
    for (a, b) in bounds:
        buf = [chars[i] for i in range(n)
               if seg_of_char[i][0] is not None and seg_of_char[i][0] < b and seg_of_char[i][1] > a]
        t = "".join(buf)
        if t:
            out.append((t, len(t)))
    return out


# ============ 阶段 F: 标点重建 ============
class PunctPredictor:
    """标点预测器：加载 v6 模型（标准化 + 小批量 Adam 训练的稀疏逻辑回归）。

    特征定义与训练共用 punctfeat.py；标准化参数由模型文件带出。
    """

    def __init__(self, path=None):
        self.ok = False
        p = path or os.path.join(BASE, "punct_model_v6.json")
        if not os.path.exists(p):
            # 回退到旧模型
            p = os.path.join(BASE, "punct_model_v5.json")
            if not os.path.exists(p):
                return
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            return
        self.W = np.array(d["W"], dtype=np.float32)
        self.b = np.array(d["b"], dtype=np.float32)
        self.dim = int(d.get("dim", self.W.shape[0]))
        self.H = int(d.get("H", 4096))
        self.base_dim = int(d.get("base_dim", punctfeat.BASE_DIM))
        self.mean = np.array(d["mean"], dtype=np.float32) if "mean" in d else None
        self.std = np.array(d["std"], dtype=np.float32) if "std" in d else None
        st = d["stats"]
        self.stats = {
            "end": st["end"], "end_tot": st["end_tot"],
            "mid": st["mid"], "mid_tot": st["mid_tot"],
            "freq": st["freq"], "nostart": set(st["nostart"]),
        }
        self.labels = ["，", "。", "？", "！"]
        self.ok = True

    def _rows(self, units):
        return [punctfeat.make_row(units, i, self.stats, self.H, self.base_dim)
                for i in range(len(units))]

    def _predict(self, units):
        rows = self._rows(units)
        dim = self.base_dim + self.H
        X = np.zeros((len(units), dim), dtype=np.float32)
        for i, r in enumerate(rows):
            for j, v in r.items():
                X[i, j] = v
        if self.mean is not None and self.std is not None:
            X[:, :self.base_dim] = (X[:, :self.base_dim] - self.mean) / self.std
        z = X @ self.W + self.b
        z = z - z.max(axis=1, keepdims=True)
        P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
        return P

    def predict_all(self, units):
        """两轮迭代：第一轮无上下文，第二轮用第一轮预测作前句标点。"""
        if not self.ok or not units:
            return [(t, "。") for t, _ in units]
        cur = [(t, "") for t, _ in units]
        out = cur
        for _ in range(2):
            P = self._predict(cur)
            res = []
            for i, (t, _) in enumerate(cur):
                lab = self.labels[int(P[i].argmax())]
                if lab not in "，。！？；：、":
                    lab = "，"
                res.append((t, lab))
            cur = res
            out = res
        return out


# ============ 主流程 ============
class PageRenderer:
    _pdf = None
    _cache = {}

    @classmethod
    def get(cls, page_no):
        if page_no in cls._cache:
            return cls._cache[page_no]
        if cls._pdf is None:
            import pypdfium2 as pdfium
            cls._pdf = pdfium.PdfDocument(PDF)
        pil = cls._pdf[page_no - 1].render(scale=WORK_SCALE).to_pil().convert("L")
        rot = np.array(pil.rotate(90, expand=True))
        if len(cls._cache) > 2:
            cls._cache.pop(next(iter(cls._cache)))
        cls._cache[page_no] = rot
        return rot


def order_columns(items, page_w, page_h):
    """按原书阅读顺序排列识别框。

    版面事实（原页竖排）：
      - 原页竖栏从右向左读（栏序 = 右起）
      - 每栏被中间的版心线分成「上块」「下块」，阅读时上块先、下块后
      - OCR 把上块/下块识别成两个独立框

    坐标映射（页旋转 90° 后）：
      rx = 原页纵向位置（原 y）  -> 上块 rx 小，下块 rx 大
      ry = 1005 - 原页横向位置    -> ry 小 = 原页更靠右 = 更先读

    所以：先按 ry 聚成竖栏（ry 升序 = 右起），栏内按 rx 升序（上块先）。
    """
    if not items:
        return []
    # 按 ry 聚类成竖栏：相邻框的 ry 中心差小于阈值则同一栏
    items = sorted(items, key=lambda i: (i["ry0"] + i["ry1"]) / 2)
    cols = []
    cur = [items[0]]
    for it in items[1:]:
        c = (it["ry0"] + it["ry1"]) / 2
        p = (cur[-1]["ry0"] + cur[-1]["ry1"]) / 2
        if abs(c - p) <= 0.6 * max(it["ry1"] - it["ry0"], 1) + 4:
            cur.append(it)
        else:
            cols.append(cur); cur = [it]
    cols.append(cur)
    # 栏序 = 右起（ry 升序，簇已按 ry 排好）；栏内上块先（rx 升序）
    out = []
    for col in cols:
        out.extend(sorted(col, key=lambda i: i["rx0"]))
    return out


def process_page(page_no, punct_pred, fixer, verbose=False):
    """处理一页，返回 [(单元文本, 标点)] 列表。"""
    cf = os.path.join(OCR_DIR, f"p{page_no:04d}.json")
    if not os.path.exists(cf):
        return None
    d = json.load(open(cf, encoding="utf-8"))
    items = d.get("items", [])
    if not items:
        return []
    rot = PageRenderer.get(page_no)
    H, W = rot.shape
    k = WORK_SCALE / CONF_SCALE
    ordered = order_columns(items, d.get("W", 0), d.get("H", 0))

    # ---------- 页面类型分流 ----------
    kind = pagekind.classify_page(items)

    if kind == "title":
        # 题名页：整框保留，不做留白切分（大字竖排会被切碎）
        out = []
        for it in ordered:
            t = clean_text(it.get("text", ""))
            if t:
                out.append((t, ""))
        return out

    if kind == "toc":
        # 目录页：按回目号重建「第N回 + 回目联句」
        toc = pagekind.build_toc(ordered)
        out = []
        for hui, segs in toc:
            if hui:
                out.append((hui, ""))
            for s in segs:
                out.append((s, ""))
        return out

    if kind == "portrait":
        # 绣像页：人名题签按行合并
        return pagekind.merge_portrait(items)

    # ---------- 正文页：几何留白断句 ----------
    all_units = []
    for it in ordered:
        text = clean_text(it.get("text", ""))
        if not text:
            continue
        x0 = max(0, int(it["rx0"] * k)); x1 = min(W, int(it["rx1"] * k))
        y0 = max(0, int(it["ry0"] * k)); y1 = min(H, int(it["ry1"] * k))
        if x1 - x0 < 20 or y1 - y0 < 5:
            all_units.append((text, len(text)))
            continue
        strip = rot[y0:y1, x0:x1]
        us = split_units(strip, text)
        all_units.extend(us)
    # 标点
    if punct_pred and punct_pred.ok and all_units:
        labeled = punct_pred.predict_all([(t, "") for t, _ in all_units])
    else:
        labeled = [(t, "。" if len(t) == 7 else "，") for t, _ in all_units]

    # 长单元按七言韵句再切（弹词韵文连排占满一列时列内无留白）
    labeled = longsplit.refine_long_units(labeled, punct_pred)

    # 回目号纠错（士->十 / 子->三 / 大->八 / 於->二 / 1->一）
    labeled = [(huifix.fix_hui_numbers(t), p) for t, p in labeled]
    return labeled


# ============ 阶段 G: 韵散分离与排版 ============
RE_HUI = re.compile(r"^第[0-9一二三四五六七八九十百零两]+回")
RE_CHAP = re.compile(r"^第[0-9一二三四五六七八九十百零两]+回\s*(.*)$")


def render_output(units_per_page, out_path, title_note):
    """把逐页单元流渲染成带标点的文本。

    排版规则（参照《再生缘》体例）：
      - 韵文（7 字单元）：每句独立一行，缩进 2 全角空格
      - 散文（多字单元）：连续成段，缩进 2 全角空格，段末以「。」收束
      - 回目：独立成行，居中不加缩进
    """
    lines = []
    buf = []          # 当前散文段缓冲
    verse_run = []    # 当前连续韵文组

    def flush_prose():
        if buf:
            s = "".join(t + p for t, p in buf)
            lines.append("　　" + s)
            buf.clear()

    def flush_verse():
        if verse_run:
            for t, p in verse_run:
                lines.append("　　" + t + p)
            verse_run.clear()

    for page_no, labeled in units_per_page:
        for text, punct in labeled:
            t = text.strip()
            if not t:
                continue
            if RE_HUI.match(t):
                # 回目标题：独立成行，不加缩进
                flush_prose(); flush_verse()
                lines.append(t)
                continue
            if not punct:
                # 题名页 / 目录页：无标点单元，各自成行
                flush_prose(); flush_verse()
                lines.append("　　" + t)
                continue
            if len(t) == 7:
                flush_prose()
                verse_run.append((t, punct))
                continue
            flush_verse()
            buf.append((t, punct))
            if punct == "。":
                flush_prose()
    flush_prose(); flush_verse()

    header = [
        "【機械校對版說明】",
        f"本稿以《繡像筆生花-邱心如.pdf》（1319 頁影印本，繁體豎排）為底本，",
        "經繁體中文 OCR 模型（chinese_cht_PP-OCRv3）逐頁識別，",
        "並依原書「字間留白」的分句痕跡重建句讀、補入標點，",
        "再以明清白話小說與彈詞《再生緣》等校本統計的標點模型校訂標點類型。",
        "",
        "與《全文整理》版的差異：",
        "　一、識別模型由簡體改為繁體，修正大量因字形誤判而生的繁簡混雜；",
        "　二、按原書留白斷句，恢復被合併的句界；",
        "　三、依彈詞體例（韻文「，。」交替）統一標點；",
        "　四、清理誤識的標點、拉丁字母與雜符號。",
        "",
        "仍屬機器識別，繁簡異體與形近字錯誤在所難免，引用前請核對影印原件。",
        "",
        "————————————————————————",
        "",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(header))
        f.write("\n".join(lines))
        f.write("\n")
    return len(lines)
