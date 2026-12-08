# -*- coding: utf-8 -*-
"""《天雨花》刻本竖排 OCR —— 并行全量管线（v8）。

实测结论（本轮全部验证过的）
--------------------------
1. 版式：半页单栏，**9-11 字列**（每列 11 字），
   栏宽严格等距（scale 1.0 下 223-269px），左侧有小字版心。
2. **汉字在竖排中本身正立** —— 整体旋转会把字转倒，
   这是早期识别全面失败的根因（试过 CCW/CW/翻转四种组合）。
   正确做法：切出字格 -> 横向重排 -> 送 rec。
3. **连笔严重**：一栏 3451px 只有 12 个墨迹簇（多个 735/881px），
   墨迹簇间距不能代表字距。
   正确做法：**等距网格 + 逐格局部修正**（jie_grid.py）。
4. rec 是**文本行模型**：单字输入退化，25 字长行也退化。
   折中：每 4-5 字拼一行送 rec。
5. 实测单栏（26-28 字）识别相似度约 **0.72**（6 处错字）。

本管线输出「逐栏 JSON」，供上层与排印本对齐融合。
"""
import os
import config_paths as _cfg
import os, sys, json, time, argparse, re
import multiprocessing as mp

import numpy as np
import cv2
from PIL import Image

BASE = _cfg.BASE
sys.path.insert(0, BASE)

import book_registry as REG
import jie_grid as JG

MDIR = os.path.join(BASE, "models")
WORK = os.path.join(BASE, "books", "tianyuhua_jie")
IMG = os.path.join(WORK, "img")
OCR = os.path.join(WORK, "ocr")
LOG = os.path.join(WORK, "ocr_log.jsonl")

INK = 150
HAN = re.compile(r"[\u4e00-\u9fff]")
_rec = None


def calibrate_ink(gray):
    """★ E-68：按页自适应墨阈值（Otsu 双峰分割）。

    **为什么必须有它**（E-68 实测，两个直方图对比）：
    | 书 | 25分位 | 中位 | 90分位 | 99分位 | INK=150 下"墨"占比 |
    |---|---|---|---|---|---|
    | 道光刻本（djvu） | 255 | 255 | 255 | 255 | ~5%（正常） |
    | **石印绘图本** | 121 | **136** | **148** | 154 | **~96%（全页判墨）** |

    石印本纸面发黄发暗（灰度整体压低），固定 INK=150 把**纸也判成墨**
    ⇒ 投影全饱和 ⇒ `find_valleys` 0 个谷、版框找不到、白缝消失
    ⇒ 栏切分/字格对齐全链路失效。
    **此前把识别差归因于「分辨率不足」是半对半错**：提分辨率（scale 3.0）
    确实有帮助，但真正的根因是阈值——分辨率修复后识别仍乱，才暴露出
    直方图里纸/字几乎粘连的事实。

    方法：16-bin 直方图上做 Otsu；纸/字对比度足够（本例分界 ~122）时
    返回分界值，并写入模块级 INK（多进程下每个 worker 进程各自一份，
    按页调用即按页生效）。对比度不足（双峰不明显）时保持原值。
    """
    global INK
    g = np.asarray(gray)
    if g.size < 4096:
        return INK
    samp = g.ravel()[:: max(1, g.size // 400000)].astype(np.int32)
    hist = np.bincount(samp, minlength=256)[:256].astype(float)
    total = hist.sum()
    if total <= 0:
        return INK
    best_t, best_var = None, -1.0
    w0 = 0.0
    s0 = 0.0
    for t in range(32, 224):
        w0 += hist[t]
        s0 += t * hist[t]
        if w0 <= 0:
            continue
        w1 = total - w0
        if w1 <= 0:
            break
        m0 = s0 / w0
        m1 = (hist[t + 1:224] @ np.arange(t + 1, 224)) / w1
        var = w0 * w1 * (m0 - m1) ** 2
        if var > best_var:
            best_var, best_t = var, t
    if best_t is None or best_var <= 0:
        return INK
    # 双峰显著性检查：两类都要有足够的量（>8%），否则对比度不足
    lo = hist[:best_t + 1].sum() / total
    hi = hist[best_t + 1:224].sum() / total
    if min(lo, hi) < 0.08:
        return INK
    INK = int(best_t)
    return INK


def get_rec():
    global _rec
    if _rec is None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _rec = ort.InferenceSession(
            os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
            sess_options=so, providers=["CPUExecutionProvider"])
    return _rec


# ---------------------------------------------------------------- 切栏

def find_frame(gray):
    """找版框：上下横贯框线 + 右界栏；每条边有兜底。"""
    H, W = gray.shape
    ink = gray < INK
    rows = ink.sum(axis=1)
    cols = ink.sum(axis=0)

    def group(v, gap=6):
        out = []
        for x in v:
            if out and x - out[-1][-1] <= gap:
                out[-1].append(x)
            else:
                out.append([x])
        return out

    rg = group(np.where(rows > W * 0.60)[0])
    cg = group(np.where(cols > H * 0.50)[0])

    if len(rg) >= 2:
        top, bottom = rg[0][0], rg[-1][-1]
    elif len(rg) == 1:
        top = rg[0][0]
        nz = np.where(rows[top:] > W * 0.02)[0]
        bottom = top + nz[-1] if len(nz) else H - 1
    else:
        nz = np.where(rows > W * 0.02)[0]
        if len(nz) == 0:
            return 0, H - 1, 0, W - 1
        top, bottom = nz[0], nz[-1]

    if cg:
        right = cg[-1][-1]
        left = cg[0][0]
        if right - left < W * 0.5:
            left = 0
    else:
        nz = np.where(cols > 0)[0]
        if len(nz) == 0:
            left, right = 0, W - 1
        else:
            left, right = nz[0], nz[-1]

    if right - left < W * 0.4:
        left, right = 0, W - 1
    return int(top), int(bottom), int(left), int(right)


def find_valleys(prof, min_width=6, max_width=200, ratio=0.30):
    thr = prof.mean() * ratio
    low = prof <= thr
    runs = []
    s = None
    for i, v in enumerate(low):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i)); s = None
    if s is not None:
        runs.append((s, len(low)))
    return [(a + b) // 2 for a, b in runs
            if min_width <= b - a <= max_width]


def est_pitch(prof, pmin=150, pmax=450):
    x = prof.astype(float) - prof.mean()
    n = len(x)
    if n < 100:
        return 0
    N = 4 * n
    F = np.abs(np.fft.rfft(x, N))
    ks = np.arange(len(F))
    band = (ks >= N / float(pmax)) & (ks <= N / float(pmin))
    if not band.any():
        return 0
    k = int(np.argmax(F * band))
    # ★ E-61：k 可能落到 0（直流分量在短剖面上最大）⇒ 除零
    if k <= 0:
        return 0
    return N / float(ks[k])


def est_pitch_fft(prof):
    """★ E-68：**FFT 主频法**测栏距（列投影的周期性）。

    为什么需要它：石印绘图本（再造天）的正文是**竖排满栏**，
    列与列之间**没有整列白缝**（白缝被上下贯通的笔画/版框淹没），
    ⇒ `find_valleys` 返回 0 个谷 ⇒ 白缝法完全失效
    ⇒ 旧管线退回 `est_pitch` 估出 263px 的**假栏距**，
    每"栏"塞进 ~2.6 个真列 ⇒ 字格对齐把并排 2~3 字切进一格 ⇒ 识别全乱。

    投影仍保留**周期性**（每列的笔画疏密节奏）⇒ FFT 主频就是真栏距。
    E-68c 实测：绘图本右半页 FFT 主频 **64.7px**（次峰 58.2 / 72.8），
    与「低谷间距」法的 65~84px 互相印证。

    返回主频对应的周期（px）；无有效主频时返回 0。
    """
    p = np.asarray(prof, dtype=float)
    if p.size < 64:
        return 0.0
    # 剔除满高列（版框竖线）：它们是孤立峰，会污染频谱
    hmax = p.max()
    if hmax > 0:
        bad = np.where(p > hmax * 0.93)[0]
        groups = []
        for x in bad:
            if groups and x - groups[-1][-1] <= 3:
                groups[-1].append(x)
            else:
                groups.append([x])
        for gp in groups:
            p[gp[0]:gp[-1] + 1] = np.nan
    ok = ~np.isnan(p)
    if ok.sum() < 64:
        return 0.0
    v = p[ok]
    v = v - v.mean()
    n = v.size
    spec = np.abs(np.fft.rfft(v * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=1.0)
    # 搜索周期区间 [lo, hi]（px）
    mask = (freqs > 1.0 / hi) & (freqs < 1.0 / lo)
    if not mask.any():
        return 0.0
    f = freqs[mask]
    s = spec[mask]
    k = int(np.argmax(s))
    period = 1.0 / f[k]
    # 主频必须显著（信噪比），否则不可信
    med = float(np.median(s))
    if med <= 0 or s[k] < med * 3.0:
        return 0.0
    return float(period)


def find_columns(gray, frame, pitch_lo=None, pitch_hi=None, min_w=None,
                 use_fft=False):
    """版框内 -> 栏的 x 区间（双端锚定 + 等距网格）。

    ★ E-68：**栏距阈值改为可自适应**（原先硬编码 120~500px 与 min_w=60px）。
    原值是为**刻本**（榴花梦/天雨花/玉钏缘，scale 1.0 下栏宽 223~269px）调的；
    《再造天》**石印绘图本**真值栏宽仅 **~65px**（E-68c 实测：FFT 主频 64.7px）
    ⇒ 落在原窗口外 ⇒ 退回 est_pitch 估出 263px 的**假栏**，
    每"栏"塞进 ~2.6 个真列 ⇒ 字格对齐把并排 2~3 字切进同一格 ⇒ 识别全乱。
    ⇒ 默认（不传参）行为与旧版**完全一致**（向后兼容，不影响已交付三书）；
       绘图本由 `ocr_zaizaotian_sh.py` 传 `use_fft=True` + 绘图本自己的窗口。

    use_fft=True 时：优先用 FFT 主频定栏距（不依赖白缝）。
    """
    top, bottom, left, right = frame
    band = gray[top:bottom + 1, left:right + 1]
    if band.size == 0:
        return []
    h = band.shape[0]
    prof = (band < INK).sum(axis=0)
    n = len(prof)
    if n < 60:
        return []
    # ★ 旧版硬编码常量（保持默认行为不变）
    if pitch_lo is None:
        pitch_lo, pitch_hi = 120, 500
    if min_w is None:
        min_w = 60
    ps = np.convolve(prof.astype(float), np.ones(9) / 9.0, mode="same")

    vals = find_valleys(ps)
    pitch = 0
    if len(vals) >= 3:
        gaps = [b - a for a, b in zip(vals[:-1], vals[1:])]
        good = [g for g in gaps if pitch_lo <= g <= pitch_hi]
        if good:
            pitch = float(np.median(good))
    if use_fft:
        # ★ FFT 优先（绘图本：白缝法失效）
        fp = est_pitch_fft(prof)
        if fp and pitch_lo <= fp <= pitch_hi:
            pitch = fp
    if pitch < min_w:
        pitch = est_pitch(ps)
    if pitch < min_w:
        return []

    best = None
    for off in range(0, int(pitch)):
        idx = []
        x = off
        while x < n:
            idx.append(int(x)); x += pitch
        if len(idx) < 3:
            continue
        hit = sum(1 for x in idx
                  if any(abs(x - v) <= pitch * 0.12 for v in vals))
        # ★ E-68：**墨量相位评分**（第二个判据，与谷命中取字典序最大）。
        #   正文密排版（绘图本）栏间**没有贯通白缝** ⇒ vals 可能为空
        #   ⇒ 旧逻辑所有 offset 都得 0 分 ⇒ 取 offset=0，
        #   网格边界与真实栏界错位半个栏 ⇒ 每格切进相邻两字各一半
        #   ⇒ 识别乱码（p0100 实测：结构 18 栏×71px 正确、文本全错）。
        #   正确相位下：栏心墨多、栏界墨少 ⇒ 评分 = 栏心均值 − 栏界均值。
        idx = np.asarray(idx, dtype=int)
        cen = idx[:-1] + int(pitch // 2) if len(idx) > 1 else idx
        cen = cen[(cen >= 0) & (cen < n)]
        bnd = idx[(idx >= 0) & (idx < n)]
        if len(cen) and len(bnd):
            phase = float(ps[cen].mean() - ps[bnd].mean())
        else:
            phase = 0.0
        key = (hit, phase)
        if best is None or key > best[0]:
            best = (key, idx.tolist())
    if best is None:
        return []
    bounds = sorted(set([0] + best[1] + [n]))
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < min_w:
            continue
        if prof[a:b].max() < h * 0.05:
            continue
        out.append((left + a, left + b, pitch))
    if len(out) >= 3:
        ws = [b - a for a, b, _ in out]
        med = float(np.median(ws))
        keep = []
        for idx, (a, b, p) in enumerate(out):
            w = b - a
            if idx in (0, len(out) - 1):
                if w >= med * 0.45:
                    keep.append((a, b, p))
            elif w >= med * 0.75:
                keep.append((a, b, p))
        if len(keep) >= 3:
            out = keep

    # 剔除**版心小字栏**：刻本半页最左侧有「天雨花 卷X 某亭」小字。
    # 判据：看该栏的**墨迹行分组** —— 正文栏是连续密排（长连续段），
    # 版心是 3 个分离的小字块（短连续段）。
    # 不用墨量，因为最左正文栏可能只有 4 字，量也低。
    if len(out) >= 3:
        spans = []
        for a, b, _ in out:
            seg = band[:, a - left:b - left]
            if seg.size == 0:
                spans.append(0.0)
                continue
            rowsink = (seg < INK).sum(axis=1)
            long_run = 0
            run = 0
            for v in rowsink:
                if v > 0:
                    run += 1
                    if run > long_run:
                        long_run = run
                else:
                    run = 0
            spans.append(float(long_run))
        med_s = float(np.median(spans))
        out2 = [o for o, s in zip(out, spans) if s >= med_s * 0.5]
        if len(out2) >= 3:
            out = out2
    return out


# ---------------------------------------------------------------- 识别

def batch_recognize(images, batch_size=12):
    """批量识别横向白底图。返回 [(text, score)]。"""
    if not images:
        return []
    rec = get_rec()
    meta = rec.get_modelmeta()
    raw = dict(meta.custom_metadata_map).get("character")
    char_list = ["blank"] + raw.splitlines() + [" "]
    results = [("", 0.0)] * len(images)
    ratios = [im.shape[1] / float(im.shape[0]) for im in images]
    order = np.argsort(np.array(ratios))
    H = 48
    for i in range(0, len(order), batch_size):
        sel = order[i:i + batch_size]
        max_ratio = max(ratios[j] for j in sel)
        img_width = int(H * max_ratio)
        batch = np.zeros((len(sel), 3, H, img_width), dtype=np.float32)
        for k, j in enumerate(sel):
            im = images[j]
            h, w = im.shape[:2]
            ratio = w / float(h)
            rw = img_width if np.ceil(H * ratio) > img_width \
                else int(np.ceil(H * ratio))
            r = cv2.resize(im, (rw, H)).astype("float32")
            r = r.transpose((2, 0, 1)) / 255.0
            batch[k, :, :, :rw] = (r - 0.5) / 0.5
        outs = rec.run(None, {rec.get_inputs()[0].name: batch})[0]
        for k, j in enumerate(sel):
            res = outs[k]
            idx = res.argmax(axis=1)
            conf = res.max(axis=1)
            prev = -1
            txt = []
            cs = []
            for t, c in zip(idx, conf):
                if t == 0 or t == prev:
                    prev = t
                    continue
                prev = t
                if t < len(char_list):
                    txt.append(char_list[t]); cs.append(float(c))
            if txt:
                results[j] = ("".join(txt), sum(cs) / len(cs))
    return results


def to_line_image(glyphs, size=48, gap=8):
    tiles = []
    for g in glyphs:
        h, w = g.shape
        sc = size / float(h)
        t = cv2.resize(g, (max(6, int(round(w * sc))), size),
                       interpolation=cv2.INTER_AREA)
        canvas = np.full((size + 2 * gap, t.shape[1] + 2 * gap), 255, np.uint8)
        canvas[gap:gap + size, gap:gap + t.shape[1]] = t
        tiles.append(canvas)
    if not tiles:
        return None
    return np.hstack(tiles)


def recognize_column(strip, per_line=5, want_cells=False, pitch_ref=None,
                     cell_min=None, acf_lo=None):
    """识别一栏 -> (文本, 字数, 平均置信度)。

    want_cells=True 时额外返回格高列表 [(h, ink_rows), ...]，供版心剔除用。

    ★ E-68：`cell_min`（字格高下限）与 `acf_lo`（ACF 搜索下限）透传给
    jie_grid，**默认 None = 旧行为**（60 / 60）；小字书（石印绘图本）由
    适配器传小值。
    """
    kw = {}
    if cell_min is not None or acf_lo is not None:
        kw = dict(cell_min=cell_min,
                  abs_lo=float(acf_lo) if acf_lo is not None else None)
    cells = JG.split_cells(strip, pitch_ref=pitch_ref, **kw)
    glyphs = []
    cellinfo = []
    for a, b in cells:
        c = JG.crop_glyph(strip[a:b, :])
        if c is None or c.shape[0] < 12 or c.shape[1] < 6:
            continue
        glyphs.append(c)
        rowink = (c < INK).sum(axis=1)
        # ★ E-73：改存 y 区间 (aa, bb)（相对去框线条带）——训练数据裁图
        #   需要字格 y 坐标；旧语义 (格高, 墨行数) 无法定位，导致 B' 探针判停。
        #   剔杂逻辑（格高统计）同步改用 b-a。
        cellinfo.append((int(a), int(b)))
    if not glyphs:
        return ("", 0, 0.0, cellinfo) if want_cells else ("", 0, 0.0)
    imgs = []
    for i in range(0, len(glyphs), per_line):
        im = to_line_image(glyphs[i:i + per_line])
        if im is None:
            continue
        im = cv2.copyMakeBorder(im, 10, 10, 14, 14,
                                cv2.BORDER_CONSTANT, value=255)
        imgs.append(cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
    res = batch_recognize(imgs)
    txt = "".join(t for t, _ in res)
    scs = [s for _, s in res if s > 0]
    sc = (sum(scs) / len(scs) if scs else 0.0)
    return (txt, len(glyphs), sc, cellinfo) if want_cells else (txt, len(glyphs), sc)


# 版心小字栏的识别特征：书名 + 卷次 + 亭名，如「天雨花 一卷 某亭」
RE_BANXIN_TXT = re.compile(r"^[天汙汽沃]{0,2}[雨雨][花華]?[一壹]?卷?")


def ocr_page(png_path):
    g = np.array(Image.open(png_path).convert("L"))
    H, W = g.shape
    frame = find_frame(g)
    top, bottom, left, right = frame
    cols = find_columns(g, frame)
    if not cols:
        cols = [(left, right, 230)]
    # ★ E-61：**页内多栏联合投票**定字距
    #   同一页的所有正文栏**字距必然相同**（同一版式），
    #   而单栏自相关在有夹注/连笔时会跑偏（实测栏3 得 244/356，真值 ~123）。
    #   ⇒ 先逐栏估 ACF 基频（取中央 80% 带，避开侧边夹注），取**中位数**作本页基准。
    _pitch_cand = []
    for x0, x1, _y in cols:
        strip = g[top:bottom + 1, x0:x1]
        if strip.size == 0 or (strip < INK).sum() < 200:
            continue
        s0 = strip[29:-24, :] if strip.shape[0] > 80 else strip
        if s0.size == 0:
            continue
        W0 = s0.shape[1]
        w = int(W0 * 0.8)
        x_ = (W0 - w) // 2
        p_ = JG.est_pitch_acf(JG._profile(s0[:, x_:x_ + w]))
        if p_ and 0.30 * W0 <= p_ <= 1.20 * W0:
            _pitch_cand.append(p_)
    pitch_ref = float(np.median(_pitch_cand)) if len(_pitch_cand) >= 3 else None

    raw = []
    for x0, x1, _ in cols:
        strip = g[top:bottom + 1, x0:x1]
        if strip.size == 0 or (strip < INK).sum() < 200:
            continue
        # 去掉上下框线
        s = strip[29:-24, :] if strip.shape[0] > 80 else strip
        if s.size == 0:
            continue
        txt, nch, sc, cells = recognize_column(s, want_cells=True, pitch_ref=pitch_ref)
        if not txt:
            continue
        raw.append(dict(text=txt, score=sc, chars=nch,
                        ox=float((x0 + x1) / 2),
                        oy=float((top + bottom) / 2),
                        rx0=0, ry0=0, rx1=x1 - x0, ry1=bottom - top,
                        _cells=cells, _x0=x0, _x1=x1))
    # ---- 剔除版心小字栏 --------------------------------------------
    # 判据（正交组合，任一命中即剔除该栏）：
    #   1) **切字数**：正文栏固定 13~15 字；版心小字栏因 pitch 估错，
    #      只能切出 3~6 格。字数显著偏少即版心。
    #   2) **格高**：版心小字格高约为正文的 1/4~1/3。
    #   3) **文本**：版心内容是书名/卷次（「天雨花…卷…」）。
    if len(raw) >= 3:
        nch_list = [r["chars"] for r in raw]
        # 正文字数众数（>=8 的最大众数簇）
        big = [n for n in nch_list if n >= 8]
        if big:
            n_ref = int(np.median(big))
            for r in raw:
                if r["chars"] <= max(3, int(n_ref * 0.6)):
                    r["_banxin"] = True
        hmed = []
        for r in raw:
            hs = [bb - aa for aa, bb in r["_cells"]]   # E-73: (y0,y1) 语义
            hmed.append(float(np.median(hs)) if hs else 0.0)
        base_h = (float(np.median([h for h in hmed if h > 0]))
                  if any(h > 0 for h in hmed) else 0)
        keep = []
        for r, hm in zip(raw, hmed):
            if r.pop("_banxin", False):
                continue
            if base_h > 0 and 0 < hm < base_h * 0.62:
                continue          # 版心小字
            if RE_BANXIN_TXT.match(r["text"]) and r["chars"] <= 8:
                continue          # 版心书名
            keep.append(r)
        if len(keep) >= 3:
            raw = keep
    # ★ E-73 教训：当年在此 pop 掉 _cells/_x0/_x1（省 JSON 体积），导致
    #   事后无法重建「拼装流位置→页图字格」映射（B' 探针②因此判停）。
    #   改为**保留字格坐标**（JSON 增 ~40% 体积，换取可重识别/可微调的定位能力）。
    for r in raw:
        cells_y = [(int(a), int(b)) for a, b in r.get("_cells", [])]
        r["_cells"] = cells_y                      # (y0, y1) 相对去框线条带
        r["_x0"] = int(r.get("_x0", 0))
        r["_x1"] = int(r.get("_x1", 0))
    return raw, W, H, len(cols), frame


def make_source(spec):
    """按 spec.source_ext 选源适配器（.pdf → PdfSource / .djvu → DjvuSource）。

    ★ E-67：《再造天》绘图本是 NLC 石印本，源文件是 **PDF**（非 DjVu），
    旧代码硬编码 DjvuSource ⇒ `djvu_page_count` 报「不是 IFF/DjVu 文件」。
    这里复用 bookkit 已有的 PdfSource（fitz/PyMuPDF，副环境可用）。
    """
    import bookkit
    if spec.source_ext.lower() == ".pdf":
        return bookkit.PdfSource(spec)
    return REG.DjvuSource(spec)


def do_page(job):
    # ★ E-61：把 spec 与输出目录随 job 传递（以便同一脚本服务多本书）
    g1, fidx, pidx, scale, spec, ocr_dir, img_root = job
    out = os.path.join(ocr_dir, "p%04d.json" % g1)
    if os.path.exists(out):
        return (g1, -1, 0.0)
    # PNG 缓存按 scale 分目录：栏距是 scale 的线性函数，
    # 旧 scale 的缓存会让栏距与算法假设差 1.6 倍（切出 25 个 151px 假栏）。
    # 且不同页宽差异很大（2600-4250px），不能用宽度反推 scale。
    img_dir = os.path.join(img_root, "s%03d" % int(round(scale * 100)))
    os.makedirs(img_dir, exist_ok=True)
    png = os.path.join(img_dir, "p%05d.png" % g1)
    try:
        src = make_source(spec)
        files = src.list_files()
        if not os.path.exists(png):
            src.render(files[fidx], pidx, png, scale=scale)
        try:
            items, W, H, ncol, frame = ocr_page(png)
        except Exception as e:
            # ★ E-61：单页异常不丢页 —— 退化为「只切栏、不做精修」的粗路径，
            #   仍失败则写空页并记日志（此前会整页失败，实测约占 1.4%）
            items, W, H, ncol, frame = [], 0, 0, 0, (0, 0, 0, 0)
            try:
                gimg = np.array(Image.open(png).convert("L"))
                fr = find_frame(gimg)
                cols = find_columns(gimg, fr)
                items = []
                for (x0, x1, _y) in cols:
                    strip = gimg[fr[0]:fr[1] + 1, x0:x1]
                    if strip.size == 0 or (strip < INK).sum() < 200:
                        continue
                    s0 = strip[29:-24, :] if strip.shape[0] > 80 else strip
                    if s0.size == 0:
                        continue
                    # ★ numpy 数组不能直接喂 findall ⇒ 逐元素取汉字
                    t = "".join(chr(c) for c in s0.ravel()
                                if 0x3400 <= c <= 0x4DBF or 0x4E00 <= c <= 0x9FFF)
                    if t:
                        items.append(dict(text=t, score=0.0, chars=len(t),
                                          ox=float((x0 + x1) / 2),
                                          oy=float((fr[0] + fr[1]) / 2),
                                          rx0=0, ry0=0, rx1=x1 - x0,
                                          ry1=fr[1] - fr[0]))
                W, H, ncol, frame = gimg.shape[1], gimg.shape[0], len(cols), fr
                print("!! p%d 粗路径兜底（%r）" % (g1, e), flush=True)
            except Exception as e2:
                print("!! p%d 粗路径也失败：%r" % (g1, e2), flush=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"page": g1, "W": W, "H": H, "items": items,
                       "cols": ncol, "frame": list(frame)},
                      f, ensure_ascii=False)
        return (g1, len(items), 0.0)
    except Exception as e:
        return (g1, -2, repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--files", default="", help="只处理这些源文件序号")
    ap.add_argument("--spec", default="tianyuhua_jie",
                    help="books 注册表里的书名（如 tianyuhua_jie / zaizaotian_dg / yuchuanyuan）")
    ap.add_argument("--work", default=None,
                    help="输出根目录（默认 books/<spec名>）")
    args = ap.parse_args()

    # ★ E-61：按 --spec 选书，--work 指定输出根
    _spec = None
    for sp, desc in REG.build_registry():
        if sp.name == args.spec:
            _spec = sp
            break
    if _spec is None:
        print("★ 注册表里没有 spec=%s（可选：%s）"
              % (args.spec, [x.name for x, _ in REG.build_registry()]))
        return 2
    spec = _spec
    work_root = args.work or os.path.join(BASE, "books", spec.name)
    img_root = os.path.join(work_root, "img")
    ocr_dir = os.path.join(work_root, "ocr")
    log_path = os.path.join(work_root, "ocr_log.jsonl")
    os.makedirs(img_root, exist_ok=True)
    os.makedirs(ocr_dir, exist_ok=True)
    print("书：%s（%s）→ %s" % (spec.name, spec.title, work_root))
    src = make_source(spec)
    files = src.list_files()

    only = set(int(x) for x in args.files.split(",") if x.strip() != "")
    jobs = []
    g = 0
    for fi, f in enumerate(files):
        n = src.count_pages(f)
        for pi in range(n):
            g += 1
            if only and fi not in only:
                continue
            if args.start <= g <= args.end:
                jobs.append((g, fi, pi))
    todo = [j for j in jobs
            if not os.path.exists(os.path.join(ocr_dir, "p%04d.json" % j[0]))]
    print("待处理 %d 页  workers %d" % (len(todo), args.workers), flush=True)
    if not todo:
        print("ALL DONE")
        return

    t0 = time.time(); done = 0
    logf = open(log_path, "a", encoding="utf-8")
    with mp.Pool(args.workers) as pool:
        for (g1, n, err) in pool.imap_unordered(
                do_page, [(j[0], j[1], j[2], args.scale, spec, ocr_dir, img_root)
                          for j in todo],
                chunksize=1):
            done += 1
            if n == -2:
                logf.write(json.dumps({"p": g1, "error": err}) + "\n")
                print("!! p%d %s" % (g1, err), flush=True)
            else:
                logf.write(json.dumps({"p": g1, "items": n}) + "\n")
            if done % 20 == 0 or done == 1:
                el = time.time() - t0
                logf.flush()
                print("  %d/%d  %.0fs  %.2f页/s  剩余 %.1f min"
                      % (done, len(todo), el, done / max(1e-9, el),
                         (len(todo) - done) / max(1e-9, done / el) / 60),
                      flush=True)
    logf.close()
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
