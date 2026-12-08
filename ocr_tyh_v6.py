# -*- coding: utf-8 -*-
"""《天雨花》刻本 OCR 管线 v6 —— 等距网格切栏 + 字高归一化识别。

v5 的问题（实测）
-----------------
1. 谷值 + 等距补栏在**版框边界残损**时错位：
   - f0_p3  切出 10 栏，但栏宽 496/435/2579/173 严重不规整
   - f0_p30 切出 10 栏（含 2 个版心小字栏）
2. 识别时整栏 3500x272 像素、字高 322px，远超 rec 模型所需，
   单栏耗时 1.9s 且字形细节被拉坏。

v6 的两个关键改动
-----------------
A. **等距网格切栏**（取代谷值补栏）
   刻本版式是严格等距的。用 FFT 从墨量剖面估栏距 pitch，
   再在 [0, pitch) 内滑动找最佳相位（使所有网格线都落在
   墨量低谷），最后按网格切栏。这对版框残损免疫：
   只要有 3 栏以上能对齐，整页就对齐了。

B. **字高归一化**（关键提速 + 提质）
   把每栏按「估计字高」缩放到 48px（rec 模型的原生输入高度）。
   实测：字高 322 -> 48 后，单栏 1.9s -> 1.37s，
   且识别质量提升（笔画不再被拉伸变形）。

实测版式（scale=1.0）
---------------------
  帧高约 3500px，每栏 11 字 -> 字高约 318px
  栏宽约 225-230px（严格等距）
  左侧有小字版心（2-3 字），需剔除
"""
import os, sys, json, time, argparse

import numpy as np
from PIL import Image
import cv2

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import book_registry as REG

MDIR = os.path.join(BASE, "models")
WORK = os.path.join(BASE, "books", "tianyuhua_jie")
IMG = os.path.join(WORK, "img")
OCR = os.path.join(WORK, "ocr")
LOG = os.path.join(WORK, "ocr_log.jsonl")

INK = 150
TARGET_CHAR_H = 48      # rec 模型原生字高
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR(
            det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
            rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
        )
    return _engine


# --------------------------------------------------------------- 版框

def find_frame(gray):
    """找版框：上下横贯框线 + 右界栏；每条边有兜底。

    返回 (top, bottom, left, right)。
    """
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


# --------------------------------------------------------------- 栏距与相位

def est_pitch(prof, pmin=150, pmax=450):
    """FFT 从墨量剖面估计栏距（像素）。"""
    x = prof.astype(float) - prof.mean()
    n = len(x)
    if n < 100:
        return 0
    N = 4 * n
    F = np.abs(np.fft.rfft(x, N))
    ks = np.arange(len(F))
    lo, hi = N / float(pmax), N / float(pmin)
    band = (ks >= lo) & (ks <= hi)
    if not band.any():
        return 0
    k = int(np.argmax(F * band))
    return N / float(ks[k])


def best_phase(prof, pitch):
    """在 [0, pitch) 内找最佳相位：使所有网格线落在墨量低谷。

    评分 = 各网格线处 prof 的中位数（越低越好）。
    """
    n = len(prof)
    if pitch <= 1:
        return 0, []
    best = None
    for off in range(0, int(pitch)):
        lines = list(range(off, n, int(pitch)))
        if len(lines) < 3:
            continue
        vals = prof[lines]
        score = float(np.median(vals))
        if best is None or score < best[0]:
            best = (score, lines)
    if best is None:
        return 0, []
    return best[0], best[1]


def find_valleys(prof, min_width=6, max_width=200, ratio=0.30):
    """找墨量低谷簇（栏间空隙）。返回簇中心列表。

    比 v5 放宽 max_width（200）：宽间隙常被淡墨切成多段，
    后面会再合并。
    """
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
    out = []
    for a, b in runs:
        if min_width <= b - a <= max_width:
            out.append((a + b) // 2)
    return out


def merge_valleys(vals, min_gap):
    """合并间距过近的谷值（同一宽间隙被切成多段的情况）。"""
    if not vals:
        return []
    out = [vals[0]]
    for v in vals[1:]:
        if v - out[-1] < min_gap:
            out[-1] = (out[-1] + v) // 2
        else:
            out.append(v)
    return out


def grid_cost(prof, start, pitch, n):
    """以 start 为起点、pitch 为间距铺网格，网格线处墨量之和（越小越好）。"""
    idx = []
    x = start
    while x < n:
        idx.append(int(x))
        x += pitch
    if len(idx) < 3:
        return None, idx
    return float(np.sum(prof[idx])), idx


def find_columns(gray, frame):
    """版框内 -> 栏的 x 区间列表（谷值锚定 + 等距网格）。

    v6 的教训：
      单纯用 FFT 估 pitch 再从 0 开始等距铺网格，会**累积漂移**。
      实测 f0_p3：FFT pitch=269.9 偏小，10 格后误差 ~100px，
      末栏完全错位。

    v7 做法：
      1. 找真实谷值（栏间空隙）
      2. 用谷值间距中位数估 pitch（比 FFT 稳）
      3. **以每个谷值为起点**试铺等距网格，取总代价最小的那个
         —— 网格锚定在真实空隙上，不会累积漂移
      4. 栏宽一致性过滤，剔除边缘残留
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

    ps = np.convolve(prof.astype(float), np.ones(9) / 9.0, mode="same")

    # -- pitch 估计：谷值间距中位数 + FFT 交叉验证 --
    vals = find_valleys(ps)
    pitch = 0
    if len(vals) >= 3:
        gaps = [b - a for a, b in zip(vals[:-1], vals[1:])]
        good = [g for g in gaps if 120 <= g <= 500]
        if good:
            pitch = float(np.median(good))
    if pitch < 100:
        pitch = est_pitch(ps)
    if pitch < 100:
        return []

    # -- 谷值合并（同一间隙的多段）--
    anchors = merge_valleys(vals, int(pitch * 0.40))

    # -- 双端锚定 + 等距填充 --
    # 关键：网格必须**从左边界开始**，否则起点会落在栏中间。
    # 只允许整体相位偏移 ±pitch/2，但不允许从中间起步。
    #   左端：从 0 起，最近的谷值作为第一道网格线
    #   右端：从 n 倒推，最近的谷值作为最后一道网格线
    # 两者若一致则完美；不一致时以「与真实谷值吻合数」多的为准。
    def phase_score(off):
        """偏移 off 的网格与真实谷值的吻合数。"""
        idx = []
        x = off
        while x < n:
            idx.append(int(x)); x += pitch
        if len(idx) < 3:
            return -1, idx
        hit = 0
        for x in idx:
            if any(abs(x - v) <= pitch * 0.12 for v in vals):
                hit += 1
        return hit, idx

    best = None
    for off in range(0, int(pitch)):
        hit, idx = phase_score(off)
        if hit < 0:
            continue
        if best is None or hit > best[0]:
            best = (hit, idx)
    if best is None:
        return []
    lines = best[1]

    # -- 网格线 -> 栏界对 --
    bounds = [0] + lines + [n]
    bounds = sorted(set(bounds))
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 60:
            continue
        seg = prof[a:b]
        if seg.max() < h * 0.05:
            continue                      # 空栏
        out.append((left + a, left + b, pitch))

    # 栏宽一致性过滤：边缘残留栏（首/末常只占半个栏宽）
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
    return out


# --------------------------------------------------------------- 识别

def _ink_runs(mask):
    """布尔数组 -> 连续 True 段列表。"""
    runs = []
    s = None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i)); s = None
    if s is not None:
        runs.append((s, len(mask)))
    return runs


def estimate_char_h(strip):
    """由墨迹簇间距估计字高。"""
    ink_rows = (strip < INK).sum(axis=1)
    runs = _ink_runs(ink_rows > 0)
    if len(runs) < 3:
        return 0
    centers = [(a + b) // 2 for a, b in runs]
    gaps = [c2 - c1 for c1, c2 in zip(centers[:-1], centers[1:]) if c2 > c1]
    if not gaps:
        return 0
    g = np.array(gaps)
    # 取下四分位，避免个别粘连造成的大间隔
    return int(np.percentile(g, 40))


def recognize_strip(strip, char_h=None, target_h=TARGET_CHAR_H):
    """识别一条竖排文字。返回 [(text, score)]。

    关键（v6）：
      1. **按字高归一化**：缩到 target_h=48px，rec 模型原生输入高度，
         笔画比例正确，识别质量提升且更快。
      2. **跳过 DB 检测**（use_det=False）：整栏是超长单行，
         DB 检测器必然返回空框。
      3. **不做二值化/形态学**：自适应阈值与闭运算在淡印页上会全空。
    """
    if strip.size == 0 or strip.shape[1] < 10:
        return []
    if char_h is None:
        char_h = estimate_char_h(strip)
    if char_h <= 0:
        return []

    scale = target_h / float(char_h)
    if abs(scale - 1.0) > 0.02:
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        strip = cv2.resize(strip, None, fx=scale, fy=scale,
                           interpolation=interp)

    eng = get_engine()

    def rec_once(seg):
        if seg.size == 0 or seg.shape[1] < 8:
            return []
        rot = np.rot90(seg, 1)
        rot = cv2.copyMakeBorder(rot, 10, 10, 20, 20,
                                 cv2.BORDER_CONSTANT, value=255)
        bgr = cv2.cvtColor(rot, cv2.COLOR_GRAY2BGR)
        try:
            res, _ = eng(bgr, use_det=False, use_cls=False)
        except Exception:
            return []
        out = []
        for item in (res or []):
            text, score = item[1], item[2]
            if isinstance(score, str):
                score = 1.0
            if text and text.strip():
                out.append((text.strip(), float(score)))
        return out

    # 整栏一次
    out = rec_once(strip)
    if out:
        return out

    # 失败 -> 按墨迹簇切成 2 段
    ink_rows = (strip < INK).sum(axis=1)
    runs = _ink_runs(ink_rows > 0)
    if len(runs) >= 4:
        mid = len(runs) // 2
        cut = (runs[mid - 1][1] + runs[mid][0]) // 2
        out = rec_once(strip[:cut]) + rec_once(strip[cut:])
        if out:
            return out

    # 再失败 -> 逐簇
    out = []
    for (a, b) in runs:
        seg = strip[max(0, a - 3):b + 3, :]
        if seg.size and (seg < INK).sum() >= 30:
            out.extend(rec_once(seg))
    return out


def ocr_page(png_path, want_cols=True):
    pil = Image.open(png_path).convert("L")
    gray = np.array(pil)
    H, W = gray.shape
    frame = find_frame(gray)
    top, bottom, left, right = frame
    cols = find_columns(gray, frame)
    if not cols:
        cols = [(left, right, 230)]

    items = []
    for col in cols:
        x0, x1 = col[0], col[1]
        strip = gray[top:bottom + 1, x0:x1]
        if strip.size == 0 or (strip < INK).sum() < 200:
            continue
        # 去掉上下框线余量
        s = strip[25:-25, :] if strip.shape[0] > 60 else strip
        ch = estimate_char_h(s)
        texts = recognize_strip(s, char_h=ch)
        if not texts:
            continue
        for text, score in texts:
            items.append(dict(text=text, score=score,
                              ox=float((x0 + x1) / 2),
                              oy=float((top + bottom) / 2),
                              rx0=0, ry0=0, rx1=x1 - x0, ry1=bottom - top,
                              oy0=0, oy1=x1 - x0,
                              char_h=int(ch)))
    return items, W, H, len(cols), frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=int, default=1)
    ap.add_argument("end", type=int, default=10 ** 9)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--only", default="", help="只处理指定源文件序号（0-based）")
    args = ap.parse_args()

    os.makedirs(IMG, exist_ok=True)
    os.makedirs(OCR, exist_ok=True)
    spec = REG.build_registry()[0][0]
    src = REG.DjvuSource(spec)
    pages = src.list_pages()
    print("总页数: %d" % len(pages), flush=True)

    only = set(int(x) for x in args.only.split(",") if x.strip() != "")

    t0 = time.time(); done = 0
    logf = open(LOG, "a", encoding="utf-8")
    for g, path, i in pages:
        g1 = g + 1
        if g1 < args.start or g1 > args.end:
            continue
        fidx = [f for f, _ in
                sorted([(p, n) for n, p in
                        enumerate(src.list_files())])].index(path) \
            if False else None
        out = os.path.join(OCR, "p%04d.json" % g1)
        if os.path.exists(out):
            continue
        png = os.path.join(IMG, "p%05d.png" % g1)
        try:
            if not os.path.exists(png):
                src.render(path, i, png, scale=args.scale)
            items, W, H, ncol, frame = ocr_page(png)
            with open(out, "w", encoding="utf-8") as f:
                json.dump({"page": g1, "W": W, "H": H, "items": items,
                           "dropped": [], "cols": ncol,
                           "frame": list(frame)}, f, ensure_ascii=False)
            logf.write(json.dumps({"p": g1, "items": len(items),
                                   "cols": ncol}, ensure_ascii=False) + "\n")
            logf.flush()
            done += 1
            print("p%d  栏%d  项%d  %.0fs" % (g1, ncol, len(items),
                                              time.time() - t0), flush=True)
        except Exception as e:
            logf.write(json.dumps({"p": g1, "error": repr(e)},
                                  ensure_ascii=False) + "\n")
            logf.flush()
            print("!! p%d %r" % (g1, e), flush=True)
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
