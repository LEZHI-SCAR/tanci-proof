# -*- coding: utf-8 -*-
"""《天雨花》刻本 OCR 管线 v4 —— 谷值分割切栏 + 逐栏强制识别。

版式实测结论（books/tianyuhua_jie/img/p00005.png）
--------------------------------------------------
* 上下框线：row 850-880 与 4305-4319（横贯）
* 右界栏：col 2526-2566（竖贯）
* **无栏间界栏**：正文栏之间只靠**留白**分隔
* 墨量曲线呈规整周期，栏谷在 x≈525/825/1100/1375，栏距约 275px
* 每栏 10-11 字（竖排），栏高 3455px

因此切栏不能用「找线」，只能用「**找谷**」：
把竖向墨量曲线做平滑，在局部极小值处找栏界。
再按版框左右两端补齐。

识别：每栏裁出来旋转 90 度，**跳过 DB 检测**直接用 rec 模型
（栏内是规整的一行竖排文字，rec 可以直接读）。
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
_rec = None


def get_rec():
    global _rec
    if _rec is None:
        from rapidocr_onnxruntime import RapidOCR
        _rec = RapidOCR(
            det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
            rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
        )
    return _rec


def find_frame(gray):
    H, W = gray.shape
    ink = gray < INK
    rows = ink.sum(axis=1)
    cols = ink.sum(axis=0)

    def group(v):
        out = []
        for x in v:
            if out and x - out[-1][-1] <= 4:
                out[-1].append(x)
            else:
                out.append([x])
        return out

    rg = group(np.where(rows > W * 0.60)[0])
    cg = group(np.where(cols > H * 0.55)[0])

    if len(rg) >= 2:
        top, bottom = rg[0][0], rg[-1][-1]
    else:
        top, bottom = 0, H - 1
    if cg:
        right = cg[-1][-1]
        left = cg[0][0]
        if right - left < W * 0.5:
            left = 0
    else:
        left, right = 0, W - 1
    return int(top), int(bottom), int(left), int(right)


def find_valleys(prof, min_width=12):
    """在墨量曲线中找栏谷（局部极小值簇）。

    做法：
      1. 平滑
      2. 找所有局部极小
      3. 相邻极小合并成一簇（取最低点）
      4. 簇宽 >= min_width 视为栏间空隙
    """
    p = np.asarray(prof, dtype=float)
    if p.size < 10:
        return []
    # 移动平均平滑（窗口 9）
    k = 9
    pad = np.pad(p, (k // 2, k // 2), mode="edge")
    sm = np.convolve(pad, np.ones(k) / k, mode="valid")

    mins = []
    for i in range(1, len(sm) - 1):
        if sm[i] <= sm[i - 1] and sm[i] <= sm[i + 1]:
            mins.append(i)
    if not mins:
        return []

    # 合并相邻极小
    clusters = []
    cur = [mins[0]]
    for x in mins[1:]:
        if x - cur[-1] <= 30:
            cur.append(x)
        else:
            clusters.append(cur); cur = [x]
    clusters.append(cur)

    out = []
    for c in clusters:
        lo, hi = c[0], c[-1]
        if hi - lo + 1 < min_width:
            continue
        # 簇内最低点
        seg = sm[lo:hi + 1]
        best = lo + int(np.argmin(seg))
        out.append((lo, hi, best))
    return out


def find_columns(gray, frame):
    """版框内 -> 栏的 x 区间列表。

    栏谷实测（p5，h=3470, mean=678）：
        谷底墨量 ratio 0.07~0.13（相对均值）
        栏宽 ~280px，栏距规整
    所以阈值取 mean*0.30（宽松），靠「连续低值簇」而非「绝对最低点」定位。
    """
    top, bottom, left, right = frame
    band = gray[top:bottom + 1, left:right + 1]
    if band.size == 0:
        return []
    ink = band < INK
    prof = ink.sum(axis=0)
    h = band.shape[0]
    if len(prof) < 20:
        return []

    thr = prof.mean() * 0.30
    low = prof <= thr

    # 连续低值簇
    runs = []
    s = None
    for i, v in enumerate(low):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i)); s = None
    if s is not None:
        runs.append((s, len(low)))

    # 栏界 = 低值簇的中点；簇太宽（>60px）说明是空白页边，丢弃
    cuts = []
    for a, b in runs:
        if b - a > 60:
            continue
        mid = (a + b) // 2
        if 0.03 * len(prof) < mid < 0.97 * len(prof):
            cuts.append(mid)
    cuts = sorted(set(cuts))

    # 合并过近的切点（栏宽不应 < 120px）
    merged = []
    for c in cuts:
        if merged and c - merged[-1] < 120:
            merged[-1] = c
        else:
            merged.append(c)

    bounds = [0] + merged + [len(prof)]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 60:
            continue
        seg = prof[a:b]
        if seg.max() < h * 0.05:      # 空栏
            continue
        out.append((left + a, left + b))
    return out


def recognize_strip(strip):
    """识别一条竖排文字。strip: (h, w) 灰度。

    返回 [(text, score)]。
    """
    if strip.size == 0 or strip.shape[1] < 10:
        return []
    rot = np.rot90(strip, 1)
    rot = cv2.copyMakeBorder(rot, 15, 15, 30, 30, cv2.BORDER_CONSTANT, value=255)
    bgr = cv2.cvtColor(rot, cv2.COLOR_GRAY2BGR)
    eng = get_rec()
    res, _ = eng(bgr)
    if not res:
        return []
    out = []
    for item in res:
        box, text = item[0], item[1]
        score = item[2]
        if isinstance(score, str):
            score = 1.0
        if not text or not text.strip():
            continue
        out.append((text.strip(), float(score)))
    return out


def ocr_page(png_path):
    pil = Image.open(png_path).convert("L")
    gray = np.array(pil)
    H, W = gray.shape

    frame = find_frame(gray)
    top, bottom, left, right = frame
    cols = find_columns(gray, frame)
    if not cols:
        cols = [(left, right)]

    items = []
    for (x0, x1) in cols:
        strip = gray[top:bottom + 1, x0:x1]
        if strip.size == 0:
            continue
        if (strip < INK).sum() < 200:
            continue
        for text, score in recognize_strip(strip):
            items.append(dict(text=text, score=score,
                              ox=float((x0 + x1) / 2), oy=float((top + bottom) / 2),
                              rx0=0, ry0=0, rx1=x1 - x0, ry1=bottom - top,
                              oy0=0, oy1=x1 - x0))
    return items, W, H, len(cols), frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=int, default=1)
    ap.add_argument("end", type=int, default=10 ** 9)
    ap.add_argument("--scale", type=float, default=1.6)
    args = ap.parse_args()

    os.makedirs(IMG, exist_ok=True)
    os.makedirs(OCR, exist_ok=True)

    spec = REG.build_registry()[0][0]
    src = REG.DjvuSource(spec)
    pages = src.list_pages()
    print("总页数: %d" % len(pages), flush=True)

    t0 = time.time(); done = 0
    logf = open(LOG, "a", encoding="utf-8")
    for g, path, i in pages:
        g1 = g + 1
        if g1 < args.start or g1 > args.end:
            continue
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
                                   "cols": ncol},
                                  ensure_ascii=False) + "\n")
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
