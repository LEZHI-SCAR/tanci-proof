# -*- coding: utf-8 -*-
"""《天雨花》刻本 OCR 管线 v3 —— 版框裁剪 + 分栏带检测 + 逐带识别。

v2 失败原因
-----------
DB 检测器在**整页**尺度上做文本行检测：
    p3 -> 10 框   p5 -> 1 框   p8 -> 0 框
而《筆生花》的 PDF 是**整叶对开**（左右两个半页），
DB 在那种尺度上工作正常。两者差异不在模型，而在**版面尺度**：
半页单栏版的文字行更长更密，检测器在降采样后把多栏并成一行。

v3 做法：降采样 + 分带
----------------------
DB 检测器内部会把图缩到长边 <=736/960。整页 2677x4626 缩到 960 时，
每栏只有 ~60px 高，笔画细节丢失 -> 漏检。

对策：**按栏带切分**。先用投影法把版框内分成若干「栏带」
（每带 1-2 栏），每带单独送 DB 检测。带小 -> 缩放后细节保留 -> 检出率高。

栏带的来源：刻本界栏不是整高线，但**栏间留白是贯穿的**。
做法：
  1. 裁出版框内部
  2. 竖向投影求每列墨量
  3. 找「墨量极低的贯穿列」= 栏间空隙；连续空隙簇 = 一个栏界
  4. 按栏界把版框分成 N 个栏带
  5. 每栏带旋转 90 度 -> DB + rec
"""
import os, sys, re, json, time, argparse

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


def find_frame(gray):
    """找版框：上下横贯黑线 + 右界栏。返回 (top, bottom, left, right)。"""
    H, W = gray.shape
    ink = gray < INK
    rows = ink.sum(axis=1)
    cols = ink.sum(axis=0)

    row_hit = np.where(rows > W * 0.60)[0]
    col_hit = np.where(cols > H * 0.60)[0]

    def group(v):
        out = []
        for x in v:
            if out and x - out[-1][-1] <= 4:
                out[-1].append(x)
            else:
                out.append([x])
        return out

    rg = group(row_hit)
    cg = group(col_hit)

    if len(rg) >= 2:
        top, bottom = rg[0][0], rg[-1][-1]
    elif len(rg) == 1:
        top = bottom = rg[0][0]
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


def find_bands(gray, frame, min_gap=8):
    """把版框内按「贯穿空隙」分成栏带。

    返回 [(x0, x1), ...]（原页坐标）。
    """
    top, bottom, left, right = frame
    band = gray[top:bottom + 1, left:right + 1]
    if band.size == 0:
        return []
    ink = band < INK
    prof = ink.sum(axis=0)
    H = band.shape[0]

    # 空隙列：墨量 < 高度的 1.5%
    void = prof < H * 0.015
    # 去掉宽度 < min_gap 的小空隙（字内空隙）
    runs = []
    s = None
    for i, v in enumerate(void):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i)); s = None
    if s is not None:
        runs.append((s, len(void)))
    gaps = [(a, b) for a, b in runs if b - a >= min_gap]

    # 栏界 = 落在版框中部（30%-70%）的大空隙
    bounds = [0]
    for a, b in gaps:
        mid = (a + b) / 2
        if len(band) and 0.15 * len(prof) < mid < 0.85 * len(prof):
            bounds.append(int((a + b) // 2))
    bounds.append(len(prof))
    bounds = sorted(set(bounds))

    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a > 20:
            out.append((left + a, left + b))
    return out


def ocr_band(gray, x0, x1, top, bottom):
    """识别一个栏带。返回 [(text, score, rx0,ry0,rx1,ry1)]（带内旋转坐标）。"""
    strip = gray[top:bottom + 1, x0:x1]
    if strip.size == 0 or strip.shape[1] < 8:
        return []
    rot = np.rot90(strip, 1)          # 逆时针 -> 竖排变横排
    rot = cv2.copyMakeBorder(rot, 15, 15, 25, 25, cv2.BORDER_CONSTANT, value=255)
    bgr = cv2.cvtColor(rot, cv2.COLOR_GRAY2BGR)

    eng = get_engine()
    res, _ = eng(bgr)
    out = []
    if not res:
        return []
    for box, text, score in res:
        if not text or not text.strip():
            continue
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        out.append((text.strip(), float(score),
                    min(xs), min(ys), max(xs), max(ys)))
    return out


def ocr_page(png_path):
    pil = Image.open(png_path).convert("L")
    gray = np.array(pil)
    H, W = gray.shape

    frame = find_frame(gray)
    top, bottom, left, right = frame
    bands = find_bands(gray, frame)
    if not bands:
        bands = [(left, right)]

    items = []
    for (x0, x1) in bands:
        strip = gray[top:bottom + 1, x0:x1]
        if strip.size == 0:
            continue
        if (strip < INK).sum() < 200:
            continue
        for (text, score, rx0, ry0, rx1, ry1) in ocr_band(gray, x0, x1, top, bottom):
            # 带内旋转坐标 -> 原页坐标
            # 带旋转后：带高(bottom-top) 为横轴长，带宽(x1-x0) 为纵轴长
            bx = x1 - x0
            # rot = np.rot90(strip,1)：rot[r,c] = strip[c, bx-1-r]
            # 故 rx（rot 的行）<-> 原 strip 的列；ry（rot 的列）<-> 原 strip 的行
            oy = x0 + rx0                    # 原页横向（栏内偏移）
            ox = top + ry0                    # 原页纵向
            items.append(dict(
                rx0=rx0, ry0=ry0, rx1=rx1, ry1=ry1,
                oy0=rx0, oy1=rx1, ox=ox, oy=oy,
                text=text, score=score))
    return items, W, H, len(bands), frame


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
            items, W, H, nband, frame = ocr_page(png)
            with open(out, "w", encoding="utf-8") as f:
                json.dump({"page": g1, "W": W, "H": H, "items": items,
                           "dropped": [], "bands": nband,
                           "frame": list(frame)}, f, ensure_ascii=False)
            logf.write(json.dumps({"p": g1, "items": len(items),
                                   "bands": nband},
                                  ensure_ascii=False) + "\n")
            logf.flush()
            done += 1
            print("p%d  带%d  项%d  %.0fs" % (g1, nband, len(items),
                                              time.time() - t0), flush=True)
        except Exception as e:
            logf.write(json.dumps({"p": g1, "error": repr(e)},
                                  ensure_ascii=False) + "\n")
            logf.flush()
            print("!! p%d %r" % (g1, e), flush=True)
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
