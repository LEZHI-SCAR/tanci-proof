# -*- coding: utf-8 -*-
"""《天雨花》刻本 OCR 管线 v2 —— 版框裁剪 + 投影切栏 + 逐栏识别。

问题（v1 实测）
---------------
v1 直接把整页交给 RapidOCR 的 DB 检测器：
    p3 -> 10 框（勉强）  p5 -> 1 框  p8 -> 0 框
原因：半页单栏版式，字列极长（每栏 10-11 字但密集排列），
DB 检测器在整页尺度上把相邻列合并或漏检。

解法（利用刻本版式的强规律性）
------------------------------
明清刻本版式是**规则的**：
    * 版框：上下框线（横）+ 右界栏（竖），左右不对称（书口在右）
    * 界栏：版框内均匀分布的竖线，把文字分成 N 栏
    * 每栏：竖排，字数固定（此书 10-11 字/栏）
所以不必依赖检测器，而是**用投影法自己切栏**，再把每栏单独送识别模型。

流程
----
  1. 灰度 -> 二值 -> 找版框（长横线 + 长竖线）
  2. 裁出版框内部区域
  3. 竖向投影 -> 找界栏 -> 切出 N 个栏条
  4. 每栏条旋转 90° -> 送 rec 模型（可选用 det 兜底）
  5. 输出与《筆生花》同构的 ocr/pXXXX.json

输出的 item 坐标沿用《筆生花》约定（rx/ry 为旋转后坐标），
以保证下游 build_book4 / make_final 可直接复用。
"""
import os, sys, re, json, time, argparse, shutil

import numpy as np
from PIL import Image
import cv2

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import djvu_render
import book_registry as REG

MDIR = os.path.join(BASE, "models")
WORK = os.path.join(BASE, "books", "tianyuhua_jie")
IMG = os.path.join(WORK, "img")
OCR = os.path.join(WORK, "ocr")
LOG = os.path.join(WORK, "ocr_log.jsonl")

# 版框检测参数
FRAME_MIN_LEN = 0.55      # 框线长度至少占版面的比例
INK_THRESH = 150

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


# ---------------------------------------------------------------- 版式分析

def find_frame(gray):
    """找版框：返回 (top, bottom, left, right) 像素坐标。

    刻本版框特征：
      * 上下两条**横贯**的长黑线
      * 右侧一条**竖贯**的长黑线（书口）
      * 左侧可能无框（残叶）或也有
    """
    H, W = gray.shape
    ink = gray < INK_THRESH
    rows = ink.sum(axis=1)
    cols = ink.sum(axis=0)

    # 横向框线：连续多行的 ink 都很高
    row_hit = [i for i in range(H) if rows[i] > W * FRAME_MIN_LEN]
    col_hit = [i for i in range(W) if cols[i] > H * 0.45]

    def group(v):
        out = []
        for x in v:
            if out and x - out[-1][-1] <= 3:
                out[-1].append(x)
            else:
                out.append([x])
        return out

    rgroups = group(row_hit)
    cgroups = group(col_hit)

    if len(rgroups) >= 2:
        top = rgroups[0][0]
        bottom = rgroups[-1][-1]
    else:
        top, bottom = 0, H - 1

    if cgroups:
        right = cgroups[-1][-1]
        left = cgroups[0][0] if cgroups[0][0] < right - 20 else 0
    else:
        left, right = 0, W - 1

    return top, bottom, left, right


def find_columns(gray, frame):
    """在版框内用竖向投影找界栏，切出栏条 x 区间。"""
    top, bottom, left, right = frame
    band = gray[top:bottom + 1, left:right + 1]
    ink = band < INK_THRESH
    prof = ink.sum(axis=0)          # 每列的墨量
    H = band.shape[0]

    # 界栏：墨量远高于正文的整列
    thr = max(H * 0.55, np.percentile(prof, 92))
    lines = [i for i, v in enumerate(prof) if v >= thr]

    def group(v):
        out = []
        for x in v:
            if out and x - out[-1][-1] <= 4:
                out[-1].append(x)
            else:
                out.append([x])
        return out

    lg = group(lines)
    # 合并距离很近的线（双线界栏）
    merged = []
    for g in lg:
        if merged and g[0] - merged[-1][-1] <= 12:
            merged[-1].extend(g)
        else:
            merged.append(list(g))

    bounds = [0] + [(g[0] + g[-1]) // 2 for g in merged]
    bounds = sorted(set(bounds))
    cols = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a > 20:
            cols.append((left + a, left + b))
    return cols


# ---------------------------------------------------------------- 识别

def recognize_column(gray, x0, x1):
    """识别单栏（竖排）。返回 [(text, score, x0,y0,x1,y1)] 旋转后坐标。"""
    strip = gray[:, x0:x1]
    if strip.size == 0 or strip.shape[1] < 8:
        return []
    # 旋转成横排（便于 rec 模型逐行识别）
    rot = cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE)
    # 加白边，提高识别率
    rot = cv2.copyMakeBorder(rot, 12, 12, 20, 20, cv2.BORDER_CONSTANT, value=255)

    eng = get_engine()
    res, _ = eng(rot)
    out = []
    if not res:
        return []
    for box, text, score in res:
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        rx0, ry0, rx1, ry1 = min(xs), min(ys), max(xs), max(ys)
        out.append((text.strip(), float(score), rx0, ry0, rx1, ry1))
    return out


def ocr_page(png_path):
    """整页 -> items（与《筆生花》同构）。"""
    pil = Image.open(png_path).convert("L")
    gray = np.array(pil)
    H, W = gray.shape

    frame = find_frame(gray)
    top, bottom, left, right = frame
    cols = find_columns(gray, frame)
    if not cols:
        cols = [(left, right)]

    items = []
    dropped = []
    for (x0, x1) in cols:
        strip = gray[top:bottom + 1, x0:x1]
        if strip.size == 0:
            continue
        # 只认有足够墨量的栏
        if (strip < INK_THRESH).sum() < 300:
            continue
        for (text, score, rx0, ry0, rx1, ry1) in recognize_column(gray, x0, x1):
            if not text:
                continue
            # 旋转坐标 -> 原页坐标（与《筆生花》一致：ox=原页横向, oy=原页纵向）
            ox = x1 - (ry0 + ry1) / 2.0
            oy = (rx0 + rx1) / 2.0 + top
            items.append(dict(
                rx0=rx0, ry0=ry0, rx1=rx1, ry1=ry1,
                oy0=rx0, oy1=rx1, ox=ox, oy=oy,
                text=text, score=score))
    return items, W, H, dropped, len(cols), frame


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

    t0 = time.time()
    done = 0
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
            items, W, H, dropped, ncol, frame = ocr_page(png)
            with open(out, "w", encoding="utf-8") as f:
                json.dump({"page": g1, "W": W, "H": H, "items": items,
                           "dropped": dropped, "cols": ncol,
                           "frame": list(frame)}, f, ensure_ascii=False)
            logf.write(json.dumps({"p": g1, "items": len(items), "cols": ncol,
                                   "src": os.path.basename(path)},
                                  ensure_ascii=False) + "\n")
            logf.flush()
            done += 1
            print("p%d  栏%d  框%d  项%d  %.0fs"
                  % (g1, ncol, len(items), done, time.time() - t0), flush=True)
        except Exception as e:
            logf.write(json.dumps({"p": g1, "error": repr(e)},
                                  ensure_ascii=False) + "\n")
            logf.flush()
            print("!! p%d %r" % (g1, e), flush=True)
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
