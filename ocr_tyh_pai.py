# -*- coding: utf-8 -*-
"""《天雨花》民国二十三年（1934）标点排印本 OCR 管线。

为什么先做排印本
----------------
《天雨花》有两个来源：
  1. 清同治六年（1867）纬文堂刻本（36 djvu）—— 校对目标本体，
     但**竖排、单栏、连笔**，OCR 质量天花板约 60-70%。
  2. 民国二十三年（1934）标点排印本（4 PDF）—— **横排、已标点**，
     版式规整（栏宽 ~15 字），DB 检测器可直接工作，
     实测识别质量显著高于刻本。

所以采用**双源融合**：
  * 排印本提供**文字主干 + 已有标点**
  * 刻本提供**繁体原貌 / 异体字 / 底本文字**
  * 按文本对齐两源，用刻本字形回填排印本骨架 -> 繁体原貌成品

本模块负责排印本一侧：渲染 -> 检测 -> 识别 -> 落盘。
"""
import os
import config_paths as _cfg
import os, sys, json, time, argparse

import numpy as np
import cv2
from PIL import Image

BASE = _cfg.BASE
sys.path.insert(0, BASE)

import book_registry as REG

MDIR = os.path.join(BASE, "models")
WORK = os.path.join(BASE, "books", "tianyuhua_pai")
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


def order_items(items):
    """排印本阅读顺序：**先右栏后左栏**（每栏内自上而下）。

    1934 排印本虽是横排，但采用的是**传统竖排右起**的栏序：
    整页分左右两栏（或多栏），右栏读完再读左栏。
    直接按 y 排序会把「书口/鱼尾」等非正文行混进正文中间
    （实测 p20 的「天雨花」就插在了正文第二行）。

    做法：
      1. 按 y 分行（同一行内 x 差异小于半字高视为同一行）
      2. 计算每行的 x 范围，聚类出「栏」（x 中心明显不同的两组）
      3. 栏内从上到下，栏间从右到左
    """
    if not items:
        return []
    # --- 分行 ---
    hs = [it["y1"] - it["y0"] for it in items]
    med_h = sorted(hs)[len(hs) // 2] or 10
    rows = []
    for it in sorted(items, key=lambda d: d["cy"]):
        placed = False
        for r in rows:
            if abs(r["cy"] - it["cy"]) <= med_h * 0.6:
                r["items"].append(it)
                r["cy"] = sum(x["cy"] for x in r["items"]) / len(r["items"])
                placed = True
                break
        if not placed:
            rows.append({"cy": it["cy"], "items": [it]})

    # --- 栏聚类：按行的 x 中心做 1D 聚类 ---
    centers = sorted(r["cy"] for r in rows)
    row_by_cy = {round(r["cy"], 1): r for r in rows}
    # 用所有文本块的 x 中心做 k-means（k=2 或按间距自动定）
    xs = sorted(it["cx"] for it in items)
    gaps = [(xs[i + 1] - xs[i], i) for i in range(len(xs) - 1)]
    if not gaps:
        return items
    gaps.sort(reverse=True)
    # 找「行内」的 x 分布：同一栏的 x 中心应密集
    # 简化：按 x 中心的中位数把行分成「右半」与「左半」
    # 但真正的栏界要用**行的整体 x 范围**，页眉/页脚会破坏
    #   -> 用行内 x 极差的大小区分正文行与页眉行
    body_rows = []
    for r in rows:
        r["x0"] = min(it["x0"] for it in r["items"])
        r["x1"] = max(it["x1"] for it in r["items"])
        r["w"] = r["x1"] - r["x0"]
        body_rows.append(r)
    ws = sorted(r["w"] for r in body_rows)
    med_w = ws[len(ws) // 2] or 1
    body = [r for r in body_rows if r["w"] >= med_w * 0.75]

    # 栏数：正文行 x 起点的分布
    starts = sorted(r["x0"] for r in body)
    if len(starts) >= 4:
        # 用最大间隙把正文分成 2 栏
        gg = [(starts[i + 1] - starts[i], i) for i in range(len(starts) - 1)]
        gg.sort(reverse=True)
        cut = gg[0][1]
        # 复核：该间隙要明显大于其余间隙中位数
        rest = sorted(g[0] for g in gg[1:]) or [0]
        if gg[0][0] > max(rest[len(rest) // 2] * 2.2, 10):
            right = [r for r in body if r["x0"] > starts[cut]]
            left = [r for r in body if r["x0"] <= starts[cut]]
        else:
            right, left = body, []
    else:
        right, left = body, []

    out = []
    for group in (right, left):
        for r in sorted(group, key=lambda d: d["cy"]):
            out.extend(sorted(r["items"], key=lambda d: d["x0"]))
    # 页眉页脚等非正文行：按 y 插回？直接忽略，避免污染正文
    return out


def ocr_page(png_path):
    """整页 OCR。返回 (items, W, H)。items 按阅读顺序排列。"""
    g = np.array(Image.open(png_path).convert("L"))
    H, W = g.shape
    bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    eng = get_engine()
    res, _ = eng(bgr)
    items = []
    for it in (res or []):
        box, text, score = it[0], it[1], it[2]
        if isinstance(score, str):
            score = 1.0
        if not text or not text.strip():
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append(dict(text=text.strip(), score=float(score),
                          cx=float(sum(xs) / len(xs)),
                          cy=float(sum(ys) / len(ys)),
                          x0=float(min(xs)), y0=float(min(ys)),
                          x1=float(max(xs)), y1=float(max(ys))))
    return order_items(items), W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=int, default=1)
    ap.add_argument("end", type=int, default=10 ** 9)
    ap.add_argument("--zoom", type=float, default=3.0)
    args = ap.parse_args()

    os.makedirs(IMG, exist_ok=True)
    os.makedirs(OCR, exist_ok=True)
    spec = REG.build_registry()[1][0]          # tianyuhua_pai
    src = REG.PdfSource(spec)
    pages = src.list_pages()
    print("排印本总页数: %d" % len(pages), flush=True)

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
                src.render(path, i, png, scale=args.zoom / 2.0)
            items, W, H = ocr_page(png)
            with open(out, "w", encoding="utf-8") as f:
                json.dump({"page": g1, "W": W, "H": H, "items": items},
                          f, ensure_ascii=False)
            logf.write(json.dumps({"p": g1, "items": len(items)}) + "\n")
            logf.flush()
            done += 1
            if done % 5 == 0 or done == 1:
                print("p%d  行%d  %.0fs" % (g1, len(items), time.time() - t0),
                      flush=True)
        except Exception as e:
            logf.write(json.dumps({"p": g1, "error": repr(e)}) + "\n")
            logf.flush()
            print("!! p%d %r" % (g1, e), flush=True)
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
