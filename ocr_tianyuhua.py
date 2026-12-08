# -*- coding: utf-8 -*-
"""《天雨花》影印刻本 OCR 管线（工具链迁移验证）。

与《繡像筆生花》的 bsocr_run.py 同构，差异：
  * 源从 PDF 换成 DjVu（用 djvu_render 的私有运行时渲染）
  * 输出与《筆生花》**完全同构**的 ocr_cht/pXXXX.json，
    以便直接复用 build_book4 / make_final 的下游流程
  * 版心剔除改用「书名款锚点」策略（天雨花的版心位置需实测）

用法：
    python ocr_tianyuhua.py <start_page> <end_page> [--scale 2.4]
"""
import os, sys, re, json, time, argparse, glob, tempfile, shutil

import numpy as np
from PIL import Image
import cv2
from rapidocr_onnxruntime import RapidOCR

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

import djvu_render
import book_registry as REG

MDIR = os.path.join(BASE, "models")
WORK = os.path.join(BASE, "books", "tianyuhua_jie")
IMG = os.path.join(WORK, "img")
OCR = os.path.join(WORK, "ocr")
LOG = os.path.join(WORK, "ocr_log.jsonl")

RE_HUI = re.compile(r"^第[0-9一二三四五六七八九十百零两]+[回间聞]?$")
RE_HEAD = re.compile(r"天雨花|雨花")

# 引擎（延迟加载，避免与训练抢内存）
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = RapidOCR(
            det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
            rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
        )
    return _engine


def detect_blocks(boxes):
    """把检测框分成上/下两栏（双面版式的上下半页）。"""
    if len(boxes) < 2:
        return [boxes]
    segs = sorted(boxes, key=lambda b: b["oy0"])
    gaps = [b["oy0"] - a["oy1"] for a, b in zip(segs, segs[1:])]
    med_h = np.median([b["oy1"] - b["oy0"] for b in boxes])
    gi = int(np.argmax(gaps))
    if gaps[gi] > max(0.6 * med_h, 25):
        return [segs[:gi + 1], segs[gi + 1:]]
    return [boxes]


def filter_running(boxes, page_h, page_w):
    """剔除书眉/页码/边栏元素。"""
    if not boxes:
        return boxes, []
    n_hui = sum(1 for b in boxes if RE_HUI.match(b["text"].strip()))
    keep, dropped = [], []
    for b in boxes:
        t = b["text"].strip()
        box_w = b["ry1"] - b["ry0"]
        if n_hui < 4:
            in_margin = b["ox"] < page_w * 0.22 or b["ox"] > page_w * 0.78
            if in_margin and len(t) <= 16 and box_w < page_w * 0.12:
                dropped.append(("margin", t))
                continue
        if RE_HEAD.search(t) and len(t) <= 16:
            dropped.append(("head", t))
            continue
        keep.append(b)
    return keep, dropped


def ocr_page(png_path, scale):
    """对单页位图做 OCR，返回 (items, W, H, dropped)。"""
    pil = Image.open(png_path).convert("RGB")
    W, H = pil.size
    rot = pil.rotate(90, expand=True)
    bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)
    result, _ = get_engine()(bgr)
    boxes = []
    if result:
        for box, text, score in result:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            rx0, ry0, rx1, ry1 = min(xs), min(ys), max(xs), max(ys)
            ox = W - (ry0 + ry1) / 2.0
            oy = (rx0 + rx1) / 2.0
            boxes.append(dict(rx0=rx0, ry0=ry0, rx1=rx1, ry1=ry1,
                              oy0=rx0, oy1=rx1, ox=ox, oy=oy,
                              text=text, score=float(score)))
    boxes, dropped = filter_running(boxes, H, W)
    # 栏内重排：上下栏、右起顺序
    items = []
    for blk in detect_blocks(boxes):
        colw = np.median([b["ry1"] - b["ry0"] for b in blk]) or 20.0
        order = sorted(blk, key=lambda b: -b["ox"])
        cols, cur, last = [], [], None
        for b in order:
            if last is None or (last - b["ox"]) <= 0.55 * colw:
                cur.append(b)
            else:
                cols.append(cur)
                cur = [b]
            last = b["ox"]
        if cur:
            cols.append(cur)
        for col in cols:
            col.sort(key=lambda b: b["oy"])
            items.extend(col)
    return items, W, H, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=int, default=1)
    ap.add_argument("end", type=int, default=10**9)
    ap.add_argument("--scale", type=float, default=2.4)
    ap.add_argument("--file", default=None, help="只处理指定源文件")
    args = ap.parse_args()

    os.makedirs(IMG, exist_ok=True)
    os.makedirs(OCR, exist_ok=True)

    spec = REG.build_registry()[0][0]
    src = REG.DjvuSource(spec)

    # 源文件 -> 全局页序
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
                src.render(path, i, png, scale=args.scale / 2.4)
            items, W, H, dropped = ocr_page(png, args.scale)
            with open(out, "w", encoding="utf-8") as f:
                json.dump({"page": g1, "W": W, "H": H,
                           "items": items,
                           "dropped": [d[0] for d in dropped]},
                          f, ensure_ascii=False)
            logf.write(json.dumps({"p": g1, "items": len(items),
                                   "src": os.path.basename(path),
                                   "dropped": [d[0] for d in dropped]},
                                  ensure_ascii=False) + "\n")
            logf.flush()
            done += 1
            if done % 20 == 0:
                el = time.time() - t0
                print("done %d 页  %.0fs  %.1fs/页  p%d"
                      % (done, el, el / done, g1), flush=True)
        except Exception as e:
            logf.write(json.dumps({"p": g1, "error": repr(e)},
                                  ensure_ascii=False) + "\n")
            logf.flush()
            print("!! p%d %r" % (g1, e), flush=True)
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60),
          flush=True)


if __name__ == "__main__":
    main()
