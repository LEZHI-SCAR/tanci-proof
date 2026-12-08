# -*- coding: utf-8 -*-
"""子虛記 —— 栏级失败页的行级 RapidOCR fallback（E-73）。

斜行手写页的列投影无周期性 ⇒ find_columns 切出 71px 伪栏 ⇒ 识别空 ⇒
0 items。行级 det/rec 对斜行鲁棒（金魚緣 170K 字已验证）。
对 books/zixuji_ms/ocr2/ 中 0-items 的页跑行级识别，
产物 books/zixuji_ms/ocr_row_fb/pNNNN.json（items 按 ord 排好）。
拼装时优先栏级、缺则用本目录。

用法（副环境）： intake_zixuji_fallback.py --workers 6
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

WORK = os.path.join(BASE, "books", "zixuji_ms")
IMG = os.path.join(WORK, "img", "s150")
OCR = os.path.join(WORK, "ocr2")
FB = os.path.join(WORK, "ocr_row_fb")
MDIR = os.path.join(BASE, "models")

_eng = None


def get_engine():
    global _eng
    if _eng is None:
        from rapidocr_onnxruntime import RapidOCR
        _eng = RapidOCR(
            det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
            rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
        )
    return _eng


def do_page(pg):
    out = os.path.join(FB, "p%04d.json" % pg)
    if os.path.exists(out):
        return (pg, -1, 0.0)
    png = os.path.join(IMG, "p%05d.png" % pg)
    try:
        from PIL import Image
        im = Image.open(png).convert("RGB")
        r, _ = get_engine()(np.array(im))
        items = []
        if r:
            for box, txt, sc in r:
                items.append(dict(text=txt, score=float(sc),
                                  cx=float(np.mean([p[0] for p in box])),
                                  cy=float(np.mean([p[1] for p in box]))))
            W = im.size[0]
            # 对开右半先读；半页内竖行从右到左
            items.sort(key=lambda d: (0 if d["cx"] > W / 2 else 1, -d["cx"]))
            for i, d in enumerate(items):
                d["ord"] = i
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"page": pg, "method": "row", "items": items},
                      f, ensure_ascii=False)
        return (pg, len(items), 0.0)
    except Exception as e:
        return (pg, -2, repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    os.makedirs(FB, exist_ok=True)
    targets = []
    for f in sorted(os.listdir(OCR)):
        if not f.endswith(".json"):
            continue
        d = json.load(open(os.path.join(OCR, f), encoding="utf-8"))
        if not d.get("items"):
            targets.append(d["page"])
    todo = [p for p in targets
            if not os.path.exists(os.path.join(FB, "p%04d.json" % p))]
    print("栏级空页 %d，待 fallback %d" % (len(targets), len(todo)), flush=True)
    if not todo:
        print("ALL DONE")
        return
    t0 = time.time()
    done = 0
    with Pool(a.workers) as pool:
        for pg, n, err in pool.imap_unordered(do_page, todo, chunksize=1):
            done += 1
            if n == -2:
                print("!! p%d %s" % (pg, err), flush=True)
            if done % 20 == 0 or done == 1:
                el = time.time() - t0
                print("  %d/%d  %.0fs  %.2f页/s  剩余 %.1f min"
                      % (done, len(todo), el, done / max(1e-9, el),
                         (len(todo) - done) / max(1e-9, done / el) / 60),
                      flush=True)
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60),
          flush=True)


if __name__ == "__main__":
    main()
