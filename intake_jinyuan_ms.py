# -*- coding: utf-8 -*-
"""《金魚緣》抄本 —— 行级 RapidOCR 摄取（v0，E-73）。

手抄本无界栏线、行弯曲、原生分辨率低（半页 ~535px）：
栏级字格对齐管线（ocr_zaizaotian_sh 式）小样讹字率高、且半数页 0 产出；
行级 RapidOCR（det 全页检测 + rec 竖排识别）讹字率 ~30% 但序稳、内容连贯
⇒ v0 用行级；栏级升级（歪斜校正 + 高分辨率）留待后续。

阅读序：对开双页右半先读；半页内行（竖列）从右往左。
产物：books/jinyuan_ms/ocr_row/pNNNN.json

用法（副环境）：
    ".../python.exe" intake_jinyuan_ms.py --workers 6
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

WORK = os.path.join(BASE, "books", "jinyuan_ms")
IMG = os.path.join(WORK, "img")
OCR = os.path.join(WORK, "ocr_row")
MDIR = os.path.join(BASE, "models")
SCALE = 3.0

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


def get_src():
    import book_registry as REG
    import bookkit
    spec = [s for s, _ in REG.build_registry() if s.name == "jinyuan_ms"][0]
    return bookkit.PdfSource(spec)


def do_page(job):
    g1, fidx, pidx, scale, out_dir, img_root = job
    out = os.path.join(out_dir, "p%04d.json" % g1)
    if os.path.exists(out):
        return (g1, -1, 0.0)
    img_dir = os.path.join(img_root, "s%03d" % int(round(scale * 100)))
    os.makedirs(img_dir, exist_ok=True)
    png = os.path.join(img_root, "p%05d.png" % g1)
    try:
        src = get_src()
        files = src.list_files()
        if not os.path.exists(png):
            src.render(files[fidx], pidx, png, scale=scale)
        im = Image.open(png).convert("RGB")
        r, _ = get_engine()(np.array(im))
        items = []
        if r:
            for box, txt, sc in r:
                items.append(dict(text=txt, score=float(sc),
                                  cx=float(np.mean([p[0] for p in box])),
                                  cy=float(np.mean([p[1] for p in box])),
                                  x0=float(min(p[0] for p in box)),
                                  x1=float(max(p[0] for p in box)),
                                  y0=float(min(p[1] for p in box)),
                                  y1=float(max(p[1] for p in box))))
            # 对开：右半（cx>中点）先读；半页内行按 cx 从右到左
            W = im.size[0]
            items.sort(key=lambda d: (0 if d["cx"] > W / 2 else 1, -d["cx"]))
            for i, d in enumerate(items):
                d["ord"] = i
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"page": g1, "items": items}, f, ensure_ascii=False)
        return (g1, len(items), 0.0)
    except Exception as e:
        return (g1, -2, repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=0)
    a = ap.parse_args()

    src = get_src()
    files = src.list_files()
    os.makedirs(IMG, exist_ok=True)
    os.makedirs(OCR, exist_ok=True)
    jobs, g = [], 0
    for fi, f in enumerate(files):
        for pi in range(src.count_pages(f)):
            g += 1
            if a.start <= g <= (a.end or 10 ** 9):
                jobs.append((g, fi, pi, SCALE, OCR, IMG))
    todo = [j for j in jobs
            if not os.path.exists(os.path.join(OCR, "p%04d.json" % j[0]))]
    print("待处理 %d / %d 页" % (len(todo), len(jobs)), flush=True)
    if not todo:
        print("ALL DONE")
        return
    t0 = time.time()
    done = 0
    with Pool(a.workers) as pool:
        for g1, n, err in pool.imap_unordered(do_page, todo, chunksize=1):
            done += 1
            if n == -2:
                print("!! p%d %s" % (g1, err), flush=True)
            if done % 20 == 0 or done == 1:
                el = time.time() - t0
                print("  %d/%d  %.0fs  %.2f页/s  剩余 %.1f min"
                      % (done, len(todo), el, done / max(1e-9, el),
                         (len(todo) - done) / max(1e-9, done / el) / 60),
                      flush=True)
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60),
          flush=True)


from PIL import Image  # noqa: E402

if __name__ == "__main__":
    main()
