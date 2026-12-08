# -*- coding: utf-8 -*-
"""《子虛記》排印本 OCR —— 多进程并行版（复用天雨花排印本的架构）

底本：《子虛記》排印本 PDF（`D:\文稿夹\新书\子虛記\排印本\子虚记…第1-5册.pdf`，118MB）
      横排、已标点 ⇒ OCR 比竖排抄本简单得多。
对照：《子虛記》手寫抄本（books/zixuji_ms，已 OCR 完成，964,961 字）

用法：
    "C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe" \
        ocr_zixu_pai_mp.py --workers 6 --start 1 --end 99999
"""
import os, sys, json, time, argparse
import multiprocessing as mp

import numpy as np
import cv2
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

MDIR = os.path.join(BASE, "models")
WORK = os.path.join(BASE, "books", "zixuji_pai")
IMG = os.path.join(WORK, "img")
OCR = os.path.join(WORK, "ocr")
LOG = os.path.join(WORK, "ocr_log.jsonl")

PDF_DIR = r"D:\文稿夹\新书\子虛記\排印本"
PDF_NAME = "子虚记 ／ ： [セット] 第1册 第2册 第3册 第4册 第5册.pdf"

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


def order_items(items):
    """横排阅读顺序：自上而下逐行，行内自左而右。"""
    if not items:
        return []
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
    for r in rows:
        r["items"].sort(key=lambda d: d["cx"])
    out = []
    for r in rows:
        out.extend(r["items"])
    return out


def render_pdf_page(pdf_path, page_idx, png, scale=1.5):
    import fitz
    doc = fitz.open(pdf_path)
    pg = doc[page_idx]
    m = fitz.Matrix(scale, scale)
    pix = pg.get_pixmap(matrix=m, colorspace=fitz.csGRAY)
    pix.save(png)
    doc.close()


def do_page(job):
    g1, pidx, zoom = job
    out = os.path.join(OCR, "p%05d.json" % g1)
    if os.path.exists(out):
        return (g1, -1, 0.0)
    png = os.path.join(IMG, "p%05d.png" % g1)
    try:
        if not os.path.exists(png):
            render_pdf_page(PDF_PATH, pidx, png, scale=zoom)
        g = np.array(Image.open(png).convert("L"))
        H, W = g.shape
        eng = get_engine()
        res, _ = eng(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        items = []
        for it in (res or []):
            box, text, score = it[0], it[1], it[2]
            if isinstance(score, str):
                score = 1.0
            if not text or not text.strip():
                continue
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            items.append(dict(text=text.strip(), score=float(score),
                              cx=float(sum(xs) / len(xs)),
                              cy=float(sum(ys) / len(ys)),
                              x0=float(min(xs)), y0=float(min(ys)),
                              x1=float(max(xs)), y1=float(max(ys))))
        items = order_items(items)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"page": g1, "W": W, "H": H, "items": items},
                      f, ensure_ascii=False)
        return (g1, len(items), 0.0)
    except Exception as e:
        return (g1, -2, repr(e))


PDF_PATH = os.path.join(PDF_DIR, PDF_NAME)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--zoom", type=float, default=1.6)
    args = ap.parse_args()

    os.makedirs(IMG, exist_ok=True)
    os.makedirs(OCR, exist_ok=True)

    import fitz
    doc = fitz.open(PDF_PATH)
    npages = doc.page_count
    doc.close()
    print("排印本 %s：共 %d 页" % (PDF_NAME, npages), flush=True)

    jobs = []
    g = 0
    for pidx in range(npages):
        g += 1
        if args.start <= g <= args.end:
            jobs.append((g, pidx, args.zoom))
    print("本次处理 %d 页（%d..%d），并发 %d" % (len(jobs), args.start, min(args.end, npages), args.workers),
          flush=True)

    t0 = time.time()
    done = 0
    with open(LOG, "a", encoding="utf-8") as lf:
        with mp.Pool(args.workers) as pool:
            for g1, n, err in pool.imap_unordered(do_page, jobs, chunksize=4):
                done += 1
                lf.write(json.dumps({"page": g1, "n": n, "err": err,
                                     "t": round(time.time() - t0, 1)},
                                    ensure_ascii=False) + "\n")
                lf.flush()
                if done % 50 == 0:
                    el = time.time() - t0
                    eta = el / max(1, done) * (len(jobs) - done)
                    print("  %d/%d 页  %.0fs  ETA %.0fs" % (done, len(jobs), el, eta), flush=True)
    print("完成：%d 页，耗时 %.0fs" % (done, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
