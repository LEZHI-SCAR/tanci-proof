# -*- coding: utf-8 -*-
"""《玉钏缘》1987 黑龙江人民版（横排简体整理本）—— PDF 摄取 + OCR。

**来源**：读秀「汇雅电子书(图像)」导出的 PDF（用户手动下载），放
`D:\\文稿夹\\新书\\玉钏缘 1987版\\`；前置材料（书名页/版权页/前言/目录 11 页）
合成一个 PDF 也放同目录。

**与 ocr_tyh_pai_mp.py 的三点差异**：
1. 源目录参数化（该书的 PDF 不在 book_registry 里）；
2. 阅读序 = **横排简体：行自上而下、行内自左而右**（排印本管线是竖排右起）；
3. 输出到独立工作区 `books/yuchuanyuan1987/`（不与刻本 `books/yuchuanyuan/` 混）。

用法（**副环境**，需要 rapidocr）：
    "C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe" \
        intake_ycy1987.py --workers 6
    # 只跑前 10 页试产： --end 10
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

SRC_DIR = r"D:\文稿夹\新书\玉钏缘 1987版"
WORK = os.path.join(BASE, "books", "yuchuanyuan1987")
IMG = os.path.join(WORK, "img")
OCR = os.path.join(WORK, "ocr")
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


def order_items_ltr(items):
    """横排简体阅读序：按行聚类（cy 相近为同一行），行按 y 升序，行内按 x 升序。"""
    if not items:
        return []
    hs = sorted(it["y1"] - it["y0"] for it in items)
    med_h = hs[len(hs) // 2] or 10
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
    out = []
    for r in sorted(rows, key=lambda d: d["cy"]):
        out.extend(sorted(r["items"], key=lambda d: d["x0"]))
    return out


def list_pdf_pages(src_dir):
    """枚举 src_dir 下所有 PDF 的页 → [(全局页号, 文件, 页内序)]。"""
    import fitz
    files = sorted(f for f in os.listdir(src_dir)
                   if f.lower().endswith(".pdf"))
    pages = []
    g = 0
    for f in files:
        p = os.path.join(src_dir, f)
        d = fitz.open(p)
        n = d.page_count
        d.close()
        for i in range(n):
            pages.append((g, p, i))
            g += 1
    return pages, files


def do_page(job):
    g1, path, pidx, zoom = job
    out = os.path.join(OCR, "p%04d.json" % g1)
    if os.path.exists(out):
        return (g1, -1, 0.0)
    import fitz
    png = os.path.join(IMG, "p%05d.png" % g1)
    try:
        if not os.path.exists(png):
            d = fitz.open(path)
            pix = d[pidx].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
            pix.save(png)
            d.close()
        import numpy as np
        import cv2
        from PIL import Image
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
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            items.append(dict(text=text.strip(), score=float(score),
                              cx=float(sum(xs) / len(xs)),
                              cy=float(sum(ys) / len(ys)),
                              x0=float(min(xs)), y0=float(min(ys)),
                              x1=float(max(xs)), y1=float(max(ys))))
        items = order_items_ltr(items)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"page": g1, "src": os.path.basename(path),
                       "W": W, "H": H, "items": items},
                      f, ensure_ascii=False)
        return (g1, len(items), 0.0)
    except Exception as e:
        return (g1, -2, repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=0, help="0=全部")
    ap.add_argument("--zoom", type=float, default=3.0)
    ap.add_argument("--src", default=SRC_DIR)
    a = ap.parse_args()

    os.makedirs(IMG, exist_ok=True)
    os.makedirs(OCR, exist_ok=True)
    pages, files = list_pdf_pages(a.src)
    if not pages:
        print("源目录无 PDF：", a.src)
        return 1
    print("源文件 %d 个，共 %d 页" % (len(files), len(pages)))
    for f in files:
        print("  -", f)
    jobs = [(g, p, i, a.zoom) for g, p, i in pages
            if a.start <= g <= (a.end or 10 ** 9)]
    todo = [j for j in jobs
            if not os.path.exists(os.path.join(OCR, "p%04d.json" % j[0]))]
    print("待处理 %d / %d 页  workers=%d" % (len(todo), len(jobs), a.workers))
    if not todo:
        print("ALL DONE")
        return 0

    t0 = time.time()
    logf = open(os.path.join(WORK, "ocr_log.jsonl"), "a", encoding="utf-8")
    done = 0
    with Pool(a.workers) as pool:
        for g1, n, err in pool.imap_unordered(do_page, todo, chunksize=1):
            done += 1
            logf.write(json.dumps({"p": g1, "items": n, "err": err}) + "\n")
            if n == -2:
                print("!! p%d %s" % (g1, err), flush=True)
            if done % 20 == 0 or done == 1:
                el = time.time() - t0
                logf.flush()
                print("  %d/%d  %.0fs  %.2f页/s  剩余 %.1f min"
                      % (done, len(todo), el, done / max(1e-9, el),
                         (len(todo) - done) / max(1e-9, done / el) / 60),
                      flush=True)
    logf.close()
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60))
    return 0


if __name__ == "__main__":
    sys.exit(main())
