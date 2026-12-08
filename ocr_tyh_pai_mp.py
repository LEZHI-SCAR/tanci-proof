# -*- coding: utf-8 -*-
"""《天雨花》排印本 OCR —— 多进程并行版。

单进程跑 978 页要 30+ 分钟（且与 RoBERTa 训练争 CPU）。
本版用 multiprocessing 把页面分给多个 worker，
每个 worker 独立加载 ONNX 模型（模型小，内存无压力）。

用法：
    python ocr_tyh_pai_mp.py --workers 6 --start 1 --end 978
"""
import os
import config_paths as _cfg
import os, sys, json, time, argparse
import multiprocessing as mp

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
    """阅读顺序：右栏 -> 左栏，栏内自上而下（详见 ocr_tyh_pai.order_items）。"""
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
        r["x0"] = min(it["x0"] for it in r["items"])
        r["x1"] = max(it["x1"] for it in r["items"])
        r["w"] = r["x1"] - r["x0"]
    ws = sorted(r["w"] for r in rows)
    med_w = ws[len(ws) // 2] or 1
    body = [r for r in rows if r["w"] >= med_w * 0.75]
    right, left = body, []
    starts = sorted(r["x0"] for r in body)
    if len(starts) >= 4:
        gg = sorted(((starts[i + 1] - starts[i], i)
                     for i in range(len(starts) - 1)), reverse=True)
        rest = sorted(g[0] for g in gg[1:]) or [0]
        if gg[0][0] > max(rest[len(rest) // 2] * 2.2, 10):
            cut = gg[0][1]
            right = [r for r in body if r["x0"] > starts[cut]]
            left = [r for r in body if r["x0"] <= starts[cut]]
    out = []
    for group in (right, left):
        for r in sorted(group, key=lambda d: d["cy"]):
            out.extend(sorted(r["items"], key=lambda d: d["x0"]))
    return out


def do_page(job):
    """job = (global_page_no, src_file_index, page_index, zoom)"""
    g1, fidx, pidx, zoom = job
    out = os.path.join(OCR, "p%04d.json" % g1)
    if os.path.exists(out):
        return (g1, -1, 0.0)
    png = os.path.join(IMG, "p%05d.png" % g1)
    try:
        spec = REG.build_registry()[1][0]
        src = REG.PdfSource(spec)
        files = src.list_files()
        if not os.path.exists(png):
            src.render(files[fidx], pidx, png, scale=zoom / 2.0)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--zoom", type=float, default=3.0)
    args = ap.parse_args()

    os.makedirs(IMG, exist_ok=True)
    os.makedirs(OCR, exist_ok=True)
    spec = REG.build_registry()[1][0]
    src = REG.PdfSource(spec)
    files = src.list_files()
    # 构造 (全局页, 文件索引, 文件内页)
    jobs = []
    g = 0
    for fi, f in enumerate(files):
        n = src.count_pages(f)
        for pi in range(n):
            g += 1
            jobs.append((g, fi, pi))
    jobs = [j for j in jobs if args.start <= j[0] <= args.end]
    todo = [j for j in jobs
            if not os.path.exists(os.path.join(OCR, "p%04d.json" % j[0]))]
    print("总页 %d  待处理 %d  workers %d"
          % (len(jobs), len(todo), args.workers), flush=True)
    if not todo:
        print("ALL DONE")
        return

    t0 = time.time(); done = 0
    logf = open(LOG, "a", encoding="utf-8")
    # 交错分配任务，让各 worker 负载均衡
    with mp.Pool(args.workers) as pool:
        for (g1, n, err) in pool.imap_unordered(
                do_page, [(j[0], j[1], j[2], args.zoom) for j in todo],
                chunksize=1):
            done += 1
            if n == -2:
                logf.write(json.dumps({"p": g1, "error": err}) + "\n")
                print("!! p%d %s" % (g1, err), flush=True)
            else:
                logf.write(json.dumps({"p": g1, "items": n}) + "\n")
            if done % 20 == 0 or done == 1:
                el = time.time() - t0
                logf.flush()
                print("  %d/%d  %.0fs  %.2f页/s  预计剩余 %.1f min"
                      % (done, len(todo), el, done / max(1e-9, el),
                         (len(todo) - done) / max(1e-9, done / el) / 60),
                      flush=True)
    logf.close()
    print("ALL DONE: %d 页  %.1f min" % (done, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
