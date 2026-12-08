# -*- coding: utf-8 -*-
"""《子虛記》排印本 OCR —— **竖排**版（修正第一版的横排排序错误）

★ 第一版教训：排印本是**竖排**（每页 ~20 栏，栏内自上而下、栏间自右而左），
  按横排逻辑排序 ⇒ 检测框合并、只认出 12~15 items/页、漏掉 80% 正文。

本版流程：
  1. 页图 → 投影找**竖直空白带** → 切栏（栏自右向左）
  2. 每栏 → jie_recognize.find_char_gaps 按**字缝**切字
  3. 每 5 字拼一行 → rec 模型识别 → 逐字 + 置信度
  4. 栏内自上而下拼接；栏序自右而左

用法：
  "C:/Users/27968/.workbuddy/binaries/python/envs/default/Scripts/python.exe" \
      ocr_zixu_pai_v2.py --workers 8 --start 1 --end 99999
"""
import os, sys, json, time, argparse
import multiprocessing as mp

import numpy as np
import cv2
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))

import jie_recognize as JR

WORK = os.path.join(BASE, "books", "zixuji_pai")
IMG = os.path.join(WORK, "img")
OCR = os.path.join(WORK, "ocr_v2")
LOG = os.path.join(WORK, "ocr_log_v2.jsonl")

INK = 150
_rec = None


def get_rec():
    global _rec
    if _rec is None:
        _rec = JR.JieRecognizer(batch=24)
    return _rec


def split_columns(g):
    """竖排分栏：找竖直空白带（列投影低墨）⇒ 自右向左返回栏的 x 区间"""
    H, W = g.shape
    vp = (g < INK).sum(axis=0)          # 每列的墨量
    # ★ 栏间空白 = **完全无墨**；栏内字缝仍有墨 ⇒ 不能用比例阈值（会把栏切碎）
    lo = np.where(vp == 0)[0]
    if len(lo) == 0:
        return [(0, W - 1)]
    groups = []
    for v in lo:
        if groups and v - groups[-1][-1] <= 30:
            groups[-1].append(v)
        else:
            groups.append([v])
    gaps = [(g[0], g[-1]) for g in groups]
    # 栏 = 两个空白带之间的区域
    cols = []
    prev = 0
    for a, b in gaps:
        if a - prev > 30:
            cols.append((prev, a - 1))
        prev = b + 1
    if W - prev > 30:
        cols.append((prev, W - 1))
    # ★ 栏自右向左（竖排阅读顺序）
    return [(a, b) for a, b in reversed(cols)]


def do_page(job):
    g1, zoom = job
    out = os.path.join(OCR, "p%05d.json" % g1)
    if os.path.exists(out):
        return (g1, -1, 0.0)
    png = os.path.join(IMG, "p%05d.png" % g1)
    try:
        g = np.array(Image.open(png).convert("L"))
        H, W = g.shape
        cols = split_columns(g)
        rec = get_rec()
        out_cols = []
        for (x0, x1) in cols:
            if x1 - x0 < 20:
                continue
            strip = g[:, x0:x1 + 1]
            try:
                text, scores = rec.recognize_column(strip, per_line=5)
            except Exception:
                continue
            if text.strip():
                out_cols.append({"x0": int(x0), "x1": int(x1),
                                 "text": text,
                                 "scores": [round(float(s), 3) for s in scores]})
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"page": g1, "W": W, "H": H, "cols": out_cols},
                      f, ensure_ascii=False)
        n = sum(len(c["text"]) for c in out_cols)
        return (g1, n, 0.0)
    except Exception as e:
        return (g1, -2, repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=10 ** 9)
    a = ap.parse_args()

    os.makedirs(OCR, exist_ok=True)
    files = sorted([f for f in os.listdir(IMG) if f.startswith("p") and f.endswith(".png")],
                   key=lambda x: int(x[1:6]))
    jobs = [(int(f[1:6]), 2.6) for f in files if a.start <= int(f[1:6]) <= a.end]
    print("处理 %d 页（%d..%d），并发 %d" % (len(jobs), a.start, a.end, a.workers), flush=True)

    t0 = time.time()
    done = 0
    tot_han = 0
    with open(LOG, "a", encoding="utf-8") as lf:
        with mp.Pool(a.workers) as pool:
            for g1, n, err in pool.imap_unordered(do_page, jobs, chunksize=2):
                done += 1
                if n > 0:
                    tot_han += n
                lf.write(json.dumps({"page": g1, "n": n, "err": err,
                                     "t": round(time.time() - t0, 1)}, ensure_ascii=False) + "\n")
                lf.flush()
                if done % 20 == 0:
                    el = time.time() - t0
                    eta = el / max(1, done) * (len(jobs) - done)
                    print("  %d/%d 页  累计 %d 字  %.0fs  ETA %.0fs"
                          % (done, len(jobs), tot_han, el, eta), flush=True)
    print("完成：%d 页，累计 %d 字，耗时 %.0fs" % (done, tot_han, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
