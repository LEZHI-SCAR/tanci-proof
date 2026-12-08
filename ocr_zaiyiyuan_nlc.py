# -*- coding: utf-8 -*-
"""《再生缘》NLC 抄本 版面 OCR —— 三层栏适配版。

版式实测（看图确认）：
    每半页 = 3 个横向层（band），每层约 10 个竖栏，每栏约 8 字
    整页 = 左右两个半页 + 中缝装订线
    阅读顺序：右半页 -> 左半页；每半页内**层内右->左，层内自上而下**
              然后进入下一层（同 x 位置的下一层）

为什么不能直接用天雨花刻本的管线
------------------------------
刻本是「单层多栏」，find_columns 直接在整幅上切栏即可。
《再生缘》抄本是「三层栏」，直接切会得到 24~25 个「栏」——
因为三层被当成并列的栏，识别时每个栏只有 8 字高度，
识别模型退化（实测大量 "I" 填充 = 未识别的格）。

适配方案
--------
1. 在版框内做**行投影**，找出 3 个横向层（层间有大段空白）
2. 每层内各自做竖栏切分
3. 竖栏合并：同一层序号的栏，其文本**自上而下拼接**（竖排阅读）
4. 整页顺序：右半页各层 -> 左半页各层
"""
import os
import re
import sys
import json
import time
import argparse
import multiprocessing as mp

import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

NEWBOOK = r"D:\文稿夹\新书"
BOOKDIR = os.path.join(NEWBOOK, "再生緣_NLC892_抄本")
OUT = os.path.join(BASE, "books", "zaiyiyuan_nlc")
LOG = os.path.join(OUT, "ocr_log.jsonl")

import ocr_tyh_jie_mp as JIE

INK = JIE.INK


def find_bands(gray, frame):
    """在版框内找横向分层。返回 [(top, bottom), ...]，自上而下。"""
    top, bottom, left, right = frame
    band = gray[top:bottom + 1, left:right + 1]
    if band.size == 0:
        return []
    h = band.shape[0]
    rowsink = (band < INK).sum(axis=1)
    thr = max(2, int(h * 0.004))
    on = rowsink > thr
    segs = []
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            if j - i > h * 0.04:
                segs.append((i, j - 1))
            i = j
        else:
            i += 1
    # 合并过近的段（字间空隙小于行高 15% 不算分层）
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < h * 0.015:
            merged[-1] = (merged[-1][0], s[1])
        else:
            merged.append(list(s) if False else (s[0], s[1]))
    out = [(top + a, top + b) for a, b in merged]
    return out


def find_columns_in_band(gray, band_rect):
    """在给定横向层内切竖栏。返回 [(x0, x1), ...]，自左向右。"""
    top, bottom = band_rect
    left, right = JIE.find_frame(gray)[2], JIE.find_frame(gray)[3]
    seg = gray[top:bottom + 1, left:right + 1]
    if seg.size == 0:
        return []
    h = seg.shape[0]
    prof = (seg < INK).sum(axis=0)
    n = len(prof)
    if n < 60:
        return []
    ps = np.convolve(prof.astype(float), np.ones(9) / 9.0, mode="same")
    vals = JIE.find_valleys(ps)
    pitch = 0
    if len(vals) >= 3:
        gaps = [b - a for a, b in zip(vals[:-1], vals[1:])]
        good = [g for g in gaps if 60 <= g <= 300]
        if good:
            pitch = float(np.median(good))
    if pitch < 60:
        return []
    best = None
    for off in range(0, int(pitch)):
        idx = []
        x = off
        while x < n:
            idx.append(int(x))
            x += pitch
        if len(idx) < 3:
            continue
        hit = sum(1 for x in idx
                  if any(abs(x - v) <= pitch * 0.15 for v in vals))
        if best is None or hit > best[0]:
            best = (hit, idx)
    if best is None:
        return []
    bounds = sorted(set([0] + best[1] + [n]))
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 40:
            continue
        if prof[a:b].max() < h * 0.02:
            continue
        out.append((left + a, left + b))
    return out


def recognize_band(gray, band_rect, cols):
    """识别一层的所有栏，返回 [(x_center, text, score)]。"""
    top, bottom = band_rect
    res = []
    for (x0, x1) in cols:
        strip = gray[top:bottom + 1, x0:x1]
        if strip.size == 0 or (strip < INK).sum() < 60:
            continue
        # 去掉上下可能存在的细框线
        s = strip[10:-8, :] if strip.shape[0] > 60 else strip
        if s.size == 0:
            continue
        txt, nch, sc, cells = JIE.recognize_column(s, want_cells=True)
        if not txt:
            continue
        res.append(((x0 + x1) / 2.0, txt, float(sc)))
    return res


def ocr_page_v2(png_path):
    """三层栏版面 OCR。返回 (text, nbands, mean_score)。"""
    g = np.array(Image.open(png_path).convert("L"))
    frame = JIE.find_frame(g)
    top, bottom, left, right = frame
    bands = find_bands(g, frame)
    if not bands:
        bands = [(top, bottom)]
    # 逐层切栏
    per_band = []
    for br in bands:
        cols = find_columns_in_band(g, br)
        if not cols:
            continue
        items = recognize_band(g, br, cols)
        if items:
            per_band.append(items)
    if not per_band:
        return "", 0, 0.0
    # 整页 = 右半页（x 大）+ 左半页（x 小）
    mid = (left + right) / 2.0
    texts = []
    scores = []
    for half in (1, 0):        # 1=右半页, 0=左半页
        for items in per_band:
            sel = [it for it in items
                   if (it[0] > mid) == bool(half)]
            if not sel:
                continue
            sel.sort(key=lambda t: -t[0])     # 栏从右到左
            texts.append("".join(t[1] for t in sel))
            scores.extend(t[2] for t in sel)
    text = "".join(texts)
    return text, len(per_band), float(np.mean(scores)) if scores else 0.0


def do_page(job):
    book, png, pidx = job
    try:
        text, nb, sc = ocr_page_v2(png)
        return (book, pidx, text, nb, sc, "")
    except Exception as e:
        import traceback
        return (book, pidx, "", 0, 0.0, traceback.format_exc()[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-books", type=int, default=0)
    ap.add_argument("--max-pages-per-book", type=int, default=0)
    ap.add_argument("--end", type=int, default=1000000)
    ap.add_argument("--log", default=LOG)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    books = sorted([d for d in os.listdir(BOOKDIR)
                     if os.path.isdir(os.path.join(BOOKDIR, d))])
    if args.limit_books:
        books = books[:args.limit_books]
    jobs = []
    for b in books:
        sp = os.path.join(BOOKDIR, b)
        pngs = sorted([p for p in os.listdir(sp) if p.lower().endswith(".png")])
        if args.max_pages_per_book:
            pngs = pngs[:args.max_pages_per_book]
        for i, p in enumerate(pngs):
            jobs.append((b, os.path.join(sp, p), i))
    jobs = jobs[:args.end]
    print("任务: %d 册 %d 页" % (len(books), len(jobs)), flush=True)

    t0 = time.time()
    done = 0
    with open(args.log, "a", encoding="utf-8") as fout:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers) as pool:
            for (book, pidx, text, nb, sc, err) in pool.imap_unordered(
                    do_page, jobs, chunksize=2):
                done += 1
                rec = {"book": book, "page": pidx, "text": text,
                       "nbands": nb, "score": sc}
                if err:
                    rec["error"] = err
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if done % 50 == 0:
                    fout.flush()
                    el = time.time() - t0
                    print("  %d/%d 页 %.2f 页/s 已用 %.1f min"
                          % (done, len(jobs), done / max(1, el), el / 60),
                          flush=True)
    print("ALL DONE: %d 页 %.1f min" % (done, (time.time() - t0) / 60))


if __name__ == "__main__":
    main()
