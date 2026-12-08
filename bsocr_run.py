#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batch local OCR for 繡像筆生花 (1319-page scanned vertical traditional Chinese).

Per page:
  render(scale) -> rotate 90 CCW (columns become rows, RTL order preserved)
  RapidOCR -> boxes (one box ~= one column segment)
  map boxes back to original coords
  split page into vertical blocks (upper/lower half-page sections)
  per block: columns right->left; text top->bottom
  within each column segment: split verse lines at ink gaps (projection)
  drop running heads (書眉) & page numbers
Resume: skip pages already in workdir.
"""
import os
import config_paths as _cfg
import os, sys, re, time, json
import numpy as np
from PIL import Image
import cv2
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR

PDF  = os.path.join(_cfg.NEWBOOK, r"繡像筆生花-邱心如.pdf")
WORK = os.path.join(_cfg.BASE, r"pages")
RAW  = os.path.join(_cfg.BASE, r"raw")
LOG  = os.path.join(_cfg.BASE, r"ocr_log.jsonl")
SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 2.4
START = int(sys.argv[2]) if len(sys.argv) > 2 else 0
END   = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9

os.makedirs(WORK, exist_ok=True)
os.makedirs(RAW, exist_ok=True)
MDIR = os.path.join(_cfg.BASE, r"models")
engine = RapidOCR(
    det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
    rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
)
pdf = pdfium.PdfDocument(PDF)
N = len(pdf)
print(f"total pages: {N}, scale={SCALE}, range=[{START},{END})", flush=True)

RE_HEAD = re.compile(r"像筆生花|像笔生花")
RE_HUI  = re.compile(r"^第[0-9一二三四五六七八九十百零两]+[回间聞]?$")
RE_NUM  = re.compile(r"^[0-9〇一二三四五六七八九十百两]{1,4}$")

def detect_blocks(boxes):
    """split boxes into upper/lower blocks by largest y-gap."""
    if len(boxes) < 2:
        return [boxes]
    segs = sorted(boxes, key=lambda b: b["oy0"])
    gaps = []
    for a, b in zip(segs, segs[1:]):
        gaps.append(b["oy0"] - a["oy1"])
    if not gaps:
        return [boxes]
    med_h = np.median([b["oy1"] - b["oy0"] for b in boxes])
    gi = int(np.argmax(gaps))
    if gaps[gi] > max(0.6 * med_h, 25):
        return [segs[:gi+1], segs[gi+1:]]
    return [boxes]

def filter_running(boxes, page_h, page_w):
    """剔除书眉/页码/鱼尾等边栏元素。
    版式：书眉为竖排窄栏，位于页面外侧边栏（奇偶页左/右交替）；
    正文栏稳定在 x∈[22%,78%] 之间，且每框 ≥18 字。
    目录页（回号≥4 的网格版式）跳过边栏过滤，避免误删回目。"""
    if not boxes:
        return boxes, []
    n_hui = sum(1 for b in boxes if RE_HUI.match(b["text"].strip()))
    keep, dropped = [], []
    for b in boxes:
        t = b["text"].strip()
        box_w = b["ry1"] - b["ry0"]   # width in original page coords
        if n_hui < 4:
            in_margin = b["ox"] < page_w * 0.22 or b["ox"] > page_w * 0.78
            if in_margin and len(t) <= 16 and box_w < page_w * 0.12:
                dropped.append(("margin", t)); continue
        if RE_HEAD.search(t) and len(t) <= 16:
            dropped.append(("head", t)); continue
        keep.append(b)
    return keep, dropped

def split_verse(rot_bgr, b):
    """Split column text at ink gaps inside its rotated row-box."""
    text = b["text"].strip()
    if len(text) < 8:
        return [text] if text else []
    x0, y0, x1, y1 = int(b["rx0"]), int(b["ry0"]), int(b["rx1"]), int(b["ry1"])
    H, W = rot_bgr.shape[:2]
    x0c, x1c = max(0, x0-2), min(W, x1+2)
    y0c, y1c = max(0, y0-4), min(H, y1+4)
    crop = rot_bgr[y0c:y1c, x0c:x1c]
    if crop.size == 0:
        return [text]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ink = (gray < 150).mean(axis=1)  # per-row ink ratio along reading direction
    L = x1 - x0
    n = len(text)
    pitch = L / max(n, 1)
    min_gap = 0.38 * pitch
    gaps = []
    run = 0; run_start = 0
    for i, v in enumerate(ink):
        if v < 0.06:
            if run == 0: run_start = i
            run += 1
        else:
            if run >= min_gap:
                mid = (run_start + run/2 - (y0c - y0))  # pos relative to box x0
                gaps.append(mid)
            run = 0
    if run >= min_gap:
        mid = (run_start + run/2 - (y0c - y0))
        gaps.append(mid)
    # keep only interior gaps with margin, and map to char index
    cuts = []
    for g in gaps:
        if g < 1.2*pitch or g > L - 1.2*pitch:
            continue
        idx = int(round(g / pitch))
        if 1 <= idx <= n-1:
            cuts.append(idx)
    cuts = sorted(set(cuts))
    # merge cuts too close together
    merged = []
    for c in cuts:
        if merged and c - merged[-1] < 4:
            continue
        merged.append(c)
    segs, prev = [], 0
    for c in merged:
        if c - prev >= 4 and len(text) - c >= 4:
            segs.append(text[prev:c]); prev = c
    segs.append(text[prev:])
    return [s for s in segs if s.strip()]

def process(idx):
    page = pdf[idx]
    pil = page.render(scale=SCALE).to_pil().convert("RGB")
    W, H = pil.size
    ROT = 90
    rot = pil.rotate(ROT, expand=True)
    bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)
    result, _ = engine(bgr)
    boxes = []
    if result:
        for box, text, score in result:
            xs=[p[0] for p in box]; ys=[p[1] for p in box]
            rx0, ry0, rx1, ry1 = min(xs), min(ys), max(xs), max(ys)
            # rotated -> original: x_orig = W - y', y_orig = x'
            ox = W - (ry0+ry1)/2.0
            oy = (rx0+rx1)/2.0
            boxes.append(dict(rx0=rx0, ry0=ry0, rx1=rx1, ry1=ry1,
                              ox=ox, oy=oy, oy0=rx0, oy1=rx1,
                              text=text, score=float(score)))
    if not boxes:
        return "[图版页]\n", [], ""
    boxes, dropped = filter_running(boxes, H, W)
    if not boxes:
        return "[图版页]\n", dropped, ""
    blocks = detect_blocks(boxes)
    lines, raw_cols = [], []
    for blk in blocks:
        # columns right->left
        colw = np.median([b["ry1"]-b["ry0"] for b in blk]) or 20.0
        order = sorted(blk, key=lambda b: -b["ox"])
        cols, cur, last = [], [], None
        for b in order:
            if last is None or (last - b["ox"]) <= 0.55*colw:
                cur.append(b)
            else:
                cols.append(cur); cur=[b]
            last = b["ox"]
        if cur: cols.append(cur)
        for col in cols:
            col.sort(key=lambda b: b["oy"])
            col_text = "".join(b["text"].strip() for b in col)
            raw_cols.append(col_text)
            for b in col:
                for seg in split_verse(bgr, b):
                    if seg.strip():
                        lines.append(seg.strip())
    return "\n".join(lines) + "\n", dropped, "\n".join(raw_cols) + "\n"

logf = open(LOG, "a", encoding="utf-8")
t_start = time.time(); done = 0
for idx in range(START, min(END, N)):
    out  = os.path.join(WORK, f"p{idx+1:04d}.txt")
    rout = os.path.join(RAW,  f"p{idx+1:04d}.txt")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        continue
    try:
        res = process(idx)
        text, dropped, raw = res
        with open(out, "w", encoding="utf-8") as f: f.write(text)
        with open(rout, "w", encoding="utf-8") as f: f.write(raw)
        logf.write(json.dumps({"p": idx+1, "chars": len(text), "dropped": [d[0] for d in dropped]}, ensure_ascii=False) + "\n")
        logf.flush()
        done += 1
        if done % 25 == 0:
            el = time.time()-t_start
            print(f"done {done} pages, {el:.0f}s, {el/done:.1f}s/page, at p{idx+1}", flush=True)
    except Exception as e:
        logf.write(json.dumps({"p": idx+1, "error": str(e)}, ensure_ascii=False) + "\n")
        logf.flush()
print(f"ALL DONE: {done} pages in {(time.time()-t_start)/60:.1f} min", flush=True)
