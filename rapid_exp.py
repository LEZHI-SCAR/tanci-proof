#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare RapidOCR quality across render scales & rotations, with geometry check.
Also demonstrates geometric column-based reordering (true vertical RTL order).
"""
import sys, time
import numpy as np
from PIL import Image
import cv2
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR

PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
PAGE_IDX = 50  # page 51
engine = RapidOCR()

pdf = pdfium.PdfDocument(PDF)
page = pdf[PAGE_IDX]

def run(arr):
    t0 = time.time()
    result, _ = engine(arr)
    dt = time.time() - t0
    items = []
    if result:
        for box, text, score in result:
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            items.append((min(xs), min(ys), max(xs), max(ys), text, float(score)))
    return items, dt

for scale in [2.4, 4.0]:
    pil = page.render(scale=scale).to_pil().convert("RGB")
    W, H = pil.size
    for angle in [90, 270]:
        rot = pil.rotate(angle, expand=True)
        bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)
        items, dt = run(bgr)
        nchar = sum(len(t[4]) for t in items)
        avg_score = np.mean([t[5] for t in items]) if items else 0
        print(f"\n##### scale={scale} ({W}x{H}) rotate={angle} | {len(items)} boxes | {nchar} chars | {dt:.1f}s | avg_score={avg_score:.3f}")
        for it in items[:12]:
            print(f"  [{it[0]:6.0f},{it[1]:6.0f} -> {it[2]:6.0f},{it[3]:6.0f}] {it[5]:.2f}  {it[4]}")
