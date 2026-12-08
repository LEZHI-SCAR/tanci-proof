#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnose box geometry on a page to tune the running-head filter."""
import sys
import numpy as np
from PIL import Image
import cv2
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR

PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
MDIR = r"D:\Program Files\WorkBuddy\bshtmp\models"
engine = RapidOCR(det_model_path=f"{MDIR}/ch_PP-OCRv4_det_infer.onnx",
                  rec_model_path=f"{MDIR}/ch_PP-OCRv4_rec_infer.onnx")
pdf = pdfium.PdfDocument(PDF)

for pno1 in [20, 51]:
    pil = pdf[pno1-1].render(scale=2.4).to_pil().convert("RGB")
    W, H = pil.size
    rot = pil.rotate(90, expand=True)
    bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)
    result, _ = engine(bgr)
    print(f"\n===== page {pno1}  (W={W}, H={H}) =====")
    items = []
    if result:
        for box, text, score in result:
            xs=[p[0] for p in box]; ys=[p[1] for p in box]
            rx0,ry0,rx1,ry1 = min(xs),min(ys),max(xs),max(ys)
            ox = W-(ry0+ry1)/2.0; oy=(rx0+rx1)/2.0
            oy0,oy1 = rx0,rx1
            box_w = ry1-ry0
            items.append((oy0,oy1,oy,ox,box_w,text,score))
    items.sort()
    for oy0,oy1,oy,ox,box_w,text,score in items[:6]:
        print(f"  oy0={oy0:6.0f} oy1={oy1:6.0f} ({oy1/H*100:4.1f}%) ox={ox:6.0f} w={box_w:5.0f} [{score}] {text[:24]}")
