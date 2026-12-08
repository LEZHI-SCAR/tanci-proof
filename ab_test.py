#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A/B test candidate RapidOCR models on a body page (page 51)."""
import sys, time
import numpy as np
from PIL import Image
import cv2
import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR

PDF = r"D:\文稿夹\新书\繡像筆生花-邱心如.pdf"
PAGE_IDX = 50  # page 51
M = r"D:\Program Files\WorkBuddy\bshtmp\models"

pdf = pdfium.PdfDocument(PDF)
pil = pdf[PAGE_IDX].render(scale=2.4).to_pil().convert("RGB")
W, H = pil.size
rot = pil.rotate(90, expand=True)
bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)

def run(label, **kw):
    engine = RapidOCR(**kw)
    t0 = time.time()
    result, _ = engine(bgr)
    dt = time.time() - t0
    lines = []
    if result:
        for box, text, score in result:
            lines.append((text, float(score)))
    print(f"\n########## {label} | {len(lines)} lines | {dt:.1f}s ##########")
    for t, s in lines:
        print(f"  [{s:.2f}] {t}")

run("v3det+v3rec (baseline)")
run("v4det+v4rec", det_model_path=f"{M}/ch_PP-OCRv4_det_infer.onnx",
                    rec_model_path=f"{M}/ch_PP-OCRv4_rec_infer.onnx")
run("v4det+cht_rec", det_model_path=f"{M}/ch_PP-OCRv4_det_infer.onnx",
                     rec_model_path=f"{M}/chinese_cht_PP-OCRv3_rec_infer.onnx")
run("v3det+cht_rec", rec_model_path=f"{M}/chinese_cht_PP-OCRv3_rec_infer.onnx")
