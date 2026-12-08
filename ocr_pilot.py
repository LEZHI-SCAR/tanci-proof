#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Local OCR pilot for 繁体竖排 scanned pages (PaddleOCR 3.x).
Tests 4 rotations to find the one that yields coherent, in-order text.
"""
import sys
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR

IMG = sys.argv[1] if len(sys.argv) > 1 else "ocr_test_p51.png"

ocr = PaddleOCR(use_textline_orientation=True, lang="ch")

img = Image.open(IMG).convert("RGB")
W, H = img.size
print(f"image size: {W}x{H}")

def extract_lines(result):
    lines = []
    if not result:
        return lines
    res = result[0]
    # PaddleOCR 3.x OCRResult
    if hasattr(res, "rec_texts"):
        return list(res.rec_texts)
    # fallback
    return lines

for angle in [0, 90, 180, 270]:
    rot = img.rotate(angle, expand=True)
    arr = np.array(rot)
    result = ocr.predict(arr)
    lines = extract_lines(result)
    text = "\n".join(lines)
    nchar = sum(len(l) for l in lines)
    print(f"\n===== rotate {angle} deg CCW | {len(lines)} lines | {nchar} chars =====")
    print(text[:600])
