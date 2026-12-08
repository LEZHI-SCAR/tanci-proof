#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Local OCR pilot using RapidOCR (onnxruntime) for 繁体竖排 scanned pages.
Tests 4 rotations to find the one that yields coherent, in-order text.
"""
import sys
import numpy as np
from PIL import Image
import cv2
from rapidocr_onnxruntime import RapidOCR

IMG = sys.argv[1] if len(sys.argv) > 1 else "ocr_test_p51.png"
engine = RapidOCR()

img = Image.open(IMG).convert("RGB")
print(f"image size: {img.size}")

for angle in [0, 90, 180, 270]:
    rot = img.rotate(angle, expand=True)
    bgr = cv2.cvtColor(np.array(rot), cv2.COLOR_RGB2BGR)
    result, elapse = engine(bgr)
    elapse_total = sum(elapse) if isinstance(elapse, (list, tuple)) else elapse
    lines = [item[1] for item in result] if result else []
    text = "\n".join(lines)
    nchar = sum(len(l) for l in lines)
    print(f"\n===== rotate {angle} deg CCW | {len(lines)} lines | {nchar} chars | {elapse_total:.1f}s =====")
    print(text[:700])
