# -*- coding: utf-8 -*-
"""测试：用 RapidOCR 的 DB 检测器直接找刻本/石印本的字框。

思路：竖排古籍的字在版面上是**竖直方向的字块**。
DB 检测器按横排文字训练，对竖排可能漏检 ——
所以先**逐栏**裁成竖长条送进检测器（每条内是单列竖排字），
或者直接整页检测后按几何聚类。

先看整页检测的效果。
"""
import os, sys, time
import numpy as np
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
from rapidocr_onnxruntime import RapidOCR

MDIR = os.path.join(BASE, "models")
_eng = None


def get_engine():
    global _eng
    if _eng is None:
        _eng = RapidOCR(
            det_model_path=os.path.join(MDIR, "ch_PP-OCRv4_det_infer.onnx"),
            rec_model_path=os.path.join(MDIR, "ch_PP-OCRv4_rec_infer.onnx"),
        )
    return _eng


if __name__ == "__main__":
    png = sys.argv[1]
    im = Image.open(png).convert("RGB")
    a = np.array(im)
    print("image", a.shape)
    eng = get_engine()
    t0 = time.time()
    res, elapse = eng(a)
    print("detect %.1fs, boxes=%s" % (time.time() - t0, len(res) if res else 0))
    if res:
        hs = [b[1][0][1] - b[1][0][0][1] for b in res]
        ws = [b[1][0][0][0] - b[1][0][0][2] for b in res]
        print("box h med=%d max=%d | w med=%d max=%d" %
              (sorted(hs)[len(hs)//2], max(hs),
               sorted(ws)[len(ws)//2], max(ws)))
        for r in res[:15]:
            print("  ", r[1], r[2])
