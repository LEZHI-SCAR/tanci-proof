# -*- coding: utf-8 -*-
"""测试：逐栏送 DB 检测器（把竖排栏裁成横条喂进去）。

思路：DB 是横排文字检测器。整页竖排会漏检；
但把**一栏**（竖排单列）裁出来，横转后送检测器，
每个字会成为一个独立小框 —— 检测器对小尺寸横排字很可靠。
"""
import os, sys, time
import numpy as np
import cv2
from PIL import Image

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import page_layout as PL
import jie_grid as JG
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


def det_strip(strip):
    """送一条竖排栏进检测器，返回字框 [(y0,y1,x0,x1), ...]（列内坐标）。"""
    eng = get_engine()
    # 放大到检测器友好的尺寸（短边 ~640）
    h, w = strip.shape
    scale = 640.0 / max(1, w)
    if scale > 1:
        strip2 = cv2.resize(strip, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)
    else:
        strip2 = strip
    img = cv2.cvtColor(strip2, cv2.COLOR_GRAY2BGR)
    res, _ = eng(img)
    out = []
    if not res:
        return out
    for box, txt, sc in res:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        out.append((min(ys) / scale, max(ys) / scale,
                    min(xs) / scale, max(xs) / scale, txt, sc))
    out.sort(key=lambda r: r[0])
    return out


if __name__ == "__main__":
    png = sys.argv[1]
    g = np.array(Image.open(png).convert("L"))
    top, bottom, left, right = PL.find_frame(PL.binarize(g))
    print("frame", top, bottom, left, right)
    # 已知此页 9 栏（含版心），用固定栏距手工切来测试
    xs = [118, 377, 657, 938, 1218, 1499, 1779, 2060, 2340]
    t0 = time.time()
    for i, x in enumerate(xs):
        a = x - 140
        b = x + 140
        if a < left:
            a = left
        if b > right:
            b = right
        strip = g[top:bottom + 1, a:b]
        boxes = det_strip(strip)
        print("col x=%-5d boxes=%d  %.1fs" % (x, len(boxes), time.time() - t0))
        for bb in boxes[:6]:
            print("     y=%.0f..%.0f x=%.0f..%.0f %s(%.2f)"
                  % (bb[0], bb[1], bb[2], bb[3], bb[4], bb[5]))
