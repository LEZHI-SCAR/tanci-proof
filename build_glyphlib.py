"""全书字形库构建 + 字形判别纠错。

阶段1：为每个汉字收集多个字形样本（来自全书不同位置）
阶段2：对每个字形样本，找形状最接近的【其他字】，若明显更近则判为误识

判别逻辑（纯几何，不依赖语言模型）：
  d_self  = 到"同字其他样本"的最小距离   (越小说明这个字形确实像该字)
  d_other = 到"其他字所有样本"的最小距离 (越小说明它更像别的字)
  若 d_other < d_self * ratio  ->  该字形其实更像别的字 -> 误识
"""
import os, sys, json, time, pickle
import numpy as np
import cv2

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from glyph_engine import GlyphExtractor, shape_dist, GSIZE, HAN_RE

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
LIB = os.path.join(BASE, "glyph_lib.pkl")


def build_library(page_range, out_path=LIB, max_per_char=12):
    ex = GlyphExtractor(scale=4.0)
    lib = {}          # char -> list of glyph arrays
    t0 = time.time()
    for idx in page_range:
        try:
            items = ex.page_glyphs(idx)
        except Exception as e:
            print("ERR", idx, e, flush=True)
            continue
        for ch, g, sc in items:
            if g is None or not HAN_RE.match(ch):
                continue
            lst = lib.setdefault(ch, [])
            if len(lst) < max_per_char:
                lst.append(g)
        if (idx - page_range[0]) % 20 == 0:
            print(f"  page {idx+1}  chars={len(lib)}  {time.time()-t0:.0f}s", flush=True)
    with open(out_path, "wb") as f:
        pickle.dump(lib, f)
    print("saved", out_path, "chars:", len(lib))
    return lib


if __name__ == "__main__":
    a = int(sys.argv[1]); b = int(sys.argv[2])
    build_library(range(a, b))
