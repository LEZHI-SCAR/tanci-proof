# -*- coding: utf-8 -*-
"""对比实验：绝对阈值 vs 相对阈值 在真实《筆生花》数据上的单元长度分布。

对比三套切法（同一批 OCR 框）：
    A  build_book4.split_units_thr   绝对阈值 20px + DP 字符对齐（现用）
    B  split_v2.split_units_rel      相对阈值 0.45*pitch
    C  split_v2.split_units_auto     每栏 Otsu 自适应

输出单元长度分布 + 由碎片率推算的标点分布影响。
"""
import os, sys, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import make_final as M
import split_v2
import build_book4

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OCR_DIR = os.path.join(BASE, "ocr_cht")


def stats(c, label, nchars):
    tt = sum(c.values())
    print("--- %s" % label)
    print("    单元数 %d  加权均长 %.2f  (原字 %d)"
          % (tt, sum(k*v for k,v in c.items())/max(1,tt), nchars))
    line = []
    for n in range(1, 9):
        line.append("%d:%.1f%%" % (n, c.get(n,0)*100.0/tt))
    print("      " + "  ".join(line))
    short = sum(v for k,v in c.items() if k <= 3)
    big = sum(v for k,v in c.items() if k >= 8)
    print("      <=3字 %5.1f%%   >=8字 %5.1f%%   7字 %5.1f%%"
          % (short*100.0/tt, big*100.0/tt, c.get(7,0)*100.0/tt))
    return tt


def main(ncols_target=400):
    cA = collections.Counter(); cB = collections.Counter(); cC = collections.Counter()
    ncols = 0; nchars = 0

    for p in range(1, 1320):
        cf = os.path.join(OCR_DIR, "p%04d.json" % p)
        if not os.path.exists(cf):
            continue
        d = json.load(open(cf, encoding="utf-8"))
        items = d.get("items", [])
        if not items:
            continue
        rot = M.PageRenderer.get(p)
        H, W = rot.shape
        k = M.WORK_SCALE / M.CONF_SCALE
        for it in items:
            text = M.clean_text(it.get("text",""))
            if len(text) < 8:
                continue
            x0 = max(0,int(it["rx0"]*k)); x1 = min(W,int(it["rx1"]*k))
            y0 = max(0,int(it["ry0"]*k)); y1 = min(H,int(it["ry1"]*k))
            if x1-x0 < 20 or y1-y0 < 5:
                continue
            strip = rot[y0:y1, x0:x1]
            for t, n in build_book4.split_units_thr(strip, text):
                cA[n] += 1
            for t, n in split_v2.split_units_rel(strip, text):
                cB[n] += 1
            for t, n in split_v2.split_units_auto(strip, text):
                cC[n] += 1
            ncols += 1
            nchars += len(text)
            if ncols >= ncols_target:
                break
        if ncols >= ncols_target:
            break

    print("样本栏数 %d  字符 %d" % (ncols, nchars))
    ta = stats(cA, "A 绝对阈值20px + DP（现用）", nchars)
    tb = stats(cB, "B 相对阈值 0.45*pitch", nchars)
    tc = stats(cC, "C 每栏 Otsu 自适应", nchars)
    print("\n单元数比 A/B = %.2f   A/C = %.2f" % (ta/tb, ta/tc))
    print("（单元越少 -> 强制断句点越少 -> 逗号率越低）")


if __name__ == "__main__":
    main()
