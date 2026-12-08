# -*- coding: utf-8 -*-
"""对比实验 v2：当前切法 vs 韵文感知切法（split_v3）。

在同一批真实 OCR 栏上比较：
  A  build_book4.split_units_thr   绝对阈值 + DP（当前成品）
  B  split_v2.split_units_rel      相对阈值
  D  split_v3.split_column         相对阈值 + 韵文细分 + 碎片合并（新增）

输出：单元长度分布、7字句占比、1-2字碎片占比、估算标点分布。
"""
import os, sys, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import numpy as np
import make_final as M
import split_v2
import split_v3
import build_book4

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OCR_DIR = os.path.join(BASE, "ocr_cht")


def report(c, label, nchars):
    tt = sum(c.values())
    short12 = c.get(1, 0) + c.get(2, 0)
    short3 = sum(v for k, v in c.items() if k <= 3)
    print("--- %s" % label)
    print("    单元数 %6d   加权均长 %5.2f   (原字 %d)"
          % (tt, sum(k*v for k, v in c.items())/max(1, tt), nchars))
    print("    7字句 %5.1f%%   1-2字 %5.1f%%   <=3字 %5.1f%%   >=14字 %5.1f%%"
          % (c.get(7, 0)*100.0/tt, short12*100.0/tt, short3*100.0/tt,
             sum(v for k, v in c.items() if k >= 14)*100.0/tt))
    return tt


def main(ncols_target=500):
    cA = collections.Counter(); cB = collections.Counter(); cD = collections.Counter()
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
            text = M.clean_text(it.get("text", ""))
            if len(text) < 8:
                continue
            x0 = max(0, int(it["rx0"]*k)); x1 = min(W, int(it["rx1"]*k))
            y0 = max(0, int(it["ry0"]*k)); y1 = min(H, int(it["ry1"]*k))
            if x1 - x0 < 20 or y1 - y0 < 5:
                continue
            strip = rot[y0:y1, x0:x1]
            for t, n in build_book4.split_units_thr(strip, text):
                cA[n] += 1
            for t, n in split_v2.split_units_rel(strip, text):
                cB[n] += 1
            for t in split_v3.split_column(strip, text):
                cD[len(t)] += 1
            ncols += 1
            nchars += len(text)
            if ncols >= ncols_target:
                break
        if ncols >= ncols_target:
            break

    print("样本栏数 %d  字符 %d" % (ncols, nchars))
    report(cA, "A 绝对阈值20 + DP（当前成品）", nchars)
    print()
    report(cB, "B 相对阈值 0.45", nchars)
    print()
    report(cD, "D 相对阈值 + 韵文细分 + 碎片合并（新）", nchars)
    print("\n《再生缘》基准：7字句 65.2%   1-2字 2.9%   平均句长 6.28")


if __name__ == "__main__":
    main()
