# -*- coding: utf-8 -*-
"""诊断：册首若干行的对齐质量。

若册首「第X册」「第X卷」「榴花萝」等结构行确实被误配到 1998 韵句，
它们的相似度会明显低于正文行，且匹配到的韵句往往语义无关。
本脚本输出：册首前 5 行的 (文本, 匹配韵句, 相似度)，并对比正文行的分数分布。
"""
import os
import re
import sys
import json
import collections

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows
from lhm_align_line import load_v98_verses

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
OUTDIR = os.path.join(BASE, "work", "lhm_align_page")

d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
pages = d["pages"]
rows = load_rows(pages)
verses = load_v98_verses(verbose=False)

z = np.load(os.path.join(OUTDIR, "line_map8.npz"))
row2v, v2row, vconf = z["row2v"], z["v2row"], z["vconf"]

byf = collections.OrderedDict()
for i, (h, pi, li) in enumerate(rows):
    byf.setdefault(pages[pi]["f"], []).append(i)

head_rows, body_rows = [], []
for f, ris in byf.items():
    for k, r in enumerate(ris):
        (head_rows if k < 5 else body_rows).append(r)

def stat(rs, name):
    v = row2v[rs]
    c = vconf[rs]
    ok = v >= 0
    print("%-8s 行数 %6d  命中率 %.1f%%  相似度中位 %.3f  均值 %.3f  <0.34 占 %.1f%%"
          % (name, len(rs), 100.0 * ok.mean(),
             float(np.median(c[ok])) if ok.any() else 0.0,
             float(c[ok].mean()) if ok.any() else 0.0,
             100.0 * (c[ok] < 0.34).mean() if ok.any() else 0.0))

stat(head_rows, "册首5行")
stat(body_rows, "其余正文")

print("\n--- 册首行明细（前 40 册）---")
shown = 0
for f, ris in byf.items():
    if shown >= 40:
        break
    for k, r in enumerate(ris[:4]):
        t = rows[r][0]
        v = int(row2v[r])
        if v >= 0:
            print("  %-28s [%d] %-14s -> V%-7d %.2f | %s"
                  % (f[:28], k, t[:14], v, vconf[r], verses[v][1][:16]))
        else:
            print("  %-28s [%d] %-14s -> 未对齐" % (f[:28], k, t[:14]))
    shown += 1
