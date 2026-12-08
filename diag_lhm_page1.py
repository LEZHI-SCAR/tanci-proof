# -*- coding: utf-8 -*-
"""单页调试：把誊印某页的行与 1998 某区间的韵句并排打分，人眼核对。

用法：
  python diag_lhm_page1.py <base页号> [窗口起] [窗口长]
"""
import os
import re
import sys
import json
import time

import numpy as np

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_line import load_v98_verses
from lhm_page_align import build_codes, sim_mat

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[一-鿿]")

d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base.json"), encoding="utf-8"))
pages = d["pages"]
verses = load_v98_verses(verbose=True)
VM, VL, vmap = build_codes([x[1] for x in verses], -1)

pi = int(sys.argv[1]) if len(sys.argv) > 1 else 30
wlo = int(sys.argv[2]) if len(sys.argv) > 2 else 200
wlen = int(sys.argv[3]) if len(sys.argv) > 3 else 60

units = [t for t, k in zip(pages[pi]["u"], pages[pi]["k"]) if k == "t"]
print("页 %d  文件 %s  页码 %d  行数 %d" % (pi, pages[pi]["f"], pages[pi]["p"], len(units)))
for i, t in enumerate(units):
    print("   u%-3d %2d字 %s" % (i, len(HAN.findall(t)), t))

UM, UL, _ = build_codes(units, -1, vmap)
S = sim_mat(UM, VM[wlo:wlo + wlen], UL, VL[wlo:wlo + wlen])
print("\n=== 打分矩阵（每行取 top3）===")
for i in range(S.shape[0]):
    row = S[i]
    idx = np.argsort(-row)[:3]
    print("   u%-3d %-9s  " % (i, units[i][:8]) +
          "  ".join("V%d:%.2f(%s)" % (wlo + int(j), row[j], verses[wlo + int(j)][1][:7])
                    for j in idx))
