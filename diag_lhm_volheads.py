# -*- coding: utf-8 -*-
"""逐册打印册首若干行，检查「第X册」标记行的分布与 OCR 破损形态。"""
import os
import re
import sys
import json
import collections

sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from lhm_align_dp import load_rows

BASE = r"D:\Program Files\WorkBuddy\bshtmp"

d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base3.json"), encoding="utf-8"))
pages = d["pages"]
rows = load_rows(pages)

byf = collections.OrderedDict()
for i, (h, pi, li) in enumerate(rows):
    byf.setdefault(pages[pi]["f"], []).append((i, h.strip()))

print("册数 %d" % len(byf))
for f, lst in byf.items():
    head = lst[:3]
    print("%-46s | %s" % (f[:46], "  ‖  ".join("%s" % t for _, t in head)))
